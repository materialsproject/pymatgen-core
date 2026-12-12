from __future__ import annotations

import os
import re
import subprocess
import tempfile
import warnings
from pathlib import Path
from shutil import which
from types import SimpleNamespace

import numpy as np
import pytest
from pytest import approx

from pymatgen.command_line import enumlib_caller
from pymatgen.command_line.enumlib_caller import EnumError, EnumlibAdaptor, _vasp_file_index
from pymatgen.core import Element, Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.transformations.site_transformations import RemoveSitesTransformation
from pymatgen.transformations.standard_transformations import SubstitutionTransformation
from pymatgen.util.testing import TEST_FILES_DIR, MatSciTest

ENUM_CMD = which("enum.x") or which("multienum.x")
MAKESTR_CMD = which("makestr.x") or which("makeStr.x") or which("makeStr.py")

ENUMLIB_TEST_FILES_DIR: str = f"{TEST_FILES_DIR}/command_line/enumlib"


class TestEnumlibJlWarning:
    """Tests for the advisory Enumlib.jl recommendation.

    These are independent of any installed enum.x: the ``--version`` probe is
    monkeypatched to simulate the Fortran and Julia engines.
    """

    @staticmethod
    def _patch_version_output(monkeypatch, stdout="", stderr=""):
        """Fake ``subprocess.run`` so the version probe returns fixed output."""

        def fake_run(*_args, **_kwargs):
            return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)

        monkeypatch.setattr(enumlib_caller.subprocess, "run", fake_run)
        # Clear the per-process probe cache so each simulation is honored.
        enumlib_caller._is_enumlib_jl.cache_clear()

    def test_warns_for_fortran_enum(self, monkeypatch):
        # Legacy Fortran enum.x: no "Enumlib.jl" token -> warning fires.
        self._patch_version_output(monkeypatch, stderr="Unknown option --version")
        with pytest.warns(UserWarning, match="Enumlib.jl"):
            enumlib_caller._warn_if_not_enumlib_jl("/fake/fortran/enum.x")

    def test_no_warn_for_julia_enum(self, monkeypatch):
        # Julia Enumlib.jl engine: token present -> no warning.
        self._patch_version_output(monkeypatch, stdout="enum.x (Enumlib.jl) 0.3.2")
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any UserWarning would fail the test
            enumlib_caller._warn_if_not_enumlib_jl("/fake/julia/enum.x")
        assert enumlib_caller._is_enumlib_jl("/fake/julia/enum.x") is True

    def test_probe_never_raises(self, monkeypatch):
        # A crashing probe must be swallowed and reported as "not Enumlib.jl".
        def boom(*_args, **_kwargs):
            raise subprocess.TimeoutExpired(cmd="enum.x", timeout=10)

        monkeypatch.setattr(enumlib_caller.subprocess, "run", boom)
        enumlib_caller._is_enumlib_jl.cache_clear()
        assert enumlib_caller._is_enumlib_jl("/fake/hanging/enum.x") is False


class TestEnumlibAdaptorHermetic:
    """Hermetic unit tests for EnumlibAdaptor scratch, timeout, sorting, and caps."""

    @staticmethod
    def _bypass_requires(monkeypatch) -> type:
        adaptor_cls = getattr(EnumlibAdaptor, "__wrapped__", EnumlibAdaptor)
        monkeypatch.setattr(enumlib_caller, "ENUM_CMD", "/fake/enum.x")
        monkeypatch.setattr(enumlib_caller, "MAKESTR_CMD", "/fake/makestr.x")
        monkeypatch.setattr(enumlib_caller, "_warn_if_not_enumlib_jl", lambda _cmd: None)
        return adaptor_cls

    @staticmethod
    def _sample_poscar_text(element: str, lattice_a: float = 4.0) -> str:
        return (
            f"test {element}\n"
            "1.0\n"
            f"{lattice_a} 0.0 0.0\n"
            f"0.0 {lattice_a} 0.0\n"
            f"0.0 0.0 {lattice_a}\n"
            "1\n"
            "direct\n"
            "0.0 0.0 0.0\n"
        )

    def test_vasp_file_index_sorts_numerically(self):
        files = ["vasp.10", "vasp.2", "vasp.1", "vasp.003", "vasp.other"]
        assert sorted(files, key=_vasp_file_index) == [
            "vasp.1",
            "vasp.2",
            "vasp.003",
            "vasp.10",
            "vasp.other",
        ]

    def test_max_structures_validation(self, monkeypatch):
        adaptor_cls = self._bypass_requires(monkeypatch)
        struct = Structure(Lattice.cubic(4.0), ["Li"], [[0, 0, 0]])
        with pytest.raises(ValueError, match="max_structures"):
            adaptor_cls(struct, max_structures=0)

    def test_run_uses_system_tempdir_sorts_vasp_and_caps_max_structures(self, monkeypatch, tmp_path):
        adaptor_cls = self._bypass_requires(monkeypatch)
        monkeypatch.chdir(tmp_path)
        scratch_root = tmp_path / "sys_tmp"
        scratch_root.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(scratch_root))

        struct = Structure(Lattice.cubic(4.0), ["Li"], [[0, 0, 0]])
        adaptor = adaptor_cls(struct, max_structures=2)

        observed_cwds: list[Path] = []
        observed_cmds: list[list[str]] = []

        def fake_gen_input() -> None:
            observed_cwds.append(Path.cwd())

        def fake_run_process(cmd: list[str], deadline: float | None = None) -> tuple[bytes, bytes]:
            observed_cmds.append(cmd)
            if cmd[0] == "/fake/enum.x":
                return (b"RunTot\n1 12\n", b"")
            # Write files in reverse numeric order to verify numeric sorting.
            for idx, lattice_a in [(10, 5.0), (2, 4.0)]:
                Path(f"vasp.{idx}").write_text(self._sample_poscar_text("Li", lattice_a=lattice_a), encoding="utf-8")
            return (b"", b"")

        monkeypatch.setattr(adaptor, "_gen_input_file", fake_gen_input)
        monkeypatch.setattr(adaptor, "_run_process", fake_run_process)
        adaptor.index_species = [Element("Li")]
        adaptor.ordered_sites = []

        adaptor.run()

        assert observed_cwds
        assert observed_cwds[0].parent == scratch_root
        assert list(tmp_path.iterdir()) == [scratch_root]
        assert observed_cmds[1] == ["/fake/makestr.x", "struct_enum.out", "0", "1"]
        assert [s.lattice.a for s in adaptor.structures] == [4.0, 5.0]

    def test_max_structures_passes_expected_bounds_and_rejects_short_output(self, monkeypatch, tmp_path):
        adaptor_cls = self._bypass_requires(monkeypatch)
        monkeypatch.chdir(tmp_path)
        struct = Structure(Lattice.cubic(4.0), ["Li"], [[0, 0, 0]])
        adaptor = adaptor_cls(struct, max_structures=2)
        adaptor.index_species = [Element("Li")]
        adaptor.ordered_sites = []

        recorded_cmds: list[list[str]] = []

        def fake_run_process(cmd: list[str], deadline: float | None = None) -> tuple[bytes, bytes]:
            recorded_cmds.append(cmd)
            for idx in (10, 2):
                Path(f"vasp.{idx}").write_text(self._sample_poscar_text("Li"), encoding="utf-8")
            return (b"", b"")

        monkeypatch.setattr(adaptor, "_run_process", fake_run_process)
        out = adaptor._get_structures(num_structs=10)
        assert recorded_cmds == [["/fake/makestr.x", "struct_enum.out", "0", "1"]]
        assert len(out) == 2

        monkeypatch.setattr(enumlib_caller, "MAKESTR_CMD", "/fake/makeStr.py")
        out_py = adaptor._get_structures(num_structs=10)
        assert recorded_cmds[1] == ["/fake/makeStr.py", "-input", "struct_enum.out", "1", "2"]
        assert len(out_py) == 2

        for p in tmp_path.glob("vasp.*"):
            p.unlink()

        def fake_short_process(cmd: list[str], deadline: float | None = None) -> tuple[bytes, bytes]:
            Path("vasp.1").write_text(self._sample_poscar_text("Li"), encoding="utf-8")
            return (b"", b"short output")

        monkeypatch.setattr(adaptor, "_run_process", fake_short_process)
        with pytest.raises(EnumError, match="produced 1 of the 2"):
            adaptor._get_structures(num_structs=10)

    def test_timeout_applies_to_makestr_and_kills_process_group(self, monkeypatch):
        adaptor_cls = self._bypass_requires(monkeypatch)
        struct = Structure(Lattice.cubic(4.0), ["Li"], [[0, 0, 0]])
        adaptor = adaptor_cls(struct, timeout=0.001)

        killed_pids: list[tuple[int, int]] = []

        class FakePopen:
            def __init__(self, *args, **kwargs):
                self.pid = 424242
                self._alive = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def poll(self):
                return None if self._alive else -9

            def communicate(self, timeout=None):
                raise subprocess.TimeoutExpired(cmd="makestr.x", timeout=timeout or 0)

            def kill(self):
                self._alive = False

            def wait(self):
                self._alive = False
                return -9

        monkeypatch.setattr(enumlib_caller.subprocess, "Popen", FakePopen)
        if os.name != "nt":
            monkeypatch.setattr(enumlib_caller.os, "killpg", lambda pid, sig: killed_pids.append((pid, sig)))

        with pytest.raises(TimeoutError, match=re.escape("Enumeration took more than timeout 0.001 minutes")):
            adaptor._get_structures(num_structs=1, deadline=enumlib_caller.time.monotonic() + 0.05)

        if os.name != "nt":
            assert killed_pids == [(424242, enumlib_caller.signal.SIGKILL)]

    def test_timeout_applies_during_parsing_loop(self, monkeypatch, tmp_path):
        adaptor_cls = self._bypass_requires(monkeypatch)
        monkeypatch.chdir(tmp_path)
        struct = Structure(Lattice.cubic(4.0), ["Li"], [[0, 0, 0]])
        adaptor = adaptor_cls(struct, timeout=0.01)
        adaptor.index_species = [Element("Li")]
        adaptor.ordered_sites = []

        Path("vasp.1").write_text(self._sample_poscar_text("Li"), encoding="utf-8")
        monkeypatch.setattr(adaptor, "_run_process", lambda _cmd, deadline=None: (b"", b""))

        with pytest.raises(TimeoutError, match=re.escape("Enumeration took more than timeout 0.01 minutes")):
            adaptor._get_structures(num_structs=1, deadline=enumlib_caller.time.monotonic() - 1.0)


@pytest.mark.skipif(not (ENUM_CMD and MAKESTR_CMD), reason="enumlib not present.")
class TestEnumlibAdaptor(MatSciTest):
    def test_init(self):
        struct = self.get_structure("LiFePO4")
        sub_trans = SubstitutionTransformation({"Li": {"Li": 0.5}})
        adaptor = EnumlibAdaptor(sub_trans.apply_transformation(struct), 1, 2)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 86
        for struct_trafo in structures:
            assert struct_trafo.composition.get_atomic_fraction(Element("Li")) == approx(0.5 / 6.5)
        adaptor = EnumlibAdaptor(sub_trans.apply_transformation(struct), 1, 2, refine_structure=True)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 52

        sub_trans = SubstitutionTransformation({"Li": {"Li": 0.25}})
        adaptor = EnumlibAdaptor(sub_trans.apply_transformation(struct), refine_structure=True)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 1
        for struct_trafo in structures:
            assert struct_trafo.composition.get_atomic_fraction(Element("Li")) == approx(0.25 / 6.25)

        # Make sure it works for completely disordered structures.
        struct = Structure(np.eye(3) * 10, [{"Fe": 0.5}], [[0, 0, 0]])
        adaptor = EnumlibAdaptor(struct, 1, 2)
        adaptor.run()
        assert len(adaptor.structures) == 3

        # Make sure it works properly when symmetry is broken by ordered sites.
        struct = self.get_structure("LiFePO4")
        sub_trans = SubstitutionTransformation({"Li": {"Li": 0.25}})
        struct_trafo = sub_trans.apply_transformation(struct)
        # REmove some ordered sites to break symmetry.
        remove_trans = RemoveSitesTransformation([4, 7])
        struct_trafo = remove_trans.apply_transformation(struct_trafo)
        adaptor = EnumlibAdaptor(struct_trafo, enum_precision_parameter=0.01)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 4

        struct = Structure(
            np.eye(3) * 3,
            [{"Si": 0.5}] * 2,
            [[0, 0, 0], [0.5, 0.5, 0.5]],
        )
        adaptor = EnumlibAdaptor(struct, 1, 3, enum_precision_parameter=0.01)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 10

        struct = Structure.from_file(f"{ENUMLIB_TEST_FILES_DIR}/EnumerateTest.json.gz")
        adaptor = EnumlibAdaptor(struct)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 2

    def test_rounding_errors(self):
        # It used to be that a rounding issue would result in this structure
        # showing that Cu3Te2 satisfies an ordering of this structure.
        # This has been fixed by multiplying the base by 100.
        struct = Structure.from_file(f"{TEST_FILES_DIR}/cif/Cu7Te5.cif")
        adaptor = EnumlibAdaptor(struct, 1, 2)
        with pytest.raises(EnumError, match="Unable to enumerate structure"):
            adaptor.run()
        adaptor = EnumlibAdaptor(struct, 1, 5)
        adaptor.run()
        assert len(adaptor.structures) == 197

    def test_partial_disorder(self):
        struct = Structure.from_file(filename=f"{TEST_FILES_DIR}/cif/garnet.cif")
        spga = SpacegroupAnalyzer(struct, 0.1)
        prim = spga.find_primitive()
        struct = prim.copy()
        struct["Al3+"] = {"Al3+": 0.5, "Ga3+": 0.5}
        adaptor = EnumlibAdaptor(struct, enum_precision_parameter=0.01)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 7
        for struct in structures:
            assert struct.formula == "Ca12 Al4 Ga4 Si12 O48"
        struct = prim.copy()
        struct["Ca2+"] = {"Ca2+": 1 / 3, "Mg2+": 2 / 3}
        adaptor = EnumlibAdaptor(struct, enum_precision_parameter=0.01)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 20
        for struct in structures:
            assert struct.formula == "Ca4 Mg8 Al8 Si12 O48"

        struct = prim.copy()
        struct["Si4+"] = {"Si4+": 1 / 3, "Ge4+": 2 / 3}
        adaptor = EnumlibAdaptor(struct, enum_precision_parameter=0.01)
        adaptor.run()
        structures = adaptor.structures
        assert len(structures) == 18
        for struct in structures:
            assert struct.formula == "Ca12 Al8 Si4 Ge8 O48"

    def test_timeout(self):
        struct = Structure.from_file(f"{ENUMLIB_TEST_FILES_DIR}/test_timeout.json.gz")

        adaptor = EnumlibAdaptor(struct, max_cell_size=10, timeout=0.05)  # timeout in minute

        with pytest.raises(TimeoutError, match=re.escape("Enumeration took more than timeout 0.05 minutes")):
            adaptor.run()
