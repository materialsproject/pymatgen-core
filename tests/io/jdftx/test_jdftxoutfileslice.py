from __future__ import annotations

import math
import re
from datetime import datetime

import numpy as np
import pytest

from pymatgen.core.trajectory import Trajectory
from pymatgen.core.units import Ha_to_eV, ang_to_bohr
from pymatgen.io.jdftx._output_utils import _get_eigstats_varsdict
from pymatgen.io.jdftx.jdftxoutfileslice import JDFTXOutfileSlice

from .outputs_test_utils import ex_outfileslice1 as ex_slice1


def test_jdftxoutfileslice_stringify():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    out_str = str(joutslice)
    assert isinstance(out_str, str)
    assert out_str


def test_jdftxoutfileslice_converge():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    assert joutslice.converged


def test_jdftxoutfileslice_trajectory():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    traj = joutslice.trajectory
    assert isinstance(traj, Trajectory)
    assert len(traj) == len(joutslice.jstrucs)


def test_get_broadeningvars():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    btype = "btype"
    bval = 1.0
    text = [f"elec-smearing {btype} {bval}"]
    broadening_type, broadening = joutslice._get_broadeningvars(text)
    assert broadening_type == btype
    assert broadening == pytest.approx(bval)
    broadening_type, broadening = joutslice._get_broadeningvars([])
    assert broadening_type is None
    assert broadening == pytest.approx(0.0)


def test_get_truncationvars():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    joutslice.is_bgw = True
    with pytest.raises(ValueError, match="BGW slab Coulomb truncation must be along z!"):
        joutslice._get_truncationvars(["coulomb-interaction Slab 010"])
    with pytest.raises(ValueError, match="BGW wire Coulomb truncation must be periodic in z!"):
        joutslice._get_truncationvars(["coulomb-interaction Cylindrical 010"])
    with pytest.raises(ValueError, match="Problem with this truncation!"):
        joutslice._get_truncationvars(["coulomb-interaction barbie 010"])
    truncation_type, truncation_radius = joutslice._get_truncationvars(
        ["coulomb-interaction Spherical", "Initialized spherical truncation of radius 1.0"]
    )
    assert truncation_type == "spherical"
    assert truncation_radius == pytest.approx(1.0 / ang_to_bohr)


def test_get_rho_cutoff():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    text = ["elec-cutoff 1.0"]
    joutslice.pwcut = None
    rhocut = joutslice._get_rho_cutoff(text)
    assert joutslice.pwcut == pytest.approx(1.0 * Ha_to_eV)
    assert rhocut == pytest.approx(joutslice.pwcut * 4)


def test_get_eigstats_varsdict():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    evardict = joutslice._get_eigstats_varsdict([])
    for key in evardict:
        assert evardict[key] is None
    # Initializing eigvars with no data will set all to None EXCEPT efermi which has "mu" as a backup reference
    joutslice._set_eigvars([])
    for key in evardict:
        if key != "efermi":
            assert getattr(joutslice, key) is None
    # Setting mu, _mu_backup, and jstrucs to None before _set_eigvars([]) will set efermi to None
    joutslice.mu = None
    joutslice._mu_backup = None
    joutslice.jstrucs = None
    joutslice._set_eigvars([])
    for key in evardict:
        assert getattr(joutslice, key) is None


def test_get_eigstats_varsdict_unavailable():
    # JDFTx prints "unavailable" for statistics it can't compute (no LUMO or mu without empty bands)
    text = [
        "Dumping 'jdft.eigStats' ... \n",
        "\teMin: -0.500000 at state 0 ( [ +0.000000 +0.000000 +0.000000 ] spin 0 )\n",
        "\tHOMO: -0.200000 at state 0 ( [ +0.000000 +0.000000 +0.000000 ] spin 0 )\n",
        "\tmu  : unavailable\n",
        "\tLUMO: unavailable\n",
        "\teMax: -0.200000 at state 0 ( [ +0.000000 +0.000000 +0.000000 ] spin 0 )\n",
        "\tHOMO-LUMO gap: unavailable\n",
        "\tOptical gap  : unavailable\n",
        "Dumping 'jdft.Ecomponents' ... done\n",
    ]
    has_eigstats, varsdict = _get_eigstats_varsdict(text)
    assert has_eigstats
    assert varsdict["emin"] == pytest.approx(-0.5 * Ha_to_eV)
    assert varsdict["homo"] == pytest.approx(-0.2 * Ha_to_eV)
    assert varsdict["emax"] == pytest.approx(-0.2 * Ha_to_eV)
    for key in ["efermi", "lumo", "egap", "optical_egap"]:
        assert varsdict[key] is None


def test_get_pp_type():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    assert joutslice._get_pp_type(["Reading pseudopotential file root/PAW:"]) is None
    assert joutslice._get_pp_type(["Reading pseudopotential file not_SG15/GBRV"]) == "GBRV"
    assert joutslice._get_pp_type(["Reading pseudopotential file not_GBRV/SG15"]) == "SG15"


def test_set_pseudo_vars_t1():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    # 6 instances of "reading pseudopotential file" since all possible test files have less than 6 atom types
    text = [
        "Reading pseudopotential file not_SG15/GBRV",
        "10 valence electrons ",
        "",
        "Reading pseudopotential file not_SG15/GBRV",
        "10 valence electrons ",
        "",
        "Reading pseudopotential file not_SG15/GBRV",
        "10 valence electrons ",
        "",
        "Reading pseudopotential file not_SG15/GBRV",
        "10 valence electrons ",
        "",
        "Reading pseudopotential file not_SG15/GBRV",
        "10 valence electrons ",
        "",
        "Reading pseudopotential file not_SG15/GBRV",
        "10 valence electrons ",
        "",
    ]
    joutslice.total_electrons = None
    with pytest.raises(ValueError, match=re.escape("Total electrons and semicore electrons must be set.")):
        joutslice._set_pseudo_vars_t1(text)
    joutslice.atom_elements = None
    with pytest.raises(ValueError, match=re.escape("Atom elements not set yet.")):
        joutslice._set_pseudo_vars_t1(text)
    joutslice.atom_types = None
    with pytest.raises(ValueError, match=re.escape("Pseudopotential data cannot be allocated without atom types.")):
        joutslice._set_pseudo_vars_t1(text)


def test_set_orb_fillings_nobroad():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    joutslice._set_orb_fillings_nobroad(1)
    assert joutslice.homo_filling == pytest.approx(2)
    assert joutslice.lumo_filling == pytest.approx(0)


def test_set_orb_fillings_broad():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    # An unavailable energy (None) leaves only the filling that needs it unset
    joutslice.lumo = None
    joutslice._set_orb_fillings()
    assert joutslice.lumo_filling is None
    assert joutslice.homo_filling is not None
    joutslice.homo = None
    joutslice._set_orb_fillings()
    assert joutslice.homo_filling is None
    # Both fillings need the Fermi level
    joutslice.homo, joutslice.lumo, joutslice.efermi = -1.0, 1.0, None
    joutslice._set_orb_fillings()
    assert joutslice.homo_filling is None
    assert joutslice.lumo_filling is None
    joutslice.broadening = None
    with pytest.raises(
        ValueError, match=re.escape("Cannot set orbital fillings with broadening with self.broadening as None")
    ):
        joutslice._set_orb_fillings()
    joutslice.broadening_type = None
    joutslice.nspin = None
    with pytest.raises(ValueError, match=re.escape("Cannot set homo/lumo filling with self.nspin as None")):
        joutslice._set_orb_fillings()


def test_set_lattice_vars():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    joutslice.jstrucs = None
    with pytest.raises(ValueError, match=re.escape("No structures found in out file.")):
        joutslice._set_lattice_vars([])


def test_set_ecomponents():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    joutslice.jstrucs = None
    with pytest.raises(ValueError, match=re.escape("No structures found in out file.")):
        joutslice._set_ecomponents([])


def test_calculate_filling():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    broadening = 1.0
    eig = 0.5
    efermi = 0.6
    x = (eig - efermi) / (2.0 * broadening)
    assert 0.5 * (1 - np.tanh(x)) == pytest.approx(joutslice._calculate_filling("Fermi", broadening, eig, efermi))
    assert 0.5 * (1 - math.erf(x)) - x * np.exp(-1 * x**2) / (2 * np.pi**0.5) == pytest.approx(
        joutslice._calculate_filling("MP1", broadening, eig, efermi)
    )
    assert 0.5 * (1 - math.erf(x)) == pytest.approx(joutslice._calculate_filling("Gauss", broadening, eig, efermi))
    assert 0.5 * (1 - math.erf(x + 0.5**0.5)) + np.exp(-1 * (x + 0.5**0.5) ** 2) / (2 * np.pi) ** 0.5 == pytest.approx(
        joutslice._calculate_filling("Cold", broadening, eig, efermi)
    )
    with pytest.raises(NotImplementedError, match="Have not added other broadening types"):
        joutslice._calculate_filling("Unknown", broadening, eig, efermi)


def test_determine_is_metal():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    # Metallicity is unknown if a filling is unavailable
    for varname in ["lumo_filling", "homo_filling"]:
        setattr(joutslice, varname, None)
        assert joutslice.determine_is_metal() is None
    joutslice.nspin = None
    with pytest.raises(ValueError, match=re.escape("Cannot determine if system is metal - self.nspin undefined")):
        joutslice.determine_is_metal()


_nbands_line = "nElectrons:   2.000000   nBands: 3   nStates: 1"


@pytest.mark.parametrize(
    ("text", "nbands"),
    [
        # Echo of JDFTx before the multiplier was added (upstream commit 6ffe5cf0)
        (["elec-n-bands 3", _nbands_line], 3),
        # Echo of current JDFTx, which always appends the multiplier
        (["elec-n-bands 3 1", _nbands_line], 3),
        # <n> = 0 requests the default number of bands scaled by the multiplier
        (["elec-n-bands 0 1.5", _nbands_line], 3),
        ([_nbands_line], 3),
        # Without an nBands line, fall back to an explicit <n>
        (["elec-n-bands 3 1"], 3),
    ],
)
def test_set_nbands(text: list[str], nbands: int):
    joutslice = JDFTXOutfileSlice()
    joutslice._set_nbands(text)
    assert joutslice.nbands == nbands


@pytest.mark.parametrize("text", [["elec-n-bands 0 1.5"], []])
def test_set_nbands_unknown(text: list[str]):
    joutslice = JDFTXOutfileSlice()
    with pytest.warns(UserWarning, match="Could not determine the number of bands"):
        joutslice._set_nbands(text)
    assert joutslice.nbands is None


def test_get_run_config():
    # A GPU run, printed before JDFTx c59720a8 ("Memory pool size")
    assert JDFTXOutfileSlice._from_out_slice(ex_slice1, [], []).run_config == {
        "version": "1.7.0",
        "git_hash": "12396ea5",
        "executable": "/global/cfs/cdirs/m4025/Software/Perlmutter/JDFTx/build-gpu/jdftx_gpu",
        "command_line": "-i in -o out",
        "start_time": datetime.fromisoformat("2024-03-08 17:55:15"),
        "hosts": ["nid001569"],
        "nodes": 1,
        "processes": 1,
        "threads": 16,
        "gpus": 1.0,
        "gpu_devices": ["NVIDIA A100-SXM4-40GB"],
        "mem_per_process_mb": 36000,
    }
    # The current format (written from JDFTx's printf formats): no git hash, two nodes, empty command line
    header = """
*************** JDFTx 1.7.0  ***************

Start date and time: Sat Nov  7 13:06:59 2026
Executable jdftx with empty command-line (run with -h or --help for command-line options).
Running on hosts (process indices):  nid001 (0-1,3)  nid002 (2,4-5)
Divided in process groups (process indices):  0 (0)  1 (1)  2 (2)  3 (3)  4 (4)  5 (5)
gpuInit: Found compatible cuda device 0 'NVIDIA H100 80GB HBM3'
gpuInit: Selected device 0
Resource initialization completed at t[s]:      0.01
Run totals: 6 processes, 12 threads, 2 GPUs
Allocation cache: target size: 70000 MB (per process), margin: 0.5
"""
    run_config = JDFTXOutfileSlice()._get_run_config(header.splitlines())
    assert (run_config["version"], run_config["git_hash"]) == ("1.7.0", None)
    assert (run_config["executable"], run_config["command_line"]) == ("jdftx", None)
    assert run_config["start_time"] == datetime.fromisoformat("2026-11-07 13:06:59")
    assert run_config["hosts"] == ["nid001", "nid002"]
    assert run_config["nodes"] == 2
    assert run_config["gpus"] == 2.0
    assert run_config["gpu_devices"] == ["NVIDIA H100 80GB HBM3"]
    assert run_config["mem_per_process_mb"] == 70000


def test_write():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    with pytest.raises(NotImplementedError):
        joutslice.write()


def test_as_dict():
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    out_dict = joutslice.as_dict()
    assert isinstance(out_dict, dict)


def should_be_parsable_out_slice(out_slice: list[str]):
    return any("ElecMinimize: Iter:" in line for line in out_slice[::-1])


# Make sure all possible exceptions are caught when none_on_error is True
@pytest.mark.parametrize(("ex_slice"), [(ex_slice1)])
def test_none_on_partial(ex_slice: list[str]):
    # freq = 1 takes about 5 seconds so cutting down the number of tests is needed
    freq = 5
    for i in range(int(len(ex_slice) / freq)):
        test_slice = ex_slice[: -(i * freq)]
        joutslice = JDFTXOutfileSlice._from_out_slice(test_slice, [], [], none_on_error=True)
        if should_be_parsable_out_slice(test_slice):
            assert isinstance(joutslice, JDFTXOutfileSlice | None)
        else:
            assert isinstance(joutslice, JDFTXOutfileSlice | None)


def test_set_backup_vars_units():
    """The backup mu must be converted from Hartree to eV, and fractional electron counts must not be truncated."""
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    joutslice.mu = None
    joutslice.total_electrons = None
    joutslice._set_backup_vars(["\tFillingsUpdate:  mu: -0.500000000  nElectrons: 8.500000"])
    assert joutslice._mu_backup == pytest.approx(-0.5 * Ha_to_eV)
    assert joutslice._total_electrons_backup == pytest.approx(8.5)


def test_eigstats_when_last_dump():
    """eigStats must still be parsed when it is the last 'Dumping' block of the out file slice."""
    text = [
        "Dumping 'jdft.fillings' ... done\n",
        "Dumping 'jdft.eigStats' ...\n",
        "    eMin: -3.836283 at state 0 ( [ +0.000000 +0.000000 +0.000000 ] spin 0 )\n",
        "    HOMO: -0.212435 at state 5 ( [ +0.166667 +0.500000 +0.000000 ] spin 0 )\n",
        "    mu  : -0.209509\n",
        "    LUMO: -0.209424 at state 0 ( [ +0.000000 +0.000000 +0.000000 ] spin 0 )\n",
        "    eMax: +0.113409 at state 6 ( [ +0.333333 -0.333333 +0.000000 ] spin 0 )\n",
        "    HOMO-LUMO gap: +0.003011\n",
        "    Optical gap  : +0.004303 at state 0 ( [ +0.000000 +0.000000 +0.000000 ] spin 0 )\n",
        "End date and time: Sun Jan  7 22:54:02 2024  (Duration: 0-0:02:53.72)\n",
        "Done!\n",
    ]
    joutslice = JDFTXOutfileSlice._from_out_slice(ex_slice1, [], [])
    varsdict = joutslice._get_eigstats_varsdict(text)
    assert joutslice.has_eigstats
    assert varsdict["emin"] == pytest.approx(-3.836283 * Ha_to_eV)
    assert varsdict["efermi"] == pytest.approx(-0.209509 * Ha_to_eV)
    assert varsdict["optical_egap"] == pytest.approx(0.004303 * Ha_to_eV)
