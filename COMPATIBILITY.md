# Compatibility

This file documents **breaking changes** to `pymatgen-core`: removals, renames,
signature changes, changed defaults or output, dropped Python versions, and any
other change that may require action when upgrading.

It is the `pymatgen-core` counterpart of the retired
[`docs/compatibility.md`](https://github.com/materialsproject/pymatgen/blob/main/docs/compatibility.md)
from the umbrella `pymatgen` repository.

## How this file is maintained

Entries are **not** hand-written with placeholder versions. The workflow is:

1. **At PR time.** A PR that breaks something is titled `[breaking] ...` and
   describes the change (plus migration steps) under `## Breaking Changes` in
   its body — see the [pull request template](.github/pull_request_template.md).
2. **At release time.** `invoke update-changelog` (see `tasks.py`) collects every
   PR merged since the last release whose title starts with `[breaking]` and
   writes them into this file under the **actual** release version header.

So the version header is always the real release version, never a placeholder
like `v2025.?.?`.

## What counts as a breaking change?

- Removal or rename of a public class, function, method, attribute, or argument.
- Change of a signature, default value, or return type.
- Change of output format or behavior that existing code may rely on.
- Dropping support for a Python or dependency version.

Non-breaking **deprecations** (still functional, emitting a `DeprecationWarning`
with a deadline) should be announced in `CHANGES.md` instead; the eventual
removal PR must reference the deprecation.

## Recent Breaking Changes

### v2026.12.15

* [breaking] MP24RelaxSet, MP24StaticSet: start Pr, Nd, Pm, Sm and Tb from their 4f spin moment by @TiigerChayaphol in [#353](https://github.com/materialsproject/pymatgen-core/pull/353)

  `MP24RelaxSet` and `MP24StaticSet` now start undecorated Pr, Nd, Pm, Sm and Tb sites at 2, 3, 4, 5 and 6 μB instead of 0.6 μB. MP24 energies for these elements are not directly comparable to earlier MP24 runs.

  To reproduce the previous inputs, pass the set's own MAGMOM table with the five entries overridden:
  `user_incar_settings={"MAGMOM": MP24RelaxSet.CONFIG["INCAR"]["MAGMOM"] | dict.fromkeys(("Pr", "Nd", "Pm", "Sm", "Tb"), 0.6)}`.

  A user `MAGMOM` dict replaces the whole default table rather than merging into it. So passing only the five entries would also reset every other element (Fe, Mn, ...) to 0.6 μB. The migration note of #334 has the same caveat.

### v2026.12.3

* [breaking] Bump minimum Python to 3.12 by @shyuep in [a73c1057b](https://github.com/materialsproject/pymatgen-core/commit/a73c1057b6237d23dc9d0d47ffbd439803429a09)

  `pymatgen-core` now requires Python 3.12 or later (`requires-python = ">=3.12"`); Python 3.11 is no longer supported and no 3.11 wheels are built. On Python 3.11, pip and uv resolve to v2026.10.31, the last release that supports it. To migrate, upgrade to Python 3.12+.

* [breaking] Return short HM symbols for standard monoclinic space groups by @shyuep in [#303](https://github.com/materialsproject/pymatgen-core/pull/303)

  `SpaceGroup.symbol` for standard monoclinic space groups (numbers 3–15) now returns the short Hermann–Mauguin symbol instead of the full one, e.g. `P121` becomes `P2` and `P12_1/c1` becomes `P2_1/c`. Use `SpaceGroup.full_symbol` when the long standard notation is required. Explicit non-standard axis settings such as `P112` and `P211` are unchanged. `str()`, `repr()`, `to_latex_string()` and `to_unicode_string()` follow the new symbol. `sg_symbol_from_int_number()` still returns the full symbol.

  `SpaceGroup` now compares and hashes by its tabulated setting instead of by object identity. Groups built from different spellings of the same setting (short, full or `from_int_number`) are now equal. Code that relied on `SpaceGroup("P2_1/c") != SpaceGroup("P12_1/c1")` must be updated.

* [breaking] Turn the film over by a rotation in Interface.from_slabs by @shyuep in [#297](https://github.com/materialsproject/pymatgen-core/pull/297)

  `Interface.from_slabs` (and so `CoherentInterfaceBuilder.get_interfaces`) now gives different structures than before:

  - **Film placement.** When the film and substrate cells have the same handedness, which includes every pair of `SlabGenerator` slabs, the film's in-plane positions change. The film is now turned over by a C2 rotation instead of being mirrored. For achiral films both results are valid interfaces, but they are generally not identical structures. **Interfaces made from chiral films with earlier versions were the wrong enantiomer** and should be regenerated.
  - **Left-handed substrate cells.** The interface cell is now the substrate's `(a, -b, c)` with γ → 180° − γ, instead of `(a, b, -c)`. The stored `in_plane_offset` is `(x, -y)` for a passed `(x, y)`, which is the same physical shift.
  - **`in_plane_offset` is now applied.** Before, `from_slabs(in_plane_offset=...)` stored the offset without shifting the film. Code that worked around this, for example by setting `iface.in_plane_offset` after construction, would now apply the shift twice. Pass the offset to `from_slabs` only.

  Migration: regenerate any stored reference interfaces, especially those with chiral films. No signatures or return types change.

* [breaking] Set up openbabel forcefield on the target molecule in BabelMolAdaptor conformer searches by @shyuep in [#309](https://github.com/materialsproject/pymatgen-core/pull/309)

  - `BabelMolAdaptor.rotor_conformer` and `BabelMolAdaptor.confab_conformers` now raise `ValueError` when the requested forcefield cannot be set up for the molecule (e.g. missing MMFF94 atom types). Previously they silently ran the search on a different molecule, or did nothing. To migrate, catch `ValueError` or pick a forcefield that supports the molecule (e.g. `forcefield="uff"`).
  - `confab_conformers` with an unsupported `forcefield` now emits a `UserWarning` (as `rotor_conformer` already did) instead of a `logger.warning`.
  - `confab_conformers(freeze_atoms=[...])` now actually freezes the listed atoms (1-based indices); previously the argument had no effect.

* [breaking] JDFTx IO Module Overhaul pt 1 - independent input tag fixes by @benrich37 in [#319](https://github.com/materialsproject/pymatgen-core/pull/319)

  All of these are in `pymatgen.io.jdftx`.

  Changed `JDFTXInfile` values:

  - Int/float types now follow JDFTx. These are now floats: `electric-field`/`perturb-electric-field` `Ex`/`Ey`/`Ez`, `latt-scale` `s0`-`s2`, `perturb-incommensurate-wavefunctions` `EcutOld`. These are now ints: `quad_nBeta`/`quad_nAlpha`/`quad_nGamma`, `electron-scattering` `computeRange` `iqStart`/`iqStop`, `density-of-states` `Slice`/`AtomSlice` `i0`-`i2` (written as `4` instead of `4.0`). Files with the old forms still read.
  - `rhoExternal` `includeSelfEnergy` is a bool (`yes`/`no`).
  - `perturb-minimize` `algorithm` takes `CG|MINRES`. `CGIMINRES`, which JDFTx doesn't have, now raises.
  - String options given in another case are accepted (they raised) and stored in JDFTx's spelling.

  Changed `JDFTXInfile` behavior:

  - The subtags of `MultiformatTag`s such as `fluid-solvent` are now checked against their bounds, so reading an input with ie `epsInf 0.5` or `quad_nBeta 0` raises `ValueError`, as out-of-bounds values of other tags already do. Pass `validate_value_boundaries=False` to read such files anyway. (`misc_fixes_A` turns these errors into warnings.)

* [breaking] JDFTx IO Module Overhaul pt 2 - input tags, `JDFTXInfile` and `JDFTXStructure` by @benrich37 in [#320](https://github.com/materialsproject/pymatgen-core/pull/320)

  All of these are in `pymatgen.io.jdftx`.

  Removed:

  - `generic_tags.InitMagMomTag`. `initial-magnetic-moments` is now a `TagContainer`, so its value is a dict (`{"species-values": [{"species-id": "Fe", "values": [...]}, ...]}`) instead of a string.

  Changed `JDFTXInfile` values (old forms that still work are noted):

  - `density-of-states` is a list of single-key dicts in order (`[{"Etol": 1e-6}, {"Complete": True}, {"Total": True}, {"Orbital": {...}}]`) instead of a dict. The old dict form (including old serialized `JDFTXInfile`s) is still accepted and read in dict order.
  - `elec-n-bands` is a dict (`{"n": 14}`, optionally with `"multiplier"`) instead of an int. Setting an int still works.
  - The fluid component `representation` subtag is a string (`"MuEps"`, `"Pomega"` or `"PsiAlpha"`).
  - Int/float types now follow JDFTx. `ion` `moveScale` is now a float, and ion lines are written with it (`1.0` instead of `1`). `pcm-params` `lMax` and `ionic-dynamics` `chainLengthT`/`chainLengthP` are now ints. Files with the old forms still read.
  - `fluid-site-params` is written and read in JDFTx's syntax (`fluid-site-params <component> <siteName> <key> <value> ...`). The old pymatgen form (`component H2O siteName O ...`), which JDFTx doesn't accept, now raises. The dict keys are unchanged.
  - `thermostat-velocity` and `barostat-velocity` are `{"v": [...]}` with any number of values, instead of `{"v1": ..., "v2": ..., ...}`. Setting the old form still works.

  Changed `JDFTXInfile` behavior:

  - Reading an input with an out-of-bounds value (`from_file`, `from_str`, `from_dict`, `read_line`) gives a warning instead of raising `ValueError`. The value is kept, and left out when the input is written. The check now also covers the new bounds (ie `epsBulk 1`, `rhoMin 0`). For the error, call `validate_boundaries()` on the result. Pass `validate_value_boundaries=False` to skip the check.
  - `include` splices the included file in place instead of updating the main file with it. A non-repeatable tag set in both files raises `ValueError`, and so does a cyclic include. A missing include file gives a warning instead of raising.
  - `hyb-HSE06` is accepted with a `JDFTXOptionWarning` instead of being rejected.
  - `TagContainer.write` writes subtags in definition order, so written lines can differ in subtag order from before.
  - Structural tags are written with 15 decimals (was 12).
  - `jif1 + jif2` validates its result, and `copy()` is now a deep copy instead of shallow.

  Changed `JDFTXStructure` and structures built from inputs:

  - Velocities are Cartesian Å/fs (they were kept as given in the `ion` line). Serialized `JDFTXStructure` dicts made before this change hold velocities as given in the `ion` line, so `from_dict` leaves them out of such a dict (as it did before) and now warns about it. Re-create them from the original files to keep the velocities.
  - Named lattices (`lattice Cubic|Tetragonal|Orthorhombic|Hexagonal|Rhombohedral|Monoclinic|Triclinic ...`) are converted from bohr to Å (the lengths were used as Å), `latt-scale` is applied to them, and they are oriented like JDFTx (first vector along x). Lattice matrices and Cartesian coordinates from such inputs change.
  - Constraints in `ion` lines are read (they were dropped) and kept, with velocities, as site properties of the structure when they form regular arrays (ie constraints on only some ions stay attributes of the `JDFTXStructure`). Constraint vectors are Cartesian. Pass `fill_site_properties=False` to leave these site properties out.
  - Structures built from inputs get a `movescale` site property next to `selective_dynamics` (also with `fill_site_properties=False`), and `JDFTXStructure.selective_dynamics` is a list of per-direction booleans (`[[True, True, True], ...]`) instead of one 0/1 value per site.
  - Selective dynamics that fix only some directions of a site (ie `[True, True, False]` from a POSCAR slab) raise `NotImplementedError` in `JDFTXStructure` and `JDFTXInfile.from_structure` (such sites were frozen without a warning). Pass `selective_dynamics` or `movescale` that fix or free each site entirely; a `Linear` or `Planar` constraint (`constraint_types`/`constraint_vectors`) can limit the directions a free site moves in.
  - A negative `moveScale` raises `ValueError` (JDFTx rejects it too).
  - `JDFTXStructure` keeps the site properties of the structure it is given (it kept only `selective_dynamics`).
  - `sort_structure=True` sorts the sites into JDFTx's order (grouped by species name, in the order the species first appear) instead of by electronegativity, so the site order it gives changes (ie `O`, `H`, `O` gives `O`, `O`, `H`, was `H`, `O`, `O`). Each site's `moveScale`, velocity and constraint now move with it (they stayed in the unsorted order). For the old order, sort the structure with `get_sorted_structure()` yourself instead of passing `sort_structure=True`.
  - `ion` species names that aren't element symbols (ie `Fe1`, or `fe`) now parse, and structures get a `jdftx_species` site property when a name isn't its element symbol.
  - Lattices built from input files are C-ordered, so Cartesian coordinates can differ from before in the last digit.

  Changed stored data:

  - Code that queries stored atomate2 task documents will see `calc_inputs.jdftxinfile` `elec-n-bands` as `{"n": 14}` and `initial-magnetic-moments` as `{"species-values": [...]}`, and `selective_dynamics` and `movescale` on input structures.

* [breaking] JDFTx IO Module Overhaul pt 3 - remove `jminsettings` by @benrich37 in [#321](https://github.com/materialsproject/pymatgen-core/pull/321)

  All of these are in `pymatgen.io.jdftx`.

  Removed:

  - The `jminsettings` module (`JMinSettings`, `JMinSettingsElectronic`, `JMinSettingsFluid`, `JMinSettingsLattice`, `JMinSettingsIonic`) and the `jsettings_*` attributes of `JDFTXOutfile`/`JDFTXOutfileSlice`. They were always `None`. Read the minimizer settings from `outfile.infile["electronic-minimize"]` (or `"fluid-minimize"`, `"lattice-minimize"`, `"ionic-minimize"`).
  - With the attributes, the `jsettings_*` keys are gone from `as_dict()` of both classes, and `JDFTXOutfileSlice` no longer takes them as constructor arguments.

* [breaking] JDFTx IO Module Overhaul pt 4 - out file parsing bug fixes and speedups, and restart fidelity by @benrich37 in [#322](https://github.com/materialsproject/pymatgen-core/pull/322)

  All of these are in `pymatgen.io.jdftx`.

  Removed:

  - The `emin_flag` and `line_types` attributes of `JOutStructure`.

  Changed outputs:

  - `JDFTXOutfile.from_file`/`from_calc_dir`: `none_slice_on_error` defaults to `True` (was `None`, where only the last slice could raise), and slices that fail are dropped (`pop_none_slices=True`), so `slices` no longer holds `None`. Each dropped slice gives a warning, and a file in which no slice parses raises `ValueError`. Pass `none_slice_on_error=False` to make failures raise.
  - A command in the echoed input that can't be read, and a geometry step that can't be parsed, are skipped with a warning instead of making the out file fail to parse (a last step that is cut short is skipped without one).
  - Velocities are Cartesian Å/fs and constraint vectors Cartesian (both were kept as printed). `HyperPlane` constraint vectors are always a list with one vector per hyperplane, with one group name each (a single hyperplane gave a bare vector and no group name).
  - Forces printed in contravariant coordinates are converted as such, and forces in unrecognized coordinates give a warning and aren't stored.
  - Per-step structures have no all-None site properties (`velocities`, `constraint_types`, `constraint_vectors`, `group_names`), and `thermostat_velocity` is no longer in each step's `properties` (it is an attribute of the step and of the objects above it).
  - Out files without Lowdin blocks give every geometry step (they gave only the last).
  - eigStats printed as `unavailable` are `None`, and so are the dependent `homo_filling`/`lumo_filling`/`is_metal`. The `JDFTXOutfile` eigStats annotations are now `float | None` / `bool | None`.
  - `nbands` comes from the `nBands:` line. It is `None` with a warning if neither that nor `elec-n-bands` is present.
  - SCF runs have `eopt_type` "SCF".
  - `trajectory` (`JDFTXOutfile`, `JDFTXOutfileSlice`) and `JOutStructure.structure` are read-only properties, built on first use.

  Changed serialized outputs (`as_dict`):

  - `as_dict` of `JDFTXOutfile` and `JDFTXOutfileSlice` stores no trajectory (it was under `trajectory`). Use `.trajectory` after loading.
  - Code that queries stored atomate2 task documents will also see: no None-valued site properties (velocities, group names, constraints) and no `thermostat_velocity` frame property; and no `trajectory` in `parameters`.

* [breaking] JDFTx IO Module Overhaul pt 5 - Round-trip serialization of parsed outputs by @benrich37 in [#323](https://github.com/materialsproject/pymatgen-core/pull/323)

  All of these are in `pymatgen.io.jdftx`.

  **atomate2:** atomate2's JDFTx workflows need the atomate2 change (https://github.com/materialsproject/atomate2/pull/1659), which drops the top-level `@module`/`@class` keys from `CalculationOutput.parameters`. Without it, any flow that passes an atomate2 JDFTx job's output to a later job fails in pydantic validation. Reading stored task documents without decoding them still works.

  Changed serialized outputs (`as_dict`):

  - `JElStep`, `JElSteps`, `JOutStructures`, `JDFTXOutfileSlice` and `JDFTXOutfile` dicts have `@module`/`@class` and decode back to their classes with `MontyDecoder`/`loadfn`. Numpy arrays are monty array dicts.
  - `JOutStructure.as_dict()` is a `Structure` dict (`lattice`, `sites`, ...) plus the step data, instead of its internal attributes (`_lattice`, `_sites`, ...).
  - Complex vibrational frequencies are stored as `[real, imag]`.

  Changed outputs:

  - Lattices read from out-file steps are C-ordered, so Cartesian coordinates can differ from before in the last digit.

* [breaking] JDFTx IO Module Overhaul pt 6 - repeatable input tags by @benrich37 in [#324](https://github.com/materialsproject/pymatgen-core/pull/324)

  All of these are in `pymatgen.io.jdftx`.

  **atomate2:** two atomate2 tests index `["fluid-cation"]` as a dict and need the atomate2 change (https://github.com/materialsproject/atomate2/pull/1659), since the tag's value is now a list. atomate2's own code is not affected.

  Changed `JDFTXInfile` values:

  - `tau-core`, `fluid-cation`, `fluid-anion`, `dump-Eresolved-density`, `elec-ex-corr-compare` and `dump-fermi-density` can repeat, so their values are lists even for one line (`jif["fluid-cation"]` was a dict and is now `[dict]`). Setting a single value still works. `jif1 + jif2` now appends these instead of replacing them.

* [breaking] MatPESStaticSet: start Pr, Nd, Pm, Sm and Tb from their 4f spin moment by @TiigerChayaphol in [#334](https://github.com/materialsproject/pymatgen-core/pull/334)

  `MatPESStaticSet` and `MatPESRelaxSet` now start undecorated Pr, Nd, Pm, Sm and Tb sites at 2, 3, 4, 5 and 6 μB instead of 0.6 μB. To reproduce the previous inputs, pass `user_incar_settings={"MAGMOM": {"Pr": 0.6, "Nd": 0.6, "Pm": 0.6, "Sm": 0.6, "Tb": 0.6}}`.

### v2026.10.30

* [breaking] Default Structure.relax/calculate/calc_property to TensorNet-PES-MatPES-r2SCAN-2025.2 by @shyuep in [#260](https://github.com/materialsproject/pymatgen-core/pull/260)

  - `Structure.relax()`, `Structure.calculate()` and `Structure.calc_property()` now default to the r2SCAN foundation potential `TensorNet-PES-MatPES-r2SCAN-2025.2` instead of `TensorNet-MatPES-PBE-v2025.1-PES`. Energies, forces, stresses and relaxed geometries change accordingly; for example, r2SCAN-level energies are not on the PBE scale.
    - To get PBE-level results (e.g. for Materials Project compatibility), pass `calculator="TensorNet-PES-MatPES-PBE-2025.2"`.
  - The default `stress_weight` in `Structure.relax()` changes from `0.01` to `1 / 160.21766208` (GPa -> eV/A^3). Pass `stress_weight=0.01` explicitly to keep the old weighting on matgl < 4.0.2; newer matgl rejects it.
  - The `matcalc` and `mlp` extras now need `matgl>=3.0.0`, and the `matcalc` extra needs `matcalc>=0.5.0`.

### v2026.8.30

* [breaking] Do not record the identity as a rotation axis in PointGroupAnalyzer by @HiroYokoyama in [#134](https://github.com/materialsproject/pymatgen-core/pull/134)

  `sch_symbol` changes for molecules whose unique axis of inertia carries no
  rotation of its own but which have one perpendicular C2 axis: they were
  reported as `D2` and are now reported as `C2`. `get_symmetry_operations()`
  and `get_pointgroup()` are unaffected — they already returned the
  2-operation group. Code that compared `sch_symbol` against the previous
  (incorrect) value must be updated; nothing else is affected.

* [Breaking] Deprecate `Orbital.dx2` with `Orbital.dx2_y2` by @DanielYang59 in [#94](https://github.com/materialsproject/pymatgen-core/pull/94)

  `Orbital.dx2` is renamed to `Orbital.dx2_y2` (enum value `8` unchanged). To
  avoid breaking consumers of serialized data, this is a two-phase transition:

  - **Until 2027-08-17:** `Orbital.dx2` / `Orbital["dx2"]` still resolve (with a
    `DeprecationWarning`); `CompleteCohp.as_dict()` / `CompleteDos.as_dict()`
    still write the legacy `dx2` key; readers accept both `dx2` and `dx2_y2`.
  - **From 2027-08-17:** canonical `dx2_y2` is serialized and the legacy
    alias/read paths are removed.

  **Migration:** use `Orbital.dx2_y2` / `"dx2_y2"`; existing serialized data
  needs no conversion.

### v2026.8.13

- `Locpot`/`Elfcar` now store collinear spin-polarized data under `spin_up`/
  `spin_down` keys instead of `total`/`diff` (matching what VASP actually
  writes). Direct access via the legacy keys still works but emits a
  `DeprecationWarning`; code that iterates over `.data` (`keys()`/`items()`,
  `**data` unpacking, dict equality, or `as_dict()` serialization) now sees the
  new keys, and `write_file` emits the new block labels. `is_soc` is now
  detected from the `diff_x`/`diff_y`/`diff_z` keys instead of `len(data) >= 4`.
  See [#99](https://github.com/materialsproject/pymatgen-core/pull/99).

- `hkl_transformation` now uses the "first nonzero index positive" sign
  convention instead of "at most one negative index", so the returned hkl may
  differ between equivalent representations (e.g. `(1, -1, -2)` where
  `(-1, 1, 2)` was returned before). New `uvw_transformation` transforms
  direct-lattice `[uvw]` vectors using the same machinery. See
  [#114](https://github.com/materialsproject/pymatgen-core/pull/114).

### v2026.7.31

- `SpacegroupAnalyzer` R-centering handling changed: the conventional-to-primitive
  transformation matrix is now positive-determinant (spglib-style) and primitive
  rhombohedral cells may come out with a different (equivalent) orientation. See
  [#110](https://github.com/materialsproject/pymatgen-core/pull/110).

### v2026.7.27

- `get_symmetrically_distinct_miller_indices` no longer implicitly primitivizes
  trigonal cells (the new `cell` argument makes this explicit), and the
  representative index chosen for a symmetry-equivalent set may differ. See
  [#101](https://github.com/materialsproject/pymatgen-core/pull/101).
- Removed APIs whose deprecation deadlines fell in 2025:
  `StructureGraph`/`MoleculeGraph` `with_empty_graph`/`with_edges`/`with_local_env_strategy`,
  `BrunnerNN_reciprocal`/`BrunnerNN_relative`/`BrunnerNN_real`, `IStructure.ntypesp`,
  the CP2K aliases (`V_Hartree_Cube`, `MO_Cubes`, `E_Density_Cube`, `Xc_Functional`,
  `Kpoint_Set`, `Band_Structure`), JDFTx `to_dict()`, and `DictSet` (use
  `VaspInputSet`). See
  [#103](https://github.com/materialsproject/pymatgen-core/pull/103).

---

Older history (pre-`pymatgen-core` split) remains in the umbrella
[`pymatgen` compatibility docs](https://github.com/materialsproject/pymatgen/blob/main/docs/compatibility.md).
