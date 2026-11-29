# Changelog

All notable changes to cavsim2d are documented here. This project aims to
follow [Semantic Versioning](https://semver.org).

## [Unreleased]

## [0.2.0] - 2026-11-29

### Added
- `eigenmode_config['beta']`, the particle velocity v/c in the voltage integral
  `V = |∫ E_z exp(i w z / (beta c)) dz|`. It sets the accelerating voltage, R/Q,
  Eacc, the peak-field ratios and, for m ≥ 1, the transverse kick; the field and the
  frequency do not depend on it. Default 1 (ultra-relativistic), as before.
- `Profile.write_geo(path, parameters)` writes any model's meridian profile as a gmsh
  `.geo` script: lines, exact circular and elliptical arcs, splines with their poles,
  and the boundary names as `Physical Line` groups.
- Type hints on the public entry points: the cavity and beam-line constructors, the
  `Study` methods, and each analysis namespace's `run()`.
- A frequency-domain solver, `cav.fds`, for every azimuthal order. The pipe ends are
  ports carrying their TM and TE modes, and a sweep gives the impedance, admittance
  and scattering matrices (`Z`, `Y`, `S`) of the structure. With `beam=True` (any
  `beta`) it also gives the generalised matrices with the beam as a port (`Z_tilde`,
  `S_csc`, `S_tilde()`, `Y_tilde`) and the beam coupling impedance with matched
  ports, the field beyond the pipe ends included, so the impedance does not depend
  on the length of pipe modelled. The beam's own field is split off analytically,
  so no mesh line along the beam is needed. `cav.fds.reduce()` builds a reduced
  model, and `cav.fds.concatenate()` joins the reduced models of an `Assembly`'s
  elements through their port modes (`strategy='coupled'`; a repeated element is
  solved once). Every stage has resonances, with the pipe ends open (the eigenmode
  solver's `'mm'` modes) or terminated (loaded and external Q), and keeps its
  results in `<cavity>/fds/`. `cav.fds.impedance()` and `plot_impedance()` match
  the wakefield namespace's columns and arguments. Examples in
  `examples/frequency_domain/`, the formulation in the theory section.
- `component='real'` / `'imag'` on `cav.wakefield.plot_impedance()`, to plot the
  real or imaginary part.
- `cav.eigenmode.plot_modes(quantity)` and `cav.fds.plot_modes(quantity)`: each mode's
  R/Q (`'R/Q'`) or Q (`'Q'`) against its frequency, the same call on both, so the
  eigenmode solver's modes and a frequency-domain model's overlay. Trapped modes
  (infinite Q) are drawn at the top of the axes.
- `frequencies=` on `cav.fds.impedance()` and `plot_impedance()`: evaluates the reduced
  model on any grid, for example the frequencies of a wakefield run.
- `study.plot_sweep(x, qois, by=None)` plots figures of merit against a swept
  dimension of a `study.sweep(...)`, one line per value of a second swept dimension.
- A tutorial path in the documentation: twelve notebooks, from a first cavity to beam
  lines and shapes of your own, each building on the last. Each guide page now ends
  with its how-to guides; new pages for beam lines and a glossary; validation and
  background material have sections of their own.
- Results can be read by short name. A key may leave out its unit and its letter
  case, so `cav.eigenmode.qois['R/Q']`, `['freq']` and `['ff']` read `'R/Q [Ohm]'`,
  `'freq [MHz]'` and `'ff [%]'`. A few short forms are understood too: `'f'`,
  `'epk'` and `'bpk'` for Epk/Eacc and Bpk/Eacc, and the old attribute names
  (`'R_Q'`, `'k_cc'`). A unit, if given, must be the stored one, and a name that
  matches nothing raises a `KeyError` naming the closest keys. The same names work
  in `cav.wakefield.qois` (`['k_loss']`), the per-mode dicts, the tune record,
  `study.summary()`, `study.results()`, `plot_sweep()` and the `qois=` of the
  comparison plots. The rules are in `cavsim2d.utils.qoi_names`.
- `cav.eigenmode.qoi(name)` reads one value of any solved polarisation and mode,
  named as an objective is: `qoi('R/Q')`, `qoi('dipole:R/Q_t')`,
  `qoi('dipole:2:freq')` (modes counted from 1).
- `cav.eigenmode.uq_df` and `study.eigenmode.uq_df`: the statistics of a UQ run as
  a table, one row per objective, with the nominal value, `mean`, `std`, `skew`,
  `kurtosis` and, for a sampling method, the standard errors `se_mean` and
  `se_std`. `cav.wakefield.uq_df` and `study.wakefield.uq_df` hold a wakefield UQ
  run's. They read the saved results, so they work on a reopened project.
- The UQ plots write each mean and standard deviation in the bottom-right corner of
  every panel, one line per cavity in its colour, with the standard deviation to two
  significant figures and the mean to the same decimal place:
  `plot_fm_scatter(uq=True)`, `plot_fm_bar(uq=True)`, `plot_hom_scatter(uq=True)`,
  `plot_hom_bar(uq=True)`, `plot_power_scatter(uq=True)`,
  `plot_all_scatter(uq=True)` and `plot_uq_comparison()`. `show_stats=False` leaves
  the numbers out.

### Changed
- Comparisons across a study read tuned-first. `study.summary()`, `qois_fm()`,
  `study.eigenmode.qois_df`, `plot_dispersion()` and the study-level comparison and
  overlay plots (`plot_fm_scatter`, `plot_fm_bar`, `plot_impedance`, `plot_wake`,
  `plot_hom_scatter`, `plot_all_scatter`, ...) show each cavity's current tuned
  version in its place when that version has the results, labelled
  `'<name> (tuned)'`. A cavity whose tuned version has no results yet is shown
  untuned, with a warning. `tuned=False` compares every cavity untuned. Reads on a
  single cavity (`cav.eigenmode.qois`, ...) are unchanged.
- `cav.show_fields()` without `mode` shows the mode of interest, the mode
  `cav.eigenmode.qois` reports (a multicell cavity's pi-mode); it showed mode 0, the
  lowest mode of the passband.
- A custom model needs only `parameters`, `profile()` and `rebuild()`. `Cavity`
  provides `create()`, an empty `shape` and the `n_cells`/`beampipe` defaults, so
  a model no longer calls the private `_write_geometry_snapshot()`.
- The UQ config sample's note on `cell_type` said it picks the cells simplecell UQ
  perturbs; only a robust tune reads it. The eigenmode and wakefield paths read
  `cell` (default `'all'`: every cell type's copy of a variable varies separately).
- The UQ config sample no longer lists `distribution`, which nothing reads: the
  method sets the spread (uniform over +/- `delta` for a quadrature rule or LHS, a
  normal spread of standard deviation `delta` for `['normal', N]`). A config that
  sets `distribution` is warned that it is not read.
- An optimisation no longer draws a hypervolume plot at the end of a run. Its plots
  (`plot_pareto`, `plot_history`, `plot_pareto_history`, `plot_convergence`) use the
  house style and palette and label their axes like every other plot
  (`'monopole:Epk/Eacc []'` gets the label the eigenmode plots use), and their
  constrained layout no longer warns about `tight_layout`.
  `plot_axis_field()`, the eigenmode and tune `plot_convergence()` use the house
  style; the eigenmode one draws only the reported modes, numbered from 0.
- `Pillbox` takes `name=`.
- The documentation is reorganised for learning: getting started, tutorials, a user
  guide with how-to guides, background, validation and reference. The example
  notebooks that repeated one analysis on another shape are merged into three
  shape guides (spline, RF gun, reentrant), and those the tutorials replace are
  removed. The guide pages lead with running an analysis and reading its results.
- `EllipticalCavityFlatTop` writes its `geometry/geodata.geo` from its profile. Its
  own contour writer traced the shape a second time and then wrote nothing.
- The API reference is built with napoleon alone. numpydoc, which the documentation
  theme does not support, is no longer a docs dependency, and the docstrings now
  match their signatures (the build had 97 warnings).
- The README is rewritten for users: a link to the documentation at the top, what
  the toolkit does, the cavity shapes, installation and a short verified first
  simulation, with the reference material left to the documentation. Its code had
  fallen behind the API (`cav.plot('zl')`, `cav.plot_fields`,
  `cav.wakefield.plot_z`). The detail that was only in the README (objective names,
  the m ≥ 1 figures of merit, the RF-gun caveats) moved into the documentation.
  `pyproject.toml` lists the documentation and changelog URLs for PyPI.
- `study.summary()` shows every number of each cavity's mode of interest, the
  figures of merit first (frequency, R/Q, field flatness, G, G·R/Q, Epk/Eacc,
  Bpk/Eacc, kcc, Q, Rsh), and a sweep's swept values before them. It showed seven
  fixed columns, without field flatness or Q. `summary(['freq', 'R/Q', 'ff'])`
  picks columns. `study.results()` is now the same table and follows the same rule:
  it reads tuned-first like every other comparison across a study, and a cavity
  without results gets a row of NaN instead of no row. `results('wakefield')` is the
  wakefield table, and `plot_sweep()` takes `tuned=`.
- Modes of several polarisations are keyed `'<m>-<mode>'` everywhere, the azimuthal
  order first. `cav.eigenmode_qois_all_modes` keyed them `'<mode>-<m>'`, the reverse
  of `qois_df['mode_index']`, so `'1-0'` named a different mode in each. The per-mode
  UQ statistics are written to `uq_modes.json` and `table_modes.csv`/`.xlsx` in the
  new order. A `uq_all_modes.json` from an earlier run is still read, with its keys
  swapped.
- Each stage of a tune record (`cav.tune.qois`) also gives the frequency reached as
  `'freq [MHz]'`, the name the eigenmode results use, beside `'FREQ'`.
- The comparison plots' `qois=` and `plot_fm_distribution(qois=)` raise a `KeyError`
  naming the closest results for a name that matches nothing. They used to drop it
  without a word.

### Fixed
- A QoI-constrained tune (`qoi_targets`) of an `EllipticalCavityFlatTop` tuned a
  cavity without its flat sections. The Newton and `family_scan` built plain
  `EllipticalCavity` candidates from the cell vectors, which silently dropped the
  flat length `l` (about 25 MHz on an 800 MHz cell with a 20 mm flat). Candidates
  are now the cavity's own model. A flat top that asks for the staged per-cup R/Q
  tune, which was derived for elliptical cells, is tuned on the assembled cavity
  instead, with a warning.
- The mid-cell stage of a tune solved a cell made of the cavity's END halves. On a
  multicell cavity whose end cells differ from its mid cells (TESLA, for one),
  `Req` was tuned for the end cells' shape, and every other mid-cell variable
  (`A`, `L`, ...) moved nothing, so the tune failed. A mid-cell stage now solves
  the periodic mid cell. A one-cell cavity is built from its two end halves, so its
  mid-cell variables reached nothing either, and only `Req` could be tuned; a value
  now reaches the cell's halves. The nodes of a robust tune are solved in the same
  stage geometry; they kept the cavity's own beam pipes and end halves.
- A robust tune scaled each variable by `1 + delta` whatever the config said, so one
  `uq_config` meant millimetres in an eigenmode UQ and a fraction in a robust tune;
  on a one-cell cavity its perturbation reached nothing, so the spread came out
  0. Every UQ path now reads the spread through one function: `delta` is added to
  the variable unless `perturbation_mode` says `'mul'`. A magnitude given in
  `perturbation_mode` was ignored; giving it twice, differently, raises. The robust
  tune's per-node table is kept as `tuned/tune_info/uq_tune_nodes.csv`.
- Optimisation: candidates were solved only when the config had an
  `eigenmode_config`, so the documented minimal config solved nothing and ended in
  "none survived"; objectives on another polarisation (`'dipole:R/Q [Ohm]'`) were
  never solved either. A one-cell elliptical template resolved a bound such as `A`
  to `A_m`, which a one-cell cavity does not use, so every candidate was the
  template; a spline candidate lost the control-point variables it was spawned
  with. The history records each candidate's generation, which
  `plot_history(color_by_gen=True)` colours by.
- A `SplineCavity` or `RFGun` built with a `beampipe_length` could not be solved: the
  eigensolver passed the length back to a `profile()` that takes none.
- `house_style` switched notebook interactive mode off when it made a session's
  first figure, so later figures in the notebook did not display.
- The eigenmode `plot_convergence()` drew the solver's padding vectors as modes.
- Meshing through gmsh no longer fails where the process has no real
  stdout/stderr descriptor (`pythonw`, some embedded consoles); output is flushed
  before the C-level streams are silenced.
- The example scripts in `examples/` failed on their first line: they imported
  `cavsim2d.cavity.Cavities`, which no longer exists. They use the current API now,
  write to `examples/output/` (or `$CAVSIM2D_EXAMPLES_DIR`) instead of a hard-coded
  home folder, and the wakefield example finds ABCI the way the library does.
- The documentation examples that ran with a 50 m wake instead of the stated
  length (`advanced/wakefield_uq`, `custom_geometry/cone_cavity`,
  `wakefield/multicell_uq`, `wakefield/parameter_sweep`) are re-executed. The cone
  example's wakefield step now analyses the tuned cone it has just designed.
- Executed notebooks no longer show local file paths in their warning output.
- Documentation errors a reader would hit:
  - `cav.run_eigenmode(eigenmode_config=...)` in the eigenmode guide raised
    `TypeError`; it is `cav.eigenmode.run(...)`. The multipacting guide called
    `set_xrange`, which does not exist; it is `set_emission_points`. Guide snippets
    used names they never defined (`pp`, `cavs`, `op_points`, `np`).
  - The quickstart and the eigenmode guide called `show_fields(mode=1)` the
    fundamental. `show_fields` counts modes from 0, so that drew the second mode;
    the accelerating pi-mode of the 9-cell example is `mode=8`. A new "Mode
    numbering" section in Concepts states which settings count from 1
    (`mode_of_interest`, objective names) and which from 0.
  - The RF gun's dimensions are in metres and its angles in radians; the geometry
    and configuration pages said every length is in millimetres. The flat-top
    cavity takes an eighth parameter, the flat length `l`, which the geometry page
    left out. Concepts called UQ `delta` relative; it is added to the parameter.
  - `examples/advanced/eigenmode_uq` described its spreads as 2 % while they were
    0.02 mm on the spline and 20 mm (a third of the radius) on the gun. Both are
    now a uniform spread of +/- 0.5 mm, in each model's own unit, and the gun's
    tolerance is on `L3`, which sets its frequency, instead of `R6`, which hardly
    moves it.
  - `examples/eigenmode/elliptical_tesla` described a single cell while solving the
    9-cell cavity, printed `<bound method ...>` instead of a table and showed a stale
    config; it is corrected and re-executed in order.
    `examples/wakefield/impedance` stored an error, and
    `examples/beamline/beam_line_assembly` had never been executed; both are
    re-executed. Smaller wording errors are fixed in four more examples.
  - `examples/frequency_domain/cavity_impedance_abci` was listed in two sections;
    it stays in Frequency domain. The configuration reference gains the
    frequency-domain settings.
- `study.plot_cavities_contour()` and `study.plot_cavities_contour_dimension()` raised
  `IndexError`, and `cav.plot('geometry', mid_cell=True)` (or `end_cell_left`,
  `end_cell_right`) and the elliptical `cav.inspect()` widget drew nothing: they
  called a gmsh writer that only draws when it writes a file. All of them draw the
  model's profile now; the dimension plot marks the ellipse half-axes of each
  half-cell, and both study plots take `show=` and return their axes.
- `study.eigenmode.plot_fm_scatter()` left field flatness out of its default
  panels, and `plot_fm_scatter(qois=['ff'])` raised "None of the specified qois are
  present", although every cavity has it: both read a table without it.
- `Study.load()` left the study's own result dicts (`study.eigenmode_qois`,
  `study.uq_fm_results`, `study.wakefield_qois`, ...) empty, so anything reading
  them on a reopened project found nothing, the UQ comparison plots among them.
  They are filled from the saved results.
- A reopened cavity whose dimensions had been given as integers warned that its
  results were computed for a different geometry: `Study.load()` reads the
  dimensions back as floats, which hash differently. A stamp now also matches when
  the geometry it records is equal in value.
- `study['name']` for a name the study does not have printed `{key}` and returned
  `None`, so the error surfaced later as an `AttributeError`. It raises a `KeyError`
  naming the study's cavities.
- `Cavity.get_power()` read the deprecated `cav.R_Q` and so warned about itself.
- A multicell `Pillbox` with no drift between its cells (`S=0`) killed the Python
  process with an access violation inside OCC: the drift became a segment of zero
  length. A profile now drops a segment that goes nowhere, so butted cells mesh as
  the docstring always said, sharing an infinitely thin wall, and their passband is
  the limit of a vanishing drift. The same fix makes `Ri=0` a closed pillbox, whose
  TM010 frequency matches 2.405 c / (2 pi R).
- The wakefield UQ how-to guides (`advanced/wakefield_uq`, `wakefield/multicell_uq`)
  labelled the peak impedances in Ohm; ABCI gives them in kOhm (kOhm/m
  transverse). They now read the statistics from `cav.wakefield.uq_df`.

### Deprecated
- `study.qois_fm()`: use `study.summary()`, which holds every figure of merit.

### Removed
- `study.wakefield.plot_power_bar()` and `study.plot_power_comparison()`. They read
  results nothing produces and always raised; `study.wakefield.plot_power_scatter()`
  is the power comparison.
- The unused legacy multicell code: `NGSolveMEVP.cavity_multicell` and
  `write_geometry_multicell`, the gmsh writer `write_cavity_geometry_cli_multicell`,
  `pyTuner.uq_tuner` and three helpers with no callers, and the `shape_multicell`
  encoding (`Cavity.shape_multicell`, `Cavity.to_multicell()`,
  `Study.shape_space_multicell`, `utils.shapes.to_multicell`), which nothing read.
  `half_cells()` is the multicell representation.
- The leftover Jupyter Book configuration (`docs/myst.yml`, `docs/intro.md`); the
  documentation is built with Sphinx.
- The second contour tracers: `cavsim2d.geometry.plotting`
  (`write_cavity_geometry_cli_wo_gmsh`, `plot_pillbox_geometry`) and the gmsh writers
  `write_cavity_geometry_cli` and `write_cavity_geometry_cli_flattop`. Geometry plots
  draw the model's profile. `cavsim2d.utils.shared_functions` no longer re-exports
  them.

## [0.1.1] - 2026-10-22

### Fixed
- Tuning no longer overwrites the cavity's own eigenmode results. The secant tuner
  probed the cavity itself, so every probe solve rewrote
  `<cav>/eigenmode/monopole/qois.json`; after `cav.tune.run()` the cavity's results
  were the last probe's four-key dict at the tuned frequency. The probes now run on
  a copy in a scratch folder, and the cavity's parameters are never changed (a QoI,
  family or staged tune used to leave the tuned values on it).
- An eigenmode (or wakefield) run on `cav.tuned`, including the one
  `study.run_tune(eigenmode_config=...)` starts, no longer writes the tuned
  geometry's results into the parent cavity's folder. Every model's `create()`
  rebuilt the folder from the parent's name; only elliptical cavities with a `.geo`
  escaped. The tuned cavity's folder is now pinned to `<cav>/tuned/`.
- `study.run_wakefield()` and the optimiser's wakefield runs use the bunch length,
  wake length and mesh ratios they are given. Both nested hard-coded copies (25 mm,
  50 m, 0.1) where the ABCI deck writer reads them first.
- Documented second spellings reach the solver: `freq` (tune), `tolerance` (tune,
  the tuner reads `tol`), `nmodes` (eigenmode) and `no_of_generations`
  (optimisation). A default for the real key used to shadow them.
- `cav.eigenmode.run()`, `cav.wakefield.run()`, `cav.tune.run()` and
  `cav.multipacting.run()` check their config like the study-level runs: an unknown
  key warns (with a suggestion) instead of being ignored. `overwrite=True` is now
  the same as `force=True`.
- `cav.eigenmode_qois`, `cav.wakefield_qois` and `cav.tune_results` always match
  `cav.eigenmode.qois`, `cav.wakefield.qois` and `cav.tune.qois`, whichever way the
  run was started. `cav.wakefield_qois` now means the main run's loss and kick
  factors, as `study.wakefield_qois` does; the operating-point table is
  `cav.wakefield_qois_op`.
- Eigenmode UQ and wakefield UQ no longer share `<cav>/uq/`. Each overwrote the
  other's `uq.json`, and an eigenmode rerun deleted the wakefield UQ. Wakefield UQ
  is in `<cav>/wakefield/uq/`.
- `cav.save(folder, overwrite=True)` and `Study(folder, overwrite=True)` only
  replace a folder cavsim2d created; anything else raises instead of being deleted.
- `cav.tune.config` is no longer always empty after a tune.
- Without a workspace, `cav.eigenmode.qois` (and the wakefield and tune ones)
  return an empty dict instead of raising `TypeError`.
- `EllipticalCavity.set_mid_cell()` / `set_end_cell_left()` / `set_end_cell_right()`
  change the solved geometry; they used to update only `cav.shape`.
- `Study(folder, cavities_list=...)` works and puts the cavities in the study
  folder. Two cavities with one name in a study raise instead of sharing a folder.
  `study.add_cavity([...])` without names no longer raises.
- `Study.load(project_dir)` finds the cavities `Study(project_dir)` created in
  `<project_dir>/cavities/`.
- Flat-top, RF gun and spline cavities write `geometry/model.json`, so
  `Study.load` rebuilds them.
- Chaining (`chain`, `spacing`) and `beampipe_length` survive every rebuild: the
  tuned cavity of a module, its UQ and sweep variants and a module reloaded by
  `Study.load` used to come back as a single cavity. Elliptical UQ and sweep
  variants also keep the cavity's dielectric regions (they were vacuum copies).
- The `.geo` expression evaluator no longer uses `ast.Num`, removed in Python 3.14.
- `rerun=False` reuses only results computed for the cavity's current geometry and
  recomputes the rest; for wakefield it no longer reruns a transverse-only result,
  and for tuning it no longer re-tunes.
- Warnings that only showed after `set_verbose(True)` now always show, as
  `cavsim2d.CavsimWarning`: a skipped UQ step, a staged tune that missed its
  tolerance, a plot with no results to draw, and about 30 more.
- `cav.b`, which held Bpk/Eacc after the eigenmode results were read, no longer
  overwrites the semi-axis `b` of an elliptical cell, and `study.summary()` no
  longer reports that semi-axis as Bpk/Eacc for a cavity without results.
- `cav.set_n_cells()`, `cav.set_beampipe()` and `cav.set_parameterisation()` work on
  every model. They raised `KeyError` on a pillbox, spline or gun, so a tuned
  pillbox could not be solved with `eigenmode_config={'n_cells': ...}`.
- A multipacting emission range with no wall point in it raises `ValueError`. It
  used to call `exit()`, which ended the Python session.
- `study.optimisation.cavities` returns the evaluated candidates as a study. It was
  always `None`.
- Family scans, the QoI-constrained tune, the staged tune and multicell UQ tuning
  remove their scratch folders. Each left a folder with a mesh and fields in the
  system temp directory.
- `Study(folder)` raises when it cannot create its folder. It printed the error
  and carried on, so the first run failed instead.
- A resumed optimisation warns when it cannot read its saved convergence state, and
  a run warns when it cannot write its tune record, its convergence history or
  `geometry/model.json`. A reloaded mesh that cannot be curved warns that its
  elements stay straight. These were silently ignored.

### Added
- Folder integrity. Every analysis writes `geometry_stamp.json` beside its results.
  Before a run replaces anything it asks once, naming what it overwrites and any
  results computed for a different geometry (a changed cavity, or another cavity
  given the same name), which it deletes on yes so a folder never holds results
  for two geometries. Study-level runs and a fresh optimisation over a previous one
  ask too. `force=True` answers yes; without a terminal, a run that would leave two
  geometries in a folder raises instead. Reading results computed for another
  geometry warns.
- `cav.<solver>.config_sample` on every solver and study namespace, also spelled
  `cfg_sample`, `sample_config` and `sample_cfg`, and callable.
  `cav.config_sample(kind)` / `study.config_sample(kind)` take `'uq'` and
  `'optimisation'` too, and a study needs no cavity for it. The `uq` sample is now
  a valid config, and an unknown kind raises.
- `cav.run_tune()`, which the tuning guide already used.
- The packages NGSolve's interactive viewer needs (`anywidget`,
  `webgui_jupyter_widgets`, `ipywidgets`) are core dependencies, so
  `cav.show_fields()` renders in a notebook after a plain `pip install cavsim2d`.
  Outside a notebook the `show_*` views draw the matplotlib view and warn why.
- `solve_tuned` in the tune config: after tuning, run the eigenmode analysis on the
  tuned cavity with `eigenmode_config`.
- A run on a cavity that has a tuned version says, once per session, that its
  results go to the untuned cavity's folder, and how to solve the tuned one.
- A displayed config sample notes beside each key what it does, its unit and what
  `None` stands for. The display is valid Python to paste into a script.
- A units table in the configuration reference.
- `cavsim2d.CavsimWarning`, the category of every warning cavsim2d gives.

### Changed
- The default tune config uses `cell_type` and resolves unset values per cavity:
  `freqs` to c/(4L) (with a warning) and `cell_type` to the mid-cell `Req` (plus the
  end-cell `L` on a multi-cell elliptical cavity), the same defaults as
  `study.run_tune`. It used to tune `A` to 1300 MHz.
- The `jupyter` extra installs JupyterLab and a kernel.
- `cav.eigenmode.run()`, `cav.wakefield.run()`, `cav.tune.run()` and
  `study.optimisation.run()` return their namespace, so calls chain:
  `cav.eigenmode.run(cfg).qois`. `cav.run_eigenmode()` and `study.run_eigenmode()`
  return the eigenmode namespace instead of `True`, `False` or `None`; the same
  holds for wakefield.
- `study.run_tune(eigenmode_config=...)` no longer solves the tuned cavities by
  itself. `eigenmode_config` sets the mesh of the tuning solves, as in
  `cav.tune.run()`; pass `solve_tuned=True` to solve them too.
- `study.tuned` leaves out a tuned version computed for an earlier geometry of its
  cavity.
- UQ-averaged tuning of a multicell sweep raises `NotImplementedError` instead of
  quietly running a deterministic tune.
- A legacy `parameters` + `cell_types` tune config with several entries warns that
  only the first is tuned.
- The keys a config accepts are those of its default plus a short list of extras,
  so a new default can no longer be rejected as a typo.
- The multipacting sweep's progress lines print with `set_verbose(True)`; the
  progress bar is unchanged.
- Code moved to smaller modules: each solver namespace has its own module under
  `cavsim2d.solvers`, the study's comparison plots and tables are in
  `cavsim2d.study_plotting`, and a cavity's plots and ABCI deck are in
  `cavsim2d.models.cavity_plotting` and `cavsim2d.models.abci_deck`. Imports from
  the old places keep working.
- Library modules import names explicitly instead of with `import *`.
  `cavsim2d.utils.shared_functions` and `shared_classes` still re-export
  everything they did.

### Deprecated
- `cav.R_Q`, `cav.GR_Q`, `cav.G`, `cav.Q`, `cav.ff`, `cav.k_cc`, `cav.e`,
  `cav.Epk_Eacc` and `cav.Bpk_Eacc`: read `cav.eigenmode.qois[...]`. They read the
  results now, so they are never stale, and warn. `cav.freq` reads the eigenmode
  result too, falling back to the frequency a tune set.

### Removed
- The stale sample dicts in `cavsim2d.constants` (`EIGENMODE_CONFIG`, `UQ_CONFIG`,
  `WAKEFIELD_CONFIG`, `TUNE_CONFIG`) and the unused `cavsim2d/config_files/`.
- Code that nothing called, or that could not work: `Study.compare_power`,
  `set_cavities_field`, `linspace`, `lineTo`, `arcTo`, `arcTo2`,
  `plot_surface_fields`, `plot_uq_geometries` and `make_excel_summary`;
  `Cavity.calc_op_freq`, `load_shape_space`, `save_shape_space` and `get_uq_post`;
  `run_tune_s_multicell` and the multicell tuner behind it; `uq_parallel_tuner`;
  `ABCIDataExtraction`; `constants.OPERATING_POINTS`; about 500 lines of
  commented-out code.

## [0.1.0] - 2026-10-20

First release on PyPI.

### Added
- Slope triangles for convergence plots. `cav.plot_mesh_convergence()` draws the
  relative error of a `study_mesh_convergence` against DOFs, one curve per order,
  against an exact value or the finest solve. With `slopes=True` each curve gets a
  triangle labelled with its measured convergence rate.
  `cav.eigenmode.plot_convergence(slopes=...)` does the same for an adaptive run's
  error. A triangle is drawn only where the curve follows a power law (a straight
  line on log-log axes, R^2 >= 0.95), so a figure of merit whose error zig-zags
  between meshes gets none rather than a meaningless slope. Placement is automatic.
  The helper is `cavsim2d.utils.slope_triangles`.
- `cav.eigenmode.benchmark(variants, sweep, n_repeats)` times and scores
  eigenmode solver settings on a cavity. Each variant is a set of config overrides,
  and a sweep crosses it with a list of values. Every point is a complete
  simulation, repeated, and scored against a tightly converged reference on the
  same mesh. `cav.eigenmode.benchmark_table()` gives the time per simulation and
  the error of every frequency and figure of merit. `cav.eigenmode.plot_benchmark()`
  plots error against time. Re-running it after a solver change shows what the
  change bought and what it cost.
- Documentation: a Convergence, timing and accuracy section. It holds the two mesh
  convergence examples, moved from Eigenmode and re-run on the current solver, and a
  new example comparing solver settings by time per simulation and accuracy.
- Operating points take their bunch length as `'sigma [mm]'`: one value, or several
  under labels of your choice (`{'SR': 4.32, 'BS': 15.2}`). Each gets its own
  wakefield run, and the first is the primary one the plots and tables show. The
  old `sigma_SR [mm]`/`sigma_BS [mm]` keys are still read.
- Every impedance reconstructed from eigenmodes now warns that it is only as good
  as the beam-pipe/PML mode filtering behind it, and that the filtering is not
  perfect. `cav.eigenmode.plot_impedance(modes=...)` draws the reconstruction from
  every mode as a dashed line on the same axes, so the effect of the filter is
  visible (`show_unfiltered=False` turns it off).
- `boundary_conditions='port'` (or `'pp'`) terminates both beam pipes in waveguide
  ports, the exact modal impedance of the pipe, and reports the external Q as
  `'Q_ext []'`. It is selected like `'oo'` and its results land in
  `cav.eigenmode.qois_df` like any other run. Every polarisation is supported: the
  ports carry both TE and TM pipe modes of the right azimuthal order (`n_port_modes`
  of each, default 3), so a monopole TE mode radiates through TE01 and a dipole
  through TE11 and TM11. Below a cutoff the port is exact. Above one the solve is a
  single linearised pass, an estimate that also produces spurious resonances, and
  the run warns about every mode it affects. The port solver was previously a
  standalone, monopole-TM-only class nothing else called.
- `cav.eigenmode.classify_modes(other)` and the rewritten `stable_modes`: cavity mode
  or pipe/termination artefact, judged against a second solve with a longer pipe, by
  mutual nearest-neighbour frequency matching with a linewidth-scaled tolerance, and
  Q as a tie-breaker only. It returns the evidence behind each verdict.
- `U_frac_<region> []`: the share of each mode's stored electric energy in every
  material region, from the field. It identifies resonances of an absorber directly.
- `cav.eigenmode.plot_q_ext()`: external Q against frequency, picking the column the
  solve produced, with artefacts drawn hollow.
- Example: `Three ways to compute the external Q`
  (`docs/source/examples/eigenmode/external_q_methods.ipynb`) compares a PML, waveguide
  ports and a lossy absorber cone on the same cavity.
- Beam-line elements and assemblies. `Beampipe(R, L)` (a drift section, open by
  default), `Bellows(...)` (a corrugated section with analytically validated
  corner radii), `Taper(...)` (a conical transition between two bores, with
  optional rounded corners), and `BLA(...)` (a beam pipe with a lossy absorber
  ring set into its wall, leaving the bore clear) are devices in their own
  right, and any devices concatenate with `+` into an
  `Assembly` — itself a `Cavity`, so it meshes, solves, tunes, optimises and
  takes part in UQ like a single geometry. Joining drops the apertures at each
  junction, so an assembled cavity reproduces the monolithic one exactly;
  `Assembly.set_ends()` controls the two outer faces and overrides whatever the
  end elements declared. Assembly parameters are namespaced `'<label>:<name>'`.
- `Profile.then()`, the geometric concatenation primitive: joins two meridians,
  optionally inserting a drift, and carries each profile's material regions with
  it. A junction whose apertures differ is built as an abrupt radial step and
  reported: `Assembly.check_continuity()` warns once at construction with each
  junction's axial position, radii and step size (and returns them as data), so
  an accidental change of bore is visible without being refused.
  `allow_steps=True` silences it.
- `cav.plot('geometry')` now shades the cavity's material regions, so a beam
  line absorber, a ceramic window or a liner appears in the drawing instead of
  being invisible. `regions=False` suppresses it.
- `Assembly.shade_elements(ax)` shades each element's axial extent behind an
  existing plot, colouring by element kind so two cavities match and a rule marks
  every boundary; `Assembly.element_spans()` returns the same extents as data.
  Band hues are a fixed order (`BAND_COLORS`, from the house palette) chosen by
  maximising the worst OKLab Delta E between *composited* bands under normal and
  simulated colour vision — taking the palette in its natural order left the worst
  pair indistinguishable. Bands are labelled in place by default, since a wash
  that light cannot carry identity by colour alone.
- `cav.plot_axis_field(mode=...)` draws the **signed** on-axis field of any
  solved mode (`cav.axis_field_profile(mode)` returns it as arrays). The cached
  `Ez_0_abs.csv` holds `|Ez|` for the mode of interest only, which cannot show
  how the parts of a multi-cavity line are phased; this can, and it handles the
  complex fields a lossy solve produces.
- Shared corner-rounding helpers (`inscribed_corner`, `corner_offset`,
  `emit_rounded_wall`) in `cavsim2d.geometry.tangency`, used by both the bellows
  convolutions and the taper transitions.
- Higher-order-mode (m-pole) eigenmode API: `eigenmode_config['polarisation']`
  (dipole/quadrupole/… by name or azimuthal number) with per-polarisation
  result folders (`eigenmode/monopole/`, `eigenmode/dipole/`, …) and
  per-polarisation rerun semantics.
- Configurable wall material for eigenmode QOIs: `conductivity` (normal
  conductor, default copper) or `surface_resistance` (fixed Rs, e.g. SRF).
- `MROT` key for wakefield configs (accepts names; `polarisation` kept as a
  deprecated alias) to disambiguate from the eigenmode `polarisation` key.
- `WakefieldSolver` result accessors: `wake_z` / `wake_t` DataFrames and
  `plot_z()` / `plot_t()`.
- Config validation: unknown keys raise a `UserWarning` with a "did you mean"
  suggestion; type/range checks (`processes`, `delta`/`variables` lengths, …)
  raise clear `ValueError`s.
- Runnable example scripts under `examples/` (one per feature) that write
  results and plots to disk.
- Example: `Convergence of every figure of merit`
  (`docs/source/examples/eigenmode/convergence_qois.ipynb`). Sweeps the element
  size and the polynomial order independently and measures every monopole and
  dipole figure of merit against a fine reference, so the integral quantities
  (longitudinal and transverse `R/Q`, `G`, `kcc`, `ff`, the frequency) can be seen
  converging cleanly while the peak-field ratios, which are maxima rather than
  integrals, do not converge at all at low order. This is the check that would have
  caught the peak-field sampling defect.
- Friendly `__repr__` for `Cavity` and `Cavities`.
- Portable `pytest` suite under `tests/`; a `pyproject.toml`-based install.

### Fixed
- A clean `pip install cavsim2d` now imports. IPython and ipywidgets, the optional
  `[jupyter]` extra, were imported in module headers; they are now imported only by
  the two notebook methods that use them (`inspect`, `plot_animate_wakefield`).
  `distutils`, removed from the standard library in Python 3.12, was imported for
  two dead SLANS helpers, which are deleted. Optimisation needed jinja2 (pandas'
  Styler writes the Pareto table) without declaring it. CI now installs only the
  package and its `[dev]` extra, so a missing runtime dependency fails the build.
- Tests ran on numpy 1.x only: two called `ndarray.ptp()`, removed in numpy 2.
  The stationary-corner test assumed netgen fails there; netgen 6.2.2608 curves it.
- Multipacting collision surface. The wall vertices were sorted by z and joined in
  that order, which is the wall only while z increases along it. A pillbox's
  right-hand plate, a re-entrant iris and an RF gun's funnel were joined out of order
  into segments crossing the vacuum (up to 80 mm on a pillbox, 400 mm on the gun),
  and 17-30 % of their wall normals pointed into the metal, so secondaries were
  launched into the wall. The wall is now walked along its boundary elements, with
  the vacuum on its right, and segments join contour neighbours only. Monotone walls
  (a TESLA cell) are unchanged; the re-entrant, pillbox and RF gun results change.
  In the examples the re-entrant counter keeps its onset (about 47 MV/m) and rises
  about 15 %; the RF gun, which showed none up to 50 MV/m, now starts near 47 MV/m.
- Multicell UQ with a `tune_config` crashed with a Windows access violation after about
  100 half-cells in each process (18 min into the docs example, however many workers).
  The per-half-cell tune meshed each quarter cell as `.geo` -> gmsh -> STEP file ->
  netgen, and a few hundred of those in one process corrupted the heap. Where it
  showed was set by the process's history, not by any one geometry. The quarter cell
  is now built as a `Profile` (`geometry.contours.quarter_cell_profile`) and meshed
  natively, like every other cavity: the same frequency to about 1e-6 MHz, and the
  3,472-geometry sequence that crashed the old path at geometry 233 runs clean. A
  half-cell with no tangent line is now reported as degenerate instead of solved.
- Tuning ignored `tune_config['eigenmode_config']['mesh_config']`. Every secant step,
  and every UQ-tune quadrature node, ran on the solver's default mesh (h = 20 mm,
  p = 3), and the eigenmode run `Study.run_tune` does afterwards used the mesh asked
  for, so a cavity tuned to 1300 MHz on `{'h': 6, 'p': 2}` came out about 0.04 MHz off.
  The steps now use the caller's mesh. The stage keeps its own boundary conditions.
- Tuning could stall within 1e-3 MHz of the target and return nothing. The steps use
  the BDDC preconditioner, and PINVIT stops after 20 iterations whether or not it has
  converged, which leaves a few 1e-4 MHz of scatter that changes from call to call,
  larger than the default 1e-4 MHz tolerance. Within 100 tolerances of the target a
  step is now solved with the direct preconditioner. A tune that runs out of steps
  also says so, instead of failing silently.
- Flat-top cavities normalised `Eacc` to `2 * n_cells * L_m`, leaving out the flat, so
  `Eacc` was overstated and `Epk/Eacc`, `Bpk/Eacc` understated by the flat's share of
  the cell (about 10 % for a 20 mm flat on a 187 mm cell). Every model now declares
  `active_length()`, used by both the eigenmode normalisation and the RF power budget,
  which also moves the elliptical power budget onto the eigenmode convention
  (`2 * n_cells * L_m`, the published TESLA 1.0377 m).
- The flat-top model built beam pipes twice as long as the elliptical one (a stale
  `4 * L_m` default in the contour builder), so the two disagreed at zero flat length.
- ZL/ZT window objectives took the largest *peak* inside the window and reported 0
  when none lay inside, however large `|Z|` was there, so the objective jumped as a
  resonance crossed a window edge. They now take the maximum `|Z|` over the window.
- Physical constants came from three different CODATA vintages in 14 places; they now
  come from `cavsim2d.constants`, which takes them from `scipy.constants`.
- Five tests failed on a clean checkout (stale expectations after the 2 L_m beam pipe,
  the centred geometry plot and the `CircularWaveguide` rename; an `assert` used for
  user input; three nested imports without a rationale). All pass.
- Operating-point wakefield runs used the wrong bunch length. Each `SR`/`BS`
  sub-run was handed the main run's config unchanged, so ABCI ran every one at the
  main `bunch_length` (25 mm by default), both bunch lengths returned the same
  `k_loss`, and `P_HOM = (k_loss - k_FM) I0 e Nb` subtracted a fundamental-mode loss
  at the operating point's bunch length from a total loss at a different one. Each
  sub-run now runs at its own bunch length.
- `DDR_SIG`/`DDZ_SIG` were documented as the wakefield mesh control but never read:
  the ABCI mesh was 1.25 mm whatever the bunch, only 3.5 steps per sigma at
  4.32 mm. The step is now `DDR_SIG`/`DDZ_SIG` (default 0.1) times the bunch
  length, capped at 1.25 mm, so a bunch of 12.5 mm or longer meshes exactly as
  before. An explicit `mesh_config['DDR'/'DDZ']` still wins. Short-bunch runs are
  slower as a result: they are now resolved.
- Elliptical-cell tangency. The iris-to-equator wall was found by a
  four-unknown Newton solve whose equations divided by quantities that vanish for
  an exactly vertical wall (`a + A == L`), so that valid design raised
  `DegenerateGeometry`. The same solve could converge to the wrong common tangent,
  or to a non-tangent when the two ellipses overlap, and still report success,
  giving a broken contour with no error: 55 of 4000 random cells did. It is now
  one bracketed scalar equation (`geometry.wall_tangent`), which reproduces every
  reference cell to 1e-12 mm and flags overlapping ellipses as degenerate.
- m >= 1 figures of merit. The off-axis beam line was placed at half the smallest
  wall radius over all wall nodes, so any wall edge reaching the axis (an end cap
  closed with `'pec'`, a closed pillbox, a pipe with metal ends) put it at half the
  first mesh node's radius. `r0` then depended on the mesh, and `R/Q` for m >= 2
  (which scales as `r0**(2(m-1))`) meant nothing. Edges that reach the axis are
  now skipped. Separately, a non-elliptical cavity normalised its m >= 1 gradient
  by a 2 mm active length, inflating `Et` and deflating `Epk/Et` and `Bpk/Et`; it
  now uses the same length as the monopole.
- Field flatness came out 0 for any structure with cells shorter than about
  20 mm (C-band and above): the peak finder required peaks 20 mm wide. The width
  now scales with the cell, and L-band and larger cells are unchanged.
- An eigenmode run reported `n_modes + 2` modes. The eigensolver iterates on two
  extra vectors to speed up the rest, and those two are barely converged, but
  they went into every results table and could be picked as a mode of interest.
  Runs now report exactly `n_modes`; the solve itself is unchanged.
- `boundary_conditions='oe'`/`'eo'` (one open end, one electric wall) left the
  closed end magnetic, so it solved the same cavity as `'om'`/`'mo'`.
- RF power budget: `plot_power_scatter(uq=False)` always raised, because it
  computed the UQ variant unconditionally; the UQ variant itself raised on a
  missing `'skew'` key when `rf_config` gave no `Eacc`; and one branch stored the
  gradient in V/m where every reader expects MV/m. A leftover debug line that
  displayed "Dims: 2x3m, Area: 5m^2" is gone.
- `Study.plot_all_scatter` always raised `NameError` (it read an undefined `uq`),
  and four comparison scatter/bar plots redrew every cavity in each cavity's
  colour, so all points took the last colour while the legend kept the others.
  Studies with more than eight cavities no longer run out of colours there.
- Operating-point results were matched by substring, so an operating point whose
  name prefixes another's (`Z`, `Z_b_2024`) picked up the other's results, and
  reading them when `qois_op.json` was absent raised `NameError`.
- `utils.quadrature` called `error()` without importing it, so its error paths
  raised `NameError`; `normal_dist` returned `pi*sd*exp(...)` instead of the
  normalised density; `Cavity.calc_op_freq` computed `c/4 * L` instead of
  `c / (4 L)`.
- Peak surface fields (`Epk`, `Bpk`, and the `Epk/Eacc` / `Bpk/Eacc` ratios) were
  the maximum over the PEC boundary's mesh *vertices*. With order-p elements the
  field along a wall segment is a degree-p polynomial whose maximum generally
  falls between two vertices, so the reported peak was quantised to wherever the
  mesher put a node. In a single run that reads as a small error; under a geometry
  perturbation the mesh is regenerated and the node positions jump, giving
  `Epk/Eacc` about 1% of non-monotonic jitter that does *not* shrink with `h`.
  The wall is now sampled densely inside every boundary element (endpoints
  included), which restores smooth h-convergence and is also faster than the
  per-vertex point search it replaces. Sweeping a geometry variable, the
  quadratic fit to `Epk/Eacc` went from R² = 0.10 to R² = 0.9998.
- Cavities produced by `Cavity.spawn` (sweeps, UQ, optimisation) inherited the
  template's `plot_label`, so a six-point sweep drew six legend entries all
  reading "cavity". They are now labelled by their sweep/row key.
- `save_all_plots` wrote comparison figures with hardcoded `\` separators (so the
  path was wrong off Windows), mixed `PostProcessingData` and `PostprocessingData`
  inside the same function (one folder on Windows, two anywhere else), and created
  the leaf directory only when the whole tree was absent, so a half-existing tree
  raised. It now joins paths portably, uses one spelling, creates the tree with
  `makedirs`, and returns the path it wrote. It also refuses to write when the
  study's project directory resolves to the working directory -- a cavity with no
  workspace used to resolve it to `'.'`, so plotting dropped a
  `PostProcessingData/` tree wherever the interpreter was started.
- `plot_hom_scatter` / `plot_hom_bar` could not render a wakefield UQ run whose
  objectives are impedance windows. Without `operating_points` in the `uq_config`,
  `uq_hom_results` is flat (`{objective: {'expe', 'stdDev'}}`) rather than nested by
  operating point, and the UQ branch indexed the nested shape and looked the metric
  up in `LABELS`, which has no entry for an expanded window name. `op_points_list`
  is now optional: omit it with `uq=True` to get one panel per window, each cavity's
  mean with its +/-1 sigma error bar. Unknown labels fall back to the objective name
  instead of raising.
- A tune whose variable does not reach the geometry at all reported the same
  "target may be unreachable" message as one whose variable is merely too weak,
  and pointed at the geometry — sending you the wrong way. The two are now told
  apart by the width of the sampled frequency range, and the no-effect case names
  the usual cause: a shared parameter addressed through a per-cell slot (`Req` is
  one equator radius for the whole cavity and lives in the mid-cell slot, so
  `cell_type={'end-cell': 'Req'}` moves a value nothing reads).
- `cav.tune.plot_convergence()` returned a silent blank after a tune that resolved
  to a design family. A family is a parametric sweep over the split rather than an
  iterative search, so it has no iteration history to draw; the call now says so
  and points at `cav.tune.family`, instead of looking like a failure.
- `show_fields`, `show_mesh` and `show_geometry` with `plotter='matplotlib'`
  ended with an unconditional `plt.show()` and always drew on the current axes,
  so they could not be composed: under the inline backend the show displayed and
  closed the figure, and any later panel of a multi-panel figure landed on a dead
  canvas (plus a stray empty figure). They now take `ax=` and `show=` like the
  `plot_*` methods and return the axes.
- `wakefield_config['mesh_config']` (`DDR` / `DDZ`) never reached ABCI's field
  mesh: the deck writer pinned it at the default while `geo_to_abc` used the
  requested values for contour sampling and beam-pipe length, so sweeping the
  mesh changed the sampling but not the solve and a convergence check came back
  flat.
- Optimisation and UQ over an `Assembly` variable written as a bare element name
  (`'cav:A'`, the way bounds are normally written) silently evaluated the *same*
  geometry for every candidate: `spawn` matched row columns against the parameter
  dict, which holds the per-cell slots `'cav:A_m'`/`'cav:A_el'`/`'cav:A_er'`, so
  the column was dropped. Models now resolve a row column through `_row_slots`,
  which `Assembly` overrides to expand element variables the same way
  `set_tune_value` already did.

- **Monopole surface-loss integral** was mesh-dependent (it sampled `|H|` at
  nodes and wrapped the list in a constant `CF`), making Q/G/Rsh scale with the
  mesh. Now integrates the field over the PEC boundary; the geometric factor G
  is mesh-convergent (~268 Ω for copper).
- Direct-solver backend is no longer hardcoded to PARDISO (Windows-only); it
  falls back to `sparsecholesky` off Windows.
- Cross-platform wakefield launch: clear errors when `ABCI.exe`/`wine` is
  missing instead of a cryptic subprocess failure.
- Optimiser passed float offspring counts to `range()`; `abci_geometry.py` used
  `MROT_DICT` without importing it; the UQ comparison-bar plot raised on
  bookkeeping keys.

### Changed
- ABCI is no longer packaged. It is free to use but not open source, and KEK
  distributes it from <https://abci.kek.jp/abci.htm>. Download it there and set
  `CAVSIM2D_ABCI` to the executable, or to the folder that holds `ABCI.exe`. A
  source checkout's `cavsim2d/solvers/ABCI/ABCI.exe` is still used when the
  variable is unset. Without ABCI, a wakefield run stops with a message pointing
  to the KEK page.
- Packaging metadata: SPDX `license = "MIT"` with `license-files` (the license
  table and classifier were deprecated); the version is read from
  `cavsim2d.__version__`; `jinja2` and `joblib` are declared and the unused
  `psutil` is dropped. Three subpackages no longer overwrite their `__name__`
  with a leftover `CavityDesignHub` header.
- The eigenmode solver factorises with `sparsecholesky` by default, on every
  platform and on both the lossless (PINVIT) and the lossy/PML (Arnoldi) paths.
  The eigen matrices are symmetric on every path, and PARDISO, the previous
  Windows default, is about 60x slower on the blocks of vectors PINVIT works with.
  The eigenvalues are unchanged; a TESLA 9-cell solve at the default mesh drops
  from 8.9 s to under 2 s, and the lossy/PML path is 1.5 to 8.5x faster.
  `eigenmode_config['direct_solver']` now selects the backend for every
  factorisation of the solve; previously it reached only the gradient-kernel
  projector, and PINVIT's preconditioner always used NGSolve's build default.
- Eigenmode meshes are curved one order above the field order (`p + 1`, the order
  of the azimuthal H1 block). Curved only to `p`, the wall was the dominant error
  on the default mesh: at `h = 20` mm, `p = 3` the TESLA pi-mode came out 28 kHz
  low (2.1e-5). It is now 0.5 kHz low, for the same DOF count and no measurable
  cost. Results move by that amount, so a cavity tuned before this change lands
  about 28 kHz high when re-solved. The waveguide-port and driven solvers follow.
- The eigensolver stops when it has converged rather than after a fixed 20
  iterations. It measures every mode's relative residual and stops once all
  `n_modes` are below `eigenmode_config['pinvit_tol']` (default 1e-8: frequencies to
  about 1e-13, fields and figures of merit to about 3e-7).
  `pinvit_converge_modes` checks only the lowest few, and `pinvit_maxit` (default
  1000) is now a cap that warns when reached. A fixed count could not serve every
  cavity. A single cell converges in about 20 iterations. The two second-band modes
  a 9-cell reports by default were still 2e-3 off at 20.
- The eigensolver also stops when its residual stops falling. Round-off sets a floor
  under the residual: 1e-13 to 1e-10 on TESLA cells, but 1e-8 to 1e-6 where small
  elements sit near the axis, such as a pillbox with a 2.5 mm aperture or a thin
  dielectric tube at r = 2 mm. There the residual reached its floor in about 20
  iterations. The solve then ran on to the 1000-iteration cap and warned that the
  modes had not converged.
  - A residual that has not halved in 50 iterations now stops the solve. That
    window does not cut off genuine convergence: the slowest known case, a 9-cell
    with two extra vectors, needs 205 iterations and still converges.
  - A floor below 1e-5 is accepted silently; above it, the solve warns.
  - On the dielectric-tube pillbox the solve drops from 1000 iterations and 42 s to
    60 iterations and 2.9 s. Frequency, R/Q, Epk/Eacc and G stay within 1e-8 of the
    1000-iteration result, the scatter between two random starts.
  - The benchmark table gains a `stalled` column.
- PINVIT iterates on more extra vectors: by default twice `n_modes`, at least 2 and
  at most 30 and within a third of the mesh's free space, instead of always 2
  (`eigenmode_config['pinvit_padding']`). The
  highest requested modes converge at a rate set by the gap to the first eigenvalue
  outside the block. With two extra vectors that block ended inside the next
  passband, and the two second-band modes a 9-cell reports needed about 250
  iterations. Measured on TESLA at the default mesh:
  - 9-cell monopole: 8.9 s to 4.8 s;
  - 9-cell dipole: 9.0 s to 3.0 s;
  - 5-cell monopole: 3.1 s to 1.4 s;
  - single cell: 0.25 s to 0.29 s.

  A default 9-cell solve still takes longer than the 1.6 s it took before these
  changes, which left those two modes unconverged. `pinvit_converge_modes=n_cells`
  converges the passband alone in about 2.3 s, against 4.3 s for every mode.
- Tuning solves every secant step with the default direct preconditioner. The steps
  far from the target used BDDC, and a step landing near the target was solved again
  with direct. Now that the eigensolver runs to convergence, a BDDC step needs several
  times the iterations. A TESLA mid-cell tune to 1300 MHz is 1.4 to 1.9x faster without
  it (for example 2.3 s to 1.6 s at `h = 20` mm), and lands on the same `Req` to 1e-8 mm.
- The wall loss, and with it Q, G and Rsh, is integrated from the exact wall trace of
  the solved magnetic field. It used to be projected onto a continuous field first.
  The projection averaged the element-wise field between neighbours and added a
  mesh-dependent error of its own. G zig-zagged in sign from one mesh to the next
  instead of converging steadily, and was 5 to 100x less accurate on the same mesh
  (TESLA 2-cell). The closed-pillbox Q now matches the analytic value to 1.7e-8 at
  `h = 40` mm, `p = 5` (9.2e-8 before).
- Field figures of merit repeat between identical runs. Every eigenvector carried
  a small, run-dependent gradient-kernel component (about 2e-7) that the frequency
  cannot see, so R/Q, Epk, Bpk, G and ff repeated only to about 1e-5. The
  component is now projected out, and R/Q repeats to 1e-11. This matters for
  uncertainty and sensitivity studies, where that run-to-run noise was noise in the
  result.
- The examples are reordered so each one builds only on what came before:
  Eigenmode, Studies, Wakefield, Tuning, Multipacting, Optimisation, Beam lines,
  Custom geometry, then uncertainty quantification. The two multicell UQ studies
  move to the UQ section, the open-boundary impedance example to the end of
  Wakefield (it compares against it), the module chain to Beam lines, and the
  field-flatness explanation ahead of the whole-cavity optimisation that relies
  on it.
- The sensitivity-analysis surrogate is now ridge-regularised (`RidgeCV`) rather
  than plain least squares. A degree-2 expansion over the 19 independent inputs of
  a welded 9-cell cavity has 210 coefficients against a few hundred samples, so the
  unpenalised fit reported a flattering in-sample R² alongside a *negative*
  cross-validated one, and the Sobol indices inherited that noise. The penalty is
  chosen by cross-validation, so a figure of merit the polynomial represents exactly
  drives it to zero and fits as before. `surrogate_quality()` gains `alpha`,
  `samples_per_term` and `undersampled` columns, and the parity plot says when a
  poor fit is a sample-count limit.
- `plot_sobol_indices(sort_by=...)` orders the x-axis: `None` (default) keeps the
  sampling order, `'variable'` groups by variable stem (every `Req` before every
  `Ri`, with a rule at each group boundary), and `'S1'`/`'ST'` rank by influence.
  `group=True` remains as the old spelling of `sort_by='variable'`.
- Documentation: the example pages within each category are ordered from the
  simplest to the most involved, the left navigation lists one entry per page
  (section headings no longer flatten into it) and its section captions are
  styled as dividers, notebook result tables pick up the theme's table styling,
  and emphasis is carried by wording rather than bold.
- The wakefield and eigenmode UQ examples draw a mean and its spread as a scatter
  point with an error bar rather than as a bar with `yerr`.
- `CircularWaveguide` is renamed `Beampipe` and its end faces are now `'pmc'`
  (open) by default, so the element composes and the eigenmode
  `boundary_conditions` can steer it. `CircularWaveguide` remains as a
  deprecated alias that keeps the old PEC-closed behaviour.
- Removed/guarded broken legacy API entry points (`Cavities.run_abci`,
  `run_multipacting`, `check_uq_config`, `Cavity.sweep`, multicell UQ) — they
  now raise clear errors instead of failing cryptically.
- Packaging moved to `pyproject.toml`; license metadata corrected to MIT.
- README rewritten around the current API, with a cavity-type capability matrix.

### Known issues
- Waveguide ports (`boundary_conditions='port'`) are exact below the beam-pipe
  cutoff. Above it the solve is a single linearised pass that can produce
  spurious resonances, and the run warns on every such mode.
- Eigenmode impedance above the beam-pipe cutoff includes beam-pipe and
  absorbing-layer modes. `stable_modes()` filters them imperfectly, so treat
  |Z| there as indicative and check it against a wakefield solve.
- The staged (cup-decomposition) tuning with QoI targets is derived for
  elliptical geometries; it has not been worked out for
  `EllipticalCavityFlatTop`.
- Wakefield analysis needs ABCI, a Windows program (run through `wine`
  elsewhere) that you download from KEK.
