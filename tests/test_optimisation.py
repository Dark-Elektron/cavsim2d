"""Optimisation smoke test: a tiny 1-generation run produces history and
Pareto-front artefacts via the solver-object API."""
import warnings

import pandas as pd
import pytest

pytest.importorskip("ngsolve")
pytest.importorskip("gmsh")

from cavsim2d import EllipticalCavity, SplineCavity, Study
from cavsim2d.analysis.optimisation import _resolve_opt_columns
from cavsim2d.constants import LABELS
from cavsim2d.solvers.optimisation_solver import OptimisationSolver


def test_optimisation_small_run(project_dir):
    cavs = Study(project_dir)
    # Bounds bracket the known-good TESLA-like mid-cell so the inner tune
    # converges; mutation/crossover factors are integer offspring counts.
    config = {
        'initial_points': 2,
        'no_of_generation': 1,
        'method': {'LHS': {'seed': 5}},
        'bounds': {
            'A': [58, 66], 'B': [62, 70], 'a': [26, 34], 'b': [20, 27],
            'Ri': [76, 84], 'L': [90, 97], 'Req': [165, 178],
        },
        'objectives': [['min', 'monopole:freq [MHz]'], ['min', 'monopole:Epk/Eacc []']],
        'tune_config': {
            'freqs': 801.58,
            'cell_type': {'mid-cell': 'Req'},
            'processes': 1,
            'eigenmode_config': {'n_cells': 1, 'processes': 1,
                                 'boundary_conditions': 'mm'},
        },
        'mutation_factor': 2,
        'crossover_factor': 2,
        'elites_for_crossover': 2,
        'chaos_factor': 2,
        'weights': [1, 1],
    }
    cavs.run_optimisation(config)

    assert cavs.optimisation.folder.exists()
    # a run must record at least the evaluated candidates
    assert not cavs.optimisation.history.empty
    # ... and hand them back as a study (this used to be None)
    assert cavs.optimisation.cavities.cavities_list


def test_optimisation_generalises_to_pillbox(project_dir):
    """A pillbox optimises via its own tune variables (Ri/L swept, Req tuned) —
    the template is the added cavity, not a fabricated elliptical."""
    from cavsim2d import Pillbox
    cavs = Study(project_dir)
    cavs.add_cavity([Pillbox(1, [100, 100, 22, 0, 0], beampipe='none')], ['PB'])
    config = {
        'initial_points': 2,
        'no_of_generation': 1,
        'method': {'LHS': {'seed': 5}},
        'bounds': {'Ri': [18, 26], 'L': [90, 110]},   # pillbox params, not A/B/a/b
        'objectives': [['min', 'monopole:freq [MHz]'], ['min', 'monopole:R/Q [Ohm]']],
        'tune_config': {
            'freqs': 1300.0,
            'cell_type': {'mid-cell': 'Req'},          # pillbox has Req (no suffix)
            'processes': 1,
            'eigenmode_config': {'n_cells': 1, 'processes': 1, 'boundary_conditions': 'mm'},
        },
        'mutation_factor': 2, 'crossover_factor': 2, 'elites_for_crossover': 2,
        'chaos_factor': 2, 'weights': [1, 1],
    }
    cavs.run_optimisation(config)
    assert not cavs.optimisation.history.empty


def test_optimisation_generalises_to_spline(project_dir):
    """The decisive non-elliptical case: a spline is optimised over control-point
    coordinates ('p2_r'/'p4_r' swept, 'p3_r' tuned) that DO NOT exist on an
    elliptical cavity. If the optimiser fabricated an elliptical template (the
    old bug) instead of using the added cavity, `_resolve_suffixed_var('p3_r',
    ...)` would raise 'Unknown tune variable' — so this run passing proves the
    template is the added model. Also exercises the spline's coordinate-aware
    `get_tune_value` ('p3_r' -> control point 'p3'[r], not a flat parameters key)."""
    from cavsim2d import SplineCavity
    geom = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
            'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}
    cavs = Study(project_dir)
    cavs.add_cavity([SplineCavity({'geometry': dict(geom)}, kind='Bezier')], ['SP'])
    config = {
        'initial_points': 2,
        'no_of_generation': 1,
        'method': {'LHS': {'seed': 3}},
        'bounds': {'p2_r': [98, 108], 'p4_r': [66, 74]},   # control coords, not on elliptical
        'objectives': [['min', 'monopole:freq [MHz]'], ['max', 'monopole:R/Q [Ohm]']],
        'tune_config': {
            'freqs': 1300.0,
            'cell_type': {'mid-cell': 'p3_r'},             # tune a control-point coordinate
            'processes': 1,
            'eigenmode_config': {'n_cells': 1, 'processes': 1, 'boundary_conditions': 'mm'},
        },
        'mutation_factor': 2, 'crossover_factor': 2, 'elites_for_crossover': 2,
        'chaos_factor': 2, 'weights': [1, 1],
    }
    cavs.run_optimisation(config)
    hist = cavs.optimisation.history
    assert not hist.empty
    assert 'p3_r' in hist.columns          # the tuned control-point coordinate was recorded


def test_end_cell_alias_ties_both_ends(tmp_path):
    """The '_e' end-cell alias drives BOTH end cells from a single variable, kept
    tied. As a bounds variable 'A_e' fans out to A_el AND A_er (same value); as a
    tune variable 'L_e' resolves to L_el (the tuner mirrors it into L_er). Fast:
    resolution + spawn only, no solve."""
    import numpy as np
    from cavsim2d import EllipticalCavity
    from cavsim2d.processes.tune import _resolve_suffixed_var
    from cavsim2d.analysis.optimisation import _resolve_opt_columns

    mid = [42, 42, 12, 19, 35, 57.7, 103.3]
    cav = EllipticalCavity(3, mid, mid, mid, beampipe='both')

    # bounds resolution: alias fans out to both ends; bare/suffixed unchanged
    assert _resolve_opt_columns('A_e', 'end-cell', cav) == ['A_el', 'A_er']
    assert _resolve_opt_columns('A', 'mid-cell', cav) == ['A_m']
    assert _resolve_opt_columns('A_el', 'end-cell', cav) == ['A_el']
    # tune-variable resolution: L_e -> L_el (right end tied by the post-stage mirror)
    assert _resolve_suffixed_var('L_e', 'end-cell', cav) == 'L_el'
    # an unknown bare name is still rejected
    with pytest.raises(ValueError):
        _resolve_opt_columns('Z_e', 'end-cell', cav)

    # a spawned candidate driven by 'A_e' has both ends equal, mid untouched
    df = pd.DataFrame({'A_e': [45.0]}, index=['C0'])
    df_spawn = df.copy()
    for t in _resolve_opt_columns('A_e', 'end-cell', cav):
        df_spawn[t] = df['A_e']
    df_spawn.drop(columns=['A_e'], inplace=True)
    scav = cav.spawn(df_spawn, str(tmp_path)).cavities_dict['C0']
    assert np.isclose(scav.parameters['A_el'], scav.parameters['A_er'])
    assert np.isclose(scav.parameters['A_el'], 45.0)
    assert np.isclose(scav.parameters['A_m'], 42.0)      # mid cell left alone


def test_whole_cavity_two_stage_tune(project_dir):
    """A whole-cavity optimisation varies mid AND end shape and, with no cell_type
    given, tunes the mid cell (Req) and the end cells (L) to the frequency per
    candidate — the standard field-flat recipe. Guards the lifted single-pair
    restriction: both a mid-cell and an end-cell tune stage must run."""
    import json
    from pathlib import Path
    from cavsim2d import EllipticalCavity
    cavs = Study(project_dir)
    mid = [42, 42, 12, 19, 35, 57.7, 103.3]
    cavs.add_cavity([EllipticalCavity(3, mid, mid, mid, beampipe='both')], ['C'])
    config = {
        'initial_points': 2, 'no_of_generation': 1, 'method': {'LHS': {'seed': 5}},
        'bounds': {'A_m': [40, 44], 'A_e': [40, 44]},   # mid AND end shape, both ends tied
        'objectives': [['equal', 'monopole:R/Q [Ohm]', 330.0]],
        # NOTE: no 'cell_type' -> defaults to {'mid-cell':'Req','end-cell':'L'}
        'tune_config': {'freqs': 1300.0, 'processes': 1, 'tol': 2e-2,
                        'eigenmode_config': {'n_cells': 3, 'processes': 1,
                                             'boundary_conditions': 'mm'}},
        'mutation_factor': 2, 'crossover_factor': 2, 'elites_for_crossover': 2,
        'chaos_factor': 2, 'weights': [1],
    }
    cavs.run_optimisation(config)
    assert not cavs.optimisation.history.empty

    # a candidate was tuned in BOTH a mid-cell and an end-cell stage
    res = list(Path(cavs.optimisation.candidates_folder).glob('*/tuned/tune_info/tune_res.json'))
    assert res, 'no tuned candidate produced'
    stages = json.load(open(res[0]))
    assert 'mid-cell' in stages and 'end-cell' in stages


def test_robust_optimisation_ranks_by_uq_objective(project_dir):
    """Robust optimisation: a uq_config nested in the eigenmode_config makes every
    candidate a UQ sweep, and the history carries the mean/std/robust columns it
    is ranked by. Guards three fixed bugs in the UQ block (key was the index not a
    column; uq.json is under the candidate's own tuned/uq/ dir; objectives are
    polarisation-prefixed but EIGENMODE_QOIS holds bare names)."""
    from cavsim2d import EllipticalCavity
    cavs = Study(project_dir)
    mid = [42, 42, 12, 19, 35, 57.7, 103.353]
    cavs.add_cavity([EllipticalCavity(1, mid, mid, mid, beampipe='none')], ['TESLA'])
    config = {
        'initial_points': 2, 'no_of_generation': 1, 'method': {'LHS': {'seed': 5}},
        'bounds': {'A': [40, 46], 'B': [40, 46]},
        'objectives': [['min', 'monopole:Epk/Eacc []'],
                       ['min', 'monopole:Bpk/Eacc [mT/MV/m]']],
        'tune_config': {
            'freqs': 1300.0, 'cell_type': {'mid-cell': 'Req'}, 'processes': 1,
            'eigenmode_config': {
                'n_cells': 1, 'processes': 1, 'boundary_conditions': 'mm',
                'uq_config': {
                    'variables': ['A', 'B'],
                    'objectives': ['monopole:Epk/Eacc []', 'monopole:Bpk/Eacc [mT/MV/m]'],
                    'method': ['stroud3'], 'delta': [0.02, 0.02], 'processes': 1,
                    'cell_type': 'mid-cell', 'cell_complexity': 'simplecell'}}},
        'mutation_factor': 2, 'crossover_factor': 2, 'elites_for_crossover': 2,
        'chaos_factor': 2, 'weights': [1, 1]}
    cavs.run_optimisation(config)
    hist = cavs.optimisation.history
    assert not hist.empty
    # the UQ mean/std columns are present (empty -> the UQ block silently produced
    # nothing, the exact failure the fixes address)
    assert any(c.startswith('E[') for c in hist.columns)
    assert any(c.startswith('std[') for c in hist.columns)


def test_optimisation_solves_candidates_without_an_eigenmode_config(project_dir):
    """Eigenmode objectives need an eigenmode solve of every candidate. With no
    eigenmode_config (the documented minimal config) none was run, and the search
    ended in "none survived", blaming degenerate geometries."""
    cavs = Study(project_dir)
    cell = [42, 42, 12, 19, 35, 57.7, 103.353]
    cavs.add_cavity([EllipticalCavity(1, cell, beampipe='none')], ['C'])
    cavs.run_optimisation({
        'initial_points': 2,
        'no_of_generation': 1,
        'method': {'LHS': {'seed': 5}},
        'bounds': {'A': [40, 46], 'B': [40, 46], 'a': [10, 14], 'b': [17, 21]},
        'objectives': [['min', 'monopole:Epk/Eacc []'],
                       ['min', 'monopole:Bpk/Eacc [mT/MV/m]']],
        'tune_config': {'freqs': 1300.0, 'cell_type': {'mid-cell': 'Req'}},
        'mutation_factor': 1, 'crossover_factor': 1, 'elites_for_crossover': 2,
        'chaos_factor': 1,
    })
    opt = cavs.optimisation
    assert not opt.history.empty
    # every candidate is a different cell: its objectives and its tuned Req differ
    # (a one-cell template used to make every candidate the template itself)
    assert opt.history['monopole:Epk/Eacc []'].round(6).nunique() > 1
    assert opt.history['Req'].round(6).nunique() > 1
    # each candidate records its generation, which plot_history(color_by_gen=True)
    # colours by (the saved history used to lose it)
    assert 'generation' in opt.history.columns

    # plot_pareto_history placed a figure-wide colorbar with tight_layout, which
    # warned that the axes were incompatible with it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _, axes = opt.plot_pareto_history(show=False)
    assert not [w for w in caught if 'tight_layout' in str(w.message)]
    # its axes carry the house labels, as every other plot's do, not column names
    ax = next(iter(axes.values()))
    assert ax.get_xlabel() == LABELS['Epk/Eacc []']
    _, scatter = opt.plot_pareto(show=False)
    assert scatter[0][0].get_xlabel() == LABELS['Epk/Eacc []']


def test_a_dipole_objective_has_its_polarisation_solved(project_dir):
    """Candidates were solved for the configured polarisation alone, the monopole by
    default, so an objective on another polarisation found nothing to read and
    every candidate was dropped ("none survived"). The polarisations the objectives
    name are now solved too."""
    cavs = Study(project_dir)
    cell = [42, 42, 12, 19, 35, 57.7, 103.353]
    cavs.add_cavity([EllipticalCavity(1, cell, beampipe='none')], ['C'])
    mesh = {'mesh_config': {'h': 15, 'p': 2}}
    cavs.run_optimisation({
        'initial_points': 2, 'no_of_generation': 1, 'method': {'LHS': {'seed': 1}},
        'bounds': {'A': [40, 44]},
        'objectives': [['min', 'monopole:Epk/Eacc []'], ['max', 'dipole:R/Q [Ohm]']],
        'tune_config': {'freqs': 1300.0, 'cell_type': {'mid-cell': 'Req'},
                        'eigenmode_config': mesh},
        'eigenmode_config': mesh,
        'mutation_factor': 1, 'crossover_factor': 1, 'elites_for_crossover': 2,
        'chaos_factor': 1,
    })
    history = cavs.optimisation.history
    assert not history.empty
    assert history['dipole:R/Q [Ohm]'].notna().all()


def test_a_one_cell_template_moves_the_cell_it_is_built_from(project_dir):
    """A single elliptical cell is built from its two end halves, so a bare bound
    such as 'A' must drive A_el and A_er too. Resolved to A_m alone it changed
    nothing, and every candidate of a one-cell optimisation was the template."""
    one = EllipticalCavity(1, [42, 42, 12, 19, 35, 57.7, 103.353], beampipe='none')
    assert _resolve_opt_columns('A', 'mid-cell', one) == ['A_m', 'A_el', 'A_er']
    nine = EllipticalCavity(9, [42, 42, 12, 19, 35, 57.7, 103.353], beampipe='both')
    assert _resolve_opt_columns('A', 'mid-cell', nine) == ['A_m']   # inner cells only

    spawned = one.spawn(pd.DataFrame({'A_m': [45.0], 'A_el': [45.0], 'A_er': [45.0]},
                                     index=['c0']), project_dir)
    a = spawned.cavities_list[0].profile().contour_points(1e-3, skip=('AXI',))
    b = one.profile().contour_points(1e-3, skip=('AXI',))
    assert len(a) != len(b) or max(abs(p - q) for pa, pb in zip(a, b)
                                   for p, q in zip(pa, pb)) > 1e-6


def test_spawn_sets_a_variable_inside_a_parameter(project_dir):
    """A spline's 'p3_r' is the r of control point p3, not a key of parameters.
    spawn() wrote only parameter keys, so it dropped such columns and every spline
    candidate was the template."""
    geometry = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
                'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}
    template = SplineCavity({'geometry': dict(geometry)}, kind='Bezier')
    spawned = template.spawn(pd.DataFrame({'p3_r': [110.0]}, index=['c0']), project_dir)
    clone = spawned.cavities_list[0]
    assert clone.get_tune_value('p3_r') == 110.0
    assert clone.get_tune_value('p3_z') == 85.0
    assert template.get_tune_value('p3_r') == 103.0      # the template is untouched


def test_an_objective_is_labelled_like_its_figure_of_merit():
    """Objective columns are drawn with the house label of their figure of merit; a
    name the label map does not know is shown as it is."""
    label = OptimisationSolver._display_label
    assert label('monopole:Epk/Eacc []') == LABELS['Epk/Eacc []']
    assert label('dipole:R/Q [Ohm]') == 'dipole ' + LABELS['R/Q [Ohm]']
    for name in ('dipole:2:freq [MHz]', 'E[monopole:Epk/Eacc []] + 6*std[monopole:Epk/Eacc []]',
                 'ZL [max(0.2<f<2.0)]'):
        assert label(name) == name
