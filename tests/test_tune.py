"""Tuning regression: an elliptical mid-cell tunes its equator radius to hit a
target frequency, and the tuned cavity is reachable via ``cav.tuned``."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("ngsolve")
pytest.importorskip("gmsh")

from conftest import MIDCELL
from cavsim2d import CavsimWarning, EllipticalCavity, EllipticalCavityFlatTop, Study
from cavsim2d.geometry import Profile
from cavsim2d.models.base import Cavity
from cavsim2d.solvers.tune_solver import TuneSolver

_GUN_GEOM = {'y1': 1.5e-2, 'R2': 3e-2, 'T2': np.deg2rad(45), 'L3': 24e-2,
             'R4': 5e-2, 'L5': 11e-2, 'R6': 6e-2, 'L7': 19e-2, 'R8': 4e-2,
             'T9': np.deg2rad(8), 'R10': 3e-2, 'T10': np.deg2rad(40),
             'L11': 5e-2, 'R12': 3e-2, 'L13': 3e-2, 'R14': 3e-2, 'x': 1e-2}
_SPLINE_GEOM = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
                'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}


def _gun():
    """A fresh shape dict each time — RFGun keeps ``shape['geometry']`` by
    reference, so tuning one would mutate a shared module-level dict."""
    return {'geometry': dict(_GUN_GEOM)}


def test_tune_hits_target_frequency(project_dir):
    target = 801.58
    midcell = np.array(MIDCELL + [0])  # trailing alpha slot
    cav = EllipticalCavity(1, midcell, midcell, midcell, beampipe='none')
    cavs = Study(project_dir)
    cavs.add_cavity(cav, 'tune')

    tune_config = {
        'freqs': target,
        'cell_type': {'mid-cell': 'Req'},
        'processes': 1,
        'rerun': True,
        'eigenmode_config': {'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'},
    }
    cavs.run_tune(tune_config)

    tuned = cav.tuned
    assert tuned is not None, "cav.tuned should be populated after tuning"
    res = cav.tune.qois['mid-cell']
    assert abs(res['FREQ'] - target) < 0.5, res['FREQ']
    # tuning moved the equator radius away from its starting value
    assert res['parameters']['Req_m'] != MIDCELL[6]


def test_tuned_cavity_actually_sits_on_target_frequency(project_dir):
    """Re-solving ``cav.tuned`` must reproduce the target frequency.

    Regression: ``cav.tune.qois`` reported the target, but ``cav.tuned`` was
    reloaded from the FILTERED per-stage snapshot in tune_res.json (mid-cell
    stage stores only ``*_m``). The tuned ``Req_m`` landed on top of an
    untuned ``Req_el``, and ``_unify_equator_radius`` — which treats the
    end-cell as canonical for a single cell — wiped it back to the start. A
    1300 MHz tune then re-solved to 1236.9 MHz. Guard the invariant the
    tuner exists to provide: the tuned geometry sits on the target.

    Tightly: the secant steps also ignored the tune's ``mesh_config`` and ran on
    the default mesh, so the re-solve on the mesh asked for landed about
    0.04 MHz off -- inside the old 1 MHz tolerance.
    """
    target = 1300.0
    start = [42, 42, 12, 19, 35, 57.7, 108.0]  # Req far below target
    cav = EllipticalCavity(1, start, start, start, beampipe='none')
    cavs = Study(project_dir)
    cavs.add_cavity(cav, 'tuned_resolve')

    cavs.run_tune({'freqs': target, 'cell_type': {'mid-cell': 'Req'},
                   'processes': 1, 'rerun': True,
                   'eigenmode_config': {'boundary_conditions': 'mm',
                                        'mesh_config': {'h': 6, 'p': 2}}})

    # The reloaded tuned cavity must carry the tuned Req on every cell,
    # not the untuned start.
    assert cav.tuned.parameters['Req_m'] < start[6] - 1
    assert cav.tuned.parameters['Req_el'] == pytest.approx(cav.tuned.parameters['Req_m'])

    cav.tuned.eigenmode.run({'polarisation': 'monopole',
                             'boundary_conditions': 'mm',
                             'mesh_config': {'h': 6, 'p': 2}})
    resolved = cav.tuned.eigenmode.qois['freq [MHz]']
    assert abs(resolved - target) < 1e-3, (
        f"tuned cavity re-solved to {resolved} MHz, not {target}")


def test_mid_cell_tune_is_beampipe_independent(project_dir):
    """A mid-cell (periodic) tune must not depend on the cavity's beampipe.

    Regression: the eigensolver meshes ``cav.profile()``, which reads
    ``cav.beampipe`` — not the bare quarter geometry ``create(mode='tune')``
    writes. A mid-cell tune on a ``beampipe='both'`` cavity therefore solved a
    single cell loaded with both beampipes and converged on the wrong Req
    (~102.4 mm instead of ~103.4 mm), so the assembled multicell pi-mode
    missed the target. The periodic mid-cell frequency is a bare-cell quantity.
    """
    target = 1300.0
    start = [42, 42, 12, 19, 35, 57.7, 108.0]
    reqs = {}
    for bp in ('none', 'both'):
        cav = EllipticalCavity(9, start, list(start), list(start), beampipe=bp)
        cavs = Study(project_dir)
        cavs.add_cavity(cav, f'midbp_{bp}')
        cavs.run_tune({'freqs': target, 'cell_type': {'mid-cell': 'Req'},
                       'processes': 1, 'rerun': True,
                       'eigenmode_config': {'boundary_conditions': 'mm',
                                            'mesh_config': {'h': 6, 'p': 2}}})
        reqs[bp] = cav.tune.qois['mid-cell']['parameters']['Req_m']
    assert reqs['none'] == pytest.approx(reqs['both'], abs=1e-2), reqs


def test_native_only_model_clones_for_tuning(project_dir):
    """A custom model providing only ``profile()`` + ``rebuild()`` (no
    ``write_geometry``) must still tune. ``clone_for_tuning`` used to call
    ``write_geometry`` unconditionally, so a native-only geometry raised
    AttributeError instead of tuning; it now writes a ``.geo`` only when the
    model has a writer and otherwise relies on ``profile()``."""
    from cavsim2d.models.base import Cavity
    from cavsim2d.geometry import Profile

    class _Cone(Cavity):
        def __init__(self, dims, name='cone'):
            super().__init__(n_cells=1, beampipe='none', name=name)
            L, Req, Ri = dims
            self.n_cells, self.kind, self.beampipe = 1, 'cone', 'none'
            self.parameters = {'L': float(L), 'Req': float(Req), 'Ri': float(Ri)}
            self.shape = {'IC': [L, Req, Ri], 'BP': 'none'}

        def profile(self):
            L, Req, Ri = (self.parameters[k] * 1e-3 for k in ('L', 'Req', 'Ri'))
            p = Profile('cone')
            p.start(-L / 2, 0.0)
            p.line_to(-L / 2, Ri, 'PMC')
            p.line_to(0.0, Req, 'PEC')
            p.line_to(L / 2, Ri, 'PEC')
            p.line_to(L / 2, 0.0, 'PMC')
            p.close('AXI')
            return p

        def create(self, n_cells=None, beampipe=None, mode=None):
            if self.projectDir:
                self.self_dir = os.path.join(self.projectDir, self.name)
                os.makedirs(os.path.join(self.self_dir, 'geometry'), exist_ok=True)
                self.uq_dir = os.path.join(self.self_dir, 'uq')
                self.geo_filepath = None
                self._write_geometry_snapshot()

        def rebuild(self, parameters, beampipe=None):
            return _Cone([parameters['L'], parameters['Req'], parameters['Ri']],
                         name=self.name)

    assert not hasattr(_Cone, 'write_geometry')      # genuinely native-only
    cav = _Cone([100, 100, 20])
    cav.projectDir = project_dir
    cav.create()

    clone = cav.clone_for_tuning({'L': 100.0, 'Req': 105.0, 'Ri': 20.0},
                                 os.path.join(project_dir, 'cone', 'tuned'))
    assert clone.geo_filepath is None                # no .geo written; profile()-only
    assert clone.profile() is not None               # still meshable
    assert clone.parameters['Req'] == 105.0


def test_minimal_custom_model_needs_no_create_or_shape(project_dir):
    """A custom model needs only ``parameters``, ``profile()`` and ``rebuild()``.

    ``Cavity.create`` was abstract, so a model without it could not even be
    instantiated, and writing one meant calling the private
    ``_write_geometry_snapshot()``. ``shape`` started as None, so the first tune
    crashed writing ``shape['FREQ']``. The base class now provides both."""
    class _MinimalCone(Cavity):
        def __init__(self, dims, name='cone'):
            super().__init__(n_cells=1, beampipe='none', name=name)
            L, Req, Ri = dims
            self.parameters = {'L': float(L), 'Req': float(Req), 'Ri': float(Ri)}

        def profile(self):
            L, Req, Ri = (self.parameters[k] * 1e-3 for k in ('L', 'Req', 'Ri'))
            p = Profile('cone')
            p.start(-L / 2, 0.0)
            p.line_to(-L / 2, Ri, 'PMC')
            p.line_to(0.0, Req, 'PEC')
            p.line_to(L / 2, Ri, 'PEC')
            p.line_to(L / 2, 0.0, 'PMC')
            p.close('AXI')
            return p

        def rebuild(self, parameters, beampipe=None):
            return _MinimalCone([parameters[k] for k in ('L', 'Req', 'Ri')],
                                name=self.name)

    cav = _MinimalCone([100, 100, 20])
    cav.set_workspace(os.path.join(project_dir, 'cone'))
    assert cav.geo_filepath is None
    assert os.path.exists(os.path.join(project_dir, 'cone', 'geometry', 'parameters.json'))

    mesh = {'boundary_conditions': 'mm', 'mesh_config': {'h': 8, 'p': 2}}
    cav.eigenmode.run(mesh)
    f0 = cav.eigenmode.qois['freq [MHz]']
    target = f0 - 50.0
    cav.tune.run({'freqs': target, 'cell_type': {'mid-cell': 'Req'}, 'tol': 1e-2,
                  'eigenmode_config': mesh})
    assert cav.tuned is not None
    assert cav.tune.qois['mid-cell']['FREQ'] == pytest.approx(target, abs=0.05)
    assert cav.tuned.parameters['Req'] > 100.0     # a lower frequency needs a bigger cone


# --- three defects that made non-elliptical tuning fail silently -------------

def test_uses_cell_suffixes_is_a_model_capability():
    """The tuner must ask the model, not compare `kind` strings.

    `kind` is 'elliptical cavity flat top' for the flat top, so
    `kind == 'elliptical cavity'` skipped the Req -> Req_m suffixing and the
    tuner then looked up a bare 'Req' that does not exist.
    """
    from cavsim2d import (EllipticalCavity, EllipticalCavityFlatTop, Pillbox,
                                 CircularWaveguide)
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    ft = tesla + [20]
    assert EllipticalCavity(1, tesla, tesla, tesla, beampipe='none').uses_cell_suffixes
    assert EllipticalCavityFlatTop(1, ft, ft, ft, beampipe='none').uses_cell_suffixes
    assert not Pillbox(1, [100, 100, 20, 0, 0], beampipe='none').uses_cell_suffixes
    assert not CircularWaveguide(100.0, 150.0).uses_cell_suffixes


def test_printing_survives_a_console_that_cannot_encode_the_message():
    """A U+2248 in a tuner error message raised UnicodeEncodeError on the Windows
    cp1252 console — so a tuning *failure* crashed instead of reporting itself."""
    import io
    import sys
    import cavsim2d.utils.printing as printing

    class CP1252Buffer(io.StringIO):
        encoding = 'cp1252'

    msg = 'Req_m ≈ 171.2 → unreachable'
    old = sys.stdout
    sys.stdout = CP1252Buffer()
    try:
        printing.error(msg)          # must not raise
        written = sys.stdout.getvalue()
    finally:
        sys.stdout = old
    assert 'Req_m' in written and 'unreachable' in written
    assert '≈' not in written   # degraded, not crashed


def test_rebuild_is_the_single_per_type_hook():
    """Tuning, UQ and optimisation all reconstruct a cavity from a parameter dict.
    Every model provides `rebuild`; the base machinery is generic."""
    from cavsim2d import (EllipticalCavity, EllipticalCavityFlatTop, Pillbox,
                                 RFGun, SplineCavity, Beampipe)
    from cavsim2d.models.base import Cavity
    # Beampipe, not its deprecated alias CircularWaveguide, which inherits rebuild.
    for cls in (EllipticalCavity, EllipticalCavityFlatTop, Pillbox, RFGun,
                SplineCavity, Beampipe):
        assert 'rebuild' in cls.__dict__, f'{cls.__name__} must implement rebuild()'
        # the generic machinery is inherited, not duplicated per type
        assert 'clone_for_tuning' not in cls.__dict__
        assert '_load_tuned_from_disk' not in cls.__dict__
    assert 'rebuild' in Cavity.__dict__


def test_a_model_without_rebuild_says_so():
    """The base hook names itself, instead of blaming the elliptical tuner."""
    from cavsim2d.models.base import Cavity
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    from cavsim2d import EllipticalCavity
    cav = EllipticalCavity(1, tesla, tesla, tesla, beampipe='none')
    with pytest.raises(NotImplementedError, match='rebuild'):
        Cavity.rebuild(cav, cav.parameters)


def test_rebuild_round_trips_every_model():
    """rebuild(self.parameters) reproduces an equivalent cavity."""
    import numpy as np
    from cavsim2d import (EllipticalCavity, EllipticalCavityFlatTop, Pillbox,
                                 RFGun, SplineCavity, CircularWaveguide)
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    ft = tesla + [20]
    geom = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
            'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}
    gun = {'geometry': {'y1': 1.5e-2, 'R2': 3e-2, 'T2': np.deg2rad(45), 'L3': 24e-2,
                        'R4': 5e-2, 'L5': 11e-2, 'R6': 6e-2, 'L7': 19e-2, 'R8': 4e-2,
                        'T9': np.deg2rad(8), 'R10': 3e-2, 'T10': np.deg2rad(40),
                        'L11': 5e-2, 'R12': 3e-2, 'L13': 3e-2, 'R14': 3e-2, 'x': 1e-2}}
    cavities = [EllipticalCavity(2, tesla, tesla, tesla, beampipe='both'),
                EllipticalCavityFlatTop(1, ft, ft, ft, beampipe='both'),
                Pillbox(1, [100, 100, 20, 0, 50], beampipe='both'),
                RFGun(gun),
                SplineCavity({'geometry': dict(geom)}, kind='Bezier'),
                CircularWaveguide(100.0, 150.0)]
    for cav in cavities:
        clone = cav.rebuild(cav.parameters)
        assert type(clone) is type(cav)
        assert clone.n_cells == cav.n_cells
        for k, v in cav.parameters.items():
            assert np.allclose(np.asarray(clone.parameters[k], dtype=float),
                               np.asarray(v, dtype=float)), (type(cav).__name__, k)


def test_flattop_now_tunes(project_dir):
    """Previously a silent no-op: run_tune returned normally with cav.tuned = None."""
    from cavsim2d import Study, EllipticalCavityFlatTop
    ft = [62.22, 66.13, 30.22, 23.11, 80, 93.5, 171.20, 20]
    cav = EllipticalCavityFlatTop(1, ft, ft, ft, beampipe='both')
    cavs = Study(project_dir)
    cavs.add_cavity([cav], ['FT'])
    cavs.run_tune({'freqs': 790.0, 'cell_type': {'mid-cell': 'Req'}, 'processes': 1})
    assert cav.tuned is not None, 'run_tune reported success but tuned nothing'
    assert cav.tuned.parameters['Req_m'] != pytest.approx(171.20)


def test_qoi_newton_solves_the_flattop_it_tunes(project_dir):
    """The QoI Newton built its candidates as plain EllipticalCavity objects from the
    cell vectors, which silently dropped a flat top's length ``l``: the 'flat top' it
    tuned had no flat. Started at the flat top's own frequency, its first evaluation
    must give that frequency back."""
    ft = [62.22, 66.13, 30.22, 23.11, 80, 93.5, 171.20, 20]
    mesh = {'h': 30, 'p': 2}
    cav = EllipticalCavityFlatTop(1, ft, ft, ft, beampipe='none')
    cav.set_workspace(os.path.join(project_dir, 'ft'))
    cav.eigenmode.run(mesh_config=mesh, n_modes=3)
    f0 = cav.eigenmode.qois['freq [MHz]']

    res = cav.tune._solve_qoi_targets(['Req'], {'freq [MHz]': f0}, mesh_config=mesh,
                                      maxit=1)
    first = res['history'][0][1]['freq [MHz]']
    assert first == pytest.approx(f0, abs=0.05), (first, f0)
    assert res['parameters']['l_m'] == pytest.approx(20)


def test_flattop_staged_request_tunes_the_assembly(project_dir, monkeypatch):
    """The staged per-cup recipe is derived for elliptical cells; a flat top asking
    for it is warned and tuned by the assembly Newton, never the elliptical cup path."""
    def assembly_newton(self, *args, **kwargs):
        raise ValueError('reached the assembly Newton')

    monkeypatch.setattr(TuneSolver, '_solve_qoi_targets', assembly_newton)
    ft = [62.22, 66.13, 30.22, 23.11, 72, 93.5, 171.20, 20]
    cav = EllipticalCavityFlatTop(2, ft, ft, ft, beampipe='both')
    cav.set_workspace(os.path.join(project_dir, 'fts'))
    with pytest.warns(CavsimWarning, match='derived for elliptical cells'), \
            pytest.raises(ValueError, match='reached the assembly Newton'):
        cav.tune.run({'freqs': 801.58, 'qoi_targets': {'R/Q [Ohm]': 180},
                      'cell_type': {'mid-cell': 'Req', 'end-cell': ['L', 'A']},
                      'rerun': True})


# --- the tune variable resolver asks the model, not a hardcoded list ---------

def test_every_model_declares_its_own_tune_variables():
    """`tune_variables()` is derived from the model's own parameters, so adding a
    geometry needs no edit to a central whitelist."""
    from cavsim2d import (EllipticalCavity, EllipticalCavityFlatTop, Pillbox,
                                 RFGun, SplineCavity, CircularWaveguide)
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    ft = tesla + [20]

    el = EllipticalCavity(1, tesla, tesla, tesla, beampipe='none')
    assert el.tune_variables() == {'A', 'B', 'a', 'b', 'Ri', 'L', 'Req'}
    # the flat top has a flat-top length; a plain elliptical cavity does not.
    assert 'l' in EllipticalCavityFlatTop(1, ft, ft, ft, beampipe='none').tune_variables()
    assert 'l' not in el.tune_variables()

    # non-elliptical models name their own parameters
    assert 'R6' in RFGun(_gun()).tune_variables()
    assert 'S' in Pillbox(1, [100, 100, 20, 0, 0], beampipe='none').tune_variables()
    assert CircularWaveguide(100.0, 150.0).tune_variables() == {'L', 'R'}

    # a spline is parameterised by control points, so each gives two handles
    sc = SplineCavity({'geometry': dict(_SPLINE_GEOM)}, kind='Bezier')
    assert {'p3_z', 'p3_r'} <= sc.tune_variables()
    assert 'p3' not in sc.tune_variables()


def test_unknown_tune_variable_names_the_models_own_parameters():
    from cavsim2d import RFGun
    from cavsim2d.processes.tune import _resolve_suffixed_var
    with pytest.raises(ValueError, match=r"Unknown tune variable 'Req'.*RFGun"):
        _resolve_suffixed_var('Req', 'mid-cell', RFGun(_gun()))
    # and the message lists what it *does* accept
    with pytest.raises(ValueError, match='R6'):
        _resolve_suffixed_var('Req', 'mid-cell', RFGun(_gun()))


def test_a_geometry_without_parameters_says_so():
    """An imported mesh/CAD geometry has no parameters — that is a different
    failure from misspelling a variable, and must not be reported as one."""
    from cavsim2d import Pillbox
    from cavsim2d.processes.tune import _resolve_suffixed_var
    cav = Pillbox(1, [100, 100, 20, 0, 0], beampipe='none')
    cav.parameters = {}                       # as if built from a .geo/CAD file
    with pytest.raises(ValueError, match='no tunable parameters'):
        _resolve_suffixed_var('Req', 'mid-cell', cav)


def test_unsuffixed_models_keep_their_full_parameter_name():
    """The old resolver split on '_' to find the bare name, so the pillbox's
    'L_bp' silently resolved to 'L' — tuning the wrong parameter."""
    from cavsim2d import Pillbox, EllipticalCavity
    from cavsim2d.processes.tune import _resolve_suffixed_var
    pb = Pillbox(1, [100, 100, 20, 0, 50], beampipe='both')
    assert _resolve_suffixed_var('L_bp', 'mid-cell', pb) == 'L_bp'
    assert _resolve_suffixed_var('Req', 'mid-cell', pb) == 'Req'      # no '_m'

    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    el = EllipticalCavity(1, tesla, tesla, tesla, beampipe='none')
    assert _resolve_suffixed_var('Req', 'mid-cell', el) == 'Req_m'
    assert _resolve_suffixed_var('Req', 'end-cell-right', el) == 'Req_er'
    assert _resolve_suffixed_var('Req_el', 'mid-cell', el) == 'Req_el'


def test_bad_tune_variable_is_rejected_before_any_process_is_spawned():
    from cavsim2d import RFGun
    from cavsim2d.processes.tune import validate_cell_type_config
    with pytest.raises(ValueError, match='Unknown tune variable'):
        validate_cell_type_config({'mid-cell': ['nope']}, [RFGun(_gun())])


def test_expand_variable_asks_the_model_not_substring_matching():
    """UQ expanded a variable by testing `k_var in parameter_key`."""
    from cavsim2d import EllipticalCavity, Pillbox, RFGun, SplineCavity
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]

    # a bare name on an elliptical cavity means 'this quantity in every cell'
    el = EllipticalCavity(1, tesla, tesla, tesla, beampipe='none')
    assert sorted(el.expand_variable('Req')) == ['Req_el', 'Req_er', 'Req_m']
    assert el.expand_variable('Req_m') == ['Req_m']

    # 'L' must not drag in the pillbox's 'L_bp'
    pb = Pillbox(1, [100, 100, 20, 0, 50], beampipe='both')
    assert pb.expand_variable('L') == ['L']
    assert pb.expand_variable('L_bp') == ['L_bp']

    # a spline coordinate expands to itself (it matched no key, giving k=0
    # random variables and a ZeroDivisionError inside the quadrature)
    sc = SplineCavity({'geometry': dict(_SPLINE_GEOM)}, kind='Bezier')
    assert sc.expand_variable('p3_r') == ['p3_r']

    with pytest.raises(ValueError, match='Unknown variable'):
        RFGun(_gun()).expand_variable('Req')


def test_spline_uq_perturbs_a_control_point_coordinate(project_dir):
    """`k = 0` random variables -> ZeroDivisionError in the Stroud3 quadrature."""
    import json
    from cavsim2d import Study, SplineCavity
    cav = SplineCavity({'geometry': dict(_SPLINE_GEOM)}, kind='Bezier')
    cavs = Study(project_dir)
    cavs.add_cavity([cav], ['SC'])
    cav.run_eigenmode({'processes': 1, 'rerun': True, 'uq_config': {
        'variables': ['p3_r', 'p2_r'], 'objectives': ['monopole:freq [MHz]'],
        'delta': [0.01, 0.01], 'processes': 1,
        'method': ['Stroud3']}})
    with open(os.path.join(cav.self_dir, 'uq', 'uq.json')) as fh:
        uq = json.load(fh)
    # the perturbation actually moved the geometry
    assert uq['monopole:freq [MHz]']['stdDev'][0] > 0


def test_perturbation_reaches_a_non_scalar_parameter():
    """apply_perturbation wrote cav.parameters[var] directly, so a variable
    living inside a control point ([z, r]) could not be perturbed at all."""
    from cavsim2d import SplineCavity
    from cavsim2d.utils.shapes import apply_perturbation
    cav = SplineCavity({'geometry': dict(_SPLINE_GEOM)}, kind='Bezier')
    out = apply_perturbation(cav, [[0.10]], ['p3_r'], 'mul')
    perturbed = list(out.values())[0]
    z, r = perturbed.parameters['p3']
    assert z == pytest.approx(85)                 # z untouched
    assert r == pytest.approx(103 * 1.10)         # r scaled
    assert cav.parameters['p3'] == [85, 103]      # base cavity unchanged


def test_qoi_readers_keep_the_base_signature():
    """RFGun.get_eigenmode_qois() narrowed the base's (self, config=None) to
    (self), so every caller that passes a config — UQ does — hit a TypeError."""
    import inspect
    from cavsim2d import (EllipticalCavity, EllipticalCavityFlatTop, Pillbox,
                                 RFGun, SplineCavity, CircularWaveguide)
    from cavsim2d.models.base import Cavity
    base = inspect.signature(Cavity.get_eigenmode_qois)
    for cls in (EllipticalCavity, EllipticalCavityFlatTop, Pillbox, RFGun,
                SplineCavity, CircularWaveguide):
        if 'get_eigenmode_qois' in cls.__dict__:
            assert inspect.signature(cls.get_eigenmode_qois) == base, cls.__name__


def test_rfgun_tunes(project_dir):
    """Blocked by a hardcoded elliptical-only variable whitelist."""
    from cavsim2d import Study, RFGun
    cav = RFGun(_gun())
    cavs = Study(project_dir)
    cavs.add_cavity([cav], ['GUN'])
    cavs.run_tune({'freqs': 210.0, 'cell_type': {'mid-cell': 'R6'}, 'processes': 1,
                   'rerun': True})
    assert cav.tuned is not None
    assert cav.tuned.parameters['R6'] != pytest.approx(_GUN_GEOM['R6'])
    assert cav.tune.qois['mid-cell']['FREQ'] == pytest.approx(210.0, abs=0.5)


def test_spline_tunes_a_control_point_coordinate(project_dir):
    """A vector-valued parameter survives the round trip through tune_res.json:
    `_load_tuned_from_disk` used float(v), which raised on [z, r] and then
    silently dropped the tuned coordinate."""
    from cavsim2d import Study, SplineCavity
    cav = SplineCavity({'geometry': dict(_SPLINE_GEOM)}, kind='Bezier')
    cavs = Study(project_dir)
    cavs.add_cavity([cav], ['SC'])
    cavs.run_tune({'freqs': 1488.02, 'cell_type': {'mid-cell': 'p3_r'}, 'processes': 1,
                   'rerun': True})
    assert cav.tuned is not None
    z, r = cav.tuned.parameters['p3']
    assert z == pytest.approx(85)                      # only the r handle moved
    assert r != pytest.approx(103)
    # the tuned geometry really is at the target, not just the recorded number
    cav.tuned.run_eigenmode({'processes': 1, 'rerun': True})
    assert cav.tuned.eigenmode.qois['freq [MHz]'] == pytest.approx(1488.02, abs=0.5)


def test_flattop_create_accepts_the_tuner_mode_keyword(project_dir):
    """Its create() took `tune=`, so the tuner's `mode='tune'` raised a TypeError
    that tune_function reported as 'degenerate geometry'."""
    import inspect
    from cavsim2d import EllipticalCavityFlatTop
    sig = inspect.signature(EllipticalCavityFlatTop.create)
    assert 'mode' in sig.parameters and 'tune' not in sig.parameters


def test_qoi_tune_over_constrained_raises(project_dir):
    """A qoi_targets tune with more targets than variables is over-determined and is
    refused (before any eigensolve)."""
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cav.set_workspace(os.path.join(project_dir, 'oc'))
    with pytest.raises(ValueError, match='[Oo]ver-constrained'):
        cav.tune.run({'freqs': 801.58, 'cell_type': {'end-cell': ['Req']},
                      'qoi_targets': {'R/Q [Ohm]': 157.0}, 'rerun': True})


def test_qoi_tune_two_cell_hits_freq_and_rq(project_dir):
    """Equality QoI target in the tune config: the 2-cell (Req, L) tune lands on both
    freq and R/Q, driven purely through the ordinary config API."""
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cav.set_workspace(os.path.join(project_dir, 'sq'))
    cav.tune.run({'freqs': 801.58,
                  'cell_type': {'end-cell': ['Req', 'L']},
                  'qoi_targets': {'R/Q [Ohm]': 157.0},
                  'eigenmode_config': {'mesh_config': {'h': 18, 'p': 2}},
                  'rerun': True})
    assert cav.tuned is not None
    res = cav.tune_results['qoi']
    assert abs(res['FREQ'] - 801.58) < 0.2
    assert abs(res['QOIS']['R/Q [Ohm]'] - 157.0) < 1.0
    assert 'Req_el' in res['parameters'] and res['parameters']['Req_el'] != MIDCELL[6]


def test_qoi_tune_records_suffixed_variables_for_optimiser(project_dir):
    """The optimiser reads the tuned value via get_tune_value(TUNED VARIABLES[-1]); the
    QoI stage must record the model's SUFFIXED names (Req_el, L_el) like the frequency
    stage, or that read KeyErrors and aborts the whole generation (regression)."""
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cav.set_workspace(os.path.join(project_dir, 'sv'))
    cav.tune.run({'freqs': 801.58, 'cell_type': {'end-cell': ['Req', 'L']},
                  'qoi_targets': {'R/Q [Ohm]': 157.0},
                  'eigenmode_config': {'mesh_config': {'h': 18, 'p': 2}}})
    tv = cav.tune_results['qoi']['TUNED VARIABLES']
    assert tv and all(v.endswith(('_m', '_el', '_er')) for v in tv), tv
    # the exact optimiser read path (optimisation.py get_tune_value(tuned_vars[-1]))
    assert cav.tuned.get_tune_value(tv[-1]) == cav.tuned.parameters[tv[-1]]


# Ri=72 makes the end cup reachable at the shared Req (the staged tune needs a feasible geometry).
_CELL_72 = [62.22, 66.13, 30.22, 23.11, 72, 93.5, 171.20]


def test_staged_qoi_tune_reports_no_solution(project_dir):
    """A 5-cell whose mid cups already exceed the requested total R/Q has no solution;
    the staged tune stops cleanly (no tuned cavity, status 'failed') not a bad geometry."""
    cav = EllipticalCavity(5, _CELL_72, _CELL_72, _CELL_72, beampipe='both')
    cav.set_workspace(os.path.join(project_dir, 'ns'))
    cav.tune.run({'freqs': 801.58, 'qoi_targets': {'R/Q [Ohm]': 300},
                  'cell_type': {'mid-cell': 'Req', 'end-cell': ['L', 'A']},
                  'eigenmode_config': {'mesh_config': {'h': 18, 'p': 2}}})
    assert cav.tuned is None
    status = json.load(open(os.path.join(cav.self_dir, 'tuned', 'tune_info', 'tune_status.json')))
    assert status['status'] == 'failed'


def test_staged_qoi_tune_hits_total(project_dir):
    """Staged n>2 tune lands the assembled total R/Q within a few % of target (cup
    additivity) and records both per-cup stages on the convergence."""
    cav = EllipticalCavity(5, _CELL_72, _CELL_72, _CELL_72, beampipe='both')
    cav.set_workspace(os.path.join(project_dir, 'st5'))
    cav.tune.run({'freqs': 801.58, 'qoi_targets': {'R/Q [Ohm]': 450},
                  'cell_type': {'mid-cell': 'Req', 'end-cell': ['L', 'A']},
                  'eigenmode_config': {'mesh_config': {'h': 18, 'p': 2}}})
    assert cav.tuned is not None
    st = cav.tune_results['staged']
    assert abs(st['QOIS']['R/Q [Ohm]'] - 450) / 450 < 0.03
    stages = set(cav.tune.convergence['stage'].str.split(':').str[0])
    assert {'mid freq', 'end R/Q'} <= stages


_TESLA_MID = [42, 42, 12, 19, 35, 57.7, 103.353]
_TESLA_END = [40.34, 40.34, 10, 13.5, 39, 55.716, 103.353]
_COARSE = {'mesh_config': {'h': 15, 'p': 2}}


def test_a_one_cell_cavity_tunes_by_any_dimension_of_its_cell(project_dir):
    """A one-cell cavity is built from its two end halves, so writing a mid-cell
    value to A_m alone moved nothing, and every mid-cell tune but Req failed. The
    value now reaches the cell's halves, which stay in step."""
    cav = EllipticalCavity(1, _TESLA_MID, beampipe='none', name='one')
    Study(project_dir).add_cavity(cav, 'one')
    cav.tune.run({'freqs': 1290, 'cell_type': {'mid-cell': 'A'}, 'eigenmode_config': _COARSE})
    assert cav.tune.qois['mid-cell']['FREQ'] == pytest.approx(1290, abs=1e-3)
    p = cav.tuned.parameters
    assert p['A_el'] == p['A_er'] == p['A_m'] != _TESLA_MID[0]


def test_a_mid_cell_stage_solves_the_mid_cell_not_the_end_cells(project_dir):
    """A tuning stage solves one cell, and one cell is built from its END halves.
    The mid-cell stage did not pin them to the mid cell, so a TESLA-like cavity's
    Req was tuned for a cell of its end halves, and a mid-cell A moved nothing."""
    study = Study(project_dir)
    mid_only = EllipticalCavity(1, _TESLA_MID, beampipe='none', name='mid_only')
    three = EllipticalCavity(3, _TESLA_MID, _TESLA_END, _TESLA_END, beampipe='both',
                             name='three')
    study.add_cavity([mid_only, three], ['mid_only', 'three'])
    for cav in (mid_only, three):
        cav.tune.run({'freqs': 1290, 'cell_type': {'mid-cell': 'Req'},
                      'eigenmode_config': _COARSE})
    assert (three.tuned.parameters['Req_m']
            == pytest.approx(mid_only.tuned.parameters['Req_m'], abs=1e-4))

    three.tune.run({'freqs': 1290, 'cell_type': {'mid-cell': 'A'}, 'eigenmode_config': _COARSE})
    assert three.tune.qois['mid-cell']['FREQ'] == pytest.approx(1290, abs=1e-3)
    assert three.tuned.parameters['A_el'] == _TESLA_END[0]      # the end cells keep theirs
