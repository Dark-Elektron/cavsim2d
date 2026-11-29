"""Unit tests for the unified geometry Profile blueprint + native netgen mesh."""
import os
import matplotlib.pyplot as plt
import numpy as np
import pytest

pytest.importorskip("ngsolve")
pytest.importorskip("netgen")

from ngsolve import CoefficientFunction, Integrate, Mesh

from scipy.special import jn_zeros

from cavsim2d import EllipticalCavity, EllipticalCavityFlatTop, Pillbox, SplineCavity, Study
from cavsim2d.constants import c0
from cavsim2d.geometry import Profile
from cavsim2d.geometry.contours import quarter_cell_profile, DegenerateGeometry
from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP, get_boundary_nodes


def test_profile_meshes_with_tagged_boundaries():
    """A simple box profile meshes natively with its edge tags preserved."""
    p = (Profile()
         .start(0, 0)
         .line_to(0, 0.1, 'PMC')
         .line_to(0.2, 0.1, 'PEC')
         .line_to(0.2, 0, 'PMC')
         .close('AXI'))
    mesh = p.mesh(maxh=0.03, order=1)
    assert set(mesh.GetBoundaries()) == {'AXI', 'PEC', 'PMC'}
    for name in ('AXI', 'PEC', 'PMC'):
        assert len(get_boundary_nodes(mesh, name)) > 0


def test_profile_collinear_split_boundaries():
    """Collinear adjacent segments with *different* tags (e.g. a beam aperture
    and the metal end plate share a plane) must keep distinct boundaries — OCC
    healing strips edge names, so naming is done on the mesh by geometry."""
    p = (Profile()
         .start(0, 0)
         .line_to(0, 0.02, 'PMC')     # aperture (collinear with next)
         .line_to(0, 0.1, 'PEC')      # end plate (same z as aperture)
         .line_to(0.2, 0.1, 'PEC')
         .line_to(0.2, 0, 'PMC')
         .close('AXI'))
    mesh = p.mesh(maxh=0.03, order=1)
    assert set(mesh.GetBoundaries()) == {'AXI', 'PEC', 'PMC'}
    # both the aperture (PMC) and plate (PEC) regions must be present
    assert len(get_boundary_nodes(mesh, 'PMC')) > 0
    assert len(get_boundary_nodes(mesh, 'PEC')) > 0


def assert_meshes_natively(cav, maxh=0.02, order=2, boundaries=('AXI', 'PEC', 'PMC')):
    """Prove the solver takes the native Profile path, not the gmsh fallback.

    Point ``geo_filepath`` at a file that does not exist: had ``_build_mesh``
    fallen back to the gmsh importer the call would fail, so a mesh coming back
    is proof the Profile branch ran.
    """
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP
    assert cav.profile() is not None, f"{type(cav).__name__} exposes no profile()"
    cav.geo_filepath = 'does-not-exist.geo'
    mesh = NGSolveMEVP()._build_mesh(cav, maxh, order)
    assert mesh.ne > 0
    assert set(mesh.GetBoundaries()) == set(boundaries)
    return mesh


def test_pillbox_meshes_natively():
    from cavsim2d import Pillbox
    assert_meshes_natively(Pillbox(1, [100, 100, 20, 0, 0], beampipe='none'))
    assert_meshes_natively(Pillbox(2, [100, 100, 20, 20, 30], beampipe='both'))


def test_a_move_to_the_current_point_adds_no_segment():
    """A zero-length segment bounds nothing, and OCC kills the process on one (an
    access violation, not an exception), so a profile never holds one."""
    p = (Profile()
         .start(0, 0)
         .line_to(0, 0.1, 'PMC')
         .line_to(0, 0.1, 'PEC')           # goes nowhere: dropped
         .line_to(0.2, 0.1, 'PEC')
         .line_to(0.2, 0, 'PMC')
         .line_to(0.2, 0, 'PMC')           # nowhere again
         .close('AXI'))
    assert len(p._segs) == 4
    assert p.mesh(maxh=0.03).ne > 0


def _pillbox_monopoles(project_dir, name, n_cells, dims, beampipe):
    cav = Pillbox(n_cells, dims, beampipe=beampipe, name=name)
    cav.set_workspace(os.path.join(project_dir, name))
    cav.eigenmode.run({'mesh_config': {'h': 8, 'p': 3}, 'n_modes': n_cells + 1})
    df = cav.eigenmode.qois_df
    return df[df['m'] == 0].sort_values('freq [MHz]')['freq [MHz]'].to_numpy()


def test_butted_pillbox_cells_share_an_infinitely_thin_wall(project_dir):
    """``S = 0`` butts the cells, as the docstring says: the end plates of neighbouring
    cells coincide, netgen meshes them as a slit (a wall of zero thickness), and the
    passband is the limit of a vanishing drift. It used to kill the process inside
    OCC, on the zero-length drift segment."""
    assert_meshes_natively(Pillbox(2, [100, 100, 20, 0, 50], beampipe='both'))
    butted = _pillbox_monopoles(project_dir, 'butted', 2, [100, 100, 20, 0, 50], 'both')
    thin = _pillbox_monopoles(project_dir, 'thin', 2, [100, 100, 20, 0.01, 50], 'both')
    assert butted[0] == pytest.approx(thin[0], rel=1e-4)       # 0-mode
    # the pi-mode feels the knife edge at the iris, which a 10 um drift resolves
    # better at this mesh; the gap closes as h shrinks
    assert butted[1] == pytest.approx(thin[1], rel=5e-4)


def test_closed_pillbox_matches_tm010(project_dir):
    """``Ri = 0`` closes the end plates: the aperture segments have no length and
    are dropped, leaving a closed cylinder whose TM010 frequency is
    2.405 c / (2 pi R)."""
    f = _pillbox_monopoles(project_dir, 'closed', 1, [100, 100, 0, 0, 0], 'none')
    assert f[0] == pytest.approx(jn_zeros(0, 1)[0] * c0 / (2 * np.pi * 0.1) / 1e6, rel=1e-6)


def test_pillbox_profile_native_matches_gmsh(project_dir):
    """The native-profile pillbox eigenmode matches the gmsh-path result."""
    from cavsim2d import Study, Pillbox
    cavs = Study(project_dir)
    pb = Pillbox(1, [100, 100, 20, 0, 0], beampipe='none')
    assert pb.profile() is not None          # else this silently tests gmsh
    cavs.add_cavity([pb], ['PB'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
    pb.get_eigenmode_qois()
    # gmsh path historically gave ~1159.6 MHz (analytic TM010 for R=100mm+aperture)
    assert abs(pb.eigenmode_qois['freq [MHz]'] - 1159.6) < 2.0


TESLA = [42, 42, 12, 19, 35, 57.7, 103.353]


def test_elliptical_profile_exact_ellipse_arcs():
    """A symmetric single-cell elliptical cavity builds a native profile whose
    iris/equator arcs are exact conics, and meshes with its tags intact."""
    from cavsim2d import EllipticalCavity
    cav = EllipticalCavity(1, TESLA, TESLA, TESLA, beampipe='none')
    prof = cav.profile()
    assert prof is not None
    assert sum(s['kind'] == 'ellipse' for s in prof._segs) == 4  # 2 iris + 2 equator
    mesh = prof.mesh(maxh=0.02, order=3)
    assert set(mesh.GetBoundaries()) == {'AXI', 'PEC', 'PMC'}


def test_elliptical_profile_covers_multicell_and_asymmetric():
    """Multicell, asymmetric end cells and one-sided beampipes are all native now."""
    from cavsim2d import EllipticalCavity
    end = list(TESLA)
    end[5] = 60.0                                    # different half-cell length
    for n, mid, el, er, bp in [(2, TESLA, TESLA, TESLA, 'both'),
                               (3, TESLA, TESLA, TESLA, 'none'),
                               (1, TESLA, end, TESLA, 'both'),
                               (1, TESLA, TESLA, TESLA, 'left')]:
        cav = EllipticalCavity(n, mid, el, er, beampipe=bp)
        prof = cav.profile()
        assert prof is not None, (n, bp)
        # every cell contributes 4 exact ellipse arcs (2 iris + 2 equator)
        assert sum(s['kind'] == 'ellipse' for s in prof._segs) == 4 * n


def test_elliptical_profile_returns_none_when_degenerate():
    """No tangent solution -> profile() returns None so the gmsh writer reports it.

    Note this covers only sets the tangent solver *fails* on (fsolve does not
    converge). Physically silly but solvable sets — e.g. Req < Ri — still return a
    contour; the profile layer does not validate them.
    """
    from cavsim2d import EllipticalCavity
    bad = [200, 42, 12, 19, 35, 57.7, 103.353]       # equator semi-axis A far too large
    assert EllipticalCavity(1, bad, bad, bad, beampipe='none').profile() is None


def test_elliptical_meshes_natively():
    from cavsim2d import EllipticalCavity
    assert_meshes_natively(EllipticalCavity(1, TESLA, TESLA, TESLA, beampipe='none'))
    assert_meshes_natively(EllipticalCavity(1, TESLA, TESLA, TESLA, beampipe='both'))


def test_elliptical_profile_native_matches_gmsh(project_dir):
    """Native exact-ellipse TESLA 1-cell reproduces the gmsh-path eigenmode."""
    from cavsim2d import Study, EllipticalCavity
    cavs = Study(project_dir)
    cav = EllipticalCavity(1, TESLA, TESLA, TESLA, beampipe='none')
    assert cav.profile() is not None          # else this silently tests gmsh
    cavs.add_cavity([cav], ['TESLA'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
    cav.get_eigenmode_qois()
    qois = cav.eigenmode_qois
    assert abs(qois['freq [MHz]'] - 1300.17) < 0.5
    assert abs(qois['R/Q [Ohm]'] - 113.47) < 0.5
    assert abs(qois['G [Ohm]'] - 271.0) < 1.0


def test_multipac_export_writes_contour(tmp_path):
    """The Multipac exporter is reachable from the public API and emits a contour."""
    from cavsim2d import EllipticalCavity
    cav = EllipticalCavity(1, TESLA, TESLA, TESLA, beampipe='both')
    out = tmp_path / 'geodata.n'
    cav.export_multipac(str(out), plot=False)
    rows = [ln.split() for ln in out.read_text().strip().split('\n')]
    assert len(rows) > 50
    assert all(len(r) >= 2 for r in rows)          # (z, r) pairs at minimum
    assert max(float(r[1]) for r in rows) > 0.0    # non-degenerate radius


def test_geometry_package_is_the_single_home():
    """Geometry lives under cavsim2d.geometry; the old scattered modules are gone."""
    import importlib
    for mod in ('cavsim2d.geometry.profile', 'cavsim2d.geometry.tangency',
                'cavsim2d.geometry.primitives',
                'cavsim2d.geometry.writers.gmsh', 'cavsim2d.geometry.writers.multipac',
                'cavsim2d.geometry.writers.cst'):
        assert importlib.import_module(mod) is not None
    # The legacy ABCI deck writer (writers.abci + analysis.wakefield.abci_code)
    # was removed — ABCI decks are now written natively by Cavity._write_abc.
    # geometry.plotting traced the elliptical contour a second time to draw it;
    # every geometry plot now draws the model's Profile.
    for gone in ('cavsim2d.utils.geometry', 'cavsim2d.analysis.wakefield.geometry',
                 'cavsim2d.analysis.wakefield.abci_geometry',
                 'cavsim2d.geometry.writers.abci',
                 'cavsim2d.analysis.wakefield.abci_code',
                 'cavsim2d.geometry.plotting'):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(gone)


def test_shared_functions_still_reexports():
    """The compatibility shim keeps working for existing user scripts."""
    import cavsim2d.utils.shared_functions as sf
    for name in ('tangent_coords', 'lineTo', 'arcTo', 'add_ellipse',
                 'writeCavityForMultipac', 'write_cst_paramters', 'perturb_geometry'):
        assert callable(getattr(sf, name)), name


FLATTOP = [62.22, 66.13, 30.22, 23.11, 80, 93.5, 171.20, 20]
GUN_SHAPE = {'geometry': {
    'y1': 1.5e-2, 'R2': 3e-2, 'T2': 0.7853981633974483, 'L3': 24e-2,
    'R4': 5e-2, 'L5': 11e-2, 'R6': 6e-2, 'L7': 19e-2, 'R8': 4e-2,
    'T9': 0.13962634015954636, 'R10': 3e-2, 'T10': 0.6981317007977318,
    'L11': 5e-2, 'R12': 3e-2, 'L13': 3e-2, 'R14': 3e-2, 'x': 1e-2}}


def test_flattop_meshes_natively():
    from cavsim2d import EllipticalCavityFlatTop
    for n, bp in ((1, 'both'), (1, 'none'), (2, 'both'), (3, 'left')):
        assert_meshes_natively(EllipticalCavityFlatTop(n, FLATTOP, FLATTOP, FLATTOP, beampipe=bp))


def test_flattop_with_zero_flat_equals_elliptical(project_dir):
    """The flat-top builder degenerates exactly to the plain elliptical contour.

    This is the flat top's only ground truth: its `.geo` writer emits no file at
    all, so there is no gmsh path to compare against.
    """
    from cavsim2d import Study, EllipticalCavity, EllipticalCavityFlatTop
    base = FLATTOP[:7]

    def freq(cav, tag):
        cavs = Study(os.path.join(project_dir, tag))
        cavs.add_cavity([cav], [tag])
        cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
        cav.get_eigenmode_qois()
        return cav.eigenmode_qois['freq [MHz]']

    f_ft = freq(EllipticalCavityFlatTop(1, base + [0], base + [0], base + [0], beampipe='both'), 'ft')
    f_el = freq(EllipticalCavity(1, base, base, base, beampipe='both'), 'el')
    assert abs(f_ft - f_el) < 1e-3


def test_flattop_frequency_falls_as_flat_lengthens(project_dir):
    from cavsim2d import Study, EllipticalCavityFlatTop
    base = FLATTOP[:7]
    freqs = []
    for l in (0, 20, 40):
        cav = EllipticalCavityFlatTop(1, base + [l], base + [l], base + [l], beampipe='both')
        cavs = Study(os.path.join(project_dir, f'l{l}'))
        cavs.add_cavity([cav], [f'l{l}'])
        cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
        cav.get_eigenmode_qois()
        freqs.append(cav.eigenmode_qois['freq [MHz]'])
    assert freqs[0] > freqs[1] > freqs[2]


def test_rfgun_meshes_natively_with_exact_circular_arcs():
    from cavsim2d import RFGun
    gun = RFGun(GUN_SHAPE)
    prof = gun.profile()
    assert prof is not None
    assert sum(s['kind'] == 'arc' for s in prof._segs) == 8      # 8 circular arcs
    assert prof.points[-1][1] == pytest.approx(0.0, abs=1e-12)   # closes on the axis
    assert_meshes_natively(gun)


def test_circular_waveguide_meshes_natively():
    """The waveguide has no PMC region — all three walls are PEC, per its .geo."""
    from cavsim2d import CircularWaveguide
    assert_meshes_natively(CircularWaveguide(100.0, 150.0), boundaries=('AXI', 'PEC'))


def test_circular_waveguide_matches_analytic_tm010(project_dir):
    from scipy.special import jn_zeros
    from cavsim2d import Study, CircularWaveguide
    R = 100.0
    cw = CircularWaveguide(R, 150.0)
    assert cw.profile() is not None          # else this silently tests gmsh
    cavs = Study(project_dir)
    cavs.add_cavity([cw], ['CW'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
    cw.get_eigenmode_qois()
    analytic = jn_zeros(0, 1)[0] * 299792458.0 / (2 * np.pi * R * 1e-3) / 1e6
    assert abs(cw.eigenmode_qois['freq [MHz]'] - analytic) / analytic < 2e-3


SPLINE_GEOM = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
               'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}


def test_spline_to_bezier_and_bspline_mesh_natively():
    from cavsim2d import SplineCavity
    for kind in ('BSpline', 'Bezier'):
        cav = SplineCavity({'geometry': dict(SPLINE_GEOM)}, kind=kind)
        assert_meshes_natively(cav)


def test_bspline_bezier_decomposition_is_exact():
    """netgen's BSplineCurve is unclamped, so we decompose into Bezier arcs.

    The decomposition must reproduce the clamped B-spline exactly, otherwise the
    native wall would silently differ from the gmsh one.
    """
    from scipy.special import comb
    poles = [(0.0, 0.035), (0.0, 0.070), (0.030, 0.103),
             (0.085, 0.103), (0.115, 0.070), (0.115, 0.035)]
    p = Profile().start(*poles[0])
    p.spline_to(poles[1:], 'PEC', kind='bspline', degree=3)
    seg = p._segs[0]

    segments = Profile._bspline_to_bezier(poles, 3)
    assert np.allclose(segments[0][0], poles[0])     # clamped: starts on the contour
    assert np.allclose(segments[-1][-1], poles[-1])  # and ends on it

    def bezier(pl, t):
        pl = np.asarray(pl)
        m = len(pl) - 1
        i = np.arange(m + 1)
        return (comb(m, i) * (t ** i) * ((1 - t) ** (m - i))) @ pl

    ref = np.array(Profile._spline_points(seg, p._pts, n=401))
    n = len(segments)
    got = np.array([bezier(segments[min(int(u * n), n - 1)], u * n - min(int(u * n), n - 1))
                    for u in np.linspace(0, 1, 401)])
    assert np.abs(got - ref).max() < 1e-12


def test_spline_kind_alias_and_unknown():
    """'Berzier' was the old default and matched no branch -> a wall-less .geo."""
    from cavsim2d import SplineCavity
    assert SplineCavity({'geometry': dict(SPLINE_GEOM)}, kind='Berzier').spline_kind() == 'bezier'
    assert SplineCavity({'geometry': dict(SPLINE_GEOM)}, kind='Bezier').spline_kind() == 'bezier'
    assert SplineCavity({'geometry': dict(SPLINE_GEOM)}, kind='BSpline').spline_kind() == 'bspline'
    bad = SplineCavity({'geometry': dict(SPLINE_GEOM)}, kind='nonsense')
    assert bad.spline_kind() is None
    assert bad.profile() is None                      # falls back; writer then raises


def test_spline_control_polygons_placement():
    """control_polygons() returns one placed control polygon per cell, in metres,
    each following the previous along z — the poles profile() splines through."""
    from cavsim2d import SplineCavity
    cav = SplineCavity({'geometry': dict(SPLINE_GEOM), 'n_cells': 2}, kind='Bezier')
    polys = cav.control_polygons()
    assert len(polys) == 2 and all(p.shape == (6, 2) for p in polys)
    # cell 0 spans p0..p5 in z; cell 1 begins where cell 0 ended (iris to iris)
    assert polys[0][0][0] == pytest.approx(0.0)
    assert polys[0][-1][0] == pytest.approx(0.115)           # 115 mm -> m
    assert polys[1][0][0] == pytest.approx(polys[0][-1][0])  # cells connect
    # not a valid control-point set -> None (never raises)
    assert SplineCavity({'geometry': {'p0': [0, 35]}}, kind='Bezier').control_polygons() is None


def test_plot_geometry_overlays_spline_control_points():
    """cav.plot('geometry') overlays the control points + connecting polygon for a
    spline by default; control_points=False hides them; a non-spline no-ops."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from cavsim2d import SplineCavity, EllipticalCavity

    def _cp_lines(ax):
        return [ln for ln in ax.lines
                if ln.get_linestyle() == '--' and ln.get_marker() == 'o']

    cav = SplineCavity({'geometry': dict(SPLINE_GEOM), 'n_cells': 2,
                        'beampipe': 'both', 'beampipe_length': 40}, kind='Bezier')
    ax = cav.plot('geometry', show=False)                    # default -> shown
    cps = _cp_lines(ax)
    assert len(cps) == 2                                     # one polyline per cell
    # the overlay sits in the same shifted-mm frame as the wall (aligned, not at 0)
    wz = ax.lines[0].get_data()[0]
    cz = cps[0].get_data()[0]
    assert wz.min() <= cz.min() and cz.max() <= wz.max()
    plt.close('all')
    # left-aligned frame: the first control point sits after the 40 mm left pipe
    ax = cav.plot('geometry', show=False, center=False)
    assert _cp_lines(ax)[0].get_data()[0].min() == pytest.approx(40.0)
    plt.close('all')

    ax = cav.plot('geometry', show=False, control_points=False)
    assert _cp_lines(ax) == []
    plt.close('all')

    ax = cav.plot('geometry', show=False, mirror=True)       # mirrored -> 2 per cell
    assert len(_cp_lines(ax)) == 4
    plt.close('all')

    # a model without control points never crashes, even when explicitly asked
    mid = [42, 42, 12, 19, 35, 57.7, 103.3]
    ec = EllipticalCavity(1, mid, mid, mid, beampipe='none')
    ax = ec.plot('geometry', show=False, control_points=True)
    assert _cp_lines(ax) == []
    plt.close('all')


def test_spline_wall_length_matches_the_true_curve():
    """The native wall reproduces the analytic arc length of the spline.

    Covers the 2-cell B-spline, where repeating the control polygon puts a genuine
    stationary corner at the iris. gmsh rounds that corner off (its wall comes out
    ~0.5% short); the native path resolves it.
    """
    from ngsolve import Integrate, CF, BND
    from cavsim2d import SplineCavity
    cav = SplineCavity({'geometry': dict(SPLINE_GEOM), 'n_cells': 2}, kind='BSpline')
    prof = cav.profile()
    seg = [s for s in prof._segs if s['kind'] == 'spline'][0]
    pts = np.array(Profile._spline_points(seg, prof._pts, n=200001))
    true_length = np.sum(np.hypot(*np.diff(pts, axis=0).T))

    mesh = prof.mesh(maxh=0.01, order=3)
    wall = Integrate(CF(1), mesh, BND, definedon=mesh.Boundaries('PEC'))
    assert abs(wall - true_length) / true_length < 1e-5


def test_spline_cavity_eigenmode(project_dir):
    from cavsim2d import Study, SplineCavity
    cavs = Study(project_dir)
    cav = SplineCavity({'geometry': dict(SPLINE_GEOM)}, kind='Bezier')
    assert cav.profile() is not None          # else this silently tests gmsh
    cavs.add_cavity(cav, 'SC')
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
    cav.get_eigenmode_qois()
    # gmsh path gives 1534.0399 MHz for this Bezier wall; native matches to 1e-4 %
    assert abs(cav.eigenmode_qois['freq [MHz]'] - 1534.04) < 0.5


def test_stationary_corner_raises_actionable_error():
    """netgen's high-order curving can fail at a spline's stationary corner.

    The raw OCC exception is `Standard_OutOfRange`, which says nothing. Profile
    detects the corner and explains it instead. netgen 6.2.2506 fails there;
    6.2.2608 curves the corner, and then the mesh must simply be usable.
    """
    from cavsim2d import SplineCavity
    cav = SplineCavity({'geometry': dict(SPLINE_GEOM), 'n_cells': 2}, kind='BSpline')
    prof = cav.profile()
    corners = prof._stationary_corners()
    assert len(corners) == 1
    assert corners[0] == pytest.approx((0.115, 0.0466667), abs=1e-6)

    try:
        mesh = prof.mesh(maxh=0.004, order=3)
    except RuntimeError as exc:
        assert 'stationary corner' in str(exc)
    else:
        assert mesh.ne > 0

    # smooth contours report no corners and still mesh at a fine order
    for kind, n in (('Bezier', 2), ('BSpline', 1)):
        smooth = SplineCavity({'geometry': dict(SPLINE_GEOM), 'n_cells': n}, kind=kind).profile()
        assert smooth._stationary_corners() == []
        assert smooth.mesh(maxh=0.004, order=4).ne > 0


def test_non_spline_profiles_have_no_stationary_corners():
    from cavsim2d import EllipticalCavity, Pillbox
    assert EllipticalCavity(2, TESLA, TESLA, TESLA, beampipe='both').profile()._stationary_corners() == []
    assert Pillbox(1, [100, 100, 20, 0, 0], beampipe='none').profile()._stationary_corners() == []


# --- per-half-cell (multicell) representation --------------------------------

def test_half_cells_uniform_reproduces_the_wrapper_contour():
    """The half-cell builder is behaviour-preserving for uniform mid-cells."""
    from cavsim2d import EllipticalCavity
    from cavsim2d.geometry.contours import elliptical_profile
    end = [40, 40, 10, 21, 37, 56.0, 103.353]
    for n, el, er, bp in ((1, TESLA, TESLA, 'both'), (2, TESLA, TESLA, 'both'),
                          (3, TESLA, TESLA, 'none'), (2, end, TESLA, 'left')):
        cav = EllipticalCavity(n, TESLA, el, er, beampipe=bp)
        assert cav.half_cells().shape == (2 * n, 7)
        wrapper = elliptical_profile([v * 1e-3 for v in TESLA], [v * 1e-3 for v in el],
                                     [v * 1e-3 for v in er], n, bp)
        assert np.allclose(np.array(wrapper.points), np.array(cav.profile().points), atol=1e-15)


def test_half_cells_enforces_equator_and_iris_continuity():
    """Req is shared within a cell, Ri across the iris between adjacent cells."""
    from cavsim2d import EllipticalCavity
    from cavsim2d.geometry.contours import continuity_violations
    cav = EllipticalCavity(3, TESLA, TESLA, TESLA, beampipe='both')
    assert continuity_violations(cav.half_cells()) == []

    bad_req = cav.half_cells()
    bad_req[1, 6] = 99.0
    with pytest.raises(ValueError, match='Req mismatch'):
        cav.set_half_cells(bad_req)

    bad_ri = cav.half_cells()
    bad_ri[2, 4] = 33.0                       # one side of an iris only
    with pytest.raises(ValueError, match='Ri mismatch'):
        cav.set_half_cells(bad_ri)

    with pytest.raises(ValueError, match='shape'):
        cav.set_half_cells(np.zeros((3, 7)))


def test_half_cells_let_each_cell_vary_independently():
    from cavsim2d import EllipticalCavity
    cav = EllipticalCavity(3, TESLA, TESLA, TESLA, beampipe='both')
    hc = cav.half_cells()
    hc[1, 4] = hc[2, 4] = 33.0                # iris cell1|cell2
    hc[3, 4] = hc[4, 4] = 33.0                # iris cell2|cell3
    hc[2, 6] = hc[3, 6] = 104.5               # cell2's own equator
    cav.set_half_cells(hc)

    prof = cav.profile()
    assert prof is not None
    assert sum(s['kind'] == 'ellipse' for s in prof._segs) == 12   # 4 per cell
    mesh = prof.mesh(maxh=0.02, order=3)
    assert set(mesh.GetBoundaries()) == {'AXI', 'PEC', 'PMC'}

    cav.set_half_cells(None)                  # revert to the parameter-derived geometry
    assert np.allclose(cav.half_cells()[:, 4], 35.0)


def test_non_elliptical_models_have_no_half_cells():
    from cavsim2d import Pillbox
    pb = Pillbox(1, [100, 100, 20, 0, 0], beampipe='none')
    with pytest.raises(NotImplementedError, match='half-cell'):
        pb.half_cells()


def test_independent_cells_change_the_eigenmode(project_dir):
    """A narrower middle iris must lower the frequency and raise R/Q."""
    from cavsim2d import Study, EllipticalCavity

    def freq_rq(tag, mutate=None):
        cav = EllipticalCavity(3, TESLA, TESLA, TESLA, beampipe='both')
        cavs = Study(os.path.join(project_dir, tag))
        cavs.add_cavity([cav], [tag])
        if mutate:
            hc = cav.half_cells()
            mutate(hc)
            cav.set_half_cells(hc)
        cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
        cav.get_eigenmode_qois()
        return cav.eigenmode_qois['freq [MHz]'], cav.eigenmode_qois['R/Q [Ohm]']

    def narrow_middle_irises(hc):
        hc[1, 4] = hc[2, 4] = 33.0
        hc[3, 4] = hc[4, 4] = 33.0

    f0, rq0 = freq_rq('uniform')
    f1, rq1 = freq_rq('percell', narrow_middle_irises)
    assert f1 < f0 - 1.0
    assert rq1 > rq0 + 1.0


def test_ellipse_segment_points_run_from_i0_to_i1():
    """`_ellipse_points` sorts its parameter span, which reversed the sweep when
    it ran in the decreasing-parameter direction. The output must start at the
    segment's i0 endpoint, or a walk over consecutive segments jumps."""
    import numpy as np
    # a quarter ellipse whose endpoint parametrisation decreases along i0->i1
    p = Profile().start(0.0, 0.03)
    p.ellipse_arc_to(0.05, 0.0, center=(0.0, 0.0), semi_z=0.05, semi_r=0.03, boundary='PEC')
    p.line_to(0.0, 0.0, 'AXI')
    p.close('PMC')
    seg = next(s for s in p._segs if s['kind'] == 'ellipse')
    pts = p._ellipse_points(seg, p._pts, n=20)
    assert np.allclose(pts[0], p._pts[seg['i0']], atol=1e-9)
    assert np.allclose(pts[-1], p._pts[seg['i1']], atol=1e-9)


def test_elliptical_contour_is_a_continuous_path():
    """contour_points must trace an unbroken polyline; a reversed ellipse segment
    left a chord-length jump that showed up as a diagonal across each cell dome."""
    import numpy as np
    from cavsim2d import EllipticalCavity
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    cav = EllipticalCavity(2, tesla, tesla, tesla, beampipe='none')
    pts = np.asarray(cav.profile().contour_points(2e-3, skip=('AXI',)))
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    # the longest real segment drawn with two points is the iris aperture (Ri);
    # any bigger step is a discontinuity (the equator chord is ~0.08 m)
    assert steps.max() < 0.04, f'contour jump of {steps.max()*1e3:.1f} mm'


def test_plot_geometry_works_for_every_cavity_type():
    """plot('geometry') is geometry-independent: it draws each model's Profile,
    not just the elliptical cell lists (SplineCavity has no `mid_cell`)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from cavsim2d import (EllipticalCavity, EllipticalCavityFlatTop, Pillbox,
                                 RFGun, SplineCavity)
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    geom = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
            'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}
    gun = {'geometry': {'y1': 1.5e-2, 'R2': 3e-2, 'T2': np.deg2rad(45), 'L3': 24e-2,
                        'R4': 5e-2, 'L5': 11e-2, 'R6': 6e-2, 'L7': 19e-2, 'R8': 4e-2,
                        'T9': np.deg2rad(8), 'R10': 3e-2, 'T10': np.deg2rad(40),
                        'L11': 5e-2, 'R12': 3e-2, 'L13': 3e-2, 'R14': 3e-2, 'x': 1e-2}}
    cavs = [EllipticalCavity(2, tesla, tesla, tesla, beampipe='both'),
            EllipticalCavityFlatTop(1, tesla + [20], tesla + [20], tesla + [20], beampipe='both'),
            Pillbox(1, [100, 100, 20, 0, 50], beampipe='both'),
            RFGun(gun),
            SplineCavity({'geometry': dict(geom)}, kind='Bezier')]
    for cav in cavs:
        plt.close('all')
        ax = cav.plot('geometry')
        assert ax is not None and ax.lines, type(cav).__name__
        assert ax.get_xlabel() == '$z$ [mm]'
    plt.close('all')


def test_spline_multicell_tiles_without_gaps_and_honours_beampipe():
    """SplineCavity multicell + beampipe regressions:
    - the constructor dropped `n_cells`/`beampipe` (written to locals, not self);
    - the per-cell shift compounded (used the running last-z), so the 3rd cell of
      a 3-cell spline flew off to the right leaving a gap;
    - profile() ignored the beampipe entirely.
    """
    import numpy as np
    from cavsim2d import SplineCavity
    geom = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
            'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}
    cell_w = 0.115                                   # one cell spans 115 mm

    sc = SplineCavity({'geometry': dict(geom), 'n_cells': 3, 'beampipe': 'both'})
    assert sc.n_cells == 3 and sc.beampipe == 'both'   # constructor kept them

    # the three wall splines tile contiguously: 0->115->230->345 mm
    walls = [s for s in sc.profile()._segs if s['kind'] == 'spline']
    assert len(walls) == 3
    pts = sc.profile()._pts
    for k, s in enumerate(walls):
        assert pts[s['i0']][0] == pytest.approx(k * cell_w, abs=1e-6)
        assert pts[s['i1']][0] == pytest.approx((k + 1) * cell_w, abs=1e-6)

    # beampipe='both' extends the wall past the cells on both ends...
    zmin = min(z for z, _ in sc.profile().contour_points(2e-3, skip=('AXI',)))
    zmax = max(z for z, _ in sc.profile().contour_points(2e-3, skip=('AXI',)))
    assert zmin < 0 and zmax > 3 * cell_w
    # ...and 'none' does not
    sc_none = SplineCavity({'geometry': dict(geom), 'n_cells': 3, 'beampipe': 'none'})
    zs = [z for z, _ in sc_none.profile().contour_points(2e-3, skip=('AXI',))]
    assert min(zs) == pytest.approx(0.0, abs=1e-6)
    assert max(zs) == pytest.approx(3 * cell_w, abs=1e-6)

    # rebuild keeps the settings
    clone = sc.rebuild(sc.parameters)
    assert clone.n_cells == 3 and clone.beampipe == 'both'


def test_spline_mid_and_end_cells_follow_elliptical_rules():
    """SplineCavity 'geometry' may give per-cell control points under
    mid_cell/end_cell_left/end_cell_right, with elliptical-style defaults; a bare
    control-point dict still means 'this cell everywhere'."""
    import numpy as np
    from cavsim2d import SplineCavity
    mid = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
           'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}
    endl = {'p0': [0, 39], 'p1': [0, 70], 'p2': [28, 98],
            'p3': [87, 98], 'p4': [115, 70], 'p5': [115, 39]}

    # flat form: every cell identical (backward compatible)
    flat = SplineCavity({'geometry': dict(mid), 'n_cells': 3})._cell_polys()
    assert len(flat) == 3 and all(np.allclose(c, flat[0]) for c in flat)

    # nested: end cells given, mid in the middle; ends default to mid when omitted
    nested = SplineCavity({'geometry': {'mid_cell': dict(mid), 'end_cell_left': dict(endl)},
                           'n_cells': 5})
    cp = nested._cell_polys()
    assert len(cp) == 5
    assert cp[0][0][1] == 39            # end-left cell used at the left
    assert cp[2][0][1] == 35            # mid cell in the interior
    assert cp[4][0][1] == 35            # end-right omitted -> defaults to mid
    assert nested.profile() is not None

    # only a mid cell, under an alias -> all cells equal
    alias = SplineCavity({'geometry': {'IC': dict(mid)}, 'n_cells': 4})._cell_polys()
    assert len(alias) == 4 and all(np.allclose(c, alias[0]) for c in alias)


def test_nested_spline_create_is_native_only_and_arbitrary_point_count(project_dir):
    """A nested-geometry SplineCavity must not crash in create() (the legacy .geo
    writer only handles a single flat polygon); it stays native-only. Control
    polygons are not restricted to 6 points."""
    from cavsim2d import Study, SplineCavity
    mid = {'p0': [0, 35], 'p1': [43, 51], 'p2': [-52, 136],
           'p3': [167, 136], 'p4': [72, 51], 'p5': [115, 35]}
    oc = {'p0': [0, 35], 'p1': [40, 63], 'p2': [-45, 130],
          'p3': [156, 130], 'p4': [71, 63], 'p5': [111, 35]}
    sc = SplineCavity({'geometry': {'IC': mid, 'OC': oc}, 'n_cells': 9, 'beampipe': 'both'})
    cavs = Study(project_dir)
    cavs.add_cavity([sc], ['S'])                 # used to raise TypeError in write_geometry
    assert sc.geo_filepath is None               # native-only for per-cell geometry
    assert sc.profile() is not None and len(sc._cell_polys()) == 9

    # 5 and 8 control points also build a valid wall (degree = #points - 1 for bezier)
    p5 = {'p0': [0, 35], 'p1': [0, 90], 'p2': [57, 103], 'p3': [115, 90], 'p4': [115, 35]}
    p8 = {f'p{i}': v for i, v in enumerate(
        [[0, 35], [0, 60], [10, 95], [40, 103], [75, 103], [105, 95], [115, 60], [115, 35]])}
    assert SplineCavity({'geometry': p5, 'n_cells': 2}).profile() is not None
    assert SplineCavity({'geometry': p8, 'n_cells': 2}).profile() is not None


def test_spline_reports_a_dispersion_cell_length():
    """SplineCavity defines a cell period, so the dispersion light line is drawn
    for it too (base _cell_length_m returns None -> no light line)."""
    from cavsim2d import SplineCavity
    mid = {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
           'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}
    sc = SplineCavity({'geometry': dict(mid), 'n_cells': 9})
    assert sc._cell_length_m() == pytest.approx(0.115, abs=1e-4)   # mid-cell width, m


def test_rfgun_cathode_beampipe_extends_past_barrel():
    """RFGun(beampipe='left'/'both') adds a cathode beam pipe whose PMC entrance
    face sits UPSTREAM of the barrel's leftmost wall (a pipe that stops short folds
    back on the funnel). The extended geometry must still mesh natively."""
    import numpy as np
    from cavsim2d import RFGun

    gun = {'geometry': {'y1': 1.5e-2, 'R2': 3e-2, 'T2': np.deg2rad(45), 'L3': 24e-2,
                        'R4': 5e-2, 'L5': 11e-2, 'R6': 6e-2, 'L7': 19e-2, 'R8': 4e-2,
                        'T9': np.deg2rad(8), 'R10': 3e-2, 'T10': np.deg2rad(40),
                        'L11': 5e-2, 'R12': 3e-2, 'L13': 3e-2, 'R14': 3e-2, 'x': 1e-2}}
    z_bare = np.array(RFGun(gun, beampipe='none').profile().points)[:, 0].min()
    z_pipe = np.array(RFGun(gun, beampipe='left').profile().points)[:, 0].min()
    assert z_pipe < z_bare                       # pipe entrance is upstream of barrel
    # and the extended geometry still meshes natively
    assert_meshes_natively(RFGun(gun, beampipe='both'), boundaries=('AXI', 'PEC', 'PMC'))


def test_chain_repeats_cavity_into_a_connected_module():
    """chain=N repeats the base cavity N times end-to-end into one MODULE: N times
    the z-length, a single vacuum region, and apertures (PMC) only at the two module
    ends (the internal beam pipes merge into inter-cavity drifts)."""
    from cavsim2d import EllipticalCavity
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP
    mid = [42, 42, 12, 19, 35, 57.7, 103.3]

    def zspan(cav):
        z = np.array(cav.profile().contour_points(1e-3, skip=()))[:, 0]
        return z.max() - z.min()

    single = EllipticalCavity(1, mid, mid, mid, beampipe='both')
    module = EllipticalCavity(1, mid, mid, mid, beampipe='both', chain=3)
    assert module.chain == 3
    assert zspan(module) == pytest.approx(3 * zspan(single), rel=1e-9)

    p = module.profile()
    assert set(p.boundary_names()) == {'AXI', 'PEC', 'PMC'}   # apertures only at the ends
    mesh = NGSolveMEVP()._build_mesh(module, 8e-3, 1)
    assert mesh.GetMaterials() == ('Domain',)                 # one connected region
    assert sorted(set(mesh.GetBoundaries())) == ['AXI', 'PEC', 'PMC']

    # chain=1 is a plain single cavity: chained(1) is a no-op that returns self
    assert EllipticalCavity(1, mid, mid, mid, beampipe='both', chain=1).chain == 1
    base = single.profile()
    assert base.chained(1) is base


def test_chain_module_has_one_coupled_mode_per_cavity(tmp_path):
    """A 3-cavity module resonates as three coupled copies of the single-cavity
    fundamental (a tight passband), not a single mode."""
    from cavsim2d import EllipticalCavity
    mid = [42, 42, 12, 19, 35, 57.7, 103.3]
    module = EllipticalCavity(1, mid, mid, mid, beampipe='both', chain=3)
    module.set_workspace(str(tmp_path / 'module3'))
    module.eigenmode.run(mesh_config={'h': 12, 'p': 2}, n_modes=4)
    f = sorted(module.eigenmode.qois_df.query('m == 0')['freq [MHz]'])
    passband = [x for x in f if x < 1600]                     # the fundamental passband
    assert len(passband) == 3                                # one mode per chained cavity
    assert 1000 < passband[0] and (passband[-1] - passband[0]) < 50   # tight coupling


def test_chain_spacing_controls_the_drift():
    """spacing sets the inter-cavity drift directly (iris-to-iris), disregarding the
    internal beam-pipe stubs. A single value sets every gap, a list sets each of the
    chain-1 gaps, a wrong-length list is rejected, and the module stays one connected
    region. spacing=None reproduces the plain 2*L_bp drift."""
    from cavsim2d import EllipticalCavity
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP
    mid = [42, 42, 12, 19, 35, 57.7, 103.3]

    def zspan(cav):
        z = np.array(cav.profile().contour_points(1e-3, skip=()))[:, 0]
        return z.max() - z.min()

    L_bp = 2 * 57.7e-3                        # elliptical beam pipe = 2 * L_cell (m)
    single = EllipticalCavity(1, mid, mid, mid, beampipe='both')
    core = zspan(single) - 2 * L_bp          # single-cavity body length (m)
    N = 3

    # default keeps both stubs -> drift == 2*L_bp (identical to un-parameterised chain)
    default = EllipticalCavity(1, mid, mid, mid, beampipe='both', chain=N)
    assert zspan(default) == pytest.approx(2 * L_bp + N * core + (N - 1) * 2 * L_bp, rel=1e-9)

    # scalar: every gap is exactly 30 mm
    g = 30.0
    scalar = EllipticalCavity(1, mid, mid, mid, beampipe='both', chain=N, spacing=g)
    assert zspan(scalar) == pytest.approx(2 * L_bp + N * core + (N - 1) * g * 1e-3, rel=1e-9)

    # list: independent gaps of 20 and 80 mm
    per_gap = EllipticalCavity(1, mid, mid, mid, beampipe='both', chain=N,
                               spacing=[20.0, 80.0])
    assert zspan(per_gap) == pytest.approx(2 * L_bp + N * core + (20.0 + 80.0) * 1e-3, rel=1e-9)

    # a multi-value list must have exactly chain-1 entries
    with pytest.raises(ValueError, match="spacing list"):
        EllipticalCavity(1, mid, mid, mid, beampipe='both', chain=N,
                         spacing=[1.0, 2.0, 3.0]).profile()

    # the parameterised module is still one connected region, apertures only at the ends
    mesh = NGSolveMEVP()._build_mesh(scalar, 8e-3, 1)
    assert mesh.GetMaterials() == ('Domain',)
    assert set(scalar.profile().boundary_names()) == {'AXI', 'PEC', 'PMC'}


def test_chain_dict_bundles_count_and_spacing():
    """chain may be a dict {'count': N, 'spacing': gap}, equivalent to the two separate
    kwargs; the dict value wins if both are given, and unknown keys raise."""
    from cavsim2d import EllipticalCavity
    mid = [42, 42, 12, 19, 35, 57.7, 103.3]

    def zspan(cav):
        z = np.array(cav.profile().contour_points(1e-3, skip=()))[:, 0]
        return z.max() - z.min()

    bundled = EllipticalCavity(1, mid, mid, mid, beampipe='both',
                               chain={'count': 4, 'spacing': 60})
    kwargs = EllipticalCavity(1, mid, mid, mid, beampipe='both',
                              chain=4, spacing=60)
    assert bundled.chain == kwargs.chain == 4
    assert bundled.spacing == kwargs.spacing == 60
    assert zspan(bundled) == pytest.approx(zspan(kwargs), rel=1e-12)

    # a list gap survives the dict, count-only leaves the gap unset
    assert EllipticalCavity(1, mid, mid, mid, chain={'count': 3,
                            'spacing': [20, 80]}).spacing == [20, 80]
    assert EllipticalCavity(1, mid, mid, mid, chain={'count': 5}).spacing is None

    # the dict wins over a conflicting kwarg, and unknown keys are rejected
    assert EllipticalCavity(1, mid, mid, mid, chain={'count': 4, 'spacing': 60},
                            spacing=999).spacing == 60
    with pytest.raises(ValueError):
        EllipticalCavity(1, mid, mid, mid, chain={'count': 4, 'spacng': 60})


def test_tangency_vertical_wall_is_not_degenerate():
    """a + A == L gives an exactly vertical wall, a valid design. The old Newton
    solve divided by (y1 - k), which is zero there, and never converged."""
    from cavsim2d.geometry import tangent_coords
    df = tangent_coords(45.7, 42, 12, 19, 35, 57.7, 103.3, 0.0)
    assert df[-2] == 1
    assert np.allclose(df[0], [12.0, 54.0, 12.0, 61.3], atol=1e-9)


def test_tangency_matches_reference_cells_and_rejects_overlap():
    """Real cells reproduce the published tangent points; overlapping ellipses
    are flagged instead of returning a point that is not a tangent."""
    from cavsim2d.geometry import tangent_coords, wall_tangent
    # TESLA mid cell
    x = wall_tangent(42.0, 42.0, 12.0, 19.0, 35.0, 57.652, 103.3536)
    assert np.allclose(x, [11.252618, 47.39946, 16.756541, 70.922374], atol=1e-5)
    # a re-entrant cell (Shemelin et al., delta_e = +50 %): the wall leans back
    L = 299_792_458.0 / 1.3e9 / 4 * 1e3
    x = wall_tangent(56.56, 37.12, 6.50, 7.34, 35.0, L, 97.76)
    assert x[2] < x[0] and x[3] > x[1]
    # iris and equator ellipses overlap: no tangent exists
    assert wall_tangent(58.78, 25.86, 21.29, 26.6, 35.63, 55.68, 104.84) is None
    assert tangent_coords(58.78, 25.86, 21.29, 26.6, 35.63, 55.68, 104.84, 0.0)[-2] != 1


def test_beam_line_radius_ignores_plates_across_the_bore():
    """The m >= 1 beam line sits at half the aperture. A wall edge reaching the
    axis (an end plate) used to set it at half the first mesh node's radius."""
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import beam_line_radius
    # pillbox-with-pipe outline whose right end is a metal plate down to the axis
    p = (Profile()
         .start(0, 0)
         .line_to(0, 0.03, 'PMC')
         .line_to(0.05, 0.03, 'PEC')      # pipe, radius 30 mm
         .line_to(0.05, 0.1, 'PEC')
         .line_to(0.15, 0.1, 'PEC')
         .line_to(0.15, 0, 'PEC')         # plate across the bore
         .close('AXI'))
    mesh = p.mesh(maxh=0.01, order=1)
    assert beam_line_radius(mesh) == pytest.approx(0.015)


def test_quarter_cell_profile_is_a_half_cell_closed_by_an_electric_equator():
    """The per-half-cell tune's model: iris plane (or pipe mouth) magnetic, equator
    plane electric, so only ONE aperture touches the axis."""
    cell = [v * 1e-3 for v in (42, 42, 12, 19, 35, 57.652, 103.3536)]
    for pipe in (0.0, 2 * cell[5]):
        p = quarter_cell_profile(cell, beampipe_length=pipe)
        z, r = np.asarray(p.points).T
        assert z.max() - z.min() == pytest.approx(cell[5] + pipe)
        assert r.max() == pytest.approx(cell[6])
        assert p.boundary_names() == ['AXI', 'PEC', 'PMC']
        left, right = p.end_aperture_segments()
        assert left is not None and right is None


def test_quarter_cell_profile_refuses_a_half_cell_with_no_tangent():
    cell = [v * 1e-3 for v in (42, 42, 12, 19, 35, 20.0, 103.35)]   # A + a > L
    with pytest.raises(DegenerateGeometry):
        quarter_cell_profile(cell)


@pytest.mark.parametrize('cav', [
    EllipticalCavityFlatTop(3, [42, 42, 12, 19, 35, 57.7, 103.353, 20],
                            [42, 42, 12, 19, 35, 57.7, 103.353, 20],
                            [42, 42, 12, 19, 35, 57.7, 103.353, 20], beampipe='both'),
    SplineCavity({'geometry': {'p0': [0, 35], 'p1': [0, 70], 'p2': [30, 103],
                               'p3': [85, 103], 'p4': [115, 70], 'p5': [115, 35]}}),
], ids=['flat top', 'spline'])
def test_profile_write_geo_round_trips_through_gmsh(cav, tmp_path):
    """A .geo written from a profile meshes, through gmsh, to the same domain the
    solver meshes from the profile itself: exact arcs and splines, same boundary
    groups."""
    prof = cav.profile()
    path = prof.write_geo(str(tmp_path / 'geodata.geo'), cav.parameters)
    _, ngmesh, bcs = NGSolveMEVP().load_geo(path, str(tmp_path), maxh=0.01)
    for key, bc in bcs.items():
        ngmesh.SetBCName(key - 1, bc)
    from_geo = Mesh(ngmesh)
    from_geo.Curve(3)
    native = prof.mesh(maxh=0.01, order=3)
    area = [Integrate(CoefficientFunction(1), m, order=8) for m in (native, from_geo)]
    assert area[1] == pytest.approx(area[0], rel=1e-9)
    assert set(from_geo.GetBoundaries()) == set(native.GetBoundaries()) == {'AXI', 'PEC', 'PMC'}


def test_flattop_writes_its_geo(tmp_path):
    """The flat top's .geo writer used to trace the contour and write nothing (its
    to_csv was commented out); it now writes the profile."""
    ft = [42, 42, 12, 19, 35, 57.7, 103.353, 20]
    cav = EllipticalCavityFlatTop(2, ft, ft, ft, beampipe='both', name='ft')
    cav.set_workspace(str(tmp_path / 'ft'))          # writes the geometry
    text = open(cav.geo_filepath).read()
    assert text.count('Ellipse(') == 8                 # two per half-cell
    assert 'Physical Line("PEC")' in text and '//   l_m = 20.0' in text


def test_single_cell_and_study_contour_plots_draw(tmp_path):
    """The one-cell views and the study contour plots used to call a gmsh writer
    that drew nothing: cav.plot(mid_cell=True) showed an empty figure and both
    study plots raised IndexError on ax.lines[-1]."""
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    end = [40.34, 40.34, 10, 13.5, 39, 55.7251, 103.353]
    cav = EllipticalCavity(3, tesla, end, end, beampipe='both', name='tesla')
    for which in ('mid_cell', 'end_cell_left', 'end_cell_right'):
        plt.close('all')
        ax = cav.plot('geometry', show=False, **{which: True})
        z = ax.lines[0].get_xdata()
        assert z.max() - z.min() > 2 * 57.7 - 1e-6, which      # one cell, at least

    study = Study(str(tmp_path / 'study'))
    study.add_cavity(cav, 'tesla')
    plt.close('all')
    ax = study.plot_cavities_contour('all', show=False)
    assert len(ax.lines) == 2                             # the contour and z = 0
    axs = study.plot_cavities_contour_dimension('end', show=False)
    labels = {t.get_text() for t in axs['tesla'].texts} - {''}   # '' = arrows
    assert labels == {'A', 'B', 'a', 'b'}
    plt.close('all')
