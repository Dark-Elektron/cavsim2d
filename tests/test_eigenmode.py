"""Eigenmode regression tests: monopole baseline, m-pole solver vs analytic,
per-polarisation result folders and rerun semantics, legacy-layout fallback."""
import gc
import io
import os
import shutil
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.constants import c as c0

pytest.importorskip("ngsolve")
pytest.importorskip("gmsh")

from conftest import MIDCELL
from cavsim2d import Beampipe, Study, EllipticalCavity, Pillbox, RFGun, SplineCavity
from cavsim2d.models import cavity_plotting
from cavsim2d.solvers.NGSolve import eigen_ngsolve
from cavsim2d.solvers.NGSolve.eigen_ngsolve import (DEFAULT_PINVIT_MAXIT, DEFAULT_PINVIT_TOL,
                                                    NGSolveMEVP, default_direct_solver,
                                                    direct_solver_available, geometry_order,
                                                    suppress_c_stdout_stderr)
from cavsim2d.solvers.solver_objects import DEFAULT_EIGENMODE_CONFIG

TESLA_MID = [42, 42, 12, 19, 35, 57.652, 103.3536]


def _run(project_dir, name='CAV', n_cells=1, config=None):
    cavs = Study(project_dir)
    cav = EllipticalCavity(n_cells, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs.add_cavity([cav], [name])
    cfg = {'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'}
    if config:
        cfg.update(config)
    cavs.run_eigenmode(cfg)
    return cav


def test_mode_count_resolution_defaults_and_aliases():
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP

    class DummyCavity:
        n_cells = 3

    solver = NGSolveMEVP()
    assert solver.requested_n_modes() == 10
    assert solver.requested_n_modes(DummyCavity()) == 5
    assert solver.requested_n_modes(DummyCavity(), {'n_modes': 7}) == 7
    assert solver.requested_n_modes(DummyCavity(), {'nmodes': 8}) == 8
    assert solver.pinvit_n_modes(8) == 24             # default padding: 2 x n_modes
    assert solver.pinvit_n_modes(1) == 3              # ...at least 2
    assert solver.pinvit_n_modes(20) == 50            # ...at most PINVIT_PADDING_CAP
    assert solver.pinvit_n_modes(8, padding=2) == 10  # eigenmode_config['pinvit_padding']
    with pytest.raises(ValueError):
        solver.requested_n_modes(n_modes=0)


def test_monopole_writes_monopole_folder(project_dir):
    cav = _run(project_dir)
    eig = os.path.join(cav.self_dir, 'eigenmode')
    assert os.path.exists(os.path.join(eig, 'monopole', 'qois.json'))
    assert os.path.exists(os.path.join(eig, 'monopole', 'mesh.vol'))
    # flat layout must NOT be written
    assert not os.path.exists(os.path.join(eig, 'qois.json'))


def test_monopole_qois_physical(project_dir):
    cav = _run(project_dir)
    cav.get_eigenmode_qois()
    q = cav.eigenmode_qois
    # ~800 MHz TESLA-like fundamental
    assert 750 < q['freq [MHz]'] < 850
    # copper geometric factor is mesh-independent and ~270 Ohm (P0-1 fix)
    assert 200 < q['G [Ohm]'] < 320
    assert q['R/Q [Ohm]'] > 0
    assert q['Q []'] > 0


def test_qois_df_spans_every_polarisation(project_dir):
    """qois_df flattens the dict-of-dicts results into one filterable table:
    a row per (polarisation, mode), keyed '<m>-<mode>' like the convergence df."""
    cav = _run(project_dir, name='DF',
               config={'polarisation': ['monopole', 'dipole'], 'n_modes': 4})
    df = cav.eigenmode.qois_df

    assert not df.empty
    assert {'m', 'polarisation', 'mode', 'mode_index',
            'freq [MHz]', 'R/Q [Ohm]', 'Q []'}.issubset(df.columns)
    assert set(df['polarisation']) == {'monopole', 'dipole'}
    assert set(df['m']) == {0, 1}
    # polarisation-first composite key, and it is unique per row
    assert {'0-0', '1-0'}.issubset(set(df['mode_index']))
    assert df['mode_index'].is_unique
    # rows really are that polarisation's modes, in order
    mono = df[df.polarisation == 'monopole']
    assert mono['mode'].tolist() == sorted(mono['mode'].tolist())
    assert (mono['freq [MHz]'] > 0).all()

    # a cavity with no eigenmode results yields an empty frame, not an error
    fresh = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    Study(os.path.join(project_dir, 'empty')).add_cavity([fresh], ['E'])
    assert fresh.eigenmode.qois_df.empty


def test_ploss_mesh_independent(project_dir):
    """Regression for P0-1: G must not drift with mesh density."""
    gvals = []
    for hdiv in (15, 30):
        pdir = os.path.join(project_dir, f'h{hdiv}')
        cav = _run(pdir, name=f'H{hdiv}', config={'mesh_config': {'h': hdiv}})
        cav.get_eigenmode_qois()
        gvals.append(cav.eigenmode_qois['G [Ohm]'])
    # < 5% spread across a 2x mesh change (was >10x before the fix)
    assert abs(gvals[0] - gvals[1]) / gvals[0] < 0.05, gvals


def _pillbox_mesh(R, Lz, maxh=0.008):
    """PEC cylinder with the axis at r = 0 (where the 1/r weights are singular)."""
    from ngsolve import Mesh
    from netgen.geom2d import SplineGeometry
    geo = SplineGeometry()
    p = [geo.AppendPoint(*pt) for pt in [(0, 0), (Lz, 0), (Lz, R), (0, R)]]
    geo.Append(['line', p[0], p[1]], bc='AXI')
    geo.Append(['line', p[1], p[2]], bc='PEC')
    geo.Append(['line', p[2], p[3]], bc='PEC')
    geo.Append(['line', p[3], p[0]], bc='PEC')
    return Mesh(geo.GenerateMesh(maxh=maxh))


def _analytic_pillbox(m, R, Lz, n_each=3):
    """Analytic TM_mnp (p>=0) and TE_mnp (p>=1) pillbox frequencies [MHz]."""
    from scipy.special import jn_zeros, jnp_zeros
    c0 = 299792458.0
    tm, te = [], []
    for xmn in jn_zeros(m, n_each):
        for pp in range(3):
            tm.append(c0 / (2*np.pi) * np.sqrt((xmn/R)**2 + (pp*np.pi/Lz)**2) * 1e-6)
    for xpmn in jnp_zeros(m, n_each):
        for pp in range(1, 3):
            te.append(c0 / (2*np.pi) * np.sqrt((xpmn/R)**2 + (pp*np.pi/Lz)**2) * 1e-6)
    return np.sort(np.array(tm)), np.sort(np.array(te))


@pytest.mark.parametrize('m', [0, 1, 2])
def test_pillbox_matches_analytic_for_every_m(m):
    """One formulation solves every azimuthal order against the analytic pillbox
    spectrum — TM *and* TE. The old HCurl-only monopole path could not represent
    the m=0 TE modes at all (see test_monopole_te_modes_are_found)."""
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP
    R, Lz = 0.10, 0.15
    mesh = _pillbox_mesh(R, Lz)

    freqs, _, _ = NGSolveMEVP()._solve_modes(mesh, 2, m, 8)
    freqs = np.sort([f for f in freqs if f > 1.0])   # guard against any residual ~0 mode
    assert len(freqs) >= 3, freqs

    tm, te = _analytic_pillbox(m, R, Lz)
    ana = np.sort(np.concatenate([tm, te]))
    for a in ana[:3]:
        assert np.min(np.abs(freqs - a) / a) < 0.01, (m, a, freqs)


def test_beta_scales_rq_by_the_transit_time_factor(tmp_path):
    """``eigenmode_config['beta']`` is the particle velocity in the voltage integral,
    V = |int E_z exp(i w z / (beta c)) dz|. The field does not depend on beta, so
    R/Q(0.5)/R/Q(1) must equal that ratio of voltages, taken over the solved on-axis
    field. (Not the uniform-field sinc: E_z dips within ~1 mm of the pillbox's
    aperture discs, which shifts the ratio by several percent.)"""
    qois = {}
    for beta in (1.0, 0.5):
        cav = Pillbox(1, [100.0, 100.0, 1.0, 0, 0], beampipe='none')
        cav.set_workspace(str(tmp_path / f'beta_{beta}'))
        cav.eigenmode.run(mesh_config={'h': 20, 'p': 3}, beta=beta)
        qois[beta] = cav.eigenmode.qois
    assert qois[0.5]['freq [MHz]'] == pytest.approx(qois[1.0]['freq [MHz]'], rel=1e-9)

    axis = pd.read_csv(os.path.join(cav.eigenmode.pol_folder(0), 'Ez_0_abs.csv'), sep='\t')
    z, ez = axis['z(0, 0)'].to_numpy(), axis['|Ez(0, 0)|'].to_numpy()
    w = 2 * np.pi * qois[1.0]['freq [MHz]'] * 1e6

    trapz = getattr(np, 'trapezoid', None) or np.trapz      # renamed in numpy 2

    def voltage(beta):
        return abs(trapz(ez * np.exp(1j * w * z / (beta * c0)), z))

    ratio = qois[0.5]['R/Q [Ohm]'] / qois[1.0]['R/Q [Ohm]']
    assert ratio == pytest.approx((voltage(0.5) / voltage(1.0)) ** 2, rel=2e-2)


def test_suppress_c_output_silences_the_descriptors(capfd):
    with suppress_c_stdout_stderr():
        os.write(1, b'hidden\n')
    os.write(1, b'shown\n')
    out = capfd.readouterr().out
    assert 'hidden' not in out and 'shown' in out


@pytest.mark.parametrize('stream', [None, 'no-fileno'])
def test_suppress_c_output_without_real_streams(monkeypatch, stream):
    """Under pythonw sys.__stdout__ is None, and some consoles hand Python a
    stream without a file descriptor: meshing must not fail on either."""
    monkeypatch.setattr(sys, '__stdout__', None if stream is None else io.StringIO())
    with suppress_c_stdout_stderr():
        pass


def test_beta_outside_zero_one_is_refused(tmp_path):
    cav = Pillbox(1, [100.0, 100.0, 1.0, 0, 0], beampipe='none')
    cav.set_workspace(str(tmp_path / 'bad_beta'))
    with pytest.raises(ValueError, match="'beta'"):
        cav.eigenmode.run(beta=1.5)


def test_monopole_te_modes_are_found():
    """The monopole spectrum must contain the TE_0np modes.

    An HCurl-only (E_r, E_z) formulation has no azimuthal unknown, so a mode
    whose E is purely azimuthal is structurally invisible to it: the monopole
    solve silently returned TM modes only. The unified product space carries
    u_phi = r*E_phi, so the TE modes appear — and they carry no acceleration.
    """
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP
    R, Lz = 0.10, 0.15
    mesh = _pillbox_mesh(R, Lz)

    freqs, gfu_E, _ = NGSolveMEVP()._solve_modes(mesh, 2, 0, 10)
    freqs = np.array(sorted(f for f in freqs if f > 1.0))

    tm, te = _analytic_pillbox(0, R, Lz)
    # every low TM mode is still there (no regression) ...
    for a in tm[:3]:
        assert np.min(np.abs(freqs - a) / a) < 0.01, ('TM', a, freqs)
    # ... and the TE modes, which the HCurl-only formulation could never find
    for a in te[:2]:
        assert np.min(np.abs(freqs - a) / a) < 0.01, ('TE', a, freqs)

    # a TE mode is purely azimuthal: its in-plane block is zero, so it cannot
    # accelerate. Identify it by matching the lowest analytic TE frequency.
    from ngsolve import Integrate, InnerProduct, Conj, y
    i_te = int(np.argmin(np.abs(freqs - te[0])))
    u_gf, uphi_gf = gfu_E[i_te].components
    e_inplane = abs(Integrate(y * InnerProduct(u_gf, Conj(u_gf)), mesh))
    e_phi = abs(Integrate(1 / y * uphi_gf * Conj(uphi_gf), mesh))
    assert e_inplane < 1e-6 * e_phi, (e_inplane, e_phi)


def test_surface_resistance_helper():
    """Rs from conductivity vs a fixed override; the SRF path bypasses w."""
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import surface_resistance, SIGMA_COPPER
    w = 2 * np.pi * 1.3e9
    rs_cu = surface_resistance(w, SIGMA_COPPER)
    assert 1e-3 < rs_cu < 1e-1                     # ~9 mOhm for copper at 1.3 GHz
    assert surface_resistance(w, SIGMA_COPPER, rs=1e-8) == 1e-8   # fixed Rs wins
    # lower conductivity -> higher Rs
    assert surface_resistance(w, SIGMA_COPPER / 4) > rs_cu


def test_material_affects_q_not_g(project_dir):
    """A fixed SRF surface resistance raises Q by orders of magnitude but
    leaves the (material-independent) geometric factor G unchanged."""
    cu = _run(project_dir, name='CU')
    cu.get_eigenmode_qois()
    srf = _run(os.path.join(project_dir, 'srf'), name='SRF',
               config={'surface_resistance': 1e-8})
    srf.get_eigenmode_qois()
    assert srf.eigenmode_qois['Q []'] > 100 * cu.eigenmode_qois['Q []']
    assert abs(srf.eigenmode_qois['G [Ohm]'] - cu.eigenmode_qois['G [Ohm]']) < 1.0


def test_per_polarisation_rerun_isolation(project_dir):
    """A dipole rerun must not touch monopole results."""
    cav = _run(project_dir, config={'polarisation': ['monopole', 'dipole'], 'n_modes': 3})
    eig = os.path.join(cav.self_dir, 'eigenmode')
    mono = os.path.join(eig, 'monopole', 'qois.json')
    dip = os.path.join(eig, 'dipole', 'qois.json')
    assert os.path.exists(mono) and os.path.exists(dip)
    mono_mtime = os.path.getmtime(mono)

    cavs = Study(project_dir)
    cavs.add_cavity([cav], ['CAV2'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm',
                        'polarisation': 'dipole', 'n_modes': 3})
    assert os.path.exists(mono), "dipole rerun deleted monopole results"
    assert os.path.getmtime(mono) == mono_mtime, "dipole rerun rewrote monopole results"


def test_plot_fields_unsolved_polarisation_is_actionable(project_dir, capsys):
    """Plotting a polarisation that wasn't solved reports what IS available
    instead of a bare 'file does not exist'."""
    cav = _run(project_dir)                      # monopole only (fast)
    cav.show_fields(mode=0, which='E', plotter='matplotlib', pol='dipole')
    captured = capsys.readouterr()
    out = captured.out + captured.err
    # the message names the missing pol and lists what is available
    assert 'dipole' in out
    assert 'monopole' in out


def test_mpole_only_results_do_not_crash_qoi_read(project_dir):
    """get_eigenmode_qois must not crash when only higher-order-mode results
    exist (no monopole) — it should return gracefully. Crafts the state from a
    monopole run so the assertion doesn't depend on m-pole QOI specifics."""
    cav = _run(project_dir)
    eig = os.path.join(cav.self_dir, 'eigenmode')
    shutil.move(os.path.join(eig, 'monopole'), os.path.join(eig, 'dipole'))
    assert cav._available_polarisations() == ['dipole']
    cav.get_eigenmode_qois()          # must not raise

    # with no eigenmode results at all, it must raise clearly
    shutil.rmtree(os.path.join(eig, 'dipole'))
    with pytest.raises(FileNotFoundError):
        cav.get_eigenmode_qois()


def test_mpole_dispersion_plot(project_dir):
    """The dispersion diagram overlays every polarisation and shows *all*
    computed modes (grouped into passbands of n_cells), not just the
    fundamental. The dipole fundamental sits above the monopole fundamental."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cavs = Study(project_dir)
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs.add_cavity([cav], ['D'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm',
                        'polarisation': ['monopole', 'dipole'], 'n_modes': 4})
    cav.get_eigenmode_qois()

    n_mono = len(cav.eigenmode.mpole_qois('monopole'))
    n_dip = len(cav.eigenmode.mpole_qois('dipole'))

    plt.close('all')
    # break_axis=False keeps every series on one axis; light_line=False so the
    # only lines are the data series we want to count
    ax = cav.plot_dispersion(break_axis=False, light_line=False)
    # one line per passband; passbands = ceil(modes / n_cells) per polarisation
    import math
    expected = math.ceil(n_mono / 2) + math.ceil(n_dip / 2)
    assert len(ax.lines) == expected
    # every computed mode is plotted (not just the fundamental two)
    assert sum(len(ln.get_ydata()) for ln in ax.lines) == n_mono + n_dip

    mono_fund = next(ln for ln in ax.lines if 'monopole' in ln.get_label())
    dip_fund = next(ln for ln in ax.lines if 'dipole' in ln.get_label())
    assert min(dip_fund.get_ydata()) > min(mono_fund.get_ydata())
    # monopole and dipole are drawn in different (warm) hues
    assert mono_fund.get_color() != dip_fund.get_color()
    # last x tick is pi, not the unreduced (n/n)*pi
    assert ax.get_xticklabels()[-1].get_text() == r'$\pi$'
    plt.close('all')


def test_dispersion_single_polarisation_still_works(project_dir):
    """A named polarisation plots just that one (backward compatible)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cavs = Study(project_dir)
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs.add_cavity([cav], ['D'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm',
                        'polarisation': ['monopole', 'dipole'], 'n_modes': 4})
    cav.get_eigenmode_qois()

    plt.close('all')
    ax = cav.plot_dispersion(pol='dipole', break_axis=False, light_line=False)
    assert ax.lines and all('dipole' in ln.get_label() for ln in ax.lines)
    plt.close('all')


def test_dispersion_light_line_is_the_folded_speed_of_light(project_dir):
    """The light line f = c*mu/(2*pi*d) is folded into the reduced zone, so it is
    a triangle wave spanning every band; for TESLA it meets the pi-mode near the
    design 1300 MHz."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from cavsim2d.constants import c0

    cavs = Study(project_dir)
    cav = EllipticalCavity(9, MIDCELL, MIDCELL, MIDCELL, beampipe='none')
    cavs.add_cavity([cav], ['T'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm',
                        'polarisation': ['monopole'], 'n_modes': 12})
    cav.get_eigenmode_qois()

    d = cav._cell_length_m()
    assert d == pytest.approx(2 * MIDCELL[5] * 1e-3)          # 2 * L
    # the zone-boundary value is c/(2d) by construction, and passes near the
    # accelerating pi-mode (exact synchronism is design-dependent, so allow 5%)
    mono = cav.eigenmode.mpole_qois('monopole')
    fundamental = sorted(q['freq [MHz]'] for q in mono.values())[:cav.n_cells]
    pi_mode = fundamental[-1]
    assert c0 / (2 * d) / 1e6 == pytest.approx(pi_mode, rel=0.05)

    plt.close('all')
    ax = cav.plot_dispersion(pol='monopole')                  # light_line default True
    fig = ax.figure
    light = [ln for a in fig.axes for ln in a.lines if ln.get_linestyle() == '--']
    assert light                                              # the light line is drawn
    # it is folded: at least one segment falls (even band) and one rises (odd band)
    slopes = [ln.get_ydata()[-1] - ln.get_ydata()[0] for ln in light]
    assert any(s > 0 for s in slopes) and any(s < 0 for s in slopes)
    # exactly one legend entry for it
    labels = [ln.get_label() for a in fig.axes for ln in a.lines]
    assert labels.count('light line') == 1

    # a geometry with no defined cell period skips it without error
    from cavsim2d import Pillbox
    assert Pillbox(1, [100, 100, 20, 0, 0], beampipe='none')._cell_length_m() is None
    plt.close('all')


def test_dispersion_break_axis_splits_far_apart_passbands(project_dir):
    """With break_axis=True (default) the y-axis splits into stacked sub-axes
    where passbands are far apart, and each series is drawn on every sub-axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cavs = Study(project_dir)
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs.add_cavity([cav], ['D'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm',
                        'polarisation': ['monopole', 'dipole'], 'n_modes': 4})
    cav.get_eigenmode_qois()

    series_labels = {s['label'] for s in cav._dispersion_series()[0]}

    plt.close('all')
    ax = cav.plot_dispersion()                      # break_axis defaults True
    fig_axes = ax.figure.axes
    assert len(fig_axes) > 1                         # broken into stacked sub-axes
    # every sub-axis carries the full set of data series (the extra Line2D
    # artists are the diagonal break marks, whose labels start with '_')
    for a in fig_axes:
        drawn = {ln.get_label() for ln in a.lines}
        assert series_labels <= drawn
    # the sub-axes cover disjoint frequency bands (broken, not overlapping)
    ylims = sorted(a.get_ylim() for a in fig_axes)
    for (lo1, hi1), (lo2, hi2) in zip(ylims, ylims[1:]):
        assert hi1 <= lo2 + 1e-6
    # turning it off gives a single axis
    plt.close('all')
    ax = cav.plot_dispersion(break_axis=False)
    assert len(ax.figure.axes) == 1
    plt.close('all')


def test_dispersion_breaks_a_passed_subplot_axis_in_place(project_dir):
    """Passing an ax (e.g. a mosaic slot) must still break: the slot is
    subdivided into stacked panels rather than drawn as one squashed axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cavs = Study(project_dir)
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs.add_cavity([cav], ['D'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm',
                        'polarisation': ['monopole', 'dipole'], 'n_modes': 4})
    cav.get_eigenmode_qois()

    plt.close('all')
    fig, ax = plt.subplot_mosaic([[1]], figsize=(5, 10))
    top = cav.plot_dispersion(ax=ax[1])            # break_axis defaults True
    assert len(fig.axes) > 1                        # the slot was subdivided
    assert top.figure is fig                        # broke in place, same figure
    plt.close('all')


def test_dispersion_uses_the_house_font(project_dir):
    """Legend, tick labels and the mathtext fraction ticks share the house font
    (STIX): the tick labels are mathtext, so the mathtext set must be 'stix'."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from cavsim2d.utils.style import house_style

    cavs = Study(project_dir)
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs.add_cavity([cav], ['D'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm',
                        'polarisation': ['monopole'], 'n_modes': 2})
    cav.get_eigenmode_qois()

    plt.close('all')
    with house_style():
        assert matplotlib.rcParams['mathtext.fontset'] == 'stix'
        assert 'STIXGeneral' in matplotlib.rcParams['font.serif']
    plt.close('all')


def test_field_and_mesh_render_non_blank(project_dir):
    """The matplotlib renderers produce a non-empty figure (regression for the
    hardcoded edge mask that deleted every triangle, and for show_fields
    ignoring plotter='matplotlib')."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cav = _run(project_dir)
    plt.close('all')
    cav.show_fields(mode=1, which='E', plotter='matplotlib')
    fig = plt.gcf()
    # a real contour plot adds collections/artists; a blank one has none
    assert fig.axes and fig.axes[0].collections, "field plot is blank"
    plt.close('all')

    cav.show_mesh(plotter='matplotlib')
    fig = plt.gcf()
    assert fig.axes and fig.axes[0].lines, "mesh plot is blank"
    plt.close('all')


def test_show_fields_accepts_ax_and_show(project_dir):
    """``show_*(plotter='matplotlib')`` must be composable into a multi-panel
    figure: draw into the *ax* it is given and leave the figure alone unless
    ``show=True``. Regression for the unconditional ``plt.show()``, which closed
    the inline figure so any later panel drew onto a dead canvas."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cav = _run(project_dir)
    plt.close('all')

    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    cav.show_geometry(plotter='matplotlib', ax=axes[0], show=False)
    cav.show_mesh(plotter='matplotlib', ax=axes[1], show=False)
    out = cav.show_fields(mode=1, which='E', plotter='matplotlib', ax=axes[2], show=False)

    assert out is axes[2]
    assert axes[0].lines and axes[1].lines, "geometry/mesh panel is blank"
    assert axes[2].collections, "field panel is blank"
    # Nothing was drawn outside the three panels, and the figure is still live.
    assert plt.gcf() is fig and len(fig.axes) == 3
    plt.close('all')


def test_legacy_flat_layout_fallback(project_dir):
    """Monopole results written flat in eigenmode/ (refactor-era layout) must
    still be readable via the monopole_dir fallback."""
    cav = _run(project_dir)
    eig = os.path.join(cav.self_dir, 'eigenmode')
    mono = os.path.join(eig, 'monopole')
    for f in os.listdir(mono):
        shutil.move(os.path.join(mono, f), os.path.join(eig, f))
    os.rmdir(mono)

    cavs = Study(project_dir)
    cav2 = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs.add_cavity([cav2], ['CAV'])
    cav2.get_eigenmode_qois()      # reads via fallback, must not raise
    assert cav2.freq > 0


# --- mode_of_interest: which eigenmode becomes the headline qois.json ---------

def test_modes_of_interest_resolution():
    """1-based in config, 0-based internally, and a polarisation may have several.
    Defaults: monopole -> n_cells (the pi-mode), m-pole -> 1."""
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP

    class Cav:
        n_cells = 9

    moi = NGSolveMEVP.modes_of_interest
    assert moi(Cav(), 0) == [8]                     # default monopole = n_cells = 9
    assert moi(Cav(), 1) == [0]                     # default dipole = 1
    assert moi(Cav(), 0, {'mode_of_interest': 1}) == [0]
    # a plain int applies to every polarisation
    assert moi(Cav(), 2, {'mode_of_interest': 4}) == [3]
    # any number of modes of interest for one polarisation; the first is primary,
    # order is preserved and duplicates collapse. Nothing is capped at two.
    assert moi(Cav(), 1, {'mode_of_interest': [1, 3]}) == [0, 2]
    assert moi(Cav(), 1, {'mode_of_interest': [3, 1]}) == [2, 0]
    assert moi(Cav(), 1, {'mode_of_interest': [2, 2]}) == [1]        # deduplicated
    assert moi(Cav(), 1, {'mode_of_interest': [1, 2, 3, 4, 5]}) == [0, 1, 2, 3, 4]
    assert moi(Cav(), 1, {'mode_of_interest': [5, 1, 9, 3]}) == [4, 0, 8, 2]
    assert moi(Cav(), 0, {'mode_of_interest': list(range(1, 8))}) == list(range(7))
    # polarisations may each carry a different number of them
    cfg_n = {'mode_of_interest': {'monopole': [1, 2, 3, 4], 'dipole': 4, 'quadrupole': [2, 3, 4]}}
    assert moi(Cav(), 0, cfg_n) == [0, 1, 2, 3]
    assert moi(Cav(), 1, cfg_n) == [3]
    assert moi(Cav(), 2, cfg_n) == [1, 2, 3]
    # dict keyed by name or by azimuthal number
    cfg = {'mode_of_interest': {'monopole': 9, 'dipole': [1, 2]}}
    assert moi(Cav(), 0, cfg) == [8]
    assert moi(Cav(), 1, cfg) == [0, 1]
    assert moi(Cav(), 2, cfg) == [0]                # absent -> m-pole default
    assert moi(Cav(), 1, {'mode_of_interest': {1: 3}}) == [2]

    class One:
        n_cells = 1
    assert moi(One(), 0) == [0]                     # 1-cell cavity/gun/pillbox

    with pytest.raises(ValueError, match='1-based'):
        moi(Cav(), 0, {'mode_of_interest': 0})
    with pytest.raises(ValueError, match='must be a positive integer'):
        moi(Cav(), 0, {'mode_of_interest': 2.5})
    with pytest.raises(ValueError, match='empty'):
        moi(Cav(), 0, {'mode_of_interest': []})
    with pytest.raises(ValueError, match='exceeds'):
        moi(Cav(), 0, {'mode_of_interest': 12}, n_modes=5)


def test_mode_of_interest_selects_the_headline_mode(project_dir):
    """Default picks the pi-mode; an override picks the requested passband mode."""
    import json
    from cavsim2d import Study, EllipticalCavity
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]

    def run(tag, extra):
        cav = EllipticalCavity(3, tesla, tesla, tesla, beampipe='both')
        cavs = Study(os.path.join(project_dir, tag))
        cavs.add_cavity([cav], [tag])
        cfg = {'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'}
        cfg.update(extra)
        cavs.run_eigenmode(cfg)
        cav.get_eigenmode_qois()
        with open(os.path.join(cav.self_dir, 'eigenmode', 'monopole',
                               'qois_all_modes.json')) as fh:
            all_modes = json.load(fh)
        return cav.eigenmode_qois, [all_modes[str(i)]['freq [MHz]'] for i in range(3)]

    qois, freqs = run('default', {})
    assert freqs[0] < freqs[1] < freqs[2]                 # a rising passband
    assert qois['mode_of_interest'] == '3'                # n_cells, the pi-mode
    assert qois['freq [MHz]'] == pytest.approx(freqs[2], abs=1e-6)

    qois1, freqs1 = run('mode1', {'mode_of_interest': 1})
    assert qois1['mode_of_interest'] == '1'
    assert qois1['freq [MHz]'] == pytest.approx(freqs1[0], abs=1e-6)

    qois2, freqs2 = run('dict', {'mode_of_interest': {'monopole': 2}})
    assert qois2['freq [MHz]'] == pytest.approx(freqs2[1], abs=1e-6)


def test_mode_of_interest_is_metadata_not_a_qoi(project_dir):
    """Stored as a string so UQ's numeric coercion drops it, like 'polarisation'."""
    from cavsim2d import Study, EllipticalCavity
    tesla = [42, 42, 12, 19, 35, 57.7, 103.353]
    cav = EllipticalCavity(1, tesla, tesla, tesla, beampipe='both')
    cavs = Study(project_dir)
    cavs.add_cavity([cav], ['C'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})
    cav.get_eigenmode_qois()
    assert isinstance(cav.eigenmode_qois['mode_of_interest'], str)


def test_direct_solver_probe_and_default():
    """The default backend is sparsecholesky on every platform and for both the real
    and the complex path: the eigen matrices are symmetric on every path, it is
    always built in, and PARDISO is ~60x slower on the MultiVector blocks PINVIT
    applies its preconditioner to."""
    assert direct_solver_available('sparsecholesky')      # always built in
    assert direct_solver_available('sparsecholesky', complex_matrix=True)
    assert direct_solver_available('a-backend-that-does-not-exist') is False

    assert default_direct_solver() == 'sparsecholesky'
    assert default_direct_solver(complex_matrix=True) == 'sparsecholesky'
    assert DEFAULT_EIGENMODE_CONFIG['direct_solver'] == 'sparsecholesky'
    assert DEFAULT_EIGENMODE_CONFIG['pinvit_tol'] == DEFAULT_PINVIT_TOL
    assert DEFAULT_EIGENMODE_CONFIG['pinvit_maxit'] == DEFAULT_PINVIT_MAXIT
    assert DEFAULT_EIGENMODE_CONFIG['pinvit_converge_modes'] is None


def _tesla_cell_mesh(solver, n_cells=1):
    cav = EllipticalCavity(n_cells, TESLA_MID, TESLA_MID, TESLA_MID, beampipe='both')
    return cav, solver._build_mesh(cav, 20e-3, geometry_order(3), boundary_conditions='mm')


def test_pinvit_stops_once_the_checked_modes_converge():
    """PINVIT stops on the residual, not after a fixed count: a TESLA cell is
    converged to the default tolerance in ~20 iterations (the cap is 1000). A looser
    tolerance, or checking fewer modes, stops it sooner."""
    solver = NGSolveMEVP()
    _, mesh = _tesla_cell_mesh(solver)
    its = {}
    for key, kw in (('default', {}), ('loose', {'pinvit_tol': 1e-4}),
                    ('first mode', {'converge_modes': 1})):
        solver._solve_modes(mesh, 3, 0, 3, **kw)
        assert solver._last_pinvit['converged'], key
        its[key] = solver._last_pinvit['iterations']
    assert its['default'] < 60
    assert its['loose'] < its['default']
    assert its['first mode'] <= its['default']


def test_pinvit_warns_when_the_cap_stops_it():
    solver = NGSolveMEVP()
    _, mesh = _tesla_cell_mesh(solver)
    with pytest.warns(UserWarning, match='PINVIT stopped'):
        solver._solve_modes(mesh, 3, 0, 3, pinvit_maxit=2)
    assert solver._last_pinvit['converged'] is False


def _floored_pillbox_mesh(solver):
    """A mesh whose residual floor (~2e-7) sits above the default pinvit_tol: small
    elements near the axis, in a thin dielectric tube at r = 2 mm."""
    cav = Pillbox(1, [20, 37.5, 2.5, 0, 5], beampipe='both')
    cav.add_dielectric('quartz', 3.8, z=(-1e4, 1e4), r=(2.0, 2.5), maxh=0.2)
    return solver._build_mesh(cav, 4e-3, geometry_order(3), boundary_conditions='mm')


def test_pinvit_stops_at_its_round_off_floor():
    """A residual that cannot reach pinvit_tol stops once it stalls, not at the cap
    of 1000 iterations, and a floor this low is no reason to warn."""
    solver = NGSolveMEVP()
    mesh = _floored_pillbox_mesh(solver)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        solver._solve_modes(mesh, 3, 0, 2)
    info = solver._last_pinvit
    assert info['stalled'] and not info['converged']
    assert info['iterations'] < 200
    assert DEFAULT_PINVIT_TOL < info['residual'] < eigen_ngsolve.PINVIT_STALL_WARN


def test_pinvit_warns_when_it_stalls_above_the_warning_level(monkeypatch):
    monkeypatch.setattr(eigen_ngsolve, 'PINVIT_STALL_WARN', 1e-12)
    solver = NGSolveMEVP()
    mesh = _floored_pillbox_mesh(solver)
    with pytest.warns(UserWarning, match='PINVIT stalled'):
        solver._solve_modes(mesh, 3, 0, 2)


def test_field_figures_of_merit_repeat_between_identical_solves():
    """Round-off left a ~2e-7 gradient-kernel component in every eigenvector. It
    moves the frequency only at second order but the fields at first, and it differs
    from run to run, so R/Q repeated to only ~1e-5 between identical solves. The
    kernel part is projected out, and R/Q now repeats to round-off."""
    solver = NGSolveMEVP()
    cav, mesh = _tesla_cell_mesh(solver)
    L = eigen_ngsolve.eigenmode_normalisation(cav, {})
    rq = []
    for _ in range(2):
        f, g_e, g_h = solver._solve_modes(mesh, 3, 0, 3)
        rq.append(solver.evaluate_qois(mesh, g_e, g_h, f, 0, mode_idx=0, n_cells=1,
                                       L=L)['R/Q [Ohm]'])
    assert rq[1] == pytest.approx(rq[0], rel=1e-8)


def test_benchmark_times_and_scores_solver_settings(project_dir):
    cav = EllipticalCavity(1, TESLA_MID, TESLA_MID, TESLA_MID, beampipe='both',
                           name='bench')
    Study(project_dir).add_cavity([cav], ['bench'])
    df = cav.eigenmode.benchmark(variants={'direct': {}}, sweep={'pinvit_tol': [1e-4, 1e-8]},
                                 n_repeats=1)
    assert list(df['pinvit_tol']) == [1e-4, 1e-8]
    assert (df['total [s]'] > 0).all() and df['converged'].all()
    # the tighter tolerance is at least as accurate, and far below the discretisation
    assert df['freq (all modes)'].iloc[1] < 1e-9
    assert df['R/Q'].iloc[1] < 1e-6
    table = cav.eigenmode.benchmark_table()
    assert 'time per simulation [s]' in table and 'ff' not in table   # single cell
    fig, _ = cav.eigenmode.plot_benchmark(show=False)
    assert fig is not None


def test_eigenmode_mesh_is_curved_one_order_above_the_space():
    """The eigenmode mesh is curved to p+1, the H1 block's order. Curved only to p,
    the boundary was the dominant error on the default mesh: the TESLA cell's
    12 x 19 mm iris ellipse spans one or two cubic edges at h=20 mm, and the
    fundamental came out 2.1e-5 low. The reference is converged to ~1e-10 (HCurl
    2nd kind p=5 and 1st kind p=6 at h=2.5 mm agree to 8.5e-11)."""
    assert geometry_order(3) == 4

    solver = NGSolveMEVP()
    cav = EllipticalCavity(1, TESLA_MID, TESLA_MID, TESLA_MID, beampipe='both')
    mesh = solver._build_mesh(cav, 20e-3, geometry_order(3), boundary_conditions='mm')
    freqs, _, _ = solver._solve_modes(mesh, 3, 0, 3)
    assert freqs[0] == pytest.approx(1287.176193, rel=2e-6)


def test_compare_scatter_marker_colours_match_the_legend(project_dir):
    """plot_compare drew the whole column once per cavity, so every marker took
    the last cavity's colour while the legend kept per-cavity colours. Each
    cavity must plot only its own point, in a warm house-palette colour."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from cavsim2d.utils.style import WARM

    cavs = Study(project_dir)
    a = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both'); a.plot_label = 'A'
    b = EllipticalCavity(1, [x * 1.02 for x in MIDCELL], [x * 1.02 for x in MIDCELL],
                         [x * 1.02 for x in MIDCELL], beampipe='both'); b.plot_label = 'B'
    cavs.add_cavity([a, b], ['A', 'B'])
    cavs.run_eigenmode({'processes': 1, 'rerun': True, 'boundary_conditions': 'mm'})

    plt.close('all')
    cavs.eigenmode.plot_compare()
    fig = plt.gcf()
    leg = fig.legends[0]
    leg_colors = [mcolors.to_hex(h.get_facecolor()[0]) for h in leg.legend_handles]
    assert len(set(leg_colors)) == 2                       # two distinct cavities
    assert all(c in [w.lower() for w in WARM] for c in leg_colors)   # warm palette

    # the two markers in the first subplot carry those same two colours
    marker_colors = sorted(mcolors.to_hex(coll.get_facecolor()[0])
                           for coll in fig.axes[0].collections)
    assert marker_colors == sorted(leg_colors)
    plt.close('all')


# --- adaptive mesh refinement ------------------------------------------------

def test_parse_adaptive_normalises():
    """mesh_config['adaptive'] enables refinement (True or a settings dict) and
    is off by default; the stop tolerance defaults to 1e-12."""
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP

    assert NGSolveMEVP._parse_adaptive({}) is None
    assert NGSolveMEVP._parse_adaptive({'adaptive': False}) is None

    cfg = NGSolveMEVP._parse_adaptive({'adaptive': True})
    assert cfg['tol'] == 1e-12
    assert cfg['theta'] == 0.25 and cfg['max_ndof'] == 100000 and cfg['max_refinements'] == 8
    assert 'n_modes' not in cfg                    # the modes-to-check knob is gone

    cfg = NGSolveMEVP._parse_adaptive({'adaptive': {'tol': 1e-8, 'max_ndof': 100}})
    assert cfg['tol'] == 1e-8 and cfg['max_ndof'] == 100
    assert cfg['max_refinements'] == 8            # unspecified keys keep defaults


def test_adaptive_refines_the_mesh_and_records_history(project_dir):
    """Turning on adaptive refinement grows the mesh over several error-driven
    levels, persists a per-level history, and keeps the frequency physical."""
    import json

    cav = _run(project_dir, name='AMR',
               config={'mesh_config': {'h': 40, 'adaptive': {'max_refinements': 3}}})
    hist_path = os.path.join(cav.self_dir, 'eigenmode', 'monopole', 'adaptive_history.json')
    assert os.path.exists(hist_path)
    with open(hist_path) as f:
        history = json.load(f)

    # at least one refinement actually happened (tol=1e-12 won't be met, so the
    # max_refinements cap governs)
    assert len(history) >= 2
    dofs = [lvl['No of DOFs'] for lvl in history]
    elems = [lvl['No of Mesh Elements'] for lvl in history]
    assert dofs == sorted(dofs) and dofs[-1] > dofs[0]      # DOFs grow monotonically
    assert elems[-1] > elems[0]                             # so does the element count
    # each level records a per-mode max_err list; the fundamental (mode 0, which
    # the refinement resolves) improves with refinement
    assert all(isinstance(lvl['max_err'], list) for lvl in history)
    assert history[-1]['max_err'][0] < history[0]['max_err'][0]

    # the reported result is the finest level; frequency is still physical
    cav.get_eigenmode_qois()
    assert 750 < cav.eigenmode_qois['freq [MHz]'] < 850
    # QOIs are evaluated on the finest mesh, matching the last history level
    assert cav.eigenmode_qois['No of Mesh Elements'] == elems[-1]


def test_study_mesh_convergence_is_adaptive_in_h(project_dir):
    """study_mesh_convergence drives h adaptively (no h_passes) while keeping the
    full per-mode table: one row per (order, refinement level, pol, mode) with
    all QOIs; DOFs recorded and growing per level; p still stepped."""
    cav = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cavs = Study(project_dir)
    cavs.add_cavity([cav], ['CONV'])

    cav.study_mesh_convergence(h=40, p=3, p_passes=2, p_step=1, n_modes=4,
                               tol=1e-12, max_refinements=2)
    df = cav.convergence_df_data
    # the rich per-mode schema is preserved (not reduced to freq columns)
    assert {'p', 'h_pass', 'No of DOFs', 'No of Mesh Elements', 'freq [MHz]',
            'Q []', 'R/Q [Ohm]', 'polarisation', 'mode_index', 'max_err'}.issubset(df.columns)
    assert set(df['p'].unique()) == {3, 4}                 # p was stepped, not h_passes
    # default polarisation is monopole + dipole
    assert set(df['polarisation']) == {'monopole', 'dipole'}
    # every mode is kept ('<m>-<mode>' keys, polarisation first), not just one
    assert {'0-0', '0-1', '1-0'}.issubset(set(df['mode_index']))

    # follow the fundamental ('0-0') through the adaptive path: DOFs only grow
    sub = df[(df['p'] == 3) & (df['mode_index'] == '0-0')].sort_values('h_pass')
    dofs = sub['No of DOFs'].tolist()
    assert dofs == sorted(dofs) and dofs[-1] > dofs[0]
    assert sub['No of Mesh Elements'].iloc[-1] > sub['No of Mesh Elements'].iloc[0]
    # each mode carries its own max_err (distinct per mode), and the fundamental
    # improves as the mesh refines
    assert df[(df['p'] == 3) & (df['h_pass'] == 0)]['max_err'].nunique() > 1
    assert sub['max_err'].iloc[-1] < sub['max_err'].iloc[0]


def test_study_mesh_convergence_theta_zero_refines_uniformly(project_dir):
    """theta=0 refines every element, so each level is a uniform subdivision of the
    one before: every triangle splits into four."""
    cav = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    Study(project_dir).add_cavity([cav], ['UNI'])
    cav.study_mesh_convergence(h=60, p=2, p_passes=1, n_modes=2, polarisation=('monopole',),
                               tol=1e-15, max_refinements=1, theta=0)
    df = cav.convergence_df_data
    elements = df.groupby('h_pass')['No of Mesh Elements'].first().tolist()
    assert elements[1] == 4 * elements[0]


def test_no_mode_stalls_when_many_modes_share_a_mesh():
    """A low mode must not freeze while the mesh is refined for the loud ones.

    Summing the RAW per-mode error fields into the marking field let the high
    modes -- whose errors are orders of magnitude larger -- dominate it. The
    fundamental's worst element then never cleared theta*max, was never refined,
    and its max_err stayed at *exactly* the same value level after level (a flat
    step in an error-vs-DOF plot). _refinement_driver normalises each mode by its
    own peak, so every mode's worst element scores 1.0 and is always marked.
    """
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP
    solver = NGSolveMEVP()

    # the driver must give every mode's peak the same weight, however much
    # bigger another mode's error is
    quiet = np.array([1e-9, 1e-12, 1e-12])     # peak in element 0
    loud = np.array([1e-3, 1.0, 1e-3])         # 1e12x bigger, peaks elsewhere
    driver = solver._refinement_driver([quiet, loud])
    assert driver[0] == pytest.approx(1.0)     # the quiet mode's peak still marks
    assert driver[1] == pytest.approx(1.0)
    assert (driver > 0.25).tolist() == [True, True, False]

    # end to end: the fundamental keeps improving with 10 modes on one mesh
    cav = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    mesh_p, n_modes = 5, 10
    mesh = solver._build_mesh(cav, 40e-3, mesh_p)
    system = solver._build_system(mesh, mesh_p, 0)

    m0_errs = []
    for _ in range(4):
        _, gfu_E, _ = solver._solve_system(system, n_modes)
        fields = solver._error_fields(mesh, system['fes_rz'], gfu_E)
        m0_errs.append(float(fields[0].max()))
        driver = solver._refinement_driver(fields[:n_modes])
        mesh.ngmesh.Elements2D().NumPy()["refine"] = driver > 0.25
        del gfu_E, fields, driver
        gc.collect()
        mesh.Refine()
        mesh.Curve(mesh_p)

    # strictly decreasing — no flat step (the bug froze it at one exact value)
    assert all(b < a for a, b in zip(m0_errs, m0_errs[1:])), m0_errs
    assert m0_errs[-1] < m0_errs[0] / 100


def test_eigenmode_order_below_two_raises_clear_error(tmp_path):
    """p < 2 is unsupported (the HCurl(p) x H1(p+1) space is rank-deficient at p=1
    and the PINVIT solve returns NaN -> a cryptic scipy 'array must not contain
    infs or NaNs'). _build_system must fail early with a clear, actionable message
    instead. Guards the low-order crash the mesh-convergence example hit."""
    from cavsim2d import CircularWaveguide
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP

    cav = CircularWaveguide(230.0, 200.0)
    cav.set_workspace(str(tmp_path / 'cyl'))
    cav.create()
    mevp = NGSolveMEVP()
    mesh = mevp._build_mesh(cav, 60, 2)          # a coarse mesh is enough
    with pytest.raises(ValueError, match=r"p\s*<\s*2|p>=2|unsupported"):
        mevp._build_system(mesh, mesh_p=1, m_pol=0)


def test_adaptive_field_round_trips_and_feeds_multipacting(project_dir):
    """An adaptively-refined NGSolve mesh does NOT round-trip: any reload
    flattens it, so the space rebuilt on reload had a different ndof than the
    hierarchical one the field was solved on — reload threw
    ``BaseVector::Set: size a != b`` (and broke show_fields / multipacting after
    an adaptive run). ``save_fields`` now projects each mode onto the flattened
    ``.vol`` mesh at save time, so ``load_fields`` rebuilds an exactly-matching
    space. Verify the round-trip succeeds and the field multipacting consumes is
    finite — the exact path that used to crash."""
    cav = _run(project_dir, name='AMR',
               config={'mesh_config': {'h': 20, 'p': 2,
                                       'adaptive': {'max_refinements': 2,
                                                    'max_ndof': 40000}}})
    eig = os.path.join(cav.self_dir, 'eigenmode', 'monopole')

    # the refinement history is recorded and exposed, DOFs growing along the path
    assert os.path.exists(os.path.join(eig, 'adaptive_history.json'))
    hist = cav.eigenmode.adaptive_history('monopole')
    assert len(hist) >= 2
    assert hist[0]['No of DOFs'] < hist[-1]['No of DOFs']
    # the refined mesh really flattened (no .pkl round-trip) but a .vol was saved
    assert os.path.exists(os.path.join(eig, 'mesh.vol'))
    assert os.path.exists(os.path.join(eig, 'field_meta.json'))

    from ngsolve import Integrate
    from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP
    from cavsim2d.analysis.multipacting.fields import build_emfield

    # load_fields rebuilds a matching space (the old crash) ...
    gfu_E, _ = NGSolveMEVP().load_fields(eig, 0)
    assert len(gfu_E) >= 1
    # ... and the reconstructed E/H field multipacting evaluates is finite
    em = build_emfield(gfu_E, 0, hist[-1]['freq [MHz]'][0])
    mesh = gfu_E[0].space.mesh
    energy = complex(Integrate(em.e * em.e, mesh)).real
    assert np.isfinite(energy) and energy > 0


def test_plot_convergence_present_only_for_adaptive(project_dir):
    """``plot_convergence`` is the AMR namespace's unique diagnostic: it returns
    (fig, axes) when an adaptive history exists and ``None`` (with an info) for a
    plain fixed-mesh run."""
    import matplotlib
    matplotlib.use('Agg')

    cav = _run(project_dir, name='NOADAPT',
               config={'mesh_config': {'h': 24, 'p': 2}})
    assert cav.eigenmode.adaptive_history('monopole') == []
    assert cav.eigenmode.plot_convergence(show=False) is None

    cav2 = _run(project_dir, name='ADAPT',
                config={'mesh_config': {'h': 24, 'p': 2,
                                        'adaptive': {'max_refinements': 2,
                                                     'max_ndof': 40000}}})
    fig, axes = cav2.eigenmode.plot_convergence(show=False)
    assert fig is not None and len(axes) == 2
    fig, axes = cav2.eigenmode.plot_convergence(show=False, slopes=[1])
    assert fig is not None


def test_plot_mesh_convergence_with_slopes(project_dir):
    """plot_mesh_convergence draws a study's error against DOFs, one curve per order,
    against an exact reference or the finest solve, with optional slope triangles."""
    cav = Beampipe(230.0, 200.0, ends='pec', name='cyl')
    cav.set_workspace(os.path.join(project_dir, 'cyl'))
    cav.study_mesh_convergence(h=250, p=2, p_passes=2, n_modes=2, polarisation=('monopole',),
                               max_refinements=3, max_ndof=20000)
    f_exact = 498.880556
    fig, ax = cav.plot_mesh_convergence(reference=f_exact, slopes=True, show=False)
    assert len(ax.get_lines()) >= 2
    fig, ax = cav.plot_mesh_convergence(qoi='R/Q [Ohm]', show=False)   # against the finest solve
    with pytest.raises(ValueError, match='mode_index'):
        cav.plot_mesh_convergence(mode_index='7-7', show=False)


def test_sample_cfg_and_config_sample_return_authoritative_defaults(capsys):
    """cav.<solver>.sample_cfg returns a fresh deepcopy of that solver's default
    config (no run needed); cav.config_sample(kind) prints and returns the SAME
    authoritative default (sourced from the solvers, not the stale legacy
    constants)."""
    from cavsim2d.solvers.solver_objects import (
        DEFAULT_EIGENMODE_CONFIG, DEFAULT_WAKEFIELD_CONFIG,
        DEFAULT_TUNE_CONFIG, DEFAULT_MULTIPACTING_CONFIG)
    cav = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')

    pairs = [(cav.eigenmode.sample_cfg, DEFAULT_EIGENMODE_CONFIG),
             (cav.wakefield.sample_cfg, DEFAULT_WAKEFIELD_CONFIG),
             (cav.tune.sample_cfg, DEFAULT_TUNE_CONFIG),
             (cav.multipacting.sample_cfg, DEFAULT_MULTIPACTING_CONFIG)]
    for got, default in pairs:
        assert got == default and got is not default        # equal, but a copy

    # deepcopy: mutating a nested value must not poison the module default
    s = cav.eigenmode.sample_cfg
    s['mesh_config']['h'] = -1
    assert DEFAULT_EIGENMODE_CONFIG['mesh_config']['h'] == 20
    assert cav.eigenmode.sample_cfg['mesh_config']['h'] == 20

    # config_sample delegates to sample_cfg: same default, and it prints
    assert cav.config_sample('eigenmode') == DEFAULT_EIGENMODE_CONFIG
    printed = capsys.readouterr().out
    assert 'polarisation' in printed and 'mesh_config' in printed
    for kind, default in [('wakefield', DEFAULT_WAKEFIELD_CONFIG),
                          ('tune', DEFAULT_TUNE_CONFIG),
                          ('multipacting', DEFAULT_MULTIPACTING_CONFIG)]:
        assert cav.config_sample(kind, show=False) == default
    # an unknown kind raises, naming the valid ones (it used to return None,
    # with the explanation silenced unless verbose)
    with pytest.raises(ValueError, match='eigenmode'):
        cav.config_sample('nope', show=False)


def test_open_bc_q_rad_separated(project_dir):
    """Open boundary conditions (PML) report Q_rad [] and Prad [W] separated from Q_diel."""
    cav = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cav.set_workspace(project_dir)
    cav.eigenmode.run({'polarisation': 'monopole', 'boundary_conditions': 'oo', 'mesh_config': {'h': 6, 'p': 3}})
    q = cav.eigenmode.qois
    assert 'Q_rad []' in q and q['Q_rad []'] > 0        # Poynting flux through the mouths
    assert 'Prad [W]' in q and q['Prad [W]'] > 0
    assert 'Q_wall []' in q and q['Q_wall []'] > 0
    assert 'Q_eig []' in q and q['Q_eig []'] > 0        # complex eigenvalue, independent
    assert 'Q_diel []' not in q          # No lossy dielectrics -> no Q_diel
    # Wall loss is perturbative and adds on top; the rest of the loss comes off the
    # eigenvalue (see evaluate_qois).
    assert 1 / q['Q []'] == pytest.approx(1 / q['Q_wall []'] + 1 / q['Q_eig []'], rel=1e-5)
    # With no dielectric, radiation is the ONLY channel the eigenvalue can be seeing, so
    # 'Q balance []' is Q_eig/Q_rad -- the two independent routes to the same number.
    assert q['Q balance []'] == pytest.approx(q['Q_eig []'] / q['Q_rad []'], rel=1e-9)


def test_open_bc_q_rad_matches_eigenvalue_above_cutoff(project_dir):
    """For a RADIATING mode the Poynting integral and the eigenvalue must agree.

    Two independent measurements of the same loss: 1/2 Im(E x H*) integrated across the
    pipe mouths, versus the decay rate |Re w| / 2|Im w| read off the complex eigenvalue.
    They agree to discretisation error above the beam-pipe cutoff, which is the regime
    the open boundary exists to model. (Below cutoff the flux is zero to within the
    discretisation floor, so the ratio there is meaningless and is not asserted.)
    """
    cav = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both')
    cav.set_workspace(project_dir)
    cav.eigenmode.run({'polarisation': 'monopole', 'n_modes': 10,
                       'boundary_conditions': 'oo', 'mesh_config': {'h': 10, 'p': 2}})
    df = cav.eigenmode.qois_df
    f_cutoff = 2.405 * 299792458.0 / (2 * np.pi * MIDCELL[4] * 1e-3) / 1e6
    # Modes carrying real field. A coarse 10-mode solve also returns near-null modes
    # (R/Q ~ 1e-26, no field on axis) whose two Q estimates are both noise; they are not
    # what the open boundary is there to model and they are not asserted on.
    above = df[(df['freq [MHz]'] > f_cutoff) & (df['R/Q [Ohm]'] > 1e-3)]
    assert not above.empty, 'no above-cutoff accelerating mode was computed'
    # Observed spread is ~1% at h=10/p=2; the band leaves room for mesh sensitivity
    # without being loose enough to pass on a broken flux integral (which was out by
    # 4-5 orders of magnitude before the projection was restricted to 'phys').
    assert (above['Q balance []'] > 0.9).all(), above[['freq [MHz]', 'Q balance []']]
    assert (above['Q balance []'] < 1.15).all(), above[['freq [MHz]', 'Q balance []']]


def test_open_solve_keeps_the_accelerating_mode(project_dir):
    """The PML solve must return the SAME fundamental passband as the closed one.

    Regression: the lossy Arnoldi path picked, for each shift, the Ritz pair with the
    smallest RESIDUAL rather than the one nearest that shift. Inside a passband a
    neighbour converges better than the targeted mode, so two adjacent shifts returned
    the same eigenvalue; the shortfall was then topped up by smallest residual, which
    filled the gap with an unrelated high-frequency mode. The run came back with the
    right mode COUNT and no warning, but without the pi-mode -- the largest R/Q in the
    cavity, and the one every figure of merit is quoted for.
    """
    closed = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both',
                              name='fp_closed')
    closed.set_workspace(os.path.join(project_dir, 'fp_closed'))
    closed.eigenmode.run({'polarisation': 'monopole', 'n_modes': 5,
                          'mesh_config': {'h': 20, 'p': 3},
                          'boundary_conditions': 'mm', 'force': True})

    opened = EllipticalCavity(1, MIDCELL, MIDCELL, MIDCELL, beampipe='both',
                              name='fp_open')
    opened.set_workspace(os.path.join(project_dir, 'fp_open'))
    opened.eigenmode.run({'polarisation': 'monopole', 'n_modes': 5,
                          'mesh_config': {'h': 20, 'p': 3},
                          'boundary_conditions': 'oo', 'force': True})

    dc = closed.eigenmode.qois_df
    do = opened.eigenmode.qois_df

    # the accelerating mode is the one carrying the R/Q, and it is trapped, so the
    # PML must not move it
    f_acc = float(dc.loc[dc['R/Q [Ohm]'].idxmax(), 'freq [MHz]'])
    f_acc_open = float(do.loc[do['R/Q [Ohm]'].idxmax(), 'freq [MHz]'])
    assert f_acc_open == pytest.approx(f_acc, rel=1e-3), (
        f'open solve lost the accelerating mode: closed has it at {f_acc:.3f} MHz, '
        f"open reports {f_acc_open:.3f} MHz. Open frequencies: "
        f"{sorted(do['freq [MHz]'].round(2))}")

    # and every trapped mode the closed solve found should still be there
    for f in dc.loc[dc['freq [MHz]'] < f_acc * 1.05, 'freq [MHz]']:
        assert np.min(np.abs(do['freq [MHz]'].to_numpy() - f)) < 1e-3 * f, (
            f'open solve is missing the mode at {f:.3f} MHz; it returned '
            f"{sorted(do['freq [MHz]'].round(2))}")


def test_open_solve_keeps_near_degenerate_pairs(project_dir):
    """_dedupe_shifts collapses two modes closer than 1e-3 in lambda onto ONE shift,
    so a rule of one-mode-per-shift silently returns only one of the pair. Selecting
    the lowest n_modes distinct eigenvalues from the pooled Arnoldi pairs keeps both.
    """
    cav = EllipticalCavity(2, MIDCELL, MIDCELL, MIDCELL, beampipe='both',
                           name='degen_open')
    cav.set_workspace(os.path.join(project_dir, 'degen_open'))
    cav.eigenmode.run({'polarisation': 'monopole', 'n_modes': 6,
                       'mesh_config': {'h': 20, 'p': 3},
                       'boundary_conditions': 'oo', 'force': True})
    f = np.sort(cav.eigenmode.qois_df['freq [MHz]'].to_numpy())
    assert len(f) >= 5, f'expected ~6 modes, got {len(f)}: {f}'
    assert len(np.unique(np.round(f, 6))) == len(f), f'duplicate frequencies: {f}'


def test_port_boundary_condition_runs_like_any_other(tmp_path):
    """boundary_conditions='port' is selected like 'oo': results land in qois_df,
    a trapped mode has an effectively infinite Q_ext (the port is purely reactive
    below the pipe cutoff), a mode above the cutoff radiates, and the run reports
    exactly n_modes modes."""
    from conftest import MIDCELL
    end = [40.34, 40.34, 10.0, 13.5, 39.0, 55.7251, 103.3536]
    cav = EllipticalCavity(1, MIDCELL, end, end, beampipe='both', name='port')
    cav.set_workspace(str(tmp_path / 'port'))
    cav.eigenmode.run({'boundary_conditions': 'port', 'n_modes': 6,
                       'beampipe_length': 0.2, 'mesh_config': {'h': 15, 'p': 3}})
    df = cav.eigenmode.qois_df.sort_values('freq [MHz]')
    assert len(df) == 6
    f_cut = 2.405 * 299792458.0 / (2 * np.pi * 39e-3) * 1e-6
    trapped = df[df['freq [MHz]'] < f_cut]
    radiating = df[df['freq [MHz]'] > f_cut]
    assert (trapped['Q_ext []'] > 1e15).all()
    assert (radiating['Q_ext []'] < 1e3).all() and len(radiating)
    # total Q combines the wall and the port
    assert np.allclose(1 / df['Q []'], 1 / df['Q_wall []'] + 1 / df['Q_ext []'], rtol=1e-6)
    # the native external-Q plot picks the port column
    import matplotlib
    matplotlib.use('Agg')
    ax = cav.eigenmode.plot_q_ext(cutoff=[f_cut], wall_q=True, show=False)
    assert len(ax.collections) >= 1


def test_port_boundary_condition_solves_dipoles(tmp_path):
    """Ports carry the TE_1n and TM_1n pipe modes for m = 1: a dipole mode below the
    TE_11 cutoff is trapped (effectively infinite Q_ext), one above it radiates."""
    from conftest import MIDCELL
    end = [40.34, 40.34, 10.0, 13.5, 39.0, 55.7251, 103.3536]
    cav = EllipticalCavity(1, MIDCELL, end, end, beampipe='both', name='port_m1')
    cav.set_workspace(str(tmp_path / 'port_m1'))
    cav.eigenmode.run({'boundary_conditions': 'port', 'polarisation': 'dipole',
                       'n_modes': 4, 'beampipe_length': 0.2,
                       'mesh_config': {'h': 15, 'p': 3}})
    df = cav.eigenmode.qois_df.sort_values('freq [MHz]')
    assert len(df) == 4 and (df['m'] == 1).all()
    f_te11 = 1.8412 * 299792458.0 / (2 * np.pi * 39e-3) * 1e-6
    assert (df.loc[df['freq [MHz]'] < f_te11, 'Q_ext []'] > 1e15).all()
    assert (df.loc[df['freq [MHz]'] > f_te11, 'Q_ext []'] < 1e3).all()


def test_quarter_cell_matches_the_full_cell_pi_mode(tmp_path):
    """A mid cup's quarter cell (magnetic iris plane, electric equator plane) is half
    of the symmetric cell's pi-mode, so the frequencies agree. The pi-mode's electric
    field peaks on the equator plane; a magnetic wall there picks another family."""
    f_quarter = NGSolveMEVP().cavity_quarter(TESLA_MID + [0.0], save_dir=str(tmp_path / 'q'),
                                             mesh_h=12, mesh_p=3)
    cav = EllipticalCavity(1, TESLA_MID, TESLA_MID, TESLA_MID, beampipe='none')
    Study(str(tmp_path / 'sim')).add_cavity(cav, 'full')
    cav.eigenmode.run({'polarisation': 'monopole', 'boundary_conditions': 'mm', 'n_modes': 2,
                       'mesh_config': {'h': TESLA_MID[5] / 12, 'p': 3}}, force=True)
    assert f_quarter == pytest.approx(cav.eigenmode.qois['freq [MHz]'], abs=2e-3)


def test_quarter_cell_needs_no_gmsh(tmp_path, monkeypatch):
    """Regression: the quarter went .geo -> gmsh -> STEP -> netgen, and a process that
    did that a few hundred times died with an access violation in the STEP read (the
    multicell UQ re-tune, about 100 half-cells into every worker). It is meshed
    natively now; gmsh is made unusable to keep it that way."""
    def refuse(*args, **kwargs):
        raise AssertionError('cavity_quarter called gmsh')
    monkeypatch.setattr(eigen_ngsolve.gmsh, 'initialize', refuse)
    f = NGSolveMEVP().cavity_quarter(TESLA_MID + [0.0], bp=True, save_dir=str(tmp_path / 'q'))
    assert 1250 < f < 1320
    assert not (tmp_path / 'q' / 'geometry' / 'mesh.step').exists()


def test_quarter_cell_reports_degenerate_geometry(tmp_path):
    """A half-cell too short for a tangent line between its ellipses is not solved."""
    cell = [42, 42, 12, 19, 35, 20.0, 103.35, 0.0]
    assert NGSolveMEVP().cavity_quarter(cell, save_dir=str(tmp_path / 'q')) is None


def test_show_fields_defaults_to_the_mode_of_interest(project_dir, monkeypatch):
    """With no mode given, show_fields shows the mode whose figures of merit
    cav.eigenmode.qois reports: the pi-mode of a multicell cavity. It used to
    default to mode 0, the lowest mode of the passband."""
    cav = EllipticalCavity(2, TESLA_MID, TESLA_MID, TESLA_MID, beampipe='none')
    Study(project_dir).add_cavity([cav], ['TWO'])
    cav.eigenmode.run({'boundary_conditions': 'mm', 'mesh_config': {'h': 15, 'p': 2}})

    shown = []
    monkeypatch.setattr(cavity_plotting.ngsolve_mevp, 'show_fields',
                        lambda folder, mode, *args, **kwargs: shown.append(mode))
    cav.show_fields()
    cav.show_fields(mode=0)
    assert shown == [1, 0]          # the 2-cell pi-mode is the second mode (index 1)
    assert cav.eigenmode.qois['mode_of_interest'] == '2'


def test_a_cavity_built_with_its_own_pipe_length_solves(tmp_path):
    """A spline or RF gun built with a beampipe_length is solved with that pipe. The
    solver used to pass the cavity's own length back into profile() as an argument,
    which neither model takes, so a spline built with a pipe length could not be
    solved at all. Only an explicit eigenmode_config['beampipe_length'] needs the
    argument, and refusing it leaves the cavity's own length, in its own units, alone."""
    geometry = {'p0': [0, 35], 'p1': [30, 35], 'p2': [42, 103],
                'p3': [78, 103], 'p4': [90, 35], 'p5': [120, 35]}
    spline = SplineCavity({'geometry': geometry, 'beampipe': 'both', 'beampipe_length': 40},
                          name='spline')
    gun = RFGun({'geometry': {'y1': 1.5e-2, 'R2': 3e-2, 'T2': np.deg2rad(45), 'L3': 24e-2,
                              'R4': 5e-2, 'L5': 11e-2, 'R6': 6e-2, 'L7': 19e-2, 'R8': 4e-2,
                              'T9': np.deg2rad(8), 'R10': 3e-2, 'T10': np.deg2rad(40),
                              'L11': 5e-2, 'R12': 3e-2, 'L13': 3e-2, 'R14': 3e-2,
                              'x': 1e-2}},
                beampipe='left', beampipe_length=0.05)
    for cav in (spline, gun):
        assert NGSolveMEVP()._resolve_profile(cav, {}).points == cav.profile().points

    spline.set_workspace(str(tmp_path / 'spline'))
    spline.eigenmode.run({'n_modes': 2, 'mesh_config': {'h': 15, 'p': 2}})
    assert 1500 < spline.eigenmode.qois['freq [MHz]'] < 2500

    with pytest.raises(ValueError, match='does not support it'):
        NGSolveMEVP()._resolve_profile(spline, {'beampipe_length': 0.1})
    assert spline.beampipe_length == 40
