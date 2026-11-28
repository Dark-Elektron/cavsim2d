"""Frequency-domain solver: ports, network matrices, beam impedance, reduction,
concatenation and the namespace.

The checks are physical properties rather than stored numbers: reciprocity and
passivity of a lossless structure, a smooth pipe with no impedance, the impedance
independent of the length of pipe modelled, reduced and joined models reproducing
the full-order one and the eigenmode solver."""
import os

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import iv, jv, kv

pytest.importorskip("ngsolve")
pytest.importorskip("gmsh")

from cavsim2d import Assembly, Beampipe, Pillbox
from cavsim2d.solvers.NGSolve.eigen_ngsolve import NGSolveMEVP, geometry_order
from cavsim2d.solvers.fds import network
from cavsim2d.solvers.fds.beam import Potential, kinematics, multipole_norm
from cavsim2d.solvers.fds.concat import concatenate
from cavsim2d.solvers.fds.fom import FullOrderModel
from cavsim2d.solvers.fds.ports import PortMode, azimuthal_factor
from cavsim2d.solvers.fds.radial import RadialFunction

#: A pillbox cell with 60 mm pipes: TM01 cutoff of the 40 mm pipe at 2868.6 MHz.
PILLBOX = [100, 100, 40, 0, 60]


def _mesh(cav, h=10, p=3):
    return NGSolveMEVP()._build_mesh(cav, h * 1e-3, geometry_order(p), boundary_conditions=33,
                                     eigenmode_config={})


@pytest.fixture(scope='module')
def pillbox_mesh():
    return _mesh(Pillbox(1, PILLBOX, beampipe='both'))


# -- building blocks -------------------------------------------------------------

@pytest.mark.parametrize('fun, lo, hi, var', [
    (lambda r: jv(3, 30 * r), 0.0, 1.0, 'linear'),
    (lambda r: kv(2, 4 * r), 0.01, 1.0, 'log'),
    (lambda r: iv(1, 7 * r), 0.0, 0.5, 'linear'),
])
def test_radial_functions_match_scipy(fun, lo, hi, var):
    rf = RadialFunction(fun, lo, hi, var)
    r = np.linspace(max(lo, 1e-6), hi, 501)
    assert np.max(np.abs(rf.eval_series(r) - fun(r))) <= 1e-12 * np.max(np.abs(fun(r)))


@pytest.mark.parametrize('kind, m, n', [('TM', 0, 1), ('TM', 0, 3), ('TE', 0, 2),
                                        ('TE', 1, 1), ('TM', 1, 2), ('TE', 3, 2)])
def test_port_mode_norm_is_the_disk_integral(kind, m, n):
    mode = PortMode(kind, m, n, 0.04)
    num = azimuthal_factor(m) * quad(lambda r: r * sum(c ** 2 for c in mode._raw_profile(r)),
                                     0, mode.radius, limit=200)[0]
    assert mode.norm == pytest.approx(np.sqrt(num), rel=1e-12)


def test_wave_impedances_are_real_above_and_reactive_below_cutoff():
    te, tm = PortMode('TE', 1, 1, 0.04), PortMode('TM', 0, 1, 0.04)
    for mode in (te, tm):
        above = mode.wave_impedance(2 * np.pi * 1.2 * mode.cutoff)
        below = mode.wave_impedance(2 * np.pi * 0.8 * mode.cutoff)
        assert above.real > 0 and abs(above.imag) < 1e-12 * abs(above)
        assert abs(below.real) < 1e-12 * abs(below)
    assert te.wave_impedance(2 * np.pi * 0.8 * te.cutoff).imag > 0    # inductive
    assert tm.wave_impedance(2 * np.pi * 0.8 * tm.cutoff).imag < 0    # capacitive


def test_network_conversions_round_trip():
    rng = np.random.default_rng(3)
    n = 4
    A = rng.standard_normal((2, n + 1, n + 1)) + 1j * rng.standard_normal((2, n + 1, n + 1))
    Zt = A + np.swapaxes(A, 1, 2) + 10 * np.eye(n + 1)
    Zr = 50 + 30j * rng.standard_normal((2, n))
    Z = Zt[:, :n, :n]
    assert np.allclose(network.s_to_z(network.z_to_s(Z, Zr), Zr), Z)
    assert np.allclose(network.csc_to_tilde(*network.tilde_to_csc(Zt, Zr), Zr), Zt)


# -- full-order model --------------------------------------------------------------

@pytest.mark.parametrize('m', [0, 1])
def test_lossless_z_is_reciprocal_and_s_conserves_power(pillbox_mesh, m):
    fom = FullOrderModel(pillbox_mesh, m=m, mesh_p=3, n_port_modes=3)
    res = fom.solve([2.0e9, 3.3e9, 4.5e9], progress=False)
    Z = res.Z
    assert np.max(np.abs(Z - np.swapaxes(Z, 1, 2))) <= 1e-10 * np.max(np.abs(Z))
    assert np.max(np.abs(Z.real)) <= 1e-10 * np.max(np.abs(Z))
    modes = [md for p in res.ports for md in p.modes]
    for i, f in enumerate(res.frequencies):
        prop = [k for k, md in enumerate(modes) if md.cutoff < f]
        if prop:
            Sp = res.S[i][np.ix_(prop, prop)]
            assert np.allclose(Sp.conj().T @ Sp, np.eye(len(prop)), atol=1e-10)


@pytest.mark.parametrize('m', [0, 1, 2])
def test_a_smooth_pipe_has_no_beam_impedance(m):
    fom = FullOrderModel(_mesh(Beampipe(R=40, L=150)), m=m, n_port_modes=3, beam=True)
    res = fom.solve([1.5e9, 4.0e9], progress=False)
    assert np.max(np.abs(res.matched_beam_voltage())) < 1e-8
    assert np.max(np.abs(res.k_Z)) < 1e-8


@pytest.mark.parametrize('m', [0, 1])
def test_tails_make_the_impedance_independent_of_the_pipe_length(m):
    freqs = [3.3e9, 4.5e9]
    z, z_no = [], []
    for pipe in (60, 150):
        fom = FullOrderModel(_mesh(Pillbox(1, [100, 100, 40, 0, pipe], beampipe='both')),
                             m=m, n_port_modes=4, beam=True)
        res = fom.solve(freqs, progress=False)
        z.append(res.matched_beam_voltage(tails=True))
        z_no.append(res.matched_beam_voltage(tails=False))
    rel = np.abs(z[0] - z[1]) / np.abs(z[1])
    rel_no = np.abs(z_no[0] - z_no[1]) / np.abs(z_no[1])
    assert np.max(rel) < 2e-3
    assert np.max(rel_no) > 10 * np.max(rel)


def test_free_and_pipe_references_agree_on_equal_pipes(pillbox_mesh):
    """At beta = 1 exactly; at beta < 1 they differ by the image field's voltage
    over the model, -(z2 - z1) E_z,img(r_t) / N_m(r_t)."""
    freqs = np.array([1.5e9, 3.3e9])
    for m, beta in ((0, 1.0), (1, 1.0), (0, 0.7), (1, 0.7)):
        z = {}
        for ref in ('pipe', 'free'):
            fom = FullOrderModel(pillbox_mesh, m=m, n_port_modes=4,
                                 beam={'beta': beta, 'reference': ref})
            z[ref] = -fom.solve(freqs, progress=False).matched_beam_voltage(tails=beta >= 1)
        if beta >= 1:
            assert np.allclose(z['free'], z['pipe'], rtol=1e-5)
            continue
        r_t, length = fom.beam.r_t, fom.ports[1].z - fom.ports[0].z
        pred = []
        for f in freqs:
            om = 2 * np.pi * f
            ez = Potential(m, beta, om, 'image', 0.04).fields(np.array([r_t]))[2][0]
            pred.append(-length * ez / multipole_norm(m, kinematics(om, beta)[1], r_t))
        assert np.allclose(z['free'] - z['pipe'], pred, rtol=1e-3)


def test_step_out_approaches_the_optical_limit():
    step = Assembly([Beampipe(R=20, L=60), Beampipe(R=40, L=60)], allow_steps=True)
    fom = FullOrderModel(_mesh(step, h=3), m=0, n_port_modes=8, beam=True)
    assert fom.beam.reference == 'free'
    z = -fom.solve([20e9], progress=False).matched_beam_voltage()[0]
    assert z.real == pytest.approx(376.730313668 / np.pi * np.log(2), rel=0.02)


# -- reduction and concatenation ---------------------------------------------------

@pytest.fixture(scope='module')
def pillbox_rom(pillbox_mesh):
    fom = FullOrderModel(pillbox_mesh, m=0, n_port_modes=3, beam=True)
    rom = fom.reduce(tol=1e-9, frequencies=np.linspace(1e9, 5e9, 13), progress=False)
    return fom, rom


def test_reduced_model_reproduces_the_full_order_one(pillbox_rom):
    fom, rom = pillbox_rom
    freqs = np.linspace(1.1e9, 4.9e9, 9)
    ref, red = fom.solve(freqs, progress=False), rom.solve(freqs)
    assert np.max(np.abs(red.S - ref.S)) < 1e-5
    zf, zr = ref.matched_beam_voltage(), red.matched_beam_voltage()
    assert np.max(np.abs(zr - zf)) < 1e-5 * np.max(np.abs(zf))


@pytest.mark.parametrize('m', [0, 1])
def test_reduced_eigenmodes_are_the_eigenmode_solvers(tmp_path, pillbox_mesh, m):
    fom = FullOrderModel(pillbox_mesh, m=m, n_port_modes=3)
    rom = fom.reduce(tol=1e-9, frequencies=np.linspace(1e9, 4e9, 12), progress=False)
    table = rom.eigenmode_table(fmax=3.2e9)
    cav = Pillbox(1, PILLBOX, beampipe='both')
    cav.set_workspace(os.path.join(tmp_path, 'pb'))
    cav.eigenmode.run({'n_modes': 8, 'polarisation': m, 'boundary_conditions': 'mm',
                       'mesh_config': {'h': 10, 'p': 3}})
    eig = np.sort(cav.eigenmode.qois_df['freq [MHz]'].values)
    eig = eig[(eig > 1000) & (eig < 3200)]
    assert len(table) == len(eig)                      # no spurious resonances
    assert np.allclose(table['f [MHz]'].values, eig, rtol=1e-8)
    ax = cav.eigenmode.plot_modes('R/Q', polarisation=m, show=False)
    assert ax.collections and ax.get_yscale() == 'log'


def test_concatenation_matches_the_one_piece_model():
    band = np.linspace(1e9, 4e9, 12)
    whole = FullOrderModel(_mesh(Pillbox(1, PILLBOX, beampipe='both')), m=0, n_port_modes=3)
    f_whole = whole.reduce(tol=1e-9, frequencies=band, progress=False).eigenmodes(fmax=3.2e9)[0]
    parts = [FullOrderModel(_mesh(c), m=0, n_port_modes=3, beam=True).reduce(
        tol=1e-9, frequencies=band, progress=False)
        for c in (Beampipe(R=40, L=30), Pillbox(1, [100, 100, 40, 0, 30], beampipe='both'),
                  Beampipe(R=40, L=30))]
    joined = concatenate(parts)
    f_joined = joined.eigenmodes(fmax=3.2e9)[0]
    assert len(f_joined) == len(f_whole)
    assert np.allclose(f_joined, f_whole, rtol=1e-4)   # separate meshes, h = 10 mm
    assert joined.solve([3.3e9]).has_beam


# -- namespace ---------------------------------------------------------------------

def test_namespace_runs_reduces_and_reopens(tmp_path):
    cav = Pillbox(1, PILLBOX, beampipe='both')
    cav.set_workspace(os.path.join(tmp_path, 'pb'))
    cav.fds.run(frequencies=[1000, 4000, 7], polarisation=[0, 1], beam=True,
                mesh_config={'h': 12, 'p': 3}, progress=False)
    cav.fds.reduce(tol=1e-9, n_snapshots=10, polarisation=[0, 1], progress=False)
    zl = cav.fds.impedance('longitudinal', source='fom')
    assert list(zl.columns) == ['f [MHz]', '|Z| [kOhm]', 'Re(Z) [kOhm]', 'Im(Z) [kOhm]']
    assert '|Z| [kOhm/m]' in cav.fds.impedance('transverse').columns
    assert cav.fds.s_parameters().shape[0] == 7
    assert len(cav.fds.eigenmodes(source='rom')) > 0
    # the reduced model on another grid, and the mode plots
    dense = cav.fds.impedance('longitudinal', frequencies=[1500, 2500, 3500])
    assert list(dense['f [MHz]']) == [1500, 2500, 3500]
    on_grid = cav.fds.impedance('longitudinal', source='rom')
    i = int(np.argmin(np.abs(on_grid['f [MHz]'] - 2500)))
    assert dense['Im(Z) [kOhm]'].iloc[1] == pytest.approx(on_grid['Im(Z) [kOhm]'].iloc[i])
    ax = cav.fds.plot_modes('R/Q', polarisation=0, show=False)
    assert ax.collections and ax.get_yscale() == 'log'
    ax = cav.fds.plot_modes('Q', polarisation=1, show=False)
    assert ax.collections

    again = Pillbox(1, PILLBOX, beampipe='both')
    again.set_workspace(os.path.join(tmp_path, 'pb'))
    assert again.fds.result().source == 'rom'
    zr = again.fds.impedance('longitudinal', source='rom')
    assert np.allclose(zr['Re(Z) [kOhm]'], zl['Re(Z) [kOhm]'], atol=1e-6 * zl['|Z| [kOhm]'].max())


def test_coupled_assembly_joins_its_elements(tmp_path):
    line = Assembly([Beampipe(R=40, L=30), Pillbox(1, [100, 100, 40, 0, 30], beampipe='both'),
                     Beampipe(R=40, L=30)], name='line')
    line.set_workspace(os.path.join(tmp_path, 'line'))
    line.fds.run(frequencies=[1000, 4000, 7], strategy='coupled', beam=True,
                 mesh_config={'h': 12, 'p': 3}, reduce={'tol': 1e-9, 'n_snapshots': 10},
                 progress=False)
    foms = line.fds.fom
    assert foms[0] is foms[2]                          # the repeated pipe, solved once
    assert line.fds.result().source == 'concat'
    assert len(line.fds.eigenmodes(source='concat')) > 0
