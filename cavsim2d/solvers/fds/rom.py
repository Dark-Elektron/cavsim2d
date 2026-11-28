"""Reduced-order models of the frequency-domain solver (cavsim3d theory 6, 8, 12).

Proper orthogonal decomposition of the full-order solutions: the snapshots of the
port excitations (and of the beam column) at a few frequencies span a basis ``V``
of the free dofs, onto which ``K``, ``M``, ``D`` and ``B`` are projected. With the
reduced mass matrix made the identity (``W = V Q_L^-1``),

    (A_hat - w^2 (1 - j D_hat)) y = w B_hat,     Z = j B_hat^T y,

an ``r x r`` system, and for a lossless model one eigendecomposition of ``A_hat``
solves every frequency at once; its eigenvalues are the reduced model's
resonances.

The beam column has inhomogeneous wall data. Only its free part is reduced: the
lift ``g(w)`` keeps the walls exact, and enters the reduced load as
``-W^T A_fd(w) g(w)``. ``g``, the material and port loads and the port offsets
change shape with frequency (the beam's phase ``exp(-j k_b z)``; at ``beta < 1``
also the radial profile), so they are interpolated in ``w`` at Chebyshev points of
the band, each with the phase of the model's centre ``z_c`` taken out (cavsim3d
theory 12.4). The voltage functional and the pipe tails are analytic. A reduced
model therefore solves at any frequency of its band without the mesh.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla

from cavsim2d.solvers.fds.beam import (BeamSetup, kinematics, line_weights,
                                       tail_coefficients)
from cavsim2d.constants import c0
from cavsim2d.solvers.fds.modes import mode_table
from cavsim2d.solvers.fds.ports import Port, reference_impedances
from cavsim2d.solvers.fds.results import SweepResult
from cavsim2d.utils.printing import info, warning

#: Eigenfrequencies below this [Hz] are the static null space (see fom.py).
STATIC_CUTOFF = 1e6

#: A reduced model is trusted this far (fraction of the band width) outside its
#: training band; its resonances are listed only inside it.
BAND_MARGIN = 0.1

#: Chebyshev interpolation of the beam data must reproduce a direct evaluation to
#: this relative accuracy at test frequencies, or more points are taken.
AFFINE_TOL = 1e-9


def chebyshev_nodes(lo, hi, n):
    """Chebyshev points of the second kind on ``[lo, hi]`` (ascending)."""
    k = np.arange(n)
    return 0.5 * (lo + hi) - 0.5 * (hi - lo) * np.cos(np.pi * k / (n - 1))


def lagrange_weights(nodes, w):
    """Barycentric Lagrange basis ``L_l(w)`` on Chebyshev points of the second kind."""
    n = len(nodes)
    bw = (-1.0) ** np.arange(n)
    bw[0] *= 0.5
    bw[-1] *= 0.5
    d = w - nodes
    hit = np.isclose(d, 0.0, rtol=0, atol=1e-14 * max(abs(w), 1.0))
    if np.any(hit):
        out = np.zeros(n)
        out[np.argmax(hit)] = 1.0
        return out
    t = bw / d
    return t / t.sum()


class BeamAffine:
    """The beam data of a reduced model in interpolated (affine) form."""

    def __init__(self, band, zc, nodes, F, Bg, Pg, Rr, P_hat, z_points, weights, r_t,
                 setup, m, ports, summary):
        self.band, self.zc, self.nodes = band, float(zc), np.asarray(nodes)
        self.F = F            # (m_nodes, r): reduced load incl. the lift's share
        self.Bg = Bg          # (m_nodes, n_modes): B^T g
        self.Pg = Pg          # (m_nodes, n_points): E_z of g at the line points
        self.Rr = Rr          # (m_nodes, n_modes): port offsets r
        self.P_hat = P_hat    # (n_points, r)
        self.z_points, self.weights, self.r_t = z_points, weights, float(r_t)
        self.setup, self.m, self.ports, self.summary = setup, int(m), ports, summary

    def _interp(self, omega, table):
        kb, _, _ = kinematics(omega, self.setup.beta)
        return np.exp(-1j * kb * self.zc) * (lagrange_weights(self.nodes, omega) @ table)

    def load(self, omega):
        """Reduced right-hand side ``W^T (f - A_fd g)``; see :meth:`ReducedModel`."""
        return self._interp(omega, self.F)

    def port_voltage_offset(self, omega):
        """``B^T g - r``: what the lift and the image field add to the port voltages."""
        return self._interp(omega, self.Bg) - self._interp(omega, self.Rr)

    def lift_line(self, omega):
        return self._interp(omega, self.Pg)

    def weights_at(self, omega):
        return line_weights(self.z_points, self.weights, self.m, self.setup.beta,
                            self.r_t, omega)

    def tails(self, omega, ports=None):
        return tail_coefficients(ports or self.ports, self.m, self.setup.beta,
                                 self.r_t, omega)


class ReducedModel:
    """A POD-reduced model: ``A_hat``, ``B_hat`` (``D_hat`` if lossy), the basis
    ``W`` back to the full-order free dofs, and the beam's affine data."""

    def __init__(self, A, B, ports, m, band, D=None, W=None, free=None, beam=None,
                 name='rom', fom=None, line=None):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.D = None if D is None else np.asarray(D, dtype=float)
        self.ports = list(ports)
        self.m = int(m)
        self.band = (float(band[0]), float(band[1]))       # training band [Hz]
        self.W, self.free = W, free
        self.beam = beam
        self.name = name
        self.fom = fom
        # the voltage line in reduced form: {'z_points', 'weights', 'r_t', 'P_hat'}
        self.line = line
        self.result = None
        self._eig = None

    @property
    def rank(self):
        return self.A.shape[0]

    @property
    def lossy(self):
        return self.D is not None

    # -- construction -----------------------------------------------------------
    @classmethod
    def from_fom(cls, fom, tol=1e-8, progress=True):
        """Reduce *fom* from its stored snapshots (``fom.snapshots``)."""
        snaps = fom.snapshots
        if snaps is None:
            raise ValueError("the full-order model has no snapshots; solve it with "
                             "store_snapshots=True first")
        free = fom.free
        Xp = snaps['ports']                       # (n_s, n_free, n_pm)
        n_s = Xp.shape[0]
        families = [_real_columns(np.concatenate([Xp[i] for i in range(n_s)], axis=1))]
        if snaps.get('beam') is not None:
            families.append(_real_columns(snaps['beam'].T))
        Kf = fom.K[free][:, free].tocsc()
        Mf = fom.M[free][:, free].tocsc()
        # Split every snapshot M-orthogonally into its curl-free part (the static
        # null space of K) and the rest, and reduce the two separately. A basis
        # that mixes them has Rayleigh quotients anywhere between 0 and the first
        # resonance, i.e. spurious resonances; split, K vanishes on the first block
        # (which keeps the quasi-static share of Z) and the second block's
        # eigenvalues are bounded below by the true ones.
        G = fom.kernel_basis()
        GtMG = spla.splu((G.T @ (Mf @ G)).tocsc())

        def kernel_part(X):
            return G @ GtMG.solve(np.asarray(G.T @ (Mf @ X)))

        blocks = []
        for split in ('kernel', 'physical'):
            # Each family scaled by its own largest singular value, so the
            # truncation does not drop the smaller one (cavsim3d theory 12.3).
            scaled = []
            for X in families:
                Xk = kernel_part(X)
                Xs_ = Xk if split == 'kernel' else X - Xk
                s1 = np.linalg.norm(Xs_, 2) if Xs_.size else 0.0
                if s1 > 0:
                    scaled.append(Xs_ / s1)
            if not scaled:
                continue
            U, sv, _ = np.linalg.svd(np.concatenate(scaled, axis=1), full_matrices=False)
            r = int(np.sum(sv / sv[0] > tol))
            V = U[:, :r]
            if split == 'physical':
                # make it M-orthogonal to the kernel block exactly
                V = V - kernel_part(V)
            Mh = V.T @ (Mf @ V)
            Mh = 0.5 * (Mh + Mh.T)
            lam, Q = np.linalg.eigh(Mh)
            keep = lam > 1e-12 * lam.max()
            blocks.append((split, V @ (Q[:, keep] / np.sqrt(lam[keep]))))
        W = np.concatenate([Wb for _, Wb in blocks], axis=1)
        n_ker = sum(Wb.shape[1] for split, Wb in blocks if split == 'kernel')
        A = W.T @ (Kf @ W)
        A = 0.5 * (A + A.T)
        # the kernel block is exactly curl-free: drop round-off couplings
        A[:n_ker, :] = 0.0
        A[:, :n_ker] = 0.0
        B = W.T @ fom.B[free]
        D = None
        if fom.D is not None:
            Df = fom.D[free][:, free]
            D = W.T @ (Df @ W)
            D = 0.5 * (D + D.T)
        n_cols = sum(X.shape[1] for X in families)
        band = (float(snaps['frequencies'].min()), float(snaps['frequencies'].max()))
        info(f"{fom.name}: reduced {int(free.sum())} free dofs to {W.shape[1]} "
             f"({n_ker} static, tol {tol:g}, {n_cols} snapshot columns from {n_s} "
             "frequencies)")
        beam = _beam_affine(fom, W, band) if fom.beam is not None else None
        line = None
        if fom.line is not None:
            line = {'z_points': fom.line.z_points, 'weights': fom.line.weights,
                    'r_t': fom.line.r_t, 'P_hat': fom.line.P[free].T @ W}
        return cls(A, B, fom.ports, fom.m, band, D=D, W=W, free=free, beam=beam,
                   name=f'{fom.name} (ROM)', fom=fom, line=line)

    # -- solve ------------------------------------------------------------------
    def _check_band(self, freqs):
        lo, hi = self.band
        width = hi - lo
        if freqs.min() < lo - BAND_MARGIN * width or freqs.max() > hi + BAND_MARGIN * width:
            warning(f"{self.name}: solving at {freqs.min() * 1e-6:.1f}-{freqs.max() * 1e-6:.1f} "
                    f"MHz, outside its training band {lo * 1e-6:.1f}-{hi * 1e-6:.1f} MHz: "
                    "the reduced model extrapolates there.")
        if self.beam is not None:
            blo, bhi = self.beam.band
            if freqs.min() * 2 * np.pi < blo * (1 - 1e-12) or freqs.max() * 2 * np.pi > bhi * (1 + 1e-12):
                raise ValueError(
                    f"{self.name}: the beam data are interpolated over "
                    f"{blo / 2 / np.pi * 1e-6:.1f}-{bhi / 2 / np.pi * 1e-6:.1f} MHz only; "
                    "reduce over a wider band to solve the beam outside it.")

    def system(self, omega):
        n = self.rank
        mass = np.eye(n) if self.D is None else np.eye(n) - 1j * self.D
        return self.A - omega ** 2 * mass

    def solve(self, frequencies):
        """Z (and the beam blocks) at *frequencies* [Hz]: a :class:`SweepResult`."""
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
        self._check_band(freqs)
        nf, n_pm = len(freqs), self.B.shape[1]
        Z = np.zeros((nf, n_pm, n_pm), dtype=complex)
        beam = self.beam
        kZ = hZ = zoc = tau = None
        if beam is not None:
            kZ = np.zeros((nf, n_pm), dtype=complex)
            hZ = np.zeros((nf, n_pm), dtype=complex)
            zoc = np.zeros(nf, dtype=complex)
            tau = np.zeros((nf, n_pm), dtype=complex)
        for i, f in enumerate(freqs):
            omega = 2 * np.pi * f
            Y, yb = self._solve_one(omega)
            Z[i] = 1j * (self.B.T @ Y)
            if beam is not None:
                w = beam.weights_at(omega)
                kZ[i] = self.B.T @ yb + beam.port_voltage_offset(omega)
                zoc[i] = w @ (beam.P_hat @ yb + beam.lift_line(omega))
                hZ[i] = 1j * (w @ (beam.P_hat @ Y))
                tau[i] = beam.tails(omega)
        self.result = SweepResult(freqs, Z, self.ports, self.m, k_Z=kZ, h_Z=hZ, z_oc=zoc,
                                  tau=tau, beam=None if beam is None else beam.summary,
                                  source='rom')
        return self.result

    def _solve_one(self, omega):
        """Reduced port solutions ``Y`` (``r x n_pm``) and beam column ``y_b``."""
        if self.D is None:
            if self._eig is None:
                self._eig = np.linalg.eigh(self.A)
            lam, phi = self._eig
            proj = phi.T @ self.B
            Y = omega * phi @ (proj / (lam - omega ** 2)[:, None])
            yb = None
            if self.beam is not None:
                b = phi.T @ self.beam.load(omega)
                yb = phi @ (b / (lam - omega ** 2))
            return Y.astype(complex), yb
        A = self.system(omega)
        rhs = omega * self.B.astype(complex)
        if self.beam is not None:
            rhs = np.column_stack([rhs, self.beam.load(omega)])
        sol = np.linalg.solve(A, rhs)
        if self.beam is not None:
            return sol[:, :-1], sol[:, -1]
        return sol, None

    # -- resonances ---------------------------------------------------------------
    def eigenmodes(self, fmin=None, fmax=None):
        """Resonances with every port a magnetic wall: the eigenvalues of ``A_hat``.

        Listed within :data:`BAND_MARGIN` of the training band unless *fmin* /
        *fmax* [Hz] say otherwise (outside the band a projection has spurious
        eigenvalues). Returns ``(frequencies [Hz], reduced vectors)``.
        """
        lam, phi = np.linalg.eigh(self.A)
        f = np.sqrt(np.abs(lam)) / (2 * np.pi) * np.sign(lam)
        lo, hi = self.band
        width = hi - lo
        fmin = lo - BAND_MARGIN * width if fmin is None else fmin
        fmax = hi + BAND_MARGIN * width if fmax is None else fmax
        keep = (f > STATIC_CUTOFF) & (f >= fmin) & (f <= fmax)
        return f[keep], phi[:, keep]

    def eigenmode_table(self, fmin=None, fmax=None, beta=1.0):
        """:meth:`eigenmodes` as a DataFrame with the R/Q of each mode."""
        f, phi = self.eigenmodes(fmin, fmax)
        ln = self.line
        if ln is None:
            return mode_table(f, None, None, self.m, beta, source=self.source)
        return mode_table(f, ln['P_hat'] @ phi, None, self.m, beta, source=self.source,
                          z_points=ln['z_points'], weights=ln['weights'], r_t=ln['r_t'])

    @property
    def source(self):
        return 'rom'

    def loaded_resonances(self, fmin=None, fmax=None, max_iter=30, tol=1e-12):
        """Resonances with every port mode terminated in its wave impedance
        (cavsim3d theory 8.1): ``(A_hat + j w B_hat Y0(w) B_hat^T - w^2) y = 0``.

        Solved by the linearisation of size ``2r`` with ``Y0`` frozen, then again
        with ``Y0`` at the frequency found, until it settles. ``Y0`` is evaluated
        on the real axis, at ``Re w``: on the branch of the outgoing (or decaying)
        mode, which a complex ``w`` would leave. Each closed-problem mode is
        followed by the eigenvector it overlaps most, and a loaded resonance
        belongs to one closed mode only: where two land on the same one, the
        closed mode it overlaps less has no resonance of its own (a strongly
        damped mode) and is left out.

        Returns a DataFrame: ``f [MHz]``, ``Q_L []`` (``inf`` for a trapped mode,
        whose damping is at round-off), the closed-problem frequency it continues,
        and the external Q of each port, ``Q_ext,p = Q_L P / P_p``.
        """
        f0, phi0 = self.eigenmodes(fmin, fmax)
        n = self.rank
        found = []
        for j, fc in enumerate(f0):
            w = 2 * np.pi * fc + 0j
            v = phi0[:, j].astype(complex)
            for _ in range(max_iter):
                Y0 = 1.0 / reference_impedances(self.ports, [w.real])[0]
                Cb = (self.B * Y0) @ self.B.T
                L = np.block([[np.zeros((n, n)), np.eye(n)], [self.A, 1j * Cb]])
                vals, vecs = np.linalg.eig(L)
                top = vecs[:n] / np.linalg.norm(vecs[:n], axis=0)
                overlap = np.abs(v.conj() @ top) * (vals.real > 0)
                k = int(np.argmax(overlap))
                w_new, v = vals[k], top[:, k]
                done = abs(w_new - w) <= tol * abs(w)
                w = w_new
                if done:
                    break
            own = abs(phi0[:, j] @ v) / np.linalg.norm(v)
            found.append((w, v, own, fc))
        # one closed mode per loaded resonance
        keep = np.ones(len(found), dtype=bool)
        for i in range(len(found)):
            for k in range(i + 1, len(found)):
                if keep[i] and keep[k] and abs(found[i][0] - found[k][0]) <= 1e-8 * abs(found[i][0]):
                    keep[k if found[i][2] >= found[k][2] else i] = False
        rows = []
        for (w, v, own, fc), ok in zip(found, keep):
            if not ok:
                continue
            Y0 = 1.0 / reference_impedances(self.ports, [w.real])[0]
            p_mode = np.real(Y0) * np.abs(self.B.T @ v) ** 2
            trapped = abs(w.imag) <= 1e-10 * abs(w.real)
            QL = np.inf if trapped else w.real / (2 * w.imag)
            row = {'f [MHz]': w.real / (2 * np.pi) * 1e-6, 'Q_L []': QL,
                   'f_closed [MHz]': fc * 1e-6}
            total, idx = p_mode.sum(), 0
            for p in self.ports:
                pp = p_mode[idx: idx + len(p.modes)].sum()
                idx += len(p.modes)
                row[f'Q_ext,{p.name} []'] = np.inf if trapped or pp <= 0 else QL * total / pp
            rows.append(row)
        return pd.DataFrame(rows)

    def field(self, y):
        """Full-order coefficients (all dofs) of reduced coordinates *y*."""
        if self.W is None:
            raise ValueError("this reduced model carries no basis (it was loaded "
                             "without one); fields need the full-order mesh")
        out = np.zeros(len(self.free), dtype=np.result_type(y, float))
        out[self.free] = self.W @ y
        return out

    # -- persistence ----------------------------------------------------------
    def save(self, folder, section='global', basis=True):
        """Write ``rom_<section>.npz`` / ``.json`` to *folder*; *basis* keeps ``W``
        (needed for fields only)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {'A': self.A, 'B': self.B}
        if self.D is not None:
            arrays['D'] = self.D
        if basis and self.W is not None:
            arrays['W'] = self.W
            arrays['free'] = self.free
        if self.line is not None:
            arrays.update({'line_z_points': self.line['z_points'],
                           'line_weights': self.line['weights'],
                           'line_P_hat': self.line['P_hat']})
        bm = self.beam
        if bm is not None:
            arrays.update({'beam_nodes': bm.nodes, 'beam_F': bm.F, 'beam_Bg': bm.Bg,
                           'beam_Pg': bm.Pg, 'beam_Rr': bm.Rr, 'beam_P_hat': bm.P_hat,
                           'beam_z_points': bm.z_points, 'beam_weights': bm.weights})
        np.savez_compressed(folder / f'rom_{section}.npz', **arrays)
        meta = {'name': self.name, 'm': self.m, 'band': list(self.band),
                'ports': [p.to_dict() for p in self.ports],
                'line_r_t': None if self.line is None else float(self.line['r_t']),
                'beam': None if bm is None else {
                    'band': list(bm.band), 'zc': bm.zc, 'r_t': bm.r_t,
                    'setup': bm.setup.to_dict(), 'summary': bm.summary}}
        with open(folder / f'rom_{section}.json', 'w') as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, folder, section='global'):
        folder = Path(folder)
        with open(folder / f'rom_{section}.json') as f:
            meta = json.load(f)
        d = np.load(folder / f'rom_{section}.npz')
        ports = [Port.from_dict(p) for p in meta['ports']]
        beam = None
        if meta.get('beam'):
            b = meta['beam']
            setup = BeamSetup(**b['setup'])
            beam = BeamAffine(tuple(b['band']), b['zc'], d['beam_nodes'], d['beam_F'],
                              d['beam_Bg'], d['beam_Pg'], d['beam_Rr'], d['beam_P_hat'],
                              d['beam_z_points'], d['beam_weights'], b['r_t'], setup,
                              meta['m'], ports, b['summary'])
        line = None
        if 'line_P_hat' in d.files:
            line = {'z_points': d['line_z_points'], 'weights': d['line_weights'],
                    'r_t': meta['line_r_t'], 'P_hat': d['line_P_hat']}
        return cls(d['A'], d['B'], ports, meta['m'], meta['band'],
                   D=d['D'] if 'D' in d.files else None,
                   W=d['W'] if 'W' in d.files else None,
                   free=d['free'] if 'free' in d.files else None, beam=beam,
                   name=meta['name'], line=line)

    def __repr__(self):
        lo, hi = self.band
        return (f"ReducedModel({self.name!r}, m={self.m}, rank {self.rank}, band "
                f"{lo * 1e-6:.1f}-{hi * 1e-6:.1f} MHz, {self.B.shape[1]} port modes"
                f"{', beam' if self.beam is not None else ''})")


def _real_columns(X):
    """Real and imaginary parts as separate columns, dropping parts that vanish."""
    X = np.asarray(X)
    cols = [X.real]
    if np.iscomplexobj(X) and np.linalg.norm(X.imag) > 1e-12 * max(np.linalg.norm(X.real), 1e-300):
        cols.append(X.imag)
    return np.concatenate(cols, axis=1)


def _beam_affine(fom, W, band_hz):
    """Interpolated beam data of *fom* reduced onto ``W`` (module docstring)."""
    beam = fom.beam
    free = fom.free
    lo, hi = band_hz
    width = hi - lo
    w_lo = 2 * np.pi * max(lo - BAND_MARGIN * width, 0.5 * lo)
    w_hi = 2 * np.pi * (hi + BAND_MARGIN * width)
    zc = 0.5 * (fom.ports[0].z + fom.ports[-1].z)
    half = 0.5 * abs(fom.ports[-1].z - fom.ports[0].z)
    tbw = 0.5 * (w_hi - w_lo) * half / (beam.setup.beta * c0)
    n = int(np.ceil(1.2 * tbw)) + 24
    Kc = fom.K.tocsr()
    Mc = fom.M.tocsr()
    Dc = None if fom.D is None else fom.D.tocsr()

    def node_data(omega):
        kb, _, _ = kinematics(omega, beam.setup.beta)
        shift = np.exp(1j * kb * zc)
        g = beam.lift(omega)
        f = beam.load(omega)
        rhs_full = -(Kc @ g) + omega ** 2 * (Mc @ g)
        if Dc is not None:
            rhs_full = rhs_full - 1j * omega ** 2 * (Dc @ g)
        if f is not None:
            rhs_full = rhs_full + f
        return (shift * (W.T @ rhs_full[free]), shift * (fom.B.T @ g),
                shift * (beam.P.T @ g), shift * beam.port_offsets(omega))

    while True:
        nodes = chebyshev_nodes(w_lo, w_hi, n)
        tables = [node_data(w) for w in nodes]
        F, Bg, Pg, Rr = (np.array([t[i] for t in tables]) for i in range(4))
        # check the interpolation of the reduced load at frequencies between nodes
        test = 0.5 * (nodes[1:] + nodes[:-1])[:: max(1, (n - 1) // 6)]
        err = 0.0
        for w in test:
            kb, _, _ = kinematics(w, beam.setup.beta)
            exact = node_data(w)[0] * np.exp(-1j * kb * zc)
            approx = np.exp(-1j * kb * zc) * (lagrange_weights(nodes, w) @ F)
            err = max(err, np.linalg.norm(approx - exact) / max(np.linalg.norm(exact), 1e-300))
        if err <= AFFINE_TOL or n > 2000:
            break
        n = int(1.5 * n)
    if err > AFFINE_TOL:
        warning(f"{fom.name}: the beam data interpolate to {err:.1e} only")
    P_hat = beam.P[free].T @ W
    info(f"{fom.name}: beam data at {n} Chebyshev points over "
         f"{w_lo / 2 / np.pi * 1e-6:.0f}-{w_hi / 2 / np.pi * 1e-6:.0f} MHz "
         f"(interpolation error {err:.1e})")
    return BeamAffine((w_lo, w_hi), zc, nodes, F, Bg, Pg, Rr, P_hat, beam.z_points,
                      beam.weights, beam.r_t, beam.setup, beam.m, fom.ports, beam.summary())
