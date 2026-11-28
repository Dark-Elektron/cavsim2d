"""Concatenation of reduced models through their port modes (cavsim3d theory 7).

Segments ``1 .. n`` are joined in a chain: port ``2`` of segment ``i`` meets port
``1`` of segment ``i + 1``. Both faces must carry the same modes (type, order,
radial index, radius), which is a checked condition. The reduced systems are put
block-diagonally, and continuity of every modal voltage at a cut,

    B_a^T y_a = B_b^T y_b,     i.e. G^T y = 0,

is enforced by restricting ``y`` to an orthonormal basis ``N`` of the null space of
``G^T``. The current balance is the natural condition of that Galerkin projection.
The joined system ``A_c = N^T A N``, ``B_c = N^T B_ext`` is a reduced model like any
other: it sweeps, has eigenmodes and loaded resonances, and keeps only the outer
ports.

With the beam, each segment's beam column enters with the delay of its position,
``d_i = exp(-j k_b z_i)``, and its beam voltage with ``exp(+j k_b z_i)``. The port
voltages describe the field beyond the beam's own pipe field, ``V = B^T e_s - r``,
so the lift and the image field add a known part ``q`` to them; continuity is then
``G^T y = s`` with ``s`` from the ``q`` of the two faces, solved exactly by a
particular solution plus the null-space part. Every segment must use the same
reference field (the same pipe, or free space).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag, null_space

from cavsim2d.solvers.fds.beam import kinematics, tail_coefficients
from cavsim2d.solvers.fds.modes import mode_table
from cavsim2d.solvers.fds.ports import Port
from cavsim2d.solvers.fds.results import SweepResult
from cavsim2d.solvers.fds.rom import ReducedModel
from cavsim2d.utils.printing import info

#: Relative tolerance on matching port radii and planes at a cut.
JOIN_TOL = 1e-9


def _modes_match(pa, pb):
    if len(pa.modes) != len(pb.modes):
        return False
    for ma, mb in zip(pa.modes, pb.modes):
        if (ma.kind, ma.m, ma.n) != (mb.kind, mb.m, mb.n):
            return False
        if abs(ma.radius - mb.radius) > JOIN_TOL * max(ma.radius, mb.radius):
            return False
        if abs(ma.eps_r - mb.eps_r) > 1e-12:
            return False
    return True


class ConcatenatedSystem(ReducedModel):
    """Reduced segments joined into one model. Construct with
    :func:`concatenate`."""

    def __init__(self, parts, offsets, N, A, B, D, ports, band, n_pairs, name='concat'):
        super().__init__(A, B, ports, parts[0].m, band, D=D, name=name)
        self.parts = list(parts)
        self.offsets = np.asarray(offsets, dtype=float)
        self.N = N
        self.n_pairs = n_pairs
        self._layout()
        self.beam = None
        self._has_beam = all(p.beam is not None for p in self.parts)

    def _layout(self):
        """Column and row slices of each part in the block system."""
        self._rows, self._cols = [], []
        r0 = c0 = 0
        for p in self.parts:
            self._rows.append(slice(r0, r0 + p.rank))
            self._cols.append(slice(c0, c0 + p.B.shape[1]))
            r0 += p.rank
            c0 += p.B.shape[1]
        self._r_blk = r0
        self._A_blk = block_diag(*[p.A for p in self.parts])
        self._B_blk = block_diag(*[p.B for p in self.parts])
        lossy = any(p.D is not None for p in self.parts)
        self._D_blk = block_diag(*[p.D if p.D is not None else np.zeros((p.rank, p.rank))
                                   for p in self.parts]) if lossy else None
        # the two faces of every cut, and the outer port modes
        self._pairs = []
        for i in range(len(self.parts) - 1):
            a = self._cols[i]
            b = self._cols[i + 1]
            na = len(self.parts[i].ports[-1].modes)
            nb = len(self.parts[i + 1].ports[0].modes)
            ia = np.arange(a.start, a.stop)[-na:]
            ib = np.arange(b.start, b.stop)[:nb]
            self._pairs.extend(zip(ia, ib))
        first = self._cols[0]
        last = self._cols[-1]
        n1 = len(self.parts[0].ports[0].modes)
        n2 = len(self.parts[-1].ports[-1].modes)
        self._ext = np.concatenate([np.arange(first.start, first.stop)[:n1],
                                    np.arange(last.start, last.stop)[-n2:]])
        ia = np.array([a for a, _ in self._pairs], dtype=int)
        ib = np.array([b for _, b in self._pairs], dtype=int)
        self._G = self._B_blk[:, ia] - self._B_blk[:, ib]
        self._ia, self._ib = ia, ib

    @property
    def has_beam(self):
        return self._has_beam

    # -- solve ------------------------------------------------------------------
    def solve(self, frequencies):
        """Z of the joined model (and, if every segment has one, the beam blocks)."""
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
        self._check_band(freqs)
        nf, n_pm = len(freqs), self.B.shape[1]
        Z = np.zeros((nf, n_pm, n_pm), dtype=complex)
        beam = self._has_beam
        kZ = hZ = zoc = tau = None
        if beam:
            self._check_beams()
            kZ = np.zeros((nf, n_pm), dtype=complex)
            hZ = np.zeros((nf, n_pm), dtype=complex)
            zoc = np.zeros(nf, dtype=complex)
            tau = np.zeros((nf, n_pm), dtype=complex)
        for i, f in enumerate(freqs):
            omega = 2 * np.pi * f
            Yc, _ = self._solve_one_ports(omega)
            Z[i] = 1j * (self.B.T @ Yc)
            if beam:
                kZ[i], hZ[i], zoc[i] = self._beam_one(omega, self.N @ Yc)
                tau[i] = tail_coefficients(self.ports, self.m, self._setup.beta,
                                           self._r_t, omega)
        summary = None
        if beam:
            summary = dict(self.parts[0].beam.summary, segments=len(self.parts))
        self.result = SweepResult(freqs, Z, self.ports, self.m, k_Z=kZ, h_Z=hZ, z_oc=zoc,
                                  tau=tau, beam=summary, source='concat')
        return self.result

    def _solve_one_ports(self, omega):
        if self.D is None:
            if self._eig is None:
                self._eig = np.linalg.eigh(self.A)
            lam, phi = self._eig
            Y = omega * phi @ ((phi.T @ self.B) / (lam - omega ** 2)[:, None])
            return Y.astype(complex), None
        return np.linalg.solve(self.system(omega), omega * self.B.astype(complex)), None

    def _check_beams(self):
        setups = {(p.beam.setup.beta, p.beam.summary['reference'],
                   p.beam.summary.get('reference_radius'), p.beam.r_t) for p in self.parts}
        if len(setups) != 1:
            raise ValueError(
                "the segments' beams differ (velocity, reference field or test radius): "
                f"{sorted(setups, key=str)}. Joined with the beam, every segment needs the "
                "same reference field: the same pipe radius throughout, or reference='free'.")
        self._setup = self.parts[0].beam.setup
        self._r_t = self.parts[0].beam.r_t

    def _blk_system_apply(self, omega, y):
        out = self._A_blk @ y - omega ** 2 * y
        if self._D_blk is not None:
            out = out + 1j * omega ** 2 * (self._D_blk @ y)
        return out

    def _beam_one(self, omega, Y_ports_blk):
        """``(k_Z, h_Z, z_oc)`` of the joined model at *omega*."""
        kb, _, _ = kinematics(omega, self._setup.beta)
        d = np.exp(-1j * kb * self.offsets)
        rhs = np.zeros(self._r_blk, dtype=complex)
        q = np.zeros(self._B_blk.shape[1], dtype=complex)
        for i, p in enumerate(self.parts):
            rhs[self._rows[i]] = d[i] * p.beam.load(omega)
            q[self._cols[i]] = d[i] * p.beam.port_voltage_offset(omega)
        # continuity B_a^T y + q_a = B_b^T y + q_b  ->  G^T y = q_b - q_a
        s = q[self._ib] - q[self._ia]
        G = self._G
        y_p = G @ np.linalg.lstsq(G.T @ G, s, rcond=None)[0] if len(s) else np.zeros(self._r_blk)
        r_c = self.N.T @ (rhs - self._blk_system_apply(omega, y_p))
        y_c = np.linalg.solve(self.system(omega), r_c)
        y = y_p + self.N @ y_c
        kZ = self._B_blk[:, self._ext].T @ y + q[self._ext]
        zoc = 0.0 + 0.0j
        hZ = np.zeros(len(self._ext), dtype=complex)
        for i, p in enumerate(self.parts):
            w = p.beam.weights_at(omega) * np.exp(1j * kb * self.offsets[i])
            yi = y[self._rows[i]]
            zoc += w @ (p.beam.P_hat @ yi + d[i] * p.beam.lift_line(omega))
            hZ += 1j * (w @ (p.beam.P_hat @ Y_ports_blk[self._rows[i]]))
        return kZ, hZ, zoc

    @property
    def source(self):
        return 'concat'

    def eigenmode_table(self, fmin=None, fmax=None, beta=1.0):
        """Resonances of the joined model with the R/Q of each mode (voltage
        summed over the segments)."""
        f, phi = self.eigenmodes(fmin, fmax)
        lines = [p.line for p in self.parts]
        if any(ln is None for ln in lines):
            return mode_table(f, None, None, self.m, beta, source='concat')
        yb = self.N @ phi
        ez = [ln['P_hat'] @ yb[self._rows[i]] for i, ln in enumerate(lines)]
        return mode_table(f, ez, None, self.m, beta, source='concat',
                          z_points=[ln['z_points'] for ln in lines],
                          weights=[ln['weights'] for ln in lines],
                          r_t=lines[0]['r_t'], offsets=self.offsets)

    # -- fields -------------------------------------------------------------------
    def field(self, y):
        """Per segment, the full-order coefficients of joined coordinates *y*."""
        yb = self.N @ y
        return [p.field(yb[self._rows[i]]) for i, p in enumerate(self.parts)]

    def __repr__(self):
        lo, hi = self.band
        return (f"ConcatenatedSystem({len(self.parts)} segments, m={self.m}, rank "
                f"{self.rank}, {self.n_pairs} joined port modes, band "
                f"{lo * 1e-6:.1f}-{hi * 1e-6:.1f} MHz"
                f"{', beam' if self._has_beam else ''})")


def concatenate(parts, offsets=None, name='concat'):
    """Join reduced models in a chain (port 2 of each to port 1 of the next).

    *offsets* [m] place each segment's own frame in the global one; by default
    each segment starts where the previous one ends. Returns a
    :class:`ConcatenatedSystem`.
    """
    parts = list(parts)
    if len(parts) < 2:
        raise ValueError("concatenation needs at least two segments")
    m = {p.m for p in parts}
    if len(m) != 1:
        raise ValueError(f"the segments have different azimuthal orders {sorted(m)}")
    for p in parts:
        if len(p.ports) != 2:
            raise ValueError(f"{p.name}: a segment needs two ports to be chained")
    if offsets is None:
        offsets = [0.0]
        for a, b in zip(parts[:-1], parts[1:]):
            offsets.append(offsets[-1] + a.ports[-1].z - b.ports[0].z)
    offsets = np.asarray(offsets, dtype=float)
    for i, (a, b) in enumerate(zip(parts[:-1], parts[1:])):
        pa, pb = a.ports[-1], b.ports[0]
        za, zb = pa.z + offsets[i], pb.z + offsets[i + 1]
        if abs(za - zb) > JOIN_TOL * max(1.0, abs(za)):
            raise ValueError(f"cut {i + 1}: port planes at z = {za:.6g} and {zb:.6g} m "
                             "do not meet")
        if not _modes_match(pa, pb):
            raise ValueError(
                f"cut {i + 1} between {a.name!r} and {b.name!r}: the two faces carry "
                f"different port modes ({[md.label for md in pa.modes]} at radius "
                f"{pa.radius * 1e3:.4g} mm vs {[md.label for md in pb.modes]} at "
                f"{pb.radius * 1e3:.4g} mm). A cut needs the same pipe and modes on "
                "both sides.")
    lo = max(p.band[0] for p in parts)
    hi = min(p.band[1] for p in parts)
    if lo >= hi:
        raise ValueError("the segments' training bands do not overlap")
    sys = ConcatenatedSystem.__new__(ConcatenatedSystem)
    sys.parts = parts
    sys.offsets = offsets
    sys._layout()
    G = sys._G
    N = null_space(G.T) if G.shape[1] else np.eye(sys._r_blk)
    A = N.T @ sys._A_blk @ N
    A = 0.5 * (A + A.T)
    B = N.T @ sys._B_blk[:, sys._ext]
    D = None
    if sys._D_blk is not None:
        D = N.T @ sys._D_blk @ N
        D = 0.5 * (D + D.T)
    first, last = parts[0].ports[0], parts[-1].ports[-1]
    ports = [Port('1', first.z + offsets[0], first.radius, first.n_z, list(first.modes)),
             Port('2', last.z + offsets[-1], last.radius, last.n_z, list(last.modes))]
    out = ConcatenatedSystem(parts, offsets, N, A, B, D, ports, (lo, hi), G.shape[1], name)
    info(f"{name}: {len(parts)} segments, block rank {sys._r_blk}, {G.shape[1]} joined "
         f"port modes -> rank {out.rank}")
    return out
