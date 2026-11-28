"""Ports of the frequency-domain solver: the pipe ends and their modes.

A port is the end of a straight circular pipe, a segment ``z = z_p, 0 <= r <= b``
that the mesh labels ``PMC``. The undriven port is that magnetic wall: the solver
prescribes the modal currents, ``n x H = sum_n I_n e_n``, and reads the modal
voltages ``V_n = integral E . e_n dS`` (cavsim3d's impedance formulation).

Modes of azimuthal order m
--------------------------
The meridian solve carries one azimuthal order ``m``, in the polarisation
``E_r, E_z ~ cos(m phi)``, ``E_phi ~ sin(m phi)``. Its pipe modes are ``TM_mn``
(``k_c = j_mn / b``) and, for ``m >= 1``, ``TE_mn`` (``k_c = j'_mn / b``), with the
transverse profiles (amplitudes of ``cos``, ``sin``)

    TM:  e = (-k_c J_m'(k_c r),  m J_m(k_c r) / r)
    TE:  e = ( m J_m(k_c r) / r, -k_c J_m'(k_c r))

At ``m = 0`` the TE family (``TE_0n``, ``e_phi = k_c J_1``) lives in the azimuthal
unknown, which at ``m = 0`` decouples from the meridian one, and the TM family in
the meridian unknown. Both are carried, so that both blocks are terminated.

Normalisation
-------------
The profiles are normalised over the whole port disk, angular integral included:
``(2 pi / nu_m) integral (e_r^2 + e_phi^2) r dr = 1`` with ``nu_0 = 1``,
``nu_m = 2``. The forms are scaled by the same factor, so ``Z``, ``Y`` and the modal
voltages are those of the three-dimensional structure for this polarisation, and
``S`` is that of a three-dimensional solver with the polarisation fixed. (For
``m >= 1`` the other polarisation is the same solution rotated by ``pi / 2m``.)

Wave impedances
---------------
``k_z = sqrt(eps_r k0^2 - k_c^2)`` on the branch ``Im k_z <= 0`` (an outgoing wave
``exp(-j k_z |z - z_p|)``), ``Z_TE = w mu0 / k_z``, ``Z_TM = k_z / (w eps0 eps_r)``:
real above cutoff, inductive (TE) or capacitive (TM) below.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

from ngsolve import BND, CoefficientFunction, IfPos, LinearForm, ds, x, y  # type: ignore

from cavsim2d.constants import c0, eps0, mu0
from cavsim2d.solvers.fds.radial import RadialFunction

#: Relative tolerance on the z position of a port's vertices.
PORT_Z_TOL = 1e-9


def azimuthal_factor(m):
    """``2 pi / nu_m``: the angular integral of ``cos^2(m phi)`` (or ``sin^2``)."""
    return 2.0 * np.pi if int(m) == 0 else np.pi


@dataclass(frozen=True)
class PortMode:
    """One pipe mode of order ``m`` on a port of radius *radius* [m]."""
    kind: str            # 'TM' or 'TE'
    m: int
    n: int               # radial index, 1-based
    radius: float
    eps_r: float = 1.0   # permittivity of the medium filling the pipe

    def __post_init__(self):
        if self.kind not in ('TM', 'TE'):
            raise ValueError(f"mode kind must be 'TM' or 'TE', got {self.kind!r}")

    @property
    def zero(self):
        """``j_mn`` (TM) or ``j'_mn`` (TE)."""
        if self.kind == 'TM':
            return float(jn_zeros(self.m, self.n)[-1])
        return float(jnp_zeros(self.m, self.n)[-1])

    @property
    def kc(self):
        """Cutoff wavenumber [1/m]."""
        return self.zero / self.radius

    @property
    def cutoff(self):
        """Cutoff frequency [Hz] in the pipe's medium."""
        return self.kc * c0 / (2 * np.pi * np.sqrt(self.eps_r))

    @property
    def label(self):
        return f"{self.kind}{self.m}{self.n}"

    def _raw_profile(self, r):
        """Un-normalised ``(e_r, e_phi)`` of the module docstring, numpy."""
        r = np.asarray(r, dtype=float)
        k, m = self.kc, self.m
        d = -k * jvp(m, k * r)
        if m == 0:
            s = np.zeros_like(r)
        else:
            with np.errstate(invalid='ignore', divide='ignore'):
                s = np.where(r > 0, m * jv(m, k * r) / np.where(r > 0, r, 1.0),
                             0.5 * k if m == 1 else 0.0)
        return (d, s) if self.kind == 'TM' else (s, d)

    @property
    def norm(self):
        """``N`` with ``e = e_raw / N`` normalised over the disk (see the module
        docstring); closed form, checked against quadrature in the tests."""
        j = self.zero
        if self.kind == 'TM':
            inner = 0.5 * j ** 2 * jv(self.m + 1, j) ** 2
        else:
            inner = 0.5 * (j ** 2 - self.m ** 2) * jv(self.m, j) ** 2
        return float(np.sqrt(azimuthal_factor(self.m) * inner))

    def profile(self, r):
        """Normalised ``(e_r, e_phi)`` at *r* (numpy)."""
        d, s = self._raw_profile(r)
        return d / self.norm, s / self.norm

    def profile_cfs(self):
        """Normalised ``(e_r, e_phi)`` as CoefficientFunctions of ``y``; an
        identically zero component is ``None``."""
        b = self.radius
        e_r = RadialFunction(lambda r: self.profile(r)[0], 0.0, b)
        e_phi = RadialFunction(lambda r: self.profile(r)[1], 0.0, b)
        zero_r = self.kind == 'TE' and self.m == 0
        zero_phi = self.kind == 'TM' and self.m == 0
        return (None if zero_r else e_r.cf()), (None if zero_phi else e_phi.cf())

    def kz(self, omega):
        """Propagation constant ``k_z`` (``Im k_z <= 0``) at real *omega*."""
        k2 = self.eps_r * (np.asarray(omega, dtype=float) / c0) ** 2 - self.kc ** 2
        return np.where(k2 >= 0, np.sqrt(np.abs(k2)) + 0j, -1j * np.sqrt(np.abs(k2)))

    def wave_impedance(self, omega):
        """``Z_TE = w mu0 / k_z`` or ``Z_TM = k_z / (w eps0 eps_r)`` [Ohm]."""
        omega = np.asarray(omega, dtype=float)
        kz = self.kz(omega)
        if self.kind == 'TE':
            return omega * mu0 / kz
        return kz / (omega * eps0 * self.eps_r)

    def fingerprint(self):
        return {'kind': self.kind, 'm': int(self.m), 'n': int(self.n),
                'radius': float(self.radius), 'eps_r': float(self.eps_r)}

    @classmethod
    def from_fingerprint(cls, d):
        return cls(d['kind'], int(d['m']), int(d['n']), float(d['radius']),
                   float(d.get('eps_r', 1.0)))


@dataclass
class Port:
    """A pipe end: its plane ``z``, radius, outward normal ``n_z`` (-1 at the
    upstream end, +1 downstream) and the modes it carries."""
    name: str
    z: float
    radius: float
    n_z: float
    modes: list = field(default_factory=list)

    @property
    def labels(self):
        return [f"{self.name}({mode.label})" for mode in self.modes]

    def to_dict(self):
        return {'name': self.name, 'z': float(self.z), 'radius': float(self.radius),
                'n_z': float(self.n_z), 'modes': [md.fingerprint() for md in self.modes]}

    @classmethod
    def from_dict(cls, d):
        return cls(d['name'], float(d['z']), float(d['radius']), float(d['n_z']),
                   [PortMode.from_fingerprint(md) for md in d['modes']])

    def translated(self, dz):
        return Port(self.name, self.z + dz, self.radius, self.n_z, list(self.modes))


def parse_mode_counts(n_port_modes, m):
    """``{'TM': n_tm, 'TE': n_te}`` from an int (both families) or a dict."""
    if isinstance(n_port_modes, dict):
        counts = {'TM': int(n_port_modes.get('TM', 0)), 'TE': int(n_port_modes.get('TE', 0))}
    else:
        counts = {'TM': int(n_port_modes), 'TE': int(n_port_modes)}
    if counts['TM'] < 0 or counts['TE'] < 0:
        raise ValueError(f"port mode counts must be >= 0, got {n_port_modes!r}")
    if counts['TM'] + counts['TE'] == 0:
        raise ValueError("a port needs at least one mode")
    return counts


def port_modes(radius, m, n_port_modes, eps_r=1.0):
    """The modes a port of *radius* carries for order *m*, sorted by cutoff."""
    counts = parse_mode_counts(n_port_modes, m)
    modes = [PortMode(kind, int(m), n, float(radius), float(eps_r))
             for kind in ('TM', 'TE') for n in range(1, counts[kind] + 1)]
    return sorted(modes, key=lambda md: (md.kc, md.kind))


def _boundary_vertices(mesh, name):
    """Coordinates ``(z, r)`` of the vertices on boundary *name*."""
    pts = set()
    for el in mesh.Elements(BND):
        if el.mat == name:
            for v in el.vertices:
                pts.add(tuple(mesh[v].point))
    return np.array(sorted(pts)) if pts else np.zeros((0, 2))


def detect_ports(mesh, m, n_port_modes, bnd='PMC', eps_r=1.0):
    """The ports of *mesh*: every end of the model labelled *bnd*.

    Raises if a *bnd* boundary is not a whole pipe end (``z = const`` from the axis
    to the pipe wall), which a port has to be.
    """
    pts = _boundary_vertices(mesh, bnd)
    if not len(pts):
        raise RuntimeError(
            f"the mesh has no {bnd!r} boundary, so it has no pipe ends to put ports "
            "on. The frequency-domain solver needs the beam-pipe ends open.")
    coords = np.array([v.point for v in mesh.vertices])
    z_lo, z_hi = float(coords[:, 0].min()), float(coords[:, 0].max())
    tol = PORT_Z_TOL * max(1.0, z_hi - z_lo)
    ports = []
    for z_end, n_z, name in ((z_lo, -1.0, '1'), (z_hi, +1.0, '2')):
        on = np.abs(pts[:, 0] - z_end) <= tol
        if not np.any(on):
            continue
        r = pts[on, 1]
        if r.min() > tol:
            raise RuntimeError(
                f"the {bnd!r} boundary at z = {z_end:.6g} m does not reach the axis "
                f"(r from {r.min():.4g} m): a port must span the whole pipe end.")
        ports.append(Port(name, z_end, float(r.max()), n_z,
                          port_modes(float(r.max()), m, n_port_modes, eps_r)))
    stray = np.ones(len(pts), dtype=bool)
    for p in ports:
        stray &= np.abs(pts[:, 0] - p.z) > tol
    if np.any(stray):
        raise RuntimeError(
            f"the {bnd!r} boundary has vertices away from the two ends (e.g. z = "
            f"{pts[stray][0, 0]:.6g} m): only pipe ends can be ports.")
    if len(ports) == 1:
        ports[0].name = '1'
    return ports


def port_vectors(mesh, fes, ports, m, bnd='PMC'):
    """The port matrix ``B`` (ndof x modes): ``b_j = integral e . N_j dS`` over each
    port disk, i.e. ``(2 pi / nu_m) integral (e_r u_r r + e_phi v) dr``.

    *fes* is the product space ``HCurl x H1`` of the eigensolver (``v = r E_phi``).
    """
    (u, v) = fes.TestFunction()
    a_phi = azimuthal_factor(m)
    cols = []
    for port in ports:
        # Both ends carry the same boundary name; the half-space test picks one.
        mid = port.z - port.n_z * 0.5 * port.radius
        side = IfPos(port.n_z * (x - mid), 1.0, 0.0)
        for mode in port.modes:
            e_r, e_phi = mode.profile_cfs()
            integrand = CoefficientFunction(0.0)
            if e_r is not None:
                # An HCurl function has only its tangential trace on a boundary;
                # on the port plane that is the radial component.
                integrand = integrand + y * u.Trace()[1] * e_r
            if e_phi is not None:
                integrand = integrand + v * e_phi
            lf = LinearForm(fes)
            lf += (a_phi * integrand * side) * ds(definedon=mesh.Boundaries(bnd))
            lf.Assemble()
            cols.append(np.real(np.array(lf.vec.FV().NumPy())).copy())
    return np.column_stack(cols) if cols else np.zeros((fes.ndof, 0))


def port_labels(ports):
    return [lab for p in ports for lab in p.labels]


def all_modes(ports):
    return [md for p in ports for md in p.modes]


def reference_impedances(ports, omega):
    """Wave impedances ``Z_ref`` of every port mode, shape ``(n_freq, n_modes)``."""
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    modes = all_modes(ports)
    if not modes:
        return np.zeros((len(omega), 0), dtype=complex)
    return np.column_stack([md.wave_impedance(omega) for md in modes])


def check_mode_coverage(ports, f_max):
    """Port modes that propagate at *f_max* [Hz] but are not carried, per port:
    ``{port name: [labels]}``. Those modes see a magnetic wall instead of a pipe."""
    missing = {}
    for p in ports:
        if not p.modes:
            continue
        m, eps_r = p.modes[0].m, p.modes[0].eps_r
        for kind in ('TM', 'TE'):
            carried = [md.n for md in p.modes if md.kind == kind]
            first = (max(carried) if carried else 0) + 1
            last = first - 1
            while PortMode(kind, m, last + 1, p.radius, eps_r).cutoff < f_max:
                last += 1
            if last >= first:
                missing.setdefault(p.name, []).append(
                    f"{kind}{m}{first}" + (f"..{kind}{m}{last}" if last > first else ''))
    return missing
