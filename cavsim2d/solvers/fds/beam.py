"""The beam in the frequency-domain solver: azimuthal order m, any velocity.

The formulation is the singular-field split of the axisymmetric theory
(frequency-domain beam coupling impedance of axisymmetric structures, sections
5-8). The field of a charge moving at ``v = beta c`` is written

    E = E_ref + E_s

with ``E_ref`` known in closed form and never put on the mesh. The finite elements
carry the remainder ``E_s``, which has no source inside the vacuum cylinder around
the beam and is regular on the axis, so the on-axis monopole, whose own field has
infinite energy, needs no special mesh. The remainder is driven by

* the wall lift: ``n x E_s = -n x E_ref`` on the PEC walls, i.e. the tangential
  trace ``u_s . tau = -E_ref,tau`` and ``v_s = -r E_ref,phi``;
* the contrast load ``w^2 (eps - eps0) E_ref`` in dielectric regions;
* on a port the beam crosses, the flux of the image field ``E_inc - E_ref``, when
  the reference is not the field of the beam in that port's pipe.

The source is the normalised multipole of order m, ``psi_m / N_m(r_0)`` (theory
eq. 5.11), so no source radius is chosen, and the beam voltage is read on a line
``r = r_t`` and divided by ``N_m(r_t)``. The impedance this gives is the normalised
multipole impedance ``Zhat_m`` of theory eq. 8.4: the longitudinal impedance in Ohm
for ``m = 0``, ``Zhat_1`` in Ohm/m^2 for the dipole, whose transverse impedance is
``Z_perp = (v / w) Zhat_1``.

Choice of the reference field (theory table 1): the field of the beam in a pipe of
the port radius when both ports have that radius ("pipe"), so that the remainder at
the ports is purely outgoing; the free-space field otherwise ("free"), with the
image field of each pipe as port data. At ``beta = 1`` the free-space monopole is a
pipe field for every radius, so the free reference carries no port data then.

As a port of the generalised matrices (cavsim3d's theory section 10), the beam is
one more excitation with current ``i`` (here the normalised multipole moment) and
voltage ``v``. Port voltages describe the field beyond the beam's own pipe field,
``V = B^T e_s - r i`` with ``r`` the image field's modal content.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.special import factorial, ive, jv, kve

from ngsolve import BND, VOL, CoefficientFunction, GridFunction, IfPos, LinearForm  # type: ignore
from ngsolve import ds, dx, exp, x, y  # type: ignore

from cavsim2d.constants import c0, eps0, mu0
from cavsim2d.solvers.fds.ports import azimuthal_factor
from cavsim2d.solvers.fds.radial import RadialFunction

Z0 = mu0 * c0

#: Boundary names of the walls, the axis and the ports in a cavsim2d mesh.
WALL, AXIS, PORT_BND = 'PEC', 'AXI', 'PMC'

#: Margin on the radial interval of the reference field's Chebyshev fit: curved
#: walls bulge past the vertex radii between vertices.
RADIAL_MARGIN = 0.05

#: Gauss-Legendre points of the image field's modal content on a port.
PORT_QUADRATURE = 160


def nu(m):
    return 1 if int(m) == 0 else 2


def kinematics(omega, beta):
    """``(k_b, kappa, gamma)``: ``k_b = w / v``, ``kappa = k_b / gamma``."""
    gamma = 1.0 / np.sqrt(1.0 - beta ** 2) if beta < 1 else np.inf
    kb = omega / (beta * c0)
    kappa = 0.0 if beta >= 1 else kb / gamma
    return kb, kappa, gamma


def multipole_norm(m, kappa, r):
    """``N_m(r) = m! (2/kappa)^m I_m(kappa r)``, which is ``r^m`` at ``beta = 1``
    (theory eq. 5.8)."""
    r = np.asarray(r, dtype=float)
    if kappa == 0.0:
        return r ** m
    xr = kappa * r
    return factorial(m) * (2.0 / kappa) ** m * ive(m, xr) * np.exp(xr)


@dataclass(frozen=True)
class BeamSetup:
    """What the beam is: its velocity, the reference field and the test radius.

    ``reference``: ``'auto'`` (theory table 1), ``'pipe'`` or ``'free'``.
    ``test_radius`` [m]: the line the voltage is read on; ``None`` puts it on the
    axis for ``m = 0`` and at half the aperture otherwise.
    """
    beta: float = 1.0
    reference: str = 'auto'
    test_radius: float | None = None

    def __post_init__(self):
        if not 0.0 < self.beta <= 1.0:
            raise ValueError(f"beta must be in (0, 1], got {self.beta}")
        if self.reference not in ('auto', 'pipe', 'free'):
            raise ValueError(f"reference must be 'auto', 'pipe' or 'free', got {self.reference!r}")

    def to_dict(self):
        return {'beta': float(self.beta), 'reference': self.reference,
                'test_radius': None if self.test_radius is None else float(self.test_radius)}

    @classmethod
    def from_config(cls, cfg):
        """From ``True`` or a dict (``test_radius`` in mm, as every cavsim2d length)."""
        if cfg is True or cfg is None:
            return cls()
        if isinstance(cfg, BeamSetup):
            return cfg
        tr = cfg.get('test_radius')
        return cls(beta=float(cfg.get('beta', 1.0) or 1.0),
                   reference=str(cfg.get('reference', 'auto')),
                   test_radius=None if tr is None else float(tr) * 1e-3)


class Potential:
    """The scalar potential ``psi_hat_m(r)`` of the normalised multipole source at
    one frequency (theory eqs. 5.4-5.11), and its derivative.

    *kind* is ``'free'`` (free space), ``'pipe'`` (a PEC pipe of radius *b*) or
    ``'image'`` (their difference, regular on the axis). Per unit source.
    """

    def __init__(self, m, beta, omega, kind, b=None):
        self.m, self.beta, self.omega, self.kind, self.b = int(m), float(beta), float(omega), kind, b
        self.kb, self.kappa, self.gamma = kinematics(self.omega, self.beta)
        self.Cq = nu(m) / (2 * np.pi * eps0 * self.beta * c0)
        if kind in ('pipe', 'image') and b is None:
            raise ValueError("a pipe or image potential needs the pipe radius b")

    # -- free space ---------------------------------------------------------
    def _free(self, r):
        m, k, C = self.m, self.kappa, self.Cq
        if k == 0.0:
            if m == 0:
                return -C * np.log(r), -C / r
            return C * r ** (-m) / (2 * m), -0.5 * C * r ** (-m - 1)
        P = C * (k / 2) ** m / factorial(m)
        xr = k * r
        e = np.exp(-xr)
        return P * e * kve(m, xr), -P * k * e * 0.5 * (kve(m - 1, xr) + kve(m + 1, xr))

    # -- the image of a pipe -----------------------------------------------
    def _image(self, r):
        m, k, C, b = self.m, self.kappa, self.Cq, self.b
        if k == 0.0:
            if m == 0:
                return C * np.log(b) * np.ones_like(r), np.zeros_like(r)
            return -C * r ** m * b ** (-2 * m) / (2 * m), -0.5 * C * r ** (m - 1) * b ** (-2 * m)
        P = C * (k / 2) ** m / factorial(m)
        xr, xb = k * r, k * b
        f = P * kve(m, xb) / ive(m, xb) * np.exp(xr - 2 * xb)
        return -f * ive(m, xr), -f * k * 0.5 * (ive(m - 1, xr) + ive(m + 1, xr))

    def __call__(self, r):
        """``(psi, dpsi/dr)`` at *r* (numpy)."""
        r = np.asarray(r, dtype=float)
        if self.kind == 'free':
            return self._free(r)
        if self.kind == 'image':
            return self._image(r)
        p0, d0 = self._free(r)
        p1, d1 = self._image(r)
        return p0 + p1, d0 + d1

    def fields(self, r):
        """Meridian amplitudes ``E_r, E_phi, E_z, H_r, H_phi`` at *r* (theory eq. 5.6),
        without the phase ``exp(-j k_b z)``."""
        psi, dpsi = self(r)
        r = np.asarray(r, dtype=float)
        e_r = -dpsi
        with np.errstate(divide='ignore', invalid='ignore'):
            e_phi = np.where(r > 0, self.m * psi / np.where(r > 0, r, 1.0), 0.0) \
                if self.m else np.zeros_like(r)
        e_z = 1j * self.kb / self.gamma ** 2 * psi if self.beta < 1 else np.zeros_like(r) + 0j
        h_r = -(self.beta / Z0) * e_phi
        h_phi = (self.beta / Z0) * e_r
        return e_r, e_phi, e_z, h_r, h_phi


def _field_cfs(pot, lo, hi, variable):
    """CoefficientFunctions of the meridian amplitudes of *pot* (no phase).

    ``E_phi = m psi / r`` is fitted as a function of its own, so that the regular
    image field is evaluated without a division by ``r`` at the axis.
    """
    psi = RadialFunction(lambda r: pot(r)[0], lo, hi, variable).cf()
    dpsi = RadialFunction(lambda r: pot(r)[1], lo, hi, variable).cf()
    m = pot.m
    e_r = -dpsi
    if m:
        e_phi = RadialFunction(lambda r: pot.fields(r)[1], lo, hi, variable).cf()
        v_phi = m * psi                  # r E_phi, the H1 unknown's value
    else:
        e_phi = v_phi = CoefficientFunction(0.0)
    e_z = (1j * pot.kb / pot.gamma ** 2) * psi if pot.beta < 1 else CoefficientFunction(0.0)
    h_r = -(pot.beta / Z0) * e_phi
    h_phi = (pot.beta / Z0) * e_r
    return {'E_r': e_r, 'E_phi': e_phi, 'rE_phi': v_phi, 'E_z': e_z,
            'H_r': h_r, 'H_phi': h_phi}


def vacuum_radius(mesh, ports, material_regions=()):
    """``(a_min, r_max)``: the radius of the beam's vacuum cylinder (no wall and no
    material inside it, from port to port) and the largest wall or material radius."""
    r_wall = [mesh[v].point[1] for el in mesh.Elements(BND) if el.mat == WALL
              for v in el.vertices]
    r_mat = [mesh[v].point[1] for el in mesh.Elements(VOL) if el.mat in material_regions
             for v in el.vertices]
    if not r_wall:
        raise RuntimeError("the mesh has no PEC wall")
    radii = np.array(r_wall + r_mat)
    a_min = float(min([radii.min()] + [p.radius for p in ports]))
    return a_min, float(radii.max())


class VoltageLine:
    """The line ``r = r_t`` the beam voltage is read on, from end to end of the
    model, with Gauss points on the pieces between element edges.

    ``P`` (ndof x points) evaluates ``E_z`` there: ``E_z(z_k) = (P^T e)_k``.
    """

    def __init__(self, mesh, fes, r_t, mesh_p):
        self.r_t = float(r_t)
        coords = np.array([v.point for v in mesh.vertices])
        self.z_lo, self.z_hi = float(coords[:, 0].min()), float(coords[:, 0].max())
        self.n_gauss = int(mesh_p) + 3
        self.z_points, self.weights = self._quadrature(mesh)
        self.P = self._evaluation_matrix(fes)

    def _crossings(self, mesh):
        r_t, z_lo, z_hi = self.r_t, self.z_lo, self.z_hi
        zs = {z_lo, z_hi}
        tol = 1e-12 * max(1.0, z_hi - z_lo)
        for el in mesh.Elements(VOL):
            pts = [mesh[v].point for v in el.vertices]
            for i in range(len(pts)):
                (za, ra), (zb, rb) = pts[i], pts[(i + 1) % len(pts)]
                da, db = ra - r_t, rb - r_t
                if abs(da) <= tol:
                    zs.add(za)
                if da * db < 0:
                    zs.add(za + (zb - za) * da / (da - db))
        z = np.array(sorted(zs))
        z = z[(z >= z_lo - tol) & (z <= z_hi + tol)]
        return z[np.concatenate([[True], np.diff(z) > tol])]

    def _quadrature(self, mesh):
        z = self._crossings(mesh)
        xi, wi = np.polynomial.legendre.leggauss(self.n_gauss)
        a, b = z[:-1, None], z[1:, None]
        return (0.5 * (b - a) * xi + 0.5 * (b + a)).ravel(), (0.5 * (b - a) * wi).ravel()

    def _evaluation_matrix(self, fes):
        u, _v = fes.TestFunction()
        rows, cols, vals = [], [], []
        for k, zk in enumerate(self.z_points):
            lf = LinearForm(fes)
            lf += u[0](float(zk), self.r_t)
            lf.Assemble()
            col = np.array(lf.vec.FV().NumPy())
            nz = np.flatnonzero(col)
            rows.append(nz)
            cols.append(np.full(len(nz), k))
            vals.append(np.real(col[nz]))
        return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(fes.ndof, len(self.z_points)))


def default_test_radius(m, a_min):
    """On the axis for the monopole, at half the aperture otherwise."""
    return 0.0 if int(m) == 0 else 0.5 * a_min


class BeamData:
    """The beam's data on one model: everything the solve and the outputs need,
    frequency by frequency, built from the mesh once.

    *fes* is the model's product space, *ports* its :class:`~ports.Port` list,
    *eps_cf* the complex relative permittivity (None for vacuum),
    *material_regions* the names of the regions that are not vacuum and *line*
    the model's :class:`VoltageLine` (used when it sits at the test radius).
    """

    def __init__(self, setup, mesh, fes, m, ports, mesh_p, eps_cf=None,
                 material_regions=(), line=None):
        self.setup = setup
        self.mesh, self.fes, self.m = mesh, fes, int(m)
        self.ports = list(ports)
        self.a_phi = azimuthal_factor(m)
        self.eps_cf = eps_cf
        self.material_regions = list(material_regions)
        if len(self.ports) != 2:
            raise ValueError(
                f"a beam needs a port at each end of the model (pipes open at both "
                f"ends); this model has {len(self.ports)}.")
        self.a_min, r_max = vacuum_radius(mesh, self.ports, self.material_regions)
        if self.a_min <= 1e-9:
            raise ValueError(
                "a wall or a material reaches the axis, so the beam would run into "
                "it. The beam needs a vacuum cylinder r < a_min from port to port.")
        self.r_lo = (1.0 - RADIAL_MARGIN) * self.a_min
        self.r_hi = (1.0 + RADIAL_MARGIN) * r_max
        self.reference, self.ref_radius = self._choose_reference()
        r_t = setup.test_radius
        if r_t is None:
            r_t = default_test_radius(self.m, self.a_min)
        if not 0.0 <= r_t < self.a_min:
            raise ValueError(
                f"the test radius {r_t * 1e3:.3g} mm must lie inside the beam's vacuum "
                f"cylinder, r < {self.a_min * 1e3:.4g} mm.")
        if self.m >= 1 and r_t == 0.0:
            raise ValueError("for m >= 1 the voltage vanishes on the axis; give a "
                             "test radius r_t > 0.")
        if line is None or abs(line.r_t - r_t) > 1e-15:
            line = VoltageLine(mesh, fes, r_t, mesh_p)
        self.line = line
        self.r_t = float(r_t)
        self.z_points, self.weights, self.P = line.z_points, line.weights, line.P
        self._mode_port = [p for p in self.ports for _ in p.modes]
        self._mode_list = [md for p in self.ports for md in p.modes]

    def _choose_reference(self):
        b1, b2 = (p.radius for p in self.ports)
        equal = abs(b1 - b2) <= 1e-9 * max(b1, b2)
        ref = self.setup.reference
        if ref == 'auto':
            ref = 'pipe' if equal else 'free'
        if ref == 'pipe' and not equal:
            raise ValueError(
                f"the pipe reference needs equal pipes, but the ports have radii "
                f"{b1 * 1e3:.4g} and {b2 * 1e3:.4g} mm; use reference='free'.")
        return ref, (b1 if ref == 'pipe' else None)

    @property
    def tails_valid(self):
        """The closed-form tails need ``E_inc`` without a longitudinal field
        (theory section 8.2): ``beta = 1``, or the pipe reference."""
        return self.setup.beta >= 1 or self.reference == 'pipe'

    # -- per frequency ----------------------------------------------------------
    def potential(self, omega, kind=None, b=None):
        kind = kind or self.reference
        return Potential(self.m, self.setup.beta, omega, kind,
                         b if b is not None else self.ref_radius)

    def phase(self, omega):
        kb, _, _ = kinematics(omega, self.setup.beta)
        return exp(-1j * kb * x)

    def lift(self, omega):
        """Coefficients of the wall data: ``-E_ref`` tangentially on the PEC walls,
        zero elsewhere."""
        f = _field_cfs(self.potential(omega), self.r_lo, self.r_hi, 'log')
        ph = self.phase(omega)
        gf = GridFunction(self.fes)
        walls = self.mesh.Boundaries(WALL)
        e_mer = CoefficientFunction((f['E_z'], f['E_r']))     # (x, y) = (z, r)
        gf.components[0].Set(-e_mer * ph, BND, definedon=walls)
        if self.m:
            gf.components[1].Set(-f['rE_phi'] * ph, BND, definedon=walls)
        return np.array(gf.vec.FV().NumPy(), dtype=complex).copy()

    def load(self, omega):
        """The beam's load vector (contrast in materials, image-field flux on the
        ports) before the lift's share; ``None`` when it vanishes."""
        lf = LinearForm(self.fes)
        empty = True
        (u, v) = self.fes.TestFunction()
        kb, _, _ = kinematics(omega, self.setup.beta)
        if self.material_regions and self.eps_cf is not None:
            f = _field_cfs(self.potential(omega), self.r_lo, self.r_hi, 'log')
            # w^2 (eps - eps0) E_ref . W: the mass form's r u u_W + v v_W / r, with
            # v = r E_phi, i.e. E_phi v_W
            mer = (f['E_z'] * u[0] + f['E_r'] * u[1]) * y + f['E_phi'] * v
            coef = omega ** 2 * self.a_phi * eps0 * (self.eps_cf - 1.0)
            lf += (coef * mer * self.phase(omega)) * dx(
                definedon=self.mesh.Materials('|'.join(self.material_regions)))
            empty = False
        if self.reference == 'free' and not (self.m == 0 and self.setup.beta >= 1):
            # At beta = 1 the free monopole is a pipe field, so it has no image.
            for p in self.ports:
                f = _field_cfs(self.potential(omega, 'image', p.radius), 0.0, p.radius,
                               'linear')
                side = IfPos(p.n_z * (x - (p.z - p.n_z * 0.5 * p.radius)), 1.0, 0.0)
                # +j w (2 pi / nu) n_z int (H_r v - H_phi u_r r) dr on the port plane
                flux = f['H_r'] * v - f['H_phi'] * u.Trace()[1] * y
                coef = 1j * omega * self.a_phi * p.n_z * np.exp(-1j * kb * p.z)
                lf += (coef * flux * side) * ds(definedon=self.mesh.Boundaries(PORT_BND))
                empty = False
        if empty:
            return None
        lf.Assemble()
        return np.array(lf.vec.FV().NumPy(), dtype=complex).copy()

    def port_offsets(self, omega):
        """``r``: the modal voltages of ``E_inc - E_ref`` at each port mode."""
        out = np.zeros(len(self._mode_list), dtype=complex)
        if self.reference == 'pipe':
            return out
        kb, _, _ = kinematics(omega, self.setup.beta)
        # Both factors are smooth (Bessel functions regular on [0, b]): Gauss-Legendre
        # with PORT_QUADRATURE points integrates them to round-off.
        xi, wi = np.polynomial.legendre.leggauss(PORT_QUADRATURE)
        for i, (md, p) in enumerate(zip(self._mode_list, self._mode_port)):
            r = 0.5 * p.radius * (xi + 1.0)
            e_r, e_phi, *_ = self.potential(omega, 'image', p.radius).fields(r)
            pr, pphi = md.profile(r)
            val = 0.5 * p.radius * np.sum(wi * (e_r * pr + e_phi * pphi) * r)
            out[i] = self.a_phi * val * np.exp(-1j * kb * p.z)
        return out

    def functional(self, omega):
        """``c(w)``: ``v = c^T e`` is the beam voltage ``int E_z exp(j k_b z) dz`` at
        ``r_t`` over the model, divided by ``N_m(r_t)``."""
        return self.P @ self.line_weights(omega)

    def tail_coefficients(self, omega):
        """See :func:`tail_coefficients`."""
        return tail_coefficients(self.ports, self.m, self.setup.beta, self.r_t, omega)

    def line_weights(self, omega):
        """See :func:`line_weights`."""
        return line_weights(self.z_points, self.weights, self.m, self.setup.beta,
                            self.r_t, omega)

    def summary(self):
        return {'m': self.m, 'setup': self.setup.to_dict(), 'reference': self.reference,
                'reference_radius': self.ref_radius, 'a_min': self.a_min,
                'test_radius': self.r_t, 'n_points': int(len(self.z_points))}


def line_weights(z_points, weights, m, beta, r_t, omega):
    """Weights ``w_k exp(j k_b z_k) / N_m(r_t)`` of the beam voltage at the Gauss
    points ``z_k`` of the line ``r = r_t``: ``v = sum_k w_k E_z(z_k)``."""
    kb, kappa, _ = kinematics(omega, beta)
    return weights * np.exp(1j * kb * z_points) / float(multipole_norm(m, kappa, r_t))


def tail_coefficients(ports, m, beta, r_t, omega):
    """``tau``: the beam voltage beyond the ports per unit outgoing modal voltage of
    each port mode, divided by ``N_m(r_t)`` (theory eqs. 7.4, 8.5).

    A TM mode leaving port ``p`` (outward normal ``n_z``) with the modal voltage
    ``V`` has ``E_z = a J_m(k_c r) exp(-j k_z |z - z_p|)`` with
    ``a = -j n_z k_c^2 V / (k_z N)``, ``N`` the profile norm; integrated against
    ``exp(j k_b z)`` from the port plane to infinity it gives
    ``exp(j k_b z_p) a J_m(k_c r_t) / (j (k_z - n_z k_b))``. TE modes carry no
    ``E_z`` and have no tail. No pole: ``Re k_z < k <= k_b``.
    """
    kb, kappa, _ = kinematics(omega, beta)
    modes = [(md, p) for p in ports for md in p.modes]
    out = np.zeros(len(modes), dtype=complex)
    for i, (md, p) in enumerate(modes):
        if md.kind != 'TM':
            continue
        kz = complex(md.kz(omega))
        jm = jv(md.m, md.kc * r_t)
        out[i] = (-p.n_z * md.kc ** 2 * jm * np.exp(1j * kb * p.z)
                  / (kz * md.norm * (kz - p.n_z * kb)))
    return out / float(multipole_norm(m, kappa, r_t))
