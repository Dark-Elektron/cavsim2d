"""Conversions between network matrices, vectorised over frequency.

Every array is stacked over frequency first: a matrix is ``(n_freq, n, n)``, a
reference-impedance vector ``(n_freq, n)``. The conventions are cavsim3d's
(theory sections 4, 5, 10, 11):

* ``Z``: modal voltages per modal current, every port mode open when not driven;
* ``S = Zr^-1/2 (Z - Zr)(Z + Zr)^-1 Zr^1/2``: the pseudo-waves of Marks and
  Williams, valid for the reactive ``Zr`` of a mode below cutoff;
* ``Y = Z^-1``.

With the beam, ``Z~ = [[Z, k_Z], [h_Z, z_oc]]`` (port voltages and beam voltage
per port current and beam current, ports open), and

* ``S~_CSC = [[S, k], [h, z_b]]``: matched ports, rigid beam (the CSC-BEAM matrix
  of Flisgen et al., PRAB 23, 034601, 2020); ``z_b`` is the beam voltage per beam
  current with every port mode terminated in its wave impedance;
* ``S~``: the beam as a port with the voltage ``u = -v`` and waves referred to
  ``R_b`` (default the impedance of free space);
* ``Y~``: currents per voltage, with ``u = -v``.
"""
import numpy as np

from cavsim2d.constants import c0, mu0

#: Reference impedance of the beam port in ``S~``: the wave impedance of the
#: beam's own field, ``1 / (v eps0)`` at ``v = c``.
R_BEAM = mu0 * c0


def _diag(v):
    """``(n_freq, n) -> (n_freq, n, n)`` diagonal."""
    n = v.shape[-1]
    out = np.zeros(v.shape + (n,), dtype=complex)
    idx = np.arange(n)
    out[..., idx, idx] = v
    return out


def _right_solve(X, A):
    """``X A^-1`` for stacks of matrices."""
    return np.swapaxes(np.linalg.solve(np.swapaxes(A, -1, -2), np.swapaxes(X, -1, -2)), -1, -2)


def z_to_s(Z, Zref):
    """Scattering matrix from ``Z`` and the per-mode reference impedances."""
    Z = np.asarray(Z, dtype=complex)
    Zr = _diag(np.asarray(Zref, dtype=complex))
    sq = np.sqrt(np.asarray(Zref, dtype=complex))
    left = (1.0 / sq)[..., :, None]
    right = sq[..., None, :]
    return left * _right_solve(Z - Zr, Z + Zr) * right


def s_to_z(S, Zref):
    """Inverse of :func:`z_to_s`: ``Z = Zr^1/2 (1 + S)(1 - S)^-1 Zr^1/2``."""
    S = np.asarray(S, dtype=complex)
    n = S.shape[-1]
    eye = np.broadcast_to(np.eye(n), S.shape)
    sq = np.sqrt(np.asarray(Zref, dtype=complex))
    return sq[..., :, None] * _right_solve(eye + S, eye - S) * sq[..., None, :]


def z_to_y(Z):
    return np.linalg.inv(np.asarray(Z, dtype=complex))


def split_tilde(Zt, n_ports):
    """``(Z, k_Z, h_Z, z_oc)`` from a stacked ``Z~``."""
    Zt = np.asarray(Zt)
    p = n_ports
    return Zt[..., :p, :p], Zt[..., :p, p], Zt[..., p, :p], Zt[..., p, p]


def assemble_tilde(Z, kZ, hZ, zoc):
    """Stacked ``Z~`` from its blocks (one beam)."""
    Z = np.asarray(Z, dtype=complex)
    nf, p, _ = Z.shape
    out = np.zeros((nf, p + 1, p + 1), dtype=complex)
    out[:, :p, :p] = Z
    out[:, :p, p] = kZ
    out[:, p, :p] = hZ
    out[:, p, p] = zoc
    return out


def tilde_to_csc(Zt, Zref):
    """``(S, k, h, z_b)`` of ``S~_CSC`` from ``Z~`` (theory section 11):

    ``k = Zr^1/2 (Z + Zr)^-1 k_Z``, ``h = 2 h_Z (Z + Zr)^-1 Zr^1/2``,
    ``z_b = z_oc - h_Z (Z + Zr)^-1 k_Z``.
    """
    Zref = np.asarray(Zref, dtype=complex)
    p = Zref.shape[-1]
    Z, kZ, hZ, zoc = split_tilde(Zt, p)
    S = z_to_s(Z, Zref)
    sq = np.sqrt(Zref)
    A = Z + _diag(Zref)
    sol_k = np.linalg.solve(A, kZ[..., None])[..., 0]                    # (Z+Zr)^-1 k_Z
    sol_h = np.linalg.solve(np.swapaxes(A, -1, -2), hZ[..., None])[..., 0]  # h_Z (Z+Zr)^-1
    k = sq * sol_k
    h = 2.0 * sol_h * sq
    zb = zoc - np.einsum('fi,fi->f', hZ, sol_k)
    return S, k, h, zb


def csc_to_tilde(S, k, h, zb, Zref):
    """Inverse of :func:`tilde_to_csc`."""
    Zref = np.asarray(Zref, dtype=complex)
    Z = s_to_z(S, Zref)
    A = Z + _diag(Zref)
    sq = np.sqrt(Zref)
    kZ = np.einsum('fij,fj->fi', A, k / sq)
    hZ = np.einsum('fj,fji->fi', h / (2.0 * sq), A)
    zoc = zb + np.einsum('fi,fi->f', hZ, np.linalg.solve(A, kZ[..., None])[..., 0])
    return assemble_tilde(Z, kZ, hZ, zoc)


def _beam_port_form(Zt):
    """``Z~`` with the beam entry written as the beam port voltage ``u = -v``."""
    Zu = np.array(Zt, dtype=complex)
    Zu[..., -1, :] *= -1.0
    return Zu


def tilde_to_y_tilde(Zt):
    """``Y~``: ``[I; i] = Y~ [V; u]``, every entry in siemens."""
    return np.linalg.inv(_beam_port_form(Zt))


def tilde_to_s_tilde(Zt, Zref, R_b=R_BEAM):
    """``S~``: the beam as a port with the voltage ``u = -v`` and the real reference
    impedance *R_b*; dimensionless."""
    Zref = np.asarray(Zref, dtype=complex)
    nf = Zref.shape[0]
    Zr_full = np.concatenate([Zref, np.full((nf, 1), complex(R_b))], axis=1)
    return z_to_s(_beam_port_form(Zt), Zr_full)
