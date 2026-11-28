"""Figures of merit of the resonances of a frequency-domain model.

The resonances of a full-order, reduced or joined model come with their field as
coefficients normalised to ``x^T M x = 1``, i.e. to the stored energy
``U = x^T M x / 2 = 1/2`` J (``M`` carries ``eps0`` and the azimuthal integral).
Only the voltage on the model's line is needed for R/Q. The conventions are those
of the eigenmode solver, so the two compare directly:

* ``m = 0``: ``R/Q = |V|^2 / (w U)``, the linac definition, ``V`` the on-axis
  voltage at the mode's own frequency;
* ``m >= 1``: ``R/Q_t = m^2 |V(r_t) / N_m(r_t)|^2 / (k^2 w U)``, the transverse
  R/Q normalised to be independent of the radius (``N_m = r^m`` at ``beta = 1``),
  which is the eigenmode solver's ``R/Q_t``.
"""
import numpy as np
import pandas as pd

from cavsim2d.constants import c0
from cavsim2d.solvers.fds.beam import line_weights

#: Stored energy of a mode normalised to x^T M x = 1 [J].
MODE_ENERGY = 0.5


def mode_voltages(freqs, ez_points, z_points, weights, m, beta, r_t, offsets=None):
    """``V / N_m(r_t)`` of every mode: *ez_points* is ``(n_points, n_modes)`` (or a
    list of them per segment, with the segments' z *offsets*)."""
    if offsets is None:
        ez_points, z_points, weights, offsets = [ez_points], [z_points], [weights], [0.0]
    out = np.zeros(len(freqs), dtype=complex)
    for j, f in enumerate(freqs):
        omega = 2 * np.pi * f
        kb = omega / (beta * c0)
        for ez, zp, w, dz in zip(ez_points, z_points, weights, offsets):
            out[j] += np.exp(1j * kb * dz) * (line_weights(zp, w, m, beta, r_t, omega)
                                              @ ez[:, j])
    return out


def mode_table(freqs, ez_points, line, m, beta=1.0, source='', z_points=None,
               weights=None, r_t=None, offsets=None):
    """A DataFrame of the resonances: ``f [MHz]`` and R/Q (see the module
    docstring). *line* (a VoltageLine) or *z_points*/*weights*/*r_t* give the
    quadrature; without either, only the frequencies are listed."""
    freqs = np.asarray(freqs, dtype=float)
    df = pd.DataFrame({'mode': np.arange(1, len(freqs) + 1), 'f [MHz]': freqs * 1e-6})
    if line is not None:
        z_points, weights, r_t = line.z_points, line.weights, line.r_t
    if ez_points is None or z_points is None:
        df['source'] = source
        return df
    V = mode_voltages(freqs, ez_points, z_points, weights, m, beta, r_t, offsets)
    omega = 2 * np.pi * freqs
    if m == 0:
        df['R/Q [Ohm]'] = np.abs(V) ** 2 / (omega * MODE_ENERGY)
    else:
        k = omega / c0
        df[f'R/Q_t [Ohm/m^{2 * (m - 1)}]'] = m ** 2 * np.abs(V) ** 2 / (k ** 2 * omega * MODE_ENERGY)
    df['source'] = source
    return df
