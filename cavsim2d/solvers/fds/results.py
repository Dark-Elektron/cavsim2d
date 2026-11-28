"""Results of a frequency-domain sweep: network matrices and the beam impedance.

A :class:`SweepResult` stores what the solve produces, the impedance matrix ``Z``
and, with a beam, the blocks of ``Z~``; everything else (``S``, ``Y``, ``S~_CSC``,
``S~``, ``Y~``, the beam impedance with matched ports) is derived from them when
asked for, never stored.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cavsim2d.constants import c0
from cavsim2d.solvers.fds import network
from cavsim2d.solvers.fds.ports import Port, port_labels, reference_impedances
from cavsim2d.utils.printing import warning


class SweepResult:
    """Network matrices of one model (one azimuthal order) over a frequency grid.

    ``frequencies`` [Hz]; ``Z`` ``(n_freq, n_modes, n_modes)`` [Ohm]; with a beam,
    ``k_Z``, ``h_Z`` ``(n_freq, n_modes)``, ``z_oc`` ``(n_freq,)`` and ``tau``
    ``(n_freq, n_modes)`` (the beam voltage beyond the ports per outgoing modal
    voltage, theory eq. 8.5).
    """

    def __init__(self, frequencies, Z, ports, m, k_Z=None, h_Z=None, z_oc=None,
                 tau=None, beam=None, source='fom'):
        self.frequencies = np.asarray(frequencies, dtype=float)
        self.Z = np.asarray(Z, dtype=complex)
        self.ports = list(ports)
        self.m = int(m)
        self.k_Z = None if k_Z is None else np.asarray(k_Z, dtype=complex)
        self.h_Z = None if h_Z is None else np.asarray(h_Z, dtype=complex)
        self.z_oc = None if z_oc is None else np.asarray(z_oc, dtype=complex)
        self.tau = None if tau is None else np.asarray(tau, dtype=complex)
        self.beam = beam                 # dict: setup, reference, test radius, ...
        self.source = source

    # -- basics -------------------------------------------------------------
    @property
    def omega(self):
        return 2 * np.pi * self.frequencies

    @property
    def labels(self):
        """Port-mode labels, ``'1(TM01)'``: port, then mode."""
        return port_labels(self.ports)

    @property
    def has_beam(self):
        return self.z_oc is not None

    @property
    def Zref(self):
        """Wave impedances of the port modes ``(n_freq, n_modes)``."""
        return reference_impedances(self.ports, self.omega)

    # -- port matrices --------------------------------------------------------
    @property
    def S(self):
        return network.z_to_s(self.Z, self.Zref)

    @property
    def Y(self):
        return network.z_to_y(self.Z)

    # -- generalised matrices -------------------------------------------------
    def _need_beam(self):
        if not self.has_beam:
            raise ValueError("this sweep has no beam; solve with beam=... for the "
                             "generalised matrices")

    @property
    def Z_tilde(self):
        """``[[Z, k_Z], [h_Z, z_oc]]``, ports open."""
        self._need_beam()
        return network.assemble_tilde(self.Z, self.k_Z, self.h_Z, self.z_oc)

    @property
    def S_csc(self):
        """``(S, k, h, z_b)``: matched ports, rigid beam."""
        self._need_beam()
        return network.tilde_to_csc(self.Z_tilde, self.Zref)

    def S_tilde(self, R_b=network.R_BEAM):
        self._need_beam()
        return network.tilde_to_s_tilde(self.Z_tilde, self.Zref, R_b)

    @property
    def Y_tilde(self):
        self._need_beam()
        return network.tilde_to_y_tilde(self.Z_tilde)

    def matched_beam_voltage(self, tails=True):
        """Beam voltage per unit source with every port mode matched, including the
        closed-form pipe tails beyond the ports when *tails* (theory eq. 8.5)."""
        self._need_beam()
        beam = self.beam or {}
        if (beam.get('reference') == 'free'
                and (beam.get('setup') or {}).get('beta', 1.0) < 1):
            warning("beta < 1 with pipes of different radii: the image fields of the "
                    "two pipes carry a longitudinal field, so no impedance independent "
                    "of the model's length exists. The result refers to the two port "
                    "planes (theory section 8.5).")
        _S, k, _h, zb = self.S_csc
        if not tails:
            return zb
        V_out = np.sqrt(self.Zref) * k            # outgoing modal voltages, a = 0
        return zb + np.einsum('fi,fi->f', self.tau, V_out)

    # -- beam impedance -----------------------------------------------------
    def beam_impedance(self, tails=True, unit=''):
        """The beam coupling impedance with matched ports, as a DataFrame.

        ``m = 0``: the longitudinal impedance ``Z_par = -v/i`` [Ohm].
        ``m >= 1``: the normalised multipole impedance ``Zhat_m`` [Ohm/m^2m] and,
        for ``m = 1``, the transverse (dipolar) impedance
        ``Z_perp = (v_b / w) Zhat_1`` [Ohm/m] (theory eqs. 8.4, 8.13).
        *unit* is an SI prefix for the impedance (``''``, ``'k'``, ``'M'``).
        """
        scale = {'': 1.0, 'k': 1e-3, 'M': 1e-6, 'G': 1e-9}[unit]
        z = -self.matched_beam_voltage(tails=tails)
        f_mhz = self.frequencies * 1e-6
        if self.m == 0:
            cols = {'f [MHz]': f_mhz,
                    f'|Z| [{unit}Ohm]': np.abs(z) * scale,
                    f'Re(Z) [{unit}Ohm]': z.real * scale,
                    f'Im(Z) [{unit}Ohm]': z.imag * scale}
            return pd.DataFrame(cols)
        u = f'{unit}Ohm/m^{2 * self.m}'
        cols = {'f [MHz]': f_mhz, f'|Zhat| [{u}]': np.abs(z) * scale,
                f'Re(Zhat) [{u}]': z.real * scale, f'Im(Zhat) [{u}]': z.imag * scale}
        if self.m == 1:
            beta = (self.beam or {}).get('setup', {}).get('beta', 1.0)
            zt = (beta * c0 / self.omega) * z
            cols.update({f'|Z_perp| [{unit}Ohm/m]': np.abs(zt) * scale,
                         f'Re(Z_perp) [{unit}Ohm/m]': zt.real * scale,
                         f'Im(Z_perp) [{unit}Ohm/m]': zt.imag * scale})
        return pd.DataFrame(cols)

    # -- frames -------------------------------------------------------------
    def frame(self, which='S', db=False):
        """A port matrix as a long table: one row per frequency, a column per entry
        (``'S[2(TM01),1(TM01)]'``). ``db=True`` gives ``20 log10 |S|``."""
        mat = {'S': self.S, 'Z': self.Z, 'Y': self.Y}[which]
        labels = self.labels
        out = {'f [MHz]': self.frequencies * 1e-6}
        for i, li in enumerate(labels):
            for j, lj in enumerate(labels):
                key = f'{which}[{li},{lj}]'
                out[key] = 20 * np.log10(np.abs(mat[:, i, j]) + 1e-300) if db else mat[:, i, j]
        return pd.DataFrame(out)

    def entry(self, which, out_label, in_label):
        """One entry over frequency, by port-mode labels."""
        mat = {'S': self.S, 'Z': self.Z, 'Y': self.Y}[which]
        labels = self.labels
        return mat[:, labels.index(out_label), labels.index(in_label)]

    # -- persistence ----------------------------------------------------------
    def save(self, path):
        """Write ``<path>.npz`` (arrays) and ``<path>.json`` (ports, beam)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {'frequencies': self.frequencies, 'Z': self.Z}
        for name in ('k_Z', 'h_Z', 'z_oc', 'tau'):
            val = getattr(self, name)
            if val is not None:
                arrays[name] = val
        np.savez_compressed(path.with_suffix('.npz'), **arrays)
        meta = {'m': self.m, 'ports': [p.to_dict() for p in self.ports],
                'beam': self.beam, 'source': self.source}
        with open(path.with_suffix('.json'), 'w') as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path.with_suffix('.json')) as f:
            meta = json.load(f)
        data = np.load(path.with_suffix('.npz'))
        get = (lambda k: data[k] if k in data.files else None)
        return cls(data['frequencies'], data['Z'], [Port.from_dict(p) for p in meta['ports']],
                   meta['m'], k_Z=get('k_Z'), h_Z=get('h_Z'), z_oc=get('z_oc'),
                   tau=get('tau'), beam=meta.get('beam'), source=meta.get('source', 'fom'))

    def __repr__(self):
        f = self.frequencies
        beam = ', beam' if self.has_beam else ''
        return (f"SweepResult({self.source}, m={self.m}, {len(f)} frequencies "
                f"{f.min() * 1e-6:.1f}-{f.max() * 1e-6:.1f} MHz, "
                f"{len(self.labels)} port modes{beam})")
