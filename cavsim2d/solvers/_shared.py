"""Helpers the solver namespaces share."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cavsim2d.constants import BOUNDARY_CONDITIONS_DICT
from cavsim2d.analysis.impedance import prefix_factor
from cavsim2d.utils.style import WARM


def _require_vacuum(cavity, analysis):
    """Raise if *cavity* has dielectric regions.

    Only the eigenmode solver models materials. The others would happily mesh the
    cavity and return a perfectly plausible **vacuum** answer for a dielectric-loaded
    structure, so this fails loudly instead.
    """
    diel = list(getattr(cavity, 'dielectrics', ()) or ())
    if diel:
        names = [d['material'] for d in diel]
        raise NotImplementedError(
            f"cavity {cavity.name!r} has dielectric region(s) {names}, which the "
            f"{analysis} solver does not model — it would silently solve the vacuum "
            f"problem and report it as a result. Dielectrics are supported by the "
            f"eigenmode solver only. Use cav.clear_dielectrics() to run {analysis} on "
            "the vacuum geometry.")


def _solved_with_open_boundary(cfg, modes=None):
    """True if an eigenmode run used an OPEN (PML) end, so its Q is a real radiation Q.

    Two sources of evidence, because neither alone is reliable:

    - the saved ``boundary_conditions`` (digit 2 = open/PML, 4 = waveguide port), and
    - ``Q_rad []`` or ``Q_ext []`` in the results, which only an open (PML) or a port
      solve produces.

    The results are checked first and are the stronger evidence: they are what the solver
    actually did, whereas ``config.json`` is written by ``EigenmodeSolver.run`` and not by
    every path that can produce results (``Study.run_eigenmode`` does not write one), so a
    perfectly good open solve can arrive with an empty config.
    """
    for col in ('Q_rad []', 'Q_ext []'):
        if modes is not None and col in getattr(modes, 'columns', ()):
            if modes[col].notna().any():
                return True
    bc = (cfg or {}).get('boundary_conditions')
    if bc is None:
        return False
    if isinstance(bc, str):
        bc = BOUNDARY_CONDITIONS_DICT.get(bc.strip().lower(), 33)
    try:
        digits = f'{int(bc):02d}'
        return '2' in digits or '4' in digits
    except (TypeError, ValueError):
        return False


#: The caveat on every impedance reconstructed from eigenmodes. See
#: EigenmodeSolver._warn_mode_filtering for where the numbers behind it come from.
_MODE_FILTER_CAVEAT = (
    "The filtering is not perfect: genuine cavity modes may have been discarded (a Q "
    "that has not converged with pipe length, or a mode the second solve missed) and "
    "some beam-pipe or PML modes may still be included. Treat |Z| above the beam-pipe "
    "cutoff as indicative and check it against a wakefield solve.")


def _z_axis_label(unit, transverse=False, component='abs'):
    """Mathtext y-label for an impedance axis, e.g. r'$|Z_\\parallel|$ [k$\\Omega$]';
    *component* ``'real'`` or ``'imag'`` labels the real or imaginary part."""
    _, prefix = prefix_factor(unit)
    sym = r'Z_\perp' if transverse else r'Z_\parallel'
    units = rf'{prefix}$\Omega$/m' if transverse else rf'{prefix}$\Omega$'
    part = {'abs': rf'$|{sym}|$', 'real': rf'Re $({sym})$', 'imag': rf'Im $({sym})$'}[component]
    return f'{part} [{units}]'


#: A mode whose R/Q is below this fraction of the largest is not drawn on a log
#: axis: it is a mode the beam does not couple to (a TE mode of the monopole).
R_OVER_Q_FLOOR = 1e-9


def _plot_mode_quantity(ax, f_mhz, values, label, ylabel, color=None, marker='o',
                        **kwargs):
    """One marker per mode, *values* against frequency on a log axis.

    Infinite values (a trapped mode's Q) are drawn as upward triangles at the top
    of the axes; values below :data:`R_OVER_Q_FLOOR` of the largest are left out.
    Each call on the same axes takes the next colour of the house palette, so
    several sources overlaid stay apart. Returns *ax*.
    """
    f_mhz = np.asarray(f_mhz, dtype=float)
    values = np.asarray(values, dtype=float)
    if color is None:
        calls = getattr(ax, '_mode_quantity_calls', 0)
        ax._mode_quantity_calls = calls + 1
        color = WARM[(2 * calls) % len(WARM)]
    infinite = np.isinf(values)
    finite = np.isfinite(values) & (values > 0)
    if finite.any():
        finite &= values >= R_OVER_Q_FLOOR * values[finite].max()
    size = kwargs.pop('s', 46)
    ax.scatter(f_mhz[finite], values[finite], marker=marker, s=size, color=color,
               edgecolor='k', linewidth=0.5, zorder=3, label=label, **kwargs)
    if infinite.any():
        ax.scatter(f_mhz[infinite], np.full(infinite.sum(), 0.97), marker='^', s=size,
                   color=color, edgecolor='k', linewidth=0.5, zorder=3,
                   transform=ax.get_xaxis_transform(), clip_on=False,
                   label=f'{label}: trapped, Q = ∞')
    ax.set_yscale('log')
    ax.set_xlabel('f [MHz]')
    ax.set_ylabel(ylabel)
    return ax


def _maybe_show(show):
    """Display the current figure when *show* is True.

    Every ``plot_*`` method defaults to ``show=True`` so a plot appears without
    a manual ``plt.show()`` (the common interactive case, and notebooks with the
    non-interactive ``inline`` backend only render on show). Pass ``show=False``
    to keep the axes live for overlaying/compositing or to reuse the returned
    ``ax``; the study-level overlays pass it through for exactly that reason."""
    if show:
        plt.show()


def _has_mesh(folder):
    """A saved eigenmode mesh exists in *folder* — the round-tripping ``.vol``
    (current format) or the legacy ``mesh.pkl``."""
    return any((Path(folder) / f).exists() for f in ('mesh.vol', 'mesh.pkl'))


def _has_field(folder):
    """A saved eigenmode field exists in *folder* — the ``field_meta.json`` +
    projected vectors (current format) or the legacy ``gfu_EH.pkl`` pickle."""
    return any((Path(folder) / f).exists() for f in ('field_meta.json', 'gfu_EH.pkl'))


def _reference_series(reference):
    """Normalise a plot ``reference`` into a list of ``(label, mean, std|None)``.

    Accepts a ``pandas.DataFrame`` (each column a mean-only series), or a mapping
    of ``label -> {'mean'/'avg'/'expe': [...], 'std'/'sd'/'stdDev': [...]}`` or
    ``label -> [values]`` (mean only). Used by the reference-overlay plots."""
    if reference is None:
        return []
    if isinstance(reference, pd.DataFrame):
        return [(str(col), reference[col].to_numpy(), None)
                for col in reference.columns]
    if isinstance(reference, dict):
        mean_keys = ('mean', 'avg', 'average', 'expe')
        std_keys = ('std', 'sd', 'stddev', 'stdev')
        out = []
        for label, val in reference.items():
            if isinstance(val, dict):
                lower = {k.lower(): v for k, v in val.items()}
                mean = next((lower[k] for k in mean_keys if k in lower), None)
                std = next((lower[k] for k in std_keys if k in lower), None)
                if mean is None:
                    continue
                std = np.asarray(std, float) if std is not None else None
                out.append((str(label), np.asarray(mean, float), std))
            else:
                out.append((str(label), np.asarray(val, float), None))
        return out
    raise TypeError("reference must be a DataFrame or a mapping of label -> series.")


def _gaussian_sum(means, stds, grid):
    """Sum of area-normalised Gaussians (one per mode) on *grid* — the
    'probability of resonance' density for a spectrum given per-mode mean/std."""
    y = np.zeros_like(grid, dtype=float)
    for mu, sd in zip(np.asarray(means, float), np.asarray(stds, float)):
        sd = max(float(sd), 1e-12)
        y += np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))
    return y


def _accelerating_mode_row(qois_df, ref_freq=None):
    """The accelerating (pi) monopole mode's QoI row, chosen robustly.

    The pi-mode carries the largest on-axis field, so it is the maximum-R/Q
    ``m == 0`` mode -- but a naive ``idxmax`` can be captured by a spurious
    near-zero-frequency eigenmode (the solver occasionally returns one) or, in a
    weakly-coupled multicell whose fundamental passband is tightly packed, by a
    neighbouring band. Restrict to a physical window around ``ref_freq`` (the tune
    target, when known) so neither a ~0 MHz mode nor a higher passband can win,
    then take the max-R/Q mode. Without ``ref_freq``, just drop the sub-1-MHz
    spurious modes before the max-R/Q pick.
    """
    d = qois_df.query('m == 0')
    if ref_freq:
        rf = float(ref_freq)
        band = d[(d['freq [MHz]'] > 0.5 * rf) & (d['freq [MHz]'] < 1.5 * rf)]
        if not band.empty:
            d = band
    phys = d[d['freq [MHz]'] > 1.0]
    if not phys.empty:
        d = phys
    return d.loc[d['R/Q [Ohm]'].idxmax()]
