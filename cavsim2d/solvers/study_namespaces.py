"""The study-level namespaces, ``study.eigenmode`` and ``study.wakefield``."""
from __future__ import annotations
import warnings
from cavsim2d.utils.printing import CavsimWarning, error, info
import pandas as pd
import matplotlib.pyplot as plt

from cavsim2d.analysis.impedance import impedance_unit
from cavsim2d.utils.style import house_style
from cavsim2d.solvers._shared import _maybe_show, _MODE_FILTER_CAVEAT, _z_axis_label
from cavsim2d.solvers.configs import _ConfigSampleMixin


# ---------------------------------------------------------------------------
# Study-level solver namespaces
# ---------------------------------------------------------------------------
# A cavity exposes cav.eigenmode / cav.wakefield; a Study exposes the same two
# names, so a plot is reached the same way whether you have one cavity or many:
#
#     cav.eigenmode.plot_impedance()        study.eigenmode.plot_impedance()
#     cav.wakefield.plot_impedance()        study.wakefield.plot_impedance()
#
# The study-level versions overlay every cavity, one warm colour each. They read
# tuned-first: a cavity's current tuned version stands in for it when it has the
# results, labelled '<name> (tuned)', and tuned=False compares every cavity as it
# is (see Study._comparison_view).

def _uq_table(view, analysis):
    """Every cavity's ``uq_df`` of *analysis* in *view*, indexed by
    ``(cavity, objective)``; cavities without UQ results are left out."""
    frames, names = [], []
    for cav in view.cavities_list:
        df = getattr(cav, analysis).uq_df
        if not df.empty:
            frames.append(df)
            names.append(cav.name)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, keys=names, names=['cavity', 'objective'])


class _StudyNamespace:
    """Shared plumbing for the study-level solver namespaces."""

    def __init__(self, study):
        self.study = study

    @property
    def cavities(self):
        return self.study.cavities_list

    def _colors(self):
        return self.study._compare_colors()

    def _view(self, analysis, tuned='auto', uq=False):
        """The study a comparison reads: each cavity, or its tuned version."""
        return self.study._comparison_view(analysis, tuned, uq=uq)

    def _overlay_curves(self, method, ax, empty_msg, show=True, tuned='auto', **kwargs):
        """Overlay one per-cavity curve method (e.g. 'plot_k_loss') on one axis,
        one warm colour each."""
        view = self._view('wakefield', tuned)
        drew = False
        with house_style():
            if ax is None:
                _, ax = plt.subplots(figsize=(9, 4.5))
            for cav, color in zip(view.cavities_list, view._compare_colors()):
                before = len(ax.lines)
                # show=False: draw onto the shared overlay axis, show once below
                getattr(cav.wakefield, method)(ax=ax, color=color,
                                               label=cav.name, show=False, **kwargs)
                drew = drew or len(ax.lines) > before
            if not drew:
                info(empty_msg)
                return ax
            ax.legend()
        _maybe_show(show)
        return ax


class StudyEigenmode(_ConfigSampleMixin, _StudyNamespace):
    """``study.eigenmode`` — eigenmode results across every cavity in the study."""

    _config_kind = 'eigenmode'

    def run(self, eigenmode_config: dict | None = None, **kwargs) -> StudyEigenmode:
        """Run the eigenmode solve for every cavity (same as ``study.run_eigenmode``);
        returns this namespace, so ``study.eigenmode.run(cfg).qois_df`` works."""
        return self.study.run_eigenmode(eigenmode_config, **kwargs)

    @property
    def qois_df(self):
        """Every mode of every polarisation of every cavity, as one DataFrame.

        The single-cavity frame (:attr:`EigenmodeSolver.qois_df`) plus a
        ``cavity`` column, so a study filters exactly like one cavity does. A
        cavity's current tuned version is listed in its place, as
        ``'<name> (tuned)'``, when it has eigenmode results; the untuned frames are
        each cavity's own ``cav.eigenmode.qois_df``."""
        frames = []
        for cav in self._view('eigenmode').cavities_list:
            df = cav.eigenmode.qois_df
            if df.empty:
                continue
            df = df.copy()
            df.insert(0, 'cavity', cav.name)
            frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    @property
    def uq_df(self):
        """The statistics of every cavity's eigenmode UQ run, as one table.

        Each cavity's :attr:`EigenmodeSolver.uq_df` (``nominal``, ``mean``,
        ``std``, ``skew``, ``kurtosis``, ...), indexed by ``(cavity, objective)``,
        so ``study.eigenmode.uq_df.loc['tesla']`` is one cavity's. A cavity's
        current tuned version is listed in its place, as ``'<name> (tuned)'``,
        when it has UQ results. Cavities without UQ results are left out."""
        return _uq_table(self._view('eigenmode', uq=True), 'eigenmode')

    def plot_impedance(self, kind='longitudinal', ax=None, span=None,
                       n_points=8001, Q=None, unit='k', show=True, tuned='auto',
                       **kwargs):
        """Overlay each cavity's impedance, reconstructed from its eigenmodes.

        See :meth:`EigenmodeSolver.impedance`. The span defaults to
        ``(0, highest mode across ALL cavities)`` so the curves share one axis
        and are genuinely comparable. A cavity's current tuned version is drawn in
        its place when it has eigenmode results; ``tuned=False`` draws every
        cavity untuned.

        >>> ax = study.eigenmode.plot_impedance(show=False)
        >>> study.wakefield.plot_impedance(ax=ax)      # compare with the wake solve
        """
        transverse = str(kind).lower().startswith('trans')
        m = 1 if transverse else 0
        view = self._view('eigenmode', tuned)

        if span is None:
            highest = [df[df['m'] == m]['freq [MHz]'].max()
                       for df in (c.eigenmode.qois_df for c in view.cavities_list)
                       if not df.empty and (df['m'] == m).any()]
            if not highest:
                error(f"No {'dipole' if transverse else 'monopole'} eigenmode results "
                      f"in this study — run study.eigenmode.run(...) first.")
                return ax
            span = (0.0, float(max(highest)))

        u = impedance_unit(unit, transverse)
        with house_style():
            if ax is None:
                _, ax = plt.subplots(figsize=(9, 4.5))
            drawn = 0
            for cav, color in zip(view.cavities_list, view._compare_colors()):
                df = cav.eigenmode._impedance_frame(kind=kind, span=span,
                                                    n_points=n_points, Q=Q, unit=unit)
                if df.empty:
                    continue
                drawn += 1
                ax.plot(df['f [MHz]'], df[f'|Z| [{u}]'], color=color,
                        label=cav.name, **kwargs)
            if drawn:
                # Once for the study, not once per cavity.
                warnings.warn(
                    "Each curve sums every computed mode of its cavity, with no "
                    "beam-pipe/PML mode filter, so above the beam-pipe cutoff it "
                    "includes modes of the pipe and the absorbing layer. Filter a "
                    "cavity with cav.eigenmode.stable_modes() and plot it with "
                    "cav.eigenmode.plot_impedance(modes=...). " + _MODE_FILTER_CAVEAT,
                    CavsimWarning, stacklevel=2)
            ax.set_xlabel('f [MHz]')
            ax.set_ylabel(_z_axis_label(unit, transverse))
            ax.set_yscale('log')
            ax.legend()
        _maybe_show(show)
        return ax

    # -- Fundamental-mode comparison plots (were Study.plot_compare_fm_*) -----
    def plot_fm_scatter(self, ncols=3, uq=False, qois=None, show=True, tuned='auto',
                        show_stats=True):
        """Scatter each cavity's fundamental-mode QOIs (optionally UQ mean±std).

        With ``uq=True`` each QOI is a mean with a ±1σ error bar and the nominal
        design point overlaid — the built-in UQ figure-of-merit comparison — and
        each panel states every cavity's mean and standard deviation in its
        bottom-right corner (``show_stats=False`` leaves them out). A cavity's
        current tuned version stands in for it when it has the results;
        ``tuned=False`` compares every cavity untuned.
        """
        axd = self._view('eigenmode', tuned, uq=uq)._fm_scatter_impl(
            ncols=ncols, uq=uq, qois=qois, show_stats=show_stats)
        _maybe_show(show)
        return axd

    def plot_fm_bar(self, ncols=3, uq=False, qois=None, show=True, tuned='auto',
                    show_stats=True):
        """Bar chart of each cavity's fundamental-mode QOIs (optionally UQ, with
        each mean and standard deviation written in the panel's bottom-right
        corner unless ``show_stats=False``); a cavity's current tuned version
        stands in for it when it has the results."""
        axd = self._view('eigenmode', tuned, uq=uq)._fm_bar_impl(
            ncols=ncols, uq=uq, qois=qois, show_stats=show_stats)
        _maybe_show(show)
        return axd

    def plot_compare(self, kind='scatter', uq=False, ncols=3, qois=None, show=True,
                     tuned='auto', show_stats=True):
        """Dispatch to :meth:`plot_fm_scatter` (``kind='scatter'``) or
        :meth:`plot_fm_bar` (``kind='bar'``)."""
        r = self._view('eigenmode', tuned, uq=uq)._eigenmode_compare_impl(
            kind=kind, uq=uq, ncols=ncols, qois=qois, show_stats=show_stats)
        _maybe_show(show)
        return r


class StudyWakefield(_ConfigSampleMixin, _StudyNamespace):
    """``study.wakefield`` — wakefield results across every cavity in the study."""

    _config_kind = 'wakefield'

    def run(self, wakefield_config: dict | None = None, **kwargs) -> StudyWakefield:
        """Run the wakefield solve for every cavity (same as ``study.run_wakefield``);
        returns this namespace."""
        return self.study.run_wakefield(wakefield_config, **kwargs)

    @property
    def uq_df(self):
        """The statistics of every cavity's wakefield UQ run, as one table: each
        cavity's :attr:`WakefieldSolver.uq_df`, indexed by ``(cavity, objective)``.
        A cavity's current tuned version is listed in its place when it has
        wakefield UQ results; cavities without them are left out."""
        return _uq_table(self._view('wakefield', uq=True), 'wakefield')

    def plot_impedance(self, kind='longitudinal', ax=None, unit='k', show=True,
                       tuned='auto', **kwargs):
        """Overlay each cavity's wakefield impedance (|Z| vs f); a cavity's
        current tuned version is drawn in its place when it has wakefield results."""
        view = self._view('wakefield', tuned)
        drew = False
        with house_style():
            if ax is None:
                _, ax = plt.subplots(figsize=(9, 4.5))
            for cav, color in zip(view.cavities_list, view._compare_colors()):
                if cav.wakefield.impedance(kind, unit=unit).empty:
                    continue
                # show=False: overlay onto the shared axis, show once below
                cav.wakefield.plot_impedance(kind, ax=ax, unit=unit, color=color,
                                             label=cav.name, show=False, **kwargs)
                drew = True
            if not drew:
                info("No wakefield results in this study — run study.wakefield.run(...).")
                return ax
            ax.set_yscale('log')
            ax.legend()
        _maybe_show(show)
        return ax

    def plot_wake(self, kind='longitudinal', ax=None, show=True, tuned='auto', **kwargs):
        """Overlay each cavity's wake potential (W vs s)."""
        return self._overlay(kind, 'wake', ax, show=show, tuned=tuned, **kwargs)

    def plot_k_loss(self, ax=None, show=True, tuned='auto', **kwargs):
        """Overlay each cavity's cumulative loss-factor spectrum k_loss(F) vs f.

        (The single cumulative number per cavity is what the study comparison
        bars, e.g. ``study.wakefield.plot_hom_bar``, show instead.)"""
        return self._overlay_curves(
            'plot_k_loss', ax,
            "No loss-factor spectra in this study — run study.wakefield.run(...).",
            show=show, tuned=tuned, **kwargs)

    def plot_k_kick(self, ax=None, show=True, tuned='auto', **kwargs):
        """Overlay each cavity's cumulative kick-factor spectrum k_kick(F) vs f."""
        return self._overlay_curves(
            'plot_k_kick', ax,
            "No kick-factor spectra in this study — run study.wakefield.run(...).",
            show=show, tuned=tuned, **kwargs)

    def _overlay(self, kind, quantity, ax, show=True, tuned='auto', **kwargs):
        transverse = str(kind).lower().startswith('trans')
        view = self._view('wakefield', tuned)
        drew = False
        with house_style():
            if ax is None:
                _, ax = plt.subplots(figsize=(9, 4.5))
            for cav, color in zip(view.cavities_list, view._compare_colors()):
                wf = cav.wakefield
                df = wf.wake_t if transverse else wf.wake_z
                if df is None or df.empty:
                    continue
                # show=False: overlay onto the shared axis, show once below
                wf._plot(df, ax, quantity, **wf._labels(kind),
                         color=color, label=cav.name, show=False, **kwargs)
                drew = True
            if not drew:
                info("No wakefield results in this study — run study.wakefield.run(...).")
                return ax
            ax.legend()
        _maybe_show(show)
        return ax

    # -- HOM / power comparison plots (were Study.plot_compare_{hom,power}_*) --
    def plot_hom_scatter(self, op_points_list=None, ncols=3, uq=False, figsize=(12, 3),
                         qois=None, show=True, tuned='auto', show_stats=True):
        """Scatter each cavity's higher-order-mode QOIs (optionally UQ mean±std).

        ``op_points_list`` names the operating points for the per-operating-point
        QOIs (``k_loss``, ``k_kick``, ``p_hom``). Omit it with ``uq=True`` to plot
        a wakefield UQ run whose objectives are impedance windows instead
        (``ZL``/``ZT`` peaks): one panel per window, each cavity's mean with its
        ±1σ error bar. With ``uq=True`` each panel also states every mean and
        standard deviation in its bottom-right corner (``show_stats=False``
        leaves them out). A cavity's current tuned version stands in for it when
        it has the results; ``tuned=False`` compares every cavity untuned."""
        axd = self._view('wakefield', tuned, uq=uq)._hom_scatter_impl(
            op_points_list, ncols=ncols, uq=uq, figsize=figsize, qois=qois,
            show_stats=show_stats)
        _maybe_show(show)
        return axd

    def plot_hom_bar(self, op_points_list=None, ncols=3, uq=False, figsize=(12, 3),
                     qois=None, show=True, tuned='auto', show_stats=True):
        """Bar chart of each cavity's higher-order-mode QOIs (optionally UQ, with
        each mean and standard deviation in the panel's bottom-right corner unless
        ``show_stats=False``).

        ``op_points_list`` may be omitted with ``uq=True`` for impedance-window
        objectives — see :meth:`plot_hom_scatter`."""
        axd = self._view('wakefield', tuned, uq=uq)._hom_bar_impl(
            op_points_list, ncols=ncols, uq=uq, figsize=figsize, qois=qois,
            show_stats=show_stats)
        _maybe_show(show)
        return axd

    def plot_power_scatter(self, rf_config, op_points_list, ncols=3, uq=False,
                           figsize=(12, 3), qois=None, show=True, tuned='auto',
                           show_stats=True):
        """Scatter each cavity's RF-power QOIs across operating points (with
        ``uq=True``, each mean and standard deviation in the panel's bottom-right
        corner unless ``show_stats=False``)."""
        axd = self._view('all', tuned, uq=uq)._power_scatter_impl(
            rf_config, op_points_list, ncols=ncols, uq=uq, figsize=figsize, qois=qois,
            show_stats=show_stats)
        _maybe_show(show)
        return axd

    def plot_compare(self, opt, kind='scatter', uq=False, ncols=3, figsize=(12, 3),
                     qois=None, show=True, tuned='auto', show_stats=True):
        """Dispatch to :meth:`plot_hom_scatter` (``kind='scatter'``) or
        :meth:`plot_hom_bar` (``kind='bar'``)."""
        r = self._view('wakefield', tuned, uq=uq)._wakefield_compare_impl(
            opt, kind=kind, uq=uq, ncols=ncols, figsize=figsize, qois=qois,
            show_stats=show_stats)
        _maybe_show(show)
        return r
