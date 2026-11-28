"""Reading the statistics of an uncertainty-quantification run.

A UQ run writes, per objective, one-element lists of its moments to ``uq.json``
(``{'monopole:R/Q [Ohm]': {'expe': [m], 'stdDev': [s], ...}}``). These helpers turn
them into tables, and read the per-mode statistics whatever key order they were
written in.
"""
import json
import os

import numpy as np
import pandas as pd

from cavsim2d.solvers.eigenmode_result import mode_key, parse_mode_key

#: Per-mode statistics of an eigenmode UQ run, keyed ``'<m>-<mode>'`` (see
#: :func:`~cavsim2d.solvers.eigenmode_result.mode_key`).
UQ_MODES_FILE = 'uq_modes.json'
#: The same statistics as runs wrote them before the key order changed: keyed
#: ``'<mode>-<m>'``. Read, never written.
LEGACY_UQ_MODES_FILE = 'uq_all_modes.json'

#: Table column -> the moment's name in ``uq.json``. The standard errors exist for
#: a sampling method only (a bootstrap of its solves); a cubature rule leaves them
#: null.
STATISTICS = {'mean': 'expe', 'std': 'stdDev', 'skew': 'skew', 'kurtosis': 'kurtosis',
              'se_mean': 'se_expe', 'se_std': 'se_stdDev'}
_ALWAYS = ('mean', 'std', 'skew', 'kurtosis')


def read_json(path):
    """The dict stored at *path*, or ``{}`` when there is no such file."""
    if not os.path.isfile(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def moment(entry, name):
    """One moment of an objective's entry: the first element of its list, NaN
    when it is absent or null."""
    value = (entry or {}).get(name)
    if isinstance(value, (list, tuple, np.ndarray)):
        value = value[0] if len(value) else None
    return np.nan if value is None else float(value)


def uq_frame(results, nominal=None):
    """The statistics in *results* (a loaded ``uq.json``) as a table.

    One row per objective, indexed by its name. Columns: ``nominal`` when
    *nominal* is given (a function from the objective name to the design's own
    value, NaN where it has none), then ``mean``, ``std``, ``skew``,
    ``kurtosis``, and ``se_mean`` and ``se_std``, the standard errors of the mean
    and of the standard deviation, when the run has them.
    """
    rows = {}
    for name, entry in (results or {}).items():
        if not isinstance(entry, dict):
            continue
        row = {} if nominal is None else {'nominal': nominal(name)}
        row.update({col: moment(entry, key) for col, key in STATISTICS.items()})
        rows[name] = row
    columns = ([] if nominal is None else ['nominal']) + list(STATISTICS)
    df = pd.DataFrame.from_dict(rows, orient='index', columns=columns)
    df = df[[c for c in df.columns
             if c in _ALWAYS or c == 'nominal' or df[c].notna().any()]]
    df.index.name = 'objective'
    return df


def read_uq_modes(uq_dir):
    """The per-mode statistics of the UQ run in *uq_dir*, keyed ``'<m>-<mode>'``.

    Reads :data:`UQ_MODES_FILE`, or else a :data:`LEGACY_UQ_MODES_FILE` written
    before the key order changed, whose ``'<mode>-<m>'`` keys are swapped. ``{}``
    when the run has neither.
    """
    if not uq_dir:
        return {}
    data = read_json(os.path.join(str(uq_dir), UQ_MODES_FILE))
    if data:
        return data
    legacy = read_json(os.path.join(str(uq_dir), LEGACY_UQ_MODES_FILE))
    out = {}
    for key, stats in legacy.items():
        mode, m = parse_mode_key(key)          # the legacy order: mode first
        out[mode_key(m, mode)] = stats
    return out
