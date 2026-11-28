"""Reading figures of merit: short names, the study tables, UQ statistics, mode keys.

The name resolver and the UQ readers are tested on their own. One quick study of two
2-cell pillboxes, solved once for the module, then checks that every place a user
reads a figure of merit agrees: ``cav.eigenmode.qois``, ``cav.eigenmode.qoi()``,
``study.summary()``/``results()``, the comparison plots, the mode keys and a
reloaded study.
"""
import json
import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import pytest

pytest.importorskip("ngsolve")
pytest.importorskip("gmsh")

from cavsim2d import CavsimWarning, Pillbox, Study
from cavsim2d.solvers.objectives import select_objectives
from cavsim2d.solvers.tune_solver import _stage_view
from cavsim2d.solvers.uq_results import (LEGACY_UQ_MODES_FILE, UQ_MODES_FILE,
                                         read_uq_modes, uq_frame)
from cavsim2d.utils.integrity import stamp_matches
from cavsim2d.utils.qoi_names import (FIGURES_OF_MERIT, QOIDict, QOIKeyError, find,
                                      resolve, resolve_many)

EIGEN_KEYS = ['m', 'polarisation', 'N Cells', 'freq [MHz]', 'Q []', 'Epk [MV/m]',
              'Bpk [mT]', 'kcc [%]', 'ff [%]', 'Rsh [MOhm]', 'R/Q [Ohm]', 'Epk/Eacc []',
              'Bpk/Eacc [mT/MV/m]', 'G [Ohm]', 'GR/Q [Ohm^2]', 'Q_eig []',
              'Re(R/Q) [Ohm]', 'R/Q_t [Ohm/m^(2(m-1))]']
WAKE_KEYS = ['|k_loss| [V/pC]', 'k_FM [V/pC]', 'k_loss_HOM [V/pC]', '|k_kick| [V/pC/m]']


# --- the name resolver ----------------------------------------------------------

@pytest.mark.parametrize('name, key', [
    ('R/Q [Ohm]', 'R/Q [Ohm]'),            # the full name
    ('R/Q', 'R/Q [Ohm]'),                  # without its unit
    ('r/q', 'R/Q [Ohm]'),                  # in any case
    ('freq', 'freq [MHz]'), ('f', 'freq [MHz]'), ('frequency', 'freq [MHz]'),
    ('ff', 'ff [%]'), ('field flatness', 'ff [%]'), ('Q', 'Q []'), ('G', 'G [Ohm]'),
    ('Epk', 'Epk [MV/m]'),                 # the peak field itself ...
    ('epk', 'Epk/Eacc []'),                # ... and e_pk, the normalised one
    ('Bpk', 'Bpk [mT]'), ('bpk', 'Bpk/Eacc [mT/MV/m]'), ('Epk/Eacc', 'Epk/Eacc []'),
    ('R_Q', 'R/Q [Ohm]'), ('k_cc', 'kcc [%]'), ('Epk_Eacc', 'Epk/Eacc []'),
    ('R/Q_t', 'R/Q_t [Ohm/m^(2(m-1))]'), ('Q_eig', 'Q_eig []'),
    ('Bpk/Eacc [mT / MV / m]', 'Bpk/Eacc [mT/MV/m]'),
])
def test_a_short_name_reads_the_full_key(name, key):
    assert resolve(name, EIGEN_KEYS) == key


@pytest.mark.parametrize('name, key', [
    ('k_loss', '|k_loss| [V/pC]'), ('kloss', '|k_loss| [V/pC]'),
    ('k_fm', 'k_FM [V/pC]'), ('k_loss_hom', 'k_loss_HOM [V/pC]'),
    ('k_kick', '|k_kick| [V/pC/m]'),
])
def test_wakefield_names_drop_their_bars(name, key):
    assert resolve(name, WAKE_KEYS) == key


def test_a_unit_must_be_the_stored_one():
    """Asking in another unit is refused, never answered in the stored one."""
    for name in ('freq [GHz]', 'Rsh [mOhm]'):
        with pytest.raises(QOIKeyError, match='does not match the unit'):
            resolve(name, EIGEN_KEYS)
        assert find(name, EIGEN_KEYS) is None


def test_an_unknown_name_names_the_closest():
    with pytest.raises(KeyError, match=r"Closest: 'R/Q \[Ohm\]'"):
        resolve('R/Qq', EIGEN_KEYS)
    with pytest.raises(KeyError, match='which hold'):
        resolve('zzz', EIGEN_KEYS)


def test_an_ambiguous_name_is_refused():
    with pytest.raises(QOIKeyError, match='matches several'):
        resolve('ZL', ['ZL [max(0.2<f<0.5)]', 'ZL [max(0.5<f<1.0)]'])


def test_resolve_many_keeps_order_and_drops_repeats():
    assert resolve_many(['ff', 'freq', 'ff [%]'], EIGEN_KEYS) == ['ff [%]', 'freq [MHz]']
    assert resolve_many('R/Q', EIGEN_KEYS) == ['R/Q [Ohm]']


def test_qoidict_reads_short_names_and_keeps_its_keys():
    q = QOIDict({'freq [MHz]': 1300.0, 'R/Q [Ohm]': 113.5})
    assert q['R/Q'] == q['r/q'] == q.get('R/Q') == 113.5
    assert 'freq' in q and 'ff' not in q
    assert q.get('ff', -1) == -1
    assert list(q) == ['freq [MHz]', 'R/Q [Ohm]']
    assert json.loads(json.dumps(q)) == {'freq [MHz]': 1300.0, 'R/Q [Ohm]': 113.5}
    with pytest.raises(KeyError, match='Closest'):
        q['R/Qq']


def test_select_objectives_picks_by_short_name_and_polarisation():
    available = ['monopole:freq [MHz]', 'monopole:R/Q [Ohm]', 'dipole:freq [MHz]',
                 'dipole:2:R/Q_t [Ohm/m^(2(m-1))]']
    # a bare name picks the quantity in every polarisation
    assert select_objectives('freq', available) == ['monopole:freq [MHz]',
                                                    'dipole:freq [MHz]']
    # a qualified one only its own
    assert select_objectives(['monopole:R/Q', 'dipole:2:R/Q_t'], available) == [
        'monopole:R/Q [Ohm]', 'dipole:2:R/Q_t [Ohm/m^(2(m-1))]']
    # bare legacy keys are the monopole's
    assert select_objectives('monopole:epk', ['Epk/Eacc []']) == ['Epk/Eacc []']
    with pytest.raises(QOIKeyError, match='quadrupole'):
        select_objectives('quadrupole:freq', available)
    with pytest.raises(QOIKeyError, match='Closest'):
        select_objectives('freqq', available)


def test_tune_record_gives_the_frequency_the_eigenmode_name():
    stage = _stage_view({'parameters': {'Req_m': 103.4}, 'FREQ': 1300.0,
                         'QOIS': {'R/Q [Ohm]': 113.5}})
    assert stage['FREQ'] == stage['freq [MHz]'] == stage['freq'] == 1300.0
    assert stage['QOIS']['R/Q'] == 113.5


# --- the UQ readers ---------------------------------------------------------------

def _stats(mean, std, se=None):
    return {'expe': [mean], 'stdDev': [std], 'skew': [0.1], 'kurtosis': [2.9],
            'se_expe': [se], 'se_stdDev': [se]}


def test_uq_frame_tabulates_the_moments():
    raw = {'monopole:freq [MHz]': _stats(1300.0, 0.5),
           'monopole:R/Q [Ohm]': _stats(113.0, 0.06)}
    df = uq_frame(raw, nominal=lambda name: {'monopole:freq [MHz]': 1300.2}.get(name))
    assert list(df.index) == list(raw)
    assert list(df.columns) == ['nominal', 'mean', 'std', 'skew', 'kurtosis']
    assert df.loc['monopole:freq [MHz]', 'std'] == 0.5
    assert pd.isna(df.loc['monopole:R/Q [Ohm]', 'nominal'])
    # a sampling method's standard errors appear when the run has them
    sampled = uq_frame({'monopole:freq [MHz]': _stats(1300.0, 0.5, se=0.01)})
    assert {'se_mean', 'se_std'} <= set(sampled.columns)


def test_read_uq_modes_swaps_the_legacy_order(tmp_path):
    """Files written before the key order changed put the mode first."""
    legacy = {'1-0': {'freq [MHz]': _stats(1310.0, 0.4)},    # monopole mode 1
              '0-1': {'freq [MHz]': _stats(1700.0, 0.7)}}    # dipole mode 0
    (tmp_path / LEGACY_UQ_MODES_FILE).write_text(json.dumps(legacy))
    assert read_uq_modes(tmp_path) == {'0-1': legacy['1-0'], '1-0': legacy['0-1']}
    # a current file is read as it is, and wins
    current = {'0-1': {'freq [MHz]': _stats(1311.0, 0.4)}}
    (tmp_path / UQ_MODES_FILE).write_text(json.dumps(current))
    assert read_uq_modes(tmp_path) == current
    assert read_uq_modes(tmp_path / 'nothing') == {}


# --- a solved study ---------------------------------------------------------------

@pytest.fixture(scope='module')
def solved(tmp_path_factory):
    """Two 2-cell pillboxes, monopole and dipole, solved once for the module."""
    study = Study(str(tmp_path_factory.mktemp('qoi') / 'sim'))
    study.add_cavity([Pillbox(2, [100, 100, 20, 10, 50], beampipe='both'),
                      Pillbox(2, [100, 104, 20, 10, 50], beampipe='both')], ['a', 'b'])
    study.run_eigenmode({'mesh_config': {'h': 14, 'p': 2}, 'polarisation': [0, 1]})
    return study


def test_cavity_qois_read_short_names(solved):
    q = solved['a'].eigenmode.qois
    assert isinstance(q, dict)
    assert q['R/Q'] == q['R/Q [Ohm]'] and q['ff'] == q['ff [%]']
    with pytest.raises(KeyError, match='Closest'):
        q['R/Qq']
    dipole = solved['a'].eigenmode.mpole_qois('dipole')
    assert dipole['0']['R/Q_t'] == dipole['0']['R/Q_t [Ohm/m^(2(m-1))]']


def test_qoi_reads_any_polarisation_and_mode(solved):
    cav = solved['a']
    df = cav.eigenmode.qois_df
    lowest = df[(df['m'] == 0) & (df['mode'] == 0)]['freq [MHz]'].iloc[0]
    assert cav.eigenmode.qoi('monopole:1:freq') == pytest.approx(lowest)  # from 1
    assert cav.eigenmode.qoi('R/Q') == cav.eigenmode.qois['R/Q [Ohm]']
    assert cav.eigenmode.qoi('dipole:freq') == pytest.approx(
        cav.eigenmode.mpole_qois('dipole', all_modes=False)['freq [MHz]'])
    with pytest.raises(KeyError, match='no mode 99'):
        cav.eigenmode.qoi('monopole:99:freq')
    with pytest.raises(KeyError, match='no quadrupole'):
        cav.eigenmode.qoi('quadrupole:freq')


def test_mode_keys_put_the_polarisation_first_everywhere(solved):
    cav = solved['a']
    all_modes = cav.eigenmode_qois_all_modes
    assert set(all_modes) == set(cav.eigenmode.qois_df['mode_index'])
    assert all_modes['1-0']['m'] == 1          # the dipole fundamental
    assert all_modes['0-1']['m'] == 0          # the second monopole mode


def test_summary_shows_every_number_with_the_figures_of_merit_first(solved):
    table = solved.summary()
    columns = list(table.columns)
    lead = [c for c in FIGURES_OF_MERIT if c in columns]
    assert columns[:len(lead)] == lead
    assert {'freq [MHz]', 'R/Q [Ohm]', 'ff [%]', 'Q []'} <= set(columns)
    assert 'm' not in columns and len(columns) > 10
    assert list(table.index) == ['a', 'b']
    assert table.loc['a', 'ff [%]'] == solved['a'].eigenmode.qois['ff [%]']


def test_summary_columns_take_short_names(solved):
    table = solved.summary(['freq', 'R/Q', 'ff'])
    assert list(table.columns) == ['freq [MHz]', 'R/Q [Ohm]', 'ff [%]']
    with pytest.raises(KeyError, match='Closest'):
        solved.summary(['R/Qq'])
    with pytest.raises(TypeError, match='tuned=False'):
        solved.summary(False)


def test_results_and_summary_are_one_table(solved):
    pd.testing.assert_frame_equal(solved.results(), solved.summary())
    # a list first is the columns, as it is for summary()
    pd.testing.assert_frame_equal(solved.results(['freq', 'ff']),
                                  solved.summary(['freq', 'ff']))
    with pytest.raises(ValueError, match="'eigenmode' or 'wakefield'"):
        solved.results('tune')
    with pytest.raises(TypeError, match='twice'):
        solved.results(['freq'], columns=['ff'])


def test_qois_fm_is_deprecated(solved):
    with pytest.warns(DeprecationWarning, match='summary'):
        rows = solved.qois_fm()
    assert rows[0]['ff [%]'] == solved.summary()['ff [%]'].iloc[0]


def test_fm_scatter_draws_field_flatness(solved):
    axd = solved.eigenmode.plot_fm_scatter(show=False)
    assert 'ff [%]' in axd
    assert list(solved.eigenmode.plot_fm_scatter(qois=['ff', 'r/q'], show=False)) == [
        'ff [%]', 'R/Q [Ohm]']
    with pytest.raises(KeyError, match='Closest'):
        solved.eigenmode.plot_fm_scatter(qois=['R/Qq'], show=False)
    plt.close('all')


def test_an_unknown_cavity_name_raises_keyerror(solved):
    with pytest.raises(KeyError, match="no cavity named 'aa'. Did you mean 'a'"):
        solved['aa']
    assert solved[0] is solved['a']


def test_load_refills_the_study_caches_without_false_alarms(solved):
    """A reloaded pillbox holds its dimensions as floats where the solved one held
    ints; that is the same geometry, so the stamps match and nothing warns."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', CavsimWarning)
        reopened = Study.load(solved.projectDir)
    assert not [w for w in caught if 'different geometry' in str(w.message)]
    assert set(reopened.eigenmode_qois) == {'a', 'b'}
    assert reopened.eigenmode_qois['a']['freq [MHz]'] == pytest.approx(
        solved['a'].eigenmode.qois['freq [MHz]'])
    assert stamp_matches(reopened['a'].eigenmode.pol_folder(0), reopened['a'])
    pd.testing.assert_frame_equal(reopened.summary(), solved.summary())


# --- a UQ run ---------------------------------------------------------------------

def test_uq_df_tabulates_a_uq_run_and_survives_a_reload(project_dir):
    study = Study(project_dir)
    cav = Pillbox(1, [100, 100, 20, 0, 50], beampipe='both')
    study.add_cavity([cav], ['PB'])
    study.run_eigenmode({
        'mesh_config': {'h': 14, 'p': 2},
        'uq_config': {'variables': ['Req'], 'delta': [0.05], 'method': ['stroud3'],
                      'objectives': ['monopole:freq [MHz]', 'monopole:R/Q [Ohm]'],
                      'processes': 1}})

    df = cav.eigenmode.uq_df
    assert list(df.index) == ['monopole:freq [MHz]', 'monopole:R/Q [Ohm]']
    assert {'nominal', 'mean', 'std', 'skew', 'kurtosis'} <= set(df.columns)
    assert df.loc['monopole:freq [MHz]', 'nominal'] == pytest.approx(
        cav.eigenmode.qois['freq [MHz]'])
    assert df.loc['monopole:freq [MHz]', 'std'] > 0

    every = study.eigenmode.uq_df
    assert every.index.names == ['cavity', 'objective']
    pd.testing.assert_frame_equal(every.loc['PB'], df)

    # the per-mode statistics are keyed '<m>-<mode>' and read back that way
    assert os.path.isfile(os.path.join(cav.uq_dir, UQ_MODES_FILE))
    modes = read_uq_modes(cav.uq_dir)
    assert modes and all(key.startswith('0-') for key in modes)
    entries = cav.eigenmode._gather_modes('freq', uq=True)
    assert entries and all(m == 0 and std is not None for m, _, _, std in entries)

    # a reopened project has its UQ statistics, in both views
    reopened = Study.load(project_dir)
    assert reopened.uq_fm_results['PB']['monopole:freq [MHz]']['expe'][0] == \
        pytest.approx(df.loc['monopole:freq [MHz]', 'mean'])
    pd.testing.assert_frame_equal(reopened.eigenmode.uq_df, every)
    axd = reopened.eigenmode.plot_fm_scatter(uq=True, qois=['freq'], show=False)
    assert list(axd) == ['monopole:freq [MHz]']
    plt.close('all')
