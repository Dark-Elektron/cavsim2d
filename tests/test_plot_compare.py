import os
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cavsim2d.study import Study
from cavsim2d.utils.style import mean_std_text

class DummyCavity:
    """Stands in for a solved cavity: the comparison plots read its
    ``eigenmode_qois``, as they read a real cavity's."""
    def __init__(self, name, plot_label, color, freq, e, b, k_cc, R_Q, G, GR_Q):
        self.name = name
        self.plot_label = plot_label
        self.color = color
        self.eigenmode_qois = {'freq [MHz]': freq, 'Epk/Eacc []': e,
                               'Bpk/Eacc [mT/MV/m]': b, 'kcc [%]': k_cc,
                               'R/Q [Ohm]': R_Q, 'G [Ohm]': G, 'GR/Q [Ohm^2]': GR_Q}

def test_plot_compare_fm_scatter_defaults(tmp_path):
    # Setup mock cavities
    cavs = Study(str(tmp_path), _skip_project_init=True)
    cav1 = DummyCavity('cav1', 'Cavity 1', 'blue', 800.0, 2.0, 4.0, 1.5, 110.0, 270.0, 29700.0)
    cav2 = DummyCavity('cav2', 'Cavity 2', 'red', 810.0, 2.1, 4.2, 1.6, 115.0, 275.0, 31625.0)
    
    cavs.cavities_list = [cav1, cav2]
    
    # Call plot_compare_fm_scatter (without uq)
    axd = cavs.eigenmode.plot_fm_scatter()
    
    # The default now follows the paper's Fig. 5 set (G was previously missing);
    # absent QOIs are filtered out, so we assert the core set is present incl. G.
    core = {'freq [MHz]', 'Epk/Eacc []', 'Bpk/Eacc [mT/MV/m]', 'R/Q [Ohm]', 'G [Ohm]'}
    assert core.issubset(set(axd.keys())), axd.keys()
    plt.close('all')

def test_plot_compare_fm_scatter_custom_qois(tmp_path):
    cavs = Study(str(tmp_path), _skip_project_init=True)
    cav1 = DummyCavity('cav1', 'Cavity 1', 'blue', 800.0, 2.0, 4.0, 1.5, 110.0, 270.0, 29700.0)
    cav2 = DummyCavity('cav2', 'Cavity 2', 'red', 810.0, 2.1, 4.2, 1.6, 115.0, 275.0, 31625.0)
    
    cavs.cavities_list = [cav1, cav2]
    
    # Custom QoIs: frequency, R/Q, and kcc
    axd = cavs.eigenmode.plot_fm_scatter(qois=['frequency', 'r/q', 'kcc'])
    
    expected_keys = ['freq [MHz]', 'R/Q [Ohm]', 'kcc [%]']
    assert set(axd.keys()) == set(expected_keys)
    plt.close('all')

def test_plot_compare_fm_scatter_uq(tmp_path):
    cavs = Study(str(tmp_path), _skip_project_init=True)
    cav1 = DummyCavity('cav1', 'Cavity 1', 'blue', 800.0, 2.0, 4.0, 1.5, 110.0, 270.0, 29700.0)
    cav2 = DummyCavity('cav2', 'Cavity 2', 'red', 810.0, 2.1, 4.2, 1.6, 115.0, 275.0, 31625.0)
    
    cavs.cavities_list = [cav1, cav2]
    
    # Setup mock UQ and nominal results
    cavs.eigenmode_qois = {
        'Cavity 1': {
            'freq [MHz]': 800.0,
            'Epk/Eacc []': 2.0,
            'Bpk/Eacc [mT/MV/m]': 4.0,
            'R/Q [Ohm]': 110.0
        },
        'Cavity 2': {
            'freq [MHz]': 810.0,
            'Epk/Eacc []': 2.1,
            'Bpk/Eacc [mT/MV/m]': 4.2,
            'R/Q [Ohm]': 115.0
        }
    }
    
    cavs.uq_fm_results = {
        'Cavity 1': {
            'freq [MHz]': {'expe': [801.0], 'stdDev': [0.5]},
            'Epk/Eacc []': {'expe': [2.05], 'stdDev': [0.05]},
            'Bpk/Eacc [mT/MV/m]': {'expe': [4.05], 'stdDev': [0.1]},
            'R/Q [Ohm]': {'expe': [110.5], 'stdDev': [2.0]}
        },
        'Cavity 2': {
            'freq [MHz]': {'expe': [809.0], 'stdDev': [0.6]},
            'Epk/Eacc []': {'expe': [2.15], 'stdDev': [0.06]},
            'Bpk/Eacc [mT/MV/m]': {'expe': [4.25], 'stdDev': [0.12]},
            'R/Q [Ohm]': {'expe': [114.5], 'stdDev': [2.5]}
        }
    }
    
    # Custom list of UQ QoIs
    axd = cavs.eigenmode.plot_fm_scatter(uq=True, qois=['Epk', 'bpk'])
    
    expected_keys = ['Epk/Eacc []', 'Bpk/Eacc [mT/MV/m]']
    assert set(axd.keys()) == set(expected_keys)
    plt.close('all')


def _window_study(tmp_path):
    """A study with one cavity's impedance-window UQ statistics, as a wakefield UQ
    run over ZL windows leaves them."""
    cavs = Study(str(tmp_path), _skip_project_init=True)
    cavs.cavities_list = [DummyCavity('W', 'W', 'k', 800.0, 2.0, 4.0, 1.5, 110.0, 270.0, 29700.0)]
    cavs.uq_hom_results = {'W': {'ZL [max(0.2<f<2.0)]': {'expe': [3.0823], 'stdDev': [0.0038]},
                                 'ZL [max(2.0<f<5.0)]': {'expe': [1.7694], 'stdDev': [0.0063]}}}
    return cavs


def test_uq_plots_state_the_mean_and_std_by_default(tmp_path):
    """Each panel of a UQ plot writes the mean and standard deviation in its
    bottom-right corner; show_stats=False leaves them out."""
    cavs = _window_study(tmp_path)
    axd = cavs.wakefield.plot_hom_scatter(uq=True, show=False)
    texts = {k: [t.get_text() for t in ax.texts] for k, ax in axd.items()}
    assert texts == {'ZL [max(0.2<f<2.0)]': [r'$\mu$ = 3.0823, $\sigma$ = 0.0038'],
                     'ZL [max(2.0<f<5.0)]': [r'$\mu$ = 1.7694, $\sigma$ = 0.0063']}
    ax = axd['ZL [max(0.2<f<2.0)]']
    text = ax.texts[0]
    assert text.get_horizontalalignment() == 'right' and text.xy == (1, 0)
    bottom_with_stats = ax.get_ylim()[0]
    plt.close('all')

    axd = cavs.wakefield.plot_hom_scatter(uq=True, show=False, show_stats=False)
    assert not any(ax.texts for ax in axd.values())
    # the axes reach lower with the line, so it sits clear of the error bars
    assert bottom_with_stats < axd['ZL [max(0.2<f<2.0)]'].get_ylim()[0]
    plt.close('all')


def test_uq_scatter_states_every_cavity(tmp_path):
    cavs = Study(str(tmp_path), _skip_project_init=True)
    cavs.cavities_list = [DummyCavity('cav1', 'Cavity 1', 'blue', 800.0, 2.0, 4.0, 1.5, 110.0, 270.0, 29700.0),
                          DummyCavity('cav2', 'Cavity 2', 'red', 810.0, 2.1, 4.2, 1.6, 115.0, 275.0, 31625.0)]
    cavs.uq_fm_results = {
        'Cavity 1': {'monopole:freq [MHz]': {'expe': [801.0], 'stdDev': [0.5]}},
        'Cavity 2': {'monopole:freq [MHz]': {'expe': [809.0], 'stdDev': [0.6]}}}
    axd = cavs.eigenmode.plot_fm_scatter(uq=True, qois=['freq'], show=False)
    lines = [t.get_text() for t in axd['monopole:freq [MHz]'].texts]
    assert lines == [r'$\mu$ = 801.00, $\sigma$ = 0.50', r'$\mu$ = 809.00, $\sigma$ = 0.60']
    plt.close('all')


@pytest.mark.parametrize('mean, std, text', [
    (3.08234, 0.00381, r'$\mu$ = 3.0823, $\sigma$ = 0.0038'),
    (1300.2005, 0.5513, r'$\mu$ = 1300.20, $\sigma$ = 0.55'),
    (1534.0586, 1.4452, r'$\mu$ = 1534.1, $\sigma$ = 1.4'),
    (1300.0, 25.0, r'$\mu$ = 1300, $\sigma$ = 25'),
    (5.0, 0.0, r'$\mu$ = 5, $\sigma$ = 0'),
])
def test_mean_std_text_rounds_to_the_spread(mean, std, text):
    """The standard deviation to two significant figures, the mean to the same place."""
    assert mean_std_text(mean, std) == text
