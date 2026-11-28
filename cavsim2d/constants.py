import os
import numpy as np
from scipy import constants as _codata

SOFTWARE_DIRECTORY = os.path.dirname(os.path.abspath(__file__))  # str(Path().parents[0])
CUSTOM_COLORS = ['#4b8f63', '#fc6d2d', '#6a7bbf', '#e567a7', '#8cd839', '#ff5f00', '#d1a67a', '#a3a3a3']
VAR_TO_INDEX_DICT = {'A': 0, 'B': 1, 'a': 2, 'b': 3, 'Ri': 4, 'L': 5, 'Req': 6, 'l': 7}
TUNE_ACCURACY = 1e-4
DIMENSION = 'm'
DIMENSION_FACTOR = {'mm': 1, 'cm': 1e-1, 'm': 1e-3}
# One digit per beam-pipe end, left then right. e/1 = PEC (electric wall),
# m/3 = PMC (magnetic wall, the closed default), o/2 = open (a PML absorber),
# p/4 = a waveguide port (the pipe's exact modal impedance; both ends only).
BOUNDARY_CONDITIONS_DICT = {
    'ee': 11, 'em': 13, 'me': 31, 'mm': 33,
    'oo': 22, 'oe': 21, 'om': 23, 'eo': 12, 'mo': 32,
    'pp': 44,
    'open': 22,                                    # readable alias for 'oo'
    'port': 44,                                    # readable alias for 'pp'
}
BC_DIGIT = {1: 'pec', 2: 'open', 3: 'pmc', 4: 'port'}
LABELS = {'freq [MHz]': r'$f$ [MHz]', r'R/Q [Ohm]': r"$R/Q ~\mathrm{[\Omega]}$",
          "Epk/Eacc []": r"$E_\mathrm{pk}/E_\mathrm{acc} ~[\cdot]$",
          "Bpk/Eacc [mT/MV/m]": r"$B_\mathrm{pk}/E_\mathrm{acc} ~\mathrm{[mT/MV/m]}$",
          "G [Ohm]": r"$G ~\mathrm{[\Omega]}$", r"Q []": r'$Q$ []',
          'kcc [%]': r'$k_\mathrm{cc}$ [%]', r'GR/Q [Ohm^2]': r'$G \cdot R/Q \mathrm{[\Omega^2]}$',
          'ff [%]': r'$\eta_\mathrm{ff}$ [%]',
          'k_FM [V/pC]': r"$|k_\mathrm{FM}| ~\mathrm{[V/pC]}$",
          '|k_loss| [V/pC]': r"$|k_\parallel| ~\mathrm{[V/pC]}$",
          '|k_kick| [V/pC/m]': r"$|k_\perp| ~\mathrm{[V/pC/m]}$",
          'P_HOM [kW]': r"$P_\mathrm{HOM}/\mathrm{cav} ~\mathrm{[kW]}$",
          'Z_2023': 'Z', 'W_2023': 'W', r'H_2023': 'H', r'ttbar_2023': r'$\mathrm{t \bar t}$',
          'Z_b_2024': r'Z$_\mathrm{b}$', r'W_b_2024': r'W$_\mathrm{b}$',
          'H_b_2024': r'H$_\mathrm{b}$', r'ttbar_b_2024': r'$\mathrm{t \bar t}_\mathrm{b}$',
          'Z_b_2024_FB': r'Z$_\mathrm{b}$[FB]', r'W_b_2024_FB': r'W$_\mathrm{b}$[FB]',
          'H_b_2024_FB': r'H$_\mathrm{b}$[FB]', r'ttbar_b_2024_FB': r'$\mathrm{t \bar t}_\mathrm{b}$[FB]',
          r"Ncav": r"$N_\mathrm{cav}$",
          r"Q0 []": r"$Q_0 ~\mathrm{[]}$",
          r"Pstat/cav [W]": r"$P_\mathrm{stat}$/cav [W]",
          r"Pdyn/cav [W]": r"$P_\mathrm{dyn}$/cav [W]",
          r"Pwp/cav [kW]": r"$P_\mathrm{wp}$/cav [kW]",
          r"Pin/cav [kW]": r"$P_\mathrm{in}$/cav [kW]",
          r"PHOM/cav [kW]": r"$P_\mathrm{HOM}$/cav [kW]"
          }


MROT_DICT = {0: 'longitudinal',
             1: 'transversal'}


# Physical constants, SI, from scipy's CODATA table. The single source for the
# package: every module imports these rather than keeping its own copy (there used
# to be three different vintages of q0 and m0 in circulation).
m0 = _codata.m_e            # electron mass [kg]
q0 = _codata.e              # elementary charge [C]
c0 = _codata.c              # speed of light [m/s]
mu0 = _codata.mu_0          # vacuum permeability [H/m]
eps0 = _codata.epsilon_0    # vacuum permittivity [F/m]
