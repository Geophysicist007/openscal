"""Unit conversions.

Everything inside OpenSCAL is computed in SI (m, s, Pa, m^2, Pa.s).
Inputs and outputs use the units a core lab actually writes down
(cm, mD, cP, cm^3/min, kPa). These helpers are the only place where
the two worlds meet, so a units bug can only live in one file.
"""

MD_TO_M2 = 9.869233e-16      # 1 millidarcy in m^2
CP_TO_PAS = 1.0e-3           # 1 centipoise in Pa.s
CM_TO_M = 1.0e-2
CC_TO_M3 = 1.0e-6            # 1 cm^3 in m^3
MIN_TO_S = 60.0
KPA_TO_PA = 1.0e3
PSI_TO_PA = 6894.757
BAR_TO_PA = 1.0e5


def md_to_m2(k_md):
    return k_md * MD_TO_M2


def cp_to_pas(mu_cp):
    return mu_cp * CP_TO_PAS


def ccmin_to_m3s(q_ccmin):
    return q_ccmin * CC_TO_M3 / MIN_TO_S


def m3s_to_ccmin(q_m3s):
    return q_m3s * MIN_TO_S / CC_TO_M3


def pa_to_kpa(p_pa):
    return p_pa / KPA_TO_PA


def kpa_to_pa(p_kpa):
    return p_kpa * KPA_TO_PA
