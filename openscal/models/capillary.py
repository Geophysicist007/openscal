"""Capillary pressure models.

    Pc(S) = P_nonwetting - P_wetting        (Pa internally)

S is the wetting-phase saturation. Constructor arguments are in kPa
because that is the unit labs report Pc in; pc(S) always returns Pa.

Two of these models are singular (Pc -> +/- infinity) at the
saturation end points. A simulator cannot work with infinite numbers,
so close to the singular end the curve is continued as a straight line
with the slope it has at the switch point ('linear extension'). The
curve stays continuous, monotonic and finite; only the last few
percent of saturation, which a flood never reaches anyway, is altered.
"""

from dataclasses import dataclass
import numpy as np

from ..units import KPA_TO_PA


class CapillaryPressure:
    def pc(self, S):
        raise NotImplementedError

    def dpc(self, S, h=1e-6):
        """dPc/dS by central differences (used only in analysis code)."""
        S = np.asarray(S, dtype=float)
        return (self.pc(S + h) - self.pc(S - h)) / (2.0 * h)


@dataclass(frozen=True)
class ZeroPc(CapillaryPressure):
    """No capillary pressure: gives the Buckley-Leverett limit."""

    def pc(self, S):
        return np.zeros_like(np.asarray(S, dtype=float))


def _power_term(se, coeff, expo, se_min):
    """coeff * se^(-expo) with a linear extension below se_min.

    Returns the value in the same units as coeff.
    """
    se = np.asarray(se, dtype=float)
    se_c = np.maximum(se, se_min)
    val = coeff * se_c ** (-expo)
    slope = -expo * coeff * se_min ** (-expo - 1.0)   # d/dse at se_min
    return np.where(se < se_min, coeff * se_min ** (-expo) + slope * (se - se_min), val)


@dataclass(frozen=True)
class BrooksCoreyPc(CapillaryPressure):
    """Brooks-Corey drainage curve.

        Pc = pe * Se^(-1/lam),   Se = (S - swr) / (1 - swr)

    pe  : entry (threshold) pressure, the Pc at which the non-wetting
          phase first enters the largest pores (Se = 1)
    lam : pore-size distribution index; large lam = uniform pore sizes
          = flat curve.
    Used here for drainage (CO2 or oil displacing brine).
    """
    swr: float
    pe_kpa: float
    lam: float
    se_min: float = 0.02

    def pc(self, S):
        se = (np.asarray(S, dtype=float) - self.swr) / (1.0 - self.swr)
        se = np.minimum(se, 1.0)
        return _power_term(se, self.pe_kpa * KPA_TO_PA, 1.0 / self.lam, self.se_min)


@dataclass(frozen=True)
class SkjaevelandPc(CapillaryPressure):
    """Skjaeveland mixed-wet curve (good for imbibition).

        Pc = cw / Sew^aw + co / Sen^an
        Sew = (S - swr) / (1 - swr)
        Sen = (1 - S - snr) / (1 - snr)

    The first term (cw > 0) is the water-wet branch, pushing Pc up near
    swr. The second term (co < 0) is the oil-wet branch, pulling Pc down
    near 1 - snr. With co < 0 the curve crosses zero: that crossing is
    where spontaneous imbibition stops, and it matters for the outlet
    end effect. co = 0 gives a purely water-wet curve that never
    reaches zero.
    """
    swr: float
    snr: float
    cw_kpa: float
    aw: float
    co_kpa: float
    an: float
    se_min: float = 0.02

    def __post_init__(self):
        if self.cw_kpa < 0 or self.co_kpa > 0:
            raise ValueError("expect cw >= 0 and co <= 0")

    def pc(self, S):
        S = np.asarray(S, dtype=float)
        sew = (S - self.swr) / (1.0 - self.swr)
        sen = (1.0 - S - self.snr) / (1.0 - self.snr)
        tw = _power_term(sew, self.cw_kpa * KPA_TO_PA, self.aw, self.se_min)
        tn = _power_term(sen, self.co_kpa * KPA_TO_PA, self.an, self.se_min)
        return tw + tn


@dataclass(frozen=True)
class TabularPc(CapillaryPressure):
    """Pc from a table (e.g. a measured lab curve), linear interpolation.

    s must be increasing. Outside the table the end values are held.
    """
    s: tuple
    pc_kpa: tuple

    def __post_init__(self):
        if np.any(np.diff(np.asarray(self.s)) <= 0):
            raise ValueError("table saturations must be strictly increasing")

    def pc(self, S):
        return np.interp(np.asarray(S, dtype=float), np.asarray(self.s),
                         np.asarray(self.pc_kpa) * KPA_TO_PA)
