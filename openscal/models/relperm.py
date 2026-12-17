"""Relative permeability models.

Saturation convention used everywhere in OpenSCAL:
    S   = wetting-phase saturation (brine/water), fraction of pore volume
    swc = wetting saturation below which the wetting phase cannot flow
          (connate / irreducible water)
    snr = non-wetting saturation below which the non-wetting phase
          cannot flow (residual oil, trapped or critical gas/CO2)

Both models are written in terms of the normalised (effective) saturation

    Se = (S - swc) / (1 - swc - snr)        0 <= Se <= 1

so that Se = 0 is where the wetting phase stops flowing and Se = 1 is
where the non-wetting phase stops flowing.
"""

from dataclasses import dataclass
import numpy as np


def _normalise(S, swc, snr):
    se = (np.asarray(S, dtype=float) - swc) / (1.0 - swc - snr)
    return np.clip(se, 0.0, 1.0)


class RelPerm:
    """Base class. Subclasses implement krw(S) and krn(S)."""
    swc: float
    snr: float

    def krw(self, S):
        raise NotImplementedError

    def krn(self, S):
        raise NotImplementedError

    @property
    def s_min(self) -> float:
        """Lowest wetting saturation reachable by flow."""
        return self.swc

    @property
    def s_max(self) -> float:
        """Highest wetting saturation reachable by flow."""
        return 1.0 - self.snr

    def se(self, S):
        return _normalise(S, self.swc, self.snr)


@dataclass(frozen=True)
class CoreyRelPerm(RelPerm):
    """Corey (power-law) model.

        krw = krw_max * Se^nw
        krn = krn_max * (1 - Se)^nn

    krw_max is the wetting endpoint (at S = 1 - snr), krn_max is the
    non-wetting endpoint (at S = swc). The exponents control curvature:
    larger exponent = the phase needs more saturation before it moves.
    """
    swc: float
    snr: float
    krw_max: float
    krn_max: float
    nw: float
    nn: float

    def __post_init__(self):
        if self.swc + self.snr >= 1.0:
            raise ValueError("swc + snr must be < 1")

    def krw(self, S):
        return self.krw_max * self.se(S) ** self.nw

    def krn(self, S):
        return self.krn_max * (1.0 - self.se(S)) ** self.nn


@dataclass(frozen=True)
class LETRelPerm(RelPerm):
    """LET model (three shape parameters per phase).

        krw = krw_max * Se^Lw / (Se^Lw + Ew (1-Se)^Tw)
        krn = krn_max * (1-Se)^Ln / ((1-Se)^Ln + En Se^Tn)

    L shapes the low-saturation end of the curve, T the high end and
    E the middle (position of the slope). The extra freedom lets LET
    fit curves a single Corey exponent cannot (e.g. an S-shape), at the
    cost of parameters that can trade off against each other - so a
    good LET fit needs data spread across the whole saturation range.
    """
    swc: float
    snr: float
    krw_max: float
    krn_max: float
    Lw: float
    Ew: float
    Tw: float
    Ln: float
    En: float
    Tn: float

    def __post_init__(self):
        if self.swc + self.snr >= 1.0:
            raise ValueError("swc + snr must be < 1")

    def krw(self, S):
        se = self.se(S)
        num = se ** self.Lw
        den = num + self.Ew * (1.0 - se) ** self.Tw
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        return self.krw_max * out

    def krn(self, S):
        se = self.se(S)
        num = (1.0 - se) ** self.Ln
        den = num + self.En * se ** self.Tn
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        return self.krn_max * out


class TabularRelPerm(RelPerm):
    """Relative permeability from tables (e.g. a lab or benchmark data set),
    linear interpolation, end values held outside the table.

    swc is the highest saturation where krw is still zero; snr follows
    from the lowest saturation where krn has dropped to zero.
    """

    def __init__(self, s_w, krw, s_n, krn):
        self.s_w, self.krw_t = np.asarray(s_w, float), np.asarray(krw, float)
        self.s_n, self.krn_t = np.asarray(s_n, float), np.asarray(krn, float)
        zero_w = self.s_w[self.krw_t <= 0]
        zero_n = self.s_n[self.krn_t <= 0]
        self.swc = float(zero_w.max()) if len(zero_w) else float(self.s_w.min())
        self.snr = float(1.0 - zero_n.min()) if len(zero_n) else float(1.0 - self.s_n.max())

    def krw(self, S):
        return np.interp(np.asarray(S, float), self.s_w, self.krw_t)

    def krn(self, S):
        return np.interp(np.asarray(S, float), self.s_n, self.krn_t)

    def __repr__(self):
        return f"TabularRelPerm(swc={self.swc:.3f}, snr={self.snr:.3f}, {len(self.s_w)} rows)"
