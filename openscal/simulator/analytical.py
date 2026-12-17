"""Analytical solutions used to verify the simulator.

1. Buckley-Leverett (no capillary pressure). Exact solution of
       phi dS/dt + u d f_w(S)/dx = 0
   for a step change in injected composition, built with the convex
   hull construction (the general form of the Welge tangent).

2. Steady-state saturation profile with capillary end effect. At steady
   state the wetting-phase flux is the same everywhere, which turns the
   PDE into a first-order ODE in x that can be integrated back from the
   outlet. This is a completely independent calculation from the
   simulator, so agreement between the two is a real test.
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def fractional_flow(relperm, fluids):
    """f_w(S) = lam_w / (lam_w + lam_n), the no-capillarity water cut."""
    def fw(S):
        lw = relperm.krw(S) / fluids.mu_w
        ln = relperm.krn(S) / fluids.mu_n
        return lw / (lw + ln)
    return fw


def _saturation_for_fw(fw, f_target, s_lo, s_hi):
    """Saturation whose fractional flow equals f_target (fw is monotone)."""
    if f_target <= fw(np.array(s_lo)) + 1e-14:
        return s_lo
    if f_target >= fw(np.array(s_hi)) - 1e-14:
        return s_hi
    return brentq(lambda s: float(fw(np.array(s))) - f_target, s_lo, s_hi, xtol=1e-14)


def _hull(points, lower=True):
    """Monotone-chain convex hull of points sorted by x.

    lower=True  -> lower convex hull (curve bends upward)
    lower=False -> upper concave hull (curve bends downward)
    """
    hull = []
    sign = 1.0 if lower else -1.0
    for p in points:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            cross = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
            if sign * cross <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


@dataclass
class BuckleyLeverett:
    """Exact solution in dimensionless variables.

    x_D = x / L,   t_D = pore volumes injected,   xi = x_D / t_D.
    Each saturation travels at speed d f_w / dS along the hull; a
    straight piece of hull is a shock (a jump in saturation).
    """
    s_left: float       # injected state (upstream)
    s_right: float      # initial state (downstream)
    speeds: np.ndarray  # wave speed of each hull piece, increasing
    s_end: np.ndarray   # saturation just downstream of each piece's speed
    shock_s: float      # saturation directly behind the leading shock
    breakthrough_pv: float

    def saturation(self, xi):
        xi = np.asarray(xi, dtype=float)
        k = np.searchsorted(self.speeds, xi, side="right") - 1
        out = np.where(k < 0, self.s_left, self.s_end[np.clip(k, 0, None)])
        return np.where(xi > self.speeds[-1], self.s_right, out)

    def profile(self, x_d, t_d):
        return self.saturation(np.asarray(x_d) / max(t_d, 1e-300))

    def outlet_saturation(self, t_d):
        t_d = np.asarray(t_d, dtype=float)
        return self.saturation(1.0 / np.maximum(t_d, 1e-300))

    def average_saturation(self, t_d, n=4001):
        x = np.linspace(0, 1, n)
        out = []
        for td in np.atleast_1d(t_d):
            s = self.profile(x, td)
            out.append(np.trapezoid(s, x))
        return np.array(out)


def buckley_leverett(relperm, fluids, s_init, f_inj, n=20001):
    fw = fractional_flow(relperm, fluids)
    lo, hi = relperm.s_min, relperm.s_max
    s_right = float(s_init)
    s_left = _saturation_for_fw(fw, f_inj, lo, hi)
    a, b = min(s_left, s_right), max(s_left, s_right)
    S = np.linspace(a, b, n)
    F = fw(S)
    pts = list(zip(S, F))
    if s_left < s_right:                 # e.g. CO2 drainage: S falls upstream
        hull = _hull(pts, lower=True)
    else:                                # e.g. waterflood: S rises upstream
        hull = _hull(pts, lower=False)[::-1]
    hs = np.array([p[0] for p in hull])
    hf = np.array([p[1] for p in hull])
    speeds = np.diff(hf) / np.diff(hs)
    s_end = hs[1:]
    if np.any(np.diff(speeds) < -1e-9):
        raise RuntimeError("hull speeds not increasing - check fw curve")
    jumps = np.abs(np.diff(hs))
    lead = len(speeds) - 1
    shock_s = hs[lead] if jumps[lead] > 3 * (b - a) / n else s_right
    return BuckleyLeverett(s_left=s_left, s_right=s_right, speeds=speeds,
                           s_end=s_end, shock_s=float(shock_s),
                           breakthrough_pv=float(1.0 / speeds[-1]))


def outlet_saturation_bc(pc_model, relperm):
    """Continuum outlet condition: the saturation where Pc = 0.

    If the curve never reaches zero (e.g. a drainage curve with an
    entry pressure) the outlet sits at the end of the curve where Pc is
    smallest.
    """
    lo, hi = relperm.s_min, relperm.s_max
    s = np.linspace(lo, hi, 4001)
    p = pc_model.pc(s)
    sign_change = np.where(np.diff(np.sign(p)) != 0)[0]
    if len(sign_change):
        i = sign_change[0]
        return brentq(lambda z: float(pc_model.pc(np.array(z))), s[i], s[i + 1], xtol=1e-14)
    return float(s[np.argmin(np.abs(p))])


def steady_state_profile(core, fluids, relperm, pc_model, rate_ccmin, f_w,
                         s_outlet=None, rtol=1e-9):
    """Steady-state saturation profile S(x) with the capillary end effect.

    At steady state u_w = f_w * u at every x, and
        u_w = F_w(S) u + k * Lam(S) * Pc'(S) * dS/dx,  Lam = lam_w lam_n / lam_t
    so
        dx/dS = k Lam(S) Pc'(S) / ((f_w - F_w(S)) u).
    Integrate from the outlet (x = L, S = s_outlet) upstream until x = 0.
    Returns x in cm, S, and the 'true' saturation S_eq far from the
    outlet where F_w(S_eq) = f_w.
    """
    from .. import units
    fw = fractional_flow(relperm, fluids)
    k = core.perm_m2
    u = units.ccmin_to_m3s(rate_ccmin) / core.area_m2
    L = core.length_m
    s_eq = _saturation_for_fw(fw, f_w, relperm.s_min, relperm.s_max)
    if s_outlet is None:
        s_outlet = outlet_saturation_bc(pc_model, relperm)

    def dxds(S, x):
        S = np.array(S)
        lw = relperm.krw(S) / fluids.mu_w
        ln = relperm.krn(S) / fluids.mu_n
        lam = lw * ln / (lw + ln)
        return [k * lam * pc_model.dpc(S) / ((f_w - fw(S)) * u)]

    def hit_inlet(S, x):
        return x[0]
    hit_inlet.terminal = True

    # stop a hair short of s_eq, where the ODE becomes singular (x -> -inf)
    s_stop = s_eq + np.sign(s_outlet - s_eq) * 1e-9
    sol = solve_ivp(dxds, (s_outlet, s_stop), [L], events=hit_inlet,
                    rtol=rtol, atol=1e-14, max_step=abs(s_outlet - s_eq) / 200,
                    dense_output=True)
    S = sol.t
    x = sol.y[0]
    order = np.argsort(x)
    x, S = x[order], S[order]
    if x[0] > 0:   # end effect shorter than the core: flat S_eq upstream
        x = np.concatenate([[0.0], x])
        S = np.concatenate([[s_eq], S])
    return x / units.CM_TO_M, S, s_eq
