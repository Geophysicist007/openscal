"""Face fluxes with phase-potential upwinding.

This is the heart of the simulator, so it is kept small and separate.

Set-up at one face between a left cell L and a right cell R
------------------------------------------------------------
Darcy's law for each phase, with g = dPw/dx (wetting pressure gradient)
and c = dPc/dx (capillary pressure gradient), so dPn/dx = g + c:

    u_w = -k * lam_w * g
    u_n = -k * lam_n * (g + c)

lam = kr / mu is the phase mobility. The rule of 'single-point upstream'
weighting is: a phase carries the mobility of the cell it is flowing OUT
of. Water flows to the right when g < 0, so lam_w = lam_w[L] if g < 0,
else lam_w[R]. Same for the non-wetting phase with (g + c).

We know the total Darcy velocity u = u_w + u_n (the pump sets it), so
g must satisfy

    h(g) := lam_w(g) * g + lam_n(g) * (g + c) = -u / k        (*)

h(g) is continuous, piecewise linear and never decreasing, with kinks
only at g = 0 and g = -c. So (*) has one solution, found by checking
which of the three linear pieces the target value falls on. No
iteration is needed, and the result is exact.
"""

import numpy as np


def _safe_div(num, den):
    out = np.zeros_like(num)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def solve_face_gradient(lw_L, ln_L, lw_R, ln_R, c, T):
    """Solve (*) for the wetting-phase pressure gradient g at each face.

    All arguments are arrays of the same length (one entry per face),
    except T = -u/k which may be a scalar.
    Returns g and the wetting-phase Darcy velocity divided by k
    (multiply by k to get u_w).
    """
    T = np.broadcast_to(np.asarray(T, dtype=float), c.shape)
    pos = c > 0
    neg = c < 0

    # Values of h at the two kinks a = min(0,-c), b = max(0,-c).
    # At a kink one of the two terms is exactly zero, so these are simple.
    h_a = np.where(pos, -c * lw_L, np.where(neg, c * ln_L, 0.0))
    h_b = np.where(pos, c * ln_R, np.where(neg, -c * lw_R, 0.0))

    # Piece 1: g <= a. Both phases flow left-to-right: both upwind from L.
    g1 = _safe_div(T - ln_L * c, lw_L + ln_L)
    # Piece 3: g >= b. Both phases flow right-to-left: both upwind from R.
    g3 = _safe_div(T - ln_R * c, lw_R + ln_R)
    # Piece 2: between the kinks. Counter-current flow: the phases move in
    # opposite directions, so they take mobilities from different cells.
    g2 = np.where(pos,
                  _safe_div(T - ln_R * c, lw_L + ln_R),
                  _safe_div(T - ln_L * c, lw_R + ln_L))

    g = np.where(T <= h_a, g1, np.where(T >= h_b, g3, g2))

    lw = np.where(g < 0, lw_L, lw_R)
    uw_over_k = -lw * g
    return g, uw_over_k
