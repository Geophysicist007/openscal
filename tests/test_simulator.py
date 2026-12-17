"""Verification tests for module 2. Each test has a known answer."""

import numpy as np
import pytest

from openscal import Core, Fluids, units
from openscal.models import CoreyRelPerm, ZeroPc, BrooksCoreyPc, SkjaevelandPc, LETRelPerm
from openscal.simulator import (CorefloodSimulator, Stage, presets, buckley_leverett,
                                steady_state_profile, outlet_saturation_bc)
from openscal.simulator.flux import solve_face_gradient


def test_single_phase_darcy():
    core = Core(7.6, 3.8, 0.2, 200.0)
    fl = Fluids(1.0, 5.0)
    kr = CoreyRelPerm(0.0, 0.0, 1.0, 1.0, 2, 2)
    r = CorefloodSimulator(core, fl, kr, ZeroPc(), n_cells=20, s_init=1.0).run(
        [Stage(2.0, 1.0, duration_pv=0.5)])
    q = units.ccmin_to_m3s(2.0)
    exact = q * fl.mu_w * core.length_m / (core.perm_m2 * core.area_m2) / 1e3
    assert r.history.dp_kpa.iloc[-1] == pytest.approx(exact, rel=1e-10)


def test_flux_solver_conserves_total_velocity_and_upwinds():
    rng = np.random.default_rng(0)
    n = 2000
    lwL, lnL, lwR, lnR = (rng.uniform(0, 1e3, n) for _ in range(4))
    c = rng.normal(0, 1e6, n)
    T = -rng.uniform(1e4, 1e8, n)
    g, uw = solve_face_gradient(lwL, lnL, lwR, lnR, c, T)
    lw = np.where(g < 0, lwL, lwR)
    ln = np.where(g + c < 0, lnL, lnR)
    un = -ln * (g + c)
    assert np.allclose(uw + un, -T, rtol=1e-9)        # u_w + u_n = u
    assert np.allclose(uw, -lw * g)                   # each phase upwinded
    # the flux must be single-valued: h(g) is monotone, so check a residual
    assert np.allclose(lw * g + ln * (g + c), T, rtol=1e-9)


@pytest.mark.parametrize("make", [presets.waterflood_water_wet, presets.co2_brine_drainage])
def test_mass_balance_to_roundoff(make):
    p = make()
    r = p.simulator(n_cells=60).run(p.stages)
    assert abs(r.mass_balance_error_cc()) < 1e-7


@pytest.mark.parametrize("make", [presets.waterflood_water_wet, presets.co2_brine_drainage])
def test_buckley_leverett_limit(make):
    p = make()
    f = p.stages[0].f_w
    bl = buckley_leverett(p.relperm, p.fluids, p.s_init, f)
    st = Stage(p.stages[0].rate_ccmin, f, duration_pv=1.2 * bl.breakthrough_pv)
    td = 0.6 * bl.breakthrough_pv
    r = p.simulator(n_cells=200, pc=ZeroPc()).run([st], profile_pv=[td])
    prof = [q for q in r.profiles if q["label"].endswith("PV")][0]
    err = np.mean(np.abs(prof["S"] - bl.profile(r.x_cm / p.core.length_cm, prof["pv_injected"])))
    assert err < 0.01
    h = r.history
    prod = h.q_w_prod_ccmin if f == 1.0 else h.q_n_prod_ccmin
    bt = h.pv_injected[prod / st.rate_ccmin > 0.01].iloc[0]
    assert bt == pytest.approx(bl.breakthrough_pv, rel=0.04)


def test_steady_state_end_effect_matches_ode():
    p = presets.waterflood_water_wet()
    rate, f = 0.5, 0.5
    x_ode, S_ode, s_eq = steady_state_profile(p.core, p.fluids, p.relperm, p.pc, rate, f)
    r = p.simulator(n_cells=200).run([Stage(rate, f, duration_pv=30, until_steady=True, ss_tol=1e-6)])
    S = r.profiles[-1]["S"]
    assert np.mean(np.abs(S - np.interp(r.x_cm, x_ode, S_ode))) < 1.5e-3
    # far from the outlet the saturation is the 'true' steady-state value
    assert S[len(S) // 4] == pytest.approx(s_eq, abs=2e-3)


def test_end_effect_shrinks_with_rate():
    p = presets.waterflood_water_wet()
    rf = []
    for rate in (0.05, 5.0):
        r = p.simulator(n_cells=80).run([Stage(rate, 1.0, duration_pv=2.0)])
        rf.append(r.history.cum_n_prod_cc.iloc[-1])
    assert rf[1] > rf[0]


def test_models_endpoints():
    kr = CoreyRelPerm(0.2, 0.3, 0.3, 0.85, 3, 2)
    assert abs(kr.krw(0.2)) < 1e-12 and abs(kr.krn(0.7)) < 1e-12
    assert kr.krw(0.7) == pytest.approx(0.3) and kr.krn(0.2) == pytest.approx(0.85)
    let = LETRelPerm(0.2, 0.3, 0.3, 0.85, 2, 1, 1, 2, 1, 1)
    assert let.krw(0.7) == pytest.approx(0.3) and let.krn(0.2) == pytest.approx(0.85)
    bc = BrooksCoreyPc(swr=0.15, pe_kpa=1.5, lam=2.0)
    assert bc.pc(1.0) == pytest.approx(1500.0)
    assert np.all(np.diff(bc.pc(np.linspace(0.1, 1, 200))) < 0)   # monotone, finite
    sk = SkjaevelandPc(0.2, 0.3, 2.0, 0.4, -1.0, 0.4)
    s0 = outlet_saturation_bc(sk, kr)
    assert abs(sk.pc(s0)) < 1e-6 and 0.2 < s0 < 0.7


def test_lab_record_matches_shared_schema(tmp_path):
    from openscal.io import read_lab_record
    p = presets.waterflood_water_wet(pv=1.0)
    r = p.simulator(n_cells=40).run(p.stages)
    r.save(tmp_path, "wf", every_min=0.5)
    df = read_lab_record(tmp_path / "wf_lab.csv")
    assert len(df) > 10 and df.cum_n_prod_cc.iloc[-1] > 0
