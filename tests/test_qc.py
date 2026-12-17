"""Module 4: the QC engine must stay quiet on clean data and fire on
each fault it is designed for."""

import numpy as np
import pytest

from openscal.qc import run_qc, TestInfo, faults as F, Severity
from openscal.qc.evaluate import false_alarms
from openscal.simulator import presets, Stage


def _info(p, name):
    pc = getattr(p.pc, "pe_kpa", None) or getattr(p.pc, "cw_kpa", None)
    return TestInfo(name=name, core=p.core, mu_w_cp=p.fluids.mu_w_cp, mu_n_cp=p.fluids.mu_n_cp,
                    s_init=p.s_init, pc_ref_kpa=pc, name_w=p.fluids.name_w, name_n=p.fluids.name_n)


@pytest.fixture(scope="module")
def waterflood():
    p = presets.waterflood_water_wet(pv=4.0)
    r = p.simulator(n_cells=60).run(p.stages)
    return F.add_measurement_noise(r.lab_record(every_min=0.5), np.random.default_rng(0)), _info(p, "wf")


@pytest.fixture(scope="module")
def steady_state():
    p = presets.waterflood_water_wet()
    st = presets.steady_state_schedule([0.1, 0.5, 0.9], 0.5, max_pv=10)
    r = p.simulator(n_cells=60).run(st)
    return F.add_measurement_noise(r.lab_record(every_min=1.0), np.random.default_rng(0)), _info(p, "ss")


def test_clean_noisy_data_gives_no_equipment_alarms(waterflood, steady_state):
    for df, info in (waterflood, steady_state):
        rep = run_qc(df, info)
        assert false_alarms(rep) == []


def test_leak_found_and_located(waterflood):
    df, info = waterflood
    bad, label = F.leak(df, 60.0, 0.01)
    rep = run_qc(bad, info)
    f = next(f for f in rep.flags if f.check == "mass_balance")
    assert f.severity >= Severity.WARNING
    assert abs(f.t_start - 60.0) < 10
    assert f.evidence["leak_rate_ccmin"] == pytest.approx(0.01, rel=0.3)


def test_spikes_step_and_frozen_reading(waterflood):
    df, info = waterflood
    rng = np.random.default_rng(3)
    assert run_qc(F.dp_spikes(df, rng, 3, 0.1)[0], info).has("pressure_spikes")
    assert run_qc(F.dp_step(df, 90.0, 0.08)[0], info).has("pressure_step")
    assert run_qc(F.dp_stuck(df, 80.0, 10.0)[0], info).has("stuck_pressure")


def test_record_faults(waterflood):
    df, info = waterflood
    assert run_qc(F.logging_gap(df, 50.0, 10.0)[0], info).has("logging_gap", Severity.INFO)
    assert run_qc(F.wrong_pore_volume(df, 1.1)[0], info).has("pv_consistency")
    assert run_qc(F.reading_error(df, 70.0, "n", 0.5)[0], info).has("reading_backwards") or \
        run_qc(F.reading_error(df, 70.0, "n", 0.5)[0], info).has("reading_glitch")
    assert run_qc(F.dead_volume(df, 1.0)[0], info).has("dead_volume")


def test_drift_at_steady_state(steady_state):
    df, info = steady_state
    t = df.time_min.to_numpy()
    bad, _ = F.dp_drift(df, 0.5 * t[-1], 0.05)
    rep = run_qc(bad, info)
    assert rep.has("pressure_drift") or rep.has("steady_state")


def test_end_effect_found_by_rate_bump():
    p = presets.co2_brine_drainage()
    r = p.simulator(n_cells=60).run([Stage(1.0, 0.0, duration_pv=4), Stage(5.0, 0.0, duration_pv=1.5)])
    rep = run_qc(r.lab_record(every_min=0.5), _info(p, "co2 bump"))
    f = next(f for f in rep.flags if f.check == "rate_bump")
    assert f.severity == Severity.WARNING and f.evidence["ds"] > 0.03
