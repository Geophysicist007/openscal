"""Score the QC engine against faults with known answers."""

import numpy as np
import pandas as pd

from .flags import Severity
from .engine import run_qc
from . import faults as F


# Checks that may legitimately fire as a knock-on effect of a fault
# (a leak also breaks saturation bounds, a ΔP step also looks like drift).
SECONDARY = {
    "leak": {"mass_balance", "saturation_bounds", "steady_state", "breakthrough", "dead_volume"},
    "dp_spikes": set(),
    "dp_step": {"pressure_drift", "steady_state"},
    "dp_drift": {"steady_state", "pressure_step"},
    "dp_stuck": {"pressure_step", "pressure_drift", "steady_state"},
    "logging_gap": {"pressure_step", "pressure_spikes"},
    "wrong_pv": {"mass_balance", "saturation_bounds", "breakthrough", "dead_volume"},
    "reading_error": {"mass_balance", "reading_backwards", "reading_glitch"},
    "dead_volume": {"mass_balance", "breakthrough"},
}


def detected(report, label, min_severity=Severity.WARNING):
    """Did a flag from one of the expected checks fire? Returns (bool, flag)."""
    for f in report.findings(min_severity):
        if f.check in label.expected_checks:
            return True, f
    return False, None


def false_alarms(report):
    """Equipment/record warnings on data that has no fault in it."""
    return [f for f in report.findings(Severity.WARNING) if f.category != "physics"]


def fault_cases(df, rng):
    """A standard battery of faults at several sizes, placed mid-test."""
    t = df["time_min"].to_numpy(float)
    T = t[-1]
    q = float(np.median((df["q_w_inj_ccmin"] + df["q_n_inj_ccmin"])[1:]))
    cases = []
    for frac in (0.01, 0.02, 0.04):
        cases.append((f"leak {100 * frac:.0f}% of rate", lambda d, frac=frac: F.leak(d, 0.4 * T, frac * q)))
    for rel in (0.05, 0.10, 0.20):
        cases.append((f"ΔP spikes ±{100 * rel:.0f}%", lambda d, rel=rel: F.dp_spikes(d, rng, 3, rel)))
    for rel in (0.03, 0.05, 0.10):
        cases.append((f"ΔP step {100 * rel:.0f}%", lambda d, rel=rel: F.dp_step(d, 0.6 * T, rel)))
    for rel in (0.01, 0.03, 0.05):
        cases.append((f"ΔP drift {100 * rel:.0f}%/h", lambda d, rel=rel: F.dp_drift(d, 0.5 * T, rel)))
    for dur in (0.03, 0.08):
        cases.append((f"ΔP frozen {100 * dur:.0f}% of test", lambda d, dur=dur: F.dp_stuck(d, 0.7 * T, dur * T)))
    for dur in (0.03, 0.10):
        cases.append((f"log gap {100 * dur:.0f}% of test", lambda d, dur=dur: F.logging_gap(d, 0.5 * T, dur * T)))
    for fac in (0.95, 1.10):
        cases.append((f"wrong PV ×{fac}", lambda d, fac=fac: F.wrong_pore_volume(d, fac)))
    for size in (0.2, 0.5):
        cases.append((f"reading error {size} cm3", lambda d, size=size: F.reading_error(d, 0.5 * T, "n", size)))
    for vol in (0.5, 1.5):
        cases.append((f"dead volume {vol} cm3", lambda d, vol=vol: F.dead_volume(d, vol)))
    return cases


def detection_matrix(bases, seeds=range(5)):
    """bases: dict name -> (clean lab df, TestInfo). Returns long table."""
    rows = []
    for bname, (df, info) in bases.items():
        for seed in seeds:
            rng = np.random.default_rng(seed)
            noisy = F.add_measurement_noise(df, rng)
            rep = run_qc(noisy, info)
            rows.append({"base": bname, "seed": seed, "case": "no fault", "fault": "none",
                         "detected": False, "false_alarms": len(false_alarms(rep)), "t_error_min": np.nan})
            for cname, make in fault_cases(noisy, np.random.default_rng(100 + seed)):
                bad, label = make(noisy)
                rep = run_qc(bad, info)
                hit, flag = detected(rep, label)
                others = [f for f in false_alarms(rep) if f.check not in label.expected_checks
                          and f.check not in SECONDARY.get(label.kind, set())]
                terr = np.nan
                if hit and flag.t_start is not None and label.t_start is not None:
                    terr = flag.t_start - label.t_start
                rows.append({"base": bname, "seed": seed, "case": cname, "fault": label.kind,
                             "detected": hit, "false_alarms": len(others), "t_error_min": terr})
    return pd.DataFrame(rows)
