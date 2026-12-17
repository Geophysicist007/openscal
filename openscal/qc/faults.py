"""Realistic noise and deliberate faults for testing the QC engine.

A QC check is only trustworthy if we have watched it (a) stay quiet on
clean data and (b) fire on the fault it is meant to catch. Each
injector returns the corrupted record and a label saying what was done,
so detection can be scored automatically.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class FaultLabel:
    kind: str
    t_start: float = None
    t_end: float = None
    expected_checks: tuple = ()
    params: dict = field(default_factory=dict)


def add_measurement_noise(df, rng, dp_rel=0.003, dp_abs=0.01, vol_res=0.05, dp_res=0.01):
    """Lab-like imperfections that are NOT faults: transducer noise,
    a finite ΔP resolution, and separator readings to the nearest vol_res."""
    out = df.copy()
    dp = out["dp_kpa"].to_numpy(float)
    noise = rng.normal(0, 1, len(dp)) * np.sqrt((dp_rel * dp) ** 2 + dp_abs ** 2)
    noisy = dp + noise
    noisy[dp == 0] = 0.0
    out["dp_kpa"] = np.round(noisy / dp_res) * dp_res
    for col in ("cum_w_prod_cc", "cum_n_prod_cc"):
        v = out[col].to_numpy(float) + rng.normal(0, 0.3 * vol_res, len(out))
        v = np.maximum.accumulate(np.maximum(np.round(v / vol_res) * vol_res, 0.0))
        out[col] = v
    return out


def _t(df):
    return df["time_min"].to_numpy(float)


def leak(df, start_min, rate_ccmin):
    """Produced fluid lost before the separator from start_min on."""
    out = df.copy()
    t = _t(out)
    lost = rate_ccmin * np.maximum(t - start_min, 0)
    w, n = out["cum_w_prod_cc"].to_numpy(float), out["cum_n_prod_cc"].to_numpy(float)
    dw, dn = np.diff(w, prepend=0), np.diff(n, prepend=0)
    frac_w = np.where(dw + dn > 0, dw / np.maximum(dw + dn, 1e-12), 0.5)
    dlost = np.diff(lost, prepend=0)
    dw_new = np.maximum(dw - dlost * frac_w, 0)
    dn_new = np.maximum(dn - dlost * (1 - frac_w), 0)
    out["cum_w_prod_cc"] = np.cumsum(dw_new)
    out["cum_n_prod_cc"] = np.cumsum(dn_new)
    return out, FaultLabel("leak", start_min, float(t[-1]), ("mass_balance",), {"rate_ccmin": rate_ccmin})


def dp_spikes(df, rng, n=3, rel_size=0.15, t_min=None, t_max=None):
    out = df.copy()
    t = _t(out)
    dp = out["dp_kpa"].to_numpy(float).copy()
    lo = t_min if t_min is not None else t[len(t) // 10]
    hi = t_max if t_max is not None else t[-len(t) // 10]
    cand = np.where((t > lo) & (t < hi))[0]
    rows = np.sort(rng.choice(cand, size=n, replace=False))
    for r in rows:
        dp[r] *= 1 + rng.choice([-1, 1]) * rel_size
    out["dp_kpa"] = dp
    return out, FaultLabel("dp_spikes", float(t[rows[0]]), float(t[rows[-1]]), ("pressure_spikes",),
                           {"rows": rows.tolist(), "rel_size": rel_size})


def dp_step(df, at_min, rel_size):
    out = df.copy()
    t = _t(out)
    dp = out["dp_kpa"].to_numpy(float)
    i = np.searchsorted(t, at_min)
    shift = rel_size * np.median(dp[max(0, i - 5):i + 5])
    out["dp_kpa"] = np.where(t >= at_min, dp + shift, dp)
    return out, FaultLabel("dp_step", at_min, at_min, ("pressure_step",), {"shift_kpa": float(shift)})


def dp_drift(df, start_min, rel_per_hour):
    """Transducer zero drifting linearly from start_min."""
    out = df.copy()
    t = _t(out)
    dp = out["dp_kpa"].to_numpy(float)
    level = np.median(dp[t >= start_min])
    out["dp_kpa"] = dp + rel_per_hour * level * np.maximum(t - start_min, 0) / 60.0
    return out, FaultLabel("dp_drift", start_min, float(t[-1]), ("pressure_drift", "steady_state"),
                           {"rel_per_hour": rel_per_hour})


def dp_stuck(df, start_min, duration_min):
    out = df.copy()
    t = _t(out)
    dp = out["dp_kpa"].to_numpy(float).copy()
    sel = (t >= start_min) & (t <= start_min + duration_min)
    i0 = np.argmax(sel)
    dp[sel] = dp[i0]
    out["dp_kpa"] = dp
    return out, FaultLabel("dp_stuck", start_min, start_min + duration_min, ("stuck_pressure",))


def logging_gap(df, start_min, duration_min):
    t = _t(df)
    keep = ~((t > start_min) & (t < start_min + duration_min))
    return df[keep].reset_index(drop=True), FaultLabel("logging_gap", start_min, start_min + duration_min,
                                                       ("logging_gap",))


def wrong_pore_volume(df, factor):
    out = df.copy()
    out["pv_injected"] = out["pv_injected"] / factor
    return out, FaultLabel("wrong_pv", None, None, ("pv_consistency",), {"factor": factor})


def reading_error(df, at_min, phase, size_cc):
    """One separator reading recorded too low, corrected afterwards."""
    out = df.copy()
    t = _t(out)
    col = "cum_w_prod_cc" if phase == "w" else "cum_n_prod_cc"
    v = out[col].to_numpy(float).copy()
    i = np.searchsorted(t, at_min)
    v[i] = max(v[i] - size_cc, 0)
    out[col] = v
    return out, FaultLabel("reading_error", float(t[i]), float(t[i]), ("reading_backwards", "reading_glitch"),
                          {"size_cc": size_cc})


def dead_volume(df, volume_cc):
    """Outlet lines empty at the start: production arrives late by volume_cc."""
    out = df.copy()
    q = (out["q_w_inj_ccmin"] + out["q_n_inj_ccmin"]).to_numpy(float)
    t = _t(out)
    cum_inj = np.cumsum(q * np.diff(t, prepend=t[0]))
    for col in ("cum_w_prod_cc", "cum_n_prod_cc"):
        v = out[col].to_numpy(float)
        # production seen at injected volume V is what the core released at V - volume_cc
        out[col] = np.interp(cum_inj - volume_cc, cum_inj, v, left=0.0)
    return out, FaultLabel("dead_volume", None, None, ("dead_volume",), {"volume_cc": volume_cc})


FAULT_KINDS = ["leak", "dp_spikes", "dp_step", "dp_drift", "dp_stuck", "logging_gap", "wrong_pv",
               "reading_error", "dead_volume"]
