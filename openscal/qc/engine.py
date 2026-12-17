"""Run every check on one test and collect the findings."""

from dataclasses import dataclass, field
import json

import numpy as np
import pandas as pd

from .flags import Flag, Severity, INTEGRITY
from .derive import derive, missing_columns, Derived
from . import checks as C
from .checks import QCConfig

STATUS_TEXT = {
    Severity.PASS: "PASS - no issues found",
    Severity.INFO: "PASS - see notes",
    Severity.WARNING: "USABLE WITH CAVEATS",
    Severity.FAIL: "NOT USABLE AS RECORDED",
}


@dataclass
class QCReport:
    name: str
    flags: list
    derived: Derived = None
    events: list = field(default_factory=list)
    config: QCConfig = None

    @property
    def worst(self):
        return max((f.severity for f in self.flags), default=Severity.PASS)

    @property
    def status(self):
        return STATUS_TEXT[self.worst]

    def findings(self, min_severity=Severity.INFO):
        out = [f for f in self.flags if f.severity >= min_severity]
        return sorted(out, key=lambda f: (-int(f.severity), f.t_start if f.t_start is not None else -1))

    def passed(self):
        return [f for f in self.flags if f.severity == Severity.PASS]

    def table(self, min_severity=Severity.INFO):
        rows = [{"severity": f.severity.name, "category": f.category, "check": f.check, "finding": f.title,
                 "from_min": f.t_start, "to_min": f.t_end, "reason": f.reason,
                 "recommendation": f.recommendation} for f in self.findings(min_severity)]
        return pd.DataFrame(rows)

    def has(self, check, min_severity=Severity.WARNING):
        return any(f.check == check and f.severity >= min_severity for f in self.flags)

    def save(self, path_prefix):
        self.table(Severity.PASS).to_csv(f"{path_prefix}_qc.csv", index=False)
        with open(f"{path_prefix}_qc.json", "w") as fh:
            json.dump({"name": self.name, "status": self.status,
                       "flags": [f.to_dict() for f in self.flags]}, fh, indent=2, default=float)

    def print_summary(self, min_severity=Severity.INFO):
        print(f"QC {self.name}: {self.status}")
        for f in self.findings(min_severity):
            print("  -", f.severity.name.ljust(7), f.title)

    def plot(self, ax_dp=None, ax_prod=None, x="time"):
        """ΔP and production with flagged windows shaded."""
        import matplotlib.pyplot as plt
        from ..plotting import BLUE, ORANGE, INK2, subplots
        d = self.derived
        if ax_dp is None:
            fig, (ax_dp, ax_prod) = subplots(2, 1, figsize=(9, 5.5), sharex=True)
        xx = d.t if x == "time" else d.pv
        ax_dp.plot(xx, d.dp, color=BLUE, lw=1.4)
        ax_dp.set_ylabel("ΔP (kPa)")
        if ax_prod is not None:
            ax_prod.plot(xx, d.cum_w_prod, color=BLUE, lw=1.6, label="brine produced")
            ax_prod.plot(xx, d.cum_n_prod, color=ORANGE, lw=1.6, label="non-wetting produced")
            ax_prod.plot(xx, d.cum_inj, color=INK2, lw=1.0, ls="--", label="injected")
            ax_prod.set_ylabel("cumulative volume (cm³)")
            ax_prod.set_xlabel("time (min)" if x == "time" else "PV injected")
            ax_prod.legend(fontsize=8, loc="upper left")
        shade = {Severity.WARNING: "#f2a600", Severity.FAIL: "#ec4647"}
        to_x = (lambda tt: tt) if x == "time" else (lambda tt: np.interp(tt, d.t, d.pv))
        for f in self.findings(Severity.WARNING):
            if f.category == "physics" or f.t_start is None:
                continue
            axes = [a for a in (ax_dp, ax_prod) if a is not None]
            if f.check == "pressure_spikes":       # isolated samples: circle them
                rows = f.evidence.get("rows", [])
                ax_dp.plot(xx[rows], d.dp[rows], "o", ms=6, mfc="none", mec="#ec4647", mew=1.5)
                continue
            if f.t_end is None or f.t_end - f.t_start < 0.5:   # an instant: mark with a line
                for ax in axes:
                    ax.axvline(to_x(f.t_start), color=shade[f.severity], lw=1.5)
                continue
            for ax in axes:
                ax.axvspan(to_x(f.t_start), to_x(f.t_end), color=shade[f.severity], alpha=0.25, lw=0)
        return ax_dp, ax_prod


def run_qc(df, info, profiles=None, config=None, name=None):
    cfg = config or QCConfig()
    name = name or info.name
    miss = missing_columns(df)
    if miss:
        f = Flag("schema", Severity.FAIL, INTEGRITY, "Required columns missing",
                 f"The record lacks {miss}; no checks can run without them.",
                 "Export the full lab log in the OpenSCAL lab-record format.")
        return QCReport(name=name, flags=[f], config=cfg)
    df = df.dropna(subset=["time_min"]).reset_index(drop=True)
    d = derive(df, info)
    flags = []
    flags += C.check_integrity(d, info, cfg)
    flags += C.check_pv_consistency(d, info, cfg)
    flags += C.check_mass_balance(d, info, cfg)
    flags += C.check_saturation_bounds(d, info, cfg)
    bt_flags, events = C.check_breakthrough(d, info, cfg)
    flags += bt_flags
    spike_flags, spike_rows = C.check_pressure_spikes(d, info, cfg, events)
    flags += spike_flags
    flags += C.check_pressure_steps(d, info, cfg, events, spike_rows)
    flags += C.check_stuck_pressure(d, info, cfg)
    flags += C.check_pressure_trend(d, info, cfg, spike_rows)
    flags += C.check_steady_state(d, info, cfg, spike_rows)
    flags += C.check_end_effect_risk(d, info, cfg)
    flags += C.check_rate_bumps(d, info, cfg)
    flags += C.check_profiles(profiles, info, cfg, info.core.length_cm)
    return QCReport(name=name, flags=flags, derived=d, events=events, config=cfg)
