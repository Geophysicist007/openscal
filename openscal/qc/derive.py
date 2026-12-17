"""Quantities every QC check needs, computed once from the lab record.

Nothing here judges the data; it only turns the logged columns into
volumes, saturations and stage boundaries.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from ..io.schema import LAB_COLUMNS


@dataclass
class StageInfo:
    index: int
    i0: int            # first row of the stage
    i1: int            # last row of the stage (inclusive)
    t0: float
    t1: float
    rate_ccmin: float
    f_w: float         # wetting fraction of the injected stream
    pv: float          # pore volumes injected during the stage

    @property
    def kind(self):
        if self.f_w >= 0.999:
            return "wetting"          # e.g. waterflood / brine injection
        if self.f_w <= 0.001:
            return "non-wetting"      # e.g. oil, gas or CO2 injection
        return "co-injection"         # steady-state style


@dataclass
class Derived:
    t: np.ndarray
    dt: np.ndarray
    stage: np.ndarray
    q_w_inj: np.ndarray
    q_n_inj: np.ndarray
    cum_w_inj: np.ndarray
    cum_n_inj: np.ndarray
    cum_inj: np.ndarray
    cum_w_prod: np.ndarray
    cum_n_prod: np.ndarray
    cum_prod: np.ndarray
    dp: np.ndarray
    pv_logged: np.ndarray
    pv: np.ndarray            # PV injected recomputed from pump rates
    imbalance: np.ndarray     # injected - produced (cm3)
    s_from_w: np.ndarray      # material-balance wetting saturation from wetting volumes
    s_from_n: np.ndarray      # ... from non-wetting volumes
    stages: list = field(default_factory=list)
    pore_volume_cc: float = 0.0
    pump_total: np.ndarray = None   # injected volume from integrating logged pump rates

    @property
    def n(self):
        return len(self.t)

    @property
    def s_mb(self):
        return 0.5 * (self.s_from_w + self.s_from_n)

    def stage_rows(self, k):
        st = self.stages[k]
        return np.arange(st.i0, st.i1 + 1)

    def window_by_pv(self, k, pv_back, min_rows=5):
        """Rows covering the last pv_back pore volumes of stage k."""
        rows = self.stage_rows(k)
        pv_end = self.pv[rows[-1]]
        sel = rows[self.pv[rows] >= pv_end - pv_back]
        if len(sel) < min_rows:
            sel = rows[-min(min_rows, len(rows)):]
        return sel


def robust_sigma(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def rolling_median(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=1).median().values


def derive(df, info):
    t = df["time_min"].to_numpy(float)
    dt = np.diff(t, prepend=t[0])
    qw = df["q_w_inj_ccmin"].to_numpy(float)
    qn = df["q_n_inj_ccmin"].to_numpy(float)
    # Injected volume. The log's PV-injected column comes from the pump's
    # own volume counter, so it is exact even across rate changes; using
    # it needs the pore volume. Integrating logged rates needs no pore
    # volume but is inexact when the rate changes between log times.
    # Use the counter unless it disagrees with the pumps (wrong PV).
    pump_w = np.cumsum(qw * dt)      # rate at row i applies to the interval ending at row i
    pump_n = np.cumsum(qn * dt)
    pump_total = pump_w + pump_n
    PV = info.pore_volume_cc
    pv_log = df["pv_injected"].to_numpy(float)
    counter = pv_log * PV
    use_counter = pv_log[-1] > 0 and abs(pump_total[-1] / counter[-1] - 1) < 0.03
    if use_counter:
        frac_w = np.where(qw + qn > 0, qw / np.maximum(qw + qn, 1e-12), 0.0)
        dV = np.diff(counter, prepend=0.0)
        cum_w_inj = np.cumsum(frac_w * dV)
        cum_inj = counter.copy()
        cum_n_inj = cum_inj - cum_w_inj
    else:
        cum_w_inj, cum_n_inj, cum_inj = pump_w, pump_n, pump_total
    wp = df["cum_w_prod_cc"].to_numpy(float)
    npd = df["cum_n_prod_cc"].to_numpy(float)
    s_from_w = info.s_init + (cum_w_inj - wp) / PV
    s_from_n = 1.0 - ((1.0 - info.s_init) + (cum_n_inj - npd) / PV)
    stage = df["stage"].to_numpy(int)

    d = Derived(t=t, dt=dt, stage=stage, q_w_inj=qw, q_n_inj=qn,
                cum_w_inj=cum_w_inj, cum_n_inj=cum_n_inj, cum_inj=cum_inj,
                cum_w_prod=wp, cum_n_prod=npd, cum_prod=wp + npd,
                dp=df["dp_kpa"].to_numpy(float),
                pv_logged=pv_log, pv=cum_inj / PV, pump_total=pump_total,
                imbalance=cum_inj - (wp + npd), s_from_w=s_from_w, s_from_n=s_from_n,
                pore_volume_cc=PV)

    for k in np.unique(stage):
        rows = np.where(stage == k)[0]
        # skip the t=0 row when describing the stage's rate
        r_rate = rows[rows > 0] if len(rows) > 1 else rows
        q = qw[r_rate] + qn[r_rate]
        rate = float(np.median(q)) if len(q) else 0.0
        f = float(np.median(qw[r_rate] / np.where(q > 0, q, np.nan))) if rate > 0 else 1.0
        i0, i1 = int(rows[0]), int(rows[-1])
        start_pv = d.pv[i0 - 1] if i0 > 0 else 0.0
        d.stages.append(StageInfo(index=int(k), i0=i0, i1=i1, t0=float(t[i0]), t1=float(t[i1]),
                                  rate_ccmin=rate, f_w=f, pv=float(d.pv[i1] - start_pv)))
    return d


def missing_columns(df):
    return [c for c in LAB_COLUMNS if c not in df.columns]
