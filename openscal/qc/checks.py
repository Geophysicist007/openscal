"""The QC checks.

Each check is built on one physical or logical rule that must hold for
a good coreflood record. When the rule is broken, the flag says which
rule, by how much, and what usually causes it.
"""

from dataclasses import dataclass
import numpy as np
from scipy.stats import theilslopes

from .flags import Flag, Severity, INTEGRITY, MEASUREMENT, PHYSICS
from .derive import robust_sigma, rolling_median

PROCEDURE = "procedure"


@dataclass
class QCConfig:
    # mass balance
    mb_abs_tol_cc: float = 0.10
    mb_rel_tol: float = 0.005          # fraction of volume injected
    # breakthrough
    bt_threshold_pv: float = 0.002     # injected phase produced before we call it breakthrough
    early_bt_pv: float = 0.05
    # pressure
    spike_k: float = 6.0               # robust standard deviations
    spike_rel: float = 0.02            # and at least this fraction of the reading
    spike_max_len: int = 3             # samples
    step_rel: float = 0.03             # level shift as fraction of the reading
    step_k: float = 8.0
    step_window: int = 6               # samples on each side
    event_guard_pv: float = 0.15       # ignore pressure shape this close to rate changes / breakthrough
    stuck_min_samples: int = 10
    trend_rel: float = 0.02            # relative dP change over the late window
    trend_decel_ratio: float = 0.85    # late slope / earlier slope above this = not settling
    trend_min_stage_pv: float = 1.5
    trend_ds: float = 0.01             # ... while saturation changes less than this
    # steady state
    ss_window_pv: float = 0.5
    ss_frac_tol: float = 0.02
    ss_dp_tol_per_pv: float = 0.02
    ss_s_tol_per_pv: float = 0.005
    # end effect
    ee_low: float = 0.05               # Pc / dP below this: low risk
    ee_high: float = 0.20              # above this: high risk
    bump_rate_ratio: float = 1.5
    bump_ds: float = 0.005
    profile_ds: float = 0.03
    # logging
    gap_factor: float = 5.0


def _cap(s):
    return s[:1].upper() + s[1:]


def _fmt_t(t):
    return f"{t:.0f} min" if t >= 10 else f"{t:.1f} min"


def _pass(check, category, title, reason):
    return Flag(check, Severity.PASS, category, title, reason)


# ---------------------------------------------------------------------------
# 1. integrity of the record itself
# ---------------------------------------------------------------------------
def check_integrity(d, info, cfg):
    flags = []
    t = d.t
    if np.any(np.diff(t) <= 0):
        i = int(np.where(np.diff(t) <= 0)[0][0])
        flags.append(Flag("time_order", Severity.FAIL, INTEGRITY, "Time stamps out of order",
                          f"Time does not increase at row {i + 1} ({t[i]:.2f} then {t[i + 1]:.2f} min). "
                          "Every rate and volume calculation assumes ordered time.",
                          "Re-export the log; check for merged files or clock resets.", t_start=float(t[i])))
    # logging gaps
    dts = np.diff(t)
    if len(dts) > 3:
        med = np.median(dts)
        total = t[-1] - t[0]
        # a gap must be long against the normal interval AND against the
        # test (simulators and some loggers write at uneven intervals)
        big = np.where((dts > cfg.gap_factor * med) & (dts > 0.01 * total))[0]
        for i in big:
            gap = dts[i]
            sev = Severity.WARNING if gap > 0.02 * total else Severity.INFO
            flags.append(Flag("logging_gap", sev, INTEGRITY, "Gap in the data log",
                              f"No data logged for {gap:.1f} min ({_fmt_t(t[i])} to {_fmt_t(t[i + 1])}), "
                              f"{gap / med:.0f} times the normal logging interval. Anything that happened in "
                              "this window (breakthrough, spikes, leaks) is invisible.",
                              "Check the logger and its storage; do not interpolate results across the gap.",
                              t_start=float(t[i]), t_end=float(t[i + 1]), evidence={"gap_min": float(gap)}))
    # cumulative readings must not go backwards
    tol = 1.5 * info.vol_resolution_cc
    for col, arr, name in [("cum_w_prod_cc", d.cum_w_prod, info.name_w), ("cum_n_prod_cc", d.cum_n_prod, info.name_n)]:
        drops = np.diff(arr)
        bad = np.where(drops < -tol)[0]
        if len(bad):
            i = int(bad[np.argmin(drops[bad])])
            flags.append(Flag("reading_backwards", Severity.WARNING, MEASUREMENT,
                              f"Produced {name} reading decreased",
                              f"The cumulative {name} volume fell by {-drops[i]:.2f} cm3 at {_fmt_t(t[i + 1])} "
                              f"({len(bad)} time(s) in total). A cumulative production reading can only grow, "
                              "so this is a reading or transcription error, or fluid was drained from the separator.",
                              "Check the separator readings around this time and correct the record.",
                              t_start=float(t[i + 1]), evidence={"drop_cc": float(-drops[i]), "count": int(len(bad))}))
    # single misread separator values: an increment far below trend
    # immediately followed by one far above it (or the reverse)
    for arr, name in [(d.cum_w_prod, info.name_w), (d.cum_n_prod, info.name_n)]:
        inc = np.diff(arr)
        if len(inc) < 10:
            continue
        r = inc - rolling_median(inc, 9)
        sig = max(robust_sigma(r), info.vol_resolution_cc)
        thr = max(6 * sig, 3 * info.vol_resolution_cc)
        pair = np.where((np.abs(r[:-1]) > thr) & (np.abs(r[1:]) > thr) & (np.sign(r[:-1]) != np.sign(r[1:]))
                        & (np.abs(r[:-1] + r[1:]) < 0.5 * np.minimum(np.abs(r[:-1]), np.abs(r[1:]))))[0]
        if len(pair):
            i = int(pair[0]) + 1
            flags.append(Flag("reading_glitch", Severity.WARNING, MEASUREMENT, f"Single misread {name} volume",
                              f"The produced {name} reading at {_fmt_t(t[i])} is {r[i - 1]:+.2f} cm3 off the "
                              "trend of its neighbours, and the next reading jumps straight back. Production cannot "
                              "slow and catch up within one reading at constant rate; this is one misread or "
                              f"mistyped value ({len(pair)} found).",
                              "Correct the reading from the separator photo or log sheet.",
                              t_start=float(t[i]), evidence={"rows": (pair + 1).tolist()}))
    # negative pressure while injecting
    inj = (d.q_w_inj + d.q_n_inj) > 0
    neg = np.where(inj & (d.dp < -3 * info.dp_resolution_kpa))[0]
    if len(neg):
        flags.append(Flag("negative_dp", Severity.FAIL, MEASUREMENT, "Negative pressure drop during injection",
                          f"ΔP was negative ({d.dp[neg].min():.2f} kPa) in {len(neg)} samples while fluid was "
                          "being pushed in. Flow from inlet to outlet requires a positive ΔP.",
                          "Check transducer port connections (inlet/outlet swapped) and zero offset.",
                          t_start=float(t[neg[0]]), t_end=float(t[neg[-1]])))
    if not [f for f in flags if f.severity >= Severity.WARNING]:
        flags.append(_pass("integrity", INTEGRITY, "Record integrity",
                           "Time ordered, no large logging gaps, cumulative readings never decrease."))
    return flags


def check_pv_consistency(d, info, cfg):
    """PV injected in the log must equal pumped volume / pore volume."""
    end = d.n - 1
    if d.pv_logged[end] <= 0:
        return []
    implied_pv = d.pump_total[end] / d.pv_logged[end]
    rel = implied_pv / info.pore_volume_cc - 1
    if abs(rel) > 0.03:
        return [Flag("pv_consistency", Severity.WARNING, INTEGRITY, "PV injected inconsistent with pump volumes",
                     f"The pumps delivered {d.pump_total[end]:.1f} cm3, which the log calls {d.pv_logged[end]:.2f} PV. "
                     f"That implies a pore volume of {implied_pv:.2f} cm3, but the core's pore volume is "
                     f"{info.pore_volume_cc:.2f} cm3 ({100 * rel:+.0f}%). Every result plotted against PV "
                     "will be stretched by this factor.",
                     "Confirm which pore volume the lab software used; recompute PV injected from pump volumes.",
                     evidence={"implied_pv_cc": float(implied_pv), "core_pv_cc": info.pore_volume_cc})]
    return [_pass("pv_consistency", INTEGRITY, "PV injected consistent",
                  f"Pumped volume / logged PV = {implied_pv:.2f} cm3, matching the pore volume within {abs(100 * rel):.1f}%.")]


# ---------------------------------------------------------------------------
# 2. mass (volume) balance
# ---------------------------------------------------------------------------
def _piecewise_leak_fit(t, y):
    """Fit y = c for t < t0 and y = c + r (t - t0) after. Returns t0, c, r, sse."""
    best = (t[0], float(np.median(y)), 0.0, float(np.sum((y - np.median(y)) ** 2)))
    cands = np.unique(np.quantile(t, np.linspace(0.0, 0.95, 60)))
    for t0 in cands:
        X = np.column_stack([np.ones_like(t), np.maximum(t - t0, 0.0)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(np.sum((y - X @ coef) ** 2))
        if sse < best[3]:
            best = (float(t0), float(coef[0]), float(coef[1]), sse)
    return best


def check_mass_balance(d, info, cfg):
    """Incompressible fluids: everything pumped in must come out.

    Three patterns are told apart from the imbalance (injected minus
    produced) over time:
      - flat at ~0                 -> balance closes
      - flat at a constant offset  -> dead volume (lines filling once)
      - growing after some time    -> fluid going missing (leak)
    """
    flags = []
    y = d.imbalance
    t = d.t
    PV = info.pore_volume_cc
    res = info.vol_resolution_cc
    noise = max(robust_sigma(np.diff(y)), res)
    tol_end = max(cfg.mb_abs_tol_cc, 3 * res, cfg.mb_rel_tol * d.cum_inj[-1])
    # ignore the first few % of injection, where lines may be filling
    settled = d.cum_inj > max(2 * info.dead_volume_cc, 0.05 * PV)
    ts, ys = (t[settled], y[settled]) if settled.sum() > 10 else (t, y)
    t0, c, r, sse = _piecewise_leak_fit(ts, ys)
    lost = r * (t[-1] - t0)
    resid = robust_sigma(ys - (c + r * np.maximum(ts - t0, 0)))

    if r > 0 and lost > tol_end and lost > 6 * max(resid, noise):
        sev = Severity.FAIL if lost / PV > 0.02 else Severity.WARNING
        flags.append(Flag("mass_balance", sev, MEASUREMENT, "Fluid is going missing (likely leak)",
                          f"From about {_fmt_t(t0)} onwards, produced volume falls behind injected volume at "
                          f"{r:.3f} cm3/min; by the end {lost:.2f} cm3 ({100 * lost / d.cum_inj[-1]:.1f}% of all "
                          f"fluid injected, {100 * lost / PV:.1f}% of the pore volume) is unaccounted for. With "
                          "incompressible fluids what goes in must come out, so fluid is escaping or not being "
                          f"counted. Saturations from material balance after {_fmt_t(t0)} can be wrong by up to "
                          f"{lost / PV:.3f}.",
                          "Pressure-test lines, fittings and the separator; correct or discard material-balance "
                          "saturations after the leak started.",
                          t_start=t0, t_end=float(t[-1]),
                          evidence={"leak_rate_ccmin": r, "lost_cc": lost, "start_min": t0}))
        return flags
    if r < 0 and -lost > tol_end and -lost > 6 * max(resid, noise):
        flags.append(Flag("mass_balance", Severity.WARNING, MEASUREMENT, "More fluid produced than injected",
                          f"From about {_fmt_t(t0)}, recorded production runs ahead of injection; by the end "
                          f"{-lost:.2f} cm3 more fluid was recorded at the outlet than was pumped in. Possible causes: "
                          "separator over-reading, fluid already in the lines counted as production, or gas "
                          "coming out of solution / expanding.",
                          "Check separator calibration and line pre-fill volumes.", t_start=t0, t_end=float(t[-1]),
                          evidence={"excess_cc": float(-lost)}))
        return flags
    # no trend: is there a constant offset (dead volume)?
    offset = float(np.median(ys))
    off_tol = max(3 * res, cfg.mb_abs_tol_cc, 4 * resid)
    if abs(offset - info.dead_volume_cc) > off_tol:
        flags.append(Flag("dead_volume", Severity.WARNING, MEASUREMENT, "Unaccounted dead volume",
                          f"Produced volume lags injected volume by a constant {offset:.2f} cm3 for the whole test, "
                          f"but the recorded dead volume is {info.dead_volume_cc:.2f} cm3. A constant offset is the "
                          "signature of line volume between core and separator filling once - not a leak - but "
                          "if it is not corrected, breakthrough and every production-based result are shifted "
                          f"by {offset / PV:.3f} PV.",
                          "Measure the outlet line volume and correct production times before interpretation.",
                          evidence={"offset_cc": offset, "recorded_cc": info.dead_volume_cc}))
    else:
        flags.append(_pass("mass_balance", MEASUREMENT, "Volume balance closes",
                           f"Injected minus produced stays at {offset:+.2f} cm3 (recorded dead volume "
                           f"{info.dead_volume_cc:.2f} cm3) with no trend."))
    return flags


def check_saturation_bounds(d, info, cfg):
    flags = []
    for arr, label in [(d.s_from_w, info.name_w), (d.s_from_n, info.name_n)]:
        bad = np.where((arr < -0.01) | (arr > 1.01))[0]
        if len(bad):
            i = bad[0]
            flags.append(Flag("saturation_bounds", Severity.FAIL, INTEGRITY, "Impossible saturation from material balance",
                              f"Using {label} volumes, the average brine saturation reaches {arr[bad].min() if arr[bad].min() < 0 else arr[bad].max():.3f} "
                              f"from {_fmt_t(d.t[i])}. Saturations must lie between 0 and 1, so the initial saturation, "
                              "pore volume or production record is wrong.",
                              "Check initial saturation, pore volume and separator readings.", t_start=float(d.t[i])))
    if not flags:
        flags.append(_pass("saturation_bounds", INTEGRITY, "Saturations physical",
                           f"Material-balance brine saturation stays between {d.s_mb.min():.3f} and {d.s_mb.max():.3f}."))
    return flags


# ---------------------------------------------------------------------------
# 3. breakthrough
# ---------------------------------------------------------------------------
def detect_breakthrough(d, info, cfg, k):
    """First time the injected phase reaches the separator in stage k.

    Returns None if the stage injects both phases or the injected phase
    was already being produced when the stage began.
    """
    st = d.stages[k]
    rows = d.stage_rows(k)
    thr = max(3 * info.vol_resolution_cc, cfg.bt_threshold_pv * info.pore_volume_cc)
    kind = st.kind
    if kind == "co-injection":
        # both phases go in; the one not yet flowing out at the start
        # arrives later and gives a breakthrough of its own
        head = rows[: max(3, len(rows) // 50)]
        b0 = rows[0] - 1 if rows[0] > 0 else None
        w0 = d.cum_w_prod[b0] if b0 is not None else 0.0
        n0 = d.cum_n_prod[b0] if b0 is not None else 0.0
        if d.cum_w_prod[head[-1]] - w0 <= thr:
            kind = "wetting"
        elif d.cum_n_prod[head[-1]] - n0 <= thr:
            kind = "non-wetting"
        else:
            return None
    prod_inj = d.cum_w_prod if kind == "wetting" else d.cum_n_prod
    prod_disp = d.cum_n_prod if kind == "wetting" else d.cum_w_prod
    base = prod_inj[rows[0] - 1] if rows[0] > 0 else 0.0
    # Was the injected phase already coming out at the end of the previous
    # stage? Then this stage has no breakthrough of its own.
    if k > 0:
        prev = d.window_by_pv(k - 1, 0.1, min_rows=3)
        di = prod_inj[prev[-1]] - prod_inj[prev[0]]
        dd = prod_disp[prev[-1]] - prod_disp[prev[0]]
        if di + dd > 0 and di / (di + dd) > 0.01:
            return None
    # Is anything being displaced at all? (e.g. oil injected into a core
    # already at connate water: only oil can flow, nothing to break through)
    disp_total = prod_disp[rows[-1]] - (prod_disp[rows[0] - 1] if rows[0] > 0 else 0.0)
    if disp_total <= thr and kind == st.kind:
        return None
    above = rows[(prod_inj[rows] - base) > thr]
    if len(above) == 0:
        return {"stage": k, "found": False}
    # The threshold is crossed a little after the first fluid arrives.
    # Walk back to the last reading that was still within one reading
    # resolution of zero: breakthrough is the next one.
    i = int(above[0])
    quiet = rows[(rows < i) & ((prod_inj[rows] - base) <= info.vol_resolution_cc + 1e-9)]
    if len(quiet):
        i = int(min(quiet[-1] + 1, i))
    disp_base = prod_disp[rows[0] - 1] if rows[0] > 0 else 0.0
    inj_base = d.cum_inj[rows[0] - 1] if rows[0] > 0 else 0.0
    return {"stage": k, "found": True, "row": i, "t": float(d.t[i]), "pv": float(d.pv[i]),
            "inj_cc": float(d.cum_inj[i] - inj_base), "disp_cc": float(prod_disp[i] - disp_base),
            "kind": kind, "co_injection": st.kind == "co-injection"}


def check_breakthrough(d, info, cfg):
    flags, events = [], []
    PV = info.pore_volume_cc
    for st in d.stages:
        bt = detect_breakthrough(d, info, cfg, st.index)
        if bt is None:
            continue
        inj_name = info.name_w if st.kind == "wetting" else info.name_n
        disp_name = info.name_n if st.kind == "wetting" else info.name_w
        if not bt["found"]:
            flags.append(Flag("breakthrough", Severity.INFO, PHYSICS, f"No {inj_name} breakthrough",
                              f"Injected {inj_name} never reached the outlet during stage {st.index} "
                              f"({st.pv:.2f} PV).", t_start=st.t0, t_end=st.t1))
            continue
        events.append(bt)
        if bt.get("co_injection"):
            flags.append(Flag("breakthrough", Severity.PASS, PHYSICS,
                              f"{_cap(info.name_w if bt['kind'] == 'wetting' else info.name_n)} arrives at outlet (stage {st.index})",
                              f"During co-injection stage {st.index} the {info.name_w if bt['kind'] == 'wetting' else info.name_n} "
                              f"first reached the outlet at {_fmt_t(bt['t'])} ({bt['pv']:.2f} PV injected in total).",
                              t_start=bt["t"]))
            continue
        movable = (1 - info.s_init) if st.kind == "wetting" else info.s_init
        pv_bt = bt["inj_cc"] / PV
        ratio = bt["disp_cc"] / max(bt["inj_cc"] - info.dead_volume_cc, 1e-9)
        issues = []
        if pv_bt > movable + 0.02 + info.dead_volume_cc / PV:
            flags.append(Flag("breakthrough", Severity.FAIL, INTEGRITY, "Breakthrough later than physically possible",
                              f"{_cap(inj_name)} broke through after {pv_bt:.2f} PV, but only {movable:.2f} PV of "
                              f"{disp_name} was in the core to displace. Before breakthrough only {disp_name} can "
                              "leave, so this needs fluid that was never there.",
                              "Check pore volume, initial saturation and dead volume.", t_start=bt["t"]))
            issues.append("late")
        if pv_bt < cfg.early_bt_pv:
            flags.append(Flag("breakthrough", Severity.WARNING, PHYSICS, "Very early breakthrough",
                              f"{_cap(inj_name)} reached the outlet after only {pv_bt:.3f} PV. Even very "
                              "unfavourable displacements rarely break through this early; injected fluid may be "
                              "bypassing the rock (along the sleeve, through a fracture or a high-permeability streak).",
                              "Check sleeve integrity and confining pressure; CT-scan the plug for fractures.",
                              t_start=bt["t"]))
            issues.append("early")
        if abs(ratio - 1) > 0.10 and abs(bt["disp_cc"] - (bt["inj_cc"] - info.dead_volume_cc)) > max(
                3 * info.vol_resolution_cc, cfg.mb_abs_tol_cc):
            flags.append(Flag("breakthrough", Severity.WARNING, MEASUREMENT, "Production before breakthrough does not match injection",
                              f"Before breakthrough every cm3 injected should push out one cm3 of {disp_name}. "
                              f"By breakthrough {bt['inj_cc']:.2f} cm3 had been injected but {bt['disp_cc']:.2f} cm3 "
                              f"of {disp_name} was recorded ({100 * (ratio - 1):+.0f}%, after allowing "
                              f"{info.dead_volume_cc:.2f} cm3 dead volume).",
                              "Check for an early leak, unrecorded dead volume, or a separator calibration error.",
                              t_start=st.t0, t_end=bt["t"]))
            issues.append("ratio")
        # pressure jump at breakthrough (imbibition capillary signature)
        i = bt["row"]
        w = 4
        if i - w >= 0 and i + w < d.n:
            before = np.median(d.dp[i - w:i])
            after = np.max(d.dp[i:i + w])
            jump = after - before
            if st.kind == "wetting" and jump > max(0.05 * abs(before), 5 * info.dp_resolution_kpa):
                flags.append(Flag("bt_pressure_signature", Severity.INFO, PHYSICS, "Pressure spike at breakthrough",
                                  f"ΔP rose by {jump:.2f} kPa ({100 * jump / before:.0f}%) as {inj_name} reached the "
                                  "outlet. In a water-wet rock this is expected: brine must rise to the outlet "
                                  "pressure to leave the core, so the brine pressure jumps by about the capillary "
                                  "pressure at the front. It is a sign of the capillary end effect, not a sensor fault.",
                                  t_start=bt["t"], evidence={"jump_kpa": float(jump)}))
        if not issues:
            flags.append(Flag("breakthrough", Severity.INFO, PHYSICS, f"{_cap(inj_name)} breakthrough",
                              f"Breakthrough at {pv_bt:.3f} PV ({_fmt_t(bt['t'])}); {bt['disp_cc']:.2f} cm3 of "
                              f"{disp_name} produced before it ({100 * bt['disp_cc'] / (movable * PV):.0f}% of the "
                              f"{disp_name} initially in place). Production before breakthrough matches injection "
                              f"within {abs(100 * (ratio - 1)):.0f}%.",
                              t_start=bt["t"], evidence={"pv": pv_bt, "t": bt["t"]}))
    return flags, events


# ---------------------------------------------------------------------------
# 4. pressure behaviour
# ---------------------------------------------------------------------------
def _event_mask(d, events, cfg, w_samples=4):
    """True for samples too close to a rate change or breakthrough to judge
    by shape alone."""
    mask = np.zeros(d.n, dtype=bool)
    guard_pv = cfg.event_guard_pv
    for st in d.stages:
        pv0 = d.pv[st.i0 - 1] if st.i0 > 0 else 0.0
        near = (d.pv >= pv0 - 0.02) & (d.pv <= pv0 + guard_pv)
        mask |= near
        mask[max(0, st.i0 - w_samples):min(d.n, st.i0 + w_samples)] = True
    for bt in events:
        near = np.abs(d.pv - bt["pv"]) <= guard_pv
        mask |= near
        mask[max(0, bt["row"] - w_samples):min(d.n, bt["row"] + 2 * w_samples)] = True
    mask[:w_samples] = True
    return mask


def _noise_floor(d, info, mask):
    med = rolling_median(d.dp, 7)
    sig = robust_sigma((d.dp - med)[~mask]) if np.any(~mask) else 0.0
    return med, max(sig, info.dp_resolution_kpa)


def check_pressure_spikes(d, info, cfg, events):
    mask = _event_mask(d, events, cfg)
    med, sig = _noise_floor(d, info, mask)
    r = d.dp - med
    cand = (np.abs(r) > cfg.spike_k * sig) & (np.abs(r) > cfg.spike_rel * np.abs(med)) & ~mask
    spikes, i = [], 0
    idx = np.where(cand)[0]
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else []
    for g in groups:
        if 0 < len(g) <= cfg.spike_max_len:
            j = g[np.argmax(np.abs(r[g]))]
            spikes.append((int(j), float(r[j])))
    flags = []
    if spikes:
        big = max(spikes, key=lambda s: abs(s[1]))
        times = ", ".join(_fmt_t(d.t[j]) for j, _ in spikes[:6]) + (" ..." if len(spikes) > 6 else "")
        flags.append(Flag("pressure_spikes", Severity.WARNING, MEASUREMENT,
                          f"{len(spikes)} spike(s) in ΔP",
                          f"ΔP jumped away from its trend and straight back at {times}. Largest: "
                          f"{big[1]:+.2f} kPa ({100 * big[1] / med[big[0]]:+.0f}% of the reading) at "
                          f"{_fmt_t(d.t[big[0]])}. Fluid in a core cannot change its flow resistance and change "
                          "it back within one logging interval at constant rate, so these are measurement "
                          "artefacts: gas in the transducer lines, electrical noise or valve switching.",
                          "Exclude these samples (listed in the QC log); bleed the transducer lines; check grounding.",
                          t_start=float(d.t[spikes[0][0]]), t_end=float(d.t[spikes[-1][0]]),
                          evidence={"rows": [j for j, _ in spikes], "sizes_kpa": [s for _, s in spikes],
                                    "noise_kpa": sig}))
    else:
        flags.append(_pass("pressure_spikes", MEASUREMENT, "No pressure spikes",
                           f"No ΔP sample departs from its local trend by more than {cfg.spike_k:.0f}× the noise "
                           f"level ({sig:.3f} kPa)."))
    return flags, [j for j, _ in spikes]


def check_pressure_steps(d, info, cfg, events, spike_rows):
    mask = _event_mask(d, events, cfg)
    dp = d.dp.copy()
    if spike_rows:
        dp[spike_rows] = rolling_median(d.dp, 7)[spike_rows]
    med, sig = _noise_floor(d, info, mask)
    w = cfg.step_window
    jumps = np.zeros(d.n)
    t = d.t
    for i in range(w, d.n - w - 1):
        if mask[i - w:i + w + 2].any():
            continue
        tb, yb = t[i - w + 1:i + 1], dp[i - w + 1:i + 1]
        ta, ya = t[i + 1:i + 1 + w], dp[i + 1:i + 1 + w]
        if np.ptp(tb) == 0 or np.ptp(ta) == 0:
            continue
        pb = np.polyfit(tb, yb, 1)
        pa = np.polyfit(ta, ya, 1)
        tm = 0.5 * (t[i] + t[i + 1])
        jumps[i] = np.polyval(pa, tm) - np.polyval(pb, tm)
    level = np.abs(med)
    cand = np.where((np.abs(jumps) > cfg.step_k * sig) & (np.abs(jumps) > cfg.step_rel * level))[0]
    steps = []
    for i in cand:   # keep local maxima only
        lo, hi = max(0, i - w), min(d.n, i + w + 1)
        if abs(jumps[i]) == np.max(np.abs(jumps[lo:hi])):
            steps.append(int(i))
    flags = []
    for i in steps:
        flags.append(Flag("pressure_step", Severity.WARNING, MEASUREMENT, "Sudden level shift in ΔP",
                          f"ΔP shifted by {jumps[i]:+.2f} kPa ({100 * jumps[i] / level[i]:+.0f}%) at about "
                          f"{0.5 * (t[i] + t[i + 1]):.1f} min and stayed there, with no change in injection. "
                          "Changes inside the core are gradual at constant rate; an abrupt, lasting shift usually "
                          "means a transducer re-zero, a valve operation, or a line partly blocking or clearing.",
                          "Check the lab notebook for actions at this time; if none, inspect lines and re-zero the "
                          "transducer before using ΔP after this point.",
                          t_start=float(t[i]), evidence={"shift_kpa": float(jumps[i])}))
    if not flags:
        flags.append(_pass("pressure_step", MEASUREMENT, "No level shifts in ΔP",
                           "ΔP changes only gradually away from rate changes and breakthrough."))
    return flags


def check_stuck_pressure(d, info, cfg):
    dp = d.dp
    if d.n < 5 or robust_sigma(np.diff(dp, 2)) < 0.5 * info.dp_resolution_kpa:
        # noise-free (e.g. simulated) data: a constant reading can be real
        return []
    same = np.concatenate([[False], np.diff(dp) == 0])
    zero_frac = np.mean(same[1:]) if d.n > 1 else 0
    flags = []
    i = 0
    while i < d.n:
        if same[i]:
            j = i
            while j + 1 < d.n and same[j + 1]:
                j += 1
            run = j - i + 2
            outside = (np.sum(same) - (run - 1)) / max(d.n - run, 1)
            if run >= cfg.stuck_min_samples and outside < 0.2:
                flags.append(Flag("stuck_pressure", Severity.WARNING, MEASUREMENT, "ΔP reading frozen",
                                  f"ΔP read exactly {dp[i]:.3f} kPa for {run} consecutive samples "
                                  f"({_fmt_t(d.t[i - 1])} to {_fmt_t(d.t[j])}), while elsewhere it varies from "
                                  "sample to sample. A frozen value means the logger stopped updating or the "
                                  "transducer saturated.",
                                  "Treat ΔP in this window as missing; check the logger channel and transducer range.",
                                  t_start=float(d.t[i - 1]), t_end=float(d.t[j]),
                                  evidence={"value_kpa": float(dp[i]), "samples": int(run)}))
            i = j + 1
        else:
            i += 1
    return flags


def check_pressure_trend(d, info, cfg, spike_rows):
    """Late in a stage, ΔP must settle. A steady drift is not physical."""
    flags = []
    dp = d.dp.copy()
    if spike_rows:
        dp[spike_rows] = rolling_median(d.dp, 7)[spike_rows]
    for st in d.stages:
        if st.pv < cfg.trend_min_stage_pv or st.kind == "co-injection":
            continue   # co-injection stages are judged by check_steady_state
        rows = d.stage_rows(st.index)
        late = rows[d.pv[rows] >= d.pv[rows[-1]] - 0.5 * st.pv]
        if len(late) < 10:
            continue
        half = len(late) // 2
        w1, w2 = late[:half], late[half:]
        s1 = np.polyfit(d.pv[w1], dp[w1], 1)[0]
        s2 = np.polyfit(d.pv[w2], dp[w2], 1)[0]
        level = np.median(dp[w2])
        span = d.pv[w2[-1]] - d.pv[w2[0]]
        change = s2 * span
        ds = abs(d.s_mb[w2[-1]] - d.s_mb[w2[0]])
        reversal = np.sign(s1) != np.sign(s2) and abs(s1) > 0 and abs(change) > cfg.trend_rel * level
        not_settling = abs(s2) >= cfg.trend_decel_ratio * abs(s1)
        if abs(change) > cfg.trend_rel * abs(level) and (not_settling or reversal) and ds < cfg.trend_ds:
            what = "reversed direction and" if reversal else "kept"
            flags.append(Flag("pressure_drift", Severity.WARNING, MEASUREMENT, "ΔP drifting late in a stage",
                              f"In the last {span:.1f} PV of stage {st.index}, ΔP {what} changing at "
                              f"{s2:+.2f} kPa/PV ({100 * change / level:+.1f}% over the window) at constant rate, "
                              f"while the average saturation changed by only {ds:.3f}. A displacement settles: "
                              "ΔP changes ever more slowly as saturations stop changing. A steady or reversing "
                              "trend at constant rate points to transducer drift, a temperature change, or the "
                              "rock itself changing (fines migration, plugging, salt precipitation).",
                              "Check transducer zero after the test and the temperature log; measure permeability "
                              "after the flood to test for damage.",
                              t_start=float(d.t[w2[0]]), t_end=float(d.t[w2[-1]]),
                              evidence={"slope_kpa_per_pv": float(s2), "earlier_slope": float(s1), "ds": float(ds)}))
    if not flags:
        flags.append(_pass("pressure_drift", MEASUREMENT, "ΔP settles in every long stage",
                           "Late-stage ΔP trends slow down as expected for a displacement."))
    return flags


# ---------------------------------------------------------------------------
# 5. steady state
# ---------------------------------------------------------------------------
def check_steady_state(d, info, cfg, spike_rows=()):
    flags = []
    dp = d.dp.copy()
    if len(spike_rows):
        dp[list(spike_rows)] = rolling_median(d.dp, 7)[list(spike_rows)]
    for st in d.stages:
        if st.kind != "co-injection":
            continue
        rows = d.window_by_pv(st.index, cfg.ss_window_pv)
        a, b = rows[0], rows[-1]
        dw = d.cum_w_prod[b] - d.cum_w_prod[a]
        dn = d.cum_n_prod[b] - d.cum_n_prod[a]
        f_prod = dw / (dw + dn) if dw + dn > 0 else np.nan
        span = d.pv[b] - d.pv[a]
        level = np.median(dp[rows])
        # Theil-Sen slope: the median of all pairwise slopes, so one bad
        # sample (e.g. a spike right at a stage change) cannot tilt it
        dp_slope = theilslopes(dp[rows], d.pv[rows])[0] / level if span > 0 else 0
        s_slope = np.polyfit(d.pv[rows], d.s_mb[rows], 1)[0] if span > 0 else 0
        # tolerances cannot be tighter than the separator can resolve
        res = info.vol_resolution_cc
        f_tol = max(cfg.ss_frac_tol, 2 * res / max(dw + dn, 1e-9))
        s_tol = max(cfg.ss_s_tol_per_pv, 2 * res / (info.pore_volume_cc * max(span, 1e-9)))
        frac_bad = not np.isfinite(f_prod) or abs(f_prod - st.f_w) > f_tol
        s_bad = abs(s_slope) > s_tol
        dp_bad = abs(dp_slope) > cfg.ss_dp_tol_per_pv
        if dp_bad and not frac_bad and not s_bad:
            flags.append(Flag("pressure_drift", Severity.WARNING, MEASUREMENT,
                              f"ΔP drifting at steady flow (stage {st.index})",
                              f"In the last {span:.2f} PV of stage {st.index} the outflow matched the injected "
                              f"fraction ({100 * f_prod:.1f}% vs {100 * st.f_w:.1f}% {info.name_w}) and the "
                              f"saturation was steady, yet ΔP changed by {100 * dp_slope:+.1f}% per PV. Same fluids, "
                              "same places, same rate: Darcy's law fixes ΔP, so the transducer is drifting or the "
                              "rock is changing (fines migration, plugging).",
                              "Re-zero/recalibrate the transducer and compare permeability before and after the test.",
                              t_start=float(d.t[a]), t_end=float(d.t[b]),
                              evidence={"dp_slope_rel_per_pv": float(dp_slope), "f_prod": float(f_prod)}))
            continue
        problems = []
        if frac_bad:
            problems.append(f"the outflow was {100 * f_prod:.1f}% {info.name_w} against {100 * st.f_w:.1f}% injected")
        if dp_bad:
            problems.append(f"ΔP was still changing by {100 * dp_slope:+.1f}% per PV")
        if s_bad:
            problems.append(f"saturation was still changing by {s_slope:+.4f} per PV")
        if problems:
            flags.append(Flag("steady_state", Severity.WARNING, PROCEDURE,
                              f"Stage {st.index} not at steady state",
                              f"Stage {st.index} (f_w = {st.f_w:.2f}, {st.pv:.1f} PV) ended before steady state: "
                              f"in its last {span:.2f} PV " + "; ".join(problems) + ". The steady-state Darcy "
                              "calculation assumes nothing is changing, so relative permeability from this stage "
                              "is biased.",
                              "Extend the stage until produced and injected fractions agree within 2% and ΔP is "
                              "flat within 2%/PV for at least 1 PV.",
                              t_start=float(d.t[a]), t_end=float(d.t[b]),
                              evidence={"f_prod": float(f_prod), "dp_slope_rel_per_pv": float(dp_slope),
                                        "s_slope_per_pv": float(s_slope)}))
        else:
            flags.append(Flag("steady_state", Severity.PASS, PROCEDURE, f"Stage {st.index} at steady state",
                              f"Outflow {100 * f_prod:.1f}% {info.name_w} vs {100 * st.f_w:.1f}% injected; ΔP "
                              f"stable within {100 * abs(dp_slope):.1f}%/PV."))
    return flags


# ---------------------------------------------------------------------------
# 6. capillary end effect
# ---------------------------------------------------------------------------
def _stage_list(ks):
    ks = sorted(ks)
    if len(ks) == 1:
        return f"stage {ks[0]}"
    if ks == list(range(ks[0], ks[-1] + 1)):
        return f"stages {ks[0]}–{ks[-1]}"
    return "stages " + ", ".join(str(k) for k in ks)


def check_end_effect_risk(d, info, cfg):
    """Ratio of capillary pressure to the measured pressure drop.

    One flag per risk level, listing the stages at that level."""
    pc, how = info.pc_scale_kpa
    if pc is None:
        return [Flag("end_effect_risk", Severity.INFO, PHYSICS, "End-effect risk not assessed",
                     "No capillary pressure scale was provided (pc_ref_kpa or interfacial tension), so the size "
                     "of the outlet end effect cannot be judged from this record.",
                     "Supply a Pc estimate (e.g. entry pressure from MICP or porous plate).")]
    per_stage = []
    for st in d.stages:
        rows = d.stage_rows(st.index)
        dp_end = float(np.median(d.dp[rows[-max(3, len(rows) // 20):]]))
        if dp_end > 0:
            per_stage.append((st, dp_end, pc / dp_end))
    levels = [("high", lambda N: N >= cfg.ee_high, Severity.WARNING),
              ("moderate", lambda N: cfg.ee_low <= N < cfg.ee_high, Severity.INFO),
              ("low", lambda N: N < cfg.ee_low, Severity.PASS)]
    flags = []
    for name, test, sev in levels:
        group = [(st, dp, N) for st, dp, N in per_stage if test(N)]
        if not group:
            continue
        ks = [st.index for st, _, _ in group]
        Ns = [N for _, _, N in group]
        dps = [dp for _, dp, _ in group]
        rng_N = f"{100 * min(Ns):.0f}%" if len(Ns) == 1 else f"{100 * min(Ns):.0f}–{100 * max(Ns):.0f}%"
        rng_dp = f"{dps[0]:.2f} kPa" if len(dps) == 1 else f"{min(dps):.2f}–{max(dps):.2f} kPa"
        base = (f"Capillary pressure scale ≈ {pc:.2f} kPa ({how}) is {rng_N} of the ΔP at the end of "
                f"{_stage_list(ks)} ({rng_dp}).")
        ev = {"stages": ks, "N": Ns, "pc_kpa": pc, "dp_kpa": dps, "pc_source": how}
        t0, t1 = min(st.t0 for st, _, _ in group), max(st.t1 for st, _, _ in group)
        if name == "high":
            flags.append(Flag("end_effect_risk", sev, PHYSICS, f"High end-effect risk ({_stage_list(ks)})",
                              base + " At this ratio the outlet holds back the wetting phase over a measurable "
                              "part of the core: ΔP is inflated and saturations are non-uniform, so end-point and "
                              "steady-state relative permeabilities from ΔP will be biased low.",
                              "Raise the rate (the effect shrinks roughly as 1/rate) or use a longer core; measure "
                              "ΔP across internal taps and saturation in situ; or interpret by history matching "
                              "with Pc included.", t_start=t0, t_end=t1, evidence=ev))
        elif name == "moderate":
            flags.append(Flag("end_effect_risk", sev, PHYSICS, f"Moderate end-effect risk ({_stage_list(ks)})",
                              base + " Expect a small bias in ΔP-based results; a rate bump would show how large.",
                              "Add a high-rate bump at the end of the test to measure the effect.",
                              t_start=t0, t_end=t1, evidence=ev))
        else:
            flags.append(Flag("end_effect_risk", sev, PHYSICS, f"Low end-effect risk ({_stage_list(ks)})",
                              base + " Viscous forces dominate; the end effect is negligible.", evidence=ev))
    return flags


def check_rate_bumps(d, info, cfg):
    """A rate increase at the same injected composition releases fluid
    held by the end effect: the most direct evidence there is."""
    flags = []
    for prev, st in zip(d.stages[:-1], d.stages[1:]):
        same_fluid = abs(prev.f_w - st.f_w) < 0.01
        if not same_fluid or st.rate_ccmin < cfg.bump_rate_ratio * prev.rate_ccmin:
            continue
        if st.kind == "co-injection":
            disp = None
        else:
            disp = d.cum_n_prod if st.kind == "wetting" else d.cum_w_prod
        rows_prev = d.window_by_pv(prev.index, max(0.2 * prev.pv, 0.1))
        rows = d.stage_rows(st.index)
        a = rows[0] - 1
        b = rows[-1]
        ratio_q = st.rate_ccmin / prev.rate_ccmin
        dp_prev = float(np.median(d.dp[rows_prev[-3:]]))
        dp_now = float(np.median(d.dp[rows[-3:]]))
        ratio_dp = dp_now / dp_prev if dp_prev > 0 else np.nan
        ds_mb = d.s_mb[b] - d.s_mb[a]
        win_pv = 0.5
        if disp is not None:
            # Compare production in the first 0.5 PV after the rate increase
            # with what the previous stage's tail rate (per PV, measured after
            # breakthrough) would have given over the same volume. The tail
            # in PV terms does not depend on rate; held-up fluid does.
            prev_rows = d.stage_rows(prev.index)
            inj = d.cum_w_prod if st.kind == "wetting" else d.cum_n_prod
            dinj = np.diff(inj[prev_rows], prepend=inj[prev_rows[0]])
            dall = np.diff(d.cum_prod[prev_rows], prepend=d.cum_prod[prev_rows[0]])
            k_ = 5
            cut = np.convolve(dinj, np.ones(k_), "same") / np.maximum(np.convolve(dall, np.ones(k_), "same"), 1e-12)
            pv_end = d.pv[prev_rows[-1]]
            post = prev_rows[cut > 0.5]
            # the most recent part of the post-breakthrough tail: at most
            # 0.2 PV and at most the last third of it (the tail rate falls
            # quickly just after breakthrough)
            if len(post) >= 3:
                span = min(0.2, (pv_end - d.pv[post[0]]) / 3)
                tail = post[d.pv[post] >= pv_end - span]
                if len(tail) < 3:
                    tail = post[-3:]
            else:
                tail = post
            cur = rows[d.pv[rows] <= d.pv[a] + win_pv]
            if len(tail) >= 3 and len(cur) >= 2:
                r_tail = np.polyfit(d.pv[tail], disp[tail], 1)[0]
                c1 = cur[-1]
                extra = (disp[c1] - disp[a]) - max(r_tail, 0.0) * (d.pv[c1] - d.pv[a])
                win_pv = d.pv[c1] - d.pv[a]
            else:
                extra = np.nan
        else:
            extra = abs(ds_mb) * info.pore_volume_cc
        if not np.isfinite(extra):
            flags.append(Flag("rate_bump", Severity.INFO, PHYSICS, f"Rate bump not assessable (stage {st.index})",
                              "Not enough post-breakthrough data before the rate increase to separate released "
                              "fluid from normal tail production.", t_start=st.t0, t_end=st.t1))
            continue
        ds = extra / info.pore_volume_cc
        disp_name = info.name_n if st.kind == "wetting" else info.name_w
        ev = {"rate_ratio": ratio_q, "dp_ratio": ratio_dp, "extra_cc": float(extra), "ds": float(ds)}
        msg_dp = (f"ΔP rose ×{ratio_dp:.2f} for a ×{ratio_q:.1f} rate increase; without capillary effects and at "
                  f"fixed saturation it would rise ×{ratio_q:.1f}.")
        if ds > cfg.bump_ds:
            flags.append(Flag("rate_bump", Severity.WARNING, PHYSICS, f"End effect confirmed by rate bump (stage {st.index})",
                              f"Raising the rate from {prev.rate_ccmin:.3g} to {st.rate_ccmin:.3g} cm3/min released "
                              f"{extra:.2f} cm3 of extra {disp_name} ({100 * ds:.1f}% of PV) in the first {win_pv:.2f} PV, "
                              f"beyond the previous stage's tail trend. That {disp_name} was held near the outlet by capillary forces: the "
                              f"end effect was present at {prev.rate_ccmin:.3g} cm3/min, and saturations from that "
                              f"stage are biased by about {ds:.3f}. " + msg_dp,
                              "Take residual saturation from the highest-rate stage; correct or history-match the "
                              "lower-rate data rather than using them directly.",
                              t_start=st.t0, t_end=st.t1, evidence=ev))
        else:
            flags.append(Flag("rate_bump", Severity.PASS, PHYSICS, f"Rate bump shows no end effect (stage {st.index})",
                              f"Raising the rate ×{ratio_q:.1f} produced no significant extra {disp_name} "
                              f"({extra:.2f} cm3). " + msg_dp, evidence=ev))
    return flags


def check_profiles(profiles, info, cfg, length_cm):
    """If in-situ saturation profiles exist, look at the outlet directly."""
    flags = []
    if profiles is None or len(profiles) == 0:
        return flags
    for label, g in profiles.groupby("label", sort=False):
        if label == "initial":
            continue
        x = g["x_cm"].to_numpy() / length_cm
        s = g["S_w"].to_numpy()
        mid = np.median(s[(x > 0.3) & (x < 0.7)])
        out = np.mean(s[x > 0.9])
        dev = out - mid
        affected = x[np.abs(s - mid) > 0.01]
        length = (1 - affected[affected > 0.5].min()) * length_cm if np.any(affected > 0.5) else 0.0
        if abs(dev) > cfg.profile_ds:
            flags.append(Flag("profile_end_effect", Severity.WARNING, PHYSICS, f"End effect visible in saturation profile ({label})",
                              f"In-situ saturation in the last 10% of the core averages {out:.3f} against "
                              f"{mid:.3f} in the middle ({dev:+.3f}); about {length:.1f} cm at the outlet is affected. "
                              "Averages over the whole core mix this zone with the true saturation.",
                              "Use mid-core saturation and internal-tap ΔP for steady-state relative permeability.",
                              evidence={"outlet_s": float(out), "mid_s": float(mid), "length_cm": float(length)}))
    return flags
