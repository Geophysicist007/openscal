"""Results a lab reports for a coreflood, computed from the QC'd record.

Only what follows directly from the measurements is computed here:
breakthrough, recovery, material-balance saturations, end-point and
steady-state relative permeability by Darcy's law. Curve fitting and
history matching (module 3) build on these.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from .. import units
from ..qc.flags import Severity


@dataclass
class TestSummary:
    name: str
    test_type: str
    stages: pd.DataFrame
    key_results: list            # (label, value, note)
    kr_points: pd.DataFrame
    summary_text: str
    caveats: dict = field(default_factory=dict)


def darcy_kr(q_ccmin, mu_cp, dp_kpa, core):
    """kr = q mu L / (k A dP), the steady-state Darcy relation."""
    if dp_kpa <= 0:
        return np.nan
    q = units.ccmin_to_m3s(q_ccmin)
    return q * units.cp_to_pas(mu_cp) * core.length_m / (core.perm_m2 * core.area_m2 * units.kpa_to_pa(dp_kpa))


def _flag_lookup(qc):
    by_stage = {}
    for f in qc.flags:
        # moderate end-effect risk (INFO) still deserves a caveat on numbers
        if f.severity < Severity.WARNING and not (f.check == "end_effect_risk" and f.severity == Severity.INFO
                                                  and "stages" in f.evidence):
            continue
        if "stages" in f.evidence:
            for k in f.evidence["stages"]:
                by_stage.setdefault(k, []).append(f)
            continue
        stage = None
        if f.t_start is not None and qc.derived is not None:
            for st in qc.derived.stages:
                if st.t0 <= f.t_start <= st.t1:
                    stage = st.index
        by_stage.setdefault(stage, []).append(f)
    return by_stage


def _stage_note(flags, stage, leak_start):
    notes = []
    for f in flags.get(stage, []) + flags.get(None, []):
        if f.check in ("end_effect_risk", "rate_bump") and f.severity >= Severity.WARNING:
            notes = [n for n in notes if n != "possible end effect"]
            if "end effect" not in notes:
                notes.append("end effect")
        elif f.check == "end_effect_risk" and "end effect" not in notes and "possible end effect" not in notes:
            notes.append("possible end effect")
        if f.check == "steady_state" and f.t_start is not None:
            notes.append("not steady")
        if f.check in ("pressure_drift", "pressure_step", "stuck_pressure") and "ΔP suspect" not in notes:
            notes.append("ΔP suspect")
    return notes


def summarize(qc, info):
    d = qc.derived
    PV = info.pore_volume_cc
    core = info.core
    flags = _flag_lookup(qc)
    leak = next((f for f in qc.flags if f.check == "mass_balance" and f.severity >= Severity.WARNING
                 and "leak_rate_ccmin" in f.evidence), None)
    leak_start = leak.evidence["start_min"] if leak else None

    kinds = [st.kind for st in d.stages]
    if all(k == "co-injection" for k in kinds[:-1]) and "co-injection" in kinds:
        test_type = "Steady-state relative permeability"
    elif len(d.stages) > 1 and len(set(round(st.f_w, 2) for st in d.stages)) == 1:
        test_type = "Unsteady-state flood with rate bumps"
    elif "co-injection" in kinds:
        test_type = "Mixed steady/unsteady-state test"
    else:
        test_type = "Unsteady-state flood"

    rows, kr_rows = [], []
    for st in d.stages:
        r = d.stage_rows(st.index)
        last = r[-max(3, len(r) // 20):]
        b = r[-1]
        dp_end = float(np.median(d.dp[last]))
        win = d.window_by_pv(st.index, min(0.3, 0.5 * st.pv))
        dw = d.cum_w_prod[win[-1]] - d.cum_w_prod[win[0]]
        dn = d.cum_n_prod[win[-1]] - d.cum_n_prod[win[0]]
        f_out = dw / (dw + dn) if dw + dn > 0 else np.nan
        notes = _stage_note(flags, st.index, leak_start)
        if leak_start is not None and st.t1 > leak_start:
            notes.append("after leak")
        qw, qn = st.rate_ccmin * st.f_w, st.rate_ccmin * (1 - st.f_w)
        s_end = float(d.s_mb[b])
        row = {"stage": st.index, "rate (cm3/min)": st.rate_ccmin, "f_w injected": st.f_w,
               "PV in stage": st.pv, "ΔP end (kPa)": dp_end, "S_w end (MB)": s_end,
               "f_w produced": f_out, "QC": ", ".join(notes) or "ok"}
        rows.append(row)
        # relative permeability from Darcy at the end of the stage
        if st.kind == "co-injection":
            kr_rows.append({"stage": st.index, "S_w": s_end, "kr_w": darcy_kr(qw, info.mu_w_cp, dp_end, core),
                            "kr_n": darcy_kr(qn, info.mu_n_cp, dp_end, core), "method": "steady-state Darcy",
                            "QC": row["QC"]})
        else:
            # injected phase only: an end-point if the outflow is (almost) all injected fluid
            inj_cut = f_out if st.kind == "wetting" else 1 - f_out
            if np.isfinite(inj_cut) and inj_cut > 0.98:
                kr_end = darcy_kr(st.rate_ccmin, info.mu_w_cp if st.kind == "wetting" else info.mu_n_cp,
                                  dp_end, core)
                kr_rows.append({"stage": st.index, "S_w": s_end,
                                "kr_w": kr_end if st.kind == "wetting" else np.nan,
                                "kr_n": kr_end if st.kind != "wetting" else np.nan,
                                "method": "end point (Darcy)", "QC": row["QC"]})
    stages = pd.DataFrame(rows)
    kr_points = pd.DataFrame(kr_rows)

    # key results
    key = []
    key.append(("Pore volume", f"{PV:.2f} cm³", ""))
    key.append(("Initial S_w", f"{info.s_init:.3f}", ""))
    bt = next((e for e in qc.events if e.get("found") and not e.get("co_injection")), None)
    st0 = d.stages[0]
    if bt:
        key.append(("Breakthrough", f"{bt['pv']:.3f} PV ({bt['t']:.0f} min)", ""))
    if st0.kind in ("wetting", "non-wetting"):
        disp = d.cum_n_prod if st0.kind == "wetting" else d.cum_w_prod
        in_place = PV * ((1 - info.s_init) if st0.kind == "wetting" else info.s_init)
        disp_name = info.name_n if st0.kind == "wetting" else info.name_w
        if bt:
            key.append((f"{disp_name[:1].upper() + disp_name[1:]} recovered at BT", f"{100 * disp[bt['row']] / in_place:.1f}%", ""))
        key.append((f"{disp_name[:1].upper() + disp_name[1:]} recovered at end", f"{100 * disp[-1] / in_place:.1f}%",
                    "after leak" if leak else ""))
        s_end = float(d.s_mb[-1])
        label = "Residual oil S_or (MB)" if st0.kind == "wetting" else "Remaining brine S_w (MB)"
        val = 1 - s_end if st0.kind == "wetting" else s_end
        note = stages.iloc[-1]["QC"]
        key.append((label, f"{val:.3f}", "" if note == "ok" else note))
        ep = kr_points[kr_points.method.str.startswith("end point")] if len(kr_points) else kr_points
        if len(ep):
            e = ep.iloc[-1]
            krv = e.kr_w if st0.kind == "wetting" else e.kr_n
            ph = "k_rw" if st0.kind == "wetting" else "k_rn"
            key.append((f"End-point {ph} (Darcy)", f"{krv:.3f}", "" if e.QC == "ok" else e.QC))
    else:
        n_ok = int((kr_points.QC == "ok").sum()) if len(kr_points) else 0
        key.append(("Steady-state points", f"{len(kr_points)} ({n_ok} without QC caveats)", ""))
    key.append(("Final ΔP", f"{d.dp[-1]:.2f} kPa", ""))

    summary_text = _write_summary(qc, info, test_type, d, key, stages, bt)
    return TestSummary(name=qc.name, test_type=test_type, stages=stages, key_results=key,
                       kr_points=kr_points, summary_text=summary_text)


def _write_summary(qc, info, test_type, d, key, stages, bt):
    PV = info.pore_volume_cc
    st0 = d.stages[0]
    total_pv = d.pv[-1]
    rates = sorted(set(round(s.rate_ccmin, 3) for s in d.stages))
    rate_txt = (f"{rates[0]:.3g} cm³/min" if len(rates) == 1 else
                f"{rates[0]:.3g}–{rates[-1]:.3g} cm³/min in {len(d.stages)} stages")
    s = [f"{test_type} on {info.core.name} ({info.core.length_cm:g} cm × {info.core.diameter_cm:g} cm, "
         f"φ = {info.core.porosity:.3f}, k = {info.core.perm_md:g} mD), {info.name_n}/{info.name_w}, "
         f"{total_pv:.1f} PV injected at {rate_txt}."]
    kv = {k: v for k, v, _ in key}
    if st0.kind == "wetting":
        if bt:
            s.append(f"{info.name_w[:1].upper() + info.name_w[1:]} broke through at {bt['pv']:.2f} PV.")
        s.append(f"Oil recovery at the end of the test was {kv.get('Oil recovered at end', '–')} of OOIP, "
                 f"leaving S_or ≈ {kv.get('Residual oil S_or (MB)', '–')} by material balance.")
    elif st0.kind == "non-wetting":
        if bt:
            s.append(f"{info.name_n} broke through at {bt['pv']:.2f} PV.")
        s.append(f"{kv.get('Brine recovered at end', '–')} of the brine was displaced, leaving "
                 f"S_w ≈ {kv.get('Remaining brine S_w (MB)', '–')}.")
    else:
        s.append(f"{len(stages)} fractional-flow steps were recorded; relative permeability was computed "
                 "at the end of each by Darcy's law.")
    worst = qc.worst
    n_w = len([f for f in qc.findings(Severity.WARNING)])
    if worst >= Severity.FAIL:
        s.append(f"Data quality: not usable as recorded ({n_w} issue(s), see QC findings).")
    elif worst >= Severity.WARNING:
        s.append(f"Data quality: usable with caveats ({n_w} issue(s) to address before the results are final).")
    elif any(f.check == "end_effect_risk" and f.severity == Severity.INFO for f in qc.flags):
        s.append("Data quality: no equipment or record problems found; a moderate capillary end effect may "
                 "bias the results marked in the tables.")
    else:
        s.append("Data quality: all checks passed.")
    return " ".join(s)
