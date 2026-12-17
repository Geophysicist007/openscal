"""Turn QC findings into a short, prioritised list of actions.

A project team does not want twelve flags; it wants to know what to do
next. Several flags often point at the same action (a step and a drift
in ΔP both mean 'check the transducer'), so actions are grouped, ranked
by the worst finding behind them, and kept to a handful.
"""

from ..qc.flags import Severity

# finding -> (action group, action text). The text is written as a lab
# would write it to a project team.
ACTIONS = {
    "mass_balance": ("leak", "Pressure-test lines, fittings and separator, then recompute material-balance "
                             "saturations; discard results after the leak started or repeat the test."),
    "dead_volume": ("dead_volume", "Measure the outlet dead volume and shift production data by it before "
                                   "breakthrough or JBN analysis."),
    "reading_backwards": ("readings", "Correct the separator readings flagged in the QC log from the raw "
                                      "photos or sheets."),
    "reading_glitch": ("readings", "Correct the separator readings flagged in the QC log from the raw "
                                   "photos or sheets."),
    "pv_consistency": ("pv", "Recompute PV injected with the measured pore volume and re-issue the plots."),
    "saturation_bounds": ("pv", "Re-check initial saturation and pore volume; material-balance saturations are "
                                "outside 0–1."),
    "logging_gap": ("logger", "Fix the data logger and do not interpolate results across the gap."),
    "pressure_spikes": ("transducer", "Bleed the ΔP transducer lines and exclude the spike samples listed in "
                                      "the QC log."),
    "pressure_step": ("transducer", "Check the lab notebook and transducer zero around the ΔP level shift; "
                                    "re-zero before further use."),
    "stuck_pressure": ("transducer", "Check the logger channel and transducer range; treat the frozen window "
                                     "as missing."),
    "pressure_drift": ("transducer", "Do a post-test zero check and compare permeability before/after the "
                                     "test to separate transducer drift from rock damage."),
    "negative_dp": ("transducer", "Check transducer port connections and zero offset."),
    "time_order": ("logger", "Re-export the data log; time stamps are out of order."),
    "steady_state": ("steady", "Extend the flagged steady-state stages until outflow fractions match "
                               "injection (±2%) and ΔP is flat for at least 1 PV."),
    "end_effect_risk": ("end_effect", "Reduce the capillary end effect before reporting ΔP-based relative "
                                      "permeability: add a high-rate bump, use internal pressure taps / in-situ "
                                      "saturation, or history-match with Pc included."),
    "rate_bump": ("end_effect", "Report residual saturation from the highest-rate stage and history-match the "
                                "lower-rate data with Pc included."),
    "profile_end_effect": ("end_effect", "Use mid-core saturation and internal-tap ΔP for relative permeability."),
    "breakthrough": ("breakthrough", "Investigate the breakthrough anomaly (sleeve bypass, fractures, or volume "
                                     "records) before interpreting."),
}


# Used when several different checks fall in the same group.
GROUP_TEXT = {
    "transducer": "Service the ΔP transducer before relying on ΔP: bleed the lines, check its zero and the lab "
                  "notebook around the flagged times, and exclude the flagged samples listed in the QC log.",
    "end_effect": "Reduce or correct the capillary end effect: take residual saturation from the highest-rate "
                  "stage, and report ΔP-based relative permeability only after history matching with Pc "
                  "included (or from internal-tap ΔP and in-situ saturation).",
}


def recommendations(qc, max_items=4):
    groups = {}
    for f in qc.findings(Severity.WARNING):
        group, text = ACTIONS.get(f.check, (f.check, f.recommendation))
        g = groups.setdefault(group, {"severity": f.severity, "text": text, "checks": set()})
        g["severity"] = max(g["severity"], f.severity)
        g["checks"].add(f.check)
    for name, g in groups.items():
        if len(g["checks"]) > 1 and name in GROUP_TEXT:
            g["text"] = GROUP_TEXT[name]
    ranked = sorted(groups.values(), key=lambda g: -int(g["severity"]))
    items = [g["text"] for g in ranked[:max_items]]
    if not items:
        items = ["No corrective action needed. Archive the raw data with this report."]
    return items, max(0, len(ranked) - max_items)
