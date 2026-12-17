# Results summary

## Module 2 — coreflood simulator (verification)

| Check | Waterflood (water-wet, 200 mD) | CO2–brine drainage (1.5 D) |
|---|---|---|
| Mass balance error | ~3e-10 cm3 (PV 17.2 cm3) | ~2e-10 cm3 (PV 39.1 cm3) |
| Buckley–Leverett mean error, N = 50 / 100 / 200 / 400 | 0.0148 / 0.0087 / 0.0051 / 0.0029 | 0.0202 / 0.0123 / 0.0074 / 0.0043 |
| Breakthrough (N = 400 vs exact) | 0.399 vs 0.402 PV | 0.373 vs 0.378 PV |
| Steady-state end-effect profile vs ODE, mean error N = 50 → 400 | 0.0017 → 0.0003 | 0.0039 → 0.0007 |

Findings from the synthetic experiments:

- Waterflood at 0.5 cm3/min: capillary diffusion makes the first brine arrive a few percent earlier than Buckley–Leverett,
  while the outlet end effect slows the later water-cut rise and leaves oil held near the outlet
  (recovery at 5 PV: 0.595 vs 0.603 of OOIP).
- A pressure spike of ~1.3 kPa at waterflood breakthrough is a real capillary signature (grid-independent),
  not a sensor fault.
- CO2–brine at 5 cm3/min: the end effect dominates the measured pressure drop; a naive end-point CO2
  relative permeability is ~48 % too low.

Numbers are produced by `notebooks/02_coreflood_simulator.ipynb`.

Note (module 5/6 update): the lab-record pressure `dp_kpa` is now the pressure a transducer outside the core reads
(the higher of the two phase pressures at the inlet face; Pc = 0 outside the rock). This matches the published
SCA2016 benchmark definition. Unsteady-state results above are unchanged; steady-state ΔP values are higher than in the
first version because the oil-phase inlet pressure sets the line pressure at low brine fractions.

## Module 4 — QA/QC engine (validated in notebook 06)

| Check | Result |
|---|---|
| False alarms, fault-free noisy records (4 test types × 20 noise seeds) | 0 / 80 |
| False alarms, independent SCA2016 benchmark records (4) | 0 |
| Leak 1–4% of injection rate | 100% detected, start located within ~2 min |
| ΔP spikes ±5–20% | 100% |
| ΔP level shift 3% / ≥5% of reading | 40–60% / 100% |
| ΔP frozen ≥10 samples | 100% (9-sample case missed) |
| Logging gap, wrong pore volume, dead volume | 100% |
| Separator misread 0.2 / 0.5 cm³ | 67% / 100% (missed when smaller than the volume produced between readings) |
| ΔP drift 3–5%/h | 100% in steady-state tests; **0% in single-rate unsteady-state floods** (not separable from the decaying tail without a model) |
| Overall | 84% of 330 faulty runs detected, 0 unrelated alarms |

End-effect risk thresholds (N = median |Pc| / ΔP; low < 0.05 < moderate < 0.2 < high), calibrated by simulation:
CO2–brine end-point kr bias −3% at N≈0.04, −9% at 0.12, −25% at 0.30, −48% at 0.56. Water-wet waterflood: kr bias
< 0.2% at all N, but end-point saturation error 0.005 at N≈0.17 and 0.025 at N≈1.5.

Rate-bump estimator vs counterfactual simulation (released fluid in the first 0.5 PV after the bump):
synthetic CO2 1.65 vs 1.75 cm³ (−6%); SCA2016 Case 3 bumps −22%, −7%, −13% (detected), −12% (below threshold, correctly not flagged).

## Module 5 — report numbers vs truth

| Quantity | Error |
|---|---|
| Material-balance end saturation | ≤ 0.0003 (USS), ≤ 0.002 (steady-state stages) |
| Breakthrough | within one logging interval (0.009 PV waterflood, 0.019 PV CO2) |
| End-point kr, waterflood | −0.2% |
| End-point kr, CO2 drainage | −48% — flagged `[end effect]` in the report |
| Steady-state Darcy kr (synthetic) | kr_o within 3%; kr_w 4–25% low, worst at lowest brine fraction; flagged `possible end effect` |

## Module 6 — published benchmark (SCA2016-006, Cases 1–4)

| Case | max oil error (% PV) | max mean-S_w error | ΔP median / 90th pct error |
|---|---|---|---|
| 1 (SS, strong Pc) | 0.16 | 0.0028 | 0.16% / 0.18% |
| 2 (SS, weaker Pc) | 0.25 | 0.0039 | 0.15% / 0.18% |
| 3 (USS, strong Pc, 4 bumps) | 0.12 | 0.0022 | 0.32% / 0.63% |
| 4 (USS, no Pc) | 0.18 | 0.0030 | 0.79% / 1.2% |

Steady-state Darcy kr from the benchmark records vs the benchmark's true curves: Case 1 kr_w −61% / −26% at the two
lowest brine saturations, Case 2 worst −24%; kr_o within ~5%.

Pending: CO2–brine laboratory data (Reynolds & Krevor 2015), see data/published/README.md.

Numbers are produced by `notebooks/04_qa_qc_engine.ipynb`, `05_lab_report.ipynb` and `06_validation.ipynb`.
