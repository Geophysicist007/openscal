# OpenSCAL

**Open-source tools for checking and interpreting special core analysis (SCAL) data — from rock images to relative permeability.**

SCAL labs measure how oil, gas, CO₂ and brine flow through rock. The numbers they produce (relative permeability, capillary pressure, residual saturations) feed every reservoir model and every CO₂ storage estimate, but they are easy to get subtly wrong: capillary end effects, leaks, unstable pressures, and interpretation methods used outside their assumptions. OpenSCAL builds the tools to simulate a coreflood, check its data, interpret it and report on it, and tests every method on synthetic data with a known answer before trusting it on real data.

## Status

| Module | What it does | Status |
|---|---|---|
| 2. Coreflood simulator | 1D two-phase flow with capillary pressure and the outlet end effect; waterfloods, CO₂–brine drainage, steady-state and multi-rate tests | ✅ built, verified, benchmarked |
| 4. QA/QC engine | Integrity, volume balance (leaks vs dead volume), breakthrough, ΔP spikes/steps/frozen/drift, steady state, end-effect risk and rate-bump evidence — each with a plain-English reason | ✅ built and validated |
| 5. Automatic lab report | One-page PDF per test: status, summary, results with QC caveats, figure, findings, recommendations | ✅ built and validated |
| 6. Validation | Synthetic known-answer tests; SCA2016 simulator benchmark; CO₂–brine lab data | ✅ synthetic + benchmark · ⏳ lab data pending |
| 3. Relative permeability interpretation | JBN, Corey/LET fitting, history matching | planned (next) |
| 1. Digital rock | Micro-CT porosity, REV, pore network, absolute permeability vs lab values | planned |

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the plan and [`docs/data_schema.md`](docs/data_schema.md) for the shared data format.

## Headline results

| Test | Result |
|---|---|
| Simulator vs analytical (Buckley–Leverett, steady-state end-effect ODE) | mean saturation error ≤ 0.0074 and ≤ 0.0013 on 200 cells |
| Simulator vs SCA2016 published benchmark (Cases 1–4) | oil production within 0.25% of PV, mean saturation within 0.004, ΔP median error < 0.8% |
| QC false alarms | 0 in 80 fault-free noisy synthetic records; 0 on the 4 independent benchmark records |
| QC detection (9 fault types, 2–3 sizes, 330 runs) | leaks, spikes, gaps, dead volume, wrong PV: 100%; ΔP steps ≥ 5%: 100%; ΔP drift in unsteady-state floods: not detectable from the record alone (stated limit) |
| Rate-bump end-effect estimator vs counterfactual truth | within 6–22% (underestimates) wherever the release exceeds the 0.5%-of-PV threshold |
| Report numbers vs truth | saturations within 0.002; breakthrough within one logging interval |

![SCA2016 benchmark](results/figures/m6_sca2016_benchmark.png)

Full numbers: [`results/RESULTS.md`](results/RESULTS.md). Example reports: [`results/reports/`](results/reports/).

## Module 2 at a glance

The simulator solves incompressible, immiscible two-phase flow along a horizontal core:

$$\phi\,\frac{\partial S}{\partial t} + \frac{\partial}{\partial x}\Big[F_w(S)\,u + k\,\Lambda(S)\,\frac{\partial P_c}{\partial x}\Big] = 0$$

with a fixed-rate inlet and a `Pc = 0` outlet (the source of the capillary end effect). Numerics: cell-centred finite volumes, phase-potential upwinding solved exactly at each face, backward Euler, Newton–Raphson with a 3-colour finite-difference Jacobian, adaptive time steps.

**Verification** (all reproduced by `notebooks/02_coreflood_simulator.ipynb` and `pytest`):

| Test | Result |
|---|---|
| Single-phase Darcy | exact to round-off |
| Mass balance | error ~10⁻¹⁰ cm³ on 17–39 cm³ pore volumes |
| Buckley–Leverett (Pc = 0), 50 → 400 cells | mean saturation error 0.015 → 0.003, slope ≈ 0.8 (first-order scheme) |
| Steady-state end-effect profile vs independent ODE | mean error 0.0017 → 0.0003 (waterflood), 0.004 → 0.0007 (CO₂–brine) |
| Rate dependence | recovery approaches Buckley–Leverett as rate rises |

![Buckley–Leverett convergence](results/figures/m2_buckley_leverett_convergence.png)
![End effect vs ODE](results/figures/m2_end_effect_vs_ode.png)

**One finding worth knowing.** In the synthetic CO₂–brine flood (1.5 D sandstone, 5 cm³/min), the outlet end effect inflates the measured pressure drop so much that a naive end-point calculation gives a CO₂ relative permeability about **48 % below** the true value. Detecting and correcting this is what modules 3 and 4 are for.

![CO2-brine flood](results/figures/m2_co2_brine_summary.png)

## Quick start

```bash
git clone https://github.com/Geophysicist007/openscal.git
cd openscal
pip install -e ".[dev]"
pytest                        # 19 tests, ~10 s
jupyter notebook notebooks/   # 02 simulator, 04 QC, 05 report, 06 validation
```

```python
from openscal.simulator import presets
from openscal.qc import run_qc
from openscal.report import write_report

p = presets.co2_brine_drainage()
result = p.simulator(n_cells=100).run(p.stages)
record = result.lab_record(every_min=0.25)   # what a lab logger would hold
qc = run_qc(record, p.test_info("CO2-01"))   # QC findings in plain English
qc.print_summary()
write_report("CO2-01.pdf", qc, p.test_info("CO2-01"))   # one-page report
```

## Repository layout

```
openscal/
  core.py, units.py        core plug and fluid descriptions, unit conversions
  models/                  relative permeability (Corey, LET) and Pc (Brooks–Corey, Skjaeveland, table)
  simulator/               module 2: solver, face fluxes, analytical solutions, presets
  io/                      shared lab-data format; SCA2016 benchmark reader
  qc/                      module 4: checks, QC engine, fault injection, scoring
  report/                  module 5: metrics, recommendations, one-page PDF
  interpretation/ digital_rock/   modules 3 and 1 (planned)
notebooks/                 one teaching notebook per module, runs top to bottom
tests/                     verification tests with known answers
data/synthetic/            simulator output in the lab-data format
data/published/            external datasets with full citations (see its README)
results/                   figures, example reports, results summary
docs/                      roadmap and data format
```

## Limits

- Simulator: incompressible fluids, no CO₂ dissolution or mass transfer, no gravity, homogeneous 1D core, one Pc/kr curve per run, first-order accuracy (module 2 notebook, section 15).
- QC: thresholds are tuned on synthetic and benchmark records; real lab records will need retuning. Slow ΔP drift during unsteady-state floods cannot be seen from the record alone. The end-effect risk number under-weights low-saturation steady-state points (module 6, B3).
- Validation against raw laboratory time series is still missing; the CO₂–brine laboratory dataset is pending (`data/published/README.md`).

## References

Datasets: [`data/published/README.md`](data/published/README.md). Literature: listed at the end of each notebook.

## License

MIT
