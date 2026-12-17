# OpenSCAL roadmap

## Modules and what each one proves

Each module maps to a duty in the target role (Senior SCAL Scientist, Reservoir Recovery Unit). Where coverage is partial, the table says so.

| # | Module | Status | Role duty it demonstrates |
|---|--------|--------|---------------------------|
| 2 | Coreflood simulator | **Done, verified** | Coreflood simulation; waterflood / gasflood / CO2–brine displacement physics; designing lab methods (choose rate and core length so end effects stay small) |
| 4 | Data QA/QC engine | **Done, validated** | Measuring and quality-assuring lab data; identifying trends and anomalies |
| 3 | Relative permeability interpretation | Next | Recording and assessing results with technical software; relative permeability; coreflood simulation (history matching) |
| 5 | Automatic lab report | **Done, validated** | Reporting to stakeholders; recommending improvements to lab programmes |
| 1 | Digital rock | Planned | Quality-assuring lab data against an independent method (image-based porosity and permeability vs lab values) |
| 6 | Validation on published data | **Synthetic + SCA2016 benchmark done; CO₂–brine lab data pending** | Credibility: every method is tested on synthetic data with a known answer first, then on published measurements |

**EOR coverage is partial by design.** The simulator handles the immiscible displacements that underpin EOR screening (waterflood, gas/CO2 injection). Chemical or low-salinity EOR would enter as changed relative permeability, viscosity or Pc curves; modelling the chemistry itself is out of scope.

## Build order

2 → 4 → 3 → 5 → 1, with 6 (validation) run as each module lands.

- **2 and 4 first** because they need no downloads: module 2 produces synthetic tests with known answers, module 4 learns to find faults in them.
- **3 next** because it needs both: clean synthetic data to prove the methods, and QC flags to know which data to trust.
- **5** packages 2–4 into the deliverable a lab actually sends a project team.
- **1** is independent of the flow modules and needs external micro-CT data, so it comes last.

## Shared conventions

- `S` is always the **wetting-phase** saturation (brine). Non-wetting = oil, gas or CO2.
- SI units inside the code; lab units (cm, mD, cP, cm³/min, kPa) at the edges, converted only in `openscal/units.py`.
- Every module reads and writes the lab-record format in `docs/data_schema.md`.
- Every result in the README comes from a notebook that runs top to bottom.
