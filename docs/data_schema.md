# Lab-data format

One coreflood test is stored as up to four files sharing a name, e.g. `waterflood_ww_*`.

## `<name>_lab.csv` — what a lab can measure

One row per logged time. Defined in code in `openscal/io/schema.py`.

| Column | Unit | Meaning |
|---|---|---|
| `time_min` | min | time since injection started |
| `pv_injected` | PV | cumulative volume injected ÷ pore volume |
| `stage` | – | index of the injection stage (each rate or fraction step) |
| `q_w_inj_ccmin` | cm³/min | brine (wetting phase) pump rate |
| `q_n_inj_ccmin` | cm³/min | oil / gas / CO2 (non-wetting) pump rate |
| `cum_w_prod_cc` | cm³ | cumulative brine produced (separator reading) |
| `cum_n_prod_cc` | cm³ | cumulative oil / gas / CO2 produced |
| `dp_kpa` | kPa | inlet-line minus outlet pressure, as a transducer outside the core reads it |

## `<name>_truth.csv` — what only the simulator knows

All `_lab` columns logged at every time step, plus produced rates, both phase pressure drops (`dp_w_kpa`, `dp_n_kpa`), average saturation `s_avg` and the saturations of the inlet and outlet cells. Used to grade interpretation and QC methods; never used as input to them.

## `<name>_profiles.csv` — saturation and pressure along the core

Long format: `label, pv_injected, x_cm, S_w, Pw_kpa, Pn_kpa, Pc_kpa`, one block per snapshot. Comparable to in-situ saturation monitoring (X-ray / CT) in a real lab.

## `<name>_meta.json` — test description

Core dimensions, porosity, permeability, viscosities, the relative permeability and capillary pressure models with their parameters, the injection schedule and solver statistics. Enough to reproduce the run exactly.

## Sign conventions

- Positive rates mean flow into the core (injection) or out of it (production).
- `Pc = P_nonwetting − P_wetting`.
- The outlet pressure is the reference (0 kPa).
