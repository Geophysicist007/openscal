# Published datasets used for validation (module 6)

Each dataset is listed with its full citation, the exact files used, where they came from, and the licence.

---

## 1. SCA2016 SCAL simulator benchmark — `sca2016_benchmark/`

**What it is.** Five benchmark cases (two steady-state, two unsteady-state, one centrifuge) defined for a comparison of SCAL simulators, with full inputs (core, relative permeability and capillary pressure tables, fluids, injection schedule) and the reference solution computed with the SCORES simulator (DuMuX engine). OpenSCAL uses Cases 1–4 to validate the module 2 simulator and to run the module 4 QC engine and module 5 report on records it did not produce.

**Benchmark definition (cite this):**
Lenormand, R., Lorentzen, K., Maas, J. G., & Ruth, D. (2016). *Comparison of four numerical simulators for SCAL experiments.* Paper SCA2016-006, International Symposium of the Society of Core Analysts, Snowmass, Colorado, USA, 21–26 August 2016. https://www.jgmaas.com/SCA/2016/SCA2016-006.pdf

**Reference results:** SCORES results for Cases 1–5, J. G. Maas (simulated with DuMuX, June 2016), published at https://jgmaas.com/.

**Files used (copied unchanged):** `Case_1_SCA_SCORES.csv` … `Case_5_SCA_SCORES.csv`, as distributed in the Core2Relperm repository, `python/scores_benchmark_data/`, commit `d43632d270614b1638cace7b94c51bd57d5ee8c5` (9 Oct 2026): https://github.com/sede-open/Core2Relperm. Licence: MIT, © Shell Global Solutions International B.V. (see `LICENSE_Core2Relperm.txt`). Core2Relperm asks users to cite:

- Berg, S., Dijk, H., Unsal, E., Hofmann, R., Zhao, B., & Ahuja, V. (2024). Simultaneous determination of relative permeability and capillary pressure from an unsteady-state core flooding experiment? *Computers and Geotechnics*, 168, 106091.
- Berg, S., Unsal, E., & Dijk, H. (2021). Non-uniqueness and uncertainty quantification of relative permeability measurements by inverse modelling. *Computers and Geotechnics*, 132, 103964.
- Berg, S., Unsal, E., & Dijk, H. (2021). Sensitivity and uncertainty analysis for parameterization of multi phase flow models. *Transport in Porous Media*, 140(1), 27–57.

**Read with:** `openscal.io.scores.read_scores()`; convert to the OpenSCAL lab-record format with `to_lab_record()`.

**Note.** This is a *code-to-code* benchmark: the reference is another simulator, not a laboratory. It validates the simulator's numerics and the QC/report logic on independent data, not the physics against nature.

---

## 2. CO₂–brine steady-state relative permeability, Bentheimer sandstone — `reynolds_krevor_2015/` (pending)

**Citation:**
Reynolds, C. A., & Krevor, S. (2015). Characterizing flow behavior for gas injection: Relative permeability of CO₂-brine and N₂-water in heterogeneous rocks. *Water Resources Research*, 51(12), 9464–9489. https://doi.org/10.1002/2015WR018046 — open access, CC-BY.

**What will be used:** Table 2 (experimental conditions and fluid properties) and Tables 3–6 (steady-state points: fractional flow or total rate, saturation, relative permeabilities, ΔP), with the core description in the text.

**Status: pending.** The publisher's site cannot be reached from the build environment. Download the published PDF from https://spiral.imperial.ac.uk/bitstream/10044/1/28023/9/Reynolds_et_al-Water_Resources_Research.pdf and place it in `reynolds_krevor_2015/`. Its tables are then transcribed (and checked) into two CSV files, which section B4 of `notebooks/06_validation.ipynb` reads:

- `conditions.csv` — one row per experiment: `experiment, nw_phase, T_C, P_MPa, salinity_molkg, ift_mN_m, mu_nw_uPas, mu_w_uPas, q_total_mlmin, length_m`
- `points.csv` — one row per steady-state point: `experiment, f_nw, q_total_mlmin, sw, kr_nw, kr_w, dp_kpa`

Core properties used with them (from the paper's text): Bentheimer sandstone, diameter 0.038 m, porosity 0.222, brine permeability ≈ 1.8 D (to be confirmed against the PDF).
