"""Module 5: report numbers must match known answers; the PDF is one page."""

import numpy as np
import pytest
from pypdf import PdfReader

from openscal.qc import run_qc, faults as F
from openscal.report import summarize, write_report, darcy_kr, recommendations
from openscal.simulator import presets


def test_darcy_kr_inverts_darcys_law():
    p = presets.waterflood_water_wet()
    from openscal import units
    q, mu, kr = 0.5, 1.0, 0.3
    dp = units.ccmin_to_m3s(q) * mu * 1e-3 * p.core.length_m / (p.core.perm_m2 * kr * p.core.area_m2) / 1e3
    assert darcy_kr(q, mu, dp, p.core) == pytest.approx(kr, rel=1e-12)


def test_summary_matches_simulator_truth(tmp_path):
    p = presets.waterflood_water_wet()
    r = p.simulator(n_cells=60).run(p.stages)
    lab = r.lab_record(every_min=0.5)
    qc = run_qc(lab, p.test_info())
    s = summarize(qc, p.test_info())
    truth_s = r.history.s_avg.iloc[-1]
    assert s.stages.iloc[-1]["S_w end (MB)"] == pytest.approx(truth_s, abs=2e-3)
    kv = {k: v for k, v, _ in s.key_results}
    assert float(kv["Residual oil S_or (MB)"]) == pytest.approx(1 - truth_s, abs=2e-3)
    path = tmp_path / "wf.pdf"
    write_report(str(path), qc, p.test_info())
    assert len(PdfReader(str(path)).pages) == 1


def test_recommendations_group_and_rank():
    p = presets.waterflood_water_wet(pv=3.0)
    r = p.simulator(n_cells=40).run(p.stages)
    lab = F.add_measurement_noise(r.lab_record(every_min=0.5), np.random.default_rng(0))
    bad, _ = F.leak(lab, 40.0, 0.02)
    bad, _ = F.dp_spikes(bad, np.random.default_rng(1), 3, 0.15)
    recs, more = recommendations(run_qc(bad, p.test_info()))
    assert recs[0].startswith("Pressure-test")          # the FAIL comes first
    assert any("transducer" in r for r in recs)
