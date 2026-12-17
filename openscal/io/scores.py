"""Reader for SCORES benchmark files (the SCA2016-006 simulator comparison).

Each file holds the full input of one benchmark case (core, kr and Pc
tables, fluids, injection schedule) followed by the reference results.
This reader returns OpenSCAL objects so the same case can be run in the
module 2 simulator and compared line by line.
"""

import csv
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core import Core, Fluids
from ..models import TabularRelPerm, TabularPc
from ..simulator import Stage


@dataclass
class ScoresCase:
    name: str
    experiment: str
    core: Core
    fluids: Fluids
    relperm: TabularRelPerm
    pc: TabularPc
    s_init: float
    stages: list
    schedule: pd.DataFrame
    results: pd.DataFrame


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _table(rows, i, ncol):
    out = []
    i += 1
    while i < len(rows) and rows[i] and _num(rows[i][0]) is not None:
        vals = [_num(v) for v in rows[i][:ncol]]
        if any(v is None for v in vals):
            break
        out.append(vals)
        i += 1
    return np.array(out), i


def read_scores(path, name=None):
    with open(path, newline="") as fh:
        rows = [[c.strip() for c in r] for r in csv.reader(fh)]
    info = {}
    i = 0
    tables = {}
    while i < len(rows):
        r = rows[i]
        key = r[0] if r else ""
        if key.startswith("Input used in your"):
            info["experiment"] = key.split("your ")[1].split(" experiment")[0]
        if key == "Core_length":
            info["L"], info["D"] = float(r[1]), float(r[4])
        elif key == "Porosity":
            info["phi"], info["k"] = float(r[1]), float(r[4])
        elif key == "Swi":
            info["swi"] = float(r[1])
        elif key == "Sw" and len(r) > 1 and r[1] in ("krw", "kro", "Pc"):
            tables[r[1]], i = _table(rows, i, 2)
            continue
        elif key == "Water_visc":
            info["mu_w"], info["mu_o"] = float(r[1]), float(r[4])
        elif key.startswith("time(HOUR)"):
            ncol = 3 if "water flowrate" in ",".join(r) else 2
            tables["schedule"], i = _table(rows, i, ncol)
            continue
        elif key == "T_end":
            info["t_end_h"] = float(r[1])
        elif len(r) > 2 and r[1] == "Time" and r[2] == "Meansat":
            header = [c for c in r[1:] if c]
            data = []
            j = i + 2
            while j < len(rows) and rows[j] and _num(rows[j][1]) is not None:
                data.append([_num(v) for v in rows[j][1:1 + len(header)]])
                j += 1
            info["results"] = pd.DataFrame(data, columns=header)
            break
        i += 1

    core = Core(info["L"], info["D"], info["phi"], info["k"], name="SCA2016 benchmark core")
    fluids = Fluids(info["mu_w"], info["mu_o"], "water", "oil")
    kr = TabularRelPerm(tables["krw"][:, 0], tables["krw"][:, 1], tables["kro"][:, 0], tables["kro"][:, 1])
    pc = TabularPc(tuple(tables["Pc"][:, 0]), tuple(tables["Pc"][:, 1] * 100.0))   # bar -> kPa

    sch = tables["schedule"]
    t_edges = list(sch[:, 0]) + [info["t_end_h"]]
    stages = []
    for k in range(len(sch)):
        if sch.shape[1] == 3:
            qw, qo = sch[k, 1], sch[k, 2]
        else:
            qw, qo = sch[k, 1], 0.0
        q = (qw + qo) / 60.0                       # cm3/h -> cm3/min
        stages.append(Stage(rate_ccmin=q, f_w=qw / (qw + qo), duration_min=60.0 * (t_edges[k + 1] - t_edges[k]),
                            label=f"qw={qw:g}, qo={qo:g} cm3/h"))
    cols = ["t_h", "qw_cch", "qo_cch"] if sch.shape[1] == 3 else ["t_h", "q_cch"]
    res = info["results"].rename(columns=str.strip)
    res["time_min"] = res["Time"] / 60.0
    return ScoresCase(name=name or path, experiment=info.get("experiment", ""), core=core, fluids=fluids,
                      relperm=kr, pc=pc, s_init=info["swi"], stages=stages,
                      schedule=pd.DataFrame(sch, columns=cols), results=res)


def to_lab_record(case, every_min=1.0):
    """The benchmark's reference results in the OpenSCAL lab-record format,
    resampled onto a regular clock as a lab data logger would record them
    (the reference file is written at the simulator's uneven time steps)."""
    r = case.results
    pv = case.core.pore_volume_cc
    t_src = np.concatenate([[0.0], r["time_min"].to_numpy()])

    def col(name, scale=1.0):
        return np.concatenate([[0.0], r[name].to_numpy() * scale])

    edges = np.concatenate([[0.0], np.cumsum([s.duration_min for s in case.stages])])
    t = np.arange(0.0, t_src[-1] + 1e-9, every_min)
    stage = np.clip(np.searchsorted(edges, t, side="left") - 1, 0, len(case.stages) - 1)
    # cumulative volume from each pump (rates in the file are per time step)
    dt_src = np.diff(t_src)
    cum_w = np.concatenate([[0.0], np.cumsum(r["qwat_inj"].to_numpy() * 60.0 * dt_src)])
    cum_n = np.concatenate([[0.0], np.cumsum(r["qoil_inj"].to_numpy() * 60.0 * dt_src)])
    dt_new = np.maximum(np.diff(t, prepend=-1.0), 1e-12)
    q_w = np.diff(np.interp(t, t_src, cum_w), prepend=0.0) / dt_new
    q_n = np.diff(np.interp(t, t_src, cum_n), prepend=0.0) / dt_new
    q_w[0] = q_n[0] = 0.0
    dp = np.interp(t, t_src[1:], r["Dp"].to_numpy() * 100.0)
    dp[0] = 0.0
    lab = pd.DataFrame({
        "time_min": t,
        "pv_injected": np.interp(t, t_src, col("Nliq_inj")) / pv,
        "stage": stage,
        "q_w_inj_ccmin": q_w,
        "q_n_inj_ccmin": q_n,
        "cum_w_prod_cc": np.interp(t, t_src, col("Nwat_prod")),
        "cum_n_prod_cc": np.interp(t, t_src, col("Noil_prod")),
        "dp_kpa": dp,
    })
    return lab


def test_info(case):
    from ..qc import TestInfo
    from ..models import capillary_scale_kpa
    return TestInfo(name=case.name, core=case.core, mu_w_cp=case.fluids.mu_w_cp, mu_n_cp=case.fluids.mu_n_cp,
                    s_init=case.s_init, pc_ref_kpa=capillary_scale_kpa(case.pc, case.relperm),
                    pc_ref_source="median |Pc| of the benchmark curve",
                    name_w="water", name_n="oil", vol_resolution_cc=0.01, dp_resolution_kpa=0.001)
