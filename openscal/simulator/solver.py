"""1D two-phase coreflood simulator (module 2).

Physics
-------
Incompressible, immiscible two-phase flow along a horizontal,
homogeneous core. Gravity, compressibility and mass transfer between
phases are neglected.

    phi dS/dt + d(u_w)/dx = 0            (wetting-phase mass balance)
    u_w + u_n = u(t)                     (total velocity, set by the pump)

with Darcy's law for each phase and Pc = Pn - Pw.

Boundary conditions
-------------------
Inlet  (x = 0): the pump injects a known mix, u_w = f_w * u.
Outlet (x = L): outside the rock there are no pores, so both phases
                share one pressure: Pc = 0 just outside the outlet face.
                Fluids may leave the core but not flow back in.
The outlet condition is what produces the capillary end effect.

Numerics
--------
Cell-centred finite volumes, phase-potential upwinding (flux.py),
fully implicit (backward Euler) time stepping, Newton-Raphson on the
cell saturations with a finite-difference Jacobian built with a
3-colour trick, and an adaptive time step.
"""

from dataclasses import dataclass, field, asdict
import json
import os

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

from ..core import Core, Fluids
from ..models.relperm import RelPerm
from ..models.capillary import CapillaryPressure
from .. import units
from ..io import schema
from .flux import solve_face_gradient


@dataclass
class Stage:
    """One period of constant injection.

    rate_ccmin   : total injection rate (cm^3/min)
    f_w          : fraction of the injected stream that is the wetting
                   phase: 1 = waterflood/brine, 0 = oil/gas/CO2 only,
                   in between = co-injection (steady-state tests)
    duration_pv  : stage length in pore volumes injected at this rate
    duration_min : alternatively, stage length in minutes
    until_steady : end the stage early once steady state is reached
    ss_tol       : steady-state tolerance (saturation change per PV and
                   relative mismatch between injected and produced
                   wetting-phase rate)
    hold_pv      : keep injecting this many PV after steady state is
                   reached, as a lab would, so the plateau is recorded
    """
    rate_ccmin: float
    f_w: float
    duration_pv: float = None
    duration_min: float = None
    until_steady: bool = False
    ss_tol: float = 1e-4
    hold_pv: float = 0.0
    label: str = ""

    def __post_init__(self):
        if not (0.0 <= self.f_w <= 1.0):
            raise ValueError("f_w must be between 0 and 1")
        if self.rate_ccmin <= 0:
            raise ValueError("rate must be positive (injection only)")
        if (self.duration_pv is None) == (self.duration_min is None):
            raise ValueError("give exactly one of duration_pv or duration_min")


class ConvergenceError(RuntimeError):
    pass


class CorefloodSimulator:
    def __init__(self, core: Core, fluids: Fluids, relperm: RelPerm,
                 pc: CapillaryPressure, n_cells: int = 100, s_init=None,
                 ds_target: float = 0.02, dt_max_pv: float = 0.02,
                 newton_tol: float = 1e-10, max_newton: int = 25):
        self.core = core
        self.fluids = fluids
        self.relperm = relperm
        self.pc_model = pc
        self.N = int(n_cells)
        self.dx = core.length_m / self.N
        self.x = (np.arange(self.N) + 0.5) * self.dx
        if s_init is None:
            s_init = relperm.s_min
        self.s_init = np.broadcast_to(np.asarray(s_init, dtype=float), (self.N,)).copy()
        self.ds_target = ds_target
        self.dt_max_pv = dt_max_pv
        self.newton_tol = newton_tol
        self.max_newton = max_newton
        # saturations outside [lo, hi] cannot be reached by flow
        self.s_lo = min(relperm.s_min, self.s_init.min())
        self.s_hi = max(relperm.s_max, self.s_init.max())
        self.stats = {"steps": 0, "rejected": 0, "newton_iters": 0}

    # ------------------------------------------------------------------
    # physics
    # ------------------------------------------------------------------
    def _cell_props(self, S):
        lw = self.relperm.krw(S) / self.fluids.mu_w
        ln = self.relperm.krn(S) / self.fluids.mu_n
        pc = self.pc_model.pc(S)
        return lw, ln, pc

    def face_fluxes(self, S, u, f_w):
        """Wetting-phase Darcy velocity at all N+1 faces (m/s).

        Face 0 is the inlet, faces 1..N-1 are interior, face N is the
        outlet. Also returns g (dPw/dx) and c (dPc/dx) at faces 1..N,
        which the pressure calculation reuses.
        """
        lw, ln, pc = self._cell_props(S)
        dx = self.dx
        # interior faces use neighbouring cells; the outlet face uses the
        # last cell (L) and the outside world (R): Pc = 0, and zero
        # mobility so nothing can flow back in.
        lw_L = lw
        ln_L = ln
        lw_R = np.append(lw[1:], 0.0)
        ln_R = np.append(ln[1:], 0.0)
        c = np.append((pc[1:] - pc[:-1]) / dx, (0.0 - pc[-1]) / (0.5 * dx))
        T = -u / self.core.perm_m2
        g, uw_over_k = solve_face_gradient(lw_L, ln_L, lw_R, ln_R, c, T)
        F = np.empty(self.N + 1)
        F[0] = f_w * u
        F[1:] = self.core.perm_m2 * uw_over_k
        return F, g, c, pc

    def residual(self, S, S_old, dt, u, f_w):
        """Mass balance of the wetting phase in every cell (m/s).

        R_i = phi * dx * (S_i - S_i_old) / dt + F_(i+1/2) - F_(i-1/2)
        R = 0 means the cell gained exactly what flowed in minus out.
        """
        F, _, _, _ = self.face_fluxes(S, u, f_w)
        return self.core.porosity * self.dx * (S - S_old) / dt + F[1:] - F[:-1]

    def _jacobian_banded(self, S, R0, S_old, dt, u, f_w, h=1e-7):
        """Tridiagonal Jacobian dR_i/dS_j in LAPACK banded storage.

        R_i depends only on S_(i-1), S_i, S_(i+1). Perturbing every third
        cell at once therefore never mixes columns: each changed residual
        can be traced back to exactly one perturbed cell. Three residual
        evaluations give the whole Jacobian instead of N.
        """
        N = self.N
        ab = np.zeros((3, N))   # row 0: super-diagonal, 1: diagonal, 2: sub-diagonal
        for colour in range(3):
            idx = np.arange(colour, N, 3)
            Sp = S.copy()
            step = np.where(S[idx] + h <= self.s_hi, h, -h)
            Sp[idx] += step
            dR = (self.residual(Sp, S_old, dt, u, f_w) - R0)
            ab[1, idx] = dR[idx] / step                 # d R_j     / d S_j
            up = idx >= 1
            ab[0, idx[up]] = dR[idx[up] - 1] / step[up]  # d R_(j-1) / d S_j
            dn = idx <= N - 2
            ab[2, idx[dn]] = dR[idx[dn] + 1] / step[dn]  # d R_(j+1) / d S_j
        return ab

    def _newton(self, S_old, dt, u, f_w):
        S = S_old.copy()
        scale = dt / (self.core.porosity * self.dx)   # residual -> saturation units
        R = self.residual(S, S_old, dt, u, f_w)
        for it in range(self.max_newton):
            if not np.all(np.isfinite(R)):
                return None, it
            r_norm = np.max(np.abs(R)) * scale
            # converged; or, after several iterations stuck on a kink of the
            # flux function, converged to a looser but still tiny tolerance
            if r_norm < self.newton_tol or (it >= 8 and r_norm < 1e3 * self.newton_tol):
                self.stats["newton_iters"] += it
                return S, it
            ab = self._jacobian_banded(S, R, S_old, dt, u, f_w)
            try:
                dS = solve_banded((1, 1), ab, -R)
            except (np.linalg.LinAlgError, ValueError):
                return None, it
            big = np.max(np.abs(dS))
            if big > 0.2:                      # damping: no huge jumps
                dS *= 0.2 / big
            # Backtracking: the upwind choice and the capillary curve have
            # kinks, where a full Newton step can overshoot and cycle.
            # Shorten the step until the residual actually goes down.
            lam = 1.0
            while True:
                S_try = np.clip(S + lam * dS, self.s_lo, self.s_hi)
                R_try = self.residual(S_try, S_old, dt, u, f_w)
                if np.max(np.abs(R_try)) * scale < r_norm or lam < 1.0 / 32:
                    break
                lam *= 0.5
            S, R = S_try, R_try
        return None, self.max_newton

    def pressures(self, S, u):
        """Phase pressures in each cell and at the inlet face (Pa, P_out = 0)."""
        F, g, c, pc = self.face_fluxes(S, u, 0.0)
        dx = self.dx
        Pw = np.empty(self.N)
        Pw[-1] = 0.0 - g[-1] * 0.5 * dx           # outlet half cell
        # march upstream: Pw[i] = Pw[i+1] - g[i] * dx, done as a sum
        Pw[:-1] = Pw[-1] - dx * np.cumsum(g[:-1][::-1])[::-1]
        Pn = Pw + pc
        if self.N > 1:   # extrapolate half a cell back to the inlet face
            Pw_in = Pw[0] - g[0] * 0.5 * dx
            Pn_in = Pn[0] - (g[0] + c[0]) * 0.5 * dx
        else:
            Pw_in, Pn_in = Pw[0], Pn[0]
        return Pw, Pn, Pw_in, Pn_in

    # ------------------------------------------------------------------
    # driver
    # ------------------------------------------------------------------
    def run(self, stages, profile_pv=(), verbose=False):
        core, A = self.core, self.core.area_m2
        pv_m3 = core.pore_volume_cc * units.CC_TO_M3
        S = self.s_init.copy()
        t = 0.0
        cum = {"w_in": 0.0, "n_in": 0.0, "w_out": 0.0, "n_out": 0.0}
        rows, profiles = [], []
        pending_profiles = sorted(float(p) for p in profile_pv)

        def record(stage_idx, u, f_w, F):
            Pw, Pn, Pw_in, Pn_in = self.pressures(S, u)
            dp_w, dp_n = Pw_in, Pn_in          # P_out = 0
            # What a transducer in the inlet line reads. Outside the rock
            # Pc = 0, so the line holds one pressure; for no fluid to flow
            # back out of the core into the line, that pressure must be at
            # least the higher of the two phase pressures at the inlet face.
            dp = max(dp_w, dp_n)
            q = u * A
            rows.append({
                "time_s": t,
                "pv_injected": (cum["w_in"] + cum["n_in"]) / pv_m3,
                "stage": stage_idx,
                "q_w_inj_ccmin": units.m3s_to_ccmin(f_w * q),
                "q_n_inj_ccmin": units.m3s_to_ccmin((1 - f_w) * q),
                "q_w_prod_ccmin": units.m3s_to_ccmin(F[-1] * A),
                "q_n_prod_ccmin": units.m3s_to_ccmin((u - F[-1]) * A),
                "cum_w_inj_cc": cum["w_in"] / units.CC_TO_M3,
                "cum_n_inj_cc": cum["n_in"] / units.CC_TO_M3,
                "cum_w_prod_cc": cum["w_out"] / units.CC_TO_M3,
                "cum_n_prod_cc": cum["n_out"] / units.CC_TO_M3,
                "dp_w_kpa": units.pa_to_kpa(dp_w),
                "dp_n_kpa": units.pa_to_kpa(dp_n),
                "dp_kpa": units.pa_to_kpa(dp),
                "s_avg": float(S.mean()),
                "s_outlet_cell": float(S[-1]),
                "s_inlet_cell": float(S[0]),
            })

        def snapshot(stage_idx, u, label):
            Pw, Pn, _, _ = self.pressures(S, u)
            profiles.append({
                "pv_injected": (cum["w_in"] + cum["n_in"]) / pv_m3,
                "time_s": t, "stage": stage_idx, "label": label,
                "S": S.copy(),
                "Pw_kpa": units.pa_to_kpa(Pw), "Pn_kpa": units.pa_to_kpa(Pn),
                "Pc_kpa": units.pa_to_kpa(self.pc_model.pc(S)),
            })

        # initial state: nothing injected or produced yet, no flow, dp = 0
        u0 = units.ccmin_to_m3s(stages[0].rate_ccmin) / A
        snapshot(0, u0, "initial")
        record_initial = {
            "time_s": 0.0, "pv_injected": 0.0, "stage": 0,
            "q_w_inj_ccmin": 0.0, "q_n_inj_ccmin": 0.0,
            "q_w_prod_ccmin": 0.0, "q_n_prod_ccmin": 0.0,
            "cum_w_inj_cc": 0.0, "cum_n_inj_cc": 0.0,
            "cum_w_prod_cc": 0.0, "cum_n_prod_cc": 0.0,
            "dp_w_kpa": 0.0, "dp_n_kpa": 0.0, "dp_kpa": 0.0,
            "s_avg": float(S.mean()), "s_outlet_cell": float(S[-1]),
            "s_inlet_cell": float(S[0]),
        }
        rows.append(record_initial)

        for k, st in enumerate(stages):
            q = units.ccmin_to_m3s(st.rate_ccmin)
            u = q / A
            t_pv = pv_m3 / q                      # seconds to inject 1 PV
            if st.duration_pv is not None:
                t_end = t + st.duration_pv * t_pv
            else:
                t_end = t + st.duration_min * units.MIN_TO_S
            dt = 1e-3 * t_pv
            dt_min = 1e-9 * t_pv
            steady_at = None
            while t < t_end - 1e-12 * t_pv:
                dt = min(dt, self.dt_max_pv * t_pv, t_end - t)
                pv_now = (cum["w_in"] + cum["n_in"]) / pv_m3
                if pending_profiles:
                    # land exactly on requested snapshot times
                    t_to_prof = (pending_profiles[0] - pv_now) * pv_m3 / q
                    if 0 < t_to_prof < dt:
                        dt = t_to_prof
                S_new, iters = self._newton(S, dt, u, st.f_w)
                if S_new is None:
                    self.stats["rejected"] += 1
                    dt *= 0.25
                    if dt < dt_min:
                        raise ConvergenceError(f"time step collapsed in stage {k} at t={t:.3g} s")
                    continue
                dS = np.max(np.abs(S_new - S))
                if dS > 3 * self.ds_target and dt > 10 * dt_min:
                    self.stats["rejected"] += 1      # accurate, not just stable
                    dt *= 0.5
                    continue
                # accept the step
                F, *_ = self.face_fluxes(S_new, u, st.f_w)
                S = S_new
                t += dt
                cum["w_in"] += F[0] * A * dt
                cum["n_in"] += (u - F[0]) * A * dt
                cum["w_out"] += F[-1] * A * dt
                cum["n_out"] += (u - F[-1]) * A * dt
                self.stats["steps"] += 1
                record(k, u, st.f_w, F)
                pv_now = (cum["w_in"] + cum["n_in"]) / pv_m3
                while pending_profiles and pv_now >= pending_profiles[0] - 1e-9:
                    snapshot(k, u, f"{pending_profiles[0]:g} PV")
                    pending_profiles.pop(0)
                if st.until_steady and steady_at is None:
                    rate_of_change = dS / dt * t_pv     # saturation per PV
                    mismatch = abs(F[-1] - st.f_w * u) / u
                    if rate_of_change < st.ss_tol and mismatch < st.ss_tol:
                        steady_at = t
                        t_end = min(t_end, t + st.hold_pv * t_pv)
                        if st.hold_pv <= 0:
                            break
                growth = self.ds_target / max(dS, 1e-12)
                dt *= float(np.clip(growth, 0.5, 2.0))
            snapshot(k, u, st.label or f"end of stage {k}")
            if verbose:
                print(f"stage {k} done: t={t/60:.2f} min, steps={self.stats['steps']}")

        history = pd.DataFrame(rows)
        history.insert(1, "time_min", history["time_s"] / 60.0)
        return FloodResult(history=history, profiles=profiles,
                           x_cm=self.x / units.CM_TO_M,
                           pore_volume_cc=core.pore_volume_cc,
                           s_init=self.s_init.copy(),
                           stages=[asdict(s) for s in stages],
                           config=self.describe(),
                           stats=dict(self.stats))

    def describe(self):
        def dc(obj):
            d = {"model": type(obj).__name__}
            try:
                d.update(asdict(obj))
            except TypeError:
                pass
            return d
        return {"core": asdict(self.core), "fluids": asdict(self.fluids),
                "relperm": dc(self.relperm), "pc": dc(self.pc_model),
                "n_cells": self.N}


@dataclass
class FloodResult:
    """Output of a simulation.

    history : one row per accepted time step. Columns that a lab can
              measure (time, rates, cumulative produced volumes, dp)
              plus columns only a simulator knows (s_avg, outlet-cell
              saturation) - the 'truth' used to grade interpretation.
    dp_kpa  : pressure drop as a lab transducer outside the core reads it:
              inlet-line pressure minus outlet pressure, where the inlet
              line pressure is the higher of the two phase pressures at
              the inlet face (Pc = 0 outside the rock, no backflow).
              dp_w_kpa and dp_n_kpa (each phase at the inlet face) are
              kept too; their difference is the inlet capillary pressure.
    profiles: saturation and pressure along the core at chosen times.
    """
    history: pd.DataFrame
    profiles: list
    x_cm: np.ndarray
    pore_volume_cc: float
    s_init: np.ndarray
    stages: list
    config: dict
    stats: dict = field(default_factory=dict)

    LAB_COLUMNS = list(schema.LAB_COLUMNS)    # shared definition, see openscal/io/schema.py

    def mass_balance_error_cc(self):
        """Wetting phase: (in core now) - (initial + injected - produced).

        Should be ~0 to round-off for a conservative scheme.
        """
        h = self.history.iloc[-1]
        S_end = self.profiles[-1]["S"]
        pv_cell = self.pore_volume_cc / len(S_end)
        in_core_now = S_end.sum() * pv_cell
        initial = self.s_init.sum() * pv_cell
        return in_core_now - (initial + h.cum_w_inj_cc - h.cum_w_prod_cc)

    def lab_record(self, every_min=None):
        """What a lab data logger would hold: measurable columns only,
        optionally resampled onto a regular clock."""
        h = self.history[self.LAB_COLUMNS]
        if every_min is None:
            return h.reset_index(drop=True)
        full = self.history
        t_new = np.arange(0.0, h.time_min.iloc[-1] + 1e-9, every_min)
        out = {"time_min": t_new}
        for col in self.LAB_COLUMNS[1:]:
            if col == "stage":
                idx = np.searchsorted(h.time_min.values, t_new, side="left")
                idx = np.clip(idx, 0, len(h) - 1)
                out[col] = h["stage"].values[idx]
            elif col in ("q_w_inj_ccmin", "q_n_inj_ccmin"):
                # a logger reports each pump's average rate over the logging
                # interval (from its volume counter), so rate x interval
                # reproduces the injected volume exactly, even across a
                # rate change between two log times
                cum = "cum_w_inj_cc" if col == "q_w_inj_ccmin" else "cum_n_inj_cc"
                v = np.interp(t_new, full.time_min.values, full[cum].values)
                q = np.diff(v, prepend=0.0) / np.maximum(np.diff(t_new, prepend=-1.0), 1e-12)
                q[0] = 0.0
                out[col] = q
            else:
                out[col] = np.interp(t_new, h.time_min.values, h[col].values)
        return pd.DataFrame(out)

    def profiles_frame(self):
        recs = []
        for p in self.profiles:
            for xi, si, pw, pn, pc in zip(self.x_cm, p["S"], p["Pw_kpa"],
                                          p["Pn_kpa"], p["Pc_kpa"]):
                recs.append({"label": p["label"], "pv_injected": p["pv_injected"],
                             "x_cm": xi, "S_w": si, "Pw_kpa": pw, "Pn_kpa": pn,
                             "Pc_kpa": pc})
        return pd.DataFrame(recs)

    def save(self, folder, name, every_min=None):
        """Write <name>_lab.csv, <name>_truth.csv, <name>_profiles.csv,
        <name>_meta.json."""
        os.makedirs(folder, exist_ok=True)
        self.lab_record(every_min).to_csv(os.path.join(folder, f"{name}_lab.csv"), index=False)
        self.history.to_csv(os.path.join(folder, f"{name}_truth.csv"), index=False)
        self.profiles_frame().to_csv(os.path.join(folder, f"{name}_profiles.csv"), index=False)
        meta = {"config": self.config, "stages": self.stages,
                "pore_volume_cc": self.pore_volume_cc,
                "s_init_mean": float(np.mean(self.s_init)),
                "stats": self.stats}
        with open(os.path.join(folder, f"{name}_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, default=float)
