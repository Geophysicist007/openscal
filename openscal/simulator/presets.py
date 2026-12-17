"""Ready-made synthetic experiments.

The numbers are representative of the rock and fluid types named, not
copied from any one published test. They are chosen so that every
effect the later modules must detect (end effects, early breakthrough,
small pressure drops) is visible.
"""

from dataclasses import dataclass, field

from ..core import Core, Fluids
from ..models import CoreyRelPerm, SkjaevelandPc, BrooksCoreyPc
from .solver import CorefloodSimulator, Stage


@dataclass
class Preset:
    name: str
    description: str
    core: Core
    fluids: Fluids
    relperm: object
    pc: object
    s_init: float
    stages: list = field(default_factory=list)

    def simulator(self, n_cells=100, pc=None, **kw):
        return CorefloodSimulator(self.core, self.fluids, self.relperm,
                                  self.pc if pc is None else pc,
                                  n_cells=n_cells, s_init=self.s_init, **kw)

    def test_info(self, name=None, **overrides):
        """QC description of this experiment (module 4)."""
        from ..qc import TestInfo
        from ..models import capillary_scale_kpa
        kw = dict(name=name or self.name, core=self.core, mu_w_cp=self.fluids.mu_w_cp,
                  mu_n_cp=self.fluids.mu_n_cp, s_init=self.s_init,
                  pc_ref_kpa=capillary_scale_kpa(self.pc, self.relperm),
                  pc_ref_source="median |Pc| of the model curve",
                  name_w=self.fluids.name_w, name_n=self.fluids.name_n)
        kw.update(overrides)
        return TestInfo(**kw)


def waterflood_water_wet(rate_ccmin=0.5, pv=5.0):
    """Unsteady-state waterflood of a water-wet, Berea-like sandstone.

    Core starts at connate water (S = swc) with oil, brine is injected.
    """
    core = Core(length_cm=7.6, diameter_cm=3.8, porosity=0.20, perm_md=200.0,
                name="Berea-like plug")
    fluids = Fluids(mu_w_cp=1.0, mu_n_cp=5.0, name_w="brine", name_n="oil")
    kr = CoreyRelPerm(swc=0.20, snr=0.30, krw_max=0.30, krn_max=0.85, nw=3.0, nn=2.0)
    pc = SkjaevelandPc(swr=0.20, snr=0.30, cw_kpa=2.0, aw=0.4, co_kpa=-1.0, an=0.4)
    stages = [Stage(rate_ccmin=rate_ccmin, f_w=1.0, duration_pv=pv, label="waterflood")]
    return Preset("waterflood_water_wet",
                  "USS waterflood, water-wet sandstone, oil 5 cP / brine 1 cP",
                  core, fluids, kr, pc, s_init=0.20, stages=stages)


def co2_brine_drainage(rate_ccmin=5.0, pv=10.0):
    """Unsteady-state CO2 injection into a brine-saturated, Bentheimer-like
    sandstone (drainage). Fluid properties approximate ~12 MPa, 50 C.

    CO2 is roughly 13 times less viscous than brine, so the displacement
    is unstable-looking (early breakthrough, long two-phase tail) and the
    pressure drop is small compared with the capillary entry pressure:
    exactly the situation where end effects spoil relative permeability.
    """
    core = Core(length_cm=15.0, diameter_cm=3.8, porosity=0.23, perm_md=1500.0,
                name="Bentheimer-like plug")
    fluids = Fluids(mu_w_cp=0.60, mu_n_cp=0.045, name_w="brine", name_n="CO2")
    kr = CoreyRelPerm(swc=0.15, snr=0.0, krw_max=1.0, krn_max=0.40, nw=4.0, nn=2.0)
    pc = BrooksCoreyPc(swr=0.15, pe_kpa=1.5, lam=2.0)
    stages = [Stage(rate_ccmin=rate_ccmin, f_w=0.0, duration_pv=pv, label="CO2 injection")]
    return Preset("co2_brine_drainage",
                  "USS CO2-brine drainage, Bentheimer-like sandstone",
                  core, fluids, kr, pc, s_init=1.0, stages=stages)


def steady_state_schedule(fractions, rate_ccmin, max_pv=20.0, ss_tol=1e-4, hold_pv=1.0):
    """Stages for a steady-state relative permeability test: inject a
    fixed total rate at a sequence of wetting fractions, waiting for
    steady state at each one and then holding it for hold_pv so the
    plateau is on record (as a lab would)."""
    return [Stage(rate_ccmin=rate_ccmin, f_w=f, duration_pv=max_pv,
                  until_steady=True, ss_tol=ss_tol, hold_pv=hold_pv, label=f"f_w={f:g}")
            for f in fractions]
