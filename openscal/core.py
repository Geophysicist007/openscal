"""Core plug and fluid descriptions.

These are plain containers. They hold the numbers a lab sheet would
give you and expose the derived SI quantities the simulator needs.
"""

from dataclasses import dataclass
import math

from . import units


@dataclass(frozen=True)
class Core:
    """A cylindrical core plug, flooded along its axis.

    Parameters are in lab units: cm, fraction, mD.
    """
    length_cm: float
    diameter_cm: float
    porosity: float
    perm_md: float
    name: str = "core"

    def __post_init__(self):
        if not (0.0 < self.porosity < 1.0):
            raise ValueError("porosity must be a fraction between 0 and 1")
        if self.length_cm <= 0 or self.diameter_cm <= 0 or self.perm_md <= 0:
            raise ValueError("length, diameter and permeability must be positive")

    # --- derived SI quantities -------------------------------------------
    @property
    def length_m(self) -> float:
        return self.length_cm * units.CM_TO_M

    @property
    def area_m2(self) -> float:
        r = 0.5 * self.diameter_cm * units.CM_TO_M
        return math.pi * r * r

    @property
    def perm_m2(self) -> float:
        return units.md_to_m2(self.perm_md)

    @property
    def bulk_volume_cc(self) -> float:
        return math.pi * (0.5 * self.diameter_cm) ** 2 * self.length_cm

    @property
    def pore_volume_cc(self) -> float:
        return self.bulk_volume_cc * self.porosity


@dataclass(frozen=True)
class Fluids:
    """The two flowing phases.

    'w' is always the WETTING phase (brine/water in a water-wet rock).
    'n' is always the NON-WETTING phase (oil, gas or CO2).
    Keeping this convention fixed is what lets one code handle both
    waterfloods (wetting phase injected) and CO2 floods (non-wetting
    phase injected).
    """
    mu_w_cp: float
    mu_n_cp: float
    name_w: str = "water"
    name_n: str = "oil"

    @property
    def mu_w(self) -> float:
        return units.cp_to_pas(self.mu_w_cp)

    @property
    def mu_n(self) -> float:
        return units.cp_to_pas(self.mu_n_cp)
