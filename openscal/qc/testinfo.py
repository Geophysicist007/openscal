"""Everything QC needs to know about a test besides the logged table."""

from dataclasses import dataclass
import json
import math

from ..core import Core


@dataclass
class TestInfo:
    __test__ = False   # tell pytest this is not a test class

    name: str
    core: Core
    mu_w_cp: float
    mu_n_cp: float
    s_init: float                    # initial wetting (brine) saturation
    pore_volume_cc: float = None     # defaults to the core's bulk volume x porosity
    dead_volume_cc: float = 0.0      # outlet line volume between core and separator
    pc_ref_kpa: float = None         # typical capillary pressure of this rock/fluid pair
    pc_ref_source: str = "given"     # how pc_ref_kpa was obtained (shown in QC messages)
    ift_mN_m: float = None           # used for a rough Leverett estimate if pc_ref is unknown
    dp_resolution_kpa: float = 0.01  # smallest change the transducer can show
    vol_resolution_cc: float = 0.05  # smallest change the separator reading can show
    name_w: str = "brine"
    name_n: str = "oil"

    def __post_init__(self):
        if self.pore_volume_cc is None:
            self.pore_volume_cc = self.core.pore_volume_cc

    @property
    def pc_scale_kpa(self):
        """Capillary pressure scale, and how it was obtained."""
        if self.pc_ref_kpa is not None:
            return self.pc_ref_kpa, self.pc_ref_source
        if self.ift_mN_m is not None:
            # Leverett scaling: Pc ~ sigma * sqrt(phi / k) * J, with J ~ 0.3
            # (a typical mid-saturation value for sandstones; rough).
            k = self.core.perm_m2
            pc = self.ift_mN_m * 1e-3 * math.sqrt(self.core.porosity / k) * 0.3
            return pc / 1e3, "Leverett estimate"
        return None, "unknown"

    @classmethod
    def from_meta(cls, meta_path, name=None, **overrides):
        """Build from a module 2 '<name>_meta.json' file."""
        with open(meta_path) as fh:
            meta = json.load(fh)
        c = meta["config"]["core"]
        core = Core(c["length_cm"], c["diameter_cm"], c["porosity"], c["perm_md"], c.get("name", "core"))
        fl = meta["config"]["fluids"]
        from ..models import model_from_config, capillary_scale_kpa
        pc_model = model_from_config(meta["config"].get("pc", {}))
        kr_model = model_from_config(meta["config"].get("relperm", {}))
        pc_ref = (capillary_scale_kpa(pc_model, kr_model)
                  if pc_model is not None and kr_model is not None else None)
        kw = dict(name=name or c.get("name", "test"), core=core, mu_w_cp=fl["mu_w_cp"],
                  mu_n_cp=fl["mu_n_cp"], s_init=meta["s_init_mean"],
                  pore_volume_cc=meta["pore_volume_cc"], pc_ref_kpa=pc_ref,
                  pc_ref_source="median |Pc| of the model curve",
                  name_w=fl.get("name_w", "brine"), name_n=fl.get("name_n", "oil"))
        kw.update(overrides)
        return cls(**kw)
