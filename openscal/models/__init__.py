from .relperm import RelPerm, CoreyRelPerm, LETRelPerm, TabularRelPerm
from .capillary import (CapillaryPressure, ZeroPc, BrooksCoreyPc,
                        SkjaevelandPc, TabularPc)

__all__ = ["RelPerm", "CoreyRelPerm", "LETRelPerm", "TabularRelPerm", "CapillaryPressure",
           "ZeroPc", "BrooksCoreyPc", "SkjaevelandPc", "TabularPc"]


def capillary_scale_kpa(pc, relperm, n=401):
    """One number for 'how big is capillary pressure here': the median
    |Pc| over the saturation range where both phases can flow (kPa).
    Used to judge end-effect risk against the measured pressure drop."""
    import numpy as np
    S = np.linspace(relperm.s_min, relperm.s_max, n)[1:-1]
    return float(np.median(np.abs(pc.pc(S)))) / 1e3


_MODELS = {"CoreyRelPerm": CoreyRelPerm, "LETRelPerm": LETRelPerm, "BrooksCoreyPc": BrooksCoreyPc,
           "SkjaevelandPc": SkjaevelandPc, "TabularPc": TabularPc, "ZeroPc": ZeroPc}


def model_from_config(cfg):
    """Rebuild a model from the {'model': name, **params} dicts that the
    simulator stores in its metadata. Returns None if not rebuildable."""
    cls = _MODELS.get(cfg.get("model"))
    if cls is None:
        return None
    params = {k: v for k, v in cfg.items() if k != "model"}
    if cls is TabularPc:
        params = {"s": tuple(params["s"]), "pc_kpa": tuple(params["pc_kpa"])}
    return cls(**params)
