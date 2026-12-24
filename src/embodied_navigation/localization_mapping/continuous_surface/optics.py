"""从同一冻结版的激光首交与多视角证据建立逐面可信表。"""

import numpy as np

from ..surface_trust import SurfaceTrust


def tile_trust(layers):
    """兼容旧图的首层复核，透射或反射须有单独确认，单项风险不推断材质。"""
    first = np.asarray(layers["first"], dtype=bool)
    empty = np.zeros_like(first)

    def mask(key):
        """读取逐面证据掩码，缺失的证据按未确认处理。"""
        return np.asarray(layers.get(key, empty), dtype=bool)

    transmission = mask("confirmed_transmission")
    reflection = mask("confirmed_reflection")
    # 沿用建图时对多视角确认数的要求，后层冲突和未观测面均不得升为实体。
    opaque = ((layers.get("front", empty) >= 3) & ~mask("risk")
              & ~mask("unknown") & ~mask("candidate"))
    trust = np.empty(len(first), dtype=object)
    for i, (hit, solid, glass, mirror) in enumerate(zip(first, opaque, transmission, reflection, strict=True)):
        trust[i] = SurfaceTrust.from_evidence(
            physical_front=hit, opaque=solid, transmitted=glass, reflected=mirror,
        )
    trust.setflags(write=False)
    return trust
