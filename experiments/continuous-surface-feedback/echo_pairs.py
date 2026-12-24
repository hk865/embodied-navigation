"""解析本次 OS1 原始双槽帧。按实际发射时刻、通道与发射器配对，不依赖回波编号或原始行序。"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Returns:
    """按发射时刻、通道和发射器配对的实收回波。"""
    nearest: np.ndarray
    farther: np.ndarray
    distance: np.ndarray
    unobserved: int


def pair_slots(raw):
    """每条有回波的射线只交付一个近端。无回波的槽不作为自由空间，远端只进入独立证据层。"""
    keys = np.stack([raw[k] for k in ("offset", "channel", "emitter")], axis=1)
    order = np.lexsort(keys.T[::-1])
    if len(keys) % 2 or not np.array_equal(keys[order[::2]], keys[order[1::2]]):
        raise ValueError("完整的双槽记录不能逐束配对，拒绝从过滤后的点集推断丢失回波")
    if (keys[order[1:-1:2]] == keys[order[2::2]]).all(1).any():
        raise ValueError("一个发射键对应多于两槽")
    points = raw["xyz"]
    distance = np.linalg.norm(points, axis=1)
    valid = ((raw["flags"] & 64) != 0) & np.isfinite(distance) & (distance > .3)
    first, second = order[::2], order[1::2]
    swap = valid[second] & (~valid[first] | (distance[second] < distance[first]))
    near = np.where(swap, second, first)
    far = np.where(swap, first, second)
    both = valid[far]
    a, b = near[both], far[both]
    # 同戳异向的波束不能解释为一条光路的前后两层。
    if np.any(np.linalg.norm(points[a]/distance[a, None]-points[b]/distance[b, None], axis=1) > .001):
        raise ValueError("两次回波的测角不属于同一发射方向")
    keep = valid[near]
    return Returns(near[keep], np.where(both, far, -1)[keep], distance, int((~keep).sum()))
