"""按距离顺序遍历射线穿过的栅格，供局部占据和中端判空共用。"""

import math

import numpy as np


def ray_traverse_cells(
    origin: np.ndarray,
    direction: np.ndarray,
    voxel_size: float,
    max_range: float,
) -> list[tuple[int, int, int]]:
    """三维 DDA 沿射线遍历 [0, max_range] 内经过的体素单元。"""
    if max_range <= 0.0:
        return []
    inv_v = 1.0 / voxel_size
    o = origin * inv_v
    ix, iy, iz = int(math.floor(o[0])), int(math.floor(o[1])), int(math.floor(o[2]))
    step = [1 if direction[a] > 0 else (-1 if direction[a] < 0 else 0) for a in range(3)]
    t_delta = [
        voxel_size / abs(float(direction[a])) if abs(float(direction[a])) > 1e-12 else math.inf
        for a in range(3)
    ]
    t_max = []
    for a, idx in enumerate((ix, iy, iz)):
        if step[a] > 0:
            next_b = (idx + 1) * voxel_size
            t_max.append((next_b - float(origin[a])) / float(direction[a]))
        elif step[a] < 0:
            next_b = idx * voxel_size
            t_max.append((next_b - float(origin[a])) / float(direction[a]))
        else:
            t_max.append(math.inf)

    cells: list[tuple[int, int, int]] = [(ix, iy, iz)]
    t = 0.0
    max_steps = int(math.ceil(max_range * inv_v) * 4) + 8
    for _ in range(max_steps):
        if t_max[0] <= t_max[1] and t_max[0] <= t_max[2]:
            t = t_max[0]
            t_max[0] += t_delta[0]
            ix += step[0]
        elif t_max[1] <= t_max[2]:
            t = t_max[1]
            t_max[1] += t_delta[1]
            iy += step[1]
        else:
            t = t_max[2]
            t_max[2] += t_delta[2]
            iz += step[2]
        if t > max_range:
            break
        cells.append((ix, iy, iz))
    return cells
