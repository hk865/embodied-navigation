"""独立评分，同一空间有人、实测穿空、再有人的交集。"""

import numpy as np
from scipy.spatial import cKDTree

CELL_M = 0.15
CORE_M = 0.06
MARGIN_M = 0.30


def crossed(centers, origins, beams):
    """先以覆盖整扫原点变化的保守夹角召回，再检验各自的真实有限射线。"""
    origin = origins.mean(axis=0)
    delta = centers - origin
    ranges = np.linalg.norm(beams, axis=1)
    directions = beams / ranges[:, None]
    radius = np.linalg.norm(origins-origin, axis=1).max() + CORE_M
    dist = np.maximum(np.linalg.norm(delta, axis=1), 1e-9)
    # 点到射线横距小于半径时，单位方向弦长至多为半径除以参考距离的两倍。
    candidates = cKDTree(directions).query_ball_point(delta/dist[:, None], 2*radius/dist)
    for i, ids in enumerate(candidates):
        if not ids:
            continue
        d = centers[i] - origins[ids]
        unit = directions[ids]
        proj = np.einsum("ij,ij->i", d, unit)
        near = np.linalg.norm(d - proj[:, None]*unit, axis=1) <= CORE_M
        if np.any(near & (proj > 0.) & (ranges[ids]-proj >= MARGIN_M)):
            yield i


class Revisit:
    def __init__(self, truth):
        self.truth = truth
        self.first = set()
        self.cleared = set()
        self.second = set()
        self.counts = np.zeros(4, dtype=int)

    def update(self, t, xyz, phase, mark, gap, masks):
        valid = (phase > 0) & (mark == 1)
        free = gap & (mark == 0)
        use = valid | free
        if not use.any():
            return
        poses = self.truth.poses_at(t[use])
        origins = poses[:, :3, 3]
        beams = np.einsum("nij,nj->ni", poses[:, :3, :3], xyz[use])
        keys = np.floor((origins+beams)/CELL_M).astype(int)
        ep = phase[use]
        self.first.update(map(tuple, keys[ep == 1]))
        if free.any() and self.first - self.cleared:
            pending = list(self.first - self.cleared)
            centers = CELL_M * (np.asarray(pending)+.5)
            i = free[use]
            self.cleared.update(pending[j] for j in crossed(centers, origins[i], beams[i]))
        mask = (phase == 2) & valid
        if mask.any():
            after = list(map(tuple, keys[ep == 2]))
            self.second.update(after)
            hits = np.array([k in self.cleared for k in after])
            self.counts += [hits.sum()] + [m[mask][hits].sum() for m in masks]

    def summary(self, name):
        n, seed, connected, moving = map(int, self.counts)
        return dict(sequence=name, first_cells=len(self.first), cleared_cells=len(self.cleared),
                    joint_cells=len(self.first & self.second), revisit_cells=len(self.cleared & self.second),
                    second_hits=n, seed_tp=seed, connected_tp=connected, moving_tp=moving)
