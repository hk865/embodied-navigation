"""从原始坐姿缓存恢复贴近座面的一步和离座后的第一步，扣除日程已推进的位移。"""

from __future__ import annotations

import numpy as np

from .close_steps import fit_chains
from .kinematics import blend


SEAT_SLIDE_S = 1.32


def chair_clip(pos, quat):
    """动作源取第81至355帧，继续使用原日程的两段过渡及第137至292帧的坐姿微动。"""
    frames = np.arange(244)
    source = np.interp(frames, (0, 41, 196, 243), (81, 137, 292, 355)) - 81
    lo, hi = source.astype(int), np.ceil(source).astype(int)
    w = (source - lo).astype(np.float32)[:, None, None]
    t = pos[lo] + w * (pos[hi] - pos[lo])
    q = blend(quat[lo], quat[hi], w)
    xy = t[:, 0, :2]
    # 第186帧的坐骨中心对准座位。首末端的直线位移由日程扫掠负责，保留真实倒步和前倾。
    xy -= xy[90].copy()
    front, back = xy[0].copy(), xy[-1].copy()
    xy -= np.maximum(0., 1. - frames / (30 * SEAT_SLIDE_S))[:, None] * front
    xy -= np.maximum(0., 1. - (243 - frames) / (30 * SEAT_SLIDE_S))[:, None] * back
    return t, q


def seat_height(rig, t, q, vertices):
    """原生长椅顶面实测为地面上方0.356至0.358米。按本人髋部凸包求支撑，脚跟不离地。"""
    world = rig.world(t, q)
    hip = world[:, rig.hip]
    bottom = hip[:, 2, 3] + (hip[:, 2, :3] @ vertices.T).min(axis=1)
    rows = np.flatnonzero(bottom < .357)
    if not len(rows):
        return
    lift = .357 - bottom[rows]
    t[rows, 0, 2] += lift
    world[rows, :, 2, 3] += lift[:, None]
    legs = [[rig.names.index(side + name) for name in ("Thigh", "Calf", "Foot")] for side in ("L_", "R_")]
    chains = np.tile(legs, (len(rows), 1))
    shift = np.zeros((len(chains), 3))
    shift[:, 2] = -np.repeat(lift, 2)
    forward = np.tile([1., 0., 0.], (len(chains), 1))
    fit_chains(rig, world, q, np.repeat(rows, 2), chains, shift, forward)
