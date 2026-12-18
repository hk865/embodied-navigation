"""解析前景与背景的首交，定量检验薄边、停止、慢移和公共漂移。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .alignment import LocalPlanes, verify
from .components import fit_gradient
from .replay import decide
from .visibility import FREE, HIT, Ledger, Scan

CASES = ("slow", "accelerate", "stop", "tight", "sparse", "static", "slats", "occluded", "missing")
TIMES = 0.25 * np.arange(1, 25)


def faces(centers, normals):
    """沿用叶中心、半宽、面半径和点数的输入契约。"""
    return np.column_stack([centers, np.broadcast_to(normals, centers.shape), centers,
                            np.tile([0.0625, 0.038, 24], (len(centers), 1))])


def sweep(case, seed):
    """在真实空间中以 x 为深度轴，薄板沿 y 扫过后停止。仅在可见首交加噪。"""
    rng = np.random.default_rng(seed)
    elapsed = TIMES - TIMES[0]
    travel = 0.20 * elapsed
    if case == "accelerate":
        travel = 0.07 * elapsed + 0.30 * np.maximum(0., elapsed - 2.75)
    if case == "stop":
        travel = np.minimum(0.75, travel)
    static = case in ("static", "slats", "occluded", "missing")
    front, rear = 2.8, 2.98 if case == "tight" else 3.20
    centers = np.arange(-0.625, 0.626, 0.125)
    y, z = np.meshgrid(centers, np.arange(-0.375, 0.376, 0.125))
    grid = np.column_stack([y.ravel(), z.ravel()])
    board = -0.625 + travel
    width = 0.142
    seen = (np.abs(grid[:, :1] - board) <= width).any(axis=1)
    points = np.column_stack([np.full(len(grid), front), grid])
    history = points if static else points[seen]
    wall = points.copy()
    wall[:, 0] = rear
    planes = faces(np.vstack([history, wall]), [-1., 0., 0.])
    positive = np.zeros(len(planes), dtype=bool)
    if not static:
        positive[:len(history)] = np.abs(history[:, 1] - board[-1]) > width

    scans = []
    for j, stamp in enumerate(TIMES):
        origin = np.array([0., -0.36 + 0.12 * stamp, 0.])
        rays = np.repeat(points, 4, axis=0) - origin
        rays[:, 1:] += rng.uniform(-0.038, 0.038, (len(rays), 2))
        lateral = origin[1] + rays[:, 1]
        if static:
            near = np.ones(len(rays), bool)
            if case == "slats":
                near = np.min(np.abs(lateral[:, None] - centers), axis=1) <= 0.006
        else:
            near = np.abs(lateral - board[j]) <= width
        depth = np.where(near, front, rear)
        if case == "occluded":
            depth[:] = 2.0
        depth += rng.normal(0., 0.007, len(rays))
        returns = origin + rays * (depth / front)[:, None]
        if case == "missing":
            returns = returns[:0]
        elif case == "sparse":
            returns = returns[rng.random(len(returns)) < 0.055]
        scans.append(Scan(stamp, origin, returns))
    local = np.vstack([s.points for s in scans[-2:]])
    return planes, scans, local, positive, len(history)


def classify_sweep(case, seed):
    planes, scans, local, positive, foreground = sweep(case, seed)
    data, ledger, pose, fits, _ = decide(planes, TIMES[-1], scans[-1].origin, scans, local)
    result = dict(
        positives=int(positive.sum()), negatives=int((~positive).sum()),
        still=int(foreground - positive.sum()), wall=int(len(planes) - foreground),
        motion_fits=len(fits), accepted=sum(f["accepted"] for f in fits),
        ready=int(pose["ready"]), left=int((positive & np.isnan(ledger.last_hit)).sum()),
    )
    for key in ("d", "e", "f", "g", "i", "spatial_e", "spatial_f"):
        pred = data[key]
        result[key] = dict(tp=int((pred & positive).sum()),
                           fp=int((pred & ~positive).sum()), wall=int(pred[foreground:].sum()))
    return result


def drift_case(seed, mixed=False, degenerate=False):
    """固定候选，独立考察公共解释能力。已知小刚体偏差，局部目标中可有真空缺。"""
    rng = np.random.default_rng(seed)
    n, targets = 360, 48
    centers = rng.uniform(-3.5, 3.5, size=(n, 3))
    normals = np.eye(3)[rng.integers(0, 3, n)]
    if degenerate:
        normals[:] = [1., 0., 0.]
        centers[:, 0] = 2.8
    normals[:targets] = [1., 0., 0.]
    planes = faces(centers, normals)
    candidate = np.arange(n) < targets
    missing = np.arange(n) < (targets // 2 if mixed else 0)
    shift = np.array([0.16, -0.04, 0.02])
    rotation = Rotation.from_rotvec([0.006, 0.008, -0.009]).as_matrix()
    current = centers @ rotation.T + shift + rng.normal(0, 0.002, centers.shape)
    local = LocalPlanes(current, normals @ rotation.T, ~missing)
    votes = np.full((n, len(TIMES)), HIT, dtype=np.uint8)
    votes[candidate, -8:] = FREE
    ledger = Ledger(TIMES[-1], votes, TIMES, np.zeros((len(TIMES), 3)))
    decision, stats = verify(planes, ledger, candidate, local, np.zeros(3))
    expected = -rotation.T @ shift
    delta = np.asarray(stats["correction"])
    return dict(
        positives=int(missing.sum()), static=int((candidate & ~missing).sum()),
        tp=int((decision["i"] & missing).sum()), fp=int((decision["i"] & ~missing).sum()),
        protected=int((candidate & decision["corrected"]).sum()),
        rank=stats["rank"], ready=stats["ready"], accepted=stats["accepted"],
        translation_error_mm=float(1000 * np.linalg.norm(delta[3:] - expected)),
        rotation_error_mrad=float(1000 * np.linalg.norm(delta[:3] + [0.006, 0.008, -0.009])),
        before=stats["before"], after=stats["after"],
    )


def gradient_cases(seed):
    """相同质心集合的正确时序与置乱时序对照，另含真正静止。"""
    rng = np.random.default_rng(seed)
    t = TIMES - TIMES[0]
    sweep = np.column_stack([0.20 * np.minimum(t, 3), 0.22 * np.maximum(t - 3, 0), t * 0])
    bend = sweep + rng.normal(0, 0.008, sweep.shape)
    straight = np.column_stack([t * 0.12, t * 0, t * 0]) + rng.normal(0, 0.008, sweep.shape)
    result = {}
    for key, centers in dict(straight=straight, bend=bend, shuffled=rng.permutation(bend),
                             static=rng.normal(0, 0.008, sweep.shape)).items():
        fit = fit_gradient(t, centers)
        result[key] = dict(accepted=fit.accepted, piecewise=fit.piecewise,
                           linear_r2=fit.constant_speed_r2, r2=fit.r2, speed=fit.speed)
    return result


def trials():
    """对同一组抖动种子跑所有对照，保留逐种子结果以便复核。"""
    seeds = range(12)
    return dict(
        sweeps={case: [classify_sweep(case, i) for i in seeds] for case in CASES},
        drift={name: [drift_case(i, mixed, degenerate) for i in seeds]
               for name, mixed, degenerate in (("static", False, False), ("mixed", True, False),
                                                ("single_wall", True, True))},
        gradients=[gradient_cases(i) for i in seeds],
        measured_drift={
            name: [drift_scan(i, shift, moving, room) for i in seeds]
            for name, shift, moving, room in (("stationary", False, False, True),
                                               ("drift", True, False, True),
                                               ("moved", False, True, True),
                                               ("mixed", True, True, True),
                                               ("single_wall", True, True, False))
        },
    )


def _panel(center, axis, tangent, width, height, spacing):
    """以面内正交坐标构造历史格和更密的独立测量。"""
    x, y = np.meshgrid(np.arange(-width, width + 1), np.arange(-height, height + 1))
    return (np.asarray(center) + x.reshape(-1, 1) * spacing * np.asarray(axis)
            + y.reshape(-1, 1) * spacing * np.asarray(tangent))


def drift_scan(seed, shifted, moving, room):
    """整帧位置偏差也作用于雷达原点。对斜视面，法向偏移会放大量程差。"""
    rng = np.random.default_rng(seed)
    x, y, z = np.eye(3)
    anchors, dense = [], []
    if room:
        for origin, a, b in [
            ((-3.6, 0., 0.), y, z),
            ((0., -3.6, 0.), x, z),
            ((-2.4, 3., 0.), x, np.array([0., -0.6, 0.8])),
        ]:
            centers = _panel(origin, a, b, 4, 3, 0.30)
            anchor = faces(centers, np.cross(a, b))
            anchor[:, 9:11] = [0.125, 0.08]
            anchors.append(anchor)
            dense.append(_panel(origin, a, b, 32, 26, 0.05))
    boards, measurements = [], []
    for level in (0.78, -0.78):
        origin = (1.55, 3.2, level)
        boards.append(faces(_panel(origin, y, z, 3, 2, 0.125), x))
        measurements.append(_panel(origin, y, z, 33, 19, 0.032))
    n = len(boards[0])
    planes = np.vstack(boards + anchors)
    scans = []
    for stamp in TIMES:
        sensor = np.array([0., -0.36 + stamp * 0.12, 0.])
        shift = x * 0.23 if stamp >= 4 and shifted else 0
        lower = measurements[1]
        if stamp >= 4 and moving:
            lower = sensor + 1.40 * (lower - sensor)
        points = np.vstack([measurements[0], lower, *dense])
        points += rng.normal(0, 0.002, size=points.shape)
        scans.append(Scan(stamp, sensor + shift, points + shift))
    local = np.vstack([s.points for s in scans[-2:]])
    decisions, _, pose, _, _ = decide(planes, 6., scans[-1].origin, scans, local)
    moved = np.zeros(len(planes), dtype=bool)
    moved[n:2*n] = moving
    metrics = dict(
        rank=pose["rank"], ready=pose["ready"], accepted=pose["accepted"],
        delta=pose["correction"], positives=int(moved.sum()), negatives=int((~moved).sum()),
        before=pose["before"], after=pose["after"],
    )
    metrics["protected"] = int((decisions["corrected"] & decisions["g"] & ~moved).sum())
    for key in ("d", "e", "f", "g", "i"):
        metrics[key] = dict(tp=int((decisions[key] & moved).sum()),
                            fp=int((decisions[key] & ~moved).sum()))
    return metrics
