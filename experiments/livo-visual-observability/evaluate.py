"""批量评分视觉块选择器及历史支持约束。"""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from embodied_navigation.localization_mapping.visual_observability import (
    blocks, photo_rows, select, solve, supported,
)
from stimulus import CAM, COMMON, SCALE, SIGMA, snapshot, synthetic

SCENES = ("rich", "weak_texture", "periodic", "occlusion", "crossing", "restart", "depth", "exposure")
RULES = ("grid", "norm", "weak", "conditional")
BUDGET = 8


def evaluate(scene, seed, s, model="joint"):
    # 量纲归一的几何信息由点面约束确定，不使用光度数据选取评估方向。
    laser = s.lidar / .02
    values, vectors = np.linalg.eigh(laser.T @ laser)
    u = vectors[:, 0]
    shared = COMMON if model != "independent" else 0.
    offset_std = 5. if model != "fixed_exposure" else 1.e-4
    base = np.diag(np.r_[np.full(6, 1. / .015**2), 1. / offset_std**2])
    base[:6, :6] += laser.T @ laser
    rhs = np.r_[laser.T @ (s.lidar_obs / .02), 0.]
    h = blocks(photo_rows(s.points, s.gradient, CAM) * SCALE, SIGMA, shared)
    z = np.linalg.solve(np.linalg.cholesky(SIGMA**2*np.eye(4) + shared**2),
                        s.photo_obs.T).T
    pools = {"all": s.valid}
    if s.history is not None:
        pools["supported"] = s.valid & supported(s.depth, s.history)
    for method in ["geometry", *RULES]:
        for gate, mask in pools.items():
            if method == "geometry" and gate != "all":
                continue
            start = perf_counter_ns()
            ids = np.empty(0, int) if method == "geometry" else select(
                method, mask, s.gradient, s.cell, h, base, u, BUDGET)
            cost_us = (perf_counter_ns() - start) / 1000.
            error = solve(ids, base, rhs, h, z)[:6] - s.truth
            yield dict(
                scene=scene, seed=seed, model=model, gate=gate, method=method,
                candidates=int(mask.sum()), rows=len(ids)*4, select_us=cost_us,
                motion_rows=int(s.moving[ids].sum())*4 if s.moving is not None else None,
                skew_ms=s.skew_ms, eig_ratio=values[0]/values[1],
                axial_mm=1000 * abs(u @ error),
                rest_mm=1000 * np.linalg.norm(error - (u @ error)*u),
                position_mm=1000 * np.linalg.norm(error[:3]),
                angle_deg=np.degrees(np.linalg.norm(error[3:]*SCALE[3:])),
            )


def trials(inputs):
    for scene in SCENES:
        for i in range(64):
            seed = 72410+i
            s = synthetic(scene, np.random.default_rng(seed))
            yield from evaluate(scene, seed, s)
            if scene == "rich":
                yield from evaluate(scene, seed, s, "independent")
            if scene == "exposure":
                yield from evaluate(scene, seed, s, "fixed_exposure")
    for path in sorted(inputs.glob("*.npz")):
        scene, i = path.stem.split("_")
        seed = int(i)+11301
        yield from evaluate(scene, seed, snapshot(path, np.random.default_rng(seed)))


def run(factory, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as fp:
        rows = factory(args.inputs)
        first = next(rows)
        writer = csv.DictWriter(fp, first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


if __name__ == "__main__":
    run(trials, __doc__)
