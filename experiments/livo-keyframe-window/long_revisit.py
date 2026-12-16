"""用既有双层楼归档单独检验长时回访提议，冻结候选之后才读真值。"""
import argparse
import json
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry import transform_points
from embodied_navigation.localization_mapping.backend.evaluation import load_map_keyframes
from embodied_navigation.localization_mapping.probability_map.keyframe_window import greedy_views
from embodied_navigation.planning.exploration.route_information import voxel_keys


def shortlist(times, poses, bodies):
    picks = []
    centers = poses[:, :3, 3]
    cells = {}
    for i in np.flatnonzero(times >= times[0] + 120):
        cut = int(np.searchsorted(times, times[i] - 120, side="right"))
        distances = np.linalg.norm(centers[:cut] - centers[i], axis=1)
        pool = np.flatnonzero(distances <= 1.5)
        if not len(pool):
            continue
        for j in [i, *pool]:
            if j not in cells:
                cells[j] = voxel_keys(transform_points(poses[j], bodies[j]), .5)
        overlap = {j: cells[i] & cells[j] for j in pool}
        best, = greedy_views(overlap, times, 1)
        selected = dict(distance=int(np.argmin(distances)), overlap=int(best))
        if len(overlap[best]) >= .05*len(cells[i]):
            selected["gated"] = int(best)
        picks.append((int(i), selected))
    return picks


def grade(times, truth, picks):
    result = {}
    eligible = np.flatnonzero(times >= times[0] + 120)
    revisit = sum(any(np.linalg.norm(truth[times <= times[i] - 120] - truth[i], axis=1) <= 1.5)
                  for i in eligible)
    for arm in ("distance", "overlap", "gated"):
        pairs = [(i, p[arm]) for i, p in picks if arm in p]
        correct = sum(int(np.linalg.norm(truth[i]-truth[j]) <= 1.5) for i, j in pairs)
        result[arm] = dict(proposed=len(pairs), correct=correct, wrong=len(pairs)-correct)
    return dict(eligible=len(eligible), revisit=revisit, **result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map", type=Path)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    frames = load_map_keyframes(args.map)
    raw = np.stack([k.T_odom_body for k in frames])
    times = np.array([k.stamp_ns * 1e-9 for k in frames])
    assert min(len(k.points_lidar) for k in frames) >= 1024
    bodies = [k.points_body()[np.linspace(0, len(k.points_lidar)-1, 1024, dtype=int)] for k in frames]
    with np.load(args.metrics) as metrics:
        np.testing.assert_allclose(metrics["stamps_s"], times, atol=1e-8, rtol=0)
        shift = np.eye(4)
        shift[:3, 3] = metrics["imu_in_base_xyz"]
        inv = np.linalg.inv(metrics["A_init"])
        np.testing.assert_allclose(inv @ metrics["frontend_aligned_init_poses"] @ shift, raw, rtol=0, atol=1e-8)
        corrected = inv @ metrics["final_aligned_init_poses"] @ shift
        picks = {name: shortlist(times, poses, bodies) for name, poses in
                 (("raw", raw), ("final", corrected))}
        truth = metrics["truth_poses"][:, :3, 3]
        print(json.dumps({k: grade(times, truth, v) for k, v in picks.items()}, indent=2))


if __name__ == "__main__":
    main()
