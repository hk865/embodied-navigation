"""以实测轨迹相邻增量作为先验，加入整片场景的跨帧平面因子。单向离线，不改在线地图。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.planar_ba import refine_poses_oriented_planar_ba
from observations import Training, read_laser
from plane_feedback import ablations
from pose_loop import make_graph


def odometry_edges(initial, segment_starts):
    """多趟独立行走之间不伪造里程计。闭合由共同的平面观测提供。"""
    boundaries = set(segment_starts)
    return [dict(a=i, b=i+1, T=relative)
            for i, relative in enumerate(np.linalg.inv(initial[:-1]) @ initial[1:])
            if i+1 not in boundaries]


def refine(capture, poses, dest):
    """联合相邻位姿增量和跨帧平面约束，保存离线精化轨迹。"""
    training = Training.open(capture)
    initial = training.poses(poses)
    visits = capture/"visits.json"
    segment_starts = [part["start"] for part in load_json(visits)["segments"]] if visits.is_file() else [0]
    chain = odometry_edges(initial, segment_starts)
    clouds = [read_laser(capture, key).astype(float) for key in training.keys]
    graph = make_graph(initial, chain, [])
    params = dict(ablations())["thin"]
    solution = refine_poses_oriented_planar_ba(graph, clouds, **params)
    if not solution.used_cpp:
        raise RuntimeError("当前环境缺少定向平面后端")
    info = {k: v for k, v in vars(solution).items() if k != "poses"}
    atomic_write_json(dest.with_suffix(".receipt.json"), dict(input=sha256_file(poses), params=params,
                                                              segment_starts=list(segment_starts), **info), indent=2)
    atomic_write_json(dest, {k: p.tolist() for k, p in zip(training.keys, solution.poses)})
    print(dest.name, info, flush=True)
    return np.stack(solution.poses)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "poses", "dest"):
        cli.add_argument(name, type=Path)
    refine(**vars(cli.parse_args()))
