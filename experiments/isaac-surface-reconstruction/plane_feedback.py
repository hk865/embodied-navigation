"""保留同一张约束图，比较后端默认平面和平面厚度收紧后的离线姿态。"""

import argparse
from pathlib import Path

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.localization_mapping.backend.planar_ba import refine_poses_oriented_planar_ba
from observations import Training, read_laser
from pose_loop import make_graph


def ablations():
    """成组单独改变及逐项撤回，分别检验尺度、平整度、匹配、权重和窗口。"""
    groups = dict(scale=dict(voxel_m=.42),
                  flat=dict(plane_ratio_max=.02, plane_thickness_max_m=.009),
                  match=dict(min_normal_cos=.96, max_plane_offset_m=.026),
                  noise=dict(plane_sigma_m=.008),
                  window=dict(max_frames_per_cluster=48, outer_rounds=3))
    selected = {k: v for g in groups.values() for k, v in g.items()}
    for name, values in groups.items():
        yield "only_"+name, values
        yield "omit_"+name, {k: v for k, v in selected.items() if k not in values}
    yield "planes", {}
    yield "thin", selected


def compare(training, directory, controls):
    """在同一约束图上比较默认平面与收紧厚度后的轨迹。"""
    poses = training.poses(directory / "combined.json")
    chain = load_json(directory / "chain.json")
    extra = load_json(directory / "local.json") + load_json(directory / "revisits.json")
    clouds = [read_laser(training.root, key).astype(float) for key in training.keys]
    results = {}
    for name, settings in ablations():
        if name.startswith(("only_", "omit_")) != controls:
            continue
        graph = make_graph(poses, chain, extra)
        result = refine_poses_oriented_planar_ba(graph, clouds, **settings)
        if not result.used_cpp:
            raise RuntimeError("当前环境无法运行定向平面后端")
        atomic_write_json(directory / (name+".json"), {k: p.tolist() for k, p in zip(training.keys, result.poses)})
        results[name] = {k: v for k, v in vars(result).items() if k != "poses"}
        results[name]["settings"] = settings
        print(name, result.clusters_used, result.obs_used, result.wall_s, flush=True)
    atomic_write_json(directory / ("controls_report.json" if controls else "planes_report.json"), results, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("poses", type=Path)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    compare(Training.open(args.capture), args.poses, args.controls)
