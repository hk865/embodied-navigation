"""在独立机位上评分。渲染实例编号仅在此处用来拆分误差。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file

from observations import Rig, beam_measurements, inside, read_beams, read_depth
from surface_mesh import FirstReturn, load


def scores(errors, total):
    """分母含所有可观测点。仅命中点上的误差与同时命中且准确的占比并报。"""
    val = np.abs(errors)*1000.
    if not total or not len(val):
        return dict(n=int(total), hits=0, coverage=0., ok10=0., ok30=0.)
    p50, p95 = np.percentile(val, [50, 95])
    return dict(n=int(total), hits=len(val), coverage=float(len(val)/total),
                ok10=float((val <= 10.).sum()/total), ok30=float((val <= 30.).sum()/total),
                front30=float((errors < -.03).sum()/total), rear30=float((errors > .03).sum()/total),
                mae_mm=float(val.mean()), rmse_mm=float(np.sqrt(np.mean(val*val))),
                p50_mm=float(p50), p95_mm=float(p95))


class HeldOut:
    """单独读取评分位姿、真值深度和实例；不向拟合侧暴露任何像素。"""

    def __init__(self, capture, step):
        self.root = capture
        self.step = step
        self.poses = load_json(capture / "withheld.json")
        info = load_json(capture / "training.json")
        self.region = np.array(info["region"])
        self.rig = Rig(*info["calibration"])
        self.rays = self.rig.rays(step)
        config = load_json(capture / "config.json")
        # 机器人图像可独立于扫描末端曝光，独立回放机位也可能只有评分深度。
        self.laser_poses = self.poses
        if "laser_poses" in config:
            self.laser_poses = load_json(capture / config["laser_poses"]) if config["laser_poses"] else {}
        if config.get("instances", True) is False:
            self.assets, self.structures = {}, {}
            return
        names = load_json(capture / "labels.json")
        self.assets = {m["prim"].split("/")[-1]: [idx for path, idx in names.items()
                                                if path.startswith(m["prim"] + "/")]
                       for m in config["arrangement"]}

        self.structures = {}
        if not self.assets:
            for name, prefixes in dict(chairs=("SM_Chair",), books=("SM_Book",), tables=("SM_Table",),
                                       floor=("SM_Floor",), glazing=("SM_Window", "SM_Blind"),
                                       walls=("SM_Wall", "SM_Column"), ceiling=("SM_Ceiling",)).items():
                self.structures[name] = [idx for path, idx in names.items()
                                         if path.startswith(tuple("/Root/"+p for p in prefixes))]

    def view(self, key, pose):
        """为留出帧准备给定位姿下的独立评测视图。"""
        z = read_depth(self.root, key)
        boundary = (cv2.dilate(z, np.ones((5, 5), np.uint8)) -
                    cv2.erode(z, np.ones((5, 5), np.uint8))) > .04
        s = self.step
        target = z[::s, ::s]
        world = transform_points(pose, self.rays*target[..., None])
        visible = (target > 0) & inside(world, self.region)
        edge = boundary[::s, ::s]
        groups = dict(all=visible, edge=visible & edge, interior=visible & ~edge)
        if not self.assets and not self.structures:
            return target, groups
        ids = cv2.imread(str(self.root / "instances" / (key+".png")), -1)
        for name, parts in {**self.assets, **self.structures}.items():
            groups[name] = visible & np.isin(ids[::s, ::s], parts)
        if len(self.assets) == 1:
            groups["base"] = visible & (world[..., 2] < .4)
            groups["upper"] = visible & (world[..., 2] >= .4)
        elif self.assets:
            groups["objects"] = np.logical_or.reduce([groups[name] for name in self.assets])
            groups["floor"] = visible & (world[..., 2] < .025) & ~groups["objects"]
        return target, groups


def geometry(capture, mesh_path, step, *, strata=None):
    """按指定射线采样步长评估网格几何。"""
    held = HeldOut(capture, step)
    mesh = load(mesh_path)
    bvh = FirstReturn(mesh)
    values = defaultdict(list)
    counts = defaultdict(int)
    frame_scores = {}
    predicted = 0
    bad_exterior = 0
    for i, (key, t) in enumerate(held.poses.items()):
        pose = np.array(t)
        target, groups = held.view(key, pose)
        depth = bvh.cast(pose, held.rays)[0].reshape(target.shape)
        hit = depth > 0.
        valid = groups["all"]
        predicted += int(hit.sum())
        bad_exterior += int((~valid & hit & (target > 0) & (depth < target-.03)).sum())
        groups["view_set_" + str(i % 3)] = valid
        if strata is not None:
            # 扩展覆盖实验仍保留原建模区域，完整视野按所有有效参考深度统计。
            label = strata[key]
            groups["full"] = target > 0
            groups["outside"] = groups["full"] & ~valid
            groups["region_" + label] = valid
            groups["full_" + label] = groups["full"]
        err = depth - target
        for name, mask in groups.items():
            values[name].append(err[mask & hit])
            counts[name] += mask.sum()
        frame_scores[key] = scores(err[valid & hit], valid.sum())
        if strata is not None:
            frame_scores[key]["stratum"] = label
            frame_scores[key]["full"] = scores(err[groups["full"] & hit], groups["full"].sum())
        if not held.laser_poses:
            continue
        laser, origins = read_beams(capture, key)
        rays, truth = beam_measurements(laser, origins)
        reference = np.asarray(held.laser_poses[key])
        roi = inside(transform_points(reference, laser), held.region)
        pred = bvh.cast(reference, rays[roi], None if origins is None else origins[roi])[0]
        values["laser"].append((pred - truth[roi])[pred > 0])
        counts["laser"] += int(roi.sum())
    groups = {k: scores(np.concatenate(v), counts[k]) for k, v in values.items() if counts[k]}
    return dict(mesh=sha256_file(mesh_path), holdout=sha256_file(capture / "withheld.json"), step=step,
                faces=mesh.num_faces, groups=groups, predicted=predicted,
                exterior_false=bad_exterior, frames=frame_scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("meshes", type=Path, nargs="+")
    parser.add_argument("--step", type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.meshes:
        result = geometry(args.capture, path, args.step)
        name = path.parent.name + "_" + path.stem
        atomic_write_json(args.out / (name+".json"), result, indent=2)
        groups = result["groups"]
        print(name, groups["all"], "雷达", groups.get("laser", {}).get("ok10"), flush=True)
