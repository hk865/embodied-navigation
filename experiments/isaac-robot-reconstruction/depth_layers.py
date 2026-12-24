"""只用于事后评分。对照传感器深度、原场景网格首交与重建首交，不替换原始主指标。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from assessment import HeldOut
from observations import beam_measurements, read_beams, read_depth
from surface_mesh import FirstReturn, load


class Reference:
    """对静态原场景分别查询双面首交及移除指定材质后的交点。"""

    def __init__(self, scene, anchor, material):
        labels = load_json(scene/"prims.json")["prims"]
        with np.load(scene/"scene.npz") as source:
            vertices = transform_points(anchor, source["vertices"]).astype(np.float32)
            faces = source["faces"]
            selected = np.array([p["material"] == material for p in labels])
            self.selected = selected[source["index"]]
        if not self.selected.any() or self.selected.all():
            raise ValueError("所查材质必须在已导出的场景中，且需有其他材质的背景")
        colors = np.zeros_like(vertices, dtype=np.uint8)
        self.whole = FirstReturn(TriangleMesh(vertices, faces, colors))
        self.other = FirstReturn(TriangleMesh(vertices, faces[~self.selected], colors))
        self.names = [p["prim"] for p in labels if p["material"] == material]

    def cast(self, pose, rays, origins):
        """沿给定射线查询参考场景的首交与背景深度。"""
        depth, face, _ = self.whole.cast(pose, rays, origins)
        first = (face >= 0) & self.selected[face]
        # 只有首交落在目标材质的射线在移除该材质后才可能改变。
        background = np.zeros_like(depth)
        if first.any():
            offset = None if origins is None else origins[first]
            background[first] = self.other.cast(pose, rays[first], offset)[0]
        return depth, first, background


def accumulate(values, prefix, prediction, reference, mask):
    """分母保留参考有效而网格无返回的射线，毫米误差只在两侧皆命中时累计。"""
    valid = mask & (reference > 0)
    hit = valid & (prediction > 0)
    error = np.abs(prediction[hit].astype(np.float64)-reference[hit])*1000
    total = values[prefix]
    total["n"] += int(valid.sum())
    total["hits"] += len(error)
    total["within_cm"] += int(np.count_nonzero(error <= 10.))
    total["abs_mm"] += float(error.sum())
    total["square_mm"] += float(np.square(error).sum())


def summarize(values):
    """按深度层汇总各组有效射线的误差。"""
    table = {}
    for k, row in values.items():
        n, hits = row["n"], row["hits"]
        table[k] = dict(n=n, hits=hits, ok10=row["within_cm"]/n if n else None,
                        mae_mm=row["abs_mm"]/hits if hits else None,
                        rmse_mm=(row["square_mm"]/hits)**.5 if hits else None)
    return table


def compare(values, measured, predicted, first, panel, other):
    """对同一束分开记录几何与传感器吻合率，漏测不算作米级错面。"""
    valid = measured > 0
    hit = valid & (predicted > 0)
    large = hit & (np.abs(predicted-measured) > .5)
    accumulate(values, "map_sensor", predicted, measured, valid)
    accumulate(values, "map_first", predicted, first, valid)
    accumulate(values, "sensor_first", measured, first, valid)
    accumulate(values, "other_map_sensor", predicted, measured, ~panel & (first > 0))
    accumulate(values, "panel_map_sensor", predicted, measured, panel)
    accumulate(values, "panel_map_first", predicted, first, panel & valid)
    accumulate(values, "panel_sensor_first", measured, first, panel & valid)
    accumulate(values, "panel_sensor_behind", measured, other, panel & valid)
    squared = np.square(predicted[large].astype(float)-measured[large])
    return Counter(total=int(valid.sum()), missed=int((valid & ~hit).sum()), panels=int((valid & panel).sum()),
                   large=int(large.sum()), on_panel=int((large & panel).sum()),
                   map_on_first=int((large & panel & (np.abs(predicted-first) <= .01)).sum()),
                   behind=int((large & panel & (other > 0) & (np.abs(measured-other) <= .01)).sum()),
                   squared_large_m2=float(squared.sum()), squared_panel_m2=float(squared[panel[large]].sum()))


def audit(held, model, scene, camera, estimates=None):
    """固定真实曝光与原场景，只在重建网格上允许使用估计机位。"""
    table = defaultdict(Counter)
    frames, counts = {}, Counter()
    for key, pose in (held.poses if camera else held.laser_poses).items():
        if camera:
            measured = read_depth(held.root, key).ravel()
            rays, origins = held.rays.reshape(-1, 3), None
        else:
            ends, origins = read_beams(held.root, key)
            rays, measured = beam_measurements(ends, origins)
        matrix = np.array(pose)
        first, selected, behind = scene.cast(matrix, rays, origins)
        query = np.array(estimates[key]) if camera and estimates is not None else matrix
        predicted = model.cast(query, rays, origins)[0]
        frames[key] = compare(table, measured, predicted, first, selected, behind)
        counts.update(frames[key])
    return dict(groups=summarize(table), counts=counts, frames=frames)


def evaluate(reference, anchor, mesh, output, material, captures, estimate=None):
    """以第一趟坐标系的评分位姿查询相机光轴深度和留出激光束的独立量程。"""
    if estimate and len(captures) != 1:
        raise ValueError("按估计机位评测时请逐趟指定，以免不同录包中的同名帧混用")
    estimates = load_json(estimate) if estimate else None
    with np.load(anchor) as truth:
        scene = Reference(reference, truth["anchor"], material)
    model = FirstReturn(load(mesh))
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output/"source.json", dict(
        material=material, primitives=scene.names, mesh=sha256_file(mesh),
        source=sha256_file(reference/"scene.npz"), labels=sha256_file(reference/"prims.json"),
        anchor=sha256_file(anchor)), indent=2)
    for i, capture in enumerate(captures):
        held = HeldOut(capture, 1)
        modes = ("camera",) if estimate else ("camera", "lidar")
        if estimate and estimates.keys() != held.poses.keys():
            raise ValueError("估计相机和留出机位的帧号不一致")
        for mode in modes:
            report = audit(held, model, scene, mode == "camera", estimates)
            if estimate:
                report["estimate"] = sha256_file(estimate)
            report["poses"] = sha256_file(capture/("withheld.json" if mode == "camera" else "beam_poses.json"))
            atomic_write_json(output/f"{i}_{mode}.json", report, indent=2)
            print(i, mode, report["counts"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "anchor", "mesh", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--material", required=True)
    cli.add_argument("--estimate", type=Path, help="单趟重建的估计相机，仅评估相机通道")
    cli.add_argument("captures", type=Path, nargs="+")
    evaluate(**vars(cli.parse_args()))
