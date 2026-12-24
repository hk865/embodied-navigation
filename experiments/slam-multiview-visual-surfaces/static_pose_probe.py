"""给留出扫描施加已知扰动，用同一组对应关系检验一次点面校正。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file

from static_archive import Archive


def one_step(points, centers, normals, initial):
    """每面一条约束，固定 3 cm Huber 尺度。无完整六自由度约束时拒判。"""
    if len(points) < 6:
        return None
    residual = np.einsum("ij,ij->i", points - centers, normals)
    jac = np.column_stack((normals, np.cross(points, normals)))
    weight = np.sqrt(0.03 / np.maximum(np.abs(residual), 0.03))
    step, _, rank, _ = np.linalg.lstsq(jac * weight[:, None], -weight * residual, rcond=None)
    if rank < 6:
        return None
    return se3_exp(step) @ initial


def pose_error(corrected):
    """在当前惯导原点量取平移模长和旋转角。"""
    return (float(np.linalg.norm(corrected[:3, 3]) * 1000),
            float(np.degrees(Rotation.from_matrix(corrected[:3, :3]).magnitude())))


def perturbations():
    """三轴正负方向分别施加平移或旋转，另测无扰动偏置。"""
    yield "zero", np.zeros(6)
    for i, axis in enumerate(np.eye(6)):
        for sign in (1, -1):
            if i < 3:
                yield "translation", axis * sign * 0.05
            else:
                yield "rotation", axis * sign * np.deg2rad(1.0)


def probe(archive, start, frames, selected):
    """围绕当前惯导原点扰动，按训练基准关联一次。所有实验臂共享关联。"""
    center, normal = frames["center"], frames["normal"]
    refined, rotated = frames["refined_center"], frames["refined_normal"]
    tree = cKDTree(center)
    masks = {"pca": np.ones(len(center), bool), "visual": np.ones(len(center), bool)}
    for k in selected.files:
        if k.startswith("use_"):
            mask = np.zeros(len(center), bool)
            mask[selected[k]] = True
            masks[k[4:]] = mask
    for i in frames["seq"]:
        scan = archive.frame(int(i), start)
        pivot = (inverse_transform(archive.poses[start - 1]) @ archive.poses[i - 1])[:3, 3]
        zero = {}
        for kind, delta in perturbations():
            initial = se3_exp(delta)
            xyz = transform_points(initial, scan.xyz - pivot)
            dist, ix = tree.query(xyz + pivot)
            take = dist <= 0.30
            ix = ix[take]
            count = np.bincount(ix, minlength=len(center))
            sums = np.column_stack([np.bincount(ix, weights=col, minlength=len(center))
                                    for col in xyz[take].T])
            results, support, paired = {}, {}, {}
            for key, mask in masks.items():
                use = mask & (count > 0)
                points = sums[use] / count[use, None]
                centers, normals = (refined, rotated) if key == "visual" else (center, normal)
                corrected = one_step(points, centers[use] - pivot, normals[use], initial)
                if kind == "zero":
                    zero[key] = corrected
                results[key] = None if corrected is None else pose_error(corrected)
                # 同一扫描的无扰动输出仅作事后对照，不参与求解。
                paired[key] = (None if corrected is None or zero[key] is None
                               else pose_error(inverse_transform(zero[key]) @ corrected))
                support[key] = len(points)
            yield dict(start=start, seq=int(i), kind=kind, delta=delta.tolist(), support=support, errors=results, paired=paired)


def summarize(rows, keys, field="errors"):
    """同一组比较只使用各臂均可求解的扰动，单列失败数和各窗结果。"""
    scores = {}
    for kind in ("zero", "translation", "rotation"):
        group = [r for r in rows if r["kind"] == kind]
        eligible = [r for r in group if all(r[field][k] is not None for k in keys)]
        arms = {}
        for k in keys:
            arm = dict(fail=sum(r[field][k] is None for r in group))
            if eligible:
                e = np.array([r[field][k] for r in eligible])
                arm.update(rms=np.sqrt(np.mean(e**2, axis=0)).tolist(),
                           median=np.median(e, axis=0).tolist(), p95=np.percentile(e, 95, axis=0).tolist(),
                           mean_support=float(np.mean([r["support"][k] for r in eligible])))
            arms[k] = arm
        scores[kind] = dict(total=len(group), common=len(eligible), arms=arms)
    return scores


def evaluate(archive, source, selection, out):
    """对留出扫描施加已知扰动，核验一次点面校正的作用。"""
    out.mkdir(parents=True, exist_ok=False)
    inputs = load_json(selection / "scores.json")["windows"]
    groups = dict(refinement=["pca", "visual"],
                  selection=["all", "scatter", "sensitivity", "sum", "balanced", "diverse"])
    pooled, windows = [], {}
    for name, row in inputs.items():
        a, b = source / (name + ".npz"), selection / (name + ".npz")
        if sha256_file(a) != row["source"] or sha256_file(b) != row["selected"]:
            raise ValueError(f"冻结面元或筛选数组已改变 {name}")
        with np.load(a, allow_pickle=False) as f, np.load(b, allow_pickle=False) as s:
            rows = list(probe(archive, int(name.split("-")[1]), f, s))
        windows[name] = {k: summarize(rows, keys) for k, keys in groups.items()}
        pooled.extend(rows)
    scores = {k: summarize(pooled, keys) for k, keys in groups.items()}
    paired = {k: summarize(pooled, keys, "paired") for k, keys in groups.items()}
    atomic_write_json(out / "steps.json", pooled, allow_nan=False)
    atomic_write_json(out / "scores.json", dict(source=inputs, archive=archive.hashes, windows=windows,
                                               scores=scores, paired=paired, units=["mm", "deg"]), indent=2, allow_nan=False)
    for name, group in scores.items():
        for kind, g in group.items():
            print(name, kind, g["common"], g["total"], {
                k: np.round(a["rms"], 4).tolist() for k, a in g["arms"].items() if "rms" in a})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "source", "selection", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    evaluate(Archive(args.archive), args.source, args.selection, args.output)
