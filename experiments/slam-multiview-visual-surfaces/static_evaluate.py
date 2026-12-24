"""真实观测流的前缀建图和留出预测。选帧、训练和评分严格分开。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json
from static_archive import Archive
from static_planes import lidar_pca, refine, render, training_views


# 首窗重用历史高斯报告的时序切分；后续每隔 160 帧开一独立窗口。
WINDOWS = ((1, 149),) + tuple((i, i+80) for i in range(201, 1700, 160))


def prepare(archive: Archive, start: int, cut: int):
    """拒收帧的激光点不能通过深度缓冲或视角采样间接进入地图。"""
    laser = [i for i in range(start, cut) if archive.records[i-1][0][22]]
    image = np.linspace(start, cut-1, num=16, dtype=int).tolist()
    frames = {i: archive.frame(i, start) for i in sorted(set(laser + image))}
    base, basis, cov, xyz, plane_ids, moments = lidar_pca([frames[i] for i in laser])
    views = training_views([frames[i] for i in image], xyz)
    evidence = dict(
        training_scans=laser, training_images=image, train_end_ns=frames[cut-1].stamp,
        laser_point_count=len(xyz), center=base.center, normal=base.normal,
        **moments,
    )
    return base, basis, cov, views, xyz, plane_ids, evidence


def train(archive: Archive, start: int, cut: int):
    """视觉几何后验由固定前缀生成，不影响后续的纯纹理实验。"""
    base, basis, cov, views, xyz, plane_ids, evidence = prepare(archive, start, cut)
    posterior, quality = refine(base, basis, cov, views)
    evidence.update(refined_center=posterior.center, refined_normal=posterior.normal, **quality)
    return base, posterior, views, xyz, plane_ids, evidence


def evaluate_window(archive: Archive, start: int, cut: int, path: Path):
    """冻结前缀建图结果，再对留出时窗计算几何与外观误差。"""
    base, posterior, views, xyz, plane_ids, evidence = train(archive, start, cut)
    tree = cKDTree(base.center)
    records = []
    for index in range(cut, cut+8):
        f = archive.frame(index, start)
        if f.stamp <= evidence["train_end_ns"]:
            raise ValueError("留出帧时间与训练前缀存在重叠")
        # 渲染函数看不到留出图像、静态标记、激光、曝光参数或前端地图。
        args = (f.camera, f.cam_from_local, f.gray.shape, xyz, plane_ids)
        latest, multi = render(*args, base, views)
        _, refined = render(*args, posterior, views)
        # 独立几何评测。关联固定在训练 PCA 的最近质心，绝不按候选残差择优。
        distance, label = tree.query(f.xyz)
        label[distance > 0.30] = -1
        errors = np.stack([np.sum((f.xyz - p.center[label]) * p.normal[label], axis=1)
                           for p in (base, posterior)])
        errors[:, label == -1] = np.nan
        records.append(dict(
            seq=f.seq, stamp=f.stamp, pose=f.cam_from_local, gray=f.gray.ravel(),
            prediction=np.stack([latest, multi, refined]), error_mm=errors * 1000,
            label=label, changed=(label >= 0) & (evidence["choice"][label] != 0),
        ))
    keydata = {k: np.stack([r[k] for r in records]) for k in ("seq", "stamp", "pose", "gray", "prediction")}
    for k in ("label", "error_mm", "changed"):
        keydata[k] = np.concatenate([r[k] for r in records], axis=-1)
    keydata["scan_edges"] = np.cumsum([0] + [len(r["label"]) for r in records])
    np.savez_compressed(path, **evidence, **keydata)
    return keydata, evidence


def summary(errors, valid):
    """分母、绝对和、平方和与尾部。空集合保持空值，不能当作零误差。"""
    err = np.abs(np.asarray(errors[valid], dtype=np.float64))
    n = len(err)
    if not n:
        return dict(n=0, rmse=None, mae=None)
    squares = err ** 2
    tail = max(1, int(np.ceil(0.05 * n)))
    largest = np.partition(squares, n-tail)[-tail:]
    return dict(n=n, sae=err.sum(), sse=squares.sum(), mae=err.mean(), rmse=np.sqrt(squares.mean()),
                p95=np.percentile(err, 95), p99=np.percentile(err, 99), worst_5pct_rmse=np.sqrt(largest.mean()))


def score(records):
    """对各臂交集逐点、逐像素聚合，另列独立命中率。"""
    errors = np.concatenate([d["error_mm"] for d in records], axis=1)
    changed = np.concatenate([d["changed"] for d in records])
    common = np.isfinite(errors).all(axis=0)
    intensity = np.concatenate([d["prediction"] - d["gray"][:, None, :] for d in records])
    image_mask = np.isfinite(intensity).all(axis=1)
    stats = dict(total_points=len(changed), common_points=int(common.sum()), updated_points=int(changed.sum()),
                 total_pixels=image_mask.size, common_pixels=int(image_mask.sum()), geometry_mm={}, image={})
    for name, error in zip(("pca", "visual"), errors):
        stats["geometry_mm"][name] = dict(full=summary(error, common), updated=summary(error, common & changed))
    for i, name in enumerate(("latest", "multiview", "visual")):
        e = intensity[:, i, :]
        metrics = summary(e, image_mask)
        if metrics["n"] and metrics["rmse"] > 0:
            metrics["psnr_db"] = 20 * np.log10(255.0 / metrics["rmse"])
        stats["image"][name] = dict(hits=int(np.isfinite(e).sum()), common=metrics)
    return stats


def main():
    """按指定的建图和留出边界执行静态表面对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    archive = Archive(args.archive)
    results = {}
    raw = []
    for start, cut in WINDOWS:
        keydata, evidence = evaluate_window(archive, start, cut, args.out / f"start-{start}.npz")
        raw.append(keydata)
        results[start] = dict(
            train=[start, cut-1], heldout=[cut, cut+7],
            first_heldout_ns=int(keydata["stamp"][0]), last_train_ns=evidence["train_end_ns"],
            n_points=evidence["laser_point_count"], n_cells=len(evidence["choice"]),
            qualified=int((evidence["views_paired"] >= 2).sum()),
            changed=int((evidence["choice"] != 0).sum()), scores=score([keydata]),
        )
        print(start, results[start]["qualified"], results[start]["changed"], flush=True)
    output = dict(
        files=archive.hashes, camera=vars(archive.camera), T_cam_imu=archive.extrinsic.tolist(),
        stream_frames=len(archive.records), windows=results, overall=score(raw), extra=score(raw[1:]),
        elapsed_s=time.monotonic() - started,
    )
    atomic_write_json(args.out / "scores.json", output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
