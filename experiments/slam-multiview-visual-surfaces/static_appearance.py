"""追加的未用时窗研究。固定激光平面，只改变已可见训练纹理的合并权重。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json
from static_archive import Archive
from static_evaluate import WINDOWS, prepare, summary
from static_planes import latest_color, render_samples


# 使用首轮相邻两窗间的空白区段，训练 64 帧，预测后续 8 帧。
GAPS = tuple((cut+8, cut+72) for _, cut in WINDOWS[1:-1])
NAMES = ("latest", "median", "time_view", "time_view_robust")


def predict(colors: np.ndarray, points: np.ndarray, sources: np.ndarray, times: np.ndarray, target: np.ndarray):
    """基线复制最近可见训练色；加权方案以一秒和约六度为衰减尺度。"""
    recent = latest_color(colors)
    direction = points[None] - np.vstack((sources, target))[:, None]
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    angular = np.linalg.norm(direction[:-1] - direction[-1], axis=2)
    logits = (times - times[-1])[:, None] * 1e-9 - 0.5 * (angular / 0.1)**2
    logits[~np.isfinite(colors)] = -np.inf
    weight = np.exp(logits - logits.max(axis=0))
    values = np.nan_to_num(colors)
    ordinary = (weight * values).sum(axis=0) / weight.sum(axis=0)
    # 在最近可见观测附近保留小幅颜色差，控制曝光或遮挡引起的大幅改变。
    weight /= 1.0 + ((values - recent) / 30.0)**2
    robust = (weight * values).sum(axis=0) / weight.sum(axis=0)
    return np.stack([recent, np.nanmedian(colors, axis=0), ordinary, robust])


def image_statistics(errors: np.ndarray):
    """按可见像素的颜色误差汇总画质。"""
    result = {}
    for name, e in zip(NAMES, errors):
        m = summary(e, np.ones(e.shape, bool))
        if m["n"] and m["rmse"] > 0:
            m["psnr_db"] = 20 * np.log10(255 / m["rmse"])
        result[name] = m
    return result


def gap(archive: Archive, start: int, cut: int, path: Path):
    """在留出时窗比较固定激光面的纹理合并策略。"""
    base, _, _, views, xyz, ids, evidence = prepare(archive, start, cut)
    origins = np.stack([inverse_transform(v.frame.cam_from_local)[:3, 3] for v in views])
    stamps = np.array([v.frame.stamp for v in views])
    frames = []
    total_pixels = 0
    for i in range(cut, cut + 8):
        f = archive.frame(i, start)
        if f.stamp <= evidence["train_end_ns"]:
            raise ValueError("训练与留出时间重叠")
        pixels, points, color = render_samples(f.camera, f.cam_from_local, f.gray.shape, xyz, ids, base, views)
        eye = inverse_transform(f.cam_from_local)[:3, 3]
        prediction = predict(color, points, origins, stamps, eye)
        if not np.isfinite(prediction).all():
            raise ValueError("共同掩码下出现无效预测")
        total_pixels += f.gray.size
        frames.append((pixels, points, color, prediction, f.gray.ravel()[pixels], eye, f.stamp))
    pixel, point, color, pred, gray, eye, stamp = zip(*frames)
    raw = dict(seq=np.arange(cut, cut+8), stamp=stamp, target_eye=eye, source_eye=origins, source_stamp=stamps,
               source_image=evidence["training_images"], source_laser=evidence["training_scans"],
               scan_edges=np.cumsum([0] + [len(p) for p in pixel]), total_pixels=total_pixels,
               pixels=np.concatenate(pixel), points=np.concatenate(point), colors=np.hstack(color),
               prediction=np.hstack(pred), gray=np.concatenate(gray))
    np.savez_compressed(path, **raw)
    return raw["prediction"] - raw["gray"], total_pixels


def main():
    """读取观测档案并输出各个留出时窗的外观对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    archive = Archive(args.archive)
    results = {}
    scores = []
    total = 0
    for start, cut in GAPS:
        error, pixels = gap(archive, start, cut, args.out / f"start-{start}.npz")
        results[start] = dict(training=[start, cut-1], heldout=[cut, cut+7], total_pixels=pixels,
                              image=image_statistics(error))
        scores.append(error)
        total += pixels
    atomic_write_json(args.out / "scores.json", dict(archive=archive.hashes, windows=results, pixels=total,
                      overall=image_statistics(np.hstack(scores))), indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
