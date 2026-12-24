"""复核 Go2 留存轨迹。只评分既有记录，不从最终网格反推测量或冒充原生三臂实验。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.trajectory_metrics import (
    position_errors,
    relative_pose_errors,
)


def support_labels(stamps: np.ndarray, intervals: list[dict]) -> np.ndarray:
    """旧发布器拒绝支撑的连续区间分别编号，避免相对误差跨越恢复帧。"""
    labels = np.zeros(len(stamps), dtype=int)
    for index, block in enumerate(intervals, 1):
        first, last = (round(block[field] * 1e9) for field in ("first", "last"))
        mask = (stamps >= first) & (stamps <= last)
        if np.any(labels[mask]) or mask.sum() != block["count"]:
            raise ValueError("冻结的支撑区间与时间轴不符")
        labels[mask] = index
    return labels


def rms(x: np.ndarray) -> float:
    """求误差样本的均方根。"""
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(estimate: np.ndarray, truth: np.ndarray, labels: np.ndarray) -> dict:
    """在经核对的 10 Hz 时间轴上计算机体系增量误差，首帧已对齐到原生 IMU。"""
    valid = labels > 0
    ate = 1000 * position_errors(estimate[valid, :3, 3], truth[valid, :3, 3])[0]
    result = dict(frames=len(ate), ate_mm=rms(ate), p95_mm=float(np.percentile(ate, 95)),
                  max_mm=float(ate.max()))
    for seconds in (1, 5):
        step = 10 * seconds
        start = np.flatnonzero(valid[:-step] & (labels[:-step] == labels[step:]))
        key = f"rpe_{seconds}s"
        if not len(start):
            result[key] = None
            continue
        dr, dt = relative_pose_errors(
            estimate[:, :3, :3], estimate[:, :3, 3], truth[:, :3, :3], truth[:, :3, 3],
            start, start + step,
        )
        result[key] = dict(pairs=len(start), mm=rms(np.linalg.norm(dt, axis=1)) * 1000,
                           deg=rms(np.degrees(Rotation.from_matrix(dr).magnitude())))
    return result


def evaluate(path: Path) -> dict:
    """保留异常退出与不完整趟次，拒绝把丢失的关键帧点云当作有效输入。"""
    map_path = path.parents[1] / path.name / "map" / "map.json"
    keys = load_json(map_path)["keyframes"]
    files = [map_path]
    info = dict(keyframes=len(keys), point_clouds=sum((map_path.parent / k["file"]).is_file() for k in keys))
    if (path / "partial.json").is_file():
        files.append(path / "partial.json")
        info.update(status=load_json(files[-1])["status"])
    else:
        files.extend(path / f for f in ("navigation.json", "survey/stream.npz", "scoring/truth.npz"))
        record = load_json(files[1])
        with np.load(files[2]) as stream, np.load(files[3]) as gt:
            stamps, truth = stream["stamp_ns"], gt["body"]
            np.testing.assert_array_equal(stamps, stream["image_ns"])
            np.testing.assert_array_equal(stamps[stream["kf"]], [k["stamp_ns"] for k in keys])
            # 相机源时钟量化在理想 100 ms 周期两侧有 1 ns 偏差。
            grid = stamps[0] + np.arange(len(stamps)) * 100_000_000
            np.testing.assert_allclose(stamps, grid, rtol=0, atol=1)
            np.testing.assert_allclose(stream["post"][0], truth[0], atol=1e-10, rtol=0)
            labels = support_labels(stamps, record["support"])
            info.update(status="complete" if record["exit"]["clean"] else "abnormal",
                        support=record["support"], online={}, final={})
            for name in ("post", "anchor", "final"):
                estimate = stream[name]
                full = metrics(estimate, truth, np.ones_like(labels))
                weak = metrics(estimate, truth, labels)
                # 与采集时的评分逐项交叉核对，以免误把机身位姿或异趟记录当作参考。
                old = record["pose"][name]
                np.testing.assert_allclose(
                    [full["ate_mm"], full["rpe_1s"]["mm"], weak["ate_mm"]],
                    [old["first"]["anchor_rmse_mm"], old["first"]["per_10"]["mm"], old["weak"]["rms"]],
                    atol=1e-6, rtol=0,
                )
                info["final" if name == "final" else "online"][name] = dict(full=full, support=weak)
    info["sha256"] = {str(f.relative_to(path.parents[1])): sha256_file(f) for f in files}
    return info


def main() -> None:
    """只读复评各趟冻结轨迹，分别输出在线和最终结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="含 evaluation 和 RETENTION.md 的 Go2 冻结批次目录")
    parser.add_argument("output", type=Path, help="本轮专用的新目录")
    args = parser.parse_args()
    source = args.recording.resolve()
    if args.output.resolve().is_relative_to(source):
        raise ValueError("禁止写入冻结批次")
    results = {p.name: evaluate(p) for p in sorted((source / "evaluation").iterdir()) if p.is_dir()}
    summary = dict(source=source.name, script_sha256=sha256_file(__file__),
                   retention_sha256=sha256_file(source / "RETENTION.md"),
                   method="只读复评同戳冻结轨迹，沿用原生首帧 IMU 对齐。支撑不足区间取自原发布器。",
                   missions=results)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "frozen.json", summary, indent=2, ensure_ascii=False, allow_nan=False)
    for stage in ("online", "final"):
        print(stage, "全程与支撑不足段各列为位置、1 秒和 5 秒平移误差均方根，单位毫米")
        for mission, info in results.items():
            for name, score in info.get(stage, {}).items():
                row = []
                for part in ("full", "support"):
                    group = score[part]
                    row.append(f'{group["ate_mm"]:.2f}')
                    for key in ("rpe_1s", "rpe_5s"):
                        row.append(f'{group[key]["mm"]:.2f}' if group[key] else "—")
                print(mission, info["status"], name, *row)


if __name__ == "__main__":
    main()
