"""在相同采集时刻比较冻结关联的离线窗口轨迹。真值和外参仅在此阶段读取。"""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import time

import numpy as np

from embodied_navigation.localization_mapping.backend.baseline_benchmark import evaluate_tum_against_gt


ARMS = ("reference", "all", "lidar", "joint", "rebuild")
STAGES = ("current", "delayed")


def checked_input(path):
    """评分器会排序和去重，因此先按文件原顺序核查时戳、有效位置和四元数。"""
    rows = np.loadtxt(path, dtype=str, ndmin=2)
    if rows.shape[1] != 8 or len(rows) < 3:
        raise ValueError(f"{path.name} 需要至少三条完整的八列 TUM 位姿")
    values = rows.astype(np.float64)
    if not np.isfinite(values).all() or np.any(np.linalg.norm(values[:, 4:], axis=1) < 1e-12):
        raise ValueError(f"{path.name} 存在非法位姿")
    if np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError(f"{path.name} 时戳重复、回退或超出评分器时间分辨率")
    # Unix 秒的双精度表示可能掩盖百纳秒级错位，原始十进制时戳也要逐条相等。
    return tuple(Decimal(s) for s in rows[:, 0]), values[:, 1:4]


def score(directory, truth, calibration):
    """每种输出阶段分别使用原后验的同一组时间戳和同一独立标定。"""
    coverage, comparisons, scores, summary = {}, {}, {}, {}
    stamps = {}
    for stage in STAGES:
        pos = {}
        for arm in ARMS:
            t, pos[arm] = checked_input(directory / f"{arm}_{stage}.tum")
            if t != stamps.setdefault(stage, t):
                raise ValueError(f"{arm}_{stage} 与原始后验的时间戳序列不同")
        coverage[stage] = dict(poses=len(t), first_s=str(t[0]), last_s=str(t[-1]))
        comparisons[stage] = {
            f"joint_vs_{other}_max_position_m": float(np.linalg.norm(pos["joint"] - pos[other], axis=1).max())
            for other in ("rebuild", "all")
        }
    if stamps["delayed"] != stamps["current"][3:-3]:
        raise ValueError("延迟轨迹必须覆盖且仅覆盖前后三帧齐全的中心时刻")

    as_of = time.time_ns()
    for stage in STAGES:
        for arm in ARMS:
            name = f"{arm}_{stage}"
            rec = evaluate_tum_against_gt(
                directory / f"{name}.tum", truth, dataset="M3DGR_Dynamic01", algo=name,
                trajectory_type="unknown", scoring_protocol="strict",
                calibration_path=calibration, scoring_as_of_ns=as_of,
            )
            if rec["status"] not in {"ok", "diverged"}:
                raise ValueError(f"{name} 无法完成严格评测，状态为 {rec['status']}")
            if rec["est_poses"] != len(stamps[stage]) or rec["matched_poses"] != rec["est_poses"]:
                raise ValueError(f"{name} 与真值未完整配对")
            scores[name] = rec
            summary[name] = {
                "status": rec["status"],
                "ate_3d_rmse_mm": rec["umeyama_se3"]["ate_3d_rmse_mm"],
                "rpe_trans_rmse_mm": {key: val["trans_rmse_mm"] for key, val in rec["rpe_se3"].items()},
            }

    result = dict(mode="offline_frozen_linearization", coverage=coverage, comparisons=comparisons,
                  summary=summary, scores=scores)
    # 极短冒烟片段可能未走满指定距离。保留空值与配对数，不能将未测出的相对误差写成零。
    return json.loads(json.dumps(result), parse_constant=lambda _: None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "output", "truth", "calibration"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    report = score(args.input, args.truth, args.calibration)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "scores"}, ensure_ascii=False, indent=2))
