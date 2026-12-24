#!/usr/bin/env python3
"""单臂原生回放评分。因果前端与终局平面 BA 分别写入独立收据。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from m3dgr_geometry import R_BC, T_BC

from embodied_navigation.localization_mapping.backend.backend import SlamBackend
from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    accuracy_failure_reasons,
    compute_ate_metrics,
    compute_path_length_m,
    gt_has_valid_orientation,
    load_tum_trajectory,
    save_tum_trajectory,
)
from embodied_navigation.localization_mapping.backend.config import BackendConfig
from embodied_navigation.localization_mapping.backend.evaluation import replay_backend
from embodied_navigation.localization_mapping.backend.keyframes import read_spool
from embodied_navigation.localization_mapping.backend.trajectory_metrics import align_umeyama_se3
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory


def load_online(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """保留原始前端顺序，防止排序、去重或丢弃非有限行掩盖中断。"""
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] != 8 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError(f"前端轨迹应为至少两行有限的 TUM 八列数据，见 {path}")
    if np.any(np.diff(rows[:, 0]) <= 0):
        raise ValueError(f"前端时间戳未严格递增，见 {path}")
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:]).as_matrix()
    poses[:, :3, 3] = rows[:, 1:4]
    return rows[:, 0], poses


def sample_positions(t: np.ndarray, p: np.ndarray, query: np.ndarray) -> np.ndarray:
    """仅对已落在有效时间范围内的三轴位置做线性插值。"""
    return np.column_stack([np.interp(query, t, axis) for axis in p.T])


def position_scores(t: np.ndarray, p: np.ndarray, gt_t: np.ndarray, gt_p: np.ndarray) -> dict:
    """用完整重叠段求无尺度刚体对齐，按精确秒数计算世界系位置增量误差。"""
    # 本批 RTK 的独立采样间隔约 0.2 秒，禁止跨缺段补真值。
    if len(gt_t) < 3 or np.max(np.diff(gt_t)) > 0.25:
        raise ValueError("RTK 真值不足或包含超过 0.25 秒的缺段")
    valid = (t >= gt_t[0]) & (t <= gt_t[-1])
    t, p = t[valid], p[valid]
    truth = sample_positions(gt_t, gt_p, t)
    rot, shift = align_umeyama_se3(p, truth)
    aligned = p @ rot.T + shift
    ate = compute_ate_metrics(aligned, truth)
    out = {
        "gt_samples": len(gt_t), "matched": len(t),
        "ate_m": ate["ate_3d_rmse_mm"] / 1000.0,
        "rpe_frame": "world_pos_increment",
        "accuracy_failures": accuracy_failure_reasons({"umeyama_se3": ate}),
    }
    # 前端约 5 至 10 Hz，窗口不得横跨连续输出缺口。
    segment = np.r_[0, np.cumsum(np.diff(t) > 0.4)]
    for seconds in (1, 5):
        query = t + seconds
        right = np.searchsorted(t, query)
        keep = (right < len(t)) & (segment[np.minimum(right, len(t) - 1)] == segment)
        out[f"pairs_{seconds}s"] = int(keep.sum())
        value = None
        if keep.any():
            delta = sample_positions(t, aligned, query[keep]) - aligned[keep]
            target = sample_positions(gt_t, gt_p, query[keep]) - truth[keep]
            value = float(np.sqrt(np.mean(np.sum((delta - target) ** 2, axis=1))))
        out[f"pos_inc_{seconds}s_m"] = value
    return out


def aruco_scores(t: np.ndarray, poses: np.ndarray, path: Path) -> dict:
    """按 M3DGR 的 ArUco_evaluate.py 口径比较首末相对变换，不构造中途真值。"""
    fields = path.read_text(encoding="utf-8").split()
    if len(fields) != 14 or fields[-2] != "bag_time:":
        raise ValueError(f"首末相对变换文件格式错误，见 {path}")
    reference = np.asarray(fields[:12], dtype=float)
    duration = float(fields[-1].removesuffix("s"))
    last = len(t) - 1
    while last > 0 and np.allclose(poses[last], poses[last - 1]):
        last -= 1
    relative = np.linalg.inv(poses[0]) @ poses[last]
    # 参考文件未声明传感器坐标。并列给出直接输入与假设 ArUco 位姿在彩色相机下的结果。
    body_camera = np.eye(4)
    body_camera[:3, :3] = Rotation.from_matrix(R_BC).as_matrix()
    body_camera[:3, 3] = T_BC
    camera_relative = np.linalg.inv(body_camera) @ relative @ body_camera
    return {
        "aruco_if_camera_m": float(np.linalg.norm(camera_relative[:3, 3] - reference[9:])),
        "aruco_translation_m": float(np.linalg.norm(relative[:3, 3] - reference[9:])),
        "aruco_rotation_frobenius": float(np.linalg.norm(relative[:3, :3] - reference[:9].reshape(3, 3))),
        "aruco_tracking_pct": min(100.0, float(100 * (t[last] - t[0]) / duration)),
    }


def score(sequence: str, t: np.ndarray, poses: np.ndarray, references: Path) -> dict:
    """按序列实际提供的真值评分，明确区分稠密位置、首末变换及回原点假设。"""
    p = poses[:, :3, 3]
    result = {
        "frames": len(t), "duration_s": float(t[-1] - t[0]),
        "max_gap_s": float(np.max(np.diff(t))),
        "path_m": compute_path_length_m(p),
        "end_distance_m": float(np.linalg.norm(p[-1] - p[0])),
        "ate_m": None, "rpe_frame": None, "body_rpe_1s_m": None, "body_rpe_5s_m": None,
    }
    if sequence == "Dynamic03":
        gt_t, gt_p, gt_q = load_tum_trajectory(references / "Dynamic03.txt")
        if gt_has_valid_orientation(gt_q):
            raise ValueError("预期仅有位置真值，请核实 Dynamic03 的版本及外参")
        result.update(position_scores(t, p, gt_t, gt_p), reference="rtk_position")
    elif sequence == "Corridor02":
        result.update(aruco_scores(t, poses, references / "Corridor02.txt"), reference="aruco_endpoints")
    elif sequence == "degenerate_seq_00":
        result["reference"] = "return_to_origin"
    else:
        raise ValueError(f"未知序列目录 {sequence}")
    return result


def apply_final_corrections(t: np.ndarray, poses: np.ndarray, record) -> np.ndarray:
    """插值关键帧的左乘图修正，边缘保持最近修正，保留每一帧的前端运动。"""
    times = record.stamps_s
    correction = record.final_poses @ np.linalg.inv(record.frontend_poses)
    trajectory = Se3Trajectory(list(zip(times, correction)))
    return trajectory.poses_at(np.clip(t, times[0], times[-1])) @ poses


def optimize(arm: Path, t: np.ndarray, poses: np.ndarray, config: Path) -> tuple[np.ndarray, dict]:
    """读取快照，实跑后端，拒绝以未入图节点或未提交的优化结果替代终局。"""
    frames = []
    for source in (arm / "spool", arm / "keyframes"):
        if source.is_dir():
            frames.extend(read_spool(source))
    frames.sort(key=lambda frame: frame.key)
    if len(frames) < 2:
        raise ValueError("快照不足，无法执行终局优化")
    status_file = arm / "spool" / "bridge_status.json"
    if status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
        if not status["owner_stopped"] or status["written"] != len(frames) or any(
            status[k] for k in ("io_failed", "queue_dropped", "pool_dropped", "spool_dropped")
        ):
            raise ValueError(f"快照不完整，见 {status_file}")
    stamps = np.asarray([frame.stamp_ns * 1e-9 for frame in frames])
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("快照时间戳未严格递增")
    # 异步落盘可能残留上次实验的快照，先核对当前前端的同帧位置和旋转。
    match = np.searchsorted(t, stamps - 1e-5)
    saved = np.stack([frame.T_odom_body for frame in frames])
    if (np.any(match == len(t)) or np.max(np.abs(t[match] - stamps)) > 1e-5
            or not np.allclose(saved, poses[match], atol=1e-5, rtol=0.0)):
        raise ValueError("快照与前端轨迹的时间或位姿不匹配")
    backend = SlamBackend(BackendConfig.from_json(config))
    record = replay_backend(backend, frames)
    finalization = record.extra_stats.get("finalize", {})
    if record.errors or record.missing_graph_nodes or not finalization.get("committed"):
        raise RuntimeError(f"终局未完整提交，错误 {record.errors}，缺点 {record.missing_graph_nodes}，{finalization}")
    summary = {
        "keyframes": len(frames), "backend_wall_s": record.total_wall_s,
        "head_pad_s": float(stamps[0] - t[0]), "tail_pad_s": float(t[-1] - stamps[-1]),
        "max_keyframe_gap_s": float(np.max(np.diff(stamps))),
        "loops": sum(event["loop"] for event in record.loop_events),
        "finalize": finalization, "backend_config": config.name,
    }
    return apply_final_corrections(t, poses, record), summary


def main() -> None:
    """评分一个序列下的单臂，先写前端结果，再运行离线后端。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-dir", required=True, type=Path, help="包含 online.txt 与 spool 的单臂目录")
    parser.add_argument("--m3dgr-dir", required=True, type=Path, help="两份 M3DGR 参考文件所在目录")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/localization_mapping/slam_combined_lidar_ba_outdoor.json")
    args = parser.parse_args()
    arm = args.arm_dir.resolve()
    sequence = arm.parent.name
    t, online = load_online(arm / "online.txt")

    def write(stage: str, poses: np.ndarray, **extra) -> None:
        """各阶段独立写盘，严禁混合两种轨迹。"""
        metrics = score(sequence, t, poses, args.m3dgr_dir)
        data = dict(sequence=sequence, arm=arm.name, stage=stage, **metrics, **extra)
        receipt = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        (arm / f"{stage}_metrics.json").write_text(receipt + "\n", encoding="utf-8")
        print(receipt, flush=True)

    write("online", online)
    final, summary = optimize(arm, t, online, args.config)
    save_tum_trajectory(arm / "final.tum", t, final[:, :3, 3], Rotation.from_matrix(final[:, :3, :3]).as_quat())
    write("final", final, **summary)


if __name__ == "__main__":
    main()
