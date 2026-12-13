"""面向多算法 LIO / VIO / 定位基线的统一轨迹评测与聚合模块。"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from embodied_navigation.common.geometry import quaternion_matrix
from .consistency_metrics import MountCalibration, requires_calibration, score_covariance_stream
from .trajectory_metrics import align_umeyama_se3, align_umeyama_sim3, position_errors, relative_pose_errors


def _normalize_quats_xyzw(quats_xyzw: np.ndarray) -> np.ndarray:
    """将四元数数组归一化为单位长度并维持 xyzw 顺序。"""
    q = np.asarray(quats_xyzw, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError(f"四元数数组形状必须为 (N, 4)，当前为 {q.shape}")
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    out = np.zeros_like(q)
    out[valid] = q[valid] / norms[valid]
    out[~valid] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


def gt_has_valid_orientation(gt_quats: np.ndarray, min_rotation_rad: float = 1e-3) -> bool:
    """识别纯位置真值的恒等/近恒等四元数占位，而非把安装朝向当作动态姿态。"""
    q = _normalize_quats_xyzw(gt_quats)
    if len(q) == 0:
        return False
    rotations = quats_xyzw_to_matrices(q)
    # 与首帧比较可容忍四元数 q/-q 符号跳变，也覆盖仅一帧的恒等占位真值。
    relative = np.einsum("ji,njk->nik", rotations[0], rotations)
    cos_angle = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    max_rotation_rad = float(np.max(np.arccos(cos_angle)))
    return bool(max_rotation_rad >= float(min_rotation_rad))


def quats_xyzw_to_matrices(quats_xyzw: np.ndarray) -> np.ndarray:
    """将 (N, 4) xyzw 四元数批量转为 (N, 3, 3) 旋转矩阵，复用 common.geometry 实现。"""
    q = _normalize_quats_xyzw(quats_xyzw)
    mats = np.empty((len(q), 3, 3), dtype=np.float64)
    for idx, (qx, qy, qz, qw) in enumerate(q):
        mats[idx] = quaternion_matrix(float(qw), float(qx), float(qy), float(qz))
    return mats


def rotation_matrix_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """将单个 3x3 旋转矩阵转换为单位四元数 (qx, qy, qz, qw)。"""
    m = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-15)) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-15)) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-15)) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def load_tum_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取 TUM 格式轨迹文件，返回按时间严格升序去重后的 (stamps_s, positions, quats_xyzw)。"""
    rows: list[list[float]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            vals = [float(x) for x in parts[:8]]
            if not np.isfinite(vals).all():
                continue
            rows.append(vals)
    if not rows:
        return (
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 4), dtype=np.float64),
        )
    arr = np.asarray(rows, dtype=np.float64)
    # 若存在微乱序，按时间戳稳定排序并对完全重复时间戳保留首条
    order = np.argsort(arr[:, 0], kind="mergesort")
    arr = arr[order]
    _, uniq_idx = np.unique(arr[:, 0], return_index=True)
    arr = arr[np.sort(uniq_idx)]
    return arr[:, 0], arr[:, 1:4], _normalize_quats_xyzw(arr[:, 4:8])


def save_tum_trajectory(
    path: Path,
    stamps_s: np.ndarray,
    positions: np.ndarray,
    quats_xyzw: np.ndarray,
) -> Path:
    """将轨迹以标准 8 列 TUM 格式落盘。"""
    t = np.asarray(stamps_s, dtype=np.float64)
    p = np.asarray(positions, dtype=np.float64)
    q = _normalize_quats_xyzw(quats_xyzw)
    if len(t) != len(p) or len(t) != len(q):
        raise ValueError("stamps_s、positions 与 quats_xyzw 长度必须一致")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for ti, pi, qi in zip(t, p, q):
            handle.write(
                f"{ti:.9f} {pi[0]:.6f} {pi[1]:.6f} {pi[2]:.6f} "
                f"{qi[0]:.6f} {qi[1]:.6f} {qi[2]:.6f} {qi[3]:.6f}\n"
            )
    return out_path


def load_truth_jsonl_as_tum(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取 DynaNav capture/truth_scoring_stream.jsonl 并转为 (stamps_s, positions, quats_xyzw)。"""
    stamps: list[float] = []
    positions: list[list[float]] = []
    quats_xyzw: list[list[float]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            t_val = item.get("time", item.get("stamp_s"))
            pos = item.get("position")
            if t_val is None or pos is None:
                continue
            if "quat_wxyz" in item:
                qw, qx, qy, qz = [float(v) for v in item["quat_wxyz"]]
                q_xyzw = [qx, qy, qz, qw]
            elif "quat_xyzw" in item:
                q_xyzw = [float(v) for v in item["quat_xyzw"]]
            else:
                continue
            vec = [float(t_val), *[float(v) for v in pos[:3]], *q_xyzw]
            if not np.isfinite(vec).all():
                continue
            stamps.append(vec[0])
            positions.append(vec[1:4])
            quats_xyzw.append(vec[4:8])
    if not stamps:
        return (
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 4), dtype=np.float64),
        )
    t_arr = np.asarray(stamps, dtype=np.float64)
    p_arr = np.asarray(positions, dtype=np.float64)
    q_arr = _normalize_quats_xyzw(np.asarray(quats_xyzw, dtype=np.float64))
    order = np.argsort(t_arr, kind="mergesort")
    return t_arr[order], p_arr[order], q_arr[order]


def associate_trajectories(
    est_t: np.ndarray,
    gt_t: np.ndarray,
    max_diff_s: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """按最近邻时间戳将估计轨迹与真值轨迹配对，返回 (est_idx, gt_idx)。"""
    est_t = np.asarray(est_t, dtype=np.float64)
    gt_t = np.asarray(gt_t, dtype=np.float64)
    if len(est_t) == 0 or len(gt_t) == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    right = np.searchsorted(gt_t, est_t, side="left")
    left = np.clip(right - 1, 0, len(gt_t) - 1)
    right_clipped = np.clip(right, 0, len(gt_t) - 1)
    diff_left = np.abs(gt_t[left] - est_t)
    diff_right = np.abs(gt_t[right_clipped] - est_t)
    choose_right = diff_right < diff_left
    best_gt = np.where(choose_right, right_clipped, left)
    best_diff = np.where(choose_right, diff_right, diff_left)
    valid = best_diff <= float(max_diff_s)
    est_idx = np.nonzero(valid)[0].astype(np.int64)
    gt_idx = best_gt[valid].astype(np.int64)
    return est_idx, gt_idx


def align_initial_window_se3(
    stamps_s: np.ndarray,
    est_p: np.ndarray,
    est_q_xyzw: np.ndarray,
    gt_p: np.ndarray,
    gt_q_xyzw: np.ndarray,
    window_s: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """使用初始时间窗口对轨迹进行刚体 SE(3) 对齐，暴露全过程里程计累积漂移。"""
    t = np.asarray(stamps_s, dtype=np.float64)
    mask = (t - t[0]) <= float(window_s)
    # 至少保留前几个点；若窗口内位移过小（纯静止起飞）则回退到前两帧位姿直连对齐
    if int(np.count_nonzero(mask)) >= 3:
        x_win = est_p[mask]
        span = float(np.linalg.norm(x_win.max(axis=0) - x_win.min(axis=0)))
        if span >= 0.15:
            return align_umeyama_se3(x_win, gt_p[mask])
    r_est0 = quats_xyzw_to_matrices(est_q_xyzw[:1])[0]
    r_gt0 = quats_xyzw_to_matrices(gt_q_xyzw[:1])[0]
    rot = r_gt0 @ r_est0.T
    trans = gt_p[0] - rot @ est_p[0]
    return rot, trans


def apply_transform(
    positions: np.ndarray,
    quats_xyzw: np.ndarray,
    scale: float,
    rot: np.ndarray,
    trans: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """将 (scale, R, t) 左乘作用到轨迹位置与姿态旋转上。"""
    pos_out = float(scale) * (positions @ rot.T) + trans[None, :]
    r_est = quats_xyzw_to_matrices(quats_xyzw)
    r_aligned = np.einsum("ij,njk->nik", rot, r_est)
    q_out = np.empty_like(quats_xyzw)
    for idx, r_mat in enumerate(r_aligned):
        q_out[idx] = rotation_matrix_to_quat_xyzw(r_mat)
    return pos_out, q_out


def estimate_constant_sensor_rotation(est_q_aligned: np.ndarray, gt_q: np.ndarray, *,
                                      scoring_protocol: str = "strict") -> np.ndarray:
    """求解传感器系相对真值刚体系的全局常数安装旋转 R_B（极分解投影到 SO(3)）。"""
    if scoring_protocol != "historical_fit":
        raise ValueError("严格评分禁止从测试段拟合安装旋转")
    r_est = quats_xyzw_to_matrices(est_q_aligned)
    r_gt = quats_xyzw_to_matrices(gt_q)
    cross = np.mean(np.einsum("nji,njk->nik", r_est, r_gt), axis=0)
    u, _, vt = np.linalg.svd(cross)
    sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        sign[2] = -1.0
    return u @ np.diag(sign) @ vt


def apply_right_rotation(quats_xyzw: np.ndarray, rot_right: np.ndarray) -> np.ndarray:
    """将常数安装旋转右乘到姿态矩阵上，统一传感器系与真值刚体朝向约定。"""
    r_mats = quats_xyzw_to_matrices(quats_xyzw)
    r_corr = np.einsum("nij,jk->nik", r_mats, rot_right)
    q_out = np.empty_like(quats_xyzw)
    for idx, r_mat in enumerate(r_corr):
        q_out[idx] = rotation_matrix_to_quat_xyzw(r_mat)
    return q_out


def compute_path_length_m(positions: np.ndarray) -> float:
    """计算 3D 轨迹累计弧长（米）。"""
    p = np.asarray(positions, dtype=np.float64)
    if len(p) < 2:
        return 0.0
    diffs = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return float(np.sum(diffs))


def has_valid_orientations(quats_xyzw: np.ndarray, path_length_m: float) -> bool:
    """兼容旧调用签名；姿态有效性与轨迹长度无关，占位检测统一委托可复用 helper。"""
    return gt_has_valid_orientation(quats_xyzw)


def trajectory_type_for_algo(algo: str) -> str:
    """区分因果在线输出与使用未来帧的全局优化终轨；未收录算法保持 unknown。"""
    trajectory_types = {
        "glim_global": "global_final",
        "v4_planar_ba_final": "global_final",
        "b6_dynamic_3layer": "global_final",
        "glim_odom": "causal_online",
        "fast_lio2": "causal_online",
        "ig_lio": "causal_online",
        "voxelmap": "causal_online",
        "kiss_icp": "causal_online",
        "openvins": "causal_online",
        "orbslam3_mono_imu": "causal_online",
        "orbslam3_rgbd_imu": "causal_online",
        "fast_livo2_frontend": "causal_online",
        "fast_livo2_post_vio": "causal_online",
        "dynanav_backend_online": "causal_online",
    }
    return trajectory_types.get(algo, "unknown")


def _record_trajectory_type(rec: dict) -> str:
    """显式记录优先；旧记录才按算法名回填，未命中不得猜测。"""
    value = str(rec.get("trajectory_type") or trajectory_type_for_algo(str(rec.get("algo", ""))))
    return value if value in {"causal_online", "global_final", "unknown"} else "unknown"


def _record_rpe_frame(rec: dict) -> str:
    """兼容旧记录：仅依据 has_gt_rot 回填，不把未知真值当作完整姿态。"""
    explicit = rec.get("rpe_frame")
    if explicit:
        return str(explicit)
    if rec.get("has_gt_rot") is False:
        return "world_pos_increment"
    if rec.get("has_gt_rot") is True:
        return "se3_body"
    return "unknown"


def accuracy_failure_reasons(rec: dict, ate_rmse_diverged_m: float = 10.0) -> list[str]:
    """识别进程成功但精度严重失效的轨迹，并保留可审计的触发原因。"""
    reasons: list[str] = []
    ate_m = (rec.get("umeyama_se3") or {}).get("ate_3d_rmse_mm")
    if ate_m is not None:
        if not math.isfinite(float(ate_m)):
            reasons.append("non_finite_ate")
        elif float(ate_m) / 1000.0 > float(ate_rmse_diverged_m):
            reasons.append(f"ate_rmse_m>{ate_rmse_diverged_m:g}m")
    scale = (rec.get("sim3") or {}).get("scale")
    if scale is not None:
        if not math.isfinite(float(scale)):
            reasons.append("non_finite_sim3_scale")
        elif not 0.1 <= float(scale) <= 10.0:
            reasons.append("sim3_scale_outside_[0.1,10]")
    return reasons


def compute_ate_metrics(
    est_p_aligned: np.ndarray,
    gt_p: np.ndarray,
    est_q_aligned: np.ndarray | None = None,
    gt_q: np.ndarray | None = None,
) -> dict[str, float]:
    """计算绝对轨迹误差（单位均为毫米 mm，旋转/倾角为度 deg）。"""
    err_3d, err_xy, signed_z = position_errors(est_p_aligned, gt_p)
    err_3d_mm = 1000.0 * err_3d
    err_xy_mm = 1000.0 * err_xy
    err_z_mm = 1000.0 * np.abs(signed_z)

    out: dict[str, float] = {
        "ate_3d_rmse_mm": float(np.sqrt(np.mean(err_3d_mm * err_3d_mm))),
        "ate_3d_median_mm": float(np.median(err_3d_mm)),
        "ate_3d_p95_mm": float(np.percentile(err_3d_mm, 95)),
        "ate_3d_max_mm": float(np.max(err_3d_mm)),
        "ate_xy_rmse_mm": float(np.sqrt(np.mean(err_xy_mm * err_xy_mm))),
        "ate_z_rmse_mm": float(np.sqrt(np.mean(err_z_mm * err_z_mm))),
        "ate_z_max_mm": float(np.max(err_z_mm)),
    }

    if est_q_aligned is not None and gt_q is not None and len(est_q_aligned) == len(gt_q):
        r_est = quats_xyzw_to_matrices(est_q_aligned)
        r_gt = quats_xyzw_to_matrices(gt_q)
        r_err = np.einsum("nij,njk->nik", np.swapaxes(r_gt, 1, 2), r_est)
        traces = np.trace(r_err, axis1=1, axis2=2)
        cos_ang = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
        aoe_deg = np.degrees(np.arccos(cos_ang))
        # 计算重力垂线（机体系下世界 Z 轴方向）夹角误差
        z_est = r_est[:, 2, :]
        z_gt = r_gt[:, 2, :]
        cos_tilt = np.clip(np.sum(z_est * z_gt, axis=1), -1.0, 1.0)
        tilt_deg = np.degrees(np.arccos(cos_tilt))
        out["aoe_rmse_deg"] = float(np.sqrt(np.mean(aoe_deg * aoe_deg)))
        out["tilt_rmse_deg"] = float(np.sqrt(np.mean(tilt_deg * tilt_deg)))
    return out


def compute_rpe_distance_metrics(
    est_p: np.ndarray,
    est_q_xyzw: np.ndarray,
    gt_p: np.ndarray,
    gt_q_xyzw: np.ndarray,
    distances_m: Sequence[float] = (1.0, 5.0, 10.0),
    scale: float = 1.0,
    has_gt_rot: bool = True,
) -> dict[str, dict[str, float | str | None]]:
    """按真值累计里程采样计算局部相对位姿误差（有 GT 姿态时用 SE(3)，纯位置 GT 时用对齐后相对平移）。"""
    p_est = np.asarray(est_p, dtype=np.float64) * float(scale)
    p_gt = np.asarray(gt_p, dtype=np.float64)
    n = len(p_gt)
    if n < 2:
        return {}

    r_est = quats_xyzw_to_matrices(est_q_xyzw) if has_gt_rot else None
    r_gt = quats_xyzw_to_matrices(gt_q_xyzw) if has_gt_rot else None

    seg = np.linalg.norm(np.diff(p_gt, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))

    results: dict[str, dict[str, float | str | None]] = {}
    for dist_m in distances_m:
        key = f"{float(dist_m):g}m"
        j_indices = np.searchsorted(cum, cum + float(dist_m), side="left")
        valid = np.nonzero(j_indices < n)[0]
        if len(valid) == 0:
            results[key] = {
                "pair_count": 0,
                "trans_rmse_mm": float("nan"),
                "trans_median_mm": float("nan"),
                "trans_p95_mm": float("nan"),
                "rot_rmse_deg": float("nan"),
                "drift_pct": float("nan"),
            }
            continue
        # 过滤真值间隔跨度超过 1.5x 目标距离的异常断点对
        j_valid = j_indices[valid]
        actual_dist = cum[j_valid] - cum[valid]
        keep = actual_dist <= 1.5 * float(dist_m)
        idx_i = valid[keep]
        idx_j = j_valid[keep]
        actual_dist = actual_dist[keep]
        if len(idx_i) == 0:
            results[key] = {
                "pair_count": 0,
                "trans_rmse_mm": float("nan"),
                "trans_median_mm": float("nan"),
                "trans_p95_mm": float("nan"),
                "rot_rmse_deg": float("nan"),
                "drift_pct": float("nan"),
            }
            continue

        if has_gt_rot and r_est is not None and r_gt is not None:
            e_rot, e_trans = relative_pose_errors(r_est, p_est, r_gt, p_gt, idx_i, idx_j)
            cos_ang = np.clip((np.trace(e_rot, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
            rot_err_deg = np.degrees(np.arccos(cos_ang))
            rot_rmse = float(np.sqrt(np.mean(rot_err_deg * rot_err_deg)))
        else:
            # 纯位置真值：使用全局刚体对齐后的相对平移差
            e_trans = (p_est[idx_j] - p_est[idx_i]) - (p_gt[idx_j] - p_gt[idx_i])
            rot_rmse = float("nan")

        trans_err_mm = np.linalg.norm(e_trans, axis=1) * 1000.0
        drift_pct = (np.linalg.norm(e_trans, axis=1) / np.maximum(actual_dist, 1e-6)) * 100.0

        results[key] = {
            "pair_count": int(len(idx_i)),
            "trans_rmse_mm": float(np.sqrt(np.mean(trans_err_mm * trans_err_mm))),
            "trans_median_mm": float(np.median(trans_err_mm)),
            "trans_p95_mm": float(np.percentile(trans_err_mm, 95)),
            "rot_rmse_deg": rot_rmse,
            "drift_pct": float(np.sqrt(np.mean(drift_pct * drift_pct))),
        }
    return results


def compute_revisit_consistency_mm(
    stamps_s: np.ndarray,
    est_p_aligned: np.ndarray,
    gt_p: np.ndarray,
    min_dt_s: float = 20.0,
    max_gt_dist_m: float = 0.5,
    max_samples: int = 2000,
) -> dict[str, float]:
    """评估重访同一物理区域时的多轮相对位移一致性误差（直接对应多轮停靠重复性，单位 mm）。"""
    t = np.asarray(stamps_s, dtype=np.float64)
    p_est = np.asarray(est_p_aligned, dtype=np.float64)
    p_gt = np.asarray(gt_p, dtype=np.float64)
    n = len(t)
    if n < 2:
        return {"pair_count": 0, "rmse_mm": float("nan"), "median_mm": float("nan"), "p95_mm": float("nan"), "max_mm": float("nan")}

    step = max(1, n // max_samples)
    t_s = t[::step]
    est_s = p_est[::step]
    gt_s = p_gt[::step]
    m = len(t_s)

    dt = t_s[None, :] - t_s[:, None]
    gt_diff = gt_s[None, :, :] - gt_s[:, None, :]
    gt_dist = np.linalg.norm(gt_diff, axis=2)
    mask = (dt >= float(min_dt_s)) & (gt_dist <= float(max_gt_dist_m))
    idx_i, idx_j = np.nonzero(mask)
    if len(idx_i) == 0:
        return {
            "pair_count": 0,
            "rmse_mm": float("nan"),
            "median_mm": float("nan"),
            "p95_mm": float("nan"),
            "max_mm": float("nan"),
        }

    est_diff = est_s[idx_j] - est_s[idx_i]
    rel_err_mm = np.linalg.norm(est_diff - gt_diff[idx_i, idx_j], axis=1) * 1000.0
    return {
        "pair_count": int(len(rel_err_mm)),
        "rmse_mm": float(np.sqrt(np.mean(rel_err_mm * rel_err_mm))),
        "median_mm": float(np.median(rel_err_mm)),
        "p95_mm": float(np.percentile(rel_err_mm, 95)),
        "max_mm": float(np.max(rel_err_mm)),
    }


def evaluate_tum_against_gt(
    est_tum_path: Path,
    gt_tum_path: Path,
    *,
    dataset: str,
    algo: str,
    max_diff_s: float = 0.05,
    init_window_s: float = 5.0,
    eval_sim3: bool = False,
    rpe_distances_m: Sequence[float] = (1.0, 5.0, 10.0),
    ate_rmse_diverged_m: float = 10.0,
    trajectory_type: str | None = None,
    scoring_protocol: str | None = None,
    calibration_path: Path | None = None,
    covariance_path: Path | None = None,
    scoring_as_of_ns: int | None = None,
) -> dict:
    """对单条估计轨迹执行完整的同口径基准评测，返回 JSON 可序列化摘要。"""
    est_t, est_p, est_q = load_tum_trajectory(est_tum_path)
    gt_t, gt_p, gt_q = load_tum_trajectory(gt_tum_path)

    stage = trajectory_type or trajectory_type_for_algo(algo)
    if stage not in ("causal_online", "global_final", "unknown"):
        raise ValueError("轨迹阶段无效")
    unversioned = (scoring_protocol is None and trajectory_type is None and stage == "unknown"
                   and not requires_calibration(dataset) and calibration_path is None and covariance_path is None)
    if scoring_protocol is None:
        scoring_protocol = "historical_fit" if unversioned else "strict"
    if scoring_protocol not in ("strict", "historical_fit"):
        raise ValueError("未知评分协议")
    legacy = scoring_protocol == "historical_fit"
    if legacy and (calibration_path is not None or covariance_path is not None):
        raise ValueError("独立外参与一致性评分须使用严格协议")
    calibration = (MountCalibration.read(calibration_path, dataset, truth_path=gt_tum_path,
                                         test_interval_ns=(round(float(gt_t[0]) * 1e9), round(float(gt_t[-1]) * 1e9)),
                                         scoring_as_of_ns=scoring_as_of_ns) if calibration_path and len(gt_t) else None)
    metadata = {"trajectory_type": stage, "scoring_protocol": scoring_protocol,
                "legacy_unversioned": unversioned and legacy,
                "calibration_digest": calibration.digest if calibration else None,
                "scoring_as_of_ns": calibration.scoring_as_of_ns if calibration else scoring_as_of_ns,
                "calibration_recording": calibration.calibration_recording if calibration else None}
    if len(gt_t) and not legacy and requires_calibration(dataset) and calibration is None:
        return {**metadata, "dataset": dataset, "algo": algo, "status": "missing_independent_calibration"}
    mount = calibration.T_sensor_body if calibration else np.eye(4)
    physical_t = est_t + (calibration.time_offset_s if calibration else 0.0)
    gt_duration_s = float(gt_t[-1] - gt_t[0]) if len(gt_t) >= 2 else 0.0
    gt_path_m = compute_path_length_m(gt_p)

    est_idx, gt_idx = associate_trajectories(physical_t, gt_t, max_diff_s=max_diff_s)
    has_gt_rot = gt_has_valid_orientation(gt_q)
    if len(est_idx) < 3:
        return {
            "dataset": dataset,
            "algo": algo,
            **metadata,
            "rpe_frame": "se3_body" if has_gt_rot else "world_pos_increment",
            "orientation_metrics": {"aoe_rmse_deg": None, "tilt_rmse_deg": None, "yaw_rmse_deg": None, "rpe_rot_deg": None} if not has_gt_rot else {},
            "status": "insufficient_matches",
            "est_poses": int(len(est_t)),
            "gt_poses": int(len(gt_t)),
            "matched_poses": int(len(est_idx)),
            "gt_duration_s": gt_duration_s,
            "gt_path_m": gt_path_m,
            "time_coverage_pct": 0.0,
            "path_coverage_pct": 0.0,
        }

    m_t = physical_t[est_idx]
    m_est_p = est_p[est_idx]
    m_est_q = est_q[est_idx]
    m_gt_p = gt_p[gt_idx]
    m_gt_q = gt_q[gt_idx]

    consistency = None
    if covariance_path is not None:
        poses = np.tile(np.eye(4), (len(m_t), 1, 1))
        truth_poses = poses.copy()
        poses[:, :3, :3], poses[:, :3, 3] = quats_xyzw_to_matrices(m_est_q), m_est_p
        truth_poses[:, :3, :3], truth_poses[:, :3, 3] = quats_xyzw_to_matrices(m_gt_q), m_gt_p
        consistency = score_covariance_stream(covariance_path, stage, est_t[est_idx], poses, truth_poses,
                                             T_sensor_body=mount, position_only=not has_gt_rot)
    if calibration:
        m_est_p = m_est_p + quats_xyzw_to_matrices(m_est_q) @ mount[:3, 3]
        m_est_q = apply_right_rotation(m_est_q, mount[:3, :3])
    matched_duration_s = float(m_t[-1] - m_t[0])
    matched_gt_path_m = compute_path_length_m(m_gt_p)
    time_cov_pct = (matched_duration_s / gt_duration_s * 100.0) if gt_duration_s > 1e-6 else 0.0
    path_cov_pct = (matched_gt_path_m / gt_path_m * 100.0) if gt_path_m > 1e-6 else 0.0

    rpe_frame = "se3_body" if has_gt_rot else "world_pos_increment"

    r_ume, t_ume = align_umeyama_se3(m_est_p, m_gt_p)
    est_p_ume, est_q_ume = apply_transform(m_est_p, m_est_q, 1.0, r_ume, t_ume)
    if has_gt_rot:
        # 消除传感器与真值刚体之间的固定安装旋转 R_B，避免把安装角误算为 AOE / RPE 漂移
        r_body_ume = (estimate_constant_sensor_rotation(est_q_ume, m_gt_q, scoring_protocol=scoring_protocol)
                      if legacy else np.eye(3))
        est_q_ume_corr = apply_right_rotation(est_q_ume, r_body_ume)
        const_rot_deg: float | None = float(
            math.degrees(math.acos(min(1.0, max(-1.0, (float(np.trace(r_body_ume if legacy else mount[:3, :3])) - 1.0) * 0.5))))
        )
        ate_ume = compute_ate_metrics(est_p_ume, m_gt_p, est_q_ume_corr, m_gt_q)
        r_init, t_init = align_initial_window_se3(m_t, m_est_p, m_est_q, m_gt_p, m_gt_q, window_s=init_window_s)
        est_p_init, est_q_init = apply_transform(m_est_p, m_est_q, 1.0, r_init, t_init)
        est_q_init_corr = apply_right_rotation(est_q_init, r_body_ume)
        ate_init = compute_ate_metrics(est_p_init, m_gt_p, est_q_init_corr, m_gt_q)
        est_q_for_rpe = apply_right_rotation(m_est_q, r_body_ume)
        rpe_se3 = compute_rpe_distance_metrics(m_est_p, est_q_for_rpe, m_gt_p, m_gt_q, distances_m=rpe_distances_m, scale=1.0, has_gt_rot=True)
    else:
        const_rot_deg = None
        ate_ume = compute_ate_metrics(est_p_ume, m_gt_p, None, None)
        r_init, t_init = align_initial_window_se3(m_t, m_est_p, m_est_q, m_gt_p, m_gt_q, window_s=init_window_s)
        est_p_init, _ = apply_transform(m_est_p, m_est_q, 1.0, r_init, t_init)
        ate_init = compute_ate_metrics(est_p_init, m_gt_p, None, None)
        # 无姿态真值时使用 Umeyama 对齐后的世界系相对平移算 RPE
        rpe_se3 = compute_rpe_distance_metrics(est_p_ume, est_q_ume, m_gt_p, m_gt_q, distances_m=rpe_distances_m, scale=1.0, has_gt_rot=False)

    for metrics in rpe_se3.values():
        metrics["frame"] = rpe_frame
        if not has_gt_rot:
            metrics["rot_rmse_deg"] = None

    revisit_se3 = compute_revisit_consistency_mm(m_t, est_p_ume, m_gt_p)

    # 起点与终点闭合误差（使用未作局部弯折的相对位姿，直接取初始窗口对齐后末帧与首帧偏差对照真值变化）
    gt_end_disp = m_gt_p[-1] - m_gt_p[0]
    est_end_disp_init = est_p_init[-1] - est_p_init[0]
    closure_err_mm = float(np.linalg.norm(est_end_disp_init - gt_end_disp) * 1000.0)

    out = {
        "dataset": dataset,
        "algo": algo,
        **metadata,
        "status": "ok",
        "has_gt_rot": has_gt_rot,
        "rpe_frame": rpe_frame,
        "orientation_metrics": ({
            "aoe_rmse_deg": ate_ume.get("aoe_rmse_deg"),
            "tilt_rmse_deg": ate_ume.get("tilt_rmse_deg"),
            "yaw_rmse_deg": None,
            "rpe_rot_deg": rpe_se3.get("1m", {}).get("rot_rmse_deg"),
        }),
        "est_poses": int(len(est_t)),
        "gt_poses": int(len(gt_t)),
        "matched_poses": int(len(est_idx)),
        "gt_duration_s": gt_duration_s,
        "matched_duration_s": matched_duration_s,
        "gt_path_m": gt_path_m,
        "matched_gt_path_m": matched_gt_path_m,
        "est_path_m": compute_path_length_m(m_est_p),
        "time_coverage_pct": float(time_cov_pct),
        "path_coverage_pct": float(path_cov_pct),
        "sensor_to_gt_const_rot_deg": const_rot_deg,
        "closure_err_mm": closure_err_mm,
        "consistency": consistency,
        "umeyama_se3": ate_ume,
        "init_se3": ate_init,
        "rpe_se3": rpe_se3,
        "revisit_se3": revisit_se3,
    }

    if eval_sim3:
        s_sim3, r_sim3, t_sim3 = align_umeyama_sim3(m_est_p, m_gt_p)
        est_p_sim3, est_q_sim3 = apply_transform(m_est_p, m_est_q, s_sim3, r_sim3, t_sim3)
        if has_gt_rot:
            r_body_sim3 = (estimate_constant_sensor_rotation(est_q_sim3, m_gt_q, scoring_protocol=scoring_protocol)
                           if legacy else np.eye(3))
            est_q_sim3_corr = apply_right_rotation(est_q_sim3, r_body_sim3)
            est_q_sim3_rpe = apply_right_rotation(m_est_q, r_body_sim3)
            out["sim3"] = {
                "scale": float(s_sim3),
                **compute_ate_metrics(est_p_sim3, m_gt_p, est_q_sim3_corr, m_gt_q),
                "rpe": compute_rpe_distance_metrics(m_est_p, est_q_sim3_rpe, m_gt_p, m_gt_q, distances_m=rpe_distances_m, scale=s_sim3, has_gt_rot=True),
                "revisit": compute_revisit_consistency_mm(m_t, est_p_sim3, m_gt_p),
            }
        else:
            out["sim3"] = {
                "scale": float(s_sim3),
                **compute_ate_metrics(est_p_sim3, m_gt_p, None, None),
                "rpe": compute_rpe_distance_metrics(est_p_sim3, est_q_sim3, m_gt_p, m_gt_q, distances_m=rpe_distances_m, scale=1.0, has_gt_rot=False),
                "revisit": compute_revisit_consistency_mm(m_t, est_p_sim3, m_gt_p),
            }
        for metrics in out["sim3"]["rpe"].values():
            metrics["frame"] = rpe_frame
            if not has_gt_rot:
                metrics["rot_rmse_deg"] = None
    failure_reasons = accuracy_failure_reasons(out, ate_rmse_diverged_m=ate_rmse_diverged_m)
    if failure_reasons:
        out["status"] = "diverged"
        out["accuracy_failure_reasons"] = failure_reasons
    return out


def _fmt_mm(value: float | None) -> str:
    if value is None or not math.isfinite(float(value)):
        return "N/A"
    return f"{float(value):.1f}"


def _format_best_ate(row: dict, best_by_dataset: dict[str, float]) -> str:
    """仅在当前数据集、当前轨迹类型组内加粗 status=ok 的最优 Umeyama ATE。"""
    value = row["ate_ume_rmse_mm"]
    text = _fmt_mm(value)
    if (
        row["status"] == "ok" and value is not None and math.isfinite(float(value))
        and float(value) == best_by_dataset.get(row["dataset"])
    ):
        return f"**{text}**"
    return text


def _fmt_pct(value: float | None) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.1f}%"


def aggregate_benchmark_table(eval_records: Iterable[dict]) -> tuple[str, list[dict]]:
    """把多组评测 JSON 聚合为 Markdown 横评表与扁平化行字典列表。"""
    flat_rows: list[dict] = []
    for rec in eval_records:
        dataset = str(rec.get("dataset", ""))
        algo = str(rec.get("algo", ""))
        status = str(rec.get("status", "unknown"))
        trajectory_type = _record_trajectory_type(rec)
        rpe_frame = _record_rpe_frame(rec)
        wall_s = rec.get("runtime_wall_s")
        gt_dur = rec.get("gt_duration_s")
        rtf = (float(wall_s) / float(gt_dur)) if (wall_s and gt_dur and float(gt_dur) > 0) else None
        if status != "ok" and not rec.get("umeyama_se3"):
            flat_rows.append(
                {
                    "dataset": dataset,
                    "algo": algo,
                    "trajectory_type": trajectory_type,
                    "rpe_frame": rpe_frame,
                    "aoe_rmse_deg": None,
                    "tilt_rmse_deg": None,
                    "yaw_rmse_deg": None,
                    "rpe_rot_deg": None,
                    "status": status,
                    "time_coverage_pct": rec.get("time_coverage_pct", 0.0),
                    "ate_ume_rmse_mm": None,
                    "ate_ume_z_rmse_mm": None,
                    "ate_init_rmse_mm": None,
                    "rpe_1m_rmse_mm": None,
                    "rpe_5m_rmse_mm": None,
                    "revisit_rmse_mm": None,
                    "revisit_p95_mm": None,
                    "sim3_ate_rmse_mm": None,
                    "sim3_scale": None,
                    "runtime_wall_s": wall_s,
                    "rtf": rtf,
                    "note": rec.get("failure_reason", status),
                }
            )
            continue

        ume = rec.get("umeyama_se3", {})
        init_m = rec.get("init_se3", {})
        rpe = rec.get("rpe_se3", {})
        rev = rec.get("revisit_se3", {})
        sim3 = rec.get("sim3", {})
        flat_rows.append(
            {
                "dataset": dataset,
                "algo": algo,
                "trajectory_type": trajectory_type,
                "rpe_frame": rpe_frame,
                "aoe_rmse_deg": ume.get("aoe_rmse_deg") if rpe_frame == "se3_body" else None,
                "tilt_rmse_deg": ume.get("tilt_rmse_deg") if rpe_frame == "se3_body" else None,
                "yaw_rmse_deg": (rec.get("orientation_metrics") or {}).get("yaw_rmse_deg") if rpe_frame == "se3_body" else None,
                "rpe_rot_deg": rpe.get("1m", {}).get("rot_rmse_deg") if rpe_frame == "se3_body" else None,
                "status": status,
                "time_coverage_pct": rec.get("time_coverage_pct"),
                "ate_ume_rmse_mm": ume.get("ate_3d_rmse_mm"),
                "ate_ume_z_rmse_mm": ume.get("ate_z_rmse_mm"),
                "ate_init_rmse_mm": init_m.get("ate_3d_rmse_mm"),
                "rpe_1m_rmse_mm": rpe.get("1m", {}).get("trans_rmse_mm"),
                "rpe_5m_rmse_mm": rpe.get("5m", {}).get("trans_rmse_mm"),
                "revisit_rmse_mm": rev.get("rmse_mm"),
                "revisit_p95_mm": rev.get("p95_mm"),
                "sim3_ate_rmse_mm": sim3.get("ate_3d_rmse_mm") if sim3 else None,
                "sim3_scale": sim3.get("scale") if sim3 else None,
                "runtime_wall_s": wall_s,
                "rtf": rtf,
                "note": rec.get("note", ""),
            }
        )

    type_order = {"causal_online": 0, "global_final": 1, "unknown": 2}

    def rank_value(value: float | None) -> float:
        return float(value) if value is not None and math.isfinite(float(value)) else float("inf")

    flat_rows.sort(
        key=lambda r: (
            type_order.get(r["trajectory_type"], 2),
            r["dataset"],
            0 if r["status"] == "ok" and (r["time_coverage_pct"] or 0.0) >= 80.0 else 1,
            rank_value(r["ate_ume_rmse_mm"]),
            r["algo"],
        )
    )

    position_only = any(row["rpe_frame"] == "world_pos_increment" for row in flat_rows)
    increment_label = "RPE / PosInc_1m / PosInc_5m (mm)"
    header = (
        "| 数据集 | 算法 | 轨迹类型 | rpe_frame | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | "
        + increment_label + " | AOE / Tilt / Yaw / RPE-Rot (deg) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / scale) | 耗时 RTF |"
    )
    separator = "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines: list[str] = []
    for trajectory_type, title in (
        ("causal_online", "Causal Online"),
        ("global_final", "Global Final"),
        ("unknown", "Unknown Trajectory Type"),
    ):
        group = [row for row in flat_rows if row["trajectory_type"] == trajectory_type]
        if not group:
            continue
        best_ate_by_dataset: dict[str, float] = {}
        for row in group:
            value = row["ate_ume_rmse_mm"]
            if row["status"] == "ok" and value is not None and math.isfinite(float(value)):
                dataset = row["dataset"]
                best_ate_by_dataset[dataset] = min(best_ate_by_dataset.get(dataset, float("inf")), float(value))
        lines.extend(["", f"### {title}", "", header, separator])
        for row in group:
            rev_str = "—"
            if row["revisit_rmse_mm"] is not None and math.isfinite(float(row["revisit_rmse_mm"])):
                rev_str = f"{_fmt_mm(row['revisit_rmse_mm'])} / {_fmt_mm(row['revisit_p95_mm'])}"
            sim3_str = "—"
            if row["sim3_ate_rmse_mm"] is not None and math.isfinite(float(row["sim3_ate_rmse_mm"])):
                sim3_str = f"{_fmt_mm(row['sim3_ate_rmse_mm'])} ({float(row['sim3_scale']):.3f})"
            rtf_str = f"{float(row['rtf']):.2f}x" if row["rtf"] is not None else "—"
            attitude_str = " / ".join(_fmt_mm(row[key]) for key in ("aoe_rmse_deg", "tilt_rmse_deg", "yaw_rmse_deg", "rpe_rot_deg"))
            increment_str = f"{_fmt_mm(row['rpe_1m_rmse_mm'])} / {_fmt_mm(row['rpe_5m_rmse_mm'])}"
            lines.append(
                f"| {row['dataset']} | {row['algo']} | {row['trajectory_type']} | {row['rpe_frame']} | {row['status']} | {_fmt_pct(row['time_coverage_pct'])} | "
                f"{_format_best_ate(row, best_ate_by_dataset)} | {_fmt_mm(row['ate_ume_z_rmse_mm'])} | "
                f"{_fmt_mm(row['ate_init_rmse_mm'])} | {increment_str} | {attitude_str} | {rev_str} | {sim3_str} | {rtf_str} |"
            )
    if position_only:
        lines.append("\n注：rpe_frame=world_pos_increment 时，1m/5m 列为 PosInc_1m / PosInc_5m (world, no GT rot)，不是 SE(3) 机体 RPE；姿态指标为 N/A。")
    return "\n".join(lines).lstrip("\n"), flat_rows


def write_flat_csv(path: Path, flat_rows: Sequence[dict]) -> Path:
    """将扁平化对比结果导出为 CSV 便于制图或外部分析。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not flat_rows:
        out.write_text("", encoding="utf-8")
        return out
    fieldnames = list(flat_rows[0].keys())
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        attitude_fields = {"aoe_rmse_deg", "tilt_rmse_deg", "yaw_rmse_deg", "rpe_rot_deg"}
        for row in flat_rows:
            writer.writerow({key: "N/A" if key in attitude_fields and value is None else value for key, value in row.items()})
    return out
