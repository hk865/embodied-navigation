"""区分全位姿、连续位置和仅有首末相对变换的真值。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.evaluation import TruthTrajectory, _relative_errors

from embodied_navigation.common.geometry.rigid import rotation_angle
from embodied_navigation.localization_mapping.backend.baseline_benchmark import load_tum_trajectory
from embodied_navigation.localization_mapping.backend.trajectory_metrics import align_umeyama_se3


# 动态序列的独立定位点约每 0.2 秒一簇。超过 0.25 秒的空档不插值，也不跨段配对。
MAX_GAP_NS = 250_000_000


def _sample(t, xyz, target):
    """仅在有观测支撑时使用线性插值，附上分段编号以识别跨越的空档。"""
    gaps = np.diff(t) > MAX_GAP_NS
    labels = np.r_[0, np.cumsum(gaps)]
    left = np.clip(np.searchsorted(t, target, side="right") - 1, 0, len(t) - 1)
    right = np.minimum(len(t) - 1, left + 1)
    valid = (target >= t[0]) & (target <= t[-1])
    valid &= (target == t[left]) | (labels[left] == labels[right])
    weight = (target - t[left]) / np.maximum(1, t[right] - t[left])
    return xyz[left] + weight[:, None] * (xyz[right] - xyz[left]), np.where(valid, labels[left], -1)


def _rms_m(delta):
    """计算三维残差模长的均方根，单位为米。空集不计分。"""
    return float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))) if len(delta) else None


class Reference:
    """输入轨迹统一取 IMU 原点，不用未知外参拟合 GNSS 或标记相机的杆臂。"""

    def __init__(self, root: Path):
        """读取连续定位点或标记相机的首末变换及序列时长。"""
        self.full_pose = root.name == "lobby-walk"
        self.rtk = (root / "truth.tum").is_file()
        if self.rtk:
            times, self.xyz, quat = load_tum_trajectory(root / "truth.tum")
            if self.full_pose:
                self.poses = TruthTrajectory(times, self.xyz, Rotation.from_quat(quat))
            self.times = np.rint(times * 1e9).astype(np.int64)
            self.duration_s = float(times[-1] - times[0])
        else:
            raw = (root / "aruco.txt").read_text().split("bag_time:")
            values = np.fromstring(raw[0], sep=" ")
            self.ref_r = values[:9].reshape(3, 3)
            self.ref_p = values[9:].reshape(3)
            self.duration_s = float(raw[1].strip().removesuffix("s"))
            self.first_scan_ns = json.loads((root / "manifest.json").read_text())["first_ns"]["O"]

    def score(self, stamp_ns, positions, rotations) -> dict:
        """核验估计时间轴，按真值类型统计轨迹误差和相邻帧步长。"""
        t = np.asarray(stamp_ns, dtype=np.int64)
        dt = np.diff(t)
        if not len(dt) or np.any(dt <= 0):
            raise ValueError("轨迹需含至少两个时间严格递增的样本")
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        result = dict(frames=len(t), duration_s=float(t[-1] - t[0]) * 1e-9,
                      interval_median_s=float(np.median(dt)) * 1e-9,
                      interval_max_s=float(dt.max()) * 1e-9, reference_s=self.duration_s,
                      step_p95_m=float(np.percentile(steps, 95)), step_max_m=float(steps.max()),
                      ate_m=None, delta1_m=None, delta5_m=None)
        if self.rtk:
            result.update(self._score_positions(t, positions))
            if self.full_pose:
                result["reference"] = "大厅世界系机体指令轨迹"
                truth = self.poses.interpolate(t * 1e-9)
                est = np.broadcast_to(np.eye(4), truth.shape).copy()
                est[:, :3, :3], est[:, :3, 3] = rotations, positions
                # 大厅相机恰为 10 Hz。只取整秒同戳对，不用邻近帧跨越缺口。
                for seconds in (1, 5):
                    target = t + seconds * 1_000_000_000
                    a = np.flatnonzero(np.isin(target, t))
                    b = np.searchsorted(t, target[a])
                    result[f"rpe{seconds}"] = _relative_errors(est, truth, a, b)
                result["endpoint_translation_diff_m"] = _relative_errors(
                    est, truth, np.array([0]), np.array([len(t)-1]))["rte_rmse_m"]
        else:
            result.update(self._score_endpoints(t, positions, rotations, steps))
        return result

    def _score_positions(self, t, positions):
        """对齐全程位置，按相同世界坐标系比较一秒和五秒位移。"""
        truth, labels = _sample(self.times, self.xyz, t)
        valid = labels >= 0
        r, p = align_umeyama_se3(positions[valid], truth[valid])
        aligned = positions @ r.T + p
        errors = aligned - truth
        continuous = valid[1:] & valid[:-1] & (labels[1:] == labels[:-1]) & (np.diff(t) <= MAX_GAP_NS)
        covered = float(np.diff(t)[continuous].sum()) * 1e-9
        output = dict(matched=int(valid.sum()), coverage=covered / self.duration_s,
                      ate_m=_rms_m(errors[valid]), reference="纯位置，全程刚体对齐，世界系增量")
        # 位置参考缺少旋转，端差仅比较刚体对齐后的首末位移向量。
        if valid[0] and valid[-1]:
            output["endpoint_translation_diff_m"] = float(np.linalg.norm(errors[-1]-errors[0]))
        _, start_labels = _sample(t, aligned, t)
        for seconds in (1, 5):
            target = t + seconds * 1_000_000_000
            gt_end, gt_labels = _sample(self.times, self.xyz, target)
            est_end, est_labels = _sample(t, aligned, target)
            pairs = valid & (gt_labels == labels) & (est_labels == start_labels)
            output[f"delta{seconds}_pairs"] = int(pairs.sum())
            output[f"delta{seconds}_m"] = _rms_m((est_end - gt_end - errors)[pairs])
        return output

    def _score_endpoints(self, t, positions, rotations, steps):
        """比较首末相对变换，并单列走廊退化段的步长和采样间隔。"""
        # 沿用 M3DGR ArUco_evaluate.py 的首帧逆乘末帧。标记相机到 IMU 的外参未知。
        last = len(t) - 1
        while last and np.allclose(positions[last - 1], positions[last]) and np.allclose(
                rotations[last - 1], rotations[last]):
            last -= 1
        relative_p = rotations[0].T @ (positions[last] - positions[0])
        relative_r = rotations[0].T @ rotations[last]
        elapsed = t - self.first_scan_ns
        mask = (elapsed[:-1] >= 60_000_000_000) & (elapsed[1:] <= 115_000_000_000)
        segment = steps[mask]
        return dict(
            reference="仅首末变换，IMU 与标记相机坐标差未补偿",
            coverage=min(1.0, float(t[last] - t[0]) * 1e-9 / self.duration_s),
            endpoint_xyz_m=relative_p.tolist(), endpoint_m=float(np.linalg.norm(relative_p)),
            endpoint_deg=float(np.degrees(rotation_angle(np.eye(3), relative_r))),
            reference_xyz_m=self.ref_p.tolist(), reference_m=float(np.linalg.norm(self.ref_p)),
            reference_deg=float(np.degrees(rotation_angle(np.eye(3), self.ref_r))),
            endpoint_translation_diff_m=float(np.linalg.norm(relative_p - self.ref_p)),
            endpoint_rotation_diff_deg=float(np.degrees(rotation_angle(self.ref_r, relative_r))),
            corridor_steps=len(segment),
            corridor_step_p95_m=float(np.percentile(segment, 95)) if len(segment) else None,
            corridor_step_max_m=float(segment.max()) if len(segment) else None,
            corridor_interval_max_s=float(np.diff(elapsed)[mask].max()) * 1e-9 if len(segment) else None,
        )
