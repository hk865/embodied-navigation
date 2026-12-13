"""同一规范、原点和扰动约定下的轨迹一致性与独立标定收据。"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from ...common.geometry import SE3
from ...common.geometry.lie import hat


@dataclass(frozen=True)
class MountCalibration:
    """从传感器报告位姿到被跟踪刚体的右乘安装变换，含独立录制身份。"""

    T_sensor_body: np.ndarray
    time_offset_s: float
    digest: str
    calibration_recording: str
    scoring_as_of_ns: int

    @classmethod
    def read(cls, path: Path, dataset: str, *, truth_path: Path, test_interval_ns,
             scoring_as_of_ns=None):
        payload = Path(path).read_bytes()
        row = json.loads(payload)
        source = row.get("calibration_recording")
        if (not dataset or row.get("evaluation_recording") != dataset
                or not isinstance(source, str) or not source.strip()):
            raise ValueError("外参须来自独立录制，并显式绑定所评测序列")
        source_digest = row.get("calibration_truth_sha256", "")
        target_digest = hashlib.sha256()
        with Path(truth_path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                target_digest.update(block)
        target = target_digest.hexdigest()
        if (not re.fullmatch("[0-9a-f]{64}", source_digest) or source_digest == target
                or row.get("evaluation_truth_sha256") != target):
            raise ValueError("独立标定须绑定测试真值摘要，且拟合真值不能与测试文件相同")
        interval = row.get("fit_interval_ns", ())
        available = row.get("available_ns")
        as_of_ns = time.time_ns() if scoring_as_of_ns is None else scoring_as_of_ns
        if (len(interval) != 2 or any(type(t) is not int for t in (*interval, available, as_of_ns))
                or not 0 <= interval[0] <= interval[1] or not 0 <= available <= as_of_ns):
            raise ValueError("标定产物尚未在评测可知时间冻结，或拟合时间窗无效")
        same_recording = (source.casefold() == dataset.casefold()
                          or requires_calibration(dataset) and requires_calibration(source))
        if same_recording and (row.get("fit_clock_id") != "evaluation_sensor"
                               or max(interval[0], test_interval_ns[0]) <= min(interval[1], test_interval_ns[1])):
            raise ValueError("同一录制的标定段必须使用相同采样时钟，且与测试段严格不重叠")
        time_offset = float(row["time_offset_s"])
        if not np.isfinite(time_offset):
            raise ValueError("标定时偏必须有限")
        return cls(SE3(row["T_sensor_body"]).matrix, time_offset, hashlib.sha256(payload).hexdigest(), source, as_of_ns)


def requires_calibration(dataset: str) -> bool:
    return bool(re.search(r"dynamic[\s_-]*0*1(?![0-9])", dataset, re.IGNORECASE))


def normalized_anees(errors, covariances, *, trial_ids=None):
    """按有效维数归一化；每个独立试验只有一项误差时给出卡方区间。"""
    errors = np.asarray(errors, dtype=float)
    covariances = np.asarray(covariances, dtype=float)
    if errors.ndim != 2 or errors.shape[1] not in (3, 6):
        raise ValueError("姿态或位置误差须为三维或六维")
    count, dimension = errors.shape
    if (covariances.shape != (count, dimension, dimension)
            or not np.isfinite(errors).all() or not np.isfinite(covariances).all()
            or not np.allclose(covariances, covariances.swapaxes(1, 2))):
        raise ValueError("误差与有限对称协方差的维数须一致")
    if trial_ids is not None and (len(trial_ids) != count or len(set(trial_ids)) != count):
        raise ValueError("独立试验身份须逐项唯一")
    if count:
        lower = np.linalg.cholesky(covariances)
        whitened = np.linalg.solve(lower, errors[..., None])[..., 0]
        nees = np.einsum("ni,ni->n", whitened, whitened)
    else:
        nees = np.empty(0)
    dof = dimension * count
    return {
        "dimension": dimension, "samples": count,
        "normalized_anees": float(np.mean(nees) / dimension) if count else None,
        "coverage_95": float(np.mean(nees <= chi2.ppf(0.95, dimension))) if count else None,
        "independent_95_interval": (chi2.ppf([0.025, 0.975], dof) / dof).tolist()
        if trial_ids is not None and count else None,
    }


def trajectory_anees(poses, truth_poses, covariance, valid, *, T_reference_world,
                     T_sensor_body, position_only=False, reference_covariance=None, trial_ids=None):
    """在独立参考系计算未用测试真值对齐的误差，传播安装杆臂和坐标系旋转。"""
    reference = SE3(T_reference_world).matrix
    mount = SE3(T_sensor_body).matrix
    count = len(poses)
    valid = np.asarray(valid)
    poses, truth_poses = np.asarray(poses), np.asarray(truth_poses)
    covariance = np.asarray(covariance)
    if (valid.dtype.kind != "b" or valid.shape != (count,) or covariance.shape != (count, 6, 6)
            or poses.shape != (count, 4, 4) or truth_poses.shape != poses.shape):
        raise ValueError("轨迹、协方差与有效标志必须逐帧对应")
    source = poses[valid]
    estimate = reference @ source @ mount
    truth = truth_poses[valid]
    jac = np.zeros((len(source), 6, 6))
    jac[:, :3, :3] = mount[:3, :3].T
    jac[:, 3:, 3:] = reference[:3, :3]
    jac[:, 3:, :3] = -reference[:3, :3] @ source[:, :3, :3] @ hat(mount[:3, 3])
    cov = jac @ covariance[valid] @ jac.swapaxes(1, 2)
    if reference_covariance is not None:
        ref_cov = np.asarray(reference_covariance)
        if ref_cov.shape != (count, 6, 6):
            raise ValueError("参考误差协方差须在同一扰动系中逐帧给出")
        cov += ref_cov[valid]
    errors = truth[:, :3, 3] - estimate[:, :3, 3]
    if position_only:
        cov = cov[:, 3:, 3:]
    else:
        relative = estimate[:, :3, :3].swapaxes(1, 2) @ truth[:, :3, :3]
        rotations = Rotation.from_matrix(relative).as_rotvec() if len(relative) else np.zeros((0, 3))
        errors = np.column_stack((rotations, errors))
    ids = None if trial_ids is None else np.asarray(trial_ids)[valid].tolist()
    return normalized_anees(errors, cov, trial_ids=ids)


def score_covariance_stream(path, stage, stamps, poses, truth_poses, *, T_sensor_body, position_only=False):
    """从显式绑定阶段和时间戳的协方差包取对应边缘；拒绝借用在线协方差评分终轨。"""
    with np.load(path, allow_pickle=False) as data:
        if stage not in ("causal_online", "global_final") or str(data["trajectory_type"]) != stage:
            raise ValueError("协方差流的阶段与待评轨迹不符")
        if str(data["tangent_order"]) != "rot_B_trans_W":
            raise ValueError("协方差流必须在机体原点按右旋转、世界平移排序")
        axis = np.asarray(data["stamps_s"])
        idx = np.searchsorted(axis, stamps)
        if (axis.ndim != 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)
                or np.any(idx >= len(axis)) or not np.array_equal(axis[idx], stamps)):
            raise ValueError("逐帧协方差流须覆盖待评分的精确时间戳")
        return trajectory_anees(
            poses, truth_poses, data["covariance_6x6"][idx], data["covariance_valid"][idx],
            T_reference_world=data["T_reference_world"], T_sensor_body=T_sensor_body,
            position_only=position_only,
            reference_covariance=data["reference_covariance"][idx] if "reference_covariance" in data else None,
            trial_ids=data["independent_trial_ids"][idx] if "independent_trial_ids" in data else None)
