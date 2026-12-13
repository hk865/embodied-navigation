"""本体历史、运动先验和采样配比的数组契约。"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from types import MappingProxyType
from typing import Mapping

import numpy as np

from embodied_navigation.common.geometry import pose_transform
from embodied_navigation.perception.dynamic_lidar_filter import _validate_se3


CHANNELS = {
    "imu_accel": 3, "imu_gyro": 3, "joint_pos": 12, "joint_vel": 12,
    "action": 12, "command": 3, "foot_contact": 4,
}


def finite_array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "buif" or not np.isfinite(array).all():
        raise ValueError(f"{name} 需要形状为 {shape} 的有限数值")
    return array


@dataclass(frozen=True)
class ProprioHistoryWindow:
    """连续轨迹中由旧到新的传感样本；关节和足端按部署原生顺序（右前、左前、右后、左后）排列。"""

    timestamp_ns: np.ndarray
    imu_accel: np.ndarray
    imu_gyro: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    action: np.ndarray
    command: np.ndarray
    foot_contact: np.ndarray
    policy_latent: np.ndarray | None = None

    def __post_init__(self):
        t = np.asarray(self.timestamp_ns)
        if (t.ndim != 1 or not t.size or t.dtype.kind not in "iu" or t[0] < 0
                or np.any(t[1:] <= t[:-1])):
            raise ValueError("时间戳须为非负、严格递增的整数纳秒序列")
        object.__setattr__(self, "timestamp_ns", t)
        for name, width in CHANNELS.items():
            array = finite_array(getattr(self, name), (len(t), width), name)
            object.__setattr__(self, name, array)
        if np.any((self.foot_contact < 0) | (self.foot_contact > 1)):
            raise ValueError("足端接触置信度须在零和一之间")
        if self.policy_latent is not None:
            latent = np.asarray(self.policy_latent)
            if latent.ndim != 2 or latent.shape[1] == 0:
                raise ValueError("隐状态需要非空通道")
            object.__setattr__(self, "policy_latent", finite_array(
                latent, (len(t), latent.shape[1]), "policy_latent"))


@dataclass(frozen=True)
class ProprioMotionPrior:
    """增量从窗尾机体系映射到窗首机体系；速度在窗尾机体系中表达。"""

    delta_t_body: np.ndarray
    vel_body_mps: np.ndarray
    cov_vel_diag: np.ndarray
    cov_delta_diag: np.ndarray
    slip_prob: float
    regime: str
    valid: bool
    timestamp_ns: int

    window_start_ns: int | None = None
    cov_delta_full: np.ndarray | None = None
    observation_ids: tuple[str, ...] = ()
    imu_source_id: str = "imu"

    @property
    def delta_covariance(self):
        """返回窗首机体系的完整位姿增量协方差，兼容旧对角记录。"""
        return np.diag(self.cov_delta_diag) if self.cov_delta_full is None else self.cov_delta_full

    @classmethod
    def from_prediction(cls, prediction, timestamp_ns, regime, valid=True):
        """将单窗的未批量化数组从对数方差和旋转向量解码为可消费的先验。"""
        delta = finite_array(prediction["delta_body"], (6,), "delta_body")
        angle = np.linalg.norm(delta[3:])
        xyz = 0.5 * np.sinc(angle / (2 * np.pi)) * delta[3:]
        transform = pose_transform(delta[:3], np.r_[np.cos(angle / 2), xyz])
        logit = finite_array(prediction["slip_logits"], (), "slip_logits")
        slip = np.exp(-np.logaddexp(0.0, -float(logit)))
        return cls(transform, prediction["vel_body"], np.exp(prediction["logvar_vel"]),
                   np.exp(prediction["logvar_delta"]), slip, regime, valid, timestamp_ns)

    def __post_init__(self):
        object.__setattr__(self, "delta_t_body", _validate_se3(self.delta_t_body))
        for name, width in (("vel_body_mps", 3), ("cov_vel_diag", 3), ("cov_delta_diag", 6)):
            a = finite_array(getattr(self, name), (width,), name)
            if name.startswith("cov_") and np.any(a <= 0):
                raise ValueError(f"{name} 方差须严格为正")
            object.__setattr__(self, name, a)
        if self.window_start_ns is not None and not 0 <= self.window_start_ns < self.timestamp_ns:
            raise ValueError("窗口起点必须早于窗尾")
        if not isinstance(self.imu_source_id, str) or not self.imu_source_id.strip():
            raise ValueError("本体窗口需要 IMU 来源身份")
        if self.cov_delta_full is not None:
            cov = finite_array(self.cov_delta_full, (6, 6), "cov_delta_full")
            if not np.allclose(cov, cov.T) or not np.allclose(np.diag(cov), self.cov_delta_diag):
                raise ValueError("窗口完整协方差须对称且与对角记录一致")
            np.linalg.cholesky(cov)
            object.__setattr__(self, "cov_delta_full", cov)
        if not isinstance(self.slip_prob, Real) or not 0 <= self.slip_prob <= 1:
            raise ValueError("打滑概率越界")
        if not isinstance(self.regime, str) or not self.regime.strip():
            raise ValueError("运动状态名称为空")
        if not isinstance(self.valid, (bool, np.bool_)):
            raise ValueError("有效标志须为布尔值")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, Integral) or self.timestamp_ns < 0:
            raise ValueError("时间戳须为非负整数纳秒")


@dataclass(frozen=True)
class ContactInnovation:
    """当前共享预测下的接触条件创新，速度行沿世界轴。"""

    window_start_ns: int
    window_end_ns: int
    observation_ids: tuple[str, ...]
    residual_W: np.ndarray
    innovation_covariance: np.ndarray
    measurement_jacobian: np.ndarray


@dataclass(frozen=True)
class ProprioWindow:
    """因果端点差的世界系三维约束及它与上一段位移的交叉协方差。"""

    window_start_ns: int
    window_end_ns: int
    delta_position_W: np.ndarray
    covariance_W: np.ndarray
    cross_previous_W: np.ndarray | None
    endpoint_cross: np.ndarray


@dataclass(frozen=True)
class _MixSpec:
    weights: Mapping[str, float]

    def __post_init__(self):
        if not self.weights or set(self.weights) - self.names:
            raise ValueError("配比为空或存在未支持的类别")
        values = list(self.weights.values())
        if any(isinstance(w, bool) or not isinstance(w, Real) or not np.isfinite(w) or w < 0 for w in values):
            raise ValueError("配比须为非负有限数")
        total = sum(values)
        if not np.isfinite(total) or total <= 0:
            raise ValueError("配比总和须为正且有限")
        object.__setattr__(self, "weights", MappingProxyType({k: v / total for k, v in self.weights.items()}))


class TerrainMixSpec(_MixSpec):
    names = {
        "flat",
        "rough",
        "slope",
        "stairs",
        "slippery_low_friction",
        "push_disturbance",
        "high_friction_rough",
        "steep_stairs",
        "blocked_wall",
    }


class PolicyMixSpec(_MixSpec):
    names = {"robogauge_moe_cts", "deterministic_student", "noisy_moe_cts", "zupt"}
