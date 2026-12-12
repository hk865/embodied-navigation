"""可按快照和双时钟追溯的六自由度位姿健康契约。"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal, Mapping, Optional, Tuple

import numpy as np

from embodied_navigation.common.frozen_payload import as_payload, freeze
from .observability import SCALE_L0_M


@dataclass(frozen=True)
class PoseHealth:
    """谱使用米制白化坐标，协方差使用所声明参考点和未白化切空间。"""

    stamp_ns: int
    available_ns: int
    valid_until_ns: Optional[int]
    epoch: int
    pose_revision: int
    frame_id: str
    T_world_body: Tuple[Tuple[float, float, float, float], ...]
    reference_point_B: Tuple[float, float, float] = (0., 0., 0.)
    tangent_order: str = "rot_B_trans_W"
    perturbation_side: Literal["left", "right"] = "right"
    scale_l0_m: float = SCALE_L0_M
    covariance_6x6: Optional[Tuple[float, ...]] = None
    covariance_valid: bool = False
    normalized_eigenvalues: Tuple[float, float, float, float, float, float] = (0.,) * 6
    weak_directions: Tuple[Tuple[float, ...], ...] = ()
    permanent_geometry_status: Literal["well_conditioned", "degenerate", "insufficient_coverage"] = "insufficient_coverage"
    tracking_status_after_aid: Literal["well_conditioned", "aided", "degraded", "lost"] = "degraded"
    aid_gains: Mapping[str, float] = field(default_factory=dict)
    source_snapshot_key: Optional[Any] = None

    def __post_init__(self):
        transform = np.asarray(self.T_world_body, dtype=float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("T_world_body must be a finite 4x4 matrix")
        if self.covariance_valid and self.covariance_6x6 is None:
            raise ValueError("valid covariance is missing")
        if self.covariance_6x6 is not None:
            cov = np.asarray(self.covariance_6x6, dtype=float).reshape(6, 6)
            if not np.isfinite(cov).all() or not np.allclose(cov, cov.T, atol=1e-10):
                raise ValueError("invalid pose covariance")
            object.__setattr__(self, "covariance_6x6", tuple(cov.flatten()))
        object.__setattr__(self, "T_world_body", tuple(tuple(row) for row in transform))
        object.__setattr__(self, "reference_point_B", tuple(np.asarray(self.reference_point_B, float).reshape(3)))
        object.__setattr__(self, "normalized_eigenvalues", tuple(np.asarray(self.normalized_eigenvalues, float).reshape(6)))
        object.__setattr__(self, "weak_directions", tuple(tuple(np.asarray(row, float).reshape(6)) for row in self.weak_directions))
        if isinstance(self.source_snapshot_key, Mapping):
            object.__setattr__(self, "source_snapshot_key", freeze(self.source_snapshot_key))
        gains = {"semi_static_aux": 0., "texture": 0., "proprio": 0.}
        gains.update((key, float(value)) for key, value in self.aid_gains.items())
        object.__setattr__(self, "aid_gains", freeze(gains))

    @property
    def status(self):
        if self.tracking_status_after_aid == "lost":
            return "needs_active_loop"
        if self.tracking_status_after_aid == "well_conditioned":
            return "healthy"
        if self.permanent_geometry_status == "insufficient_coverage":
            return "unknown"
        return "degraded_lidar"

    @property
    def degradation_type(self):
        return "degraded_lidar" if self.permanent_geometry_status == "degenerate" else "none"

    @property
    def needs_active_loop(self):
        return self.tracking_status_after_aid == "lost"

    @property
    def recommended_action(self):
        if self.needs_active_loop:
            return "active_relocalize_spin"
        return "replan" if self.tracking_status_after_aid == "degraded" else "none"

    def as_dict(self):
        """保留旧健康消费者识别的状态与建议，同时序列化冻结快照身份。"""
        payload = {item.name: getattr(self, item.name) for item in fields(self)}
        key = self.source_snapshot_key
        if is_dataclass(key):
            payload["source_snapshot_key"] = {item.name: getattr(key, item.name) for item in fields(key)}
        payload.update(status=self.status, degradation_type=self.degradation_type,
                       needs_active_loop=self.needs_active_loop, recommended_action=self.recommended_action)
        return as_payload(payload)
