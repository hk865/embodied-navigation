"""按实测时戳排序的位姿缓冲区。"""

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from .rigid import (
    as_transform, finite_float, quaternion_xyzw_from_matrix,
    rounded, slerp_quaternion_xyzw, transform_from_position_quaternion,
)

DEFAULT_MAX_PAIR_DT_S = 0.10


@dataclass(frozen=True)
class PairingResult:
    """测量时间配对结果与实际使用的证据时戳。"""

    ok: bool
    pose: object
    query_stamp_s: float
    used_pose_stamp_s: object
    dt_s: object
    interpolated: bool
    reason: object
    bracket_stamps: object = None

    def as_dict(self):
        return {
            "ok": self.ok,
            "query_stamp_s": rounded(self.query_stamp_s),
            "used_pose_stamp_s": rounded(self.used_pose_stamp_s),
            "dt_s": rounded(self.dt_s),
            "interpolated": self.interpolated,
            "reason": self.reason,
            "bracket_stamps": (
                None
                if self.bracket_stamps is None
                else [rounded(self.bracket_stamps[0]), rounded(self.bracket_stamps[1])]
            ),
        }


class PoseBuffer:
    """按时戳插入位姿，窗口内支持线性位置插值和球面姿态插值。"""

    def __init__(self, max_pair_dt_s=DEFAULT_MAX_PAIR_DT_S, samples=None):
        self.max_pair_dt_s = finite_float(max_pair_dt_s, "max_pair_dt_s")
        if self.max_pair_dt_s <= 0.0:
            raise ValueError("max_pair_dt_s must be positive")
        self._stamps = []
        self._poses = []
        self._last = PairingResult(
            False, None, float("nan"), None, None, False, "no_pose", None
        )
        if samples is not None:
            self.extend(samples)

    def __len__(self):
        return len(self._stamps)

    @property
    def stamps(self):
        """按时间顺序返回采样时戳。"""
        return np.asarray(self._stamps, dtype=float)

    @property
    def last_pairing(self):
        """读取最近一次配对结果。"""
        return self._last

    def add(self, stamp_s, pose):
        """按时戳顺序插入实测位姿。"""
        stamp = finite_float(stamp_s, "pose stamp")
        transform = as_transform(pose, "pose")
        position = bisect_right(self._stamps, stamp)
        self._stamps.insert(position, stamp)
        self._poses.insert(position, transform)
        return None

    def extend(self, samples):
        """批量插入位姿和时间。"""
        for sample in samples:
            if isinstance(sample, dict):
                self.add(sample["stamp_s"], sample["pose"])
            else:
                stamp, pose = sample
                self.add(stamp, pose)
        return None

    def pair(self, query_stamp_s):
        """记录并返回本次配对的结果。"""
        self._last = self.preview(query_stamp_s)
        return self._last

    def preview(self, query_stamp_s):
        """独立计算指定时戳的配对，无需改写上次结果。"""
        query = finite_float(query_stamp_s, "query stamp")
        stamps = np.asarray(self._stamps, dtype=float)
        if stamps.size == 0:
            return PairingResult(False, None, query, None, None, False, "no_pose", None)
        position = int(np.searchsorted(stamps, query, side="left"))
        lower = position - 1 if position > 0 else None
        upper = position if position < stamps.size else None
        candidates = [index for index in (lower, upper) if index is not None]
        nearest = min(candidates, key=lambda index: (abs(stamps[index] - query), index))
        nearest_dt = float(stamps[nearest] - query)
        if lower is not None and upper is not None:
            lower_dt = abs(float(stamps[lower] - query))
            upper_dt = abs(float(stamps[upper] - query))
            if lower_dt <= self.max_pair_dt_s and upper_dt <= self.max_pair_dt_s:
                span = float(stamps[upper] - stamps[lower])
                if span > 0.0:
                    alpha = (query - float(stamps[lower])) / span
                    if 1e-9 < alpha < 1.0 - 1e-9:
                        pose = interpolate_pose(
                            self._poses[lower], self._poses[upper], alpha
                        )
                        return PairingResult(
                            True,
                            pose,
                            query,
                            float(stamps[nearest]),
                            nearest_dt,
                            True,
                            None,
                            (float(stamps[lower]), float(stamps[upper])),
                        )
        if abs(nearest_dt) <= self.max_pair_dt_s:
            return PairingResult(
                True,
                np.array(self._poses[nearest], dtype=float, copy=True),
                query,
                float(stamps[nearest]),
                nearest_dt,
                False,
                None,
                None,
            )
        return PairingResult(
            False,
            None,
            query,
            float(stamps[nearest]),
            nearest_dt,
            False,
            "pairing_gap",
            None,
        )

    def pair_pose(self, query_stamp_s):
        """返回配对位姿，超出时间窗口时返回空值。"""
        result = self.pair(query_stamp_s)
        return result.pose if result.ok else None


def interpolate_pose(start, end, alpha):
    """在两帧之间插值平移和旋转。"""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    position = (1.0 - alpha) * start[:3, 3] + alpha * end[:3, 3]
    q_start = quaternion_xyzw_from_matrix(start[:3, :3])
    q_end = quaternion_xyzw_from_matrix(end[:3, :3])
    quaternion = slerp_quaternion_xyzw(q_start, q_end, alpha)
    return transform_from_position_quaternion(position, quaternion)
