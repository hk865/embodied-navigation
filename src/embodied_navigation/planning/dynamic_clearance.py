"""由因果轨迹、定位协方差及停止距离派生时变净空。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Mapping, Optional, Protocol, Tuple

import numpy as np

from embodied_navigation.common.geometry.lie import hat
from embodied_navigation.localization_mapping.verified_map.spatial_index import transform_bounds


Vec3 = Tuple[float, float, float]
Bounds = Tuple[Vec3, Vec3]
Mat4 = Tuple[Tuple[float, float, float, float], ...]


class PoseHealth(Protocol):
    @property
    def stamp_ns(self) -> int: ...

    @property
    def available_ns(self) -> int: ...

    @property
    def valid_until_ns(self) -> Optional[int]: ...

    @property
    def epoch(self) -> int: ...

    @property
    def pose_revision(self) -> int: ...

    @property
    def frame_id(self) -> str: ...

    @property
    def T_world_body(self) -> Mat4: ...

    @property
    def reference_point_B(self) -> Vec3: ...

    @property
    def tangent_order(self) -> str: ...

    @property
    def perturbation_side(self) -> Literal["left", "right"]: ...

    @property
    def scale_l0_m(self) -> float: ...

    @property
    def covariance_6x6(self) -> Optional[Tuple[float, ...]]: ...

    @property
    def covariance_valid(self) -> bool: ...

    @property
    def normalized_eigenvalues(self) -> Tuple[float, ...]: ...

    @property
    def weak_directions(self) -> Tuple[Tuple[float, ...], ...]: ...

    @property
    def permanent_geometry_status(self) -> str: ...

    @property
    def tracking_status_after_aid(self) -> str: ...

    @property
    def aid_gains(self) -> Mapping[str, float]: ...

    @property
    def source_snapshot_key(self) -> Optional[object]: ...


class DynamicTrack(Protocol):
    @property
    def instance_id(self) -> str: ...

    @property
    def anchor_id(self) -> str: ...

    @property
    def state(self) -> str: ...

    @property
    def measured_ns(self) -> int: ...

    @property
    def available_ns(self) -> int: ...

    @property
    def valid_until_ns(self) -> Optional[int]: ...

    @property
    def local_box(self) -> Bounds: ...

    @property
    def velocity_W(self) -> Vec3: ...

    @property
    def covariance(self) -> Optional[Tuple[float, ...]]: ...

    @property
    def forecast(self) -> Tuple[Tuple[int, Vec3, Vec3], ...]: ...

    @property
    def clear_evidence_ids(self) -> Tuple[str, ...]: ...


def braking_distance(speed_m_s, latency_s, deceleration_m_s2):
    """包含命令延迟与匀减速停车两段距离。"""
    if latency_s < 0 or deceleration_m_s2 <= 0 or speed_m_s < 0:
        raise ValueError("invalid braking envelope")
    return speed_m_s * latency_s + speed_m_s ** 2 / (2 * deceleration_m_s2)


def decayed_cost(initial, elapsed_ns, half_life_s):
    if half_life_s <= 0 or elapsed_ns < 0:
        raise ValueError("invalid track decay interval")
    return initial * 2.0 ** (-elapsed_ns / (1e9 * half_life_s))


def pose_health_reason(health, snapshot, time_ns):
    if health.epoch != snapshot.key.epoch or health.pose_revision != snapshot.key.pose_revision:
        return "stale_pose_revision"
    origin = getattr(health, "source_snapshot_key", None)
    if origin is not None:
        get = origin.get if isinstance(origin, Mapping) else lambda name: getattr(origin, name)
        if (any(get(field) != getattr(snapshot.key, field) for field in
                ("map_id", "session_id", "epoch", "pose_revision", "config_digest"))
                or get("end_offset") > snapshot.key.end_offset or get("as_of_ns") > snapshot.key.as_of_ns):
            return "stale_pose_source"
    if health.frame_id != snapshot.frame_id:
        return "pose_frame_mismatch"
    if (health.available_ns > snapshot.key.as_of_ns or health.stamp_ns > time_ns
            or (health.valid_until_ns is not None and time_ns > health.valid_until_ns)):
        return "stale_pose_health"
    if health.tracking_status_after_aid == "lost":
        return "localization_lost"
    if not health.covariance_valid or health.covariance_6x6 is None:
        return "unknown_pose_covariance"
    return None


def _covariance(values, n):
    cov = np.asarray(values, dtype=float).reshape(n, n)
    if (not np.isfinite(cov).all() or not np.allclose(cov, cov.T)
            or np.linalg.eigvalsh(cov)[0] < -1e-10):
        raise ValueError("invalid covariance")
    return cov


def relative_point_covariance(health: PoseHealth, point_B, *, obstacle_cov_W=None,
                              cross_cov_W=None):
    """把机体参考点处的六维误差传播至检查点，可扣除共享锚点的互协方差。"""
    if not health.covariance_valid or health.covariance_6x6 is None:
        raise ValueError("unavailable pose covariance")
    pose = np.asarray(health.T_world_body)
    arm = np.asarray(point_B) - health.reference_point_B
    rot = pose[:3, :3]
    if health.tangent_order == "rot_B_trans_W" and health.perturbation_side == "right":
        jac = np.column_stack((-rot @ hat(arm), np.eye(3)))
    elif health.tangent_order == "trans_B_rot_B" and health.perturbation_side == "right":
        jac = np.column_stack((rot, -rot @ hat(arm)))
    elif health.tangent_order == "trans_W_rot_W" and health.perturbation_side == "left":
        jac = np.column_stack((np.eye(3), -hat(rot @ arm)))
    else:
        raise ValueError("unsupported pose perturbation convention")
    cov = jac @ _covariance(health.covariance_6x6, 6) @ jac.T
    if obstacle_cov_W is not None:
        cov += _covariance(obstacle_cov_W, 3)
    if cross_cov_W is not None:
        cross = np.asarray(cross_cov_W, dtype=float).reshape(3, 3)
        cov -= cross + cross.T
    return _covariance(cov, 3)


def directional_margin(covariance_W, normal_W, k=3.0):
    normal = np.asarray(normal_W, dtype=float)
    norm = np.linalg.norm(normal)
    if norm == 0 or not math.isfinite(norm) or k < 0:
        raise ValueError("invalid clearance direction or confidence factor")
    unit = normal / norm
    return k * math.sqrt(max(0., float(unit @ covariance_W @ unit)))


@dataclass(frozen=True)
class SweptClearance:
    status: str
    reason: str
    risk_cost: float = 0.
    dependencies: Tuple[str, ...] = ()


@dataclass(frozen=True)
class _Forecast:
    track: DynamicTrack
    knots: tuple
    pad: np.ndarray
    initial_cost: float
    half_life_s: float

    def box(self, stamp):
        last, lower, upper = self.knots[0]
        for tick, lo, hi in self.knots[1:]:
            if stamp <= tick:
                ratio = (stamp - last) / (tick - last)
                return lower + ratio * (lo - lower), upper + ratio * (hi - upper)
            last, lower, upper = tick, lo, hi
        offset = np.asarray(self.track.velocity_W) * ((stamp - last) * 1e-9)
        return lower + offset, upper + offset


def _intersects(p0, p1, lo0, hi0, lo1, hi1):
    """相对运动的六个线性半空间与同一时间区间求交。"""
    low, high = 0., 1.
    for a, b in zip(np.r_[p0 - lo0, hi0 - p0], np.r_[p1 - lo1, hi1 - p1]):
        if a < 0 and b < 0:
            return False
        if a < 0:
            low = max(low, a / (a - b))
        elif b < 0:
            high = min(high, a / (a - b))
    return low <= high


class DynamicClearance:
    """在固定知识切片上比较机体扫掠与逐段线性预测框。"""

    @classmethod
    def from_slice(cls, snapshot):
        return cls(snapshot.dynamic_tracks, snapshot.anchors, snapshot.key.as_of_ns,
                   track_costs=snapshot.profile.track_costs)

    def __init__(self, tracks: Tuple[DynamicTrack, ...], anchors: Mapping[str, Mat4], as_of_ns: int,
                 *, half_life_s=1., horizon_s=2., k=3., track_costs=()):
        if half_life_s <= 0 or horizon_s <= 0:
            raise ValueError("invalid track forecast policy")
        self.k = k
        policies = {identity: (initial, half) for identity, initial, half in track_costs}
        if any(not (math.isfinite(initial) and initial >= 0 and math.isfinite(half) and half > 0)
               for initial, half in policies.values()):
            raise ValueError("invalid track cost policy")
        self.horizon_ns = int(horizon_s * 1e9)
        predictions = []
        for track in tracks:
            if track.available_ns > as_of_ns or track.measured_ns > as_of_ns or track.state == "evicted":
                continue
            anchor = anchors[track.anchor_id]
            pose = np.asarray(getattr(anchor, "T_W_K", anchor), dtype=float)
            # 仅实测盒在锚点局部系。预测上下界与速度已在世界系。
            bounds = np.asarray(track.local_box, dtype=float)
            velocity = np.asarray(track.velocity_W, dtype=float)
            if (bounds.shape != (2, 3) or velocity.shape != (3,) or pose.shape != (4, 4)
                    or not np.isfinite(bounds).all() or not np.isfinite(velocity).all()
                    or not np.isfinite(pose).all() or np.any(bounds[0] > bounds[1])):
                raise ValueError("invalid_track_box")
            knots = [(track.measured_ns, *np.asarray(transform_bounds(bounds, pose)))]
            for tick, lower, upper in track.forecast:
                bounds = np.asarray((lower, upper), dtype=float)
                if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                        or np.any(bounds[0] > bounds[1]) or tick <= knots[-1][0]):
                    raise ValueError("invalid_track_forecast")
                knots.append((tick, *bounds))
            pad = np.zeros(3)
            if track.covariance is not None:
                dim = math.isqrt(len(track.covariance))
                cov = _covariance(track.covariance, dim)
                if dim < 2:
                    raise ValueError("invalid_track_covariance")
                pad[:min(dim, 3)] = k * np.sqrt(np.maximum(0., np.diag(cov)[:3]))
            initial, half = policies.get(track.instance_id, (1., half_life_s))
            predictions.append(_Forecast(track, tuple(knots), pad, initial, half))
        self.predictions = tuple(predictions)

    def sweep(self, start, end, start_ns, end_ns, *, radius_m, height_m,
              stop_distance_m=0., covariance_W=None):
        """以支撑点为原点检查全身包围柱与运动方向上的停车包络。"""
        if end_ns < start_ns:
            raise ValueError("backwards sweep")
        p0 = np.asarray(start, dtype=float)
        p1 = np.asarray(end, dtype=float)
        direction = p1 - p0
        length = np.linalg.norm(direction)
        stop = direction * (stop_distance_m / length) if length else np.zeros(3)
        # 机体检查点和轨迹框的各轴标准差共同扩展时空半空间。
        ego_pad = (np.zeros(3) if covariance_W is None else
                   self.k * np.sqrt(np.maximum(0., np.diag(covariance_W))))
        dependencies = []
        cost = 0.
        unknown = False
        for pred in self.predictions:
            track = pred.track
            expiry = track.measured_ns + self.horizon_ns
            if track.valid_until_ns is not None:
                expiry = min(expiry, track.valid_until_ns)
            ticks = sorted({start_ns, end_ns, *(t for t, _, _ in pred.knots if start_ns < t < end_ns)})
            if start_ns < expiry < end_ns:
                ticks = sorted([*ticks, expiry])
            if len(ticks) == 1:
                ticks.append(end_ns)
            for a, b in zip(ticks, ticks[1:]):
                if end_ns == start_ns:
                    pa, pb = p0, p1
                else:
                    pa = p0 + ((a - start_ns) / (end_ns - start_ns)) * direction
                    pb = p0 + ((b - start_ns) / (end_ns - start_ns)) * direction
                lo0, hi0 = pred.box(min(a, expiry))
                lo1, hi1 = pred.box(min(b, expiry))
                stale = b > expiry
                if stale:
                    # 无新穿空时保留从实测位置到预测末端的不确定扫掠区。
                    observed = [row for row in pred.knots if row[0] <= expiry]
                    lo0 = lo1 = np.minimum.reduce([lo1, *(lo for _, lo, _ in observed)])
                    hi0 = hi1 = np.maximum.reduce([hi1, *(hi for _, _, hi in observed)])
                pad_lo = pred.pad + ego_pad + (radius_m, radius_m, height_m) + np.maximum(stop, 0)
                pad_hi = pred.pad + ego_pad + (radius_m, radius_m, 0.) + np.maximum(-stop, 0)
                lo0, lo1 = lo0 - pad_lo, lo1 - pad_lo
                hi0, hi1 = hi0 + pad_hi, hi1 + pad_hi
                if _intersects(pa, pb, lo0, hi0, lo1, hi1):
                    if not stale:
                        return SweptClearance("blocked", "dynamic_obstacle", dependencies=(track.instance_id,))
                    if not track.clear_evidence_ids:
                        dependencies.append(track.instance_id)
                        unknown = True
                    continue
                gap = np.maximum(0., np.maximum(np.minimum(lo0, lo1) - np.maximum(pa, pb),
                                                 np.minimum(pa, pb) - np.maximum(hi0, hi1)))
                distance = float(np.linalg.norm(gap))
                if distance < 1. and a <= expiry:
                    dependencies.append(track.instance_id)
                    weight = (b-a) / (end_ns-start_ns) if end_ns > start_ns else 1.
                    cost += weight * (1. - distance) * decayed_cost(
                        pred.initial_cost, a - track.measured_ns, pred.half_life_s)
        return SweptClearance("unknown" if unknown else "reachable",
                              "expired_track_occluded" if unknown else "clear",
                              cost, tuple(dict.fromkeys(dependencies)))
