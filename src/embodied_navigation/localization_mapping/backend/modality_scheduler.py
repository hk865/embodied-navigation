"""基于永久几何弱空间和独立证据所有权调度辅助测量。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .observability import SCALE_L0_M, plane_linearization, schur_plane, tangent_scale


@dataclass(frozen=True)
class AidCandidate:
    """同一米制白化坐标的未加先验测量块，梯度采用预测减实测的残差符号。"""

    kind: str
    information: np.ndarray
    gradient: np.ndarray
    observation_ids: tuple[str, ...]
    cost_s: float
    pixel_ids: tuple[str, ...] = ()
    imu_windows: tuple[tuple[str, int, int], ...] = ()
    available_ns: Optional[int] = None
    valid_until_ns: Optional[int] = None
    correlation_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in ("semi_static_aux", "texture", "proprio"):
            raise ValueError("unknown aid kind")
        if not np.isfinite(self.cost_s) or self.cost_s <= 0.:
            raise ValueError("aid cost must be positive")
        if not (self.observation_ids or self.pixel_ids or self.imu_windows):
            raise ValueError("aid requires measurement provenance")
        if any(start >= end for _, start, end in self.imu_windows):
            raise ValueError("invalid measurement window")
        h = np.asarray(self.information, dtype=float)
        g = np.asarray(self.gradient, dtype=float)
        if h.shape != (6, 6) or g.shape != (6,) or not np.isfinite(g).all() or not np.isfinite(h).all():
            raise ValueError("invalid aid normal equations")
        if not np.allclose(h, h.T) or np.linalg.eigvalsh(h)[0] < -1e-10 * max(1., np.linalg.norm(h)):
            raise ValueError("aid information must be positive semidefinite")


@dataclass(frozen=True)
class AidSchedule:
    information: np.ndarray
    gradient: np.ndarray
    selected: tuple[AidCandidate, ...]
    aid_gains: dict[str, float]
    used_observation_ids: frozenset[str]
    used_pixel_ids: frozenset[str]
    used_imu_windows: tuple[tuple[str, int, int], ...]


def windows_overlap(left, right):
    """只有同一传感器的半开区间严格相交才视为重复观测。"""
    return any(a == b and t0 < s1 and s0 < t1 for a, t0, t1 in left for b, s0, s1 in right)


def schedule_modalities(spectrum, pose_covariance_y, candidates, *, stamp_ns, used_observation_ids=(),
                        used_pixel_ids=(), used_imu_windows=(), time_budget_s=None):
    """以单位时间内的弱向方差降幅排序；采纳一项后按新的选择用协方差重算。"""
    used = set(used_observation_ids)
    pixels = set(used_pixel_ids)
    windows = list(used_imu_windows)
    correlations = set()
    selected = []
    information, gradient = np.zeros((6, 6)), np.zeros(6)
    gains = {key: 0. for key in ("semi_static_aux", "texture", "proprio")}
    covariance = np.asarray(pose_covariance_y, dtype=float)
    weak = spectrum.weak_directions
    pending = list(candidates) if spectrum.status == "degenerate" else []
    budget = float("inf") if time_budget_s is None else time_budget_s
    while pending:
        best = None
        lower = np.linalg.cholesky(covariance)
        weak_variance = np.sum((weak @ covariance) * weak)
        for index, candidate in enumerate(pending):
            if (candidate.cost_s > budget or not used.isdisjoint(candidate.observation_ids)
                    or not pixels.isdisjoint(candidate.pixel_ids)
                    or not correlations.isdisjoint(candidate.correlation_ids)
                    or windows_overlap(windows, candidate.imu_windows)
                    or (candidate.available_ns is not None and stamp_ns < candidate.available_ns)
                    or (candidate.valid_until_ns is not None and stamp_ns > candidate.valid_until_ns)):
                continue
            system = np.eye(6) + lower.T @ candidate.information @ lower
            posterior = lower @ np.linalg.solve(system, lower.T)
            reduction = float(np.sum((weak @ (covariance - posterior)) * weak))
            if reduction <= 128. * np.finfo(float).eps * weak_variance:
                continue
            score = reduction / candidate.cost_s
            if best is None or score > best[0]:
                best = score, index, reduction, posterior
        if best is None:
            break
        _, index, reduction, covariance = best
        candidate = pending.pop(index)
        gains[candidate.kind] += reduction
        selected.append(candidate)
        budget -= candidate.cost_s
        used.update(candidate.observation_ids)
        pixels.update(candidate.pixel_ids)
        windows.extend(candidate.imu_windows)
        correlations.update(candidate.correlation_ids)
        information += candidate.information
        gradient += candidate.gradient
    return AidSchedule(information, gradient, tuple(selected), gains, frozenset(used),
                       frozenset(pixels), tuple(windows))


def semi_static_aid(observations, T_world_body, *, cost_s, scale_l0_m=SCALE_L0_M,
                    static_probability=1.0, available_ns=None, valid_until_ns=None):
    """对同一冻结切片中仍存续且通过可见性核验的静止辅助物体联合消元。"""
    if not 0. <= static_probability <= 1.:
        raise ValueError("static_probability must lie between zero and one")
    groups, ids = {}, set()
    for obs in observations:
        if (obs.plane.state == "verified" and obs.plane.map_role == "semi_static_aux"
                and obs.observation_id not in ids):
            groups.setdefault(obs.plane.physical_group_id, []).append(obs)
            ids.add(obs.observation_id)
    if not groups or static_probability == 0.:
        return None
    information, gradient = np.zeros((6, 6)), np.zeros(6)
    for group in groups.values():
        plane = group[0].plane
        J, A, r = plane_linearization(T_world_body, plane, scale_l0_m)
        points = np.asarray([np.r_[obs.point_B, 1.] for obs in group])
        variances = np.array([obs.variance for obs in group])
        if not np.isfinite(variances).all() or np.min(variances) <= 0:
            raise ValueError("invalid independent range variance")
        h, g, _ = schur_plane(points @ J, points @ A, 1. / variances, plane.prior_precision, points @ r)
        information += static_probability * h
        gradient += static_probability * g
    return AidCandidate("semi_static_aux", information, gradient, tuple(sorted(ids)), cost_s,
                        available_ns=available_ns, valid_until_ns=valid_until_ns,
                        correlation_ids=tuple("plane:" + group for group in groups))


def _texture_reduced(pose, nuisance, residual, variance):
    """固定规范后，用同一个正交投影消去纹素、曝光与共享历史位姿。"""
    sigma = np.sqrt(variance)
    X, Z, r = pose / sigma[:, None], nuisance / sigma[:, None], residual / sigma
    projected = X - Z @ (np.linalg.pinv(Z, rcond=1e-12) @ X)
    return projected.T @ projected, projected.T @ r


def texture_aid(pose_jacobian, nuisance_jacobian, residual, variance, *, pixel_ids, history_rows,
                cost_s, observation_ids=(), available_ns=None, valid_until_ns=None):
    """以联合消元块减去已有历史消元块，输入行均在同一扫描白化坐标和规范下。

    历史行与当前行使用不同采集身份。入参同时保留各行的来源像素；同一像素
    的重传只保留一行。无独立历史的纹理不提供可提交的横向测量。
    """
    pose = np.asarray(pose_jacobian, dtype=float)
    nuisance = np.asarray(nuisance_jacobian, dtype=float)
    r = np.asarray(residual, dtype=float)
    variance = np.asarray(variance, dtype=float)
    historic = np.asarray(history_rows, dtype=bool)
    ids = tuple(pixel_ids)
    if (pose.shape != (len(ids), 6) or nuisance.ndim != 2 or nuisance.shape[0] != len(ids)
            or r.shape != (len(ids),) or variance.shape != r.shape or historic.shape != r.shape
            or not np.isfinite(variance).all() or np.any(variance <= 0.)):
        raise ValueError("incompatible photometric rows")
    # 同一原始像素不可同时作为当前证据和历史证据。
    current_ids = {identifier for identifier, old in zip(ids, historic) if not old}
    keep, seen = [], set()
    for i, identifier in enumerate(ids):
        if identifier in seen or (historic[i] and identifier in current_ids):
            continue
        seen.add(identifier)
        keep.append(i)
    pose, nuisance, r, variance, historic = (array[keep] for array in (pose, nuisance, r, variance, historic))
    H, g = np.zeros((6, 6)), np.zeros(6)
    if historic.any() and (~historic).any():
        combined_h, combined_g = _texture_reduced(pose, nuisance, r, variance)
        history_h, history_g = _texture_reduced(pose[historic], nuisance[historic], r[historic], variance[historic])
        H, g = combined_h - history_h, combined_g - history_g
    return AidCandidate("texture", H, g, tuple(observation_ids), cost_s, tuple(sorted(seen)),
                        available_ns=available_ns, valid_until_ns=valid_until_ns)


def proprio_aid(innovation, pose_covariance, pose_state_cross_covariance, *, cost_s,
                source_id, scale_l0_m=SCALE_L0_M, valid_until_ns=None):
    """选用共享惯导预测下的腿端条件创新；裸惯导传播不再作为测量提交。"""
    from ..proprio_observer.b6_bridge import contact_measurement

    if innovation is None or pose_state_cross_covariance is None:
        return None
    H, g = contact_measurement(innovation, pose_covariance, pose_state_cross_covariance)
    scale = tangent_scale(scale_l0_m)
    stamp = innovation.window_end_ns
    return AidCandidate("proprio", scale.T @ H @ scale, scale.T @ g,
                        tuple(innovation.observation_ids), cost_s,
                        imu_windows=(("contact:" + source_id, innovation.window_start_ns, stamp),),
                        available_ns=stamp, valid_until_ns=valid_until_ns,
                        correlation_ids=("proprio:" + source_id,))


def proprio_window_aid(previous, current, previous_jacobian, current_jacobian, previous_residual,
                      current_residual, *, source_id, observation_ids, cost_s, valid_until_ns=None):
    """对相邻两窗联合白化，保留滑移相关，只采纳这一次独立的两窗联合约束。

    调用者给出相同位姿线性化点的米制雅可比与预测减实测残差。已回灌的
    激光观测、使用过的惯导窗应列入调度器的已消费来源。
    """
    from ..proprio_observer.b6_bridge import condition_adjacent_window

    if current.cross_previous_W is None:
        return None
    J, r, covariance = condition_adjacent_window(
        previous, current, previous_jacobian, current_jacobian, previous_residual, current_residual)
    H, g = np.zeros((6, 6)), np.zeros(6)
    for jac, residual, cov in ((previous_jacobian, previous_residual, previous.covariance_W),
                               (J, r, covariance)):
        lower = np.linalg.cholesky(cov)
        whitened = np.linalg.solve(lower, jac)
        H += whitened.T @ whitened
        g += whitened.T @ np.linalg.solve(lower, residual)
    return AidCandidate("proprio", H, g, tuple(observation_ids), cost_s,
                        imu_windows=((source_id, previous.window_start_ns, current.window_end_ns),),
                        available_ns=current.window_end_ns, valid_until_ns=valid_until_ns,
                        correlation_ids=("proprio:" + source_id,))
