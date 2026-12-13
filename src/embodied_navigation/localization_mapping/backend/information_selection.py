"""按六维弱方向选择定位测量，同一物理面的信息按块替换。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .observability import (
    GeometryMatrices, MOMENT_COLS, MOMENT_ROWS, PlaneModel, SCALE_L0_M, geometry_spectrum,
    moment_matrix, normal_noise_coefficients,
    plane_linearization, schur_plane, tangent_scale,
)


@dataclass(frozen=True)
class PlaneObservation:
    """一次独立测距；方差仅含此束独有的测量噪声。"""

    observation_id: str
    point_B: np.ndarray
    plane: PlaneModel
    variance: float
    rare_structure: bool = False


@dataclass(frozen=True)
class Selection:
    selected: tuple[PlaneObservation, ...]
    geometry: GeometryMatrices
    coverage_complete: bool
    early_stopped: bool
    bucket_counts: tuple[int, ...]


def scalar_gain(covariance, row, variance, direction):
    """计算指定方向的方差降幅、行列式收益和纯选择用协方差。"""
    row = np.asarray(row)
    projected = covariance @ row
    predicted = row @ projected
    reduction = np.outer(projected, projected) / (variance + predicted)
    gain = direction @ reduction @ direction
    return float(gain), 0.5 * np.log1p(predicted / variance), covariance - reduction


@dataclass
class _PlaneBlock:
    pose: np.ndarray
    latent: np.ndarray
    residual: np.ndarray
    precision: np.ndarray
    moment: np.ndarray
    effective: np.ndarray
    normal_coefficients: tuple

    def trial(self, contribution):
        moment = self.moment + contribution
        h, g, independent = schur_plane(
            self.pose, self.latent, moment_matrix(moment), self.precision, self.residual,
        )
        return moment, h, g, independent

    def normal_noise(self):
        # 以同一个共享面边缘精度作用于每个法向噪声模态，重复点的噪声界也随之饱和。
        weights = moment_matrix(self.moment)
        reduced, _, _ = schur_plane(np.eye(4), self.latent, weights, self.precision, np.zeros(4))
        return sum((jac.T @ reduced @ jac for jac in self.normal_coefficients), np.zeros((6, 6)))


def _conditional_gain(covariance, delta, weak):
    """从已条件化的面块增量计算弱空间内总方差降幅和对数行列式收益。"""
    lower = np.linalg.cholesky(covariance)
    update = lower.T @ delta @ lower
    system = np.eye(6) + 0.5 * (update + update.T)
    posterior = lower @ np.linalg.solve(system, lower.T)
    gain = np.sum((weak @ (covariance - posterior)) * weak)
    return float(gain), 0.5 * np.linalg.slogdet(system)[1], 0.5 * (posterior + posterior.T)


def select_observations(observations, T_world_body, prediction_pose_covariance, *, budget, epsilon_d,
                        coverage_complete=True, scale_l0_m=SCALE_L0_M, bucket_lookahead=4):
    """以位姿边缘副本评分，永久几何和稀缺结构保底均达标才可早停。

    同一物理组的局部簇统一使用首个历史面的切空间和先验。探测阶段只建立
    齐次矩与方向桶；每轮只对各桶的有限候选计算三维消元与精确收益。
    """
    if budget < 0 or bucket_lookahead < 1 or epsilon_d <= 0:
        raise ValueError("invalid selection budget or threshold")
    scale = tangent_scale(scale_l0_m)
    inverse_scale = np.diag(1. / scale.diagonal())
    prior = inverse_scale @ prediction_pose_covariance @ inverse_scale
    covariance = prior.copy()
    pose_information = np.linalg.solve(prior, np.eye(6))
    blocks, unique = {}, {}
    probes, probe_h = [], np.zeros((6, 6))
    rare_groups = set()
    for obs in observations:
        plane = obs.plane
        if plane.state != "verified" or plane.map_role != "permanent":
            continue
        if obs.observation_id in unique:
            continue
        unique[obs.observation_id] = obs
        if not np.isfinite(obs.variance) or obs.variance <= 0:
            raise ValueError("invalid independent range variance")
        group = plane.physical_group_id
        if group not in blocks:
            pose, latent, residual = plane_linearization(T_world_body, plane, scale_l0_m)
            blocks[group] = _PlaneBlock(pose, latent, residual, plane.prior_precision,
                                        np.zeros(10), np.zeros((6, 6)),
                                        normal_noise_coefficients(T_world_body, plane, scale_l0_m))
        block = blocks[group]
        point = np.r_[obs.point_B, 1.]
        row = point @ block.pose
        increment = point[MOMENT_ROWS] * point[MOMENT_COLS] / obs.variance
        probe_h += np.outer(row, row) / obs.variance
        probes.append((obs, increment, row))
        if obs.rare_structure:
            rare_groups.add(group)
    eigenbasis = np.linalg.eigh(probe_h)[1]
    buckets = defaultdict(list)
    for obs, increment, row in probes:
        bucket = int(np.argmax(np.abs(row @ eigenbasis)))
        buckets[bucket].append((obs, increment))
    for items in buckets.values():
        items.sort(key=lambda item: (not item[0].rare_structure, item[0].observation_id))
    counts = np.zeros(6, dtype=int)
    selected, sampled_groups, reserved = [], set(), set()
    effective = np.zeros((6, 6))
    selected_blocks = {}
    normal_noise = np.zeros((6, 6))
    noise_blocks = {}
    early_stopped = False
    for _ in range(min(budget, len(probes))):
        weak = geometry_spectrum(effective, epsilon_d=epsilon_d, coverage_complete=True,
                                 normal_noise=normal_noise).weak_directions
        best = None
        for bucket, items in buckets.items():
            for i, (obs, increment) in enumerate(items[:bucket_lookahead]):
                group = obs.plane.physical_group_id
                block = blocks[group]
                trial = block.trial(increment)
                gain, det, posterior = _conditional_gain(covariance, trial[1] - block.effective, weak)
                quota = bool(counts[bucket] == 0)
                missing_rare = obs.rare_structure and group not in reserved
                score = (missing_rare, quota, gain, det)
                if best is None or score > best[0]:
                    best = score, bucket, i, trial, posterior
        _, bucket, index, trial, covariance = best
        obs, _ = buckets[bucket].pop(index)
        group = obs.plane.physical_group_id
        block = blocks[group]
        effective += trial[1] - block.effective
        block.moment, block.effective, gradient, independent = trial
        selected_blocks[group] = (gradient, independent)
        noise = block.normal_noise()
        normal_noise += noise - noise_blocks.get(group, 0.)
        noise_blocks[group] = noise
        counts[bucket] += 1
        selected.append(obs)
        sampled_groups.add(group)
        if obs.rare_structure:
            reserved.add(group)
        if (coverage_complete and rare_groups <= reserved and all(counts[b] for b in buckets)
                and geometry_spectrum(effective, epsilon_d=epsilon_d, coverage_complete=True,
                                      normal_noise=normal_noise).status == "well_conditioned"):
            early_stopped = True
            break
    gradient = sum((item[0] for item in selected_blocks.values()), np.zeros(6))
    independent = sum((item[1] for item in selected_blocks.values()), np.zeros((6, 6)))
    geometry = GeometryMatrices.assemble(effective, independent, gradient, pose_information,
                                         normal_noise=normal_noise)
    represented = (len(sampled_groups) == len(blocks) and rare_groups <= reserved
                   and all(counts[bucket] for bucket in buckets))
    coverage = bool(coverage_complete and probes and (early_stopped or represented))
    return Selection(tuple(selected), geometry, coverage, early_stopped, tuple(map(int, counts)))


def commit_posterior(prediction_covariance, measurement_information, gradient, *, scale_l0_m=SCALE_L0_M):
    """从唯一原始完整先验提交线性高斯后验，保留与速度、偏置等状态的相关。"""
    prior = np.asarray(prediction_covariance, dtype=float)
    inverse_scale = np.diag(1. / tangent_scale(scale_l0_m).diagonal())
    lower = np.linalg.cholesky(prior)
    pose = inverse_scale @ lower[:6]
    system = np.eye(len(prior)) + pose.T @ measurement_information @ pose
    posterior = lower @ np.linalg.solve(system, lower.T)
    correction = -posterior[:, :6] @ inverse_scale @ gradient
    return correction, 0.5 * (posterior + posterior.T)
