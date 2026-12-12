"""扫描边界上的单次测量所有权、几何选点和弱方向补全。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from ...common.geometry import transform_points
from ...common.geometry.lie import so3_exp
from .information_selection import PlaneObservation, commit_posterior, select_observations
from .map_core_bridge import key_fields, sufficient_snapshot_coverage
from .modality_scheduler import schedule_modalities, semi_static_aid
from .observability import PlaneModel, geometry_spectrum, plane_tangent
from .pose_graph import invert
from .pose_health import PoseHealth
from .surfaces import historical_plane_covariance, within_face


def match_snapshot(snapshot, keyframe, pose, config, consumed, prior):
    """在预测位姿查询有限支撑，按束挑选最近的独立历史面。"""
    body = keyframe.points_body()
    world = transform_points(pose, body)
    tree = cKDTree(world)
    radius = config.max_association_m
    lo, hi = world.min(axis=0) - radius, world.max(axis=0) + radius
    surfaces = snapshot.surfaces.within((tuple(lo), tuple(hi)))
    sample_indices = keyframe.sample_indices or range(len(body))
    capture_ids = set(keyframe.capture_ids or (keyframe.capture_id,))
    nearest = {}
    for surface in surfaces:
        if (surface.state != "verified" or surface.last_hit_ns >= keyframe.stamp_ns
                or any(c.evidence.capture_id in capture_ids for c in surface.contributions)):
            continue
        aux = surface.map_role == "semi_static_aux"
        if aux and (len({c.evidence.capture_id for c in surface.contributions}) < 2
                    or keyframe.stamp_ns - surface.last_hit_ns > config.health_lifetime_ns):
            continue
        low, high = np.asarray(surface.support_bounds_W)
        center = .5 * (low + high)
        indices = tree.query_ball_point(center, np.linalg.norm(.5 * (high - low)) + radius)
        if not indices:
            continue
        indices = np.asarray(indices)
        points = world[indices]
        normal = np.asarray(surface.normal_W)
        distances = np.abs(points @ normal + surface.offset_W)
        mask = (distances < radius) & np.all((points >= low - radius) & (points <= high + radius), axis=1)
        mask &= within_face(points, surface, snapshot.anchors)
        cov = historical_plane_covariance(surface, snapshot, config.range_sigma_m)
        model = PlaneModel.from_covariance(surface.physical_group_id, np.asarray(surface.center_W),
                                           normal, cov, surface.state, surface.map_role)
        body_normal = pose[:3, :3].T @ normal
        J = np.column_stack((np.cross(body[indices], body_normal), np.broadcast_to(normal, points.shape)))
        variance = np.einsum("ij,jk,ik->i", J, prior, J) + config.range_sigma_m ** 2
        if model.covariance_root is not None:
            uv = (points - model.center_W) @ plane_tangent(normal)
            shared = np.column_stack((uv, -np.ones(len(uv)))) @ model.covariance_root
            variance += np.einsum("ij,ij->i", shared, shared)
        mask &= distances**2 <= 9. * variance
        for index, distance in zip(indices[mask], distances[mask]):
            identity = f"{keyframe.capture_id}:{sample_indices[index]}"
            if identity in consumed:
                continue
            priority = (aux, distance, surface.surface_id)
            if index not in nearest or priority < nearest[index][0]:
                variance = config.range_sigma_m ** 2
                if aux:
                    if surface.static_prior <= 0.:
                        continue
                    variance /= surface.static_prior
                nearest[index] = priority, PlaneObservation(identity, body[index], model, variance)
    # 为只由少量束支持的稀疏结构优先留位。
    counts = {}
    for _, obs in nearest.values():
        group = obs.plane.physical_group_id
        counts[group] = counts.get(group, 0) + 1
    return [replace(obs, rare_structure=counts[obs.plane.physical_group_id] <= 3)
            for _, obs in nearest.values()]


def update_scan(state, frame, aid_candidates, consumed_pixels, consumed_windows):
    """只有明确的独立预测和冻结参考面才触发正式更新，前端后验沿用其原始来源。"""
    snapshot = state.scan_snapshot
    if snapshot is None or frame.prediction_covariance is None:
        return frame
    if frame.covariance_6x6 is not None or frame.frontend_health or frame.selected_observation_ids:
        raise ValueError("scan already has a committed frontend update")
    cfg = state.config.adaptive_geometry
    C = np.eye(4) if state._correction is None else state._correction
    pose = C @ frame.T_odom_body
    prior = np.asarray(frame.prediction_covariance)
    basis = np.eye(len(prior))
    basis[3:6, 3:6] = C[:3, :3]
    prior = basis @ prior @ basis.T
    obs = match_snapshot(snapshot, frame, pose, cfg, state.used_observations, prior[:6, :6])
    complete = sufficient_snapshot_coverage(snapshot)
    selected = select_observations(obs, pose, prior[:6, :6], budget=cfg.residual_budget,
                                   epsilon_d=cfg.epsilon_d, coverage_complete=complete)
    geom = selected.geometry
    spectrum = geometry_spectrum(geom.effective, epsilon_d=cfg.epsilon_d, coverage_complete=selected.coverage_complete,
                                 normal_noise=geom.normal_noise)
    eligible = state.subspace_hysteresis.update(spectrum, frame.stamp_ns)
    candidates = []
    if eligible and spectrum.status == "degenerate":
        candidates.extend(aid_candidates)
        aux = semi_static_aid(obs, pose, cost_s=cfg.auxiliary_cost_s)
        if aux is not None:
            candidates.append(aux)
    ids = {o.observation_id for o in selected.selected}
    schedule = schedule_modalities(spectrum, np.linalg.solve(geom.total, np.eye(6)), candidates,
                                   stamp_ns=state.available_ns, used_observation_ids=state.used_observations | ids,
                                   used_pixel_ids=state.used_pixels | set(consumed_pixels),
                                   used_imu_windows=tuple(set(state.used_windows).union(consumed_windows)))
    correction, covariance = commit_posterior(prior, geom.effective + schedule.information,
                                              geom.gradient + schedule.gradient)
    pose = pose.copy()
    pose[:3, :3] = pose[:3, :3] @ so3_exp(correction[:3])
    pose[:3, 3] += correction[3:6]
    # 关键帧保存于里程计坐标系，直到发布时才施加当次采用的地图校正。
    directions = spectrum.weak_directions @ basis[:6, :6]
    quality = dict(normalized_eigenvalues=tuple(spectrum.eigenvalues),
                   weak_directions=tuple(map(tuple, directions)),
                   permanent_geometry_status=spectrum.status,
                   tracking_status_after_aid=("aided" if schedule.selected else "well_conditioned"
                                              if spectrum.status == "well_conditioned" else "degraded"),
                   aid_gains=schedule.aid_gains, source_snapshot_key=key_fields(snapshot.key))
    state.used_observations.update(schedule.used_observation_ids)
    state.used_pixels.update(schedule.used_pixel_ids)
    state.used_windows = list(schedule.used_imu_windows)
    for aid in schedule.selected:
        ids.update(aid.observation_ids)
    state.scan_matrices = type(geom).assemble(geom.effective, geom.independent, geom.gradient,
                                              geom.total - geom.effective,
                                              auxiliary_information=schedule.information, normal_noise=geom.normal_noise)
    coords = basis[:6, :6]
    matrices = {name: (coords.T @ info @ coords).ravel().tolist() for name, info in (
        ("geometry_information", geom.effective), ("independent_information", geom.independent),
        ("total_information", state.scan_matrices.total))}
    return replace(frame, T_odom_body=invert(C) @ pose, prediction_covariance=None, measurement_information=matrices,
                   covariance_6x6=(basis.T @ covariance @ basis)[:6, :6],
                   frontend_health=quality, selected_observation_ids=tuple(sorted(ids)))


def scan_health(state, frame, *, lost=False):
    """以真正发布的在线坐标表达位姿边缘，旧 XYZ 桥明确返回不可用。"""
    C = np.eye(4) if state._correction is None else state._correction
    snapshot = state.scan_snapshot
    key = frame.frontend_health.get("source_snapshot_key")
    revision = key["pose_revision"] if key else 0
    covariance = frame.covariance_6x6
    if covariance is not None:
        rotate = np.eye(6)
        rotate[3:, 3:] = C[:3, :3]
        covariance = tuple((rotate @ covariance @ rotate.T).ravel())
    health = dict(frame.frontend_health)
    health["source_snapshot_key"] = key
    if health.get("weak_directions"):
        weak = np.array(health["weak_directions"], dtype=float)
        weak[:, 3:] = weak[:, 3:] @ C[:3, :3].T
        health["weak_directions"] = tuple(map(tuple, weak))
    if lost:
        health["tracking_status_after_aid"] = "lost"
    return PoseHealth(frame.stamp_ns, state.available_ns, state.available_ns + state.config.adaptive_geometry.health_lifetime_ns,
                      frame.key[0], revision, snapshot.frame_id if snapshot is not None else state.frame_id,
                      C @ frame.T_odom_body, covariance_6x6=covariance, covariance_valid=covariance is not None,
                      **health)
