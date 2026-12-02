"""Same-input ablation benchmark for causal dynamic SLAM and tangential vision.

Provides a deterministic, pure-NumPy/SciPy physical sensor simulator (32-beam
per-point timestamped LiDAR + 30 Hz 0.311 m extrinsic-offset RGB camera) and
runs three ablations on identical sensor streams:
1. ``static_only``
2. ``lidar_kf_imm``
3. ``lidar_kf_imm_tangential_photo``
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from embodied_navigation.common.geometry import quaternion_matrix
from embodied_navigation.perception.dynamic_lidar_filter import (
    DynamicLidarFilterConfig,
    PerPointDynamicLidarFilter,
    Se3Trajectory,
)
from embodied_navigation.perception.dynamic_track_estimator import (
    DynamicTrackIMMTracker,
    IMMTrackerConfig,
    TangentialPhotometricConfig,
    TangentialPhotometricUpdater,
)


def make_pose(xyz: SequenceLike, yaw_rad: float = 0.0, pitch_rad: float = 0.0) -> np.ndarray:
    """Build a 4x4 SE(3) pose from translation, yaw, and pitch."""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_yaw @ R_pitch
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


SequenceLike = tuple[float, float, float] | list[float] | np.ndarray


def default_extrinsics() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (T_body_lidar, T_body_camera, K) with realistic 0.311 m baseline offset."""
    T_body_lidar = np.eye(4, dtype=np.float64)
    T_body_lidar[:3, 3] = [0.0, 0.0, 0.38]

    # Optical camera frame: x right (-y_body), y down (-z_body), z forward (+x_body)
    T_body_camera = np.eye(4, dtype=np.float64)
    T_body_camera[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T_body_camera[:3, 3] = [0.311, 0.0, 0.38]

    K = np.array(
        [
            [292.57, 0.0, 256.0],
            [0.0, 292.57, 256.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T_body_lidar, T_body_camera, K


@dataclass(frozen=True)
class ActorBox:
    """Simple oriented/axis-aligned dynamic box used by synthetic raycaster."""

    center_fn: Any
    half_extents: tuple[float, float, float]
    textured: bool = True
    seed: int = 7


def _ray_aabb_intersect(
    origins: np.ndarray,
    dirs: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> np.ndarray:
    """Vectorized slab ray-AABB intersection distance (inf if miss)."""
    inv_d = np.where(np.abs(dirs) > 1e-9, 1.0 / np.where(np.abs(dirs) > 1e-9, dirs, 1e-9), 1e12)
    t0 = (bmin[None, :] - origins) * inv_d
    t1 = (bmax[None, :] - origins) * inv_d
    tmin = np.max(np.minimum(t0, t1), axis=1)
    tmax = np.min(np.maximum(t0, t1), axis=1)
    hit = (tmax >= np.maximum(tmin, 0.05)) & (tmax > 0.0)
    return np.where(hit, np.maximum(tmin, 0.05), np.inf)


def _ray_cylinder_intersect(
    origins: np.ndarray,
    dirs: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    z_min: float,
    z_max: float,
) -> np.ndarray:
    """Vectorized ray-vertical-cylinder intersection distance (inf if miss)."""
    ox = origins[:, 0] - cx
    oy = origins[:, 1] - cy
    dx = dirs[:, 0]
    dy = dirs[:, 1]
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - radius * radius
    disc = b * b - 4.0 * a * c
    valid = (a > 1e-9) & (disc >= 0.0)
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    t = np.where(valid, (-b - sqrt_d) / np.maximum(2.0 * a, 1e-9), np.inf)
    valid_t = np.isfinite(t) & (t > 0.05)
    t_safe = np.where(valid_t, t, 0.0)
    zhit = origins[:, 2] + t_safe * dirs[:, 2]
    return np.where(valid_t & (zhit >= z_min) & (zhit <= z_max), t, np.inf)


def _ray_static_scene_dist(origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Distance along rays to static corridor walls, floor/ramp, back wall, and thin pillar."""
    dists = np.full(len(origins), np.inf, dtype=np.float64)

    # Left/right corridor walls at y = +/- 2.8 m
    for y_wall in (-2.8, 2.8):
        hit_t = np.where(np.abs(dirs[:, 1]) > 1e-6, (y_wall - origins[:, 1]) / np.where(np.abs(dirs[:, 1]) > 1e-6, dirs[:, 1], 1.0), np.inf)
        vt = np.isfinite(hit_t) & (hit_t > 0.05)
        ts = np.where(vt, hit_t, 0.0)
        x_at = origins[:, 0] + ts * dirs[:, 0]
        z_at = origins[:, 2] + ts * dirs[:, 2]
        ok = vt & (x_at >= -1.0) & (x_at <= 11.5) & (z_at >= -0.2) & (z_at <= 3.2)
        dists = np.minimum(dists, np.where(ok, hit_t, np.inf))

    # Back wall at x = 11.0 m
    hit_x = np.where(np.abs(dirs[:, 0]) > 1e-6, (11.0 - origins[:, 0]) / np.where(np.abs(dirs[:, 0]) > 1e-6, dirs[:, 0], 1.0), np.inf)
    vx = np.isfinite(hit_x) & (hit_x > 0.05)
    ts_x = np.where(vx, hit_x, 0.0)
    y_at = origins[:, 1] + ts_x * dirs[:, 1]
    z_at = origins[:, 2] + ts_x * dirs[:, 2]
    ok_back = vx & (np.abs(y_at) <= 2.85) & (z_at >= -0.2) & (z_at <= 3.2)
    dists = np.minimum(dists, np.where(ok_back, hit_x, np.inf))

    # Flat floor (x < 5.5) + 14-deg sloped ramp (x >= 5.5)
    t_floor = np.where(dirs[:, 2] < -1e-6, (0.0 - origins[:, 2]) / np.minimum(dirs[:, 2], -1e-6), np.inf)
    vf = np.isfinite(t_floor) & (t_floor > 0.05)
    ts_f = np.where(vf, t_floor, 0.0)
    x_fl = origins[:, 0] + ts_f * dirs[:, 0]
    y_fl = origins[:, 1] + ts_f * dirs[:, 1]
    ok_fl = vf & (x_fl >= -1.0) & (x_fl <= 5.5) & (np.abs(y_fl) <= 2.85)
    dists = np.minimum(dists, np.where(ok_fl, t_floor, np.inf))

    slope = math.tan(math.radians(14.0))
    # Plane: z - slope * (x - 5.5) = 0 -> normal (-slope, 0, 1)
    denom = dirs[:, 2] - slope * dirs[:, 0]
    numer = slope * (origins[:, 0] - 5.5) - origins[:, 2]
    t_ramp = np.where(np.abs(denom) > 1e-6, numer / np.where(np.abs(denom) > 1e-6, denom, 1.0), np.inf)
    vr = np.isfinite(t_ramp) & (t_ramp > 0.05)
    ts_r = np.where(vr, t_ramp, 0.0)
    x_rm = origins[:, 0] + ts_r * dirs[:, 0]
    y_rm = origins[:, 1] + ts_r * dirs[:, 1]
    ok_rm = vr & (x_rm >= 5.5) & (x_rm <= 11.0) & (np.abs(y_rm) <= 2.85)
    dists = np.minimum(dists, np.where(ok_rm, t_ramp, np.inf))

    # Thin static pillar at (3.8, -0.95), radius 0.14 m, height 2.4 m
    t_pil = _ray_cylinder_intersect(origins, dirs, cx=3.8, cy=-0.95, radius=0.14, z_min=0.0, z_max=2.4)
    dists = np.minimum(dists, t_pil)

    # Narrow static partition wall at x=3.6, y in [-2.8, -1.35] for occlusion test
    hit_part = np.where(
        np.abs(dirs[:, 0]) > 1e-6,
        (3.6 - origins[:, 0]) / np.where(np.abs(dirs[:, 0]) > 1e-6, dirs[:, 0], 1.0),
        np.inf,
    )
    vp = np.isfinite(hit_part) & (hit_part > 0.05)
    ts_p = np.where(vp, hit_part, 0.0)
    y_part = origins[:, 1] + ts_p * dirs[:, 1]
    z_part = origins[:, 2] + ts_p * dirs[:, 2]
    ok_part = vp & (y_part >= -2.8) & (y_part <= -1.35) & (z_part >= 0.0) & (z_part <= 2.4)
    dists = np.minimum(dists, np.where(ok_part, hit_part, np.inf))
    return dists


def _actor_texture(local_u: np.ndarray, local_v: np.ndarray, *, textured: bool) -> np.ndarray:
    """Rich multi-frequency texture on torso when textured=True, flat grey otherwise."""
    if not textured:
        return np.full_like(local_u, 130.0)
    return (
        128.0
        + 48.0 * np.sin(16.0 * local_u + 1.5 * local_v)
        + 36.0 * np.cos(22.0 * local_v - 4.0 * local_u)
        + 18.0 * np.sin(35.0 * local_u) * np.cos(31.0 * local_v)
    )


def render_camera_frame(
    T_world_body: np.ndarray,
    T_body_camera: np.ndarray,
    K: np.ndarray,
    actors: list[tuple[np.ndarray, tuple[float, float, float], bool]],
    *,
    width: int = 256,
    height: int = 256,
    scale_k: float = 0.5,
) -> np.ndarray:
    """Render a synthetic pinhole grayscale frame with occlusion and actor texture."""
    Ks = K.copy()
    Ks[:2] *= scale_k
    fx, fy = float(Ks[0, 0]), float(Ks[1, 1])
    cx, cy = float(Ks[0, 2]), float(Ks[1, 2])
    T_wc = T_world_body @ T_body_camera
    R_wc, t_wc = T_wc[:3, :3], T_wc[:3, 3]

    ug, vg = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(ug - cx) / fx, (vg - cy) / fy, np.ones_like(ug)], axis=-1).reshape(-1, 3)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=1, keepdims=True)
    dirs_w = dirs_cam @ R_wc.T
    origins_w = np.repeat(t_wc[None, :], len(dirs_w), axis=0)

    d_static = _ray_static_scene_dist(origins_w, dirs_w)
    pts_s = origins_w + np.minimum(d_static, 30.0)[:, None] * dirs_w
    gray_flat = np.clip(
        110.0 + 24.0 * np.sin(2.5 * pts_s[:, 0] + 1.7 * pts_s[:, 1]) * np.cos(3.0 * pts_s[:, 2]),
        20.0,
        235.0,
    )
    best_d = d_static

    for center, half_ext, textured in actors:
        bmin = center - np.asarray(half_ext, dtype=np.float64)
        bmax = center + np.asarray(half_ext, dtype=np.float64)
        d_act = _ray_aabb_intersect(origins_w, dirs_w, bmin, bmax)
        vis = d_act < best_d
        if np.any(vis):
            best_d = np.where(vis, d_act, best_d)
            hits = origins_w[vis] + d_act[vis, None] * dirs_w[vis]
            # Local coordinates on actor torso so texture moves rigidly with actor.
            local = hits - center[None, :]
            tex = _actor_texture(local[:, 1] + local[:, 0], local[:, 2], textured=textured)
            gray_flat[vis] = np.clip(tex, 10.0, 245.0)

    return gray_flat.reshape(height, width)


def simulate_32beam_scan(
    traj: Se3Trajectory,
    T_body_lidar: np.ndarray,
    t_end_s: float,
    actors_fn,
    *,
    scan_duration_s: float = 0.10,
    n_az: int = 90,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 32-beam LiDAR points, per-point timestamps, and GT dynamic labels."""
    elevs = np.linspace(math.radians(-18.0), math.radians(18.0), 32)
    azims = np.linspace(math.radians(-65.0), math.radians(65.0), n_az)
    t_start = max(traj.start_time_s, t_end_s - scan_duration_s)

    pts_lidar_list: list[np.ndarray] = []
    times_list: list[float] = []
    gt_dyn_list: list[bool] = []

    for ai, az in enumerate(azims):
        t_pt = t_start + (ai / max(1, n_az - 1)) * (t_end_s - t_start)
        T_wb = traj.pose_at(t_pt)
        T_wl = T_wb @ T_body_lidar
        R_wl, t_wl = T_wl[:3, :3], T_wl[:3, 3]

        ce, se = np.cos(elevs), np.sin(elevs)
        ca, sa = math.cos(az), math.sin(az)
        dirs_l = np.column_stack([ce * ca, ce * sa, se])
        dirs_w = dirs_l @ R_wl.T
        origins_w = np.repeat(t_wl[None, :], 32, axis=0)

        d_static = _ray_static_scene_dist(origins_w, dirs_w)
        best_d = d_static.copy()
        is_dyn = np.zeros(32, dtype=bool)
        for center, half_ext, _ in actors_fn(t_pt):
            bmin = center - np.asarray(half_ext, dtype=np.float64)
            bmax = center + np.asarray(half_ext, dtype=np.float64)
            d_act = _ray_aabb_intersect(origins_w, dirs_w, bmin, bmax)
            hit_act = d_act < best_d
            best_d = np.where(hit_act, d_act, best_d)
            is_dyn |= hit_act

        hit = np.isfinite(best_d) & (best_d <= 25.0)
        if not np.any(hit):
            continue
        r_hit = best_d[hit]
        if rng is not None:
            r_hit = r_hit + rng.normal(0.0, 0.008, size=len(r_hit))
        pts_l = dirs_l[hit] * r_hit[:, None]
        pts_lidar_list.append(pts_l)
        times_list.extend([t_pt] * len(pts_l))
        gt_dyn_list.extend(is_dyn[hit].tolist())

    if not pts_lidar_list:
        return np.empty((0, 3)), np.empty((0,)), np.zeros((0,), dtype=bool)
    return (
        np.vstack(pts_lidar_list),
        np.asarray(times_list, dtype=np.float64),
        np.asarray(gt_dyn_list, dtype=bool),
    )


def _robot_pose_fn(t: float) -> np.ndarray:
    """Robot moving slowly along corridor with quadruped gait pitch jitter."""
    x = 0.25 * t
    y = 0.04 * math.sin(0.8 * t)
    z = 0.0
    yaw = 0.06 * math.sin(0.5 * t)
    pitch = math.radians(1.6) * math.sin(2.5 * 2.0 * math.pi * t)
    return make_pose((x, y, z), yaw_rad=yaw, pitch_rad=pitch)


def sample_static_scene_voxels(voxel_m: float = 0.15) -> set[tuple[int, int, int]]:
    """Sample ground-truth static obstacles (walls, pillar, partition, floor, 14-deg ramp) into voxels."""
    step = 0.05
    clouds: list[np.ndarray] = []

    xs_wall = np.arange(-1.0, 11.5 + 1e-6, step)
    zs_wall = np.arange(-0.2, 3.2 + 1e-6, step)
    xw, zw = np.meshgrid(xs_wall, zs_wall)
    for y_wall in (-2.8, 2.8):
        clouds.append(np.column_stack([xw.ravel(), np.full(xw.size, y_wall), zw.ravel()]))

    ys_back = np.arange(-2.85, 2.85 + 1e-6, step)
    yb, zb = np.meshgrid(ys_back, zs_wall)
    clouds.append(np.column_stack([np.full(yb.size, 11.0), yb.ravel(), zb.ravel()]))

    xs_fl = np.arange(-1.0, 5.5 + 1e-6, step)
    xf, yf = np.meshgrid(xs_fl, ys_back)
    clouds.append(np.column_stack([xf.ravel(), yf.ravel(), np.zeros(xf.size)]))

    slope = math.tan(math.radians(14.0))
    xs_rm = np.arange(5.5, 11.0 + 1e-6, step)
    xr, yr = np.meshgrid(xs_rm, ys_back)
    clouds.append(np.column_stack([xr.ravel(), yr.ravel(), slope * (xr.ravel() - 5.5)]))

    thetas = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    zs_pil = np.arange(0.0, 2.4 + 1e-6, step)
    th, zp = np.meshgrid(thetas, zs_pil)
    clouds.append(
        np.column_stack(
            [3.8 + 0.14 * np.cos(th.ravel()), -0.95 + 0.14 * np.sin(th.ravel()), zp.ravel()]
        )
    )

    ys_part = np.arange(-2.8, -1.35 + 1e-6, step)
    yp, zpart = np.meshgrid(ys_part, zs_pil)
    clouds.append(np.column_stack([np.full(yp.size, 3.6), yp.ravel(), zpart.ravel()]))

    all_pts = np.vstack(clouds)
    keys = np.unique(np.floor(all_pts / voxel_m).astype(np.int64), axis=0)
    return set(map(tuple, keys.tolist()))


def sample_truth_trajectory(
    duration_s: float = 3.0,
    dt_s: float = 0.005,
) -> list[tuple[float, np.ndarray]]:
    """采样仿真真值位姿轨迹，供基准消融与带噪运动代理共享同一真值基准。"""
    traj_times = np.arange(0.0, duration_s + dt_s, dt_s)
    return [(float(t), _robot_pose_fn(float(t))) for t in traj_times]


def run_ablation_suite(
    *,
    duration_s: float = 3.0,
    estimator_traj_samples: list[tuple[float, np.ndarray]] | None = None,
    static_estimator_traj_samples: list[tuple[float, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """在同一物理传感流上执行三路动态 SLAM 消融，可选注入带噪自车估计轨迹。"""
    rng = np.random.default_rng(42)
    T_bl, T_bc, K_full = default_extrinsics()
    img_res = 160
    scale_k = img_res / 512.0
    K_img = K_full.copy()
    K_img[:2] *= scale_k

    # 采样 200 Hz 物理真值轨迹（传感器渲染与光线求交始终以真实世界位姿为准）。
    traj_samples = sample_truth_trajectory(duration_s=duration_s, dt_s=0.005)
    est_samples = traj_samples if estimator_traj_samples is None else list(estimator_traj_samples)
    if not est_samples:
        raise ValueError("estimator_traj_samples 不能为空")

    # Scenario segments:
    # A) Crossing textured pedestrian (accelerates & zig-zags across corridor)
    def crossing_pos(t: float) -> np.ndarray:
        y = -1.2 + 0.85 * t + 0.45 * math.sin(3.6 * t)
        return np.array([3.6, y, 0.85], dtype=np.float64)

    # B) Head-on radial textured pedestrian (approaching straight along corridor)
    def headon_pos(t: float) -> np.ndarray:
        return np.array([6.2 - 1.15 * t, 0.15, 0.85], dtype=np.float64)

    # C) Weak-texture pedestrian (must be cleanly rejected by Gate 1)
    def weak_pos(t: float) -> np.ndarray:
        return np.array([4.8, 1.3 - 0.5 * t, 0.85], dtype=np.float64)

    # D) Occluded pedestrian: starts visible in corridor, then walks behind static partition (x=3.6, y<=-1.35)
    def occluded_pos(t: float) -> np.ndarray:
        return np.array([4.6, -0.55 - 0.85 * t, 0.85], dtype=np.float64)

    def actors_for_phase(phase: str):
        if phase == "crossing":
            return lambda t: [(crossing_pos(t), (0.22, 0.22, 0.80), True)]
        if phase == "headon":
            return lambda t: [(headon_pos(t), (0.22, 0.22, 0.80), True)]
        if phase == "weak_texture":
            return lambda t: [(weak_pos(t), (0.22, 0.22, 0.80), False)]
        if phase == "occluded":
            return lambda t: [(occluded_pos(t), (0.20, 0.20, 0.80), True)]
        raise ValueError(phase)

    def build_stream(phase: str):
        actors_fn = actors_for_phase(phase)
        stream = []
        dt_rgb = 1.0 / 30.0
        n_steps = int(round(duration_s / dt_rgb))
        for step in range(n_steps):
            t_cur = round((step + 1) * dt_rgb, 6)
            if t_cur > duration_s:
                break
            truth_causal_traj = Se3Trajectory([(ts, T) for ts, T in traj_samples if ts <= t_cur + 1e-9])
            T_wb_truth = truth_causal_traj.pose_at(t_cur)
            est_causal_traj = Se3Trajectory([(ts, T) for ts, T in est_samples if ts <= t_cur + 1e-9])
            T_wb_est = est_causal_traj.pose_at(t_cur)
            is_lidar_tick = (step % 3 == 2)
            lidar_pkt = (
                simulate_32beam_scan(truth_causal_traj, T_bl, t_cur, actors_fn, rng=rng)
                if is_lidar_tick
                else None
            )
            stream.append((step, t_cur, est_causal_traj, T_wb_est, lidar_pkt, T_wb_truth))
        return stream

    def eval_mode(phase: str, mode: str, stream) -> dict[str, Any]:
        lidar_filter = PerPointDynamicLidarFilter(DynamicLidarFilterConfig(voxel_m=0.15))
        tracker = DynamicTrackIMMTracker(IMMTrackerConfig())
        updater = TangentialPhotometricUpdater(TangentialPhotometricConfig())
        actors_fn = actors_for_phase(phase)
        gt_fn = {
            "crossing": crossing_pos,
            "headon": headon_pos,
            "weak_texture": weak_pos,
            "occluded": occluded_pos,
        }[phase]

        tp = fp = fn = 0
        dyn_total = 0
        ghost_static_pts = 0
        per_step_errs: dict[int, tuple[float, float]] = {}
        eval_steps_total = 0
        id_switches = 0
        prev_best_tid: str | None = None
        vision_attempts = 0
        vision_accepts = 0
        vision_rejects = 0
        occluded_phase_attempts = 0
        occluded_phase_rejects = 0
        last_static_world = np.empty((0, 3), dtype=np.float64)

        for step, t_cur, est_causal_traj, T_wb_est, lidar_pkt, T_wb_truth in stream:
            T_cw_est = np.linalg.inv(T_wb_est @ T_bc)
            if lidar_pkt is not None:
                pts_l, pt_times, gt_dyn = lidar_pkt
                dyn_cnt = int(np.count_nonzero(gt_dyn))
                if step >= 9:
                    dyn_total += dyn_cnt

                if mode == "static_only":
                    if step >= 9:
                        ghost_static_pts += dyn_cnt
                    continue

                fres = lidar_filter.filter_scan(pts_l, pt_times, est_causal_traj, T_body_lidar=T_bl, ref_time_s=t_cur)
                last_static_world = fres.static_points_world
                if step >= 9:  # after initial 0.3s scene sweep builds ever-free
                    pred_dyn = fres.dynamic_mask
                    tp += int(np.count_nonzero(pred_dyn & gt_dyn))
                    fp += int(np.count_nonzero(pred_dyn & ~gt_dyn))
                    fn += int(np.count_nonzero(~pred_dyn & gt_dyn))
                    ghost_static_pts += int(np.count_nonzero(~pred_dyn & gt_dyn))

                tracker.update_from_lidar(fres.dynamic_points_world, t_cur, robot_pose_world=T_wb_est)
                if mode == "lidar_kf_imm_tangential_photo" and tracker.last_lidar_matched_ids:
                    gray = render_camera_frame(T_wb_truth, T_bc, K_full, actors_fn(t_cur), width=img_res, height=img_res, scale_k=scale_k)
                    for tid in sorted(tracker.last_lidar_matched_ids):
                        tr = tracker.tracks.get(tid)
                        if tr is not None:
                            updater.build_reference_patch(
                                tr, gray, K_img, T_cw_est, ref_time_s=t_cur, static_points_world=last_static_world
                            )
            else:
                if mode == "static_only":
                    continue
                tracker.predict_all(t_cur, robot_pose_world=T_wb_est)
                if mode == "lidar_kf_imm_tangential_photo" and tracker.tracks:
                    gray = render_camera_frame(T_wb_truth, T_bc, K_full, actors_fn(t_cur), width=img_res, height=img_res, scale_k=scale_k)
                    for tr in tracker.tracks.values():
                        if tr.ref_visual_patch is None:
                            continue
                        vision_attempts += 1
                        vres = updater.evaluate_and_update(
                            tr, gray, K_img, T_cw_est, cur_time_s=t_cur, static_points_world=last_static_world
                        )
                        if vres.accepted:
                            vision_accepts += 1
                        else:
                            vision_rejects += 1
                        if phase == "occluded" and t_cur >= 1.5:
                            occluded_phase_attempts += 1
                            if not vres.accepted:
                                occluded_phase_rejects += 1

            # Score tracking error post-warmup against GT actor center along camera los/tangent
            if step >= 15 and mode != "static_only":
                eval_steps_total += 1
                if tracker.tracks:
                    gt_p = gt_fn(t_cur)
                    best_tr = min(tracker.tracks.values(), key=lambda tr: float(np.linalg.norm(tr.position_world - gt_p)))
                    if float(np.linalg.norm(best_tr.position_world - gt_p)) <= 1.5:
                        if prev_best_tid is not None and best_tr.track_id != prev_best_tid:
                            id_switches += 1
                        prev_best_tid = best_tr.track_id
                        err_vec = best_tr.position_world - gt_p
                        cam_pos = (T_wb_truth @ T_bc)[:3, 3]
                        los = gt_p - cam_pos
                        los_u = los / max(1e-6, float(np.linalg.norm(los)))
                        rad_err = abs(float(np.dot(err_vec, los_u)))
                        tan_err = float(np.linalg.norm(err_vec - float(np.dot(err_vec, los_u)) * los_u))
                        per_step_errs[step] = (tan_err, rad_err)

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        eff_attempts = occluded_phase_attempts if phase == "occluded" else vision_attempts
        eff_rejects = occluded_phase_rejects if phase == "occluded" else vision_rejects
        tan_vals = [v[0] for v in per_step_errs.values()]
        rad_vals = [v[1] for v in per_step_errs.values()]
        return {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "ghost_residual_rate": ghost_static_pts / max(1, dyn_total),
            "transverse_rmse_m": math.sqrt(float(np.mean(np.square(tan_vals)))) if tan_vals else float("nan"),
            "radial_rmse_m": math.sqrt(float(np.mean(np.square(rad_vals)))) if rad_vals else float("nan"),
            "track_coverage": len(per_step_errs) / max(1, eval_steps_total) if eval_steps_total else 0.0,
            "id_switches": id_switches,
            "vision_attempts": eff_attempts,
            "vision_accepts": eff_attempts - eff_rejects,
            "vision_rejects": eff_rejects,
            "reject_rate": eff_rejects / max(1, eff_attempts) if eff_attempts else 0.0,
            "_per_step_errs": per_step_errs,
        }

    # 静态 32 线间隙防误擦验证：激光生成使用真值位姿，过滤器消费估计位姿轨迹。
    static_traj_samples = [(float(t), _robot_pose_fn(float(t))) for t in np.arange(0.0, 1.305, 0.005)]
    if static_estimator_traj_samples is not None:
        static_est_samples = list(static_estimator_traj_samples)
    elif estimator_traj_samples is not None and est_samples[-1][0] >= 1.2 - 1e-9:
        static_est_samples = [(ts, T) for ts, T in est_samples if ts <= 1.305]
    else:
        static_est_samples = static_traj_samples
    static_filter = PerPointDynamicLidarFilter(DynamicLidarFilterConfig(voxel_m=0.15))
    static_false_pts = 0
    static_total_pts = 0
    for step in range(12):
        t_cur = round((step + 1) * 0.1, 3)
        truth_static_traj = Se3Trajectory([(ts, T) for ts, T in static_traj_samples if ts <= t_cur + 1e-9])
        est_static_traj = Se3Trajectory([(ts, T) for ts, T in static_est_samples if ts <= t_cur + 1e-9])
        pts_l, pt_times, _ = simulate_32beam_scan(truth_static_traj, T_bl, t_cur, lambda _t: [], rng=rng)
        res = static_filter.filter_scan(pts_l, pt_times, est_static_traj, T_body_lidar=T_bl, ref_time_s=t_cur)
        static_total_pts += len(pts_l)
        static_false_pts += int(np.count_nonzero(res.dynamic_mask))
    gt_static_voxels = sample_static_scene_voxels(static_filter.config.voxel_m)
    gt_voxel_overlap_count = len(static_filter.ever_free_voxels & gt_static_voxels)

    crossing_stream = build_stream("crossing")
    headon_stream = build_stream("headon")
    occluded_stream = build_stream("occluded")
    weak_stream = build_stream("weak_texture")

    crossing_static = eval_mode("crossing", "static_only", crossing_stream)
    crossing_imm = eval_mode("crossing", "lidar_kf_imm", crossing_stream)
    crossing_photo = eval_mode("crossing", "lidar_kf_imm_tangential_photo", crossing_stream)
    headon_imm = eval_mode("headon", "lidar_kf_imm", headon_stream)
    headon_photo = eval_mode("headon", "lidar_kf_imm_tangential_photo", headon_stream)
    occluded_photo = eval_mode("occluded", "lidar_kf_imm_tangential_photo", occluded_stream)
    weak_photo = eval_mode("weak_texture", "lidar_kf_imm_tangential_photo", weak_stream)

    def _attach_common_metrics(imm_res: dict[str, Any], pho_res: dict[str, Any]) -> None:
        imm_map = imm_res.pop("_per_step_errs")
        pho_map = pho_res.pop("_per_step_errs")
        common = sorted(set(imm_map) & set(pho_map))
        imm_res["common_steps_count"] = len(common)
        pho_res["common_steps_count"] = len(common)
        if common:
            imm_res["common_transverse_rmse_m"] = math.sqrt(float(np.mean([imm_map[s][0] ** 2 for s in common])))
            imm_res["common_radial_rmse_m"] = math.sqrt(float(np.mean([imm_map[s][1] ** 2 for s in common])))
            pho_res["common_transverse_rmse_m"] = math.sqrt(float(np.mean([pho_map[s][0] ** 2 for s in common])))
            pho_res["common_radial_rmse_m"] = math.sqrt(float(np.mean([pho_map[s][1] ** 2 for s in common])))
        else:
            imm_res["common_transverse_rmse_m"] = float("nan")
            imm_res["common_radial_rmse_m"] = float("nan")
            pho_res["common_transverse_rmse_m"] = float("nan")
            pho_res["common_radial_rmse_m"] = float("nan")

    _attach_common_metrics(crossing_imm, crossing_photo)
    _attach_common_metrics(headon_imm, headon_photo)
    for res_dict in (crossing_static, occluded_photo, weak_photo):
        res_dict.pop("_per_step_errs", None)

    return {
        "static_32beam_false_clear_rate": static_false_pts / max(1, static_total_pts),
        "static_32beam_gt_voxel_overlap_count": gt_voxel_overlap_count,
        "static_only": {"crossing": crossing_static},
        "lidar_kf_imm": {"crossing": crossing_imm, "headon": headon_imm},
        "lidar_kf_imm_tangential_photo": {
            "crossing": crossing_photo,
            "headon": headon_photo,
            "occluded": occluded_photo,
            "weak_texture": weak_photo,
        },
    }
