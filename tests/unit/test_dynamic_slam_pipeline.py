"""Unit tests for causal per-point dynamic SLAM filter, IMM tracker, and tangential photometry."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.perception import (
    DynamicLidarFilterConfig,
    DynamicOccupancyRecord,
    DynamicTrackIMMTracker,
    IMMTrackerConfig,
    PerPointDynamicLidarFilter,
    Se3Trajectory,
    TangentialPhotometricConfig,
    TangentialPhotometricUpdater,
    cluster_dynamic_points,
    compute_tangential_basis,
    fit_torso_and_limb_envelope,
    localization_health_from_backend_status,
)
from embodied_navigation.perception.dynamic_slam_ablation import (
    default_extrinsics,
    make_pose,
    render_camera_frame,
    run_ablation_suite,
    sample_static_scene_voxels,
    simulate_32beam_scan,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class DynamicLidarFilterTests(unittest.TestCase):
    def test_duplicate_signed_rays_clear_each_core_once_per_scan(self):
        origin = np.full(3, 0.5)
        ends = origin + 9.0 * np.concatenate([np.eye(3), -np.eye(3)])
        # 重复各方向的射线并跨越处理块边界，体素只应计一次。
        points = np.tile(ends, (90, 1))
        origins = np.broadcast_to(origin, points.shape)
        hits = np.floor(points).astype(np.int64)
        lidar = PerPointDynamicLidarFilter(DynamicLidarFilterConfig(
            voxel_m=1.0, core_half_ratio=0.5, semi_static_evict_clears=2,
        ))
        lidar.seed_static_voxels(origin.reshape(1, 3))
        expected = {tuple(x) for axis in np.eye(3, dtype=int) for x in (np.arange(-6, 7)[:, None] * axis)}
        center = (0, 0, 0)
        first = lidar._update_ever_free_rays(points, origins, hits)
        self.assertEqual(first, (len(expected) - 1, expected - {center}, set()))
        self.assertEqual(lidar.free_clear_counts, dict.fromkeys(expected, 1))
        second = lidar._update_ever_free_rays(points, origins, hits)
        self.assertEqual(second, (1, {center}, {center}))
        self.assertEqual(lidar.ever_free_voxels, expected)
        self.assertEqual(lidar.free_clear_counts, dict.fromkeys(expected, 2))

    def test_rotation_and_homogeneous_row_keep_elementwise_tolerances(self):
        for diagonal_error, row_error, valid in (
            (0.000105, 0.000019, True), (0.00012, 0.0, False), (0.0, 0.000021, False),
        ):
            transform = np.eye(4)
            transform[0, 0] = math.sqrt(1.0 + diagonal_error)
            transform[-1, -1] += row_error
            with self.subTest(diagonal=diagonal_error, row=row_error):
                if valid:
                    Se3Trajectory([(0.0, transform)])
                else:
                    with self.assertRaises(ValueError):
                        Se3Trajectory([(0.0, transform)])

    def test_se3_trajectory_slerp_and_causal_bounds(self) -> None:
        T0 = make_pose((0.0, 0.0, 0.0), yaw_rad=0.0)
        T1 = make_pose((2.0, 4.0, 1.0), yaw_rad=math.pi / 2.0)
        traj = Se3Trajectory([(0.0, T0), (1.0, T1)], max_boundary_pad_s=0.01)

        Tm = traj.pose_at(0.5)
        np.testing.assert_allclose(Tm[:3, 3], [1.0, 2.0, 0.5], atol=1e-12)
        R_expected = make_pose((0.0, 0.0, 0.0), yaw_rad=math.pi / 4.0)[:3, :3]
        np.testing.assert_allclose(Tm[:3, :3], R_expected, atol=1e-12)
        np.testing.assert_allclose(Tm[:3, :3].T @ Tm[:3, :3], np.eye(3), atol=1e-12)

        # Future/past out-of-bounds queries must be rejected cleanly (no future extrapolation).
        with self.assertRaises(ValueError):
            traj.pose_at(1.10)
        with self.assertRaises(ValueError):
            traj.pose_at(-0.10)

    def test_filter_scan_causal_cutoff_zero_future_leakage(self) -> None:
        samples_prefix = [(t, make_pose((1.2 * t, 0.0, 0.0), yaw_rad=0.8 * t)) for t in np.linspace(0.0, 0.10, 21)]
        samples_future_a = samples_prefix + [(t, make_pose((1.2 * t, 0.0, 0.0), yaw_rad=0.8 * t)) for t in np.linspace(0.11, 0.25, 15)]
        samples_future_b = samples_prefix + [(t, make_pose((10.0 * t, -5.0, 2.0), yaw_rad=-2.5 * t)) for t in np.linspace(0.11, 0.25, 15)]

        rng = np.random.default_rng(19)
        pts_l = rng.uniform([2.0, -1.0, 0.1], [5.0, 1.0, 1.5], size=(60, 3))
        pt_times = np.linspace(0.0, 0.10, 60)

        fa = PerPointDynamicLidarFilter()
        fb = PerPointDynamicLidarFilter()
        res_a = fa.filter_scan(pts_l, pt_times, Se3Trajectory(samples_future_a), ref_time_s=0.10)
        res_b = fb.filter_scan(pts_l, pt_times, Se3Trajectory(samples_future_b), ref_time_s=0.10)

        np.testing.assert_array_equal(res_a.points_world, res_b.points_world)
        np.testing.assert_array_equal(res_a.points_deskewed_ref, res_b.points_deskewed_ref)
        np.testing.assert_array_equal(res_a.dynamic_mask, res_b.dynamic_mask)

        # Points timestamped after ref_time_s must be rejected as future leakage
        bad_times = pt_times.copy()
        bad_times[-1] = 0.12
        with self.assertRaises(ValueError):
            fa.filter_scan(pts_l, bad_times, Se3Trajectory(samples_future_a), ref_time_s=0.10)

        # Empty scan on positive-timestamp trajectory (e.g. ROS stamp > 0) must succeed cleanly
        pos_traj = Se3Trajectory([(100.0, np.eye(4)), (100.5, make_pose((0.2, 0.0, 0.0)))])
        empty_res = fa.filter_scan(np.empty((0, 3)), np.empty((0,)), pos_traj)
        self.assertEqual(len(empty_res.points_world), 0)
        self.assertAlmostEqual(empty_res.scan_time_s, 100.5, places=9)

    def test_per_point_deskew_eliminates_scan_smear(self) -> None:
        # Robot rotating rapidly while translating during a 100 ms LiDAR scan.
        samples = [
            (t, make_pose((1.5 * t, 0.0, 0.0), yaw_rad=1.8 * t))
            for t in np.linspace(0.0, 0.12, 25)
        ]
        traj = Se3Trajectory(samples)
        T_bl = np.eye(4)
        T_bl[:3, 3] = [0.0, 0.0, 0.35]

        # Static vertical wall at world x = 5.0 m
        n_pts = 80
        pt_times = np.linspace(0.0, 0.10, n_pts)
        y_vals = np.linspace(-1.5, 1.5, n_pts)
        z_vals = np.full(n_pts, 0.8)
        wall_world_gt = np.column_stack([np.full(n_pts, 5.0), y_vals, z_vals])

        # Generate raw lidar points measured at each point's exact timestamp
        pts_lidar = np.empty_like(wall_world_gt)
        for i, t in enumerate(pt_times):
            T_wl = traj.pose_at(float(t)) @ T_bl
            T_lw = np.linalg.inv(T_wl)
            pts_lidar[i] = T_lw[:3, :3] @ wall_world_gt[i] + T_lw[:3, 3]

        filt = PerPointDynamicLidarFilter()
        res = filt.filter_scan(pts_l := pts_lidar, pt_times, traj, T_body_lidar=T_bl, ref_time_s=0.10)
        deskew_rmse = math.sqrt(float(np.mean(np.sum((res.points_world - wall_world_gt) ** 2, axis=1))))
        self.assertLess(deskew_rmse, 1e-3)

        # Contrast against naive end-of-frame alignment (smear > 10 cm)
        T_wl_end = traj.pose_at(0.10) @ T_bl
        naive_world = pts_l @ T_wl_end[:3, :3].T + T_wl_end[:3, 3]
        naive_rmse = math.sqrt(float(np.mean(np.sum((naive_world - wall_world_gt) ** 2, axis=1))))
        self.assertGreater(naive_rmse, 0.10)

    def test_32beam_gaps_and_pitch_jitter_never_clear_static_wall_pillar_or_ramp(self) -> None:
        T_bl, _, _ = default_extrinsics()
        # Robot walking with quadruped gait pitch jitter (+/-2.0 deg) across walls, thin pillar, and 14-deg ramp
        times = np.arange(0.0, 1.55, 0.005)
        samples = [
            (
                float(t),
                make_pose(
                    (0.35 * t, 0.05 * math.sin(1.2 * t), 0.0),
                    yaw_rad=0.08 * math.sin(0.9 * t),
                    pitch_rad=math.radians(2.0) * math.sin(2.0 * math.pi * 2.5 * t),
                ),
            )
            for t in times
        ]
        traj = Se3Trajectory(samples)
        filt = PerPointDynamicLidarFilter(DynamicLidarFilterConfig(voxel_m=0.15))

        total_pts = 0
        false_dynamic_pts = 0
        wall_pillar_ramp_voxels: set[tuple[int, int, int]] = set()
        for k in range(1, 13):
            t_end = 0.1 * k
            pts_l, pt_t, _ = simulate_32beam_scan(traj, T_bl, t_end, lambda _t: [])
            res = filt.filter_scan(pts_l, pt_t, traj, T_body_lidar=T_bl, ref_time_s=t_end)
            total_pts += len(pts_l)
            false_dynamic_pts += int(np.count_nonzero(res.dynamic_mask))
            vkeys = np.floor(res.points_world / filt.config.voxel_m).astype(np.int64)
            for key in map(tuple, vkeys.tolist()):
                wall_pillar_ramp_voxels.add(key)

        self.assertGreater(total_pts, 5000)
        self.assertEqual(false_dynamic_pts, 0)
        false_clear_rate = false_dynamic_pts / float(total_pts)
        self.assertEqual(false_clear_rate, 0.0)
        # Zero static wall/pillar/ramp voxels (including unhit 32-beam gap voxels) may ever be marked ever_free
        gt_static_voxels = sample_static_scene_voxels(filt.config.voxel_m)
        self.assertEqual(len(wall_pillar_ramp_voxels & filt.ever_free_voxels), 0)
        self.assertEqual(len(gt_static_voxels & filt.ever_free_voxels), 0)
        self.assertGreater(res.total_static_confirmed_voxels, 100)


class DynamicTrackIMMAndPhotometricTests(unittest.TestCase):
    def test_torso_lock_and_limb_inclusive_envelope(self) -> None:
        rng = np.random.default_rng(7)
        true_torso = np.array([3.5, 0.4, 0.9], dtype=np.float64)
        torso_pts = true_torso[None, :] + rng.uniform([-0.10, -0.10, -0.25], [0.10, 0.10, 0.25], size=(40, 3))
        # Add asymmetric swinging arm & leg outliers on +y/+x side
        limb_outliers = np.array(
            [
                [3.92, 0.88, 0.95],
                [3.90, 0.85, 0.92],
                [3.88, 0.82, 0.20],
                [3.85, 0.80, 0.15],
            ],
            dtype=np.float64,
        )
        cluster = fit_torso_and_limb_envelope(
            np.vstack([torso_pts, limb_outliers]),
            occupancy_margin_m=0.25,
        )
        self.assertLess(float(np.linalg.norm(cluster.torso_centroid - true_torso)), 0.06)
        # Physical collision envelope must still enclose extreme limbs + margin
        self.assertGreaterEqual(cluster.bbox_max[0], 3.92 + 0.25 - 1e-9)
        self.assertGreaterEqual(cluster.bbox_max[1], 0.88 + 0.25 - 1e-9)
        self.assertLessEqual(cluster.bbox_min[2], 0.15 - 0.25 + 1e-9)

    def test_imm_first_frame_unknown_then_occupied_and_cv_st_switching(self) -> None:
        tracker = DynamicTrackIMMTracker(IMMTrackerConfig(min_converged_measurements=2))
        rng = np.random.default_rng(11)
        robot_pose = np.eye(4)

        def make_blob(center):
            return center[None, :] + rng.uniform(-0.12, 0.12, size=(20, 3))

        # Frame 0: new target must start with occupancy == "unknown"
        recs0 = tracker.update_from_lidar(make_blob(np.array([3.0, 0.0, 0.9])), 0.0, robot_pose_world=robot_pose)
        self.assertEqual(len(recs0), 1)
        self.assertEqual(recs0[0].occupancy, "unknown")
        self.assertEqual(recs0[0].source, "lidar_measured")

        # Frame 1..6: moving target converges to "occupied" and CV mode probability rises
        for k in range(1, 7):
            t = 0.1 * k
            recs = tracker.update_from_lidar(
                make_blob(np.array([3.0, 1.4 * t, 0.9])), t, robot_pose_world=robot_pose
            )
        self.assertEqual(recs[0].occupancy, "occupied")
        tr = next(iter(tracker.tracks.values()))
        self.assertGreater(tr.mode_probs[0], tr.mode_probs[1])
        self.assertAlmostEqual(recs[0].velocity_xyz_mps[1], 1.4, delta=0.25)

        # 30 Hz inertial extrapolation between LiDAR frames
        recs_pred = tracker.predict_all(0.633, robot_pose_world=robot_pose)
        self.assertEqual(recs_pred[0].source, "predicted")
        self.assertAlmostEqual(recs_pred[0].last_measured_time_s, 0.6, places=6)
        self.assertAlmostEqual(recs_pred[0].state_time_s, 0.633, places=6)

        # Stationary phase: ST mode probability should overtake CV
        stop_pos = np.array([3.0, 1.4 * 0.6, 0.9])
        for k in range(7, 17):
            t = 0.1 * k
            tracker.update_from_lidar(make_blob(stop_pos), t, robot_pose_world=robot_pose)
        self.assertGreater(tr.mode_probs[1], tr.mode_probs[0])

    def test_imm_dt_scaled_transition_and_late_observation_rejection(self) -> None:
        cfg = IMMTrackerConfig(transition_ref_dt_s=0.1)
        tr_single = DynamicTrackIMMTracker(cfg)
        tr_multi = DynamicTrackIMMTracker(cfg)
        blob = np.array([[3.0, 0.0, 0.9], [3.1, 0.0, 0.9], [3.0, 0.1, 0.9], [3.1, 0.1, 0.9]])
        tr_single.update_from_lidar(blob, 0.0)
        tr_multi.update_from_lidar(blob, 0.0)

        t_s = next(iter(tr_single.tracks.values()))
        t_m = next(iter(tr_multi.tracks.values()))
        t_s.predict(0.1)
        for k in (1, 2, 3):
            t_m.predict(0.1 * (k / 3.0))
        np.testing.assert_allclose(t_s.mode_probs, t_m.mode_probs, atol=1e-12)

        # Late out-of-order observation must be rejected without rolling back state_time_s
        H_pos = np.hstack([np.eye(3), np.zeros((3, 3))])
        R_pos = 0.01 * np.eye(3)
        with self.assertRaises(ValueError):
            t_s.update_linear(np.array([3.0, 0.0, 0.9]), H_pos, R_pos, 0.05, source="lidar_measured")
        self.assertAlmostEqual(t_s.state_time_s, 0.1, places=12)

    def test_blocking_corridor_respects_limb_envelope_and_robot_yaw(self) -> None:
        tracker = DynamicTrackIMMTracker(IMMTrackerConfig(occupancy_margin_m=0.25, corridor_half_width_m=0.75))
        # Torso centered at y = 0.92 (outside |y| <= 0.75), but limb reaches y = 0.55 (inflated to 0.30 <= 0.75)
        pts = np.array(
            [
                [2.0, 0.92, 0.85],
                [2.0, 0.94, 0.95],
                [2.0, 0.90, 0.75],
                [2.0, 0.95, 1.05],
                [2.0, 0.55, 0.90],
            ]
        )
        recs_id = tracker.update_from_lidar(pts, 0.0, robot_pose_world=np.eye(4))
        self.assertTrue(recs_id[0].blocking_corridor)

        # With robot yawed +90 deg (facing +y), corridor points along +y_world -> limb at x=2.0 is outside |x_world|<=0.75
        recs_yaw90 = tracker.predict_all(0.03, robot_pose_world=make_pose((0.0, 0.0, 0.0), yaw_rad=math.pi / 2.0))
        self.assertFalse(recs_yaw90[0].blocking_corridor)

        # With robot yawed +25 deg from (0, 0), forward corridor tilts toward (2.0, 0.92) -> blocking True
        recs_yaw25 = tracker.predict_all(0.06, robot_pose_world=make_pose((0.0, 0.0, 0.0), yaw_rad=math.radians(25.0)))
        self.assertTrue(recs_yaw25[0].blocking_corridor)

    def test_tangential_basis_orthonormality_and_zero_radial_information(self) -> None:
        R_cw = make_pose((0.0, 0.0, 0.0), yaw_rad=0.35, pitch_rad=-0.12)[:3, :3]
        p_cam = np.array([0.85, -0.32, 3.40], dtype=np.float64)
        basis = compute_tangential_basis(p_cam, R_cw)

        self.assertAlmostEqual(float(np.linalg.norm(basis.d_cam)), 1.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(basis.e_u_cam)), 1.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(basis.e_v_cam)), 1.0, places=12)
        self.assertAlmostEqual(float(np.dot(basis.e_u_cam, basis.d_cam)), 0.0, places=12)
        self.assertAlmostEqual(float(np.dot(basis.e_v_cam, basis.d_cam)), 0.0, places=12)
        self.assertAlmostEqual(float(np.dot(basis.e_u_cam, basis.e_v_cam)), 0.0, places=12)
        self.assertAlmostEqual(float(np.dot(basis.e_u_world, basis.d_world)), 0.0, places=12)
        self.assertAlmostEqual(float(np.dot(basis.e_v_world, basis.d_world)), 0.0, places=12)

        T_tan = np.vstack([basis.e_u_world, basis.e_v_world])
        R_tan = np.array([[0.04, 0.005], [0.005, 0.03]], dtype=np.float64)
        I_world = T_tan.T @ np.linalg.solve(R_tan, T_tan)
        radial_info = float(basis.d_world @ I_world @ basis.d_world)
        self.assertAlmostEqual(radial_info, 0.0, places=12)
        np.testing.assert_allclose(I_world @ basis.d_world, np.zeros(3), atol=1e-12)

    def test_photometric_reject_gates_weak_aperture_occluded_and_chi2(self) -> None:
        T_bl, T_bc, K_full = default_extrinsics()
        K_img = K_full.copy()
        K_img[:2] *= (160.0 / 512.0)
        T_wb = np.eye(4)
        T_cw = np.linalg.inv(T_wb @ T_bc)

        def make_tracker_at(pos: np.ndarray) -> DynamicTrackIMMTracker:
            tracker = DynamicTrackIMMTracker()
            pts = pos[None, :] + np.array(
                [
                    [dx, dy, dz]
                    for dx in (-0.12, 0.0, 0.12)
                    for dy in (-0.12, 0.0, 0.12)
                    for dz in (-0.30, 0.0, 0.30)
                ]
            )
            tracker.update_from_lidar(pts, 0.0, robot_pose_world=T_wb)
            tracker.update_from_lidar(pts, 0.1, robot_pose_world=T_wb)
            return tracker

        updater = TangentialPhotometricUpdater()

        # 1) Weak texture rejection
        p_weak = np.array([3.6, 0.2, 0.85])
        tr_weak = make_tracker_at(p_weak)
        track_w = next(iter(tr_weak.tracks.values()))
        gray_flat = render_camera_frame(T_wb, T_bc, K_full, [(p_weak, (0.22, 0.22, 0.80), False)], width=160, height=160, scale_k=160.0 / 512.0)
        updater.build_reference_patch(track_w, gray_flat, K_img, T_cw, ref_time_s=0.1)
        mean_before = track_w.mean_6d().copy()
        res_weak = updater.evaluate_and_update(track_w, gray_flat, K_img, T_cw, cur_time_s=0.133)
        self.assertFalse(res_weak.accepted)
        self.assertEqual(res_weak.reject_reason, "weak_texture")
        self.assertEqual(track_w.source, "predicted")
        np.testing.assert_allclose(track_w.mean_6d(), mean_before, atol=1e-12)

        # 2) Ill-conditioned 1D vertical stripe (aperture problem -> Gate 2 rejection)
        tr_ap = make_tracker_at(p_weak)
        track_ap = next(iter(tr_ap.tracks.values()))
        uu, _ = np.meshgrid(np.arange(160, dtype=np.float64), np.arange(160, dtype=np.float64))
        gray_stripe = 128.0 + 70.0 * np.sin(0.55 * uu)
        updater.build_reference_patch(track_ap, gray_stripe, K_img, T_cw, ref_time_s=0.1)
        res_ap = updater.evaluate_and_update(track_ap, gray_stripe, K_img, T_cw, cur_time_s=0.133)
        self.assertFalse(res_ap.accepted)
        self.assertEqual(res_ap.reject_reason, "ill_conditioned_hessian")

        # 3) Occluded behind static foreground wall in camera view (Gate 3 rejection)
        p_occ = np.array([4.6, 0.0, 0.85])
        tr_occ = make_tracker_at(p_occ)
        track_o = next(iter(tr_occ.tracks.values()))
        gray_vis = render_camera_frame(T_wb, T_bc, K_full, [(p_occ, (0.22, 0.22, 0.80), True)], width=160, height=160, scale_k=160.0 / 512.0)
        updater.build_reference_patch(track_o, gray_vis, K_img, T_cw, ref_time_s=0.1)
        static_wall = np.array(
            [
                [3.2, y, z]
                for y in np.linspace(-0.8, 0.8, 45)
                for z in np.linspace(0.1, 1.8, 45)
            ]
        )
        res_occ = updater.evaluate_and_update(
            track_o, gray_vis, K_img, T_cw, cur_time_s=0.133, static_points_world=static_wall
        )
        self.assertFalse(res_occ.accepted)
        self.assertEqual(res_occ.reject_reason, "occluded_or_insufficient_pixels")

        # 4) Mahalanobis chi2 rejection on sudden impossible jump (Gate 4a passes, Gate 4b triggers)
        p_jump = np.array([3.6, 0.0, 0.85])
        tr_j = make_tracker_at(p_jump)
        track_j = next(iter(tr_j.tracks.values()))
        gray_0 = render_camera_frame(T_wb, T_bc, K_full, [(p_jump, (0.22, 0.22, 0.80), True)], width=160, height=160, scale_k=160.0 / 512.0)
        updater.build_reference_patch(track_j, gray_0, K_img, T_cw, ref_time_s=0.1)
        # Tight chi2 gate rejects an otherwise well-aligned small lateral shift (0.06 m)
        tight_updater = TangentialPhotometricUpdater(TangentialPhotometricConfig(max_chi2_gate=0.05))
        gray_1 = render_camera_frame(
            T_wb, T_bc, K_full, [(p_jump + np.array([0.0, 0.06, 0.0]), (0.22, 0.22, 0.80), True)],
            width=160, height=160, scale_k=160.0 / 512.0,
        )
        res_j = tight_updater.evaluate_and_update(track_j, gray_1, K_img, T_cw, cur_time_s=0.133)
        self.assertFalse(res_j.accepted)
        self.assertEqual(res_j.reject_reason, "mahalanobis_chi2_gate")

        # 5) Late photometric observation must be rejected cleanly without rolling back track clock
        res_late = updater.evaluate_and_update(track_j, gray_1, K_img, T_cw, cur_time_s=0.05)
        self.assertFalse(res_late.accepted)
        self.assertEqual(res_late.reject_reason, "stale_or_late_observation")
        self.assertAlmostEqual(track_j.state_time_s, 0.133, places=9)

    def test_tangential_photometric_accepts_lateral_shift_with_0311m_extrinsic(self) -> None:
        _, T_bc, K_full = default_extrinsics()
        K_img = K_full.copy()
        K_img[:2] *= (160.0 / 512.0)
        T_wb = np.eye(4)
        T_cw = np.linalg.inv(T_wb @ T_bc)

        p0 = np.array([3.6, 0.0, 0.85])
        tracker = DynamicTrackIMMTracker()
        pts0 = p0[None, :] + np.array(
            [[dx, dy, dz] for dx in (-0.12, 0.0, 0.12) for dy in (-0.12, 0.0, 0.12) for dz in (-0.30, 0.0, 0.30)]
        )
        tracker.update_from_lidar(pts0, 0.0, robot_pose_world=T_wb)
        tracker.update_from_lidar(pts0, 0.1, robot_pose_world=T_wb)
        track = next(iter(tracker.tracks.values()))

        updater = TangentialPhotometricUpdater()
        gray0 = render_camera_frame(T_wb, T_bc, K_full, [(p0, (0.22, 0.22, 0.80), True)], width=160, height=160, scale_k=160.0 / 512.0)
        patch = updater.build_reference_patch(track, gray0, K_img, T_cw, ref_time_s=0.1)
        self.assertIsNotNone(patch)

        # True target shifts +0.10 m laterally (+y_world) while predicted velocity is 0; add global brightness shift +25
        p1 = p0 + np.array([0.0, 0.10, 0.0])
        gray1 = np.clip(
            render_camera_frame(T_wb, T_bc, K_full, [(p1, (0.22, 0.22, 0.80), True)], width=160, height=160, scale_k=160.0 / 512.0) + 25.0,
            0.0,
            255.0,
        )
        pos_before = track.position_world.copy()
        cam_pos = (T_wb @ T_bc)[:3, 3]
        los_u = (p0 - cam_pos) / float(np.linalg.norm(p0 - cam_pos))
        res = updater.evaluate_and_update(track, gray1, K_img, T_cw, cur_time_s=0.133)
        self.assertTrue(res.accepted, f"unexpected reject: {res.reject_reason}")
        self.assertEqual(track.source, "vision_updated")
        self.assertGreater(track.position_world[1], 0.04)
        # Zero radial injection along true 3D optical line-of-sight los_u (includes non-zero z component!)
        np.testing.assert_allclose(res.I_world_3x3 @ los_u, np.zeros(3), atol=1e-12)
        radial_shift = abs(float(np.dot(track.position_world - pos_before, los_u)))
        self.assertLess(radial_shift, 1e-4)


class ContractsBackendAndAblationTests(unittest.TestCase):
    def test_contracts_and_backend_opt_in_zero_regression(self) -> None:
        rec = DynamicOccupancyRecord(
            track_id="dyn_0001",
            frame_id="map",
            state_time_s=1.0,
            last_measured_time_s=0.9,
            position_xyz_m=(2.0, 0.1, 0.8),
            velocity_xyz_mps=(0.0, 1.2, 0.0),
            covariance=tuple(np.eye(6).ravel().tolist()),
            valid_until_s=1.4,
            source="vision_updated",
            occupancy="occupied",
            min_distance_m=1.7,
            blocking_corridor=True,
            confidence=0.95,
        )
        self.assertTrue(rec.is_fresh(1.0))
        self.assertFalse(rec.is_fresh(1.5))
        d = rec.to_dict()
        self.assertEqual(len(d["covariance"]), 36)
        self.assertEqual(d["source"], "vision_updated")

        # Default BackendConfig leaves dynamic filtering disabled and outdoor V4 config loads cleanly.
        self.assertFalse(BackendConfig().dynamic_filter_enabled)
        outdoor_cfg = BackendConfig.from_json(
            _REPO_ROOT / "configs" / "localization_mapping" / "slam_combined_lidar_ba_outdoor.json"
        )
        self.assertTrue(outdoor_cfg.planar_ba_enabled)
        self.assertFalse(outdoor_cfg.floor_plane_enabled)

        be = SlamBackend(BackendConfig())
        health = be.localization_health()
        self.assertEqual(health["status"], "healthy")
        self.assertIn("pose_revision", health)
        self.assertEqual(localization_health_from_backend_status({})["status"], "unknown")
        h_degraded = localization_health_from_backend_status({"degradation_type": "degraded_vio"})
        self.assertEqual(h_degraded["status"], "degraded_vio")

        # Opt-in dynamic filtering removes dynamic cluster before backend mapping
        cfg_dyn = BackendConfig(dynamic_filter_enabled=True)
        be_dyn = SlamBackend(cfg_dyn)
        be_raw = SlamBackend(BackendConfig(dynamic_filter_enabled=False))
        T_bl = np.eye(4)
        samples = [(t, np.eye(4)) for t in np.linspace(0.0, 0.5, 21)]
        traj = Se3Trajectory(samples)
        T_bl_id = np.eye(4)
        for k in range(5):
            t_end = 0.1 * (k + 1)
            pts_l, pt_t, _ = simulate_32beam_scan(
                traj, T_bl_id, t_end, lambda t: [(np.array([3.5, -0.5 + 1.5 * t, 0.85]), (0.22, 0.22, 0.80), True)]
            )
            kf = Keyframe(
                key=(0, k),
                stamp_ns=int(round(t_end * 1e9)),
                T_odom_body=np.eye(4),
                T_body_lidar=T_bl,
                points_lidar=pts_l,
            )
            ev = be_dyn.ingest(kf, point_times_s=pt_t, trajectory=traj)
            be_raw.ingest(kf)
            self.assertNotIn("error", ev)
            self.assertIn("dynamic_points_filtered", ev)
            self.assertEqual(ev["static_points_kept"], len(pts_l) - ev["dynamic_points_filtered"])
            stored_pts = be_dyn.map.keyframes[(0, k)].points_lidar
            self.assertLessEqual(len(stored_pts), ev["static_points_kept"])
        self.assertGreater(ev["dynamic_points_filtered"], 0)
        raw_stored = be_raw.map.keyframes[(0, 4)].points_lidar
        self.assertLess(len(stored_pts), len(raw_stored))
        # Verify the dynamic actor center region present in raw_stored was stripped from stored_pts
        actor_center = np.array([3.5, -0.5 + 1.5 * 0.5, 0.85])
        self.assertLess(float(np.min(np.linalg.norm(raw_stored - actor_center, axis=1))), 0.25)
        self.assertGreater(float(np.min(np.linalg.norm(stored_pts - actor_center, axis=1))), 0.25)

        # When static_points_kept < 8, backend must explicitly skip ingest rather than leaking dynamic points
        be_dyn.dynamic_filter.ever_free_voxels.update(
            {
                tuple(np.floor(np.array([2.0, y, z]) / be_dyn.dynamic_filter.config.voxel_m).astype(int))
                for y in np.linspace(-1.0, 1.0, 20)
                for z in np.linspace(0.0, 2.0, 20)
            }
        )
        dyn_only_pts = np.array([[2.0, y, 0.8] for y in np.linspace(-0.2, 0.2, 12)])
        dyn_only_times = np.full(len(dyn_only_pts), 0.5)
        kf_skip = Keyframe(
            key=(0, 5),
            stamp_ns=500_000_000,
            T_odom_body=np.eye(4),
            T_body_lidar=T_bl,
            points_lidar=dyn_only_pts,
        )
        n_before = len(be_dyn.map.keyframes)
        ev_skip = be_dyn.ingest(kf_skip, point_times_s=dyn_only_times, trajectory=traj)
        self.assertTrue(ev_skip.get("skipped"))
        self.assertEqual(ev_skip.get("skipped_reason"), "insufficient_static_points")
        self.assertEqual(len(be_dyn.map.keyframes), n_before)

    def test_ablation_smoke_end_to_end(self) -> None:
        # Short duration must never crash due to independent static verification trajectory
        short_rep = run_ablation_suite(duration_s=0.5)
        self.assertEqual(short_rep["static_32beam_false_clear_rate"], 0.0)
        self.assertEqual(short_rep["static_32beam_gt_voxel_overlap_count"], 0)

        report = run_ablation_suite(duration_s=3.0)
        self.assertEqual(report["static_32beam_false_clear_rate"], 0.0)
        self.assertEqual(report["static_32beam_gt_voxel_overlap_count"], 0)
        c_imm = report["lidar_kf_imm"]["crossing"]
        c_pho = report["lidar_kf_imm_tangential_photo"]["crossing"]
        self.assertGreater(c_pho["f1"], 0.70)
        self.assertLess(c_pho["ghost_residual_rate"], 0.35)
        self.assertGreaterEqual(c_pho["track_coverage"], 0.80)
        self.assertTrue(math.isfinite(c_pho["transverse_rmse_m"]) and math.isfinite(c_imm["transverse_rmse_m"]))
        self.assertLess(c_pho["transverse_rmse_m"], c_imm["transverse_rmse_m"])
        self.assertLess(c_pho["common_transverse_rmse_m"], c_imm["common_transverse_rmse_m"])
        h_imm = report["lidar_kf_imm"]["headon"]
        h_pho = report["lidar_kf_imm_tangential_photo"]["headon"]
        self.assertTrue(math.isfinite(h_pho["radial_rmse_m"]) and math.isfinite(h_imm["radial_rmse_m"]))
        self.assertLessEqual(h_pho["radial_rmse_m"], h_imm["radial_rmse_m"] + 0.015)
        self.assertTrue(
            math.isfinite(h_pho["common_radial_rmse_m"]) and math.isfinite(h_imm["common_radial_rmse_m"])
        )
        self.assertLessEqual(h_pho["common_radial_rmse_m"], h_imm["common_radial_rmse_m"] + 0.015)
        self.assertGreaterEqual(report["lidar_kf_imm_tangential_photo"]["weak_texture"]["reject_rate"], 0.90)
        occ = report["lidar_kf_imm_tangential_photo"]["occluded"]
        self.assertGreater(occ["vision_attempts"], 0)
        self.assertGreaterEqual(occ["reject_rate"], 0.80)


if __name__ == "__main__":
    unittest.main()
