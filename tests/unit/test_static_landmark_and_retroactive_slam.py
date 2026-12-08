"""动态 SLAM 三层静态增强单元测试：半静态驱逐、非因果回溯清洗、星座回环与表面增强。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.static_landmarks import (
    StaticLandmarkConfig,
    StaticLandmarkMap,
    extract_keyframe_static_landmarks,
)
from embodied_navigation.perception import (
    DynamicLidarFilterConfig,
    PerPointDynamicLidarFilter,
    Se3Trajectory,
)
from embodied_navigation.perception.dynamic_slam_ablation import make_pose


def _box_points(center_xyz: tuple[float, float, float], half_xyz: tuple[float, float, float], n: int = 36, seed: int = 0) -> np.ndarray:
    """生成规则长方体表面网格点，模拟独立静态/半静态物体。"""
    rng = np.random.default_rng(seed)
    cx, cy, cz = center_xyz
    hx, hy, hz = half_xyz
    pts = rng.uniform([-hx, -hy, -hz], [hx, hy, hz], size=(n, 3))
    return pts + np.array([cx, cy, cz], dtype=np.float64)


def _wall_points(x_m: float, y_span: tuple[float, float], z_span: tuple[float, float], nx: int = 12, nz: int = 6) -> np.ndarray:
    """生成背景静态墙面点云，用于驱动有效命中射线穿空检测。"""
    ys = np.linspace(y_span[0], y_span[1], nx)
    zs = np.linspace(z_span[0], z_span[1], nz)
    yy, zz = np.meshgrid(ys, zs)
    return np.column_stack([np.full(yy.size, x_m), yy.ravel(), zz.ravel()])


class StaticLandmarkAndRetroactiveTests(unittest.TestCase):
    """覆盖三层动态 SLAM 优化的核心机制与回归安全性。"""

    def test_semi_static_voxel_eviction_after_repeated_free_rays(self) -> None:
        """已确认静态物体被搬走后，经自由射线连续击穿应被驱逐并降至 0 持久度。"""
        cfg = DynamicLidarFilterConfig(
            voxel_m=0.25,
            static_confirm_scans=2,
            semi_static_evict_clears=2,
            surface_tolerance_m=0.20,
            vertical_beam_gait_margin_deg=1.0,
            azimuth_guard_deg=1.0,
        )
        filt = PerPointDynamicLidarFilter(cfg)
        traj = Se3Trajectory([(float(t), np.eye(4)) for t in np.linspace(0.0, 2.0, 21)])
        wall = _wall_points(8.0, (-3.0, 3.0), (0.3, 1.5))
        box = _box_points((3.0, 0.0, 0.8), (0.18, 0.18, 0.35), n=30, seed=7)
        scan_with_box = np.vstack([wall, box])

        # 第 1、2 帧命中箱体与墙体：箱体体素成为 static_confirmed
        for i in range(2):
            t = 0.2 * (i + 1)
            res = filt.filter_scan(scan_with_box, np.full(len(scan_with_box), t), traj, ref_time_s=t)
            self.assertEqual(len(res.evicted_static_voxel_keys), 0)

        p_before = filt.query_voxel_persistence(np.array([[3.0, 0.0, 0.8]]))
        self.assertGreaterEqual(float(p_before[0]), 0.75)

        # 箱体移走，只剩更远处的墙面（射线穿过原 (3.0, 0.0, 0.8) 区域打到 x=8m 墙上）
        # 构建直接穿过 (3.0, 0.0, 0.8) 到 (8.0, 0.0, 0.8) 墙片的致密射线命中
        dense_wall = _wall_points(8.0, (-0.4, 0.4), (0.5, 1.1), nx=10, nz=8)
        t3 = 0.6
        res3 = filt.filter_scan(dense_wall, np.full(len(dense_wall), t3), traj, ref_time_s=t3)
        # 首次击穿尚未达到 semi_static_evict_clears=2
        self.assertEqual(len(res3.evicted_static_voxel_keys), 0)

        t4 = 0.8
        res4 = filt.filter_scan(dense_wall, np.full(len(dense_wall), t4), traj, ref_time_s=t4)
        self.assertGreater(len(res4.evicted_static_voxel_keys), 0)
        evicted_centers = (np.asarray(list(res4.evicted_static_voxel_keys), dtype=np.float64) + 0.5) * cfg.voxel_m
        self.assertTrue(np.all(np.abs(evicted_centers[:, 0] - 3.0) <= 0.5))
        p_evicted = filt.query_voxel_persistence(evicted_centers)
        np.testing.assert_array_equal(p_evicted, np.zeros(len(evicted_centers), dtype=np.float64))
        # 背景墙体未被误清空，保持高静态持久度
        p_wall = filt.query_voxel_persistence(np.array([[8.0, 0.0, 0.8]]))
        self.assertGreaterEqual(float(p_wall[0]), 0.75)

    def test_backend_retroactive_pruning_cleans_history_keyframe(self) -> None:
        """滞后窗口内残留在历史关键帧的物体被击穿后，应回溯清空 MapStore 并刷新 SC 索引。"""
        cfg = BackendConfig(
            map_voxel_m=0.20,
            dynamic_filter_enabled=True,
            dynamic_voxel_m=0.25,
            dynamic_surface_tolerance_m=0.20,
            dynamic_vertical_beam_gait_margin_deg=1.0,
            dynamic_azimuth_guard_deg=1.0,
            dynamic_semi_static_evict_clears=1,
            dynamic_retroactive_prune_enabled=True,
            dynamic_retroactive_lag_keyframes=10,
            dynamic_retroactive_min_removed_points=4,
            min_loop_travel_m=100.0,
        )
        be = SlamBackend(cfg)
        traj = Se3Trajectory([(float(t), np.eye(4)) for t in np.linspace(0.0, 3.0, 31)])
        wall = _wall_points(8.0, (-3.0, 3.0), (0.3, 1.5), nx=15, nz=8)
        # 一群短暂站立的动态点位于 (3.0, 0.0, 0.8)
        person = _box_points((3.0, 0.0, 0.85), (0.25, 0.25, 0.45), n=80, seed=11)
        kf0_pts = np.vstack([wall, person])
        kf0 = Keyframe(key=(0, 0), stamp_ns=200_000_000, T_odom_body=np.eye(4), T_body_lidar=np.eye(4), points_lidar=kf0_pts)
        ev0 = be.ingest(kf0, point_times_s=np.full(len(kf0_pts), 0.2), trajectory=traj)
        self.assertNotIn("error", ev0)
        n_kf0_before = len(be.map.keyframes[(0, 0)].points_lidar)

        # 第 2 帧人离开，只有更密射线打到 x=8m 墙体，触发 semi_static_evict_clears=1 + 非因果回溯
        dense_wall = _wall_points(8.0, (-3.0, 3.0), (0.3, 1.5), nx=24, nz=12)
        kf1 = Keyframe(key=(0, 1), stamp_ns=600_000_000, T_odom_body=np.eye(4), T_body_lidar=np.eye(4), points_lidar=dense_wall)
        ev1 = be.ingest(kf1, point_times_s=np.full(len(dense_wall), 0.6), trajectory=traj)
        self.assertNotIn("error", ev1)
        self.assertGreater(ev1.get("retroactive_pruned_keyframes", 0), 0)
        self.assertGreater(ev1.get("retroactive_pruned_points", 0), 0)
        n_kf0_after = len(be.map.keyframes[(0, 0)].points_lidar)
        self.assertLess(n_kf0_after, n_kf0_before)

    def test_constellation_loop_proposal_and_layer2_eviction(self) -> None:
        """大旋转+跨视角下静态物体星座应精准匹配偏航角，并在物体被射线击穿后自动驱逐。"""
        # 地面点 + 4 个不对称排布的独立物体（避免对称二义性）
        rng = np.random.default_rng(42)
        ground = np.column_stack([rng.uniform(-5, 10, 120), rng.uniform(-5, 10, 120), np.zeros(120)])
        objs_world = [
            _box_points((2.5, 1.2, 0.8), (0.30, 0.30, 0.70), n=45, seed=1),
            _box_points((6.2, -1.5, 0.9), (0.35, 0.25, 0.80), n=45, seed=2),
            _box_points((4.0, 4.3, 0.7), (0.25, 0.25, 0.60), n=45, seed=3),
            _box_points((7.5, 2.8, 1.0), (0.40, 0.30, 0.90), n=45, seed=4),
        ]
        scene_world = np.vstack([ground, *objs_world])

        lm_map = StaticLandmarkMap(StaticLandmarkConfig(cluster_voxel_m=0.12, aug_min_obs_count=2))
        T_h = make_pose((0.0, 0.0, 0.0), yaw_rad=0.0)
        # 前两帧在 T_h 附近观测同一静态场景，累计多视角融合计数 obs_count >= 2
        lm_map.add_keyframe("kf_h0", scene_world, T_h)
        T_h1 = make_pose((0.4, 0.1, 0.0), yaw_rad=0.05)
        pts_h1 = (np.linalg.inv(T_h1)[:3, :3] @ scene_world.T).T + np.linalg.inv(T_h1)[:3, 3]
        lm_map.add_keyframe("kf_h1", pts_h1, T_h1)

        # Layer 3: 多视角增强子图非空
        aug_before = lm_map.augmented_submap_points(["kf_h0", "kf_h1"])
        self.assertGreater(len(aug_before), 20)

        # 查询帧位于平移 (+1.2, +0.8)、偏航 +120 度位置
        yaw_true = math.radians(120.0)
        T_q_true = make_pose((1.2, 0.8, 0.0), yaw_rad=yaw_true)
        T_q_inv = np.linalg.inv(T_q_true)
        # 人为丢弃 1 个物体（模拟 25-40% 遮挡），仅剩 3 个物体可见
        partial_world = np.vstack([ground, objs_world[0], objs_world[1], objs_world[3]])
        pts_q_body = (T_q_inv[:3, :3] @ partial_world.T).T + T_q_inv[:3, 3]
        q_obs = extract_keyframe_static_landmarks(pts_q_body, np.eye(4), lm_map.config)
        cands = lm_map.query_constellation_candidates(q_obs, exclude=lambda k: k == "kf_h1", max_candidates=2)
        self.assertGreaterEqual(len(cands), 1)
        best = cands[0]
        self.assertEqual(best.key, "kf_h0")
        # 期望 T_h_q = inv(T_h) @ T_q_true，其偏航应接近 +120 deg
        ang_err = abs(math.atan2(math.sin(best.yaw_rad - yaw_true), math.cos(best.yaw_rad - yaw_true)))
        self.assertLess(math.degrees(ang_err), 6.0)
        pos_err = float(np.linalg.norm(best.T_target_query[:3, 3] - T_q_true[:3, 3]))
        self.assertLess(pos_err, 0.35)

        # Layer 2 联动驱逐：清空全场景体素后，所有地标被驱逐且退出增强子图和星座检索
        v_arr = np.floor(np.vstack(objs_world) / 0.25).astype(np.int64)
        cleared = frozenset((int(r[0]), int(r[1]), int(r[2])) for r in v_arr)
        evicted_n = lm_map.evict_cleared_voxels(cleared, 0.25)
        self.assertGreaterEqual(evicted_n, 4)
        self.assertEqual(len(lm_map.augmented_submap_points(["kf_h0", "kf_h1"])), 0)
        self.assertEqual(lm_map.query_constellation_candidates(q_obs), [])

    def test_default_backend_config_keeps_new_layers_disabled(self) -> None:
        """默认配置必须保持所有动态/地标增强关闭，以确保静态 2 cm 基线零变化。"""
        be = SlamBackend(BackendConfig())
        self.assertIsNone(be.dynamic_filter)
        self.assertIsNone(be.static_landmarks)
        stats = be.observability_stats()
        self.assertEqual(stats["retroactive_pruned_keyframes"], 0)
        self.assertEqual(stats["static_landmarks_total"], 0)


if __name__ == "__main__":
    unittest.main()
