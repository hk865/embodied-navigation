"""百米级连续实时导航核心组件与约束守护单元测试。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.navigation.continuous_follower import ContinuousFollower
from embodied_navigation.planning.exploration.long_range_navigator import (
    select_frontier_subgoal,
)
from embodied_navigation.planning.pct.incremental_cloud import IncrementalVoxelPointCloud
from embodied_navigation.simulation.dynanav import session_collision
from embodied_navigation.simulation.dynanav.pct_scan_waypoints import PctScanWaypointTracker


class IncrementalVoxelPointCloudTests(unittest.TestCase):
    """验证百米场景增量体素点云去重、坐标修正与局部查询。"""

    def test_dedup_roi_delta_and_speed(self) -> None:
        cloud = IncrementalVoxelPointCloud(voxel_m=0.15, max_voxels=200_000)
        rng = np.random.default_rng(7)
        # 生成 20,000 点（集中在 0..100m 走廊中）并重复插入验证速度与去重效果。
        xs = rng.uniform(0.0, 100.0, size=20_000)
        ys = rng.uniform(-3.0, 3.0, size=20_000)
        zs = rng.choice([0.0, 0.5, 1.0], size=20_000)
        pts = np.column_stack([xs, ys, zs])

        t0 = time.perf_counter()
        n1 = cloud.insert(pts, stamp_s=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n2_exact = cloud.insert(pts, stamp_s=2.0)
        n2_shifted = cloud.insert(pts + 0.01, stamp_s=3.0)

        self.assertLess(elapsed_ms, 50.0)
        self.assertLess(n1, 20_000)
        self.assertEqual(n2_exact, n1)
        self.assertLess(n2_shifted, 25_000)

        roi = cloud.query_roi([10.0, 0.0, 0.4], [25.0, 0.0, 0.4], pad_m=2.0)
        self.assertGreater(len(roi), 0)
        self.assertTrue(np.all((roi[:, 0] >= 8.0) & (roi[:, 0] <= 27.0)))

        delta = np.eye(4)
        delta[0, 3] = 5.0
        cloud.apply_delta_transform(delta)
        shifted = cloud.points_array()
        self.assertGreaterEqual(float(shifted[:, 0].min()), 4.8)

    def test_query_roi_preserves_tail_when_above_max_points(self) -> None:
        cloud = IncrementalVoxelPointCloud(voxel_m=0.10, max_voxels=50_000)
        # 构造从 x=0 到 x=149.9 的 1,500 个顺序体素，以 max_points=1,000（1.5x）触发上取整跨步抽样。
        xs = np.arange(0.0, 150.0, 0.1)
        pts = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
        cloud.insert(pts, stamp_s=1.0)
        roi = cloud.query_roi([0.0, 0.0, 0.0], [150.0, 0.0, 0.0], pad_m=5.0, max_points=1_000)
        self.assertLessEqual(len(roi), 1_000)
        self.assertGreater(float(roi[:, 0].max()), 140.0)


class SmoothContinuousFollowerTests(unittest.TestCase):
    """验证 ContinuousFollower 默认等价性与显式平滑转向扩展。"""

    def _make_follower(self, **attrs) -> ContinuousFollower:
        follower = ContinuousFollower()
        follower.points = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0]])
        follower.arc = np.array([0.0, 5.0, 10.0])
        follower.goal = np.array([5.0, 5.0, 0.0])
        follower.speed = 1.0
        follower.motion_end = 200.0
        follower.stop_on_stall = True
        follower.lookahead_m = 0.5
        follower.capture_distance_m = 0.3
        follower.phase = "cruise"
        follower.failure = None
        follower.arrived = False
        follower.events = []
        follower.progress = 0.0
        follower.since = None
        follower.stall = None
        for k, v in attrs.items():
            setattr(follower, k, v)
        return follower

    def test_legacy_default_stops_forward_above_025_rad(self) -> None:
        follower = self._make_follower()
        cmd = follower.track(10.0, [0.5, 0.0, 0.0], yaw=-0.50, speed=0.0, omega=0.0, ready=True)
        self.assertAlmostEqual(cmd[0], 0.0, places=6)
        self.assertAlmostEqual(cmd[2], 0.15, places=6)

    def test_smooth_cornering_maintains_cosine_forward_and_higher_yaw_rate(self) -> None:
        follower = self._make_follower(
            yaw_rate_limit_rps=0.65,
            turn_stop_threshold_rad=0.85,
            yaw_gain=1.2,
            cross_track_bound_m=0.90,
        )
        cmd = follower.track(10.0, [0.5, 0.0, 0.0], yaw=-0.50, speed=0.2, omega=0.0, ready=True)
        self.assertGreater(cmd[0], 0.5)
        self.assertAlmostEqual(cmd[2], 0.60, places=3)


class PctScanAndCollisionConfigTests(unittest.TestCase):
    """验证首层百米碰撞配置与 PctScanWaypointTracker 覆盖边界检查。"""

    def test_ground_collision_config_loads(self) -> None:
        cfg = session_collision.load_config("configs/simulation/dynanav_office_ground_collision.json")
        self.assertEqual(cfg["schema"], "dynanav_basement_collision/v1")
        self.assertGreaterEqual(len(cfg["floor_paths"]), 80)
        self.assertEqual(len(cfg["stair_paths"]), 4)
        self.assertEqual(len(cfg["support_preflight"]["samples"]), 4)

    def test_tracker_validates_route_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_exp = {
                "control_mode": "interactive_waypoint_exploration",
                "policy": "robogauge",
                "slam_pose_source": "backend_corrected",
                "interactive_mailbox": str(Path(tmp) / "interactive"),
                "speed_mps": 1.0,
                "motion_end_s": 200.0,
                "route_yaw_rate_rps": 0.65,
                "route_turn_stop_threshold_rad": 0.85,
                "route_lookahead_m": 0.55,
                "route_yaw_gain": 1.2,
                "route_cross_track_bound_m": 0.90,
            }
            tracker = PctScanWaypointTracker(base_exp)
            self.assertAlmostEqual(tracker._route_yaw_rate_rps, 0.65)
            bad = dict(base_exp, route_yaw_rate_rps=1.2)
            with self.assertRaises(ValueError):
                PctScanWaypointTracker(bad)


class FrontierSubgoalSelectionTests(unittest.TestCase):
    """验证长程滚动选点能够在 60m 未观测目标方向下避开黑名单和障碍。"""

    def test_selects_clear_forward_frontier(self) -> None:
        xs, ys = np.meshgrid(np.arange(-1.0, 14.0, 0.2), np.arange(-2.0, 2.0, 0.2))
        floor = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
        # 在 x=6, y=0 放一段障碍，保留 y=1.2 旁路通道。
        obs_y = np.arange(-0.6, 0.6, 0.15)
        obs = np.column_stack([np.full_like(obs_y, 6.0), obs_y, np.full_like(obs_y, 0.5)])
        pts = np.vstack([floor, obs])

        with patch("embodied_navigation.planning.exploration.long_range_navigator.MeasuredPctPlanner") as mock_cls:
            mock_cls.return_value.plan.return_value = {"found": True, "body_path_xyz": [[0, 0, 0.32], [8, 1.2, 0.32]]}
            goal, meta = select_frontier_subgoal(
                pts,
                [0.0, 0.0, 0.32],
                0.0,
                [60.0, 0.0, 0.32],
                body_support_offset_m=0.32,
                blacklist=[(10.0, 0.0)],
                min_step_m=3.5,
                max_step_m=12.0,
                clearance_m=0.45,
            )
        self.assertIsNotNone(goal)
        assert goal is not None
        self.assertGreater(goal[0], 3.5)
        self.assertGreater(math.hypot(goal[0] - 6.0, goal[1] - 0.0), 0.35)
        self.assertGreater(math.hypot(goal[0] - 10.0, goal[1] - 0.0), 1.4)
        self.assertEqual(meta["mode"], "frontier_subgoal")

    def test_ignores_disconnected_outer_rings_and_uses_inner_fallback(self) -> None:
        # 仅在近场 [1.4, 2.6] m 提供连续地面并在远场 [5.5, 9.0] m 放离散断环（与起点不连通）。
        xs1, ys1 = np.meshgrid(np.arange(1.4, 2.7, 0.12), np.arange(-1.0, 1.0, 0.12))
        near_floor = np.column_stack([xs1.ravel(), ys1.ravel(), np.zeros(xs1.size)])
        xs2, ys2 = np.meshgrid(np.arange(5.5, 9.0, 0.5), np.arange(-1.5, 1.5, 0.5))
        far_rings = np.column_stack([xs2.ravel(), ys2.ravel(), np.zeros(xs2.size)])
        pts = np.vstack([near_floor, far_rings])

        with patch("embodied_navigation.planning.exploration.long_range_navigator.MeasuredPctPlanner") as mock_cls:
            mock_cls.return_value.plan.return_value = {"found": True, "body_path_xyz": [[0, 0, 0.32], [2.4, 0.0, 0.32]]}
            goal, meta = select_frontier_subgoal(
                pts,
                [0.0, 0.0, 0.32],
                0.0,
                [50.0, 0.0, 0.32],
                body_support_offset_m=0.32,
                start_blind_radius_m=1.5,
                min_step_m=3.5,
                max_step_m=16.0,
                clearance_m=0.45,
            )
            self.assertEqual(mock_cls.return_value.plan.call_count, 1)
        self.assertIsNotNone(goal)
        assert goal is not None
        self.assertLess(goal[0], 3.5)
        self.assertGreaterEqual(goal[0], 1.6)
        self.assertTrue(str(meta["band"]).startswith("inner"))

    def test_transient_obstacle_inside_robot_footprint_never_isolates_start(self) -> None:
        xs, ys = np.meshgrid(np.arange(-1.0, 10.0, 0.15), np.arange(-1.5, 1.5, 0.15))
        floor = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
        # 在机器人当前立脚半径 <= 0.35 m 内放入瞬态自车误检点。
        transient = np.array([[0.0, 0.0, 0.45], [0.15, -0.15, 0.50], [-0.15, 0.15, 0.40]])
        pts = np.vstack([floor, transient])
        with patch("embodied_navigation.planning.exploration.long_range_navigator.MeasuredPctPlanner") as mock_cls:
            mock_cls.return_value.plan.return_value = {"found": True, "body_path_xyz": [[0, 0, 0.32], [6.0, 0.0, 0.32]]}
            goal, meta = select_frontier_subgoal(
                pts,
                [0.0, 0.0, 0.32],
                0.0,
                [40.0, 0.0, 0.32],
                body_support_offset_m=0.32,
                start_blind_radius_m=1.5,
                min_step_m=3.5,
                max_step_m=12.0,
                clearance_m=0.45,
            )
        self.assertIsNotNone(goal)
        self.assertGreater(meta["connected_cells"], 50)

    def test_corridor_forward_cone_prefers_inner_straight_over_wide_side_outer(self) -> None:
        # 构造“主走廊直行仅到 2.6 m（内圈）+ 侧室横跳在 6.0 m（外圈，横向 6 m）”场景，确认优先走直行内圈走廊。
        xs_main, ys_main = np.meshgrid(np.arange(-0.6, 2.75, 0.15), np.arange(-0.6, 0.65, 0.15))
        main_floor = np.column_stack([xs_main.ravel(), ys_main.ravel(), np.zeros(xs_main.size)])
        xs_side, ys_side = np.meshgrid(np.arange(0.6, 1.5, 0.15), np.arange(0.5, 6.2, 0.15))
        side_floor = np.column_stack([xs_side.ravel(), ys_side.ravel(), np.zeros(xs_side.size)])
        pts = np.vstack([main_floor, side_floor])
        with patch("embodied_navigation.planning.exploration.long_range_navigator.MeasuredPctPlanner") as mock_cls:
            mock_cls.return_value.plan.return_value = {"found": True, "body_path_xyz": [[0, 0, 0.32], [2.4, 0.0, 0.32]]}
            goal, meta = select_frontier_subgoal(
                pts,
                [0.0, 0.0, 0.32],
                0.0,
                [40.0, 0.0, 0.32],
                body_support_offset_m=0.32,
                start_blind_radius_m=1.5,
                min_step_m=3.5,
                max_step_m=12.0,
                clearance_m=0.30,
            )
        self.assertIsNotNone(goal)
        self.assertEqual(meta["band"], "inner_corridor")
        self.assertLess(abs(goal[1]), 1.0)
        self.assertGreaterEqual(goal[0], 1.6)


if __name__ == "__main__":
    unittest.main()
