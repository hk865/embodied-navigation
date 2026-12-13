"""阶段 A 控制一致性软 ZUPT、切片热更新及前端特征共享内存单测。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.backend.control_consistency import ControlConsistencyGuard
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge
from embodied_navigation.localization_mapping.verified_map.live_shm import (
    FLAG_REPROJECT_REQUIRED,
    LiveFrontendFeaturesShm,
    LivePlannerShm,
)
from embodied_navigation.localization_mapping.verified_map.types import DynamicTrackSnapshot
from embodied_navigation.planning.map_view import SnapshotKey
from embodied_navigation.simulation.dynanav.pct_scan_waypoints import PctScanWaypointTracker
from embodied_navigation.simulation.dynanav.pct_scan_worker import try_hot_update_worker_slice
from embodied_navigation.simulation.dynanav.planner_map_bridge import (
    PlannerMapBridge,
    check_trajectory,
    write_live_planner_shm,
    write_voxel_block,
)


def _snapshot(offset: int, *, epoch: int = 0, session_id: str = "session", blocked: bool = False):
    """构造含标准地面的测绘切片字典用于规划手递交验收。"""
    key = SnapshotKey("office", session_id, epoch, offset, 9_000_000_000 + offset * 100_000_000, 1, "config")
    ring = ((-1.0, -1.0, 0.0), (3.0, -1.0, 0.0), (3.0, 1.0, 0.0), (-1.0, 1.0, 0.0))
    floor = dict(
        surface_id="floor",
        anchor_id="wall",
        role="floor",
        state="verified",
        local_polygon=ring,
        holes=(),
        normal_W=(0.0, 0.0, 1.0),
        offset_W=0.0,
        support_bounds_W=(ring[0], ring[2]),
    )
    free = [
        dict(cell=(x, y, z), occupancy="free", state=None)
        for x in range(-4, 12)
        for y in range(-4, 4)
        for z in range(1, 4)
    ]
    if blocked:
        free.append(dict(cell=(1, 0, 1), occupancy="occupied", state="candidate"))
    return dict(
        key=asdict(key),
        frame_id="map",
        clock_id="sim",
        grid_origin_W=(0.0, 0.0, 0.0),
        voxel_m=0.25,
        anchors={"wall": np.eye(4).tolist()},
        surfaces=[floor],
        voxels=free,
        objects=[],
        rays=[],
        dynamic_tracks=[],
        changed_bounds_W=[],
        coverage={},
    )


class PhaseAControlAndHotUpdateTests(unittest.TestCase):
    """验证底盘软静止门控、失锁检出与规划/前端双缓冲共享内存行为。"""

    def test_control_consistency_soft_zupt_and_divergence(self):
        guard = ControlConsistencyGuard(divergence_window_s=0.30, residual_thresh_mps=1.2)
        # 1. 零控制输入 + 静稳 IMU：即使外部存在静止漂移趋势也应开启软 ZUPT，且未超阈值前不失锁。
        v0 = guard.update(
            stamp_s=1.0,
            pos_xyz_m=(0.0, 0.0, 0.0),
            vel_xyz_mps=(0.01, 0.0, 0.0),
            cmd_vel_mps=(0.0, 0.0, 0.0),
            imu_gyro_norm_rps=0.01,
            imu_acc_norm_mps2=9.81,
        )
        self.assertTrue(v0.soft_zupt_active)
        self.assertFalse(v0.degraded_vio)

        # 2. 非零速度指令下不得触发软 ZUPT。
        v_move = guard.update(
            stamp_s=1.1,
            pos_xyz_m=(0.05, 0.0, 0.0),
            vel_xyz_mps=(0.5, 0.0, 0.0),
            cmd_vel_mps=(0.5, 0.0, 0.0),
            imu_gyro_norm_rps=0.02,
            imu_acc_norm_mps2=9.82,
        )
        self.assertFalse(v_move.soft_zupt_active)
        self.assertFalse(v_move.degraded_vio)

        # 3. 零指令但 IMU 存在角速度冲击时不得错误锁死 ZUPT。
        v_impact = guard.update(
            stamp_s=1.2,
            pos_xyz_m=(0.05, 0.0, 0.0),
            vel_xyz_mps=(0.1, 0.0, 0.0),
            cmd_vel_mps=(0.0, 0.0, 0.0),
            imu_gyro_norm_rps=0.35,
            imu_acc_norm_mps2=9.81,
        )
        self.assertFalse(v_impact.soft_zupt_active)

        # 4. 零指令但估计速度持续超过阈值 >= 0.30s，应判定为 control_velocity_divergence。
        verdicts = []
        for idx in range(5):
            t = 2.0 + idx * 0.1
            verdicts.append(
                guard.update(
                    stamp_s=t,
                    pos_xyz_m=(0.05 + idx * 0.25, 0.0, 0.0),
                    vel_xyz_mps=(2.5, 0.0, 0.0),
                    cmd_vel_mps=(0.0, 0.0, 0.0),
                    imu_gyro_norm_rps=0.02,
                    imu_acc_norm_mps2=9.81,
                )
            )
        self.assertFalse(verdicts[0].degraded_vio)
        self.assertTrue(verdicts[4].degraded_vio)
        self.assertEqual(verdicts[4].reason, "control_velocity_divergence")
        self.assertFalse(verdicts[4].soft_zupt_active)

    def test_hot_slice_adoption_and_fail_closed_revocation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            box = Path(tmpdir) / "run" / "interactive"
            adapter = PctScanWaypointTracker(
                dict(
                    slam_pose_source="livo_post_vio",
                    speed_mps=0.4,
                    motion_end_s=None,
                    interactive_mailbox=str(box),
                )
            )
            bridge = PlannerMapBridge(box)
            s1 = _snapshot(1)
            snap1 = bridge.publish(s1)
            goal = [2.0, 0.125, 0.32]
            adapter._handle_request(
                dict(version=1, run_id="run", seq=1, action="goto", pose_source="livo_post_vio", goal_xyz_m=goal)
            )

            def tick(t: float):
                return adapter.tick(
                    current_sim_s=t,
                    odom_stamp_s=t,
                    position=[0.125, 0.125, 0.32],
                    quat_wxyz=[1.0, 0.0, 0.0, 0.0],
                    estimated_velocity=None,
                    measured_yaw_rate=0.0,
                    ready=True,
                    now_wall=t,
                    arrival_wall=t,
                    frame_id="map",
                    child_frame_id="body",
                    pose_source="livo_post_vio",
                )

            tick(10.0)
            msg = dict(
                version=1,
                **adapter.tracker.identity,
                revision=1,
                snapshot_key=s1["key"],
                status="tracking",
                points_xyz_m=[[0.125, 0.125, 0.32], goal],
                provenance=dict(local_planner="native_SCAN"),
            )
            atomic_write_json(box / "planner_path.json", msg)
            cmd1, receipt1 = tick(10.1)
            self.assertGreater(cmd1[0], 0.0)
            self.assertNotEqual(receipt1["reason"], "map_slice_revoked")

            # 单调增量清晰切片 + live_planner_local.shm 未标记重投影：保持前进速度，不触发撤回停机。
            s2 = _snapshot(2, blocked=False)
            snap2 = bridge.publish(s2)
            writer = write_live_planner_shm(box / "live_planner_local.shm", snap2, (0.125, 0.125, 0.32))
            cmd2, receipt2 = tick(12.1)
            self.assertGreater(cmd2[0], 0.0)
            self.assertNotEqual(receipt2["reason"], "map_slice_revoked")

            # live_planner_local.shm 置位 FLAG_REPROJECT_REQUIRED 时即使地图空旷也必须立刻撤回停机。
            s3 = _snapshot(3, blocked=False)
            snap3 = bridge.publish(s3)
            write_live_planner_shm(
                box / "live_planner_local.shm",
                snap3,
                (0.125, 0.125, 0.32),
                reproject_required=True,
                writer=writer,
            )
            cmd3, receipt3 = tick(12.2)
            self.assertEqual(cmd3, [0.0, 0.0, 0.0])
            self.assertEqual(receipt3["reason"], "map_slice_revoked")

            # 重新建立追踪后，若 epoch 切换必须立刻撤回。
            msg2 = dict(msg, revision=2, snapshot_key=s3["key"])
            atomic_write_json(box / "planner_path.json", msg2)
            write_live_planner_shm(
                box / "live_planner_local.shm",
                snap3,
                (0.125, 0.125, 0.32),
                reproject_required=False,
                writer=writer,
            )
            cmd4, receipt4 = tick(12.3)
            self.assertGreater(cmd4[0], 0.0)
            self.assertNotEqual(receipt4["reason"], "map_slice_revoked")
            s4_epoch = _snapshot(4, epoch=1, blocked=False)
            bridge.publish(s4_epoch)
            cmd5, receipt5 = tick(12.4)
            self.assertEqual(cmd5, [0.0, 0.0, 0.0])
            self.assertEqual(receipt5["reason"], "map_slice_revoked")

    def test_worker_hot_update_gates_on_pose_jump_and_blocked_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            box = Path(tmpdir) / "run" / "interactive"
            box.mkdir(parents=True, exist_ok=True)
            bridge = PlannerMapBridge(box)
            s1 = _snapshot(1)
            bridge.publish(s1)
            s2 = _snapshot(2)
            snap2 = bridge.publish(s2)

            req = dict(version=1, run_id="run", seq=1, action="goto", goal_xyz_m=[2.0, 0.125, 0.32])
            child = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
            state = dict(
                request=req,
                child=child,
                map_key=s1["key"],
                prev_T_world_odom=np.eye(4, dtype=float),
                last_samples=np.array([[0.125, 0.125, 0.32], [2.0, 0.125, 0.32]]),
                last_times=np.array([0.0, 4.7]),
                live_shm_writer=None,
            )

            small_T = np.eye(4, dtype=float)
            small_T[0, 3] = 0.05
            ok = try_hot_update_worker_slice(
                state,
                request=req,
                new_key=s2["key"],
                snapshot=snap2,
                pose_xyz=(0.125, 0.125, 0.32),
                odom_stamp_ns=snap2.key.as_of_ns,
                curr_T_world_odom=small_T,
                mailbox=box,
                body_support_offset_m=0.32,
                speed_mps=0.4,
                check_trajectory_fn=check_trajectory,
                write_live_shm_fn=write_live_planner_shm,
                write_voxel_fn=write_voxel_block,
            )
            self.assertTrue(ok)
            self.assertTrue((box / "live_planner_local.shm").is_file())
            self.assertTrue((box / "scan_planner_voxels.bin").is_file())
            shm_data = LivePlannerShm(box / "live_planner_local.shm", readonly=True).read_latest()
            self.assertIsNotNone(shm_data)
            self.assertEqual(shm_data["flags"], 0)
            self.assertGreater(float(np.max(shm_data["esdf"])), 0.0)

            # 超过 0.15 m 的位姿跳变必须拒绝热更新，转交重规划。
            s3 = _snapshot(3)
            snap3 = bridge.publish(s3)
            big_T = np.eye(4, dtype=float)
            big_T[0, 3] = 0.35
            rejected_jump = try_hot_update_worker_slice(
                state,
                request=req,
                new_key=s3["key"],
                snapshot=snap3,
                pose_xyz=(0.125, 0.125, 0.32),
                odom_stamp_ns=snap3.key.as_of_ns,
                curr_T_world_odom=big_T,
                mailbox=box,
                body_support_offset_m=0.32,
                speed_mps=0.4,
                check_trajectory_fn=check_trajectory,
                write_live_shm_fn=write_live_planner_shm,
                write_voxel_fn=write_voxel_block,
            )
            self.assertFalse(rejected_jump)

            # 被障碍阻塞的新切片同样必须拒绝热更新。
            s4 = _snapshot(4, blocked=True)
            snap4 = bridge.publish(s4)
            rejected_blocked = try_hot_update_worker_slice(
                state,
                request=req,
                new_key=s4["key"],
                snapshot=snap4,
                pose_xyz=(0.125, 0.125, 0.32),
                odom_stamp_ns=snap4.key.as_of_ns,
                curr_T_world_odom=small_T,
                mailbox=box,
                body_support_offset_m=0.32,
                speed_mps=0.4,
                check_trajectory_fn=check_trajectory,
                write_live_shm_fn=write_live_planner_shm,
                write_voxel_fn=write_voxel_block,
            )
            self.assertFalse(rejected_blocked)

    def test_map_core_bridge_export_frontend_shm(self):
        key = SnapshotKey("office", "s0", 0, 7, 12_000_000_000, 3, "cfg")
        surf = SimpleNamespace(
            physical_group_id="plane:0,0,10,0",
            anchor_id="kf:0:1",
            center_W=(1.0, 2.0, 0.0),
            normal_W=(0.0, 0.0, 1.0),
            support_bounds_W=((0.0, 1.0, -0.05), (2.0, 3.0, 0.05)),
            offset_W=0.0,
            static_prior=0.95,
            plane_cov=np.eye(3, dtype=float) * 0.01,
            state="verified",
            contributions=(SimpleNamespace(evidence=SimpleNamespace(capture_id="c1")),),
        )
        track = DynamicTrackSnapshot(
            instance_id="ped_1",
            anchor_id="kf:0:2",
            state="verified",
            measured_ns=12_000_000_000,
            available_ns=12_000_000_000,
            valid_until_ns=13_000_000_000,
            local_box=((1.0, 1.0, 0.0), (1.8, 1.8, 1.7)),
            velocity_W=(0.6, 0.0, 0.0),
            covariance=None,
            forecast=((12_500_000_000, (1.3, 1.4, 0.85), (0.6, 0.0, 0.0)),),
            clear_evidence_ids=(),
        )
        fake_snap = SimpleNamespace(key=key, surfaces=(surf,), dynamic_tracks=(track,), anchors={})
        fake_view = SimpleNamespace(latest=lambda: fake_snap)
        bridge = MapCoreBridge(fake_view, SimpleNamespace())
        with tempfile.TemporaryDirectory() as tmpdir:
            shm_path = Path(tmpdir) / "lvft.shm"
            bridge.export_frontend_shm(
                shm_path,
                np.eye(4, dtype=float),
                center_xyz=(0.5, 0.5, 0.3),
                radius_m=20.0,
                health_flags=1,
            )
            read_back = LiveFrontendFeaturesShm(shm_path, readonly=True).read_latest()
            self.assertIsNotNone(read_back)
            self.assertEqual(read_back["pose_revision"], 3)
            self.assertEqual(read_back["health_flags"], 1)
            self.assertEqual(len(read_back["surfaces"]), 1)
            self.assertEqual(len(read_back["dynamic_boxes"]), 1)
            self.assertAlmostEqual(float(read_back["dynamic_boxes"][0]["bounds_max"][2]), 1.7, places=5)


if __name__ == "__main__":
    unittest.main()
