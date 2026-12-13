"""异步 VerifiedMapCore 工作线程与解耦位姿健康度输出单元测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.async_map_worker import (
    AsyncVerifiedMapWorker,
    ProcessVerifiedMapWorker,
)
from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge
from embodied_navigation.localization_mapping.backend.pose_health import PoseHealth
from embodied_navigation.localization_mapping.verified_map import VerifiedMapCore
from embodied_navigation.localization_mapping.verified_map.lifecycle import LifecycleConfig
from embodied_navigation.localization_mapping.verified_map.live_shm import (
    HEALTH_COVARIANCE_VALID,
    HEALTH_DEGRADED_VIO,
    LiveFrontendFeaturesShm,
)


def _planar_room_points(n_per_plane: int = 120) -> np.ndarray:
    """生成密集紧凑的地面与墙面合成点云，确保通过模型聚类最小点数阈值以触发 VerifiedMapCore 校验。"""
    rng = np.random.default_rng(7)
    u = rng.uniform(0.6, 1.4, size=n_per_plane)
    v = rng.uniform(-0.4, 0.4, size=n_per_plane)
    floor = np.column_stack([u, v, np.zeros(n_per_plane)])
    wall_x = np.column_stack([np.full(n_per_plane, 2.2), v, rng.uniform(0.3, 1.1, size=n_per_plane)])
    return np.vstack([floor, wall_x])


def _make_keyframe(seq: int, stamp_ns: int, pts: np.ndarray, *, with_cov: bool = True) -> Keyframe:
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = 0.05 * seq
    cov = np.eye(6, dtype=np.float64) * 1e-4 if with_cov else None
    return Keyframe(
        key=(1, seq),
        stamp_ns=stamp_ns,
        T_odom_body=T,
        T_body_lidar=np.eye(4, dtype=np.float64),
        points_lidar=pts,
        covariance_6x6=cov,
    )


class AsyncMapWorkerTests(unittest.TestCase):
    """验证无阻塞异步地图入库、LVFT 共享内存有效标志及快速退出。"""

    def test_slam_backend_without_bridge_populates_covariance_valid_pose_health(self):
        cfg = BackendConfig(planar_ba_enabled=False)
        backend = SlamBackend(cfg, map_bridge=None, frame_id="map")
        kf = _make_keyframe(1, 10_000_000_000, _planar_room_points(), with_cov=True)
        ev = backend.ingest(kf)
        self.assertNotIn("error", ev)
        self.assertIsNotNone(backend.pose_health)
        self.assertTrue(backend.pose_health.covariance_valid)
        self.assertTrue(ev["pose_health"]["covariance_valid"])

    def test_async_worker_publishes_healthy_lvft_and_refreshes_heartbeat_and_closes_fast(self):
        cfg = BackendConfig(planar_ba_enabled=False)
        pts = _planar_room_points(200)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vm_dir = root / "verified_map"
            shm_path = root / "live_frontend_features.shm"
            core = VerifiedMapCore(
                "test_map",
                "sess_async",
                storage_dir=vm_dir,
                frame_id="map",
                clock_id="sensor",
                storage_mode="async_pack",
                config=LifecycleConfig(verify_hits=2, verify_span_ns=200_000_000, verify_odds=1.5),
            )
            bridge = MapCoreBridge.with_available_layout(core, core)
            backend = SlamBackend(cfg, map_bridge=None, frame_id="map")
            worker = AsyncVerifiedMapWorker(
                bridge,
                config=cfg,
                frontend_features_shm=shm_path,
                ray_voxel_m=0.20,
                max_rays=512,
                heartbeat_period_ns=150_000_000,
            )
            try:
                base_ns = 20_000_000_000
                t_enq = time.perf_counter()
                for seq in range(1, 4):
                    kf = _make_keyframe(seq, base_ns + seq * 350_000_000, pts, with_cov=True)
                    ev = backend.ingest(kf)
                    self.assertNotIn("error", ev)
                    worker.enqueue_keyframe(
                        kf,
                        backend.map.poses,
                        backend.T_world_odom,
                        backend.pose_health,
                        kf.stamp_ns,
                    )
                self.assertLess(time.perf_counter() - t_enq, 1.0)

                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    st = worker.status()
                    if st["processed"] >= 3:
                        break
                    time.sleep(0.02)
                st = worker.status()
                self.assertEqual(st["processed"], 3)
                self.assertIsNone(st["last_error"])

                reader = LiveFrontendFeaturesShm(shm_path, readonly=True)
                self.addCleanup(reader.close)
                snap1 = reader.read_latest()
                self.assertIsNotNone(snap1)
                self.assertEqual(snap1["health_flags"], HEALTH_COVARIANCE_VALID)
                self.assertGreater(len(snap1["surfaces"]), 0)

                # 在 pose_health 有效期内推送更高频里程计时间戳，核验 LVFT 心跳保鲜。
                hb_ns = int(snap1["as_of_ns"]) + 250_000_000
                worker.update_runtime_state(
                    T_world_odom=backend.T_world_odom,
                    pose_health=backend.pose_health,
                    odom_stamp_ns=hb_ns,
                    odom_pose_raw=np.eye(4),
                )
                deadline_hb = time.monotonic() + 3.0
                snap2 = None
                while time.monotonic() < deadline_hb:
                    cand = reader.read_latest()
                    if cand is not None and cand["generation"] > snap1["generation"]:
                        snap2 = cand
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(snap2)
                self.assertEqual(snap2["as_of_ns"], hb_ns)
                self.assertEqual(snap2["health_flags"], HEALTH_COVARIANCE_VALID)
            finally:
                t_close = time.perf_counter()
                worker.close(timeout_s=5.0)
                self.assertLess(time.perf_counter() - t_close, 3.0)

    def test_async_worker_marks_degraded_vio_only_when_pose_health_is_lost(self):
        """仅当位姿健康处于 lost（needs_active_loop）时才置位 HEALTH_DEGRADED_VIO。"""
        cfg = BackendConfig(planar_ba_enabled=False)
        pts = _planar_room_points(200)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vm_dir = root / "verified_map"
            shm_path = root / "live_frontend_features.shm"
            core = VerifiedMapCore(
                "test_map",
                "sess_lost",
                storage_dir=vm_dir,
                frame_id="map",
                clock_id="sensor",
                storage_mode="async_pack",
                config=LifecycleConfig(verify_hits=2, verify_span_ns=200_000_000, verify_odds=1.5),
            )
            bridge = MapCoreBridge.with_available_layout(core, core)
            backend = SlamBackend(cfg, map_bridge=None, frame_id="map")
            worker = AsyncVerifiedMapWorker(
                bridge,
                config=cfg,
                frontend_features_shm=shm_path,
                ray_voxel_m=0.20,
                max_rays=512,
                heartbeat_period_ns=150_000_000,
            )
            try:
                base_ns = 30_000_000_000
                kf = _make_keyframe(1, base_ns, pts, with_cov=True)
                ev = backend.ingest(kf)
                self.assertNotIn("error", ev)
                lost_health = PoseHealth(
                    stamp_ns=base_ns,
                    available_ns=base_ns,
                    valid_until_ns=base_ns + 500_000_000,
                    epoch=1,
                    pose_revision=1,
                    frame_id="map",
                    T_world_body=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
                    tracking_status_after_aid="lost",
                )
                worker.enqueue_keyframe(
                    kf,
                    backend.map.poses,
                    backend.T_world_odom,
                    lost_health,
                    kf.stamp_ns,
                )
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if worker.status()["processed"] >= 1:
                        break
                    time.sleep(0.02)
                self.assertEqual(worker.status()["processed"], 1)
                reader = LiveFrontendFeaturesShm(shm_path, readonly=True)
                self.addCleanup(reader.close)
                snap = reader.read_latest()
                self.assertIsNotNone(snap)
                self.assertTrue(bool(snap["health_flags"] & HEALTH_DEGRADED_VIO))
            finally:
                worker.close(timeout_s=5.0)

    def test_heartbeat_clamps_effective_ns_to_pose_health_valid_until_ns(self):
        """里程计时间戳超过 valid_until_ns 时，LVFT 心跳应诚实钳位到 valid_until_ns 且保持健康位。"""
        cfg = BackendConfig(planar_ba_enabled=False)
        pts = _planar_room_points(200)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vm_dir = root / "verified_map"
            shm_path = root / "live_frontend_features.shm"
            core = VerifiedMapCore(
                "test_map",
                "sess_clamp",
                storage_dir=vm_dir,
                frame_id="map",
                clock_id="sensor",
                storage_mode="async_pack",
                config=LifecycleConfig(verify_hits=2, verify_span_ns=200_000_000, verify_odds=1.5),
            )
            bridge = MapCoreBridge.with_available_layout(core, core)
            backend = SlamBackend(cfg, map_bridge=None, frame_id="map")
            worker = AsyncVerifiedMapWorker(
                bridge,
                config=cfg,
                frontend_features_shm=shm_path,
                ray_voxel_m=0.20,
                max_rays=512,
                heartbeat_period_ns=150_000_000,
            )
            try:
                base_ns = 40_000_000_000
                kf = _make_keyframe(1, base_ns, pts, with_cov=True)
                ev = backend.ingest(kf)
                self.assertNotIn("error", ev)
                valid_until = base_ns + 500_000_000
                bounded_health = PoseHealth(
                    stamp_ns=base_ns,
                    available_ns=base_ns,
                    valid_until_ns=valid_until,
                    epoch=1,
                    pose_revision=1,
                    frame_id="map",
                    T_world_body=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
                    covariance_6x6=tuple((np.eye(6) * 1e-4).reshape(-1).tolist()),
                    covariance_valid=True,
                )
                worker.enqueue_keyframe(
                    kf,
                    backend.map.poses,
                    backend.T_world_odom,
                    bounded_health,
                    kf.stamp_ns,
                )
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if worker.status()["processed"] >= 1:
                        break
                    time.sleep(0.02)
                reader = LiveFrontendFeaturesShm(shm_path, readonly=True)
                self.addCleanup(reader.close)
                snap1 = reader.read_latest()
                self.assertIsNotNone(snap1)

                # 推送超出 valid_until_ns 的新里程计时间戳，验证写入被钳位至 valid_until。
                worker.update_runtime_state(
                    T_world_odom=backend.T_world_odom,
                    pose_health=bounded_health,
                    odom_stamp_ns=valid_until + 400_000_000,
                    odom_pose_raw=np.eye(4),
                )
                deadline_hb = time.monotonic() + 3.0
                snap2 = None
                while time.monotonic() < deadline_hb:
                    cand = reader.read_latest()
                    if cand is not None and cand["generation"] > snap1["generation"]:
                        snap2 = cand
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(snap2)
                self.assertEqual(snap2["as_of_ns"], valid_until)
                self.assertEqual(snap2["health_flags"], HEALTH_COVARIANCE_VALID)
            finally:
                worker.close(timeout_s=5.0)

    def test_process_verified_map_worker_publishes_lvft_and_closes_fast(self):
        """子进程工作器应在独立 GIL 中完成关键帧入库、发布健康 LVFT 并在 5 秒内平滑退出。"""
        cfg = BackendConfig(planar_ba_enabled=False)
        pts = _planar_room_points(200)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vm_dir = root / "verified_map"
            shm_path = root / "live_frontend_features.shm"
            backend = SlamBackend(cfg, map_bridge=None, frame_id="map")
            worker = ProcessVerifiedMapWorker(
                verified_map_dir=vm_dir,
                map_id="test_proc_map",
                session_id="sess_proc",
                world_frame="map",
                config=cfg,
                frontend_features_shm=shm_path,
                ray_voxel_m=0.20,
                max_rays=512,
                heartbeat_period_ns=150_000_000,
            )
            try:
                base_ns = 50_000_000_000
                for seq in range(1, 4):
                    kf = _make_keyframe(seq, base_ns + seq * 350_000_000, pts, with_cov=True)
                    ev = backend.ingest(kf)
                    self.assertNotIn("error", ev)
                    worker.enqueue_keyframe(
                        kf,
                        backend.map.poses,
                        backend.T_world_odom,
                        backend.pose_health,
                        kf.stamp_ns,
                    )

                deadline = time.monotonic() + 15.0
                st = worker.status()
                while time.monotonic() < deadline:
                    st = worker.status()
                    if st["processed"] >= 3:
                        break
                    time.sleep(0.05)
                self.assertEqual(st["processed"], 3)
                self.assertIsNone(st["last_error"])

                reader = LiveFrontendFeaturesShm(shm_path, readonly=True)
                self.addCleanup(reader.close)
                snap = reader.read_latest()
                self.assertIsNotNone(snap)
                self.assertEqual(snap["health_flags"], HEALTH_COVARIANCE_VALID)
                self.assertGreater(len(snap["surfaces"]), 0)

                worker.flush_final_poses(backend.map.poses, backend.T_world_odom, backend.pose_health)
            finally:
                t_close = time.perf_counter()
                worker.close(timeout_s=5.0)
                self.assertLess(time.perf_counter() - t_close, 5.0)
