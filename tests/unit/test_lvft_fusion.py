"""使用 Python 发布 LVFT，调用实际前端 C++ 代码核对同帧约束与动态掩码。"""

from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.async_map_worker import AsyncVerifiedMapWorker
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge
from embodied_navigation.localization_mapping.verified_map import VerifiedMapCore
from embodied_navigation.localization_mapping.verified_map.lifecycle import LifecycleConfig
from embodied_navigation.localization_mapping.verified_map.live_shm import (
    HEALTH_COVARIANCE_VALID,
    LiveFrontendFeaturesShm,
)
from embodied_navigation.project import project_root


class LiveSurfaceFusionTests(unittest.TestCase):
    def test_odom_factors_and_moving_world_boxes(self):
        mapping = project_root() / "src/embodied_navigation/localization_mapping"
        core = mapping / "live_frontend/live_frontend_core"
        eigen = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "lvft_fusion"
            shm = Path(work) / "live_frontend_features.shm"
            subprocess.run([
                "c++", "-std=c++17", "-O2", *eigen, "-I", mapping / "live_map_shm",
                "-I", core / "include/fast_livo2_core/core", core / "src/live_surface_frame.cpp",
                Path(__file__).with_suffix(".cpp"), "-o", exe,
            ], check=True)
            writer = LiveFrontendFeaturesShm(shm)
            try:
                writer.write_slot(
                    pose_revision=7, as_of_ns=1_000_000_000,
                    T_world_odom=((0, -1, 0, 10), (1, 0, 0, 20), (0, 0, 1, 1), (0, 0, 0, 1)),
                    center_xyz=(10, 20, 1), radius_m=10, health_flags=HEALTH_COVARIANCE_VALID,
                    surfaces=[dict(
                        physical_group_id="wall", center_W=(8, 21, 1.5), normal_W=(2, 0, 0),
                        offset_W=-16, static_prior=.8, support_bounds_W=((8, 20, 1), (8, 22, 2)),
                        plane_cov=[0, 0, 0, 0, 0, 0, 0, 0, .002],
                    )],
                    dynamic_boxes=[dict(
                        bounds_min=(7.8, 20.9, 1), bounds_max=(8.2, 21.1, 2),
                        vel_xyz=(0, 1.5, 0), valid_until_ns=1_500_000_000,
                    )],
                )
                subprocess.run([exe, shm], check=True)
            finally:
                writer.close()

    def test_extra_dynamic_boxes_world_projection_via_async_worker(self):
        """校验后端机体系动态簇通过 AsyncVerifiedMapWorker 精确变换到世界系并写入 LVFT SHM。"""
        cfg = BackendConfig(planar_ba_enabled=False, dynamic_filter_enabled=True)
        rng = np.random.default_rng(7)
        xs = rng.uniform(-3.0, 3.0, size=120)
        ys = rng.uniform(-3.0, 3.0, size=120)
        pts = np.column_stack([xs, ys, np.zeros_like(xs)])

        T_world_odom = np.array(
            [
                [0.0, -1.0, 0.0, 10.0],
                [1.0, 0.0, 0.0, 20.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        T_odom_body = np.eye(4, dtype=np.float64)
        T_odom_body[:3, 3] = np.array([2.0, 0.0, 0.0], dtype=np.float64)
        # 机体系包围盒 x in [1,2], y in [-0.5,0.5], z in [0,1] -> odom x in [3,4], y in [-0.5,0.5]
        # 经 T_world_odom (逆时针 90° + (10,20,1)) 后应在 world x in [9.5,10.5], y in [23,24], z in [1,2]（水平与顶部外扩 0.12m、底部贴地 0.02m）。
        body_box = np.array([[1.0, -0.5, 0.0], [2.0, 0.5, 1.0]], dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm_path = root / "lvft_dyn.shm"
            core = VerifiedMapCore(
                "test_dyn",
                "sess_dyn",
                storage_dir=root / "vm",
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
                max_rays=256,
            )
            try:
                kf = Keyframe(
                    key=(0, 1),
                    stamp_ns=5_000_000_000,
                    T_odom_body=T_odom_body,
                    T_body_lidar=np.eye(4, dtype=np.float64),
                    points_lidar=pts,
                )
                world_poses = {(0, 1): T_world_odom @ T_odom_body}
                worker.enqueue_keyframe(
                    kf,
                    world_poses,
                    T_world_odom,
                    backend.pose_health,
                    kf.stamp_ns,
                    dynamic_clusters_body=(body_box,),
                )
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if worker.status()["processed"] >= 1:
                        break
                    time.sleep(0.02)
                st = worker.status()
                self.assertEqual(st["last_dynamic_boxes"], 1)
                self.assertGreaterEqual(st["dynamic_boxes_published"], 1)

                reader = LiveFrontendFeaturesShm(shm_path, readonly=True)
                self.addCleanup(reader.close)
                snap = reader.read_latest()
                self.assertIsNotNone(snap)
                self.assertEqual(len(snap["dynamic_boxes"]), 1)
                dbox = snap["dynamic_boxes"][0]
                np.testing.assert_allclose(dbox["bounds_min"], [9.38, 22.88, 0.98], atol=1e-6)
                np.testing.assert_allclose(dbox["bounds_max"], [10.62, 24.12, 2.12], atol=1e-6)
            finally:
                worker.close(timeout_s=5.0)

    def test_odom_clusters_avoid_pitched_body_downward_bloat(self):
        theta = np.radians(28.8)
        c, s = float(np.cos(theta)), float(np.sin(theta))
        T_world_odom = np.eye(4, dtype=np.float64)
        # 模拟 M3DGR 28.8° 俯仰机身外参，验证使用 odom 系动态簇时无 0.25m 垂向角点外扩挖洞。
        T_odom_body = np.array(
            [
                [c, 0.0, s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-s, 0.0, c, 0.5],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        odom_box = np.array([[2.0, -0.3, 0.05], [2.6, 0.3, 1.75]], dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm_path = root / "lvft_odom.shm"
            core = VerifiedMapCore(
                "test_odom",
                "sess_odom",
                storage_dir=root / "vm",
                frame_id="map",
                clock_id="sensor",
                storage_mode="async_pack",
                config=LifecycleConfig(),
            )
            bridge = MapCoreBridge.with_available_layout(core, core)
            cfg = BackendConfig()
            backend = SlamBackend(cfg, map_bridge=None, frame_id="map")
            worker = AsyncVerifiedMapWorker(
                bridge, config=cfg, frontend_features_shm=shm_path, ray_voxel_m=0.20, max_rays=128
            )
            try:
                kf = Keyframe(
                    key=(0, 1), stamp_ns=2_000_000_000, T_odom_body=T_odom_body,
                    T_body_lidar=np.eye(4, dtype=np.float64),
                    points_lidar=np.array([[2.0, 0.0, 0.5], [2.1, 0.5, 0.5]], dtype=np.float64),
                )
                worker.enqueue_keyframe(
                    kf, {(0, 1): T_odom_body}, T_world_odom, backend.pose_health, kf.stamp_ns,
                    dynamic_clusters_odom=(odom_box,),
                )
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and worker.status()["processed"] < 1:
                    time.sleep(0.02)
                reader = LiveFrontendFeaturesShm(shm_path, readonly=True)
                self.addCleanup(reader.close)
                snap = reader.read_latest()
                self.assertIsNotNone(snap)
                self.assertEqual(len(snap["dynamic_boxes"]), 1)
                dbox = snap["dynamic_boxes"][0]
                np.testing.assert_allclose(dbox["bounds_min"], [1.88, -0.42, 0.03], atol=1e-6)
                np.testing.assert_allclose(dbox["bounds_max"], [2.72, 0.42, 1.87], atol=1e-6)
            finally:
                worker.close(timeout_s=5.0)
