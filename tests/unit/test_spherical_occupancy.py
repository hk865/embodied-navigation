"""Wave 2A 路线重构（四态球面深度图与 OctoMap/FixedFreeSpace 对照）确定性单测。"""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import (
    DynamicTrackerConfig,
    MidtermDynamicTracker,
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    SurfaceElement,
    SurfaceLifecycleState,
    VisualPatchRef,
    sensor_profile_preset,
)


def _pose(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = (x, y, z)
    return T


def _make_wall_points(x_dist: float, y_lo: float, y_hi: float, z_lo: float, z_hi: float, ny: int = 80, nz: int = 24) -> np.ndarray:
    ys = np.linspace(y_lo, y_hi, ny)
    zs = np.linspace(z_lo, z_hi, nz)
    yy, zz = np.meshgrid(ys, zs, indexing="xy")
    xx = np.full_like(yy, x_dist)
    return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel())).astype(np.float32)


def _make_frame(frame_id: int, stamp_ns: int, pts_l: np.ndarray, x: float = 0.0) -> RawRayFrame:
    return RawRayFrame(
        frame_id=frame_id,
        stamp_ns=stamp_ns,
        submap_id="s0",
        T_odom_body=_pose(x, 0.0, 0.0),
        T_body_lidar=np.eye(4, dtype=np.float64),
        points_lidar=pts_l,
        ray_origins_lidar=np.zeros(3, dtype=np.float32),
    )


class TestSphericalOccupancy(unittest.TestCase):
    """覆盖四态去重、冻结清退、视觉失效、3x3 保护边缘、跨帧拆分、斜坡与基线对照。"""

    def test_01_single_frame_zero_eviction_and_occluded_zero_vote(self) -> None:
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        surf = SurfaceElement(
            surface_id=1, submap_id="s0", center=np.array([10.0, 0.0, 0.0]),
            normal=np.array([-1.0, 0.0, 0.0]), radius=0.4, covariance=np.eye(3) * 0.01,
            point_count=50, frozen=True, first_hit_ns=0, last_hit_ns=0, hit_count=5,
        )
        ms.upsert_surface(surf)
        prof = sensor_profile_preset("os1_32")
        engine = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof))

        # 第 1 帧直接穿空到 16m，强制逐帧去重后绝不能首帧误清退。
        far_wall = _make_wall_points(16.0, -3.0, 3.0, -2.0, 2.0)
        res0 = engine.process_frame(_make_frame(0, 100_000_000, far_wall))
        self.assertEqual(res0.evicted_surface_ids, ())
        st = engine.get_surface_temporal(1)
        assert st is not None
        self.assertEqual(st.free_frames, 1)
        self.assertEqual(st.free_streak, 1)
        self.assertEqual(engine.get_surface_state(1), SurfaceLifecycleState.ACTIVE)

        # 第 2 帧近处遮挡墙在 4m，应记 OCCLUDED 且绝不增加 free_frames 或清零 hit。
        near_wall = _make_wall_points(4.0, -3.0, 3.0, -2.0, 2.0)
        res1 = engine.process_frame(_make_frame(1, 200_000_000, near_wall))
        self.assertEqual(res1.evicted_surface_ids, ())
        st = engine.get_surface_temporal(1)
        assert st is not None
        self.assertEqual(st.free_frames, 1)
        self.assertEqual(st.occluded_frames, 1)

    def test_02_frozen_ghost_eviction_visual_invalidation_and_hot_swap(self) -> None:
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        surf = SurfaceElement(
            surface_id=7, submap_id="s0", center=np.array([8.0, 0.0, 0.0]),
            normal=np.array([-1.0, 0.0, 0.0]), radius=0.5, covariance=np.eye(3) * 0.01,
            point_count=80, frozen=True, first_hit_ns=0, last_hit_ns=50_000_000, hit_count=10,
        )
        ms.upsert_surface(surf)
        ms.bind_visual_patch(VisualPatchRef(101, 7, "s0", 0, np.array([8.0, 0.0, 0.0])))
        prof = sensor_profile_preset("os1_32")
        engine = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof, retire_free_streak=4, retire_min_span_ns=300_000_000))

        far_wall = _make_wall_points(15.0, -4.0, 4.0, -2.5, 2.5)
        evicted_total: list[int] = []
        inv_vis_total: list[int] = []
        for i in range(4):
            res = engine.process_frame(_make_frame(i, (i + 1) * 100_000_000, far_wall))
            evicted_total.extend(res.evicted_surface_ids)
            inv_vis_total.extend(res.invalidated_visual_ids)
            if i < 3:
                self.assertEqual(res.evicted_surface_ids, ())
        self.assertEqual(evicted_total, [7])
        self.assertEqual(inv_vis_total, [101])
        self.assertFalse(ms.get_surface(7).active)
        self.assertFalse(ms.get_visual_patch(101).valid)

        t0 = time.perf_counter()
        patch = ms.hot_buffer.consume()
        swap_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(patch)
        self.assertLess(swap_ms, 1.0)
        self.assertIn(7, patch.retired_surface_ids)
        self.assertIn(101, patch.invalidated_visual_ids)

    def test_03_forward_free_space_catches_moving_object_and_protects_static_wall(self) -> None:
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        prof = sensor_profile_preset("os1_32")
        engine = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof, min_free_votes=2, min_dynamic_neighbors_5x5=3))
        bg = _make_wall_points(16.0, -6.0, 6.0, -1.5, 3.0, ny=160, nz=36)
        fx, fy = np.meshgrid(np.linspace(1.5, 16.0, 50), np.linspace(-6.0, 6.0, 40), indexing="xy")
        floor = np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, -1.5))).astype(np.float32)
        static_scene = np.vstack([bg, floor])

        # 前 4 帧建立有视差静态背景深度图（含真实地面防止物体底边被当成地面）。
        for i in range(4):
            x_ego = i * 0.35
            engine.process_frame(_make_frame(i, i * 260_000_000, static_scene - np.array([x_ego, 0.0, 0.0], dtype=np.float32), x=x_ego))

        # 第 5 帧在 8m 处突现一台移动车身（前有空气、后有 16m 墙），应被拦截为动态且背景墙零误删。
        x_ego = 1.4
        bg_now = static_scene - np.array([x_ego, 0.0, 0.0], dtype=np.float32)
        obj = _make_wall_points(8.0 - x_ego, -0.6, 0.6, -0.5, 1.0, ny=24, nz=16)
        pts_now = np.vstack([bg_now, obj])
        res = engine.process_frame(_make_frame(4, 4 * 260_000_000, pts_now, x=x_ego))
        n_bg = bg_now.shape[0]
        static_fp = int(np.sum(res.dynamic_mask[:n_bg]))
        dyn_tp = int(np.sum(res.dynamic_mask[n_bg:]))
        self.assertEqual(static_fp, 0)
        self.assertGreater(dyn_tp / float(obj.shape[0]), 0.90)

    def test_04_mixed_surface_cross_frame_split_preserves_wall(self) -> None:
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        surf = SurfaceElement(
            surface_id=20, submap_id="s0", center=np.array([8.0, 0.0, 0.0]),
            normal=np.array([-1.0, 0.0, 0.0]), radius=0.8, covariance=np.eye(3) * 0.01,
            point_count=100, frozen=True, first_hit_ns=0, last_hit_ns=0, hit_count=0,
        )
        ms.upsert_surface(surf)
        ms.bind_visual_patch(VisualPatchRef(202, 20, "s0", 0, np.array([8.0, 0.0, 0.0])))
        prof = sensor_profile_preset("os1_32")
        engine = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof, mixed_min_hit_frames=3, mixed_min_free_frames=3, retire_min_span_ns=300_000_000, mixed_split_min_sep_m=0.12))

        # 3 帧命中靠近 (8.0, 0.0, 0.0)，随后面元中心挪到空域，形成跨帧命中质心与穿空质心分离。
        hit_wall = _make_wall_points(8.0, -3.0, 3.0, -2.0, 2.0)
        for i in range(3):
            engine.process_frame(_make_frame(i, (i + 1) * 100_000_000, hit_wall))
        # 模拟静态墙仍在 y=-0.4（更新命中质心后将穿空质心置在 y=+0.4）。
        st = engine.get_surface_temporal(20)
        assert st is not None
        st.hit_centroid_sum = np.array([8.0, -0.4, 0.0]) * 3.0
        st.hit_centroid_frames = 3
        far_wall = _make_wall_points(15.0, -3.0, 3.0, -2.0, 2.0)
        split_seen = False
        for i in range(3, 8):
            res = engine.process_frame(_make_frame(i, (i + 1) * 100_000_000, far_wall))
            if 20 in res.split_surface_ids:
                split_seen = True
        self.assertTrue(split_seen)
        self.assertTrue(ms.get_surface(20).active)
        self.assertTrue(ms.get_visual_patch(202).valid)

    def test_05_slope_20deg_support_protection_zero_swallowed(self) -> None:
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        prof = sensor_profile_preset("os1_32")
        engine = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof))
        xs, ys = np.meshgrid(np.linspace(2.0, 12.0, 60), np.linspace(-3.0, 3.0, 40), indexing="xy")
        zs = -1.0 + xs * np.tan(np.radians(20.0))
        slope = np.column_stack((xs.ravel(), ys.ravel(), zs.ravel())).astype(np.float32)
        res = engine.process_frame(_make_frame(0, 100_000_000, slope))
        self.assertGreater(float(np.mean(res.support_mask)), 0.90)
        self.assertEqual(int(np.sum(res.dynamic_mask & res.support_mask)), 0)

    def test_06_readonly_tracker_displacement_and_ego_compensation(self) -> None:
        """验证 Stage 4 默认只读、累计位移硬准入与 T_curr_prev 自车运动补偿契约。"""
        cfg_default = DynamicTrackerConfig()
        self.assertTrue(cfg_default.read_only)
        self.assertEqual(cfg_default.confirm_hits, 3)
        self.assertAlmostEqual(cfg_default.min_cumulative_disp_m, 0.35)

        # 1. 只读模式下 predict_prior_mask 恒全 False，接入引擎后 dynamic_mask 与无 tracker 逐点一致。
        ms_a, ms_b = MidtermSpatialMap(voxel_size=0.5), MidtermSpatialMap(voxel_size=0.5)
        ms_a.register_submap("s0")
        ms_b.register_submap("s0")
        prof = sensor_profile_preset("os1_32")
        eng_a = SphericalOccupancyEngine(ms_a, SphericalOccupancyConfig(profile=prof, allow_tracker_prior_override=True))
        eng_b = SphericalOccupancyEngine(ms_b, SphericalOccupancyConfig(profile=prof, allow_tracker_prior_override=True))
        ro_tracker = MidtermDynamicTracker(DynamicTrackerConfig(enabled=True, read_only=True))
        bg = _make_wall_points(16.0, -6.0, 6.0, -1.5, 3.0, ny=120, nz=28)
        obj0 = _make_wall_points(8.0, -0.5, 0.5, -0.5, 1.0, ny=16, nz=12)
        for i in range(6):
            pts = np.vstack([bg, obj0 + np.array([0.0, 0.15 * i, 0.0], dtype=np.float32)]) if i >= 2 else bg
            ra = eng_a.process_frame(_make_frame(i, i * 260_000_000, pts), tracker=None)
            rb = eng_b.process_frame(_make_frame(i, i * 260_000_000, pts), tracker=ro_tracker)
            self.assertTrue(np.array_equal(ra.dynamic_mask, rb.dynamic_mask))
            self.assertFalse(np.any(ro_tracker.predict_prior_mask(pts.astype(np.float64), i * 260_000_000)))

        # 2. 静止抖动簇（位移 < 0.35 m）即使命中 >= 3 帧也不得 confirm。
        jitter_tracker = MidtermDynamicTracker(DynamicTrackerConfig())
        blob = _make_wall_points(5.0, -0.3, 0.3, 0.0, 1.0, ny=6, nz=6).astype(np.float64)
        dyn_all = np.ones(blob.shape[0], dtype=bool)
        sup_none = np.zeros(blob.shape[0], dtype=bool)
        for k in range(5):
            snaps = jitter_tracker.update(blob + np.array([0.03 * (k % 2), 0.0, 0.0]), dyn_all, sup_none, k * 100_000_000)
            self.assertEqual(snaps, ())

        # 3. 随车局部系下传入 T_curr_prev 补偿自车运动，运动簇满足 hits>=3 且 disp>=0.35m 后确认且 ID 稳定。
        comp_tracker = MidtermDynamicTracker(DynamicTrackerConfig())
        world_pos = np.array([6.0, 0.0, 0.5])
        world_vel = np.array([0.0, 1.5, 0.0])  # 每 0.1s 沿 +y 运动 0.15m，第 4 帧(hits=4)累计 0.45m
        ego_prev = np.eye(4, dtype=np.float64)
        ids_seen: list[int] = []
        last_vel = None
        for k in range(6):
            ego_curr = np.eye(4, dtype=np.float64)
            ego_curr[0, 3] = 0.5 * k
            T_curr_prev = np.linalg.inv(ego_curr) @ ego_prev
            c_world = world_pos + world_vel * (0.1 * k)
            local_blob = (blob - blob.mean(axis=0)) + c_world - ego_curr[:3, 3]
            snaps = comp_tracker.update(
                local_blob, dyn_all, sup_none, k * 100_000_000,
                T_curr_prev=(T_curr_prev if k > 0 else None),
            )
            if k < 3:
                self.assertEqual(snaps, ())
            else:
                self.assertEqual(len(snaps), 1)
                ids_seen.append(snaps[0].track_id)
                last_vel = np.array(snaps[0].velocity_odom)
            ego_prev = ego_curr
        self.assertEqual(len(set(ids_seen)), 1)
        assert last_vel is not None
        self.assertLess(float(np.linalg.norm(last_vel - world_vel)), 0.5)

    def test_07_cpp17_spherical_core_parity_with_python(self) -> None:
        """真实 g++ -O3 -std=c++17 编译共享核并验证与 Python 逐点掩码与清退结果一致。"""
        if shutil.which("g++") is None:
            self.skipTest("缺少 g++")
        cpp_src = (
            Path(__file__).resolve().parents[2]
            / "src" / "embodied_navigation" / "localization_mapping"
            / "midterm_map" / "_cpp" / "spherical_occupancy_c_api.cpp"
        )
        with tempfile.TemporaryDirectory() as td:
            so_path = Path(td) / "libspherical_occ.so"
            subprocess.run(
                ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra", str(cpp_src), "-o", str(so_path)],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))

            class _CSurface(ctypes.Structure):
                _fields_ = [
                    ("surface_id", ctypes.c_int64),
                    ("cx", ctypes.c_double), ("cy", ctypes.c_double), ("cz", ctypes.c_double),
                    ("nx", ctypes.c_double), ("ny", ctypes.c_double), ("nz", ctypes.c_double),
                    ("radius", ctypes.c_double),
                    ("hit_count", ctypes.c_int),
                    ("last_hit_ns", ctypes.c_int64),
                    ("frozen", ctypes.c_bool),
                ]

            lib.midterm_occ_create.argtypes = [ctypes.c_int]
            lib.midterm_occ_create.restype = ctypes.c_void_p
            lib.midterm_occ_destroy.argtypes = [ctypes.c_void_p]
            lib.midterm_occ_estimate_support_with_height.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
            ]
            lib.midterm_occ_process_frame_with_height.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(_CSurface), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.midterm_occ_process_frame_with_height.restype = ctypes.c_int

            handle = lib.midterm_occ_create(1)  # os1_32
            try:
                ms = MidtermSpatialMap(voxel_size=0.5)
                ms.register_submap("s0")
                surf = SurfaceElement(
                    surface_id=7, submap_id="s0", center=np.array([8.0, 0.0, 0.0]),
                    normal=np.array([-1.0, 0.0, 0.0]), radius=0.5, covariance=np.eye(3) * 0.01,
                    point_count=80, frozen=True, first_hit_ns=0, last_hit_ns=50_000_000, hit_count=10,
                )
                ms.upsert_surface(surf)
                prof = sensor_profile_preset("os1_32")
                eng = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof))

                bg = _make_wall_points(16.0, -6.0, 6.0, -1.5, 3.0, ny=160, nz=36)
                fx, fy = np.meshgrid(np.linspace(1.5, 16.0, 50), np.linspace(-6.0, 6.0, 40), indexing="xy")
                floor = np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, -1.5))).astype(np.float32)
                scene = np.vstack([bg, floor])
                c_surf = (_CSurface * 1)(_CSurface(7, 8.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.5, 10, 50_000_000, True))
                for i in range(5):
                    x_ego = i * 0.35
                    stamp = (i + 1) * 260_000_000
                    pts_l = (scene - np.array([x_ego, 0.0, 0.0], dtype=np.float32)).copy()
                    if i == 4:
                        obj = _make_wall_points(8.0 - x_ego, -0.6, 0.6, -0.5, 1.0, ny=24, nz=16)
                        pts_l = np.vstack([pts_l, obj])
                    pts_l = np.ascontiguousarray(pts_l, dtype=np.float32)
                    was_active = bool(ms.get_surface(7).active)
                    res_py = eng.process_frame(_make_frame(i, stamp, pts_l, x=x_ego))
                    pts_w = np.ascontiguousarray(pts_l.astype(np.float64) + np.array([x_ego, 0.0, 0.0]))
                    sup_cc = np.zeros(pts_l.shape[0], dtype=np.uint8)
                    sup_h_cc = np.zeros(pts_l.shape[0], dtype=np.float64)
                    lib.midterm_occ_estimate_support_with_height(
                        pts_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        pts_w.shape[0], prof.support_cell_size, 35.0, 0.12,
                        sup_cc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        sup_h_cc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                    sup_parity = float(np.mean((sup_cc > 0) == res_py.support_mask))
                    self.assertGreaterEqual(sup_parity, 0.999)
                    R_c = np.ascontiguousarray(np.eye(3, dtype=np.float64))
                    t_c = np.ascontiguousarray(np.array([x_ego, 0.0, 0.0], dtype=np.float64))
                    out_m = np.zeros(pts_l.shape[0], dtype=np.uint8)
                    ev_ids = (ctypes.c_int64 * 16)()
                    ev_cnt = ctypes.c_size_t(0)
                    sp_cnt = ctypes.c_size_t(0)
                    rc = lib.midterm_occ_process_frame_with_height(
                        handle, i, stamp,
                        R_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        pts_l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pts_l.shape[0],
                        sup_cc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        sup_h_cc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        c_surf if was_active else None, 1 if was_active else 0,
                        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ev_ids, 16, ctypes.byref(ev_cnt), ctypes.byref(sp_cnt),
                    )
                    self.assertEqual(rc, 0)
                    parity = float(np.mean((out_m > 0) == res_py.dynamic_mask))
                    self.assertEqual(parity, 1.0)
                    if i == 3:
                        self.assertEqual(ev_cnt.value, 1)
                        self.assertEqual(ev_ids[0], 7)
                        self.assertEqual(res_py.evicted_surface_ids, (7,))
                    elif i < 3:
                        self.assertEqual(ev_cnt.value, 0)
                        self.assertEqual(res_py.evicted_surface_ids, ())
            finally:
                lib.midterm_occ_destroy(handle)

    def test_08_exact_pixel_hit_monotonicity_support_recovery_and_mid360_profile(self) -> None:
        """验证真实单像素命中、严格早空晚实、仅向下支撑回收与 mid360 512x32 预设。"""
        m360 = sensor_profile_preset("mid360")
        self.assertEqual((m360.az_bins, m360.el_bins, m360.min_free_votes), (512, 32, 3))
        self.assertEqual((sensor_profile_preset("kitti64").az_bins, sensor_profile_preset("kitti64").el_bins), (1024, 64))
        self.assertEqual((sensor_profile_preset("os1_32").az_bins, sensor_profile_preset("os1_32").el_bins), (1024, 32))

        # 1. 构造同一 3x3 邻域内含近柱(4m)与远墙(16m)的跨区间假 HIT 场景。
        ms0, ms1 = MidtermSpatialMap(voxel_size=0.5), MidtermSpatialMap(voxel_size=0.5)
        ms0.register_submap("s0")
        ms1.register_submap("s0")
        prof = sensor_profile_preset("os1_32")
        cfg_old = SphericalOccupancyConfig(
            profile=prof, enable_exact_pixel_hit=False, enable_temporal_monotonicity=False,
            enable_downward_support_recovery=False, min_free_votes=2, min_dynamic_neighbors_5x5=1,
        )
        cfg_new = SphericalOccupancyConfig(
            profile=prof, enable_exact_pixel_hit=True, enable_temporal_monotonicity=False,
            enable_downward_support_recovery=False, min_free_votes=2, min_dynamic_neighbors_5x5=1,
        )
        e_old, e_new = SphericalOccupancyEngine(ms0, cfg_old), SphericalOccupancyEngine(ms1, cfg_new)
        far = _make_wall_points(16.0, -3.0, 3.0, -1.0, 1.0, ny=60, nz=16)
        pillar = _make_wall_points(4.0, -0.02, 0.02, -0.25, -0.05, ny=3, nz=3)
        hist_pts = np.vstack([far, pillar])
        # 前 2 帧纯远墙提供 2 票 FREE；后 2 帧在邻像素叠加 4m 近柱，制造 r_min=4m / r_max=16m 夹住 10m。
        for i in range(2):
            e_old.process_frame(_make_frame(i, i * 260_000_000, far))
            e_new.process_frame(_make_frame(i, i * 260_000_000, far))
        for i in range(2, 4):
            e_old.process_frame(_make_frame(i, i * 260_000_000, hist_pts))
            e_new.process_frame(_make_frame(i, i * 260_000_000, hist_pts))
        probe = np.array([[10.0, 0.0, 0.0]], dtype=np.float32)
        test_pts = np.vstack([hist_pts, probe])
        r_old = e_old.process_frame(_make_frame(4, 4 * 260_000_000, test_pts))
        r_new = e_new.process_frame(_make_frame(4, 4 * 260_000_000, test_pts))
        # 旧版 2F+2H -> 0.50 < 0.55 漏检；新版排除跨区间假 HIT -> 2F+0H -> 1.00 检出。
        self.assertFalse(bool(r_old.dynamic_mask[-1]))
        self.assertTrue(bool(r_new.dynamic_mask[-1]))

        # 2. 严格早空晚实：前 2 帧穿空 + 近 0.5s 内 2 帧自身重叠 HIT -> 仍可判动；若早期即 HIT -> 不降权。
        ms_m = MidtermSpatialMap(voxel_size=0.5)
        ms_m.register_submap("s0")
        e_m = SphericalOccupancyEngine(ms_m, SphericalOccupancyConfig(profile=prof, min_free_votes=2, min_dynamic_neighbors_5x5=1, enable_downward_support_recovery=False))
        obj = np.array([[8.0, 0.0, 0.5], [8.0, 0.03, 0.5], [8.0, -0.03, 0.5]], dtype=np.float32)
        bg = _make_wall_points(16.0, -4.0, 4.0, -1.5, 2.5, ny=80, nz=24)
        # t=0.0, 0.26 仅背景（2 帧早期 FREE）；t=0.52, 0.78 出现 obj（2 帧近期 HIT）。
        e_m.process_frame(_make_frame(0, 0, bg))
        e_m.process_frame(_make_frame(1, 260_000_000, bg))
        e_m.process_frame(_make_frame(2, 520_000_000, np.vstack([bg, obj])))
        e_m.process_frame(_make_frame(3, 780_000_000, np.vstack([bg, obj])))
        res_m = e_m.process_frame(_make_frame(4, 1_000_000_000, np.vstack([bg, obj])))
        # 2 / (2 + 0.25*2) = 0.8 >= 0.55，因此被严格早空晚实救回。
        self.assertTrue(np.all(res_m.dynamic_mask[-3:]))

        # 3. 仅向下支撑回收：动态种子正下方高出拟合地面 0.08m 的轮胎/脚底支撑点被吸收，地面点 0.00m 绝不被吸收。
        ms_r = MidtermSpatialMap(voxel_size=0.5)
        ms_r.register_submap("s0")
        e_r = SphericalOccupancyEngine(ms_r, SphericalOccupancyConfig(profile=prof, min_free_votes=2, min_dynamic_neighbors_5x5=1))
        fx, fy = np.meshgrid(np.linspace(1.5, 16.0, 50), np.linspace(-6.0, 6.0, 40), indexing="xy")
        floor = np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, -1.5))).astype(np.float32)
        static_scene = np.vstack([bg, floor])
        for i in range(4):
            e_r.process_frame(_make_frame(i, i * 260_000_000, static_scene))
        torso = _make_wall_points(8.0, -0.2, 0.2, -1.35, -0.7, ny=8, nz=10)
        # 支撑面容差 0.12m：z=-1.42m 距地面 z=-1.50m 为 +0.08m（在容差内且 >=0.04m），处于种子正下方。
        shoe_pt = np.array([[8.0, 0.0, -1.42]], dtype=np.float32)
        floor_pt = np.array([[8.0, 0.0, -1.50]], dtype=np.float32)
        res_r = e_r.process_frame(_make_frame(4, 4 * 260_000_000, np.vstack([static_scene, torso, shoe_pt, floor_pt])))
        self.assertTrue(bool(res_r.dynamic_mask[-2]), "种子正下方高出地面 8cm 的支撑点应被吸收")
        self.assertFalse(bool(res_r.dynamic_mask[-1]), "真实地面点 (h=0m) 绝不可被吸收")
        self.assertEqual(int(np.sum(res_r.dynamic_mask[: static_scene.shape[0]])), 0)


if __name__ == "__main__":
    unittest.main()
