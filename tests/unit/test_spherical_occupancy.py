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
    auto_calibrate_profile,
    sensor_profile_preset,
)
from embodied_navigation.localization_mapping.midterm_map.dynamic_occupancy import (
    DynamicOccupancyConfig,
    estimate_local_support_with_plane_stats,
)
from embodied_navigation.localization_mapping.midterm_map.spherical_occupancy import (
    _physical_margin,
)
from embodied_navigation.localization_mapping.midterm_map.types import DynamicCluster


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

    def test_08_unified_autocal_sigma_plane_sprt_and_cluster_voting(self) -> None:
        """验证自适应标定、sigma_plane 支撑容差、精确单像素命中、SPRT 与防粘连切簇双向投票。"""
        # 1. 自动标定覆盖 16 线/64 线全周 (el_bins<=64) 与窄视场固态雷达 (full_360=False)。
        rng = np.random.default_rng(42)

        def _synth_lidar(el_degs: np.ndarray, az_degs: np.ndarray, r: float = 12.0) -> np.ndarray:
            ee, aa = np.meshgrid(np.radians(el_degs), np.radians(az_degs), indexing="ij")
            x = r * np.cos(ee) * np.cos(aa)
            y = r * np.cos(ee) * np.sin(aa)
            z = r * np.sin(ee)
            return np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.float32)

        pts16 = _synth_lidar(np.linspace(-15.0, 15.0, 16), np.linspace(-180.0, 179.0, 180))
        p16 = auto_calibrate_profile(pts16)
        self.assertTrue(p16.full_360)
        self.assertLessEqual(p16.el_bins, 64)
        self.assertTrue(256 <= p16.az_bins <= 1024)

        pts64 = _synth_lidar(np.linspace(-25.0, 4.0, 64), np.linspace(-180.0, 179.0, 180))
        p64 = auto_calibrate_profile(pts64)
        self.assertTrue(p64.full_360)
        self.assertLessEqual(p64.el_bins, 64)

        pts_nf = _synth_lidar(np.linspace(-30.0, 30.0, 48), np.linspace(-32.0, 32.0, 64))
        pnf = auto_calibrate_profile(pts_nf)
        self.assertFalse(pnf.full_360)
        self.assertLessEqual(pnf.el_bins, 128)

        # 2. sigma_plane 自适应离地高度门限与物理掠射死区单调性。
        fx, fy = np.meshgrid(np.linspace(2.0, 8.0, 30), np.linspace(-2.0, 2.0, 20), indexing="xy")
        flat = np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, -1.5)))
        noisy = flat.copy()
        noisy[:, 2] += rng.uniform(-0.045, 0.045, size=noisy.shape[0])
        scfg = DynamicOccupancyConfig(support_cell_size=1.0, support_plane_tol_m=0.12)
        _, _, h_flat = estimate_local_support_with_plane_stats(flat, scfg, sigma_r_m=0.02, adaptive_residual_tol=True)
        _, _, h_noisy = estimate_local_support_with_plane_stats(noisy, scfg, sigma_r_m=0.02, adaptive_residual_tol=True)
        self.assertGreater(float(np.mean(h_noisy)), float(np.mean(h_flat)))

        prof = sensor_profile_preset("os1_32")
        m_near = _physical_margin(np.array([5.0]), prof, SphericalOccupancyConfig(profile=prof))[0]
        m_far = _physical_margin(np.array([25.0]), prof, SphericalOccupancyConfig(profile=prof))[0]
        self.assertGreater(m_far, m_near)

        # 3. 跨区间假 HIT 消除（近柱 4m + 远墙 16m 不得包夹 10m 目标形成假命中）。
        ms0, ms1 = MidtermSpatialMap(voxel_size=0.5), MidtermSpatialMap(voxel_size=0.5)
        ms0.register_submap("s0")
        ms1.register_submap("s0")
        e_old = SphericalOccupancyEngine(ms0, SphericalOccupancyConfig(
            profile=prof, enable_exact_pixel_hit=False, enable_sprt=False,
            enable_cluster_voting=False, min_free_votes=2, min_dynamic_neighbors_5x5=1,
        ))
        e_new = SphericalOccupancyEngine(ms1, SphericalOccupancyConfig(
            profile=prof, enable_exact_pixel_hit=True, enable_sprt=False,
            enable_cluster_voting=False, min_free_votes=2, min_dynamic_neighbors_5x5=1,
        ))
        far = _make_wall_points(16.0, -3.0, 3.0, -1.0, 1.0, ny=60, nz=16)
        pillar = _make_wall_points(4.0, -0.02, 0.02, -0.25, -0.05, ny=3, nz=3)
        hist_pts = np.vstack([far, pillar])
        for i in range(2):
            e_old.process_frame(_make_frame(i, i * 260_000_000, far))
            e_new.process_frame(_make_frame(i, i * 260_000_000, far))
        for i in range(2, 4):
            e_old.process_frame(_make_frame(i, i * 260_000_000, hist_pts))
            e_new.process_frame(_make_frame(i, i * 260_000_000, hist_pts))
        probe = np.array([[10.0, 0.0, 0.0]], dtype=np.float32)
        test_pts = np.vstack([hist_pts, probe])
        self.assertFalse(bool(e_old.process_frame(_make_frame(4, 4 * 260_000_000, test_pts)).dynamic_mask[-1]))
        self.assertTrue(bool(e_new.process_frame(_make_frame(4, 4 * 260_000_000, test_pts)).dynamic_mask[-1]))

        # 4. SPRT 静态屏障防粘连 + 整簇抬升（含鞋底/脚部，地面零误吞）+ 孤立噪点簇洗回静态。
        ms_c = MidtermSpatialMap(voxel_size=0.5)
        ms_c.register_submap("s0")
        e_c = SphericalOccupancyEngine(ms_c, SphericalOccupancyConfig(
            profile=prof, min_free_votes=3, min_dynamic_neighbors_5x5=3,
            cluster_min_points=6, cluster_min_seeds=6, cluster_promote_ratio=0.20, cluster_suppress_ratio=0.10,
        ))
        bg = _make_wall_points(16.0, -5.0, 5.0, -1.5, 2.5, ny=100, nz=28)
        fxx, fyy = np.meshgrid(np.linspace(1.5, 16.0, 50), np.linspace(-5.0, 5.0, 40), indexing="xy")
        floor = np.column_stack((fxx.ravel(), fyy.ravel(), np.full(fxx.size, -1.5))).astype(np.float32)
        # 静态墙放在 y=0.32，与移动人体 (y<=0.15) 仅隔 0.17m（小于默认体素边长 0.20m，无屏障必粘连）。
        side_wall = _make_wall_points(8.0, 0.32, 2.0, -1.4, 1.5, ny=20, nz=16)
        static_scene = np.vstack([bg, floor, side_wall])
        for i in range(4):
            e_c.process_frame(_make_frame(i, i * 260_000_000, static_scene))

        # 移动人体簇与静态墙仅隔 0.17m，含 +0.05m 脚底点（处于自适应 tol_c=0.06m 支撑面内但 >= min_obj_h=0.04m）与地面点。
        torso = _make_wall_points(8.0, -0.25, 0.15, -1.30, 0.0, ny=8, nz=12)
        shoe = np.array([[8.0, -0.05, -1.45]], dtype=np.float32)
        floor_under = np.array([[8.0, -0.05, -1.50]], dtype=np.float32)
        noise_blob = np.array([[8.0, -3.0, 0.5], [8.0, -3.02, 0.52], [8.0, -2.98, 0.48], [8.0, -3.0, 0.54]], dtype=np.float32)
        pts_now = np.vstack([static_scene, torso, shoe, floor_under, noise_blob])
        res = e_c.process_frame(_make_frame(4, 4 * 260_000_000, pts_now))
        n_sta = static_scene.shape[0]
        n_torso = torso.shape[0]
        self.assertEqual(int(np.sum(res.dynamic_mask[:n_sta])), 0, "静态墙与地面绝不可被粘连或误吞")
        self.assertGreater(float(np.mean(res.dynamic_mask[n_sta : n_sta + n_torso])), 0.75)
        self.assertTrue(bool(res.dynamic_mask[n_sta + n_torso]), "高出地面 5cm 的支撑面脚底点应随动态簇整块回收")
        self.assertFalse(bool(res.dynamic_mask[n_sta + n_torso + 1]), "真实地面点 (h=0m) 绝不可被误吞")
        self.assertEqual(int(np.sum(res.dynamic_mask[-noise_blob.shape[0] :])), 0, "少种子噪点簇应洗回静态")
        self.assertGreaterEqual(len(e_c.last_dynamic_clusters), 1)

    def test_09_cpp17_autocal_and_tracker_parity_and_readonly(self) -> None:
        """验证 C++17 auto_calibrate 与 MidtermDynamicTrackerCore 对齐 Python 且严守只读契约。"""
        if shutil.which("g++") is None:
            self.skipTest("缺少 g++")
        cpp_src = (
            Path(__file__).resolve().parents[2]
            / "src" / "embodied_navigation" / "localization_mapping"
            / "midterm_map" / "_cpp" / "spherical_occupancy_c_api.cpp"
        )
        with tempfile.TemporaryDirectory() as td:
            so_path = Path(td) / "libocc_trk.so"
            subprocess.run(
                ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra", str(cpp_src), "-o", str(so_path)],
                check=True,
            )
            lib = ctypes.CDLL(str(so_path))

            class _CTrack(ctypes.Structure):
                _fields_ = [
                    ("track_id", ctypes.c_int32),
                    ("stamp_ns", ctypes.c_int64),
                    ("center_odom", ctypes.c_double * 3),
                    ("velocity_odom", ctypes.c_double * 3),
                    ("extent_xyz", ctypes.c_double * 3),
                    ("confidence", ctypes.c_double),
                ]

            lib.midterm_occ_create_ex.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ]
            lib.midterm_occ_create_ex.restype = ctypes.c_void_p
            lib.midterm_occ_destroy.argtypes = [ctypes.c_void_p]
            lib.midterm_occ_get_profile.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
            ]
            lib.midterm_occ_process_frame_full.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(_CTrack), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.midterm_occ_process_frame_full.restype = ctypes.c_int
            lib.midterm_tracker_create.restype = ctypes.c_void_p
            lib.midterm_tracker_destroy.argtypes = [ctypes.c_void_p]
            lib.midterm_tracker_update_clusters.argtypes = [
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(_CTrack), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
            ]

            # 1. C++17 auto_calibrate 与 Python 逐字段一致。
            ee, aa = np.meshgrid(np.radians(np.linspace(-15.0, 15.0, 16)), np.radians(np.linspace(-180.0, 179.0, 180)), indexing="ij")
            pts16 = np.ascontiguousarray(
                np.column_stack((12.0 * np.cos(ee) * np.cos(aa), 12.0 * np.cos(ee) * np.sin(aa), 12.0 * np.sin(ee))).reshape(-1, 3),
                dtype=np.float32,
            )
            py_p16 = auto_calibrate_profile(pts16, max_range=30.0)
            h_occ = lib.midterm_occ_create_ex(1, 1, 0.05, 0.02, 0.002, 1)
            h_occ_ro = lib.midterm_occ_create_ex(1, 1, 0.05, 0.02, 0.002, 1)
            h_trk = lib.midterm_tracker_create()
            h_trk_ro = lib.midterm_tracker_create()
            try:
                eye = np.ascontiguousarray(np.eye(3, dtype=np.float64))
                zero = np.ascontiguousarray(np.zeros(3, dtype=np.float64))
                dm_a = np.zeros(pts16.shape[0], dtype=np.uint8)
                dm_b = np.zeros(pts16.shape[0], dtype=np.uint8)
                tb = (_CTrack * 16)()
                cc_n, tr_n = ctypes.c_size_t(0), ctypes.c_size_t(0)
                lib.midterm_occ_process_frame_full(
                    h_occ, None, 0, 100_000_000,
                    eye.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    zero.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    pts16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pts16.shape[0],
                    None, None, None, None, 0, dm_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    None, 0, None, None, ctypes.byref(cc_n), None, 0, None,
                )
                lib.midterm_occ_process_frame_full(
                    h_occ_ro, h_trk_ro, 0, 100_000_000,
                    eye.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    zero.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    pts16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pts16.shape[0],
                    None, None, None, None, 0, dm_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    None, 0, None, None, ctypes.byref(cc_n), tb, 16, ctypes.byref(tr_n),
                )
                self.assertTrue(np.array_equal(dm_a, dm_b))

                az_b, el_b, f360 = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
                emin, emax, mr, sc = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
                lib.midterm_occ_get_profile(h_occ, ctypes.byref(az_b), ctypes.byref(el_b), ctypes.byref(emin), ctypes.byref(emax), ctypes.byref(mr), ctypes.byref(sc), ctypes.byref(f360))
                self.assertEqual((az_b.value, el_b.value, bool(f360.value)), (py_p16.az_bins, py_p16.el_bins, py_p16.full_360))
                self.assertAlmostEqual(emin.value, py_p16.el_min_deg, places=4)
                self.assertAlmostEqual(emax.value, py_p16.el_max_deg, places=4)

                # 2. 相同小簇 (36 点 <= 48) 下 C++17 Tracker 与 Python 逐帧数值对齐（静止抖动不确认 + 自车补偿）。
                blob = _make_wall_points(5.0, -0.3, 0.3, 0.0, 1.0, ny=6, nz=6).astype(np.float64)
                py_jit = MidtermDynamicTracker(DynamicTrackerConfig())
                cc_jit = lib.midterm_tracker_create()
                try:
                    for k in range(5):
                        p_k = blob + np.array([0.03 * (k % 2), 0.0, 0.0])
                        c_k = np.ascontiguousarray(p_k.mean(axis=0), dtype=np.float64)
                        e_k = np.ascontiguousarray(np.maximum(p_k.max(axis=0) - p_k.min(axis=0), 0.15), dtype=np.float64)
                        sc_arr = (ctypes.c_int * 1)(36)
                        pc_arr = (ctypes.c_int * 1)(36)
                        off_arr = (ctypes.c_size_t * 2)(0, 36)
                        p_flat = np.ascontiguousarray(p_k, dtype=np.float64)
                        cl = DynamicCluster(p_k, c_k, e_k, 36, 36, np.arange(36))
                        self.assertEqual(py_jit.update_from_clusters([cl], k * 100_000_000), ())
                        lib.midterm_tracker_update_clusters(
                            cc_jit, k * 100_000_000, None, None, 1,
                            c_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            e_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            sc_arr, pc_arr, p_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            off_arr, tb, 16, ctypes.byref(tr_n),
                        )
                        self.assertEqual(tr_n.value, 0)
                finally:
                    lib.midterm_tracker_destroy(cc_jit)

                py_comp = MidtermDynamicTracker(DynamicTrackerConfig())
                world_pos = np.array([6.0, 0.0, 0.5])
                world_vel = np.array([0.0, 1.5, 0.0])
                ego_prev = np.eye(4, dtype=np.float64)
                for k in range(6):
                    ego_curr = np.eye(4, dtype=np.float64)
                    ego_curr[0, 3] = 0.5 * k
                    T_cp = np.linalg.inv(ego_curr) @ ego_prev
                    R_cp = np.ascontiguousarray(T_cp[:3, :3], dtype=np.float64)
                    t_cp = np.ascontiguousarray(T_cp[:3, 3], dtype=np.float64)
                    p_k = np.ascontiguousarray((blob - blob.mean(axis=0)) + world_pos + world_vel * (0.1 * k) - ego_curr[:3, 3], dtype=np.float64)
                    c_k = np.ascontiguousarray(p_k.mean(axis=0), dtype=np.float64)
                    e_k = np.ascontiguousarray(np.maximum(p_k.max(axis=0) - p_k.min(axis=0), 0.15), dtype=np.float64)
                    sc_arr = (ctypes.c_int * 1)(36)
                    pc_arr = (ctypes.c_int * 1)(36)
                    off_arr = (ctypes.c_size_t * 2)(0, 36)
                    cl = DynamicCluster(p_k, c_k, e_k, 36, 36, np.arange(36))
                    snaps_py = py_comp.update_from_clusters([cl], k * 100_000_000, T_curr_prev=(T_cp if k > 0 else None))
                    lib.midterm_tracker_update_clusters(
                        h_trk, k * 100_000_000,
                        R_cp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if k > 0 else None,
                        t_cp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if k > 0 else None,
                        1,
                        c_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        e_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        sc_arr, pc_arr, p_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        off_arr, tb, 16, ctypes.byref(tr_n),
                    )
                    self.assertEqual(tr_n.value, len(snaps_py))
                    if k < 3:
                        self.assertEqual(tr_n.value, 0)
                    else:
                        self.assertEqual(tr_n.value, 1)
                        cc_pos = np.array(list(tb[0].center_odom))
                        cc_vel = np.array(list(tb[0].velocity_odom))
                        self.assertLess(float(np.linalg.norm(cc_pos - np.array(snaps_py[0].center_odom))), 1e-4)
                        self.assertLess(float(np.linalg.norm(cc_vel - np.array(snaps_py[0].velocity_odom))), 1e-4)
                        self.assertLess(float(np.linalg.norm(cc_vel - world_vel)), 0.5)
                    ego_prev = ego_curr
            finally:
                lib.midterm_occ_destroy(h_occ)
                lib.midterm_occ_destroy(h_occ_ro)
                lib.midterm_tracker_destroy(h_trk)
                lib.midterm_tracker_destroy(h_trk_ro)


if __name__ == "__main__":
    unittest.main()
