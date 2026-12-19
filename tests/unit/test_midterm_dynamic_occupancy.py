"""Wave 2A 中端双向占据动态分割与可插拔 Track 单元测试。"""

from __future__ import annotations

import math
import time
import unittest

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import (
    DynamicOccupancyConfig,
    DynamicTrackerConfig,
    MidtermDynamicOccupancyEngine,
    MidtermDynamicTracker,
    MidtermSpatialMap,
    PointDynamicClass,
    RawRayFrame,
    SurfaceElement,
    SurfaceLifecycleState,
    VisualPatchRef,
    cluster_dynamic_points,
    deskew_dynamic_cluster_points,
    estimate_local_support_mask,
)


def _make_surface(
    surface_id: int,
    center: tuple[float, float, float],
    normal: tuple[float, float, float],
    *,
    radius: float = 0.45,
    submap_id: str = "s0",
    frozen: bool = False,
    hit_count: int = 0,
    source_frames: tuple[int, ...] = (1,),
) -> SurfaceElement:
    return SurfaceElement(
        surface_id=surface_id,
        submap_id=submap_id,
        center=np.array(center, dtype=np.float64),
        normal=np.array(normal, dtype=np.float64),
        radius=radius,
        covariance=np.eye(3, dtype=np.float64) * 1e-4,
        point_count=30 if frozen else 10,
        frozen=frozen,
        hit_count=hit_count,
        source_frames=source_frames,
    )


def _make_frame(
    frame_id: int,
    stamp_ns: int,
    points_lidar: np.ndarray,
    *,
    submap_id: str = "s0",
    T_odom_body: np.ndarray | None = None,
    T_body_lidar: np.ndarray | None = None,
    ray_origins_lidar: np.ndarray | None = None,
    point_time_offsets_ns: np.ndarray | None = None,
) -> RawRayFrame:
    return RawRayFrame(
        frame_id=frame_id,
        stamp_ns=stamp_ns,
        submap_id=submap_id,
        T_odom_body=np.eye(4) if T_odom_body is None else T_odom_body,
        T_body_lidar=np.eye(4) if T_body_lidar is None else T_body_lidar,
        points_lidar=np.asarray(points_lidar, dtype=np.float32),
        ray_origins_lidar=(
            np.zeros(3, dtype=np.float32)
            if ray_origins_lidar is None
            else np.asarray(ray_origins_lidar, dtype=np.float32)
        ),
        point_time_offsets_ns=point_time_offsets_ns,
    )


def _make_wall_points(
    x: float,
    y_vals: np.ndarray,
    z_vals: np.ndarray,
) -> np.ndarray:
    yy, zz = np.meshgrid(y_vals, z_vals, indexing="ij")
    xx = np.full_like(yy, x, dtype=np.float64)
    return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))


def _make_box_points(
    center: np.ndarray,
    extent: tuple[float, float, float],
    nx: int = 3,
    ny: int = 4,
    nz: int = 4,
) -> np.ndarray:
    hx, hy, hz = extent[0] * 0.5, extent[1] * 0.5, extent[2] * 0.5
    xs = np.linspace(center[0] - hx, center[0] + hx, nx)
    ys = np.linspace(center[1] - hy, center[1] + hy, ny)
    zs = np.linspace(center[2] - hz, center[2] + hz, nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))


class TestMidtermDynamicOccupancy(unittest.TestCase):
    """验证 Wave 2A-1 双向占据分割与 Wave 2A-2 可插拔 Track 全部关键场景。"""

    def test_01_dead_zone_grazing_and_invalid_rays_zero_vote(self) -> None:
        """场景 1：物理误差死区、大掠射角与无效回波射线必须严格零投票。"""
        m = MidtermSpatialMap(voxel_size=0.5)
        m.register_submap("s0")
        m.upsert_surface(_make_surface(1, (2.0, 0.0, 0.0), (-1.0, 0.0, 0.0), radius=0.4))
        m.upsert_surface(_make_surface(2, (3.0, 0.0, 0.0), (-0.1, 1.0, 0.0), radius=0.4))  # 掠射面
        m.upsert_surface(_make_surface(3, (6.0, 0.0, 0.0), (-1.0, 0.0, 0.0), radius=0.4))  # 远端被遮挡

        cfg = DynamicOccupancyConfig(sigma_r=0.02, sigma_pose=0.015, k_hit=3.0, k_free=3.0, free_margin=0.15)
        engine = MidtermDynamicOccupancyEngine(m, cfg)

        # base_sigma=0.025, hit_thresh=0.075, free_thresh=0.225
        # 点0: x=2.15 -> 面1 落在 (0.075, 0.225] 物理死区 -> UNKNOWN；面2 掠射 -> UNKNOWN；面3 被遮挡 -> OCCLUDED
        # 点1: NaN -> 无效回波 -> 全 UNKNOWN
        # 点2: 0,0,0 -> 零距离无效 -> 全 UNKNOWN
        # 点3: x=40.0 -> 超 max_range=30.0 -> 无效 -> 全 UNKNOWN
        pts = np.array(
            [
                [2.15, 0.0, 0.0],
                [math.nan, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [40.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        res = engine.process_frame(_make_frame(1, 1_000_000_000, pts))

        for sid in (1, 2, 3):
            surf = m.get_surface(sid)
            assert surf is not None
            self.assertEqual(surf.hit_count, 0, f"surface {sid} 不应收到 HIT 投票")
            self.assertEqual(surf.free_count, 0, f"surface {sid} 不应收到 FREE 投票")
            self.assertTrue(surf.active)
        self.assertEqual(res.point_classes[0], PointDynamicClass.STATIC)
        self.assertEqual(res.point_classes[1], PointDynamicClass.UNKNOWN)
        self.assertEqual(res.point_classes[2], PointDynamicClass.UNKNOWN)
        self.assertEqual(res.point_classes[3], PointDynamicClass.UNKNOWN)
        self.assertFalse(np.any(res.dynamic_mask))

    def test_02_frozen_ghost_eviction_visual_invalidation_and_hot_swap(self) -> None:
        """场景 2：冻结平面鬼影被持续穿空清退、绑定视觉 Patch 同步失效且双缓冲 < 1 ms 消费。"""
        m = MidtermSpatialMap(voxel_size=0.5)
        m.register_submap("s0")
        ghost = _make_surface(10, (3.0, 0.25, 1.0), (-1.0, 0.0, 0.0), radius=0.45, frozen=True, hit_count=5)
        m.upsert_surface(ghost)
        m.bind_visual_patch(
            VisualPatchRef(
                visual_point_id=77,
                surface_id=10,
                submap_id="s0",
                host_frame_id=1,
                local_pos=np.array([3.0, 0.25, 1.0]),
            )
        )

        cfg = DynamicOccupancyConfig(post_freeze_retire_free_count=3, retire_free_count=4)
        engine = MidtermDynamicOccupancyEngine(m, cfg)

        # 三束穿过鬼影面打到 6.0 m 背景墙上的射线（均位于鬼影体素 (6,0,2) 内），单帧即可触发冻结后穿空 >= 3 清退。
        pts = np.array(
            [
                [6.0, 0.15, 1.0],
                [6.0, 0.25, 1.0],
                [6.0, 0.35, 1.0],
            ],
            dtype=np.float32,
        )
        res = engine.process_frame(_make_frame(2, 2_000_000_000, pts, ray_origins_lidar=[0.0, 0.25, 1.0]))

        self.assertIn(10, res.evicted_surface_ids)
        self.assertIn(77, res.invalidated_visual_ids)
        self.assertEqual(engine.get_surface_state(10), SurfaceLifecycleState.EVICTED)
        self.assertFalse(m.get_surface(10).active)
        self.assertFalse(m.get_visual_patch(77).valid)

        # 验证双缓冲指针交换 < 1 ms 且内容一致。
        t0 = time.perf_counter()
        patch = m.hot_buffer.consume()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(patch)
        assert patch is not None
        self.assertLess(elapsed_ms, 1.0)
        self.assertIn(10, patch.retired_surface_ids)
        self.assertIn(77, patch.invalidated_visual_ids)

    def test_03_high_speed_vehicle_free_space_and_occlusion_first_appearance(self) -> None:
        """场景 3：15 m/s 高速车辆（单帧 1.5 m）首现触发迎面遮挡与 ever-free 拦截。"""
        m = MidtermSpatialMap(voxel_size=0.5)
        m.register_submap("s0")
        cfg = DynamicOccupancyConfig(ever_free_min_count=2, depth_jump_thresh=0.45)
        engine = MidtermDynamicOccupancyEngine(m, cfg)

        # 构造前方 10 m 处背景墙（覆盖车辆所在方位/俯仰全部视野，含足够高度与密度）。
        bg_wall = _make_wall_points(10.0, np.linspace(-7.0, 7.0, 71), np.linspace(-1.0, 4.5, 34))

        # 前两帧仅观测空场景，建立 ever-free 自由空间体素记忆。
        engine.process_frame(_make_frame(1, 100_000_000, bg_wall))
        engine.process_frame(_make_frame(2, 200_000_000, bg_wall))

        # 第 3 帧高速车首现于 x=4.5 m（比背景墙 10.0 m 近 5.5 m），并以 15 m/s 横向跳变 1.5 m/帧。
        car_pts = _make_box_points(np.array([4.5, -1.5, 0.8]), (1.6, 2.4, 1.4), nx=3, ny=6, nz=5)
        frame3_pts = np.vstack((bg_wall, car_pts))
        res3 = engine.process_frame(_make_frame(3, 300_000_000, frame3_pts))
        car_slice = slice(bg_wall.shape[0], frame3_pts.shape[0])
        car_classes3 = res3.point_classes[car_slice]
        self.assertGreater(float(res3.dynamic_mask[car_slice].mean()), 0.90)
        self.assertTrue(
            np.any(car_classes3 == PointDynamicClass.DYNAMIC_FREE_SPACE)
            and np.any(
                (car_classes3 == PointDynamicClass.DYNAMIC_FREE_SPACE)
                | (car_classes3 == PointDynamicClass.DYNAMIC_OCCLUSION)
            )
        )

        # 确认纯迎面遮挡分支：新引擎仅看 1 帧空背景（未达到 ever_free_min_count=2），车首现仍被 RangeImage 拦截。
        m_occ = MidtermSpatialMap(voxel_size=0.5)
        m_occ.register_submap("s0")
        eng_occ = MidtermDynamicOccupancyEngine(m_occ, cfg)
        eng_occ.process_frame(_make_frame(1, 100_000_000, bg_wall))
        res_occ = eng_occ.process_frame(_make_frame(2, 200_000_000, frame3_pts))
        occ_classes = res_occ.point_classes[car_slice]
        self.assertGreater(float(np.mean(occ_classes == PointDynamicClass.DYNAMIC_OCCLUSION)), 0.85)
        # 背景墙不应被误标为动态。
        self.assertLess(float(res_occ.dynamic_mask[: bg_wall.shape[0]].mean()), 0.05)

    def test_04_mixed_cell_slow_whiteboard_split_preserves_wall(self) -> None:
        """场景 4：紧贴静态墙的慢移白板触发矛盾区局部细分，静态墙保留且白板清退。"""
        m = MidtermSpatialMap(voxel_size=1.0)
        m.register_submap("s0")
        # 覆盖同体素 (5, 0, 1) 内 y∈[0.02, 0.98] 的混合表面：低 y 半侧为真实静态墙，高 y 半侧被白板移走后穿空。
        wall = _make_surface(20, (5.0, 0.50, 1.0), (-1.0, 0.0, 0.0), radius=0.49, frozen=False, hit_count=2)
        m.upsert_surface(wall)
        m.bind_visual_patch(
            VisualPatchRef(
                visual_point_id=201,
                surface_id=20,
                submap_id="s0",
                host_frame_id=1,
                local_pos=np.array([5.0, 0.25, 1.0]),
            )
        )

        cfg = DynamicOccupancyConfig(
            mixed_cell_min_hit=3,
            mixed_cell_min_free=3,
            mixed_split_min_sep_m=0.12,
        )
        engine = MidtermDynamicOccupancyEngine(m, cfg)

        # 低 y 半侧 4 束射线命中静态墙 x=5.0；高 y 半侧 4 束射线穿空打到更远的背景 x=5.55（偏移 0.55 m > 死区）。
        hit_pts = np.array(
            [
                [5.0, 0.12, 1.0],
                [5.0, 0.18, 1.0],
                [5.0, 0.24, 1.0],
                [5.0, 0.30, 1.0],
            ],
            dtype=np.float32,
        )
        free_pts = np.array(
            [
                [5.55, 0.72, 1.0],
                [5.55, 0.78, 1.0],
                [5.55, 0.84, 1.0],
                [5.55, 0.90, 1.0],
            ],
            dtype=np.float32,
        )
        res = engine.process_frame(
            _make_frame(5, 500_000_000, np.vstack((hit_pts, free_pts)), ray_origins_lidar=[0.0, 0.50, 1.0])
        )

        self.assertIn(20, res.split_surface_ids)
        self.assertEqual(len(res.evicted_surface_ids), 1)
        dyn_sid = res.evicted_surface_ids[0]
        static_surf = m.get_surface(20)
        dyn_surf = m.get_surface(dyn_sid)
        assert static_surf is not None and dyn_surf is not None
        self.assertTrue(static_surf.active)
        self.assertFalse(dyn_surf.active)
        self.assertLess(float(static_surf.center[1]), 0.50)
        self.assertGreater(float(dyn_surf.center[1]), 0.50)
        self.assertLess(static_surf.radius, 0.49)
        self.assertTrue(m.get_visual_patch(201).valid)
        self.assertIn(dyn_sid, res.hot_patch.retired_surface_ids)

    def test_05_slope_20deg_support_mask_zero_static_swallowed(self) -> None:
        """场景 5：20° 斜坡上行走动态物体 + 局部支撑面边界截断，0% 斜坡静态点被误吞。"""
        slope_rad = math.radians(20.0)
        tan_s = math.tan(slope_rad)

        xs = np.linspace(1.0, 5.0, 21)
        ys = np.linspace(-2.0, 2.0, 21)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        gz = (gx - 1.0) * tan_s
        slope_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

        cfg = DynamicOccupancyConfig(
            support_cell_size=0.8,
            support_max_tilt_deg=35.0,
            support_plane_tol_m=0.08,
            ever_free_min_count=2,
            depth_jump_thresh=0.45,
        )
        sup = estimate_local_support_mask(slope_pts, cfg)
        self.assertEqual(float(sup.mean()), 1.0)

        m = MidtermSpatialMap(voxel_size=0.5)
        m.register_submap("s0")
        engine = MidtermDynamicOccupancyEngine(m, cfg)

        # 两帧纯斜坡 + 远端背景墙静态观测（模拟传感器高 1.6 m），建立自由空间记忆与距离图参考。
        bg_wall = _make_wall_points(8.0, np.linspace(-3.0, 3.0, 37), np.linspace(0.5, 4.0, 22))
        static_scene = np.vstack((slope_pts, bg_wall))
        sensor_origin = [0.0, 0.0, 1.6]
        engine.process_frame(_make_frame(1, 100_000_000, static_scene, ray_origins_lidar=sensor_origin))
        engine.process_frame(_make_frame(2, 200_000_000, static_scene, ray_origins_lidar=sensor_origin))

        # 动态物体站在斜坡上（底部距坡面 0.18 m，高度 1.6 m）。
        obj_base_z = (3.0 - 1.0) * tan_s + 0.18 + 0.8
        walker_pts = _make_box_points(np.array([3.0, 0.0, obj_base_z]), (0.5, 0.5, 1.6), nx=3, ny=3, nz=6)
        combined = np.vstack((slope_pts, bg_wall, walker_pts))
        res = engine.process_frame(_make_frame(3, 300_000_000, combined, ray_origins_lidar=sensor_origin))

        n_slope = slope_pts.shape[0]
        w_start = n_slope + bg_wall.shape[0]
        # 严格断言：0% 斜坡静态点被误吞为动态。
        self.assertEqual(int(res.dynamic_mask[:n_slope].sum()), 0)
        self.assertEqual(int(res.support_mask[:n_slope].sum()), n_slope)
        # 动态物体自身必须被检测出来，且聚类硬排除 support_mask。
        self.assertGreater(float(res.dynamic_mask[w_start:].mean()), 0.8)
        clusters = cluster_dynamic_points(combined, res.dynamic_mask, res.support_mask, eps_m=0.45, min_points=6)
        self.assertEqual(len(clusters), 1)
        self.assertGreaterEqual(clusters[0].shape[0], 6)

    def test_06_tracker_pedestrian_and_curving_vehicle_and_disable_parity(self) -> None:
        """场景 6：同时跟踪 1.2 m/s 行人与 15 m/s 弯道车辆（零 IoU 重叠），验证 IDSW==0、速度 RMSE<0.5 及关闭一致。"""
        cfg = DynamicOccupancyConfig(ever_free_min_count=2, depth_jump_thresh=0.45)
        trk_cfg = DynamicTrackerConfig(
            enabled=True,
            cluster_eps_m=0.65,
            min_cluster_points=6,
            max_mahalanobis=9.0,
            confirm_hits=2,
            max_coast_frames=3,
        )
        m = MidtermSpatialMap(voxel_size=0.5)
        m.register_submap("s0")
        engine = MidtermDynamicOccupancyEngine(m, cfg)
        tracker = MidtermDynamicTracker(trk_cfg)

        # 建立远端密实背景墙（全段距离 < max_range=30 m），触发首现遮挡 + ever-free。
        bg_wall = _make_wall_points(20.0, np.linspace(-18.0, 18.0, 181), np.linspace(-0.5, 4.0, 24))
        sensor_origin = [0.0, 0.0, 1.0]
        engine.process_frame(_make_frame(0, 0, bg_wall, ray_origins_lidar=sensor_origin), tracker=tracker)
        engine.process_frame(_make_frame(1, 100_000_000, bg_wall, ray_origins_lidar=sensor_origin), tracker=tracker)

        dt = 0.1
        n_frames = 12
        # 行人：匀速 1.2 m/s 沿 +y 运动；车辆：15 m/s（每帧 1.5 m），小转率弧线运动。
        car_speed = 15.0
        car_yaw_rate = 0.12  # rad/s
        car_pos = np.array([14.0, -7.5, 0.9], dtype=np.float64)
        car_yaw = math.pi * 0.5  # 主要沿 +y 行驶
        ped_pos = np.array([6.0, -2.0, 1.0], dtype=np.float64)
        ped_vel = np.array([0.0, 1.2, 0.0], dtype=np.float64)

        ped_track_ids: list[int] = []
        car_track_ids: list[int] = []
        ped_vel_errs: list[float] = []
        car_vel_errs: list[float] = []
        car_ext = (1.8, 3.2, 1.5)
        ped_ext = (0.55, 0.55, 1.7)

        for k in range(n_frames):
            stamp_ns = (k + 2) * 100_000_000
            car_vel = np.array([car_speed * math.cos(car_yaw), car_speed * math.sin(car_yaw), 0.0])
            ped_pts = _make_box_points(ped_pos, ped_ext, nx=3, ny=3, nz=5)
            car_pts = _make_box_points(car_pos, car_ext, nx=5, ny=7, nz=4)
            # 模拟真实扫描帧内束时偏移并施加物理畸变，验证去畸变链路可将点云还原为刚体。
            ped_off = np.linspace(0, 90_000_000, ped_pts.shape[0], dtype=np.int64)
            car_off = np.linspace(0, 90_000_000, car_pts.shape[0], dtype=np.int64)
            ped_pts_skew = ped_pts + (ped_off[:, None] * 1e-9) * ped_vel[None, :]
            car_pts_skew = car_pts + (car_off[:, None] * 1e-9) * car_vel[None, :]
            all_pts = np.vstack((bg_wall, ped_pts_skew, car_pts_skew))
            offsets = np.concatenate((np.zeros(bg_wall.shape[0], dtype=np.int64), ped_off, car_off))

            res = engine.process_frame(
                _make_frame(k + 2, stamp_ns, all_pts, ray_origins_lidar=sensor_origin, point_time_offsets_ns=offsets),
                tracker=tracker,
            )
            _, stored_tracks = m.read_observability_snapshot()
            self.assertEqual(stored_tracks, res.track_snapshots)

            if len(res.track_snapshots) == 2:
                # 按空间距离将两个 snapshot 对齐到行人/车辆真值。
                s_ped = min(res.track_snapshots, key=lambda s: np.linalg.norm(np.array(s.center_odom) - ped_pos))
                s_car = max(res.track_snapshots, key=lambda s: np.linalg.norm(np.array(s.center_odom) - ped_pos))
                ped_track_ids.append(s_ped.track_id)
                car_track_ids.append(s_car.track_id)
                # 预热 2 帧后统计速度估计 RMSE。
                if k >= 3:
                    ped_vel_errs.append(float(np.linalg.norm(np.array(s_ped.velocity_odom) - ped_vel)))
                    car_vel_errs.append(float(np.linalg.norm(np.array(s_car.velocity_odom) - car_vel)))

            ped_pos = ped_pos + ped_vel * dt
            car_yaw += car_yaw_rate * dt
            car_pos = car_pos + np.array([car_speed * math.cos(car_yaw), car_speed * math.sin(car_yaw), 0.0]) * dt

        self.assertGreaterEqual(len(ped_track_ids), 8)
        # 严格断言：零 ID 切换（IDSW == 0）。
        self.assertEqual(len(set(ped_track_ids)), 1, f"行人发生 ID 切换: {ped_track_ids}")
        self.assertEqual(len(set(car_track_ids)), 1, f"车辆发生 ID 切换: {car_track_ids}")
        self.assertNotEqual(ped_track_ids[0], car_track_ids[0])
        # 严格断言：两类目标速度 RMSE < 0.5 m/s。
        ped_rmse = math.sqrt(sum(e * e for e in ped_vel_errs) / len(ped_vel_errs))
        car_rmse = math.sqrt(sum(e * e for e in car_vel_errs) / len(car_vel_errs))
        self.assertLess(ped_rmse, 0.5, f"行人速度 RMSE 过高: {ped_rmse:.3f}")
        self.assertLess(car_rmse, 0.5, f"车辆速度 RMSE 过高: {car_rmse:.3f}")

        # 验证关闭 2A-2（enabled=False）与不传 tracker 时 2A-1 输出逐点完全一致。
        m_a = MidtermSpatialMap(voxel_size=0.5)
        m_b = MidtermSpatialMap(voxel_size=0.5)
        eng_a = MidtermDynamicOccupancyEngine(m_a, cfg)
        eng_b = MidtermDynamicOccupancyEngine(m_b, cfg)
        disabled_tracker = MidtermDynamicTracker(DynamicTrackerConfig(enabled=False))

        for fid in range(3):
            p = bg_wall if fid < 2 else np.vstack((bg_wall, _make_box_points(np.array([6.0, 0.0, 0.8]), ped_ext)))
            ra = eng_a.process_frame(_make_frame(fid, fid * 100_000_000, p), tracker=None)
            rb = eng_b.process_frame(_make_frame(fid, fid * 100_000_000, p), tracker=disabled_tracker)
            self.assertTrue(np.array_equal(ra.dynamic_mask, rb.dynamic_mask))
            self.assertTrue(np.array_equal(ra.support_mask, rb.support_mask))
            self.assertTrue(np.array_equal(ra.point_classes, rb.point_classes))
            self.assertEqual(rb.track_snapshots, ())

        # 验证去畸变公式方向正确。
        sample_pts = np.array([[1.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
        deskewed = deskew_dynamic_cluster_points(sample_pts, np.array([0, 100_000_000]), np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(deskewed, np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), atol=1e-9)

    def test_07_tracker_stationary_handoff_to_backend_4d(self) -> None:
        """验证动态目标长时间静止后触发 handoff_to_backend_4d 状态移交。"""
        tracker = MidtermDynamicTracker(
            DynamicTrackerConfig(confirm_hits=2, stationary_speed_thresh=0.15, stationary_handoff_s=2.0)
        )
        box = _make_box_points(np.array([5.0, 1.0, 0.8]), (0.8, 0.8, 1.5), nx=3, ny=3, nz=5)
        dyn = np.ones(box.shape[0], dtype=bool)
        sup = np.zeros(box.shape[0], dtype=bool)

        for k in range(30):
            ts = k * 100_000_000
            snaps = tracker.update(box, dyn, sup, ts)
        self.assertEqual(tracker.handed_off_track_ids, (1,))
        self.assertEqual(snaps, ())


if __name__ == "__main__":
    unittest.main()
