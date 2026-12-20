"""Wave 2A Step 1/2：自适应多时间尺度窗口与早期旁路 Track 确定性单测。"""

from __future__ import annotations

import unittest

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    sensor_profile_preset,
)
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import (
    MotionObservabilityVerdict,
    ShadowClusterCandidate,
    ShadowMidtermTracker,
    ShadowTrackConfig,
    ShadowTrackLifecycle,
    estimate_observable_cluster_motion,
)
from embodied_navigation.localization_mapping.midterm_map.spherical_occupancy import (
    build_spherical_keyframe,
)
from embodied_navigation.localization_mapping.midterm_map.void_grid import (
    SparseVoidGrid,
    VoidGridConfig,
)


def _pose(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = (x, y, z)
    return T


def _make_box_pts(center: np.ndarray, size: tuple[float, float, float]) -> np.ndarray:
    """在长方体三个可视面上采样确定性点云，保证三维可观测法向。"""
    sx, sy, sz = size
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    pts: list[np.ndarray] = []
    # 左侧面（x = cx - sx/2）、前/后面（y = cy +- sy/2）、顶面（z = cz + sz/2）。
    yy, zz = np.meshgrid(np.linspace(-sy / 2, sy / 2, 7), np.linspace(-sz / 2, sz / 2, 4), indexing="xy")
    pts.append(np.column_stack((np.full(yy.size, cx - sx / 2), cy + yy.ravel(), cz + zz.ravel())))
    xx, zz2 = np.meshgrid(np.linspace(-sx / 2, sx / 2, 5), np.linspace(-sz / 2, sz / 2, 4), indexing="xy")
    pts.append(np.column_stack((cx + xx.ravel(), np.full(xx.size, cy - sy / 2), cz + zz2.ravel())))
    pts.append(np.column_stack((cx + xx.ravel(), np.full(xx.size, cy + sy / 2), cz + zz2.ravel())))
    xx3, yy3 = np.meshgrid(np.linspace(-sx / 2, sx / 2, 5), np.linspace(-sy / 2, sy / 2, 7), indexing="xy")
    pts.append(np.column_stack((cx + xx3.ravel(), cy + yy3.ravel(), np.full(xx3.size, cz + sz / 2))))
    return np.vstack(pts).astype(np.float64)


def _cand(pts: np.ndarray, void_ratio: float, total_n: int = 1000) -> ShadowClusterCandidate:
    ext = np.maximum(pts.max(axis=0) - pts.min(axis=0), 0.15)
    n_c = pts.shape[0]
    idx = np.arange(n_c, dtype=np.int64)
    return ShadowClusterCandidate(
        points=pts,
        center=pts.mean(axis=0),
        extent_xyz=ext,
        point_indices=idx,
        deletable_mask=np.ones(n_c, dtype=bool),
        seed_count=int(round(n_c * void_ratio)),
        weak_free_count=int(round(n_c * void_ratio)),
        point_count=n_c,
        void_ratio=void_ratio,
        surface_refs=((101, 100),),
    )


class TestAdaptiveWindowAndShadowTrack(unittest.TestCase):
    """覆盖 Astra 静墙反例、长慢公交、停车再起步、休眠复活红线与硬上限。"""

    def test_01_astra_sliding_static_wall_is_indeterminate(self) -> None:
        """静墙视野从 [0, 8] m 滑到 [1, 9] m（0.1 m 间距），绝不得判为 MOVING。"""
        y0 = np.arange(0.0, 8.01, 0.1)
        y1 = np.arange(1.0, 9.01, 0.1)
        z_vals = np.linspace(-1.0, 1.0, 5)
        yy0, zz0 = np.meshgrid(y0, z_vals, indexing="xy")
        yy1, zz1 = np.meshgrid(y1, z_vals, indexing="xy")
        wall_prev = np.column_stack((np.full(yy0.size, 10.0), yy0.ravel(), zz0.ravel()))
        wall_curr = np.column_stack((np.full(yy1.size, 10.0), yy1.ravel(), zz1.ravel()))
        origin = np.zeros(3, dtype=np.float64)
        est = estimate_observable_cluster_motion(wall_prev, wall_curr, origin, origin)
        self.assertEqual(est.verdict, MotionObservabilityVerdict.INDETERMINATE)
        self.assertLessEqual(est.obs_rank, 1)
        self.assertLess(est.rmse_static, 0.01)

    def test_02_long_slow_bus_weak_void_promotes_to_moving(self) -> None:
        """12 m 长车 0.5 m/s 弱穿空（<20% 比例），应先建 SUSPECT 再确认 MOVING。"""
        tracker = ShadowMidtermTracker(ShadowTrackConfig())
        seen_suspect = False
        seen_moving = False
        for k in range(18):
            ts = k * 100_000_000
            center = np.array([15.0, 0.5 * (0.1 * k), 1.2])
            pts = _make_box_pts(center, (2.5, 12.0, 2.8))
            out = tracker.update([_cand(pts, void_ratio=0.08)], ts, n_pts=pts.shape[0], sensor_origin=np.zeros(3))
            self.assertEqual(len(out.active_snapshots), 1)
            st = out.active_snapshots[0].lifecycle
            if k == 0:
                self.assertEqual(st, ShadowTrackLifecycle.SUSPECT)
                self.assertFalse(np.any(out.confirmed_delete_mask))
                seen_suspect = True
            if st == ShadowTrackLifecycle.MOVING:
                seen_moving = True
                self.assertTrue(np.any(out.confirmed_delete_mask))
        self.assertTrue(seen_suspect)
        self.assertTrue(seen_moving)

    def test_03_stop_at_red_light_and_restart(self) -> None:
        """MOVING 停车进入 STOPPED（停删但保身份），再次移动可恢复 MOVING。"""
        tracker = ShadowMidtermTracker(ShadowTrackConfig(stop_static_streak=3))
        tid = None
        # 先运动确认 MOVING。
        pos_y = 0.0
        for k in range(10):
            pos_y = 1.0 * (0.1 * k)
            pts = _make_box_pts(np.array([10.0, pos_y, 0.8]), (1.8, 4.0, 1.5))
            out = tracker.update([_cand(pts, void_ratio=0.15)], k * 100_000_000, n_pts=pts.shape[0], sensor_origin=np.zeros(3))
            if out.active_snapshots and out.active_snapshots[0].lifecycle == ShadowTrackLifecycle.MOVING:
                tid = out.active_snapshots[0].track_id
        self.assertIsNotNone(tid)

        # 原地停车 10 帧（2.0 s），应转 STOPPED 并停止输出消除掩码。
        stopped = False
        for j in range(10):
            ts = (10 + j) * 200_000_000
            pts = _make_box_pts(np.array([10.0, pos_y, 0.8]), (1.8, 4.0, 1.5))
            out = tracker.update([_cand(pts, void_ratio=0.0)], ts, n_pts=pts.shape[0], sensor_origin=np.zeros(3))
            snap = out.active_snapshots[0]
            if snap.lifecycle == ShadowTrackLifecycle.STOPPED:
                stopped = True
                self.assertTrue(snap.ever_confirmed_moving)
                self.assertFalse(snap.emits_delete_mask)
                self.assertFalse(np.any(out.confirmed_delete_mask))
        self.assertTrue(stopped)

        # 再次起步移动，应恢复 MOVING。
        restarted = False
        for m in range(12):
            ts = (20 + m) * 100_000_000
            pts = _make_box_pts(np.array([10.0, pos_y + 1.0 * (0.1 * (m + 1)), 0.8]), (1.8, 4.0, 1.5))
            out = tracker.update([_cand(pts, void_ratio=0.10)], ts, n_pts=pts.shape[0], sensor_origin=np.zeros(3))
            snap = out.active_snapshots[0]
            if snap.lifecycle == ShadowTrackLifecycle.MOVING:
                restarted = True
                self.assertEqual(snap.track_id, tid)
        self.assertTrue(restarted)

    def test_04_dormant_summary_no_raw_points_and_revive_no_delete_auth(self) -> None:
        """进入 DORMANT 后不含原始点云；重关联复活不得直接继承删除授权。"""
        tracker = ShadowMidtermTracker(ShadowTrackConfig(max_coast_s=0.5, max_dormant_s=5.0))
        pos_y = 0.0
        for k in range(10):
            pos_y = 1.0 * (0.1 * k)
            pts = _make_box_pts(np.array([10.0, pos_y, 0.8]), (1.8, 4.0, 1.5))
            out = tracker.update([_cand(pts, void_ratio=0.20)], k * 100_000_000, n_pts=pts.shape[0], sensor_origin=np.zeros(3))
        tid = out.active_snapshots[0].track_id
        self.assertEqual(out.active_snapshots[0].lifecycle, ShadowTrackLifecycle.MOVING)

        # 失联超过 max_coast_s 转入 DORMANT。
        for j in range(8):
            ts = (10 + j) * 100_000_000
            tracker.update([], ts, n_pts=100)
        self.assertEqual(tracker.active_count, 0)
        self.assertEqual(tracker.dormant_count, 1)
        dorm = tracker.dormant_summaries[0]
        self.assertFalse(hasattr(dorm, "anchor_pts"))
        self.assertFalse(hasattr(dorm, "points"))
        self.assertTrue(dorm.ever_confirmed_moving)

        # 重现时只能恢复身份至 SUSPECT，绝不得直接输出删除掩码。
        pts_back = _make_box_pts(np.array([10.0, pos_y + 0.1, 0.8]), (1.8, 4.0, 1.5))
        out_rev = tracker.update([_cand(pts_back, void_ratio=0.10)], 1_900_000_000, n_pts=pts_back.shape[0], sensor_origin=np.zeros(3))
        self.assertEqual(len(out_rev.active_snapshots), 1)
        snap = out_rev.active_snapshots[0]
        self.assertEqual(snap.track_id, tid)
        self.assertTrue(snap.ever_confirmed_moving)
        self.assertEqual(snap.lifecycle, ShadowTrackLifecycle.SUSPECT)
        self.assertFalse(snap.emits_delete_mask)
        self.assertFalse(np.any(out_rev.confirmed_delete_mask))

    def test_05_hard_caps_and_zero_side_effect_default_engine(self) -> None:
        """硬上限不越界；默认 record_diagnostics=False 不影响引擎输出。"""
        cfg = ShadowTrackConfig(max_active_tracks=4, max_dormant_tracks=3, max_anchor_points=16)
        tracker = ShadowMidtermTracker(cfg)
        cands = [_cand(_make_box_pts(np.array([5.0 + 4.0 * i, 0.0, 1.0]), (1.0, 1.0, 1.0)), 0.15) for i in range(10)]
        out = tracker.update(cands, 100_000_000, n_pts=1000)
        self.assertLessEqual(len(out.active_snapshots), 4)
        self.assertLessEqual(out.dormant_count, 3)
        for rec in tracker._active.values():
            self.assertLessEqual(rec.anchor_pts.shape[0], 16)

        # 验证默认关闭诊断与开启诊断下引擎 dynamic_mask 100% 相同。
        ms_a, ms_b = MidtermSpatialMap(0.5), MidtermSpatialMap(0.5)
        ms_a.register_submap("s0")
        ms_b.register_submap("s0")
        prof = sensor_profile_preset("os1_32")
        ea = SphericalOccupancyEngine(ms_a, SphericalOccupancyConfig(profile=prof, record_diagnostics=False))
        eb = SphericalOccupancyEngine(ms_b, SphericalOccupancyConfig(profile=prof, record_diagnostics=True))
        pts = _make_box_pts(np.array([8.0, 0.0, 0.5]), (1.5, 2.0, 1.5)).astype(np.float32)
        for k in range(4):
            fr = RawRayFrame(k, k * 260_000_000, "s0", _pose(0.35 * k, 0.0, 0.0), np.eye(4), pts, np.zeros(3, dtype=np.float32))
            ra = ea.process_frame(fr)
            rb = eb.process_frame(fr)
            self.assertTrue(np.array_equal(ra.dynamic_mask, rb.dynamic_mask))
            self.assertIsNone(ea.last_forward_diag)
            self.assertIsNotNone(eb.last_forward_diag)

    def test_06_multiscale_window_retention_and_idle_protection(self) -> None:
        """多时间尺度策略严格遵守 max_keyframes 上限、升序排列，并在连续推进/原地等待时保留远期背景帧。"""
        prof = sensor_profile_preset("os1_32")
        pts = _make_box_pts(np.array([8.0, 0.0, 0.5]), (1.5, 2.0, 1.5)).astype(np.float32)

        ms_f = MidtermSpatialMap(0.5)
        ms_f.register_submap("s0")
        ef = SphericalOccupancyEngine(ms_f, SphericalOccupancyConfig(profile=prof, max_keyframes=10, kf_retention_policy="fifo"))
        ms_m = MidtermSpatialMap(0.5)
        ms_m.register_submap("s0")
        em = SphericalOccupancyEngine(ms_m, SphericalOccupancyConfig(profile=prof, max_keyframes=10, kf_retention_policy="multiscale"))

        # 前 6 s 连续推进（0.1 s 一帧），后 4 s 原地等待。
        for k in range(100):
            x = 0.05 * k if k < 60 else 3.0
            fr = RawRayFrame(k, k * 100_000_000, "s0", _pose(x, 0.0, 0.0), np.eye(4), pts, np.zeros(3, dtype=np.float32))
            ef.process_frame(fr)
            em.process_frame(fr)

        self.assertEqual(ef.keyframe_count, 10)
        self.assertEqual(em.keyframe_count, 10)
        hist_f = ef._history_keyframes(99 * 100_000_000)
        hist_m = em._history_keyframes(99 * 100_000_000)
        stamps_m = [kf.stamp_ns for kf in hist_m]
        self.assertEqual(stamps_m, sorted(stamps_m))
        self.assertEqual(len(set(stamps_m)), len(stamps_m))
        span_f = (hist_f[-1].stamp_ns - hist_f[0].stamp_ns) * 1e-9
        span_m = (hist_m[-1].stamp_ns - hist_m[0].stamp_ns) * 1e-9
        self.assertLess(span_f, 4.0)
        self.assertGreaterEqual(span_m, 6.0)

    def test_07_void_grid_sufficiency_static_lock_parked_expiry_and_caps(self) -> None:
        """VoidGrid：单帧不确认空域；3 独立帧+6 邻域才确认；静态墙免疫；停车超时退出当前空域；受硬上限保护。"""
        prof = sensor_profile_preset("os1_32")
        occ_cfg = SphericalOccupancyConfig(profile=prof)
        vg = SparseVoidGrid(VoidGridConfig(
            voxel_size_m=0.5, max_voxels=8000, min_void_obs=3, min_void_span_s=0.30,
            min_neighbor_support=4, min_neighbor_void_obs=2,
            continuous_hit_parked_s=2.0, min_kf_update_dt_s=0.20, ray_stride_u=1,
        ))
        ys = np.linspace(-6.0, 6.0, 120)
        zs = np.linspace(-2.5, 2.5, 32)
        yy, zz = np.meshgrid(ys, zs, indexing="xy")
        far_wall = np.column_stack((np.full(yy.size, 14.0), yy.ravel(), zz.ravel())).astype(np.float32)

        # 第 1 帧观测后绝不能确认空域。
        kf0 = build_spherical_keyframe(0, 0, _pose(), far_wall, prof)
        vg.update_from_keyframe(kf0, far_wall, prof, occ_cfg)
        probe_air = np.array([[6.0, 0.0, 0.0]], dtype=np.float64)
        probe_wall = np.array([[14.0, 0.0, 0.0]], dtype=np.float64)
        self.assertFalse(bool(vg.query_void_mask(probe_air, 0)[0]))
        self.assertFalse(bool(vg.query_void_mask(probe_wall, 0)[0]))

        # 3 个独立帧（0 / 0.25 / 0.50 s）后，6 m 处空气确认空域，14 m 静态墙始终锁定免疫。
        for k in (1, 2):
            ts = k * 250_000_000
            kf = build_spherical_keyframe(k, ts, _pose(), far_wall, prof)
            vg.update_from_keyframe(kf, far_wall, prof, occ_cfg)
        self.assertTrue(bool(vg.query_void_mask(probe_air, 500_000_000)[0]))
        self.assertFalse(bool(vg.query_void_mask(probe_wall, 500_000_000)[0]))
        self.assertLessEqual(vg.voxel_count, 8000)

        # 物体停在 6 m 处超过 continuous_hit_parked_s=2.0 s，必须退出当前可判动空域。
        parked_pts = np.vstack([far_wall, np.array([[6.0, 0.0, 0.0]], dtype=np.float32)])
        kf_p1 = build_spherical_keyframe(3, 1_000_000_000, _pose(), parked_pts, prof)
        vg.update_from_keyframe(kf_p1, parked_pts, prof, occ_cfg)
        self.assertTrue(bool(vg.query_void_mask(probe_air, 1_000_000_000)[0]))
        self.assertFalse(bool(vg.query_void_mask(probe_air, 3_500_000_000)[0]))

        # 硬容量上限验证：超 max_voxels 时必须严格裁剪。
        vg_cap = SparseVoidGrid(VoidGridConfig(voxel_size_m=0.5, max_voxels=120, ray_stride_u=1))
        vg_cap.update_from_keyframe(kf0, far_wall, prof, occ_cfg)
        self.assertLessEqual(vg_cap.voxel_count, 120)

    def test_08_moving_continuation_and_wall_bloat_rejection(self) -> None:
        """已确认 MOVING 可跨窗续跟零穿空目标，但尺寸膨胀 >45%（贴墙粘连）必须拒绝吸收。"""
        cfg = ShadowTrackConfig(enable_moving_continuation=True, continuation_max_ext_ratio=0.45)
        tracker = ShadowMidtermTracker(cfg)
        pos_y = 0.0
        for k in range(10):
            pos_y = 1.0 * (0.1 * k)
            pts = _make_box_pts(np.array([10.0, pos_y, 0.8]), (1.8, 4.0, 1.5))
            out = tracker.update([_cand(pts, void_ratio=0.15)], k * 100_000_000, n_pts=pts.shape[0], sensor_origin=np.zeros(3))
        self.assertEqual(out.active_snapshots[0].lifecycle, ShadowTrackLifecycle.MOVING)

        # 帧 10：目标继续移动但当前帧穿空归零，作为 continuation_only 簇应成功续跟并输出消除掩码。
        pos_y += 0.12
        pts_cont = _make_box_pts(np.array([10.0, pos_y, 0.8]), (1.8, 4.0, 1.5))
        c_cont = ShadowClusterCandidate(
            points=pts_cont, center=pts_cont.mean(axis=0),
            extent_xyz=np.maximum(pts_cont.max(axis=0) - pts_cont.min(axis=0), 0.15),
            point_indices=np.arange(pts_cont.shape[0], dtype=np.int64),
            deletable_mask=np.ones(pts_cont.shape[0], dtype=bool),
            seed_count=0, weak_free_count=0, point_count=pts_cont.shape[0],
            void_ratio=0.0, continuation_only=True,
        )
        out_c = tracker.update([c_cont], 1_000_000_000, n_pts=pts_cont.shape[0], sensor_origin=np.zeros(3))
        self.assertTrue(np.any(out_c.confirmed_delete_mask))

        # 帧 11：若续跟簇粘连长墙尺寸暴涨至 10 m（膨胀 >45%），必须拒绝吸收、不输出吞墙掩码。
        pts_wall = _make_box_pts(np.array([10.0, pos_y + 0.1, 0.8]), (1.8, 10.5, 2.5))
        c_wall = ShadowClusterCandidate(
            points=pts_wall, center=pts_wall.mean(axis=0),
            extent_xyz=np.maximum(pts_wall.max(axis=0) - pts_wall.min(axis=0), 0.15),
            point_indices=np.arange(pts_wall.shape[0], dtype=np.int64),
            deletable_mask=np.ones(pts_wall.shape[0], dtype=bool),
            seed_count=0, weak_free_count=0, point_count=pts_wall.shape[0],
            void_ratio=0.0, continuation_only=True,
        )
        out_w = tracker.update([c_wall], 1_100_000_000, n_pts=pts_wall.shape[0], sensor_origin=np.zeros(3))
        self.assertFalse(np.any(out_w.confirmed_delete_mask))


if __name__ == "__main__":
    unittest.main()
