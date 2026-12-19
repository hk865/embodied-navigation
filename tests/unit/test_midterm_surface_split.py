"""中端混合面分裂时的视觉归属与前端失效通知回归。"""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermDynamicOccupancyEngine,
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    SurfaceElement,
    VisualPatchRef,
    sensor_profile_preset,
)


def _mixed_surface(center, positions, *, frozen):
    """创建混合面并保留未消费的首包，以覆盖前端慢于中端的情况。"""
    store = MidtermSpatialMap(voxel_size=1.0)
    store.upsert_surface(SurfaceElement(
        surface_id=10, submap_id="s0", center=center, normal=[-1, 0, 0],
        radius=0.49, covariance=np.eye(3) * 0.01, point_count=30, frozen=frozen,
    ))
    for vid, pos in enumerate(positions, 1):
        store.bind_visual_patch(VisualPatchRef(vid, 10, "s0", 0, pos))
    store.publish_pending_hot_patch("s0")
    return store


def _frame(fid, points, *, origin=(0, 0, 0), submap_id="s0", stamp_ns=None):
    return RawRayFrame(
        frame_id=fid, stamp_ns=fid * 300_000_000 if stamp_ns is None else stamp_ns, submap_id=submap_id,
        T_odom_body=np.eye(4), T_body_lidar=np.eye(4),
        points_lidar=points, ray_origins_lidar=origin,
    )


def _split_rays(store, hit_y=(0.12, 0.2, 0.28), free_y=(0.8, 0.86, 0.92)):
    hits = [[5, y, 1] for y in hit_y]
    frees = [[6, y, 1] for y in free_y]
    return MidtermDynamicOccupancyEngine(store).process_frame(
        _frame(1, hits + frees, origin=(0, 0.5, 1)),
    )


class TestMidtermSurfaceSplit(unittest.TestCase):
    def _check_split(self, store, result):
        (kept,) = result.split_surface_ids
        (removed,) = result.evicted_surface_ids
        self.assertEqual(result.invalidated_visual_ids, (2,))
        self.assertEqual(result.hot_patch.invalidated_visual_ids, (2,))
        self.assertIn(removed, result.hot_patch.retired_surface_ids)
        self.assertFalse(store.get_surface(removed).active)
        self.assertFalse(store.get_visual_patch(2).valid)
        self.assertEqual(store.get_visual_patch(2).surface_id, removed)
        self.assertEqual(store.get_surface(kept).visual_point_ids, (1, 3))
        (published,) = result.hot_patch.updated_surfaces
        self.assertEqual(published.surface_id, kept)
        self.assertEqual(published.visual_point_ids, (1, 3))
        consumed = store.hot_buffer.consume()
        self.assertEqual(consumed.invalidated_visual_ids, (2,))
        self.assertEqual(consumed.retired_surface_ids, result.hot_patch.retired_surface_ids)
        self.assertEqual(consumed.updated_surfaces[0].visual_point_ids, (1, 3))
        for vid in (1, 3):
            self.assertTrue(store.get_visual_patch(vid).valid)
            self.assertEqual(store.get_visual_patch(vid).surface_id, kept)
        self.assertEqual(store.retire_surface(removed), ())
        self.assertEqual(store.retire_surface(kept), (1, 3))

    def test_ray_split_rehomes_wall_and_uncovered_patch(self):
        """同一体素内留墙、清退白板，间隙图块随保留面迁移。"""
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                store = _mixed_surface(
                    [5, 0.5, 1], [[5, 0.2, 1], [5, 0.8, 1], [5, 0.5, 1]], frozen=frozen,
                )
                result = _split_rays(store)
                self.assertEqual(10 in result.hot_patch.retired_surface_ids, frozen)
                self.assertEqual(result.split_surface_ids == (10,), not frozen)
                self._check_split(store, result)

    def test_ray_split_keeps_overlap(self):
        """两侧支撑域重叠时，不能单凭离穿空质心更近撤销图块。"""
        store = _mixed_surface([5, 0.5, 1], [[5, 0.54, 1]], frozen=True)
        result = _split_rays(store, hit_y=(0.22, 0.45, 0.55), free_y=(0.5, 0.55, 0.7))
        (kept,) = result.split_surface_ids
        self.assertEqual(result.invalidated_visual_ids, ())
        self.assertTrue(store.get_visual_patch(1).valid)
        self.assertEqual(store.get_visual_patch(1).surface_id, kept)

    def test_ray_split_does_not_touch_another_host_at_same_position(self):
        """垂直相交的另一宿主与穿空图块共点，射线与该宿主平行。"""
        store = _mixed_surface([5, 0.5, 1], [[5, 0.8, 1]], frozen=False)
        store.upsert_surface(SurfaceElement(
            surface_id=11, submap_id="s0", center=[5, 0.8, 1], normal=[0, 0, 1],
            radius=0.1, covariance=np.eye(3) * 0.01, point_count=30,
        ))
        store.bind_visual_patch(VisualPatchRef(2, 11, "s0", 0, [5, 0.8, 1]))
        result = _split_rays(store)
        self.assertEqual(result.split_surface_ids, (10,))
        self.assertEqual(result.invalidated_visual_ids, (1,))
        self.assertEqual(store.get_surface(11).visual_point_ids, (2,))
        self.assertTrue(store.get_visual_patch(2).valid)

    def test_ray_split_does_not_vote_in_another_submap(self):
        """两幅子图恰有相同局部坐标，当前帧射线只能更新所在子图。"""
        store = _mixed_surface([5, 0.5, 1], [[5, 0.8, 1]], frozen=False)
        other = replace(store.get_surface(10), surface_id=11, submap_id="s1", visual_point_ids=())
        store.upsert_surface(other)
        store.bind_visual_patch(VisualPatchRef(2, 11, "s1", 0, [5, 0.8, 1]))
        result = _split_rays(store)
        self.assertEqual(result.split_surface_ids, (10,))
        self.assertEqual(result.invalidated_visual_ids, (1,))
        self.assertEqual(result.hot_patch.invalidated_visual_ids, (1,))
        self.assertEqual(store.get_surface(11).hit_count, 0)
        self.assertEqual(store.get_surface(11).free_count, 0)
        self.assertTrue(store.get_visual_patch(2).valid)

    def test_spherical_split_requires_local_keyframe_evidence(self):
        """面心穿空时只清退自身投影也被独立观测穿空的图块。"""
        store = _mixed_surface(
            [8, 0, 0], [[7.6, 0, 0], [8, 0, 0], [8, 0.15, 0]], frozen=True,
        )
        engine = SphericalOccupancyEngine(store, SphericalOccupancyConfig(sensor_profile_preset("os1_32")))
        # 两束相邻回波先在物理死区内命中，再穿空到远墙。偏离面心的第三个图块没有回波。
        for fid, x in enumerate((7.6, 7.6, 7.6, 15, 15, 15), 1):
            result = engine.process_frame(_frame(fid, [[x, -0.02, 0], [x, 0.02, 0]]))
        self.assertEqual(result.split_surface_ids, (10,))
        self.assertEqual(store.get_surface(10).last_free_ns, result.stamp_ns)
        self._check_split(store, result)

    def test_spherical_split_requires_independent_recent_frames(self):
        """子图切换、重复帧或中途再次命中均不能凑足独立穿空证据。"""
        prefix = [(i, i * 300, "s0", 7.6) for i in (1, 2, 3)] + [(4, 1200, "s0", 15)]
        tails = {
            "跨子图": [(5, 1500, "s1", 15), (6, 1600, "s0", 15), (7, 1800, "s0", 15)],
            "重复帧": [(5, 1500, "s0", 15), (4, 1800, "s0", 15)],
            "关键帧间命中": [(5, 1500, "s0", 15), (6, 1600, "s0", 7.6), (7, 1800, "s0", 15)],
        }
        for name, tail in tails.items():
            with self.subTest(name=name):
                store = _mixed_surface([8, 0, 0], [[8, 0, 0]], frozen=True)
                store.register_submap("s1")
                cfg = SphericalOccupancyConfig(sensor_profile_preset("os1_32"))
                engine = SphericalOccupancyEngine(store, cfg)
                for fid, ms, submap, x in prefix + tail:
                    result = engine.process_frame(_frame(
                        fid, [[x, -0.02, 0], [x, 0.02, 0]], submap_id=submap, stamp_ns=ms * 1_000_000,
                    ))
                self.assertEqual(result.split_surface_ids, (10,))
                self.assertEqual(result.invalidated_visual_ids, ())
                self.assertTrue(store.get_visual_patch(1).valid)
