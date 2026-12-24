"""Wave 1 中端局部时空地图底座、三类查法与 C++17 桥接补丁单元测试。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.fast_livo2_source import (
    FAST_LIVO2_BUILD_PATCHES,
    stage_fast_livo2_source,
)
from embodied_navigation.localization_mapping.midterm_map import (
    DegeneracyStatus,
    DynamicTrackSnapshot,
    FrameCache,
    FrontendHotPatch,
    HotMapDoubleBuffer,
    MidtermMapStore,
    MidtermSpatialMap,
    RawRayFrame,
    RayVerdict,
    ReanchorProposal,
    SurfaceElement,
    VisualPatchRef,
    query_covisible_keyframes,
    query_cross_leaf_support,
    trace_ordered_rays,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_surface(
    surface_id: int,
    center: tuple[float, float, float],
    normal: tuple[float, float, float],
    *,
    radius: float = 0.35,
    submap_id: str = "default",
    frozen: bool = False,
    source_frames: tuple[int, ...] = (),
) -> SurfaceElement:
    return SurfaceElement(
        surface_id=surface_id,
        submap_id=submap_id,
        center=np.array(center, dtype=np.float64),
        normal=np.array(normal, dtype=np.float64),
        radius=radius,
        covariance=np.eye(3, dtype=np.float64) * 1e-4,
        point_count=50 if frozen else 12,
        frozen=frozen,
        source_frames=source_frames,
    )


class TestFrameCacheAndDoubleBuffer(unittest.TestCase):
    """验证温层 LRU 帧缓存与按子图交付的帧边界双缓冲语义。"""

    def test_replace_respects_budget_and_preserves_pinned_frames(self) -> None:
        cache = FrameCache(limit_bytes=256)
        small = np.ones((8, 3), dtype=np.float32)
        cache.put(1, small)
        cache.put(2, small)
        cache.set_pinned([1])
        cache.put(1, np.ones((16, 3)))
        self.assertEqual((cache.loads, cache.evictions, cache.current_bytes), (2, 1, 192))
        self.assertIsNone(cache.get(2))
        cache.put(1, small)
        cache.put(2, small)
        self.assertEqual((cache.reloads, cache.peak_bytes, cache.current_bytes), (1, 192, 192))

    def test_failed_growth_leaves_cache_and_lru_unchanged(self) -> None:
        cache = FrameCache(limit_bytes=144)
        pts = np.ones((4, 3))
        for fid in (1, 2, 3):
            cache.put(fid, pts * fid)
        cache.set_pinned([3])
        with self.assertRaises(RuntimeError):
            cache.put(1, np.ones((12, 3)))
        self.assertEqual((cache.current_bytes, cache.evictions), (144, 0))
        cache.put(4, pts)
        self.assertIsNone(cache.get(1))
        np.testing.assert_array_equal(cache.get(2), pts * 2)
        np.testing.assert_array_equal(cache.get(3), pts * 3)

    def test_ingest_shares_immutable_points_and_replaces_atomically(self) -> None:
        m = MidtermSpatialMap(cache_limit_bytes=96)
        frame = RawRayFrame(1, 1, "a", np.eye(4), np.eye(4), np.ones((4, 3)), np.zeros(3))
        m.ingest_raw_frame(frame)
        m.ingest_raw_frame(replace(frame, frame_id=2))
        m.frame_cache.set_pinned([2])
        with self.assertRaises(RuntimeError):
            m.ingest_raw_frame(replace(frame, points_lidar=np.ones((8, 3))))
        self.assertIs(m.get_frame(1), frame)
        self.assertIs(m.frame_cache.get(1), frame.points_lidar)
        self.assertFalse(frame.points_lidar.flags.writeable)
        large = replace(frame, points_lidar=np.ones((9, 3)))
        m.ingest_raw_frame(large)
        self.assertIs(m.get_frame(1), large)
        self.assertIsNone(m.frame_cache.get(1))
        self.assertEqual(m.frame_cache.current_bytes, 48)

    def test_lru_eviction_active_pin_and_readonly(self) -> None:
        pts = np.ones((4, 3), dtype=np.float32)  # 48 字节
        cache = FrameCache(limit_bytes=96)
        stored = cache.put(1, pts)
        self.assertFalse(stored.flags.writeable)
        cache.set_pinned([1])
        cache.put(2, pts * 2.0)
        # 插入第 3 帧时，固定帧 1 必须受保护，未固定的帧 2 被淘汰。
        cache.put(3, pts * 3.0)
        self.assertIsNotNone(cache.get(1))
        self.assertIsNone(cache.get(2))
        self.assertIsNotNone(cache.get(3))
        self.assertEqual(cache.evictions, 1)
        self.assertEqual(cache.loads, 3)
        self.assertEqual(cache.reloads, 0)
        # 回源重激活曾经加载过的帧 2，必须计为 reload。
        reloaded = cache.get(2, cold_fetch=lambda fid: pts * float(fid))
        self.assertIsNotNone(reloaded)
        self.assertEqual(cache.reloads, 1)
        self.assertLessEqual(cache.peak_bytes, 96)

    def test_double_buffer_swap_and_latest_overwrite(self) -> None:
        buf = HotMapDoubleBuffer()
        self.assertIsNone(buf.consume())
        s1 = _make_surface(1, (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
        s2 = _make_surface(2, (2.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
        buf.publish(FrontendHotPatch("default", 1, (s1,), (), ()))
        buf.publish(FrontendHotPatch("default", 2, (s2,), (1,), (10,)))
        got = buf.consume()
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got.pose_seq, 2)
        self.assertEqual(got.retired_surface_ids, (1,))
        self.assertEqual(got.invalidated_visual_ids, (10,))
        self.assertIsNone(buf.consume())
        self.assertEqual(buf.published_count, 2)
        self.assertEqual(buf.consumed_count, 1)
        self.assertGreater(buf.last_swap_ns, 0)

    def test_pending_deltas_stay_separate_across_submaps(self) -> None:
        buf = HotMapDoubleBuffer()
        buf.publish(FrontendHotPatch("a", 1, (), (1,), (7,)))
        buf.publish(FrontendHotPatch("b", 4, (), (3,), (8,)))
        buf.publish(FrontendHotPatch("a", 2, (), (2,), (9,)))
        buf.publish(FrontendHotPatch("a", 3, (), (), ()))
        self.assertEqual(buf.consume(), FrontendHotPatch("a", 3, (), (1, 2), (7, 9)))
        self.assertEqual(buf.consume(), FrontendHotPatch("b", 4, (), (3,), (8,)))
        self.assertIsNone(buf.consume())


class TestSurfaceBindings(unittest.TestCase):
    """覆盖旧几何快照、迟到的撤面通知与新宿主重绑的交错顺序。"""

    def setUp(self) -> None:
        self.store = MidtermSpatialMap()
        for sid in (1, 2):
            self.store.upsert_surface(_make_surface(
                sid, (sid, 0, 0), (-1, 0, 0), frozen=sid == 1,
            ))
        self.ref = VisualPatchRef(7, 1, "default", 1, np.array([1, 0, 0]))
        self.store.bind_visual_patch(self.ref)
        self.store.publish_pending_hot_patch("default")
        self.store.hot_buffer.consume()

    def test_rebinding_survives_stale_geometry_and_retirement(self) -> None:
        m = self.store
        old, new = m.get_surface(1), m.get_surface(2)
        for _ in range(2):
            m.bind_visual_patch(replace(self.ref, surface_id=2))
        patch = m.publish_pending_hot_patch("default")
        self.assertEqual([(s.surface_id, s.visual_point_ids) for s in patch.updated_surfaces],
                         [(1, ()), (2, (7,))])
        self.assertEqual(m.upsert_surface(old).visual_point_ids, ())
        self.assertEqual(m.upsert_surface(new).visual_point_ids, (7,))
        self.assertEqual(m.retire_surface(1), ())
        self.assertTrue(m.get_visual_patch(7).valid)
        with self.assertRaises(ValueError):
            m.bind_visual_patch(self.ref)
        self.assertEqual(m.get_visual_patch(7).surface_id, 2)
        self.assertEqual(m.retire_surface(2), (7,))
        self.assertEqual(m.retire_surface(2), ())

    def test_two_retirements_before_consume(self) -> None:
        m = self.store
        m.retire_surface(1)
        m.publish_pending_hot_patch("default")
        m.retire_surface(2)
        latest = m.publish_pending_hot_patch("default")
        self.assertEqual(latest.retired_surface_ids, (2,))
        hot = m.hot_buffer.consume()
        self.assertEqual(hot.retired_surface_ids, (1, 2))
        self.assertEqual(hot.invalidated_visual_ids, (7,))
        self.assertIsNone(m.hot_buffer.consume())

    def test_reactivate_cancels_unconsumed_removal(self) -> None:
        m = self.store
        old = m.get_surface(1)
        m.upsert_surface(replace(old, active=False))
        self.assertFalse(m.get_visual_patch(7).valid)
        m.publish_pending_hot_patch("default")
        self.assertEqual(m.upsert_surface(old).visual_point_ids, ())
        m.bind_visual_patch(self.ref)
        m.publish_pending_hot_patch("default")
        hot = m.hot_buffer.consume()
        self.assertEqual(hot.retired_surface_ids, ())
        self.assertEqual(hot.invalidated_visual_ids, ())
        self.assertEqual(hot.updated_surfaces[0].visual_point_ids, (7,))

    def test_rebind_cancels_older_submap_invalidation(self) -> None:
        m = self.store
        with self.assertRaises(ValueError):
            m.upsert_surface(replace(m.get_surface(1), submap_id="b"))
        m.upsert_surface(replace(m.get_surface(2), surface_id=3, submap_id="b"))
        m.publish_pending_hot_patch("b")
        m.retire_surface(1)
        m.publish_pending_hot_patch("default")
        m.bind_visual_patch(replace(self.ref, submap_id="b", surface_id=3))
        m.publish_pending_hot_patch("b")
        self.assertEqual(m.hot_buffer.consume().updated_surfaces[0].visual_point_ids, (7,))
        previous = m.hot_buffer.consume()
        self.assertEqual(previous.retired_surface_ids, (1,))
        self.assertEqual(previous.invalidated_visual_ids, ())

    def test_split_reindexes_frozen_surface_without_rolling_back_evidence(self) -> None:
        m = self.store
        old = m.get_surface(1)
        new = replace(old, center=[4, 0, 0], radius=0.1)
        m.record_surface_evidence(1, 77, is_hit=False)
        m.set_semantic_movability_prior(1, "semi_static_movable")
        self.assertEqual(m.upsert_surface(new).radius, old.radius)
        kept = m.replace_split_surface(new)
        self.assertEqual((kept.radius, kept.last_free_ns, kept.free_count), (0.1, 77, 1))
        self.assertEqual(kept.semantic_movability_prior, "semi_static_movable")
        self.assertEqual(kept.visual_point_ids, (7,))
        self.assertEqual(m.surfaces_in_cell(m.cell_key(old.center)), ())
        self.assertEqual(m.surfaces_in_cell(m.cell_key(new.center)), (kept,))


class TestMidtermSpatialMap(unittest.TestCase):
    """验证 pose_seq、冻结几何持续记证、删面同步失效视觉与预留快照槽位。"""

    def test_observability_metadata_is_atomic_and_ordered(self) -> None:
        """坏字段不能污染快照，新运行允许传感器时钟回退，迟到旧帧不能翻转状态。"""
        store = MidtermMapStore()
        self.assertIs(MidtermSpatialMap, MidtermMapStore)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "points_lidar.pcd").write_text("DATA ascii\n1 2 3\n", encoding="utf-8")
            base = dict(
                schema="livo_keyframe/v1", epoch=2, sequence=1, stamp_ns=50,
                T_odom_body=np.eye(4).tolist(), T_body_lidar=np.eye(4).tolist(),
                degeneracy_min_eigen=4.0, degeneracy_axis_body=[0, 1, 0],
                is_degenerate=True, weak_direction_odom=[0, 1, 0],
                fine_voxel_size_m=0.125, fine_voxel_keys=[[-3, 1, 2]],
            )

            def ingest(**overrides):
                """通过同一磁盘入口模拟不同代次或损坏的输入。"""
                text = json.dumps({**base, **overrides})
                (root / "metadata.json").write_text(text, encoding="utf-8")
                store.ingest_snapshot_bridge_dir(root)

            ingest()
            status, _ = store.read_observability_snapshot()
            self.assertEqual(status, DegeneracyStatus(50, 4.0, (0., 1., 0.), True, ((-3, 1, 2),), 0.125))
            for malformed in (
                {"weak_direction_odom": [0, 0, 0]}, {"weak_direction_odom": [1, 2]},
                {"fine_voxel_keys": [[1.5, 2, 3]]}, {"fine_voxel_size_m": 0},
                {"is_degenerate": "false"}, {"degeneracy_min_eigen": -1},
            ):
                with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                    ingest(sequence=2, stamp_ns=100, **malformed)
                self.assertIsNone(store.get_frame(2))
                self.assertIs(store.read_observability_snapshot()[0], status)
            ingest(epoch=3, stamp_ns=10, is_degenerate=False, fine_voxel_keys=[])
            current, _ = store.read_observability_snapshot()
            self.assertEqual(current, DegeneracyStatus(10, 4.0, (0., 1., 0.), False, (), 0.125))
            ingest(epoch=2, sequence=2, stamp_ns=100)
            ingest(epoch=3, stamp_ns=10)
            store.update_degeneracy_status(DegeneracyStatus(5, 0.1, (1., 0., 0.), True))
            self.assertIs(store.read_observability_snapshot()[0], current)

    def test_observability_copies_mutable_containers(self) -> None:
        """发布后的状态不能被输入容器或快照读取方原地修改。"""
        axis, keys = [1., 0., 0.], [[1, 2, 3]]
        store = MidtermMapStore()
        store.update_degeneracy_status(DegeneracyStatus(15, 0.2, axis, True, keys, 0.125))
        axis[0] = 0.
        keys[0][1] = 9
        status, _ = store.read_observability_snapshot()
        self.assertEqual(status.weak_direction_odom, (1., 0., 0.))
        self.assertEqual(status.fine_voxel_keys, ((1, 2, 3),))
        with self.assertRaises(FrozenInstanceError):
            status.is_degenerate = False
        with self.assertRaises(TypeError):
            status.fine_voxel_keys[0][1] = 0

    def test_pose_seq_frozen_evidence_and_retire_sync(self) -> None:
        m = MidtermSpatialMap(voxel_size=0.5)
        m.register_submap("s0", np.eye(4))
        orig_center = np.array([2.25, 0.25, 0.25], dtype=np.float64)
        frozen_surf = _make_surface(
            10,
            tuple(orig_center),
            (-1.0, 0.0, 0.0),
            submap_id="s0",
            frozen=True,
            source_frames=(1, 2),
        )
        m.upsert_surface(frozen_surf)

        # 改写子图全局位姿仅递增 pose_seq，绝不篡改局部表面坐标。
        new_pose = np.eye(4)
        new_pose[0, 3] = 3.5
        sp = m.update_submap_pose("s0", new_pose)
        self.assertEqual(sp.pose_seq, 1)
        np.testing.assert_allclose(m.get_surface(10).center, orig_center)

        # 试图通过普通写入覆盖冻结几何时，几何参数必须保持锁定。
        attempted = _make_surface(
            10,
            (9.0, 9.0, 9.0),
            (0.0, 1.0, 0.0),
            submap_id="s0",
            frozen=False,
            source_frames=(3,),
        )
        merged = m.upsert_surface(attempted)
        np.testing.assert_allclose(merged.center, orig_center)
        np.testing.assert_allclose(merged.normal, np.array([-1.0, 0.0, 0.0]))
        self.assertEqual(merged.source_frames, (1, 2, 3))

        # 几何冻结后仍持续刷新命中/穿空时间戳与计数。
        m.record_surface_evidence(10, 1000, is_hit=True)
        m.record_surface_evidence(10, 2000, is_hit=True)
        m.record_surface_evidence(10, 3500, is_hit=False)
        ev = m.get_surface(10)
        assert ev is not None
        self.assertEqual((ev.first_hit_ns, ev.last_hit_ns, ev.last_free_ns), (1000, 2000, 3500))
        self.assertEqual((ev.hit_count, ev.free_count), (2, 1))

        # 绑定视觉 Patch 后清退表面：索引清空、视觉引用同步失效、双缓冲收到增量包。
        m.bind_visual_patch(
            VisualPatchRef(
                visual_point_id=77,
                surface_id=10,
                submap_id="s0",
                host_frame_id=1,
                local_pos=orig_center,
            )
        )
        m.set_semantic_movability_prior(10, "semi_static_movable")
        self.assertEqual(m.get_surface(10).semantic_movability_prior, "semi_static_movable")

        invalidated = m.retire_surface(10)
        self.assertEqual(invalidated, (77,))
        self.assertFalse(m.get_visual_patch(77).valid)
        self.assertEqual(m.surfaces_in_cell(m.cell_key(orig_center)), ())

        reanchor = ReanchorProposal(
            stamp_ns=4000,
            T_odom_body=np.eye(4),
            velocity_odom=np.zeros(3),
            bg=np.zeros(3),
            ba=np.zeros(3),
            gravity_odom=np.array([0.0, 0.0, -9.81]),
            covariance_19x19=np.eye(19),
        )
        m.publish_pending_hot_patch("s0", reanchor=reanchor)
        hot = m.hot_buffer.consume()
        self.assertIsNotNone(hot)
        assert hot is not None
        self.assertEqual(hot.pose_seq, 1)
        self.assertEqual(hot.retired_surface_ids, (10,))
        self.assertEqual(hot.invalidated_visual_ids, (77,))
        self.assertIsNotNone(hot.reanchor_proposal)

        # 验证预留的只读退化/动态 Track 快照槽位。
        deg = DegeneracyStatus(5000, 0.05, (1.0, 0.0, 0.0), True)
        trk = DynamicTrackSnapshot(1, 5000, (3.0, 1.0, 0.5), (12.0, 0.0, 0.0), (4.2, 1.8, 1.5), 0.9)
        m.update_degeneracy_status(deg)
        m.update_dynamic_tracks([trk])
        got_deg, got_trks = m.read_observability_snapshot()
        self.assertEqual(got_deg, deg)
        self.assertEqual(got_trks, (trk,))


class TestThreeCoreQueries(unittest.TestCase):
    """验证跨叶支撑查、物理误差死区有序射线遍历与锚点保护共视反查。"""

    def test_cross_leaf_support_accepts_coplanar_and_rejects_gap_or_layers(self) -> None:
        m = MidtermSpatialMap(voxel_size=0.5)
        # 宿主面位于 y∈[0.0, 0.5) 体素内，射线交点在 y=0.50724（越出叶盒 7.24 mm）。
        m.upsert_surface(_make_surface(1, (2.25, 0.45, 0.25), (-1.0, 0.0, 0.0), radius=0.35))
        origin = np.array([0.0, 0.50724, 0.25])
        direction = np.array([1.0, 0.0, 0.0])

        # 无共面邻叶（如门洞间隙）：必须严格拒绝。
        self.assertIsNone(query_cross_leaf_support(m, origin, direction, max_range=10.0))

        # 邻叶存在前后分离层（x=2.50，与宿主面 x=2.25 偏移 0.25 m；radius=0.20 确保不直接命中面 2）：仍必须拒绝。
        m.upsert_surface(_make_surface(2, (2.50, 0.75, 0.25), (-1.0, 0.0, 0.0), radius=0.20))
        self.assertIsNone(query_cross_leaf_support(m, origin, direction, max_range=10.0))

        # 邻叶存在共面连续支撑（x=2.25）：跨叶查询应命中宿主面 1 并记录邻叶 3。
        m.upsert_surface(_make_surface(3, (2.25, 0.75, 0.25), (-1.0, 0.0, 0.0), radius=0.35))
        hit = query_cross_leaf_support(m, origin, direction, max_range=10.0)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.surface_id, 1)
        self.assertTrue(hit.used_cross_leaf)
        self.assertEqual(hit.neighbor_surface_id, 3)
        self.assertAlmostEqual(hit.depth, 2.25, places=6)

    def test_trace_ordered_rays_dead_zone_and_verdicts(self) -> None:
        m = MidtermSpatialMap(voxel_size=0.5)
        # 在 x=2.0、4.0、6.0 布置三层垂直面元，并在 x=3.0 布置大掠射角面（inc_cos≈0.0995 < 0.20）。
        m.upsert_surface(_make_surface(1, (2.0, 0.25, 0.25), (-1.0, 0.0, 0.0), radius=0.4))
        m.upsert_surface(_make_surface(2, (4.0, 0.25, 0.25), (-1.0, 0.0, 0.0), radius=0.4))
        m.upsert_surface(_make_surface(3, (6.0, 0.25, 0.25), (-1.0, 0.0, 0.0), radius=0.4))
        m.upsert_surface(_make_surface(4, (3.0, 0.25, 0.25), (-0.1, 1.0, 0.0), radius=0.4))  # 掠射面

        origins = np.array([0.0, 0.25, 0.25])
        directions = np.tile(np.array([[1.0, 0.0, 0.0]]), (5, 1))
        # base_sigma=0.025, hit_thresh=0.075, free_thresh=0.225
        # 射线0: 4.04 -> 面1(2.0) FREE, 面2(4.0) HIT(略在面后!), 面3(6.0) OCCLUDED, 面4 掠射 UNKNOWN
        # 射线1: 2.15 -> 面1(2.0) 落在 (0.075, 0.225] 灰色死区 -> UNKNOWN
        # 射线2: NaN  -> 无有效回波 -> 全部 UNKNOWN, safe_free_end == 0
        # 射线3: 0.0  -> 无效距离 -> 全部 UNKNOWN, safe_free_end == 0
        # 射线4: 5.5  -> 面1/2 FREE, 面3(6.0) OCCLUDED
        observed = np.array([4.04, 2.15, math.nan, 0.0, 5.5])
        outcomes = trace_ordered_rays(
            m,
            origins,
            directions,
            observed,
            sigma_r=0.02,
            sigma_pose=0.015,
            k_hit=3.0,
            k_free=3.0,
            free_margin=0.15,
            min_incidence_cos=0.20,
            max_range=10.0,
        )
        v0 = {item.surface_id: item.verdict for item in outcomes[0].verdicts}
        self.assertEqual(v0[1], RayVerdict.FREE)
        self.assertEqual(v0[4], RayVerdict.UNKNOWN)
        self.assertEqual(v0[2], RayVerdict.HIT)
        self.assertEqual(v0[3], RayVerdict.OCCLUDED)
        self.assertAlmostEqual(outcomes[0].safe_free_end, 4.04 - 0.225, places=6)

        v1 = {item.surface_id: item.verdict for item in outcomes[1].verdicts}
        self.assertEqual(v1[1], RayVerdict.UNKNOWN)

        self.assertEqual(outcomes[2].safe_free_end, 0.0)
        self.assertTrue(all(it.verdict == RayVerdict.UNKNOWN for it in outcomes[2].verdicts))
        self.assertEqual(outcomes[3].safe_free_end, 0.0)
        self.assertTrue(all(it.verdict == RayVerdict.UNKNOWN for it in outcomes[3].verdicts))

        v4 = {item.surface_id: item.verdict for item in outcomes[4].verdicts}
        self.assertEqual((v4[1], v4[2], v4[3]), (RayVerdict.FREE, RayVerdict.FREE, RayVerdict.OCCLUDED))

    def test_covisible_keyframes_pins_anchor_and_retrieves_revisit(self) -> None:
        m = MidtermSpatialMap(voxel_size=0.5)
        for fid in (1, 10, 100, 101):
            m.ingest_raw_frame(
                RawRayFrame(
                    frame_id=fid,
                    stamp_ns=fid * 100,
                    submap_id="default",
                    T_odom_body=np.eye(4),
                    T_body_lidar=np.eye(4),
                    points_lidar=np.zeros((2, 3), dtype=np.float32),
                    ray_origins_lidar=np.zeros(3, dtype=np.float32),
                )
            )
        # 老帧 10 与当前帧共视 3 个面；帧 100 覆盖 2 个；锚点帧 1 必须优先保留。
        m.upsert_surface(_make_surface(1, (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), source_frames=(10, 100)))
        m.upsert_surface(_make_surface(2, (2.0, 0.0, 0.0), (-1.0, 0.0, 0.0), source_frames=(10, 100)))
        m.upsert_surface(_make_surface(3, (3.0, 0.0, 0.0), (-1.0, 0.0, 0.0), source_frames=(10, 101)))
        selected = query_covisible_keyframes(m, (1, 2, 3), max_frames=2, pinned_frame_ids=(1,))
        self.assertEqual(selected, (1, 10))


class TestFastLivo2Patch0013AndCppRoundTrip(unittest.TestCase):
    """验证补丁 0013 暂存不污染 vendor 树，并完成 C++17 联测与 Python 端到端往返。"""

    def test_stage_and_cpp17_roundtrip(self) -> None:
        self.assertIn("0013-midterm-bridge-hooks.patch", FAST_LIVO2_BUILD_PATCHES)
        vendor_hpp = REPO_ROOT / "third_party/fast_livo2/fast_livo2_core/include/fast_livo2_core/backend/snapshot_bridge.hpp"
        self.assertNotIn("on_lio_with_rays", vendor_hpp.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            build_root = Path(td) / "stage"
            staged = stage_fast_livo2_source(REPO_ROOT / "third_party/fast_livo2", build_root)
            inc_dir = staged / "fast_livo2_core/include"
            cpp_file = staged / "fast_livo2_core/src/backend/snapshot_bridge.cpp"
            swap_hpp = inc_dir / "fast_livo2_core/backend/midterm_hot_swap.hpp"
            self.assertTrue(swap_hpp.is_file())
            self.assertIn("on_lio_with_rays", (inc_dir / "fast_livo2_core/backend/snapshot_bridge.hpp").read_text(encoding="utf-8"))

            gxx = shutil.which("g++")
            if gxx is None:
                self.skipTest("当前环境缺少 g++，跳过 C++17 联测编译")

            spool = Path(td) / "spool"
            driver = Path(td) / "driver.cpp"
            binary = Path(td) / "driver"
            driver.write_text(
                r"""
#include "fast_livo2_core/backend/midterm_hot_swap.hpp"
#include "fast_livo2_core/backend/snapshot_bridge.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    assert(argc == 2);
    // 1. 测试 SnapshotBridge::on_lio_with_rays 写出逐点束时、曝光与退化方向。
    {
        fastlivo_backend::BridgeOptions opts;
        opts.spool_directory = argv[1];
        opts.epoch = 1;
        opts.queue_capacity = 4;
        opts.max_points = 16;
        fastlivo_backend::SnapshotBridge bridge(opts);
        std::vector<fastlivo_backend::PointXYZ> pts = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}};
        std::vector<int32_t> offs = {0, 12500, 25000};
        auto pose = fastlivo_backend::identity_transform();
        bool ok = bridge.on_lio_with_rays(
            1000000000ULL, pose, pose, false, pts.size(),
            [&](size_t i) { return pts[i]; },
            [&](size_t i) { return offs[i]; },
            0.5, true, 0.12, {0.0, 1.0, 0.0});
        assert(ok);
        bridge.close();
        assert(bridge.stats().written == 1);
    }
    // 以带视觉修正、恢复、无约束、关闭保护的顺序真实序列化四份快照。
    {
        fastlivo_backend::BridgeOptions opts;
        opts.spool_directory = argv[1];
        opts.epoch = 2;
        fastlivo_backend::SnapshotBridge bridge(opts);
        auto pose = fastlivo_backend::identity_transform();
        auto read = [](size_t) { return fastlivo_backend::PointXYZ{1.f, 2.f, 3.f}; };
        fastlivo_backend::Observability weak;
        weak.is_degenerate = true;
        weak.weak_direction_odom = {1., 0., 0.};
        weak.fine_count = 2;
        weak.fine_voxel_keys[0] = {-4, 5, 2};
        weak.fine_voxel_keys[1] = {0, 0, 9};
        assert(bridge.on_lio_with_rays(2000000000ULL, pose, pose, true, 1, read,
                                       [](size_t) { return 1540; }, 2.3, true,
                                       12.5, {1., 0., 0.}, &weak));
        auto rotated = pose;
        rotated[0] = rotated[5] = 0.;
        rotated[1] = -1.;
        rotated[4] = 1.;
        assert(bridge.on_vio(2000000000ULL, true, rotated));
        fastlivo_backend::Observability healthy;
        healthy.weak_direction_odom = {0., 0., 1.};
        assert(bridge.on_lio_with_spectrum(5000000000ULL, pose, pose, false, 1, read,
                                           123456., {0., 0., 1.}, healthy));
        fastlivo_backend::Observability empty;
        empty.is_degenerate = true;
        assert(bridge.on_lio_with_spectrum(8000000000ULL, pose, pose, false, 1, read,
                                           0., {0., 0., 0.}, empty));
        assert(bridge.on_lio(11000000000ULL, pose, pose, false, 1, read));
        bridge.close();
        assert(bridge.stats().written == 4);
    }
    // 2. 测试 HotSwapChannel 双缓冲指针交换与 <1ms 延迟。
    {
        fastlivo_backend::HotSwapChannel<int, int*> channel;
        int a = 1, b = 2, c = 3;
        std::unordered_map<int, int*> live = {{10, &a}, {20, &b}};
        fastlivo_backend::HotSwapDelta<int, int*> delta;
        delta.pose_seq = 7;
        delta.stamp_ns = 123;
        delta.replacements.push_back({20, &c});
        delta.retired_keys.push_back(10);
        delta.invalidated_visual_ids.push_back(99);
        channel.publish_delta(std::move(delta));

        std::vector<int*> retired;
        std::vector<int64_t> inv_vis;
        uint64_t seq = 0;
        auto t0 = std::chrono::steady_clock::now();
        bool swapped = channel.consume_at_frame_boundary(live, retired, inv_vis, &seq);
        auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        assert(swapped);
        assert(seq == 7);
        assert(live.count(10) == 0 && live[20] == &c);
        assert(retired.size() == 2);
        assert(inv_vis.size() == 1 && inv_vis[0] == 99);
        assert(dt_us < 1000);
        std::cout << "swap_us=" << dt_us << "\n";
    }
    // 3. 测试 ReanchorStateHook 默认关闭。
    {
        fastlivo_backend::ReanchorStateHook hook;
        assert(!hook.enabled);
        std::array<double, 19> st{};
        std::array<double, 19 * 19> cov{};
        st[0] = 42.0;
        hook.stage(99, st, cov);
        std::array<double, 19> out_st{};
        std::array<double, 19 * 19> out_cov{};
        assert(!hook.try_consume(out_st, out_cov));
        hook.enabled = true;
        hook.stage(99, st, cov);
        uint64_t out_ts = 0;
        assert(hook.try_consume(out_st, out_cov, &out_ts));
        assert(out_ts == 99 && out_st[0] == 42.0);
        assert(!hook.try_consume(out_st, out_cov));
    }
    return 0;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                [gxx, "-std=c++17", "-O2", "-pthread", f"-I{inc_dir}", str(cpp_file), str(driver), "-o", str(binary)],
                check=True,
            )
            res = subprocess.run([str(binary), str(spool)], check=True, capture_output=True, text=True)
            self.assertIn("swap_us=", res.stdout)

            # 4. Python 端到端读取 C++ 导出的 kf_1_1 目录。
            m = MidtermSpatialMap()
            frame = m.ingest_snapshot_bridge_dir(spool / "kf_1_1", submap_id="s1")
            self.assertEqual(frame.frame_id, 1)
            self.assertEqual(frame.stamp_ns, 1000000000)
            self.assertEqual(frame.points_lidar.shape, (3, 3))
            self.assertEqual(frame.ray_source, "snapshot_centroids")
            self.assertIsNone(frame.beam_offsets_ns)
            assert frame.point_time_offsets_ns is not None
            np.testing.assert_array_equal(frame.point_time_offsets_ns, np.array([0, 12500, 25000], dtype=np.int64))
            self.assertAlmostEqual(frame.exposure_a, 2.0, places=6)
            self.assertAlmostEqual(frame.degeneracy_min_eigen, 0.12, places=6)
            self.assertEqual(frame.degeneracy_axis_body, (0.0, 1.0, 0.0))

            self.assertIsNone(m.read_observability_snapshot()[0])
            track = DynamicTrackSnapshot(1, 1000, (0., 0., 0.), (0., 0., 0.), (1., 1., 1.), 0.9)
            m.update_dynamic_tracks([track])
            visual = m.ingest_snapshot_bridge_dir(spool / "kf_2_1")
            self.assertEqual(visual.T_odom_body[1, 0], 1.)
            self.assertAlmostEqual(visual.exposure_a, 1.0 / 2.3)
            np.testing.assert_array_equal(visual.point_time_offsets_ns, [1540])
            weak, tracks = m.read_observability_snapshot()
            self.assertEqual(tracks, (track,))
            self.assertEqual(weak, DegeneracyStatus(
                2000000000, 12.5, (1., 0., 0.), True, ((-4, 5, 2), (0, 0, 9)), 0.125,
            ))
            m.ingest_snapshot_bridge_dir(spool / "kf_2_2")
            healthy, _ = m.read_observability_snapshot()
            self.assertEqual(healthy, DegeneracyStatus(5000000000, 123456., (0., 0., 1.), False, (), 0.125))
            m.ingest_snapshot_bridge_dir(spool / "kf_2_1")
            self.assertIs(m.read_observability_snapshot()[0], healthy)
            m.ingest_snapshot_bridge_dir(spool / "kf_2_3")
            empty, _ = m.read_observability_snapshot()
            self.assertEqual(empty, DegeneracyStatus(8000000000, 0., (0., 0., 0.), True, (), 0.125))
            m.ingest_snapshot_bridge_dir(spool / "kf_2_4")
            m.ingest_snapshot_bridge_dir(spool / "kf_2_3")
            self.assertEqual(m.read_observability_snapshot(), (None, (track,)))

        self.assertNotIn("on_lio_with_rays", vendor_hpp.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
