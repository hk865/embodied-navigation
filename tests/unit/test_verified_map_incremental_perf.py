"""验证 VerifiedMapCore 增量 O(dirty) 提交的位级等价性、惰性空间索引并发安全性及 60 帧性能。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
import time
import unittest

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, pose_from_xyz_yaw
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.events import ObservationEvent
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.map_events import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, LocalSurfaceSupportEvent, MapDerivedEvent, RaySample,
)
from embodied_navigation.localization_mapping.verified_map import (
    AnchorContribution, EvidenceRef, FrameEvidenceBatch, PoseRevisionBatch, VerifiedMapCore,
)
from embodied_navigation.localization_mapping.verified_map.moments import accumulate_moments
from embodied_navigation.localization_mapping.verified_map.projection import Projection
from embodied_navigation.localization_mapping.verified_map.spatial_index import (
    SpatialIndex, bounds_of_points, cell_of,
)


VOXEL = 0.15
ORIGIN = (0.0, 0.0, 0.0)


def _make_surface_event(anchor, capture, ts, points, normal, component, role, *, include_members=True):
    """构造单帧局部平面支持事件及其观测事件。"""
    obs_id = f"obs-{capture}"
    ref = EvidenceRef(f"surf-{capture}", obs_id, capture, anchor, ts, ts, "lidar", "calib")
    obs = ObservationEvent(obs_id, ts, anchor, np.eye(4), ref.calib_ref, (), 0)
    pts = np.asarray(points, dtype=float)
    members = tuple((str(i), tuple(p), 1.0) for i, p in enumerate(pts))
    block_digest = sha256(json.dumps(members, separators=(",", ":")).encode()).hexdigest()
    contrib = AnchorContribution(
        ref.event_id, anchor, cell_of(pts[0], ORIGIN, VOXEL), component,
        accumulate_moments(pts), len(pts), normal, bounds_of_points(pts), block_digest, ref,
    )
    fact = LocalSurfaceSupportEvent(
        ref, contrib, members if include_members else (), role=role, physical_group_id=component,
    )
    return obs, fact


def _snapshot_signature(snapshot):
    """提取除变更包围盒与快照键之外的完整几何与覆盖签名。"""
    return (
        dict(snapshot.anchors),
        snapshot.surfaces.entries(),
        snapshot.voxels.entries(),
        snapshot.objects.entries(),
        snapshot.rays.entries(),
        snapshot.dynamic_tracks.entries(),
        snapshot.coverage,
    )


def _active_conclusions(memory_log):
    """从日志重放当前仍有效（未撤回）的地图结论键值与内容。"""
    latest = {}
    for event in memory_log.slice():
        if isinstance(event, MapDerivedEvent) and event.event_id.startswith("map-conclusion-"):
            latest[event.payload["claim_key"]] = event
    return {
        key: (ev.evidence_kind, ev.source_event_ids, ev.target_id, ev.generation, ev.payload)
        for key, ev in latest.items() if ev.evidence_kind != "retracted"
    }


class IncrementalPerfAndEquivalenceTests(unittest.TestCase):
    def test_spatial_index_lazy_bvh_thread_safety_and_immutability(self):
        rng = np.random.default_rng(2026)
        lows = rng.uniform(-5.0, 5.0, (400, 3))
        highs = lows + rng.uniform(0.1, 1.0, (400, 3))
        boxes = np.stack((lows, highs), axis=1)
        index = SpatialIndex(enumerate(boxes))
        # 构造后尚未触发查询，应处于惰性未建树状态。
        self.assertIsNone(index._root)
        self.assertIsNone(index._order)
        self.assertIsNone(index._history)
        self.assertEqual(len(index), 400)
        self.assertEqual(index[:3], (0, 1, 2))
        self.assertEqual(tuple(index), tuple(range(400)))
        self.assertIsNone(index._root)

        with self.assertRaises(FrozenInstanceError):
            index._order = ()

        queries = [(rng.uniform(-5.0, 5.0, 3), np.zeros(3)) for _ in range(16)]
        queries = [(a, a + rng.uniform(0.5, 3.0, 3)) for a, _ in queries]
        expected = [tuple(np.flatnonzero(np.all((lows <= b) & (a <= highs), axis=1))) for a, b in queries]

        def worker():
            return [index.within((a, b)) for a, b in queries]

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker) for _ in range(4)]
            for future in futures:
                self.assertEqual(future.result(), expected)

        self.assertIsNotNone(index._root)
        self.assertIsNotNone(index._order)
        self.assertEqual(index, SpatialIndex(enumerate(boxes)))

    def test_incremental_commits_match_from_scratch_and_slice_every_step(self):
        core = VerifiedMapCore("map", "inc-eq", voxel_m=VOXEL)
        pose_a = pose_from_xyz_yaw((0.0, 0.0, 0.0))
        pose_b = pose_from_xyz_yaw((0.30, 0.0, 0.0))
        pose_c = pose_from_xyz_yaw((0.0, 0.0, 0.0))

        def assert_step_exact(step_label):
            snap = core.latest()
            replayed = core.slice(snap.key.as_of_ns, snap.key.pose_revision, end_offset=snap.key.end_offset)
            self.assertEqual(replayed, snap, msg=f"slice mismatch at {step_label}")
            prefix = core.memory_log.slice()
            scratch = Projection().build(prefix, snap.key, core.settings, previous=None)
            self.assertEqual(_snapshot_signature(snap), _snapshot_signature(scratch.snapshot),
                             msg=f"scratch mismatch at {step_label}")
            # 确认增量推导的激活结论与全量重放结论一致。
            scratch_keys = set(scratch.claims.keys())
            self.assertEqual(set(_active_conclusions(core.memory_log).keys()), scratch_keys,
                             msg=f"derived claim mismatch at {step_label}")
            if len(snap.surfaces):
                query = snap.surfaces[0].support_bounds_W
                self.assertEqual(snap.surfaces.within(query), scratch.snapshot.surfaces.within(query))
            if len(snap.objects):
                eid = snap.objects[0].entity_id
                self.assertEqual(snap.objects.history(eid), scratch.snapshot.objects.history(eid))

        # 1. 在位姿发布前先提交悬空锚点事实，以及缺失成员块的跨体素面片。
        obs_unloc, surf_unloc = _make_surface_event(
            "D", "unloc-0", 50,
            [(0.04, 0.04, 0.04), (0.08, 0.04, 0.04), (0.04, 0.08, 0.04), (0.08, 0.08, 0.04)],
            (0.0, 0.0, 1.0), "floor-d", "floor",
        )
        core.submit_frame(FrameEvidenceBatch("map", "inc-eq", "b-unloc", "unloc-0",
                                             observations=(obs_unloc,), local_support=(surf_unloc,)))
        assert_step_exact("unlocated_anchor")

        # 2. 发布 A/B/C 位姿，保留 D 未定位。
        core.publish_poses(PoseRevisionBatch("p-1", 0, 1, 60, {"A": pose_a, "B": pose_b, "C": pose_c}, "slam"))
        assert_step_exact("pose_rev_1")

        # 3. 跨桶面片先不带 members，随后同块补齐 members 以解锁历史事件。
        split_pts = [(0.12, 0.04, 0.04), (0.18, 0.04, 0.04), (0.12, 0.08, 0.04), (0.18, 0.08, 0.04)]
        obs_miss, surf_miss = _make_surface_event(
            "A", "miss-0", 100, split_pts, (0.0, 0.0, 1.0), "split-slab", "floor", include_members=False,
        )
        core.submit_frame(FrameEvidenceBatch("map", "inc-eq", "b-miss", "miss-0",
                                             observations=(obs_miss,), local_support=(surf_miss,)))
        assert_step_exact("missing_block")

        obs_fill, surf_fill = _make_surface_event(
            "A", "fill-0", 250_000_000, split_pts, (0.0, 0.0, 1.0), "split-slab", "floor", include_members=True,
        )
        core.submit_frame(FrameEvidenceBatch("map", "inc-eq", "b-fill", "fill-0",
                                             observations=(obs_fill,), local_support=(surf_fill,)))
        assert_step_exact("unlocked_block")

        # 4. 补发 D 位姿解锁悬空事实，并累计 A 的墙面观测至 verified。
        core.publish_poses(PoseRevisionBatch("p-2", 1, 2, 300_000_000, {"D": pose_a}, "slam"))
        assert_step_exact("unlock_anchor_d")

        wall_pts = [(0.375, y, z) for y in (0.05, 0.08, 0.10) for z in (0.04, 0.07, 0.10)]
        for i in range(5):
            ts = 400_000_000 + i * 140_000_000
            obs, surf = _make_surface_event("A", f"wall-{i}", ts, wall_pts, (1.0, 0.0, 0.0), "wall-1", "wall")
            core.submit_frame(FrameEvidenceBatch("map", "inc-eq", f"b-wall-{i}", f"wall-{i}",
                                                 observations=(obs,), local_support=(surf,)))
            assert_step_exact(f"wall_{i}")

        # 5. 物体观测进入 verified，再经射线穿空逐出为 dynamic_track，最后重现生成第 1 代。
        obj_world = pose_from_xyz_yaw((1.20, 0.50, 0.30), 0.25)
        for i in range(5):
            ts = 1_200_000_000 + i * 130_000_000
            cap = f"obj-{i}"
            obs = ObservationEvent(f"obs-{cap}", ts, "A", np.eye(4), "calib", (), 0)
            ref = EvidenceRef(f"ev-{cap}", obs.observation_id, cap, "A", ts, ts, "rgbd", "calib")
            meas = LocalObjectMeasurementEvent(
                ref, "cart-1", inverse_transform(pose_a) @ obj_world, (0.35, 0.25, 0.20),
                semantic_p=(("cart", 0.9), ("unknown", 0.1)),
            )
            core.submit_frame(FrameEvidenceBatch("map", "inc-eq", f"b-{cap}", cap,
                                                 observations=(obs,), object_measurements=(meas,)))
            assert_step_exact(f"obj_hit_{i}")

        for i in range(4):
            ts = 2_000_000_000 + i * 130_000_000
            cap = f"clear-{i}"
            obs = ObservationEvent(f"obs-{cap}", ts, "C", np.eye(4), "calib", (), 0)
            ref = EvidenceRef(f"ev-{cap}", obs.observation_id, cap, "C", ts, ts, "lidar", "calib")
            rays = (
                RaySample("r0", (0.20, 0.50, 0.30), (2.20, 0.50, 0.30)),
                RaySample("r1", (0.20, 0.65, 0.30), (2.20, 0.65, 0.30)),
                RaySample("wall-clr", (0.20, 0.075, 0.075), (0.60, 0.075, 0.075)),
            )
            core.submit_frame(FrameEvidenceBatch("map", "inc-eq", f"b-{cap}", cap,
                                                 observations=(obs,), ray_blocks=(LocalRayBlockEvent(ref, rays),)))
            assert_step_exact(f"ray_clear_{i}")

        # 6. 通过回环位姿修正移走射线锚点 C，撤回物体逐出交接，随后重现第 1 代或跨新位置观测。
        moved_c = pose_from_xyz_yaw((0.0, 5.0, 0.0))
        core.publish_poses(PoseRevisionBatch("p-3", 2, 3, 2_700_000_000, {"C": moved_c, "A": pose_from_xyz_yaw((0.02, 0.0, 0.0))}, "loop"))
        assert_step_exact("pose_reprojection_retract")

        # 7. 在不变的位姿上再次提交新位置的物体测量并重新验证。
        obs_re = ObservationEvent("obs-reappear", 2_900_000_000, "B", np.eye(4), "calib", (), 0)
        ref_re = EvidenceRef("ev-reappear", obs_re.observation_id, "reappear", "B", 2_900_000_000, 2_900_000_000, "rgbd", "calib")
        meas_re = LocalObjectMeasurementEvent(
            ref_re, "cart-1", inverse_transform(pose_b) @ pose_from_xyz_yaw((4.0, 0.5, 0.3)), (0.35, 0.25, 0.20),
        )
        core.submit_frame(FrameEvidenceBatch("map", "inc-eq", "b-reappear", "reappear",
                                             observations=(obs_re,), object_measurements=(meas_re,)))
        assert_step_exact("object_new_generation")

    def test_sixty_frame_workload_stays_linear_without_quadratic_growth(self):
        core = VerifiedMapCore("map", "perf-60", voxel_m=VOXEL)
        anchors = {f"submap-{k}": pose_from_xyz_yaw((k * 0.5, 0.0, 0.0)) for k in range(4)}
        core.publish_poses(PoseRevisionBatch("poses-1", 0, 1, 1, anchors, "slam"))

        latencies = []
        pose_latencies = []
        pose_rev = 1
        for frame_idx in range(60):
            ts = (frame_idx + 1) * 150_000_000
            anchor = f"submap-{frame_idx % 4}"
            cap = f"f-{frame_idx:03d}"
            obs = ObservationEvent(f"obs-{cap}", ts, anchor, np.eye(4), "calib", (), 0)

            # 每帧提交 4 个跨不同体素的局部面片（累计约 240 个面片簇）。
            supports = []
            for p_idx in range(4):
                cx = frame_idx * 0.15 + 0.075
                cy = p_idx * 0.30 + 0.075
                pts = [(cx - 0.02 + dx, cy - 0.02 + dy, 0.075) for dx in (0.0, 0.02, 0.04) for dy in (0.0, 0.02, 0.04)]
                pts_arr = np.asarray(pts, dtype=float)
                members = tuple((str(i), tuple(p), 1.0) for i, p in enumerate(pts_arr))
                block_digest = sha256(json.dumps(members, separators=(",", ":")).encode()).hexdigest()
                ref_s = EvidenceRef(f"s-{cap}-{p_idx}", obs.observation_id, cap, anchor, ts, ts, "lidar", "calib")
                contrib = AnchorContribution(
                    ref_s.event_id, anchor, cell_of(pts_arr[0], ORIGIN, VOXEL), f"floor-{p_idx}",
                    accumulate_moments(pts_arr), len(pts_arr), (0.0, 0.0, 1.0),
                    bounds_of_points(pts_arr), block_digest, ref_s,
                )
                supports.append(LocalSurfaceSupportEvent(ref_s, contrib, members, role="floor", physical_group_id=f"floor-{p_idx}"))

            # 每帧由移动传感器发射 80 条局部清除射线，并在第 20..23 帧穿透物体内芯以触发逐出。
            ref_r = EvidenceRef(f"r-{cap}", obs.observation_id, cap, anchor, ts, ts, "lidar", "calib")
            local_x0 = frame_idx * 0.15 - 0.10
            local_x1 = frame_idx * 0.15 + 0.85
            ray_list = [
                RaySample(
                    f"ray-{j}",
                    (local_x0, (j % 8) * 0.15 + 0.075, 0.075),
                    (local_x1, (j % 8) * 0.15 + 0.075, 0.075),
                )
                for j in range(78)
            ]
            # 补充两条穿空射线，在第 20..23 帧清除早先观测的物体与历史单元格。
            clr_x0, clr_x1 = (0.0, 2.0) if 20 <= frame_idx <= 23 else (local_x0, local_x1)
            ray_list.append(RaySample("ray-78", (clr_x0, 0.25, 0.25), (clr_x1, 0.25, 0.25)))
            ray_list.append(RaySample("ray-79", (clr_x0, 0.35, 0.25), (clr_x1, 0.35, 0.25)))
            ray_block = LocalRayBlockEvent(ref_r, tuple(ray_list))

            # 第 0..4 帧附带物体观测，随后在第 20 帧与第 40 帧验证局部穿空与更新开销。
            obj_events = ()
            if frame_idx < 5:
                ref_o = EvidenceRef(f"o-{cap}", obs.observation_id, cap, anchor, ts, ts, "rgbd", "calib")
                obj_pose = inverse_transform(anchors[anchor]) @ pose_from_xyz_yaw((1.0, 0.30, 0.25))
                obj_events = (LocalObjectMeasurementEvent(ref_o, "chair-0", obj_pose, (0.30, 0.25, 0.25)),)

            batch = FrameEvidenceBatch(
                "map", "perf-60", f"batch-{cap}", cap,
                observations=(obs,), local_support=tuple(supports),
                ray_blocks=(ray_block,), object_measurements=obj_events,
            )
            t0 = time.perf_counter()
            core.submit_frame(batch)
            latencies.append(time.perf_counter() - t0)

            if frame_idx in (15, 30, 45):
                pose_rev += 1
                moved = {anchor: pose_from_xyz_yaw(((frame_idx % 4) * 0.5 + 0.03 * pose_rev, 0.0, 0.0))}
                anchors.update(moved)
                t_p = time.perf_counter()
                core.publish_poses(PoseRevisionBatch(f"poses-{pose_rev}", pose_rev - 1, pose_rev, ts + 1, moved, "slam"))
                pose_latencies.append(time.perf_counter() - t_p)

        snap = core.latest()
        self.assertEqual(len(snap.rays), 60 * 80)
        self.assertLess(latencies[59], 0.15, f"frame 59 latency too high: {latencies[59]:.4f}s (frame 0: {latencies[0]:.4f}s)")
        self.assertLess(max(latencies[10:]), 0.15, f"tail commit latencies too high: max={max(latencies[10:]):.4f}s")
        self.assertLess(max(pose_latencies), 0.25, f"pose update latency too high: {pose_latencies}")


if __name__ == "__main__":
    unittest.main()
