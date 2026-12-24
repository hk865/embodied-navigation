"""验证帧边界只读出口不串时、不改写历史、不接入控制与仿真。"""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import (
    DegeneracyStatus, MidtermMapStore, ShadowClusterCandidate, ShadowMidtermTracker, SurfaceElement, SurfaceTrust,
)
from embodied_navigation.localization_mapping.midterm_map.readout import MidtermSnapshot, read_midterm_snapshot
from embodied_navigation.localization_mapping.midterm_map.revision_bridge import PoseRevision


class MidtermReadoutTests(unittest.TestCase):
    """以可重复的球形目标和光学边界验证只读语义。"""

    def setUp(self):
        """保持当前点列、面元与上次已确认修订相互独立。"""
        self.store = MidtermMapStore()
        self.tracker = ShadowMidtermTracker()
        xyz = np.random.default_rng(35).normal(0, .25, (24, 3)) + [4., 0., .7]
        self.candidate = ShadowClusterCandidate(
            xyz, xyz.mean(axis=0), np.ptp(xyz, axis=0), np.arange(24), np.ones(24, bool),
            6, 8, 24, .25, surface_refs=((11, 80),),
        )
        self.tracking = self.tracker.update([self.candidate], 100, 25)
        self.surface = SurfaceElement(
            11, "hall", np.array([4., 0., 0.]), np.array([1., 0., 0.]), .5, np.eye(3), 24,
            first_hit_ns=40, last_hit_ns=95, trust=SurfaceTrust.SPECULAR_MIRROR,
        )
        self.store.upsert_surface(self.surface)
        self.status = DegeneracyStatus(99, .02, (1., 0., 0.), True, ((1, 2, 3),), .125)
        self.store.update_degeneracy_status(self.status)
        self.revision = PoseRevision(3, 90, np.eye(4), np.eye(4))

    def test_all_sources_without_consuming_hot_patch(self):
        """读取不推进跟踪、清空快照槽或消费等待热换的面元。"""
        patch = self.store.publish_pending_hot_patch("hall")
        for _ in range(2):
            result = read_midterm_snapshot(
                self.store, self.tracking, as_of_ns=100, surface_ids=[11, 12], revision=self.revision,
            )
            self.assertIsInstance(result, MidtermSnapshot)
            self.assertIs(result.tracking, self.tracking)
            self.assertEqual(result.tracking.point_track_ids.shape, (25,))
            self.assertGreater(len(result.tracking.active_snapshots[0].occupied_voxel_keys), 0)
            self.assertEqual(result.surface_trust, {11: SurfaceTrust.SPECULAR_MIRROR, 12: SurfaceTrust.UNKNOWN})
            self.assertIs(result.observability, self.status)
            self.assertEqual((result.pose_revision, result.revision_stamp_ns), (3, 90))
            self.assertEqual(self.store.read_observability_snapshot(), (self.status, ()))
            self.assertEqual(self.tracker.active_count, 1)
            self.assertEqual(self.store.hot_buffer.published_count, 1)
            self.assertEqual(self.store.hot_buffer.consumed_count, 0)
        self.assertIs(self.store.hot_buffer.consume(), patch)
        self.store.retire_surface(11)
        self.assertIs(result.surface_trust[11], SurfaceTrust.SPECULAR_MIRROR)
        self.assertIs(read_midterm_snapshot(self.store, self.tracking, as_of_ns=100,
                                            surface_ids=[11]).surface_trust[11], SurfaceTrust.UNKNOWN)

    def test_reader_cannot_mutate_track_or_reenable_writes(self):
        """重新打开数组写权限也必须失败，原始候选数组仍归传感器生产端所有。"""
        result = read_midterm_snapshot(self.store, self.tracking, as_of_ns=100, surface_ids=[11])
        track = result.tracking.active_snapshots[0]
        for array in (track.point_indices, self.tracking.candidate_mask, self.tracking.confirmed_delete_mask,
                      self.tracking.point_track_ids, self.tracking.candidate_track_ids):
            with self.subTest(dtype=array.dtype), self.assertRaises(ValueError):
                array[0] = 0
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        self.candidate.point_indices[:] = 0
        np.testing.assert_array_equal(track.point_indices, np.arange(24))
        with self.assertRaises(FrozenInstanceError):
            track.evidence.void_frames = 0
        with self.assertRaises(TypeError):
            track.evidence.birth_surface_refs[0][0] = 5
        with self.assertRaises(TypeError):
            result.surface_trust[11] = SurfaceTrust.SOLID
        with self.assertRaises(FrozenInstanceError):
            result.pose_revision = 77

    def test_new_evidence_cannot_rewrite_previous_readout(self):
        """已交付的证据不会被下一帧的二次穿空、权重及来源引用更新。"""
        first = self.tracking.active_snapshots[0]
        candidate = replace(self.candidate, surface_refs=((12, 110),))
        latest = self.tracker.update([candidate], 200_000_100, 25).active_snapshots[0]
        self.assertEqual(first.track_id, latest.track_id)
        self.assertEqual(first.evidence.birth_surface_refs, ((11, 80),))
        self.assertEqual(latest.evidence.birth_surface_refs, ((11, 80), (12, 110)))
        self.assertEqual((first.evidence.void_frames, first.evidence.n_eff), (1, 1.0))
        self.assertEqual((latest.evidence.void_frames, latest.evidence.n_eff), (2, 2.0))

    def test_mixed_clocks_and_empty_frames(self):
        """禁止跨帧重用点序，已更新到未来的单槽信息不能用于当前帧。"""
        self.store.update_degeneracy_status(replace(self.status, stamp_ns=101))
        self.store.upsert_surface(replace(self.surface, last_free_ns=101))
        result = read_midterm_snapshot(
            self.store, self.tracking, as_of_ns=100, surface_ids=[11],
            revision=replace(self.revision, stamp_ns=101),
        )
        self.assertIsNone(result.observability)
        self.assertIsNone(result.pose_revision)
        self.assertIsNone(result.revision_stamp_ns)
        self.assertIs(result.surface_trust[11], SurfaceTrust.UNKNOWN)
        empty = ShadowMidtermTracker().update([], 101, 30)
        self.assertEqual(empty.stamp_ns, 101)
        with self.assertRaises(ValueError):
            read_midterm_snapshot(self.store, empty, as_of_ns=100)
        with self.assertRaises(ValueError):
            read_midterm_snapshot(self.store, self.tracking, as_of_ns=101)
        with self.assertRaises(ValueError):
            read_midterm_snapshot(self.store, replace(self.tracking, stamp_ns=101), as_of_ns=101)
        valid = read_midterm_snapshot(self.store, empty, as_of_ns=101, surface_ids=[11])
        self.assertEqual(valid.observability.stamp_ns, 101)
        self.assertIs(valid.surface_trust[11], SurfaceTrust.SPECULAR_MIRROR)
        self.assertEqual(valid.tracking.point_track_ids.shape, (30,))

    def test_readout_import_and_call_are_passive(self):
        """新进程只读空帧，不加载上层运行时、实验、仿真、控制或 ROS。"""
        program = """
import sys
sys.path.insert(0, 'src')
from embodied_navigation.localization_mapping.midterm_map import MidtermMapStore, ShadowMidtermTracker
from embodied_navigation.localization_mapping.midterm_map.readout import read_midterm_snapshot
read_midterm_snapshot(MidtermMapStore(), ShadowMidtermTracker().update([], 1, 0), as_of_ns=1)
forbidden = ('embodied_navigation.agent', 'embodied_navigation.simulation',
             'embodied_navigation.navigation', 'embodied_navigation.robot', 'experiments', 'rclpy')
loaded = [name for name in sys.modules if any(name == key or name.startswith(key + '.') for key in forbidden)]
if loaded:
    raise AssertionError(loaded)
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", program], check=True,
                       cwd=Path(__file__).resolve().parents[2])


if __name__ == "__main__":
    unittest.main()
