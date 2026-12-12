"""从帧事务到地图快照、历史存在段、四维读取与持久重放的联合验收。"""

from dataclasses import replace
import tempfile
import unittest

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.localization_mapping.semantic_mapping.causal_memory import CausalMemoryLedger
from embodied_navigation.localization_mapping.semantic_mapping.four_d_tracking import FourDObjectTracker
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.events import ObservationEvent
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.map_events import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, MapDerivedEvent, RaySample,
)
from embodied_navigation.localization_mapping.verified_map import (
    EvidenceRef, FrameEvidenceBatch, PoseRevisionBatch, VerifiedMapCore,
)


class VerifiedMapHandoffTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ledger = CausalMemoryLedger()
        self.core = self.open_map(self.ledger)
        self.tracker = FourDObjectTracker(ledger=self.ledger)
        self.base = pose_from_xyz_yaw((3, -1, 0.2), 0.3)
        self.local = pose_from_xyz_yaw((0.25, 0, 0.5), -0.4)
        self.core.publish_poses(PoseRevisionBatch("poses", 0, 1, 0,
                                                  {"object": self.base, "rays": self.base @ self.local}, "slam"))

    def open_map(self, ledger):
        return VerifiedMapCore("hall", "visits", storage_dir=self.temp.name,
                               memory_log=ledger.memory_log, voxel_m=0.25)

    def frame(self, index, *, rays=False):
        stamp = index * 130_000_000
        capture = f"c{index}"
        anchor = "rays" if rays else "object"
        ref = EvidenceRef(f"raw/{capture}", f"obs/{capture}", capture, anchor,
                          stamp, stamp, "camera", "stereo")
        # 局部测量已在宿主系；观测相机外参应保留在日志中，移交时不应再乘一次。
        observation = ObservationEvent(ref.observation_id, stamp, anchor, pose_from_xyz_yaw((0.5, 1, 0)),
                                       ref.calib_ref, (), 0)
        if rays:
            raw = LocalRayBlockEvent(ref, tuple(RaySample(str(y), (-2.0, y, 0), (2.0, y, 0))
                                                for y in (-0.2, 0.2)))
            return FrameEvidenceBatch("hall", "visits", capture, capture, (observation,), ray_blocks=(raw,))
        distribution = (("bicycle", 0.8), ("unknown", 0.2)) if index == 0 else ()
        raw = LocalObjectMeasurementEvent(ref, "bicycle-32", self.local, (0.75, 0.55, 0.35),
                                          semantic_p=distribution)
        return FrameEvidenceBatch("hall", "visits", capture, capture, (observation,), object_measurements=(raw,))

    def test_closed_replayed_retracted_and_available_historically(self):
        for i in range(9):
            batch = self.frame(i, rays=i >= 5)
            receipt = self.core.submit_frame(batch)
        closed = self.core.latest()
        obj, = closed.objects.history("bicycle-32", at_ns=4 * 130_000_000)
        self.assertEqual(obj.state, "evicted")
        self.assertEqual(closed.objects.history("bicycle-32", at_ns=5 * 130_000_000), ())
        self.assertEqual(self.core.submit_frame(batch), receipt)
        state = self.tracker.query_state()
        handoff, = state["map_handoffs"]
        tracked, = state["instances"]
        self.assertEqual((handoff.target_id, tracked.instance_id, tracked.label),
                         ("bicycle-32", "bicycle-32", "bicycle"))
        self.assertEqual(tracked.last_existence_evidence, "observed_empty_at_old_pose")
        np.testing.assert_allclose(tracked.extent_xyz, (1.5, 1.1, 0.7))
        np.testing.assert_allclose(tracked.world_center_xyz, (self.base @ self.local)[:3, 3])
        np.testing.assert_allclose(state["anchor_local_centers"]["bicycle-32"], self.local[:3, 3], atol=1e-12)
        self.assertEqual(len(self.core.memory_log), receipt.end_offset)

        # 校正射线宿主，使同一批真实射线从侧面绕开旧目标。
        revised = self.base @ self.local
        revised[1, 3] += 4
        self.core.publish_poses(PoseRevisionBatch("adjust", 1, 2, 2_000_000_000,
                                                  {"rays": revised}, "loop"))
        active, = self.core.latest().objects
        self.assertEqual((active.state, active.tau_last_ns), ("verified", None))
        self.assertEqual(self.tracker.query_state()["map_handoffs"], ())
        self.assertEqual(self.tracker.query_state()["instances"], [])
        archive = self.tracker.query_state(as_of_ns=closed.key.as_of_ns, pose_revision=1)
        self.assertEqual(archive["map_handoffs"], (handoff,))
        self.assertEqual(self.core.slice(closed.key.as_of_ns, 1, end_offset=receipt.end_offset), closed)
        retractions = [e for e in self.core.memory_log.slice() if isinstance(e, MapDerivedEvent)
                       and e.evidence_kind == "retracted" and handoff.event_id in e.supersedes]
        self.assertEqual(len(retractions), 1)

        recovered_ledger = CausalMemoryLedger()
        reopened = self.open_map(recovered_ledger)
        self.assertEqual(reopened.latest(), self.core.latest())
        recovered_tracker = FourDObjectTracker(ledger=recovered_ledger)
        self.assertEqual(recovered_tracker.query_state()["map_handoffs"], ())
        past = recovered_tracker.query_state(as_of_ns=closed.key.as_of_ns, pose_revision=1)
        self.assertEqual(past["map_handoffs"], (handoff,))
        self.assertEqual(reopened.submit_frame(batch), receipt)

    def test_handoff_time_is_local_to_its_evidence_and_pose(self):
        future = ObservationEvent("unrelated", 10_000_000_000, "object", np.eye(4), "camera", (), 0)
        self.core.submit_frame(FrameEvidenceBatch("hall", "visits", "unrelated", "unrelated", (future,)))
        for i in range(9):
            self.core.submit_frame(self.frame(i, rays=i >= 5))
        closed_at = self.core.latest().objects[0].closed_learned_ns
        handoff, = self.tracker.query_state(as_of_ns=closed_at, pose_revision=1)["map_handoffs"]
        self.assertEqual(handoff.learned_ns, closed_at)
        self.core.publish_poses(PoseRevisionBatch(
            "republished", 1, 2, closed_at + 100, {"object": self.base}, "slam"))
        event = replace(future, observation_id="another", ts_ns=future.ts_ns + 1)
        self.core.submit_frame(FrameEvidenceBatch("hall", "visits", "another", "another", (event,)))
        cold = self.open_map(CausalMemoryLedger())
        self.assertEqual(cold.latest(), self.core.latest())
        self.assertEqual(cold.latest().dynamic_tracks[0].available_ns, closed_at)

    def test_late_semantics_of_same_capture_is_one_vote_and_preserves_old_prefix(self):
        first = self.frame(0)
        for i in range(5):
            self.core.submit_frame(self.frame(i))
        previous = self.core.latest()
        old, = previous.objects
        answer = first.object_measurements[0]
        late = replace(answer, evidence=replace(answer.evidence, event_id="late-stereo", learned_ns=1_500_000_000),
                       semantic_p=(("bicycle", 0.1), ("unknown", 0.9)))
        self.core.submit_frame(replace(first, batch_id="late", observations=(), object_measurements=(late,)))
        current, = self.core.latest().objects
        self.assertAlmostEqual(dict(old.semantic_p)["bicycle"], 0.8)
        self.assertAlmostEqual(dict(current.semantic_p)["bicycle"], 0.45)
        self.assertEqual((old.state, current.state), ("verified", "verified"))
        self.assertEqual(len({ref.capture_id for ref in current.evidence}), 5)
        self.assertEqual(tuple(self.core.slice(1_000_000_000, 1).objects), (old,))
        self.assertEqual(self.core.slice(previous.key.as_of_ns, 1, end_offset=previous.key.end_offset), previous)
