"""固定前缀下的后端、四维跟踪与旧账本消费回归。"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from embodied_navigation.localization_mapping.semantic_mapping.backend_adapter import import_map_store_centroids
from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger, FourDMemoryBridge, FourDObjectTracker, FourDObservationInput, KeyframeSceneGraph,
    sync_backend_loop_update,
)
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, ObservationEvent, RaySample,
)
from embodied_navigation.localization_mapping.verified_map import (
    EvidenceRef, FrameEvidenceBatch, PoseRevisionBatch, VerifiedMapCore, planning_effect, static_gate_weight,
)


class VerifiedConsumerTests(unittest.TestCase):
    def test_deferred_query_is_pure_for_log_and_associations(self):
        tracker = FourDObjectTracker()
        obs = FourDObservationInput("delayed", 100, "a", "chair", (1, 0, 0), (1, 1, 1), system_learned_ns=500)
        tracker.step_observations((obs,), step_time_ns=100)
        before = tracker.ledger.to_dict()
        self.assertEqual(tracker.query_state(as_of_ns=499)["instances"], [])
        for _ in range(2):
            state = tracker.query_state(as_of_ns=500)
            self.assertEqual([o.observation_ids for o in state["instances"]], [("delayed",)])
            self.assertEqual(tracker.ledger.to_dict(), before)
            self.assertEqual(tracker.resolve_instances_for_observation("delayed"), ())
        tracker.step_observations((), step_time_ns=501)
        self.assertEqual(tracker.resolve_instances_for_observation("delayed"), ("inst_0001",))

    def test_saved_map_store_only_recovers_local_centroid_hits(self):
        store = MapStore(voxel_m=1.)
        world, extrinsic = np.eye(4), np.eye(4)
        world[0, 3], extrinsic[1, 3] = 1.5, .2
        store.add(Keyframe((0, 13), 10, world, extrinsic,
                           np.array([[1.1, .20, .50], [1.3, .22, .51]])), world, np.ones(1))
        with tempfile.TemporaryDirectory() as directory:
            store.save(Path(directory))
            recovered = MapStore.load(Path(directory))
        core = VerifiedMapCore("legacy", "session")
        start = core.latest().key
        kwargs = dict(base=start, pose_revision=1, published_ns=100, batch_id="archive")
        receipts = import_map_store_centroids(recovered, core, **kwargs)
        self.assertEqual(import_map_store_centroids(recovered, core, **kwargs), receipts)
        old = core.slice(99, 1)
        self.assertEqual((len(old.voxels), len(old.rays)), (0, 0))
        snapshot = core.latest()
        ray, = snapshot.rays
        self.assertIsNone(ray.origin_W)
        np.testing.assert_allclose(ray.endpoint_W, (2.7, .41, .505))
        voxel, = snapshot.voxels
        self.assertEqual((voxel.occupancy, voxel.hit_captures, voxel.clear_since_hit), ("occupied", 1, 0))
        self.assertFalse(snapshot.coverage.rays_available)
        self.assertIn("no_trusted_rays", snapshot.coverage.missing_reasons)

    def test_parallel_consumers_pose_publication_and_refusal(self):
        scene = KeyframeSceneGraph()
        core = VerifiedMapCore("map", "session")
        pose = np.eye(4)
        pose[0, 3] = .3
        batch = PoseRevisionBatch("loop", 0, 1, 20, {"1:2": pose}, "loop")
        result = sync_backend_loop_update(scene, {(1, 2): pose}, map_sink=core, pose_batch=batch)
        self.assertEqual(result["end_offset"], core.latest().key.end_offset)
        self.assertEqual(result["revision"], core.latest().key.pose_revision)
        np.testing.assert_equal(scene.keyframe_poses["1:2"], np.array(core.latest().anchors["1:2"]))
        with self.assertRaises(ValueError):
            sync_backend_loop_update(scene, {(1, 3): pose}, map_sink=core,
                                     pose_batch=replace(batch, batch_id="conflict", anchor_poses={"1:3": pose}))
        self.assertNotIn("1:3", scene.keyframe_poses)
        self.assertNotIn("1:3", core.latest().anchors)

    def test_evicted_furniture_handoff_uses_one_anchor_transform_and_one_delta(self):
        ledger = CausalMemoryLedger()
        core = VerifiedMapCore("map", "session", memory_log=ledger.memory_log)
        base = np.eye(4)
        base[0, 3] = .3
        camera = np.eye(4)
        camera[1, 3] = .8
        box = np.eye(4)
        box[:3, 3] = (2, 0, 1)
        core.publish_poses(PoseRevisionBatch("initial", 0, 1, 1, {"a": base, "r": base}, "source"))
        for i in range(9):
            ts = 100 + i * 125_000_000
            oid = "camera-" + str(i)
            anchor = "a" if i < 5 else "r"
            ref = EvidenceRef("event-" + oid, oid, oid, anchor, ts, ts, "depth", "calibration")
            obs = ObservationEvent(oid, ts, anchor, camera, ref.calib_ref, {}, 0)
            frame = FrameEvidenceBatch("map", "session", oid, oid, (obs,))
            if i < 5:
                obj = LocalObjectMeasurementEvent(ref, "parked-cart", box, (.7, .45, .3),
                                                  semantic_p=(("cart", .85), ("unknown", .15)))
                frame = replace(frame, object_measurements=(obj,))
            else:
                rays = tuple(RaySample(str(j), (0, y, 1), (4, y, 1)) for j, y in enumerate((-.2, .2)))
                frame = replace(frame, ray_blocks=(LocalRayBlockEvent(ref, rays),))
            receipt = core.submit_frame(frame)
            self.assertEqual(receipt, core.submit_frame(frame))
            if i == 0:
                self.assertEqual(planning_effect(core.latest().objects[0].state), "immediate_obstacle_no_support")
            if i == 4:
                self.assertEqual(static_gate_weight(core.latest().objects[0].state), 1.)
        committed = core.latest()
        self.assertEqual(committed.objects[0].state, "evicted")
        tracker = FourDObjectTracker(ledger=ledger)
        active_bridge = FourDMemoryBridge()
        self.assertEqual(active_bridge.sync_from_tracker(tracker)["marked_stale"], 1)
        for consumer in (tracker, FourDObjectTracker(ledger=CausalMemoryLedger.from_dict(
                json.loads(json.dumps(ledger.to_dict()))))):
            state = consumer.query_state()
            handoff, = state["map_handoffs"]
            self.assertEqual(handoff.target_id, "parked-cart")
            self.assertEqual(handoff.payload["semantic_p"], committed.objects[0].semantic_p)
            record, = state["instances"]
            self.assertEqual(record.label, "cart")
            np.testing.assert_allclose(record.world_center_xyz, (2.3, 0, 1))
            self.assertEqual(record.last_existence_evidence, "observed_empty_at_old_pose")
            bridge = FourDMemoryBridge()
            self.assertEqual(bridge.sync_from_tracker(consumer)["marked_stale"], 1)
            self.assertEqual(bridge.sync_from_tracker(consumer)["emitted_deltas"], ())
        moved = base.copy()
        moved[1, 3] += 4.0
        core.publish_poses(PoseRevisionBatch("loop", 1, 2, ts + 1, {"r": moved}, "loop"))
        self.assertEqual(core.latest().objects[0].state, "verified")
        self.assertEqual(tracker.query_state()["map_handoffs"], ())
        self.assertEqual(active_bridge.sync_from_tracker(tracker)["marked_stale"], 0)
        self.assertFalse(active_bridge.is_instance_stale("parked-cart"))
        self.assertTrue(active_bridge.is_instance_stale("parked-cart", pose_revision=1))
        self.assertEqual(len(tracker.query_state(pose_revision=1)["map_handoffs"]), 1)
        historical = core.slice(committed.key.as_of_ns, 1, end_offset=committed.key.end_offset)
        self.assertEqual(tuple(historical.objects), tuple(committed.objects))
