"""地图事实的事务边界、可知时间与兼容归档。"""

from dataclasses import replace
import json
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import CausalMemoryLedger
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, LocalSurfaceSupportEvent, MapDerivedEvent, ObservationEvent,
    RaySample, SpatioTemporalMemoryLog, SubmapPoseEvent,
)
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.codec import decode_event, encode_event
from embodied_navigation.localization_mapping.verified_map.types import AnchorContribution, EvidenceRef


class MapIrTests(unittest.TestCase):
    def setUp(self):
        self.ref = EvidenceRef("beam", "obs", "capture", "K", 10, 30, "depth", "calib")
        self.obs = ObservationEvent("obs", 10, "K", np.eye(4), "calib", {}, 0)
        self.ray = LocalRayBlockEvent(self.ref, (RaySample("s", (1, 0, 0), (3, 0, 0)),))
        self.change = MapDerivedEvent("change", ("beam",), "desk", 0, "state_transition", 10, 40, 2)

    def test_boundaries_conflicting_retries_and_history_after_restart(self):
        ledger = CausalMemoryLedger()
        log = ledger.memory_log
        pose = SubmapPoseEvent("K", 2, 20, np.eye(4))
        log.append_batch((self.ray, pose, self.obs))
        self.assertEqual(log.append_batch((self.ray, self.obs)), ())
        self.assertEqual(tuple(log.slice(29, 2)), (pose, self.obs))
        self.assertEqual(tuple(log.slice(30, 1)), (self.ray, self.obs))
        for bad in (1, 2, 4):
            with self.assertRaises(ValueError):
                log.slice(end_offset=bad)
        with self.assertRaises(ValueError):
            log.append_batch((self.change, replace(self.ray, rays=())))
        self.assertEqual(log.commit_boundaries, (0, 3))
        late = replace(self.obs, observation_id="late", ts_ns=1)
        log.append_batch((late, self.change))
        self.assertEqual(tuple(log.slice(100, 2, end_offset=3)), (self.ray, pose, self.obs))
        self.assertNotIn(self.change, log.slice(39, 2))
        self.assertNotIn(self.change, log.slice(40, 1))
        self.assertIn(self.change, log.slice(40, 2))
        delayed_log = SpatioTemporalMemoryLog((replace(self.obs, learned_ns=25), self.ray))
        self.assertIsNone(delayed_log.slice(24).observation("obs"))
        self.assertEqual(tuple(delayed_log.slice(25)), (replace(self.obs, learned_ns=25),))
        restored = CausalMemoryLedger.from_dict(json.loads(json.dumps(ledger.to_dict()))).memory_log
        self.assertEqual(restored.commit_boundaries, log.commit_boundaries)
        for end in restored.commit_boundaries:
            self.assertEqual(tuple(restored.slice(end_offset=end)), tuple(log.slice(end_offset=end)))
            self.assertEqual(restored.slice(end_offset=end).version, log.slice(end_offset=end).version)

    def test_all_map_facts_round_trip_and_cannot_reference_the_future(self):
        segment = AnchorContribution("piece", "K", (0, 0, 0), "wall", (0.,)*9 + (1.,), 1,
                                     None, ((0.,)*3, (0.,)*3), "block", self.ref)
        patch = LocalSurfaceSupportEvent(self.ref, segment, (("a", (0.,)*3, 1.),))
        obj = LocalObjectMeasurementEvent(self.ref, "desk", np.eye(4), (1, 2, 3))
        for fact in (self.ray, patch, obj, self.change):
            self.assertEqual(decode_event(json.loads(json.dumps(encode_event(fact)))), fact)
        for bad in (replace(self.change, learned_ns=29), replace(self.change, source_event_ids=("missing",)),
                    replace(self.ray, evidence=replace(self.ref, anchor_id="elsewhere"))):
            log = SpatioTemporalMemoryLog()
            with self.assertRaises(ValueError):
                log.append_batch((self.obs, self.ray, bad))
            self.assertEqual(log.commit_boundaries, (0,))

    def test_invalid_geometry_and_handoff_reject_entire_frame(self):
        segment = AnchorContribution("piece", "K", (0, 0, 0), "wall", (0.,)*9 + (1.,), 1,
                                     None, ((0.,)*3, (0.,)*3), "block", self.ref)
        triangle = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
        for invalid in (dict(holes=(triangle,)), dict(local_polygon=triangle[:2]),
                        dict(local_polygon=triangle, holes=((),)), dict(role="room"), dict(map_role="free")):
            with self.assertRaises(ValueError):
                LocalSurfaceSupportEvent(self.ref, segment, (), **invalid)
        shape = dict(anchor_id="K", T_K_object=np.eye(4), half_axes_m=(1., 2., 3.),
                     semantic_p=(("desk", 1.),), last_positive_ns=10)
        object_ref = replace(self.ref, event_id="box")
        measurement = LocalObjectMeasurementEvent(object_ref, "lamp", np.eye(4), (1., 2., 3.))
        handoff = replace(self.change, evidence_kind="object_handoff", payload=shape)
        for bad in (handoff, replace(handoff, source_event_ids=("box",))):
            log = SpatioTemporalMemoryLog()
            with self.assertRaises(ValueError):
                log.append_batch((self.obs, self.ray, measurement, bad))
            self.assertEqual(len(log), 0)
        with self.assertRaises(ValueError):
            replace(self.change, source_event_ids=())
        with self.assertRaises(ValueError):
            replace(handoff, payload=dict(shape, half_axes_m=(-1., 1., 1.)))
        good = replace(handoff, target_id="lamp", source_event_ids=("box",))
        log = SpatioTemporalMemoryLog((self.obs, measurement, good))
        with self.assertRaises(ValueError):
            log.append_batch((replace(good, event_id="withdraw", evidence_kind="retracted", target_id="desk",
                                      source_event_ids=(), supersedes=(good.event_id,)),))
        self.assertEqual(len(log), 3)

    def test_legacy_order_only_ledger(self):
        ledger = CausalMemoryLedger()
        ledger.memory_log.append_batch((self.obs,))
        old = ledger.to_dict()
        del old["memory_events"]["boundaries"]
        restored = CausalMemoryLedger.from_dict(old)
        self.assertEqual(tuple(restored.memory_log.slice()), (self.obs,))
        self.assertEqual(restored.memory_log.commit_boundaries, (0, 1))
