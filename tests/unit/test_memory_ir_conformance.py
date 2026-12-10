"""时空记忆写入、历史读隔离、派生视图与并发契约。"""

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from statistics import quantiles
from threading import Barrier
from time import perf_counter_ns
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger, FourDObjectTracker, FourDObservationInput, memory_ir,
)
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import (
    EntityObservationEvent, FourDTrackView, ObservationEvent, OccupancyGridView,
    OfflineMeshReconView, RetrievalIndexView, SpatioTemporalMemoryLog, StateTransitionEvent,
    StopVerificationView, SubmapPoseEvent, TopologyEdgeEvent, TopologyRegionView,
)


def frame(key="frame", ts=10):
    return ObservationEvent(key, ts, "room", np.eye(4), "camera", {"rgb": [key]}, 0)


def detection():
    return EntityObservationEvent("det", "chair-1", "frame", 10, 15, (1, 2, 0),
                                  (1, 1, 1), "Chair", 0.9, "embedding", {"motion": "static"})


def pose(revision, ts):
    matrix = np.eye(4)
    matrix[0, 3] = revision
    return SubmapPoseEvent("room", revision, ts, matrix)


class MemoryContractSuite(unittest.TestCase):
    def test_monotonic_version_and_immutable_idempotent_replay(self):
        media = {"rgb": ["first"]}
        matrix = np.eye(4)
        obs = ObservationEvent("frame", 10, "room", matrix, "calib", media, 0)
        log = SpatioTemporalMemoryLog()
        self.assertEqual(log.append_batch((obs, obs)), (obs,))
        media["rgb"].append("second")
        matrix[0, 3] = 42
        self.assertEqual(obs.media_refs["rgb"], ("first",))
        self.assertEqual(np.asarray(obs.T_submap_obs)[0, 3], 0)
        with self.assertRaises(FrozenInstanceError):
            obs.ts_ns = 11
        with self.assertRaises(TypeError):
            obs.media_refs["rgb"] = ()
        self.assertEqual(log.version, (10, 0))
        self.assertEqual(log.append_batch([replace(obs)]), ())
        log.append_batch([pose(2, 14), detection()])
        self.assertEqual(log.version, (15, 2))
        log.append_batch([frame("late", 2)])
        self.assertEqual(log.version, (15, 2))
        with self.assertRaises(ValueError):
            log.append_batch([frame("orphan"), replace(obs, action_epoch=1)])
        with self.assertRaises(ValueError):
            log.append_batch([pose(1, 20)])
        self.assertIsNone(log.slice().observation("orphan"))
        self.assertIs(log.slice().observation("frame"), obs)

    def test_two_clocks_and_append_boundary(self):
        obs, entity, initial, revised = frame(), detection(), pose(1, 8), pose(2, 25)
        log = SpatioTemporalMemoryLog([entity, obs, initial])
        before = log.slice(100, 10)
        future = frame("next", 40)
        log.append_batch([revised, future, frame("late", 2)])
        self.assertEqual(tuple(before), (entity, obs, initial))
        self.assertIs(before.pose("room"), initial)
        self.assertIsNone(before.observation("next"))
        for ts, rev, expected in [(7, 2, None), (10, 2, initial), (25, 1, initial), (25, 2, revised)]:
            prefix = log.slice(ts, rev)
            self.assertIs(prefix.pose("room"), expected)
            self.assertEqual(entity in prefix, ts >= 15)
            self.assertNotIn(future, prefix)
            self.assertEqual(prefix.materialize(OfflineMeshReconView()).pose_revision,
                             0 if expected is None else expected.pose_revision)

    def test_projection_cost_zero_error_and_zero_feature_or_edge_recomputations(self):
        class CounterView(OfflineMeshReconView):
            def __init__(self):
                super().__init__()
                self.appearances = self.odometry = 0

            def apply(self, events):
                for event in events:
                    self.appearances += isinstance(event, EntityObservationEvent)
                    self.odometry += isinstance(event, TopologyEdgeEvent) and event.kind == "odometry"
                    super().apply((event,))

        edge = TopologyEdgeEvent("step", "frame", "next", "odometry", 12, 0, {})
        log = SpatioTemporalMemoryLog([frame(), frame("next", 12), detection(), edge, pose(0, 0)])
        log.append_batch(frame(f"history-{i}", i) for i in range(512))
        follower = log.follow(CounterView())
        view = follower.refresh()
        self.assertEqual((view.appearances, view.odometry), (1, 1))
        samples = []
        for rev in range(1, 32):
            start = perf_counter_ns()
            log.append_batch([pose(rev, 600 + rev)])
            follower.refresh()
            world = view.world_points("frame", (1, 2, 3))
            samples.append(perf_counter_ns() - start)
            self.assertEqual(float(np.linalg.norm(world - [rev + 1, 2, 3])), 0.0)
        self.assertLess(quantiles(samples, n=20)[-1], 2_000_000, samples)
        self.assertEqual((view.appearances - 1, view.odometry - 1), (0, 0))

    def test_refutation_visibility_and_occupancy_agree_across_views(self):
        entity = detection()
        swap = StateTransitionEvent("swap", entity.entity_id, 20, "identity_swap", "identity_swapped", {}, "")
        log = SpatioTemporalMemoryLog([frame(), entity, pose(1, 10), swap])
        for ts, allowed in [(19, True), (20, False)]:
            prefix = log.slice(ts)
            retrieval = prefix.materialize(RetrievalIndexView())
            stop = prefix.materialize(StopVerificationView())
            grid = prefix.materialize(OccupancyGridView(1.0))
            self.assertEqual(retrieval.search("chair"), (entity,) if allowed else ())
            self.assertEqual(stop.status(entity.entity_id), None if allowed else "refuted")
            self.assertEqual(grid.occupied_cells(), {(2, 2)} if allowed else set())
            last = prefix.materialize(FourDTrackView()).history(entity.entity_id)[-1]
            self.assertIs(last, entity if allowed else swap)
        log.append_batch([StateTransitionEvent("confirm", entity.entity_id, 21, "belief", "confirmed", {}, "")])
        self.assertEqual(log.slice().materialize(StopVerificationView()).status(entity.entity_id), "confirmed")

    def test_revision_bound_derived_evidence_stays_out_of_earlier_views(self):
        entity = replace(detection(), kinematics_hint={"pose_revision": 2})
        clear = StateTransitionEvent("clear", entity.entity_id, 16, "ray_clear", "empty",
                                     {"pose_revision": 3}, "")
        log = SpatioTemporalMemoryLog([frame(), entity, clear])
        self.assertEqual(tuple(log.slice(20, 1).entity_history(entity.entity_id)), ())
        self.assertEqual(log.slice(20, 1).version, (10, 0))
        self.assertEqual(tuple(log.slice(20, 2).entity_history(entity.entity_id)), (entity,))
        self.assertEqual(log.slice().version, (16, 3))

    def test_odometry_cannot_reference_a_future_frame(self):
        step = TopologyEdgeEvent("step", "frame", "future", "odometry", 10, 0, {})
        log = SpatioTemporalMemoryLog([frame()])
        with self.assertRaises(ValueError):
            log.append_batch([step, frame("future", 20)])
        self.assertEqual(len(log), 1)

    def test_topology_revisions_and_withdrawal(self):
        door = TopologyEdgeEvent("opened", "a", "b", "doorway", 1, 0, {"edge_id": "door"})
        moved = replace(door, event_id="moved", dst_id="c", ts_ns=2, pose_revision=1)
        closed = replace(moved, event_id="closed", ts_ns=3, payload={"edge_id": "door", "active": False})
        log = SpatioTemporalMemoryLog([door, moved, closed])
        self.assertEqual(log.slice(3, 0).materialize(TopologyRegionView()).edges("b"), (door,))
        topology = log.slice(2, 1).materialize(TopologyRegionView())
        self.assertEqual(topology.edges("b"), ())
        self.assertEqual(topology.edges("c"), (moved,))
        self.assertEqual(log.slice().materialize(TopologyRegionView()).active_edges(), ())

    def test_concurrent_batches_and_failed_dangling_reference(self):
        log = SpatioTemporalMemoryLog()
        barrier = Barrier(4)

        def worker(worker_id):
            barrier.wait()
            for i in range(20):
                key = f"{worker_id}-{i}"
                obs = frame(key)
                entity = replace(detection(), event_id=key, observation_id=key)
                if i % 2:
                    with self.assertRaises(ValueError):
                        log.append_batch([obs, replace(entity, observation_id="missing")])
                else:
                    log.append_batch([entity, obs])
                events = tuple(log.slice())
                sources = {event.observation_id for event in events if isinstance(event, ObservationEvent)}
                targets = {event.observation_id for event in events if isinstance(event, EntityObservationEvent)}
                self.assertEqual(sources, targets)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))
        self.assertEqual(len(log), 80)
        self.assertEqual(log.version, (15, 0))

    def test_discarded_draft_slice_cannot_alias_later_commit(self):
        log = SpatioTemporalMemoryLog([frame()])
        with self.assertRaises(ValueError):
            with log.staging() as draft:
                draft.append_batch([frame("draft"), pose(0, 0), detection()])
                captured = draft.slice()
                raise ValueError("discard")
        log.append_batch([frame("later"), replace(pose(1, 1), submap_id="later"),
                          replace(detection(), entity_id="later")])
        self.assertIsNone(captured.observation("later"))
        self.assertIsNone(captured.pose("later"))
        self.assertEqual(tuple(captured.entity_history("later")), ())
        self.assertEqual(captured.observation("draft").observation_id, "draft")

    def test_mixed_writers_preserve_commit_order_across_restart(self):
        ledger = CausalMemoryLedger()
        ledger.memory_log.append_batch([frame(), detection()])
        ledger.memory_log.append_batch([StateTransitionEvent(
            "decision", "chair-1", 20, "belief", "tentative", {}, "",
        )])
        ledger.record_belief_event("chair-1", status="confirmed", event_ns=20, event_id="approved")
        ledger.publish_submap_pose("room", 1, np.eye(4), published_ns=10)
        restored = CausalMemoryLedger.from_dict(ledger.to_dict())
        self.assertEqual(tuple(restored.memory_log.slice()), tuple(ledger.memory_log.slice()))
        self.assertEqual(restored.belief_status_as_of("chair-1", 20), "confirmed")
        self.assertEqual(restored.query_prefix(), ledger.query_prefix())

    def test_tracker_failed_multientity_batch_discards_frame_and_reuses_ids(self):
        tracker = FourDObjectTracker()
        chair = FourDObservationInput("frame", 10, "room", "chair", (2, 0, 0), (1, 1, 1))
        table = replace(chair, label="table", appearance_key="missing")
        start = Barrier(3)

        def reject(_):
            start.wait()
            with self.assertRaisesRegex(ValueError, "appearance_key"):
                tracker.step_observations([chair, table])
            self.assertEqual(tuple(tracker.ledger.memory_log.slice()), ())
            self.assertEqual(tracker.resolve_instances_for_observation("frame"), ())

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(reject, range(3)))
        tracker.step_observations([chair, replace(table, appearance_key=None)])
        self.assertEqual(tracker.resolve_instances_for_observation("frame"), ("inst_0001", "inst_0002"))

    def test_tracker_restarts_from_log_and_keeps_ray_clear_out_of_earlier_revision(self):
        tracker = FourDObjectTracker()
        chair = FourDObservationInput("a", 1, "room", "chair", (2, 0, 0), (1, 1, 1))
        tracker.step_observations([chair])
        tracker.ledger.publish_submap_pose("room", 1, np.eye(4), published_ns=2)
        tracker.step_observations([], step_time_ns=2, pose_revision=1,
                                  free_ray_origins_w=np.zeros((4, 3)),
                                  free_ray_hits_w=np.array([[5, 0, 0]] * 4))
        tracker.submit_delayed_disambiguation(provisional_instance_id="inst_0001", true_instance_id="inst_0001",
                                              observation_id="b", observation_time_ns=3,
                                              system_learned_ns=4, pose_revision=1)
        revived = FourDObjectTracker(ledger=CausalMemoryLedger.from_dict(tracker.ledger.to_dict()))
        for ts, rev, expected in [(2, 0, "present_measured"), (3, 1, "observed_empty_at_old_pose"),
                                  (4, 1, "present_measured")]:
            with self.subTest(ts=ts, revision=rev):
                original = tracker.query_instance("inst_0001", as_of_ns=ts, pose_revision=rev)
                result = revived.query_instance("inst_0001", as_of_ns=ts, pose_revision=rev)
                self.assertEqual(original.to_dict(), result.to_dict())
                self.assertEqual(result.last_existence_evidence, expected)
        prefix = revived.ledger.memory_log.slice(4, 0)
        self.assertFalse(any(e.kind == "ray_clear" for e in prefix if isinstance(e, StateTransitionEvent)))
        self.assertEqual(prefix.materialize(OccupancyGridView(1)).occupied_cells(), {(2, 0)})

    def test_ir_only_uses_public_interfaces_across_objects(self):
        violations = []
        ir_dir = Path(memory_ir.__file__).parent
        tracking = ir_dir.parent / "four_d_tracking"
        adapters = ir_dir.parents[2] / "agent" / "adapters"
        paths = [*ir_dir.glob("*.py"), tracking / "tracker.py", tracking / "history.py", ir_dir.parent / "causal_memory.py",
                 ir_dir.parent / "four_d_memory_bridge.py", ir_dir.parent / "tree_graph_retrieval/retriever.py",
                 adapters / "habitat_daemon_causal.py", adapters / "habitat_daemon_ingest.py",
                 adapters / "habitat_runner/runner_belief_sync.py"]
        for path in paths:
            for node in ast.walk(ast.parse(path.read_bytes())):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id in {"getattr", "setattr", "hasattr", "delattr"} and len(node.args) >= 2):
                    owner, key = node.args[:2]
                    if (isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.startswith("_")
                            and not (isinstance(owner, ast.Name) and owner.id == "self")):
                        violations.append((path.name, node.lineno, key.value))
                if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.endswith("__"):
                    if not isinstance(node.value, ast.Name) or node.value.id != "self":
                        violations.append((path.name, node.lineno, node.attr))
        self.assertEqual(violations, [])
