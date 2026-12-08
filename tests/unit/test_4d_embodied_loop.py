"""Unit and end-to-end tests for Branch 8 full-stack 4D embodied loop integration."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.agent import (
    DynamicOccupancy,
    FourDEmbodiedLoop,
    FourDLoopStepInput,
    LoopClearanceGate,
    build_four_d_embodied_loop,
    pose_from_xyz_yaw,
    validate_stop_with_4d_memory,
)
from embodied_navigation.agent.adapters.four_d_embodied_eval import (
    run_4d_embodied_loop_eval_suite,
)
from embodied_navigation.common.state_contract import FORBIDDEN_POSE_SOURCES
from embodied_navigation.localization_mapping.semantic_mapping import (
    FourDMemoryBridge,
    FourDObjectTracker,
    FourDObservationInput,
    SceneDeltaStream,
    StaticAnchorObservation,
    TreeGraphRetriever,
    export_dynamic_occupancy_dicts,
)
from embodied_navigation.perception.dynamic_track_estimator import DynamicOccupancyRecord


class TestFourDMemoryBridge(unittest.TestCase):
    def test_not_visible_and_pending_ambiguity_never_emit_stale_deltas(self) -> None:
        tracker = FourDObjectTracker()
        stream = SceneDeltaStream()
        retriever = TreeGraphRetriever(delta_stream=stream)
        bridge = FourDMemoryBridge(delta_stream=stream)

        tracker.ledger.publish_submap_pose("sm0", 0, np.eye(4), published_ns=0)
        obs_a = FourDObservationInput(
            observation_id="obs_a",
            observation_time_ns=1_000_000_000,
            submap_id="sm0",
            label="chair",
            local_center_xyz=(3.0, 0.4, 0.0),
            extent_xyz=(0.6, 0.6, 0.8),
            movable_class="movable_furniture",
            appearance_vector=(1.0, 0.0, 0.0),
        )
        obs_b = FourDObservationInput(
            observation_id="obs_b",
            observation_time_ns=1_000_000_000,
            submap_id="sm0",
            label="chair",
            local_center_xyz=(3.0, -0.4, 0.0),
            extent_xyz=(0.6, 0.6, 0.8),
            movable_class="movable_furniture",
            appearance_vector=(0.0, 1.0, 0.0),
        )
        tracker.step_observations([obs_a, obs_b], pose_revision=0, step_time_ns=1_000_000_000)
        bridge.sync_from_tracker(tracker, retriever=retriever, as_of_ns=1_000_000_000, pose_revision=0)

        # Occluded rays stop short -> not_visible
        occ_origins = np.array([[0.0, 0.0, 0.0]] * 4, dtype=np.float64)
        occ_hits = np.array([[1.5, dy, 0.0] for dy in (-0.2, -0.05, 0.05, 0.2)], dtype=np.float64)
        tracker.step_observations(
            [],
            free_ray_origins_w=occ_origins,
            free_ray_hits_w=occ_hits,
            pose_revision=0,
            step_time_ns=1_500_000_000,
        )
        res_nv = bridge.sync_from_tracker(tracker, retriever=retriever, as_of_ns=1_500_000_000, pose_revision=0)
        self.assertEqual(res_nv["marked_stale"], 0)
        self.assertEqual(res_nv["emitted_deltas"], ())

        # Crossing occlusion -> pending_ambiguity (must NOT emit target_stale!)
        obs_cross = FourDObservationInput(
            observation_id="obs_cross",
            observation_time_ns=2_000_000_000,
            submap_id="sm0",
            label="chair",
            local_center_xyz=(3.0, 0.0, 0.0),
            extent_xyz=(0.6, 0.6, 0.8),
            movable_class="movable_furniture",
            appearance_vector=(0.707, 0.707, 0.0),
        )
        tracker.step_observations([obs_cross], pose_revision=0, step_time_ns=2_000_000_000)
        res_amb = bridge.sync_from_tracker(tracker, retriever=retriever, as_of_ns=2_000_000_000, pose_revision=0)
        self.assertEqual(res_amb["marked_stale"], 0)
        self.assertFalse(any(d.delta_kind == "target_stale" for d in res_amb["emitted_deltas"]))

    def test_loop_reprojection_zero_appearance_recompute_and_no_false_move(self) -> None:
        tracker = FourDObjectTracker()
        stream = SceneDeltaStream()
        retriever = TreeGraphRetriever(delta_stream=stream)
        bridge = FourDMemoryBridge(delta_stream=stream)

        tracker.ledger.publish_submap_pose("sm0", 0, np.eye(4), published_ns=0)
        obs0 = FourDObservationInput(
            observation_id="obs_0",
            observation_time_ns=1_000_000_000,
            submap_id="sm0",
            label="table",
            local_center_xyz=(2.5, 0.0, 0.0),
            extent_xyz=(1.0, 0.8, 0.75),
            movable_class="movable_furniture",
            appearance_vector=(0.2, 0.8, 0.5),
        )
        anchor0 = StaticAnchorObservation(
            anchor_id="a0",
            observation_id="obs_0",
            submap_id="sm0",
            local_xyz=(1.5, 2.0, 0.0),
            observation_time_ns=1_000_000_000,
        )
        tracker.step_observations([obs0], static_anchors=[anchor0], pose_revision=0, step_time_ns=1_000_000_000)
        bridge.sync_from_tracker(tracker, retriever=retriever, as_of_ns=1_000_000_000, pose_revision=0)

        # Loop shift +0.28 m at pose_revision=1
        T_loop = pose_from_xyz_yaw([0.28, 0.0, 0.0], 0.0)
        tracker.ledger.publish_submap_pose("sm0", 1, T_loop, published_ns=2_000_000_000)
        obs1 = FourDObservationInput(
            observation_id="obs_1",
            observation_time_ns=2_000_000_000,
            submap_id="sm0",
            label="table",
            local_center_xyz=(2.5, 0.0, 0.0),
            extent_xyz=(1.0, 0.8, 0.75),
            movable_class="movable_furniture",
            appearance_vector=(0.2, 0.8, 0.5),
        )
        anchor1 = StaticAnchorObservation(
            anchor_id="a0",
            observation_id="obs_1",
            submap_id="sm0",
            local_xyz=(1.5, 2.0, 0.0),
            observation_time_ns=2_000_000_000,
        )
        tracker.step_observations([obs1], static_anchors=[anchor1], pose_revision=1, step_time_ns=2_000_000_000)
        res_loop = bridge.sync_from_tracker(
            tracker,
            retriever=retriever,
            as_of_ns=2_000_000_000,
            pose_revision=1,
            submap_poses={"sm0": (1, T_loop, 2_000_000_000)},
        )
        self.assertEqual(res_loop["marked_stale"], 0)
        self.assertEqual(retriever.appearance_index.recompute_count, 0)
        self.assertEqual(retriever.graph.appearance_recompute_count, 0)
        iid = tracker.resolve_instance_id_for_observation("obs_0")
        wxyz = retriever.graph.resolve_node_world_xyz(
            retriever.graph._nodes[f"inst:{iid}"],
            as_of_ns=2_000_000_000,
            pose_revision=1,
        )[0]
        self.assertIsNotNone(wxyz)
        self.assertAlmostEqual(float(wxyz[0]), 2.78, places=4)

    def test_export_dynamic_occupancy_dicts_respects_causal_as_of_ns(self) -> None:
        past_rec = DynamicOccupancyRecord(
            track_id="dyn_past",
            frame_id="map",
            state_time_s=1.0,
            last_measured_time_s=1.0,
            position_xyz_m=(1.2, 0.0, 0.5),
            velocity_xyz_mps=(0.5, 0.0, 0.0),
            valid_until_s=1.5,
            source="lidar_measured",
            occupancy="clear",
            confidence=0.9,
        )
        future_rec = DynamicOccupancyRecord(
            track_id="dyn_future",
            frame_id="map",
            state_time_s=2.5,
            last_measured_time_s=2.5,
            position_xyz_m=(1.0, 0.0, 0.5),
            velocity_xyz_mps=(0.0, 0.0, 0.0),
            valid_until_s=3.0,
            source="lidar_measured",
            occupancy="occupied",
            blocking_corridor=True,
            confidence=0.95,
        )
        dicts = export_dynamic_occupancy_dicts(
            imm_records=[past_rec, future_rec],
            as_of_ns=1_200_000_000,
            robot_xyz_m=(0.0, 0.0, 0.0),
            goal_xyz_m=(3.0, 0.0, 0.0),
        )
        self.assertEqual(len(dicts), 1)
        self.assertEqual(dicts[0]["track_id"], "dyn_past")
        self.assertEqual(dicts[0]["occupancy"], "free")
        occ = DynamicOccupancy(**dicts[0])
        self.assertEqual(occ.occupancy, "free")

    def test_moved_object_emits_reprojected_old_pose_and_ignores_out_of_order_sync(self) -> None:
        tracker = FourDObjectTracker()
        stream = SceneDeltaStream()
        retriever = TreeGraphRetriever(delta_stream=stream)
        bridge = FourDMemoryBridge(delta_stream=stream)

        tracker.ledger.publish_submap_pose("sm0", 0, np.eye(4), published_ns=0)
        obs0 = FourDObservationInput(
            observation_id="obs_mv_0",
            observation_time_ns=1_000_000_000,
            submap_id="sm0",
            label="chair",
            local_center_xyz=(2.0, 0.0, 0.0),
            extent_xyz=(0.6, 0.6, 0.8),
            movable_class="movable_furniture",
        )
        tracker.step_observations([obs0], pose_revision=0, step_time_ns=1_000_000_000)
        bridge.sync_from_tracker(tracker, retriever=retriever, as_of_ns=1_000_000_000, pose_revision=0)

        # At rev=1 (+0.28 m loop shift), chair ALSO physically moves +0.60 m in Y inside submap
        T_loop = pose_from_xyz_yaw([0.28, 0.0, 0.0], 0.0)
        tracker.ledger.publish_submap_pose("sm0", 1, T_loop, published_ns=2_000_000_000)
        obs1 = FourDObservationInput(
            observation_id="obs_mv_1",
            observation_time_ns=2_000_000_000,
            submap_id="sm0",
            label="chair",
            local_center_xyz=(2.0, 0.6, 0.0),
            extent_xyz=(0.6, 0.6, 0.8),
            movable_class="movable_furniture",
        )
        anchor1 = StaticAnchorObservation(
            anchor_id="a_mv",
            observation_id="obs_mv_1",
            submap_id="sm0",
            local_xyz=(1.0, 2.0, 0.0),
            observation_time_ns=2_000_000_000,
        )
        tracker.step_observations([obs1], static_anchors=[anchor1], pose_revision=1, step_time_ns=2_000_000_000)
        res_mv = bridge.sync_from_tracker(
            tracker,
            retriever=retriever,
            as_of_ns=2_000_000_000,
            pose_revision=1,
            submap_poses={"sm0": (1, T_loop, 2_000_000_000)},
        )
        stale_deltas = [d for d in res_mv["emitted_deltas"] if d.delta_kind == "target_stale"]
        self.assertEqual(len(stale_deltas), 1)
        self.assertEqual(stale_deltas[0].reason, "moved_from_old_pose")
        # Old pose MUST be loop-reprojected (2.28, 0.0, 0.0), NOT un-reprojected (2.0, 0.0, 0.0)!
        self.assertAlmostEqual(stale_deltas[0].world_xyz[0], 2.28, places=4)

        # Out-of-order retrospective sync at earlier timestamp must NOT emit backward false stale deltas
        res_retro = bridge.sync_from_tracker(
            tracker, retriever=retriever, as_of_ns=1_000_000_000, pose_revision=0
        )
        self.assertEqual(res_retro["emitted_deltas"], ())


class TestLoopClearanceGateAndPreStopValidator(unittest.TestCase):
    def test_28cm_global_shift_with_rotation_continues_when_body_goal_safe(self) -> None:
        gate = LoopClearanceGate(
            max_relative_translation_m=0.25,
            max_relative_yaw_rad=math.radians(15.0),
            min_corridor_clearance_m=0.45,
        )
        T_wb_0 = pose_from_xyz_yaw([1.0, 0.5, 0.0], 0.3)
        T_wg_0 = pose_from_xyz_yaw([4.0, 0.5, 0.0], 0.3)

        # Apply rigid loop transform to both robot and submap-anchored goal
        T_loop = pose_from_xyz_yaw([0.28, -0.05, 0.0], 0.08)
        T_wb_1 = T_loop @ T_wb_0
        T_wg_1 = T_loop @ T_wg_0

        dec = gate.evaluate(
            T_w_b_prev=T_wb_0,
            T_w_g_prev=T_wg_0,
            T_w_b_curr=T_wb_1,
            T_w_g_curr=T_wg_1,
            post_loop_clearance_m=0.80,
        )
        self.assertEqual(dec.decision, "continue")
        self.assertTrue(dec.safe)
        self.assertAlmostEqual(dec.relative_translation_delta_m, 0.0, places=6)
        self.assertAlmostEqual(dec.relative_yaw_delta_rad, 0.0, places=6)

    def test_unsafe_clearance_or_jump_selects_preempt_or_recoverable_cancel(self) -> None:
        gate = LoopClearanceGate(min_corridor_clearance_m=0.45)
        T0 = pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0)
        Tg = pose_from_xyz_yaw([4.0, 0.0, 0.0], 0.0)

        # Safe alternate exists -> preempt
        dec_preempt = gate.evaluate(
            T_w_b_prev=T0,
            T_w_g_prev=Tg,
            T_w_b_curr=T0,
            T_w_g_curr=Tg,
            post_loop_clearance_m=0.20,
            alternate_candidates=[
                {"id": "unsafe_cand", "goal_xyz_m": [2.0, 2.0, 0.0], "clearance_m": 0.25},
                {"id": "safe_cand", "goal_xyz_m": [2.0, -2.0, 0.0], "clearance_m": 0.90},
            ],
            active_goal_xyz_m=(4.0, 0.0, 0.0),
        )
        self.assertEqual(dec_preempt.decision, "preempt")
        self.assertEqual(dec_preempt.selected_candidate_id, "safe_cand")
        self.assertTrue(dec_preempt.recoverable)

        # No safe alternate -> recoverable cancel (never terminal stop)
        dec_cancel = gate.evaluate(
            T_w_b_prev=T0,
            T_w_g_prev=Tg,
            T_w_b_curr=T0,
            T_w_g_curr=Tg,
            post_loop_clearance_m=0.20,
            alternate_candidates=[],
        )
        self.assertEqual(dec_cancel.decision, "cancel")
        self.assertTrue(dec_cancel.recoverable)

    def test_validate_stop_with_4d_memory_all_gates(self) -> None:
        T_wb = pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0)
        base = {
            "instance_id": "inst_1",
            "label": "chair",
            "pose_revision": 2,
            "last_existence_evidence": "present_measured",
            "world_center_xyz": (1.2, 0.0, 0.0),
        }

        self.assertTrue(
            validate_stop_with_4d_memory(
                instances=[base], T_world_body=T_wb, expected_pose_revision=2, target_label="chair"
            ).allowed
        )
        self.assertEqual(
            validate_stop_with_4d_memory(
                instances=[{**base, "last_existence_evidence": "observed_empty_at_old_pose"}],
                T_world_body=T_wb,
                expected_pose_revision=2,
                target_label="chair",
            ).reason,
            "observed_empty_at_old_pose",
        )
        self.assertEqual(
            validate_stop_with_4d_memory(
                instances=[{**base, "last_existence_evidence": "pending_ambiguity"}],
                T_world_body=T_wb,
                expected_pose_revision=2,
                target_label="chair",
            ).reason,
            "pending_ambiguity_unresolved",
        )
        self.assertEqual(
            validate_stop_with_4d_memory(
                instances=[base],
                T_world_body=T_wb,
                expected_pose_revision=3,
                target_label="chair",
            ).reason,
            "pose_revision_mismatch",
        )
        self.assertEqual(
            validate_stop_with_4d_memory(
                instances=[{**base, "world_center_xyz": (-1.0, 0.0, 0.0)}],
                T_world_body=T_wb,
                expected_pose_revision=2,
                target_label="chair",
            ).reason,
            "target_outside_body_fov",
        )
        # Swapped target rejection
        swapped_inst = {
            "instance_id": "inst_2",
            "label": "chair",
            "pose_revision": 2,
            "last_existence_evidence": "identity_swapped",
            "swapped_with_instance_id": "inst_1",
            "world_center_xyz": (1.2, 0.0, 0.0),
        }
        res_swap = validate_stop_with_4d_memory(
            instances=[base, swapped_inst],
            T_world_body=T_wb,
            expected_pose_revision=2,
            target_instance_id="inst_1",
        )
        self.assertFalse(res_swap.allowed)
        self.assertEqual(res_swap.reason, "identity_swapped_target_mismatch")
        self.assertEqual(res_swap.swapped_to_instance_id, "inst_2")

    def test_validate_stop_rejects_empty_target_and_handles_multi_instance_same_label(self) -> None:
        T_wb = pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0)
        chair_empty = {
            "instance_id": "chair_old",
            "label": "chair",
            "pose_revision": 1,
            "last_existence_evidence": "observed_empty_at_old_pose",
            "world_center_xyz": (0.8, 0.0, 0.0),
        }
        chair_behind = {
            "instance_id": "chair_back",
            "label": "chair",
            "pose_revision": 1,
            "last_existence_evidence": "present_measured",
            "world_center_xyz": (-1.0, 0.0, 0.0),
        }
        chair_valid = {
            "instance_id": "chair_front",
            "label": "chair",
            "pose_revision": 1,
            "last_existence_evidence": "present_measured",
            "world_center_xyz": (1.3, 0.0, 0.0),
        }
        # Empty target spec must be rejected rather than selecting an arbitrary instance
        res_empty = validate_stop_with_4d_memory(
            instances=[chair_valid],
            T_world_body=T_wb,
            expected_pose_revision=1,
            target_instance_id=None,
            target_label="",
            claimed_goal_xyz_m=None,
        )
        self.assertFalse(res_empty.allowed)
        self.assertEqual(res_empty.reason, "missing_stop_target_spec")

        # Multi-instance same-label must skip stale/behind instances and pass on valid chair_front
        res_multi = validate_stop_with_4d_memory(
            instances=[chair_empty, chair_behind, chair_valid],
            T_world_body=T_wb,
            expected_pose_revision=1,
            target_instance_id=None,
            target_label="chair",
            claimed_goal_xyz_m=None,
        )
        self.assertTrue(res_multi.allowed)
        self.assertEqual(res_multi.instance_id, "chair_front")

        # Claimed goal at chair_empty must NOT pass via distant chair_valid
        res_claimed_old = validate_stop_with_4d_memory(
            instances=[chair_empty, chair_valid],
            T_world_body=T_wb,
            expected_pose_revision=1,
            target_instance_id=None,
            target_label="chair",
            claimed_goal_xyz_m=(0.8, 0.0, 0.0),
            max_stop_distance_m=0.4,
        )
        self.assertFalse(res_claimed_old.allowed)


class TestFourDEmbodiedLoopEndToEnd(unittest.TestCase):
    def test_rejects_forbidden_ground_truth_pose_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for src in FORBIDDEN_POSE_SOURCES:
                with self.assertRaises(ValueError):
                    FourDEmbodiedLoop(Path(tmp) / f"bad_{src}", pose_source=src)
            loop = build_four_d_embodied_loop(Path(tmp) / "ok", pose_source="livo_post_vio")
            try:
                for src in FORBIDDEN_POSE_SOURCES:
                    with self.assertRaises(ValueError):
                        loop.step(
                            FourDLoopStepInput(
                                step_time_s=1.0,
                                pose_revision=0,
                                T_world_body=np.eye(4),
                                pose_source=src,
                            )
                        )
            finally:
                loop.close()

    def test_full_5_scenario_4d_embodied_loop_suite(self) -> None:
        report = run_4d_embodied_loop_eval_suite()
        sc = report["scenarios"]
        summary = report["summary"]

        self.assertEqual(summary["static_false_cancels"], 0)
        self.assertEqual(summary["not_visible_false_deltas"], 0)
        self.assertEqual(summary["ambiguity_false_deltas"], 0)
        self.assertTrue(summary["all_stops_verified"])
        self.assertTrue(summary["invalid_stops_rejected"])

        s1 = sc["static_multifloor_and_28cm_loop"]
        self.assertEqual(s1["loop_gate_decision"], "continue")
        self.assertAlmostEqual(s1["global_loop_shift_m"], 0.28, places=3)
        self.assertAlmostEqual(s1["rel_goal_delta_m"], 0.0, places=5)
        self.assertTrue(s1["arrived_multifloor"])

        s2 = sc["dynamic_pedestrian_preempt_cancel_resume"]
        self.assertEqual(s2["preempt_action"], "preempt")
        self.assertTrue(s2["preempt_accepted"])
        self.assertEqual(s2["cancel_action"], "cancel")
        self.assertTrue(s2["cancel_accepted"])
        self.assertTrue(s2["cancel_run_continues"])
        self.assertFalse(s2["terminal_stop_emitted"])
        self.assertIsNone(s2["tracker_terminal_reason"])
        self.assertTrue(s2["resumed_waypoint_reached"])

        s3 = sc["furniture_moved_and_pre_stop"]
        self.assertTrue(s3["stale_delta_emitted"])
        self.assertTrue(s3["old_waypoint_cancelled"])
        self.assertFalse(s3["stop_old_allowed"])
        self.assertEqual(s3["stop_old_reason"], "observed_empty_at_old_pose")
        self.assertTrue(s3["stale_excluded_from_retrieval"])
        self.assertTrue(s3["stop_new_allowed"])

        s4 = sc["crossing_ambiguity_and_swap"]
        self.assertEqual(s4["ambiguity_action"], "continue")
        self.assertEqual(s4["ambiguity_false_deltas"], 0)
        self.assertFalse(s4["stop_during_ambiguity_allowed"])
        self.assertEqual(s4["stop_during_ambiguity_reason"], "pending_ambiguity_unresolved")
        self.assertTrue(s4["zero_future_leak"])
        self.assertEqual(s4["swap_action"], "preempt")
        self.assertEqual(s4["rerouted_instance_id"], s4["true_instance_id"])
        self.assertFalse(s4["stop_wrong_id_allowed"])
        self.assertTrue(s4["stop_true_id_allowed"])

        s5 = sc["loop_clearance_crisis"]
        self.assertEqual(s5["loop_gate_decision"], "cancel")
        self.assertTrue(s5["loop_gate_recoverable"])
        self.assertTrue(s5["cancel_accepted"])
        self.assertTrue(s5["cancel_run_continues"])
        self.assertTrue(s5["replanned_arrived"])

    def test_default_public_constructor_and_future_published_ns_gating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "direct_ctor"
            mb = run_dir / "interactive"
            mb.mkdir(parents=True, exist_ok=True)
            # Direct public constructor with only run_dir must NOT raise TypeError!
            loop = FourDEmbodiedLoop(run_dir)
            try:
                loop.dispatch_goal([4.0, 0.0, 0.0], target_label="chair", submap_id="submap:0")
                r0 = loop.step(
                    FourDLoopStepInput(
                        step_time_s=1.0,
                        pose_revision=0,
                        T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                        submap_id="submap:0",
                        submap_poses={"submap:0": (0, np.eye(4), 1_000_000_000)},
                    )
                )
                self.assertEqual(r0.pose_revision, 0)

                # Future submap pose (published_ns=3s > step_time_s=2s) MUST NOT leak!
                T_future = pose_from_xyz_yaw([1.5, 0.0, 0.0], 0.0)
                r_future = loop.step(
                    FourDLoopStepInput(
                        step_time_s=2.0,
                        pose_revision=1,
                        T_world_body=pose_from_xyz_yaw([0.3, 0.0, 0.0], 0.0),
                        submap_id="submap:0",
                        submap_poses={"submap:0": (1, T_future, 3_000_000_000)},
                    )
                )
                self.assertEqual(r_future.pose_revision, 0)
                self.assertAlmostEqual(r_future.active_goal_xyz_m[0], 4.0, places=5)
                self.assertTrue(np.allclose(loop._submap_poses["submap:0"], np.eye(4)))

                # Once step_time_s reaches published_ns=3s WITHOUT re-passing submap_poses,
                # the buffered revision in ledger must auto-activate!
                r_matured = loop.step(
                    FourDLoopStepInput(
                        step_time_s=3.0,
                        pose_revision=1,
                        T_world_body=pose_from_xyz_yaw([1.8, 0.0, 0.0], 0.0),
                        submap_id="submap:0",
                    )
                )
                self.assertEqual(r_matured.pose_revision, 1)
                self.assertAlmostEqual(r_matured.active_goal_xyz_m[0], 5.5, places=5)
                self.assertTrue(np.allclose(loop._submap_poses["submap:0"], T_future))
                self.assertEqual(r_matured.loop_gate_decision.decision, "continue")
            finally:
                loop.close()

    def test_normal_walking_loop_no_false_cancel_and_same_frame_arbiter_check_and_lifecycle(self) -> None:
        from embodied_navigation.agent.adapters.four_d_embodied_eval import (
            _drive_tracker_to_goal,
            _make_tracker,
            _tick_tracker,
        )
        from embodied_navigation.planning.exploration import waypoint_mailbox

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "walk_and_gate"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            tr = _make_tracker(mb)
            loop = FourDEmbodiedLoop(run_dir)
            try:
                _tick_tracker(tr, 10.0, [0.0, 0.0, 0.0])
                loop.dispatch_goal(
                    [4.0, 0.0, 0.0],
                    target_label="chair",
                    submap_id="submap:0",
                    T_world_submap=np.eye(4),
                )
                _tick_tracker(tr, 10.1, [0.0, 0.0, 0.0])
                loop.step(
                    FourDLoopStepInput(
                        step_time_s=10.1,
                        pose_revision=0,
                        T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                        submap_id="submap:0",
                        T_world_submap=np.eye(4),
                    )
                )
                # Walk +0.30 m (> 0.25 m!) in 0.5 s WITHOUT pre_loop_T_world_body during a +0.28 m loop shift
                T_sub_1 = pose_from_xyz_yaw([0.28, 0.0, 0.0], 0.0)
                rep_walk = loop.step(
                    FourDLoopStepInput(
                        step_time_s=10.6,
                        pose_revision=1,
                        T_world_body=pose_from_xyz_yaw([0.58, 0.0, 0.0], 0.0),
                        submap_id="submap:0",
                        T_world_submap=T_sub_1,
                        submap_poses={"submap:0": (1, T_sub_1, 10_600_000_000)},
                        post_loop_clearance_m=0.80,
                    )
                )
                self.assertEqual(rep_walk.loop_gate_decision.decision, "continue")
                self.assertEqual(rep_walk.action_taken, "continue")

                # Loop clearance crisis picks alt_blocked, which is simultaneously blocked by
                # a dynamic pedestrian in the SAME frame -> arbiter must catch & cancel!
                loop.set_candidates(
                    [{"id": "alt_blocked", "goal_xyz_m": [2.0, -2.0, 0.0], "clearance_m": 0.9}]
                )
                loop.imm_tracker.update_from_lidar(
                    np.array([[1.2, -1.0, 0.4], [1.2, -1.1, 0.4], [1.3, -1.0, 0.4], [1.3, -1.1, 0.4]]),
                    10.7,
                )
                loop.imm_tracker.update_from_lidar(
                    np.array([[1.2, -1.0, 0.4], [1.2, -1.1, 0.4], [1.3, -1.0, 0.4], [1.3, -1.1, 0.4]]),
                    10.8,
                )
                T_sub_2 = pose_from_xyz_yaw([0.28, 0.0, 0.0], 0.0)
                rep_blocked_alt = loop.step(
                    FourDLoopStepInput(
                        step_time_s=10.8,
                        pose_revision=2,
                        T_world_body=pose_from_xyz_yaw([0.58, 0.0, 0.0], 0.0),
                        submap_id="submap:0",
                        T_world_submap=T_sub_2,
                        submap_poses={"submap:0": (2, T_sub_2, 10_800_000_000)},
                        post_loop_clearance_m=0.20,
                    )
                )
                self.assertEqual(rep_blocked_alt.loop_gate_decision.decision, "preempt")
                self.assertEqual(rep_blocked_alt.action_taken, "cancel")
                self.assertIsNone(rep_blocked_alt.active_seq)

                # Dispatch new waypoint, complete it, and verify obs_mb reconciliation clears _active_seq
                _tick_tracker(tr, 10.9, [0.58, 0.0, 0.0])
                loop.dispatch_goal([1.5, 0.0, 0.0], target_label="chair", is_resume=True)
                _tick_tracker(tr, 11.0, [0.58, 0.0, 0.0])
                sim_t = _drive_tracker_to_goal(tr, 11.1, [0.58, 0.0, 0.0], [1.5, 0.0, 0.0])
                rep_done = loop.step(
                    FourDLoopStepInput(
                        step_time_s=sim_t,
                        pose_revision=2,
                        T_world_body=pose_from_xyz_yaw([1.5, 0.0, 0.0], 0.0),
                    )
                )
                self.assertIsNone(rep_done.active_seq)
                self.assertEqual(rep_done.action_taken, "none")
            finally:
                loop.close()


if __name__ == "__main__":
    unittest.main()
