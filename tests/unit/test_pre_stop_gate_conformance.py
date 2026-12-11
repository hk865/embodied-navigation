"""从正式停门入口验证实例绑定、证据快照、有限预算和四维净空契约。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.runtime.loop_clearance_gate import LoopClearanceGate
from embodied_navigation.agent.tools.verifiers import ObjectNavFinishVerifier

from stop_gate_test_fixtures import StopGateTestBase


class PreStopGateConformanceTests(StopGateTestBase):
    """在真实记忆仓上观察每次调用的公开回执与正式停止回调。"""

    @staticmethod
    def finish(**arguments):
        return ToolCall("finish", "finish_task", arguments)

    def make_gate(
        self, *, target="chair", modality="image", bound=True, enabled=True,
        advances=True, mode="soft_confirm", surface_measurer=None, **options
    ):
        memory = self._memory_store_with_keyframes(("front", (0.0, 0.0, 0.0)))
        detections = []
        if bound:
            node = memory.add_object(
                "object-a", target, "front", (0.4, 0.0, 0.0),
                local_extent_xyz=(0.4, 0.4, 0.8), confidence=0.93, producer="sam3",
            )
            detections.append(SimpleNamespace(
                label=target, score=0.93, object_id=node.object_id, det_id="front-a",
                candidate_scores={}, surface_distance_m=0.4, local_xyz=(0.4, 0.0, 0.0),
                abstain=False,
            ))
        origin = (0.0, 0.0, 0.0)
        daemon = SimpleNamespace(
            memory=memory, agent_pose=lambda: (origin, 0.0, origin),
            current_kf_id="front", pose_revision=7, current_detections=detections, vision_backend="sam3",
            vision_has_seg=True, occ_grid=None,
        )
        official_stop = Mock()
        gate = ObjectNavFinishVerifier(
            daemon=daemon, target_category=target, stop_radius_m=1.0, max_surface_distance_m=0.9,
            pre_stop_sensor_gate=enabled, stop_advances_subtask=advances,
            stop_gate_mode=mode, on_attempt_cb=official_stop,
            surface_measurer=surface_measurer or Mock(return_value=(0.37, 0.0)), **options,
        )
        gate.set_soft_context(subtask_id="test-goal", goal_modality=modality, subtask_index=1)
        return gate, daemon, official_stop

    def test_in_place_confirmation_accepts_omitted_or_normalized_token_once(self):
        for advances in (True, False):
            for variant in ("missing", "empty", "whitespace", "wrong", "padded", "expired", "exact"):
                with self.subTest(variant=variant, stop_advances_subtask=advances):
                    gate, daemon, stop = self.make_gate(advances=advances)
                    issued = gate(self.finish())
                    self.assertFalse(issued.allowed)
                    token = issued.metadata["confirmation_token"]
                    self.assertTrue(token)
                    stop.assert_not_called()
                    arguments = {"confirm": True}
                    if variant != "missing":
                        arguments["confirmation_token"] = {
                            "empty": "", "whitespace": "  ", "wrong": "other", "padded": " " + token + " ",
                        }.get(variant, token)
                    if variant == "expired":
                        away = (1.2, 0.0, 0.0)
                        daemon.agent_pose = lambda: (away, 0.0, away)
                    result = gate(self.finish(**arguments))
                    if variant not in ("wrong", "expired"):
                        self.assertTrue(result.allowed)
                        self.assertTrue(result.metadata["confirmed_after_evidence"])
                        stop.assert_called_once_with(result)
                    else:
                        self.assertFalse(result.allowed)
                        self.assertEqual(result.metadata["soft_confirm_attempts"], 2)
                        stop.assert_not_called()

    def test_confirmation_with_no_challenge_cannot_take_clean_stop_path(self):
        gate, _, stop = self.make_gate(modality="object")
        rejected = gate(self.finish(confirm=True, confirmation_token="expired"))
        self.assertFalse(rejected.allowed)
        stop.assert_not_called()

    def test_risky_first_confirmation_issues_evidence_even_with_token(self):
        for args in ({}, {"confirmation_token": "other"}):
            with self.subTest(args=args):
                gate, _, stop = self.make_gate()
                issued = gate(self.finish(confirm=True, **args))
                self.assertFalse(issued.allowed)
                self.assertTrue(issued.metadata["needs_confirmation"])
                self.assertTrue(issued.metadata["confirmation_token"])
                self.assertIn("visual_evidence", issued.metadata["observation_bundle"])
                stop.assert_not_called()

    def test_unbound_challenge_survives_boundary_but_not_excursion(self):
        for distance in (0.75, 0.751):
            with self.subTest(distance=distance):
                gate, daemon, stop = self.make_gate(bound=False)
                issued = gate(self.finish())
                token = issued.metadata["confirmation_token"]
                self.assertTrue(token)
                self.assertEqual(issued.metadata["claim_key"], "unbound:test-goal:chair")
                away = (distance, 0.0, 0.0)
                daemon.agent_pose = lambda: (away, 0.0, away)
                gate.invalidate_soft_challenge_if_moved()
                origin = (0.0, 0.0, 0.0)
                daemon.agent_pose = lambda: (origin, 0.0, origin)
                result = gate(self.finish(confirm=True, confirmation_token=token))
                if distance <= 0.75:
                    self.assertTrue(result.allowed)
                    self.assertIsNone(result.metadata["matched_object_id"])
                    stop.assert_called_once_with(result)
                else:
                    self.assertFalse(result.allowed)
                    self.assertNotEqual(result.metadata["confirmation_token"], token)
                    stop.assert_not_called()

    def test_valid_challenge_confirmation_precedes_budget_check(self):
        gate, _, stop = self.make_gate(max_soft_confirm_attempts=2)
        issued = gate(self.finish())
        self.assertTrue(issued.metadata["needs_confirmation"])
        self.assertTrue(gate.soft_confirm_budget.consume())
        result = gate(self.finish(confirm=True))
        self.assertTrue(result.allowed)
        stop.assert_called_once_with(result)

    def test_repeat_budget_forces_exit_and_blocks_late_confirmation(self):
        gate, _, stop = self.make_gate(max_soft_confirm_attempts=3)
        first = gate(self.finish())
        token = first.metadata["confirmation_token"]
        second = gate(self.finish())
        self.assertEqual(first.metadata["soft_confirm_attempts"], 1)
        self.assertEqual(second.metadata["soft_confirm_attempts"], 2)
        self.assertEqual(second.metadata["confirmation_token"], token)
        self.assertFalse(second.metadata["soft_confirm_exhausted"])
        exhausted = gate(self.finish(confirm=True, confirmation_token="wrong"))
        self.assertFalse(exhausted.allowed)
        self.assertEqual(exhausted.metadata["soft_confirm_attempts"], 3)
        self.assertTrue(exhausted.metadata["soft_confirm_exhausted"])
        self.assertTrue(exhausted.metadata["force_replan_or_abort"])
        self.assertFalse(exhausted.metadata["needs_confirmation"])
        late = gate(self.finish(confirm=True, confirmation_token=token))
        self.assertFalse(late.allowed)
        self.assertTrue(late.metadata["soft_confirm_exhausted"])
        stop.assert_not_called()

    def test_implicit_claim_keeps_one_token_and_both_surface_snapshots(self):
        measure = Mock(return_value=(0.37, 0.0))
        gate, daemon, stop = self.make_gate(surface_measurer=measure)
        oid = daemon.current_detections[0].object_id
        issued = gate(self.finish())
        token = issued.metadata["confirmation_token"]
        snapshot = dict(issued.metadata["issued_evidence"])
        self.assertEqual(issued.metadata["claim_key"], oid)
        self.assertEqual(snapshot["kf_id"], "front")
        self.assertEqual(snapshot["pose_revision"], 7)
        for kind in ("visual_evidence", "detection_evidence", "geometry_evidence", "memory_evidence", "modality"):
            item = issued.metadata["observation_bundle"][kind]
            self.assertEqual(item["kf_id"], "front")
            self.assertEqual(item["pose_revision"], 7)
            self.assertTrue(item["evidence_hash"])
        self.assertAlmostEqual(snapshot["measured_surface_m"], 0.37)
        self.assertTrue(snapshot["evidence_hash"])

        repeated = gate(self.finish())
        self.assertEqual(repeated.metadata["confirmation_token"], token)
        self.assertEqual(repeated.metadata["issued_evidence"], snapshot)
        measure.return_value = (0.72, 0.0)
        daemon.pose_revision = 8
        confirmed = gate(self.finish(confirm=True, confirmation_token=token))
        self.assertTrue(confirmed.allowed)
        self.assertEqual(confirmed.metadata["matched_object_id"], oid)
        self.assertEqual(confirmed.metadata["issued_evidence"], snapshot)
        self.assertEqual(confirmed.metadata["current_evidence"]["pose_revision"], 8)
        self.assertAlmostEqual(confirmed.metadata["current_evidence"]["measured_surface_m"], 0.72)
        self.assertNotEqual(confirmed.metadata["current_evidence"]["evidence_hash"], snapshot["evidence_hash"])
        stop.assert_called_once_with(confirmed)

    def test_implicit_claim_cannot_redeem_previous_instance_after_replacement(self):
        gate, daemon, stop = self.make_gate()
        first = gate(self.finish())
        token = first.metadata["confirmation_token"]
        original = daemon.current_detections[0].object_id
        del daemon.memory.graph.objects[original]
        replacement = daemon.memory.add_object(
            "object-b", "chair", "front", (0.4, 0.0, 0.0), confidence=0.94, producer="sam3",
        )
        daemon.current_detections[0].object_id = replacement.object_id
        receipt = gate(self.finish(confirm=True, confirmation_token=token))
        self.assertFalse(receipt.allowed)
        self.assertEqual(receipt.metadata["claim_key"], replacement.object_id)
        self.assertNotEqual(receipt.metadata["confirmation_token"], token)
        stop.assert_not_called()

    def test_missing_score_and_rejected_detection_preserve_unknown_target_score(self):
        for missing in (None, "absent"):
            with self.subTest(missing=missing):
                gate, daemon, stop = self.make_gate(target="table")
                rejected = daemon.current_detections[0]
                rejected.label = "bedside table"
                rejected.candidate_scores = {"bedside table": 0.96}
                extra = SimpleNamespace(label="plant", candidate_scores={}, local_xyz=(3.0, 0.0, 0.0))
                if missing is None:
                    extra.score = None
                daemon.current_detections.append(extra)
                receipt = gate(self.finish(object_id=rejected.object_id))
                self.assertFalse(receipt.allowed)
                evidence = receipt.metadata["observation_bundle"]["detection_evidence"]
                unknown = next(det for det in evidence["detections"] if det["label"] == "plant")
                self.assertIsNone(unknown["score"])
                warnings = evidence["confusable_warnings"]
                self.assertTrue(warnings)
                for warning in warnings:
                    self.assertIsNone(warning["target_score"])
                self.assertIn(0.96, [warning["competing_score"] for warning in warnings])
                stop.assert_not_called()

    def test_sensor_gate_disabled_skips_soft_modality_and_surface(self):
        for modality in ("image", "description"):
            with self.subTest(modality=modality):
                measure = Mock(side_effect=AssertionError("旁路调用了前景测距"))
                gate, _, stop = self.make_gate(enabled=False, modality=modality, surface_measurer=measure)
                receipt = gate(self.finish())
                self.assertTrue(receipt.allowed)
                self.assertEqual(receipt.metadata["gate_state"], "bypassed")
                self.assertEqual(receipt.metadata.get("warning_codes", []).count("modality_visual_check"), 0)
                measure.assert_not_called()
                stop.assert_called_once_with(receipt)

    def test_bypass_accepts_label_and_detector_disagreement(self):
        for mode in ("soft_confirm", "strict"):
            for claimed in ("chair", "table"):
                with self.subTest(mode=mode, claimed=claimed):
                    gate, daemon, stop = self.make_gate(enabled=False, mode=mode)
                    oid = daemon.current_detections[0].object_id
                    daemon.memory.graph.objects[oid].label = "bed"
                    gate.set_verified_credential_object_id(oid, detection_id="missing", modality_matched=False)
                    result = gate(self.finish(object_id=oid, target_label=claimed))
                    if mode == "soft_confirm":
                        self.assertTrue(result.allowed)
                        self.assertEqual(result.metadata["gate_state"], "bypassed")
                        self.assertEqual(result.metadata["matched_object_id"], oid)
                        stop.assert_called_once_with(result)
                    else:
                        self.assertFalse(result.allowed)
                        reason = "target_object_label_mismatch" if claimed == "chair" else "target_label_mismatch"
                        self.assertEqual(result.reason, reason)
                        stop.assert_not_called()

    def test_bypass_enforces_four_hard_reference_errors_despite_label_disagreement(self):
        for reason, arguments in (
            ("unknown_target_object_id", {"object_id": "missing"}),
            ("conflicting_target_references", {"object_id": "object-a", "target_id": "object-b"}),
            ("target_reference_drifted_or_reassigned", {"target_id": "M1"}),
            ("target_object_refuted", {"object_id": "object-a"}),
        ):
            with self.subTest(reason=reason):
                gate, daemon, stop = self.make_gate(enabled=False)
                daemon.memory.add_object("object-b", "chair", "front", (2.0, 0.0, 0.0), producer="sam3")
                daemon.current_candidates = lambda _: [{"id": "M1", "object_id": "object-a"}]
                daemon._emitted_rank_bindings = {"M1": {"object_id": "object-b"}}
                daemon.memory.graph.objects["object-a"].label = "bed"
                if reason == "target_object_refuted":
                    daemon.memory.update_object_belief("object-a", status="refuted")
                result = gate(self.finish(target_label="table", **arguments))
                self.assertFalse(result.allowed)
                self.assertEqual(result.reason, reason)
                stop.assert_not_called()

    def test_hard_evidence_overrides_even_a_previously_valid_token(self):
        for code in (
            "target_object_refuted", "unknown_target_object_id",
            "conflicting_target_references", "target_reference_drifted_or_reassigned",
        ):
            with self.subTest(code=code):
                gate, daemon, stop = self.make_gate()
                oid = daemon.current_detections[0].object_id
                second = daemon.memory.add_object(
                    "object-b", "chair", "front", (2.0, 0.0, 0.0), confidence=0.97, producer="sam3",
                )
                first = gate(self.finish(object_id=oid))
                args = {"confirm": True, "confirmation_token": first.metadata["confirmation_token"]}
                if code == "target_object_refuted":
                    daemon.memory.update_object_belief(oid, status="refuted")
                    args["object_id"] = oid
                elif code == "unknown_target_object_id":
                    args["object_id"] = "absent"
                elif code == "conflicting_target_references":
                    args.update(object_id=oid, target_id=second.object_id)
                else:
                    daemon.current_candidates = lambda _target: [{"id": "M1", "object_id": second.object_id}]
                    daemon._emitted_rank_bindings = {"M1": {"object_id": oid, "world_xyz": [0.4, 0.0, 0.0]}}
                    args["target_id"] = "M1"
                denied = gate(self.finish(**args))
                self.assertFalse(denied.allowed)
                self.assertEqual(denied.reason, code)
                self.assertEqual(denied.metadata["gate_state"], "protocol_reject")
                self.assertFalse(denied.metadata.get("needs_confirmation"))
                stop.assert_not_called()

    def test_four_d_clearance_can_veto_a_ready_soft_confirmation(self):
        from embodied_navigation.agent.tools.stop_pipeline.clearance import (
            ClearanceSnapshot, LoopClearanceCollector,
        )

        pose = np.eye(4)
        inputs = dict(T_w_b_prev=pose, T_w_g_prev=pose, T_w_b_curr=pose, T_w_g_curr=pose,
                      post_loop_clearance_m=1.1)
        collector = LoopClearanceCollector(
            lambda claim, *, kf_id, pose_revision: ClearanceSnapshot(loop_inputs=inputs),
            gate=LoopClearanceGate(min_corridor_clearance_m=0.45),
        )
        gate, _, stop = self.make_gate(evidence_collectors=(collector,))
        first = gate(self.finish())
        token = first.metadata["confirmation_token"]
        inputs["post_loop_clearance_m"] = 0.12
        denied = gate(self.finish(confirm=True, confirmation_token=token))
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "loop_clearance_insufficient")
        self.assertEqual(denied.metadata["gate_state"], "protocol_reject")
        self.assertFalse(denied.metadata.get("needs_confirmation"))
        stop.assert_not_called()

    def run_description_episode(self, *, enabled):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
        from embodied_navigation.agent.adapters.habitat_runner.runner import HabitatAgentRunner
        from embodied_navigation.agent.runtime import AssistantTurn, TurnUsage
        from embodied_navigation.planning.exploration.habitat import HabitatObjectGT
        from prompt_stop_test_fixtures import DummySimForSubtaskSwitch

        sim = DummySimForSubtaskSwitch()
        ingest = HabitatWorldDaemon.ingest_sensor_frame

        def ingest_target(daemon, *args, **kwargs):
            result = ingest(daemon, *args, **kwargs)
            kf_id = result["keyframe_id"]
            daemon.memory.add_object(
                "chair-a", "chair", kf_id, (0.45, 0.0, 0.0), confidence=0.97, producer="sam3",
            )
            return result

        def repeat_finish(messages, tools):
            return AssistantTurn(
                tool_calls=(ToolCall(f"finish-{len(messages)}", "finish_task", {"object_id": "chair-a"}),),
                usage=TurnUsage(),
            )

        chat = SimpleNamespace(
            config=SimpleNamespace(to_safe_dict=lambda: {"model": "fixture"}),
            complete_turn=Mock(side_effect=repeat_finish), fallback_configs=(), fallback_switches=0, fallback_served_turns=0,
        )
        origin = (0.0, 0.0, 0.0)
        task = SimpleNamespace(
            subtask_id="describe-chair", target_category="chair", goal_modality="description",
            instruction="Find the red chair.", description="red chair", stop_radius_m=1.8,
            max_steps=12, max_primitive_steps=30,
        )
        shared_host = SimpleNamespace(create_session=lambda _: sim, drop_session=lambda _: sim.close())
        modules = {
            "quaternion": SimpleNamespace(from_rotation_vector=lambda _: sim.quat),
            "habitat_sim": SimpleNamespace(ShortestPath=lambda: SimpleNamespace(geodesic_distance=0.1)),
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(sys.modules, modules),
            patch.object(HabitatWorldDaemon, "ingest_sensor_frame", ingest_target),
        ):
            runner = HabitatAgentRunner(
                scene_dataset_config="test", scene_id="test", output_dir=directory, chat_client=chat,
                enable_vlm_region_summary=False, pre_stop_sensor_gate=enabled, stop_gate_mode="soft_confirm",
                stop_advances_subtask=True, approach_profile="strict_viewpoint",
            )
            result = runner.run_sequential_episode(
                [task], start_hab=origin, shared_scene_host=shared_host,
                private_gt_override={task.subtask_id: [HabitatObjectGT("a", "chair", origin, origin, (origin,))]},
                eval_mode_label="official_goat",
            )
            trace = (Path(directory) / "agent_cot_traces.jsonl").read_text(encoding="utf-8")
        return result["subtasks"][0], trace, chat.complete_turn.call_count

    def test_runner_disabled_sensor_gate_completes_description_without_modality_check(self):
        subtask, trace, turns = self.run_description_episode(enabled=False)
        self.assertTrue(subtask["stop_called"])
        self.assertTrue(subtask["first_stop_attempted"])
        self.assertEqual(trace.count("modality_visual_check"), 0)
        self.assertEqual(turns, 1)

    def test_runner_consumes_soft_confirmation_exhaustion_before_turn_limit(self):
        subtask, trace, turns = self.run_description_episode(enabled=True)
        self.assertFalse(subtask["stop_called"])
        self.assertFalse(subtask["first_stop_attempted"])
        self.assertEqual(subtask["termination_reason"], "stop_gate_replan_exhausted")
        self.assertTrue(subtask["stop_gate_replan_exhausted"])
        self.assertEqual(subtask["stop_gate_exhausted_events"], 1)
        self.assertIn("soft_confirm_exhausted", trace)
        self.assertEqual(turns, 8)
        self.assertLess(turns, 12)

    def test_observed_scores_distinguish_missing_from_measured_zero(self):
        for score in (None, 0.0):
            with self.subTest(score=score):
                gate, daemon, stop = self.make_gate()
                daemon.current_detections[0].score = score
                result = gate(self.finish())
                self.assertFalse(result.allowed)
                observation = result.metadata["observation_bundle"]["detection_evidence"]
                self.assertEqual(observation["detections"][0]["score"], score)
                stop.assert_not_called()

    def test_evidence_items_have_provenance_and_are_isolated_from_receipt_mutation(self):
        from embodied_navigation.agent.tools.stop_pipeline.types import Evidence, EvidenceBundle

        original = {"detections": [{"score": None}]}
        item = Evidence.capture("detection_evidence", "kf-a", 7, original)
        bundle = EvidenceBundle((item,))
        original["detections"][0]["score"] = 0.91
        receipt = bundle.receipt()["detection_evidence"]
        self.assertEqual(receipt["kf_id"], "kf-a")
        self.assertEqual(receipt["pose_revision"], 7)
        self.assertEqual(receipt["evidence_hash"], item.evidence_hash)
        self.assertIsNone(receipt["detections"][0]["score"])
        receipt["detections"][0]["score"] = 0.11
        self.assertIsNone(bundle.get("detection_evidence")["detections"][0]["score"])
        with self.assertRaises(TypeError):
            item.payload["detections"][0]["score"] = 0.0

    def test_four_d_empty_old_pose_overrides_confirm_on_same_instance(self):
        from embodied_navigation.agent.tools.stop_pipeline.clearance import (
            ClearanceSnapshot, LoopClearanceCollector,
        )

        existence = "present_measured"

        def source(claim, *, kf_id, pose_revision):
            instance = {
                "instance_id": claim.object_id, "label": claim.target_label,
                "world_center_xyz": (0.45, 0.0, 0.0), "pose_revision": pose_revision or 0,
                "last_existence_evidence": existence,
            }
            return ClearanceSnapshot(memory_inputs={"instances": [instance], "T_world_body": np.eye(4)})

        gate, _, stop = self.make_gate(evidence_collectors=(LoopClearanceCollector(source),))
        first = gate(self.finish())
        token = first.metadata["confirmation_token"]
        evidence = first.metadata["observation_bundle"]["loop_clearance_4d"]
        self.assertEqual(evidence["kf_id"], "front")
        self.assertIn("pose_revision", evidence)
        self.assertTrue(evidence["evidence_hash"])
        self.assertTrue(evidence["memory"]["allowed"])
        existence = "observed_empty_at_old_pose"
        denied = gate(self.finish(confirm=True, confirmation_token=token))
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "observed_empty_at_old_pose")
        stop.assert_not_called()

    def test_strict_gate_uses_injected_vision_and_actual_competitor_score(self):
        vision = SimpleNamespace(vision_backend="sam3", vision_has_seg=True, current_detections=[])
        gate, daemon, stop = self.make_gate(target="table", mode="strict", vision_provider=vision)
        detection = daemon.current_detections.pop()
        detection.score = None
        detection.candidate_scores = {"table": None, "bedside table": 0.97}
        vision.current_detections = [detection]
        denied = gate(self.finish(object_id=detection.object_id))
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "confusable_class_override")
        self.assertIsNone(denied.metadata["target_score"])
        self.assertEqual(denied.metadata["competitor_score"], 0.97)
        stop.assert_not_called()

    def test_strict_policy_enforces_four_d_clearance_before_formal_stop(self):
        from embodied_navigation.agent.tools.stop_pipeline.clearance import (
            ClearanceSnapshot, LoopClearanceCollector,
        )

        pose = np.eye(4)
        snapshot = ClearanceSnapshot(loop_inputs={
            "T_w_b_prev": pose, "T_w_g_prev": pose, "T_w_b_curr": pose, "T_w_g_curr": pose,
            "post_loop_clearance_m": 0.11,
        })
        collector = LoopClearanceCollector(lambda claim, *, kf_id, pose_revision: snapshot)
        gate, _, stop = self.make_gate(mode="strict", modality="object", evidence_collectors=(collector,))
        denied = gate(self.finish(object_id="object-a"))
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "loop_clearance_insufficient")
        stop.assert_not_called()

    def test_both_gate_modes_apply_same_injected_evidence_and_predicate(self):
        from embodied_navigation.agent.tools.stop_pipeline import Evidence, Finding, Severity

        class Collector:
            def collect(self, claim, *, kf_id, pose_revision):
                return Evidence.capture("test_measurement", kf_id, pose_revision,
                                        {"object_id": claim.object_id, "level": 0.8})

        for mode in ("strict", "soft_confirm"):
            for severity in (Severity.HARD_PROTOCOL, Severity.SOFT_RISK):
                with self.subTest(mode=mode, severity=severity):
                    def predicate(resolved, bundle):
                        measurement = bundle.get("test_measurement")
                        self.assertEqual(resolved.object_id, "object-a")
                        self.assertEqual(measurement["object_id"], resolved.object_id)
                        yield Finding("test_observed_risk", severity, {"level": measurement["level"]})

                    gate, _, stop = self.make_gate(
                        mode=mode, modality="object", evidence_collectors=(Collector(),),
                        evidence_predicates=(predicate,),
                    )
                    first = gate(self.finish(object_id="object-a"))
                    self.assertFalse(first.allowed)
                    stop.assert_not_called()
                    if mode == "soft_confirm" and severity == Severity.SOFT_RISK:
                        self.assertIn("test_observed_risk", first.metadata["warning_codes"])
                        second = gate(self.finish(object_id="object-a", confirm=True,
                                                  confirmation_token=first.metadata["confirmation_token"]))
                        self.assertTrue(second.allowed)
                        stop.assert_called_once_with(second)
                    else:
                        self.assertEqual(first.reason, "test_observed_risk")
                        self.assertFalse(first.metadata.get("needs_confirmation"))
                        self.assertFalse(first.metadata.get("confirmation_token"))

    def test_four_d_revision_must_match_source_and_instance(self):
        from embodied_navigation.agent.tools.stop_pipeline.clearance import (
            ClearanceSnapshot, LoopClearanceCollector,
        )

        for requested, instance_revision in ((None, 9), (11, 10)):
            with self.subTest(requested=requested, instance_revision=instance_revision):
                inputs = {
                    "expected_pose_revision": 10, "T_world_body": np.eye(4),
                    "instances": [{"instance_id": "object-a", "label": "chair",
                                   "world_center_xyz": (0.4, 0.0, 0.0), "pose_revision": instance_revision,
                                   "last_existence_evidence": "present_measured"}],
                }
                collector = LoopClearanceCollector(
                    lambda claim, *, kf_id, pose_revision: ClearanceSnapshot(memory_inputs=inputs),
                )
                gate, daemon, stop = self.make_gate(evidence_collectors=(collector,))
                daemon.pose_revision = requested
                denied = gate(self.finish())
                self.assertFalse(denied.allowed)
                self.assertEqual(denied.reason, "pose_revision_mismatch")
                stop.assert_not_called()
