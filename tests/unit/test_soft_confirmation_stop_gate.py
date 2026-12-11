from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from embodied_navigation.agent.runtime import (
    EmbodiedAgentRuntime, PrefixStableContextManager, ToolCall, default_after_tool_hook,
)
from embodied_navigation.agent.tools import verifiers
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    HierarchicalMemoryStore,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import KeyframeSceneGraph


class SoftConfirmationStopGateTests(unittest.TestCase):
    """覆盖软确认证据包、令牌失效、四类硬错误与风险放行契约。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rgb_path = self.root / "front.png"
        self.reference_path = self.root / "reference.png"
        Image.new("RGB", (48, 36), (180, 40, 30)).save(self.rgb_path)
        Image.new("RGB", (48, 36), (30, 60, 180)).save(self.reference_path)

    def test_soft_confirmation_prompt_is_mode_scoped(self) -> None:
        """软确认指南只注入 soft_confirm 提示词，严格模式保持原契约。"""
        from embodied_navigation.agent.prompts.embodied_prompts import build_agent_system_prompt

        strict_prompt = build_agent_system_prompt(stop_gate_mode="strict")
        soft_prompt = build_agent_system_prompt(stop_gate_mode="soft_confirm")
        self.assertNotIn("needs_confirmation", strict_prompt)
        self.assertNotIn("confirmation_token", strict_prompt)
        self.assertNotIn("REVIEW_EVIDENCE_THEN_CONFIRM", strict_prompt)
        self.assertIn("needs_confirmation", soft_prompt)
        self.assertIn("confirmation_token", soft_prompt)
        self.assertIn("REVIEW_EVIDENCE_THEN_CONFIRM", soft_prompt)

    def _make_gate(
        self,
        *,
        modality: str = "image",
        target: str = "chair",
        distance: float = 0.5,
        surface_measurer=None,
        second_object: bool = False,
        stop_gate_mode: str = "soft_confirm",
    ) -> tuple[verifiers.ObjectNavFinishVerifier, SimpleNamespace, str, str | None]:
        """构造真实层级记忆、当前帧检测和临时 RGB 证据。"""
        graph = KeyframeSceneGraph()
        graph.add_keyframe("kf1", np.eye(4, dtype=np.float64), rgb_path=str(self.rgb_path))
        store = HierarchicalMemoryStore(graph, default_stop_radius_m=1.0)
        node = store.add_object(
            "obj_a", target, "kf1", [distance, 0.0, 0.0],
            local_extent_xyz=(0.4, 0.4, 0.8), confidence=0.92, producer="sam3",
        )
        second_id = None
        if second_object:
            second_id = store.add_object(
                "obj_b", target, "kf1", [2.2, 0.0, 0.0],
                local_extent_xyz=(0.4, 0.4, 0.8), confidence=0.95, producer="sam3",
            ).object_id
        det = SimpleNamespace(
            label=target, score=0.92, candidate_scores={target: 0.92},
            surface_distance_m=distance, local_xyz=(distance, 0.0, 0.0),
            det_id="det_a", object_id=node.object_id, box_xyxy=[8, 6, 32, 30], abstain=False,
        )
        robot_xyz = [0.0, 0.0, 0.0]
        daemon = SimpleNamespace(
            agent_pose=lambda: (tuple(robot_xyz), 0.0, tuple(robot_xyz)),
            current_kf_id="kf1", vision_has_seg=True, vision_backend="sam3",
            current_detections=[det], memory=store, current_raw_rgb_path=self.rgb_path,
            occ_grid=None,
        )
        callback = Mock()
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category=target, stop_radius_m=1.0,
            surface_measurer=surface_measurer or Mock(return_value=(distance, 0.0)),
            max_surface_distance_m=0.9, stop_advances_subtask=True,
            pre_stop_sensor_gate=True, max_pre_stop_rejects=2,
            stop_gate_mode=stop_gate_mode, on_attempt_cb=callback,
        )
        gate.set_soft_context(
            subtask_id="subtask-1", goal_modality=modality, subtask_index=1,
            reference_image_path=self.reference_path,
        )
        return gate, daemon, node.object_id, second_id

    @staticmethod
    def _call(object_id: str | None = None, **extra: object) -> ToolCall:
        """生成带显式实例与可选确认参数的 finish_task 调用。"""
        arguments: dict[str, object] = {}
        if object_id is not None:
            arguments["object_id"] = object_id
        arguments.update(extra)
        return ToolCall(call_id="finish-1", name="finish_task", arguments=arguments)

    def _assert_no_replan_exhaustion(self, result) -> None:
        """软风险与协议拒绝都不得触发重规划耗尽信号。"""
        self.assertFalse(result.metadata["force_replan_or_abort"])
        self.assertFalse(result.metadata["reject_exhausted"])
        self.assertFalse(result.metadata["budget_exhausted"])

    def test_rich_challenge_reaches_tool_context_with_token_and_both_snapshots(self) -> None:
        """五个检测框共享竞争类别时，验收真实运行时交付的图像、双快照与令牌。"""
        gate, daemon, oid, _ = self._make_gate(target="refrigerator", modality="object")
        det = daemon.current_detections[0]
        for index, score in enumerate((0.88, 0.84, 0.8, 0.76), start=2):
            candidate = dict(vars(det), det_id=f"V{index}", label="kitchen cabinet", object_id=None,
                             score=score, candidate_scores={"kitchen cabinet": score},
                             local_xyz=(2.0 + index, 0.0, 0.0))
            daemon.current_detections.append(SimpleNamespace(**candidate))
        runtime = EmbodiedAgentRuntime(
            chat_client=Mock(), before_finish_hook=gate,
            context=PrefixStableContextManager(system_prompt="SYS", initial_task_prompt="GOAL",
                                              allowed_image_roots=[self.root]),
            after_tool_hook=default_after_tool_hook(max_payload_chars=6000),
        )
        call = self._call(oid)
        _, issued = runtime._run_tool(call)
        daemon.pose_revision = 1
        result, _ = runtime._run_tool(call)
        payload = result.payload
        self.assertNotIn("truncated", payload)
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self.assertLess(len(encoded), 4500)
        self.assertEqual(payload["reason"], "soft_confirmation_required")
        self.assertEqual(payload["confirmation_token"], issued.metadata["confirmation_token"])
        self.assertLess(encoded.index('"confirmation_token"'), encoded.index('"observation_bundle"'))
        self.assertEqual(list(payload)[:21], [
            "allowed", "reason", "confirmation_token", "needs_confirmation", "soft_confirm_exhausted",
            "soft_confirm_attempts", "max_soft_confirm_attempts", "next_action", "guidance", "hint",
            "reason_code", "gate_state", "stop_decision", "claim_key", "distances", "warnings",
            "warning_codes", "reject_exhausted", "force_replan_or_abort", "budget_exhausted", "attempt_index",
        ])
        self.assertEqual(payload["issued_evidence"], issued.metadata["current_evidence"])
        self.assertEqual(payload["current_evidence"]["pose_revision"], 1)
        self.assertEqual(payload["requested_references"], {"object_id": oid})
        self.assertEqual(payload["resolved_object_id"], oid)
        self.assertEqual(payload["resolved_object_xyz"], [0.5, 0.0, 0.0])
        self.assertEqual(payload["distances"]["base_to_surface_m"], 0.5)
        competitors = payload["observation_bundle"]["detection_evidence"]["competitors"]
        self.assertEqual(competitors, [["kitchen cabinet", 0.88]])
        self.assertEqual(payload["warning_codes"], ["confusable_or_competing_class"])
        self.assertEqual(payload["warnings"][0]["competing_score"], 0.88)
        self.assertEqual(len(result.images), 3)
        confirm = self._call(oid, confirm=True, confirmation_token=payload["confirmation_token"])
        accepted, _ = runtime._run_tool(confirm)
        self.assertTrue(accepted.payload["allowed"])

    def test_image_and_description_require_evidence_then_confirmed_stop(self) -> None:
        """图像/描述模态首次返回证据包，二次确认才正式 STOP 且不耗拒停预算。"""
        for modality in ("image", "description"):
            with self.subTest(modality=modality):
                gate, daemon, oid, _ = self._make_gate(modality=modality)
                first = gate(self._call(oid))
                self.assertFalse(first.allowed)
                self.assertEqual(first.reason, "soft_confirmation_required")
                self.assertIn("modality_visual_check", first.metadata["warning_codes"])
                visual = first.metadata["observation_bundle"]["visual_evidence"]
                self.assertEqual(visual["front_rgb_path"], str(self.rgb_path))
                self.assertEqual(visual["reference_image_path"], str(self.reference_path))
                self.assertTrue(Path(visual["target_crop_path"]).is_file())
                self._assert_no_replan_exhaustion(first)
                gate.on_attempt_cb.assert_not_called()

                confirmed = gate(self._call(
                    oid, confirm=True, confirmation_token=first.metadata["confirmation_token"],
                ))
                self.assertTrue(confirmed.allowed)
                self.assertTrue(confirmed.metadata["confirmed_after_evidence"])
                self.assertEqual(confirmed.metadata["stop_decision"], "accept")
                self._assert_no_replan_exhaustion(confirmed)
                gate.on_attempt_cb.assert_called_once_with(confirmed)
                self.assertEqual(gate.total_finish_attempts, 2)
                self.assertEqual(len(gate.gate_attempt_records), 2)
                self.assertEqual(gate.pre_stop_rejects, 0)
                self.assertEqual(gate.front_evidence_rejects, 0)
                self.assertEqual(daemon.memory._premature_stop_rejects, 0)
                self.assertEqual(daemon.memory._stale_belief_rejects, 0)

    def test_confirm_without_repeating_object_id(self) -> None:
        """首轮省略 object_id 推断实例后，次轮仅回传 confirm 与 token 仍可放行。"""
        gate, _daemon, oid, _ = self._make_gate()
        first = gate(self._call(None))
        self.assertFalse(first.allowed)
        self.assertEqual(first.metadata["claim_key"], oid)
        confirmed = gate(self._call(
            None, confirm=True, confirmation_token=first.metadata["confirmation_token"],
        ))
        self.assertTrue(confirmed.allowed)
        self.assertEqual(confirmed.metadata["matched_object_id"], oid)
        self.assertTrue(confirmed.metadata["confirmed_after_evidence"])
        self._assert_no_replan_exhaustion(confirmed)

    def test_wrong_token_rejects_then_confirmation_without_token_accepts(self) -> None:
        """原地错令牌消耗预算，随后省略令牌明确确认只触发一次正式停止。"""
        gate, _daemon, oid, _ = self._make_gate()
        first = gate(self._call(oid))
        self.assertFalse(first.allowed)
        wrong = gate(self._call(None, confirm=True, confirmation_token="wrong"))
        self.assertFalse(wrong.allowed)
        self.assertEqual(wrong.metadata["confirmation_token"], first.metadata["confirmation_token"])
        self.assertEqual(wrong.metadata["soft_confirm_attempts"], 2)
        gate.on_attempt_cb.assert_not_called()
        confirmed = gate(self._call(None, confirm=True))
        self.assertTrue(confirmed.allowed)
        self.assertEqual(confirmed.metadata["matched_object_id"], oid)
        self.assertTrue(confirmed.metadata["confirmed_after_evidence"])
        self._assert_no_replan_exhaustion(confirmed)
        gate.on_attempt_cb.assert_called_once_with(confirmed)

    def test_unbound_boiler_delivers_full_evidence_and_later_refutation_is_hard(self) -> None:
        """贴近未绑定的锅炉时交付完整证据，后续实例反证优先于确认。"""
        gate, daemon, oid, _ = self._make_gate(target="boiler", distance=0.10)
        node = daemon.memory.graph.objects[oid]
        det = daemon.current_detections[0]
        daemon.memory.graph.objects.clear()
        det.object_id = None
        first = gate(self._call(None))
        self.assertFalse(first.allowed)
        bundle = first.metadata["observation_bundle"]
        self.assertIsNone(bundle["memory_evidence"]["object_id"])
        self.assertEqual(bundle["visual_evidence"]["front_rgb_path"], str(self.rgb_path))
        self.assertEqual(bundle["visual_evidence"]["reference_image_path"], str(self.reference_path))
        self.assertTrue(Path(bundle["visual_evidence"]["target_crop_path"]).is_file())
        self.assertTrue(bundle["detection_evidence"]["target_detected"])
        self.assertAlmostEqual(bundle["geometry_evidence"]["surface_distance_m"], 0.10)
        self.assertEqual(first.metadata["claim_key"], "unbound:subtask-1:boiler")
        warning = next(w for w in first.metadata["warnings"] if w["code"] == "unbound_target_instance")
        self.assertEqual(warning["severity"], "SOFT_RISK")
        self.assertEqual(first.metadata["max_soft_confirm_attempts"], 8)
        token = first.metadata["confirmation_token"]
        objectless_confirm = gate(self._call(None, confirm=True, confirmation_token=token))
        self.assertTrue(objectless_confirm.allowed)
        self.assertEqual(objectless_confirm.metadata["claim_key"], first.metadata["claim_key"])
        self.assertIsNone(objectless_confirm.metadata["matched_object_id"])
        self.assertTrue(objectless_confirm.metadata["confirmed_after_evidence"])
        self._assert_no_replan_exhaustion(objectless_confirm)

        renewed = gate(self._call(None))
        daemon.memory.graph.objects[oid] = node
        det.object_id = oid
        daemon.memory.update_object_belief(oid, status="refuted")
        rejected = gate(self._call(None, confirm=True, confirmation_token=renewed.metadata["confirmation_token"]))
        self.assertFalse(rejected.allowed)
        self.assertEqual(rejected.reason, "target_object_refuted")
        self.assertEqual(rejected.metadata["gate_state"], "protocol_reject")
        self._assert_no_replan_exhaustion(rejected)
        gate.on_attempt_cb.assert_called_once_with(objectless_confirm)

    def test_token_survives_map_revision_change_and_small_move(self) -> None:
        """地图修订推进与 0.30m 小位移不使已签发确认令牌失效。"""
        gate, daemon, oid, _ = self._make_gate()
        first = gate(self._call(oid))
        token = first.metadata["confirmation_token"]
        daemon.memory.map_revision += 1
        daemon.agent_pose = lambda: ((0.30, 0.0, 0.0), 0.0, (0.30, 0.0, 0.0))
        confirmed = gate(self._call(oid, confirm=True, confirmation_token=token))
        self.assertTrue(confirmed.allowed)
        self.assertTrue(confirmed.metadata["confirmed_after_evidence"])
        self._assert_no_replan_exhaustion(confirmed)

    def test_unrelated_object_belief_change_keeps_token_valid(self) -> None:
        """无关对象 B 的真实信念更新推进 map_revision，但目标 A 的令牌仍有效。"""
        gate, daemon, oid, second_id = self._make_gate(second_object=True)
        self.assertIsNotNone(second_id)
        first = gate(self._call(oid))
        revision_before = int(daemon.memory.map_revision)
        daemon.memory.update_object_belief(second_id, status="confirmed")
        self.assertGreater(int(daemon.memory.map_revision), revision_before)
        confirmed = gate(self._call(
            oid, confirm=True, confirmation_token=first.metadata["confirmation_token"],
        ))
        self.assertTrue(confirmed.allowed)
        self.assertTrue(confirmed.metadata["confirmed_after_evidence"])

    def test_in_place_turn_keeps_token_valid(self) -> None:
        """机器人原地转向只改变 yaw，不改变挑战空间位置。"""
        gate, daemon, oid, _ = self._make_gate()
        first = gate(self._call(oid))
        daemon.agent_pose = lambda: ((0.0, 0.0, 0.0), 1.5707963267948966, (0.0, 0.0, 0.0))
        confirmed = gate(self._call(
            oid, confirm=True, confirmation_token=first.metadata["confirmation_token"],
        ))
        self.assertTrue(confirmed.allowed)
        self.assertTrue(confirmed.metadata["confirmed_after_evidence"])

    def test_token_invalidates_after_large_move(self) -> None:
        """1.2m 位移超过挑战空间边界，旧令牌必须失效并签发新挑战。"""
        gate, daemon, oid, _ = self._make_gate()
        first = gate(self._call(oid))
        old_token = first.metadata["confirmation_token"]
        daemon.agent_pose = lambda: ((1.2, 0.0, 0.0), 0.0, (1.2, 0.0, 0.0))
        retry = gate(self._call(oid, confirm=True, confirmation_token=old_token))
        self.assertFalse(retry.allowed)
        self.assertEqual(retry.metadata["gate_state"], "needs_confirmation")
        self.assertNotEqual(retry.metadata["confirmation_token"], old_token)
        self._assert_no_replan_exhaustion(retry)

    def test_old_token_rejected_after_large_move_and_return(self) -> None:
        """移离再回原点不能复用旧令牌，重新签发的令牌必须不同且旧令牌被拒。"""
        gate, daemon, oid, _ = self._make_gate()
        first = gate(self._call(oid))
        old_token = first.metadata["confirmation_token"]
        daemon.agent_pose = lambda: ((1.2, 0.0, 0.0), 0.0, (1.2, 0.0, 0.0))
        gate.invalidate_soft_challenge_if_moved()
        self.assertIsNone(gate._soft_challenge)
        daemon.agent_pose = lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0))
        renewed = gate(self._call(oid))
        self.assertFalse(renewed.allowed)
        new_token = renewed.metadata["confirmation_token"]
        self.assertNotEqual(new_token, old_token)
        rejected = gate(self._call(oid, confirm=True, confirmation_token=old_token))
        self.assertFalse(rejected.allowed)
        self.assertEqual(rejected.metadata["gate_state"], "needs_confirmation")
        self.assertEqual(rejected.metadata["confirmation_token"], new_token)
        self._assert_no_replan_exhaustion(rejected)
        gate.on_attempt_cb.assert_not_called()

    def test_refutation_invalidates_token_and_is_hard_rejected(self) -> None:
        """目标在挑战后被反证，携带旧令牌确认仍必须硬拒。"""
        gate, daemon, oid, _ = self._make_gate()
        first = gate(self._call(oid))
        daemon.memory.update_object_belief(oid, status="refuted")
        rejected = gate(self._call(
            oid, confirm=True, confirmation_token=first.metadata["confirmation_token"],
        ))
        self.assertFalse(rejected.allowed)
        self.assertEqual(rejected.reason, "target_object_refuted")
        self.assertEqual(rejected.metadata["gate_state"], "protocol_reject")
        self._assert_no_replan_exhaustion(rejected)
        gate.on_attempt_cb.assert_not_called()

    def test_four_hard_protocol_errors_reject_even_with_confirm(self) -> None:
        """未知、冲突、漂移与反证四类协议错误不被 confirm 放行。"""
        gate, daemon, oid, second_id = self._make_gate(second_object=True)
        self.assertIsNotNone(second_id)
        daemon.current_candidates = lambda _target: [{"id": "M1", "object_id": oid}]
        daemon._emitted_rank_bindings = {
            "M1": {"object_id": second_id, "world_xyz": [2.2, 0.0, 0.0]},
        }
        cases = (
            (self._call("missing", confirm=True, confirmation_token="bad"), "unknown_target_object_id"),
            (self._call(oid, target_id=second_id, confirm=True, confirmation_token="bad"),
             "conflicting_target_references"),
            (self._call(target_id="M1", confirm=True, confirmation_token="bad"),
             "target_reference_drifted_or_reassigned"),
        )
        for call, expected in cases:
            with self.subTest(reason=expected):
                result = gate(call)
                self.assertFalse(result.allowed)
                self.assertEqual(result.reason, expected)
                self.assertEqual(result.metadata["gate_state"], "protocol_reject")
                self._assert_no_replan_exhaustion(result)
        daemon.memory.update_object_belief(oid, status="refuted")
        refuted = gate(self._call(oid, confirm=True, confirmation_token="bad"))
        self.assertFalse(refuted.allowed)
        self.assertEqual(refuted.reason, "target_object_refuted")
        self._assert_no_replan_exhaustion(refuted)
        gate.on_attempt_cb.assert_not_called()

    def test_bedside_table_confusable_warns_then_confirms(self) -> None:
        """bedside table 混淆证据转为结构化警告，确认后仍可完成。"""
        gate, daemon, oid, _ = self._make_gate(target="table")
        det = daemon.current_detections[0]
        det.label = "bedside table"
        det.candidate_scores = {"bedside table": 0.95}
        daemon.memory._object_meta[oid].keyframe_verified_obs["kf1"] = (
            "bedside table", (0.5, 0.0, 0.0), "sam3",
        )
        first = gate(self._call(oid))
        self.assertFalse(first.allowed)
        self.assertIn("confusable_or_competing_class", first.metadata["warning_codes"])
        self._assert_no_replan_exhaustion(first)
        confirmed = gate(self._call(
            oid, confirm=True, confirmation_token=first.metadata["confirmation_token"],
        ))
        self.assertTrue(confirmed.allowed)

    def test_far_surface_distance_warns_then_confirms(self) -> None:
        """1.5m 远距不触发硬拒或重规划，携带证据确认后放行。"""
        gate, daemon, oid, _ = self._make_gate(distance=1.5)
        first = gate(self._call(oid))
        self.assertFalse(first.allowed)
        self.assertIn("distance_above_stop_radius", first.metadata["warning_codes"])
        warning = next(
            item for item in first.metadata["warnings"]
            if item["code"] == "distance_above_stop_radius"
        )
        self.assertEqual(warning["surface_distance_m"], 1.5)
        self._assert_no_replan_exhaustion(first)
        confirmed = gate(self._call(
            oid, confirm=True, confirmation_token=first.metadata["confirmation_token"],
        ))
        self.assertTrue(confirmed.allowed)
        self._assert_no_replan_exhaustion(confirmed)

    def test_strict_mode_keeps_existing_far_surface_rejection(self) -> None:
        """默认严格模式仍保留远距拒停与原有耗尽预算，不受软确认实现影响。"""
        gate, _daemon, oid, _ = self._make_gate(distance=0.5, stop_gate_mode="strict", surface_measurer=Mock(return_value=(1.5, 0.0)))
        first = gate(self._call(oid))
        second = gate(self._call(oid))
        self.assertFalse(first.allowed)
        self.assertEqual(first.reason, "target_surface_too_far")
        self.assertEqual(first.metadata["gate_state"], "reject_retry")
        self.assertEqual(second.metadata["gate_state"], "reject_exhausted")
        self.assertTrue(second.metadata["force_replan_or_abort"])
        gate.on_attempt_cb.assert_not_called()

    def test_object_modality_without_risks_accepts_first_call(self) -> None:
        """object 模态且无风险警告时首次调用直接放行，不强制二次确认。"""
        for args in ({}, {"confirm": True}, {"confirm": True, "confirmation_token": " "}):
            with self.subTest(args=args):
                gate, _daemon, oid, _ = self._make_gate(modality="object")
                result = gate(self._call(oid, **args))
                self.assertTrue(result.allowed)
                self.assertFalse(result.metadata["confirmed_after_evidence"])
                self.assertNotIn("warnings", result.metadata)
                gate.on_attempt_cb.assert_called_once_with(result)

    def test_obstacle_warning_requires_target_beyond_clearance_margin(self) -> None:
        for surface, obstacle_expected in ((0.10, False), (0.35, False), (0.351, True)):
            with self.subTest(surface=surface):
                gate, daemon, oid, _ = self._make_gate(distance=surface)
                daemon.occ_grid = SimpleNamespace(swept_clearance=lambda *_: {
                    "obstacle_m": 0.10, "verified_free_m": 0.10,
                })
                receipt = gate(self._call(oid))
                geometry = receipt.metadata["observation_bundle"]["geometry_evidence"]
                self.assertEqual(geometry["forward_clearance_m"], 0.10)
                self.assertEqual(geometry["surface_distance_m"], surface)
                self.assertEqual("obstacle_ahead" in receipt.metadata["warning_codes"], obstacle_expected)

    def test_carryover_warning_requires_known_prior_subtask(self) -> None:
        for source in (None, "current", "prior"):
            with self.subTest(source=source):
                gate, daemon, oid, _ = self._make_gate()
                gate.set_soft_context(subtask_id="current", goal_modality="image", subtask_index=2)
                daemon.memory.graph.objects[oid].subtask_id = source
                receipt = gate(self._call(oid))
                self.assertEqual("cross_subtask_carryover" in receipt.metadata["warning_codes"], source == "prior")

    def test_mismatched_claimed_label_requires_confirmation(self) -> None:
        """显式实例与 target_label 冲突时给出警告，确认后才允许软放行。"""
        gate, _daemon, oid, _ = self._make_gate(modality="object")
        first = gate(self._call(oid, target_label="bed"))
        self.assertFalse(first.allowed)
        self.assertIn("target_label_mismatch", first.metadata["warning_codes"])
        self._assert_no_replan_exhaustion(first)
        confirmed = gate(self._call(
            oid, target_label="bed", confirm=True,
            confirmation_token=first.metadata["confirmation_token"],
        ))
        self.assertTrue(confirmed.allowed)
        self.assertTrue(confirmed.metadata["confirmed_after_evidence"])
        self._assert_no_replan_exhaustion(confirmed)

    def test_repeated_unconfirmed_challenge_has_two_quiet_retries(self) -> None:
        """同一挑战重复未确认时，前两次额外调用保持原提示，第三次才追加回传提醒。"""
        gate, _daemon, oid, _ = self._make_gate()
        first = gate(self._call(oid))
        token = first.metadata["confirmation_token"]
        second = gate(self._call(oid, confirmation_token=token))
        third = gate(self._call(oid, confirmation_token=token))
        fourth = gate(self._call(oid, confirmation_token=token))
        for result in (second, third):
            self.assertFalse(result.allowed)
            self.assertNotIn("已重复返回同一挑战", result.metadata["guidance"])
            self.assertEqual(result.metadata["confirmation_token"], token)
        self.assertFalse(fourth.allowed)
        self.assertIn("已重复返回同一挑战", fourth.metadata["guidance"])
        self.assertEqual(fourth.metadata["confirmation_token"], token)
        self._assert_no_replan_exhaustion(fourth)


class SoftConfirmationPoolConfigTests(unittest.TestCase):
    """验证单臂与共享池入口解析并透传 soft_confirm 模式。"""

    @staticmethod
    def _fixture(root: Path):
        """构造最小 episode、场景文件与可捕获 runner 参数的假客户端。"""
        from tests.unit.habitat_benchmark_fixtures import (
            FakeSceneSim,
            FakeBenchmarkChat,
            fake_subtask_report,
            make_episode,
        )

        scene_cfg = root / "cfg.json"
        scene_cfg.write_text("{}", encoding="utf-8")
        scene_root = root / "scenes"
        scene_file = scene_root / "00824-test" / "00824.basis.glb"
        scene_file.parent.mkdir(parents=True)
        scene_file.write_bytes(b"glb")
        episode = make_episode(
            benchmark="goat", scene_id="00824-test/00824.basis.glb",
            scene_code="00824", episode_id="1",
        )
        return scene_cfg, scene_root, episode, FakeSceneSim, FakeBenchmarkChat, fake_subtask_report

    @staticmethod
    def _runner_factory(seen: list[str], fake_subtask_report):
        """返回记录 stop_gate_mode 的最小 FakeRunner 工厂。"""
        def factory(**kwargs):
            seen.append(kwargs["stop_gate_mode"])

            class _FakeRunner:
                def run_sequential_episode(self, subtasks, **_kwargs):
                    return {
                        "status": "ok",
                        "subtasks": [
                            fake_subtask_report(st.subtask_id, st.target_category)
                            for st in subtasks
                        ],
                        "observed_ingest_view_names": ["front", "left", "back", "right"],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                    }

            return _FakeRunner()

        return factory

    def test_single_arm_pool_resolves_and_persists_soft_confirm(self) -> None:
        """单臂官方池把 soft_confirm 传给 runner 并写入 summary、episode 与 manifest。"""
        from embodied_navigation.agent.adapters import run_official_benchmark

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_cfg, scene_root, episode, dummy_sim, chat_cls, report = self._fixture(root)
            seen: list[str] = []
            out_dir = root / "single"
            summary = run_official_benchmark(
                [episode], scene_dataset_config=scene_cfg, scene_root=scene_root,
                output_dir=out_dir, chat_client=chat_cls(), benchmark="goat",
                stop_gate_mode="soft_confirm", max_workers=1,
                sim_factory_override=lambda _scene: lambda: dummy_sim(),
                runner_factory_override=self._runner_factory(seen, report),
            )
            self.assertEqual(seen, ["soft_confirm"])
            self.assertEqual(summary["stop_gate_mode"], "soft_confirm")
            self.assertEqual(summary["arm_signature"]["stop_gate_mode"], "soft_confirm")
            episode_doc = json.loads((out_dir / "episodes" / "00824" / "1.json").read_text(encoding="utf-8"))
            self.assertEqual(episode_doc["run_config"]["stop_gate_mode"], "soft_confirm")
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["arm_signature"]["stop_gate_mode"], "soft_confirm")

            invalid_dir = root / "invalid_single"
            with self.assertRaises(ValueError):
                run_official_benchmark(
                    [episode], scene_dataset_config=scene_cfg, scene_root=scene_root,
                    output_dir=invalid_dir, chat_client=chat_cls(), benchmark="goat",
                    stop_gate_mode="invalid",
                )
            self.assertFalse(invalid_dir.exists())

    def test_multi_arm_pool_resolves_and_persists_soft_confirm(self) -> None:
        """多臂共享池把 soft_confirm 传给 runner 并写入 summary 与 manifest。"""
        from embodied_navigation.agent.adapters import OfficialBenchmarkArmSpec, run_multi_arm_official_benchmark

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scene_cfg, scene_root, episode, dummy_sim, chat_cls, report = self._fixture(root)
            seen: list[str] = []
            out_dir = root / "multi"
            summary = run_multi_arm_official_benchmark(
                [OfficialBenchmarkArmSpec(
                    arm_id="soft", episodes=[episode], scene_dataset_config=scene_cfg,
                    scene_root=scene_root, output_dir=out_dir, chat_client=chat_cls(),
                    benchmark="goat", stop_gate_mode="soft_confirm",
                    sim_factory_override=lambda _scene: lambda: dummy_sim(),
                    runner_factory_override=self._runner_factory(seen, report),
                )],
                max_workers=1, max_concurrent_scenes=1,
            )
            self.assertEqual(seen, ["soft_confirm"])
            self.assertEqual(summary["soft"]["stop_gate_mode"], "soft_confirm")
            self.assertEqual(summary["soft"]["arm_signature"]["stop_gate_mode"], "soft_confirm")
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["arm_signature"]["stop_gate_mode"], "soft_confirm")

            invalid_dir = root / "invalid_multi"
            with self.assertRaises(ValueError):
                run_multi_arm_official_benchmark(
                    [OfficialBenchmarkArmSpec(
                        arm_id="bad", episodes=[episode], scene_dataset_config=scene_cfg,
                        scene_root=scene_root, output_dir=invalid_dir, chat_client=chat_cls(),
                        benchmark="goat", stop_gate_mode="invalid",
                    )],
                    max_workers=1, max_concurrent_scenes=1,
                )
            self.assertFalse(invalid_dir.exists())


class TestFinishObservationAttachments(unittest.TestCase):
    """验证软确认拒绝时的视觉证据包同时进入工具 JSON 与 VLM 附件。"""

    def test_needs_confirmation_attaches_nested_visual_evidence(self) -> None:
        from embodied_navigation.agent.runtime import (
            AssistantTurn,
            EmbodiedAgentRuntime,
            FinishCheckResult,
            PrefixStableContextManager,
            default_after_tool_hook,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = [root / name for name in ("front.png", "crop.png", "reference.png")]
            for path in paths:
                Image.new("RGB", (48, 36), (80, 120, 160)).save(path)
            visual_evidence = {
                "front_rgb_path": str(paths[0]),
                "target_crop_path": str(paths[1]),
                "reference_image_path": str(paths[2]),
            }
            observation_bundle = {
                "visual_evidence": visual_evidence,
                "confirmation_token": "confirm-token",
            }
            context = PrefixStableContextManager(
                system_prompt="SYS",
                initial_task_prompt="GOAL",
                allowed_image_roots=[root],
            )
            runtime = EmbodiedAgentRuntime(
                chat_client=SimpleNamespace(),
                context=context,
                after_tool_hook=default_after_tool_hook(),
                before_finish_hook=lambda call: FinishCheckResult(
                    allowed=False,
                    reason="needs_confirmation",
                    metadata={"observation_bundle": observation_bundle},
                ),
            )
            call = ToolCall("finish-attachment", "finish_task", {})
            result, verdict = runtime._run_tool(call)

            self.assertFalse(verdict.allowed)
            self.assertEqual(result.payload["observation_bundle"], observation_bundle)
            self.assertEqual(tuple(image.path for image in result.images), tuple(paths))
            context.append_tool_exchange(
                AssistantTurn(tool_calls=(call,)), [result], followup_text="请确认目标"
            )
            image_parts = [
                part
                for message in context.build_messages()
                if message["role"] == "user" and isinstance(message["content"], list)
                for part in message["content"]
                if part.get("type") == "image_url"
            ]
            self.assertEqual(len(image_parts), 3)


if __name__ == "__main__":
    unittest.main()
