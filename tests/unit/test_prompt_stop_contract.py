"""Prompt 停止契约、工具契约纪律与跨子任务核验凭据专项单元测试（基础契约与 R1–R5）。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner.runner import (
    HabitatAgentRunner,
    _evaluate_subtask_verification_tool,
    _has_competing_confusor_detection,
    invalidate_subtask_confirmed_beliefs,
    query_belief_status_as_of,
    reset_subtask_rank_bindings,
)
from embodied_navigation.agent.prompts.embodied_prompts import (
    AGENT_RUNTIME_SYSTEM_PROMPT,
    build_agent_system_prompt,
    build_subtask_prompt,
    precise_stop_guidance,
    resolve_stop_contract,
    sanitize_subtask_instruction,
)
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall, ToolResult, TurnUsage
from embodied_navigation.localization_mapping.semantic_mapping import RoomNode
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
)

from prompt_stop_test_fixtures import _DummySimForSubtaskSwitch, _flatten_content, _make_det


class TestPromptStopContract(unittest.TestCase):
    """Prompt 停止契约、工具契约纪律与跨子任务核验凭据专项单元测试（基础契约与 R1–R5）。"""

    def test_goat_prompt_eliminates_1_8m_early_stop_and_requires_0_25m_precision(self) -> None:
        """GOAT 提示词严禁再出现 1.8m 安全完成诱导，必须明确 0.25m 官方线与像素精近。"""
        contract = resolve_stop_contract(
            eval_mode_label="official_goat",
            approach_profile="strict_viewpoint",
            stop_radius_m=1.8,
        )
        self.assertEqual(contract.benchmark, "goat")
        self.assertAlmostEqual(contract.official_success_radius_m, 0.25, places=6)
        self.assertAlmostEqual(contract.guided_stop_radius_m, 0.20, places=6)
        self.assertAlmostEqual(contract.online_surface_proxy_m or 0.0, 0.60, places=6)
        self.assertAlmostEqual(contract.verifier_stop_radius_m, 1.00, places=6)
        self.assertAlmostEqual(contract.approach_radius_m, 1.8, places=6)

        raw_instr = (
            "Find the specific 'refrigerator' matching description: "
            "\"silver fridge within 2 m of the sink\". "
            "Verify its appearance/location contrastively, approach within 1.80 m "
            "with direct line of sight, and call finish_task(result_type='arrived', "
            "target_label='refrigerator')."
        )
        sub_prompt = build_subtask_prompt(
            subtask_index=1,
            total_subtasks=5,
            target_category="refrigerator",
            instruction=raw_instr,
            stop_radius_m=1.8,
            max_primitive_steps=500,
            eval_mode_label="official_goat",
            approach_profile="strict_viewpoint",
            enable_pixel_goal=True,
            is_transition=False,
            goal_modality="description",
        )
        self.assertNotIn("within 1.80 m", sub_prompt)
        self.assertNotIn("within 1.8 m", sub_prompt)
        self.assertIn("silver fridge within 2 m of the sink", sub_prompt)
        self.assertIn("official_success_radius_m=0.25", sub_prompt)
        self.assertIn("online_surface_proxy_m=0.60", sub_prompt)
        self.assertIn("verifier_stop_radius_m=1.00", sub_prompt)
        self.assertIn("approach_radius_m=1.80", sub_prompt)
        self.assertIn("NOT safe to finish", sub_prompt)
        self.assertIn("query_pixel_3d", sub_prompt)
        self.assertIn("goto_pixel", sub_prompt)
        self.assertIn("<=0.20-0.25 m", sub_prompt)

    def test_explicit_benchmark_precedence_no_0_60m_ovon_override_and_motion_param(self) -> None:
        """显式 OVON 优先于 stretch_viewpoint 且不覆写 0.60m；禁像素工具时用 maneuver(motion=...)。"""
        c_ovon_stretch = resolve_stop_contract(
            eval_mode_label="official_hm3d_ovon",
            approach_profile="stretch_viewpoint",
            stop_radius_m=1.8,
        )
        self.assertEqual(c_ovon_stretch.benchmark, "ovon")
        self.assertAlmostEqual(c_ovon_stretch.official_success_radius_m, 1.00, places=6)
        self.assertAlmostEqual(c_ovon_stretch.guided_stop_radius_m, 0.90, places=6)
        self.assertAlmostEqual(c_ovon_stretch.verifier_stop_radius_m, 0.90, places=6)

        # P1-5：official_hm3d_ovon + stretch_viewpoint 系统提示不得出现矛盾的 0.60 m 覆盖
        sys_ovon_stretch = build_agent_system_prompt(
            eval_mode_label="official_hm3d_ovon",
            approach_profile="stretch_viewpoint",
            enable_pixel_goal=True,
            stop_radius_m=1.8,
        )
        self.assertIn("OVON Stop Contract", sys_ovon_stretch)
        self.assertIn("0.90 m", sys_ovon_stretch)
        self.assertNotIn("0.60 m", sys_ovon_stretch)

        # P1-5：enable_pixel_goal=False 时用 maneuver(motion=...)，严禁出现错误参数名 maneuver(action=...)
        for profile in ("standard", "strict_viewpoint", "stretch_viewpoint"):
            sys_no_px = build_agent_system_prompt(
                eval_mode_label="official_goat",
                approach_profile=profile,
                enable_pixel_goal=False,
                stop_radius_m=1.8,
            )
            self.assertNotIn("query_pixel_3d", sys_no_px)
            self.assertNotIn("goto_pixel", sys_no_px)
            self.assertNotIn("maneuver(action=", sys_no_px)
            self.assertIn("maneuver(motion=", sys_no_px)
            self.assertIn("navigate_to(object_id=...)", sys_no_px)

        sub_no_px = build_subtask_prompt(
            subtask_index=1,
            total_subtasks=3,
            target_category="chair",
            instruction="Find 'chair', approach within 1.80 m with direct line of sight, and call finish_task.",
            stop_radius_m=1.8,
            max_primitive_steps=500,
            eval_mode_label="official_goat",
            approach_profile="stretch_viewpoint",
            enable_pixel_goal=False,
        )
        self.assertNotIn("query_pixel_3d", sub_no_px)
        self.assertNotIn("goto_pixel", sub_no_px)
        self.assertNotIn("maneuver(action=", sub_no_px)
        self.assertIn("maneuver(motion=", sub_no_px)
        self.assertNotIn("within 1.80 m", sub_no_px)

    def test_ovon_prompt_uses_2d_horizontal_surface_footprint_not_3d_centroid(self) -> None:
        """OVON 提示词明确 1.0m 官方线与 0.9m 2D 水平表面/footprint 距离口径。"""
        raw_instr = (
            "Find a 'mirror' in this indoor house, inspect contrastively if uncertain, "
            "get within 1.80 m with direct line of sight on the same floor, "
            "and call finish_task(result_type='arrived', target_label='mirror')."
        )
        sub_prompt = build_subtask_prompt(
            subtask_index=1,
            total_subtasks=1,
            target_category="mirror",
            instruction=raw_instr,
            stop_radius_m=1.8,
            max_primitive_steps=500,
            eval_mode_label="official_hm3d_ovon",
            approach_profile="strict_viewpoint",
        )
        self.assertNotIn("get within 1.80 m", sub_prompt)
        self.assertIn("official_success_radius_m=1.00", sub_prompt)
        self.assertIn("guided_surface_stop_m=0.90", sub_prompt)
        self.assertIn("2D horizontal surface/footprint distance", sub_prompt)
        self.assertIn("3D centroid distance", sub_prompt)

    def test_system_prompt_tool_contracts_confusion_backoff_and_finish_latch(self) -> None:
        """系统提示词必须固化持久 object_id、统一信念词表、正确 motion 参数、高混淆退避与 finish_latch。"""
        sys_prompt = AGENT_RUNTIME_SYSTEM_PROMPT
        self.assertNotIn("mosaic2x2", sys_prompt)
        self.assertNotIn("nearest walkable stand point", sys_prompt)
        self.assertNotIn("maneuver(action=", sys_prompt)

        for token in (
            "object_id",
            "resolved_object_id",
            "id_reassigned_warning",
            "coordinate_drift_m",
            "'tentative'",
            "'candidate'",
            "'refuted'",
            "maneuver(motion=",
            "turn_in_place",
            "executed_angle_deg",
            "resolved_view",
            "surface_warning",
            "reached_goal",
            "waypoint_residual_m",
            "candidate_surface_distance_m",
            "base_to_horizontal_2d_m",
            "next_action",
            "gate_state='reject_exhausted'",
            "force_replan_or_abort=true",
            "truncated=true",
            "finish_latch",
            "<=0.25 m",
        ):
            self.assertIn(token, sys_prompt)

        for pair in (
            "mirror/window",
            "refrigerator/chest freezer",
            "microwave/toaster",
            "flower vase/decorative vase",
            "island/cabinet",
            "carpet/rug",
        ):
            self.assertIn(pair, sys_prompt)

        guidance = precise_stop_guidance()
        self.assertIn("nearest walkable stand point", guidance)
        self.assertIn("Never back off", guidance)
        self.assertIn("Finish latch", guidance)

        sanitized = sanitize_subtask_instruction(
            "Stop within 1.80 m is safe to finish.",
            contract=resolve_stop_contract(eval_mode_label="official_goat", stop_radius_m=1.8),
        )
        self.assertNotIn("1.80 m", sanitized)
        self.assertIn("0.25 m", sanitized)

    def test_invalidate_subtask_confirmed_beliefs_cas_idempotent_and_prefix_history(self) -> None:
        """作废 confirmed 必须持锁条件更新、不覆写并发 refuted、支持幂等重试，并可按前缀读出降级前后状态。"""
        sim = _DummySimForSubtaskSwitch()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=td,
                memory_backend="tree_graph",
            )
            # 保留生产原生记忆锁路径（不人工替换为 RLock），确保原生锁下条件降级无死锁
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            daemon.memory.graph.rooms["room_1"] = RoomNode(
                room_id="room_1",
                floor_id="floor_0",
                alias="kitchen",
                anchor_keyframe_ids=[kf_id],
                representative_rgb_paths=[],
                centroid_xyz=[1.0, 2.0, 0.0],
                bounds_min_xyz=[0.0, 0.0, 0.0],
                bounds_max_xyz=[2.0, 4.0, 2.5],
                clearance_m=1.2,
            )

            obj_conf, _ = daemon.memory.add_or_fuse_object(
                label="refrigerator",
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.0, 0.8],
                confidence=0.92,
                producer="sam3",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_conf.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.0, 0.8],
                extent_xyz=[0.6, 0.6, 1.5],
                label="refrigerator",
                confidence=0.92,
            )
            obj_ref, _ = daemon.memory.add_or_fuse_object(
                label="chair",
                keyframe_id=kf_id,
                local_xyz=[2.5, 0.0, 0.4],
                confidence=0.80,
                producer="sam3",
            )
            daemon.memory.update_object_belief(obj_conf.object_id, status="confirmed", note="sub1 target")
            daemon.sync_object_belief_to_causal_ledger(
                obj_conf.object_id, status="confirmed", note="sub1 target"
            )
            daemon.memory.update_object_belief(
                obj_ref.object_id, status="refuted", new_label="table", note="actually table"
            )
            daemon._emitted_rank_bindings["M1"] = {"object_id": obj_conf.object_id, "label": "refrigerator"}

            t_before = int(daemon._last_ledger_ts_ns)
            rev_before = daemon.memory.map_revision

            # 1) 真实账本写入之后再抛错，重试必须向账本透传同一 event_id/source_revision/event_ns 且账本零重复条目
            sync_calls: list[dict] = []
            orig_sync = daemon.sync_object_belief_to_causal_ledger

            def _post_write_flaky_sync(
                oid: str,
                *,
                status: str,
                new_label: str | None = None,
                note: str = "",
                event_id: str | None = None,
                source_revision: int | None = None,
                event_ns: int | None = None,
            ) -> bool:
                sync_calls.append(
                    {
                        "oid": oid,
                        "status": status,
                        "new_label": new_label,
                        "note": note,
                        "event_id": event_id,
                        "source_revision": source_revision,
                        "event_ns": event_ns,
                    }
                )
                wrote = orig_sync(
                    oid,
                    status=status,
                    new_label=new_label,
                    note=note,
                    event_id=event_id,
                    source_revision=source_revision,
                    event_ns=event_ns,
                )
                if len(sync_calls) == 1:
                    raise RuntimeError("transient_post_write_error")
                return wrote

            with mock.patch.object(
                daemon, "sync_object_belief_to_causal_ledger", side_effect=_post_write_flaky_sync
            ):
                with self.assertRaises(RuntimeError):
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g02")
                rev_after_first = daemon.memory.map_revision
                # 重试必须幂等补完账本同步、零重复条目且不再递增 map_revision
                demoted_retry = invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g02")

            reset_subtask_rank_bindings(daemon, subtask_key="ep_1_g02")
            self.assertEqual(demoted_retry, 0)
            self.assertGreater(rev_after_first, rev_before)
            self.assertEqual(daemon.memory.map_revision, rev_after_first)
            self.assertEqual(len(sync_calls), 2)
            # 纯降级绝不传 new_label，且两次调用透传同一确定性 event_id / source_revision / event_ns
            self.assertIsNone(sync_calls[0]["new_label"])
            self.assertIsNone(sync_calls[1]["new_label"])
            self.assertIsNotNone(sync_calls[0]["event_id"])
            self.assertEqual(sync_calls[0]["event_id"], sync_calls[1]["event_id"])
            self.assertEqual(sync_calls[0]["source_revision"], sync_calls[1]["source_revision"])
            self.assertEqual(sync_calls[0]["event_ns"], sync_calls[1]["event_ns"])
            tent_events = [
                ev
                for ev in daemon.causal_ledger.belief_events_for_object(obj_conf.object_id)
                if (ev.get("status") if isinstance(ev, dict) else getattr(ev, "status", None)) == "tentative"
            ]
            self.assertEqual(len(tent_events), 1)
            t_demote = int(daemon._subtask_belief_revision_log[-1]["as_of_ns"])
            self.assertGreater(t_demote, t_before)
            self.assertTrue(str(daemon._subtask_belief_revision_log[-1]["event_id"]).startswith("subtask_demote:"))

            # 降级之后再执行一次真实 refuted 写入并同步因果账本，检验三时点（confirmed -> tentative -> refuted）
            daemon.memory.update_object_belief(obj_conf.object_id, status="refuted", note="later disproven")
            daemon.sync_object_belief_to_causal_ledger(obj_conf.object_id, status="refuted", note="later disproven")
            rev_after_refute = daemon.memory.map_revision
            t_refute = int(daemon._last_ledger_ts_ns)
            self.assertGreater(t_refute, t_demote)

            # 三时点信念状态精确回放：降级前 confirmed -> 降级后 tentative -> 后续 refuted
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, as_of_ns=t_before), "confirmed")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, as_of_ns=t_demote), "tentative")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, as_of_ns=t_refute), "refuted")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, map_revision=rev_before), "confirmed")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, map_revision=rev_after_first), "tentative")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, map_revision=rev_after_refute), "refuted")

            # 从真实 daemon.query_world_memory 直接读出三时点 belief_status：confirmed -> tentative -> refuted/过滤
            pref_before = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_before
            )
            pref_demote = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_demote
            )
            pref_refute = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_refute
            )
            row_before = next(o for o in pref_before["top_objects"] if o["object_id"] == obj_conf.object_id)
            row_demote = next(o for o in pref_demote["top_objects"] if o["object_id"] == obj_conf.object_id)
            self.assertEqual(row_before.get("belief_status"), "confirmed")
            self.assertEqual(row_demote.get("belief_status"), "tentative")
            self.assertFalse(any(o["object_id"] == obj_conf.object_id for o in pref_refute["top_objects"]))
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(obj_conf.object_id, t_refute), "refuted")

            # 2) refuted 先入账后补写历史降级事件：补写仍按原始 event_ns 有序归档，绝不静默跳过也不覆写后续 refuted
            obj_late, _ = daemon.memory.add_or_fuse_object(
                label="sofa",
                keyframe_id=kf_id,
                local_xyz=[1.8, 0.5, 0.5],
                confidence=0.90,
                producer="sam3",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_late.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.8, 0.5, 0.5],
                extent_xyz=[1.2, 0.8, 0.8],
                label="sofa",
                confidence=0.90,
            )
            daemon.memory.update_object_belief(obj_late.object_id, status="confirmed", note="sub2 sofa")
            daemon.sync_object_belief_to_causal_ledger(obj_late.object_id, status="confirmed", note="sub2 sofa")
            t_late_before = int(daemon._last_ledger_ts_ns)

            def _fail_before_write(*_args, **_kwargs):
                raise RuntimeError("pre_write_failure")

            with mock.patch.object(daemon, "sync_object_belief_to_causal_ledger", side_effect=_fail_before_write):
                with self.assertRaises(RuntimeError):
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g03")
            t_late_demote = int(daemon._subtask_belief_revision_log[-1]["as_of_ns"])
            self.assertGreater(t_late_demote, t_late_before)

            # 在补写之前先把 refuted 落账到 t_late_refute > t_late_demote
            daemon.memory.update_object_belief(obj_late.object_id, status="refuted", note="sofa disproven first")
            daemon.sync_object_belief_to_causal_ledger(
                obj_late.object_id, status="refuted", note="sofa disproven first"
            )
            t_late_refute = int(daemon._last_ledger_ts_ns)
            self.assertGreater(t_late_refute, t_late_demote)

            # 触发补写历史降级事件：必须按原始 t_late_demote 归档，三时点严格有序
            invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g03")
            late_q_before = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_late_before)
            late_q_demote = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_late_demote)
            late_q_refute = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_late_refute)
            late_row_before = next(o for o in late_q_before["top_objects"] if o["object_id"] == obj_late.object_id)
            late_row_demote = next(o for o in late_q_demote["top_objects"] if o["object_id"] == obj_late.object_id)
            self.assertEqual(late_row_before.get("belief_status"), "confirmed")
            self.assertEqual(late_row_demote.get("belief_status"), "tentative")
            self.assertFalse(any(o["object_id"] == obj_late.object_id for o in late_q_refute["top_objects"]))
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(obj_late.object_id, t_late_refute), "refuted")

            # 拓扑房间、refuted 记录与槽位隔离均正确
            self.assertEqual(daemon.memory._object_meta[obj_ref.object_id].epistemic_status, "refuted")
            self.assertIn("room_1", daemon.memory.graph.rooms)
            self.assertEqual(daemon._emitted_rank_bindings, {})

    def test_verification_credential_strict_mask_morphology_turn_and_empty_inspect(self) -> None:
        """严格校验核验凭据签发：拒掩码外同深度像素、无关检测、floor mattress 地板、原地转向与空 inspect_vision。"""
        obs_kfs = {"kf_0002"}
        bed_det = _make_det("bed", det_id="V_bed", mask_slice=(slice(16, 40), slice(20, 44)))
        chair_det = _make_det("chair", det_id="V_chair", mask_slice=(slice(16, 40), slice(20, 44)))

        # 1) 缺失 source_keyframe_id 或旧帧像素绝不签发
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult("q_no_kf", "query_pixel_3d", {"valid": True, "resolved_pixel_xy": [30.0, 28.0]}),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[bed_det],
            )
        )
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_old_kf",
                    "query_pixel_3d",
                    {"valid": True, "source_keyframe_id": "kf_0001", "resolved_pixel_xy": [30.0, 28.0]},
                ),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids={"kf_0001", "kf_0002"},
                current_detections=[bed_det],
            )
        )
        # 2) 点击目标掩码外的同深度像素（[5, 5] 在 bed 掩码外）绝不签发
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_outside",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": "kf_0002",
                        "resolved_pixel_xy": [5.0, 5.0],
                        "surface_class": "near_vertical_wall",
                    },
                ),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[bed_det],
            )
        )
        # 3) 帧内只有无关物体检测（chair 掩码内点击）绝不能为 bed 签发凭据
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_unrel",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": "kf_0002",
                        "resolved_pixel_xy": [30.0, 28.0],
                        "surface_class": "object_or_surface",
                    },
                ),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[chair_det],
            )
        )
        # 4) P1-8：floor mattress 绝不归类为 flat_floor，点击普通地板像素不可获凭据
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_mattress",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": "kf_0002",
                        "resolved_pixel_xy": [30.0, 60.0],
                        "surface_class": "floor",
                        "surface_warning": "Pixel hit floor",
                    },
                ),
                target_category="floor mattress",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[_make_det("floor mattress", mask_slice=(slice(50, 64), slice(10, 50)))],
            )
        )
        # 5) 单纯原地转向（turn_in_place / traveled_m=0）与空 inspect_vision 绝不签发凭据
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="maneuver",
                tool_res=ToolResult(
                    "m_turn",
                    "maneuver",
                    {"status": "completed", "motion_type": "turn_in_place", "executed_angle_deg": 30.0, "traveled_m": 0.0},
                ),
                target_category="bed",
                prev_prims=0,
                cur_prims=1,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[bed_det],
            )
        )
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="inspect_vision",
                tool_res=ToolResult("iv_empty", "inspect_vision", {"ok": True, "detections": []}),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[],
            )
        )
        # 5b) 后视图像素不可命中前视掩码；空 inspect_vision 不可借用旧检测；关视觉无检测纯平移不可签发
        fake_mem = types.SimpleNamespace(
            graph=types.SimpleNamespace(
                objects={
                    "obj_bed_1": types.SimpleNamespace(
                        label="bed",
                        world_center_xyz=[0.5, 0.0, 0.5],
                        local_extent_xyz=(0.5, 0.5, 0.6),
                    )
                },
                keyframe_poses={"kf_0002": np.eye(4, dtype=np.float64)},
            ),
            _object_meta={},
        )
        fake_daemon = types.SimpleNamespace(memory=fake_mem, vision_has_seg=True)
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_back_view",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": "kf_0002",
                        "resolved_view": "back",
                        "resolved_pixel_xy": [30.0, 28.0],
                        "surface_class": "object_or_surface",
                    },
                ),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[bed_det],
                daemon=fake_daemon,
            )
        )
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="inspect_vision",
                tool_res=ToolResult("iv_empty_borrow", "inspect_vision", {"ok": True, "detections": []}),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[bed_det],
                daemon=fake_daemon,
            )
        )
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="navigate_to",
                tool_res=ToolResult("nav_blind", "navigate_to", {"status": "completed", "traveled_m": 1.0}),
                target_category="bed",
                prev_prims=0,
                cur_prims=4,
                prev_kf_id="kf_0001",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[],
                vision_enabled=False,
                daemon=fake_daemon,
            )
        )
        # 5c) 缺掩码整框背景像素不可签发；observe_landmark 缺 det_id 不可签出空检测 ID
        no_mask_bed = _make_det("bed", det_id="V_nomask", mask_slice=None)
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_nomask",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": "kf_0002",
                        "resolved_view": "front",
                        "resolved_pixel_xy": [20.0, 20.0],
                        "surface_class": "object_or_surface",
                        "world_xyz": [0.45, 0.0, 0.55],
                        "within_observed_map": True,
                    },
                ),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[no_mask_bed],
                daemon=fake_daemon,
            )
        )
        self.assertIsNone(
            _evaluate_subtask_verification_tool(
                tool_name="observe_landmark",
                tool_res=ToolResult(
                    "ol_nodet",
                    "observe_landmark",
                    {"grounded": True, "object_id": "obj_bed_1", "label": "bed", "keyframe_id": "kf_0002"},
                ),
                target_category="bed",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id="kf_0002",
                cur_kf_id="kf_0002",
                subtask_observed_kf_ids=obs_kfs,
                current_detections=[],
                daemon=fake_daemon,
            )
        )
        # 6) 点击真实前视 bed 掩码内像素（当前帧 kf_0002）且存在持久对象成功签发绑定凭据
        cred = _evaluate_subtask_verification_tool(
            tool_name="query_pixel_3d",
            tool_res=ToolResult(
                "q_ok",
                "query_pixel_3d",
                {
                    "valid": True,
                    "source_keyframe_id": "kf_0002",
                    "resolved_view": "front",
                    "resolved_pixel_xy": [30.0, 28.0],
                    "surface_class": "object_or_surface",
                    "world_xyz": [0.45, 0.0, 0.55],
                    "within_observed_map": True,
                },
            ),
            target_category="bed",
            prev_prims=0,
            cur_prims=0,
            prev_kf_id="kf_0002",
            cur_kf_id="kf_0002",
            subtask_observed_kf_ids=obs_kfs,
            current_detections=[bed_det],
            daemon=fake_daemon,
        )
        self.assertIsNotNone(cred)
        self.assertEqual(cred["view"], "front")
        self.assertEqual(cred["keyframe_id"], "kf_0002")
        self.assertEqual(cred["verified_object_id"], "obj_bed_1")
        self.assertEqual(cred["verified_detection_id"], "V_bed")
        self.assertTrue(cred["modality_matched"])

    def test_real_verifier_exhaustion_aborts_runner_on_subtask1_with_zero_formal_stop(self) -> None:
        """端到端 P0-1：由真实 ObjectNavFinishVerifier（非跨题守卫）发出耗尽信号，runner 消费并有界终止。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.50)

        class _RepeatStopPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "repeat"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.n = 0

            def complete_turn(self, _messages, _tools):
                self.n += 1
                return AssistantTurn(
                    tool_calls=(ToolCall(f"s1_fin_{self.n}", "finish_task", {"target_label": "chair"}),),
                    usage=TurnUsage(),
                )

        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "chair", "Find chair.", stop_radius_m=1.8, max_steps=10),
        ]

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_RepeatStopPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)},
                ),
                mock.patch.object(runner, "_create_sim", return_value=sim),
                mock.patch.object(runner, "_geodesic_dist", return_value=0.15),
            ):
                # 无任何 chair 检测或记忆：真实 ObjectNavFinishVerifier 连续拒停并发出 force_replan_or_abort
                report = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair]},
                    eval_mode_label="official_goat",
                )

            sub1 = report["subtasks"][0]
            self.assertFalse(sub1["stop_called"])
            self.assertFalse(sub1["first_stop_attempted"])
            self.assertEqual(sub1["subtask_fresh_verification_rejects"], 0)
            self.assertGreaterEqual(sub1["pre_stop_gate_rejects"], 2)
            self.assertGreaterEqual(sub1["stop_gate_exhausted_events"], 2)
            self.assertTrue(sub1["stop_gate_replan_exhausted"])
            self.assertEqual(sub1["termination_reason"], "stop_gate_replan_exhausted")
            self.assertLessEqual(sub1["steps_used"], 4)

    def test_runner_cross_subtask_gate_off_blind_stop_blocked_stale_frame_and_finish_latch(self) -> None:
        """端到端 P1-5/P1-6：门关有记忆仍拦盲停、换帧凭据失效、掩码外不解锁、掩码内解锁并触发 finish_latch。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        goal_bed = HabitatObjectGT("obj_b", "bed", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "chair", "Find chair, approach within 1.80 m.", stop_radius_m=1.8, max_steps=6),
            HabitatSubtaskSpec("ep_1_g02", "bed", "Find bed, approach within 1.80 m.", stop_radius_m=1.8, max_steps=6),
        ]

        # (A) 关闭表面门（pre_stop_sensor_gate=False）但子任务 1 留下记忆对象 -> 子任务 2 盲停仍被跨题凭据拦截
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        def _ingest_seed_memory(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "chair")
            kf_id = str(out["keyframe_id"])
            node, _ = self_d.memory.add_or_fuse_object(
                label=active_t,
                keyframe_id=kf_id,
                local_xyz=[0.45, 0.0, 0.55],
                confidence=0.93,
                producer="sam3",
            )
            if active_t == "chair":
                self_d.memory.update_object_belief(node.object_id, status="confirmed", note="sub1")
            self_d.current_detections = [_make_det(active_t, det_id=f"V_{active_t}", surface_m=0.45)]
            return out

        captured_off: list[list[dict]] = []

        class _GateOffPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "gate_off"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, messages, _tools):
                captured_off.append(list(messages))
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(
                        tool_calls=(ToolCall("s1", "finish_task", {"target_label": "chair"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 2:
                    # 门关但存在跨题记忆：第 1 次 0 动作盲停必须被拒
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_blind", "finish_task", {"target_label": "bed"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 3:
                    # 点击掩码外像素（[5, 5]）仍不得解锁
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall("s2_out", "query_pixel_3d", {"pixel_xy": [5, 5], "view": "front"}),
                            ToolCall("s2_blind2", "finish_task", {"target_label": "bed"}),
                        ),
                        usage=TurnUsage(),
                    )
                if self.turn == 4:
                    # 点击真实 bed 掩码内像素（[30, 28]）解锁凭据并武装 finish_latch，不立刻 STOP 观察 latch 提示
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall("s2_in", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),
                        ),
                        usage=TurnUsage(),
                    )
                # 第 5 轮看到 FINISH_LATCH_ARMED 后立即收敛调用 finish_task
                return AssistantTurn(
                    tool_calls=(ToolCall("s2_fin", "finish_task", {"target_label": "bed"}),),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td_off:
            runner_off = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_off,
                chat_client=_GateOffPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)},
                ),
                mock.patch.object(runner_off, "_create_sim", return_value=sim),
                mock.patch.object(runner_off, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_seed_memory),
            ):
                rep_off = runner_off.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_bed]},
                    eval_mode_label="official_goat",
                )

            sub2_off = rep_off["subtasks"][1]
            self.assertEqual(sub2_off["subtask_confirmed_beliefs_reset"], 1)
            self.assertEqual(sub2_off["subtask_fresh_verification_rejects"], 2)
            self.assertTrue(sub2_off["stop_called"])
            self.assertGreaterEqual(sub2_off["finish_latch_armed_turns"], 1)
            # 确认第 5 轮提示已注入 FINISH_LATCH_ARMED 且模型收敛
            turn5_text = "\n".join(_flatten_content(m.get("content", "")) for m in captured_off[4])
            self.assertIn("FINISH_LATCH_ARMED", turn5_text)

        # (B) 先核验后换帧：旧帧凭据必须立即失效（subtask_verification_stale_frame）
        created_daemons: list[HabitatWorldDaemon] = []
        orig_daemon_init = HabitatWorldDaemon.__init__

        def _cap_daemon(self_d, *args, **kwargs):
            orig_daemon_init(self_d, *args, **kwargs)
            created_daemons.append(self_d)

        class _StaleFramePolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "stale"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(
                        tool_calls=(ToolCall("s1", "finish_task", {"target_label": "chair"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 2:
                    # 在当前帧 kf_0002 内点击 bed 掩码签发凭据
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 3:
                    # 模拟换帧到新关键帧后直接调用 finish_task -> 必须因换帧失效被拒
                    created_daemons[0].current_kf_id = f"{created_daemons[0].current_kf_id}_moved"
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_stale_fin", "finish_task", {"target_label": "bed"}),),
                        usage=TurnUsage(),
                    )
                # 在新帧重新 inspect_vision 核验并恢复当前帧检测，随后通过真实 verifier
                return AssistantTurn(
                    tool_calls=(ToolCall("s2_fin_retry", "finish_task", {"target_label": "bed"}),),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td_stale:
            runner_stale = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_stale,
                chat_client=_StaleFramePolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)},
                ),
                mock.patch.object(runner_stale, "_create_sim", return_value=sim),
                mock.patch.object(runner_stale, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "__init__", _cap_daemon),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_seed_memory),
            ):
                runner_stale.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_bed]},
                    eval_mode_label="official_goat",
                )

            trace_rows = [
                json.loads(line)
                for line in (Path(td_stale) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_rows = [r for r in trace_rows if r["subtask_id"] == "ep_1_g02"]
            stale_payload = sub2_rows[1]["tool_results"][0]["payload"]
            self.assertFalse(stale_payload["allowed"])
            self.assertEqual(stale_payload["reason_code"], "subtask_verification_stale_frame")

    def test_runner_target_id_cross_instance_zero_budget_guard_and_finish_latch_quota(self) -> None:
        """端到端 R4：核验 A 后传 target_id=B 必拒、预算=0 仍拦盲停、finish_latch 真正拦截第 2 次复核。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        goal_bed = HabitatObjectGT("obj_b", "bed", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "chair", "Find chair.", stop_radius_m=1.8, max_steps=8),
            HabitatSubtaskSpec("ep_1_g02", "bed", "Find bed.", stop_radius_m=1.8, max_steps=8),
        ]

        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        bed_ids: list[str] = []

        def _ingest_two_beds(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "chair")
            kf_id = str(out["keyframe_id"])
            if active_t == "chair":
                node, _ = self_d.memory.add_or_fuse_object(
                    label="chair",
                    keyframe_id=kf_id,
                    local_xyz=[0.45, 0.0, 0.55],
                    confidence=0.93,
                    producer="sam3",
                )
                self_d.memory.update_object_belief(node.object_id, status="confirmed", note="sub1")
                self_d.current_detections = [_make_det("chair", det_id="V_c", surface_m=0.45)]
            else:
                # 注入两个同类 bed 实例：近处 A 与远处 B
                node_a, _ = self_d.memory.add_or_fuse_object(
                    label="bed",
                    keyframe_id=kf_id,
                    local_xyz=[0.45, 0.0, 0.55],
                    confidence=0.93,
                    producer="sam3",
                )
                node_b, _ = self_d.memory.add_or_fuse_object(
                    label="bed",
                    keyframe_id=kf_id,
                    local_xyz=[2.50, 0.0, 0.55],
                    confidence=0.90,
                    producer="sam3",
                )
                bed_ids[:] = [node_a.object_id, node_b.object_id]
                self_d.current_detections = [_make_det("bed", det_id="V_bed_a", surface_m=0.45)]
            return out

        class _CrossInstanceAndLatchPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r4_cross"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(
                        tool_calls=(ToolCall("s1", "finish_task", {"target_label": "chair"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 2:
                    # 预算 max_pre_stop_rejects=0 且关闭表面门：首动作盲停仍须被拦截
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_blind0", "finish_task", {"target_label": "bed"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 3:
                    # 核验实例 A（自动武装 finish_latch）
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_px_a", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 4:
                    # 核验 A 后改传 target_id=B -> 即使表面门关闭也必须拒绝，绝不跨实例提交正式 STOP！
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall(
                                "s2_wrong_b",
                                "finish_task",
                                {"target_label": "bed", "target_id": bed_ids[1]},
                            ),
                        ),
                        usage=TurnUsage(),
                    )
                if self.turn == 5:
                    # latch 武装后主动请求第 1 次复核（允许）+ 第 2 次复核（必须在分派层拦截！）
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall("s2_recheck_1", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),
                            ToolCall("s2_recheck_2", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),
                        ),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(
                        ToolCall(
                            "s2_ok_a",
                            "finish_task",
                            {"target_label": "bed", "target_id": bed_ids[0]},
                        ),
                    ),
                    usage=TurnUsage(),
                )

        px_exec_calls = [0]
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        orig_qpx = _builder_mod.handle_query_pixel_3d

        def _counting_qpx(ctx, call):
            px_exec_calls[0] += 1
            return orig_qpx(ctx, call)

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_CrossInstanceAndLatchPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=0,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)},
                ),
                mock.patch.object(runner, "_create_sim", return_value=sim),
                mock.patch.object(runner, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_two_beds),
                mock.patch.object(_builder_mod, "handle_query_pixel_3d", _counting_qpx),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_bed]},
                    eval_mode_label="official_goat",
                )

            trace_rows = [
                json.loads(line)
                for line in (Path(td) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_rows = [r for r in trace_rows if r["subtask_id"] == "ep_1_g02"]
            # 1) max_pre_stop_rejects=0 时首轮盲停仍被拦
            self.assertFalse(sub2_rows[0]["tool_results"][0]["payload"]["allowed"])
            self.assertEqual(sub2_rows[0]["tool_results"][0]["payload"]["reason_code"], "subtask_requires_fresh_verification")
            # 2) 核验 A 后传 target_id=B 被拒绝（subtask_verification_object_mismatch）
            self.assertFalse(sub2_rows[2]["tool_results"][0]["payload"]["allowed"])
            self.assertEqual(sub2_rows[2]["tool_results"][0]["payload"]["reason_code"], "subtask_verification_object_mismatch")
            # 3) finish_latch 真正拦掉第 2 次复核：第 1 次通过、第 2 次 blocked_by_finish_latch=True，底层仅执行 2 次（首验 + 1 次复核）
            self.assertTrue(sub2_rows[3]["tool_results"][0]["payload"].get("valid"))
            self.assertTrue(sub2_rows[3]["tool_results"][1]["payload"].get("blocked_by_finish_latch"))
            self.assertEqual(px_exec_calls[0], 2)
            # 4) 最终以正确实例 A 合法完成
            self.assertTrue(rep["subtasks"][1]["stop_called"])
            self.assertEqual(rep["subtasks"][1]["finish_latch_rechecks_blocked"], 1)

    def test_finish_latch_confusor_guard_and_aabb_claim_switch_resets_exhaustion(self) -> None:
        """验证强混淆检测阻止 finish_latch 武装，且同帧 A,A,B,B 遇普通拒绝断开连续耗尽不提前误杀。"""
        # 1) dining table 继承 table 混淆表：遇 nightstand=0.95 必判存在强竞争混淆物，阻止武装 latch
        det_table = _make_det("dining table", det_id="V_t", score=0.80, surface_m=0.40)
        det_ns = _make_det("nightstand", det_id="V_ns", score=0.95, surface_m=0.40)
        self.assertTrue(_has_competing_confusor_detection([det_table, det_ns], "dining table", 0.80))
        self.assertFalse(_has_competing_confusor_detection([det_table], "dining table", 0.80))

        # 2) 同帧 A,A,B,B：第 3 次（B 首次普通拒绝）断开连续耗尽，第 4 次不提前终止，第 5 次同 B 重复才终止
        sim = _DummySimForSubtaskSwitch(depth_val=0.50)

        class _AABBPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "aabb"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn in (1, 2):
                    return AssistantTurn(
                        tool_calls=(ToolCall(f"a_{self.turn}", "finish_task", {"target_label": "chair", "object_id": "missing_A"}),),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(ToolCall(f"b_{self.turn}", "finish_task", {"target_label": "chair", "object_id": "missing_B"}),),
                    usage=TurnUsage(),
                )

        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [HabitatSubtaskSpec("ep_1_g01", "chair", "Find chair.", stop_radius_m=1.8, max_steps=10)]
        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_AABBPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)},
                ),
                mock.patch.object(runner, "_create_sim", return_value=sim),
                mock.patch.object(runner, "_geodesic_dist", return_value=0.15),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub1 = rep["subtasks"][0]
            self.assertFalse(sub1["stop_called"])
            self.assertEqual(sub1["termination_reason"], "stop_gate_replan_exhausted")
            # 第 1-2 次 A（第 2 次耗尽）、第 3 次 B 普通拒绝重置、第 4 次 B 耗尽、第 5 次 B 再耗尽才终止
            self.assertGreaterEqual(sub1["steps_used"], 5)

        # 3) 整题上限独立消费：固定帧交替切换 A/B 达到整题上限（6 次）立即耗尽退出，不可无限消费尝试
        class _AlternatingABPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "alt_ab"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                oid = "missing_A" if (self.turn % 2 == 1) else "missing_B"
                return AssistantTurn(
                    tool_calls=(ToolCall(f"alt_{self.turn}", "finish_task", {"target_label": "chair", "object_id": oid}),),
                    usage=TurnUsage(),
                )

        tasks_alt = [HabitatSubtaskSpec("ep_1_g01", "chair", "Find chair.", stop_radius_m=1.8, max_steps=12)]
        with tempfile.TemporaryDirectory() as td_alt:
            runner_alt = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_alt,
                chat_client=_AlternatingABPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)},
                ),
                mock.patch.object(runner_alt, "_create_sim", return_value=sim),
                mock.patch.object(runner_alt, "_geodesic_dist", return_value=0.15),
            ):
                rep_alt = runner_alt.run_sequential_episode(
                    tasks_alt,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub_alt = rep_alt["subtasks"][0]
            self.assertFalse(sub_alt["stop_called"])
            self.assertEqual(sub_alt["termination_reason"], "stop_gate_replan_exhausted")
            self.assertTrue(sub_alt["stop_gate_replan_exhausted"])
            self.assertEqual(sub_alt["pre_stop_gate_rejects"], 6)
            self.assertEqual(sub_alt["steps_used"], 6)

    def test_near_a_see_only_b_translation_and_inspect_vision_never_stop_on_a(self) -> None:
        """端到端 P0-3/P1-6：近 A 只见 B 时，真实平移与无 object_id 的 inspect_vision 均不得错绑 A，对 A 正式回调为 0。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_a", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "chair", "Find chair.", stop_radius_m=1.8, max_steps=6),
        ]

        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        chair_ids: list[str] = []
        created_daemons: list[HabitatWorldDaemon] = []
        orig_init = HabitatWorldDaemon.__init__

        def _cap_init(self_d, *args, **kwargs):
            orig_init(self_d, *args, **kwargs)
            created_daemons.append(self_d)

        def _ingest_near_a_far_b(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "table")
            kf_id = str(out["keyframe_id"])
            if active_t == "table":
                t_node, _ = self_d.memory.add_or_fuse_object(
                    label="table", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                self_d.memory.update_object_belief(t_node.object_id, status="confirmed", note="sub1")
                # 同步预先记忆两把椅子：近处 A (0.45m) 与远处 B (2.40m)
                node_a, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                node_b, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[2.40, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                chair_ids[:] = [node_a.object_id, node_b.object_id]
                self_d.current_detections = [_make_det("table", det_id="V_tbl", surface_m=0.45)]
            else:
                # 新帧仅检测到远处 B（local_xyz 与 B 对齐，绝不包含 A）
                self_d.current_detections = [
                    _make_det("chair", det_id="V_chair_b", score=0.88, surface_m=2.40, local_xyz=(2.40, 0.0, 0.55))
                ]
            return out

        # (A) 真实平移路径：平移产生新帧并仅见 B，随后对近处 A 调 finish_task(target_id=A)
        class _MoveThenStopAPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "move_a_see_b"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_mv", "maneuver", {"motion": "forward", "steps": 1}),),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(ToolCall(f"s2_fin_a_{self.turn}", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),),
                    usage=TurnUsage(),
                )

        def _fake_step_prims(self_step, _action, steps=1):
            n_steps = max(1, int(steps))
            self_step.active_state["primitives_used"] += n_steps
            self_step.active_state["traveled_m"] += 0.25 * n_steps
            return {
                "traveled_m": 0.25 * n_steps,
                "primitives": n_steps,
            }

        from embodied_navigation.agent.adapters.habitat_runner.stepping import EpisodeStepper

        with tempfile.TemporaryDirectory() as td_mv:
            runner_mv = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_mv,
                chat_client=_MoveThenStopAPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_mv, "_create_sim", return_value=sim),
                mock.patch.object(runner_mv, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "__init__", _cap_init),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_near_a_far_b),
                mock.patch.object(EpisodeStepper, "step_prims", _fake_step_prims),
            ):
                rep_mv = runner_mv.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub2_mv = rep_mv["subtasks"][1]
            self.assertFalse(sub2_mv["first_stop_attempted"])
            self.assertFalse(sub2_mv["stop_called"])
            mv_traces = [
                json.loads(line)
                for line in (Path(td_mv) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_mv_rows = [r for r in mv_traces if r["subtask_id"] == "ep_1_g02"]
            # 显式断言：移动工具真正执行成功、凭据签给 B、对 A 以实例不匹配拒停且正式回调为 0
            mv_payload = sub2_mv_rows[0]["tool_results"][0]["payload"]
            self.assertTrue(mv_payload.get("ok"))
            self.assertEqual(mv_payload.get("executed_steps"), 1)
            self.assertGreater(float(mv_payload.get("traveled_m", 0.0)), 0.0)
            fin_a_payload = sub2_mv_rows[1]["tool_results"][0]["payload"]
            self.assertFalse(fin_a_payload["allowed"])
            self.assertEqual(fin_a_payload["reason_code"], "subtask_verification_object_mismatch")
            self.assertEqual(fin_a_payload["verified_object_id"], chair_ids[1])
            self.assertEqual(fin_a_payload["claimed_object_id"], chair_ids[0])

        # (B) inspect_vision 路径（回执无 object_id）：仅返回 B 的检测，对 A 调 finish_task(target_id=A) 正式回调为 0
        class _InspectThenStopAPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "iv_a_see_b"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_iv", "inspect_vision", {"prompts": ["chair"], "mode": "segment"}),),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(ToolCall(f"s2_fin_a_{self.turn}", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),),
                    usage=TurnUsage(),
                )

        def _fake_inspect_b(ctx, call):
            det_b = _make_det("chair", det_id="V_chair_b", score=0.89, surface_m=2.40, local_xyz=(2.40, 0.0, 0.55))
            ctx.daemon.current_detections = [det_b]
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "ok": True,
                    "mode": "segment",
                    "keyframe_id": ctx.daemon.current_kf_id,
                    "detections": [det_b.to_prompt_dict()],
                },
            )

        with tempfile.TemporaryDirectory() as td_iv:
            runner_iv = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_iv,
                chat_client=_InspectThenStopAPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_iv, "_create_sim", return_value=sim),
                mock.patch.object(runner_iv, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_near_a_far_b),
                mock.patch.object(_builder_mod, "handle_inspect_vision", _fake_inspect_b),
            ):
                rep_iv = runner_iv.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub2_iv = rep_iv["subtasks"][1]
            self.assertFalse(sub2_iv["first_stop_attempted"])
            self.assertFalse(sub2_iv["stop_called"])
            iv_traces = [
                json.loads(line)
                for line in (Path(td_iv) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_iv_rows = [r for r in iv_traces if r["subtask_id"] == "ep_1_g02"]
            fin_iv_payload = sub2_iv_rows[1]["tool_results"][0]["payload"]
            self.assertEqual(fin_iv_payload["reason_code"], "subtask_verification_object_mismatch")
            self.assertEqual(fin_iv_payload["verified_object_id"], chair_ids[1])
            self.assertEqual(fin_iv_payload["claimed_object_id"], chair_ids[0])

    def test_same_frame_refute_immediately_revokes_credential_zero_formal_stop(self) -> None:
        """端到端 P0-3：同帧核验 A -> update_belief(A, refuted) -> finish_task(A) 必须立即撤销凭据，正式回调为 0。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "chair", "Find chair.", stop_radius_m=1.8, max_steps=6),
        ]
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        chair_oid: list[str] = []

        def _ingest_seed(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "table")
            kf_id = str(out["keyframe_id"])
            node, _ = self_d.memory.add_or_fuse_object(
                label=active_t, keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            if active_t == "table":
                self_d.memory.update_object_belief(node.object_id, status="confirmed", note="sub1")
            else:
                chair_oid[:] = [node.object_id]
            self_d.current_detections = [_make_det(active_t, det_id=f"V_{active_t}", surface_m=0.45)]
            return out

        class _VerifyThenRefuteSameFramePolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "same_frame_refute"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    # 在当前帧核验 chair A
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 3:
                    # 同帧直接反证 A，随后在同帧尝试 finish_task(A) 与伪造 _verified_credential_object_id
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall("s2_ref", "update_belief", {"object_id": chair_oid[0], "status": "refuted", "note": "wrong"}),
                            ToolCall("s2_fin_a", "finish_task", {"target_label": "chair", "object_id": chair_oid[0]}),
                        ),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(
                        ToolCall(
                            f"s2_fin_spoof_{self.turn}",
                            "finish_task",
                            {"target_label": "chair", "_verified_credential_object_id": chair_oid[0]},
                        ),
                    ),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_VerifyThenRefuteSameFramePolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner, "_create_sim", return_value=sim),
                mock.patch.object(runner, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_seed),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub2 = rep["subtasks"][1]
            self.assertFalse(sub2["first_stop_attempted"])
            self.assertFalse(sub2["stop_called"])
            trace_rows = [
                json.loads(line)
                for line in (Path(td) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_rows = [r for r in trace_rows if r["subtask_id"] == "ep_1_g02"]
            refute_fin_payload = sub2_rows[1]["tool_results"][1]["payload"]
            self.assertFalse(refute_fin_payload["allowed"])
            self.assertEqual(refute_fin_payload["reason_code"], "subtask_verification_revoked_belief")

    def test_image_and_description_modality_red_vs_blue_chair_instances(self) -> None:
        """端到端 P1-6：红椅 vs 蓝椅同类异色两实例，图像与描述模态下错误实例正式回调为 0、正确实例通过。"""
        from PIL import Image

        class _TwoChairColorSim(_DummySimForSubtaskSwitch):
            def get_sensor_observations(self) -> dict[str, np.ndarray]:
                obs = super().get_sensor_observations()
                rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
                # 左半区为蓝椅，右半区为红椅
                rgb[16:40, 6:28] = np.array([30, 30, 220], dtype=np.uint8)
                rgb[16:40, 36:58] = np.array([220, 30, 30], dtype=np.uint8)
                obs["color_sensor"] = rgb
                return obs

        sim = _TwoChairColorSim(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_red", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        def _make_ingest_two_chairs(ids_out: dict[str, str]):
            def _ingest(self_d, *args, **kwargs):
                out = orig_ingest(self_d, *args, **kwargs)
                kf_id = str(out["keyframe_id"])
                n_blue, _ = self_d.memory.add_or_fuse_object(
                    label="chair",
                    keyframe_id=kf_id,
                    local_xyz=[0.45, 0.60, 0.55],
                    confidence=0.92,
                    producer="sam3",
                    description="blue chair",
                    attributes=("blue",),
                )
                n_red, _ = self_d.memory.add_or_fuse_object(
                    label="chair",
                    keyframe_id=kf_id,
                    local_xyz=[0.45, -0.60, 0.55],
                    confidence=0.92,
                    producer="sam3",
                    description="red chair",
                    attributes=("red",),
                )
                ids_out["blue"] = n_blue.object_id
                ids_out["red"] = n_red.object_id
                det_blue = _make_det(
                    "chair",
                    det_id="V_blue",
                    score=0.92,
                    surface_m=0.45,
                    mask_slice=(slice(16, 40), slice(6, 28)),
                    local_xyz=(0.45, 0.60, 0.55),
                )
                det_red = _make_det(
                    "chair",
                    det_id="V_red",
                    score=0.92,
                    surface_m=0.45,
                    mask_slice=(slice(16, 40), slice(36, 58)),
                    local_xyz=(0.45, -0.60, 0.55),
                )
                self_d.current_detections = [det_blue, det_red]
                return out

            return _ingest

        def _fake_render_red_ref(_sim, *, out_path, **_kwargs):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            red_img = np.full((64, 64, 3), [220, 30, 30], dtype=np.uint8)
            Image.fromarray(red_img, mode="RGB").save(out_path)
            return out_path

        def _run_modal_case(*, modality: str, click_pixel: list[int], claim_key: str) -> dict:
            ids_map: dict[str, str] = {}

            class _SingleClickStopPolicy:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": f"mod_{modality}_{claim_key}"})
                    self.fallback_switches = 0
                    self.fallback_served_turns = 0
                    self.fallback_configs = ()
                    self.turn = 0

                def complete_turn(self, _messages, _tools):
                    self.turn += 1
                    if self.turn == 1:
                        return AssistantTurn(
                            tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": click_pixel, "view": "front"}),),
                            usage=TurnUsage(),
                        )
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall(
                                f"fin_{self.turn}",
                                "finish_task",
                                {"target_label": "chair", "object_id": ids_map[claim_key]},
                            ),
                        ),
                        usage=TurnUsage(),
                    )

            spec = HabitatSubtaskSpec(
                subtask_id="ep_modal_g01",
                target_category="chair",
                instruction="Find the red chair.",
                stop_radius_m=1.8,
                max_steps=4,
            )
            if modality == "description":
                spec = types.SimpleNamespace(
                    subtask_id="ep_modal_g01",
                    target_category="chair",
                    instruction="Find the red chair.",
                    description="red chair",
                    goal_modality="description",
                    stop_radius_m=1.8,
                    max_steps=4,
                    max_primitive_steps=100,
                )
            ref_poses = (
                {"ep_modal_g01": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))}
                if modality == "image"
                else None
            )
            # 图像正例使用真实参考前景分割掩码，不再依赖脆弱的整图中央裁剪背景均值启发式
            ref_vision_client = None
            if modality == "image":
                from embodied_navigation.perception.vision_tools import VisionDetection

                ref_fg_mask = np.zeros((64, 64), dtype=bool)
                ref_fg_mask[16:48, 16:48] = True

                class _RefFgVisionClient:
                    def health(self) -> dict:
                        return {"ok": True, "backend": "sam3", "capabilities": {"segment_text": True, "embed_text": False}}

                    def segment_text(self, _rgb, _prompts, **_kwargs):
                        return [
                            VisionDetection(
                                label="chair",
                                score=0.92,
                                box_xyxy=(16.0, 16.0, 48.0, 48.0),
                                mask=ref_fg_mask,
                                backend="sam3",
                            )
                        ]

                ref_vision_client = _RefFgVisionClient()
            with tempfile.TemporaryDirectory() as td:
                runner = HabitatAgentRunner(
                    scene_dataset_config="dataset",
                    scene_id="00800",
                    output_dir=td,
                    chat_client=_SingleClickStopPolicy(),  # type: ignore[arg-type]
                    vision_client=ref_vision_client,  # type: ignore[arg-type]
                    enable_vlm_region_summary=False,
                    stop_advances_subtask=True,
                    pre_stop_sensor_gate=False,
                    max_pre_stop_rejects=2,
                    memory_carryover=True,
                    approach_profile="strict_viewpoint",
                )
                with (
                    mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                    mock.patch.object(runner, "_create_sim", return_value=sim),
                    mock.patch.object(runner, "_geodesic_dist", return_value=0.15),
                    mock.patch.object(runner, "_render_reference_goal_image", _fake_render_red_ref),
                    mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _make_ingest_two_chairs(ids_map)),
                ):
                    rep = runner.run_sequential_episode(
                        [spec],  # type: ignore[list-item]
                        start_hab=(0.0, 0.0, 0.0),
                        private_gt_override={"ep_modal_g01": [goal_chair]},
                        private_ref_poses_by_subtask_id=ref_poses,
                        eval_mode_label="official_goat",
                    )
                return rep["subtasks"][0]

        # 图像模态：蓝椅（左像素 [16, 28]）正式回调为 0；红椅（右像素 [46, 28]）通过
        img_blue = _run_modal_case(modality="image", click_pixel=[16, 28], claim_key="blue")
        img_red = _run_modal_case(modality="image", click_pixel=[46, 28], claim_key="red")
        self.assertFalse(img_blue["first_stop_attempted"])
        self.assertFalse(img_blue["stop_called"])
        self.assertTrue(img_red["stop_called"])

        # 描述模态（"red chair"）：蓝椅正式回调为 0；红椅通过
        desc_blue = _run_modal_case(modality="description", click_pixel=[16, 28], claim_key="blue")
        desc_red = _run_modal_case(modality="description", click_pixel=[46, 28], claim_key="red")
        self.assertFalse(desc_blue["first_stop_attempted"])
        self.assertFalse(desc_blue["stop_called"])
        self.assertTrue(desc_red["stop_called"])

    def test_first_subtask_real_disambiguate_recovers_low_score_and_rejects_wrong_instance(self) -> None:
        """端到端 P0-2：首题经真实注册 inspect_vision(mode='disambiguate') 签发完整凭据，合法低分实例恢复、错实例拒停。"""
        from embodied_navigation.perception.vision_tools import VisionDetection

        class _TwoDepthSim(_DummySimForSubtaskSwitch):
            def get_sensor_observations(self) -> dict[str, np.ndarray]:
                obs = super().get_sensor_observations()
                depth = obs["depth_sensor"].copy()
                # 左椅稍远 0.62m、右椅近距 0.45m，两实例真实物理分离且均在 1.0m 停靠半径内
                depth[:54, :32] = 0.62
                depth[:54, 32:] = 0.45
                obs["depth_sensor"] = depth
                return obs

        sim = _TwoDepthSim(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_a", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [HabitatSubtaskSpec("ep_1_g01", "chair", "Find chair.", stop_radius_m=1.8, max_steps=6)]

        # 真实通过 daemon.run_contrastive_vision -> ground_detections_with_depth 返回两个近距低分检测（0.28 与 0.26）
        mask_a = np.zeros((64, 64), dtype=bool)
        mask_a[44:54, 48:64] = True
        mask_b = np.zeros((64, 64), dtype=bool)
        mask_b[44:54, 0:16] = True

        class _LowConfVisionClient:
            def health(self) -> dict:
                return {"ok": True, "backend": "sam3", "capabilities": {"segment_text": True, "embed_text": False}}

            def segment_text(self, _rgb, _prompts, **_kwargs):
                return [
                    VisionDetection(
                        label="chair",
                        score=0.28,
                        box_xyxy=(48.0, 44.0, 64.0, 54.0),
                        mask=mask_a,
                        backend="sam3",
                    ),
                    VisionDetection(
                        label="chair",
                        score=0.26,
                        box_xyxy=(0.0, 44.0, 16.0, 54.0),
                        mask=mask_b,
                        backend="sam3",
                    ),
                ]

        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        chair_ids: list[str] = []

        def _ingest_two_chairs(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            # 两个近距同类低分实例均真实由视觉检测融合入库且都在停靠半径内，验证消歧仅恢复主实例 A 而近距错实例 B 仍被低分拒停
            chairs = [o for o in self_d.memory.graph.objects.values() if o.label == "chair"]
            chairs.sort(key=lambda o: float(o.confidence), reverse=True)
            self.assertEqual(len(chairs), 2)
            chair_ids[:] = [chairs[0].object_id, chairs[1].object_id]
            return out

        class _FirstSubtaskDisambigPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "p0_2_sub1"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    # 消歧前直接 STOP 低分实例 A -> 必被 low_confidence_target_detection 拦截
                    return AssistantTurn(
                        tool_calls=(ToolCall("t1_pre", "finish_task", {"target_label": "chair", "object_id": chair_ids[0]}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 2:
                    # 首题经真实注册工具调用 inspect_vision(mode='disambiguate')
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall("t2_dis", "inspect_vision", {"prompts": ["chair", "table"], "mode": "disambiguate"}),
                        ),
                        usage=TurnUsage(),
                    )
                if self.turn == 3:
                    # 消歧后尝试停在未消歧错实例 B -> 必须继续拒停
                    return AssistantTurn(
                        tool_calls=(ToolCall("t3_wrong_b", "finish_task", {"target_label": "chair", "object_id": chair_ids[1]}),),
                        usage=TurnUsage(),
                    )
                # 停在真正被消歧的合法低分实例 A -> 恢复放行
                return AssistantTurn(
                    tool_calls=(ToolCall("t4_ok_a", "finish_task", {"target_label": "chair", "object_id": chair_ids[0]}),),
                    usage=TurnUsage(),
                )

        orig_contrastive = HabitatWorldDaemon.run_contrastive_vision

        def _contrastive_bind_a(self_d, *args, **kwargs):
            grounded, vis_path = orig_contrastive(self_d, *args, **kwargs)
            # 模拟对比消歧明确将肯定结论绑定到目标实例 A 及其真实 det_id（而同帧错实例 B 仍保持非 abstain 低分 0.26）
            if self_d.latest_disambiguated_ok and chair_ids and grounded:
                det_a = max(grounded, key=lambda g: float(getattr(g, "score", 0.0) or 0.0))
                self_d.latest_disambiguated_object_id = chair_ids[0]
                self_d.latest_disambiguated_det_id = str(getattr(det_a, "det_id", "") or "")
            return grounded, vis_path

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_FirstSubtaskDisambigPolicy(),  # type: ignore[arg-type]
                vision_client=_LowConfVisionClient(),  # type: ignore[arg-type]
                vision_fuse_threshold=0.25,
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=3,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner, "_create_sim", return_value=sim),
                mock.patch.object(runner, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_two_chairs),
                mock.patch.object(HabitatWorldDaemon, "run_contrastive_vision", _contrastive_bind_a),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            trace_rows = [
                json.loads(line)
                for line in (Path(td) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(trace_rows[0]["tool_results"][0]["payload"]["stop_decision"], "reject")
            self.assertEqual(trace_rows[0]["tool_results"][0]["payload"]["reason_code"], "low_confidence_target_detection")
            self.assertEqual(trace_rows[2]["tool_results"][0]["payload"]["stop_decision"], "reject")
            self.assertEqual(trace_rows[2]["tool_results"][0]["payload"]["reason_code"], "low_confidence_target_detection")
            self.assertTrue(rep["subtasks"][0]["stop_called"])
            self.assertEqual(rep["subtasks"][0]["steps_used"], 4)

if __name__ == "__main__":
    unittest.main()
