"""Prompt 停止契约、工具契约纪律、跨子任务核验凭据、因果降级与有界退出专项单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner.runner import (
    HabitatAgentRunner,
    _evaluate_subtask_verification_tool,
    _has_competing_confusor_detection,
    _publish_disambiguation_credential,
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
from embodied_navigation.agent.tools.verifiers import ObjectNavFinishVerifier
from embodied_navigation.localization_mapping.semantic_mapping import RoomNode
from embodied_navigation.perception.vision_tools import GroundedDetection
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
)


class _DummySimForSubtaskSwitch:
    """用于测试 HabitatAgentRunner 跨子任务状态切换的轻量仿真替身。"""

    def __init__(self, *, depth_val: float = 0.55) -> None:
        self.depth_val = float(depth_val)
        self.quat = types.SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0)
        sensor = types.SimpleNamespace(position=(0.0, 0.88, 0.0), rotation=self.quat)
        self.state = types.SimpleNamespace(
            position=np.zeros(3, dtype=np.float32),
            rotation=self.quat,
            sensor_states={"depth_sensor": sensor, "color_sensor": sensor},
        )
        agent = mock.Mock()
        agent.get_state.side_effect = lambda: self.state
        agent.set_state.side_effect = lambda st: setattr(self, "state", st)
        agent.agent_config.radius = 0.1
        self.agents = [agent]
        self.pathfinder = mock.Mock()
        self.pathfinder.snap_point.side_effect = lambda pt: pt
        self.pathfinder.get_random_navigable_point.return_value = np.zeros(3, dtype=np.float32)
        self.closed = False

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        depth = np.full((64, 64), self.depth_val, dtype=np.float32)
        # 底部几行保留地板深度，方便区分地板命中与抬高物体像素命中
        depth[54:, :] = 1.60
        return {
            "color_sensor": np.full((64, 64, 3), 180, dtype=np.uint8),
            "depth_sensor": depth,
        }

    def step(self, _action: str) -> dict[str, np.ndarray]:
        return self.get_sensor_observations()

    def close(self) -> None:
        self.closed = True


def _flatten_content(raw_content: object) -> str:
    """将多模态消息列表或纯字符串拍平为可断言的文本。"""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(raw_content)


def _make_det(
    label: str,
    *,
    det_id: str = "V1",
    score: float = 0.92,
    surface_m: float = 0.45,
    mask_slice: tuple[slice, slice] | None = (slice(16, 40), slice(20, 44)),
    local_xyz: tuple[float, float, float] | None = None,
    candidate_scores: dict[str, float] | None = None,
    embedding: tuple[float, ...] | None = None,
) -> GroundedDetection:
    """构造带真实掩码与公制深度的测试检测对象。"""
    if mask_slice is not None:
        mask: np.ndarray | None = np.zeros((64, 64), dtype=bool)
        mask[mask_slice[0], mask_slice[1]] = True
        y1, y2 = float(mask_slice[0].start or 0), float(mask_slice[0].stop or 64)
        x1, x2 = float(mask_slice[1].start or 0), float(mask_slice[1].stop or 64)
        valid_px = int(mask.sum())
    else:
        mask = None
        x1, y1, x2, y2 = 16.0, 16.0, 48.0, 48.0
        valid_px = 100
    lxyz = local_xyz if local_xyz is not None else (surface_m, 0.0, 0.55)
    return GroundedDetection(
        det_id=det_id,
        label=label,
        score=score,
        box_xyxy=(x1, y1, x2, y2),
        local_xyz=lxyz,
        extent_xyz_m=(0.5, 0.5, 0.6),
        surface_distance_m=surface_m,
        planar_depth_m=surface_m,
        bearing_deg=0.0,
        valid_pixels=valid_px,
        backend="sam3",
        mask=mask,
        embedding=embedding,
        candidate_scores=dict(candidate_scores) if candidate_scores else {},
    )


class TestPromptStopContract(unittest.TestCase):
    """验证 GOAT/OVON 停止契约、工具纪律、因果账本降级、跨子任务核验凭据与有界退出。"""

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

    def test_finish_latch_candidate_scores_blocks_arming_and_allows_two_rechecks(self) -> None:
        """端到端 P1-5：近距 chair=0.80 含竞争分 toilet=0.85 时绝不武装 latch 且连续 2 次复核全执行；wall mirror 不自相矛盾。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        # wall mirror 继承 mirror 混淆表时绝不把 mirror 自身判成竞争混淆物
        det_wm = _make_det(
            "wall mirror",
            det_id="V_wm",
            score=0.85,
            surface_m=0.40,
            candidate_scores={"wall mirror": 0.85, "mirror": 0.88},
        )
        self.assertFalse(_has_competing_confusor_detection([det_wm], "wall mirror", 0.85))
        # 单检测内部 candidate_scores 竞争分 chair=0.80 vs toilet=0.85 必判混淆
        det_ambig = _make_det(
            "chair",
            det_id="V_ambig",
            score=0.80,
            surface_m=0.40,
            candidate_scores={"chair": 0.80, "toilet": 0.85},
        )
        self.assertTrue(_has_competing_confusor_detection([det_ambig], "chair", 0.80))

        sim = _DummySimForSubtaskSwitch(depth_val=0.40)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [HabitatSubtaskSpec("ep_1_g01", "chair", "Find chair.", stop_radius_m=1.8, max_steps=4)]
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        def _ingest_ambig_chair(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            kf_id = str(out["keyframe_id"])
            self_d.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.40, 0.0, 0.55], confidence=0.80, producer="sam3"
            )
            self_d.current_detections = [det_ambig]
            return out

        class _TwoRecheckPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "latch_ambig"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall("r1", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),
                            ToolCall("r2", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),
                        ),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(ToolCall("fin", "finish_task", {"target_label": "chair"}),),
                    usage=TurnUsage(),
                )

        px_calls = [0]
        orig_qpx = _builder_mod.handle_query_pixel_3d

        def _count_qpx(ctx, call):
            px_calls[0] += 1
            return orig_qpx(ctx, call)

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_TwoRecheckPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner, "_create_sim", return_value=sim),
                mock.patch.object(runner, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_ambig_chair),
                mock.patch.object(_builder_mod, "handle_query_pixel_3d", _count_qpx),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub1 = rep["subtasks"][0]
            self.assertEqual(sub1["finish_latch_armed_turns"], 0)
            self.assertEqual(sub1["finish_latch_rechecks_blocked"], 0)
            self.assertEqual(px_calls[0], 2)

    def test_r6_description_material_contradiction_and_bg_dominated_ref_image(self) -> None:
        """端到端 R6 P1-6：red wooden chair 必拒 red metal chair；10% 红椅 + 90% 蓝墙参考图绝不误放纯蓝椅。"""
        from PIL import Image

        class _TwoChairSameRedSim(_DummySimForSubtaskSwitch):
            def get_sensor_observations(self) -> dict[str, np.ndarray]:
                obs = super().get_sensor_observations()
                rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
                rgb[16:40, 6:28] = np.array([30, 30, 220], dtype=np.uint8)
                rgb[16:40, 36:58] = np.array([220, 30, 30], dtype=np.uint8)
                obs["color_sensor"] = rgb
                return obs

        sim = _TwoChairSameRedSim(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_wood", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        # 1) 描述模态：red wooden chair vs red metal chair（同色异材质，材质冲突一票否决）
        def _run_material_case(*, claim_key: str, click_pixel: list[int]) -> dict:
            ids_map: dict[str, str] = {}

            def _ingest_mat(self_d, *args, **kwargs):
                out = orig_ingest(self_d, *args, **kwargs)
                kf_id = str(out["keyframe_id"])
                n_metal, _ = self_d.memory.add_or_fuse_object(
                    label="chair",
                    keyframe_id=kf_id,
                    local_xyz=[0.45, 0.60, 0.55],
                    confidence=0.92,
                    producer="sam3",
                    description="red metal chair",
                    attributes=("red", "metal"),
                )
                n_wood, _ = self_d.memory.add_or_fuse_object(
                    label="chair",
                    keyframe_id=kf_id,
                    local_xyz=[0.45, -0.60, 0.55],
                    confidence=0.92,
                    producer="sam3",
                    description="red wooden chair",
                    attributes=("red", "wooden"),
                )
                ids_map["metal"] = n_metal.object_id
                ids_map["wood"] = n_wood.object_id
                self_d.current_detections = [
                    _make_det("chair", det_id="V_metal", score=0.92, surface_m=0.45, mask_slice=(slice(16, 40), slice(6, 28)), local_xyz=(0.45, 0.60, 0.55)),
                    _make_det("chair", det_id="V_wood", score=0.92, surface_m=0.45, mask_slice=(slice(16, 40), slice(36, 58)), local_xyz=(0.45, -0.60, 0.55)),
                ]
                return out

            class _ClickStopPolicy:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": f"mat_{claim_key}"})
                    self.fallback_switches = 0
                    self.fallback_served_turns = 0
                    self.fallback_configs = ()
                    self.turn = 0

                def complete_turn(self, _messages, _tools):
                    self.turn += 1
                    if self.turn == 1:
                        return AssistantTurn(tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": click_pixel, "view": "front"}),), usage=TurnUsage())
                    return AssistantTurn(
                        tool_calls=(ToolCall(f"fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": ids_map[claim_key]}),),
                        usage=TurnUsage(),
                    )

            spec = types.SimpleNamespace(
                subtask_id="ep_mat_g01",
                target_category="chair",
                instruction="Find the red wooden chair.",
                description="red wooden chair",
                goal_modality="description",
                stop_radius_m=1.8,
                max_steps=4,
                max_primitive_steps=100,
            )
            with tempfile.TemporaryDirectory() as td:
                runner = HabitatAgentRunner(
                    scene_dataset_config="dataset",
                    scene_id="00800",
                    output_dir=td,
                    chat_client=_ClickStopPolicy(),  # type: ignore[arg-type]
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
                    mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_mat),
                ):
                    rep = runner.run_sequential_episode(
                        [spec],  # type: ignore[list-item]
                        start_hab=(0.0, 0.0, 0.0),
                        private_gt_override={"ep_mat_g01": [goal_chair]},
                        eval_mode_label="official_goat",
                    )
                return rep["subtasks"][0]

        metal_res = _run_material_case(claim_key="metal", click_pixel=[16, 28])
        wood_res = _run_material_case(claim_key="wood", click_pixel=[46, 28])
        self.assertFalse(metal_res["first_stop_attempted"])
        self.assertFalse(metal_res["stop_called"])
        self.assertTrue(wood_res["stop_called"])

        # 2) 图像模态：无嵌入时 10% 红椅 (220,30,30) + 90% 蓝墙 (30,30,220) 参考图绝不把背景均值误放给纯蓝椅
        def _fake_render_10pct_red_90pct_blue_wall(_sim, *, out_path, **_kwargs):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((64, 64, 3), [30, 30, 220], dtype=np.uint8)
            # 中央仅占 10% 面积的红椅前景（约 12x12 像素落在 38x38 中央区内）
            img[26:38, 26:38] = np.array([220, 30, 30], dtype=np.uint8)
            Image.fromarray(img, mode="RGB").save(out_path)
            return out_path

        ids_bg: dict[str, str] = {}

        def _ingest_blue_only(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            kf_id = str(out["keyframe_id"])
            n_blue, _ = self_d.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.60, 0.55], confidence=0.92, producer="sam3"
            )
            ids_bg["blue"] = n_blue.object_id
            self_d.current_detections = [
                _make_det("chair", det_id="V_blue", score=0.92, surface_m=0.45, mask_slice=(slice(16, 40), slice(6, 28)), local_xyz=(0.45, 0.60, 0.55)),
            ]
            return out

        class _ClickBluePolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "bg_blue"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": [16, 28], "view": "front"}),), usage=TurnUsage())
                return AssistantTurn(
                    tool_calls=(ToolCall(f"fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": ids_bg["blue"]}),),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td_bg:
            runner_bg = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_bg,
                chat_client=_ClickBluePolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_bg, "_create_sim", return_value=sim),
                mock.patch.object(runner_bg, "_geodesic_dist", return_value=0.15),
                mock.patch.object(runner_bg, "_render_reference_goal_image", _fake_render_10pct_red_90pct_blue_wall),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_blue_only),
            ):
                rep_bg = runner_bg.run_sequential_episode(
                    [HabitatSubtaskSpec("ep_bg_g01", "chair", "Find target chair.", stop_radius_m=1.8, max_steps=4)],
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_bg_g01": [goal_chair]},
                    private_ref_poses_by_subtask_id={"ep_bg_g01": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))},
                    eval_mode_label="official_goat",
                )
            sub_bg = rep_bg["subtasks"][0]
            self.assertFalse(sub_bg["first_stop_attempted"])
            self.assertFalse(sub_bg["stop_called"])

    def test_r6_overlapping_masks_pixel_3d_joint_check_and_observe_landmark_attribution(self) -> None:
        """R6 P0-3/P1-6：重叠掩码必与像素 3D 联合复核签给 B；observe_landmark(A, det_B) 与账本 link_id 冒充均拒签。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=td, memory_backend="tree_graph")
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            node_a, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            node_b, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[2.40, 0.0, 0.55], confidence=0.90, producer="sam3"
            )
            # 为排在首位的 A 写入本帧因果账本入库边，构造重叠掩码 + 像素 3D 属于 B 的精确反例
            daemon.record_landmark_to_causal_ledger(
                object_id=node_a.object_id,
                keyframe_id=kf_id,
                local_xyz=[0.45, 0.0, 0.55],
                extent_xyz=[0.5, 0.5, 0.6],
                label="chair",
                confidence=0.92,
            )
            det_a = _make_det("chair", det_id="V_A", score=0.95, surface_m=0.45, mask_slice=(slice(16, 40), slice(20, 44)), local_xyz=(0.45, 0.0, 0.55))
            det_b = _make_det("chair", det_id="V_B", score=0.88, surface_m=2.40, mask_slice=(slice(16, 40), slice(20, 44)), local_xyz=(2.40, 0.0, 0.55))

            # 1) 重叠掩码点击 [30, 28]，但像素三维深度投影属于 B 的世界坐标 -> 必须联合复核签给 B（绝不因 A 在前且有入库边错签 A）
            b_wxyz = list(node_b.world_center_xyz)
            cred_overlap = _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_ov",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": kf_id,
                        "resolved_view": "front",
                        "resolved_pixel_xy": [30.0, 28.0],
                        "surface_class": "object_or_surface",
                        "world_xyz": b_wxyz,
                        "within_observed_map": True,
                    },
                ),
                target_category="chair",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id=kf_id,
                cur_kf_id=kf_id,
                subtask_observed_kf_ids={kf_id},
                current_detections=[det_a, det_b],
                daemon=daemon,
            )
            self.assertIsNotNone(cred_overlap)
            self.assertEqual(cred_overlap["verified_object_id"], node_b.object_id)
            self.assertEqual(cred_overlap["verified_detection_id"], "V_B")

            # 2) observe_landmark 回执给 (A, V_B) 或不存在的 det_id -> 一律拒签
            self.assertIsNone(
                _evaluate_subtask_verification_tool(
                    tool_name="observe_landmark",
                    tool_res=ToolResult(
                        "ol_mis",
                        "observe_landmark",
                        {"grounded": True, "object_id": node_a.object_id, "label": "chair", "keyframe_id": kf_id, "det_id": "V_B"},
                    ),
                    target_category="chair",
                    prev_prims=0,
                    cur_prims=0,
                    prev_kf_id=kf_id,
                    cur_kf_id=kf_id,
                    subtask_observed_kf_ids={kf_id},
                    current_detections=[det_a, det_b],
                    daemon=daemon,
                )
            )
            self.assertIsNone(
                _evaluate_subtask_verification_tool(
                    tool_name="observe_landmark",
                    tool_res=ToolResult(
                        "ol_ghost",
                        "observe_landmark",
                        {"grounded": True, "object_id": node_a.object_id, "label": "chair", "keyframe_id": kf_id, "det_id": "V_ghost"},
                    ),
                    target_category="chair",
                    prev_prims=0,
                    cur_prims=0,
                    prev_kf_id=kf_id,
                    cur_kf_id=kf_id,
                    subtask_observed_kf_ids={kf_id},
                    current_detections=[det_a, det_b],
                    daemon=daemon,
                )
            )
            # 3) 无视觉模式下即使存在账本 link_id，绝不用 link_id 冒充 det_id 签发凭据
            daemon.vision_has_seg = False
            self.assertIsNone(
                _evaluate_subtask_verification_tool(
                    tool_name="observe_landmark",
                    tool_res=ToolResult(
                        "ol_ledger_only",
                        "observe_landmark",
                        {"grounded": True, "object_id": node_a.object_id, "label": "chair", "keyframe_id": kf_id},
                    ),
                    target_category="chair",
                    prev_prims=0,
                    cur_prims=0,
                    prev_kf_id=kf_id,
                    cur_kf_id=kf_id,
                    subtask_observed_kf_ids={kf_id},
                    current_detections=[],
                    daemon=daemon,
                )
            )

    def test_r6_same_frame_visual_recheck_contradiction_revokes_prior_credential(self) -> None:
        """端到端 R6 P0-3：同帧核验 A -> 强竞争分视觉复核失败立即撤销旧凭据 -> finish_task(A) 正式回调为 0。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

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

        def _fake_inspect_contradict(ctx, call):
            # 对同一位置的 chair A 返回强竞争分 toilet=0.85
            det_bad = _make_det(
                "chair",
                det_id="V_chair_rechk",
                score=0.80,
                surface_m=0.45,
                local_xyz=(0.45, 0.0, 0.55),
                candidate_scores={"chair": 0.80, "toilet": 0.85},
            )
            ctx.daemon.current_detections = [det_bad]
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "ok": True,
                    "mode": "disambiguate",
                    "keyframe_id": ctx.daemon.current_kf_id,
                    "detections": [det_bad.to_prompt_dict()],
                },
            )

        class _VerifyThenContradictPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "rechk_contradict"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    # 先在当前帧通过掩码点击核验 A
                    return AssistantTurn(tool_calls=(ToolCall("s2_px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                if self.turn == 3:
                    # 同帧视觉复核返回强竞争分 toilet=0.85 -> 必须立即撤销 A 的旧凭据
                    return AssistantTurn(
                        tool_calls=(ToolCall("s2_iv", "inspect_vision", {"prompts": ["chair", "toilet"], "mode": "disambiguate"}),),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(ToolCall(f"s2_fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": chair_oid[0]}),),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_VerifyThenContradictPolicy(),  # type: ignore[arg-type]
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
                mock.patch.object(_builder_mod, "handle_inspect_vision", _fake_inspect_contradict),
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

    def test_r6_omitted_mode_with_segment_receipt_never_grants_disambiguation(self) -> None:
        """R6 P0-2：调用省略 mode 且回执实际执行模式为 segment 时，绝不授予低分消歧豁免。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=td, memory_backend="tree_graph")
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            node_c, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.28, producer="sam3"
            )
            det_low = _make_det("chair", det_id="V_low", score=0.28, surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))
            daemon.current_detections = [det_low]
            daemon.latest_disambiguated_ok = False
            daemon.latest_disambiguated_object_id = None
            daemon.latest_disambiguated_det_id = None

            seg_res = ToolResult(
                "iv_seg",
                "inspect_vision",
                {
                    "ok": True,
                    "mode": "segment",
                    "keyframe_id": kf_id,
                    "detections": [{"id": "V_low", "label": "chair", "score": 0.28, "object_id": node_c.object_id}],
                },
            )
            # 省略 mode 参数但回执实际为 segment -> 不得发布消歧凭据
            pub = _publish_disambiguation_credential(
                daemon=daemon,
                tool_res=seg_res,
                target_category="chair",
                cur_kf_id=kf_id,
                current_detections=[det_low],
                min_det_score=0.25,
                call_arguments={"prompts": ["chair"]},
            )
            self.assertIsNone(pub)
            self.assertFalse(daemon.latest_disambiguated_ok)
            self.assertIsNone(daemon.latest_disambiguated_object_id)
            self.assertIsNone(daemon.latest_disambiguated_det_id)

            # 通过 _evaluate_subtask_verification_tool 调用同样不得写入消歧豁免
            _evaluate_subtask_verification_tool(
                tool_name="inspect_vision",
                tool_res=seg_res,
                target_category="chair",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id=kf_id,
                cur_kf_id=kf_id,
                subtask_observed_kf_ids={kf_id},
                current_detections=[det_low],
                min_det_score=0.25,
                daemon=daemon,
                call_arguments={"prompts": ["chair"]},
            )
            self.assertFalse(daemon.latest_disambiguated_ok)
            self.assertIsNone(daemon.latest_disambiguated_object_id)
            self.assertIsNone(daemon.latest_disambiguated_det_id)

    def test_r6_subtask_total_reject_cap_covers_missing_credential_ab_and_conflicting_refs(self) -> None:
        """端到端 R6 P0-1：第二题缺凭据交替 A/B 与冲突引用均精确触发整题上限（6 次），第 7 次绝不进入。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        chair_ids: list[str] = []

        def _ingest_two(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "table")
            kf_id = str(out["keyframe_id"])
            if active_t == "table":
                t_node, _ = self_d.memory.add_or_fuse_object(
                    label="table", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                self_d.memory.update_object_belief(t_node.object_id, status="confirmed", note="sub1")
                n_a, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                n_b, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[2.40, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                chair_ids[:] = [n_a.object_id, n_b.object_id]
            return out

        # (A) 第二题缺凭据，固定帧交替调用 finish_task(target_id=A/B) -> 精确第 6 次终止
        class _Sub2MissingCredAltABPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "sub2_alt_ab"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                oid = chair_ids[0] if (self.turn % 2 == 0) else chair_ids[1]
                return AssistantTurn(
                    tool_calls=(ToolCall(f"s2_alt_{self.turn}", "finish_task", {"target_label": "chair", "target_id": oid}),),
                    usage=TurnUsage(),
                )

        tasks_sub2 = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "chair", "Find chair.", stop_radius_m=1.8, max_steps=12),
        ]
        with tempfile.TemporaryDirectory() as td_a:
            runner_a = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_a,
                chat_client=_Sub2MissingCredAltABPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_a, "_create_sim", return_value=sim),
                mock.patch.object(runner_a, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_two),
            ):
                rep_a = runner_a.run_sequential_episode(
                    tasks_sub2,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub2_a = rep_a["subtasks"][1]
            self.assertFalse(sub2_a["stop_called"])
            self.assertEqual(sub2_a["termination_reason"], "stop_gate_replan_exhausted")
            self.assertTrue(sub2_a["stop_gate_replan_exhausted"])
            self.assertEqual(sub2_a["subtask_fresh_verification_rejects"], 6)
            self.assertEqual(sub2_a["steps_used"], 6)

        # (B) 冲突引用（object_id=A 与 target_id=B 冲突）提前返回同样纳入整题上限 -> 精确第 6 次终止
        class _ConflictingRefPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "conf_ref"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                return AssistantTurn(
                    tool_calls=(
                        ToolCall(
                            f"conf_{self.turn}",
                            "finish_task",
                            {"target_label": "chair", "object_id": f"obj_A_{self.turn}", "target_id": f"obj_B_{self.turn}"},
                        ),
                    ),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td_b:
            runner_b = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_b,
                chat_client=_ConflictingRefPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_b, "_create_sim", return_value=sim),
                mock.patch.object(runner_b, "_geodesic_dist", return_value=0.15),
            ):
                rep_b = runner_b.run_sequential_episode(
                    [HabitatSubtaskSpec("ep_conf_g01", "chair", "Find chair.", stop_radius_m=1.8, max_steps=12)],
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_conf_g01": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            sub_b = rep_b["subtasks"][0]
            self.assertFalse(sub_b["stop_called"])
            self.assertEqual(sub_b["termination_reason"], "stop_gate_replan_exhausted")
            self.assertTrue(sub_b["stop_gate_replan_exhausted"])
            self.assertEqual(sub_b["steps_used"], 6)

    def test_r7_spatial_context_isolation_and_offcenter_red_bar_rejected(self) -> None:
        """端到端 R7 P1-6：邻物 spatial_context 绝不混入目标自身材质；无嵌入/前景掩码的偏置红条蓝墙图绝不误放纯蓝椅。"""
        from PIL import Image

        class _ColorSim(_DummySimForSubtaskSwitch):
            def get_sensor_observations(self) -> dict[str, np.ndarray]:
                obs = super().get_sensor_observations()
                rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
                rgb[16:40, 6:28] = np.array([30, 30, 220], dtype=np.uint8)
                obs["color_sensor"] = rgb
                return obs

        sim = _ColorSim(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        # 1) 红金属椅 + spatial_context="next to a wooden table" 面对 "red wooden chair" 必拒且 0 正式回调
        ids_sc: dict[str, str] = {}

        def _ingest_metal_next_to_wood(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            kf_id = str(out["keyframe_id"])
            n_metal, _ = self_d.memory.add_or_fuse_object(
                label="chair",
                keyframe_id=kf_id,
                local_xyz=[0.45, 0.60, 0.55],
                confidence=0.92,
                producer="sam3",
                description="red metal chair",
                attributes=("red", "metal"),
                spatial_context="next to a wooden table",
            )
            ids_sc["metal"] = n_metal.object_id
            self_d.current_detections = [
                _make_det("chair", det_id="V_metal", score=0.92, surface_m=0.45, mask_slice=(slice(16, 40), slice(6, 28)), local_xyz=(0.45, 0.60, 0.55)),
            ]
            return out

        class _ClickAndStopMetal:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r7_sc"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": [16, 28], "view": "front"}),), usage=TurnUsage())
                return AssistantTurn(
                    tool_calls=(ToolCall(f"fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": ids_sc["metal"]}),),
                    usage=TurnUsage(),
                )

        spec_desc = types.SimpleNamespace(
            subtask_id="ep_r7_sc",
            target_category="chair",
            instruction="Find the red wooden chair.",
            description="red wooden chair",
            goal_modality="description",
            stop_radius_m=1.8,
            max_steps=4,
            max_primitive_steps=100,
        )
        with tempfile.TemporaryDirectory() as td_sc:
            runner_sc = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_sc,
                chat_client=_ClickAndStopMetal(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_sc, "_create_sim", return_value=sim),
                mock.patch.object(runner_sc, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_metal_next_to_wood),
            ):
                rep_sc = runner_sc.run_sequential_episode(
                    [spec_desc],  # type: ignore[list-item]
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_r7_sc": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            self.assertFalse(rep_sc["subtasks"][0]["first_stop_attempted"])
            self.assertFalse(rep_sc["subtasks"][0]["stop_called"])

        # 2) 64x64 蓝墙 + img[16:48, 7:12] 偏置红椅（无嵌入/无前景掩码）：绝不误认纯蓝背景匹配纯蓝椅
        def _fake_render_offcenter_red_bar(_sim, *, out_path, **_kwargs):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((64, 64, 3), [30, 30, 220], dtype=np.uint8)
            img[16:48, 7:12] = np.array([220, 30, 30], dtype=np.uint8)
            Image.fromarray(img, mode="RGB").save(out_path)
            return out_path

        ids_bar: dict[str, str] = {}

        def _ingest_blue(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            kf_id = str(out["keyframe_id"])
            n_blue, _ = self_d.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.60, 0.55], confidence=0.92, producer="sam3"
            )
            ids_bar["blue"] = n_blue.object_id
            self_d.current_detections = [
                _make_det("chair", det_id="V_blue", score=0.92, surface_m=0.45, mask_slice=(slice(16, 40), slice(6, 28)), local_xyz=(0.45, 0.60, 0.55)),
            ]
            return out

        class _ClickBlueBar:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r7_bar"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": [16, 28], "view": "front"}),), usage=TurnUsage())
                return AssistantTurn(
                    tool_calls=(ToolCall(f"fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": ids_bar["blue"]}),),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td_bar:
            runner_bar = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_bar,
                chat_client=_ClickBlueBar(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_bar, "_create_sim", return_value=sim),
                mock.patch.object(runner_bar, "_geodesic_dist", return_value=0.15),
                mock.patch.object(runner_bar, "_render_reference_goal_image", _fake_render_offcenter_red_bar),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_blue),
            ):
                rep_bar = runner_bar.run_sequential_episode(
                    [HabitatSubtaskSpec("ep_bar_g01", "chair", "Find target chair.", stop_radius_m=1.8, max_steps=4)],
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_bar_g01": [goal_chair]},
                    private_ref_poses_by_subtask_id={"ep_bar_g01": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))},
                    eval_mode_label="official_goat",
                )
            self.assertFalse(rep_bar["subtasks"][0]["first_stop_attempted"])
            self.assertFalse(rep_bar["subtasks"][0]["stop_called"])

    def test_r7_foreground_toilet_occluding_chair_and_non_finite_world_xyz_rejected(self) -> None:
        """R7 P0-3/P1-6：0.45m 马桶遮挡 0.95m 椅子重叠掩码像素必拒签；非有限或缺失 world_xyz 绝不落回入库边签发。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=td, memory_backend="tree_graph")
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            node_chair, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.95, 0.0, 0.55], confidence=0.90, producer="sam3"
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=node_chair.object_id,
                keyframe_id=kf_id,
                local_xyz=[0.95, 0.0, 0.55],
                extent_xyz=[0.5, 0.5, 0.6],
                label="chair",
                confidence=0.90,
            )
            node_toilet, _ = daemon.memory.add_or_fuse_object(
                label="toilet", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            det_toilet = _make_det("toilet", det_id="V_toilet", score=0.92, surface_m=0.45, mask_slice=(slice(16, 40), slice(20, 44)), local_xyz=(0.45, 0.0, 0.55))
            det_chair = _make_det("chair", det_id="V_chair", score=0.90, surface_m=0.95, mask_slice=(slice(16, 40), slice(20, 44)), local_xyz=(0.95, 0.0, 0.55))

            # 1) 像素深度落在前方 0.45m 马桶上 -> 虽在椅子 0.75m 容差内且椅子有入库边，仍因更近异类前景遮挡被拒签
            cred_occ = _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_occ",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": kf_id,
                        "resolved_view": "front",
                        "resolved_pixel_xy": [30.0, 28.0],
                        "surface_class": "object_or_surface",
                        "world_xyz": list(node_toilet.world_center_xyz),
                        "within_observed_map": True,
                    },
                ),
                target_category="chair",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id=kf_id,
                cur_kf_id=kf_id,
                subtask_observed_kf_ids={kf_id},
                current_detections=[det_chair, det_toilet],
                daemon=daemon,
            )
            self.assertIsNone(cred_occ)

            # 2) 非有限或缺失 world_xyz -> 即使存在入库边也一律拒签
            for bad_wxyz in (None, [float("nan"), 0.0, 0.55], [float("inf"), 0.0, 0.55]):
                payload_bad = {
                    "valid": True,
                    "source_keyframe_id": kf_id,
                    "resolved_view": "front",
                    "resolved_pixel_xy": [30.0, 28.0],
                    "surface_class": "object_or_surface",
                    "within_observed_map": True,
                }
                if bad_wxyz is not None:
                    payload_bad["world_xyz"] = bad_wxyz
                self.assertIsNone(
                    _evaluate_subtask_verification_tool(
                        tool_name="query_pixel_3d",
                        tool_res=ToolResult("q_nan", "query_pixel_3d", payload_bad),
                        target_category="chair",
                        prev_prims=0,
                        cur_prims=0,
                        prev_kf_id=kf_id,
                        cur_kf_id=kf_id,
                        subtask_observed_kf_ids={kf_id},
                        current_detections=[det_chair],
                        daemon=daemon,
                    )
                )

    def test_r7_competing_group_pillow_cushion_revokes_credential_and_observe_landmark_contradiction(self) -> None:
        """端到端 R7 P0-3：同帧核验 pillow 后复核返回竞争组 pillow=0.80/cushion=0.85 立即撤销旧凭据（0 回调）。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_pillow = HabitatObjectGT("obj_p", "pillow", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "pillow", "Find pillow.", stop_radius_m=1.8, max_steps=6),
        ]
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        pillow_oid: list[str] = []

        def _ingest_pillow(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "table")
            kf_id = str(out["keyframe_id"])
            node, _ = self_d.memory.add_or_fuse_object(
                label=active_t, keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            if active_t == "table":
                self_d.memory.update_object_belief(node.object_id, status="confirmed", note="sub1")
            else:
                pillow_oid[:] = [node.object_id]
            self_d.current_detections = [_make_det(active_t, det_id=f"V_{active_t}", surface_m=0.45)]
            return out

        def _fake_inspect_pillow_cushion(ctx, call):
            # 同一回执同时含竞争组 pillow=0.80/cushion=0.85 与同对象另一条干净检测：先撤销且同回执不得重签
            det_comp = _make_det(
                "pillow",
                det_id="V_pillow_comp",
                score=0.80,
                surface_m=0.45,
                local_xyz=(0.45, 0.0, 0.55),
                candidate_scores={"pillow": 0.80, "cushion": 0.85},
            )
            det_clean_same = _make_det(
                "pillow",
                det_id="V_pillow_clean2",
                score=0.90,
                surface_m=0.45,
                local_xyz=(0.45, 0.0, 0.55),
            )
            ctx.daemon.current_detections = [det_comp, det_clean_same]
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": False,
                    "keyframe_id": ctx.daemon.current_kf_id,
                    "detections": [det_comp.to_prompt_dict(), det_clean_same.to_prompt_dict()],
                },
            )

        class _PillowCushionPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "pillow_cushion"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    return AssistantTurn(tool_calls=(ToolCall("s2_px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                if self.turn == 3:
                    return AssistantTurn(tool_calls=(ToolCall("s2_iv", "inspect_vision", {"prompts": ["pillow", "cushion"], "mode": "disambiguate"}),), usage=TurnUsage())
                return AssistantTurn(
                    tool_calls=(ToolCall(f"s2_fin_{self.turn}", "finish_task", {"target_label": "pillow", "object_id": pillow_oid[0]}),),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_PillowCushionPolicy(),  # type: ignore[arg-type]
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
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_pillow),
                mock.patch.object(_builder_mod, "handle_inspect_vision", _fake_inspect_pillow_cushion),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_pillow], "ep_1_g02": [goal_pillow]},
                    eval_mode_label="official_goat",
                )
            sub2 = rep["subtasks"][1]
            self.assertFalse(sub2["first_stop_attempted"])
            self.assertFalse(sub2["stop_called"])

            # 同时显式验证 observe_landmark 指向已签对象报 cushion 或 refuted_label_suppressed 必判反证
            from embodied_navigation.agent.adapters.habitat_runner.runner import (
                _detect_explicit_visual_contradiction_for_object,
            )

            fake_d = types.SimpleNamespace(memory=types.SimpleNamespace(graph=types.SimpleNamespace(objects={})))
            self.assertTrue(
                _detect_explicit_visual_contradiction_for_object(
                    tool_name="observe_landmark",
                    tool_res=ToolResult(
                        "ol_1",
                        "observe_landmark",
                        {"ok": True, "object_id": pillow_oid[0], "label": "cushion"},
                    ),
                    daemon=fake_d,
                    target_category="pillow",
                    bound_object_id=pillow_oid[0],
                    bound_det_id="V_pillow",
                    cur_kf_id="kf_0002",
                    current_detections=(),
                )
            )
            self.assertTrue(
                _detect_explicit_visual_contradiction_for_object(
                    tool_name="observe_landmark",
                    tool_res=ToolResult(
                        "ol_2",
                        "observe_landmark",
                        {"ok": True, "object_id": pillow_oid[0], "grounded": False, "reason": "refuted_label_suppressed"},
                    ),
                    daemon=fake_d,
                    target_category="pillow",
                    bound_object_id=pillow_oid[0],
                    bound_det_id="V_pillow",
                    cur_kf_id="kf_0002",
                    current_detections=(),
                )
            )
            self.assertFalse(
                _detect_explicit_visual_contradiction_for_object(
                    tool_name="observe_landmark",
                    tool_res=ToolResult(
                        "ol_3",
                        "observe_landmark",
                        {"ok": True, "object_id": "other_obj", "label": "cushion"},
                    ),
                    daemon=fake_d,
                    target_category="pillow",
                    bound_object_id=pillow_oid[0],
                    bound_det_id="V_pillow",
                    cur_kf_id="kf_0002",
                    current_detections=(),
                )
            )

    def test_r7_disambiguate_missing_affirmative_flag_denies_low_score_exemption(self) -> None:
        """R7 P0-2：回执仅含 mode='disambiguate' 缺肯定消歧结论（且 daemon 无本帧绑定确认）时不授低分豁免。"""
        # 兼容 daemon 缺少 latest_disambiguated_ok 属性时也绝不默认返真
        fake_mem = types.SimpleNamespace(
            graph=types.SimpleNamespace(
                objects={
                    "obj_c1": types.SimpleNamespace(
                        label="chair", world_center_xyz=[0.45, 0.0, 0.55], local_extent_xyz=(0.5, 0.5, 0.6)
                    )
                },
                keyframe_poses={"kf_0001": np.eye(4, dtype=np.float64)},
            ),
            _object_meta={},
        )
        compat_daemon = types.SimpleNamespace(memory=fake_mem)
        det_low = _make_det("chair", det_id="V_low", score=0.20, surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))
        res_no_affirm = ToolResult(
            "iv_no_aff",
            "inspect_vision",
            {
                "ok": True,
                "mode": "disambiguate",
                "keyframe_id": "kf_0001",
                "detections": [{"id": "V_low", "label": "chair", "score": 0.20, "object_id": "obj_c1"}],
            },
        )
        pub = _publish_disambiguation_credential(
            daemon=compat_daemon,
            tool_res=res_no_affirm,
            target_category="chair",
            cur_kf_id="kf_0001",
            current_detections=[det_low],
            min_det_score=0.25,
            call_arguments={"mode": "disambiguate", "prompts": ["chair"]},
        )
        self.assertIsNone(pub)
        self.assertFalse(getattr(compat_daemon, "latest_disambiguated_ok", False))
        # 普通分割阈值（>=0.25）的检测仍保留普通核验资格，但不授予低分消歧豁免
        det_hi = _make_det("chair", det_id="V_hi", score=0.80, surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))
        res_hi = ToolResult(
            "iv_hi",
            "inspect_vision",
            {
                "ok": True,
                "mode": "disambiguate",
                "keyframe_id": "kf_0001",
                "detections": [{"id": "V_hi", "label": "chair", "score": 0.80, "object_id": "obj_c1"}],
            },
        )
        cred_hi = _evaluate_subtask_verification_tool(
            tool_name="inspect_vision",
            tool_res=res_hi,
            target_category="chair",
            prev_prims=0,
            cur_prims=0,
            prev_kf_id="kf_0001",
            cur_kf_id="kf_0001",
            subtask_observed_kf_ids={"kf_0001"},
            current_detections=[det_hi],
            min_det_score=0.25,
            daemon=compat_daemon,
            call_arguments={"mode": "disambiguate", "prompts": ["chair"]},
        )
        self.assertIsNotNone(cred_hi)
        self.assertFalse(cred_hi.get("disambiguated", True))
        self.assertFalse(getattr(compat_daemon, "latest_disambiguated_ok", False))

    def test_r7_missing_credential_abb_claim_isolation_and_map_rev_latch_disarm(self) -> None:
        """端到端 R7 P0-1 & P1-5：缺凭据 A,B,B 首次 B 可重试、二次 B 不提前终止；r->r+1 凭据过期解除 latch。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "chair", "Find chair.", stop_radius_m=1.8, max_steps=8),
        ]
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        chair_ids: list[str] = []
        created_daemons: list[HabitatWorldDaemon] = []
        orig_init = HabitatWorldDaemon.__init__

        def _cap_init(self_d, *args, **kwargs):
            orig_init(self_d, *args, **kwargs)
            created_daemons.append(self_d)

        def _ingest_ab(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "table")
            kf_id = str(out["keyframe_id"])
            if active_t == "table":
                t_node, _ = self_d.memory.add_or_fuse_object(
                    label="table", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                self_d.memory.update_object_belief(t_node.object_id, status="confirmed", note="sub1")
                n_a, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                n_b, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[2.40, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                chair_ids[:] = [n_a.object_id, n_b.object_id]
                self_d.current_detections = [_make_det("table", det_id="V_tbl", surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))]
            else:
                self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                self_d.current_detections = [_make_det("chair", det_id="V_a", surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))]
            return out

        # (A) 缺凭据 A, B, B -> 首次 B 可重试，第二次 B 首次耗尽仍允许第 4 轮核验并完成
        class _ABBThenVerifyPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r7_abb"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    return AssistantTurn(tool_calls=(ToolCall("t_a1", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),), usage=TurnUsage())
                if self.turn in (3, 4):
                    return AssistantTurn(tool_calls=(ToolCall(f"t_b{self.turn}", "finish_task", {"target_label": "chair", "target_id": chair_ids[1]}),), usage=TurnUsage())
                if self.turn == 5:
                    # 仍允许核验 A（未被第二次 B 提前终止）
                    return AssistantTurn(tool_calls=(ToolCall("t_px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                return AssistantTurn(tool_calls=(ToolCall("t_ok", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),), usage=TurnUsage())

        with tempfile.TemporaryDirectory() as td_abb:
            runner_abb = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_abb,
                chat_client=_ABBThenVerifyPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_abb, "_create_sim", return_value=sim),
                mock.patch.object(runner_abb, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_ab),
            ):
                rep_abb = runner_abb.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            abb_traces = [
                json.loads(line)
                for line in (Path(td_abb) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_abb_rows = [r for r in abb_traces if r["subtask_id"] == "ep_1_g02"]
            # 第 1 次 A (row 0) 与第 1 次 B (row 1) 均为非耗尽可重试；第 2 次 B (row 2) 首次耗尽但未终止，第 4 轮核验成功
            self.assertFalse(sub2_abb_rows[0]["tool_results"][0]["payload"]["reject_exhausted"])
            self.assertFalse(sub2_abb_rows[1]["tool_results"][0]["payload"]["reject_exhausted"])
            self.assertTrue(sub2_abb_rows[2]["tool_results"][0]["payload"]["reject_exhausted"])
            self.assertTrue(rep_abb["subtasks"][1]["stop_called"])

        # (B) P1-5：A 在修订 r 获凭据武装 latch 并用完 1 次复核额度后，更新无关对象 B 推进 map_revision r->r+1 -> latch 必须解除并释放复核额度
        created_daemons.clear()

        class _MapRevExpireLatchPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r7_latch_rev"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    # 首次核验 A 签发修订 r 凭据（本轮结束后 _tail_status_hook 将武装 finish_latch）
                    return AssistantTurn(
                        tool_calls=(ToolCall("px_arm", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),),
                        usage=TurnUsage(),
                    )
                if self.turn == 3:
                    # latch 已武装：第 1 次复核消耗唯一额度，同轮第 2 次复核必须被旧 latch 真实拦截（前置证明武装与耗尽）
                    return AssistantTurn(
                        tool_calls=(
                            ToolCall("px_use1", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),
                            ToolCall("px_blocked", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),
                        ),
                        usage=TurnUsage(),
                    )
                if self.turn == 4:
                    # 更新无关对象 B 推进 map_revision r -> r+1，随后立刻请求重新核验 A（必须解除旧 latch 释放额度！）
                    created_daemons[0].memory.update_object_belief(chair_ids[1], status="tentative", note="unrelated_b")
                    return AssistantTurn(
                        tool_calls=(ToolCall("px_after_rev", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(tool_calls=(ToolCall("fin_ok", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),), usage=TurnUsage())

        with tempfile.TemporaryDirectory() as td_rev:
            runner_rev = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_rev,
                chat_client=_MapRevExpireLatchPolicy(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                mock.patch.object(runner_rev, "_create_sim", return_value=sim),
                mock.patch.object(runner_rev, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "__init__", _cap_init),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_ab),
            ):
                rep_rev = runner_rev.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                    eval_mode_label="official_ovon",
                )
            rev_traces = [
                json.loads(line)
                for line in (Path(td_rev) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_rev_rows = [r for r in rev_traces if r["subtask_id"] == "ep_1_g02"]
            # 前置断言：修订变化前旧 finish_latch 确已武装且复核额度已耗尽（第 2 次复核被 blocked_by_finish_latch 拦截）
            self.assertTrue(sub2_rev_rows[1]["tool_results"][0]["payload"].get("valid"))
            blocked_before_rev = sub2_rev_rows[1]["tool_results"][1]["payload"]
            self.assertTrue(blocked_before_rev.get("blocked_by_finish_latch"))
            self.assertEqual(blocked_before_rev.get("reason"), "finish_latch_recheck_quota_exhausted")
            # r->r+1 推进后，旧 latch 立即解除并释放复核额度，第 4 轮重新核验真实执行而非被拦
            reverify_payload = sub2_rev_rows[2]["tool_results"][0]["payload"]
            self.assertFalse(reverify_payload.get("blocked_by_finish_latch", False))
            self.assertTrue(reverify_payload.get("valid"))
            self.assertTrue(rep_rev["subtasks"][1]["stop_called"])

    def test_r7_native_store_concurrent_demote_and_refute_no_deadlock_and_nonzero_ts(self) -> None:
        """R7/R8 P1-7/P2-1：未经替换的生产原生 store._lock 上用 Barrier 强制并发降级与反证无死锁且顺序不反转。"""
        sim = _DummySimForSubtaskSwitch()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=td, memory_backend="tree_graph")
            # 显式验证生产原生 HierarchicalMemoryStore 持有原生可重入锁 _lock
            native_lock = getattr(daemon.memory, "_lock", None)
            self.assertIsNotNone(native_lock)
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            oids: list[str] = []
            for idx in range(4):
                node, _ = daemon.memory.add_or_fuse_object(
                    label="chair",
                    keyframe_id=kf_id,
                    local_xyz=[0.5 + idx * 1.2, 0.0, 0.55],
                    confidence=0.92,
                    producer="sam3",
                )
                daemon.record_landmark_to_causal_ledger(
                    object_id=node.object_id,
                    keyframe_id=kf_id,
                    local_xyz=[0.5 + idx * 1.2, 0.0, 0.55],
                    extent_xyz=[0.5, 0.5, 0.6],
                    label="chair",
                    confidence=0.92,
                )
                daemon.memory.update_object_belief(node.object_id, status="confirmed", note="init")
                daemon.sync_object_belief_to_causal_ledger(node.object_id, status="confirmed", note="init")
                oids.append(node.object_id)

            # (1) 正向交错：线程 1 持生产锁完成降级并定序（暂停在同步账本前），线程 2 随后反证并落账，再放行线程 1 补同步
            demote_lock_done = threading.Event()
            refute_done = threading.Event()
            wait_results_fwd: dict[str, bool] = {}
            orig_sync = daemon.sync_object_belief_to_causal_ledger

            def _interleaved_sync(oid, *args, **kwargs):
                if (
                    str(oid) == oids[-1]
                    and str(kwargs.get("status") or "") == "tentative"
                    and "subtask_switch_reset" in str(kwargs.get("note") or "")
                ):
                    demote_lock_done.set()
                    wait_results_fwd["refute_done"] = refute_done.wait(timeout=3.0)
                return orig_sync(oid, *args, **kwargs)

            start_barrier = threading.Barrier(2)
            errors: list[Exception] = []

            def _do_demote() -> None:
                try:
                    start_barrier.wait(timeout=3.0)
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_conc_g02")
                except Exception as exc:
                    errors.append(exc)

            def _do_refute() -> None:
                try:
                    start_barrier.wait(timeout=3.0)
                    wait_results_fwd["demote_lock_done"] = demote_lock_done.wait(timeout=3.0)
                    daemon.memory.update_object_belief(oids[-1], status="refuted", note="conc_refute")
                    orig_sync(oids[-1], status="refuted", note="conc_refute")
                except Exception as exc:
                    errors.append(exc)
                finally:
                    refute_done.set()

            with mock.patch.object(daemon, "sync_object_belief_to_causal_ledger", side_effect=_interleaved_sync):
                t1 = threading.Thread(target=_do_demote)
                t2 = threading.Thread(target=_do_refute)
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(wait_results_fwd.get("demote_lock_done"))
            self.assertTrue(wait_results_fwd.get("refute_done"))
            for ev in getattr(daemon, "_subtask_belief_revision_log", []):
                self.assertGreater(int(ev.get("as_of_ns", 0)), 0)
            # 显式核对同一对象两条事件的实际时点：降级时点严格早于反证时点，活体与账本直读均保持 refuted
            evs_fwd = daemon.causal_ledger.belief_events_for_object(oids[-1])
            demote_evs = [e for e in evs_fwd if e.get("status") == "tentative"]
            refute_evs = [e for e in evs_fwd if e.get("status") == "refuted"]
            self.assertTrue(demote_evs)
            self.assertTrue(refute_evs)
            self.assertLess(int(demote_evs[-1]["event_ns"]), int(refute_evs[-1]["event_ns"]))
            self.assertEqual(daemon.memory._object_meta[oids[-1]].epistemic_status, "refuted")
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(oids[-1]), "refuted")

            # (2) 反向交错（R9 P1-7）：线程 1 调普通 update_object_belief(confirmed) 返回后暂停 → 线程 2 完成跨题降级 tentative 并同步账本
            # → 线程 1 恢复后以省略 event_ns 的旧接口同步 confirmed -> 必须满足 t_confirmed < t_tentative 且活体与账本均为 tentative
            target_rev_oid = oids[0]
            confirm_written = threading.Event()
            demote_synced = threading.Event()
            wait_results_rev: dict[str, bool] = {}
            rev_errors: list[Exception] = []
            rev_barrier = threading.Barrier(2)

            def _do_confirm_then_pause() -> None:
                try:
                    rev_barrier.wait(timeout=3.0)
                    daemon.memory.update_object_belief(target_rev_oid, status="confirmed", note="r9_late_confirm")
                    confirm_written.set()
                    wait_results_rev["demote_synced"] = demote_synced.wait(timeout=3.0)
                    # 省略 event_ns 延迟同步：必须读取存储临界区已固定的早先 step_seq 映射，而非拿当前未来时点
                    daemon.sync_object_belief_to_causal_ledger(
                        target_rev_oid, status="confirmed", note="r9_late_confirm"
                    )
                except Exception as exc:
                    rev_errors.append(exc)

            def _do_demote_after_confirm() -> None:
                try:
                    rev_barrier.wait(timeout=3.0)
                    wait_results_rev["confirm_written"] = confirm_written.wait(timeout=3.0)
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_conc_g03")
                except Exception as exc:
                    rev_errors.append(exc)
                finally:
                    demote_synced.set()

            rt1 = threading.Thread(target=_do_confirm_then_pause)
            rt2 = threading.Thread(target=_do_demote_after_confirm)
            rt1.start()
            rt2.start()
            rt1.join(timeout=5.0)
            rt2.join(timeout=5.0)
            self.assertFalse(rt1.is_alive())
            self.assertFalse(rt2.is_alive())
            self.assertEqual(rev_errors, [])
            self.assertTrue(wait_results_rev.get("confirm_written"))
            self.assertTrue(wait_results_rev.get("demote_synced"))
            evs_rev = daemon.causal_ledger.belief_events_for_object(target_rev_oid)
            conf_late = [
                e for e in evs_rev if e.get("status") == "confirmed" and "r9_late_confirm" in str(e.get("note") or "")
            ]
            demote_g03 = [
                e for e in evs_rev if e.get("status") == "tentative" and "ep_conc_g03" in str(e.get("note") or "")
            ]
            self.assertTrue(conf_late)
            self.assertTrue(demote_g03)
            self.assertLess(int(conf_late[-1]["event_ns"]), int(demote_g03[-1]["event_ns"]))
            self.assertEqual(daemon.memory._object_meta[target_rev_oid].epistemic_status, "tentative")
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(target_rev_oid), "tentative")

    def test_r8_repeated_mixed_receipt_idempotent_and_missing_live_det_rejected(self) -> None:
        """端到端 R8 P0-3：连续两次投递完全相同的 pillow/cushion 混合回执仍 0 回调；缺本帧检测条目拒签。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_pillow = HabitatObjectGT("obj_p", "pillow", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "pillow", "Find pillow.", stop_radius_m=1.8, max_steps=8),
        ]
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        pillow_oid: list[str] = []

        def _ingest_p(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "table")
            kf_id = str(out["keyframe_id"])
            node, _ = self_d.memory.add_or_fuse_object(
                label=active_t, keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            if active_t == "table":
                self_d.memory.update_object_belief(node.object_id, status="confirmed", note="sub1")
            else:
                pillow_oid[:] = [node.object_id]
            self_d.current_detections = [_make_det(active_t, det_id=f"V_{active_t}", surface_m=0.45)]
            return out

        def _fake_mixed_inspect(ctx, call):
            det_comp = _make_det(
                "pillow",
                det_id="V_pillow_comp",
                score=0.80,
                surface_m=0.45,
                local_xyz=(0.45, 0.0, 0.55),
                candidate_scores={"pillow": 0.80, "cushion": 0.85},
            )
            det_clean = _make_det(
                "pillow",
                det_id="V_pillow_clean2",
                score=0.92,
                surface_m=0.45,
                local_xyz=(0.45, 0.0, 0.55),
            )
            ctx.daemon.current_detections = [det_comp, det_clean]
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": False,
                    "keyframe_id": ctx.daemon.current_kf_id,
                    "detections": [det_comp.to_prompt_dict(), det_clean.to_prompt_dict()],
                },
            )

        class _ReplayTwicePolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r8_replay"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    return AssistantTurn(tool_calls=(ToolCall("s2_px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                if self.turn in (3, 4):
                    # 连续两次投递完全相同的混合反证回执（第二次时旧凭据已为空）
                    return AssistantTurn(
                        tool_calls=(ToolCall(f"s2_iv_{self.turn}", "inspect_vision", {"prompts": ["pillow", "cushion"], "mode": "disambiguate"}),),
                        usage=TurnUsage(),
                    )
                return AssistantTurn(
                    tool_calls=(ToolCall(f"s2_fin_{self.turn}", "finish_task", {"target_label": "pillow", "object_id": pillow_oid[0]}),),
                    usage=TurnUsage(),
                )

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_ReplayTwicePolicy(),  # type: ignore[arg-type]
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
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_p),
                mock.patch.object(_builder_mod, "handle_inspect_vision", _fake_mixed_inspect),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_pillow], "ep_1_g02": [goal_pillow]},
                    eval_mode_label="official_goat",
                )
            sub2 = rep["subtasks"][1]
            self.assertFalse(sub2["first_stop_attempted"])
            self.assertFalse(sub2["stop_called"])

            # 2) 当前帧 current_detections 缺失 det_id 时，严禁仅凭回执条目签发
            fake_mem = types.SimpleNamespace(
                graph=types.SimpleNamespace(
                    objects={"obj_p1": types.SimpleNamespace(label="pillow", world_center_xyz=[0.45, 0.0, 0.55], local_extent_xyz=(0.3, 0.3, 0.3))},
                    keyframe_poses={"kf_0002": np.eye(4, dtype=np.float64)},
                ),
                _object_meta={},
            )
            empty_det_daemon = types.SimpleNamespace(memory=fake_mem, current_detections=[])
            self.assertIsNone(
                _evaluate_subtask_verification_tool(
                    tool_name="inspect_vision",
                    tool_res=ToolResult(
                        "iv_ghost",
                        "inspect_vision",
                        {"ok": True, "mode": "segment", "keyframe_id": "kf_0002", "detections": [{"id": "V_ghost", "label": "pillow", "score": 0.90, "object_id": "obj_p1"}]},
                    ),
                    target_category="pillow",
                    prev_prims=0,
                    cur_prims=0,
                    prev_kf_id="kf_0002",
                    cur_kf_id="kf_0002",
                    subtask_observed_kf_ids={"kf_0002"},
                    current_detections=[],
                    min_det_score=0.25,
                    daemon=empty_det_daemon,
                )
            )

    def test_r8_disambiguation_binding_never_transfers_to_higher_low_score_b(self) -> None:
        """端到端 R8 P0-2：肯定消歧绑定 (K,A,dA=0.20) 时，同帧更高低分 B(0.22) 绝不窃取低分豁免，仅 A 可过。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=td, memory_backend="tree_graph")
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            node_a, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, -0.55, 0.55], confidence=0.20, producer="sam3"
            )
            node_b, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.55, 0.55], confidence=0.22, producer="sam3"
            )
            det_a = _make_det("chair", det_id="V_a", score=0.20, surface_m=0.45, local_xyz=(0.45, -0.55, 0.55))
            det_b = _make_det("chair", det_id="V_b", score=0.22, surface_m=0.45, local_xyz=(0.45, 0.55, 0.55))
            daemon.current_detections = [det_b, det_a]
            # 处理器把本次肯定消歧精确绑定到 (kf_id, node_a, V_a)
            daemon.latest_disambiguated_ok = True
            daemon.latest_disambiguated_kf = kf_id
            daemon.latest_disambiguated_target = "chair"
            daemon.latest_disambiguated_object_id = node_a.object_id
            daemon.latest_disambiguated_det_id = "V_a"
            receipt = ToolResult(
                "iv_ab",
                "inspect_vision",
                {
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": True,
                    "disambiguated_object_id": node_a.object_id,
                    "disambiguated_det_id": "V_a",
                    "keyframe_id": kf_id,
                    "detections": [
                        {"id": "V_b", "label": "chair", "score": 0.22, "object_id": node_b.object_id},
                        {"id": "V_a", "label": "chair", "score": 0.20, "object_id": node_a.object_id},
                    ],
                },
            )
            cred = _evaluate_subtask_verification_tool(
                tool_name="inspect_vision",
                tool_res=receipt,
                target_category="chair",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id=kf_id,
                cur_kf_id=kf_id,
                subtask_observed_kf_ids={kf_id},
                current_detections=[det_b, det_a],
                min_det_score=0.25,
                daemon=daemon,
                call_arguments={"mode": "disambiguate", "prompts": ["chair"]},
            )
            self.assertIsNotNone(cred)
            self.assertEqual(cred["verified_object_id"], node_a.object_id)
            self.assertEqual(cred["verified_detection_id"], "V_a")
            self.assertTrue(cred["disambiguated"])
            # 处理器绑定绝未被改写为更高分的 B
            self.assertEqual(daemon.latest_disambiguated_object_id, node_a.object_id)
            self.assertEqual(daemon.latest_disambiguated_det_id, "V_a")

            # 过期帧 keyframe_id 回执直接拒绝
            stale_receipt = ToolResult(
                "iv_stale",
                "inspect_vision",
                {
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": True,
                    "disambiguated_object_id": node_a.object_id,
                    "disambiguated_det_id": "V_a",
                    "keyframe_id": "kf_stale_old",
                    "detections": [{"id": "V_a", "label": "chair", "score": 0.20, "object_id": node_a.object_id}],
                },
            )
            self.assertIsNone(
                _evaluate_subtask_verification_tool(
                    tool_name="inspect_vision",
                    tool_res=stale_receipt,
                    target_category="chair",
                    prev_prims=0,
                    cur_prims=0,
                    prev_kf_id=kf_id,
                    cur_kf_id=kf_id,
                    subtask_observed_kf_ids={kf_id},
                    current_detections=[det_b, det_a],
                    min_det_score=0.25,
                    daemon=daemon,
                    call_arguments={"mode": "disambiguate", "prompts": ["chair"]},
                )
            )

    def test_r8_conflicting_claim_interrupts_missing_credential_streak(self) -> None:
        """端到端 R8 P0-1：固定帧 缺凭据 A → 冲突引用 B/C → 缺凭据 A → 缺凭据 A，第 4 次不提前终止。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "chair", "Find chair.", stop_radius_m=1.8, max_steps=10),
        ]
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame
        chair_ids: list[str] = []

        def _ingest_abc(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            active_t = str(kwargs.get("active_target") or "table")
            kf_id = str(out["keyframe_id"])
            if active_t == "table":
                n_t, _ = self_d.memory.add_or_fuse_object(
                    label="table", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                self_d.memory.update_object_belief(n_t.object_id, status="confirmed", note="sub1")
                n_a, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                n_b, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[2.50, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                n_c, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[4.50, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                chair_ids[:] = [n_a.object_id, n_b.object_id, n_c.object_id]
                self_d.current_detections = [_make_det("table", det_id="V_tbl", surface_m=0.45)]
            else:
                self_d.current_detections = [_make_det("chair", det_id="V_a", surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))]
            return out

        class _ConflictInterruptPolicy:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r8_conflict"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("s1", "finish_task", {"target_label": "table"}),), usage=TurnUsage())
                if self.turn == 2:
                    # 1) 缺凭据 A
                    return AssistantTurn(tool_calls=(ToolCall("t1_a", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),), usage=TurnUsage())
                if self.turn == 3:
                    # 2) 冲突引用 B/C（打断 A 的连续序列）
                    return AssistantTurn(
                        tool_calls=(ToolCall("t2_conf", "finish_task", {"target_label": "chair", "object_id": chair_ids[1], "target_id": chair_ids[2]}),),
                        usage=TurnUsage(),
                    )
                if self.turn in (4, 5):
                    # 3) 缺凭据 A（从 1 重新起算）、4) 缺凭据 A（首次耗尽但不提前终止）
                    return AssistantTurn(tool_calls=(ToolCall(f"t{self.turn}_a", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),), usage=TurnUsage())
                if self.turn == 6:
                    # 5) 核验 A 成功
                    return AssistantTurn(tool_calls=(ToolCall("t6_px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                return AssistantTurn(tool_calls=(ToolCall("t7_ok", "finish_task", {"target_label": "chair", "target_id": chair_ids[0]}),), usage=TurnUsage())

        with tempfile.TemporaryDirectory() as td:
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td,
                chat_client=_ConflictInterruptPolicy(),  # type: ignore[arg-type]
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
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_abc),
            ):
                rep = runner.run_sequential_episode(
                    tasks,
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            traces = [
                json.loads(line)
                for line in (Path(td) / "agent_cot_traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sub2_rows = [r for r in traces if r["subtask_id"] == "ep_1_g02"]
            self.assertFalse(sub2_rows[0]["tool_results"][0]["payload"]["reject_exhausted"])
            self.assertEqual(sub2_rows[1]["tool_results"][0]["payload"]["reason_code"], "conflicting_target_references")
            self.assertFalse(sub2_rows[2]["tool_results"][0]["payload"]["reject_exhausted"])
            self.assertTrue(sub2_rows[3]["tool_results"][0]["payload"]["reject_exhausted"])
            self.assertTrue(rep["subtasks"][1]["stop_called"])

    def test_r8_description_natural_clause_multi_chair_ref_and_close_book_occlusion(self) -> None:
        """端到端 R8 P1-6/P0-3：自然句邻物材质不污染、双椅参考图多实例歧义 0 回调、贴椅前 0.04m 书本遮挡拒签。"""
        from PIL import Image
        from embodied_navigation.perception.vision_tools import VisionDetection

        sim_blue = _DummySimForSubtaskSwitch(depth_val=0.45)
        orig_obs = sim_blue.get_sensor_observations

        def _blue_obs():
            obs = orig_obs()
            obs["color_sensor"] = np.full((64, 64, 4), [30, 60, 220, 255], dtype=np.uint8)
            return obs

        sim_blue.get_sensor_observations = _blue_obs  # type: ignore[method-assign]
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        # (A) 自然句 description="red metal chair next to a wooden table" + attributes=("red","metal") 必拒 red wooden chair
        metal_ids: list[str] = []

        def _ingest_metal_natural(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            kf_id = str(out["keyframe_id"])
            node, _ = self_d.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            meta = self_d.memory._object_meta[node.object_id]
            meta.attributes = ("red", "metal")
            meta.description = "red metal chair next to a wooden table"
            metal_ids[:] = [node.object_id]
            self_d.current_detections = [_make_det("chair", det_id="V_metal", surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))]
            return out

        class _ClickThenStopPolicy:
            def __init__(self, ids_ref: list[str]) -> None:
                self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r8_modal"})
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.fallback_configs = ()
                self.turn = 0
                self._ids = ids_ref

            def complete_turn(self, _messages, _tools):
                self.turn += 1
                if self.turn == 1:
                    return AssistantTurn(tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                return AssistantTurn(
                    tool_calls=(ToolCall(f"fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": self._ids[0]}),),
                    usage=TurnUsage(),
                )

        desc_spec = types.SimpleNamespace(
            subtask_id="ep_r8_desc",
            target_category="chair",
            instruction="Find the red wooden chair.",
            description="red wooden chair",
            goal_modality="description",
            stop_radius_m=1.8,
            max_steps=4,
            max_primitive_steps=100,
        )
        with tempfile.TemporaryDirectory() as td_desc:
            r_desc = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_desc,
                chat_client=_ClickThenStopPolicy(metal_ids),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim_blue.quat)}),
                mock.patch.object(r_desc, "_create_sim", return_value=sim_blue),
                mock.patch.object(r_desc, "_geodesic_dist", return_value=0.15),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_metal_natural),
            ):
                rep_desc = r_desc.run_sequential_episode(
                    [desc_spec],  # type: ignore[list-item]
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_r8_desc": [goal_chair]},
                    eval_mode_label="official_goat",
                )
            self.assertFalse(rep_desc["subtasks"][0]["first_stop_attempted"])
            self.assertFalse(rep_desc["subtasks"][0]["stop_called"])

        # (B) 双椅参考图（红椅 0.80 + 蓝椅 0.95）：无论是否带整图 embed_image，多实例歧义对纯蓝椅均 0 正式回调
        blue_ids: list[str] = []

        def _ingest_blue_chair(self_d, *args, **kwargs):
            out = orig_ingest(self_d, *args, **kwargs)
            kf_id = str(out["keyframe_id"])
            node, _ = self_d.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            self_d.memory._object_meta[node.object_id].embedding = (1.0, 0.0, 0.0)
            blue_ids[:] = [node.object_id]
            self_d.current_detections = [_make_det("chair", det_id="V_blue", surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))]
            return out

        def _render_two_chair_ref(_sim, *, out_path, **_kwargs):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((64, 64, 3), [240, 240, 240], dtype=np.uint8)
            img[16:48, 4:28] = [220, 30, 30]   # 左红椅
            img[16:48, 36:60] = [30, 60, 220]  # 右蓝椅
            Image.fromarray(img, mode="RGB").save(out_path)
            return out_path

        mask_red = np.zeros((64, 64), dtype=bool)
        mask_red[16:48, 4:28] = True
        mask_blue = np.zeros((64, 64), dtype=bool)
        mask_blue[16:48, 36:60] = True

        class _TwoChairRefClient:
            def health(self) -> dict:
                return {"ok": True, "backend": "sam3", "capabilities": {"segment_text": True, "embed_image": True}}

            def segment_text(self, _rgb, _prompts, **_kwargs):
                return [
                    VisionDetection(label="chair", score=0.80, box_xyxy=(4.0, 16.0, 28.0, 48.0), mask=mask_red, backend="sam3"),
                    VisionDetection(label="chair", score=0.95, box_xyxy=(36.0, 16.0, 60.0, 48.0), mask=mask_blue, backend="sam3"),
                ]

            def embed_image(self, _path):
                # 即便整图嵌入与蓝椅完全一致，未唯一定位参考目标也严禁放行
                return (1.0, 0.0, 0.0)

        img_spec = HabitatSubtaskSpec("ep_r8_img", "chair", "Find target chair.", stop_radius_m=1.8, max_steps=4)
        with tempfile.TemporaryDirectory() as td_img:
            r_img = HabitatAgentRunner(
                scene_dataset_config="dataset",
                scene_id="00800",
                output_dir=td_img,
                chat_client=_ClickThenStopPolicy(blue_ids),  # type: ignore[arg-type]
                vision_client=_TwoChairRefClient(),  # type: ignore[arg-type]
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=False,
                max_pre_stop_rejects=2,
                memory_carryover=True,
                approach_profile="strict_viewpoint",
            )
            with (
                mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim_blue.quat)}),
                mock.patch.object(r_img, "_create_sim", return_value=sim_blue),
                mock.patch.object(r_img, "_geodesic_dist", return_value=0.15),
                mock.patch.object(r_img, "_render_reference_goal_image", _render_two_chair_ref),
                mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_blue_chair),
            ):
                rep_img = r_img.run_sequential_episode(
                    [img_spec],
                    start_hab=(0.0, 0.0, 0.0),
                    private_gt_override={"ep_r8_img": [goal_chair]},
                    private_ref_poses_by_subtask_id={"ep_r8_img": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))},
                    eval_mode_label="official_goat",
                )
            self.assertFalse(rep_img["subtasks"][0]["first_stop_attempted"])
            self.assertFalse(rep_img["subtasks"][0]["stop_called"])

        # (C) 贴椅前 0.04m 书本遮挡：book 与 world_xyz 重合、chair 远 0.04m，差距落入容差必拒签
        with tempfile.TemporaryDirectory() as td_bk:
            daemon_bk = HabitatWorldDaemon(sim=sim_blue, output_dir=td_bk, memory_backend="tree_graph")
            ing = daemon_bk.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            daemon_bk.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.49, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            daemon_bk.memory.add_or_fuse_object(
                label="book", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
            )
            det_chair = _make_det("chair", det_id="V_ch", score=0.92, surface_m=0.49, local_xyz=(0.49, 0.0, 0.55))
            det_book = _make_det("book", det_id="V_bk", score=0.90, surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))
            cred_book = _evaluate_subtask_verification_tool(
                tool_name="query_pixel_3d",
                tool_res=ToolResult(
                    "q_bk",
                    "query_pixel_3d",
                    {
                        "valid": True,
                        "source_keyframe_id": kf_id,
                        "resolved_view": "front",
                        "resolved_pixel_xy": [30.0, 28.0],
                        "surface_class": "object_or_surface",
                        "world_xyz": [0.45, 0.0, 0.55],
                        "within_observed_map": True,
                    },
                ),
                target_category="chair",
                prev_prims=0,
                cur_prims=0,
                prev_kf_id=kf_id,
                cur_kf_id=kf_id,
                subtask_observed_kf_ids={kf_id},
                current_detections=[det_chair, det_book],
                daemon=daemon_bk,
            )
            self.assertIsNone(cred_book)

    def test_r9_p0_2_unbound_partial_and_wrong_frame_handler_state_zero_formal_stop(self) -> None:
        """端到端 R9 P0-2：无绑定、部分绑定与处理器先写状态后返错帧均清空消歧状态，走正式门低分 B 接受回调为 0。"""
        from embodied_navigation.agent.tools import verifiers as _verifiers_mod

        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=td, memory_backend="tree_graph")
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            node_a, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, -0.55, 0.55], confidence=0.20, producer="sam3"
            )
            node_b, _ = daemon.memory.add_or_fuse_object(
                label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.55, 0.55], confidence=0.22, producer="sam3"
            )
            det_a = _make_det("chair", det_id="V_a", score=0.20, surface_m=0.45, local_xyz=(0.45, -0.55, 0.55))
            det_b = _make_det("chair", det_id="V_b", score=0.22, surface_m=0.45, local_xyz=(0.45, 0.55, 0.55))
            daemon.current_detections = [det_b, det_a]
            daemon.vision_has_seg = True
            daemon.vision_backend = "sam3"

            attempts: list[object] = []
            gate = _verifiers_mod.ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="chair",
                stop_radius_m=1.0,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                on_attempt_cb=attempts.append,
            )

            cases = [
                # 1) 无绑定肯定标志（既无 object_id 也无 det_id）
                {
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": True,
                    "keyframe_id": kf_id,
                    "detections": [
                        {"id": "V_b", "label": "chair", "score": 0.22, "object_id": node_b.object_id},
                        {"id": "V_a", "label": "chair", "score": 0.20, "object_id": node_a.object_id},
                    ],
                },
                # 2) 部分绑定：仅绑定 object_id 缺 det_id
                {
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": True,
                    "keyframe_id": kf_id,
                    "disambiguated_object_id": node_b.object_id,
                    "detections": [
                        {"id": "V_b", "label": "chair", "score": 0.22, "object_id": node_b.object_id},
                    ],
                },
                # 3) 部分绑定：仅绑定 det_id 缺 object_id
                {
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": True,
                    "keyframe_id": kf_id,
                    "disambiguated_det_id": "V_b",
                    "detections": [
                        {"id": "V_b", "label": "chair", "score": 0.22, "object_id": node_b.object_id},
                    ],
                },
                # 4) 处理器先在 daemon 写入完整本帧三元组，随后回执因错帧返回
                {
                    "ok": True,
                    "mode": "disambiguate",
                    "disambiguated": True,
                    "keyframe_id": "kf_wrong_old",
                    "disambiguated_object_id": node_b.object_id,
                    "disambiguated_det_id": "V_b",
                    "detections": [
                        {"id": "V_b", "label": "chair", "score": 0.22, "object_id": node_b.object_id},
                    ],
                },
            ]
            for idx, payload in enumerate(cases):
                if idx == 3:
                    # 模拟处理器在工具执行期间临时写入了本帧肯定三元组
                    daemon.latest_disambiguated_ok = True
                    daemon.latest_disambiguated_kf = kf_id
                    daemon.latest_disambiguated_target = "chair"
                    daemon.latest_disambiguated_object_id = node_b.object_id
                    daemon.latest_disambiguated_det_id = "V_b"
                cred = _evaluate_subtask_verification_tool(
                    tool_name="inspect_vision",
                    tool_res=ToolResult(f"iv_c{idx}", "inspect_vision", payload),
                    target_category="chair",
                    prev_prims=0,
                    cur_prims=0,
                    prev_kf_id=kf_id,
                    cur_kf_id=kf_id,
                    subtask_observed_kf_ids={kf_id},
                    current_detections=[det_b, det_a],
                    min_det_score=0.25,
                    daemon=daemon,
                    call_arguments={"mode": "disambiguate", "prompts": ["chair"]},
                )
                self.assertIsNone(cred)
                self.assertFalse(daemon.latest_disambiguated_ok)
                self.assertIsNone(getattr(daemon, "latest_disambiguated_object_id", None))
                self.assertIsNone(getattr(daemon, "latest_disambiguated_det_id", None))
                with mock.patch.object(_verifiers_mod, "measure_detection_foreground_surface", return_value=(0.45, 0.0)):
                    res_b = gate(ToolCall(f"fin_b_{idx}", "finish_task", {"target_label": "chair", "object_id": node_b.object_id}))
                self.assertFalse(res_b.allowed)
                self.assertEqual(len(attempts), 0)

    def test_r9_p0_3_live_low_score_with_inflated_segment_receipt_zero_bypass_stop(self) -> None:
        """端到端 R9 P0-3：实测 0.10 配普通 segment 回执虚报 0.90 在跨题旁路门下 0 回调；真实高分与精确绑定低分消歧均通过。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        tasks = [
            HabitatSubtaskSpec("ep_1_g01", "table", "Find table.", stop_radius_m=1.8, max_steps=4),
            HabitatSubtaskSpec("ep_1_g02", "chair", "Find chair.", stop_radius_m=1.8, max_steps=6),
        ]
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        def _run_case(*, live_score: float, receipt_score: float, receipt_mode: str, bind_disambig: bool) -> dict:
            chair_ids: list[str] = []

            def _ingest(self_d, *args, **kwargs):
                out = orig_ingest(self_d, *args, **kwargs)
                active_t = str(kwargs.get("active_target") or "table")
                kf_id = str(out["keyframe_id"])
                node, _ = self_d.memory.add_or_fuse_object(
                    label=active_t, keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.90, producer="sam3"
                )
                if active_t == "table":
                    self_d.memory.update_object_belief(node.object_id, status="confirmed", note="sub1")
                    self_d.current_detections = [_make_det("table", det_id="V_tbl", score=0.90, surface_m=0.45)]
                else:
                    chair_ids[:] = [node.object_id]
                    self_d.current_detections = [
                        _make_det("chair", det_id="V_ch", score=live_score, surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))
                    ]
                return out

            def _fake_iv(ctx, call):
                payload: dict = {
                    "ok": True,
                    "mode": receipt_mode,
                    "keyframe_id": ctx.daemon.current_kf_id,
                    "detections": [
                        {"id": "V_ch", "label": "chair", "score": receipt_score, "object_id": chair_ids[0]}
                    ],
                }
                if bind_disambig:
                    payload["disambiguated"] = True
                    payload["disambiguated_object_id"] = chair_ids[0]
                    payload["disambiguated_det_id"] = "V_ch"
                return ToolResult(call_id=call.call_id, name=call.name, payload=payload)

            class _Policy:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": f"r9_p03_{live_score}"})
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
                            tool_calls=(ToolCall("s2_iv", "inspect_vision", {"prompts": ["chair"], "mode": receipt_mode}),),
                            usage=TurnUsage(),
                        )
                    return AssistantTurn(
                        tool_calls=(ToolCall(f"s2_fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": chair_ids[0]}),),
                        usage=TurnUsage(),
                    )

            with tempfile.TemporaryDirectory() as td:
                runner = HabitatAgentRunner(
                    scene_dataset_config="dataset",
                    scene_id="00800",
                    output_dir=td,
                    chat_client=_Policy(),  # type: ignore[arg-type]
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
                    mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest),
                    mock.patch.object(_builder_mod, "handle_inspect_vision", _fake_iv),
                ):
                    rep = runner.run_sequential_episode(
                        tasks,
                        start_hab=(0.0, 0.0, 0.0),
                        private_gt_override={"ep_1_g01": [goal_chair], "ep_1_g02": [goal_chair]},
                        eval_mode_label="official_goat",
                    )
                return rep["subtasks"][1]

        # 1) 实测 0.10 + 普通 segment 回执虚报 0.90 -> 跨题旁路门 0 回调
        inflated = _run_case(live_score=0.10, receipt_score=0.90, receipt_mode="segment", bind_disambig=False)
        self.assertFalse(inflated["first_stop_attempted"])
        self.assertFalse(inflated["stop_called"])
        # 2) 正常实测高分 0.90 -> 通过
        normal_hi = _run_case(live_score=0.90, receipt_score=0.90, receipt_mode="segment", bind_disambig=False)
        self.assertTrue(normal_hi["stop_called"])
        # 3) 精确三元组绑定低分消歧 0.20 -> 通过
        bound_low = _run_case(live_score=0.20, receipt_score=0.20, receipt_mode="disambiguate", bind_disambig=True)
        self.assertTrue(bound_low["stop_called"])

    def test_r9_p1_6_box_only_red_chair_ambiguity_unbound_modal_and_red_crop_embed(self) -> None:
        """端到端 R9 P1-6/P0-3：红椅有框无码+蓝椅有码保持歧义 0 回调、无归属/跨模态肯定 0 回调、唯一红椅裁切嵌入验证为红椅像素。"""
        from PIL import Image
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod
        from embodied_navigation.perception.vision_tools import VisionDetection

        sim_blue = _DummySimForSubtaskSwitch(depth_val=0.45)
        orig_obs = sim_blue.get_sensor_observations

        def _blue_obs():
            obs = orig_obs()
            obs["color_sensor"] = np.full((64, 64, 4), [30, 60, 220, 255], dtype=np.uint8)
            return obs

        sim_blue.get_sensor_observations = _blue_obs  # type: ignore[method-assign]
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        def _render_two_chair_ref(_sim, *, out_path, **_kwargs):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((64, 64, 3), [240, 240, 240], dtype=np.uint8)
            img[16:48, 4:28] = [220, 30, 30]
            img[16:48, 36:60] = [30, 60, 220]
            Image.fromarray(img, mode="RGB").save(out_path)
            return out_path

        mask_red = np.zeros((64, 64), dtype=bool)
        mask_red[16:48, 4:28] = True
        mask_blue = np.zeros((64, 64), dtype=bool)
        mask_blue[16:48, 36:60] = True

        # (A) 红椅仅有框无掩码、蓝椅有完整掩码 -> 仍须保留歧义，不得把蓝椅当作唯一目标裁切嵌入（0 回调）
        class _RedBoxOnlyBlueMaskClient:
            def health(self) -> dict:
                return {"ok": True, "backend": "sam3", "capabilities": {"segment_text": True, "embed_image": True}}

            def segment_text(self, _rgb, _prompts, **_kwargs):
                return [
                    VisionDetection(label="chair", score=0.80, box_xyxy=(4.0, 16.0, 28.0, 48.0), mask=None, backend="sam3"),
                    VisionDetection(label="chair", score=0.95, box_xyxy=(36.0, 16.0, 60.0, 48.0), mask=mask_blue, backend="sam3"),
                ]

            def embed_image(self, _path):
                return (1.0, 0.0, 0.0)

        def _run_img_case(vclient, *, use_unbound_iv: bool = False) -> dict:
            blue_ids: list[str] = []

            def _ingest_b(self_d, *args, **kwargs):
                out = orig_ingest(self_d, *args, **kwargs)
                kf_id = str(out["keyframe_id"])
                node, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                self_d.memory._object_meta[node.object_id].embedding = (1.0, 0.0, 0.0)
                blue_ids[:] = [node.object_id]
                self_d.current_detections = [_make_det("chair", det_id="V_blue", surface_m=0.45, local_xyz=(0.45, 0.0, 0.55))]
                return out

            def _fake_iv_unbound(ctx, call):
                # 双掩码歧义 + 无归属/跨模态肯定标志（description_matched=True 且整份回执未绑定检测）-> 必须拒签
                return ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    payload={
                        "ok": True,
                        "mode": "segment",
                        "keyframe_id": ctx.daemon.current_kf_id,
                        "description_matched": True,
                        "modality_matched": True,
                        "detections": [
                            {"id": "V_blue", "label": "chair", "score": 0.92, "object_id": blue_ids[0]},
                            {"id": "V_other", "label": "chair", "score": 0.80, "object_id": "obj_other"},
                        ],
                    },
                )

            class _Pol:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": "r9_img"})
                    self.fallback_switches = 0
                    self.fallback_served_turns = 0
                    self.fallback_configs = ()
                    self.turn = 0

                def complete_turn(self, _messages, _tools):
                    self.turn += 1
                    if self.turn == 1:
                        if use_unbound_iv:
                            return AssistantTurn(tool_calls=(ToolCall("iv", "inspect_vision", {"prompts": ["chair"], "mode": "segment"}),), usage=TurnUsage())
                        return AssistantTurn(tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                    return AssistantTurn(
                        tool_calls=(ToolCall(f"fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": blue_ids[0]}),),
                        usage=TurnUsage(),
                    )

            spec = HabitatSubtaskSpec("ep_r9_img", "chair", "Find target chair.", stop_radius_m=1.8, max_steps=4)
            with tempfile.TemporaryDirectory() as td:
                r = HabitatAgentRunner(
                    scene_dataset_config="dataset",
                    scene_id="00800",
                    output_dir=td,
                    chat_client=_Pol(),  # type: ignore[arg-type]
                    vision_client=vclient,  # type: ignore[arg-type]
                    enable_vlm_region_summary=False,
                    stop_advances_subtask=True,
                    pre_stop_sensor_gate=False,
                    max_pre_stop_rejects=2,
                    memory_carryover=True,
                    approach_profile="strict_viewpoint",
                )
                patch_iv = (
                    mock.patch.object(_builder_mod, "handle_inspect_vision", _fake_iv_unbound)
                    if use_unbound_iv
                    else mock.patch.object(_builder_mod, "handle_inspect_vision", _builder_mod.handle_inspect_vision)
                )
                with (
                    mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim_blue.quat)}),
                    mock.patch.object(r, "_create_sim", return_value=sim_blue),
                    mock.patch.object(r, "_geodesic_dist", return_value=0.15),
                    mock.patch.object(r, "_render_reference_goal_image", _render_two_chair_ref),
                    mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest_b),
                    patch_iv,
                ):
                    rep = r.run_sequential_episode(
                        [spec],
                        start_hab=(0.0, 0.0, 0.0),
                        private_gt_override={"ep_r9_img": [goal_chair]},
                        private_ref_poses_by_subtask_id={"ep_r9_img": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))},
                        eval_mode_label="official_goat",
                    )
                return rep["subtasks"][0]

        res_box_only = _run_img_case(_RedBoxOnlyBlueMaskClient(), use_unbound_iv=False)
        self.assertFalse(res_box_only["first_stop_attempted"])
        self.assertFalse(res_box_only["stop_called"])

        # (B) 双掩码歧义 + 无归属/跨模态肯定标志 -> 蓝椅 0 回调
        class _TwoMaskClient:
            def health(self) -> dict:
                return {"ok": True, "backend": "sam3", "capabilities": {"segment_text": True, "embed_image": False}}

            def segment_text(self, _rgb, _prompts, **_kwargs):
                return [
                    VisionDetection(label="chair", score=0.80, box_xyxy=(4.0, 16.0, 28.0, 48.0), mask=mask_red, backend="sam3"),
                    VisionDetection(label="chair", score=0.95, box_xyxy=(36.0, 16.0, 60.0, 48.0), mask=mask_blue, backend="sam3"),
                ]

        res_unbound = _run_img_case(_TwoMaskClient(), use_unbound_iv=True)
        self.assertFalse(res_unbound["first_stop_attempted"])
        self.assertFalse(res_unbound["stop_called"])

        # (C) 明确唯一定位红椅正例：验证实际送入 embed_image 的裁切图前景像素确实为红椅（R>180, B<80）
        embedded_means: list[tuple[float, float, float]] = []

        class _RedOnlyEmbedSpy:
            def health(self) -> dict:
                return {"ok": True, "backend": "sam3", "capabilities": {"segment_text": True, "embed_image": True}}

            def segment_text(self, _rgb, _prompts, **_kwargs):
                return [
                    VisionDetection(label="chair", score=0.90, box_xyxy=(4.0, 16.0, 28.0, 48.0), mask=mask_red, backend="sam3"),
                ]

            def embed_image(self, img_path):
                arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float64)
                fg = arr[np.any(arr > 0, axis=-1)]
                mean_rgb = tuple(float(v) for v in fg.mean(axis=0))
                embedded_means.append(mean_rgb)
                return (1.0, 0.0, 0.0)

        res_red_pos = _run_img_case(_RedOnlyEmbedSpy(), use_unbound_iv=False)
        self.assertTrue(res_red_pos["stop_called"])
        self.assertTrue(embedded_means)
        self.assertGreater(embedded_means[0][0], 180.0)
        self.assertLess(embedded_means[0][2], 80.0)

    def test_r9_p1_6_candidate_scores_cannot_override_metal_attributes(self) -> None:
        """端到端 R9 P1-6：高分候选标签 'wooden chair' 绝不能覆盖对象自身 attributes=('red','metal')（0 回调），真红木椅通过。"""
        sim = _DummySimForSubtaskSwitch(depth_val=0.45)
        goal_chair = HabitatObjectGT("obj_c", "chair", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),))
        orig_ingest = HabitatWorldDaemon.ingest_sensor_frame

        def _run_attr_case(*, obj_attrs: tuple[str, ...], cand_scores: dict[str, float]) -> dict:
            ids: list[str] = []

            def _ingest(self_d, *args, **kwargs):
                out = orig_ingest(self_d, *args, **kwargs)
                kf_id = str(out["keyframe_id"])
                node, _ = self_d.memory.add_or_fuse_object(
                    label="chair", keyframe_id=kf_id, local_xyz=[0.45, 0.0, 0.55], confidence=0.92, producer="sam3"
                )
                self_d.memory._object_meta[node.object_id].attributes = obj_attrs
                ids[:] = [node.object_id]
                self_d.current_detections = [
                    _make_det(
                        "chair",
                        det_id="V_ch",
                        score=0.90,
                        surface_m=0.45,
                        local_xyz=(0.45, 0.0, 0.55),
                        candidate_scores=cand_scores,
                    )
                ]
                return out

            class _Pol:
                def __init__(self) -> None:
                    self.config = types.SimpleNamespace(to_safe_dict=lambda: {"model": f"r9_attr_{obj_attrs}"})
                    self.fallback_switches = 0
                    self.fallback_served_turns = 0
                    self.fallback_configs = ()
                    self.turn = 0

                def complete_turn(self, _messages, _tools):
                    self.turn += 1
                    if self.turn == 1:
                        return AssistantTurn(tool_calls=(ToolCall("px", "query_pixel_3d", {"pixel_xy": [30, 28], "view": "front"}),), usage=TurnUsage())
                    return AssistantTurn(
                        tool_calls=(ToolCall(f"fin_{self.turn}", "finish_task", {"target_label": "chair", "object_id": ids[0]}),),
                        usage=TurnUsage(),
                    )

            spec = types.SimpleNamespace(
                subtask_id="ep_r9_attr",
                target_category="chair",
                instruction="Find the red wooden chair.",
                description="red wooden chair",
                goal_modality="description",
                stop_radius_m=1.8,
                max_steps=4,
                max_primitive_steps=100,
            )
            with tempfile.TemporaryDirectory() as td:
                r = HabitatAgentRunner(
                    scene_dataset_config="dataset",
                    scene_id="00800",
                    output_dir=td,
                    chat_client=_Pol(),  # type: ignore[arg-type]
                    enable_vlm_region_summary=False,
                    stop_advances_subtask=True,
                    pre_stop_sensor_gate=False,
                    max_pre_stop_rejects=2,
                    memory_carryover=True,
                    approach_profile="strict_viewpoint",
                )
                with (
                    mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(from_rotation_vector=lambda _v: sim.quat)}),
                    mock.patch.object(r, "_create_sim", return_value=sim),
                    mock.patch.object(r, "_geodesic_dist", return_value=0.15),
                    mock.patch.object(HabitatWorldDaemon, "ingest_sensor_frame", _ingest),
                ):
                    rep = r.run_sequential_episode(
                        [spec],  # type: ignore[list-item]
                        start_hab=(0.0, 0.0, 0.0),
                        private_gt_override={"ep_r9_attr": [goal_chair]},
                        eval_mode_label="official_goat",
                    )
                return rep["subtasks"][0]

        metal_res = _run_attr_case(
            obj_attrs=("red", "metal"),
            cand_scores={"chair": 0.90, "wooden chair": 0.88},
        )
        self.assertFalse(metal_res["first_stop_attempted"])
        self.assertFalse(metal_res["stop_called"])

        wood_res = _run_attr_case(
            obj_attrs=("red", "wooden"),
            cand_scores={"chair": 0.90, "wooden chair": 0.88},
        )
        self.assertTrue(wood_res["stop_called"])


if __name__ == "__main__":
    unittest.main()
