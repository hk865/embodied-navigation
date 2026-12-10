"""Prompt 停止契约 R8–R9：finish_latch 连续性、声明隔离、原生锁并发与因果账本专项单元测试。"""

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
from embodied_navigation.agent.adapters.habitat_runner import runner as runner_module
from embodied_navigation.agent.adapters.habitat_runner.runner import (
    HabitatAgentRunner,
    _evaluate_subtask_verification_tool,
    _has_competing_confusor_detection,
)
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall, ToolResult, TurnUsage
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
)

from prompt_stop_test_fixtures import DummySimForSubtaskSwitch, _make_det


class TestPromptStopConcurrencyAndLedger(unittest.TestCase):
    """Prompt 停止契约 R8–R9：finish_latch 连续性、声明隔离、原生锁并发与因果账本专项单元测试。"""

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

        sim = DummySimForSubtaskSwitch(depth_val=0.40)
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
                mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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

    def test_r8_repeated_mixed_receipt_idempotent_and_missing_live_det_rejected(self) -> None:
        """端到端 R8 P0-3：连续两次投递完全相同的 pillow/cushion 混合回执仍 0 回调；缺本帧检测条目拒签。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        sim = DummySimForSubtaskSwitch(depth_val=0.45)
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
                mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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
        sim = DummySimForSubtaskSwitch(depth_val=0.45)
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
        sim = DummySimForSubtaskSwitch(depth_val=0.45)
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
                mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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

        sim_blue = DummySimForSubtaskSwitch(depth_val=0.45)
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
                mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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
                mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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

        sim = DummySimForSubtaskSwitch(depth_val=0.45)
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
                surface_measurer=mock.Mock(return_value=(0.45, 0.0)),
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
                res_b = gate(ToolCall(f"fin_b_{idx}", "finish_task", {"target_label": "chair", "object_id": node_b.object_id}))
                self.assertFalse(res_b.allowed)
                self.assertEqual(len(attempts), 0)

    def test_r9_p0_3_live_low_score_with_inflated_segment_receipt_zero_bypass_stop(self) -> None:
        """端到端 R9 P0-3：实测 0.10 配普通 segment 回执虚报 0.90 在跨题旁路门下 0 回调；真实高分与精确绑定低分消歧均通过。"""
        from embodied_navigation.agent.tools.embodied_tools import builder as _builder_mod

        sim = DummySimForSubtaskSwitch(depth_val=0.45)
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
                    mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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

        sim_blue = DummySimForSubtaskSwitch(depth_val=0.45)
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
                    mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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
        sim = DummySimForSubtaskSwitch(depth_val=0.45)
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
                    mock.patch.object(runner_module, "compute_geodesic_dist", return_value=0.15),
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
