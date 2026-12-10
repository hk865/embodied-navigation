"""Prompt 停止契约 R6–R9 凭据专项单元测试：图像/描述/掩码/遮挡与消歧判定（R6–R7 主体）。"""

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
    _publish_disambiguation_credential,
    invalidate_subtask_confirmed_beliefs,
)
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall, ToolResult, TurnUsage
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
)

from prompt_stop_test_fixtures import _DummySimForSubtaskSwitch, _make_det


class TestPromptStopCredentialsR6R9(unittest.TestCase):
    """Prompt 停止契约 R6–R9 凭据专项单元测试：图像/描述/掩码/遮挡与消歧判定（R6–R7 主体）。"""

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

if __name__ == "__main__":
    unittest.main()
