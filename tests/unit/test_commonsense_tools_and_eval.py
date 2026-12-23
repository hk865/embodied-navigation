"""Stream 3 常识工具、预案目录与动态 VLN 评测套件单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from embodied_navigation.agent.adapters.dynamic_vln_eval import (
    DynamicVlnBenchmarkSpec,
    run_dynamic_vln_eval_suite,
)
from embodied_navigation.agent.contracts import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    DynamicVlnEvalMetrics,
    LocomotionActuatorPort,
    MemoryAnchorRecord,
    OcrDetection,
    WaypointActuator,
)
from embodied_navigation.agent.contracts.benchmark import BenchmarkSpec
from embodied_navigation.agent.contracts.tools import capabilities_for
from embodied_navigation.agent.contracts.world import PlaybookActuatorPort
from embodied_navigation.agent.prompts.embodied_prompts import (
    AGENT_RUNTIME_SYSTEM_PROMPT,
    COMMONSENSE_INFO_SEEKING_GUIDANCE,
    build_agent_system_prompt,
)
from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools.embodied_tools.builder import (
    build_agent_tools,
    build_world_memory_tools,
)
from embodied_navigation.agent.tools.embodied_tools.commonsense import (
    build_commonsense_tools,
    format_playbook_catalog_prompt,
)
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext

from embodied_navigation.localization_mapping.semantic_mapping.scene_graph.models import (
    FloorNode,
    RoomNode,
)

from tests.unit.agent_tool_contracts_fixtures import InMemoryWorld


class _FakeOcrBackend:
    """可定制输出或异常的确定性 OCR 替身。"""

    def __init__(self, text: str = "1F Lobby\n2F Room 204", *, confidence: float = 0.94, error: Exception | None = None) -> None:
        self.text = text
        self.confidence = confidence
        self.error = error
        self.calls: list[tuple[object, object]] = []

    def read_text(self, image, *, box_xyxy=None) -> OcrDetection:
        self.calls.append((image, box_xyxy))
        if self.error is not None:
            raise self.error
        return OcrDetection(text=self.text, confidence=self.confidence, box_xyxy=box_xyxy or (10, 12, 110, 82))


class _FakeExternalQueryPort:
    """用于验证预算控制与错误回退的外部问答端口替身。"""

    def __init__(self, *, answer: str = "会议室在二楼东侧", error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[dict[str, object]] = []

    def query(self, question: str, *, context_hint: str = "", timeout_s: float = 5.0) -> dict:
        self.calls.append({"question": question, "context_hint": context_hint, "timeout_s": timeout_s})
        if self.error is not None:
            raise self.error
        return {"ok": True, "answer": self.answer}


class _FakePlaybookActuator:
    """最小战术机动执行器替身，验证 PlaybookActuatorPort 协议兼容性。"""

    def submit_maneuver(
        self,
        playbook_id: str,
        *,
        body_forward_mps: float = 0.0,
        body_lateral_mps: float = 0.0,
        yaw_rate_rps: float = 0.0,
        duration_s: float = 0.0,
        reverse: bool = False,
    ) -> dict:
        return {
            "accepted": True,
            "playbook_id": playbook_id,
            "body_forward_mps": body_forward_mps,
            "body_lateral_mps": body_lateral_mps,
            "yaw_rate_rps": yaw_rate_rps,
            "duration_s": duration_s,
            "reverse": reverse,
        }


class CommonsenseContractsAndPromptsTest(unittest.TestCase):
    """核验能力声明、执行器协议向后兼容性、上下文默认字段与可选提示词片段。"""

    def test_tool_capabilities_and_actuator_protocols(self) -> None:
        self.assertIn("ocr", capabilities_for("inspect_signage"))
        self.assertIn("commonsense", capabilities_for("inspect_signage"))
        self.assertIn("recheck", capabilities_for("query_memory_schema"))
        self.assertIn("commonsense", capabilities_for("ask_human"))

        wp = WaypointActuator(lambda goal: {"goal": list(goal)})
        self.assertIsInstance(wp, LocomotionActuatorPort)
        self.assertNotIsInstance(wp, PlaybookActuatorPort)
        self.assertIsInstance(_FakePlaybookActuator(), PlaybookActuatorPort)

    def test_prompts_backward_compatible_and_opt_in_guidance(self) -> None:
        default_prompt = build_agent_system_prompt(enable_pixel_goal=False)
        self.assertEqual(default_prompt, AGENT_RUNTIME_SYSTEM_PROMPT)
        self.assertNotIn(COMMONSENSE_INFO_SEEKING_GUIDANCE, default_prompt)
        self.assertNotIn(COMMONSENSE_INFO_SEEKING_GUIDANCE, build_agent_system_prompt())

        opt_in_prompt = build_agent_system_prompt(include_commonsense_guidance=True)
        self.assertIn(COMMONSENSE_INFO_SEEKING_GUIDANCE, opt_in_prompt)
        self.assertIn("inspect_signage", COMMONSENSE_INFO_SEEKING_GUIDANCE)
        self.assertIn("query_memory_schema", COMMONSENSE_INFO_SEEKING_GUIDANCE)
        self.assertIn("ask_human", COMMONSENSE_INFO_SEEKING_GUIDANCE)

    def test_builder_preserves_default_tool_list_when_hooks_absent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            world = InMemoryWorld(Path(td))
            ctx_plain = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "chair",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
            )
            self.assertIs(ctx_plain.world, world)
            self.assertEqual(ctx_plain.max_external_queries, 3)
            self.assertEqual(ctx_plain.external_queries_used, 0)

            mem_names = [sp.name for sp, _ in build_world_memory_tools(ctx_plain)]
            self.assertEqual(mem_names, ["inspect_vision", "query_world", "get_evidence", "update_belief"])

            default_names = [
                sp.name
                for sp, _ in build_agent_tools(
                    daemon=world,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                )
            ]
            for extra in ("inspect_signage", "query_memory_schema", "ask_human"):
                self.assertNotIn(extra, default_names)

            hooked_names = [
                sp.name
                for sp, _ in build_agent_tools(
                    daemon=world,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                    ocr_backend=_FakeOcrBackend(),
                )
            ]
            for extra in ("inspect_signage", "query_memory_schema", "ask_human"):
                self.assertIn(extra, hooked_names)

    def test_format_playbook_catalog_prompt_contains_all_defaults(self) -> None:
        text = format_playbook_catalog_prompt()
        self.assertIn("TACTICAL PLAYBOOK CATALOG", text)
        for pid in DEFAULT_TACTICAL_PLAYBOOKS:
            self.assertIn(pid, text)


class CommonsenseToolsBehaviorTest(unittest.TestCase):
    """核验 inspect_signage、query_memory_schema 与 ask_human 的核心逻辑、回退与字节上限。"""

    def test_inspect_signage_offline_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            world = InMemoryWorld(Path(td))
            ctx_no_ocr = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "lobby",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
            )
            tools_no_ocr = {sp.name: fn for sp, fn in build_commonsense_tools(ctx_no_ocr)}
            res_unavail = tools_no_ocr["inspect_signage"](ToolCall("t1", "inspect_signage", {}))
            self.assertFalse(res_unavail.is_error)
            self.assertFalse(res_unavail.payload["ok"])
            self.assertEqual(res_unavail.payload["reason"], "ocr_unavailable")

            # 有 OCR 但无可用 RGB 图像时应干净返回 no_rgb_image
            ocr = _FakeOcrBackend("1F Lobby\n2F Lab B201")
            recorded: list[MemoryAnchorRecord] = []
            ctx_ocr = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "lab",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
                ocr_backend=ocr,
                record_anchor_fn=recorded.append,
            )
            tools_ocr = {sp.name: fn for sp, fn in build_commonsense_tools(ctx_ocr)}
            res_no_img = tools_ocr["inspect_signage"](ToolCall("t2", "inspect_signage", {}))
            self.assertFalse(res_no_img.payload["ok"])
            self.assertEqual(res_no_img.payload["reason"], "no_rgb_image")

            # 写入房间拓扑与可视化帧路径后，应成功提取文字并写入 MemoryAnchorRecord
            world.memory.graph.floors["2F"] = FloorNode("2F", 1, 3.0, 2.8, 3.2, ["kf_0001"])
            world.memory.graph.rooms["Z1"] = RoomNode(
                room_id="Z1",
                floor_id="2F",
                alias="corridor",
                anchor_keyframe_ids=["kf_0001"],
                representative_rgb_paths=[],
                centroid_xyz=[0.0, 0.0, 0.0],
                bounds_min_xyz=[-1.0, -1.0, 0.0],
                bounds_max_xyz=[1.0, 1.0, 2.5],
                clearance_m=1.2,
            )
            vis_img = world.frames_dir / "sign.png"
            vis_img.write_bytes(b"PNG")
            world.current_vis_rgb_path = vis_img

            res_ok = tools_ocr["inspect_signage"](
                ToolCall(
                    "t3",
                    "inspect_signage",
                    {"anchor_kind": "directory", "box_xyxy": [1, 2, 50, 60], "label": "floor_board"},
                )
            )
            self.assertFalse(res_ok.is_error)
            self.assertTrue(res_ok.payload["ok"])
            self.assertEqual(res_ok.payload["anchor_kind"], "directory")
            self.assertEqual(res_ok.payload["lines"], ["1F Lobby", "2F Lab B201"])
            self.assertEqual(res_ok.payload["room_id"], "Z1")
            self.assertEqual(res_ok.payload["floor_id"], "2F")
            self.assertTrue(res_ok.payload["persisted"])
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0].anchor_id, res_ok.payload["anchor_id"])
            self.assertEqual(recorded[0].ocr_text, "1F Lobby\n2F Lab B201")
            self.assertEqual(len(res_ok.images), 1)

            # 非法参数返回 is_error=True
            res_bad = tools_ocr["inspect_signage"](
                ToolCall("t4", "inspect_signage", {"anchor_kind": "invalid"})
            )
            self.assertTrue(res_bad.is_error)

            # OCR 抛出异常时安全回退
            ctx_err = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "lab",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
                ocr_backend=_FakeOcrBackend(error=RuntimeError("ocr crash")),
            )
            tools_err = {sp.name: fn for sp, fn in build_commonsense_tools(ctx_err)}
            res_err = tools_err["inspect_signage"](ToolCall("t5", "inspect_signage", {}))
            self.assertFalse(res_err.is_error)
            self.assertFalse(res_err.payload["ok"])
            self.assertEqual(res_err.payload["reason"], "ocr_failed")

    def test_query_memory_schema_fallback_hook_and_byte_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            world = InMemoryWorld(Path(td))
            world.memory.graph.floors["1F"] = FloorNode("1F", 0, 0.0, -0.2, 0.2, ["kf_0001"])
            world.memory.graph.rooms["R_lobby"] = RoomNode(
                room_id="R_lobby",
                floor_id="1F",
                alias="main lobby",
                anchor_keyframe_ids=["kf_0001"],
                representative_rgb_paths=[],
                centroid_xyz=[1.0, 0.0, 0.0],
                bounds_min_xyz=[-1.0, -1.0, 0.0],
                bounds_max_xyz=[3.0, 2.0, 2.5],
                clearance_m=1.2,
            )
            world.memory.add_object(
                "obj_sofa", "sofa", "kf_0001", [1.5, 0.2, 0.4], room_id="R_lobby", producer="sam3_depth_grounded"
            )
            world.memory.add_object(
                "obj_stale", "sofa", "kf_0001", [2.5, 0.2, 0.4], room_id="R_lobby", producer="sam3_depth_grounded"
            )
            world.memory.object_metadata("obj_stale").stale = True

            ctx_fb = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "sofa",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
            )
            q_handler = next(fn for sp, fn in build_commonsense_tools(ctx_fb) if sp.name == "query_memory_schema")
            res_fb = q_handler(
                ToolCall(
                    "q1",
                    "query_memory_schema",
                    {"anchor_kind": "object", "floor_id": "1F", "text_query": "sofa", "top_k": 5},
                )
            )
            self.assertTrue(res_fb.payload["ok"])
            self.assertEqual(res_fb.payload["source"], "scene_graph_fallback")
            matched_ids = [m["anchor_id"] for m in res_fb.payload["matches"]]
            self.assertEqual(matched_ids, ["obj_sofa"])
            self.assertEqual([r["id"] for r in res_fb.payload["rooms"]], ["R_lobby"])

            # 超大 anchor_query_fn 结果必须被硬裁剪至 <= 5600 字节
            huge_records = [
                MemoryAnchorRecord(
                    anchor_id=f"anc_{i}",
                    anchor_kind="signage",
                    room_id="R_lobby",
                    floor_id="1F",
                    label=f"sign_{i}",
                    world_center_xyz=(1.0, float(i), 1.5),
                    world_extent_xyz=(0.2, 0.2, 0.2),
                    best_keyframe_id="kf_0001",
                    embedding=tuple([0.01] * 256),
                    ocr_text="X" * 600,
                )
                for i in range(25)
            ]
            ctx_hook = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "sign",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
                anchor_query_fn=lambda **kw: [r.to_dict() for r in huge_records],
            )
            q_hook = next(fn for sp, fn in build_commonsense_tools(ctx_hook) if sp.name == "query_memory_schema")
            res_hook = q_hook(ToolCall("q2", "query_memory_schema", {"top_k": 25}))
            encoded_bytes = len(
                json.dumps(res_hook.payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            )
            self.assertLessEqual(encoded_bytes, 5600)
            self.assertTrue(res_hook.payload["truncated"])

    def test_ask_human_budget_offline_and_exception_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            world = InMemoryWorld(Path(td))
            ctx_off = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "chair",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
                max_external_queries=2,
            )
            ask_off = next(fn for sp, fn in build_commonsense_tools(ctx_off) if sp.name == "ask_human")
            res_off = ask_off(ToolCall("a0", "ask_human", {"question": "电梯在哪？"}))
            self.assertFalse(res_off.is_error)
            self.assertFalse(res_off.payload["ok"])
            self.assertEqual(res_off.payload["reason"], "external_query_unavailable")
            self.assertEqual(res_off.payload["queries_used"], 0)
            self.assertEqual(res_off.payload["queries_remaining"], 2)

            port = _FakeExternalQueryPort(answer="从大厅左转进电梯厅")
            ctx_ok = MemoryToolContext(
                daemon=world,
                active_target_getter=lambda: "chair",
                out_root=Path(td).resolve(),
                frames_dir=world.frames_dir.resolve(),
                external_query_port=port,
                max_external_queries=2,
            )
            ask_ok = next(fn for sp, fn in build_commonsense_tools(ctx_ok) if sp.name == "ask_human")
            r1 = ask_ok(ToolCall("a1", "ask_human", {"question": "电梯在哪？", "context_hint": "我在1F大厅", "timeout_s": 3.0}))
            self.assertTrue(r1.payload["ok"])
            self.assertEqual(r1.payload["answer"], "从大厅左转进电梯厅")
            self.assertEqual(r1.payload["queries_used"], 1)
            self.assertEqual(r1.payload["queries_remaining"], 1)

            # 即使外部调用抛异常也必须扣减预算并安全回退
            port.error = TimeoutError("timeout")
            r2 = ask_ok(ToolCall("a2", "ask_human", {"question": "二楼怎么走？"}))
            self.assertFalse(r2.is_error)
            self.assertFalse(r2.payload["ok"])
            self.assertEqual(r2.payload["queries_used"], 2)
            self.assertEqual(r2.payload["queries_remaining"], 0)
            self.assertIn("TimeoutError", r2.payload["reason"])

            # 超出预算后不再调用端口
            port.error = None
            r3 = ask_ok(ToolCall("a3", "ask_human", {"question": "第三次询问"}))
            self.assertFalse(r3.payload["ok"])
            self.assertEqual(r3.payload["reason"], "external_query_budget_exhausted")
            self.assertEqual(len(port.calls), 2)


class DynamicVlnEvalSuiteTest(unittest.TestCase):
    """核验 DynamicVlnBenchmarkSpec 协议兼容性及 4 个动态 VLN 评测场景输出。"""

    def test_benchmark_spec_contract_and_json_episodes(self) -> None:
        spec = DynamicVlnBenchmarkSpec()
        self.assertIsInstance(spec, BenchmarkSpec)
        eps = spec.load_episodes("builtin")
        self.assertEqual(len(eps), 4)
        frag = spec.prompt_fragment(eps[0], max_steps=120)
        self.assertEqual(frag.max_steps, 120)
        self.assertIn("YIELD_LEFT", frag.playbook_catalog)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "episodes.json"
            src.write_text(
                json.dumps(
                    {
                        "episodes": [
                            {
                                "episode_id": "custom_1",
                                "scenario_id": "pedestrian_crossing_reflex",
                                "scene_id": "corridor_a",
                                "instruction": "Avoid pedestrian",
                                "target_category": "desk",
                                "max_steps": 80,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loaded = spec.load_episodes(src)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].episode_id, "custom_1")

    def test_full_4_scenario_dynamic_vln_eval_suite(self) -> None:
        report = run_dynamic_vln_eval_suite()
        self.assertEqual(report["schema"], "embodied_navigation.dynamic_vln_eval.v1")
        # 确认整个评测报告可直接 JSON 序列化
        json.dumps(report, ensure_ascii=False)

        sc = report["scenarios"]
        s1 = sc["pedestrian_crossing_reflex"]
        self.assertTrue(s1["arrived"])
        self.assertEqual(s1["dynamic_collisions"], 0)
        self.assertGreaterEqual(s1["playbook_triggers"], 1)
        self.assertTrue(any(p in ("YIELD_LEFT", "HOLD_WAIT") for p in s1["triggered_playbooks"]))
        self.assertAlmostEqual(s1["layer0_probe_hz"], 20.0, places=2)

        s2 = sc["lobby_directory_ocr_recall"]
        self.assertTrue(s2["ocr_ok"])
        self.assertTrue(s2["persisted"])
        self.assertTrue(s2["recalled_anchor"])
        self.assertTrue(s2["recalled_room"])
        self.assertEqual(s2["tp"], 2)

        s3 = sc["async_jitter_stale_drop"]
        self.assertTrue(s3["monotone_epoch_seq_ok"])
        self.assertGreater(s3["stale_dropped"], 0)
        self.assertGreater(s3["stale_drop_rate"], 0.0)
        self.assertGreater(s3["layer1_effective_hz"], 1.5)
        self.assertGreater(s3["decision_age_p50_ms"], 0.0)
        self.assertGreaterEqual(s3["decision_age_p95_ms"], s3["decision_age_p50_ms"])
        self.assertGreater(s3["max_output_gap_ms"], 0.0)

        s4 = sc["dynamic_quarantine_static_recall"]
        self.assertEqual(s4["dynamic_quarantine_leaks"], 0)
        self.assertEqual(s4["f1"], 1.0)

        metrics = DynamicVlnEvalMetrics(**report["metrics"])
        self.assertEqual(metrics.dynamic_quarantine_leak_count, 0)
        self.assertEqual(metrics.dynamic_collision_count, 0)
        self.assertEqual(metrics.http_429_count, 0)
        self.assertEqual(metrics.vln_sr, 1.0)
        self.assertGreater(metrics.vln_spl, 0.85)
        self.assertEqual(metrics.memory_recall_f1, 1.0)
        self.assertGreaterEqual(metrics.playbook_trigger_count, 1)
        self.assertGreater(metrics.stale_drop_rate, 0.0)
        self.assertAlmostEqual(metrics.layer0_probe_hz, 20.0, places=2)


if __name__ == "__main__":
    unittest.main()
