"""验证自主停靠、工具提醒和正式首停的计分边界。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.agent import AdvisoryFinishHook, ObjectNavFinishVerifier
from embodied_navigation.agent.adapters.habitat_official_episodes_data import normalize_stop_gate_mode
from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    load_rgb_array, resolve_localized_reference_crop, save_localized_reference_crop,
)
from embodied_navigation.agent.prompts.embodied_prompts import build_agent_system_prompt, build_subtask_prompt
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall, ToolResult, default_after_tool_hook
from embodied_navigation.agent.tools import build_agent_tools
from embodied_navigation.agent.tools.embodied_tools.advisories import build_reminders
from embodied_navigation.perception.vision_tools import GroundedDetection
from embodied_navigation.planning.exploration.habitat import HabitatObjectGT, HabitatSubtaskSpec

from agent_tool_contracts_fixtures import InMemoryWorld
from prompt_stop_test_fixtures import DummySimForSubtaskSwitch


class AdvisoryFinishTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.world = InMemoryWorld(self.root)

    def detection(self, distance=4.0, score=0.2):
        return GroundedDetection(
            det_id="V1", label="refrigerator", score=score, box_xyxy=(0, 0, 8, 8),
            local_xyz=(distance, 0, 0), extent_xyz_m=(0.4, 0.4, 0.5),
            surface_distance_m=distance, planar_depth_m=distance, bearing_deg=0,
            valid_pixels=64, candidate_scores={"refrigerator": score, "kitchen cabinet": 0.89},
        )

    def test_unconditional_finish_records_each_attempt_without_truth_access(self):
        self.assertIs(ObjectNavFinishVerifier, AdvisoryFinishHook)
        self.world.current_detections = [self.detection()]
        memory = self.world.memory
        node = memory.add_object("fridge", "refrigerator", "kf_0001", [4, 0, 0], producer="sam3")
        memory.update_object_belief(node.object_id, status="refuted")
        self.world.latest_disambiguated_kf = self.world.current_kf_id
        self.world.latest_disambiguated_object_id = node.object_id
        self.world.latest_disambiguated_det_id = "V1"
        revision = memory.map_revision
        reads = []

        class InstrumentedSim:
            def __getattr__(self, name):
                reads.append(name)
                raise AssertionError(name)

        self.world.sim = InstrumentedSim()
        for mode in ("strict", "soft_confirm", "advisory"):
            with self.subTest(mode=mode):
                formal, diagnostic = Mock(), Mock()
                hook = AdvisoryFinishHook(
                    self.world, "refrigerator", stop_gate_mode=mode, stop_advances_subtask=True,
                    pre_stop_sensor_gate=True, on_attempt_cb=formal, on_gate_attempt_cb=diagnostic,
                )
                for index, args in enumerate(({}, {"target_label": "chair"}, {"object_id": "fridge"}), 1):
                    res = hook(ToolCall(str(index), "finish_task", args))
                    self.assertTrue(res.allowed)
                    self.assertEqual(res.reason, "subtask_stop")
                    self.assertEqual(res.metadata["attempt_index"], index)
                    self.assertEqual(res.metadata["stop_decision"], "accept")
                    self.assertEqual(res.metadata["gate_state"], "accepted")
                    self.assertTrue(res.metadata["advisory_only"])
                    self.assertTrue(res.metadata["advisories"])
                    self.assertAlmostEqual(res.metadata["distances"]["base_to_surface_m"], 4)
                    self.assertEqual(hook.gate_attempt_records[-1]["attempt_index"], index)
                    formal.assert_called_with(res)
                    diagnostic.assert_called_with(res)
                self.assertEqual(res.metadata["resolved_object_id"], "fridge")
                self.assertTrue(any("反证" in s for s in res.metadata["advisories"]))
                self.assertEqual(formal.call_count, 3)
                self.assertEqual(diagnostic.call_count, 3)
                self.assertEqual((hook.pre_stop_rejects, hook.front_evidence_rejects), (0, 0))
                self.assertEqual(memory.map_revision, revision)
        self.assertEqual(reads, [])

    def test_missing_pose_and_broken_measurement_still_finish(self):
        hook = ObjectNavFinishVerifier(self.world, "refrigerator")
        self.world.agent_pose = lambda: (None, None, None)
        result = hook(ToolCall("empty", "finish_task", {"target_id": "M99"}))
        self.assertTrue(result.allowed)
        self.assertEqual(result.reason, "arrived")
        self.assertEqual(result.metadata["distances"], {})
        self.world.agent_pose = Mock(side_effect=RuntimeError("位姿暂不可用"))
        hook.reset_for_subtask("chair")
        result = hook(ToolCall("fault", "finish_task", {}))
        self.assertTrue(result.allowed)
        self.assertEqual(result.metadata["attempt_index"], 1)
        self.assertEqual(result.metadata["distances"], {})

    def test_reminders_from_registered_tools(self):
        self.world.stop_radius_m = 0.9
        self.world.run_contrastive_vision = lambda *args, **kwargs: ([self.detection()], None)
        self.world.memory.add_object("fridge", "refrigerator", "kf_0001", [0.7, 0, 0], producer="sam3")
        tools = build_agent_tools(
            daemon=self.world, active_target_getter=lambda: "refrigerator", prior_object_ids={"fridge"},
            step_goal_fn=lambda goal: {"status": "completed", "traveled_m": 0.0},
            step_primitives_fn=lambda motion, count: {"status": "completed", "primitives": count},
        )
        handlers = {spec.name: handler for spec, handler in tools}
        inputs = {"inspect_vision": {}, "navigate_to": {"object_id": "fridge"},
                  "goto_pixel": {"pixel_xy": [30, 20], "view": "front"},
                  "maneuver": {"motion": "turn_left", "steps": 1}}
        for name, args in inputs.items():
            with self.subTest(tool=name):
                call = ToolCall(name, name, args)
                result = handlers[name](call)
                self.assertFalse(result.is_error)
                notes = result.payload["reminders"]
                self.assertLessEqual(len(notes), 3)
                text = " ".join(notes)
                if name == "inspect_vision":
                    self.assertIn("kitchen cabinet(0.89)", text)
                    self.assertIn("4.00m", text)
                    self.assertIn("0.90m", text)
                else:
                    self.assertIn(">0.25m", text)
                    self.assertIn("上一子任务", text)
                enlarged = ToolResult(name, name, {**result.payload, "extra": '"图片' * 5000})
                bounded = default_after_tool_hook(6000)(call, enlarged).payload
                self.assertEqual(bounded["reminders"], notes)
                self.assertLessEqual(len(json.dumps(bounded, ensure_ascii=False, separators=(",", ":"))), 6000)
        self.world.run_contrastive_vision = lambda *args, **kwargs: ([], None)
        self.assertNotIn("reminders", handlers["inspect_vision"](ToolCall("empty", "inspect_vision", {})).payload)

    def test_reference_crop_preserves_mask_and_avoids_ambiguous_reference(self):
        rgb = np.full((8, 8, 3), 145, dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=bool)
        mask[1:6, 2:5] = True
        mask[3, 3] = False
        detection = SimpleNamespace(label="chair", score=0.9, mask=mask)
        segment = Mock(return_value=[detection])
        daemon = SimpleNamespace(vision_client=SimpleNamespace(segment_text=segment))
        pixels, located = resolve_localized_reference_crop(rgb, daemon=daemon, target_category="chair")
        np.testing.assert_array_equal(located, mask)
        np.testing.assert_array_equal(pixels, rgb[mask])
        path = save_localized_reference_crop(rgb, located, self.root / "reference.png")
        saved = load_rgb_array(path)
        self.assertEqual(saved.shape, (5, 3, 3))
        self.assertTrue((saved[2, 1] == 0).all())
        self.assertTrue((saved[0, 0] == 145).all())
        segment.return_value = [detection, detection]
        self.assertIsNone(resolve_localized_reference_crop(rgb, daemon=daemon, target_category="chair"))

    def test_navigation_interval_and_target_identity(self):
        for tool in ("maneuver", "goto_pixel", "navigate_to"):
            for distance, expected in ((0.24, False), (0.25, False), (0.251, True), (1.0, True), (1.01, False)):
                with self.subTest(tool=tool, distance=distance):
                    candidate = {"object_id": "a", "label": "chair", "anchor_distance_m": distance}
                    payload = {"candidates": [dict(candidate, label="bed", object_id="b"), candidate]}
                    self.assertEqual(bool(build_reminders(tool, "chair", payload)), expected)
                    self.assertEqual(build_reminders(tool, "sofa", payload), [])
        self.assertEqual(build_reminders("inspect_vision", "chair", {"detections": [None, {}]}), [])

    def test_prompts_and_historical_modes(self):
        for mode in ("strict", "soft_confirm", "advisory"):
            self.assertEqual(normalize_stop_gate_mode(mode), "advisory")
            prompts = [
                build_agent_system_prompt(stop_gate_mode=mode),
                build_subtask_prompt(subtask_index=2, total_subtasks=2, target_category="chair",
                                     instruction="Find chair", stop_radius_m=0.9, max_primitive_steps=40,
                                     is_transition=True, requires_fresh_verification=True),
            ]
            for prompt in prompts:
                self.assertIn("immediately ends the current subtask", prompt)
                self.assertIn("reminders", prompt)
                for obsolete in ("confirmation_token", "needs_confirmation", "REVIEW_EVIDENCE_THEN_CONFIRM",
                                 "fresh-verification gate is ACTIVE"):
                    self.assertNotIn(obsolete, prompt)

    def test_runner_finishes_on_first_call_in_legacy_modes(self):
        origin = (0.0, 0.0, 0.0)
        goal = HabitatObjectGT("goal", "chair", origin, origin, (origin,))
        tasks = [HabitatSubtaskSpec(str(i), "chair", "Find chair.") for i in range(2)]
        for mode in ("strict", "soft_confirm"):
            sim = DummySimForSubtaskSwitch()
            chat = Mock(fallback_configs=(), fallback_switches=0, fallback_served_turns=0)
            chat.config.to_safe_dict.return_value = {}
            chat.complete_turn.return_value = AssistantTurn(
                tool_calls=(ToolCall("end", "finish_task", {"object_id": "unknown", "target_label": "boat"}),)
            )
            runner = HabitatAgentRunner(
                scene_dataset_config="dataset", scene_id="scene", output_dir=self.root / mode,
                sim_factory=lambda **kwargs: sim, geodesic_distance=lambda *args: 12.0, chat_client=chat,
                enable_vlm_region_summary=False, pre_stop_sensor_gate=True, stop_gate_mode=mode,
                stop_advances_subtask=True,
            )
            self.assertEqual(runner.stop_gate_mode, "advisory")
            with patch.dict(sys.modules, {"quaternion": SimpleNamespace(from_rotation_vector=lambda _: sim.quat)}):
                report = runner.run_sequential_episode(tasks, start_hab=origin, private_gt_override={"chair": [goal]})
            self.assertEqual(chat.complete_turn.call_count, 2)
            for row in report["subtasks"]:
                self.assertTrue(row["stop_called"])
                self.assertTrue(row["first_stop_attempted"])
                self.assertEqual(row["first_stop_gt_geo_m"], 12.0)
                self.assertEqual(row["first_stop_sr"], 0.0)
                self.assertEqual(row["pre_stop_gate_rejects"], 0)
                self.assertEqual(row["front_evidence_gate_rejects"], 0)
                self.assertFalse(row["stop_gate_replan_exhausted"])
                self.assertTrue(row["advisories"])
