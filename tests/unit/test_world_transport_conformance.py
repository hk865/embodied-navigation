"""以同一组端口检验内存世界、真实邮箱、相机观测和工具能力。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from embodied_navigation.agent.adapters import DynaNavAdapter, HabitatWorldDaemon
from embodied_navigation.agent.contracts import (
    EpisodeHostPort, LocomotionActuatorPort, RegisteredTool, SensorPerceptionPort,
    SpatialMemoryPort, ToolRegistry, VisionProvider, WaypointActuator,
)
from embodied_navigation.agent.runtime import ToolCall, ToolResult, ToolSpec
from embodied_navigation.agent.tools.embodied_tools.builder import build_agent_tools
from world_transport_fixtures import InMemoryFake


class WorldTransportConformance(unittest.TestCase):
    def _temp_dir(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return Path(td.name)

    def test_fake_and_mailbox_expose_same_waypoint_units(self):
        fake = InMemoryFake()
        root = self._temp_dir()
        adapter = DynaNavAdapter(root)
        self.addCleanup(adapter.close)
        adapter.mailbox.mkdir()
        for endpoint in (fake, adapter):
            self.assertIsInstance(endpoint, SensorPerceptionPort)
            self.assertIsInstance(endpoint, LocomotionActuatorPort)
            self.assertIsInstance(endpoint, EpisodeHostPort)
        self.assertIsInstance(fake.memory, SpatialMemoryPort)
        goal = [1.25, -0.75, 0.1]
        self.assertEqual(WaypointActuator(fake.submit_goto).submit_goto(goal)["goal_xyz_m"], goal)
        receipt = adapter.submit_goto(goal)
        self.assertEqual(receipt["goal_xyz_m"], goal)
        self.assertEqual(fake.goals, [tuple(goal)])

    def test_camera_world_uses_injected_vision_and_shared_tools(self):
        root = self._temp_dir()
        fake = InMemoryFake()
        world = HabitatWorldDaemon(sim=fake.sim, output_dir=root, vision_client=fake)
        self.assertIsInstance(fake, VisionProvider)
        self.assertIsInstance(world, SensorPerceptionPort)
        obs = world.read_observation()
        self.assertTrue(np.array_equal(obs["color_sensor"], fake.read_observation()["color_sensor"]))
        obs["color_sensor"][:] = 0
        self.assertTrue(fake.read_observation()["color_sensor"].any())
        world.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
        self.assertGreater(fake.calls["embed_image"], 0)
        self.assertGreater(fake.calls["segment_text"], 0)
        tools = {s.name: fn for s, fn in build_agent_tools(
            daemon=world, active_target_getter=lambda: "chair",
            step_goal_fn=fake.submit_goto, step_primitives_fn=lambda action, n: {},
        )}
        history = tools["get_evidence"](ToolCall("one", "get_evidence", {"keyframe_id": world.current_kf_id}))
        self.assertFalse(history.is_error)
        self.assertTrue(history.images[0].path.is_file())

    def test_landmark_uses_only_world_frame_contract(self):
        fake = InMemoryFake(self._temp_dir())
        fake.vision_has_seg = False
        tools = dict((spec.name, handler) for spec, handler in build_agent_tools(
            daemon=fake, active_target_getter=lambda: "lamp", step_goal_fn=fake.submit_goto,
            step_primitives_fn=lambda action, count: {},
        ))
        result = tools["observe_landmark"](ToolCall("seen", "observe_landmark", {"label": "lamp"}))
        self.assertTrue(result.payload["grounded"])
        self.assertEqual(result.payload["keyframe_id"], fake.current_kf_id)
        self.assertAlmostEqual(result.payload["surface_dist_m"], 2.0)
        meta = fake.memory.object_metadata(result.payload["object_id"])
        self.assertEqual(meta.range_source, "fake_depth_raycast")
        self.assertEqual(meta.evidence_frame, "fake_world")

    def test_custom_plugin_independent_of_builtin_tool_names(self):
        spec = ToolSpec("look_again", "采集另一张图像", {})
        def handle(call):
            return ToolResult(call.call_id, call.name, {"ok": True})
        plugin = RegisteredTool(spec, handle, frozenset({"inspect", "verify"}))
        registry = ToolRegistry([plugin])
        registered, = registry
        self.assertEqual(registered.capabilities, frozenset({"inspect", "verify"}))
        spec_and_fn, = registry.pairs()
        self.assertEqual(spec_and_fn[0].name, "look_again")
        self.assertEqual(spec_and_fn[1](ToolCall("one", "look_again", {})).payload, {"ok": True})
