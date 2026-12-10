"""校验 DynaNav 的默认工具契约以及共享空间记忆和停前策略接线。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from embodied_navigation.agent.adapters import DynaNavAdapter
from embodied_navigation.agent.contracts import MemoryWorldPort
from embodied_navigation.agent.runtime import FinishCheckResult, ToolCall
from embodied_navigation.agent.tools.stop_pipeline import BoundStopPolicy, StrictPolicy
from world_transport_fixtures import InMemoryFake


class DynaNavWorldContracts(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.run_dir = Path(td.name)

    def test_legacy_tool_order_and_query(self):
        adapter = DynaNavAdapter(self.run_dir)
        self.addCleanup(adapter.close)
        tools = {s.name: fn for s, fn in adapter.build_tools()}
        self.assertEqual(list(tools), ["navigate_to", "scan_surroundings", "maneuver", "query_world", "finish_task"])
        summary = tools["query_world"](ToolCall("read", "query_world", {}))
        self.assertEqual(summary.payload["action_epoch"], 0)
        self.assertIn("arbiter_metrics", summary.payload)

    def test_shared_evidence_and_bound_stop_policy(self):
        run = self.run_dir
        world = InMemoryFake(run)
        self.assertIsInstance(world, MemoryWorldPort)
        image = run / "keyframe.png"
        image.touch()
        world.memory.graph.add_keyframe("kf", np.eye(4), rgb_path=str(image))
        gate = Mock()
        gate._strict_call.return_value = FinishCheckResult(False, "insufficient_evidence")
        policy = BoundStopPolicy(StrictPolicy(), gate)
        adapter = DynaNavAdapter(run, memory_world=world, stop_policy=policy)
        self.addCleanup(adapter.close)
        tools = {s.name: fn for s, fn in adapter.build_tools()}
        evidence = tools["get_evidence"](ToolCall("ev", "get_evidence", {"keyframe_id": "kf"}))
        self.assertEqual(evidence.images[0].path, image)
        self.assertEqual(evidence.payload["pose_xyz"], [0, 0, 0])
        self.assertIs(adapter.memory_store, world.memory)
        runtime, _ = adapter.build_runtime(chat_client=Mock(), initial_task_prompt="寻找椅子")
        stop = ToolCall("stop", "finish_task", {})
        self.assertEqual(runtime.before_finish_hook(stop), FinishCheckResult(False, "insufficient_evidence"))
        gate._strict_call.assert_called_once_with(stop)
