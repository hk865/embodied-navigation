"""自主停靠与跨子任务记忆测试共用的仿真替身。"""

from __future__ import annotations

import types
from unittest import mock

import numpy as np


class DummySimForSubtaskSwitch:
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
