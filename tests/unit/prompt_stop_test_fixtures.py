"""Prompt 停止契约测试共用的仿真替身、内容展平与检测构造辅助。"""

from __future__ import annotations

import types
from unittest import mock

import numpy as np
from embodied_navigation.perception.vision_tools import GroundedDetection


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


_DummySimForSubtaskSwitch = DummySimForSubtaskSwitch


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
