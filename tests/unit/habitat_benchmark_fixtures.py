"""无渲染基准场景、对话客户端与官方回执夹具。"""

from __future__ import annotations

import threading
import numpy as np

from embodied_navigation.agent.adapters import OfficialEpisodeSpec, OfficialGoalObject, OfficialSubtaskGoal
from embodied_navigation.common.llm_config import LlmClientConfig


class _DummyAgentState:
    def __init__(self, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        self.position = np.asarray(pos, dtype=np.float32)
        self.rotation = np.asarray(rot, dtype=np.float32)


class _DummyAgent:
    def __init__(self) -> None:
        self._state = _DummyAgentState()

    def get_state(self) -> _DummyAgentState:
        return _DummyAgentState(self._state.position.copy(), self._state.rotation.copy())

    def set_state(self, state: _DummyAgentState) -> None:
        self._state = _DummyAgentState(state.position.copy(), state.rotation.copy())


class FakeSceneSim:
    def __init__(self) -> None:
        self.agents = [_DummyAgent()]
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeBenchmarkChat:
    def __init__(self) -> None:
        self.config = LlmClientConfig(
            provider="opencode",
            model="deepseek-v4.1-flash",
            base_url="http://127.0.0.1:9999/v1",
            api_key="dummy",
            timeout_s=10.0,
        )
        self.fallback_configs = ()
        self.model = "deepseek-v4.1-flash"
        self.circuit_open_s = 120.0
        self.sem: threading.Semaphore | None = None

    def with_concurrency_semaphore(self, sem: threading.Semaphore | None) -> "FakeBenchmarkChat":
        c = FakeBenchmarkChat()
        c.sem = sem
        return c

    def clone_for_session(self, *, session_id: str | None = None) -> "FakeBenchmarkChat":
        c = FakeBenchmarkChat()
        c.sem = self.sem
        return c


def make_episode(
    *,
    benchmark: str,
    scene_id: str,
    scene_code: str,
    episode_id: str,
    stop_radius_m: float = 1.0,
) -> OfficialEpisodeSpec:
    goal = OfficialGoalObject(
        object_id="chair_1",
        category="chair",
        position_hab=(1.0, 0.0, 0.0),
        view_points_hab=((0.2, 0.0, 0.0),),
    )
    subtask = OfficialSubtaskGoal(
        subtask_index=0,
        subtask_id=f"{scene_code}__{episode_id}__sub0",
        target_category="chair",
        goal_type="object",
        instruction="Find chair",
        goals=(goal,),
        stop_radius_m=stop_radius_m,
        max_primitive_steps=500,
    )
    return OfficialEpisodeSpec(
        benchmark=benchmark,
        episode_id=episode_id,
        scene_id=scene_id,
        scene_code=scene_code,
        scene_dataset_config="cfg.json",
        start_position_hab=(0.0, 0.0, 0.0),
        start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
        subtasks=(subtask,),
        info={"scene_split": "val_unseen"},
    )


def fake_subtask_report(st_id: str, target_label: str) -> dict:
    return {
        "subtask_id": st_id,
        "target_label": target_label,
        "target_category": target_label,
        "status": "ok",
        "stop_called": True,
        "termination_reason": "subtask_stop",
        "steps_used": 2,
        "primitives_used": 4,
        "traveled_m": 1.0,
        "optimal_geodesic_m": 1.0,
        "end_gt_euc_m": 0.1,
        "end_gt_geo_m": 0.1,
        "min_gt_euc_m": 0.1,
        "min_gt_geo_m": 0.1,
        "first_stop_attempted": True,
        "first_stop_gt_euc_m": 0.1,
        "first_stop_gt_geo_m": 0.1,
        "first_stop_traveled_m": 1.0,
        "first_stop_status": "ok",
        "false_stops": 0,
        "end_radius_flags": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "first_stop_radius_flags": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "reached_by_radius": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "first_stop_reached_by_radius": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "observed_ingest_view_names": ["front", "left", "back", "right"],
        "missing_ingest_view_names": [],
        "incomplete_surround_frames": 0,
    }
