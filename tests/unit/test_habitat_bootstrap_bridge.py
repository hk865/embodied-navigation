"""验证 Habitat 无特权冷启动桥接：离散时钟推进、地面可见标定与 VerifiedMap 切片自动绑定。"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import make_sensor_episode
from embodied_navigation.agent.adapters.habitat_runner.stepping import (
    SensorEpisodeStepper,
    VerifiedMapSliceProvider,
)
from embodied_navigation.agent.adapters.habitat_unprivileged import SensorWorldDaemon
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall
from embodied_navigation.localization_mapping.rgbd_odometry import DepthCalibration
from embodied_navigation.localization_mapping.verified_map.lifecycle import LifecycleConfig
from embodied_navigation.planning.exploration.habitat import HabitatObjectGT, HabitatSubtaskSpec
from embodied_navigation.planning.local_trajectory import ActionProfile, DepthSweep


def _render_box_room(
    xy_m: tuple[float, float] | float,
    yaw_rad: float,
    calibration: DepthCalibration,
    shape: tuple[int, int] = (256, 256),
    floor_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """渲染带纹理与室内立柱的盒状 RGB-D，支持平面平移与偏航。"""
    x_m, y_m = (float(xy_m), 0.0) if isinstance(xy_m, (int, float)) else (float(xy_m[0]), float(xy_m[1]))
    h, w = shape
    v, u = np.indices((h, w))
    rays = calibration.camera((h, w)).backproject(u, v, np.ones((h, w)))
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot_z = np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
    mount = np.asarray(calibration.T_body_camera)
    directions = rays @ (rot_z @ mount[:3, :3]).T
    origin = rot_z @ mount[:3, 3] + np.array([x_m, y_m, 0.0])
    lo = np.array([-2.0, -2.0, floor_z])
    hi = np.array([3.0, 2.0, 2.4])
    with np.errstate(divide="ignore"):
        distances = np.where(directions > 0, (hi - origin) / directions, (lo - origin) / directions)
    depth = np.min(distances, axis=2)
    # 室内布置三个远离原点的高程几何柱体，确保全向转动时具备完整三轴配准约束。
    for blo, bhi in (
        (np.array([1.4, 0.6, floor_z]), np.array([2.0, 1.2, 1.5])),
        (np.array([-1.4, -1.2, floor_z]), np.array([-0.8, -0.6, 1.5])),
        (np.array([-1.2, 0.8, floor_z]), np.array([-0.7, 1.4, 1.5])),
    ):
        with np.errstate(divide="ignore"):
            t1 = (blo - origin) / directions
            t2 = (bhi - origin) / directions
            tmin = np.max(np.minimum(t1, t2), axis=2)
            tmax = np.min(np.maximum(t1, t2), axis=2)
        hit_box = tmax >= np.maximum(tmin, 0.05)
        depth = np.where(hit_box & (tmin < depth), tmin, depth)
    depth = depth.astype(np.float32)
    hit = origin + depth[:, :, None] * directions
    rgb = ((np.sin(hit * 9.43) + 1.0) * 127.0).astype(np.uint8)
    return rgb, depth


class _DiscreteBoxSim:
    """模拟离散 Habitat-Sim：step 时 get_world_time 保持静止，按动作更新位姿。"""

    def __init__(
        self,
        calibration: DepthCalibration,
        *,
        floor_z: float = 0.0,
        world_time_s: float = 0.0,
        world_time_step_s: float = 0.0,
        turn_deg: float = 15.0,
        radius_m: float = 0.10,
        shape: tuple[int, int] = (512, 512),
    ) -> None:
        self.calibration = calibration
        self.floor_z = float(floor_z)
        self._world_time_s = float(world_time_s)
        self._world_time_step_s = float(world_time_step_s)
        self._turn_rad = math.radians(turn_deg)
        self._shape = shape
        self.pos_mem = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.yaw_rad = 0.0
        self.actions: list[str] = []
        self._state = SimpleNamespace(
            position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            rotation=SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
        )
        agent = SimpleNamespace(
            get_state=lambda: self._state,
            set_state=self._set_state,
            agent_config=SimpleNamespace(radius=radius_m, sensor_specifications=()),
        )
        self.agents = (agent,)
        self.pathfinder = SimpleNamespace(seed=lambda _s: None)

    def _set_state(self, st) -> None:
        pos = np.asarray(st.position, dtype=np.float64)
        self._state.position = pos.astype(np.float32)
        self.pos_mem = np.array([pos[0], -pos[2], pos[1]], dtype=np.float64)

    def get_world_time(self) -> float:
        return self._world_time_s

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        rgb, depth = _render_box_room(
            (float(self.pos_mem[0]), float(self.pos_mem[1])),
            self.yaw_rad,
            self.calibration,
            shape=self._shape,
            floor_z=self.floor_z,
        )
        return {"color_sensor": rgb, "depth_sensor": depth}

    def step(self, action: str) -> dict[str, np.ndarray]:
        self.actions.append(action)
        if action == "move_forward":
            self.pos_mem[0] += 0.25 * math.cos(self.yaw_rad)
            self.pos_mem[1] += 0.25 * math.sin(self.yaw_rad)
        elif action == "turn_left":
            self.yaw_rad += self._turn_rad
        elif action == "turn_right":
            self.yaw_rad -= self._turn_rad
        self._state.position = np.array(
            [self.pos_mem[0], self.pos_mem[2], -self.pos_mem[1]], dtype=np.float32
        )
        self._world_time_s += self._world_time_step_s
        return self.get_sensor_observations()

    def close(self) -> None:
        return None


class HabitatBootstrapBridgeTests(unittest.TestCase):
    """覆盖冷启动死锁解除的三个核心环节及端到端集成。"""

    def test_floor_visible_unprivileged_preserves_default_and_clears_forward_sweep(self):
        default_cal = DepthCalibration()
        self.assertEqual(default_cal.hfov_deg, 90.0)
        self.assertAlmostEqual(default_cal.T_body_camera[0][3], 0.0)
        self.assertAlmostEqual(default_cal.T_body_camera[2][3], 0.88)

        unpriv_cal = DepthCalibration.floor_visible_unprivileged()
        self.assertEqual(unpriv_cal.hfov_deg, 160.0)
        self.assertAlmostEqual(unpriv_cal.T_body_camera[0][3], -0.25)
        self.assertAlmostEqual(unpriv_cal.T_body_camera[2][3], 0.88)

        end = ActionProfile(radius_m=0.25).transform("move_forward")
        for floor_z in (0.0, -0.107):
            _, default_depth = _render_box_room(0.0, 0.0, default_cal, (512, 512), floor_z=floor_z)
            default_sweep = DepthSweep(
                [(default_depth, default_cal.camera(default_depth.shape), np.asarray(default_cal.T_body_camera))],
                (0.0, 0.0, 0.0),
                0.25,
                1.6,
            )
            self.assertEqual(default_sweep(np.eye(4), end, "move_forward"), "unknown")

            _, unpriv_depth = _render_box_room(0.0, 0.0, unpriv_cal, (512, 512), floor_z=floor_z)
            unpriv_sweep = DepthSweep(
                [(unpriv_depth, unpriv_cal.camera(unpriv_depth.shape), np.asarray(unpriv_cal.T_body_camera))],
                (0.0, 0.0, 0.0),
                0.25,
                1.6,
            )
            self.assertIsNotNone(unpriv_sweep.plane)
            self.assertEqual(unpriv_sweep(np.eye(4), end, "move_forward"), "free")

    def test_make_sensor_episode_advances_discrete_clock_over_verify_span(self):
        cal = DepthCalibration.floor_visible_unprivileged()
        sim = _DiscreteBoxSim(cal, world_time_s=0.0, world_time_step_s=0.0)
        positions: list[np.ndarray] = []
        episode = make_sensor_episode(
            sim,
            cal,
            "front",
            "none",
            positions,
            step_duration_s=0.25,
        )
        episode.reset()
        stamps = [(episode.observation.observed_ns, episode.observation.clock_id)]
        for _ in range(5):
            episode.advance("turn_left", ActionProfile().transform("turn_left"))
            stamps.append((episode.observation.observed_ns, episode.observation.clock_id))

        self.assertEqual(stamps[0], (0, "habitat_discrete_step"))
        self.assertEqual([ns for ns, _ in stamps], [i * 250_000_000 for i in range(6)])
        self.assertTrue(all(cid == "habitat_discrete_step" for _, cid in stamps))
        self.assertGreaterEqual(stamps[-1][0] - stamps[0][0], LifecycleConfig().verify_span_ns)
        self.assertEqual(len(positions), 5)

        # 若仿真器世界时钟本身推进更快，取两者较大值且不回退。
        fast_sim = _DiscreteBoxSim(cal, world_time_s=1.0, world_time_step_s=0.4)
        fast_ep = make_sensor_episode(fast_sim, cal, "front", "none", [], step_duration_s=0.25)
        fast_ep.reset()
        self.assertEqual(fast_ep.observation.observed_ns, 1_000_000_000)
        fast_ep.advance("turn_left", ActionProfile().transform("turn_left"))
        self.assertEqual(fast_ep.observation.observed_ns, 1_400_000_000)

        # step_duration_s=0.0 时保留原生 habitat_sim 时钟语义。
        raw_sim = _DiscreteBoxSim(cal, world_time_s=0.5, world_time_step_s=0.0)
        raw_ep = make_sensor_episode(raw_sim, cal, "front", "none", [], step_duration_s=0.0)
        raw_ep.reset()
        self.assertEqual((raw_ep.observation.observed_ns, raw_ep.observation.clock_id), (500_000_000, "habitat_sim"))

        with self.assertRaises(ValueError):
            make_sensor_episode(sim, cal, "front", "none", [], step_duration_s=-0.1)

    def test_verified_map_slice_provider_bootstraps_and_caches_after_promotion(self):
        cal = DepthCalibration.floor_visible_unprivileged()
        sim = _DiscreteBoxSim(cal, floor_z=-0.05, world_time_s=0.0, world_time_step_s=0.0, turn_deg=15.0)
        episode = make_sensor_episode(sim, cal, "front", "none", [], step_duration_s=0.25)
        episode.reset()
        with tempfile.TemporaryDirectory() as folder:
            daemon = SensorWorldDaemon(episode=episode, output_dir=Path(folder))
            budget = {"primitives_used": 0, "max_prim_budget": 24}
            stepper = SensorEpisodeStepper(daemon, budget, 15.0, "standard")
            self.assertIsInstance(stepper.slice_provider, VerifiedMapSliceProvider)

            # 第 1 步尚未形成已验证地面，允许依赖局部 DepthSweep 安全起步。
            first_move = stepper.step_prims("move_forward", 1)
            self.assertEqual(first_move["primitives"], 1)
            self.assertIsNone(daemon.occ_grid.planner_slice)

            # 扫描并前移进入前方多次观测覆盖区，直到当前立足点出现已验证支撑切片。
            for act in ("turn_left", "turn_left", "turn_right", "turn_right", "turn_left", "turn_right", "move_forward", "turn_left"):
                res = stepper.step_prims(act, 1)
                self.assertEqual(res["primitives"], 1)
            stepper.refresh(revalidate_map=True)

            published = daemon.occ_grid.planner_slice
            self.assertIsNotNone(published)
            self.assertGreater(len(published.nodes), 0)
            self.assertIs(stepper.slice_provider.latest(), published)

            # 已发布规划切片后，原地转向与已验证支撑格内航点均可通过验证通路执行。
            self.assertEqual(stepper.step_prims("turn_right", 1)["primitives"], 1)
            pos = episode.odometry.T_episode_body[:3, 3]
            cur_col = published.columns[published.cell_xy(*pos[:2])]
            nav = stepper.step_goal((float(pos[0]) + 0.05, float(pos[1]), float(cur_col[0].xyz[2])))
            self.assertTrue(nav["reached_goal"], nav)

            # 未验证格外侧仍受阻，不会越界穿过未知区域。
            outside = stepper.step_goal((5.0, 5.0, 0.0))
            self.assertFalse(outside["reached_goal"])

            # reset_world(keep_memory=False) 重建 rgbd_capture 后应平滑重置切片提供者。
            daemon.reset_world(keep_memory=False, keep_occupancy=False)
            self.assertIsNone(stepper.slice_provider.latest())

    def test_runner_sensor_rgbd_discrete_end_to_end_populates_planner_slice(self):
        cal = DepthCalibration.floor_visible_unprivileged()
        sim = _DiscreteBoxSim(cal, floor_z=-0.05, world_time_s=0.0, world_time_step_s=0.0, turn_deg=15.0)
        quat = SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0)
        policy = Mock()
        policy.config.to_safe_dict.return_value = {}
        policy.fallback_switches = policy.fallback_served_turns = 0
        policy.fallback_configs = ()
        policy.complete_turn.side_effect = [
            AssistantTurn(tool_calls=(ToolCall("s1", "maneuver", {"motion": "turn_left", "steps": 2}),)),
            AssistantTurn(tool_calls=(ToolCall("s2", "maneuver", {"motion": "turn_right", "steps": 2}),)),
            AssistantTurn(tool_calls=(ToolCall("s3", "maneuver", {"motion": "forward", "steps": 2}),)),
            AssistantTurn(tool_calls=(ToolCall("s4", "maneuver", {"motion": "turn_left", "steps": 1}),)),
            AssistantTurn(tool_calls=(ToolCall("s5", "maneuver", {"motion": "turn_right", "steps": 1}),)),
            AssistantTurn(tool_calls=(ToolCall("stop", "finish_task", {}),)),
        ]
        target = HabitatObjectGT("obj1", "chair", (0.50, 0.0, 0.0), (0.50, 0.0, 0.0), ((0.50, 0.0, 0.0),))
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            sys.modules, {"quaternion": SimpleNamespace(from_rotation_vector=lambda _v: quat)}
        ):
            runner = HabitatAgentRunner(
                sim_factory=lambda **_: sim,
                geodesic_distance=lambda _sim, a, b: float(math.dist((a[0], a[2]), (b[0], b[2]))),
                scene_dataset_config="dataset",
                scene_id="box_room",
                output_dir=folder,
                chat_client=policy,
                executor_kind="sensor_rgbd_discrete",
                sensor_calibration=cal,
                turn_angle_deg=15.0,
                enable_vlm_region_summary=False,
                stop_advances_subtask=True,
            )
            report = runner.run_sequential_episode(
                [HabitatSubtaskSpec("t1", "chair", "找椅子", max_steps=10, max_primitive_steps=24)],
                start_hab=(0.0, 0.0, 0.0),
                private_gt_override={"chair": [target]},
            )
            self.assertTrue(report["subtasks"][0]["stop_called"])
            self.assertGreaterEqual(report["subtasks"][0]["primitives_used"], 7)
            self.assertIn("move_forward", sim.actions)
            self.assertGreater(report["total_traveled_m"], 0.2)


if __name__ == "__main__":
    unittest.main()
