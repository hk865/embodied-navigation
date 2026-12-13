"""覆盖局部里程、有限动作扫掠和执行端权限隔离。"""

from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.agent.adapters.habitat_unprivileged import (
    SensorEpisode, SensorWorldDaemon, sensor_action_port,
)
from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
from embodied_navigation.agent.adapters.habitat_runner.stepping import SensorEpisodeStepper
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall
from embodied_navigation.agent.tools.observation_views import validate_ingest_parity_record
from embodied_navigation.common.geometry import pose_from_xyz_yaw
from embodied_navigation.localization_mapping.rgbd_odometry import DepthCalibration, RGBDOdometry
from embodied_navigation.planning.exploration.habitat import HabitatObjectGT, HabitatSubtaskSpec
from embodied_navigation.planning.map_view import PlannerMapView, snapshot_from_dict
from embodied_navigation.planning.support_layers import RobotProfile
from embodied_navigation.planning.local_trajectory import ActionProfile, DepthSweep, next_action


class RestrictedSensors:
    def __init__(self, depth=2.4):
        self.actions = []
        self.forbidden = []
        self.depth = depth

    def __getattr__(self, name):
        self.forbidden.append(name)
        raise AssertionError(name)

    def observe(self):
        parent = self

        class Observations(dict):
            def get(self, key, default=None):
                if key not in ("color_sensor", "depth_sensor"):
                    parent.forbidden.append(key)
                    raise AssertionError(key)
                return super().get(key, default)

        return Observations(color_sensor=np.zeros((64, 64, 3), np.uint8),
                            depth_sensor=np.full((64, 64), self.depth, dtype=np.float32))

    def step(self, action):
        self.actions.append(action)
        return self.observe()


def render_room(x, calibration, shape=(90, 110), floor_z=0.):
    h, w = shape
    v, u = np.indices((h, w))
    rays = calibration.camera((h, w)).backproject(u, v, np.ones((h, w)))
    mount = np.asarray(calibration.T_body_camera)
    directions = rays @ mount[:3, :3].T
    origin = mount[:3, 3] + np.array([x, 0., 0.])
    lo, hi = np.array([-1.5, -1.2, floor_z]), np.array([2.5, 1.7, 2.2])
    with np.errstate(divide="ignore"):
        distances = np.where(directions > 0, (hi-origin)/directions, (lo-origin)/directions)
    depth = np.min(distances, axis=2)
    hit = origin + depth[:, :, None] * directions
    rgb = (((np.sin(hit * 9.43) + 1.) * 127.)).astype(np.uint8)
    return rgb, depth


class SensorExecutorTest(unittest.TestCase):
    def test_causal_rgbd_corrects_command_and_keeps_history(self):
        mount = np.array(DepthCalibration().T_body_camera)
        mount[:3, 3] = (0.12, -0.03, 0.7)
        calibration = DepthCalibration(tuple(map(tuple, mount)), 90.)
        odom = RGBDOdometry(calibration)
        self.assertTrue(odom.update(1, *render_room(0., calibration)))
        pose_before = odom.T_episode_body.copy()
        rgb, depth = render_room(.14, calibration)
        self.assertTrue(odom.update(2, rgb, depth, ActionProfile().transform("move_forward")))
        self.assertAlmostEqual(odom.T_episode_body[0, 3], .14, delta=.025)
        self.assertTrue(odom.update(2, rgb, depth))
        np.testing.assert_allclose(pose_before, np.eye(4))
        with self.assertRaises(ValueError):
            odom.update(1, rgb, depth)
        prev = odom.T_episode_body.copy()
        self.assertTrue(odom.update(3, rgb, depth, ActionProfile().transform("move_forward")))
        np.testing.assert_allclose(odom.T_episode_body, prev)
        self.assertFalse(odom.update(4, rgb, np.full_like(depth, np.nan)))
        np.testing.assert_allclose(odom.T_episode_body, prev)

    def test_entire_discrete_sweep_and_only_first_action(self):
        start = np.eye(4)
        profile = ActionProfile()
        examined = []

        def sweep(a, b, action):
            examined.append((a.copy(), b.copy()))
            return "occupied" if b[0, 3] > .27 else "free"

        result = next_action(start, (.75, .4, 0.), profile, sweep)
        self.assertGreater(len(examined), 3)
        self.assertIn(result.action, ("move_forward", "turn_left"))
        self.assertLessEqual(len(result.prefix), profile.horizon)
        unknown = next_action(start, (.75, 0., 0.), profile, lambda *a: "unknown")
        self.assertEqual((unknown.action, unknown.reason), ("wait", "unknown"))

    def test_thin_ray_free_air_has_no_ground_and_hit_brakes(self):
        calibration = DepthCalibration()
        depth = np.full((64, 64), 2.4)
        T = np.asarray(calibration.T_body_camera)
        sweep = DepthSweep([(depth, calibration.camera(depth.shape), T)], (0., 0., 0.), .15, 1.5)
        end = pose_from_xyz_yaw((.25, 0., 0.))
        self.assertEqual(sweep(np.eye(4), end, "move_forward"), "unknown")
        depth[20:40, 23:40] = .18
        obstacle = DepthSweep([(depth, calibration.camera(depth.shape), T)], (0., 0., 0.), .15, 1.5)
        self.assertEqual(obstacle(np.eye(4), end, "move_forward"), "occupied")

    def test_restricted_port_primitive_goal_pixel_and_stair(self):
        sensors = RestrictedSensors()
        episode = SensorEpisode(sensor_action_port(sensors.observe, sensors.step))
        episode.reset()
        with tempfile.TemporaryDirectory() as folder:
            daemon = SensorWorldDaemon(episode=episode, output_dir=Path(folder))
            budget = dict(primitives_used=0, max_prim_budget=2)
            steps = SensorEpisodeStepper(daemon, budget, 30., "strict_viewpoint")
            self.assertEqual(steps.step_prims("turn_left", 1)["primitives"], 1)
            self.assertEqual(steps.step_prims("move_forward", 1)["status"], "unknown")
            self.assertEqual(steps.step_goal((1., 0., 0.))["remaining_geodesic_m"], None)
            self.assertEqual(steps.step_stairs("up")["status"], "unknown")
            self.assertEqual(budget["primitives_used"], 1)
            self.assertEqual(sensors.actions, ["turn_left"])
            self.assertEqual(sensors.forbidden, [])
            self.assertEqual(daemon.agent_pose()[0], [0., 0., 0.])
            self.assertAlmostEqual(daemon.sensor_poses()["depth_sensor"][0][1], .88)

    def test_base_offset_floor_and_hole_are_measured_independently(self):
        mount = np.array(DepthCalibration().T_body_camera)
        mount[0, 3] = -.19
        calibration = DepthCalibration(tuple(map(tuple, mount)), 155.)
        _, depth = render_room(0., calibration, (512, 512), floor_z=-.107)
        camera = calibration.camera(depth.shape)
        pose = np.eye(4)
        end = ActionProfile().transform("move_forward")
        check = DepthSweep([(depth, camera, mount)], (0., 0., 0.), .2, 1.6)
        self.assertAlmostEqual(check.plane[2], -.107, places=3)
        self.assertEqual(check(pose, end, "move_forward"), "free")
        xyz = calibration.point_image(depth)
        hole = (xyz[:, :, 0] > .20) & (np.abs(xyz[:, :, 1]) < .13) & (xyz[:, :, 2] < 0.)
        depth[hole] = 0.
        clipped = DepthSweep([(depth, camera, mount)], (0., 0., 0.), .2, 1.6)
        self.assertEqual(clipped(pose, end, "move_forward"), "unknown")

    def test_historical_verified_support_and_last_moment_revocation(self):
        geometry = PlannerMapView(RobotProfile(radius_m=.2, height_m=1.6))
        ring = ((-1., -1., 0.), (1., -1., 0.), (1., 1., 0.), (-1., 1., 0.))
        data = dict(key=dict(map_id="room", session_id="episode", epoch=0, end_offset=1,
                             as_of_ns=20, pose_revision=0, config_digest="rgbd"),
                    frame_id="episode", clock_id="sensor", grid_origin_W=(0., 0., 0.), voxel_m=.1,
                    anchors={"previous": np.eye(4).tolist()}, objects=[], dynamic_tracks=[], rays=[],
                    changed_bounds_W=[], coverage={}, surfaces=[dict(
                        surface_id="floor", anchor_id="previous", state="verified", role="floor",
                        local_polygon=ring, normal_W=(0.,0.,1.), offset_W=0., holes=(),
                        support_bounds_W=(ring[0], ring[2]))],
                    voxels=[dict(cell=(x,y,z), occupancy="free", state=None) for x in range(-10, 11)
                            for y in range(-10, 11) for z in range(1, 18)])
        clear = geometry.update(snapshot_from_dict(data))
        data["key"].update(end_offset=2, as_of_ns=21)
        data["surfaces"][0]["state"] = "evicted"
        withdrawn = geometry.update(snapshot_from_dict(data))
        for third, expected in ((clear, 1), (withdrawn, 0)):
            sensors = RestrictedSensors()
            episode = SensorEpisode(sensor_action_port(sensors.observe, sensors.step))
            episode.reset()
            with tempfile.TemporaryDirectory() as folder:
                daemon = SensorWorldDaemon(episode=episode, output_dir=Path(folder))
                maps = SimpleNamespace(latest=Mock(side_effect=[clear, third, third]), observe_capture=Mock())
                stepper = SensorEpisodeStepper(daemon, {"primitives_used": 0, "max_prim_budget": 1},
                                               30., "strict_viewpoint", maps)
                result = stepper.step_prims("move_forward", 1)
            self.assertEqual(result["primitives"], expected)
            self.assertEqual(len(sensors.actions), expected)
            self.assertEqual(maps.observe_capture.call_count, 1 + expected)

    def test_sensor_only_episode_can_start_from_measured_floor_without_map(self):
        mount = np.array(DepthCalibration().T_body_camera)
        mount[0, 3] = -.19
        calibration = DepthCalibration(tuple(map(tuple, mount)), 155.)
        sensors = RestrictedSensors()
        position = [0.]

        def capture():
            rgb, depth = render_room(position[0], calibration, (512, 512), floor_z=-.107)
            return dict(color_sensor=rgb, depth_sensor=depth)

        def step(action):
            sensors.actions.append(action)
            if action == "move_forward":
                position[0] += .25
            return capture()

        policy = Mock()
        policy.config.to_safe_dict.return_value = {}
        policy.fallback_switches = policy.fallback_served_turns = 0
        policy.fallback_configs = ()
        policy.complete_turn.side_effect = [AssistantTurn(tool_calls=(ToolCall(str(i), name, args),))
                                            for i, (name, args) in enumerate((
            ("maneuver", {"motion": "forward", "steps": 1}),
            ("traverse_stairs", {"direction": "down"}),
            ("goto_pixel", {"pixel_xy": [256, 300], "view": "front"}),
            ("navigate_to", {"xyz": [.25, 0., 0.]}),
            ("finish_task", {})))]
        port = SimpleNamespace(observe=capture, perform=step)
        private = Mock(side_effect=AssertionError("private simulator access"))
        with tempfile.TemporaryDirectory() as folder:
            runner = HabitatAgentRunner(chat_client=policy, scene_dataset_config="", scene_id="room",
                sim_factory=private, geodesic_distance=private, executor_kind="sensor_rgbd_discrete",
                sensor_calibration=calibration, output_dir=folder, stop_advances_subtask=True,
                enable_vlm_region_summary=False)
            report = runner.run_sequential_episode([HabitatSubtaskSpec("s", "chair", "找椅子",
                max_steps=6, max_primitive_steps=3)], sensor_port=port)
            traces = [json.loads(line) for line in (Path(folder) / "agent_cot_traces.jsonl").read_text().splitlines()]
            payloads = {row["name"]: row["payload"] for trace in traces for row in trace["tool_results"]}
        self.assertFalse(report["private_scoring_enabled"])
        self.assertFalse(report["subtasks"][0]["valid_gt"])
        private.assert_not_called()
        self.assertEqual(sensors.actions[0], "move_forward")
        self.assertGreaterEqual(position[0], .25)
        self.assertEqual(payloads["maneuver"]["primitives"], 1)
        self.assertAlmostEqual(payloads["maneuver"]["traveled_m"], .25, delta=.03)
        self.assertEqual(payloads["goto_pixel"]["resolved_view"], "front")
        self.assertIn("atomic_steps_used", payloads["goto_pixel"])
        self.assertIsNone(payloads["navigate_to"]["remaining_geodesic_m"])
        self.assertEqual(payloads["traverse_stairs"]["reason"], "unobserved_stair")
        self.assertEqual(report["sensor_calibration"]["hfov_deg"], 155.)
        specs = {spec.name: spec.description for spec in policy.complete_turn.call_args_list[0].args[1]}
        for name in ("navigate_to", "goto_pixel", "traverse_stairs"):
            self.assertNotIn("NavMesh", specs[name])
        self.assertIn("本集局部坐标", specs["navigate_to"])
        self.assertIn("平台支撑", specs["traverse_stairs"])
        self.assertIn("实测深度", specs["goto_pixel"])
        self.assertEqual((report["ingest_views"], report["surround_mode"]), ("front", "none"))
        self.assertEqual(report["observed_ingest_view_names"], ["front"])
        self.assertTrue(validate_ingest_parity_record(report, ingest_views="front")[0])
        self.assertFalse(validate_ingest_parity_record(report, ingest_views="surround4")[0])

    def test_full_episode_scoring_cannot_steer_policy(self):
        quat = SimpleNamespace(w=1., x=0., y=0., z=0.)
        runs = []
        for score in (.1, 3.):
            with tempfile.TemporaryDirectory() as folder:
                sensor = RestrictedSensors()
                state = SimpleNamespace(position=np.array([7., 0., -3.]), rotation=quat)
                agent = SimpleNamespace(get_state=lambda: state, set_state=lambda s: None,
                                        agent_config=SimpleNamespace(radius=.15))
                actions = []
                def act(action):
                    actions.append(action)
                    return sensor.observe()
                host = SimpleNamespace(agents=(agent,), step=act, get_sensor_observations=sensor.observe,
                                       pathfinder=SimpleNamespace(seed=lambda s: None), close=lambda: None)
                policy = Mock()
                policy.config.to_safe_dict.return_value = {}
                policy.fallback_switches = policy.fallback_served_turns = 0
                policy.fallback_configs = ()
                policy.complete_turn.side_effect = [
                    AssistantTurn(tool_calls=(ToolCall("spin", "maneuver", {"motion": "turn_left", "steps": 1}),)),
                    AssistantTurn(tool_calls=(ToolCall("stop", "finish_task", {}),)),
                ]
                runner = HabitatAgentRunner(sim_factory=lambda **_: host, executor_kind="sensor_rgbd_discrete",
                    geodesic_distance=lambda *a: score, scene_dataset_config="dataset", scene_id="room",
                    output_dir=folder, chat_client=policy, enable_vlm_region_summary=False, stop_advances_subtask=True)
                target = HabitatObjectGT("id", "chair", (7., 0., -3.), (7., 3., 0.), ((7., 0., -3.),))
                with patch.dict(sys.modules, {"quaternion": SimpleNamespace(from_rotation_vector=lambda v: quat)}):
                    report = runner.run_sequential_episode([HabitatSubtaskSpec("task", "chair", "找椅子")],
                        start_hab=(7., 0., -3.), private_gt_override={"chair": [target]})
                self.assertEqual(report["executor_kind"], "sensor_rgbd_discrete")
                self.assertEqual(report["pose_source"], "episode_local_rgbd_odometry")
                self.assertFalse(report["comparable_to_unprivileged_leaderboard"])
                self.assertEqual(report["subtasks"][0]["primitives_used"], 1)
                self.assertEqual(sensor.forbidden, [])
                runs.append((actions, report["sr"]))
        self.assertEqual(runs[0][0], ["turn_left"])
        self.assertEqual(runs[0][0], runs[1][0])
        self.assertNotEqual(runs[0][1], runs[1][1])
