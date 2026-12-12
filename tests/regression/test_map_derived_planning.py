"""跨进程冻结切片、操作员快照、候选报价与评测实验臂的集成回归。"""

from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_official_episodes import run_official_benchmark
from embodied_navigation.agent.tools.habitat_scorer import (
    arm_executor, executor_identity, replay_run_directory, run_config_fingerprint,
)
from embodied_navigation.planning.exploration.waypoint_candidates import prepare_candidates, run_binding
from embodied_navigation.simulation.dynanav.planner_map_bridge import PlannerMapBridge
from embodied_navigation.simulation.dynanav.operator_map.accumulator import OccupancyAccumulator


class PlanningIntegrationTests(unittest.TestCase):
    def payload(self, revision, obstacle):
        corners = ((0., 0., 0.), (2., 0., 0.), (2., 2., 0.), (0., 2., 0.))
        cells = [dict(cell=(i, j, k), occupancy="free", state=None)
                 for i in range(13) for j in range(10) for k in (1, 2, 3)]
        if obstacle:
            cells.append(dict(cell=(6, 4, 1), occupancy="occupied", state="candidate"))
        return dict(
            key=dict(map_id="room", session_id="capture", epoch=0, end_offset=revision+1,
                     pose_revision=revision, as_of_ns=10+revision, config_digest="fixture"),
            anchors={"f": np.eye(4).tolist()}, clock_id="sim", frame_id="map",
            voxel_m=.2, grid_origin_W=(0., 0., 0.), voxels=cells, objects=[], dynamic_tracks=[],
            rays=[], changed_bounds_W=[], coverage={},
            surfaces=[dict(surface_id="walk", anchor_id="f", role="floor", state="verified",
                           support_bounds_W=(corners[0], corners[2]), offset_W=0., normal_W=(0., 0., 1.),
                           local_polygon=corners, holes=())])

    def test_mailbox_revision_with_immediate_brake_and_room_free_policy(self):
        with TemporaryDirectory() as tmp:
            mailbox = Path(tmp) / "capture" / "interactive"
            mailbox.mkdir(parents=True)
            bridge = PlannerMapBridge(mailbox)
            start, goal = (.7, .9, .32), (1.3, .9, .32)
            counts = {}
            for revision, obstacle in enumerate((False, True, False)):
                view = bridge.publish(self.payload(revision, obstacle))
                observation = dict(run_id="capture", snapshot_key=asdict(view.key),
                                   pose=dict(source="livo_post_vio", position_xyz_m=start, yaw_rad=0.,
                                             map_frame="map", sensor_frame="imu", stamp_ns=view.key.as_of_ns))
                (mailbox / "observation.json").write_text(json.dumps(observation))
                receipt = OccupancyAccumulator.planner_snapshot(
                    view, start_xyz=start, departure_ns=view.key.as_of_ns, pose_source="livo_post_vio",
                    cloud_source="lio_deskewed_map", body_support_offset_m=.32, frontier_limit=2)
                self.assertEqual(receipt["snapshot_key"], asdict(view.key))
                self.assertEqual(receipt["free_space_policy"], "floor_endpoints")
                counts[revision] = receipt["occupied_cells"]
                reply = prepare_candidates(mailbox.parent,
                    [dict(id="g", goal_xyz_m=goal, role="long_goal")],
                    scorer_options=dict(azimuth_samples=2, max_route_samples=2, max_range_m=2.,
                                        voxel_m=.25, lidar_offset_in_route_frame=(0., 0., 0.)))
                row = reply["candidates"][0]
                self.assertEqual(row["route_status"], "blocked" if obstacle else "reachable")
                self.assertEqual(row["route_provenance"]["snapshot_key"], receipt["snapshot_key"])
                if obstacle:
                    self.assertIsNone(row["geodesic_m"])
                else:
                    self.assertGreater(row["geodesic_m"], .5)
            self.assertEqual(counts, {0: 0, 1: 1, 2: 0})
            sensor = OccupancyAccumulator.planner_snapshot(
                view, start_xyz=start, departure_ns=12, pose_source="livo_post_vio", cloud_source="depth",
                body_support_offset_m=.32, frontier_limit=0)
            self.assertGreater(sensor["free_cells"], receipt["free_cells"])

    def test_low_obstacle_and_current_slice_frontier(self):
        with TemporaryDirectory() as tmp:
            mailbox = Path(tmp) / "capture" / "interactive"
            mailbox.mkdir(parents=True)
            payload = self.payload(0, False)
            payload["voxels"].append(dict(cell=(4,4,0), occupancy="occupied", state="candidate"))
            view = PlannerMapBridge(mailbox).publish(payload)
            key = asdict(view.key)
            start = (.7, .9, .32)
            receipt = OccupancyAccumulator.planner_snapshot(
                view, start_xyz=start, departure_ns=10, pose_source="livo_post_vio",
                cloud_source="lio_deskewed_map", body_support_offset_m=.32)
            self.assertLess(view.nodes[(4,4,"walk")].signed_distance_m, 0)
            self.assertEqual(receipt["occupied_cells"], 1)
            observation = dict(run_id="capture", snapshot_key=key,
                               pose=dict(source="livo_post_vio", position_xyz_m=start,
                                         map_frame="map", sensor_frame="imu", stamp_ns=10))
            obs_file = mailbox / "observation.json"
            obs_file.write_text(json.dumps(observation))
            receipt["frontier"] = dict(cell_indices=[[2,2]], count=1, assessments=[
                dict(target_id="frontier_2_2", status="reachable", approach_pose=[.5,.5,0.])])
            (mailbox / "planner_operator_map.json").write_text(json.dumps(receipt))
            options = dict(scorer_options=dict(azimuth_samples=1, max_route_samples=2, max_range_m=1.))
            reply = prepare_candidates(mailbox.parent, [], **options)
            self.assertEqual(reply["frontier"]["generation_binding"], key)
            self.assertEqual(reply["candidates"][0]["goal_xyz_m"], [.5,.5,.32])
            self.assertEqual(reply["frontier"]["suggestions"][0]["height_source"], "verified_support")
            stale_receipt = dict(receipt, snapshot_key=dict(key, end_offset=0))
            (mailbox / "planner_operator_map.json").write_text(json.dumps(stale_receipt))
            with self.assertRaisesRegex(ValueError, "frontier_snapshot_key_mismatch"):
                prepare_candidates(mailbox.parent, [], **options)
            observation.pop("snapshot_key")
            obs_file.write_text(json.dumps(observation))
            with self.assertRaisesRegex(ValueError, "snapshot_observation_key_mismatch"):
                prepare_candidates(mailbox.parent, [], **options)

    def test_after_active_goal_departure_and_observation_revocation(self):
        with TemporaryDirectory() as tmp:
            mailbox = Path(tmp) / "capture" / "interactive"
            mailbox.mkdir(parents=True)
            view = PlannerMapBridge(mailbox).publish(self.payload(0, False))
            key = asdict(view.key)
            start, active, new_goal = [.5,.9,.32], [.9,.9,.32], [1.3,.9,.32]
            observation = dict(run_id="capture", snapshot_key=key, speed=dict(command_ceiling_mps=.2),
                               pose=dict(source="livo_post_vio", position_xyz_m=start,
                                         map_frame="map", sensor_frame="imu", stamp_ns=10),
                               waypoints=dict(active_seq=2, active_goal_xyz_m=active))
            path = mailbox / "observation.json"
            path.write_text(json.dumps(observation))
            _, binding = run_binding(mailbox.parent)
            artifact = dict(run_id="capture", snapshot_key=key, **binding, frame_id="map", child_frame_id="imu",
                            seq=2, goal_xyz_m=active, body_path_xyz_m=[start,active])
            (mailbox / "planner_global_route.json").write_text(json.dumps(artifact))
            target = [dict(id="new", goal_xyz_m=new_goal, role="long_goal")]
            options = dict(prepare_next=True, scorer_options=dict(azimuth_samples=1, max_route_samples=2,
                                                                  max_range_m=1.))
            reply = prepare_candidates(mailbox.parent, target, **options)
            self.assertEqual(reply["preparation"]["departure_ns"], 2_000_000_010)
            self.assertEqual(reply["candidates"][0]["route_status"], "reachable")

            def scoring_race(*args, **kwargs):
                newer = dict(observation, snapshot_key=dict(key, pose_revision=1))
                path.write_text(json.dumps(newer))
                from embodied_navigation.planning.exploration.route_information import RouteInformationScorer
                return RouteInformationScorer(*args, **kwargs)

            stale = prepare_candidates(mailbox.parent, target, scorer_factory=scoring_race, **options)
            self.assertFalse(stale["preparation"]["binding_unchanged_at_completion"])
            self.assertEqual(stale["candidates"][0]["route_status"], "stale")
            self.assertIsNone(stale["candidates"][0]["geodesic_m"])

    def test_existing_privileged_episode_reuses_original_signed_receipt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "scene.json"
            config.write_text("{}")
            scene = root / "home.glb"
            scene.touch()
            goal = official.OfficialGoalObject("chair", "chair", (0., 0., 0.), ((0., 0., 0.),))
            task = official.OfficialSubtaskGoal(1, "s", "chair", "object", "寻找椅子", (goal,), .25)
            ep = official.OfficialEpisodeSpec("objectnav_v2", "a", str(scene), "00801", str(config),
                                             (0., 0., 0.), (0., 0., 0., 1.), (task,))
            factory = Mock()
            factory.return_value.run_sequential_episode.return_value = {"subtasks": [{"subtask_id": "s"}]}
            options = dict(max_workers=1, scene_dataset_config=config, output_dir=root / "out", chat_client=object(),
                           runner_factory_override=factory, sim_factory_override=lambda _: lambda: None)
            with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
                run_official_benchmark([ep], **options)
                artifact = official.episode_artifact_path(root / "out", ep)
                report = json.loads(artifact.read_text())
                cfg = report["run_config"]
                for key in ("executor_kind", "pose_source", "sensor_calibration",
                            "comparable_to_unprivileged_leaderboard"):
                    cfg.pop(key)
                cfg["fingerprint_sha256"] = run_config_fingerprint(cfg)
                legacy = json.dumps(report)
                artifact.write_text(legacy)
                run_official_benchmark([ep], **options)
                self.assertEqual(factory.call_count, 1)
                self.assertEqual(artifact.read_text(), legacy)
                replay = replay_run_directory(root / "out")["denominator_reconciliation"]
                self.assertEqual(replay["subtask_receipts"][0]["status"], "read")
                cfg["seed"] = 211
                artifact.write_text(json.dumps(report))
                run_official_benchmark([ep], **options)
                self.assertEqual(factory.call_count, 2)

    def test_arm_identity_survives_empty_summary_and_resume(self):
        with TemporaryDirectory() as tmp:
            options = dict(episodes=[], scene_dataset_config="dataset", output_dir=tmp, chat_client=object())
            identity = executor_identity("sensor_rgbd_discrete")
            summary = run_official_benchmark(**options, executor_kind="sensor_rgbd_discrete")
            for field, value in identity.items():
                self.assertEqual(summary[field], value)
                self.assertEqual(summary["arm_signature"][field], value)
                self.assertEqual(summary["academic_protocol"][field], value)
            second = run_official_benchmark(**options, executor_kind="sensor_rgbd_discrete")
            self.assertEqual(summary["arm_signature"], second["arm_signature"])
            with self.assertRaisesRegex(ValueError, "cross-arm overwrite"):
                run_official_benchmark(**options)
            with self.assertRaisesRegex(ValueError, "mixed executor"):
                arm_executor([identity, {}])
