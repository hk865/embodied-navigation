"""从双世界生产装配进入房门工具，核对同切片图像与邮箱原生终态。"""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.agent.adapters.four_d_loop_wiring import build_default_four_d_components
from embodied_navigation.agent.adapters.habitat_daemon import HabitatLayoutExecutor, HabitatWorldDaemon
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall
from embodied_navigation.agent.tools.embodied_tools.builder import build_agent_tools
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import SnapshotKey
from embodied_navigation.planning.exploration import waypoint_mailbox
from tests.unit.b1_b3_b4_test_fixtures import _SurroundDummySim


def measured_snapshot(end_offset=1, far=False):
    key = SnapshotKey("building", "walk", 1, end_offset, 100, 2, "measured")
    def face(name, role, ring, normal):
        xyz = np.asarray(ring)
        center = xyz.mean(axis=0)
        return SimpleNamespace(surface_id=name, anchor_id="capture", physical_group_id=name,
                               normal_W=normal, center_W=center,
                               offset_W=float(-np.dot(normal, center)),
                               support_bounds_W=(xyz.min(axis=0), xyz.max(axis=0)), local_polygon=ring,
                               holes=(), role=role, map_role="permanent", state="verified", first_ns=1,
                               plane_cov=None, evidence_ids=(name,))
    y = 2 if far else 0
    faces = [face("floor", "floor", ((-5,-2,0), (5,-2,0), (5,y,0), (-5,y,0)), (0,0,1))]
    for i, (x0, x1) in enumerate(((-5,-3.4),(-2.6,-.4),(.4,2.6),(3.4,5))):
        faces.append(face(f"wall{i}", "wall", ((x0,0,0),(x1,0,0),(x1,0,2.4),(x0,0,2.4)), (0,-1,0)))
    rays = [SimpleNamespace(origin_W=(x,-1,.3), endpoint_W=(x,1,.3),
                            capture_id=f"rgbd{i}", return_kind="hit") for i,x in enumerate((-3,0,3))]
    return SimpleNamespace(key=key, voxel_m=.1, grid_origin_W=(0,0,0), frame_id="map", clock_id="sim",
                           anchors={"capture": np.eye(4)}, surfaces=faces, rays=rays, voxels=(),
                           objects=(), dynamic_tracks=(), changed_bounds_W=(), coverage=SimpleNamespace())


class SubmittedMap:
    def __init__(self):
        self.snapshots = [measured_snapshot()]

    def latest(self):
        return self.snapshots[-1]

    def slice(self, as_of_ns, pose_revision, *, end_offset=None):
        matching = [v for v in self.snapshots if v.key.as_of_ns == as_of_ns and v.key.pose_revision == pose_revision
                    and (end_offset is None or v.key.end_offset == end_offset)]
        if not matching:
            raise KeyError("unpublished")
        return matching[-1]


class QuotedRoutes:
    def plan_to_region(self, target, start, footprint, snapshot):
        goal = target.candidates_xyz[0]
        near = target.near_anchor
        pts = [tuple(start)]
        if near != pts[-1]:
            pts.append(near)
        if goal != pts[-1]:
            pts.append(goal)
        return SimpleNamespace(route_id="corridor", status="reachable", reason="supported", start_pose=tuple(start),
                               goal_pose=goal, doorway_ids=(target.target_id,) if target.reason == "cross" else (),
                               waypoints_xyz=pts, geodesic_m=sum(math.dist(a,b) for a,b in zip(pts,pts[1:])),
                               snapshot_key=snapshot.key, valid_interval_ns=(100,200), support_ids=("floor",))


class LayoutWorldIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "walk"
        self.mailbox = self.run / "interactive"
        self.mailbox.mkdir(parents=True)
        self.source = SubmittedMap()
        self.pose = {"run_id": "walk", "pose": dict(position_xyz_m=[3.,-1.,.32], source="livo_post_vio",
                                                    map_frame="map", yaw_rad=0., stamp_ns=101, fresh=True),
                     "waypoints": {"current_epoch": 0}}
        atomic_write_json(self.mailbox / "observation.json", self.pose)
        self.commands = []

    def tick(self):
        req = load_json(self.mailbox / "request.json")
        self.commands.append(req)
        self.pose["pose"]["position_xyz_m"] = req["goal_xyz_m"]
        self.pose["waypoints"]["current_epoch"] = req["action_epoch"]
        atomic_write_json(self.mailbox / "observation.json", self.pose)
        with (self.mailbox / "receipts.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(req, event="waypoint_reached")) + "\n")

    def dynanav(self, **options):
        adapter = build_default_four_d_components(
            run_dir=self.run, map_source=self.source, body_support_offset_m=.32,
            layout_planner=QuotedRoutes(), tick_hook=self.tick, **options,
        )["adapter"]
        self.addCleanup(adapter.close)
        return adapter, {spec.name: handler for spec, handler in adapter.build_tools()}

    def test_default_agent_finishes_after_current_layout_reply(self):
        adapter, _ = self.dynanav()
        def complete(messages, tools):
            replies = [m for m in messages if m.get("tool_call_id") == "layout"]
            if not replies:
                return AssistantTurn(tool_calls=(ToolCall("layout", "query_world", {"mode": "layout"}),))
            self.assertEqual(len(json.loads(replies[0]["content"])["doors"]), 3)
            return AssistantTurn(tool_calls=(ToolCall("finish", "finish_task", {"summary": "已读门洞"}),))

        result = adapter.run_task(chat_client=SimpleNamespace(complete_turn=complete), task_label="读图", max_turns=2)
        self.assertTrue(result.completed)
        self.assertEqual((result.turns_used, result.tool_calls_count, result.termination_reason), (2, 2, "finish_task"))
        self.assertEqual(result.finish_metadata, {"summary": "已读门洞"})
        self.assertFalse((self.mailbox / "request.json").exists())

    def test_native_mailbox_approach_and_cross_after_measurement(self):
        _, tools = self.dynanav()
        self.assertEqual(len(tools), 5)
        nav = tools["navigate_to"]
        def navigate(**kwargs):
            return nav(ToolCall("n", "navigate_to", kwargs))
        self.assertTrue(navigate(doorway_id="D3", xyz=[1,2,3]).is_error)
        self.assertFalse(self.commands)
        unknown = navigate(doorway_id="D3", intent="cross").payload
        self.assertEqual(unknown["status"], "approach_only", unknown)
        self.assertEqual(unknown["execution"]["status"], "reached")
        self.assertTrue(all(c["goal_xyz_m"][1] < 0 and c["goal_xyz_m"][2] == .32 for c in self.commands))
        self.assertEqual(navigate(doorway_id="D3").payload["status"], "reachable")
        self.source.snapshots.append(measured_snapshot(2, far=True))
        cross = navigate(doorway_id="D3", intent="cross").payload
        self.assertEqual(cross["status"], "reachable", cross)
        self.assertEqual(cross["execution"]["status"], "reached", cross)
        self.assertGreater(self.commands[-1]["goal_xyz_m"][1], 0.)
        self.assertEqual(cross["execution"]["last_seq"], self.commands[-1]["seq"])

    def test_historical_layout_and_static_reprojection_render(self):
        sim = _SurroundDummySim()
        daemon = HabitatWorldDaemon(sim=sim, output_dir=self.run, map_source=self.source)
        def forbidden(*args, **kwargs):
            raise AssertionError("unexpected privileged navigation")
        tools = {spec.name: handler for spec,handler in build_agent_tools(
            daemon=daemon, active_target_getter=lambda:"lamp", step_goal_fn=forbidden,
            step_primitives_fn=forbidden)}
        result = tools["query_world"](ToolCall("q","query_world",dict(mode="layout", include_floorplan=True,
                                                                         include_local_map=True)))
        self.assertEqual(len(result.images), 2)
        self.assertEqual(len(result.payload["doors"]), 3)
        first = daemon.render_floorplan_if_needed("lamp")
        self.assertIsNone(daemon.render_floorplan_if_needed("lamp"))
        newer = measured_snapshot(2, far=True)
        newer.key = replace(newer.key, pose_revision=3)
        self.source.snapshots.append(newer)
        second = daemon.render_floorplan_if_needed("lamp")
        self.assertTrue(first.is_file() and second.is_file() and first != second)
        historical = tools["query_world"](ToolCall("p", "query_world", dict(mode="layout", as_of_ns=100,
            pose_revision=2, end_offset=1, include_floorplan=True)))
        self.assertEqual(historical.images, ())
        self.assertTrue(all(d["to_room"] is None for d in historical.payload["doors"]))
        unavailable = tools["navigate_to"](ToolCall("n","navigate_to",dict(doorway_id="D3"))).payload
        self.assertEqual(unavailable["status"],"unknown")
        self.assertIsNone(unavailable["geodesic_m"])

    def test_mailbox_rejection_and_takeover_preserve_native_failure(self):
        adapter, tools = self.dynanav()
        def reject():
            request = load_json(self.mailbox / "request.json")
            with (self.mailbox / "receipts.jsonl").open("a") as rows:
                rows.write(json.dumps(dict(request, event="waypoint_failed", reason="dynamic_obstacle")) + "\n")
        adapter.tick_hook = reject
        result = tools["navigate_to"](ToolCall("n", "navigate_to", dict(doorway_id="D3"))).payload
        receipt = result["execution"]
        self.assertEqual((receipt["status"], receipt["event"], receipt["reason"]),
                         ("failed", "waypoint_failed", "dynamic_obstacle"))
        self.assertEqual(receipt["completed_segments"], 0)
        count = len(list((self.mailbox / "waypoint-inbox").iterdir()))
        self.pose["waypoints"]["active_seq"] = 12
        atomic_write_json(self.mailbox / "observation.json", self.pose)
        result = tools["navigate_to"](ToolCall("n", "navigate_to", dict(doorway_id="D3"))).payload
        self.assertEqual(result["execution"]["reason"], "concurrent_action")
        self.assertEqual(len(list((self.mailbox / "waypoint-inbox").iterdir())), count)

    def test_calibrated_capture_uses_original_60_degree_image_and_sensor_time(self):
        sim = _SurroundDummySim()
        samples = []
        world = HabitatWorldDaemon(sim=sim, output_dir=self.run, map_source=self.source,
                                    capture_consumer=lambda **frame: samples.append(frame))
        class Capture(dict):
            observed_ns = 375000000
            clock_id = "habitat_sim"

        raw = Capture(sim.get_sensor_observations())
        raw["depth_sensor"][0, 0] = 7.
        rgb = raw["color_sensor"]
        rgb[0, 0] = [7, 23, 151]
        transform = np.eye(4)
        transform[:3, 3] = [0.16, 0., .65]
        focal = .5 * rgb.shape[1] / math.tan(math.radians(30.))
        calibration = SimpleNamespace(camera=lambda shape: SimpleNamespace(fx=focal, fy=focal, cx=31.5, cy=31.5))
        world.episode = SimpleNamespace(observation=raw, sequence=3, optical_pose=lambda spec: transform,
            odometry=SimpleNamespace(calibration=calibration, T_episode_body=np.eye(4)))
        world.ingest_sensor_frame()
        self.assertEqual(len(samples), 1)
        frame = samples[0]
        view, = frame["views"]
        self.assertEqual(view.depth_m[0, 0], 7.)
        np.testing.assert_array_equal(view.rgb[0, 0], [7, 23, 151])
        np.testing.assert_array_equal(view.T_world_camera, transform)
        np.testing.assert_array_equal(view.T_body_camera, transform)
        self.assertEqual(view.K[0, 0], focal)
        self.assertEqual((frame["observed_ns"], frame["learned_ns"]), (raw.observed_ns, raw.observed_ns))
        self.assertEqual(frame["pose_source"], "rgbd_odometry")

    def test_sensor_time_uses_same_run_estimator_stamp(self):
        self.source.latest().clock_id = "sensor"
        _, tools = self.dynanav()
        call = ToolCall("n", "navigate_to", dict(doorway_id="D3"))
        self.assertEqual(tools["navigate_to"](call).payload["execution"]["status"], "reached")
        self.pose["pose"]["clock_id"] = "different"
        atomic_write_json(self.mailbox / "observation.json", self.pose)
        result = tools["navigate_to"](call).payload["execution"]
        self.assertEqual((result["status"], result["reason"]), ("stale", "unknown_route_clock"))

    def test_cancellation_race_respects_pending_foreign_mail(self):
        adapter, _ = self.dynanav()
        adapter.tick_hook = None
        owned = adapter.submit_goto([3, 0, .32])
        epoch = owned["action_epoch"]
        self.pose["waypoints"].update(active_seq=owned["seq"], current_epoch=epoch, active_action_epoch=epoch, queued=0)
        atomic_write_json(self.mailbox / "observation.json", self.pose)

        def invalidate(obs):
            waypoint_mailbox.submit(self.mailbox, action="goto", goal=[2, 0, .32], run_id="walk",
                                    pose_source="livo_post_vio", extra={"action_epoch": epoch})
            return "route_snapshot_changed"

        result = adapter.wait_for_action_with_arbiter(owned, route_guard=invalidate)
        self.assertEqual(result["reason"], "route_cancel_ownership_unconfirmed", result)
        inbox = waypoint_mailbox.inbox_dir_for(self.mailbox)
        self.assertEqual([load_json(p)["action"] for p in sorted(inbox.iterdir())], ["goto", "goto"])
        self.assertEqual(load_json(self.mailbox / "request.json")["goal_xyz_m"], [2., 0., .32])

    def test_owned_expired_route_gets_matched_cancel_receipt(self):
        adapter, _ = self.dynanav()
        owned = adapter.submit_goto([3, 0, .32])
        epoch = owned["action_epoch"]
        self.pose["waypoints"].update(active_seq=owned["seq"], current_epoch=epoch, active_action_epoch=epoch, queued=0)
        atomic_write_json(self.mailbox / "observation.json", self.pose)

        def native_tick():
            req = load_json(self.mailbox / "request.json")
            if req["action"] == "cancel":
                with (self.mailbox / "receipts.jsonl").open("a") as rows:
                    rows.write(json.dumps(dict(req, event="cancel_accepted", action_epoch=epoch - 1)) + "\n")
                    rows.write(json.dumps(dict(req, event="cancel_accepted")) + "\n")

        adapter.tick_hook = native_tick
        result = adapter.wait_for_action_with_arbiter(owned, route_guard=lambda obs: "route_interval_expired")
        self.assertTrue(result["confirmed"], result)
        self.assertEqual(result["cancelled_seq"], owned["seq"])
        self.assertEqual(result["cancel_receipt"]["action_epoch"], epoch)
        self.assertEqual(result["cancel_receipt"]["run_id"], "walk")

    def test_habitat_measured_stepper_stops_at_reached_or_stationary_odometry(self):
        world = HabitatWorldDaemon(sim=_SurroundDummySim(), output_dir=self.run, map_source=self.source)
        odometry = SimpleNamespace(T_episode_body=np.eye(4), tracking=True)
        calls = []
        @dataclass
        class Profile:
            goal_radius_m: float = .45
            forward_m: float = .25

        def follow(episode, sweep, n, *, primitive, revalidate):
            verdict = revalidate(odometry.T_episode_body, odometry.T_episode_body, primitive)
            if verdict != "free":
                return dict(status="unknown", reason=verdict, primitives=0, traveled_m=0.)
            calls.append(primitive)
            return dict(status="completed", reason="", primitives=n, traveled_m=0.)

        stepper = SimpleNamespace(episode=SimpleNamespace(odometry=odometry), budget=dict(primitives_used=0,
            max_prim_budget=5), follower=SimpleNamespace(profile=Profile(), follow=follow), sweep=None,
            revalidate=lambda *args: "free")
        executor = HabitatLayoutExecutor(world, stepper)
        start = (0., 0., 0.)
        route = SimpleNamespace(status="reachable", route_id="corridor", snapshot_key=self.source.latest().key,
                                waypoints_xyz=(start,), start_pose=start, goal_pose=start, valid_interval_ns=(0,None))

        def next_action(pose, goal, profile, sweep):
            reached = np.array_equal(pose[:3,3], goal)
            return SimpleNamespace(action="wait" if reached else "move_forward",
                                   reason="waypoint_reached" if reached else "certified_primitive")

        with patch("embodied_navigation.agent.adapters.habitat_daemon.import_module",
                   return_value=SimpleNamespace(next_action=next_action)):
            odometry.T_episode_body[0,3] = .15
            self.assertEqual(executor.execute_route(route)["reason"], "route_pose_changed")
            odometry.T_episode_body[0,3] = 0.
            self.assertEqual(executor.execute_route(route)["status"], "reached")
            self.assertFalse(calls)
            route.goal_pose = (1.,0.,0.)
            route.waypoints_xyz = (start, route.goal_pose)
            stalled = executor.execute_route(route)
            self.assertEqual((stalled["status"], stalled["reason"]), ("failed", "no_odometry_progress"))
            self.assertEqual(calls, ["move_forward"])

            def ingest_new_capture(*args):
                self.source.snapshots.append(measured_snapshot(2, far=True))
                return "free"

            stepper.revalidate = ingest_new_capture
            rejected = executor.execute_route(route)
            self.assertEqual((rejected["status"], rejected["reason"]), ("stale", "route_snapshot_changed"))
            self.assertEqual(calls, ["move_forward"])
            self.assertEqual(stepper.budget["primitives_used"], 1)

    def test_missing_map_and_expired_quote_send_no_mail(self):
        adapter, _ = self.dynanav()
        route = SimpleNamespace(status="reachable", route_id="expired", snapshot_key=self.source.latest().key,
                                waypoints_xyz=((3,-1,0),(3,0,0)), start_pose=(3,-1,0), goal_pose=(3,0,0),
                                valid_interval_ns=(10,20))
        self.assertEqual(adapter.execute_route(route)["reason"], "route_interval_expired")
        empty = build_default_four_d_components(run_dir=self.run)["adapter"]
        self.addCleanup(empty.close)
        tools = {s.name:h for s,h in empty.build_tools()}
        self.assertEqual(tools["query_world"](ToolCall("m","query_world",dict(mode="layout"))).payload["status"],
                         "unknown")
        self.assertFalse((self.mailbox / "request.json").exists())
