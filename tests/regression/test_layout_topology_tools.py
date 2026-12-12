"""从同一几何前缀贯穿门房查询、路线执行、历史回放及只读结束提醒。"""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools.embodied_tools.context import format_agent_candidates
from embodied_navigation.agent.tools.embodied_tools.memory_vision import handle_query_world
from embodied_navigation.agent.tools.embodied_tools.navigation import handle_navigate_to
from embodied_navigation.agent.tools.verifiers import AdvisoryFinishHook
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import SnapshotKey, SpatialRelation
from embodied_navigation.localization_mapping.semantic_mapping.layout.view import LayoutHistory
from embodied_navigation.planning.exploration.habitat.floorplan import render_floorplan


def measured_patch(name, ring, normal, role):
    vertices = np.asarray(ring)
    return SimpleNamespace(
        surface_id=name, physical_group_id=name, anchor_id="body", normal_W=normal,
        center_W=tuple(vertices.mean(axis=0)), support_bounds_W=(tuple(vertices.min(0)), tuple(vertices.max(0))),
        local_polygon=tuple(ring), holes=(), role=role, map_role="permanent", state="verified",
        first_ns=1, last_hit_ns=90, semantic_p=(), evidence_ids=(name,), plane_cov=None,
    )


def corridor(end_offset, far_side=False):
    top = 2. if far_side else 0.
    floor = measured_patch("ground", [(-6., -2., 0.), (6., -2., 0.), (6., top, 0.), (-6., top, 0.)],
                           (0., 0., 1.), "floor")
    walls = [measured_patch(str(i), [(a, 0., 0.), (b, 0., 0.), (b, 0., 2.3), (a, 0., 2.3)],
                           (0., -1., 0.), "wall")
             for i, (a, b) in enumerate(((-6., -4.4), (-3.6, -.4), (.4, 3.6), (4.4, 6.)))]
    rays = tuple(SimpleNamespace(capture_id="depth", origin_W=(x, -1.5, .35), endpoint_W=(x, 1.5, .35),
                                 return_kind="hit") for x in (-4., 0., 4.))
    return SimpleNamespace(key=SnapshotKey("m", "s", 1, end_offset, 100, 1, "config"), frame_id="map",
                           voxel_m=.1, grid_origin_W=(0., 0., 0.), anchors={"body": np.eye(4)},
                           surfaces=(floor, *walls), objects=(), rays=rays, voxels=(), dynamic_tracks=(),
                           changed_bounds_W=(), coverage=SimpleNamespace(trajectory_xyz=()))


class Routes:
    """受控规划及执行端口，记录调用并可模拟报价后地图改变。"""

    def __init__(self):
        self.executions = []
        self.status = "reachable"
        self.pre_dispatch = None

    def plan_to_region(self, target, start, footprint, snapshot):
        goal = target.candidates_xyz[0]
        if self.pre_dispatch:
            self.pre_dispatch()
        return SimpleNamespace(status=self.status, reason="fixture_plan", snapshot_key=snapshot.key,
                               route_id="quoted", waypoints_xyz=(start, goal), goal_pose=goal,
                               doorway_ids=(target.target_id,) if target.reason == "cross" else (),
                               geodesic_m=math.dist(start, goal))

    def execute_route(self, route):
        self.executions.append(route)
        return {"status": "reached", "seq": len(self.executions)}


class LayoutToolsRegression(unittest.TestCase):
    def setUp(self):
        self.history = LayoutHistory()
        self.early = self.history.publish(corridor(11))
        self.routes = Routes()
        self.start = (0., -1., .32)
        self.world = SimpleNamespace(layout_port=self.history, layout_planner=self.routes,
                                     layout_footprint=None, layout_executor=self.routes,
                                     agent_pose=lambda: (self.start, 0., None))
        self.ctx = SimpleNamespace(daemon=self.world)

    def nav(self, **args):
        return handle_navigate_to(self.ctx, ToolCall("n", "navigate_to", args))

    def query(self, **args):
        return handle_query_world(self.ctx, ToolCall("q", "query_world", args))

    def test_approach_and_cross_are_different_receipts(self):
        door = next(d for d in self.early.doors if d.doorway_id == "D3")
        self.assertIsNone(door.far_anchor)
        first = self.nav(doorway_id="D3").payload
        self.assertEqual(first["status"], "reachable")
        self.assertEqual(self.routes.executions[-1].goal_pose, door.near_anchor)
        second = self.nav(doorway_id="D3", intent="cross").payload
        self.assertEqual(second["status"], "approach_only")
        self.assertEqual(second["execution"]["status"], "reached")
        self.assertIn("reminders", second)
        later = self.history.publish(corridor(12, True))
        updated = next(d for d in later.doors if d.doorway_id == "D3")
        crossed = self.nav(doorway_id="D3", intent="cross").payload
        self.assertEqual(crossed["status"], "reachable")
        self.assertEqual(self.routes.executions[-1].goal_pose, updated.far_anchor)
        self.start = updated.far_anchor
        self.assertEqual(self.nav(doorway_id="D3").payload["status"], "reachable")
        self.assertEqual(self.routes.executions[-1].goal_pose, updated.far_anchor)
        self.assertEqual(self.nav(room_id=updated.from_room).payload["status"], "reachable")

    def test_historical_replay_and_late_commit(self):
        early = self.query(mode="layout", as_of_ns=100, pose_revision=1, end_offset=11).payload
        self.history.publish(corridor(12, True))
        self.world.agent_pose = lambda: self.fail("历史查询读取了当前姿态")
        repeat = self.query(mode="layout", as_of_ns=100, pose_revision=1, end_offset=11).payload
        self.assertEqual(early, repeat)
        self.assertEqual(early["slice"], asdict(self.early.snapshot_key))
        self.assertTrue(all(d["to_room"] is None for d in early["doors"]))
        self.assertTrue(all(d["to_room"] for d in self.query(mode="layout", as_of_ns=100,
                                                              pose_revision=1, end_offset=12).payload["doors"]))
        self.assertEqual(self.query(mode="layout", as_of_ns=100, pose_revision=1,
                                    end_offset=9).payload["status"], "unknown")
        self.assertTrue(self.query(mode="relations", as_of_ns=True, pose_revision=1).is_error)
        self.assertTrue(self.query(mode="relations", as_of_ns=1, pose_revision=1, end_offset=2**63).is_error)

    def test_historical_query_cannot_allocate_or_reuse_live_door_ids(self):
        early, late = corridor(11), corridor(13)
        # 更新后仅剩最右的门，其余两门移出已观测范围。
        late.surfaces = (late.surfaces[0], *late.surfaces[-2:])
        history_only = corridor(12)
        history_only.key = replace(history_only.key, as_of_ns=50)
        history_only.surfaces = ()
        source = SimpleNamespace(head=early)
        source.latest = lambda: source.head
        source.slice = lambda as_of_ns, pose_revision, end_offset=None: history_only
        history = LayoutHistory(source)
        first = history.latest()
        did = max(first.doors, key=lambda d: d.center_xy[0]).doorway_id
        archived = history.slice(50, 1, end_offset=12)
        self.assertFalse(archived.doors)
        source.head = late
        self.assertEqual([d.doorway_id for d in history.latest().doors], [did])
        self.assertIs(archived, history.slice(50, 1, end_offset=12))

    def test_append_with_shared_measurements_keeps_geometry_and_advances_prefix(self):
        old = self.early.source_snapshot
        new = SimpleNamespace(**{**vars(old), "key": replace(old.key, end_offset=12)})
        view = self.history.publish(new)
        self.assertEqual(view.snapshot_key.end_offset, 12)
        self.assertIs(view.source_snapshot, new)
        self.assertIs(view.layers, self.early.layers)
        self.assertIs(self.history.slice(100, 1, end_offset=11), self.early)
        changed = SimpleNamespace(**{**vars(new), "key": replace(new.key, end_offset=13), "rays": ()})
        newest = self.history.publish(changed)
        self.assertIsNot(newest.layers, view.layers)

    def test_blocked_unknown_stale_do_not_move(self):
        for status in ("blocked", "unknown", "stale"):
            self.routes.status = status
            result = self.nav(doorway_id="D3").payload
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["geodesic_m"])
        self.routes.status = "reachable"
        self.routes.pre_dispatch = lambda: self.history.publish(corridor(12, True))
        self.assertEqual(self.nav(doorway_id="D3").payload["status"], "stale")
        for args in ({"room_id": "R1", "doorway_id": "D3"}, {"target_id": "M1", "xyz": [0, 0, 0]},
                     {"doorway_id": "D3", "intent": "open"}, {"room_id": "R1", "intent": "cross"}):
            self.assertTrue(self.nav(**args).is_error)
        self.assertFalse(self.routes.executions)
        self.assertTrue(AdvisoryFinishHook(self.world, "lamp")(ToolCall("f", "finish_task", {})).allowed)

    def test_execution_requires_arrival_before_reporting_distance(self):
        for code in ("failed", "partial", "accepted", "stale", "blocked"):
            with self.subTest(code=code):
                self.routes.execute_route = lambda route: {"status": code, "reason": "interrupted"}
                result = self.nav(doorway_id="D3").payload
                self.assertEqual(result["status"], code if code in ("blocked", "stale") else "unknown")
                self.assertEqual(result["execution"]["status"], code)
                self.assertIsNone(result["geodesic_m"])

    def test_new_observation_requotes_from_measured_position_once_per_prefix(self):
        first = self.start
        mid = (0., -.8, .32)
        starts = []

        def execute(route):
            starts.append(route.waypoints_xyz[0])
            if len(starts) == 1:
                self.history.publish(corridor(12))
                return {"status": "stale", "reason": "route_snapshot_changed", "robot_xyz": mid}
            return {"status": "reached"}

        self.routes.execute_route = execute
        result = self.nav(doorway_id="D3").payload
        self.assertEqual(result["status"], "reachable")
        self.assertEqual(starts, [first, mid])
        self.assertEqual(result["quote_start_xyz"], list(mid))
        self.assertEqual(result["slice"]["end_offset"], 12)
        self.assertEqual(result["replans"], 1)
        self.routes.execute_route = lambda route: {"status": "stale", "reason": "route_snapshot_changed",
                                                   "robot_xyz": mid}
        stale = self.nav(doorway_id="D3").payload
        self.assertEqual(stale["status"], "stale")
        self.assertIsNone(stale["geodesic_m"])

    def test_budgets_and_independent_rank_slots(self):
        edge = SpatialRelation("主体" * 36, "next_to", "物件" * 36, ("e",), 1, None, 1)
        view = replace(self.early, relations=tuple(replace(edge, subject_id=edge.subject_id + str(i))
                                                   for i in range(500)))
        self.world.layout_port = SimpleNamespace(latest=lambda: view)
        for mode in ("layout", "relations"):
            result = self.query(mode=mode, top_k=32).payload
            self.assertTrue(result["truncated"])
            self.assertEqual(result["total"]["relations"], 500)
            for ascii_only in (True, False):
                serial = json.dumps(result, ensure_ascii=ascii_only)
                self.assertLessEqual(len(serial.encode("utf-8")), 5600)
                self.assertLessEqual(len(serial), 5600)
        candidates = [{"id": f"D{i}"} for i in range(20)] + [{"id": f"M{i}"} for i in range(1, 13)]
        self.assertEqual([r["id"] for r in format_agent_candidates(candidates)], [f"M{i}" for i in range(1, 13)])

    def test_requote_after_measured_crossing_keeps_the_original_far_stance(self):
        known = self.history.publish(corridor(12, True))
        door = next(d for d in known.doors if d.doorway_id == "D3")
        self.start = door.near_anchor
        mid = tuple(.25*a + .75*b for a, b in zip(door.near_anchor, door.far_anchor))
        quotes = []

        def execute(route):
            quotes.append(route)
            if len(quotes) == 1:
                self.history.publish(corridor(13, True))
                return {"status": "stale", "reason": "route_snapshot_changed", "robot_xyz": mid,
                        "observed_path_xyz": (self.start, mid)}
            return {"status": "reached"}

        self.routes.execute_route = execute
        outcome = self.nav(doorway_id="D3", intent="cross").payload
        self.assertEqual(outcome["status"], "reachable")
        self.assertEqual([r.goal_pose for r in quotes], [door.far_anchor, door.far_anchor])
        self.assertEqual(quotes[-1].waypoints_xyz[0], mid)
        self.assertEqual(quotes[-1].doorway_ids, ())

    def test_fingerprint_and_immutable_global_local_images(self):
        fingerprint = self.early.room_fingerprint("R1")
        self.assertEqual(fingerprint.snapshot_key, self.early.snapshot_key)
        self.assertEqual(len(fingerprint.door_positions), 3)
        self.assertGreater(fingerprint.observed_area_m2, 20)
        self.assertTrue(fingerprint.observed_outer_xy)
        self.assertTrue(self.early.anchor_constellation("R1").anchors)
        with TemporaryDirectory() as folder:
            for extent in (None, 3.):
                out = Path(folder) / ("global.png" if extent is None else "local.png")
                def draw(view):
                    return render_floorplan(out, {}, .1, (), self.start, 0., (), half_extent=extent, layout=view)
                old = draw(self.early)
                before = old.read_bytes()
                newer = draw(self.history.publish(corridor(12, True)))
                self.assertNotEqual(old, newer)
                self.assertEqual(before, old.read_bytes())
                with Image.open(old) as png:
                    self.assertEqual(png.format, "PNG")
