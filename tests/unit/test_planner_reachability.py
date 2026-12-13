"""验证同起点批量报价、门洞必经顺序、旧版本和无解度量口径。"""

from dataclasses import asdict, replace
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.planning.map_view import PlannerMapView, snapshot_from_dict
from embodied_navigation.planning.reachability import (
    LayoutRoutePlanner, PlanResult, PlanningTarget, RouteResult, assess_targets, plan_to_region,
)
from embodied_navigation.planning.support_layers import RobotProfile


class ReachabilityTests(unittest.TestCase):
    def setUp(self):
        self.profile = RobotProfile(radius_m=.03, height_m=.25)
        floor = [(0., 0., 0.), (1.8, 0., 0.), (1.8, 1.2, 0.), (0., 1.2, 0.)]
        rows = [dict(cell=(x, y, z), occupancy="free", state=None)
                for x in range(9) for y in range(6) for z in (1, 2)]
        rows.append(dict(cell=(4, 2, 1), occupancy="occupied", state="candidate"))
        self.source = snapshot_from_dict(dict(
            key=dict(map_id="lab", session_id="s", epoch=0, end_offset=8, as_of_ns=50,
                     pose_revision=1, config_digest="test"),
            frame_id="map", clock_id="sensor", grid_origin_W=(0, 0, 0), voxel_m=.2,
            anchors={"a": np.eye(4).tolist()},
            surfaces=[dict(surface_id="floor", anchor_id="a", state="verified", role="floor",
                           normal_W=(0., 0., 1.), offset_W=0., support_bounds_W=(floor[0], floor[2]),
                           local_polygon=floor, holes=())], objects=(), rays=(), voxels=rows,
            coverage={}, changed_bounds_W=(), dynamic_tracks=()))
        self.builder = PlannerMapView(self.profile)
        self.view = self.builder.update(self.source)
        self.start = (.3, .5, 0.)
        self.goal = (1.5, .5, 0.)
        self.target = PlanningTarget("F", "Frontier", candidates_xyz=(self.goal,))

    def test_five_statuses_agree_and_distances_are_measured(self):
        targets = (self.target,
                   PlanningTarget("D", "Doorway", near_anchor=self.start),
                   PlanningTarget("blocked", candidates_xyz=((.9, .5, 0.),)),
                   PlanningTarget("unknown", candidates_xyz=((.9, .5, 2.),)),
                   replace(self.target, snapshot_key=replace(self.view.key, end_offset=7)))
        assessments = assess_targets(self.view, self.start, targets, self.profile, 50)
        self.assertEqual([q.status for q in assessments], ["reachable", "approach_only", "blocked", "unknown", "stale"])
        for q, t in zip(assessments, targets):
            route = plan_to_region(self.view, self.start, t, self.profile, 50, request_id="drive")
            self.assertIsInstance(route, PlanResult)
            self.assertIs(PlanResult, RouteResult)
            self.assertEqual((q.status, q.path_length_m, q.snapshot_key), (route.status, route.geodesic_m, self.view.key))
            if route.status in ("blocked", "unknown", "stale"):
                self.assertIsNone(route.geodesic_m)
                self.assertFalse(route.waypoints_xyz)
        q = assessments[0]
        self.assertGreater(q.path_length_m, self.goal[0] - self.start[0])
        self.assertAlmostEqual(q.travel_time_s, q.path_length_m / self.profile.speed_m_s)
        self.assertIn("a", q.dependencies)

    def test_door_cannot_claim_far_room_via_different_door(self):
        near = (.5, .5, 0.)
        target = SimpleNamespace(target_id="D", status="resolved", reason="cross", near_anchor=near,
                                 far_anchor=self.goal, evidence_refs=("jamb",), candidates_xyz=(self.goal,),
                                 snapshot_key=self.source.key)
        route = LayoutRoutePlanner(self.builder).plan_to_region(target, self.start, self.profile, self.source)
        self.assertEqual(route.status, "approach_only")
        self.assertEqual(route.goal_pose, near)
        self.assertEqual(route.doorway_ids, ())
        target.near_anchor, target.far_anchor = (.5, .9, 0.), (1.3, .9, 0.)
        route = LayoutRoutePlanner(self.builder).plan_to_region(target, self.start, self.profile, self.source)
        self.assertEqual(route.status, "reachable")
        self.assertEqual(route.doorway_ids, ("D",))
        self.assertIn("jamb", route.dependencies)

    def test_live_layout_port_rejects_previously_valid_slice(self):
        port = LayoutRoutePlanner(self.builder)
        self.assertEqual(port.plan_to_region(self.target, self.start, None, self.source).status, "reachable")
        newer = dict(self.source)
        newer["key"] = asdict(replace(self.view.key, end_offset=9))
        self.builder.update(snapshot_from_dict(newer))
        old = port.plan_to_region(self.target, self.start, None, self.source)
        self.assertEqual((old.status, old.geodesic_m, old.waypoints_xyz), ("stale", None, ()))

    def test_room_suggestion_alone_cannot_certify_object_visibility(self):
        target = SimpleNamespace(target_id="chair", snapshot_key=self.view.key, status="resolved",
                                 reason="object", candidates_xyz=(self.start,))
        route = plan_to_region(self.view, self.start, target, self.profile, 50)
        self.assertEqual((route.status, route.geodesic_m), ("unknown", None))
        target.status, target.reason = "stale", "target_split"
        stale = plan_to_region(self.view, (50., 50., 0.), target, self.profile, 50)
        self.assertEqual((stale.status, stale.reason), ("stale", "target_split"))

    def test_unobserved_cut_is_unknown(self):
        raw = dict(self.source)
        raw["key"] = asdict(replace(self.view.key, end_offset=9))
        raw["voxels"] = tuple(row for row in self.source.voxels if row.cell[0] != 4)
        view = self.builder.update(snapshot_from_dict(raw))
        route = plan_to_region(view, self.start, self.target, self.profile, 50)
        self.assertEqual((route.status, route.geodesic_m), ("unknown", None))

    def test_degraded_pose_and_search_budget(self):
        health = SimpleNamespace(epoch=0, pose_revision=1, frame_id="map", stamp_ns=49, available_ns=50,
                    valid_until_ns=60, tracking_status_after_aid="aided", covariance_valid=True,
                    T_world_body=np.eye(4), reference_point_B=(0., 0., 0.), perturbation_side="right",
                    tangent_order="rot_B_trans_W", covariance_6x6=np.diag([0, 0, 0, 4., 4., 0]).ravel())
        route = plan_to_region(self.view, self.start, self.target, self.profile, 50, pose_health=health)
        self.assertEqual((route.status, route.reason), ("blocked", "localization_margin"))
        expired = plan_to_region(self.view, self.start, self.target, self.profile, 61, pose_health=health)
        self.assertEqual(expired.status, "stale")
        health.source_snapshot_key = replace(self.view.key, map_id="other")
        foreign = plan_to_region(self.view, self.start, self.target, self.profile, 50, pose_health=health)
        self.assertEqual(foreign.status, "stale")
        limited = plan_to_region(self.view, self.start, self.target, self.profile, 50, max_nodes=1)
        self.assertEqual((limited.status, limited.geodesic_m), ("unknown", None))
