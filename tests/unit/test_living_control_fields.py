"""公开运动邮箱的结构契约。只使用无仿真依赖的原生请求构造器。"""

from pathlib import Path
import unittest

from embodied_navigation.navigation.yaw_action import yaw_config
from embodied_navigation.planning.exploration.waypoint_mailbox import build_request
from embodied_navigation.simulation.street.living import boundary


class PublicControlFields(unittest.TestCase):
    capture = Path("capture")
    source = "livo_post_vio"

    def verify(self, row, name="observation.json"):
        boundary.check_public(row, boundary.keywords({"actors": []}), self.source)
        boundary.verify_mail_source(name, row, self.capture, self.source)

    def observation(self):
        pose = dict(source=self.source, map_frame="dynanav_lio_map", sensor_frame="go2_imu",
                    stamp_s=.5, stamp_ns=500_000_000, fresh=True, position_xyz_m=[1, 2, 0], yaw_rad=.2)
        return dict(pose=pose, run_id=self.capture.name, pose_source=self.source, source_ns=pose["stamp_ns"],
                    no_gt_pose_used=True, odom_stamp_s=.5, frame_id=pose["map_frame"], child_frame_id="go2_imu")

    def test_director_columns_and_extra_numeric_records_are_private(self):
        row = self.observation()
        self.verify(row)
        for extra in (dict(props=[[0]*7]), dict(root=[[0]*3]), dict(clips=[0]),
                      dict(events=[dict(kind="assistance", sim_time_s=.5, xyz_m=[1, 2, 3])]),
                      dict(aux=[[0]*7]), dict(pose=dict(row["pose"], extra=[0]*7)),
                      dict(waypoints=dict(last_result=dict(extra=1))),
                      dict(command=dict(last_request=[0, 0, 0, 0])),
                      dict(active_waypoint=dict(goal_xyz_m=[1, 2, {"note": 3}])),
                      dict(reason='{"extra": 1}')):
            with self.subTest(keys=list(extra)), self.assertRaises(ValueError):
                self.verify(dict(row, **extra))

    def test_extended_control_records_and_directional_cancel(self):
        for action, fields in (("goto", {"reverse": True, "preempt": True}),
                               ("maneuver", {"duration_s": 1., "body_forward_mps": .2}),
                               ("yaw", {"delta_yaw_rad": .25}), ("cancel", {}), ("stop", {})):
            row = build_request(action=action, seq=7, pose_source=self.source, created_wall_s=2.,
                                run_id=self.capture.name, goal=[1., 0., 0.], extra=dict(fields, action_epoch=3))
            for name in ("request.json", "waypoint-inbox/000007.json"):
                self.verify(dict(row, delivery="inbox"), name)
                with self.assertRaises(ValueError):
                    self.verify(dict(row, extra=1), name)
        receipt = dict(run_id=self.capture.name, seq=7, event="action_cancelled", cancelled_by_epoch=3,
                       cancelled_by_seq=8, action="goto", command=[0., 0., 0.], run_continues=True)
        self.verify(receipt, "receipts.jsonl")
        with self.assertRaises(ValueError):
            self.verify(dict(receipt, extra=42), "receipts.jsonl")

    def test_yaw_completion_and_planner_reference_are_allowed(self):
        complete = dict(yaw_config({}), max_sim_age_s=.25, max_wall_age_s=.5)
        params = dict(target_yaw_rad=1., frame_id="dynanav_lio_map", yaw_rate_rps=.15)
        row = self.observation()
        row["yaw_action"] = dict(seq=4, target_yaw_rad=1., parameters=params, completion=complete, action_epoch=1)
        row["rotation_space"] = dict(status="clear", source=dict(body_stamp_ns=500_000_000), occupancy=0)
        row["waypoints"] = dict(last_result=dict(event="yaw_accepted", parameters=params, completion=complete))
        row["planner_reference"] = dict(revision=1, samples=5, source_stamp_s=.5,
                                        provenance=dict(local_planner="native_SCAN", global_planner="native_PCT_Astar"),
                                        provenance_record=dict(file="planner_provenance.jsonl", offset_bytes=0,
                                                               length_bytes=1, sha256="0"*64))
        self.verify(row)
        with self.assertRaises(ValueError):
            self.verify(dict(row, rotation_space={"source": {"root": [[0]*3]}}))

    def test_planner_diagnostics_cannot_embed_private_actor_or_prop_tables(self):
        with self.assertRaises(ValueError):
            boundary.check_public(dict(trace=dict(kind="assistance", sim_time_s=1., xyz_m=[1, 2, 0])), ())
        for field in ("props", "root", "clips", "links", "link_paths", "events", "optical_trust", "ghost_kind"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                boundary.check_public(dict(metadata={field: [1]}), ())

    def test_scan_rotation_source_must_describe_only_its_measured_inputs(self):
        row = self.observation()
        source = dict(body_stamp_ns=500_000_000, body_quaternion_xyzw=[0., 0., 0., 1.], map_revision=2)
        space = dict(run_id=self.capture.name, status="blocked", source=source, checked_arc={"queries": 3},
                     frame_id="dynanav_lio_map", child_frame_id="go2_imu", query={"map_min": [0, 0, -2]})
        self.verify(space, "planner_yaw_space.json")
        self.verify(dict(row, rotation_space=space))
        for extra in ({"more": [17., 22., 1.]}, {"body_quaternion_xyzw": [0., 0., 0., 1., 42.]}):
            with self.assertRaises(ValueError):
                self.verify(dict(row, rotation_space=dict(space, source=dict(source, **extra))))
