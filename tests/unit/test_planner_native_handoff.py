"""原生有向图、三态块回执和重复里程计撤销的 CPU 验收。"""
from dataclasses import asdict
from pathlib import Path
import math
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.planning.map_view import SnapshotKey
from embodied_navigation.planning.pct.measured_tomogram import MeasuredPctPlanner
from embodied_navigation.planning.scan_handoff import MapSliceCursor, ReferenceHandoff, map_token
from embodied_navigation.planning.scan_source import stage_scan_source
from embodied_navigation.project import project_root
from embodied_navigation.simulation.dynanav.pct_scan_waypoints import ContinuousScanFollower, PctScanWaypointTracker
from embodied_navigation.simulation.dynanav.planner_map_bridge import PlannerMapBridge, check_trajectory, write_voxel_block


def snapshot(offset, blocked=False):
    key = SnapshotKey("office", "session", 0, offset, 10_000_000_000, 1, "config")
    ring = ((-1.,-1.,0.), (3.,-1.,0.), (3.,1.,0.), (-1.,1.,0.))
    floor = dict(surface_id="floor", anchor_id="wall", role="floor", state="verified",
                 local_polygon=ring, holes=(), normal_W=(0.,0.,1.), offset_W=0.,
                 support_bounds_W=(ring[0],ring[2]))
    free = [dict(cell=(x,y,z), occupancy="free", state=None)
            for x in range(-4,12) for y in range(-4,4) for z in range(1,4)]
    if blocked:
        free.append(dict(cell=(1,0,1), occupancy="occupied", state="candidate"))
    return dict(key=asdict(key), frame_id="map", clock_id="sim", grid_origin_W=(0.,0.,0.),
                voxel_m=.25, anchors={"wall":np.eye(4).tolist()}, surfaces=[floor], voxels=free,
                objects=[], rays=[], dynamic_tracks=[], changed_bounds_W=[], coverage={})


class NativePlannerHandoffTests(unittest.TestCase):
    def test_native_search_distinguishes_same_xy_nearby_layers_and_direction(self):
        node = lambda x,z,s: SimpleNamespace(xyz=(x,.05,z), surface_id=s, traversable=True)
        low, high = (0,0,"low"), (0,0,"high")
        step = (1,0,"stair")
        adjacency = {low:(step,), step:(high,), high:()}
        view = SimpleNamespace(key=SnapshotKey.from_key(snapshot(1)["key"]), resolution_m=.1,
                               grid_origin_W=(0.,0.,0.), neighbors=adjacency.__getitem__,
                               sweep_reason=lambda p,q,a,b: None,
                               columns={(0,0):(node(.05,0.,"low"),node(.05,.05,"high")),
                                        (1,0):(node(.15,.025,"stair"),)})
        plan = MeasuredPctPlanner.from_slice(view)
        start, goal = [.05,.05,.32], [.05,.05,.37]
        ascent = plan.plan(start,goal)
        self.assertTrue(ascent["found"])
        self.assertEqual(len(ascent["body_path_xyz"]),3)
        self.assertFalse(plan.plan(goal,start)["found"])

    def test_unchanged_odometry_preempts_old_curve_and_refuses_late_reply(self):
        with tempfile.TemporaryDirectory() as directory:
            box = Path(directory) / "run" / "interactive"
            adapter = PctScanWaypointTracker(dict(slam_pose_source="livo_post_vio", speed_mps=.4,
                motion_end_s=None, interactive_mailbox=str(box)))
            original = snapshot(1)
            PlannerMapBridge(box).publish(original)
            goal = [2.,.125,.32]
            adapter._handle_request(dict(version=1,run_id="run",seq=1,action="goto",
                pose_source="livo_post_vio",goal_xyz_m=goal))

            def tick(t):
                return adapter.tick(current_sim_s=t, odom_stamp_s=t,position=[.125,.125,.32],
                    quat_wxyz=[1.,0.,0.,0.], estimated_velocity=None, measured_yaw_rate=0.,
                    ready=True, now_wall=t, arrival_wall=t, frame_id="map", child_frame_id="body",
                    pose_source="livo_post_vio")[0]

            self.assertEqual(tick(10.),[0.,0.,0.])
            msg = dict(version=1, **adapter.tracker.identity, revision=1, snapshot_key=original["key"],
                       status="tracking", points_xyz_m=[[.125,.125,.32],goal],
                       provenance=dict(local_planner="native_SCAN"))
            atomic_write_json(box / "planner_path.json", msg)
            self.assertGreater(tick(10.1)[0],0.)
            updated = snapshot(2, blocked=True)
            PlannerMapBridge(box).publish(updated)
            self.assertEqual(tick(10.1),[0.,0.,0.])
            atomic_write_json(box / "planner_path.json", dict(msg,revision=3))
            self.assertEqual(tick(10.2),[0.,0.,0.])
            cursor = MapSliceCursor(box)
            self.assertTrue(cursor.matches(updated["key"]))
            atomic_write_json(box / "planner_map_slice.json", original)
            self.assertFalse(cursor.matches(original["key"]))

    def test_stale_terminal_and_foreign_file_cannot_revoke_current_route(self):
        with tempfile.TemporaryDirectory() as directory:
            box = Path(directory) / "run" / "interactive"
            box.mkdir(parents=True)
            bridge = PlannerMapBridge(box)
            first, latest = snapshot(1), snapshot(2)
            bridge.publish(first)
            bridge.publish(latest)
            before = bridge.cursor.path.stat().st_ino
            with self.assertRaisesRegex(ValueError, "stale_planner_map_publication"):
                PlannerMapBridge(box).publish(first)
            self.assertEqual(before, bridge.cursor.path.stat().st_ino)
            follower = ContinuousScanFollower(box, dict(run_id="run", seq=1), [2.,0.,.32],
                                               speed=.4, motion_end=None)
            msg = dict(version=1, run_id="run", seq=1, revision=2, status="tracking",
                       snapshot_key=latest["key"], points_xyz_m=[[0.,0.,.32],[2.,0.,.32]],
                       provenance=dict(local_planner="native_SCAN"))
            atomic_write_json(box / "planner_path.json", msg)
            follower._read_path()
            atomic_write_json(box / "planner_path.json", dict(msg, status="failed",
                              revision=3, snapshot_key=first["key"]))
            follower._read_path()
            self.assertIsNone(follower.failure)
            self.assertEqual(follower.revision, 2)
            new = snapshot(1)
            new["key"]["session_id"] = "next_session"
            bridge.publish(new)
            with self.assertRaisesRegex(ValueError, "stale_planner_map_publication"):
                PlannerMapBridge(box).publish(latest)
            atomic_write_json(bridge.cursor.path, dict(new,run_id="another_run"))
            self.assertFalse(bridge.cursor.matches(new["key"]))

    def test_single_point_reverse_and_rotating_footprint_brake(self):
        with tempfile.TemporaryDirectory() as directory:
            box = Path(directory) / "run" / "interactive"
            tracker = PctScanWaypointTracker(dict(slam_pose_source="livo_post_vio", speed_mps=.4,
                motion_end_s=None, interactive_mailbox=str(box)))
            view = tracker.map_bridge.publish(snapshot(1,True))
            stamp = view.key.as_of_ns
            self.assertIsNotNone(check_trajectory(view, [(0.30,.12,.32)], [0.], stamp, .32, 0.))
            trajectory = [(-.4,.1,.32),(-.3,.1,.32)]
            self.assertIsNone(check_trajectory(view, trajectory, [0.,.1], stamp, .32, 0.))
            self.assertIsNotNone(check_trajectory(view, trajectory, [0.,.1], stamp, .32, 1.))
            e = dict(aligned_position_xyz_m=[-.05,.125,.32],aligned_yaw_rad=math.pi/2,
                     current_sim_s=10.,frame_id="map",odom_stamp_s=10.)
            self.assertIsNone(tracker._command_sweep(view,e,(0.,.05,0.)))
            self.assertEqual(tracker._command_sweep(view,e,(0.,0.,.1)), "static_obstacle")
            e.update(aligned_position_xyz_m=[-.24,.125,.32],aligned_yaw_rad=math.pi)
            self.assertIsNone(tracker._command_sweep(view,e,(.65,0.,0.)))
            self.assertIsNotNone(tracker._command_sweep(view,e,(-.65,0.,0.)))

    def test_configured_read_only_source_publishes_once_and_refreshes_before_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root/"source.json"
            source = snapshot(1)
            atomic_write_json(file, source)
            adapter = PctScanWaypointTracker(dict(slam_pose_source="livo_post_vio", speed_mps=.4,
                motion_end_s=None, map_slice_path=str(file), interactive_mailbox=str(root/"run"/"interactive")))
            def tick(stamp):
                return adapter.tick(stamp, stamp, [.125,.125,.32], [1.,0.,0.,0.], None, 0., True,
                                    stamp, stamp, frame_id="map",child_frame_id="body",pose_source="livo_post_vio")
            tick(10.)
            path = adapter.map_bridge.cursor.path
            self.assertTrue(MapSliceCursor(path.parent).matches(source["key"]))
            identity = path.stat().st_ino
            tick(10.1)
            self.assertEqual(identity, path.stat().st_ino)
            atomic_write_json(file, snapshot(2,True))
            tick(10.1)
            self.assertEqual(adapter.map_bridge.cursor.key()["end_offset"], 2)
            file.unlink()
            self.assertEqual(tick(10.2)[1]["reason"], "planner_map_source_unavailable")

    def test_health_refresh_with_identical_geometry_key_changes_stop_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            data = snapshot(1)
            stamp = data["key"]["as_of_ns"]
            data["dynamic_tracks"] = [dict(instance_id="moving", anchor_id="wall", state="candidate",
                measured_ns=stamp, available_ns=stamp, valid_until_ns=None, local_box=((.5,.44,.1),(.7,.50,.4)),
                velocity_W=(0.,0.,0.), covariance=None, forecast=[], clear_evidence_ids=[])]
            health = dict(stamp_ns=stamp, available_ns=stamp, valid_until_ns=None, epoch=0,
                pose_revision=1, frame_id="map", source_snapshot_key=data["key"], T_world_body=np.eye(4).tolist(),
                reference_point_B=(0.,0.,0.), tangent_order="rot_B_trans_W", perturbation_side="right",
                tracking_status_after_aid="tracked", covariance_valid=True, covariance_6x6=np.zeros(36).tolist())
            box = Path(directory)
            writer, reader = PlannerMapBridge(box), PlannerMapBridge(box)
            writer.publish(data, pose_health=health)
            def refusal():
                view = reader.refresh()
                return check_trajectory(view,[(.6,.125,.32)], [0.], stamp, .32, 0., pose_health=reader.pose_health)
            self.assertIsNone(refusal())
            covariance = np.zeros((6,6))
            covariance[4,4] = .10**2
            writer.publish(data,pose_health=dict(health, covariance_6x6=covariance.ravel().tolist()))
            self.assertEqual(refusal(), "dynamic_obstacle")
            writer.publish(data,pose_health=dict(health, tracking_status_after_aid="lost"))
            self.assertEqual(refusal(), "localization_lost")

    def test_native_block_reader_returns_three_states_and_consumed_key(self):
        with tempfile.TemporaryDirectory() as directory:
            box = Path(directory)
            data = snapshot(3, blocked=True)
            snap = PlannerMapBridge(box).publish(data)
            filename = box / "cells.bin"
            write_voxel_block(filename,snap,(.5,0.,.3))
            staged = stage_scan_source(project_root() / "third_party/scan",box / "stage")
            cpp = box / "query.cpp"
            cpp.write_text("""#include <plan_env/planner_voxel_block.h>
#include <iostream>
int main(int argc,char **argv) {
    PlannerVoxelBlock block;
    if (block.query({0.,0.,0.},true) != -1) return 1;
    block.load(argv[1]);
    std::cout << block.token << " " << block.query({.375,.125,.375},false)
              << " " << block.query({1.125,.125,.375},false)
              << " " << block.query({.125,2.125,.375},false)
              << " " << block.query({100.,0.,0.},true);
}
""")
            flags = subprocess.check_output(["pkg-config","--cflags","eigen3"],text=True).split()
            exe = box / "query"
            subprocess.run(["c++","-std=c++17","-I",str(staged / "plan_env/include"),
                            *flags,str(cpp),"-o",str(exe)],check=True)
            result = subprocess.check_output([str(exe),str(filename)],text=True).split()
            self.assertEqual(result,[map_token(data["key"]),"1","0","-1","-1"])

    def test_scoped_consumption_requires_block_digest_and_pose_revision(self):
        key = snapshot(1)["key"]
        req = dict(run_id="run",seq=1,frame_id="map",snapshot_key=key)
        handoff = ReferenceHandoff(req,12,"nonce",0.,5.)
        handoff.sent_body_pose(100,(0.,0.,.3))
        info = dict(schema="r85_scan_child_odometry_consumed/v1",run_id="run",planner_epoch=1,
                    planner_pid=12,localization_generation=1,startup_nonce="nonce",
                    source_frame_id="map",have_odom=True,source_stamp_ns=100)
        self.assertFalse(handoff.consume_ack(info))
        self.assertFalse(handoff.consume_ack(dict(info,consumed_map_token=map_token(snapshot(2)["key"]))))
        self.assertFalse(handoff.consume_ack(dict(info,consumed_map_token=map_token(key),localization_generation=0)))
        self.assertTrue(handoff.consume_ack(dict(info,consumed_map_token=map_token(key))))
