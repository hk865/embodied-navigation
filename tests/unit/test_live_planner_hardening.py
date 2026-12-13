"""覆盖跨进程规划切片发布、控制撤回以及动态障碍的世界系投影。"""
from dataclasses import asdict, replace
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.verified_map.live_shm import LivePlannerShm
from embodied_navigation.localization_mapping.verified_map.types import DynamicTrackSnapshot
from embodied_navigation.planning.map_view import SnapshotKey
from embodied_navigation.planning.scan_handoff import map_token
from embodied_navigation.planning.scan_source import stage_scan_source
from embodied_navigation.project import project_root
from embodied_navigation.simulation.dynanav.pct_scan_waypoints import ContinuousScanFollower, PctScanWaypointTracker
from embodied_navigation.simulation.dynanav.pct_scan_worker import commit_planner_files, try_hot_update_worker_slice
from embodied_navigation.simulation.dynanav.planner_map_bridge import (
    PlannerMapBridge, planner_layer_distances, check_trajectory, planner_generation, write_live_planner_shm,
    write_voxel_block,
)
from scan_worker_acceptance_fixtures import WorkerRig


class LivePlannerHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.box = Path(self.tmp.name) / "run" / "interactive"
        self.box.mkdir(parents=True)
        self.live = self.box / "live_planner_local.shm"
        self.block = self.box / "scan_planner_voxels.bin"
        self.bridge = PlannerMapBridge(self.box)
        self.points = [[.1, .1, .32], [2., .1, .32]]
        self.req = dict(run_id="run", seq=1, frame_id="map")
        self.follower = ContinuousScanFollower(self.box, self.req, self.points[1], speed=.4, motion_end=None)
        child = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
        self.initial = self.publish(1)
        self.state = dict(request=self.req, child=child, map_key=asdict(self.initial.key),
                          last_samples=self.points, last_times=[0., 4.75], prev_T_world_odom=np.eye(4))
        self.addCleanup(self.close_writer)

    def close_writer(self):
        if self.state.get("live_shm_writer") is not None:
            self.state["live_shm_writer"].close()

    def publish(self, offset, *, blocked=False, empty=False, valid_until_ns=None, **changes):
        key = SnapshotKey("building", "session", 0, offset, 9_000_000_000 + offset, 1, "cfg")
        voxels = [dict(cell=(x, y, 0), occupancy="occupied", state="candidate")
                  for x in range(-4, 18) for y in range(-4, 4)]
        if blocked:
            voxels.append(dict(cell=(7, 1, 1), occupancy="occupied", state="candidate"))
        packet = dict(key=asdict(replace(key, **changes)), frame_id="map", clock_id="sim",
                      voxel_m=.2, grid_origin_W=(0., 0., 0.), surfaces=[], anchors={}, objects=[],
                      voxels=[] if empty else voxels, dynamic_tracks=[], rays=[])
        return self.bridge.publish(packet, valid_until_ns=valid_until_ns)

    def start(self):
        self.assertTrue(commit_planner_files(self.state, self.box, self.initial, self.points[0],
                                             write_voxel_block, write_live_planner_shm, bridge=self.bridge))
        key = self.state["map_key"]
        self.msg = dict(version=1, **self.req, status="tracking", revision=1, snapshot_key=key,
                        points_xyz_m=self.points, live_generation=self.state["live_generation"],
                        provenance=dict(local_planner="native_SCAN", consumed_map_token=map_token(key)))
        atomic_write_json(self.box / "planner_path.json", self.msg)
        self.assertGreater(self.tick(), 0.)

    def tick(self, stamp=10.):
        return self.follower.tick(stamp, self.points[0], 0., .1, 0.)[0]

    def update(self, snapshot, **changes):
        args = dict(request=self.req, new_key=asdict(snapshot.key), snapshot=snapshot, pose_xyz=self.points[0],
                    curr_T_world_odom=np.eye(4), odom_stamp_ns=10_000_000_000, mailbox=self.box,
                    body_support_offset_m=.32, speed_mps=.4, check_trajectory_fn=check_trajectory,
                    write_voxel_fn=write_voxel_block, write_live_shm_fn=write_live_planner_shm, bridge=self.bridge)
        args.update(changes)
        return try_hot_update_worker_slice(self.state, **args)

    def test_interleaved_json_and_two_binary_publications(self):
        self.start()
        newer = self.publish(2)
        self.assertEqual(self.tick(), 0.)
        self.assertTrue(self.update(newer))
        self.assertGreater(self.tick(), 0.)
        self.assertEqual(self.follower.snapshot_key, asdict(newer.key))
        self.block.write_bytes(self.block.read_bytes()[:-1])
        self.assertEqual(self.tick(), 0.)
        self.assertIsNone(self.follower.points)

    def test_cpp_native_and_live_blocks_have_the_same_token_and_voxels(self):
        self.start()
        updated = self.publish(2)
        self.assertTrue(self.update(updated))
        root = Path(self.tmp.name)
        staged = stage_scan_source(project_root() / "third_party/scan", root / "stage")
        source = root / "verify.cpp"
        source.write_text("""
#include "live_map_shm.hpp"
#include <plan_env/planner_voxel_block.h>
#include <cstdio>
using namespace embodied_navigation::live_map_shm;
int main(int argc, char **argv) {
    PlannerVoxelBlock frozen;
    frozen.load(argv[1]);
    LivePlannerShmReader reader;
    LivePlannerSnapshot live;
    if (!reader.open(argv[2]) || !reader.read_latest(live)) return 1;
    char token[65]{};
    for (int i=0; i<32; ++i) std::snprintf(token + 2*i, 3, "%02x", live.map_token[i]);
    if (frozen.token != token || frozen.token != argv[3]) return 2;
    for (double z: {.1, .32, .7, 1.8}) for (bool inflated: {false, true})
        if (frozen.query({.1,.1,z}, inflated) != live.query_voxel(.1,.1,z,inflated)) return 3;
}
""")
        flags = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
        include = project_root() / "src/embodied_navigation/localization_mapping/live_map_shm"
        exe = root / "verify"
        subprocess.run(["c++", "-std=c++17", "-O2", "-I", staged / "plan_env/include",
                        "-I", include, *flags, source, "-o", exe], check=True)
        subprocess.run([exe, self.block, self.live, map_token(asdict(updated.key))], check=True)

    def test_latched_jump_survives_flag_clear_and_same_key(self):
        self.start()
        for flag in (True, False):
            write_live_planner_shm(self.live, self.initial, self.points[0], reproject_required=flag,
                                   writer=self.state["live_shm_writer"])
        self.assertIsNone(planner_generation(self.box, self.state["map_key"], previous=1))
        self.assertEqual(self.tick(), 0.)
        self.assertIsNone(self.follower.points)

    def test_stale_foreign_mismatched_and_missing_execution_state(self):
        self.start()
        new = self.publish(2)
        for bad in (None, np.full((4, 4), np.nan)):
            self.assertFalse(self.update(new, curr_T_world_odom=bad))
        self.assertFalse(self.update(new, odom_stamp_ns=new.key.as_of_ns - 1))
        self.assertFalse(self.update(new, new_key=asdict(replace(new.key, end_offset=99))))
        self.state["last_times"] = None
        self.assertFalse(self.update(new))
        self.state["last_times"] = [0., 4.75]
        foreign = self.publish(3, session_id="different")
        self.assertFalse(self.update(foreign))
        self.assertEqual(self.tick(), 0.)
        self.assertIsNone(self.follower.points)

    def test_frozen_key_does_not_hide_replaced_geometry(self):
        with self.assertRaisesRegex(ValueError, "planner_geometry_key_reused"):
            self.publish(1, blocked=True)

    def test_sparse_footprint_and_empty_map_do_not_become_free(self):
        self.start()
        blocked = self.publish(2, blocked=True)
        self.assertFalse(self.update(blocked))
        self.assertEqual(self.tick(), 0.)
        empty = self.publish(3, empty=True)
        self.assertFalse(self.update(empty))
        self.assertEqual(check_trajectory(empty, self.points, [0., 5.], 10_000_000_000, .32, .4),
                         "unobserved_support")

    def test_expiry_and_unavailable_shm_revoke_cached_curve(self):
        self.start()
        active = self.publish(2, valid_until_ns=10_200_000_000)
        self.assertTrue(self.update(active))
        self.assertGreater(self.tick(), 0.)
        self.assertEqual(self.tick(10.3), 0.)
        self.live.unlink()
        self.assertFalse(self.update(self.publish(3)))

    def test_commit_race_and_failed_slot_leave_previous_key_unadvanced(self):
        self.start()
        old_key = self.state["map_key"]
        def replace_slice(*args):
            result = write_voxel_block(*args)
            self.publish(3)
            return result

        def failed_write(*args, **kwargs):
            raise OSError("partial_publication")

        self.assertFalse(self.update(self.publish(2), write_voxel_fn=replace_slice))
        self.assertEqual(self.state["map_key"], old_key)
        self.assertFalse(self.update(self.bridge.current, write_live_shm_fn=failed_write))
        self.assertEqual(self.state["map_key"], old_key)
        self.assertEqual(self.tick(), 0.)
        self.assertFalse(list(self.box.glob(".scan-voxels-*")))

    def test_malformed_new_motion_cannot_downgrade_generation_check(self):
        self.start()
        tampered = dict(self.msg, revision=2, provenance=dict(local_planner="native_SCAN"))
        tampered.pop("live_generation")
        atomic_write_json(self.box / "planner_path.json", tampered)
        self.assertEqual(self.tick(), 0.)

    def test_same_watermarks_foreign_token_fails(self):
        self.start()
        other = replace(self.initial, key=replace(self.initial.key, session_id="other"))
        write_live_planner_shm(self.live, other, self.points[0], writer=self.state["live_shm_writer"])
        self.assertEqual(self.tick(), 0.)

    def test_bound_yaw_rechecks_reproject_on_final_command(self):
        self.start()
        tracker = PctScanWaypointTracker(dict(slam_pose_source="livo_post_vio", speed_mps=.4,
                                               motion_end_s=None, interactive_mailbox=str(self.box)))
        view = tracker.map_bridge.refresh()
        tracker._action = dict(kind="yaw", space=dict(snapshot_key=self.state["map_key"],
                                                       live_generation=self.state["live_generation"]))
        evidence = dict(aligned_position_xyz_m=self.points[0], aligned_yaw_rad=0., frame_id="map",
                        current_sim_s=10., odom_stamp_s=10.)
        self.assertIsNone(tracker._command_sweep(view, evidence, (0., 0., .1)))
        write_live_planner_shm(self.live, view, self.points[0], reproject_required=True,
                               writer=self.state["live_shm_writer"])
        self.assertEqual(tracker._command_sweep(view, evidence, (0., 0., .1)), "map_slice_revoked")

    def test_short_lease_must_cover_measured_braking_envelope(self):
        tracker = PctScanWaypointTracker(dict(slam_pose_source="livo_post_vio", speed_mps=.4,
                                               motion_end_s=None, interactive_mailbox=str(self.box)))
        view = self.publish(2, valid_until_ns=10_200_000_000)
        evidence = dict(aligned_position_xyz_m=self.points[0], aligned_yaw_rad=0., frame_id="map",
                        current_sim_s=10., odom_stamp_s=10., pose_window_velocity_xy_mps=(.6, 0.))
        self.assertEqual(tracker._command_sweep(view, evidence, (.1, 0., 0.)), "stale_planner_slice")

    def test_request_does_not_follow_a_different_config_before_first_path(self):
        tracker = PctScanWaypointTracker(dict(slam_pose_source="livo_post_vio", speed_mps=.4,
                                               motion_end_s=None, interactive_mailbox=str(self.box)))
        action = {}
        tracker._bind_scope(action)
        original = action["map_scope"]
        self.publish(2, config_digest="other")
        tracker._bind_scope(action)
        self.assertEqual(action["map_scope"], original)
        self.assertEqual(original[-1], "cfg")

    def test_malformed_clock_or_key_cannot_reuse_previous_commit(self):
        self.start()
        payload = self.bridge.cursor.read()[1]
        bad = dict(payload["key"], epoch=False)
        atomic_write_json(self.bridge.cursor.path, dict(payload, key=bad))
        self.assertEqual(self.tick(), 0.)
        self.assertIsNone(self.follower.points)

    def test_track_frame_forecast_covariance_and_writer_resize(self):
        self.start()
        anchor = np.array([[0., -1., 0., 10.], [1., 0., 0., 2.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
        now = self.initial.key.as_of_ns
        track = DynamicTrackSnapshot("p", "a", "candidate", now, now, now+4_000_000_000,
            ((0., 0., 0.), (2., 1., 1.)), (1., 0., 0.), (.01, 0., 0., 0.),
            ((now+1_000_000_000, (10., 2., 0.), (11., 4., 1.)),), ())
        tracks = [replace(track, instance_id=str(i)) for i in range(65)]
        tracks.extend([replace(track, state="evicted"), replace(track, available_ns=now+1),
                       replace(track, valid_until_ns=now-1)])
        view = replace(self.initial, anchors={"a": anchor}, dynamic_tracks=tracks)
        reader = LivePlannerShm(self.live, readonly=True)
        self.addCleanup(reader.close)
        first = reader.read_latest(metadata_only=True)
        old = self.state["live_shm_writer"]
        self.state["live_shm_writer"] = write_live_planner_shm(self.live, view, self.points[0], writer=old)
        self.assertIsNone(old._mmap)
        result = reader.read_latest()
        self.assertGreater(result["generation"], first["generation"])
        self.assertEqual(len(result["tracks"]), 65)
        record = result["tracks"][0]
        np.testing.assert_allclose(record["pos_xyz"], [9.5, 3., .5])
        np.testing.assert_allclose(record["half_axes"], [.8, 1., .5])
        np.testing.assert_allclose(record["forecast_xyz"][0], [10., 3., .5])
        np.testing.assert_allclose(record["forecast_xyz"][-1], [12.5, 3., .5])

    def test_esdf_unknown_never_free_and_layers_stay_independent(self):
        field = np.zeros((5, 5, 3), dtype=np.int8)
        field[2, 2, 0] = 1
        field[:, :, 1] = -1
        result = planner_layer_distances(field, .2)
        self.assertAlmostEqual(result[2, 2, 0], -.2)
        self.assertAlmostEqual(result[2, 1, 0], .2)
        self.assertFalse(np.any(result[:, :, 1]))
        self.assertAlmostEqual(result[2, 2, 2], .6)

    def test_late_spline_cannot_overwrite_newer_emergency_stop(self):
        def scenario(rig):
            rig.prepare()
            rig.ack()
            rig.poll()
            rig.definition()
            rig.motion(1)
            rig.motion(3, kind="emergency_stop")
            rig.motion(2)
            self.assertEqual(rig.output()["status"], "hold")

        with tempfile.TemporaryDirectory() as directory:
            WorkerRig(directory).run_scenario(scenario)

    def test_worker_revalidates_native_origin_and_keeps_emergency_across_json_swap(self):
        template = dict(self.bridge.cursor.read()[1], run_id="generation", frame_id="camera_init")

        def scenario(rig):
            bridge = PlannerMapBridge(rig.mailbox)
            first = dict(template["key"], pose_revision=0)
            bridge.publish(dict(template, key=first))
            token = map_token(first)
            rig.prepare()
            rig.ack(consumed_map_token=token)
            rig.poll()
            rig.definition(consumed_map_token=token)
            rig.motion(1, consumed_map_token=token)
            self.assertGreater(rig.tick_adapter()[0][0], 0.)
            current = dict(first, end_offset=2)
            bridge.publish(dict(template, key=current))
            rig.poll()
            self.assertEqual(len(rig.processes), 1)
            # 原生热更新后，旧代次令牌的运动候选必须被拒绝，切至新代次令牌后正常通过并保持急停有效。
            rig.motion(2, consumed_map_token=token)
            self.assertEqual(rig.output()["snapshot_key"], first)
            current_token = map_token(current)
            rig.motion(2, consumed_map_token=current_token)
            self.assertEqual(rig.output()["snapshot_key"], current)
            self.assertEqual(rig.output()["provenance"]["consumed_snapshot_key"], current)
            self.assertGreater(rig.tick_adapter(10.7)[0][0], 0.)
            bridge.publish(dict(template, key=dict(first, end_offset=3)))
            rig.motion(3, kind="emergency_stop", consumed_map_token=current_token)
            rig.poll()
            self.assertEqual(rig.output()["status"], "hold")
            self.assertEqual(rig.tick_adapter(10.7)[0], [0., 0., 0.])

        with tempfile.TemporaryDirectory() as directory:
            WorkerRig(directory).run_scenario(scenario)
