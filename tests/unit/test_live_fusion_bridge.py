"""检查两条共享通道的坐标、控制、切片令牌和参考回执。"""

from dataclasses import asdict
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.control_consistency import ControlConsistencyGuard
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge, frontend_health_flags
from embodied_navigation.localization_mapping.verified_map.live_shm import (
    HEALTH_COVARIANCE_VALID, HEALTH_DEGRADED_LIDAR, HEALTH_DEGRADED_VIO, LiveFrontendFeaturesShm, LivePlannerShm,
)
from embodied_navigation.planning.map_view import SnapshotKey, snapshot_from_dict
from embodied_navigation.planning.scan_handoff import ReferenceHandoff, map_token
from embodied_navigation.planning.scan_source import LIVE_MAP_HEADER
from embodied_navigation.project import project_root
from embodied_navigation.simulation.dynanav.pct_scan_worker import scan_source_digest, try_hot_update_worker_slice
from embodied_navigation.simulation.dynanav.planner_map_bridge import PlannerMapBridge, write_live_planner_shm


def snapshot(offset):
    """构造只有动态测量通道的最小切片。"""
    key = SnapshotKey("hall", "visit", 0, offset, 10_000_000_000, 1, "calib")
    return dict(key=asdict(key), frame_id="map", clock_id="sim", grid_origin_W=(0., 0., 0.),
                voxel_m=.25, anchors={}, surfaces=[], voxels=[], objects=[], rays=[],
                dynamic_tracks=[], changed_bounds_W=[], coverage={})


class LiveFusionBridgeTests(unittest.TestCase):
    def test_native_control_timing_and_soft_covariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "control"
            include = project_root() / "src/embodied_navigation/localization_mapping/live_frontend"
            eigen = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
            subprocess.run(["c++", "-std=c++17", *eigen, "-I",
                            include / "live_frontend_core/include/fast_livo2_core/core",
                            Path(__file__).with_name("test_live_control.cpp"), "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_guard_rejects_missing_imu_and_interruptions(self):
        guard = ControlConsistencyGuard()
        for i, (gyro, acc) in enumerate(((None, None), (0., float("nan")), (0., 14.), (.1, 9.81))):
            verdict = guard.update(stamp_s=i / 10, pos_xyz_m=(0, 0, 0),
                                   imu_gyro_norm_rps=gyro, imu_acc_norm_mps2=acc)
            self.assertFalse(verdict.soft_zupt_active)
        for stamp in (1., 2., 2.1, 2.2, 2.3):
            result = guard.update(stamp_s=stamp, pos_xyz_m=(0, 0, 0), vel_xyz_mps=(2., 0., 0.),
                                  imu_gyro_norm_rps=0., imu_acc_norm_mps2=9.81)
            self.assertEqual(result.degraded_vio, stamp == 2.3)
            self.assertFalse(result.soft_zupt_active)

    def test_health_uses_frontend_epoch_and_map_revision(self):
        key = SimpleNamespace(**snapshot(1)["key"])
        health = SimpleNamespace(epoch=123, pose_revision=key.pose_revision, available_ns=key.as_of_ns,
                                 valid_until_ns=key.as_of_ns, covariance_valid=True,
                                 degradation_type="none", tracking_status_after_aid="well_conditioned")
        self.assertEqual(frontend_health_flags(health, key, 123), HEALTH_COVARIANCE_VALID)
        self.assertEqual(frontend_health_flags(health, key, 122), 0)
        health.pose_revision += 1
        self.assertEqual(frontend_health_flags(health, key, 123), 0)
        health.pose_revision -= 1
        health.valid_until_ns -= 1
        health.degradation_type = "degraded_lidar"
        self.assertEqual(frontend_health_flags(health, key, 123), HEALTH_DEGRADED_LIDAR)
        health.degradation_type = "none"
        health.tracking_status_after_aid = "lost"
        self.assertEqual(frontend_health_flags(health, key, 123), HEALTH_DEGRADED_VIO)

    def test_both_channels_share_world_boxes_and_fixed_forecast_times(self):
        data = snapshot(2)
        now = data["key"]["as_of_ns"]
        data["anchors"]["door"] = [[0, -1, 0, 3], [1, 0, 0, -1], [0, 0, 1, .5], [0, 0, 0, 1]]
        track = dict(instance_id="p", anchor_id="door", state="candidate", measured_ns=now - 500_000_000,
                     available_ns=now, valid_until_ns=now + 2_000_000_000, velocity_W=(1., 0., 0.),
                     local_box=((1., 2., 0.), (2., 4., 2.)), covariance=None, clear_evidence_ids=[],
                     forecast=((now + 500_000_000, (0., 0., .5), (2., 1., 2.5)),))
        data["dynamic_tracks"] = [track, dict(track, state="evicted"), dict(track, available_ns=now + 1),
                                  dict(track, valid_until_ns=now - 1)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            view = PlannerMapBridge(root).publish(data)
            bridge = MapCoreBridge(SimpleNamespace(latest=lambda: snapshot_from_dict(data)), None)
            fe = bridge.export_frontend_shm(root / "lvft", np.eye(4))
            self.addCleanup(fe.close)
            pl = write_live_planner_shm(root / "lvpl", view, (.5, .5, .3))
            self.addCleanup(pl.close)
            box, = fe.read_latest()["dynamic_boxes"]
            np.testing.assert_allclose(box["bounds_min"], (-.5, 0., .5))
            np.testing.assert_allclose(box["bounds_max"], (1.5, 1., 2.5))
            live = pl.read_latest()
            self.assertEqual(live["map_token"], map_token(data["key"]))
            ped, = live["tracks"]
            np.testing.assert_allclose(ped["pos_xyz"], (.5, .5, 1.5))
            np.testing.assert_allclose(ped["half_axes"], (1., .5, 1.))
            np.testing.assert_allclose(np.asarray(ped["forecast_xyz"])[:, 0], (1., 1.5, 2., 2.5, 3.5))

    def test_slot_budget_prefers_local_static_planes(self):
        def plane(x, prior):
            return SimpleNamespace(physical_group_id=str(x), anchor_id="a", state="verified",
                center_W=(x, 0., 0.), normal_W=(1., 0., 0.), offset_W=-x, static_prior=prior,
                support_bounds_W=((x, -1., -1.), (x, 1., 1.)), plane_cov=np.eye(3), contributions=())
        view = SimpleNamespace(key=SnapshotKey.from_key(snapshot(1)["key"]), dynamic_tracks=[],
            surfaces=[plane(50., .9), plane(.1, .5), plane(3., .9), plane(2., .8)])
        bridge = MapCoreBridge(SimpleNamespace(latest=lambda: view), None)
        with tempfile.TemporaryDirectory() as tmp:
            writer = LiveFrontendFeaturesShm(Path(tmp) / "lvft", max_surfaces=1)
            self.addCleanup(writer.close)
            bridge.export_frontend_shm(writer.path, np.eye(4), radius_m=5., writer=writer)
            record, = writer.read_latest()["surfaces"]
            self.assertEqual(record["center_xyz"], (2., 0., 0.))

    def test_expansion_keeps_previous_reader_mapping_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lvpl"
            old = LivePlannerShm(path, max_cells=1)
            grid = np.zeros((1, 1, 1), dtype=np.int8)
            old.write_slot(pose_revision=0, as_of_ns=1, origin_xyz=(0., 0., 0.), voxel_m=1.,
                           raw=grid, inflated=grid, esdf=grid, tracks=[])
            reader = LivePlannerShm(path, readonly=True)
            self.addCleanup(reader.close)
            self.assertEqual(reader.read_latest()["shape"], (1, 1, 1))
            view = PlannerMapBridge(tmp).publish(snapshot(2))
            new = write_live_planner_shm(path, view, (.5, .5, .3), writer=old)
            self.addCleanup(new.close)
            self.assertEqual(reader.read_latest()["shape"], (1, 1, 1))
            self.assertEqual(new.read_latest()["map_token"], map_token(asdict(view.key)))
            self.assertIs(new, write_live_planner_shm(path, view, (.63, .3, .2), writer=new))
            self.assertEqual(new.read_latest()["generation"], 2)

    def test_inflight_commit_cannot_authorize_stale_motion(self):
        old = snapshot(1)["key"]
        request = dict(run_id="run", seq=2, action="goto", frame_id="map")
        handoff = ReferenceHandoff(dict(request, snapshot_key=old), 123, "n", 0., 5.)
        handoff.sent_body_pose(100, (0., 0., .3))
        ack = dict(schema="r85_scan_child_odometry_consumed/v1", run_id="run", planner_epoch=2,
                   planner_pid=123, startup_nonce="n", source_frame_id="map", have_odom=True,
                   source_stamp_ns=100, consumed_map_token=map_token(old), localization_generation=1)
        self.assertTrue(handoff.consume_ack(ack))
        handoff.sent_reference([0, 100], .1)
        state = dict(request=request, map_key=old, handoff=handoff,
                     child=SimpleNamespace(process=SimpleNamespace(poll=lambda: None)))
        with tempfile.TemporaryDirectory() as tmp:
            data = snapshot(2)
            data["key"]["pose_revision"] += 1
            view = PlannerMapBridge(tmp).publish(data)
            new = asdict(view.key)
            self.assertTrue(try_hot_update_worker_slice(
                state, request=request, new_key=new, snapshot=view, pose_xyz=(0., 0., .3),
                odom_stamp_ns=view.key.as_of_ns, curr_T_world_odom=np.eye(4), mailbox=tmp,
                body_support_offset_m=.32, speed_mps=.4, check_trajectory_fn=None,
                write_live_shm_fn=write_live_planner_shm))
            state["live_shm_writer"].close()
            self.assertFalse((Path(tmp) / "scan_planner_voxels.bin").exists())
        previous = dict(schema="scan_route_definition/v1", run_id="run", reference_epoch=2,
                        planner_process_id=123, reference_stamp=[0, 100], reference_content={"frame_id": "map"},
                        committed_reference_revision=1, localization_generation=1, consumed_map_token=map_token(old))
        self.assertFalse(handoff.consume_ack(ack))
        self.assertTrue(handoff.accept_commit(previous))
        self.assertFalse(handoff.accepts_candidate(previous))
        self.assertTrue(handoff.accepts_candidate(dict(previous, localization_generation=2,
                                                       consumed_map_token=map_token(new))))

        handoff.advance_map(snapshot(3)["key"])
        self.assertTrue(handoff.receive_status(dict(previous, schema="scan_reference_status/v1",
            frame_id="map", event="target_abandoned", reason="blocked")))
        self.assertEqual(handoff.check_timeout(20.), "native_scan_target_abandoned:blocked")

    def test_yaw_rejects_future_frames_and_small_mapping(self):
        request = dict(action="yaw", frame_id="map")
        old = snapshot(1)["key"]
        child = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
        state = dict(request=request, map_key=old, child=child)
        with tempfile.TemporaryDirectory() as tmp:
            view = PlannerMapBridge(tmp).publish(snapshot(2))
            def attempt(stamp):
                return try_hot_update_worker_slice(
                    state, request=request, new_key=asdict(view.key), snapshot=view, pose_xyz=(0., 0., .3),
                    odom_stamp_ns=stamp, curr_T_world_odom=np.eye(4), mailbox=tmp,
                    body_support_offset_m=.32, speed_mps=.4, check_trajectory_fn=None,
                    write_live_shm_fn=write_live_planner_shm)
            self.assertFalse(attempt(view.key.as_of_ns - 1))
            request["frame_id"] = "odom"
            self.assertFalse(attempt(view.key.as_of_ns))
            request["frame_id"] = "map"
            state["live_shm_writer"] = SimpleNamespace(max_cells=42)
            self.assertFalse(attempt(view.key.as_of_ns))
            self.assertIs(state["map_key"], old)
            self.assertFalse((Path(tmp) / "live_planner_local.shm").exists())

    def test_source_digest_binds_the_shared_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / LIVE_MAP_HEADER
            header.parent.mkdir(parents=True)
            header.write_bytes(b"one")
            before = scan_source_digest(tmp)
            header.write_bytes(b"two")
            self.assertNotEqual(before, scan_source_digest(tmp))
