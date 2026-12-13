"""真实前端快照、地图增量提交、控制时间域与故障恢复契约。"""

from dataclasses import replace
import importlib
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.common.geometry import pose_from_xyz_yaw
from embodied_navigation.localization_mapping.backend.backend import BackendConfig
from embodied_navigation.localization_mapping.backend.control_consistency import ControlConsistencyGuard
from embodied_navigation.localization_mapping.backend.keyframes import read_spool
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge, open_runtime_map_bridge
from embodied_navigation.localization_mapping.backend.pose_health import PoseHealth
from embodied_navigation.localization_mapping.verified_map import (
    DynamicTrackSnapshot, FrameEvidenceBatch, PoseRevisionBatch, VerifiedMapCore,
)
from embodied_navigation.localization_mapping.verified_map.lifecycle import LifecycleConfig
from embodied_navigation.localization_mapping.verified_map.live_shm import (
    HEALTH_COVARIANCE_VALID, HEALTH_DEGRADED_LIDAR, HEALTH_DEGRADED_VIO,
    HEALTH_TRANSFORM_INVALID, LiveFrontendFeaturesShm, stable_hash64,
)
from embodied_navigation.localization_mapping.verified_map.projection import Projection
from embodied_navigation.localization_mapping.verified_map.storage import MapStorage
from embodied_navigation.project import project_root
from embodied_navigation.simulation.dynanav.capture.ros_interface import LiveControlLink
from tests.unit import test_dynanav_kinematic_pedestrian as pedestrian
from tests.unit import test_verified_map_incremental_perf as incremental


class ControlTimeTests(unittest.TestCase):
    def test_actual_command_and_same_stamp_health(self):
        def message():
            return SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(), angular=SimpleNamespace()))

        node = mock.Mock()
        with mock.patch.dict(sys.modules, {"geometry_msgs.msg": SimpleNamespace(TwistStamped=message),
                                           "std_msgs.msg": SimpleNamespace(String=str)}):
            link = LiveControlLink(node, lambda msg, t, frame: setattr(msg, "time", t))
        link.publish(2., (.4, -.02, .1))
        msg = node.create_publisher.return_value.publish.call_args.args[0]
        self.assertEqual((msg.time, msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z), (2., .4, -.02, .1))

        def health(stamp, lost):
            link.receive(SimpleNamespace(data=json.dumps(dict(stamp_ns=stamp, degraded_vio=lost))))

        row = dict(source_ns=2_000_000_000)
        self.assertFalse(link.permitted(2., row))
        health(row["source_ns"], False)
        self.assertTrue(link.permitted(2.1, row))
        self.assertFalse(link.permitted(2.1, dict(source_ns=2_010_000_000)))
        self.assertFalse(link.permitted(1.9, row))
        self.assertFalse(link.permitted(2.31, row))
        health(2_100_000_000, True)
        health(row["source_ns"], False)
        self.assertFalse(link.permitted(2.15, row))
        health(2_200_000_000, False)
        self.assertFalse(link.permitted(2.2, row))
        link.receive(SimpleNamespace(data="{}"))
        self.assertFalse(link.permitted(2.2, dict(source_ns=2_200_000_000)))

    def test_guard_rejects_invalid_samples_and_recovers_with_hysteresis(self):
        guard = ControlConsistencyGuard()

        def step(t, v=0., **inputs):
            args = dict(stamp_s=t, pos_xyz_m=(0., 0., 0.), vel_xyz_mps=(v, 0., 0.),
                        cmd_vel_mps=(0., 0., 0.), imu_gyro_norm_rps=.01, imu_acc_norm_mps2=9.81)
            return guard.update(**dict(args, **inputs))

        for i, kwargs in enumerate((dict(imu_gyro_norm_rps=None), dict(imu_acc_norm_mps2=float("nan")),
                                    dict(imu_acc_norm_mps2=0.), dict(cmd_vel_mps=None))):
            self.assertFalse(step(i/10, **kwargs).soft_zupt_active)
        for i in range(3):
            self.assertFalse(step(2. + i/10, 2.).degraded_vio)
        self.assertTrue(step(2.3, 2.).degraded_vio)
        self.assertTrue(step(2.4).degraded_vio)
        self.assertTrue(step(2.5, 1.).degraded_vio)
        self.assertTrue(step(2.6).degraded_vio)
        self.assertFalse(step(2.9).degraded_vio)
        self.assertEqual(step(3., float("nan")).reason, "invalid_velocity")
        self.assertTrue(step(3.1).degraded_vio)
        self.assertFalse(step(3.4).degraded_vio)
        self.assertEqual(step(3.5, pos_xyz_m=(11., 0., 0.)).reason, "pose_step_jump")

    def test_discontinuous_time_cannot_complete_a_residual_window(self):
        guard = ControlConsistencyGuard()
        for t in (1., 1.1, 1.8, 1.9, .1, .2):
            v = guard.update(stamp_s=t, pos_xyz_m=(0., 0., 0.), vel_xyz_mps=(3., 0., 0.),
                             cmd_vel_mps=(.5, 0., 0.))
            self.assertFalse(v.degraded_vio)


class LiveBackendTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.path = self.root / "lvft.shm"
        self.snapshot = pedestrian._surface_snapshot()
        view = SimpleNamespace(latest=lambda: self.snapshot)
        self.bridge = MapCoreBridge(view, view)

    def read(self):
        reader = LiveFrontendFeaturesShm(self.path, readonly=True)
        try:
            return reader.read_latest()
        finally:
            reader.close()

    def node(self):
        modules = mock.patch.dict(sys.modules, pedestrian._stub_ros_modules())
        modules.start()
        self.addCleanup(modules.stop)
        sys.modules.pop(pedestrian.NODE_MODULE, None)
        mod = importlib.import_module(pedestrian.NODE_MODULE)
        cli = ["--spool", str(self.root), "--odometry-topic", "/odom", "--namespace", "/test",
               "--frontend-features-shm", str(self.path)]
        with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr"):
            mod.parse_args(cli)
        args = mod.parse_args(cli + ["--verified-map-dir", str(self.root/"map"), "--map-id", "m",
                                     "--session-id", "s", "--planner-mailbox", str(self.root/"interactive")])
        health = PoseHealth(2_000_000_000, 2_000_000_000, 2_500_000_000, 41, 0, "map",
                            pose_from_xyz_yaw((7., 4., 3.)), covariance_valid=True,
                            covariance_6x6=tuple(np.eye(6).ravel()), permanent_geometry_status="degenerate")
        backend = SimpleNamespace(config=BackendConfig(), map_bridge=self.bridge,
                                  T_world_odom=np.eye(4), pose_health=health, counters={}, loop_count=0)
        node = mod.BackendNode(args, backend)
        node._frontend_epoch = 41
        self.addCleanup(node.raw_scans.close)
        self.addCleanup(node.close_frontend)
        return node

    def test_real_health_bits_same_key_republish_and_unknown_transform(self):
        node = self.node()
        node.export_frontend()
        data = self.read()
        self.assertEqual(data["health_flags"], HEALTH_COVARIANCE_VALID | HEALTH_DEGRADED_LIDAR)
        self.assertEqual(data["center_xyz"], (7., 4., 3.))
        node.backend.pose_health = replace(node.backend.pose_health, tracking_status_after_aid="lost")
        node.export_frontend()
        lost = self.read()
        self.assertGreater(lost["generation"], data["generation"])
        self.assertEqual(lost["health_flags"], HEALTH_DEGRADED_VIO | HEALTH_TRANSFORM_INVALID | HEALTH_DEGRADED_LIDAR)
        self.assertFalse(lost["surfaces"])
        node.backend.pose_health = None
        node.backend.T_world_odom = None
        node.export_frontend()
        self.assertEqual(self.read()["health_flags"], HEALTH_TRANSFORM_INVALID)

    def test_same_key_repairs_truncated_mapping_and_rejects_reflection(self):
        node = self.node()
        node.export_frontend()
        self.path.write_bytes(b"LVFT")
        node.export_frontend()
        self.assertIsNotNone(self.read())
        node.backend.T_world_odom = np.diag([1., -1., 1., 1.])
        node.export_frontend()
        data = self.read()
        self.assertTrue(data["health_flags"] & HEALTH_TRANSFORM_INVALID)
        self.assertFalse(data["dynamic_boxes"])
        self.assertFalse(data["surfaces"])
        node.close_frontend()
        node.close_frontend()

    def test_invalid_or_future_health_cannot_reuse_previous_covariance(self):
        node = self.node()
        original = node.backend.pose_health
        for change in (dict(epoch=9), dict(available_ns=3_000_000_000), dict(pose_revision=3),
                       dict(valid_until_ns=1_999_999_999), dict(frame_id="other"),
                       dict(source_snapshot_key={"map_id": "other"})):
            node.backend.pose_health = replace(original, **change)
            node.export_frontend()
            self.assertEqual(self.read()["health_flags"], HEALTH_TRANSFORM_INVALID)

    def test_failed_publication_is_retried_and_disk_failure_is_independent(self):
        node = self.node()
        with mock.patch.object(self.bridge, "export_frontend", side_effect=OSError("disk")):
            node.export_frontend()
        self.assertEqual(self.read()["generation"], 1)
        self.assertIn("disk", node._frontend_errors)
        node.export_frontend()
        self.assertTrue((self.root/"verified_surfaces.json").is_file())
        self.assertEqual(self.read()["generation"], 1)
        node.backend.T_world_odom = pose_from_xyz_yaw((2., 0., 0.))
        with mock.patch.object(self.bridge, "export_frontend_shm", side_effect=ValueError("broken header")):
            node.export_frontend()
        self.assertIsNone(node._lvft_writer)
        node.export_frontend()
        self.assertEqual(self.read()["generation"], 2)
        self.assertFalse(node._frontend_errors)

    def test_local_boxes_rotate_then_move_and_expire(self):
        t = DynamicTrackSnapshot("p", "door", "verified", 1_500_000_000, 1_800_000_000,
                                 2_300_000_000, ((0., 0., 0.), (1., 2., 3.)), (1., 0., 0.), None, (), ())
        self.snapshot = replace(self.snapshot, anchors={"door": pose_from_xyz_yaw((10., 5., 0.), np.pi/2)},
                                surfaces=(), dynamic_tracks=(t, replace(t, instance_id="q"),
                                replace(t, state="evicted"), replace(t, valid_until_ns=1_900_000_000),
                                replace(t, available_ns=3_000_000_000)))
        writer = LiveFrontendFeaturesShm(self.path, max_dynamic_boxes=1)
        writer = self.bridge.export_frontend_shm(self.path, np.eye(4), writer=writer)
        writer.close()
        boxes = self.read()["dynamic_boxes"]
        self.assertEqual(len(boxes), 2)
        np.testing.assert_allclose(boxes[0]["bounds_min"], (8.5, 5., 0.))
        np.testing.assert_allclose(boxes[0]["bounds_max"], (10.5, 6., 3.))

    def test_local_surface_budget_and_unknown_covariance(self):
        base = self.snapshot.surfaces[0]

        def surface(group, x, state="verified"):
            return replace(base, center_W=(x, 0., 0.), state=state, physical_group_id=group,
                           plane_cov=tuple(np.eye(3).ravel()))

        self.snapshot = replace(self.snapshot, surfaces=(base, surface("far", 7.), surface("a", .2),
                                surface("a", .1), surface("b", .5), surface("c", 0., "candidate")))
        writer = LiveFrontendFeaturesShm(self.path, max_surfaces=2)
        self.bridge.export_frontend_shm(self.path, np.eye(4), radius_m=2., writer=writer)
        writer.close()
        surfaces = self.read()["surfaces"]
        self.assertEqual([r["physical_group_hash"] for r in surfaces], list(map(stable_hash64, ("a", "b"))))
        self.assertAlmostEqual(surfaces[0]["center_xyz"][0], .1)

    def test_plane_cache_depends_on_all_anchors_and_sensor_noise(self):
        base = self.snapshot.surfaces[0]
        part, = base.contributions
        second = replace(part, anchor_id="secondary", contribution_id="ctr2",
                         evidence=replace(part.evidence, anchor_id="secondary", capture_id="c2", event_id="e2"))
        surface = replace(base, contributions=(part, second))
        poses = {"world": np.eye(4), "secondary": np.eye(4)}
        self.snapshot = replace(self.snapshot, anchors=poses, surfaces=(surface,))
        with mock.patch(MapCoreBridge.__module__ + ".historical_plane_covariance", return_value=np.eye(3)) as fit:
            self.bridge.export_frontend(self.root, np.eye(4))
            writer = self.bridge.export_frontend_shm(self.path, np.eye(4))
            self.addCleanup(writer.close)
            fit.assert_called_once()
            self.snapshot = replace(self.snapshot, anchors=dict(poses, secondary=pose_from_xyz_yaw((1., 0., 0.))))
            self.bridge.export_frontend_shm(self.path, np.eye(4), writer=writer)
            self.assertEqual(fit.call_count, 2)
            self.bridge.export_frontend_shm(self.path, np.eye(4), writer=writer, range_sigma_m=.2)
            self.assertEqual(fit.call_count, 3)

    def test_planner_expiry_ba_counter_and_empty_withdrawal(self):
        node = self.node()
        folder = node.args.planner_mailbox
        folder.mkdir()
        (folder/"observation.json").write_text("{}")
        self.assertTrue(node.publish_planner_slice())
        row = json.loads((folder/"planner_map_slice.json").read_text())
        self.assertEqual(row["valid_until_ns"], 32_000_000_000)
        self.assertNotIn("pose_health", row)
        node.backend.map = SimpleNamespace(keyframes=[1])
        node.backend.counters["planar_ba_committed"] = 1
        self.snapshot = pedestrian._surface_snapshot(end_offset=2, pose_revision=1)
        self.assertTrue(node.publish_planner_slice())
        self.snapshot = replace(pedestrian._surface_snapshot(end_offset=3, pose_revision=1), surfaces=())
        self.assertTrue(node.publish_planner_slice())
        self.assertFalse(json.loads((folder/"planner_map_slice.json").read_text())["surfaces"])

    def test_loss_retracts_same_key_without_relabeling_process_epoch(self):
        node = self.node()
        folder = node.args.planner_mailbox
        folder.mkdir()
        (folder/"observation.json").write_text("{}")
        self.assertTrue(node.publish_planner_slice())
        node.backend.pose_health = replace(node.backend.pose_health, tracking_status_after_aid="lost",
                                           covariance_valid=False, covariance_6x6=None)
        self.assertTrue(node.publish_planner_slice())
        row = json.loads((folder/"planner_map_slice.json").read_text())
        self.assertTrue(row["pose_health"]["needs_active_loop"])
        self.assertEqual(row["pose_health"]["epoch"], 41)
        self.assertTrue(node._planner_bridge.pose_health.needs_active_loop)

    def test_async_error_drains_close_marker_and_never_publishes_missing_prefix(self):
        storage = MapStorage(self.root, {}, storage_mode="async_pack")
        self.assertIsNone(storage._worker)
        # 精确重放第一批落盘失败、第二批包含关闭标记的交错顺序。
        batch = ([], [], b"")
        storage._write_queue = mock.Mock()
        storage._write_queue.get.side_effect = [batch, batch]
        storage._write_queue.get_nowait.side_effect = [queue.Empty, None]
        storage._flush_pack_batch = mock.Mock(side_effect=OSError("full"))
        storage._async_writer_loop()
        self.assertEqual(storage._write_queue.task_done.call_count, 3)
        storage._flush_pack_batch.assert_called_once()
        with self.assertRaisesRegex(OSError, "full"):
            storage.close()

        view, sink = mock.Mock(), mock.Mock()
        sink.close.side_effect = OSError("full")
        with self.assertRaisesRegex(OSError, "full"):
            MapCoreBridge(view, sink).close()
        view.close.assert_called_once()

    def test_pack_retry_restages_missing_blocks(self):
        core = VerifiedMapCore("m", "s", storage_dir=self.root, storage_mode="pack")
        batch = PoseRevisionBatch("p", 0, 1, 1, {"a": np.eye(4)}, "slam")
        with mock.patch.object(core.storage, "_flush_pack_batch", side_effect=OSError("full")):
            with self.assertRaisesRegex(OSError, "full"):
                core.publish_poses(batch)
        core.publish_poses(batch)
        core.close()
        reopened = VerifiedMapCore("m", "s", storage_dir=self.root, storage_mode="pack")
        self.assertEqual(reopened.latest().key.pose_revision, 1)
        reopened.close()

    def test_frozen_lifecycle_reopens_without_threshold_drift(self):
        args = SimpleNamespace(world_frame="map", verified_map_dir=self.root, map_id="m",
                               session_id="s", prior_map=None)
        core = VerifiedMapCore("m", "s", clock_id="sensor", storage_dir=self.root,
                               storage_mode="pack", config=LifecycleConfig(verify_hits=7))
        core.publish_poses(PoseRevisionBatch("p", 0, 1, 1, {"a": np.eye(4)}, "slam"))
        core.close()
        bridge = open_runtime_map_bridge(args, VerifiedMapCore)
        try:
            self.assertEqual(bridge.lifecycle.verify_hits, 7)
            self.assertEqual(bridge.reference().key.pose_revision, 1)
        finally:
            bridge.close()

    def test_split_capture_votes_use_original_support(self):
        core = VerifiedMapCore("m", "s", config=LifecycleConfig(verify_hits=2, verify_span_ns=300_000_000, verify_odds=1.6))
        core.publish_poses(PoseRevisionBatch("first", 0, 1, 1, {"a": np.eye(4)}, "slam"))
        for t, y in ((2, .02), (300_000_002, .10)):
            points = [(x, y, .05) for x in (.02, .13, .16)] + [(.18, .07, .05)]
            obs, support = incremental._make_surface_event("a", str(t), t, points, (0., 0., 1.), "g", "floor")
            core.submit_frame(FrameEvidenceBatch("m", "s", "batch"+str(t), str(t), (obs,), (support,)))
        near = [s for s in core.latest().surfaces if s.center_W[0] < .15]
        self.assertEqual([s.state for s in near], ["verified"])
        self.assertEqual([part.point_count for part in near[0].contributions], [2, 2])

    def test_pose_only_commit_reuses_geometry_but_unblocks_pending_support(self):
        core = VerifiedMapCore("m", "s")
        points = [(x, y, .05) for x in (.03, .08) for y in (.03, .08)]
        obs, support = incremental._make_surface_event("a", "f", 1, points, (0., 0., 1.), "g", "floor")
        core.submit_frame(FrameEvidenceBatch("m", "s", "batch", "f", (obs,), (support,)))
        core.publish_poses(PoseRevisionBatch("first", 0, 1, 2, {"a": np.eye(4)}, "slam"))
        original, cells = core.latest(), core._projection.cells
        self.assertEqual(len(original.surfaces), 1)
        core.publish_poses(PoseRevisionBatch("next", 1, 2, 3, {"b": np.eye(4)}, "slam"))
        self.assertIs(core._projection.cells, cells)
        self.assertIs(core.latest().surfaces, original.surfaces)
        self.assertEqual(core.latest().changed_bounds_W, ())
        self.assertNotIn("b", original.anchors)
        frozen = core.latest()
        core.publish_poses(PoseRevisionBatch("move", 2, 3, 4, {"a": pose_from_xyz_yaw((1., 0., 0.))}, "slam"))
        self.assertIsNot(core._projection.cells, cells)
        self.assertEqual(frozen.surfaces, original.surfaces)
        scratch = Projection().build(core.memory_log.slice(), core.latest().key, core.settings)
        self.assertEqual(incremental._snapshot_signature(core.latest()), incremental._snapshot_signature(scratch.snapshot))

    def test_cpp_keyframe_posterior_matches_retained_stage_and_drains_on_close(self):
        source = project_root()/"src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core"
        probe = self.root/"probe.cpp"
        probe.write_text(r"""
#include "fast_livo2_core/backend/snapshot_bridge.hpp"
#include <cassert>
using namespace fastlivo_backend;
int main(int argc, char **argv) {
    BridgeOptions options;
    options.spool_directory = argv[1];
    options.min_interval_ns = options.max_interval_ns = 0;
    SnapshotBridge bridge(options);
    std::array<double, 36> a{}, b{};
    for (int i = 0; i < 6; ++i) { a[7*i] = 1; b[7*i] = 2; }
    const auto t = identity_transform();
    const auto point = [](size_t) { return PointXYZ{1, 2, 3}; };
    assert(bridge.on_lio(1, t, t, true, 1, point, a));
    assert(bridge.on_vio(1, true, t, b));
    assert(bridge.on_lio(2, t, t, true, 1, point, a));
    assert(bridge.on_vio(2, false, t, b));
    assert(bridge.on_lio(3, t, t, true, 1, point));
    bridge.close();
    assert(bridge.stats().written == 3);
}
""")
        binary = self.root/"probe"
        subprocess.run(["g++", "-std=c++17", "-O2", "-pthread", "-I", str(source/"include"),
                        str(probe), str(source/"src/backend/snapshot_bridge.cpp"), "-o", str(binary)], check=True)
        subprocess.run([str(binary), str(self.root)], check=True)
        first, second, last = read_spool(self.root)
        np.testing.assert_array_equal(first.covariance_6x6, np.eye(6)*2)
        np.testing.assert_array_equal(second.covariance_6x6, np.eye(6))
        self.assertIsNone(last.covariance_6x6)
