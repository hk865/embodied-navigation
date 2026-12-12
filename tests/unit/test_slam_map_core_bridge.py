"""验证冻结读前缀、筛选前建档、单次后验及关键帧锚修订的实际入口。"""

from dataclasses import dataclass, replace
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.factor_graph import OrientedPlaneCluster
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory


@dataclass(frozen=True)
class Key:
    map_id: str = "map"
    session_id: str = "hall"
    epoch: int = 0
    end_offset: int = 0
    as_of_ns: int = 0
    pose_revision: int = 0
    config_digest: str = "config"


class SpatialIndex(tuple):
    def within(self, bounds_W):
        return self


class Owner:
    def __init__(self, surfaces=()):
        self.frames, self.poses = [], []
        self.settings = SimpleNamespace(lifecycle=SimpleNamespace(range_guard_m=.02, range_sigma_factor=3.))
        self.snapshot = SimpleNamespace(
            key=Key(), frame_id="map", clock_id="replay", surfaces=SpatialIndex(surfaces),
            anchors={"historic": np.eye(4).tolist()}, coverage=SimpleNamespace(missing_reasons=()))

    def latest(self):
        return self.snapshot

    def submit_frame(self, batch):
        self.frames.append(batch)
        key = replace(self.snapshot.key, end_offset=self.snapshot.key.end_offset + 1)
        self.snapshot = SimpleNamespace(**dict(vars(self.snapshot), key=key))
        return SimpleNamespace(batch_id=batch.batch_id, end_offset=key.end_offset,
                               pose_revision=key.pose_revision, status="committed")

    def publish_poses(self, batch):
        self.poses.append(batch)
        assert self.snapshot.key.pose_revision == batch.base_pose_revision
        key = replace(self.snapshot.key, pose_revision=batch.pose_revision, as_of_ns=batch.published_ns,
                      end_offset=self.snapshot.key.end_offset + 1)
        anchors = dict(self.snapshot.anchors, **dict(batch.anchor_poses))
        self.snapshot = SimpleNamespace(**dict(vars(self.snapshot), key=key, anchors=anchors))
        return SimpleNamespace(batch_id=batch.batch_id, pose_revision=key.pose_revision, end_offset=key.end_offset)


def floor_surface():
    return SimpleNamespace(state="verified", map_role="permanent", physical_group_id="floor",
                           surface_id="floor:cell", last_hit_ns=0, center_W=(0., 0., 0.),
                           normal_W=(0., 0., 1.), offset_W=0., plane_cov=np.diag([.002, .002, .001]).ravel().tolist(),
                           local_polygon=(), holes=(), support_bounds_W=((-5., -5., 0.), (5., 5., 0.)),
                           static_prior=1., anchor_id="historic", contributions=())


class BackendMapIntegration(unittest.TestCase):
    def test_fewer_than_eight_points_archived_with_individual_origins(self):
        owner = Owner()
        backend = SlamBackend(BackendConfig(dynamic_filter_enabled=True), map_bridge=MapCoreBridge(owner, owner))
        mount, moved = np.eye(4), np.eye(4)
        mount[1, 3], moved[0, 3] = .5, 1.
        frame = Keyframe((0, 0), 1_000_000_000, moved, mount, np.array([[3., 0., 0.], [4., 0., 0.]]))
        trajectory = Se3Trajectory([(.9, np.eye(4)), (1., moved)])
        event = backend.ingest(frame, point_times_s=np.array([.9, 1.]), trajectory=trajectory)
        self.assertEqual(event["skipped_reason"], "insufficient_static_points")
        self.assertEqual(event["coverage_receipt"]["rays"], 2)
        batch, = owner.frames
        np.testing.assert_allclose(batch.observations[0]["media_refs"]["origins_B"], [[-1, .5, 0], [0, .5, 0]])
        self.assertEqual([r["time_offset_ns"] for r in batch.ray_blocks[0]["rays"]], [-100_000_000, 0])
        first, shadowed = batch.ray_blocks[0]["rays"]
        self.assertIsNotNone(first["origin_K"])
        self.assertIsNone(shadowed["origin_K"])
        media = batch.observations[0]["media_refs"]
        self.assertEqual(media["unobstructed"], [True, False])
        self.assertGreater(first["range_sigma_m"], media["sensor_range_sigma_m"])
        self.assertAlmostEqual(3. - .02 - 3. * first["range_sigma_m"], media["protected_clear_until_m"][0])
        self.assertFalse(event["pose_health"]["covariance_valid"])
        self.assertFalse(owner.poses)

    def test_original_prior_one_update_and_separate_source_revision(self):
        owner = Owner([floor_surface()])
        bridge = MapCoreBridge(owner, owner)
        backend = SlamBackend(BackendConfig(), map_bridge=bridge)
        grid = np.linspace(-.7, .7, 6)
        pts = np.array([(x, y, .05) for x in grid for y in grid])
        frame = Keyframe((0, 1), 10, np.eye(4), np.eye(4), pts, prediction_covariance=np.eye(6))
        event = backend.ingest(frame, available_ns=12)
        self.assertNotIn("error", event)
        h = event["pose_health"]
        self.assertEqual(h["source_snapshot_key"]["end_offset"], 0)
        self.assertEqual(h["source_snapshot_key"]["pose_revision"], 0)
        self.assertEqual(h["pose_revision"], owner.latest().key.pose_revision)
        self.assertEqual(h["permanent_geometry_status"], "degenerate")
        self.assertLess(h["T_world_body"][2][3], -.045)
        self.assertLess(np.array(h["covariance_6x6"]).reshape(6, 6)[5, 5], .005)
        self.assertEqual(backend.optimizer._node_points_body(0).shape, (0, 3))
        self.assertIsNone(backend.map.keyframes[frame.key].prediction_covariance)
        np.testing.assert_array_equal(frame.prediction_covariance, np.eye(6))
        with tempfile.TemporaryDirectory() as folder:
            backend.map.save(Path(folder))
            restored = MapStore.load(Path(folder)).keyframes[frame.key]
            np.testing.assert_allclose(restored.covariance_6x6, backend.map.keyframes[frame.key].covariance_6x6)
            self.assertEqual(restored.selected_observation_ids, backend.map.keyframes[frame.key].selected_observation_ids)
            bridge.export_frontend(Path(folder), np.eye(4), source_epoch=5)
            data = json.loads((Path(folder) / "verified_surfaces.json").read_text())
            self.assertEqual(data["source_epoch"], 5)
            self.assertEqual(data["key"]["pose_revision"], h["pose_revision"])
            self.assertEqual(len(data["surfaces"]), 1)

    def test_pose_ack_loss_replays_same_batch_without_reinserting_graph_node(self):
        class LostAckOwner(Owner):
            def publish_poses(self, batch):
                if self.poses:
                    self.assert_retry = self.poses[0] == batch
                    return SimpleNamespace(pose_revision=batch.pose_revision)
                super().publish_poses(batch)
                raise OSError("lost acknowledgement")

        owner = LostAckOwner()
        backend = SlamBackend(BackendConfig(), map_bridge=MapCoreBridge(owner, owner))
        frame = Keyframe((0, 1), 10, np.eye(4), np.eye(4), np.ones((8, 3)))
        self.assertTrue(backend.ingest(frame)["retryable"])
        self.assertIsNone(backend.pose_health)
        self.assertIsNone(backend.T_world_odom)
        self.assertTrue(backend.ingest(replace(frame, key=(0, 2)))["retryable"])
        self.assertEqual(backend.ingest(frame)["pose_revision"], 1)
        self.assertTrue(owner.assert_retry)
        self.assertEqual(backend.graph.keys, [frame.key])
        self.assertEqual(len(owner.frames), 1)

    def test_fixed_and_free_factors_do_not_share_frame(self):
        backend = SlamBackend(BackendConfig())
        frame = Keyframe((0, 1), 10, np.eye(4), np.eye(4), np.arange(90.).reshape(-1, 3))
        backend.ingest(frame)
        self.assertGreater(len(backend.optimizer._graph_points_body_list()[0]), 0)
        backend.graph.add_factor(OrientedPlaneCluster(frame.key, frame.points_lidar, np.zeros(3),
                                                      np.array([0., 0., 1.]), .1))
        self.assertEqual(len(backend.optimizer._graph_points_body_list()[0]), 0)
