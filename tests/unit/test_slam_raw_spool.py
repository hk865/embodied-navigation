"""逐束原始射线、宿主锚、缺姿态和提交重试的端到端验证。"""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.backend import SlamBackend
from embodied_navigation.localization_mapping.backend.config import BackendConfig
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge, open_runtime_map_bridge
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from embodied_navigation.localization_mapping.backend.scan_context import descriptor
from tests.unit.slam_backend_fixtures import loop_pose_at, make_world
from embodied_navigation.localization_mapping.backend.raw_scan_spool import RawScanSpool


class MapOwner:
    def __init__(self):
        self.key = SimpleNamespace(map_id="map", session_id="run", epoch=1, as_of_ns=0, end_offset=4,
                                   pose_revision=0, config_digest="frozen")
        self.anchors = {"kf:7:1": np.eye(4)}
        self.batches = []
        self.fail = False

    def latest(self):
        return SimpleNamespace(key=SimpleNamespace(**vars(self.key)), anchors=dict(self.anchors),
                               frame_id="map", coverage=SimpleNamespace(missing_reasons=()))

    def submit_frame(self, batch):
        self.batches.append(json.loads(json.dumps(batch.__dict__)))
        if self.fail:
            raise OSError("磁盘暂不可用")
        self.key.end_offset += 1
        return SimpleNamespace(batch_id=batch.batch_id, end_offset=self.key.end_offset,
                               pose_revision=self.key.pose_revision, status="committed")

    def publish_poses(self, batch):
        if self.key.pose_revision != batch.base_pose_revision:
            raise ValueError("stale base pose revision")
        self.anchors.update(batch.anchor_poses)
        self.key.pose_revision = batch.pose_revision
        self.key.end_offset += 1
        self.key.as_of_ns = batch.published_ns
        return SimpleNamespace(batch_id=batch.batch_id, pose_revision=batch.pose_revision)


class RawScanSpoolTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.owner = MapOwner()
        self.bridge = MapCoreBridge(self.owner, self.owner)
        self.spool = RawScanSpool(self.path, self.bridge, BackendConfig())
        self.addCleanup(lambda: self.spool.close())
        self.start = 1_700_000_000_000_000_001
        self.end = self.start + 80_000_000
        self.folder = self.path / f"scan_7_{self.start}"
        mount = np.eye(4)
        mount[0, 3] = 1.
        self.folder.mkdir()
        (self.folder / "metadata.json").write_text(json.dumps({
            "capture_id": f"lidar:7:{self.start}", "epoch": 7, "stamp_ns": self.start,
            "learned_ns": self.end, "point_count": 2, "T_body_lidar": mount.tolist(),
            "time_model": "per_beam", "frame_id": "lidar"}))
        (self.folder / "rays.tsv").write_text(
            f"1 {self.start} 0 0 0 1 0 0 1\n5 {self.start+40_000_000} 0 0 0 0 1 0 0\n")
        self.start_pose = np.eye(4)
        self.start_pose[1, 3] = 20.
        self.end_pose = self.start_pose.copy()
        self.end_pose[0, 3] = 2
        self.end_pose[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        frame = SimpleNamespace(key=(7, 1), stamp_ns=self.start, T_odom_body=self.start_pose)
        self.store = SimpleNamespace(keyframes={(7, 1): frame})

    def test_interpolation_lever_arm_delayed_and_retransmitted(self):
        self.spool.add_odometry(self.start, self.start_pose)
        self.spool.drain(self.store)
        self.assertEqual(self.spool.pending, 1)
        self.assertFalse(self.owner.batches)
        self.assertTrue(self.folder.exists())
        self.spool.close()
        self.spool = RawScanSpool(self.path, self.bridge, BackendConfig())
        self.spool.add_odometry(self.end, self.end_pose)
        self.spool.drain(SimpleNamespace(keyframes={}))
        self.assertEqual(self.spool.committed, 1)
        batch, = self.owner.batches
        obs, = batch["observations"]
        self.assertEqual(obs["submap_id"], "kf:7:1")
        np.testing.assert_allclose(np.array(obs["T_submap_obs"])[:3, 3], [1., 0., 0.])
        rays = batch["ray_blocks"][0]["rays"]
        self.assertEqual(obs["ts_ns"], self.start + 40_000_000)
        self.assertEqual([r["time_offset_ns"] for r in rays], [-40_000_000, 0])
        self.assertEqual([r["sample_id"] for r in rays], [f"lidar:7:{self.start}:1", f"lidar:7:{self.start}:5"])
        np.testing.assert_allclose(rays[0]["endpoint_K"], [2, 0, 0])
        np.testing.assert_allclose(rays[1]["endpoint_K"], [1, np.sqrt(2), 0])
        np.testing.assert_allclose(obs["media_refs"]["origins_K"][1], [1+2**-0.5, 2**-0.5, 0])
        np.testing.assert_allclose(obs["media_refs"]["origins_B"][1], [1., 0., 0.], atol=1e-12)
        self.assertIsNone(rays[1]["origin_K"])
        archive = self.path / "archived_scans" / self.folder.name
        receipt = json.loads((archive / "map_receipt.json").read_text())
        self.assertEqual(receipt["end_offset"], 5)
        shutil.copytree(archive, self.folder)
        self.spool.drain(self.store)
        self.assertEqual(len(self.owner.batches), 1)
        self.assertFalse(self.folder.exists())

    def test_exact_replay_after_map_committed_but_ack_lost(self):
        self.spool.add_odometry(self.start, self.start_pose)
        self.spool.add_odometry(self.end, self.end_pose)
        self.owner.fail = True
        with self.assertRaises(OSError):
            self.spool.drain(self.store)
        self.assertTrue((self.folder / "prepared_frame.json").is_file())
        self.owner.fail = False
        self.owner.anchors["kf:7:1"] = self.end_pose
        self.owner.key.as_of_ns = self.end + 800
        self.spool.drain(self.store)
        self.assertEqual(self.owner.batches[0], self.owner.batches[1])

    def test_no_clock_extrapolation_or_unanchored_promotion(self):
        self.spool.add_odometry(self.start, self.start_pose)
        self.spool.add_odometry(self.end+2_000_000_000, self.end_pose)
        self.spool.drain(self.store)
        self.assertTrue(self.folder.exists())
        self.spool.add_odometry(self.end, self.end_pose)
        self.owner.anchors.clear()
        self.spool.drain(self.store)
        self.assertFalse(self.owner.batches)
        self.assertEqual(self.spool.pending, 1)

    def test_sparse_bootstrap_recovery_and_historical_anchor(self):
        owner = MapOwner()
        owner.anchors.clear()
        backend = SlamBackend(BackendConfig(dynamic_filter_enabled=True),
                              map_bridge=MapCoreBridge(owner, owner))
        epoch = 8

        def scan(index, x, count):
            pose = np.eye(4)
            pose[0, 3] = x
            points = np.tile([1., 0., 0.], (count, 1))
            return Keyframe((epoch, index), index*100_000_000, pose, np.eye(4), points)

        first = backend.ingest(scan(1, 1., 2))
        self.assertEqual(first["skipped_reason"], "insufficient_static_points")
        self.assertIn("error", backend.ingest(scan(2, 2., 0)))
        old = owner.latest()
        self.assertFalse(old.anchors)
        self.assertEqual(len(backend.graph.keys), 0)
        accepted = backend.ingest(scan(3, 3., 12))
        self.assertNotIn("error", accepted)
        self.assertEqual(backend.graph.keys, [(epoch, 3)])
        self.assertEqual(set(owner.anchors), {"odom:8", "kf:8:3"})
        self.assertFalse(old.anchors)
        np.testing.assert_allclose(owner.anchors["odom:8"], np.eye(4))
        self.assertEqual(owner.batches[0]["observations"][0]["submap_id"], "odom:8")
        self.assertEqual(owner.batches[1]["ray_blocks"][0]["rays"], [])
        late = backend.ingest(scan(4, 5., 2))
        self.assertEqual(late["skipped_reason"], "insufficient_static_points")
        obs = owner.batches[-1]["observations"][0]
        self.assertEqual(obs["submap_id"], "kf:8:3")
        self.assertEqual(obs["T_submap_obs"][0][3], 2.)
        self.assertEqual(owner.batches[-1]["ray_blocks"][0]["rays"][0]["endpoint_K"], [3., 0., 0.])
        self.assertEqual(backend.graph.keys, [(epoch, 3)])

    def test_unknown_beam_times_preserve_pending_local_raw(self):
        meta = self.folder / "metadata.json"
        row = json.loads(meta.read_text())
        row["time_model"] = "unknown"
        meta.write_text(json.dumps(row))
        self.spool.add_odometry(self.start, self.start_pose)
        self.spool.add_odometry(self.end, self.end_pose)
        self.spool.drain(self.store)
        self.assertEqual(self.spool.pending, 1)
        self.assertFalse(self.owner.batches)
        self.assertTrue((self.folder / "rays.tsv").is_file())

    def test_prior_read_prefix_separate_writable_session_and_raw_spool(self):
        stores = {}
        prior = MapOwner()
        prior.key.session_id = "reference"
        prior.key.pose_revision = 15
        original = np.eye(4)
        original[2, 3] = 50.
        prior.anchors = {"kf:7:1": original}
        frozen = prior.latest()
        prior.slice = lambda stamp, revision, end_offset: frozen
        args = SimpleNamespace(world_frame="map", verified_map_dir=self.path/"prior", prior_map=self.path/"legacy",
                               map_id="map", session_id="reference", spool=self.path/"current")
        stores[args.verified_map_dir] = prior

        def core(map_id, session_id, *, storage_dir, **settings):
            if storage_dir not in stores:
                owner = MapOwner()
                owner.anchors.clear()
                owner.key.session_id = session_id
                stores[storage_dir] = owner
            return stores[storage_dir]

        bridge = open_runtime_map_bridge(args, core)
        current = bridge.evidence_view
        world_pose = loop_pose_at(3.)
        _, points = make_world().scan_body(world_pose, 42)
        prior_map = MapStore()
        config = BackendConfig(confirmations=2)
        start_frame = Keyframe((7, 0), self.start, np.eye(4), np.eye(4), points)
        host = replace(start_frame, key=(7, 1), stamp_ns=self.start+20_000_000)
        prior_map.add(replace(start_frame, key=(1, 9), capture_ids=("history",)), world_pose,
                      descriptor(points, config.scan_context))
        backend = SlamBackend(config, prior_map=prior_map, map_bridge=bridge)
        first = backend.ingest(start_frame)
        self.assertTrue(first["lost"], first)
        self.assertFalse(current.anchors)
        accepted = backend.ingest(host)
        self.assertTrue(accepted["adopted"], accepted)
        self.assertEqual(accepted["pose_health"]["pose_revision"], 1)
        self.assertEqual(set(current.anchors), {"odom:7", "kf:7:1"})
        self.assertEqual({b["session_id"] for b in current.batches}, {current.key.session_id})
        self.assertNotEqual(current.key.session_id, prior.key.session_id)
        np.testing.assert_allclose(current.anchors["odom:7"], world_pose, atol=.04)
        np.testing.assert_array_equal(prior.anchors["kf:7:1"], original)
        self.assertEqual(prior.key.pose_revision, 15)
        self.assertFalse(prior.batches)
        self.assertEqual(backend.scan_snapshot.key.pose_revision, 15)
        with tempfile.TemporaryDirectory() as spooldir:
            spool = RawScanSpool(Path(spooldir), backend.map_bridge, config)
            try:
                shutil.copytree(self.folder, Path(spooldir)/self.folder.name)
                spool.add_odometry(self.start, self.start_pose)
                spool.add_odometry(self.end, self.end_pose)
                spool.drain(backend.map)
                self.assertEqual(spool.committed, 1)
            finally:
                spool.close()
        batch = current.batches[-1]
        self.assertEqual(batch["observations"][0]["submap_id"], "kf:7:1")
        self.assertEqual(len(batch["ray_blocks"][0]["rays"]), 2)
        prior.key.pose_revision += 1
        self.assertEqual(backend.map_bridge.freeze(self.end).key.pose_revision, 15)
        reopened = open_runtime_map_bridge(args, core)
        self.assertEqual(reopened.reference().key.pose_revision, 15)
        self.assertEqual(reopened.evidence_view.key.session_id, current.key.session_id)

    def test_shared_owner_preserves_prior_keyframe_and_capture_identity(self):
        owner = MapOwner()
        prior_pose = np.eye(4)
        prior_pose[0, 3] = 10.
        owner.anchors["kf:7:1"] = prior_pose
        backend = SlamBackend(BackendConfig(confirmations=1), prior_map=MapStore(),
                              map_bridge=MapCoreBridge(owner, owner))
        self.assertEqual(backend.map_bridge.reference().key.end_offset, 4)
        frame = Keyframe((7, 1), self.start, np.eye(4), np.eye(4), np.ones((9, 3)))
        backend.loop_proposer.search = lambda *unused: (frame.key, SimpleNamespace(T_target_source=np.eye(4)))
        event = backend.ingest(frame)
        self.assertTrue(event["adopted"], event)
        local_id = backend.map_bridge.local_id
        np.testing.assert_array_equal(owner.anchors["kf:7:1"], prior_pose)
        np.testing.assert_array_equal(owner.anchors[local_id("kf:7:1")], np.eye(4))
        self.assertEqual(owner.batches[0]["capture_id"], local_id(frame.capture_id))
        self.assertNotEqual(owner.batches[0]["capture_id"], frame.capture_id)
        self.assertEqual(backend.map_bridge.reference().key.end_offset, 4)
        self.assertGreater(owner.key.end_offset, 4)
