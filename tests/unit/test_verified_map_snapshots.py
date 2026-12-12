"""多版本地图的原子发布、并发读写、权威事件重放和中断恢复。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import unittest
from unittest.mock import patch

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import (
    LocalRayBlockEvent, ObservationEvent, RaySample,
)
from embodied_navigation.localization_mapping.verified_map import (
    EvidenceRef, FrameEvidenceBatch, PoseRevisionBatch, VerifiedMapCore,
)
from embodied_navigation.localization_mapping.verified_map import storage
from embodied_navigation.localization_mapping.verified_map.projection import Projection


IDENTITY = pose_from_xyz_yaw((0, 0, 0))


def poses(revision):
    return PoseRevisionBatch(f"poses-{revision}", revision - 1, revision, revision,
                             {a: pose_from_xyz_yaw((sign * revision, 0, 0))
                              for a, sign in (("left", 1), ("right", -1))}, "slam")


def frame(capture, stamp, learned=None):
    observation = ObservationEvent("obs-" + capture, stamp, "left", IDENTITY, "lidar", (), 0)
    ref = EvidenceRef("block-" + capture, observation.observation_id, capture, "left", stamp,
                      stamp if learned is None else learned, "lidar", "lidar")
    rays = (RaySample("first", (0.05, .05, .05), (.35, .05, .05)),
            RaySample("second", None, (.55, .05, .05)))
    return FrameEvidenceBatch("building", "run", "frame-" + capture, capture, (observation,),
                              ray_blocks=(LocalRayBlockEvent(ref, rays),))


def reopened(directory):
    return VerifiedMapCore("building", "run", storage_dir=directory, voxel_m=.1)


def interrupted_writer(directory, stage):
    core = reopened(directory)
    publish = storage.durable_replace

    def stop_at_boundary(path, content):
        if path.parent.name == "blocks" and stage == "block":
            publish(path, content)
            os._exit(73)
        if path.name == "manifest.json" and stage == "manifest":
            os._exit(73)
        publish(path, content)
        if path.name == "manifest.json" and stage == "ack":
            os._exit(73)

    with patch.object(storage, "durable_replace", stop_at_boundary):
        core.submit_frame(frame("late", 10))
    os._exit(74)


class SnapshotTests(unittest.TestCase):
    def test_historical_cutoffs_dependencies_and_atomic_retry(self):
        core = reopened(None)
        core.publish_poses(poses(1))
        batch = frame("first", 20)
        receipt = core.submit_frame(batch)
        first = core.latest()
        self.assertEqual([r.sample_id for r in first.rays], ["first", "second"])
        self.assertAlmostEqual(first.rays[0].origin_W[0], 1.05)
        self.assertIsNone(first.rays[1].origin_W)
        self.assertEqual(core.submit_frame(batch), receipt)
        other_id = core.submit_frame(replace(batch, batch_id="alias"))
        self.assertEqual(other_id.end_offset, receipt.end_offset)
        self.assertEqual(core.latest(), first)
        with self.assertRaises(ValueError):
            core.submit_frame(replace(frame("other", 30), batch_id=batch.batch_id))
        with self.assertRaises(ValueError):
            core.slice(99, 1, end_offset=receipt.end_offset - 1)
        with self.assertRaises(ValueError):
            core.publish_poses(replace(poses(2), base_pose_revision=0))
        with self.assertRaises(ValueError):
            core.submit_frame(replace(batch, session_id="other"))
        with self.assertRaises(TypeError):
            first.anchors["other"] = IDENTITY
        core.submit_frame(frame("older", 10, learned=20))
        second = core.latest()
        self.assertEqual(first.key.as_of_ns, second.key.as_of_ns)
        self.assertEqual(len(second.rays), 4)
        self.assertEqual(core.slice(20, 1, end_offset=first.key.end_offset), first)
        self.assertEqual(len(core.slice(19, 1).rays), 0)
        self.assertEqual(len(core.slice(20, 0).rays), 0)
        diff = core.changes(first.key, second.key)
        self.assertTrue(diff.added_ids and diff.changed_bounds_W)
        self.assertEqual(core.changes(first.key, first.key).changed_bounds_W, ())
        self.assertTrue(core.changes(replace(first.key, epoch=9), second.key).full_refresh)

    def test_late_arrival_during_projection_cannot_publish_a_stale_prefix(self):
        core = reopened(None)
        core.publish_poses(poses(1))
        old = core.latest()
        entered, proceed = Event(), Event()
        build = Projection.build

        def paused(projector, prefix, key, settings, previous=None):
            if not entered.is_set():
                entered.set()
                if not proceed.wait(5):
                    raise RuntimeError("test synchronization failed")
            return build(projector, prefix, key, settings, previous)

        external = ObservationEvent("external", 12, "right", IDENTITY, "camera", (), 0)
        with patch.object(Projection, "build", paused), ThreadPoolExecutor(max_workers=2) as workers:
            pending = workers.submit(core.submit_frame, frame("new", 11))
            try:
                self.assertTrue(entered.wait(5))
                self.assertIs(core.latest(), old)
                core.memory_log.append_batch((external,))
                next_writer = workers.submit(core.publish_poses, poses(2))
            finally:
                proceed.set()
            self.assertGreater(next_writer.result().end_offset, pending.result().end_offset)
        self.assertEqual(core.latest().key.end_offset, len(core.memory_log))
        self.assertEqual(core.latest().key.pose_revision, 2)
        self.assertEqual(core.slice(old.key.as_of_ns, 1, end_offset=old.key.end_offset), old)

    def test_ten_thousand_interleaved_operations_keep_anchor_pairs_atomic(self):
        core = reopened(None)
        first = poses(1)
        core.publish_poses(first)
        barrier = Barrier(5)
        reads = 2500

        def read(seed):
            rng = random.Random(seed)
            barrier.wait()
            revisions = set()
            for _ in range(reads):
                snap = core.latest()
                revision = snap.key.pose_revision
                self.assertEqual((snap.anchors["left"][0][3], snap.anchors["right"][0][3]),
                                 (revision, -revision))
                revisions.add(revision)
                if rng.randrange(41) == 0:
                    self.assertEqual(snap, core.slice(snap.key.as_of_ns, revision,
                                                      end_offset=snap.key.end_offset))
            return revisions

        def write():
            barrier.wait()
            for revision in range(2, 33):
                core.publish_poses(poses(revision))
                self.assertEqual(core.publish_poses(first).end_offset, 2)

        with ThreadPoolExecutor(max_workers=5) as pool:
            readers = [pool.submit(read, seed) for seed in range(4)]
            pool.submit(write).result()
            self.assertTrue(all(f.result() for f in readers))
        self.assertEqual(core.latest().key.pose_revision, 32)

    def test_process_exit_at_block_manifest_and_ack_boundaries(self):
        ctx = multiprocessing.get_context("fork")
        for stage in ("block", "manifest", "ack"):
            with self.subTest(stage=stage), TemporaryDirectory() as directory:
                core = reopened(directory)
                core.publish_poses(poses(1))
                before = core.latest()
                process = ctx.Process(target=interrupted_writer, args=(directory, stage))
                process.start()
                process.join(10)
                self.assertEqual(process.exitcode, 73)
                after = reopened(directory)
                if stage == "ack":
                    self.assertEqual(len(after.latest().rays), 2)
                else:
                    self.assertEqual(after.latest(), before)
                reference = reopened(None)
                reference.publish_poses(poses(1))
                ref = reference.submit_frame(frame("late", 10))
                self.assertEqual(after.submit_frame(frame("late", 10)), ref)
                self.assertEqual(after.latest(), reference.latest())
                self.assertEqual(after.latest(), reopened(directory).latest())
                self.assertEqual(after.slice(1, 1, end_offset=before.key.end_offset), before)

    def test_shared_ledger_has_independent_ir_and_publication_boundaries(self):
        with TemporaryDirectory() as directory:
            core = reopened(directory)
            initial = core.publish_poses(poses(1))
            external = frame("shared", 10)
            core.memory_log.append_batch((*external.observations, *external.ray_blocks))
            alias = frame("other", 11)
            core.submit_frame(replace(alias, ray_blocks=()))
            published = core.latest()
            self.assertTrue(published.changed_bounds_W)
            self.assertGreater(published.key.end_offset, initial.end_offset + 2)
            self.assertEqual(reopened(directory).latest(), published)

    def test_storage_checks_identity_stale_writers_and_digest(self):
        with TemporaryDirectory() as directory:
            writer, stale = reopened(directory), reopened(directory)
            writer.publish_poses(poses(1))
            with self.assertRaisesRegex(RuntimeError, "stale"):
                stale.publish_poses(poses(1))
            self.assertEqual(stale.latest().key.end_offset, 0)
            with self.assertRaisesRegex(ValueError, "configuration"):
                VerifiedMapCore("building", "other", storage_dir=directory)
            block = Path(directory) / "blocks" / writer.storage.commits[0]["events"]
            block.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                reopened(directory)
