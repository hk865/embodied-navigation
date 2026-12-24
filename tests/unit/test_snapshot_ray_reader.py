"""验证中端射线快照、旧质心快照与缓存间的读取边界。"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import MidtermSpatialMap


class SnapshotRayReaderTests(unittest.TestCase):
    def setUp(self):
        """准备包含逐束字段的快照读取样本。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rays = self.root / "deskewed_rays.bin"
        self.legacy_offsets = self.root / "point_time_offsets_ns.bin"
        (self.root / "points_lidar.pcd").write_text("DATA ascii\n30 31 32\n", encoding="ascii")
        self.stamp = 1_700_000_000_123_456_789
        later = np.eye(4)
        later[0, 3] = 10.0
        self.legacy = dict(
            sequence=1, stamp_ns=self.stamp, T_odom_body=later.tolist(),
            T_body_lidar=np.eye(4).tolist(), inv_expo_time=0.25, has_visual_exposure=False,
        )
        self.meta = dict(
            self.legacy, ray_count=2, ray_source_count=5, T_odom_body_lio=np.eye(4).tolist(),
            image_stamp_ns=self.stamp - 100, exposure_stamp_ns=self.stamp,
        )
        self.store = MidtermSpatialMap(cache_limit_bytes=24)
        self._write_rays()

    def _write_rays(self, *, point=1, origin=-0.5, offset=-3_000_000_000, indices=(1, 4)):
        # 独立按协议打包，负偏移特意超出有符号 32 位范围。
        row = struct.Struct("<6fqQ")
        self.rays.write_bytes(
            row.pack(point, 2, 3, origin, 0, 0, offset, indices[0])
            + row.pack(4, 5, 6, 0, 0, 0, 0, indices[1])
        )

    def _read(self, metadata):
        (self.root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return self.store.ingest_snapshot_bridge_dir(self.root, submap_id="room")

    def test_prefers_lio_rays_and_preserves_frame_after_cache_eviction(self):
        frame = self._read(self.meta)
        self.assertEqual(frame.ray_source, "deskewed")
        self.assertIs(frame.beam_offsets_ns, frame.point_time_offsets_ns)
        self.assertEqual((frame.image_stamp_ns, frame.exposure_stamp_ns), (self.stamp - 100, self.stamp))
        self.assertEqual(frame.stamp_ns, self.stamp)
        self.assertEqual(frame.submap_id, "room")
        self.assertEqual(frame.source_count, 5)
        self.assertEqual(frame.exposure_a, 1.0)
        np.testing.assert_array_equal(frame.T_odom_body, np.eye(4))
        np.testing.assert_array_equal(frame.points_lidar, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(frame.ray_origins_lidar, [[-0.5, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(frame.source_indices, [1, 4])
        np.testing.assert_array_equal(frame.point_time_offsets_ns, [-3_000_000_000, 0])
        self.assertIs(self.store.frame_cache.get(1), frame.points_lidar)
        other = self._read(dict(self.meta, sequence=2, image_stamp_ns=None, exposure_stamp_ns=None))
        self.assertIsNone(other.image_stamp_ns)
        self.assertIsNone(other.exposure_stamp_ns)
        self.assertIsNone(self.store.frame_cache.get(1))
        self.assertIs(self.store.get_frame(1), frame)
        for values in (frame.points_lidar, frame.ray_origins_lidar, frame.source_indices, frame.point_time_offsets_ns):
            self.assertFalse(values.flags.writeable)

    def test_legacy_offsets_are_not_deskewed_rays(self):
        no_offsets = self._read(self.legacy)
        self.assertEqual(no_offsets.ray_source, "snapshot_centroids")
        self.assertIsNone(no_offsets.point_time_offsets_ns)
        self.assertEqual(no_offsets.exposure_a, 1.0)
        self.legacy_offsets.write_bytes(struct.pack("<i", 12_500))
        frame = self._read(dict(self.legacy, ray_count=0, has_time_offsets=True, has_visual_exposure=True))
        self.assertEqual(frame.ray_source, "snapshot_centroids")
        self.assertEqual(frame.exposure_a, 4.0)
        self.assertEqual(frame.T_odom_body[0, 3], 10)
        np.testing.assert_array_equal(frame.points_lidar, [[30, 31, 32]])
        np.testing.assert_array_equal(frame.point_time_offsets_ns, [12_500])
        self.assertIsNone(frame.beam_offsets_ns)
        with self.assertRaises(ValueError):
            self._read(dict(self.legacy, point_count=2))

    def test_missing_or_partial_declared_files_never_replace_cached_frame(self):
        previous = self._read(self.meta)
        for path, meta in ((self.legacy_offsets, dict(self.legacy, has_time_offsets=True)), (self.rays, self.meta)):
            length = 4 if path == self.legacy_offsets else 80
            path.unlink(missing_ok=True)
            for size in (None, length - 1, length + 1):
                if size is not None:
                    path.write_bytes(bytes(size))
                with self.subTest(path=path.name, size=size), self.assertRaises(ValueError):
                    self._read(meta)
                self.assertIs(self.store.get_frame(1), previous)
                self.assertIs(self.store.frame_cache.get(1), previous.points_lidar)

    def test_reject_incomplete_pair_and_invalid_counts_or_pose(self):
        for edit in (
            dict(image_stamp_ns=None), dict(exposure_stamp_ns=None), dict(image_stamp_ns=False),
            dict(exposure_stamp_ns=self.stamp + 1), dict(image_stamp_ns=1.5),
            dict(ray_count=-1), dict(ray_count=2.0), dict(ray_source_count=4),
            dict(ray_source_count=5.0), dict(T_odom_body_lio=None),
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self._read(dict(self.meta, **edit))
        for key in ("image_stamp_ns", "exposure_stamp_ns", "T_odom_body_lio", "ray_source_count"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self._read({k: v for k, v in self.meta.items() if k != key})

    def test_reject_future_nonfinite_or_untraceable_rays(self):
        for edit in (
            dict(point=np.inf), dict(origin=np.nan), dict(offset=1),
            dict(indices=(1, 1)), dict(indices=(2, 1)), dict(indices=(1, 5)),
        ):
            self._write_rays(**edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self._read(self.meta)
