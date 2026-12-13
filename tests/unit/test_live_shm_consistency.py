"""双缓冲共享内存的跨进程一致性、发布中断和异常尺寸测试。"""

import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.verified_map.live_shm import (
    LiveFrontendFeaturesHeader,
    LiveFrontendFeaturesShm,
    LivePlannerShm,
    LivePlannerShmHeader,
)
from embodied_navigation.project import project_root


class LiveShmConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.probe = Path(build.name) / "probe"
        include = project_root() / "src/embodied_navigation/localization_mapping/live_map_shm"
        subprocess.run(["c++", "-std=c++17", "-O3", "-I", include, Path(__file__).with_suffix(".cpp"),
                        "-o", cls.probe], check=True)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = LivePlannerShm(Path(temp.name) / "planner", max_cells=4096, max_tracks=1)
        self.f = LiveFrontendFeaturesShm(Path(temp.name) / "features", max_surfaces=1,
                                         max_anchors=0, max_dynamic_boxes=1)
        self.addCleanup(self.p.close)
        self.addCleanup(self.f.close)
        self.publish(1)

    def publish(self, g):
        grid = np.full((16, 16, 16), g % 2, dtype=np.int8)
        self.p.write_slot(pose_revision=g, as_of_ns=g, origin_xyz=(0, 0, 0), voxel_m=.1,
                          raw=grid, inflated=1-grid, esdf=np.full(grid.shape, g, dtype=np.float32),
                          tracks=[dict(pos_xyz=(1, 0, 0), forecast_xyz=[(g, 0, 0)])], map_token=f"{g:064d}")
        self.f.write_slot(pose_revision=g, as_of_ns=g, T_world_odom=np.eye(4), center_xyz=(0, 0, 0), radius_m=5,
                          surfaces=[dict(capture_watermark=g)],
                          dynamic_boxes=[dict(bounds_min=(g-.1, -1, -1), bounds_max=(g+.1, 1, 1),
                                              vel_xyz=(2, 0, 0), valid_until_ns=g+500_000_000)])

    def test_concurrent_publication_and_legacy_token_reset(self):
        with subprocess.Popen([self.probe, self.p.path, self.f.path, "256"],
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                self.assertEqual(proc.stdout.readline().strip(), "ready")
                for generation in range(2, 257):
                    self.publish(generation)
                self.assertEqual(proc.wait(timeout=10), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
        snapshot = self.p.read_latest()
        self.assertEqual(snapshot["generation"], 257)
        self.assertEqual(snapshot["map_token"], "")

    def test_interrupted_publication_recovery_and_malformed_slots(self):
        for damage in ("odd", "overflow", "truncated"):
            with self.subTest(damage=damage):
                for segment, header in ((self.p, LivePlannerShmHeader), (self.f, LiveFrontendFeaturesHeader)):
                    hdr = header.from_buffer_copy(segment.path.read_bytes())
                    if damage == "odd":
                        hdr.seq_lock |= 1
                    elif damage == "overflow":
                        if segment is self.p:
                            hdr.slot_shape[hdr.active_slot][:] = (1 << 31, 1 << 31, 4, 0)
                        else:
                            hdr.slot_surface_count[hdr.active_slot] = 0xffffffff
                    else:
                        segment.close()
                        with segment.path.open("r+b") as stream:
                            stream.truncate(ctypes.sizeof(header))
                    with segment.path.open("r+b") as stream:
                        stream.write(bytes(hdr))
                    reader = type(segment)(segment.path, readonly=True)
                    try:
                        self.assertIsNone(reader.read_latest())
                    finally:
                        reader.close()
                subprocess.run([self.probe, self.p.path, self.f.path, "0"], check=True)
                if damage in ("odd", "overflow"):
                    self.publish(2)
                    self.assertEqual(self.p.read_latest()["map_token"], f"{2:064d}")
                    self.assertEqual(self.f.read_latest()["pose_revision"], 2)

    def test_corrupt_stride_after_open(self):
        with subprocess.Popen([self.probe, self.p.path, self.f.path, "1"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                self.assertEqual(proc.stdout.readline().strip(), "ready")
                for segment, header in ((self.p, LivePlannerShmHeader), (self.f, LiveFrontendFeaturesHeader)):
                    hdr = header.from_buffer_copy(segment.path.read_bytes())
                    hdr.slot_bytes = 0xffffffff
                    with segment.path.open("r+b") as stream:
                        stream.write(bytes(hdr))
                    self.assertIsNone(segment.read_latest())
                proc.communicate(input="x", timeout=10)
                self.assertEqual(proc.returncode, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_failed_conversion_keeps_active_snapshot(self):
        with self.assertRaises(ValueError):
            self.f.write_slot(pose_revision=2, as_of_ns=2, T_world_odom=np.eye(3),
                              center_xyz=(0, 0, 0), radius_m=1)
        self.assertEqual(self.f.read_latest()["generation"], 1)
