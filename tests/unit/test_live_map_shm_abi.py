"""跨语言 C++17 与 Python 双缓冲共享内存（LVPL / LVFT）二进制 ABI 验收。"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.verified_map import live_shm
from embodied_navigation.localization_mapping.verified_map.live_shm import (
    FLAG_REPROJECT_REQUIRED,
    HEALTH_COVARIANCE_VALID,
    LiveFrontendFeaturesShm,
    LivePlannerShm,
    compute_pose_jump_requires_reproject,
    stable_hash64,
)
from embodied_navigation.project import project_root


class LiveMapShmAbiTests(unittest.TestCase):
    """验证 Python 与 C++17 零拷贝互读 LVPL / LVFT 共享内存结构。"""

    def test_python_and_cpp17_zero_copy_roundtrip_lvpl_and_lvft(self):
        shm_include = project_root() / "src/embodied_navigation/localization_mapping/live_map_shm"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            planner_path = root / "live_planner_local.shm"
            features_path = root / "live_frontend_features.shm"

            cpp_src = root / "abi_probe.cpp"
            cpp_src.write_text(
                """
#include "live_map_shm.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace embodied_navigation::live_map_shm;

int main(int argc, char** argv) {
    assert(argc == 3);
    LivePlannerShmReader pr;
    assert(pr.open(argv[1]));
    LivePlannerSnapshot ps;
    assert(pr.read_latest(ps));
    assert(ps.generation == 2U);
    assert(ps.pose_revision == 7U);
    assert((ps.flags & kFlagReprojectRequired) != 0U);
    assert(ps.shape[0] == 4U && ps.shape[1] == 4U && ps.shape[2] == 4U);
    assert(ps.query_voxel(0.37, 0.37, 0.37, false) == 1);
    assert(ps.query_voxel(0.08, 0.08, 0.08, true) == 0);
    assert(std::fabs(ps.esdf[0] - 1.25f) < 1e-5f);
    assert(ps.tracks.size() == 1U);
    assert(std::fabs(ps.tracks[0].vel_xyz[0] - 0.85) < 1e-9);
    assert(std::fabs(ps.tracks[0].forecast_xyz[12] - 4.0) < 1e-9);

    LiveFrontendFeaturesReader fr;
    assert(fr.open(argv[2]));
    LiveFrontendFeaturesSnapshot fs;
    assert(fr.read_latest(fs));
    assert(fs.generation == 1U);
    assert(fs.pose_revision == 7U);
    assert((fs.health_flags & kHealthCovarianceValid) != 0U);
    assert(fs.surfaces.size() == 1U);
    assert(std::fabs(fs.surfaces[0].offset_W - 0.34) < 1e-9);
    assert(fs.anchors.size() == 1U);
    assert(std::fabs(fs.anchors[0].patch_7x7[48] - 48.0f) < 1e-5f);
    assert(fs.point_in_dynamic_exclusion(1.5, 2.5, 0.8, 100));
    assert(!fs.point_in_dynamic_exclusion(5.0, 5.0, 0.8, 100));

    // C++ 端直接写入新代次，校验 Python 零拷贝端能否无误差读回。
    LivePlannerShmWriter pw;
    assert(pw.open(argv[1], 256U, 8U));
    std::vector<int8_t> raw(8, 0), inf(8, 0);
    std::vector<float> esdf(8, 2.5f);
    raw[7] = 1;
    inf[7] = 1;
    DynamicTrackShmRecord tr{};
    tr.track_id = 42U;
    tr.valid_until_ns = 9999;
    tr.pos_xyz[0] = 3.0;
    assert(pw.write(9U, 2000LL, {1.0, 2.0, 3.0}, 0.15, {2U, 2U, 2U}, 0U,
                    raw.data(), inf.data(), esdf.data(), &tr, 1U));

    LiveFrontendFeaturesWriter fw;
    assert(fw.open(argv[2], 32U, 32U, 16U));
    std::array<double, 16> two{1,0,0,0.5, 0,1,0,-0.25, 0,0,1,0.1, 0,0,0,1};
    DynamicExclusionBoxShmRecord box{{10.0,10.0,0.0},{11.0,11.0,2.0},{0.1,0.2,0.0},5000LL};
    assert(fw.write(9U, 2000LL, two, {0.5, -0.25, 0.1}, 12.0, kHealthDegradedVio,
                    nullptr, 0U, nullptr, 0U, &box, 1U));
    std::cout << "CPP_ABI_OK\\n";
    return 0;
}
""",
                encoding="utf-8",
            )
            exe = root / "abi_probe"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-I", str(shm_include), str(cpp_src), "-o", str(exe)],
                check=True,
            )

            p_shm = LivePlannerShm(planner_path, max_cells=256, max_tracks=8)
            f_shm = LiveFrontendFeaturesShm(features_path, max_surfaces=32, max_anchors=32, max_dynamic_boxes=16)
            try:
                raw1 = np.zeros((4, 4, 4), dtype=np.int8)
                inf1 = np.zeros((4, 4, 4), dtype=np.int8)
                esdf1 = np.full((4, 4, 4), 1.25, dtype=np.float32)
                raw1[2, 2, 2] = 1
                inf1[2, 2, 2] = 1
                t0 = time.perf_counter()
                gen1 = p_shm.write_slot(
                    pose_revision=6,
                    as_of_ns=1000,
                    origin_xyz=(0.0, 0.0, 0.0),
                    voxel_m=0.15,
                    raw=raw1,
                    inflated=inf1,
                    esdf=esdf1,
                    tracks=[],
                    reproject_required=False,
                )
                gen2 = p_shm.write_slot(
                    pose_revision=7,
                    as_of_ns=1500,
                    origin_xyz=(0.0, 0.0, 0.0),
                    voxel_m=0.15,
                    raw=raw1,
                    inflated=inf1,
                    esdf=esdf1,
                    tracks=[
                        {
                            "instance_id": "ped_1",
                            "valid_until_ns": 9_000_000_000,
                            "pos_xyz": (1.0, 2.0, 0.0),
                            "vel_xyz": (0.85, 0.0, 0.0),
                            "half_axes": (0.35, 0.35, 0.85),
                            "forecast_xyz": [(2.0, 2.0, 0.0), (2.5, 2.0, 0.0), (3.0, 2.0, 0.0), (3.5, 2.0, 0.0), (4.0, 2.0, 0.0)],
                        }
                    ],
                    reproject_required=True,
                )
                write_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual((gen1, gen2), (1, 2))
                self.assertLess(write_ms, 50.0)

                fgen = f_shm.write_slot(
                    pose_revision=7,
                    as_of_ns=1500,
                    T_world_odom=np.eye(4),
                    center_xyz=(0.0, 0.0, 0.0),
                    radius_m=15.0,
                    health_flags=HEALTH_COVARIANCE_VALID,
                    surfaces=[
                        {
                            "physical_group_id": "floor_0",
                            "anchor_id": "kf_0",
                            "center_W": (1.0, 2.0, -0.34),
                            "normal_W": (0.0, 0.0, 1.0),
                            "offset_W": 0.34,
                            "static_prior": 1.0,
                            "support_bounds_W": ((0.0, 0.0, -0.34), (2.0, 4.0, -0.34)),
                            "plane_cov": np.eye(3).ravel().tolist(),
                            "capture_watermark": 12,
                        }
                    ],
                    anchors=[
                        {
                            "pos_xyz": (1.0, 1.5, 0.4),
                            "normal_xyz": (0.0, 1.0, 0.0),
                            "gradient_norm": 18.5,
                            "voxel_m": 0.05,
                            "anchor_id": "kf_0",
                            "patch_7x7": [float(i) for i in range(49)],
                        }
                    ],
                    dynamic_boxes=[
                        {
                            "bounds_min": (1.0, 2.0, 0.0),
                            "bounds_max": (2.0, 3.0, 1.7),
                            "vel_xyz": (0.6, 0.0, 0.0),
                            "valid_until_ns": 500,
                        }
                    ],
                )
                self.assertEqual(fgen, 1)

                out = subprocess.check_output([str(exe), str(planner_path), str(features_path)], text=True)
                self.assertIn("CPP_ABI_OK", out)

                p_back = p_shm.read_latest()
                self.assertEqual(p_back["generation"], 3)
                self.assertEqual(p_back["pose_revision"], 9)
                self.assertFalse(p_back["reproject_required"])
                self.assertEqual(p_back["shape"], (2, 2, 2))
                self.assertAlmostEqual(float(p_back["esdf"][1, 1, 1]), 2.5, places=5)
                self.assertEqual(p_back["tracks"][0]["track_id"], 42)

                f_back = f_shm.read_latest()
                self.assertEqual(f_back["generation"], 2)
                self.assertAlmostEqual(float(f_back["T_world_odom"][0, 3]), 0.5)
                self.assertEqual(len(f_back["dynamic_boxes"]), 1)
                self.assertEqual(stable_hash64("floor_0"), stable_hash64("floor_0"))
            finally:
                p_shm.close()
                f_shm.close()

    def test_pose_jump_reproject_threshold(self):
        eye = np.eye(4)
        small = np.eye(4)
        small[0, 3] = 0.08
        self.assertFalse(compute_pose_jump_requires_reproject(eye, small))
        big_trans = np.eye(4)
        big_trans[0, 3] = 0.22
        self.assertTrue(compute_pose_jump_requires_reproject(eye, big_trans))
        big_yaw = np.eye(4)
        rad = math.radians(4.5)
        big_yaw[:2, :2] = [[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]]
        self.assertTrue(compute_pose_jump_requires_reproject(eye, big_yaw))


class LiveMapShmFaultTests(unittest.TestCase):
    """在实际映射上交叉验证结构偏移、容量、并发发布与文件换代。"""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.exe = Path(temp.name) / "probe"
        assertions = []
        for record in (
            live_shm.LivePlannerShmHeader, live_shm.LiveFrontendFeaturesHeader,
            live_shm.DynamicTrackShmRecord, live_shm.VerifiedSurfaceShmRecord,
            live_shm.RefinedTextureAnchorShmRecord, live_shm.DynamicExclusionBoxShmRecord,
        ):
            name = record.__name__
            assertions.append(f"static_assert(alignof({name}) == {ctypes.alignment(record)});")
            assertions.append(f"static_assert(sizeof({name}) == {ctypes.sizeof(record)});")
            for field, _ in record._fields_:
                offset = getattr(record, field).offset
                assertions.append(f"static_assert(offsetof({name}, {field}) == {offset});")
        cpp = """
#include "live_map_shm.hpp"
#include <cassert>
#include <iostream>
using namespace embodied_navigation::live_map_shm;
""" + "\n".join(assertions) + """
int main(int argc, char **argv) {
    const std::string mode = argv[1];
    const char *path = argv[2];
    LivePlannerShmReader pr;
    LiveFrontendFeaturesReader fr;
    LivePlannerSnapshot p;
    LiveFrontendFeaturesSnapshot f;
    p.generation = f.generation = 123;
    if (mode == "LVPL") {
        assert(!pr.open(path) || !pr.read_latest(p));
        assert(p.generation == 123);
    } else if (mode == "LVFT") {
        assert(!fr.open(path) || !fr.read_latest(f));
        assert(f.generation == 123);
    } else if (mode == "limits") {
        int8_t cell = 1;
        float dist = 0;
        LivePlannerShmWriter w;
        assert(!w.open(path, UINT32_MAX, 0));
        assert(!w.open(path, 1, UINT32_MAX));
        assert(w.open(path, 1, 1));
        assert(!w.write(1, 1, {}, .1, {1U<<31, 1U<<31, 4}, 0, &cell, &cell, &dist, nullptr, 0));
        assert(!w.write(1, 1, {}, .1, {1,1,1}, 0, &cell, &cell, &dist, nullptr, 1));
        assert(!w.write(1, 1, {}, .1, {1,1,1}, 0, nullptr, &cell, &dist, nullptr, 0));
        assert(!w.write(1, -1, {}, .1, {1,1,1}, 1, &cell, &cell, &dist, nullptr, 0));
        assert(w.write(1, 1, {}, .1, {1,1,1}, 1, &cell, &cell, &dist, nullptr, 0));
        assert(pr.open(path) && pr.read_latest(p));
        assert(p.query_voxel(NAN, 0, 0) == -1 && p.query_voxel(1e300, 0, 0) == -1);
        assert(w.open(path, 3, 2));
        assert(w.write(2, 2, {}, .1, {1,1,1}, 0, &cell, &cell, &dist, nullptr, 0));
        assert(pr.read_latest(p) && p.generation == 2 && p.last_reproject_generation == 1);
        assert(::truncate(path, 0) == 0);
        assert(!pr.read_latest(p));
        assert(!w.write(3, 3, {}, .1, {1,1,1}, 0, &cell, &cell, &dist, nullptr, 0));
        w.close();
        LiveFrontendFeaturesWriter fw;
        assert(!fw.open(path, UINT32_MAX, 0, 0));
        assert(fw.open(path, 1, 1, 1));
        assert(!fw.write(1, 1, {}, {}, NAN, 0, nullptr, 0, nullptr, 0, nullptr, 0));
        assert(!fw.write(1, 1, {}, {}, 1, 0, nullptr, 1, nullptr, 0, nullptr, 0));
        assert(!fw.write(1, 1, {}, {}, 1, 0, nullptr, 0, nullptr, 1, nullptr, 0));
        assert(!fw.write(1, 1, {}, {}, 1, 0, nullptr, 0, nullptr, 0, nullptr, 1));
        DynamicExclusionBoxShmRecord box{};
        assert(fw.write(1, 1, {}, {}, 1, 0, nullptr, 0, nullptr, 0, &box, 1));
        assert(fr.open(path) && fr.read_latest(f) && !f.point_in_dynamic_exclusion(0, 0, 0, 1));
        fw.close();
    } else {
        assert(pr.open(path));
        std::cout << "ready" << std::endl;
        while (true) {
            if (!pr.read_latest(p)) continue;
            const auto n = p.generation;
            assert(p.pose_revision == n && p.as_of_ns == int64_t(n));
            assert(p.map_token[0] == n % 256 && p.tracks.size() == 1 && p.tracks[0].pos_xyz[0] == n);
            for (auto v : p.raw) assert(v == n % 2);
            for (auto v : p.inflated) assert(v == (n + 1) % 2);
            for (auto v : p.esdf) assert(v == n);
            if (n == 256) break;
        }
    }
}
"""
        include = project_root() / "src/embodied_navigation/localization_mapping/live_map_shm"
        subprocess.run(["c++", "-std=c++17", "-O2", "-fstrict-aliasing", "-I", str(include),
                        "-x", "c++", "-", "-o", str(cls.exe)], input=cpp, text=True, check=True)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "live.shm"
        self.planner = LivePlannerShm(self.path, max_cells=33, max_tracks=1)
        self.features = LiveFrontendFeaturesShm(self.path, max_surfaces=1, max_anchors=1, max_dynamic_boxes=1)
        self.addCleanup(self.planner.close)
        self.addCleanup(self.features.close)

    @staticmethod
    def _grid(n=1):
        raw = np.full((2, 2, 8), n % 2, dtype=np.int8)
        return dict(pose_revision=n, as_of_ns=n, origin_xyz=(0., 0., 0.), voxel_m=.1,
                    raw=raw, inflated=1 - raw, esdf=raw * 0. + n, tracks=[dict(pos_xyz=(n, 0., 0.))],
                    map_token=(bytes([n % 256]) + bytes(range(1, 32))).hex())

    @staticmethod
    def _features():
        return dict(pose_revision=1, as_of_ns=1, T_world_odom=np.eye(4), center_xyz=(0., 0., 0.),
                    radius_m=1., surfaces=[dict(plane_cov=np.eye(3))],
                    anchors=[dict(patch_7x7=np.ones((7, 7)))], dynamic_boxes=[{}])

    def test_torn_payload_retried_and_never_returned(self):
        self.planner.write_slot(**self._grid())
        reader = LivePlannerShm(self.path, readonly=True)
        self.addCleanup(reader.close)
        original = reader._copy_slot

        def raced(*args):
            value = original(*args)
            self.planner.write_slot(**self._grid(value["generation"] + 1))
            return value

        with patch.object(reader, "_copy_slot", side_effect=raced) as copy:
            self.assertIsNone(reader.read_latest())
            self.assertEqual(copy.call_count, 8)
        self.assertEqual(reader.read_latest()["generation"], 9)

    def test_file_truncated_after_copy_before_final_sequence_check(self):
        self.planner.write_slot(**self._grid())
        reader = LivePlannerShm(self.path, readonly=True)
        self.addCleanup(reader.close)
        original = reader._copy_slot

        def truncated(*args):
            value = original(*args)
            os.truncate(self.path, 0)
            return value

        with patch.object(reader, "_copy_slot", side_effect=truncated):
            self.assertIsNone(reader.read_latest())

    def test_cpp_reader_concurrent_python_writer_and_resize(self):
        self.planner.write_slot(**self._grid())
        with subprocess.Popen([self.exe, "monitor", self.path], stdout=subprocess.PIPE, text=True) as probe:
            try:
                self.assertEqual(probe.stdout.readline().strip(), "ready")
                for n in range(2, 257):
                    if n == 128:
                        self.planner.close()
                        self.planner.max_tracks = 2
                    self.assertEqual(self.planner.write_slot(**self._grid(n)), n)
                self.assertEqual(probe.wait(timeout=10), 0)
            finally:
                if probe.poll() is None:
                    probe.kill()

    def test_corrupt_headers_truncated_files_and_slot_bounds(self):
        common = dict(generation=10, seq_lock=3, as_of_ns=-1, slot_bytes=0xffffffff, active_slot=2, version=0,
                      slot_generation=0, slot_pose_revision=9, slot_as_of_ns=-1)
        for writer, data, fields in (
            (self.planner, self._grid(), dict(max_cells=0, max_tracks=0, slot_track_count=2, slot_shape=0,
                                              slot_flags=1, shape=0, voxel_m=-1.)),
            (self.features, self._features(), dict(max_surfaces=0, max_anchors=0, max_dynamic_boxes=0,
                                                  slot_anchor_count=2, slot_dynamic_box_count=2,
                                                  slot_surface_count=2, slot_health_flags=4, radius_m=math.inf)),
        ):
            writer.write_slot(**data)
            original = self.path.read_bytes()
            reader = type(writer)(self.path, readonly=True)
            self.addCleanup(reader.close)
            self.assertIsNotNone(reader.read_latest())
            for field, value in dict(common, **fields).items():
                with self.subTest(field=field, magic=writer._magic):
                    h = writer._header.from_buffer_copy(original)
                    if field == "slot_shape":
                        h.slot_shape[h.active_slot][:] = (2**31, 2**31, 4, 0)
                        h.shape[:] = (2**31, 2**31, 4)
                    elif field in ("radius_m", "as_of_ns"):
                        setattr(h, field, value)
                        getattr(h, "slot_" + field)[h.active_slot] = value
                    elif field.startswith("slot_") and field != "slot_bytes":
                        getattr(h, field)[h.active_slot] = value
                    elif field == "shape":
                        h.shape[0] = value
                    else:
                        setattr(h, field, value)
                    with self.path.open("r+b") as stream:
                        stream.write(bytes(h))
                    self.assertIsNone(reader.read_latest())
                    subprocess.run([self.exe, writer._magic.decode(), self.path], check=True)
            for length in (len(original) - 1, writer._hdr_size, 0):
                self.path.write_bytes(original[:length])
                self.assertIsNone(reader.read_latest())
                subprocess.run([self.exe, writer._magic.decode(), self.path], check=True)

    def test_capacity_limits_and_invalid_input_leave_active_slot_intact(self):
        subprocess.run([self.exe, "limits", self.path], check=True)
        self.planner.write_slot(**self._grid())
        for bad in (dict(tracks=[{}, {}]), dict(origin_xyz=(0.,)), dict(voxel_m=float("nan")),
                    dict(pose_revision=2**64), dict(as_of_ns=2**63)):
            with self.assertRaises(ValueError):
                self.planner.write_slot(**dict(self._grid(), **bad))
        self.assertEqual(self.planner.read_latest()["generation"], 1)
        self.features.write_slot(**self._features())
        for name in ("surfaces", "anchors", "dynamic_boxes"):
            with self.assertRaises(ValueError):
                self.features.write_slot(**dict(self._features(), **{name: [{}, {}]}))
        with self.assertRaises(ValueError):
            self.features.write_slot(**dict(self._features(), T_world_odom=[1., 2.]))
        self.assertEqual(self.features.read_latest()["generation"], 1)
        with self.assertRaises(ValueError):
            LivePlannerShm(self.path, max_cells=2**32).write_slot(**self._grid())
        with self.assertRaises(PermissionError):
            LivePlannerShm(self.path, readonly=True).write_slot(**self._grid())

    def test_resize_keeps_generation_and_reproject_watermark(self):
        self.planner.write_slot(**self._grid(), reproject_required=True)
        reader = LivePlannerShm(self.path, readonly=True)
        self.addCleanup(reader.close)
        self.assertTrue(reader.read_latest()["flags"])
        writer = LivePlannerShm(self.path, max_cells=33, max_tracks=2)
        self.addCleanup(writer.close)
        payload = dict(self._grid(2), tracks=[{}, {}])
        writer.write_slot(**payload)
        meta = reader.read_latest(metadata_only=True)
        self.assertEqual((meta["generation"], meta["last_reproject_generation"]), (2, 1))
        self.assertNotIn("raw", meta)
        self.assertEqual(meta["map_token"], payload["map_token"])
        self.assertEqual(len(reader.read_latest()["tracks"]), 2)
        self.features.write_slot(**self._features())
        feature_reader = LiveFrontendFeaturesShm(self.path, readonly=True)
        self.addCleanup(feature_reader.close)
        self.assertIsNotNone(feature_reader.read_latest())
        writer = LiveFrontendFeaturesShm(self.path, max_surfaces=1, max_anchors=2, max_dynamic_boxes=3)
        self.addCleanup(writer.close)
        writer.write_slot(**dict(self._features(), anchors=[{}] * 2, dynamic_boxes=[{}] * 3))
        data = feature_reader.read_latest()
        self.assertEqual((data["generation"], len(data["anchors"]), len(data["dynamic_boxes"])), (2, 2, 3))

    def test_file_descriptors_closed_when_reopening_and_after_open_failure(self):
        def open_fds():
            return sum(str(self.path.parent) in os.path.realpath(fd) for fd in Path("/proc/self/fd").iterdir())

        with patch.object(os, "posix_fallocate", side_effect=OSError("out of space")):
            with self.assertRaises(OSError):
                self.planner.write_slot(**self._grid())
        self.assertFalse(list(self.path.parent.iterdir()))
        self.planner.write_slot(**self._grid())
        for _ in range(20):
            self.assertIsNotNone(LivePlannerShm(self.path, readonly=True).read_latest())
        self.planner.close()
        self.planner.close()
        self.assertEqual(open_fds(), 0)

    def test_reproject_includes_roll_and_invalid_transforms(self):
        for angle, expected in ((3., False), (3.01, True)):
            rotated = np.eye(4)
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            rotated[1:3, 1:3] = ((c, -s), (s, c))
            self.assertEqual(compute_pose_jump_requires_reproject(np.eye(4), rotated), expected)
        for invalid in (np.full((4, 4), np.nan), np.diag([1., 1., -1., 1.]), np.zeros((4, 4)), None):
            self.assertTrue(compute_pose_jump_requires_reproject(np.eye(4), invalid))
