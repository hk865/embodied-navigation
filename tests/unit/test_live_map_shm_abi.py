"""跨语言 C++17 与 Python 双缓冲共享内存（LVPL / LVFT）二进制 ABI 验收。"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import numpy as np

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
