"""原生共享面信息、构建缓存与 FAST-LIVO2 补丁的可执行验收。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping import fast_livo2_source
from embodied_navigation.localization_mapping.backend.accel import accelerator_cache_digest, get_accel_status
from embodied_navigation.localization_mapping.backend.planar_ba import plane_measurement_information


class NativeMeasurementTests(unittest.TestCase):
    def test_header_flags_and_abi_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "backend.cpp"
            source.write_text('#include "measurement.hpp"\n', encoding="utf-8")
            header = root / "measurement.hpp"
            header.write_bytes(b"double measurement();")
            before = accelerator_cache_digest(source, ("-O3",), "lp64")
            self.assertEqual(before, accelerator_cache_digest(source, ("-O3",), "lp64"))
            header.write_bytes(b"float measurement();")
            after = accelerator_cache_digest(source, ("-O3",), "lp64")
            self.assertNotEqual(before, after)
            self.assertNotEqual(after, accelerator_cache_digest(source, ("-O2",), "lp64"))
            self.assertNotEqual(after, accelerator_cache_digest(source, ("-O3",), "ilp32"))

    def test_measurement_blocks_match_dense_joint_noise(self):
        available, error = get_accel_status()
        self.assertTrue(available, error)
        rng = np.random.default_rng(478)
        J, A = rng.normal(size=(15, 6)), rng.normal(size=(15, 3))
        w, r = rng.uniform(0.2, 10., size=15), rng.normal(size=15)
        prior = np.array([[3., 1., .1], [1., 5., -.3], [.1, -.3, 1.]])
        noise = np.diag(1./w) + A @ np.linalg.solve(prior, A.T)
        for native in (False, True):
            fixed, effective, gradient = plane_measurement_information(J, A, w, r, prior, use_cpp=native)
            np.testing.assert_allclose(fixed, (J.T * w) @ J)
            np.testing.assert_allclose(effective, J.T @ np.linalg.solve(noise, J), atol=1e-10)
            np.testing.assert_allclose(gradient, J.T @ np.linalg.solve(noise, r), atol=1e-10)

    def test_zero_prior_rank_deficient_nuisance_adds_no_damping(self):
        J = np.ones((8, 6))
        A = np.zeros((8, 3))
        A[:, -1] = -1
        for native in (False, True):
            _, effective, gradient = plane_measurement_information(
                J, A, np.ones(8), np.ones(8), np.zeros((3, 3)), use_cpp=native)
            np.testing.assert_allclose(effective, 0., atol=1e-11)
            np.testing.assert_allclose(gradient, 0., atol=1e-11)

    def test_staged_frontend_conditions_shared_returns_and_rejects_future_snapshot(self):
        vendor = Path(__file__).resolve().parents[2] / "third_party" / "fast_livo2"
        def source_hash():
            return hashlib.sha256((vendor / "fast_livo2_core/src/voxel_map.cpp").read_bytes()).digest()

        before = source_hash()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            staged = fast_livo2_source.stage_fast_livo2_source(vendor, root / "build")
            receipt = json.loads((root / "build/source_stage.json").read_text())
            self.assertEqual(receipt["patch_order"], list(fast_livo2_source.FAST_LIVO2_BUILD_PATCHES))
            self.assertEqual([entry["returncode"] for entry in receipt["patches"]], [0]*len(receipt["patches"]))
            self.assertEqual(source_hash(), before)
            key = dict(map_id="synthetic", session_id="scene", epoch=1, end_offset=3,
                       as_of_ns=100, pose_revision=0, config_digest="test")
            plane = dict(physical_group_id="floor", state="verified", map_role="permanent",
                         center_W=[0, 0, 0], normal_W=[0, 0, 1], last_hit_ns=90,
                         support_bounds_W=[[-3, -3, 0], [3, 3, 0]],
                         plane_cov=np.diag([0, 0, .25]).ravel().tolist())
            vehicle = dict(plane, physical_group_id="car", map_role="semi_static_aux", center_W=[3, 0, 1],
                           normal_W=[1, 0, 0], static_prior=.7, capture_ids=["old1", "old2"],
                           support_bounds_W=[[3, -1, 1], [3, 1, 2]])
            (root / "verified_surfaces.json").write_text(json.dumps(
                dict(key=key, T_world_odom=np.eye(4).tolist(), source_epoch=7, coverage_complete=True, surfaces=[plane, vehicle])))
            room = root / "room"
            room.mkdir()
            room_faces = []
            for axis in range(3):
                normal = np.eye(3)[axis]
                low, high = np.full(3, -4.), np.full(3, 4.)
                low[axis] = high[axis] = 2.
                room_faces.append(dict(plane, physical_group_id=str(axis), center_W=(2*normal).tolist(),
                                       normal_W=normal.tolist(), support_bounds_W=[low.tolist(), high.tolist()],
                                       plane_cov=(np.eye(3)*.0001).ravel().tolist()))
            (room / "verified_surfaces.json").write_text(json.dumps(
                dict(key=key, T_world_odom=np.eye(4).tolist(), coverage_complete=True, surfaces=room_faces)))
            driver = root / "measure.cpp"
            driver.write_text(r'''
#include "fast_livo2_core/backend/adaptive_scan.hpp"
#include <iostream>
int main(int argc, char** argv) {
    using namespace adaptive_scan;
    Scan scan;
    scan.open(argv[1], 100);
    if (scan.has_permanent()) return 2;
    scan.open(argv[1], 101, 9);
    if (scan.has_permanent()) return 3;
    scan.open(argv[1], 101, 7);
    if (!scan.has_permanent()) return 4;
    std::vector<Return> cloud;
    for (int i=0;i<24;++i)
        cloud.push_back({V3::Zero(), Eigen::Matrix3d::Identity()*.009, std::to_string(i/2)});
    cloud.push_back({V3(3,0,1.5),Eigen::Matrix3d::Identity()*.009,"car-ray"});
    auto run=[&](){return scan.linearize(cloud,Eigen::Matrix3d::Identity(),V3::Zero(),M6::Identity(),20,30,100.);};
    auto block=run();
    std::cout << block.health << "\n" << std::setprecision(17)
              << block.information(5,5) << " " << block.independent(5,5) << "\n";
    scan.open(argv[1],102,7); run();
    scan.open(argv[1],103,7);
    auto aided=run();
    std::cout << aided.health << "\n";
    scan.open(argv[1],104,7,{"old1"});
    std::cout << run().health << "\n";
    Scan room;
    room.open(std::filesystem::path(argv[1])/"room",1000);
    cloud.clear();
    for (int i=0;i<300;++i) {
        V3 point;
        point[i%3]=2.;
        point[(i+1)%3]=(i%7-3)*.4;
        point[(i+2)%3]=(i%11-5)*.2;
        cloud.push_back({point,Eigen::Matrix3d::Identity()*.009,std::to_string(i)});
    }
    std::cout << room.linearize(cloud,Eigen::Matrix3d::Identity(),V3::Zero(),
                                 M6::Identity(),150,300,1.).health << "\n";
}
''', encoding="utf-8")
            core = staged / "fast_livo2_core"
            exe = root / "measure"
            subprocess.run(["g++", "-std=c++17", "-O1", f"-I{core / 'include'}",
                            "-I/usr/include/eigen3", str(core / "src/backend/adaptive_scan.cpp"),
                            str(driver), "-o", str(exe)], check=True, capture_output=True)
            result = subprocess.run([str(exe), str(root)], check=True, text=True, capture_output=True)
            health_text, info, aided_text, revoked_text, room_text = result.stdout.splitlines()
            room_health = json.loads(room_text)
            self.assertEqual(room_health["permanent_geometry_status"], "well_conditioned")
            self.assertLess(room_health["association_probe_count"], 300)
            self.assertEqual(room_health["weak_translation_frame"], "odom")
            health = json.loads(health_text)
            self.assertEqual(health["permanent_geometry_status"], "degenerate")
            self.assertEqual(health["source_snapshot_key"], key)
            self.assertEqual(len(health["selected_observation_ids"]), 12)
            aided, revoked = json.loads(aided_text), json.loads(revoked_text)
            self.assertEqual(aided["tracking_status_after_aid"], "aided")
            self.assertGreater(aided["aid_gains"]["semi_static_aux"], 0)
            self.assertIn("car-ray", aided["selected_observation_ids"])
            self.assertNotIn("car-ray", revoked["selected_observation_ids"])
            self.assertEqual(revoked["aid_gains"]["semi_static_aux"], 0)
            effective, fixed = map(float, info.split())
            self.assertAlmostEqual(effective, 12 / (.01 + 12*.25))
            self.assertAlmostEqual(fixed, 1200.)
