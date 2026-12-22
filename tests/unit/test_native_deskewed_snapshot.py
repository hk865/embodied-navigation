"""从暂存的原生快照桥写盘，核对中端读回的射线、首发位姿及图像时间。"""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source
from embodied_navigation.localization_mapping.midterm_map import MidtermSpatialMap


ROOT = Path(__file__).resolve().parents[2]


class NativeDeskewedSnapshotTest(unittest.TestCase):
    def test_lio_rays_and_vio_metadata_survive_slot_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = stage_fast_livo2_source(ROOT / "third_party/fast_livo2", root / "stage")
            core = stage / "fast_livo2_core"
            driver, binary, spool = root / "driver.cpp", root / "driver", root / "spool"
            driver.write_text(DRIVER, encoding="utf-8")
            compiled = subprocess.run(
                ["g++", "-std=c++17", "-pthread", "-I", str(core / "include"),
                 str(core / "src/backend/snapshot_bridge.cpp"), str(driver), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(binary), str(spool)], cwd=root, timeout=10, capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)

            archive = root / "archive"
            status = json.loads((archive / "bridge_status.json").read_text())
            self.assertEqual(status["archive_limit"], 3)
            self.assertEqual(status["written"], 3)
            self.assertEqual(status["spool_dropped"], 0)
            self.assertEqual(status["unmatched_vio"], 0)
            self.assertEqual(status["last_measurement_ns"], 5)
            self.assertEqual(len(list(archive.glob("kf_*"))), 3)
            last_meta = json.loads((archive / "kf_1_3" / "metadata.json").read_text())
            self.assertEqual(last_meta["stamp_ns"], 3)
            self.assertEqual(last_meta["image_stamp_ns"], 3)
            self.assertEqual(last_meta["final_stage"], "livo")

            store = MidtermSpatialMap()
            for seq in range(1, 6):
                with self.subTest(sequence=seq):
                    path = spool / f"kf_1_{seq}"
                    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
                    frame = store.ingest_snapshot_bridge_dir(path, submap_id="room")
                    stamp = 1_700_000_000_123_456_789 + seq * 2_000_000_000
                    self.assertEqual((frame.frame_id, frame.stamp_ns), (seq, stamp))
                    self.assertEqual(meta["final_stage"], {1: "livo", 2: "lio_vio_skipped"}.get(seq, "lio"))
                    self.assertEqual(meta["T_odom_body"][0][3], 101 if seq == 1 else seq)
                    self.assertEqual(meta["T_odom_body_lio"][0][3], seq)
                    self.assertEqual(frame.T_odom_body[0, 3], seq)
                    self.assertEqual(frame.T_body_lidar[1, 3], 0.25)
                    image, exposure = (stamp - 123_457, stamp) if seq <= 2 else (None, None)
                    self.assertEqual((meta["image_stamp_ns"], meta["exposure_stamp_ns"]), (image, exposure))
                    self.assertEqual((frame.image_stamp_ns, frame.exposure_stamp_ns), (image, exposure))
                    self.assertEqual(meta["has_visual_exposure"], seq == 1)
                    self.assertEqual(meta["inv_expo_time"], 0.25 if seq == 1 else 1.0)
                    self.assertEqual(frame.exposure_a, 4.0 if seq == 1 else 1.0)

                    # 配准质心一直是两行，原始束的采样点号可以越过这两行。
                    self.assertEqual((meta["point_count"], meta["source_point_count"]), (2, 2))
                    centroids = [[90, seq, -1], [91, seq, -1]]
                    cloud = (path / "points_lidar.pcd").read_text(encoding="ascii")
                    np.testing.assert_array_equal(np.loadtxt(cloud.split("DATA ascii\n")[1].splitlines()), centroids)
                    self.assertFalse(meta["has_time_offsets"])
                    self.assertFalse((path / "point_time_offsets_ns.bin").exists())
                    rays = path / "deskewed_rays.bin"
                    if seq <= 3:
                        indices = [2, 5, 8] if seq == 1 else [1]
                        self.assertEqual(frame.ray_source, "deskewed")
                        self.assertEqual(frame.source_count, 11 if seq == 1 else 2)
                        self.assertEqual(rays.stat().st_size, 40 * len(indices))
                        np.testing.assert_array_equal(frame.source_indices, indices)
                        np.testing.assert_array_equal(frame.points_lidar, [[i, seq, 3] for i in indices])
                        np.testing.assert_array_equal(frame.ray_origins_lidar, [[-i / 8, 0, seq] for i in indices])
                        np.testing.assert_array_equal(frame.point_time_offsets_ns, [i - 3_000_000_000 for i in indices])
                    else:
                        self.assertEqual((meta["ray_count"], meta["ray_source_count"]), (0, 0))
                        self.assertFalse(rays.exists())
                        self.assertEqual(frame.ray_source, "snapshot_centroids")
                        self.assertIsNone(frame.source_indices)
                        self.assertIsNone(frame.point_time_offsets_ns)
                        np.testing.assert_array_equal(frame.points_lidar, centroids)


DRIVER = r"""
#include "fast_livo2_core/backend/snapshot_bridge.hpp"
#include <cassert>
#include <chrono>
#include <thread>

using namespace fastlivo_backend;

int main(int argc, char **argv) {
    assert(argc == 2);
    BridgeOptions opts;
    opts.spool_directory = argv[1];
    opts.queue_capacity = 1;
    opts.max_points = 4;
    SnapshotBridge bridge(opts);
    DeskewedScan scan;
    scan.rows.resize(opts.max_points);
    auto extrinsic = identity_transform();
    extrinsic[7] = 0.25;
    // 容量为一的队列共有三个槽位，五次顺序写入必定发生复用。
    for (uint64_t seq = 1; seq <= 5; ++seq) {
        const uint64_t stamp = 1700000000123456789ULL + seq * 2000000000ULL;
        auto lio = identity_transform();
        lio[3] = seq;
        auto vio = lio;
        vio[3] += 100;
        scan.begin(seq == 1 ? 11 : (seq <= 3 ? 2 : 0));
        // 逆向传播没有覆盖第零束。有效记录只占缓冲区尾部。
        for (size_t i = scan.source_count; i > 1;) {
            --i;
            if (scan.select(i)) {
                scan.rows[scan.rows.size() - ++scan.count] = {
                    {float(i), float(seq), 3}, {-float(i)/8, 0, float(seq)}, int64_t(i)-3000000000LL, i};
            }
        }
        const auto centroid = [seq](size_t i) { return PointXYZ{90+float(i), float(seq), -1}; };
        assert(bridge.on_lio(stamp, lio, extrinsic, seq <= 2, 2, centroid,
                             seq == 5 ? nullptr : &scan, stamp - 123457));
        if (seq <= 2) {
            // 原生缓存可在 VIO 归来前复用，已接收的射线应由快照持有。
            std::fill(scan.rows.begin(), scan.rows.end(), DeskewedRay{});
            assert(!bridge.on_vio(stamp - 123457, true, vio, 0.5));
            assert(bridge.on_vio(stamp, seq == 1, vio, 0.25));
        }
        while (bridge.stats().written < seq) {
            assert(bridge.stats().io_failed == 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    bridge.close();
    const auto stats = bridge.stats();
    assert(stats.written == 5 && stats.unmatched_vio == 2);
    // 即使定位缓冲只允许一帧，归档仍可积累三帧并在额度用完后停止写盘。
    opts.spool_directory = "archive";
    opts.min_interval_ns = opts.max_interval_ns = 0;
    opts.max_ready_directories = 1;
    opts.archive_limit = 3;
    opts.queue_capacity = 4;
    SnapshotBridge archive(opts);
    for (uint64_t stamp = 1; stamp <= 5; ++stamp) {
        const auto reader = [](size_t) { return PointXYZ{1, 2, 3}; };
        const bool accepted = archive.on_lio(stamp, extrinsic, extrinsic, true, 1, reader, nullptr, stamp);
        assert(accepted == (stamp <= 3));
        assert(archive.archive_full() == (stamp >= 3));
        assert(archive.on_vio(stamp, true, extrinsic, 1.0) == accepted);
    }
    archive.close();
    bool refused = false;
    try {
        SnapshotBridge other(opts);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    assert(refused);
}
"""
