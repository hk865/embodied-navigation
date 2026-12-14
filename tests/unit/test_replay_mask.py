"""离线二次回放的坐标、消费完整性和采样点一一对应测试。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.common.geometry import transform_points
from embodied_navigation.localization_mapping.backend.replay_labels import lidar_labels
from embodied_navigation.localization_mapping.backend.visibility_replay import replay_mask_summary
from embodied_navigation.project import project_root


class ReplayMaskTests(unittest.TestCase):
    def test_recover_lidar_before_visual_update(self):
        world_imu = np.array([[0, -1, 0, 2], [1, 0, 0, 1], [0, 0, 1, 5], [0, 0, 0, 1.]])
        imu_lidar = np.array([[1, 0, 0, .1], [0, 0, -1, .2], [0, 1, 0, .3], [0, 0, 0, 1.]])
        points = np.array([[.11, .45, 1.3], [2.5, 3.2, 0.]])
        world = transform_points(world_imu, transform_points(imu_lidar, points))
        np.testing.assert_allclose(lidar_labels(world, world_imu, imu_lidar), points, atol=1e-12)

    def test_complete_consumption(self):
        line = ("[INFO] [REPLAY_MASK] frames=7 used=7 affected=3 labels=5 removed=3 "
                "misses=1 ambiguous=1 rms_mm=1.25")
        self.assertEqual(replay_mask_summary(line)["removed"], 3)
        for bad in ("", line + "\n" + line, line.replace("used=7", "used=6"),
                    line.replace("labels=5", "labels=4"), line.replace("removed=3", "removed=0")):
            with self.assertRaises(ValueError):
                replay_mask_summary(bad)

    def test_reject_ambiguous_matches(self):
        core = project_root() / "src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core"
        with tempfile.TemporaryDirectory() as build:
            exe = Path(build) / "mask"
            source = Path(__file__).with_suffix(".cpp")
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2", "-I",
                            core / "include/fast_livo2_core/core", source, "-o", exe], check=True)
            subprocess.run([exe, Path(build) / "frames.txt"], check=True)
