"""室内采集的坐标约定和任务边界。"""

from pathlib import Path
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.street.indoor_route import forward, indoor_poses, room_xyz


CONFIG = Path(__file__).resolve().parents[2] / "configs/simulation/street"


class StreetIndoorTests(unittest.TestCase):
    def test_lab_frame(self):
        np.testing.assert_array_equal(room_xyz([2, 3, -4]), [2, 4, 3])
        self.assertAlmostEqual(np.linalg.det(room_xyz(np.eye(3))), 1)
        np.testing.assert_allclose(forward([1, 2, 3, 90, 0]), [0, 1, 0], atol=1e-8)

    def test_static_camera_path(self):
        cfg = load_json(CONFIG / "indoor.json")
        room = cfg["rooms"]["hospital"]
        gaze = np.array(room["look"])
        poses = np.array(list(indoor_poses(room["at"], gaze, cfg)))
        expected = np.array(room["at"])[[0, -1]] + [0, 0, cfg["rig_height_m"]]
        np.testing.assert_allclose(poses[[0, -1], :3], expected)
        for row, target in zip(poses[[0, -1]], gaze):
            ray = target - row[:3]
            np.testing.assert_allclose(forward(row), ray / np.linalg.norm(ray))
        speeds = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1) * cfg["fps"]
        self.assertLessEqual(speeds.max(), cfg["cruise_mps"] + 1e-8)

    def test_scene_configuration_cannot_preselect_waypoints(self):
        data = load_json(CONFIG / "hospital_go2.json")
        self.assertFalse(data["basement_collision"])
        self.assertEqual(data["waypoints_xyz"], [])
        self.assertFalse({"slam_pose_source", "navigation_pose_source", "interactive_gt_usage"} & data.keys())
