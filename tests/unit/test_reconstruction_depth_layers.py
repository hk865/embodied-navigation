"""在纯数组上区分玻璃首交、后层深度、逐束原点和留出机位。"""

from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]/"experiments"
sys.path[:0] = [str(_ROOT/name) for name in ("isaac-robot-reconstruction", "isaac-surface-reconstruction")]
try:
    import depth_layers as layers
finally:
    del sys.path[:2]


class ReferenceLayers(unittest.TestCase):
    """检查参考深度分层时的首交、背景与漏射判定。"""
    def test_miss_on_selected_last_face_never_classifies_as_glass(self):
        scene = layers.Reference.__new__(layers.Reference)
        scene.selected = np.array([False, True])
        scene.whole, scene.other = Mock(), Mock()
        rays = np.arange(9).reshape(3, 3)
        origins = rays+.03
        scene.whole.cast.return_value = np.array([1., 0., 2.]), np.array([0, -1, 1]), None
        scene.other.cast.return_value = np.array([7.]), None, None
        pose = np.eye(4)
        _, selected, other = scene.cast(pose, rays, origins)
        np.testing.assert_array_equal(selected, [False, False, True])
        np.testing.assert_array_equal(other, [0., 0., 7.])
        _, directions, starts = scene.other.cast.call_args.args
        np.testing.assert_array_equal(directions, rays[2:])
        np.testing.assert_array_equal(starts, origins[2:])

    def test_sensor_depth_behind_panel_does_not_replace_the_score(self):
        acc = defaultdict(Counter)
        original = np.array([4., 5., 2., 0.])
        sensor = np.array([7., 5., 2., 3.])
        estimate = np.array([4.001, 5.002, 0., 3.])
        result = layers.compare(acc, sensor, estimate, original, np.array([True, False, False, False]),
                                np.array([7., 0., 0., 0.]))
        table = layers.summarize(acc)
        self.assertEqual(result["on_panel"], 1)
        self.assertEqual(result["map_on_first"], 1)
        self.assertEqual(result["behind"], 1)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(table["map_sensor"]["n"], 4)
        self.assertEqual(table["map_sensor"]["ok10"], .5)
        self.assertEqual(table["panel_sensor_first"]["ok10"], 0.)
        self.assertEqual(table["panel_sensor_behind"]["ok10"], 1.)
        self.assertEqual(table["panel_map_first"]["ok10"], 1.)
        self.assertEqual(table["map_first"]["n"], 3)

    def test_unobserved_background_is_missing_not_zero_depth(self):
        acc = defaultdict(Counter)
        layers.compare(acc, np.array([3., 0.]), np.array([3., 1.]), np.array([3., 2.]),
                       np.array([True, True]), np.array([0., 5.]))
        result = layers.summarize(acc)
        self.assertEqual(result["map_sensor"]["n"], 1)
        self.assertEqual(result["panel_sensor_behind"]["n"], 0)
        self.assertIsNone(result["panel_sensor_behind"]["ok10"])
        self.assertIsNone(result["other_map_sensor"]["rmse_mm"])

    def test_estimate_changes_only_reconstruction_query(self):
        scene, model = Mock(), Mock()
        held = SimpleNamespace(poses={"k": np.eye(4)}, root=None, rays=np.array([[[0., 0., 1.]]]))
        estimate = np.eye(4)
        estimate[1, 3] = 1.
        scene.cast.return_value = np.array([2.]), np.array([True]), np.array([5.])
        model.cast.return_value = np.array([2.]), None, None
        with patch.object(layers, "read_depth", return_value=np.array([[5.]])):
            report = layers.audit(held, model, scene, True, {"k": estimate})
        np.testing.assert_array_equal(scene.cast.call_args.args[0], np.eye(4))
        np.testing.assert_array_equal(model.cast.call_args.args[0], estimate)
        self.assertEqual(report["counts"]["behind"], 1)
        self.assertIn("missed", report["counts"])
        self.assertEqual(report["counts"]["missed"], 0)

    def test_refuse_one_pose_file_for_repeated_frame_numbers(self):
        with self.assertRaisesRegex(ValueError, "逐趟"):
            layers.evaluate(None, None, None, None, "glass", ["a", "b"], "one.json")
