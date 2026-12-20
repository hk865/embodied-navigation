"""可见域、长短时证据和基准完整性约束。"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.midterm_map.visual_projection import visible_returns
from embodied_navigation.localization_mapping.midterm_map.visual_motion import FlowConfig, _consistent


_EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments/slam-multiview-visual-surfaces"
sys.path.insert(0, str(_EXPERIMENT))
try:
    from baseline import checked_file, frame_slices
finally:
    sys.path.pop(0)


class VisualEvidenceTest(unittest.TestCase):
    def test_nearest_valid_and_in_front(self):
        """同一像素的无效近点不能遮挡有效点，背向和视野外保持未知。"""
        camera = PinholeCamera(20, 20, 10, 10)
        xyz = np.array([[0, 0, 1], [0, 0, 3], [0, 0, 2], [0, 0, -1], [1, 0, 1], [0, 1, 3.]])
        valid = np.array([False, True, True, True, True, True])
        mask = visible_returns(xyz, valid, camera, np.eye(4), (20, 20))
        np.testing.assert_array_equal(mask, [False, False, True, False, False, True])
        self.assertFalse(visible_returns(xyz, ~np.ones_like(valid), camera, np.eye(4), (20, 20)).any())

    def test_speed_uses_actual_gap_and_direction(self):
        short = np.array([[0.55, 0], [1, 0], [1, 0], [1, 0]])
        long = np.array([[2, 0], [-2, 0], [1, 0], [2, 0]])
        for dt, first in ((0.1, True), (0.116666667, False)):
            actual = _consistent(short, long, dt, 0.3, FlowConfig())
            np.testing.assert_array_equal(actual, [first, False, False, True])

    def test_empty_camera_frame_preserves_raw_order(self):
        frames = [dict(count=3, visible_count=2), dict(count=5, visible_count=0),
                  dict(count=2, visible_count=1)]
        spans = [(a, b) for _, a, b in frame_slices(frames)]
        self.assertEqual(spans, [(slice(0, 3), slice(0, 2)), (slice(3, 8), slice(2, 2)),
                                 (slice(8, 10), slice(2, 3))])

    def test_changed_input_stops_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame"
            path.write_bytes(b"abc")
            digest = sha256_file(path)
            self.assertEqual(checked_file(path, digest), path)
            path.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                checked_file(path, digest)
