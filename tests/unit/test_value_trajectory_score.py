"""验证联合定位口径、端点外参和缺失参考，全程只用内存。"""

import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.probability_map import trajectory_score as score


def path(t):
    t = np.asarray(t)
    return np.column_stack([t, t, np.sin(t), np.cos(t), np.zeros((len(t), 3)), np.ones(len(t))])


class TrajectoryScoreTest(unittest.TestCase):
    def test_rigid_alignment_and_body_motion(self):
        gt = path(np.arange(61)/10)
        tr = gt.copy()
        q = Rotation.from_rotvec([.1, .2, .3])
        tr[:, 1:4] = q.apply(gt[:, 1:4]) + [.2, -.8, 1.]
        tr[:, 4:] = q.as_quat()
        row = score.location({"a": tr}, gt, True)["a"]["common"]
        self.assertEqual((row["pairs1s"], row["pairs5s"]), (51, 11))
        for key in ("rmse_mm", "delta1s_mm", "delta5s_mm", "rpe1s_mm", "rpe5s_deg"):
            self.assertAlmostEqual(row[key], 0)

    def test_world_delta_is_not_rotation_error(self):
        gt = path(np.arange(61)/10)
        tr = gt.copy()
        tr[:, 4:] = Rotation.from_euler("z", tr[:, 0] * .1).as_quat()
        row = score.location({"a": tr}, gt)["a"]["common"]
        self.assertNotIn("rpe1s_deg", row)
        self.assertAlmostEqual(row["delta1s_mm"], 0)
        full = score.location({"a": tr}, gt, True)["a"]["common"]
        self.assertAlmostEqual(full["rpe1s_deg"], np.degrees(.1))
        self.assertAlmostEqual(full["rpe5s_deg"], np.degrees(.5))

    def test_no_scale_or_gap_fill(self):
        gt = path(np.arange(81)/10)
        missing = gt[np.r_[0:12, 23:81]].copy()
        missing[:, 1:4] *= 2
        rows = score.location({"full": gt, "partial": missing}, gt)
        self.assertEqual(rows["full"]["all"]["n"], 81)
        self.assertEqual(rows["full"]["common"]["n"], 70)
        self.assertAlmostEqual(rows["partial"]["common"]["coverage_in_span"], 70/81)
        self.assertGreater(rows["partial"]["all"]["rmse_mm"], 100)

    def test_hilti_partial_control(self):
        tr = path([0, .1, .2])
        controls = path([0, .2, .7])
        controls[:, 1:4] += [.059, -.00855, .1964]
        out = score.control_points(tr, controls)
        self.assertEqual(out["indices"], [0, 1])
        self.assertEqual(out["signed_mm"], {"0-1": 0.})

    def test_corridor_inverse_motion(self):
        tr = path([0, 1])
        tr[:, 1:4] = 0
        tr[1, 4:] = Rotation.from_euler("z", np.pi/2).as_quat()
        calib = dict(Rcl=np.eye(3), extrinsic_R=np.eye(3), Pcl=[-1., 0, 0], extrinsic_T=[0., 0, 0])
        expected = np.array([[0., 1., 0., -1.], [-1., 0., 0., -1.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
        anchors = dict(views=[dict(end_ns=0), dict(start_ns=10**9)], T_Cend_Cstart=expected,
                       center_depth_T_Cend_Cstart=expected, published=expected)
        row = score.corridor_endpoints(tr, calib, anchors)
        np.testing.assert_allclose(row["tf"], expected, atol=1e-12)
        self.assertAlmostEqual(row["published"]["position_mm"], 0.)
        short = score.corridor_endpoints(tr[:1], calib, anchors)
        self.assertEqual(short, dict(available=[True, False], coverage=.5))

    def test_insufficient_overlap(self):
        tr = path([1.])
        gt = path([1., 1.1])
        row = score.location({"a": tr}, gt)["a"]["common"]
        self.assertIsNone(row["rmse_mm"])
        self.assertIsNone(score.health(tr)["max_jump1s_m"])
        json.dumps(row, allow_nan=False)

    def test_input_conditions_rejected(self):
        with patch.object(score, "_verified", side_effect=[(("a",), {}), (("b",), {})]):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                score.score("Dynamic01", {"a": "a", "b": "b"}, "gt")

    def test_separate_first_and_visual(self):
        gt = path(np.arange(15)/10)
        tr = gt.copy()
        tr[:, 1:4] *= 2
        receipt = dict(config={}, applied=0, timing_ms={})
        with patch.object(score, "_verified", return_value=(({}, 1, "h", "data", [1]), receipt)), \
                patch.object(score, "sha256_file", return_value="hash"), \
                patch.object(score, "_load", side_effect=[gt, tr, gt]):
            result = score.score("Dynamic03", {"a": "one"}, "gt")
        self.assertGreater(result[score.STAGES[0]]["a"]["common"]["rmse_mm"], 10)
        self.assertAlmostEqual(result[score.STAGES[1]]["a"]["common"]["rmse_mm"], 0)
        json.dumps(result, allow_nan=False)
