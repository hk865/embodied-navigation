"""独立逐点评分反例。用拼装记录检查时间、相机坐标、掩码和标志。"""
import json
from pathlib import Path
import tempfile
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/livo-revisit-gate"))

from depth_diagnostics import pair_people
from people_components import parts, summarise
from people_score import (
    BITS, HEADER, RECORD, PinholeCamera, camera_points, frame, matching, near_depth, point_records,
    receipt, summary, variants,
)


class PeopleScoringTest(unittest.TestCase):
    def test_pairwise_times(self):
        t = np.array([1., 2., 3., 4.])
        # 第三组三者各对图像相差不足 1 ms，但状态和激光间已差 1.6 ms。
        scan = np.array([1., 2.002, 2.9992, 4.0003])
        pose = np.array([1.0002, 2., 3.0008, 4.])
        self.assertEqual(list(matching(t, scan, pose)), [(0, 0, 0), (3, 3, 3)])

    def test_nontrivial_pose_and_extrinsic(self):
        s = np.sqrt(.5)
        pose = np.array([0., 1., 2., 3., 0., 0., s, s])
        xyz = np.array([[3., 3., 6.]])
        rot = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        result = camera_points(xyz, pose, rot, np.array([.3, .4, .1]))
        np.testing.assert_allclose(result, [[-1.7, -.6, 3.1]], atol=1e-12)

    def test_only_near_surface(self):
        camera = PinholeCamera(2., 2., 1., 1.)
        depth = np.full((3, 3), 2000, np.uint16)
        depth[0, 0] = 0
        points = np.array([[0., 0., 2.], [0., 0., -2.], [0., 0., 2.2], [50., 0., 2.],
                           [-1., -1., 2.], [0., 0., 2.1], [0., 0., 6.2]])
        ix, u, v, ratio, totals = near_depth(camera, points, depth)
        self.assertEqual(totals, dict(points=7, fov=4, valid=3))
        self.assertListEqual(ix.tolist(), [0, 5])
        np.testing.assert_allclose(ratio, [0., .1/.13])
        np.testing.assert_array_equal([u, v], [[1, 1], [1, 1]])

    def test_edge_exclusion(self):
        mask = np.zeros((20, 20), bool)
        mask[5:15, 5:15] = True
        strict = np.zeros_like(mask)
        u = np.array([10, 5, 4, 2, 1])
        v = np.full_like(u, 10)
        decisions = {k: (a, b, c) for k, a, b, c in variants(mask, strict, u, v, np.full(5, .6))}
        np.testing.assert_array_equal(decisions["main"][0], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(decisions["main"][1], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(decisions["raw"][0], [1, 1, 0, 0, 0])
        self.assertFalse(decisions["strict"][0].any())
        self.assertFalse(decisions["tight"][2].any())

    def test_two_returns_and_flags(self):
        camera = PinholeCamera(100., 100., 10., 10.)
        depth = np.full((20, 20), 2000, np.uint16)
        mask = np.zeros_like(depth, dtype=bool)
        mask[5:15, 5:15] = True
        pose = np.array([1., 0., 0., 0., 0., 0., 0., 1.])
        items = np.zeros(5, dtype=RECORD)
        items["xyz"] = [[0, 0, 2], [0, 0, 2.03], [0, 0, 2.4], [-.10, 0, 2], [-.18, 0, 2]]
        items["flags"] = [2 + 16, 4 + 8, 8, 4 + 8, 1 + 4 + 8]
        metrics = dict(frame(items, pose, (camera, np.eye(3), np.zeros(3)), depth, mask, mask))
        scores = summary({0: ({}, metrics)}, [0], "main")
        self.assertEqual(scores["human"], 2)
        self.assertEqual(scores["edge"], 1)
        self.assertEqual(scores["outside"], 1)
        self.assertEqual(scores["human_dynamic_pct"], 50.)
        self.assertEqual(scores["human_inserted_pct"], 50.)
        self.assertEqual(scores["human_would_match_reject_pct"], 50.)
        self.assertAlmostEqual(scores["human_in_matches_pct"], 100/3)
        self.assertEqual(scores["human_in_interior_matches_pct"], 50.)

    def test_pair_people_mutual_and_bounded(self):
        left = np.array([[0., 0., 1.], [.01, 0., 1.], [2., 0., 1.]])
        right = np.array([[.009, 0., 1.], [2.025, 0., 1.]])
        i, j = pair_people(left, right)
        self.assertEqual(i.tolist(), [1])
        self.assertEqual(j.tolist(), [0])
        i, j = pair_people(left[:0], right)
        self.assertEqual((len(i), len(j)), (0, 0))

    def test_component_and_point_denominators(self):
        v = np.arange(30)
        first = parts(v, np.full(30, 2, dtype=np.uint32), 0, 30)
        second = parts(v, np.array([8]*3 + [2]*27, dtype=np.uint32), 0, 30)
        result = summarise([dict(clipped=0, **first), dict(clipped=1, **second)])
        self.assertEqual(result["components_all_blocked"], 1)
        self.assertEqual(result["all_blocked"], 57)
        self.assertEqual(result["all_points"], 60)
        self.assertEqual(result["at_least_90"], 2)
        self.assertEqual(result["any_inserted"], 1)
        self.assertEqual(result["top_blocked_pct"], 85.)
        self.assertEqual(result["bottom_blocked_pct"], 100.)
        self.assertEqual(result["touching_edge"], 1)

    def test_refuse_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"receipt.json").write_text('{"complete": false}')
            with self.assertRaises(ValueError):
                receipt(folder)

    def test_binary_record_and_counter_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = dict(complete=True, arm=folder.name, config=dict(map_stride=1),
                        aft_mapped_to_init=dict(n=1))
            (folder/"receipt.json").write_text(json.dumps(meta))
            csv = "time,points,stable,foreground,matched,inserted,removed\n1.0,2,1,1,1,1,1\n"
            (folder/"laser.csv").write_text(csv)
            items = np.zeros(2, dtype=RECORD)
            items["flags"] = [13, 18]
            (folder/"updates.bin").write_bytes(HEADER.pack(1., 2) + items.tobytes())
            times, scans = point_records(folder)
            self.assertEqual(BITS["rejected"], 16)
            self.assertListEqual(times.tolist(), [1.])
            np.testing.assert_array_equal(scans[0]["flags"], [13, 18])
            (folder/"laser.csv").write_text(csv.replace("1.0,2,1", "1.0,2,0"))
            with self.assertRaises(ValueError):
                point_records(folder)


if __name__ == "__main__":
    unittest.main()
