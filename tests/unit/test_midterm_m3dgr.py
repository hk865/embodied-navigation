"""核对两包真值边界、时间增量、无尺度对齐与廊窗统计。"""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments" / "slam-midterm-ba-frontend-feedback" / "m3dgr_metrics.py"
spec = importlib.util.spec_from_file_location("m3dgr_metrics", SCRIPT)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def dynamic(self, t, xyz):
        rows = np.column_stack([t, xyz, np.tile([0, 0, 0, 1], (len(t), 1))])
        np.savetxt(self.root / "truth.tum", rows)
        return metrics.Reference(self.root)

    def test_exact_intervals_ignore_pose_and_do_not_fit_scale(self):
        t = np.arange(31) / 5
        xyz = np.column_stack([t, np.zeros((len(t), 2))])
        reference = self.dynamic(t, xyz)
        query = np.arange(-1, 62) / 10
        # 估计带常量旋转、平移和 10% 尺度误差，边界各多一帧，不应外推。
        positions = np.column_stack([query * 0 + 10, query * 1.1, query * 0 + 2])
        score = reference.score(np.rint(query * 1e9), positions, None)
        self.assertEqual(score["matched"], 61)
        self.assertAlmostEqual(score["coverage"], 1)
        self.assertEqual(score["delta1_pairs"], 51)
        self.assertEqual(score["delta5_pairs"], 11)
        self.assertAlmostEqual(score["delta1_m"], 0.1)
        self.assertAlmostEqual(score["delta5_m"], 0.5)
        self.assertAlmostEqual(score["ate_m"], 0.1 * np.std(query[1:-1]))

    def test_gap_breaks_pairing_for_either_source(self):
        t = np.arange(61) / 10
        xyz = np.column_stack([t, t ** 2, np.sin(t)])
        full = np.ones(len(t), dtype=bool)
        gap = (t <= 2) | (t >= 4)
        for gt, est in ((full, gap), (gap, full)):
            score = self.dynamic(t[gt], xyz[gt]).score(np.rint(t[est] * 1e9), xyz[est], None)
            self.assertAlmostEqual(score["coverage"], 2 / 3)
            self.assertEqual(score["delta1_pairs"], 22)
            self.assertEqual(score["delta5_pairs"], 0)
            self.assertIsNone(score["delta5_m"])

    def test_aruco_is_only_an_endpoint_reference(self):
        (self.root / "aruco.txt").write_text("1 0 0\n0 1 0\n0 0 1\n2\n0\n0\nbag_time: 120s\n")
        (self.root / "manifest.json").write_text(json.dumps({"first_ns": {"O": 1_000_000_000}}))
        t = np.array([1, 60, 61, 62, 116, 117, 121]) * 1_000_000_000
        r = Rotation.from_euler("z", np.full(len(t), 90), degrees=True).as_matrix()
        xyz = np.zeros((len(t), 3))
        xyz[:, 1] = [0, 1, 1.1, 1.15, 1.35, 2, 2]
        score = metrics.Reference(self.root).score(t, xyz, r)
        self.assertAlmostEqual(score["endpoint_translation_diff_m"], 0)
        self.assertAlmostEqual(score["coverage"], 116 / 120)
        self.assertAlmostEqual(score["endpoint_deg"], 0)
        self.assertEqual(score["corridor_steps"], 2)
        self.assertAlmostEqual(score["corridor_step_max_m"], 0.2)
        for key in ("ate_m", "delta1_m", "delta5_m"):
            self.assertIsNone(score[key])
