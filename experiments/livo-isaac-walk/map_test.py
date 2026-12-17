"""用可手算的接口夹具核验末扫留出、无回波弃权、再占据和真实树清退。"""

import io
import sys
from contextlib import redirect_stdout
import tempfile
import unittest
from pathlib import Path

import numpy as np

from map_io import replay
from map_score import compare, eligible, process


class SelectionTest(unittest.TestCase):
    def test_last_occupancy(self):
        # 同槽第二次被占据后，首次离场不再算作末次离场。末扫未知与遮挡排除。
        z = np.array([[1., 1., 1., 1., 1., 1., 1.],
                      [3., 3., 3., 3., 3., 3., 3.],
                      [1.3, 3., 3., 3., 3., 3., 3.],
                      [3., 1., 3., np.nan, 4., 3., 3.]])
        labels = np.where(z < 2, 1, 0)
        labels[-1, 2:4] = -1
        data = dict(person=labels, ranges=z, static=np.array([3., 3., 3., 3., 3., 1.1, np.nan]),
                    static_ranges=np.full_like(z, 3.))
        clear, _, _, last, old, first, _, audit = eligible(data)
        np.testing.assert_array_equal(np.flatnonzero(clear), [0])
        self.assertEqual((last[0], first[0], old[0]), (2, 3, 1.3))
        self.assertEqual(audit["no_training_evidence"], 1)
        for name in ("final_person", "final_missing", "final_unknown", "final_disagree"):
            self.assertEqual(audit[name], 1)

    def test_pairs(self):
        a, b = np.array([1., 1., 3., 2.]), np.array([3., np.nan, 1., 2.])
        row = compare([a, b], np.full(4, 3.), np.ones(4), np.ones(4, bool))
        self.assertEqual(row["old_to_bg"], 1)
        self.assertEqual(row["old_to_miss"], 1)
        self.assertEqual(row["bg_to_old"], 1)
        self.assertEqual(row["B1_other"], 1)


class TreeTest(unittest.TestCase):
    @staticmethod
    def fixture():
        # 输入仅用于单元测试。解析平面横跨两个根格，先三扫无返回，再实测到远面。
        origin = np.array([.125, .25, .25])
        rays = np.array([[1., y, z] for y in [-.04, 0., .04] for z in [-.03, .03]])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        near, far = 1.125/rays[:, 0], 2.125/rays[:, 0]
        ranges = np.array([near, near, *([np.full(6, np.nan)]*3), *([far]*4), near])
        frames = np.broadcast_to(rays, (*ranges.shape, 3)).copy()
        frames[~np.isfinite(ranges)] = np.nan
        return origin, rays, ranges, frames, near, far

    def test_tree(self):
        origin, rays, ranges, frames, near, far = self.fixture()
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            for mode in (0, 1):
                pred, log = replay(OUT/"map_tree", Path(temp)/str(mode), mode, origin, rays,
                                   np.arange(len(ranges))*.125, ranges, frames)
                self.assertEqual(log["returns"], 6 * 6)
                self.assertEqual(log["retired"], mode)
                np.testing.assert_allclose(pred[:7], np.tile(near, (7, 1)), atol=1e-5)
                np.testing.assert_allclose(pred[-1], far if mode else near, atol=1e-5)


    def test_pipeline(self):
        origin, rays, ranges, frames, near, far = self.fixture()
        ranges[-1] = far
        t = np.arange(len(ranges)) * .125
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            out = Path(temp)
            (out/"map_tree").symlink_to(OUT/"map_tree")
            sample = out/"sample.npz"
            np.savez(sample, stamp=t, origin=origin, directions=rays, ranges=ranges, dirs_by_frame=frames,
                     static=far, static_ranges=np.broadcast_to(far, ranges.shape),
                     static_dirs=np.broadcast_to(rays, frames.shape), static_stamp_ns=t * 1e9,
                     person=np.where(np.isnan(ranges), -1, ranges < 2.))
            tables = {k: [] for k in ("selection", "runs", "summary", "epochs", "progress", "delay", "history")}
            with redirect_stdout(io.StringIO()):
                process(sample, out, tables)
            clear, _, control = tables["summary"]
            self.assertEqual((clear["ref_old"], clear["B1_bg"], clear["old_to_bg"]), (6, 6, 6))
            self.assertEqual((control["ref_bg"], control["B1_bg"]), (6, 6))
            self.assertEqual(tables["epochs"][0]["last_person_frame"], 1)
            self.assertEqual(tables["delay"][0]["pending"], 6)
            self.assertEqual(tables["delay"][1]["median_s"], .25)


if __name__ == "__main__":
    OUT = Path(sys.argv.pop(1)).resolve()
    unittest.main(verbosity=2)
