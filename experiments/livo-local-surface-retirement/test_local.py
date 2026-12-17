"""有限面片保留、重算来源及严格留出的定向夹具。"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from map_io import replay


class LocalTest(unittest.TestCase):
    def simulate(self, mode, held):
        # 左半持续穿空，右半三扫未知后才穿空。两侧同属一个真实根格。
        origin = np.array([.125, .25, .25])
        rays = np.array([[1., y, z] for y in [-.04, -.02, .02, .04] for z in [-.06, -.04, -.02]])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        near, far = 1.06 / rays[:, 0], 2.06 / rays[:, 0]
        partial = far.copy()
        partial[6:] = np.nan
        z = np.array([near, near, partial, partial, partial, far, far, far, held * near])
        frames = np.broadcast_to(rays, (*z.shape, 3))
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            root = Path(folder) / "test"
            pred, log = replay(OUT/"map_tree", root, mode, origin, rays, np.arange(len(z))*.125, z, frames)
            with (root/"sources.csv").open() as f:
                sources = list(csv.DictReader(f))
        return pred, log, sources

    def test_partial(self):
        for mode in (1, 2, 3):
            pred, log, sources = self.simulate(mode, 1)
            self.assertEqual(log["first_retired"], 4)
            self.assertTrue((pred[4, :6] > 2).all())
            self.assertEqual((pred[4, 6:] < 1.2).sum(), 0 if mode == 1 else 6)
            self.assertTrue((pred[-1] > 2).all())
            self.assertEqual(len(sources), 0 if mode == 1 else 12)
            self.assertTrue(all(int(p["slot"]) >= 6 and int(p["source_frame"]) < 3 for p in sources))

    def test_holdout(self):
        for mode in (2, 3):
            x, a, sa = self.simulate(mode, 1)
            y, b, sb = self.simulate(mode, 4)
            self.assertEqual(a["payload_sha256"], b["payload_sha256"])
            self.assertEqual(sa, sb)
            np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    OUT = Path(sys.argv.pop(1)).resolve()
    unittest.main(verbosity=2)
