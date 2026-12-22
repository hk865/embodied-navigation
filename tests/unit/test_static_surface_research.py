"""固定姿态留出实验的几何原量、因果边界、渲染和统计校验。"""

from pathlib import Path
import sys
import unittest

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera

_EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "slam-multiview-visual-surfaces"
sys.path.insert(0, str(_EXPERIMENT))
try:
    from static_archive import Frame
    from static_appearance import GAPS, predict
    from static_evaluate import WINDOWS, score, train
    from static_planes import lidar_pca, refine, render, training_views
finally:
    sys.path.pop(0)


def _frame(seq, *, admitted=True, content=80):
    xy = np.indices((6, 6)).reshape(2, -1).T * 0.025 + 0.02
    xyz = np.column_stack([xy, np.full(len(xy), 2.1)])
    if not admitted:
        xyz += 100
    gray = np.full((48, 64), content, dtype=np.float32)
    return Frame(seq, seq * 100, admitted, PinholeCamera(80, 80, 32, 24), np.eye(4), xyz, gray)


class StaticSurfaceTests(unittest.TestCase):
    def test_split_is_disjoint(self):
        selected = [i for start, cut in sorted(WINDOWS + GAPS) for i in range(start, cut + 8)]
        self.assertEqual(selected, sorted(set(selected)))
        self.assertLessEqual(max(selected), 1747)

    def test_no_future_inputs_and_no_rejected_laser_in_moments(self):
        class FakeArchive:
            records = [([None] * 22 + [i % 2 == 0],) for i in range(16)]

            def frame(self, seq, start):
                if seq >= 17:
                    raise AssertionError("读到未来帧")
                return _frame(seq, admitted=(seq % 2 == 1))

        base, _, views, points, _, stats = train(FakeArchive(), 1, 17)
        self.assertEqual(len(points), 8 * 36)
        self.assertEqual(len(views), 16)
        self.assertEqual(stats["moments"].shape, (8, 10))
        np.testing.assert_allclose(stats["moments"][:, 0], 36)
        np.testing.assert_allclose(stats["moments"][:, 1:4].sum(axis=0), points.sum(axis=0))
        np.testing.assert_allclose(stats["moments"][:, 4:].sum(axis=0), (points.T @ points)[np.triu_indices(3)])
        np.testing.assert_allclose(base.normal[0, :2], 0, atol=1e-9)
        self.assertAlmostEqual(base.center[0, 2], 2.1)

    def test_zero_parallax_and_blanks_keep_exact_pca(self):
        for textured in (False, True):
            frames = [_frame(i) for i in range(3)]
            for i, f in enumerate(frames):
                if textured:
                    f.gray[:] = np.arange(f.gray.size).reshape(f.gray.shape) % 255
                else:
                    f.cam_from_local[0, 3] = i * 0.1
            base, basis, cov, points, _, _ = lidar_pca(frames)
            result, evidence = refine(base, basis, cov, training_views(frames, points))
            np.testing.assert_array_equal(evidence["views_paired"], [0])
            np.testing.assert_array_equal(base.center, result.center)
            np.testing.assert_array_equal(base.normal, result.normal)

    def test_render_shares_support_and_keeps_holes(self):
        frames = [_frame(i, content=c) for i, c in enumerate((10, 90, 30))]
        base, _, _, points, labels, _ = lidar_pca(frames)
        f = frames[0]
        latest, median = render(f.camera, np.eye(4), f.gray.shape, points, labels, base,
                                training_views(frames, points))
        self.assertTrue(np.isnan(latest[0]))
        self.assertGreater(np.isfinite(latest).sum(), 0)
        np.testing.assert_array_equal(latest, median)
        np.testing.assert_array_equal(latest[np.isfinite(latest)], 30)

    def test_weighting_uses_only_observed_views(self):
        colors = np.array([[100, 10], [np.nan, 10], [np.nan, 180]])
        prediction = predict(colors, np.array([[1., 2., 3.], [2., 3., 4.]]), np.zeros((3, 3)),
                             np.array([0, 10**9, 2*10**9]), np.zeros(3))
        np.testing.assert_allclose(prediction[:, 0], 100)
        self.assertEqual(prediction[0, 1], 180)
        self.assertEqual(prediction[1, 1], 10)
        self.assertGreater(prediction[3, 1], prediction[2, 1])
        self.assertLess(prediction[3, 1], 180)

    def test_shared_mask_preserves_counts_and_large_residual(self):
        d = dict(error_mm=np.array([[1, 100, np.nan], [2, 100, np.nan]]), changed=np.array([True, False, False]),
                 gray=np.array([[10., 10., 10.]]), prediction=np.array([[[20., 30., 10.],
                                                                          [11., 9., 17.],
                                                                          [12., 7., np.nan]]]))
        out = score([d])
        self.assertEqual(out["common_points"], 2)
        self.assertEqual(out["common_pixels"], 2)
        self.assertEqual(out["image"]["latest"]["hits"], 3)
        self.assertEqual(out["image"]["latest"]["common"]["sse"], 500)
        self.assertEqual(out["geometry_mm"]["pca"]["full"]["worst_5pct_rmse"], 100)
        self.assertEqual(out["geometry_mm"]["visual"]["updated"]["mae"], 2)


if __name__ == "__main__":
    unittest.main()
