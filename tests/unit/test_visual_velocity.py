"""验证 RGB-D 速度观测的因果时钟、姿态约定、角点与协方差。"""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "slam-degeneracy-guard-and-selection"))
try:
    import estimate_visual_velocity as velocity
    import eval_visual_patches as visual
finally:
    sys.path.pop(0)


class VisualVelocityTests(unittest.TestCase):
    """用无真值依赖的闭式构造检查视觉辅助接缝。"""

    def test_earliest_exact_pair(self):
        """同戳双帧到齐即产出，未到下一对时不得读取未来帧。"""
        def stream():
            """模拟无对应深度及乱序消息，阻止额外预读。"""
            yield 1, visual.COLOR, b"first"
            yield 2, visual.DEPTH, b"depth"
            yield 2, visual.COLOR, b"color"
            yield 3, visual.COLOR, b"early"
            yield 3, visual.DEPTH, b"early"
            yield 100_000_002, visual.COLOR, b"last"
            yield 100_000_002, visual.DEPTH, b"end"
            self.fail("读取了下一观测时刻的消息")

        pairs = velocity.paired_frames(stream())
        self.assertEqual(next(pairs), (2, {visual.COLOR: b"color", visual.DEPTH: b"depth"}))
        self.assertEqual(next(pairs), (100_000_002, {visual.COLOR: b"last", visual.DEPTH: b"end"}))

    def test_high_contrast_edge_is_not_corner(self):
        """高对比单边缘、倾斜边缘和白墙都必须拒收，二维结构应通过。"""
        self.assertFalse(visual.corner_quality(500, 0, 0))
        self.assertFalse(visual.corner_quality(200, 200, 200))
        self.assertFalse(visual.corner_quality(1, 0, 1))
        self.assertTrue(visual.corner_quality(180, 0, 30))
        gray = np.broadcast_to(120 + 80 * np.sin(np.arange(640)), (480, 640))
        depth = np.full_like(gray, 2.0)
        patches = visual.candidates(gray, depth, 2.5, require_corners=True)
        self.assertGreater(len(patches), 0)
        self.assertTrue(all(p.quality_score == 0 for p in patches))

    def test_velocity_with_lever(self):
        """机体纯转动时应抵消相机杆臂，平移方向须在后帧机体系。"""
        rotation = Rotation.from_rotvec([0.08, -0.05, 0.02]).as_matrix()
        for speed in (np.zeros(3), np.array([0.6, 0.2, -0.1])):
            dt = 0.1
            body_shift = rotation @ visual.T_BC - visual.T_BC - dt * speed
            r = visual.R_BC.T @ rotation @ visual.R_BC
            t = visual.R_BC.T @ body_shift
            np.testing.assert_allclose(velocity.body_velocity(r, t, dt), speed, atol=1e-5)

    def test_uncertainty_loses_rank(self):
        """视觉雅可比秩亏时拒绝高置信速度，短基线应放大速度方差。"""
        derivative = np.zeros((3, 9))
        self.assertTrue(np.isinf(velocity.velocity_sigma(np.zeros((20, 6)), derivative, 1.0, 0.1)))
        j = np.eye(6) * 500
        sigma = velocity.velocity_sigma(j, derivative, 1.0, 0.1)
        self.assertGreater(sigma, 0.08)
        self.assertGreater(velocity.velocity_sigma(j, derivative, 1.0, 0.05), sigma)


if __name__ == "__main__":
    unittest.main()
