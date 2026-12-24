"""长廊视觉试验的坐标、量纲和白墙负对照测试。"""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "slam-degeneracy-guard-and-selection"))
try:
    import eval_visual_patches as visual
finally:
    sys.path.pop(0)


class CorridorVisualTests(unittest.TestCase):
    """覆盖实测图像评分所需的几何和筛选接缝。"""

    def test_photometric_derivative(self):
        """以完整重投影的数值差分独立核对六维雅可比与相机杆臂。"""
        u, v, z = np.array([150, 420]), np.array([125, 310]), np.array([2.3, 3.2])
        jac = visual.pixel_jacobian(u, v, z, 2.0, -3.0)
        body = visual.CAM.backproject(u, v, z) @ visual.R_BC.T + visual.T_BC

        def intensity(delta):
            """对线性灰度场做三维刚体扰动并计算重投影灰度。"""
            moved = Rotation.from_rotvec(delta[:3]).inv().apply(body - delta[3:])
            uv = visual.CAM.project((moved - visual.T_BC) @ visual.R_BC)
            return uv @ [2.0, -3.0]

        numeric = np.column_stack([(intensity(d) - intensity(-d)) / 2e-6 for d in np.eye(6) * 1e-6])
        np.testing.assert_allclose(jac, numeric, atol=2e-3, rtol=1e-5)

    def test_frame_convention(self):
        """旋转弱分量已在机体，平移弱分量需从世界转到机体。"""
        row = dict(qx=0, qy=0, qz=np.sqrt(0.5), qw=np.sqrt(0.5),
                   ux=0.6, uy=0, uz=0, vx=0.8, vy=0, vz=0)
        np.testing.assert_allclose(visual.weakest_axis(row), [0.6, 0, 0, 0, -0.8, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            visual.weakest_axis(dict(row, vx=0))

    def test_weight_calibration(self):
        """总权重不足时降低绝对阈值，超过参考值时不放大。"""
        row = dict(mean_weight=500.0, total=400)
        self.assertEqual(visual.effective_threshold(row, 300, 400000), 150.0)
        self.assertEqual(visual.effective_threshold(row, 300, 100000), 300.0)

    def test_wall_quality_and_depth(self):
        """白墙低对比噪声须被质量门拒绝，排除深度无效或灵敏度恰为零导致的空集。"""
        gray = np.broadcast_to(175.0 + np.sin(np.arange(640)), (480, 640))
        depth = np.zeros_like(gray)
        self.assertEqual(visual.candidates(gray, depth, 2), [])
        depth[48:264, 8:144] = 2.0
        patches = visual.candidates(gray, depth, 2)
        row = dict(qx=0, qy=0, qz=0, qw=1, ux=0, uy=0, uz=0, vx=0, vy=1, vz=0, lambda_min=1)
        result = visual.compare(gray, depth, patches, row, 89)
        self.assertGreater(result["wall_candidates"], 0)
        self.assertGreater(result["wall_unfiltered"], 0)
        self.assertEqual(result["wall_selected"], 0)
        self.assertEqual(result["weak_check"], 0)
        textured = 120 + (gray - 175) * 60
        patches = visual.candidates(textured, depth, 2)
        response = visual.compare(textured, depth, patches, row, 89)
        self.assertGreater(response["weak_check"], 0)
        self.assertGreater(response["weak_gain"], 0)


if __name__ == "__main__":
    unittest.main()
