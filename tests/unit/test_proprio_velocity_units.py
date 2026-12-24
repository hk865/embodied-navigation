"""本体速度换算与轮速输入的坐标、时间及量纲回归。"""

from pathlib import Path
import struct
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.proprio_observer.joint_ekf import (
    ColoredSlipEkf12D,
    JointPvEkf6D,
    TightCoupledEkf9D,
    fuse_leg_and_zupt_world,
    velocity_to_displacement,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "slam-degeneracy-guard-and-selection"))
try:
    import freeze_wheel_velocity as wheel
finally:
    sys.path.pop(0)


class VelocityUnitTests(unittest.TestCase):
    """速度测量、位移因子和连续过程噪声必须采用各自的时间幂次。"""

    def test_rotated_correlated_velocity_and_inverse_frame(self):
        """全协方差随均值换系，世界到机体须取逆，翻倍时窗方差变四倍。"""
        rot = Rotation.from_euler("xyz", [0.31, -0.62, 1.3]).as_matrix()
        v = np.array([0.9, -0.3, 0.1])
        cov = np.array([[0.2, 0.04, 0.0], [0.04, 0.1, -0.02], [0.0, -0.02, 0.06]])
        dt = 0.05
        p_world, c_world = velocity_to_displacement(v, cov, dt, rot)
        np.testing.assert_allclose(p_world, rot @ v * dt)
        np.testing.assert_allclose(c_world, dt**2 * rot @ cov @ rot.T)
        p_local, c_local = velocity_to_displacement(p_world / dt, c_world / dt**2, 2 * dt, rot.T)
        np.testing.assert_allclose(p_local, 2 * dt * v)
        np.testing.assert_allclose(c_local, 4 * dt**2 * cov, atol=1e-15)

    def test_invalid_dt_and_rotation(self):
        """空窗、乱序或错误的缩放矩阵不得变成过度自信的位移因子。"""
        for dt in (0, -0.01, np.nan, np.inf):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                velocity_to_displacement(np.ones(3), np.eye(3), dt, np.eye(3))
        for rot in (np.diag([1, 1, -1]), np.eye(3) * 0.1):
            with self.assertRaises(ValueError):
                velocity_to_displacement(np.ones(3), np.eye(3), 0.1, rot)

    def test_direct_velocity_update_does_not_scale_with_timestep(self):
        """直接速度创新不换算成位移，所有滤波器应与静态速度后验相符。"""
        rot = Rotation.from_euler("z", np.pi / 2).as_matrix()
        leg_vel = np.tile([1.0, -2.0, 0.3], (4, 1))
        variance = np.array([0.04, 0.09, 0.16])
        z, r = fuse_leg_and_zupt_world(leg_vel, np.zeros_like(leg_vel), np.log(np.tile(variance, (4, 1))),
                                      np.log(variance), rot)
        np.testing.assert_allclose(z, [1.6, 0.8, 0.24])
        np.testing.assert_allclose(r, np.diag(variance[[1, 0, 2]]) / 5, atol=1e-16)
        for dt in (0.01, 0.1):
            for model in (JointPvEkf6D, TightCoupledEkf9D, ColoredSlipEkf12D):
                ekf = model(dt=dt)
                extra = ()
                if model is ColoredSlipEkf12D:
                    # 固定滑移为零，隔离直接速度量测。
                    ekf.P[9:, 9:] = 0
                    extra = (rot,)
                ekf.update_velocity_world(z, r, *extra)
                with self.subTest(model=model, dt=dt):
                    np.testing.assert_allclose(ekf.x[3:6], z * 0.25 / (0.25 + np.diag(r)), rtol=1e-10)

    def test_continuous_inertial_noise_is_integrated_once(self):
        """连续加速度噪声的位移块使用三分之一系数，并保留世界系交叉项。"""
        rot = Rotation.from_euler("xyz", [0.72, -0.41, 0.82]).as_matrix()
        dt = 0.07
        for model in (JointPvEkf6D, TightCoupledEkf9D, ColoredSlipEkf12D):
            with self.subTest(model=model):
                kwargs = {} if model is JointPvEkf6D else {"ba_rw_std": 0}
                ekf = model(dt=dt, **kwargs)
                ekf.P.fill(0)
                ekf.predict(accel_b=np.array([1, 0, 0]), proj_g=np.zeros(3), da_imu_b=np.zeros(3),
                            log_q_imu=np.log([0.4, 0.2, 0.1]), rot_wb=rot)
                np.testing.assert_allclose(ekf.x[:3], 0.5 * dt**2 * rot[:, 0])
                qvv = rot @ np.diag(np.array([0.4, 0.2, 0.1]) * dt + 1e-6) @ rot.T + 1e-12 * np.eye(3)
                np.testing.assert_allclose(ekf.P[3:6, 3:6], qvv)
                np.testing.assert_allclose(ekf.P[:3, :3], dt**2 * qvv / 3)
                np.testing.assert_allclose(ekf.P[:3, 3:6], dt * qvv / 2)


class WheelMeasurementTests(unittest.TestCase):
    """验证轮速计测量边界和转弯不确定度。"""

    def test_only_twist_is_used(self):
        """位姿填入无效值时仍读取相同轮速，避免用位置差分合成观测。"""
        header = struct.pack("<4I13sI14s", 7, 13, 21, 13, b"odom_combined", 14, b"base_footprint")
        data = np.full(85, np.nan, dtype="<f8")
        data[[43, 48, 49]] = [-0.72, 0.21, 0.001]
        packet = header + data.tobytes()
        self.assertEqual(wheel.decode_wheel(memoryview(packet)), (13000000021, -0.72, 0.21, 0.001))
        with self.assertRaises(ValueError):
            wheel.decode_wheel(memoryview(packet.replace(b"base_footprint", b"other_footprin")))

    def test_standstill_and_turning_noise(self):
        """静止时保留运动档方差下限，左右转弯等幅增大标准差。"""
        floor = wheel.speed_sigma(1e-9, 0, 1.0)
        self.assertAlmostEqual(floor**2, 1e-3)
        for yaw in (-0.3, 0.3):
            self.assertAlmostEqual(wheel.speed_sigma(0.001, yaw, 1.1)**2, 0.001 + 0.33**2)


if __name__ == "__main__":
    unittest.main()
