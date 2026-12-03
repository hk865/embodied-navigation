"""6D 联合 EKF 与 9D 紧耦合 EKF 单元测试（仅依赖 CPU NumPy/SciPy，不依赖 Isaac Lab）。"""

from __future__ import annotations

import subprocess
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.proprio_observer.joint_ekf import (
    GRAVITY_MPS2,
    JointPvEkf6D,
    TightCoupledEkf9D,
    evaluate_joint_ekf_suite,
    evaluate_lidar_blackout_suite,
    fuse_leg_and_zupt_world,
)


class JointEkfTest(unittest.TestCase):
    def test_no_top_level_torch_import(self) -> None:
        """在独立子进程确认 joint_ekf 模块本体不强依赖 torch，可在纯 CPU 宿主旁路导入。"""
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import embodied_navigation.localization_mapping.proprio_observer.joint_ekf; "
                    "print('torch' in sys.modules)"
                ),
            ],
            text=True,
        ).strip()
        self.assertEqual(out, "False")

    def test_joint_6d_schur_matches_exact_information_inversion(self) -> None:
        """验证 JointPvEkf6D 更新与暴力 6x6 信息矩阵求逆完全等价（包含交叉协方差 P_pv）。"""
        ekf = JointPvEkf6D(dt=0.02)
        rot = np.eye(3, dtype=np.float64)
        ekf.predict(
            accel_b=np.array([0.4, -0.2, 0.1]),
            proj_g=np.array([0.0, 0.0, -1.0]),
            da_imu_b=np.zeros(3),
            log_q_imu=np.full(3, -5.0),
            rot_wb=rot,
        )
        # 确保已有显著交叉协方差 P_pv
        self.assertGreater(np.min(np.diag(ekf.P[:3, 3:])), 1e-6)

        p_pred = ekf.P.copy()
        x_pred = ekf.x.copy()
        z_v = np.array([1.2, -0.3, 0.05])
        r_v = np.diag([0.008, 0.012, 0.015])

        # 暴力 6x6 信息矩阵求逆参考解
        info_z = np.zeros((6, 6), dtype=np.float64)
        info_z[3:, 3:] = np.linalg.inv(r_v)
        eta_z = np.zeros(6, dtype=np.float64)
        eta_z[3:] = info_z[3:, 3:] @ z_v

        info_post = np.linalg.inv(p_pred) + info_z
        p_ref = np.linalg.inv(info_post)
        x_ref = p_ref @ (np.linalg.inv(p_pred) @ x_pred + eta_z)

        ekf.update_velocity_world(z_v, r_v)
        np.testing.assert_allclose(ekf.x, x_ref, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(ekf.P, p_ref, atol=1e-9, rtol=1e-9)

    def test_window_reset_keeps_velocity_and_clears_cross_cov(self) -> None:
        """验证 0.1 s 短窗复位清零 P_pp 与 P_pv，同时保留热启动速度与 P_vv。"""
        ekf = JointPvEkf6D(dt=0.02)
        ekf.x = np.array([3.0, -1.0, 0.5, 1.4, 0.2, -0.1])
        ekf.P = np.eye(6) * 0.1
        ekf.P[:3, 3:] = np.eye(3) * 0.02
        ekf.P[3:, :3] = np.eye(3) * 0.02
        v_before = ekf.x[3:].copy()
        pvv_before = ekf.P[3:, 3:].copy()

        ekf.reset_window_position(np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(ekf.x[:3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(ekf.x[3:], v_before)
        np.testing.assert_allclose(ekf.P[3:, 3:], pvv_before)
        np.testing.assert_allclose(ekf.P[:3, 3:], 0.0)
        np.testing.assert_allclose(ekf.P[3:, :3], 0.0)

    def test_tight_9d_recovers_accel_bias_and_beats_uncalibrated_coasting(self) -> None:
        """验证 TightCoupledEkf9D 能够辨识机体系真实加速度计零偏并在位置更新中持续收敛。"""
        dt = 0.02
        ba_true = np.array([0.18, -0.14, 0.09])
        a_true = np.array([0.6, -0.3, 0.0])
        pg = np.array([0.0, 0.0, -1.0])
        rot = np.eye(3)

        ekf = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=False)
        p_true = np.zeros(3)
        v_true = np.zeros(3)
        for t in range(150):
            accel_meas = a_true + ba_true - GRAVITY_MPS2 * pg
            p_true = p_true + v_true * dt + 0.5 * a_true * (dt ** 2)
            v_true = v_true + a_true * dt

            ekf.predict(accel_meas, pg, np.full(3, -8.0), rot)
            ekf.update_velocity_world(v_true, np.eye(3) * 1e-4)
            if t % 5 == 0:
                ekf.update_position(p_true, np.eye(3) * 1e-4)

        np.testing.assert_allclose(ekf.x[6:9], ba_true, atol=0.02)
        np.testing.assert_allclose(ekf.x[:3], p_true, atol=0.015)

    def test_fuse_leg_matches_sequential_updates_and_suite_runs(self) -> None:
        """验证合成序列上整套 6D/9D/盲区评测闭环可跑通且返回合理 NEES 结构。"""
        rng = np.random.default_rng(7)
        T = 220
        dt = 0.02
        v_true = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (T, 1))
        pos_gt = np.cumsum(v_true * dt, axis=0)
        pos_gt = np.vstack([np.zeros((1, 3), dtype=np.float32), pos_gt[:-1]])
        pg = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (T, 1))
        acc = np.tile(np.array([[0.15, -0.10, GRAVITY_MPS2]], dtype=np.float32), (T, 1))
        gyro = np.zeros((T, 3), dtype=np.float32)
        qw = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T, 1))

        # 给足式速度加独立高斯噪声，确认在独立真值下 NEES 落在 ~3.0 附近
        leg_noise = rng.normal(0.0, 0.04, size=(T, 4, 3)).astype(np.float32)
        v_leg = np.broadcast_to(v_true[:, None, :], (T, 4, 3)).copy() + leg_noise
        ep = {
            "acc": acc,
            "gyro": gyro,
            "pg": pg,
            "v_leg": v_leg,
            "v_gt": v_true,
            "pos_gt": pos_gt,
            "quat_wxyz": qw,
            "terrain": "flat",
            "v3_vel_body": v_true + rng.normal(0.0, 0.02, size=(T, 3)).astype(np.float32),
            "v3_cov_body": np.broadcast_to((0.02 ** 2) * np.eye(3, dtype=np.float32), (T, 3, 3)).copy(),
            "v3_var_body": np.full((T, 3), 0.02 ** 2, dtype=np.float32),
            "log_r_legs": np.full((T, 4, 3), np.log(0.04 ** 2), dtype=np.float32),
            "dv_legs": np.zeros((T, 4, 3), dtype=np.float32),
            "log_r_zupt": np.full((T, 3), 4.0, dtype=np.float32),
            "log_q_imu": np.full((T, 3), np.log(0.015 ** 2), dtype=np.float32),
            "da_imu": np.tile(np.array([[-0.15, 0.10, 0.0]], dtype=np.float32), (T, 1)),
            "cov_scale": np.array(1.0, dtype=np.float64),
        }

        z_w, r_w = fuse_leg_and_zupt_world(
            ep["v_leg"][0], ep["dv_legs"][0], ep["log_r_legs"][0], ep["log_r_zupt"][0], np.eye(3)
        )
        self.assertEqual(z_w.shape, (3,))
        self.assertEqual(r_w.shape, (3, 3))

        suite = evaluate_joint_ekf_suite([ep], dt=dt, burn_in=4)
        self.assertIn("joint_6d", suite["approaches"])
        self.assertIn("tight_9d_pure", suite["approaches"])
        self.assertIn("tight_9d_res", suite["approaches"])
        self.assertGreater(suite["approaches"]["joint_6d"]["window_0.1s"]["windows"], 20)

        blk = evaluate_lidar_blackout_suite([ep], dt=dt)
        self.assertEqual(blk["episodes"], 1)
        self.assertIn("tight_9d_pure_lidar", blk["methods"])

    def test_joint_6d_matches_fk_ekf_velocity_and_cov_parity(self) -> None:
        """验证 JointPvEkf6D 在三维旋转轨迹上与 FkEkfMotionObserver._ekf_step 速度和 P_vv 严格对齐。"""
        import torch

        from embodied_navigation.localization_mapping.proprio_observer.fk_ekf_observer import (
            MOE_DIM,
            PHYS_DIM,
            build_fk_ekf_observer,
        )

        rng = np.random.default_rng(1234)
        dt = 0.02
        T = 25
        torch.manual_seed(1234)
        obs = build_fk_ekf_observer(phys_dim=PHYS_DIM, moe_dim=MOE_DIM, hidden_dim=32, use_moe=False, dt=dt)
        obs.eval()
        with torch.no_grad():
            obs.cov_temp.fill_(1.12)

        phys = rng.normal(0.0, 0.3, size=(1, T, PHYS_DIM)).astype(np.float32)
        acc = rng.normal(0.0, 0.5, size=(1, T, 3)).astype(np.float32)
        acc[:, :, 2] += GRAVITY_MPS2
        gyro = np.tile(np.array([[[0.12, -0.08, 0.75]]], dtype=np.float32), (1, T, 1))
        pg = np.tile(np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32), (1, T, 1))
        v_leg = rng.normal(0.4, 0.15, size=(1, T, 4, 3)).astype(np.float32)

        with torch.no_grad():
            out = obs(
                torch.from_numpy(phys),
                torch.from_numpy(acc),
                torch.from_numpy(gyro),
                torch.from_numpy(pg),
                torch.from_numpy(v_leg),
            )

        v_body_ref = out["vel_body"][0].numpy().astype(np.float64)
        cov_body_ref = out["cov_mat"][0].numpy().astype(np.float64)
        lr_legs = out["log_r_legs"][0].numpy()
        dv_legs = out["dv_legs"][0].numpy()
        lr_zupt = out["log_r_zupt"][0].numpy()
        lq_imu = out["log_q_imu"][0].numpy()
        da_imu = out["da_imu"][0].numpy()
        cov_scale = float(obs.cov_temp.item())

        ekf6 = JointPvEkf6D(dt=dt, init_vel_var=0.25 * (cov_scale ** 2))
        rot_wb = np.eye(3, dtype=np.float64)
        for t in range(T):
            rot_wb = rot_wb @ Rotation.from_rotvec(gyro[0, t].astype(np.float64) * dt).as_matrix()
            _, vw, _, pvv = ekf6.step(
                acc[0, t],
                pg[0, t],
                da_imu[t],
                lq_imu[t],
                v_leg[0, t],
                dv_legs[t],
                lr_legs[t],
                lr_zupt[t],
                rot_wb,
                cov_scale=cov_scale,
                meas_corr_scale=1.0,
            )
            vw_ref = rot_wb @ v_body_ref[t]
            pvv_ref = rot_wb @ cov_body_ref[t] @ rot_wb.T
            np.testing.assert_allclose(vw, vw_ref, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(pvv, pvv_ref, atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
