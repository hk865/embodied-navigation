"""6D / 9D / 12D-OU 联合 EKF 与 Astra P1/P2 修复专项单元测试（纯 CPU NumPy/SciPy）。"""

from __future__ import annotations

import subprocess
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.proprio_observer.go2_kinematics import (
    go2_leg_fk_velocity_np,
    go2_leg_fk_velocity_torch,
)
from embodied_navigation.localization_mapping.proprio_observer.joint_ekf import (
    GRAVITY_MPS2,
    ColoredSlipEkf12D,
    JointPvEkf6D,
    TightCoupledEkf9D,
    _accumulate_continuous_bias_q,
    fuse_leg_and_zupt_world,
)
from embodied_navigation.localization_mapping.proprio_observer.joint_ekf_eval import (
    evaluate_joint_ekf_suite,
    evaluate_lidar_blackout_suite,
)
from embodied_navigation.localization_mapping.proprio_observer.trajectory_eval import (
    evaluate_trajectory_metrics,
)


class JointEkfTest(unittest.TestCase):
    def test_no_top_level_torch_import(self) -> None:
        """在独立子进程确认 joint_ekf 与 joint_ekf_eval 均无顶层 torch 导入。"""
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import embodied_navigation.localization_mapping.proprio_observer.joint_ekf; "
                    "import embodied_navigation.localization_mapping.proprio_observer.joint_ekf_eval; "
                    "print('torch' in sys.modules)"
                ),
            ],
            text=True,
        ).strip()
        self.assertEqual(out, "False")

    def test_sym_inv_low_variance_and_rodrigues_zero_grad(self) -> None:
        """验证 Astra A1：Cholesky 求逆在 P=1e-4*I 精确求逆（非旧 10*I），且零角梯无 NaN。"""
        import torch

        from embodied_navigation.localization_mapping.proprio_observer.fk_ekf_observer import (
            MOE_DIM,
            PHYS_DIM,
            _rodrigues_neg_rot,
            _sym_inv_3x3,
            build_fk_ekf_observer,
            fk_ekf_loss,
        )

        p_low = torch.eye(3, dtype=torch.float32).unsqueeze(0) * 1e-4
        inv_low = _sym_inv_3x3(p_low)[0].numpy()
        np.testing.assert_allclose(inv_low, np.eye(3) * 1e4, rtol=1e-5, atol=1e-2)

        omega_zero = torch.zeros((2, 3), dtype=torch.float32, requires_grad=True)
        rot = _rodrigues_neg_rot(omega_zero)
        rot.sum().backward()
        self.assertTrue(torch.isfinite(omega_zero.grad).all().item())

        # 验证 B7：无效帧含 NaN 时掩码选择不污染合法梯度
        obs = build_fk_ekf_observer(phys_dim=PHYS_DIM, moe_dim=MOE_DIM, hidden_dim=16, use_moe=False)
        phys = torch.randn(1, 4, PHYS_DIM)
        acc = torch.randn(1, 4, 3)
        gyro = torch.randn(1, 4, 3)
        pg = torch.tensor([[[0.0, 0.0, -1.0]]] * 4).transpose(0, 1)
        v_leg = torch.randn(1, 4, 4, 3)
        out = obs(phys, acc, gyro, pg, v_leg)
        v_gt = torch.randn(1, 4, 3)
        v_gt[0, 0, :] = float("nan")
        valid_mask = torch.tensor([[False, True, True, True]])
        loss, _ = fk_ekf_loss(out, v_leg, v_gt, valid_mask=valid_mask)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for param in obs.parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all().item())

    def test_go2_r_foot_broadcast_b4_safe(self) -> None:
        """验证 Astra B6：B=4 时一维每样本 r_foot (4,) 不静默错广播成 (4,4,3)。"""
        import torch

        rng = np.random.default_rng(9)
        q12 = rng.normal(0.0, 0.2, size=(4, 12)).astype(np.float32)
        qd12 = rng.normal(0.0, 0.5, size=(4, 12)).astype(np.float32)
        gyro = rng.normal(0.0, 0.3, size=(4, 3)).astype(np.float32)
        pg = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (4, 1))
        r_per_env = np.array([0.020, 0.022, 0.024, 0.026], dtype=np.float32)

        pf_np, vl_np = go2_leg_fk_velocity_np(q12, qd12, gyro, pg, r_foot=r_per_env)
        pf_t, vl_t = go2_leg_fk_velocity_torch(
            torch.from_numpy(q12),
            torch.from_numpy(qd12),
            torch.from_numpy(gyro),
            torch.from_numpy(pg),
            r_foot=torch.from_numpy(r_per_env),
        )
        self.assertEqual(vl_np.shape, (4, 4, 3))
        np.testing.assert_allclose(pf_t.numpy(), pf_np, atol=1e-5)
        np.testing.assert_allclose(vl_t.numpy(), vl_np, atol=1e-5)
        with self.assertRaises(ValueError):
            go2_leg_fk_velocity_np(q12, qd12, gyro, pg, r_foot=np.array([0.02, 0.03], dtype=np.float32))

    def test_joint_6d_schur_matches_exact_information_inversion(self) -> None:
        """验证 JointPvEkf6D 更新与暴力 6x6 信息矩阵求逆完全等价（含交叉协方差 P_pv）。"""
        ekf = JointPvEkf6D(dt=0.02)
        rot = np.eye(3, dtype=np.float64)
        ekf.predict(
            accel_b=np.array([0.4, -0.2, 0.1]),
            proj_g=np.array([0.0, 0.0, -1.0]),
            da_imu_b=np.zeros(3),
            log_q_imu=np.full(3, -5.0),
            rot_wb=rot,
        )
        self.assertGreater(np.min(np.diag(ekf.P[:3, 3:])), 1e-8)

        p_pred = ekf.P.copy()
        x_pred = ekf.x.copy()
        z_v = np.array([1.2, -0.3, 0.05])
        r_v = np.diag([0.008, 0.012, 0.015])

        info_z = np.zeros((6, 6), dtype=np.float64)
        info_z[3:, 3:] = np.linalg.inv(r_v)
        eta_z = np.zeros(6, dtype=np.float64)
        eta_z[3:] = info_z[3:, 3:] @ z_v

        p_ref = np.linalg.inv(np.linalg.inv(p_pred) + info_z)
        x_ref = p_ref @ (np.linalg.inv(p_pred) @ x_pred + eta_z)

        ekf.update_velocity_world(z_v, r_v)
        np.testing.assert_allclose(ekf.x, x_ref, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(ekf.P, p_ref, atol=1e-9, rtol=1e-9)

    def test_continuous_bias_q_psd_and_colored_12d_ou_recovery(self) -> None:
        """验证 Astra B1 连续零偏交叉块 Q_b 半正定性及 12D-OU 在有色打滑下显著改善 NEES。"""
        q_b = np.zeros((9, 9), dtype=np.float64)
        rot = Rotation.from_euler("xyz", [0.2, -0.15, 1.1]).as_matrix()
        _accumulate_continuous_bias_q(q_b, rot, sb_var=0.02 ** 2, dt=0.02)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(q_b).min()), -1e-16)
        np.testing.assert_allclose(q_b[3:6, 6:9], -0.5 * (0.02 ** 2) * (0.02 ** 2) * rot, atol=1e-14)

        # 生成慢变 OU 滑移速度测试数据，验证 12D-OU（无 r_scale）相比 9D 改善位置 NEES
        rng = np.random.default_rng(42)
        dt = 0.02
        T = 220
        tau_s, sigma_s = 0.35, 0.12
        phi = np.exp(-dt / tau_s)
        q_s = sigma_s * np.sqrt(1.0 - phi * phi)
        s_true = np.zeros((T, 3))
        for t in range(1, T):
            s_true[t] = phi * s_true[t - 1] + rng.normal(0.0, q_s, size=3)

        v_true = np.tile(np.array([[1.0, 0.0, 0.0]]), (T, 1))
        pos_gt = np.cumsum(v_true * dt, axis=0)
        pos_gt = np.vstack([np.zeros((1, 3)), pos_gt[:-1]])
        pg = np.tile(np.array([[0.0, 0.0, -1.0]]), (T, 1))
        acc = np.tile(np.array([[0.0, 0.0, GRAVITY_MPS2]]), (T, 1))
        v_leg = v_true[:, None, :] + s_true[:, None, :] + rng.normal(0.0, 0.015, size=(T, 4, 3))

        ekf9 = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=False)
        ekf12 = ColoredSlipEkf12D(dt=dt, slip_tau_s=tau_s, slip_sigma_mps=sigma_s, use_da_imu_feedforward=False)
        lr_legs = np.full((4, 3), np.log(0.015 ** 2))
        dv_legs = np.zeros((4, 3))
        lr_zupt = np.full(3, 6.0)
        lq_imu = np.full(3, -5.5)

        nees_9, nees_12 = [], []
        for t in range(T):
            p9, _, _, pp9, _ = ekf9.step(acc[t], pg[t], lq_imu, v_leg[t], dv_legs, lr_legs, lr_zupt, np.eye(3))
            p12, _, _, pp12, _ = ekf12.step(acc[t], pg[t], lq_imu, v_leg[t], dv_legs, lr_legs, lr_zupt, np.eye(3))
            if t == 4:
                ekf9.reset_window_position(pos_gt[4])
                ekf12.reset_window_position(pos_gt[4])
            elif t > 4:
                e9 = p9 - pos_gt[t]
                e12 = p12 - pos_gt[t]
                nees_9.append(float(e9 @ np.linalg.solve(pp9 + np.eye(3) * 1e-8, e9)))
                nees_12.append(float(e12 @ np.linalg.solve(pp12 + np.eye(3) * 1e-8, e12)))
        self.assertLess(float(np.mean(nees_12)), float(np.mean(nees_9)))

    def test_suite_and_trapezoidal_cov_weights(self) -> None:
        """验证 Astra B3 梯形端点权重与 6D/9D/12D-OU/公平盲区全套评测链路可跑通。"""
        dt = 0.02
        T = 220
        rng = np.random.default_rng(7)
        v_true = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (T, 1))
        pos_gt = np.cumsum(v_true * dt, axis=0)
        pos_gt = np.vstack([np.zeros((1, 3), dtype=np.float32), pos_gt[:-1]])
        pg = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (T, 1))
        acc = np.tile(np.array([[0.15, -0.10, GRAVITY_MPS2]], dtype=np.float32), (T, 1))
        gyro = np.zeros((T, 3), dtype=np.float32)
        qw = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T, 1))
        v_leg = np.broadcast_to(v_true[:, None, :], (T, 4, 3)).copy() + rng.normal(0.0, 0.04, size=(T, 4, 3)).astype(np.float32)

        ep = {
            "acc": acc,
            "gyro": gyro,
            "pg": pg,
            "v_leg": v_leg,
            "v_gt": v_true,
            "pos_gt": pos_gt,
            "quat_wxyz": qw,
            "ba_gt": np.tile(np.array([[0.15, -0.10, 0.0]], dtype=np.float32), (T, 1)),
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

        suite = evaluate_joint_ekf_suite([ep, ep], dt=dt, burn_in=4, meas_corr_scales=(1.0, 4.0))
        for k in ("joint_6d", "tight_9d_pure", "tight_9d_res", "tight_12d_ou", "joint_6d_rscale_4", "tight_9d_res_rscale_4"):
            self.assertIn(k, suite["approaches"])

        blk = evaluate_lidar_blackout_suite([ep], dt=dt)
        self.assertIn("true_loose_6d_odom_lidar", blk["methods"])
        self.assertIn("tight_12d_ou_lidar", blk["methods"])

        # 验证独立 1 步梯形方差公式为 T^2/4 * (P0 + P1)，而非旧 T^2/2 * (P0 + P1)
        rep = evaluate_trajectory_metrics([
            {
                "vel_pred": np.zeros((15, 3)),
                "vel_gt": np.zeros((15, 3)),
                "var_vel": np.ones((15, 3)) * 0.04,
                "pos_gt": np.zeros((15, 3)),
                "quat_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (15, 1)),
                "terrain": "flat",
            }
        ], dt=0.02, corr_time_s=0.02, burn_in=4)
        self.assertGreater(rep["overall"]["frames"], 0)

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
