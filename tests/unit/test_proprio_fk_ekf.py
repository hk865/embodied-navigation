"""验证 Go2 解析运动学、纯 GPU 力矩、可微 IMU-EKF 严格因果性与物理退化一致性。"""

from importlib.util import find_spec
import subprocess
import sys
import unittest

import numpy as np

from embodied_navigation.localization_mapping.proprio_observer.fk_ekf_observer import (
    build_fk_ekf_observer,
    build_phys_features_torch,
    fk_ekf_loss,
)
from embodied_navigation.localization_mapping.proprio_observer.go2_kinematics import (
    go2_leg_fk_velocity_np,
    go2_leg_fk_velocity_torch,
    go2hv_torque_torch,
)
from embodied_navigation.localization_mapping.proprio_observer.trajectory_eval import (
    estimate_error_corr_time,
    evaluate_trajectory_metrics,
)
from embodied_navigation.robot.unitree.robogauge.contract import QDEFAULT, go2hv_torque


class ProprioFkEkfChecks(unittest.TestCase):
    """V3 物理主导 FK + EKF 观测器核验套件。"""

    def test_v3_cpu_import_boundary(self):
        code = (
            "import sys; from embodied_navigation.localization_mapping.proprio_observer "
            "import go2_kinematics, fk_ekf_observer; "
            "assert 'torch' not in sys.modules and 'isaaclab' not in sys.modules"
        )
        subprocess.run([sys.executable, "-B", "-c", code], check=True)

    def test_go2_fk_finite_difference_jacobian(self):
        rng = np.random.default_rng(7)
        q = QDEFAULT[None, :] + rng.uniform(-0.35, 0.35, size=(6, 12)).astype("f4")
        qd = rng.uniform(-4.0, 4.0, size=(6, 12)).astype("f4")
        gyro = np.zeros((6, 3), dtype="f4")
        proj_g = np.tile([0.0, 0.0, -1.0], (6, 1)).astype("f4")

        _, v_leg = go2_leg_fk_velocity_np(q, qd, gyro, proj_g, r_foot=0.0)
        eps = 1e-3
        p_plus, _ = go2_leg_fk_velocity_np(q + eps * qd, qd, gyro, proj_g, r_foot=0.0)
        p_minus, _ = go2_leg_fk_velocity_np(q - eps * qd, qd, gyro, proj_g, r_foot=0.0)
        dp_fd = (p_plus - p_minus) / (2.0 * eps)
        np.testing.assert_allclose(v_leg, -dp_fd, atol=2e-4, rtol=1e-4)

    @unittest.skipUnless(find_spec("torch"), "当前解释器没有张量库")
    def test_go2_torch_np_and_torque_parity(self):
        import torch

        rng = np.random.default_rng(19)
        tq = rng.uniform(-1.5, 1.5, size=(8, 12)).astype("f4")
        q = rng.uniform(-1.5, 1.5, size=(8, 12)).astype("f4")
        qd = rng.uniform(-20.0, 20.0, size=(8, 12)).astype("f4")
        _, _, _, tau_np = go2hv_torque(tq, q, qd)
        tau_pt = go2hv_torque_torch(torch.from_numpy(tq), torch.from_numpy(q), torch.from_numpy(qd)).numpy()
        np.testing.assert_allclose(tau_pt, tau_np, atol=1e-5, rtol=1e-5)

        gyro = rng.normal(0.0, 1.0, size=(2, 5, 3)).astype("f4")
        pg = np.tile([0.05, -0.04, -0.99], (2, 5, 1)).astype("f4")
        q_seq = rng.uniform(-1.0, 1.0, size=(2, 5, 12)).astype("f4")
        qd_seq = rng.uniform(-5.0, 5.0, size=(2, 5, 12)).astype("f4")
        pf_np, vl_np = go2_leg_fk_velocity_np(q_seq, qd_seq, gyro, pg)
        pf_pt, vl_pt = go2_leg_fk_velocity_torch(
            torch.from_numpy(q_seq),
            torch.from_numpy(qd_seq),
            torch.from_numpy(gyro),
            torch.from_numpy(pg),
        )
        np.testing.assert_allclose(pf_pt.numpy(), pf_np, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(vl_pt.numpy(), vl_np, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(find_spec("torch"), "当前解释器没有张量库")
    def test_fk_ekf_causality_reset_and_imu_fallback(self):
        import torch

        torch.manual_seed(29)
        obs = build_fk_ekf_observer()
        obs.eval()
        b, t = 2, 16
        acc = torch.randn(b, t, 3)
        gyro = torch.randn(b, t, 3) * 0.3
        pg = torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(b, t, 3).clone()
        v_leg = torch.randn(b, t, 4, 3) * 0.2
        moe = torch.randn(b, t, 42)
        phys = torch.randn(b, t, 78)

        # 1. 严格因果不变性：剧烈改变未来帧 t>=9，检验 t<=8 完全不变
        phys2 = phys.clone()
        v_leg2 = v_leg.clone()
        phys2[:, 9:] += 8.0
        v_leg2[:, 9:] -= 4.0
        with torch.no_grad():
            o1 = obs(phys, acc, gyro, pg, v_leg, moe=moe)
            o2 = obs(phys2, acc, gyro, pg, v_leg2, moe=moe)
        torch.testing.assert_close(o1["vel_body"][:, :9], o2["vel_body"][:, :9], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(o1["var_vel"][:, :9], o2["var_vel"][:, :9], atol=1e-5, rtol=1e-5)

        # 2. reset_mask 状态隔断检验：仅 t<6 前缀不同且在 t=6 置 True，t>=6 应逐帧完全一致
        phys_diff = phys.clone()
        phys_diff[:, :6] += 5.0
        rm = torch.zeros(b, t, dtype=torch.bool)
        rm[:, 6] = True
        with torch.no_grad():
            r1 = obs(phys, acc, gyro, pg, v_leg, moe=moe, reset_mask=rm)
            r2 = obs(phys_diff, acc, gyro, pg, v_leg, moe=moe, reset_mask=rm)
        torch.testing.assert_close(r1["vel_body"][:, 6:], r2["vel_body"][:, 6:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(r1["var_vel"][:, 6:], r2["var_vel"][:, 6:], atol=1e-5, rtol=1e-5)

        # 3. 四腿全失效高方差时 EKF 自动切换为纯 IMU 积分且方差严格单调膨胀
        obs_imu = build_fk_ekf_observer()
        obs_imu.eval()
        with torch.no_grad():
            obs_imu.ekf_head[-1].weight.zero_()
            obs_imu.ekf_head[-1].bias.zero_()
            obs_imu.ekf_head[-1].bias[0:12].fill_(8.0)   # 4 腿观测不可信
            obs_imu.ekf_head[-1].bias[24:27].fill_(8.0)  # ZUPT 不可信
            obs_imu.ekf_head[-1].bias[27:30].fill_(0.0)  # q_imu = 1.0
        acc_const = torch.tensor([1.0, 0.0, 9.81]).view(1, 1, 3).expand(1, 10, 3)
        gyro_zero = torch.zeros(1, 10, 3)
        pg_down = torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(1, 10, 3)
        vleg_zero = torch.zeros(1, 10, 4, 3)
        with torch.no_grad():
            out_imu = obs_imu(torch.zeros(1, 10, 78), acc_const, gyro_zero, pg_down, vleg_zero, moe=torch.zeros(1, 10, 42))
        vx = out_imu["vel_body"][0, :, 0]
        var_x = out_imu["var_vel"][0, :, 0]
        self.assertTrue(bool((vx[1:] > vx[:-1]).all()))
        self.assertTrue(bool((var_x[1:] > var_x[:-1]).all()))
        # 单步与序列完全同源验证
        with torch.no_grad():
            st = obs_imu.init_state(1)
            seq_steps = []
            for k in range(10):
                so = obs_imu.step_one(
                    torch.zeros(1, 78),
                    acc_const[:, k],
                    gyro_zero[:, k],
                    pg_down[:, k],
                    vleg_zero[:, k],
                    st,
                    moe_t=torch.zeros(1, 42),
                )
                st = so["next_state"]
                seq_steps.append(so["vel_body"])
        torch.testing.assert_close(torch.stack(seq_steps, dim=1), out_imu["vel_body"], atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(find_spec("torch"), "当前解释器没有张量库")
    def test_fk_ekf_end_to_end_loss_descent(self):
        import torch

        torch.manual_seed(13)
        obs = build_fk_ekf_observer()
        q = torch.from_numpy(QDEFAULT).float().view(1, 1, 12).expand(4, 12, 12).clone()
        qd = torch.randn(4, 12, 12) * 1.5
        acc = torch.tensor([0.5, 0.0, 9.81]).view(1, 1, 3).expand(4, 12, 3)
        gyro = torch.zeros(4, 12, 3)
        pg = torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(4, 12, 3)
        pf, vl = go2_leg_fk_velocity_torch(q, qd, gyro, pg)
        # 构造一条腿模拟打滑偏移、其余腿一致的有物理速度场景
        v_gt = vl[:, :, :3].mean(dim=-2) + 0.08
        phys = build_phys_features_torch(
            acc, gyro, pg, torch.zeros(4, 12, 12), qd, torch.zeros(4, 12, 12),
            torch.tensor([0.5, 0.0, 0.0]).view(1, 1, 3).expand(4, 12, 3), pf, vl,
        )
        obs.update_running_stats(phys, torch.zeros(4, 12, 42))
        moe = torch.randn(4, 12, 42)
        opt = torch.optim.AdamW(obs.parameters(), lr=3e-3)

        _, init_info = fk_ekf_loss(obs(phys, acc, gyro, pg, vl, moe=moe), vl, v_gt)
        for _ in range(12):
            loss, _ = fk_ekf_loss(obs(phys, acc, gyro, pg, vl, moe=moe), vl, v_gt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _, final_info = fk_ekf_loss(obs(phys, acc, gyro, pg, vl, moe=moe), vl, v_gt)
        self.assertLess(final_info["huber"], init_info["huber"] * 0.6)
        self.assertLess(final_info["nll"], init_info["nll"] - 0.5)

    def test_trajectory_ate_and_cov_bias_evaluator(self):
        rng = np.random.default_rng(42)
        dt = 0.02
        length = 120
        vel_gt = np.tile([0.8, 0.0, 0.0], (length, 1)).astype("f4")
        pos_gt = np.column_stack([np.arange(length) * dt * 0.8, np.zeros(length), np.zeros(length)]).astype("f4")
        quat = np.tile([1.0, 0.0, 0.0, 0.0], (length, 1)).astype("f4")

        # 构造一条常值有偏轨迹 (v_pred = v_gt + 0.10 m/s) 以精确核对 ATE 与漂移率公式
        ep_biased = {
            "vel_pred": vel_gt + np.array([0.10, 0.0, 0.0], dtype="f4"),
            "vel_gt": vel_gt,
            "var_vel": np.full((length, 3), 0.01, dtype="f4"),
            "pos_gt": pos_gt,
            "quat_wxyz": quat,
            "terrain": "flat",
        }
        res_b = evaluate_trajectory_metrics([ep_biased], dt=dt, burn_in=4)
        ov_b = res_b["overall"]
        self.assertAlmostEqual(ov_b["vel_bias_norm"], 0.10, places=4)
        # 120-4-1 = 115 步 (2.30 s) 恒定 0.10 m/s 偏差 -> 终点漂移 0.230 m，行程 1.840 m -> drift_pct = 12.5%
        self.assertAlmostEqual(ov_b["mean_endpoint_drift_m"], 0.230, places=3)
        self.assertAlmostEqual(ov_b["drift_pct"], 12.5, places=1)
        # 恒定正偏置导致长期相关时间较大，因此 corr_factor 远大于 1
        self.assertGreater(res_b["corr_factor"], 5.0)

        # 构造白噪声零偏多条轨迹，校验相关时间靠近 1.0 且独立位置 NEES 接近 3.0
        eps_white = []
        for _ in range(30):
            noise = rng.normal(0.0, 0.05, size=(length, 3)).astype("f4")
            eps_white.append({
                "vel_pred": vel_gt + noise,
                "vel_gt": vel_gt,
                "var_vel": np.full((length, 3), 0.0025, dtype="f4"),
                "pos_gt": pos_gt,
                "quat_wxyz": quat,
                "terrain": "flat",
            })
        corr_w = estimate_error_corr_time([e["vel_pred"][4:] - e["vel_gt"][4:] for e in eps_white], dt=dt)
        res_w = evaluate_trajectory_metrics(eps_white, dt=dt, corr_time_s=corr_w["corr_time_s"], burn_in=4)
        self.assertLess(corr_w["corr_factor"], 2.0)
        self.assertAlmostEqual(res_w["overall"]["vel_nees_3d"], 3.0, delta=0.4)
        self.assertAlmostEqual(res_w["overall"]["pos_nees_indep"], 3.0, delta=0.9)
