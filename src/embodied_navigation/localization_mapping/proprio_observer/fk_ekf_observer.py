"""物理主导的轻量化实机级观测器：解析四腿 FK + 可微信息形式 IMU-EKF + 实时因果 GRU。"""

import math

import numpy as np

from .go2_kinematics import compute_pairwise_leg_disagreement_torch


GRAVITY_MPS2 = 9.81
PHYS_DIM = 78
MOE_DIM = 42


def build_phys_features_torch(imu_accel, imu_gyro, proj_g, q_delta, qd, tau_proxy, cmd, p_foot, v_leg):
    """拼接 78 维全实机可观测物理特征（零 foot_contact 传感器依赖）。"""
    import torch

    leading = imu_accel.shape[:-1]
    disagree = compute_pairwise_leg_disagreement_torch(v_leg)
    return torch.cat(
        [
            imu_accel,
            imu_gyro,
            proj_g,
            q_delta,
            qd,
            tau_proxy,
            cmd,
            p_foot.reshape(*leading, 12),
            v_leg.reshape(*leading, 12),
            disagree,
        ],
        dim=-1,
    )


def _rodrigues_neg_rot(omega_dt):
    """由角速度增量精确构造旋转矩阵 exp(-[omega*dt]_x)，无小角近似截断误差。"""
    import torch

    wx, wy, wz = omega_dt.unbind(dim=-1)
    theta2 = wx * wx + wy * wy + wz * wz
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    sin_c = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    cos_c = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2)

    zeros = torch.zeros_like(wx)
    k = torch.stack(
        [
            torch.stack([zeros, wz, -wy], dim=-1),
            torch.stack([-wz, zeros, wx], dim=-1),
            torch.stack([wy, -wx, zeros], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=omega_dt.device, dtype=omega_dt.dtype)
    return eye + sin_c.unsqueeze(-1).unsqueeze(-1) * k + cos_c.unsqueeze(-1).unsqueeze(-1) * (k @ k)


def _sym_inv_3x3(mat):
    """使用高精度闭式伴随矩阵稳健求 3x3 对称正定矩阵之逆，消除小矩阵 LU 分解开销。"""
    import torch

    m = 0.5 * (mat + mat.transpose(-1, -2))
    a00, a01, a02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    a11, a12, a22 = m[..., 1, 1], m[..., 1, 2], m[..., 2, 2]

    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a02 * a01 - a00 * a12
    c22 = a00 * a11 - a01 * a01

    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / det.clamp(min=1e-9)

    row0 = torch.stack([c00, c01, c02], dim=-1)
    row1 = torch.stack([c01, c11, c12], dim=-1)
    row2 = torch.stack([c02, c12, c22], dim=-1)
    inv = torch.stack([row0, row1, row2], dim=-2) * inv_det.unsqueeze(-1).unsqueeze(-1)
    return 0.5 * (inv + inv.transpose(-1, -2))


def build_fk_ekf_observer(
    phys_dim=PHYS_DIM,
    moe_dim=MOE_DIM,
    hidden_dim=128,
    use_moe=True,
    moe_dropout=0.15,
    dt=0.02,
):
    """构建轻量实时 GRU + 可微 3x3 信息形式 IMU-EKF 本体速度与不确定性观测器。"""
    import torch
    import torch.nn as nn

    class FkEkfMotionObserver(nn.Module):
        """单步 O(1) 递推且可与序列 BPTT 共用算子的物理主导运动观测器。"""

        def __init__(self):
            super().__init__()
            self.phys_dim = int(phys_dim)
            self.moe_dim = int(moe_dim)
            self.hidden_dim = int(hidden_dim)
            self.use_moe = bool(use_moe)
            self.moe_dropout = float(moe_dropout)
            self.dt = float(dt)

            self.register_buffer("phys_mean", torch.zeros(self.phys_dim))
            self.register_buffer("phys_std", torch.ones(self.phys_dim))
            self.register_buffer("moe_mean", torch.zeros(self.moe_dim))
            self.register_buffer("moe_std", torch.ones(self.moe_dim))
            self.register_buffer("cov_temp", torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("stats_count", torch.tensor(0.0, dtype=torch.float32))

            self.phys_enc = nn.Sequential(
                nn.Linear(self.phys_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
            )
            moe_hid = 64 if self.use_moe else 0
            if self.use_moe:
                self.moe_enc = nn.Sequential(
                    nn.Linear(self.moe_dim, moe_hid),
                    nn.LayerNorm(moe_hid),
                    nn.GELU(),
                )
            in_gru = self.hidden_dim + moe_hid
            self.cell1 = nn.GRUCell(in_gru, self.hidden_dim)
            self.cell2 = nn.GRUCell(self.hidden_dim, self.hidden_dim)

            self.norm_out = nn.LayerNorm(self.hidden_dim)
            # 12(log_r_legs) + 12(dv_legs) + 3(log_r_zupt) + 3(log_q_imu) + 3(da_imu) = 33
            self.ekf_head = nn.Sequential(
                nn.Linear(self.hidden_dim, 96),
                nn.GELU(),
                nn.Linear(96, 33),
            )
            # 初值贴近 Go2 物理先验：腿测约 2~5cm/s，ZUPT 初始高方差，IMU 噪声密度合理
            nn.init.zeros_(self.ekf_head[-1].weight)
            init_bias = torch.zeros(33)
            init_bias[0:12] = -3.2     # exp(-3.2) ≈ 0.041 -> std ≈ 0.20 初始中等，快速收敛
            init_bias[12:24] = 0.0
            init_bias[24:27] = 1.5     # ZUPT 默认不介入
            init_bias[27:30] = -1.0    # IMU q_imu 适中
            init_bias[30:33] = 0.0
            self.ekf_head[-1].bias.data.copy_(init_bias)

        def update_running_stats(self, phys, moe=None):
            """在训练最前几轮离线/在线热身阶段增量更新通道均值方差。"""
            flat_p = phys.detach().reshape(-1, self.phys_dim)
            b_mean = flat_p.mean(dim=0)
            b_var = flat_p.var(dim=0, unbiased=False)
            n_prev = float(self.stats_count.item())
            if n_prev < 1.0:
                self.phys_mean.copy_(b_mean)
                self.phys_std.copy_(torch.sqrt(b_var).clamp(min=1e-3))
                if self.use_moe and moe is not None:
                    flat_m = moe.detach().reshape(-1, self.moe_dim)
                    self.moe_mean.copy_(flat_m.mean(dim=0))
                    self.moe_std.copy_(flat_m.std(dim=0, unbiased=False).clamp(min=1e-3))
            else:
                alpha = 1.0 / (n_prev + 1.0)
                self.phys_mean.lerp_(b_mean, alpha)
                new_var = self.phys_std.pow(2) * (1.0 - alpha) + b_var * alpha
                self.phys_std.copy_(torch.sqrt(new_var).clamp(min=1e-3))
                if self.use_moe and moe is not None:
                    flat_m = moe.detach().reshape(-1, self.moe_dim)
                    m_mean = flat_m.mean(dim=0)
                    m_var = flat_m.var(dim=0, unbiased=False)
                    self.moe_mean.lerp_(m_mean, alpha)
                    new_m_var = self.moe_std.pow(2) * (1.0 - alpha) + m_var * alpha
                    self.moe_std.copy_(torch.sqrt(new_m_var).clamp(min=1e-3))
            self.stats_count.add_(1.0)

        def set_cov_temp(self, value):
            """设置校准后协方差温度乘子。"""
            self.cov_temp.fill_(float(value))

        def init_state(self, batch_size, device=None, dtype=None):
            """生成指定批量的初始零隐状态与 EKF 先验速度/协方差。"""
            if device is None:
                device = self.phys_mean.device
            if dtype is None:
                dtype = self.phys_mean.dtype
            h1 = torch.zeros((batch_size, self.hidden_dim), device=device, dtype=dtype)
            h2 = torch.zeros((batch_size, self.hidden_dim), device=device, dtype=dtype)
            v0 = torch.zeros((batch_size, 3), device=device, dtype=dtype)
            p0 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, 3, 3).clone() * 0.25
            return (h1, h2, v0, p0)

        def _encode_inputs(self, phys, moe):
            """统一物理通道和可选 MoE 通道的特征编码。"""
            xp = (phys - self.phys_mean) / self.phys_std
            hp = self.phys_enc(xp)
            if not self.use_moe:
                return hp
            if moe is None:
                hm = hp.new_zeros((*hp.shape[:-1], 64))
            else:
                xm = (moe - self.moe_mean) / self.moe_std
                hm = self.moe_enc(xm)
                if self.training and self.moe_dropout > 0.0:
                    b = hp.shape[0]
                    mask_shape = (b, 1, 1) if hp.ndim == 3 else (b, 1)
                    keep = (torch.rand(mask_shape, device=hp.device) >= self.moe_dropout).to(hp.dtype)
                    hm = hm * keep
            return torch.cat([hp, hm], dim=-1)

        def step_one(self, phys_t, imu_accel_t, imu_gyro_t, proj_g_t, v_leg_t, state, moe_t=None):
            """供实机 50Hz/200Hz 节点调用的 O(1) 单步增量推理接口。"""
            enc = self._encode_inputs(phys_t, moe_t)
            h1, h2, v_prev, p_prev = state
            h1_new = self.cell1(enc, h1)
            h2_new = self.cell2(h1_new, h2)
            raw = self.ekf_head(self.norm_out(h2_new))

            v_new, p_new, extras = self._ekf_step(
                raw, imu_accel_t, imu_gyro_t, proj_g_t, v_leg_t, v_prev, p_prev
            )
            extras.update({
                "vel_body": v_new,
                "cov_mat": p_new * (self.cov_temp ** 2),
                "var_vel": torch.diagonal(p_new, dim1=-2, dim2=-1) * (self.cov_temp ** 2),
                "next_state": (h1_new, h2_new, v_new, p_new),
            })
            return extras

        def _ekf_step(self, raw, accel_t, gyro_t, proj_g_t, v_leg_t, v_prev, p_prev):
            """单步 3x3 信息形式 EKF 更新：R_delta IMU 预测 + 4 腿 + ZUPT 融合。"""
            log_r_legs = raw[..., 0:12].clamp(-9.2, 8.0).reshape(-1, 4, 3)
            dv_legs = 0.15 * torch.tanh(raw[..., 12:24]).reshape(-1, 4, 3)
            log_r_zupt = raw[..., 24:27].clamp(-9.2, 8.0)
            log_q_imu = raw[..., 27:30].clamp(-8.0, 4.0)
            da_imu = 2.5 * torch.tanh(raw[..., 30:33])

            dt = self.dt
            r_delta = _rodrigues_neg_rot(gyro_t * dt)
            accel_net = accel_t + da_imu + GRAVITY_MPS2 * proj_g_t
            v_pred = torch.bmm(r_delta, v_prev.unsqueeze(-1)).squeeze(-1) + accel_net * dt

            q_diag = torch.exp(log_q_imu) * dt + 1e-6
            p_pred = torch.bmm(torch.bmm(r_delta, p_prev), r_delta.transpose(-1, -2))
            p_pred = p_pred + torch.diag_embed(q_diag)

            info_pred = _sym_inv_3x3(p_pred)
            eta_pred = torch.bmm(info_pred, v_pred.unsqueeze(-1)).squeeze(-1)

            inv_r_legs = torch.exp(-log_r_legs)   # (B, 4, 3)
            inv_r_zupt = torch.exp(-log_r_zupt)   # (B, 3)

            diag_total = inv_r_legs.sum(dim=1) + inv_r_zupt
            info_post = info_pred + torch.diag_embed(diag_total)
            p_post = _sym_inv_3x3(info_post)

            v_leg_corr = v_leg_t + dv_legs
            eta_legs = (inv_r_legs * v_leg_corr).sum(dim=1)
            eta_post = eta_pred + eta_legs
            v_post = torch.bmm(p_post, eta_post.unsqueeze(-1)).squeeze(-1)

            return v_post, p_post, {
                "log_r_legs": log_r_legs,
                "dv_legs": dv_legs,
                "log_r_zupt": log_r_zupt,
                "log_q_imu": log_q_imu,
                "da_imu": da_imu,
            }

        def forward(
            self,
            phys,
            imu_accel,
            imu_gyro,
            proj_g,
            v_leg,
            moe=None,
            state=None,
            reset_mask=None,
        ):
            """在因果序列上执行 GRU + 可微 EKF 递推，支持中途单环境复位并传出末态。"""
            batch_size, seq_len, _ = phys.shape
            if state is None:
                h1, h2, v_prev, p_prev = self.init_state(batch_size, device=phys.device, dtype=phys.dtype)
            else:
                h1, h2, v_prev, p_prev = state

            enc_seq = self._encode_inputs(phys, moe)
            eye_init = (
                torch.eye(3, device=phys.device, dtype=phys.dtype).unsqueeze(0).expand(batch_size, 3, 3) * 0.25
            )

            vel_list, p_list = [], []
            lr_leg_list, dv_leg_list, lr_zupt_list, lq_imu_list, da_imu_list = [], [], [], [], []
            for t in range(seq_len):
                if reset_mask is not None:
                    rm = reset_mask[:, t].bool()
                    if rm.any():
                        keep = (~rm).to(phys.dtype).unsqueeze(-1)
                        h1 = h1 * keep
                        h2 = h2 * keep
                        v_prev = v_prev * keep
                        keep_mat = keep.unsqueeze(-1)
                        p_prev = p_prev * keep_mat + eye_init * (1.0 - keep_mat)

                h1 = self.cell1(enc_seq[:, t], h1)
                h2 = self.cell2(h1, h2)
                raw_t = self.ekf_head(self.norm_out(h2))
                v_prev, p_prev, ex = self._ekf_step(
                    raw_t,
                    imu_accel[:, t],
                    imu_gyro[:, t],
                    proj_g[:, t],
                    v_leg[:, t],
                    v_prev,
                    p_prev,
                )
                vel_list.append(v_prev)
                p_list.append(p_prev)
                lr_leg_list.append(ex["log_r_legs"])
                dv_leg_list.append(ex["dv_legs"])
                lr_zupt_list.append(ex["log_r_zupt"])
                lq_imu_list.append(ex["log_q_imu"])
                da_imu_list.append(ex["da_imu"])

            vel_seq = torch.stack(vel_list, dim=1)
            p_seq = torch.stack(p_list, dim=1)
            var_seq = torch.diagonal(p_seq, dim1=-2, dim2=-1).clamp(min=1e-7) * (self.cov_temp ** 2)
            return {
                "vel_body": vel_seq,
                "cov_mat": p_seq * (self.cov_temp ** 2),
                "var_vel": var_seq,
                "log_r_legs": torch.stack(lr_leg_list, dim=1),
                "dv_legs": torch.stack(dv_leg_list, dim=1),
                "log_r_zupt": torch.stack(lr_zupt_list, dim=1),
                "log_q_imu": torch.stack(lq_imu_list, dim=1),
                "da_imu": torch.stack(da_imu_list, dim=1),
                "next_state": (h1, h2, v_prev, p_prev),
            }

    return FkEkfMotionObserver()


def fk_ekf_loss(
    out,
    v_leg,
    v_gt,
    valid_mask=None,
    beta_nll=0.5,
    leg_aux_weight=0.25,
    zupt_aux_weight=0.05,
):
    """纯物理监督损失：Huber 速度精度 + EKF β-NLL 校准 + 逐足残差直接监督（无人工阈值）。"""
    import torch
    import torch.nn.functional as F

    v_hat = out["vel_body"]
    var_vel = out["var_vel"].clamp(min=1e-6)
    err = v_hat - v_gt

    huber = F.huber_loss(v_hat, v_gt, delta=0.05, reduction="none").mean(dim=-1)
    nll_ekf = 0.5 * (torch.log(var_vel) + (err ** 2) / var_vel)
    beta_ekf = ((var_vel.detach() ** beta_nll) * nll_ekf).mean(dim=-1)

    err_legs = (v_leg + out["dv_legs"]) - v_gt.unsqueeze(-2)
    log_r_legs = out["log_r_legs"]
    r_legs = torch.exp(log_r_legs).clamp(min=1e-6)
    nll_legs = 0.5 * (log_r_legs + (err_legs.detach() ** 2) / r_legs)
    loss_legs = ((r_legs.detach() ** beta_nll) * nll_legs).mean(dim=(-1, -2))

    log_r_zupt = out["log_r_zupt"]
    r_zupt = torch.exp(log_r_zupt).clamp(min=1e-6)
    nll_zupt = 0.5 * (log_r_zupt + (v_gt ** 2) / r_zupt)
    loss_zupt = ((r_zupt.detach() ** beta_nll) * nll_zupt).mean(dim=-1)

    dv_reg = 0.01 * (out["dv_legs"] ** 2).mean(dim=(-1, -2)) + 0.002 * (out["da_imu"] ** 2).mean(dim=-1)
    total_per_step = huber + 0.5 * beta_ekf + leg_aux_weight * loss_legs + zupt_aux_weight * loss_zupt + dv_reg

    if valid_mask is not None:
        mask = valid_mask.to(total_per_step.dtype)
        denom = mask.sum().clamp(min=1.0)
        loss = (total_per_step * mask).sum() / denom
        mean_huber = (huber * mask).sum() / denom
        mean_nll = (nll_ekf.mean(dim=-1) * mask).sum() / denom
    else:
        loss = total_per_step.mean()
        mean_huber = huber.mean()
        mean_nll = nll_ekf.mean()

    return loss, {"huber": float(mean_huber.detach()), "nll": float(mean_nll.detach())}
