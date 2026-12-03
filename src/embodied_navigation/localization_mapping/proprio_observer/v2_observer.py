"""两级解耦因果 Transformer 本体运动观测器（状态探测与结构化单调异方差估计）。"""

import numpy as np
from scipy.spatial.transform import Rotation


STATE_NAMES = ("zupt", "slip", "stalled", "unstable")


def reconstruct_projected_gravity(quat_wxyz):
    """由真值姿态四元数推算机体系重力方向，用于兼容旧版无重力通道数据集。"""
    quat = np.asarray(quat_wxyz, dtype=np.float64)
    rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    gravity_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return rot.inv().apply(gravity_world).astype("f4")


def build_moe_features(policy_latent, policy_gates):
    """组装 42 维 MoE-CTS 时序特征：latent(32) + gates(8) + 路由熵(1) + 门控变化率(1)。"""
    latent = np.asarray(policy_latent, dtype=np.float32)
    gates = np.asarray(policy_gates, dtype=np.float32)
    if latent.ndim != 2 or gates.ndim != 2 or len(latent) != len(gates):
        raise ValueError("policy_latent 与 policy_gates 需要长度一致的二维数组")
    clipped = np.clip(gates, 1e-8, 1.0)
    router_entropy = -np.sum(clipped * np.log(clipped), axis=-1, keepdims=True)
    gate_delta = np.zeros((len(gates), 1), dtype=np.float32)
    if len(gates) > 1:
        gate_delta[1:, 0] = np.sum(np.abs(gates[1:] - gates[:-1]), axis=-1)
    return np.concatenate([latent, gates, router_entropy, gate_delta], axis=-1).astype("f4")


def _lazy_torch():
    """延迟导入 PyTorch，保持本模块满足 CPU 边界测试要求。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def build_stage_a_detector(sensor_dim=52, moe_dim=42, hidden_dim=64, use_moe=True, moe_dropout=0.15):
    """构建轻量级因果 Stage A 状态探测器，预测 [zupt, slip, stalled, unstable]。"""
    torch, nn, F = _lazy_torch()

    class _CausalConv1d(nn.Module):
        """左填充空洞因果一维卷积，严禁访问未来时间步。"""

        def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
            super().__init__()
            self.pad_left = (kernel_size - 1) * dilation
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

        def forward(self, x):
            return self.conv(F.pad(x, (self.pad_left, 0)))

    class ProprioStateDetector(nn.Module):
        """解耦第一级：多尺度因果卷积感知 0.3s 动态与 MoE 门控跳变的四态探测器。"""

        def __init__(self):
            super().__init__()
            self.sensor_dim = int(sensor_dim)
            self.moe_dim = int(moe_dim)
            self.hidden_dim = int(hidden_dim)
            self.use_moe = bool(use_moe)
            self.moe_dropout = float(moe_dropout)

            self.register_buffer("sensor_mean", torch.zeros(self.sensor_dim))
            self.register_buffer("sensor_std", torch.ones(self.sensor_dim))
            self.register_buffer("moe_mean", torch.zeros(self.moe_dim))
            self.register_buffer("moe_std", torch.ones(self.moe_dim))
            self.register_buffer("state_thresholds", torch.full((len(STATE_NAMES),), 0.5))

            # 三层空洞率 (1, 2, 4) 覆盖约 15 帧 (0.30s) 因果历史，区分瞬时加速与真停滞
            self.sensor_conv1 = _CausalConv1d(self.sensor_dim, self.hidden_dim, kernel_size=3, dilation=1)
            self.sensor_conv2 = _CausalConv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, dilation=2)
            self.sensor_conv3 = _CausalConv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, dilation=4)
            self.sensor_norm = nn.LayerNorm(self.hidden_dim)
            self.drop = nn.Dropout(0.2)

            moe_hidden = 48 if self.use_moe else 0
            if self.use_moe:
                self.moe_proj = nn.Linear(self.moe_dim, moe_hidden)
                self.moe_conv1 = _CausalConv1d(moe_hidden, moe_hidden, kernel_size=3, dilation=1)
                self.moe_conv2 = _CausalConv1d(moe_hidden, moe_hidden, kernel_size=3, dilation=2)
                self.moe_norm = nn.LayerNorm(moe_hidden)

            fused_dim = self.hidden_dim + moe_hidden
            self.head = nn.Sequential(
                nn.Linear(fused_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(self.hidden_dim, len(STATE_NAMES)),
            )

        def set_normalization(self, sensor_mean, sensor_std, moe_mean, moe_std):
            """写入训练集通道统计量，避免测试期依赖外部缩放器。"""
            self.sensor_mean.copy_(torch.as_tensor(sensor_mean, dtype=torch.float32, device=self.sensor_mean.device))
            self.sensor_std.copy_(
                torch.as_tensor(sensor_std, dtype=torch.float32, device=self.sensor_std.device).clamp(min=1e-4)
            )
            self.moe_mean.copy_(torch.as_tensor(moe_mean, dtype=torch.float32, device=self.moe_mean.device))
            self.moe_std.copy_(
                torch.as_tensor(moe_std, dtype=torch.float32, device=self.moe_std.device).clamp(min=1e-4)
            )

        def set_thresholds(self, thresholds):
            """写入校准集搜索出的四类最优概率决策阈值。"""
            self.state_thresholds.copy_(torch.as_tensor(thresholds, dtype=torch.float32, device=self.state_thresholds.device))

        def forward(self, sensor, moe=None):
            """因果编码输入序列，输出逐帧四类状态 logits `(B, T, 4)`。"""
            xs = (sensor - self.sensor_mean) / self.sensor_std
            hs = F.gelu(self.sensor_conv1(xs.transpose(1, 2)))
            hs = hs + self.drop(F.gelu(self.sensor_conv2(hs)))
            hs = hs + self.drop(F.gelu(self.sensor_conv3(hs)))
            hs = F.gelu(self.sensor_norm(hs.transpose(1, 2)))

            if self.use_moe:
                if moe is None:
                    raise ValueError("启用了 MoE 分支时必须传入 moe 张量")
                xm = (moe - self.moe_mean) / self.moe_std
                hm = F.gelu(self.moe_proj(xm)).transpose(1, 2)
                hm = hm + self.drop(F.gelu(self.moe_conv1(hm)))
                hm = hm + self.drop(F.gelu(self.moe_conv2(hm)))
                hm = F.gelu(self.moe_norm(hm.transpose(1, 2)))
                if self.training and self.moe_dropout > 0.0:
                    keep = (torch.rand((hs.shape[0], 1, 1), device=hs.device) >= self.moe_dropout).to(hs.dtype)
                    hm = hm * keep
                fused = torch.cat([hs, hm], dim=-1)
            else:
                fused = hs
            return self.head(fused)

    return ProprioStateDetector()


def build_v2_motion_observer(
    sensor_dim=52,
    moe_dim=42,
    state_dim=4,
    d_model=128,
    n_head=4,
    n_layers=3,
    d_ff=256,
    max_len=64,
    dropout=0.1,
    use_moe=True,
    moe_dropout=0.15,
):
    """构建因果 Transformer 速度均值与结构化单调异方差协方差观测器。"""
    torch, nn, F = _lazy_torch()

    class _CausalConv1d(nn.Module):
        """左填充因果一维卷积。"""

        def __init__(self, in_channels, out_channels, kernel_size=3):
            super().__init__()
            self.pad_left = kernel_size - 1
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)

        def forward(self, x):
            return self.conv(F.pad(x, (self.pad_left, 0)))

    class CausalTransformerMotionObserver(nn.Module):
        """解耦第二级：CNN Stem + FiLM MoE 调制 + 因果 Transformer + VelHead/CovHead。"""

        def __init__(self):
            super().__init__()
            self.sensor_dim = int(sensor_dim)
            self.moe_dim = int(moe_dim)
            self.state_dim = int(state_dim)
            self.d_model = int(d_model)
            self.max_len = int(max_len)
            self.use_moe = bool(use_moe)
            self.moe_dropout = float(moe_dropout)

            self.register_buffer("sensor_mean", torch.zeros(self.sensor_dim))
            self.register_buffer("sensor_std", torch.ones(self.sensor_dim))
            self.register_buffer("moe_mean", torch.zeros(self.moe_dim))
            self.register_buffer("moe_std", torch.ones(self.moe_dim))
            self.register_buffer("cov_temp", torch.tensor(1.0, dtype=torch.float32))

            self.stem_conv1 = _CausalConv1d(self.sensor_dim, 96, kernel_size=3)
            self.stem_conv2 = _CausalConv1d(96, self.d_model, kernel_size=3)
            self.stem_norm = nn.LayerNorm(self.d_model)

            if self.use_moe:
                self.moe_film = nn.Sequential(
                    nn.Linear(self.moe_dim, self.d_model),
                    nn.GELU(),
                    nn.LayerNorm(self.d_model),
                    nn.Linear(self.d_model, 2 * self.d_model),
                )
                # 将调制输出层初值置零，保证训练初期不破坏物理传感 Stem 表示
                nn.init.zeros_(self.moe_film[-1].weight)
                nn.init.zeros_(self.moe_film[-1].bias)

            self.state_proj = nn.Linear(self.state_dim, self.d_model)
            self.pos_emb = nn.Parameter(torch.zeros(1, self.max_len, self.d_model))
            nn.init.normal_(self.pos_emb, std=0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=int(n_head),
                dim_feedforward=int(d_ff),
                dropout=float(dropout),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=int(n_layers))

            self.vel_head = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 64),
                nn.GELU(),
                nn.Linear(64, 3),
            )

            # CovHead 额外接收直通物理与门控异常信号：[gates(8), entropy(1), gate_delta(1), action_diff(1), cmd_vel_gap(1)]
            self.bypass_dim = 12
            self.cov_head = nn.Sequential(
                nn.LayerNorm(self.d_model + self.bypass_dim),
                nn.Linear(self.d_model + self.bypass_dim, 64),
                nn.GELU(),
                nn.Linear(64, 3),
            )
            nn.init.constant_(self.cov_head[-1].bias, -2.0)
            self.raw_w_slip = nn.Parameter(torch.full((3,), -2.2))
            self.raw_w_stall = nn.Parameter(torch.full((3,), -2.2))
            self.raw_w_unstable = nn.Parameter(torch.full((3,), -1.8))
            self.zupt_shrink_raw = nn.Parameter(torch.tensor(0.0))

        def set_normalization(self, sensor_mean, sensor_std, moe_mean, moe_std):
            """写入训练集通道统计量。"""
            self.sensor_mean.copy_(torch.as_tensor(sensor_mean, dtype=torch.float32, device=self.sensor_mean.device))
            self.sensor_std.copy_(
                torch.as_tensor(sensor_std, dtype=torch.float32, device=self.sensor_std.device).clamp(min=1e-4)
            )
            self.moe_mean.copy_(torch.as_tensor(moe_mean, dtype=torch.float32, device=self.moe_mean.device))
            self.moe_std.copy_(
                torch.as_tensor(moe_std, dtype=torch.float32, device=self.moe_std.device).clamp(min=1e-4)
            )

        def set_cov_temp(self, value):
            """设置校准集合拟合后的事后温度缩放系数。"""
            self.cov_temp.fill_(float(value))

        def freeze_backbone_and_vel(self):
            """冻结主干、MoE 调制与速度均值头，仅开放结构化 CovHead 参数供 Stage C 训练。"""
            for param in self.parameters():
                param.requires_grad = False
            for module in (self.cov_head,):
                for param in module.parameters():
                    param.requires_grad = True
            for param in (self.raw_w_slip, self.raw_w_stall, self.raw_w_unstable, self.zupt_shrink_raw):
                param.requires_grad = True

        def encode_features(self, sensor, moe, state_probs):
            """提取因果主干表示。"""
            batch_size, seq_len, _ = sensor.shape
            if seq_len > self.max_len:
                raise ValueError(f"输入序列长度 {seq_len} 超出位置编码上限 {self.max_len}")

            xs = (sensor - self.sensor_mean) / self.sensor_std
            h = F.gelu(self.stem_conv1(xs.transpose(1, 2)))
            h = F.gelu(self.stem_norm(self.stem_conv2(h).transpose(1, 2)))

            if self.use_moe:
                if moe is None:
                    raise ValueError("启用了 MoE FiLM 调制时必须传入 moe 张量")
                xm = (moe - self.moe_mean) / self.moe_std
                gamma, beta = self.moe_film(xm).chunk(2, dim=-1)
                if self.training and self.moe_dropout > 0.0:
                    keep = (torch.rand((batch_size, 1, 1), device=h.device) >= self.moe_dropout).to(h.dtype)
                else:
                    keep = h.new_ones((batch_size, 1, 1))
                h = h * (1.0 + keep * 0.5 * torch.tanh(gamma)) + keep * beta

            h = h + self.state_proj(state_probs) + self.pos_emb[:, :seq_len, :]
            causal_mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=h.device), diagonal=1)
            return self.transformer(h, mask=causal_mask)

        def forward(self, sensor, moe=None, state_probs=None, action_diff=None, detach_cov_backbone=False):
            """前向预测速度均值与结构化单调对角方差。"""
            if state_probs is None:
                raise ValueError("Stage B/C 必须提供阶段一的状态概率 state_probs")
            h = self.encode_features(sensor, moe, state_probs)
            vel_body = self.vel_head(h)

            if action_diff is None:
                act_norm = sensor.new_zeros((sensor.shape[0], sensor.shape[1], 1))
            else:
                act_norm = action_diff
            if self.use_moe and moe is not None:
                # moe[32:42] 为原始 [gates(8), entropy(1), gate_delta(1)]，直接作为直通异常证据
                moe_bypass = moe[..., 32:42]
            else:
                moe_bypass = sensor.new_zeros((sensor.shape[0], sensor.shape[1], 10))
            # command_xy 与预测水平速度的瞬态分歧度，实时反映顶墙/重阻滞/打滑程度而不破坏状态单调性
            cmd_vel_gap = (sensor[..., 42:44] - vel_body[..., :2].detach()).norm(dim=-1, keepdim=True)
            bypass = torch.cat([moe_bypass, act_norm, cmd_vel_gap], dim=-1)
            h_cov = h.detach() if detach_cov_backbone else h
            raw_base = self.cov_head(torch.cat([h_cov, bypass], dim=-1))
            base_var = F.softplus(raw_base) ** 2 + 1e-4

            p_zupt = state_probs[..., 0:1].clamp(0.0, 1.0)
            p_slip = state_probs[..., 1:2].clamp(0.0, 1.0)
            p_stall = state_probs[..., 2:3].clamp(0.0, 1.0)
            p_unstable = state_probs[..., 3:4].clamp(0.0, 1.0)

            w_slip = F.softplus(self.raw_w_slip).view(1, 1, 3)
            w_stall = F.softplus(self.raw_w_stall).view(1, 1, 3)
            w_unstable = F.softplus(self.raw_w_unstable).view(1, 1, 3)
            zupt_shrink = 0.45 * torch.sigmoid(self.zupt_shrink_raw)

            raw_var = (
                base_var * (1.0 - zupt_shrink * p_zupt)
                + p_slip * w_slip
                + p_stall * w_stall
                + p_unstable * w_unstable
            ).clamp(1e-4, 4.0)
            var_vel = raw_var * (self.cov_temp ** 2)
            return {
                "vel_body": vel_body,
                "logvar_vel": torch.log(var_vel),
                "var_vel": var_vel,
                "raw_var": raw_var,
                "state_probs": state_probs,
            }

    return CausalTransformerMotionObserver()
