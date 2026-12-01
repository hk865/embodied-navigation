"""从因果本体感知窗口估计机身运动及其对角协方差。"""

from functools import lru_cache
import math


@lru_cache(maxsize=1)
def _network_class():
    """首次访问网络类型时才加载张量库。"""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class TemporalBlock(nn.Module):
        """用左侧补零保持末帧估计的因果性。"""

        def __init__(self, channels, dilation, dropout):
            super().__init__()
            self.padding = 2 * dilation
            self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
            self.dropout = nn.Dropout(dropout)

        def forward(self, features):
            update = self.conv(F.pad(features, (self.padding, 0)))
            return features + self.dropout(F.gelu(update))

    class HeteroscedasticProprioNet(nn.Module):
        """每个窗口产生一组末帧速度、首末相对运动和滑移预测。"""

        def __init__(self, input_dim=49, hidden_channels=32, dropout=0.05, latent_dim=0,
                     airio_encoder=False):
            super().__init__()
            self.latent_dim = latent_dim
            self.tcn = nn.Sequential(
                nn.Conv1d(input_dim, hidden_channels, 1),
                *(TemporalBlock(hidden_channels, d, dropout) for d in (1, 2, 4)),
            )
            self.imu_encoder = None
            if airio_encoder:
                # AIRIO 的运动模型使用这两层加速度/角速度卷积；原方向分支需要额外姿态输入。
                self.imu_encoder = nn.Sequential(
                    nn.Conv1d(6, 32, 7, stride=3, padding=3), nn.BatchNorm1d(32), nn.GELU(),
                    nn.Conv1d(32, 64, 7, stride=3, padding=3), nn.BatchNorm1d(64), nn.GELU(),
                )
            fusion_dim = hidden_channels + latent_dim + (64 if airio_encoder else 0)
            self.head = nn.Sequential(nn.Linear(fusion_dim, hidden_channels), nn.GELU(),
                                      nn.Linear(hidden_channels, 19))

        def load_airio_backbone(self, checkpoint):
            """从带旋转输入的 AIRIO 模型严格载入实际使用的惯性编码器。"""
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state_dict"]
            prefix = "feature_encoder.net."
            weights = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
            self.imu_encoder.load_state_dict(weights, strict=True)
            return sorted(prefix + key for key in weights)

        def train(self, mode=True):
            super().train(mode)
            # 短窗在第二层卷积后可能只有一个时间步，沿用预训练归一化统计。
            if self.imu_encoder is not None:
                for layer in self.imu_encoder:
                    if isinstance(layer, nn.BatchNorm1d):
                        layer.eval()
            return self

        def forward(self, features, policy_latent=None):
            inputs = features.transpose(1, 2)
            encoded = [self.tcn(inputs)[:, :, -1]]
            if self.imu_encoder is not None:
                encoded.append(self.imu_encoder(inputs[:, :6]).mean(-1))
            if self.latent_dim:
                encoded.append(policy_latent)
            vel, delta, logvar_vel, logvar_delta, slip = self.head(torch.cat(encoded, dim=-1)).split(
                (3, 6, 3, 6, 1), dim=-1)
            return {"vel_body": vel, "delta_body": delta, "logvar_vel": logvar_vel.clamp(-12, 8),
                    "logvar_delta": logvar_delta.clamp(-12, 8), "slip_logits": slip.squeeze(-1)}

    return HeteroscedasticProprioNet


def __getattr__(name):
    if name == "HeteroscedasticProprioNet":
        return _network_class()
    raise AttributeError(name)


def heteroscedastic_motion_loss(prediction, batch, calibration_weight=0.05, zupt_weight=0.5,
                                slip_weight=0.2):
    """计算两个连续量的高斯似然、标准化残差校准、静止速度及滑移损失。"""
    import torch
    from torch.nn import functional as F

    errors = torch.cat([prediction[key] - batch[key] for key in ("vel_body", "delta_body")], -1)
    logvar = torch.cat([prediction["logvar_vel"], prediction["logvar_delta"]], -1)
    scaled_squared = errors.square() * torch.exp(-logvar)
    nll = 0.5 * (scaled_squared + logvar + math.log(2 * math.pi)).mean()
    # 校准梯度仅更新方差，避免通过刻意增大均值误差来满足单位二阶矩。
    calibration = (errors.detach().square().mul(torch.exp(-logvar)).mean(0) - 1).abs().mean()
    stationary = batch["zupt"].reshape(-1)
    zupt = (prediction["vel_body"].square().sum(-1) * stationary).sum() / stationary.sum().clamp_min(1)
    slip = F.binary_cross_entropy_with_logits(prediction["slip_logits"], batch["slip"].reshape(-1))
    return nll + calibration_weight * calibration + zupt_weight * zupt + slip_weight * slip, nll
