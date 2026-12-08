"""供观测器测试入口调用的轻量训练回归。"""

import unittest


def exercise_loss_descent(testcase: unittest.TestCase):
    """验证真实网络在固定的合成速度、增量和滑移标签上可反传并降低损失。"""
    import torch

    from embodied_navigation.localization_mapping.proprio_observer.model import (
        HeteroscedasticProprioNet, heteroscedastic_motion_loss,
    )

    testcase.addCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        features = torch.randn(16, 8, 49)
        stationary = (features[:, -1, 0] < 0).float()
        velocity = features[:, -1, 1:4] * (1 - stationary[:, None])
        batch = {"vel_body": velocity, "delta_body": 0.1 * features[:, -1, :6],
                 "zupt": stationary, "slip": (features[:, -1, 4] > 0).float()}
        latent = torch.randn(16, 4)
        model = HeteroscedasticProprioNet(hidden_channels=12, dropout=0, latent_dim=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        prediction = model(features, latent)
        for key, shape in {"vel_body": (16, 3), "delta_body": (16, 6), "logvar_vel": (16, 3),
                           "logvar_delta": (16, 6), "slip_logits": (16,)}.items():
            testcase.assertEqual(tuple(prediction[key].shape), shape)
        initial = float(heteroscedastic_motion_loss(prediction, batch)[0].detach())
        for _ in range(12):
            loss, _ = heteroscedastic_motion_loss(model(features, latent), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        final = float(heteroscedastic_motion_loss(model(features, latent), batch)[0].detach())
        testcase.assertLess(final, initial - 0.1)
        print(f"固定样本训练十二步：损失从 {initial:.6f} 降至 {final:.6f}")
