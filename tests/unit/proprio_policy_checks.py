"""冻结策略真实权重的单行原件对照、多环境复位及混合策略检查。"""

import importlib.util
import os
from pathlib import Path
import unittest

from embodied_navigation.project import project_root


class FrozenPolicyChecks(unittest.TestCase):
    """在带有部署权重的主机上用原始导出文件作独立基准。"""

    def test_frozen_policy_parity(self):
        root = project_root()
        model_dir = (Path(os.environ["PROJECT_DATA_ROOT"]) / "embodied-navigation/runtime_assets/models"
                     if "PROJECT_DATA_ROOT" in os.environ else root / "models")
        if not (model_dir / "robogauge_policy.pt").exists():
            self.skipTest("真实策略的数值对照需要项目数据盘的冻结权重")
        if importlib.util.find_spec("torch") is None:
            self.skipTest("真实策略数值对照需要 PyTorch")
        import torch

        from embodied_navigation.localization_mapping.proprio_observer.batch_policy import (
            BatchMoeCtsPolicy, PolicyMixtureSampler, STUDENT_FILE,
        )
        from embodied_navigation.robot.unitree.robogauge.contract import NATIVE_NAMES, observation

        device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = torch.Generator().manual_seed(405)
        path = model_dir / "robogauge_policy.pt"
        torch.set_num_threads(1)
        metrics = {}
        with torch.inference_mode():
            same_device = BatchMoeCtsPolicy(1, device, path)
            scripted = torch.jit.load(str(path), map_location=device).eval()
            scripted.reset()
            stress_rng = torch.Generator().manual_seed(13)
            peak = 0.
            for _ in range(40):
                obs = torch.randn(1, 45, generator=stress_rng).to(device)
                action, _, _ = same_device(obs)
                peak = max(peak, (action - scripted(obs)).abs().max().item())
            self.assertLess(peak, 1e-5)
            print(f"同设备单环境标准正态输入逐帧最大绝对误差 {peak:.3g}")
            for n in (1, 7):
                batch = BatchMoeCtsPolicy(n, device, path)
                refs = [torch.jit.load(str(path), map_location="cpu").eval() for _ in range(n)]
                for ref in refs:
                    ref.reset()
                peak = 0.
                for tick in range(25):
                    if tick == 12:
                        batch.reset([0])
                        refs[0].reset()
                    obs = torch.randn(n, 45, generator=rng) * 0.2
                    obs[:, 5] = -1
                    action, latent, gates = batch(obs.to(device))
                    for row, ref in enumerate(refs):
                        expected = ref(obs[row:row+1])
                        peak = max(peak, (action[row].cpu() - expected[0]).abs().max().item())
                        ref_latent, ref_gates = ref.student_moe_encoder(ref.obs_history)
                        torch.testing.assert_close(batch.history[row].cpu(), ref.obs_history[0],
                                                   atol=0., rtol=0.)
                        torch.testing.assert_close(latent[row].cpu(), ref_latent[0], atol=1e-5, rtol=0.)
                        torch.testing.assert_close(gates[row].cpu(), ref_gates[0], atol=1e-5, rtol=0.)
                self.assertLess(peak, 1e-5)
                metrics[n] = peak

            print(f"策略原件对照设备 {device}，批量动作最大绝对误差 {metrics}")
            if not (model_dir / STUDENT_FILE).exists():
                return
            names = tuple(reversed(NATIVE_NAMES))
            mix = PolicyMixtureSampler(4, device, names, models_dir=model_dir)
            ids = torch.arange(4, device=device)
            self.assertIsNone(mix.student)
            mix.reset(ids, ids)
            draws = mix.sample_policy_ids(20000, torch.Generator(device=device).manual_seed(42))
            proportions = draws.bincount(minlength=4) / len(draws)
            torch.testing.assert_close(proportions, mix.probabilities, atol=0.015, rtol=0.)
            student_ref = torch.jit.load(str(mix.student_path), map_location="cpu").eval()
            moe_refs = [torch.jit.load(str(path), map_location="cpu").eval() for _ in range(3)]
            for ref in moe_refs:
                ref.reset()
            hidden = torch.zeros(1, 1, 256)
            peak = 0.
            order = [names.index(name) for name in NATIVE_NAMES]
            for tick in range(13):
                if tick == 8:
                    mix.reset([1, 3])
                    hidden.zero_()
                    moe_refs[2].reset()
                gyro = torch.randn(4, 3, generator=rng) * 0.25
                gravity = torch.tensor([[0., 0., -1.]]).repeat(4, 1)
                cmd = torch.randn(4, 3, generator=rng) * 0.15
                q = mix.qdefault.cpu() + torch.randn(4, 12, generator=rng) * 0.1
                qd = torch.randn(4, 12, generator=rng)
                previous = mix.last_action.cpu().clone()
                noise = torch.full_like(q, 0.03125)
                out = mix.step(*(x.to(device) for x in (gyro, gravity, cmd, q, qd)),
                               action_noise=noise.to(device))
                self.assertEqual(out.latent_valid.tolist(), [True, True, True, True])
                torch.testing.assert_close(out.target_q, mix.qdefault + 0.25 * out.action)
                torch.testing.assert_close(out.action, mix.last_action)
                torch.testing.assert_close(out.latent.norm(dim=1), torch.ones(4, device=device))
                student_obs = torch.cat((gyro[1] * 0.2, gravity[1], cmd[1],
                                         (q[1] - mix.qdefault.cpu())[order], qd[1, order] * 0.05,
                                         previous[1, order]))
                expected, hidden = student_ref(student_obs[None], hidden)
                torch.testing.assert_close(out.action[1, order].cpu(), expected[0], atol=1e-5, rtol=0.)
                torch.testing.assert_close(mix.hidden[:, 1:2].cpu(), hidden, atol=1e-5, rtol=0.)
                for row, ref in zip((0, 2, 3), moe_refs):
                    state = torch.zeros(64)
                    state[4] = 1
                    state[11:14], state[14:26], state[26:38] = gyro[row], q[row], qd[row]
                    command = torch.zeros(3) if row == 3 else cmd[row]
                    obs, _ = observation(state, command, previous[row], canonical=names)
                    raw = ref(torch.from_numpy(obs)[None])[0].clamp(-100., 100.)
                    actual = out.action[row, mix.moe_order].cpu()
                    expected = (raw + noise[row]).clamp(-100., 100.) if row == 2 else raw
                    peak = max(peak, (actual - expected).abs().max().item())
            self.assertLess(peak, 1e-5)
            print(f"四类混合策略组帧最大绝对误差 {peak:.3g}")


if __name__ == "__main__":
    unittest.main()
