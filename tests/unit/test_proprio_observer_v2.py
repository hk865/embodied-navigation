"""验证 V2 本体观测器 CPU 导入边界、分层划分、严格因果性、单调异方差及三阶段训练闭环。"""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.proprio_observer.contract import CHANNELS, TerrainMixSpec
from embodied_navigation.localization_mapping.proprio_observer.dataset import (
    stratified_terrain_split,
    write_episode,
)
from embodied_navigation.localization_mapping.proprio_observer.v2_observer import (
    build_moe_features,
    build_stage_a_detector,
    build_v2_motion_observer,
    reconstruct_projected_gravity,
)
from embodied_navigation.localization_mapping.proprio_observer.v2_training import (
    augment_gravity_tilt,
    train_v2_pipeline,
)


def _write_synthetic_v2_dataset(root, num_episodes=8, frames=32):
    """构造含九维扩展通道与多地形分层的最小可训合成数据集。"""
    rng = np.random.default_rng(123)
    terrains = ["flat", "steep_stairs", "blocked_wall", "slippery_low_friction"]
    policies = ["robogauge_moe_cts", "noisy_moe_cts"]
    for idx in range(num_episodes):
        data = {key: rng.normal(0.0, 0.2, (frames, width)).astype("f4") for key, width in CHANNELS.items()}
        data["foot_contact"] = (rng.random((frames, 4)) > 0.4).astype("f4")
        vel = rng.normal(0.3, 0.15, (frames, 3)).astype("f4")
        zupt = np.zeros(frames, dtype="f4")
        slip = np.zeros(frames, dtype="f4")
        stalled = np.zeros(frames, dtype="f4")
        unstable = np.zeros(frames, dtype="f4")
        if idx % 2 == 0:
            zupt[:8] = 1.0
            vel[:8] = 0.0
            slip[12:18] = 1.0
            data["imu_accel"][:8] = [0.0, 0.0, 9.81]
        else:
            stalled[8:16] = 1.0
            vel[8:16] = 0.02
            unstable[18:26] = 1.0

        quat = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)).astype("f4")
        pos = np.cumsum(vel * 0.02, axis=0).astype("f4")
        proj_g = np.tile([0.0, 0.0, -1.0], (frames, 1)).astype("f4")
        latent = rng.normal(0.0, 1.0, (frames, 32)).astype("f4")
        gates = rng.dirichlet(np.ones(8), size=frames).astype("f4")

        write_episode(
            root,
            f"ep-{idx:03d}",
            terrains[idx % len(terrains)],
            policies[idx % len(policies)],
            timestamp_ns=np.arange(frames, dtype="i8") * 20_000_000,
            pos_world=pos,
            quat_wxyz=quat,
            vel_body=vel,
            slip=slip,
            zupt=zupt,
            policy_latent=latent,
            projected_gravity=proj_g,
            policy_gates=gates,
            stalled=stalled,
            unstable=unstable,
            **data,
        )


class ProprioObserverV2Checks(unittest.TestCase):
    """V2 架构、契约和训练验证套件。"""

    def test_v2_cpu_import_boundary(self):
        code = (
            "import sys; from embodied_navigation.localization_mapping.proprio_observer "
            "import v2_observer, v2_training; "
            "assert 'torch' not in sys.modules and 'isaaclab' not in sys.modules"
        )
        subprocess.run([sys.executable, "-B", "-c", code], check=True)

    def test_terrain_mix_and_stratified_split(self):
        weights = TerrainMixSpec({"flat": 1, "high_friction_rough": 1, "steep_stairs": 1, "blocked_wall": 1}).weights
        self.assertEqual(len(weights), 4)
        terrains = ["flat", "high_friction_rough", "steep_stairs", "blocked_wall", "slippery_low_friction"]
        records = [
            {"episode_id": f"e-{i}", "terrain": terrains[i % len(terrains)], "policy": "robogauge_moe_cts"}
            for i in range(20)
        ]
        train_ids, val_ids = stratified_terrain_split(records, 0.25, 42)
        self.assertTrue(set(train_ids).isdisjoint(val_ids))
        val_terrains = {r["terrain"] for r in records if r["episode_id"] in val_ids}
        self.assertEqual(val_terrains, set(terrains))

    def test_moe_features_and_gravity_fallback(self):
        latent = np.zeros((5, 32), dtype="f4")
        gates = np.full((5, 8), 0.125, dtype="f4")
        gates[2:] = np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype="f4")
        feat = build_moe_features(latent, gates)
        self.assertEqual(feat.shape, (5, 42))
        self.assertGreater(feat[0, 40], 2.0)  # 均匀门控高熵
        self.assertAlmostEqual(float(feat[2, 41]), 1.75, places=4)  # 门控 L1 跳变
        quat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype="f4")
        np.testing.assert_allclose(reconstruct_projected_gravity(quat), [[0.0, 0.0, -1.0]], atol=1e-6)

    def test_write_episode_v2_optional_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            frames = 10
            data = {key: np.zeros((frames, width), dtype="f4") for key, width in CHANNELS.items()}
            quat = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)).astype("f4")
            with self.assertRaises(ValueError):
                write_episode(
                    tmpdir,
                    "bad-g",
                    "flat",
                    "zupt",
                    timestamp_ns=np.arange(frames),
                    pos_world=np.zeros((frames, 3)),
                    quat_wxyz=quat,
                    vel_body=np.zeros((frames, 3)),
                    slip=np.zeros(frames),
                    zupt=np.zeros(frames),
                    projected_gravity=np.zeros((frames, 2)),
                    **data,
                )

    @unittest.skipUnless(find_spec("torch"), "当前解释器没有张量库")
    def test_v2_causal_invariance_and_monotonic_covariance(self):
        import torch

        torch.manual_seed(7)
        detector = build_stage_a_detector()
        observer = build_v2_motion_observer()
        detector.eval()
        observer.eval()

        sensor_a = torch.randn(2, 24, 52)
        moe_a = torch.randn(2, 24, 42)
        adiff_a = torch.rand(2, 24, 1)

        sensor_b = sensor_a.clone()
        moe_b = moe_a.clone()
        adiff_b = adiff_a.clone()
        # 剧烈扰动 t=14 之后的全部未来帧，验证 t<=13 的因果输出逐元素严格不变
        sensor_b[:, 14:] += 9.5
        moe_b[:, 14:] -= 7.2
        adiff_b[:, 14:] += 5.0

        with torch.no_grad():
            logits_a = detector(sensor_a, moe_a)
            logits_b = detector(sensor_b, moe_b)
            probs_a = torch.sigmoid(logits_a)
            probs_b = torch.sigmoid(logits_b)
            out_a = observer(sensor_a, moe_a, probs_a, action_diff=adiff_a)
            out_b = observer(sensor_b, moe_b, probs_b, action_diff=adiff_b)

        torch.testing.assert_close(logits_a[:, :14], logits_b[:, :14], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_a["vel_body"][:, :14], out_b["vel_body"][:, :14], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_a["logvar_vel"][:, :14], out_b["logvar_vel"][:, :14], atol=1e-5, rtol=1e-5)

        # 验证单调异方差：固定传感与编码特征，提升任意失败状态概率时方差严格单调膨胀
        probs_low = torch.zeros(1, 12, 4)
        with torch.no_grad():
            base_var = observer(sensor_a[:1, :12], moe_a[:1, :12], probs_low)["var_vel"]
            for fail_idx in (1, 2, 3):
                probs_high = probs_low.clone()
                probs_high[..., fail_idx] = 0.9
                high_var = observer(sensor_a[:1, :12], moe_a[:1, :12], probs_high)["var_vel"]
                self.assertTrue(bool((high_var > base_var).all()))

        tilted = augment_gravity_tilt(torch.tensor([[[0.0] * 49 + [0.0, 0.0, -1.0]] * 4]), max_deg=2.0)
        norms = tilted[0, :, 49:52].norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(find_spec("torch"), "当前解释器没有张量库")
    def test_v2_three_stage_training_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ds_dir = root / "dataset"
            out_dir = root / "train_out"
            _write_synthetic_v2_dataset(ds_dir, num_episodes=8, frames=28)
            report = train_v2_pipeline(
                ds_dir,
                out_dir,
                window_size=16,
                train_stride=4,
                eval_stride=4,
                batch_size=8,
                epochs_a=2,
                epochs_b=2,
                epochs_c=2,
                burn_in=2,
                device="cpu",
                seed=11,
            )
            self.assertTrue((out_dir / "best_v2.pt").is_file())
            self.assertTrue((out_dir / "history.json").is_file())
            self.assertTrue((out_dir / "metrics.json").is_file())
            history = json.loads((out_dir / "history.json").read_text())
            self.assertEqual(len(history["stage_a"]), 2)
            self.assertEqual(len(history["stage_b"]), 2)
            self.assertEqual(len(history["stage_c"]), 2)
            self.assertGreater(report["val_after_temp"]["overall"]["vel_rmse"], 0.0)
