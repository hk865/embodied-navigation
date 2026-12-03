"""在训练采集端复现冻结运动策略，按环境隔离历史和执行动作。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from embodied_navigation.project import project_root
from embodied_navigation.robot.unitree.robogauge.contract import (
    MODEL_SHA256, NATIVE_NAMES, OFFICIAL_NAMES, Q0, joint_indices,
)
from embodied_navigation.robot.unitree.robogauge.runtime import verify_model

from .contract import PolicyMixSpec
from .run_io import read_config, run_root


STUDENT_FILE = "student_model_4999_deterministic_jit.pt"
STUDENT_SHA256 = "c8326d1ce92d800ba66fd8d9f283f057e789583eac0d97909a6d9e252fbe512b"


POLICY_NAMES = ("robogauge_moe_cts", "deterministic_student", "noisy_moe_cts", "zupt")


def _inference(function):
    """实例调用时才加载推理框架，让纯数组工具也能导入本模块。"""
    @wraps(function)
    def run(*args, **kwargs):
        import torch

        with torch.inference_mode():
            return function(*args, **kwargs)
    return run


class BatchMoeCtsPolicy:
    """保留导出网络，按导出的特征分块方式更新每个环境的十帧历史。"""

    def __init__(self, batch_size, device, policy_path=None):
        import torch

        if batch_size < 1:
            raise ValueError("并行策略至少需要一个环境")
        if torch.device(device).type == "cuda":
            # 固定采集器的全精度计算，单环境的分组卷积对 TF32 舍入尤其敏感。
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.path = verify_model(policy_path or run_root().parents[1] / "runtime_assets/models/robogauge_policy.pt")
        self.model = torch.jit.load(str(self.path), map_location=device).eval()
        self.history = self.model.obs_history.new_zeros(batch_size, self.model.num_actor_obs)
        # 导出缓冲按特征分块，每块内部是由老到新的十帧。
        keep = []
        hist_offset = obs_offset = 0
        for width in self.model.feature_dims:
            end = hist_offset + width * self.model.history_len
            keep.extend(range(hist_offset + width, end))
            keep.extend(range(self.model.num_actor_obs + obs_offset,
                              self.model.num_actor_obs + obs_offset + width))
            hist_offset, obs_offset = end, obs_offset + width
        self.update_indices = torch.tensor(keep, device=device)

    @_inference
    def reset(self, env_ids):
        self.history[env_ids] = 0

    @_inference
    def forward(self, obs, env_ids=None):
        """输入策略序的实测单帧，返回策略序原动作、编码器隐变量和专家权重。"""
        import torch

        rows = slice(None) if env_ids is None else env_ids
        history = torch.cat((self.history[rows], obs), dim=1).index_select(1, self.update_indices)
        self.history[rows] = history
        actor_obs = self.model.actor_obs_normalizer(history)
        latent, gates = self.model.student_moe_encoder(actor_obs)
        single = self.model.single_obs_normalizer(obs)
        action = self.model.actor(torch.cat((latent, single), dim=1))
        return action, latent, gates

    __call__ = forward


@dataclass
class PolicyStep:
    """本步送往执行器的原动作、位置目标与可选的策略内部证据。"""

    action: torch.Tensor
    target_q: torch.Tensor
    latent: torch.Tensor
    latent_valid: torch.Tensor
    gates: torch.Tensor | None = None


class PolicyMixtureSampler:
    """按环境运行选定的冻结策略，复位时可切换策略与清空该环境历史。"""

    def __init__(self, num_envs, device, joint_names=NATIVE_NAMES, models_dir=None,
                 policy_path=None, mixture=None, action_std=None):
        import torch

        self.device = torch.device(device)
        if mixture is None or action_std is None:
            config = read_config(project_root() / "configs/localization_mapping/proprio_observer_train.json")
            if mixture is None:
                mixture = config["policy_mixture"]
            if action_std is None:
                action_std = config["noise"]["action_std"]
        self.action_std = action_std
        weights = (mixture if isinstance(mixture, PolicyMixSpec) else PolicyMixSpec(mixture)).weights
        weights = [weights.get(name, 0.) for name in POLICY_NAMES]
        self.probabilities = torch.tensor(weights, device=self.device)
        self.joint_names = tuple(joint_names)
        if models_dir is None:
            models_dir = Path(policy_path).parent if policy_path else run_root().parents[1] / "runtime_assets/models"
        directory = Path(models_dir)
        self.moe = BatchMoeCtsPolicy(
            num_envs, self.device, policy_path or directory / "robogauge_policy.pt"
        )
        self.student_path = directory / STUDENT_FILE
        self.student = None
        self.hidden = None
        official, inverse = joint_indices(self.joint_names)
        self.moe_order = torch.as_tensor(official, device=self.device)
        self.moe_inverse = torch.as_tensor(inverse, device=self.device)
        native = [self.joint_names.index(name) for name in NATIVE_NAMES]
        self.student_order = torch.tensor(native, device=self.device)
        self.student_inverse = torch.argsort(self.student_order)
        self.qdefault = torch.tensor(Q0[inverse], dtype=torch.float32, device=self.device)
        self.command_scale = self.qdefault.new_tensor([0.5, 1., 1.])
        self.last_action = self.qdefault.new_zeros(num_envs, 12)
        self.policy_ids = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.reset(torch.arange(num_envs, device=self.device))

    def _load_student(self):
        import torch

        with self.student_path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != STUDENT_SHA256:
            raise ValueError(f"Student model SHA256 mismatch: {actual}")
        self.student = torch.jit.load(str(self.student_path), map_location=self.device).eval()
        self.hidden = self.qdefault.new_zeros(
            self.student.num_layers, len(self.policy_ids), self.student.hidden_size
        )

    def sample_policy_ids(self, count, generator=None):
        """按冻结的采样比例为新回合抽取策略类别。"""
        import torch

        return torch.multinomial(self.probabilities, count, replacement=True, generator=generator)

    @_inference
    def reset(self, env_ids, policy_ids=None):
        """只对给定的环境重新开始一个独立回合。"""
        import torch

        if policy_ids is not None:
            policy_ids = torch.as_tensor(policy_ids, device=self.device)
            if torch.is_floating_point(policy_ids) or ((policy_ids < 0) | (policy_ids >= len(POLICY_NAMES))).any():
                raise ValueError("Unknown policy ID")
            self.policy_ids[env_ids] = policy_ids
        self.last_action[env_ids] = 0
        self.moe.reset(env_ids)
        self.noisy_rows = (self.policy_ids == 2).nonzero().flatten()
        self.student_rows = (self.policy_ids == 1).nonzero().flatten()
        if len(self.student_rows) and self.student is None:
            self._load_student()
        if self.hidden is not None:
            self.hidden[:, env_ids] = 0

    @_inference
    def step(self, ang_vel_b, gravity_b, command, q, qd, *, action_noise=None, generator=None):
        """各自按训练契约组帧，在策略推理之后添加执行扰动，记住实际动作。"""
        import torch

        command = command.masked_fill((self.policy_ids == 3)[:, None], 0.)
        delta_q = q - self.qdefault

        def observation(rows, order, gyro_scale, command_scale):
            return torch.cat((
                ang_vel_b[rows] * gyro_scale, gravity_b[rows], command[rows] * command_scale,
                delta_q[rows][:, order], qd[rows][:, order] * 0.05,
                self.last_action[rows][:, order],
            ), dim=1)

        # 学生回合也用真实执行历史通过同一编码器，保证各类轨迹的隐变量物理含义一致。
        raw, latent, gates = self.moe(observation(slice(None), self.moe_order, 0.25, self.command_scale))
        action = raw[:, self.moe_inverse].clamp(-100., 100.)
        rows = self.student_rows
        if len(rows):
            obs = observation(rows, self.student_order, 0.2, 1.)
            raw, hidden = self.student(obs, self.hidden[:, rows])
            self.hidden[:, rows] = hidden
            action[rows] = raw[:, self.student_inverse]
        if len(self.noisy_rows):
            rows = self.noisy_rows
            if action_noise is None:
                noise = torch.randn((len(rows), 12), device=self.device, generator=generator) * self.action_std
            else:
                noise = action_noise[rows]
            action[rows] = (action[rows] + noise).clamp(-100., 100.)
        self.last_action.copy_(action)
        return PolicyStep(
            action,
            self.qdefault + 0.25 * action,
            latent,
            torch.ones_like(self.policy_ids, dtype=torch.bool),
            gates=gates,
        )

    def metadata(self):
        """记录实际权重、导出缓冲、单位和命名关节的顺序。"""
        import torch

        return {
            "policy_names": list(POLICY_NAMES), "probabilities": self.probabilities.tolist(),
            "noisy_action_std": self.action_std, "zupt_command": [0., 0., 0.],
            "cuda_tf32": {"cudnn": torch.backends.cudnn.allow_tf32,
                          "matmul": torch.backends.cuda.matmul.allow_tf32}, "device": str(self.device), "joint_names": list(self.joint_names),
            "policy_hz": 50, "action_scale": 0.25, "previous_action": "executed_unscaled",
            "observation_terms": ["ang_vel_b", "gravity_b", "command", "joint_pos_rel",
                                  "joint_vel", "previous_action"],
            "joint_velocity_scale": 0.05, "projected_gravity_norm": 1.,
            "robogauge": {
                "path": str(self.moe.path), "sha256": MODEL_SHA256, "policy_id": 0,
                "joint_names": list(OFFICIAL_NAMES), "normalizers": ["Identity", "Identity"],
                "history_frames": self.moe.model.history_len,
                "feature_dims": self.moe.model.feature_dims, "action_clip": 100.,
                "angular_velocity_scale": 0.25, "command_scale": [0.5, 1., 1.],
                "latent": "student_moe_encoder.L2Norm", "latent_dim": 32, "num_experts": 8,
            },
            "student": {
                "path": str(self.student_path), "sha256": STUDENT_SHA256, "policy_id": 1,
                "loaded": self.student is not None, "latent": "shadow_moe_encoder_executed_history",
                "joint_names": list(NATIVE_NAMES), "normalizer": "Identity",
                "hidden_size": 256, "num_layers": 1,
                "angular_velocity_scale": 0.2, "command_scale": [1., 1., 1.],
                "contract_source": "refactor/05-agents-rules:src/embodied_navigation/robot/unitree/policy/student.py:exact_student45",
            },
        }
