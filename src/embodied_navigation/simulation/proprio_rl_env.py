"""4096 并行纯 GPU Isaac Lab RL 环境与实机级物理主导观测器在线训练/评测引擎。"""

from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr

from embodied_navigation.localization_mapping.proprio_observer.batch_policy import BatchMoeCtsPolicy
from embodied_navigation.localization_mapping.proprio_observer.dataset import stratified_terrain_split
from embodied_navigation.localization_mapping.proprio_observer.fk_ekf_observer import (
    build_fk_ekf_observer,
    build_phys_features_torch,
    fk_ekf_loss,
)
from embodied_navigation.localization_mapping.proprio_observer.go2_kinematics import (
    FOOT_RADIUS,
    go2_leg_fk_velocity_np,
    go2_leg_fk_velocity_torch,
    go2hv_torque_torch,
)
from embodied_navigation.localization_mapping.proprio_observer.run_io import run_root
from embodied_navigation.localization_mapping.proprio_observer.trajectory_eval import (
    estimate_error_corr_time,
    evaluate_trajectory_metrics,
)
from embodied_navigation.localization_mapping.proprio_observer.v2_observer import (
    build_moe_features,
    reconstruct_projected_gravity,
)
from embodied_navigation.robot.unitree.robogauge.contract import (
    NATIVE_NAMES,
    OFFICIAL_NAMES,
    Q0,
    QDEFAULT,
    go2hv_torque,
    joint_indices,
)

from .proprio_scene import LEGS, _append_box_mesh


RL_TERRAIN_MIXTURE = {
    "flat": 0.12,
    "rough": 0.12,
    "high_friction_rough": 0.10,
    "slope": 0.10,
    "stairs": 0.10,
    "steep_stairs": 0.12,
    "slippery_low_friction": 0.14,
    "blocked_wall": 0.10,
    "push_disturbance": 0.10,
}


def _rl_terrain_profile(kind, rng, half_w=2.8):
    """生成适用于 4096 紧凑网格瓦片的沿行进方向地形截面。"""
    if kind == "stairs":
        x = [-half_w, 0.28]
        h = [0.0, 0.0]
        height = rng.uniform(0.04, 0.085)
        for i, level in enumerate([1, 2, 3, 2, 1, 0]):
            x.extend([x[-1], min(half_w - 0.1, 0.28 + (i + 1) * 0.28)])
            h.extend([level * height] * 2)
        return np.r_[x, half_w], np.r_[h, 0.0]
    if kind == "steep_stairs":
        x = [-half_w, 0.25]
        h = [0.0, 0.0]
        height = rng.uniform(0.09, 0.145)
        for i, level in enumerate([1, 2, 3, 4, 3, 2, 1, 0]):
            x.extend([x[-1], min(half_w - 0.1, 0.25 + (i + 1) * 0.27)])
            h.extend([level * height] * 2)
        return np.r_[x, half_w], np.r_[h, 0.0]
    if kind == "rough":
        x = np.linspace(-half_w, half_w, 29)
        heights = rng.uniform(-0.035, 0.035, len(x))
        return x, heights - heights[len(x) // 2]
    if kind == "high_friction_rough":
        x = np.linspace(-half_w, half_w, 29)
        heights = rng.uniform(-0.06, 0.06, len(x))
        return x, heights - heights[len(x) // 2]
    if kind == "blocked_wall":
        return np.array([-half_w, half_w]), np.array([0.0, 0.0])
    x = np.array([-half_w, half_w])
    return x, x * (rng.uniform(-0.20, 0.20) if kind == "slope" else 0.0)


def build_tiled_curriculum_terrain(stage, origins, terrains, rng, half_w=2.8):
    """将全部并行环境按四种连续跨度物理摩擦材质合并为静态碰撞网格，适配 4096 并发。"""
    from pxr import PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt

    material_params = {
        "Ice": (0.05, 0.03),
        "WetSlip": (0.20, 0.14),
        "HighGrip": (1.80, 1.60),
        "Ground": (0.85, 0.70),
    }
    slip_flip = 0
    groups = []
    for kind in terrains:
        if kind == "slippery_low_friction":
            groups.append("Ice" if (slip_flip % 2 == 0) else "WetSlip")
            slip_flip += 1
        elif kind == "high_friction_rough":
            groups.append("HighGrip")
        else:
            groups.append("Ground")

    for name, (static_mu, dynamic_mu) in material_params.items():
        vertices, triangles = [], []
        for idx, ((ox, oy, oz), kind) in enumerate(zip(origins, terrains)):
            if groups[idx] != name:
                continue
            x, h = _rl_terrain_profile(kind, rng, half_w=half_w)
            base = len(vertices)
            for xi, zi in zip(x, h):
                vertices.extend([(ox + xi, oy - half_w, oz + zi), (ox + xi, oy + half_w, oz + zi)])
            for j in range(base, len(vertices) - 2, 2):
                triangles.extend([(j, j + 2, j + 1), (j + 2, j + 3, j + 1)])
            if kind == "blocked_wall":
                _append_box_mesh(vertices, triangles, ox + 0.50, ox + 0.70, oy - half_w, oy + half_w, oz, oz + 0.65)
                _append_box_mesh(vertices, triangles, ox - 0.70, ox - 0.50, oy - half_w, oy + half_w, oz, oz + 0.65)
        if not vertices:
            continue
        mesh = UsdGeom.Mesh.Define(stage, "/World/" + name)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32)))
        mesh.CreateFaceVertexIndicesAttr(np.asarray(triangles).ravel().tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        material = UsdShade.Material.Define(stage, "/World/" + name + "Material")
        props = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        props.CreateStaticFrictionAttr(static_mu)
        props.CreateDynamicFrictionAttr(dynamic_mu)
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("min")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")


class ProprioRlVectorEnv:
    """4096 并行纯 GPU 向量化 Isaac Lab Go2 仿真与实机级域随机化采集器。"""

    def __init__(self, num_envs=4096, eval_envs=256, seed=20261204, device="cuda:0"):
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ImuCfg
        from isaaclab.utils.configclass import configclass
        import torch

        self.num_envs = int(num_envs)
        self.eval_count = int(eval_envs)
        self.train_count = self.num_envs - self.eval_count
        if self.train_count <= 0:
            raise ValueError("训练环境数必须大于评估环境数")
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # 严格划分训练与评估环境地形配比，评估环境均匀覆盖全部九类地形且永不参与梯度更新
        terrain_names = sorted(RL_TERRAIN_MIXTURE.keys())
        probs = np.array([RL_TERRAIN_MIXTURE[k] for k in terrain_names], dtype=np.float64)
        probs /= probs.sum()
        train_terrains = self.rng.choice(terrain_names, size=self.train_count, p=probs).tolist()
        eval_terrains = [terrain_names[i % len(terrain_names)] for i in range(self.eval_count)]
        self.terrains = np.array(train_terrains + eval_terrains)
        self.is_push_env = torch.as_tensor(self.terrains == "push_disturbance", device=self.device)
        self.is_wall_env = torch.as_tensor(self.terrains == "blocked_wall", device=self.device)
        self.is_hard_disturb = torch.as_tensor(
            np.isin(self.terrains, ["steep_stairs", "rough", "high_friction_rough", "slippery_low_friction"]),
            device=self.device,
        )

        assets = run_root().parents[1] / "runtime_assets"
        asset = assets / "robot/go2_description/go2_description.usda"

        @configclass
        class Go2VectorCfg(InteractiveSceneCfg):
            robot = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(asset),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=4,
                        solver_velocity_iteration_count=1,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0, 0, 0.35), joint_pos=dict(zip(OFFICIAL_NAMES, Q0))
                ),
                actuators={
                    "legs": ImplicitActuatorCfg(
                        joint_names_expr=[".*"],
                        stiffness=0.0,
                        damping=0.0,
                        effort_limit_sim=23.4,
                        velocity_limit_sim=30.0,
                    )
                },
            )
            imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/base")

        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=device, dt=0.005))
        cfg = Go2VectorCfg(num_envs=self.num_envs, env_spacing=6.0, lazy_sensor_update=False, filter_collisions=False)
        self.scene = InteractiveScene(cfg)
        build_tiled_curriculum_terrain(
            sim_utils.get_current_stage(),
            self.scene.env_origins.cpu().numpy(),
            self.terrains,
            self.rng,
            half_w=2.8,
        )
        self.sim.reset()
        self.scene.update(0.005)
        self.robot = self.scene["robot"]
        self.data = self.robot.data
        self.imu_data = self.scene["imu"].data

        self.base_id = torch.tensor(self.robot.find_bodies("base")[0], device=self.device)
        # 实机机身额外负载随机化 (+0.0 ~ +3.5 kg)，模拟激光雷达、计算盒与外挂电池组并核验物理引擎读回
        self.mass_dr_verified = False
        self.mass_dr_stats = {}
        try:
            base_mass = self.data.default_mass.torch[:, self.base_id].clone()
            extra_mass = torch.rand((self.num_envs, 1), device=self.device, dtype=base_mass.dtype) * 3.5
            new_mass = base_mass + extra_mass
            env_ids_i32 = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
            body_ids_i32 = self.base_id.to(dtype=torch.int32)
            self.robot.set_masses(new_mass, body_ids=body_ids_i32, env_ids=env_ids_i32)
            try:
                readback = self.data.body_mass.torch[:, self.base_id]
                self.mass_dr_stats = {
                    "min_kg": round(float(readback.min()), 3),
                    "mean_kg": round(float(readback.mean()), 3),
                    "max_kg": round(float(readback.max()), 3),
                }
                self.mass_dr_verified = bool(float(readback.max() - readback.min()) > 0.5)
            except Exception:
                self.mass_dr_stats = {
                    "min_kg": round(float(new_mass.min()), 3),
                    "mean_kg": round(float(new_mass.mean()), 3),
                    "max_kg": round(float(new_mass.max()), 3),
                }
            self.mass_randomized = (round(float(new_mass.min()), 2), round(float(new_mass.max()), 2))
        except Exception as exc:
            self.mass_randomized = f"skipped:{exc!r}"

        self.joint_names = tuple(self.robot.joint_names)
        official, inverse = joint_indices(self.joint_names)
        native = [self.joint_names.index(name) for name in NATIVE_NAMES]
        self.moe_order = torch.as_tensor(official, device=self.device, dtype=torch.long)
        self.moe_inverse = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        self.native = torch.as_tensor(native, device=self.device, dtype=torch.long)
        self.qdefault_sim = torch.tensor(Q0[inverse], dtype=torch.float32, device=self.device)
        self.qdefault_native = torch.tensor(QDEFAULT, dtype=torch.float32, device=self.device)

        self.policy = BatchMoeCtsPolicy(
            self.num_envs, self.device, assets / "models/robogauge_policy.pt"
        )
        self.all_ids = torch.arange(self.num_envs, device=self.device)

        # 纯 GPU 运行状态及实机域随机化参数缓冲区
        self.cmd_scale = torch.tensor([0.5, 1.0, 1.0], device=self.device)
        self.last_action = torch.zeros((self.num_envs, 12), device=self.device)
        self.is_zupt = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.is_noisy = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.cmd = torch.zeros((self.num_envs, 3), device=self.device)

        self.kp = torch.full((self.num_envs, 12), 25.0, device=self.device)
        self.kd = torch.full((self.num_envs, 12), 0.5, device=self.device)
        self.strength = torch.ones((self.num_envs, 12), device=self.device)
        self.q_bias = torch.zeros((self.num_envs, 12), device=self.device)
        self.r_foot = torch.full((self.num_envs, 1), FOOT_RADIUS, device=self.device)
        self.accel_bias = torch.zeros((self.num_envs, 3), device=self.device)
        self.gyro_bias = torch.zeros((self.num_envs, 3), device=self.device)
        self.proj_g_drift = torch.zeros((self.num_envs, 3), device=self.device)
        self.delay_mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.prev_gates = torch.zeros((self.num_envs, 8), device=self.device)
        self.prev_obs_cache = {}

        self.active_push = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.ep_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.step_counter = 0

        self.reset_envs(self.all_ids, difficulty=0.25)

    def _sample_commands_gpu(self, ids, env_diff):
        """纯 GPU 向量化采样包含前进、倒退、自旋、斜移、急停及顶墙行进的多样化控制指令。"""
        import torch

        m = len(ids)
        if m == 0:
            return
        if torch.is_tensor(env_diff):
            diff_t = env_diff.to(device=self.device, dtype=torch.float32)
        else:
            diff_t = torch.full((m,), float(env_diff), device=self.device, dtype=torch.float32)
        u = torch.rand(m, device=self.device)
        cmds = torch.zeros((m, 3), device=self.device)

        # 默认分布：45% 前进、20% 倒退、20% 原地高速旋转/侧移、15% 急停
        fwd = u < 0.45
        bwd = (u >= 0.45) & (u < 0.65)
        spin = (u >= 0.65) & (u < 0.85)
        if fwd.any():
            k = int(fwd.sum())
            cmds[fwd, 0] = 0.25 + torch.rand(k, device=self.device) * (0.55 + 0.45 * diff_t[fwd])
            cmds[fwd, 1] = (torch.rand(k, device=self.device) * 2 - 1) * 0.18
            cmds[fwd, 2] = (torch.rand(k, device=self.device) * 2 - 1) * 0.50
        if bwd.any():
            k = int(bwd.sum())
            cmds[bwd, 0] = -(0.18 + torch.rand(k, device=self.device) * (0.35 + 0.40 * diff_t[bwd]))
            cmds[bwd, 1] = (torch.rand(k, device=self.device) * 2 - 1) * 0.12
            cmds[bwd, 2] = (torch.rand(k, device=self.device) * 2 - 1) * 0.35
        if spin.any():
            k = int(spin.sum())
            cmds[spin, 0] = (torch.rand(k, device=self.device) * 2 - 1) * 0.25
            cmds[spin, 1] = (torch.rand(k, device=self.device) * 2 - 1) * 0.25
            signs = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
            cmds[spin, 2] = signs * (0.60 + torch.rand(k, device=self.device) * (0.50 + 0.60 * diff_t[spin]))

        # 顶墙地形优先前/后顶墙，确保高频受阻停滞
        wall_sub = self.is_wall_env[ids]
        if wall_sub.any():
            kw = int(wall_sub.sum())
            uw = torch.rand(kw, device=self.device)
            wcmd = torch.zeros((kw, 3), device=self.device)
            wf = uw < 0.75
            wb = (uw >= 0.75) & (uw < 0.90)
            if wf.any():
                wcmd[wf, 0] = 0.35 + torch.rand(int(wf.sum()), device=self.device) * 0.55
            if wb.any():
                wcmd[wb, 0] = -(0.35 + torch.rand(int(wb.sum()), device=self.device) * 0.35)
            cmds[wall_sub] = wcmd

        zupt_sub = self.is_zupt[ids]
        cmds[zupt_sub] = 0.0
        self.cmd[ids] = cmds

    def reset_envs(self, ids, difficulty=0.5):
        """纯 GPU 批量复位指定环境子集，重新抽取域随机化物理参数。"""
        import torch

        m = len(ids)
        if m == 0:
            return
        self.robot.permanent_wrench_composer.reset(ids)
        pose = self.data.default_root_pose.torch[ids].clone()
        pose[:, :3] += self.scene.env_origins[ids]
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=self.data.default_root_vel.torch[ids], env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=self.data.default_joint_pos.torch[ids], env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=self.data.default_joint_vel.torch[ids], env_ids=ids)
        self.scene.reset(ids)
        self.policy.reset(ids)

        self.last_action[ids] = 0.0
        self.prev_gates[ids] = 0.0
        self.active_push[ids] = 0
        self.ep_steps[ids] = 0

        # 策略混合：15% ZUPT 站立，20% 带动作扰动，65% 干净 MoE-CTS
        u_pol = torch.rand(m, device=self.device)
        self.is_zupt[ids] = u_pol < 0.15
        self.is_noisy[ids] = (u_pol >= 0.15) & (u_pol < 0.35)
        self._sample_commands_gpu(ids, difficulty)

        # 实机级物理及传感器域随机化
        self.kp[ids] = 22.0 + torch.rand((m, 12), device=self.device) * 6.0
        self.kd[ids] = 0.40 + torch.rand((m, 12), device=self.device) * 0.20
        self.strength[ids] = 0.85 + torch.rand((m, 12), device=self.device) * 0.30
        self.q_bias[ids] = (torch.rand((m, 12), device=self.device) * 2.0 - 1.0) * 0.015
        self.r_foot[ids] = FOOT_RADIUS + (torch.rand((m, 1), device=self.device) * 2.0 - 1.0) * 0.006
        self.accel_bias[ids] = (torch.rand((m, 3), device=self.device) * 2.0 - 1.0) * 0.20
        self.gyro_bias[ids] = (torch.rand((m, 3), device=self.device) * 2.0 - 1.0) * 0.035
        self.proj_g_drift[ids] = 0.0
        self.delay_mask[ids] = torch.rand(m, device=self.device) < 0.35

        # 清空上一帧观测缓存，防止跨回合污染 1 帧通信延迟
        for buf in self.prev_obs_cache.values():
            buf[ids] = 0.0

    def collect_chunk(self, chunk_len=64, difficulty=0.7, eval_difficulty=None):
        """纯 GPU 原地仿真推进 chunk_len 个 50Hz 控制步（零 CPU 拷贝与零磁盘 I/O）。"""
        import torch

        n = self.num_envs
        env_diff = torch.full((n,), float(difficulty), device=self.device, dtype=torch.float32)
        if eval_difficulty is not None:
            env_diff[self.train_count :] = float(eval_difficulty)

        buf_phys = torch.empty((n, chunk_len, 78), device=self.device, dtype=torch.float32)
        buf_moe = torch.empty((n, chunk_len, 42), device=self.device, dtype=torch.float32)
        buf_acc = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_gyro = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_pg = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_vleg = torch.empty((n, chunk_len, 4, 3), device=self.device, dtype=torch.float32)
        buf_vgt = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_pos = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_quat = torch.empty((n, chunk_len, 4), device=self.device, dtype=torch.float32)
        buf_obs_vgt = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_obs_pos = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_obs_quat = torch.empty((n, chunk_len, 4), device=self.device, dtype=torch.float32)
        buf_obs_ba = torch.empty((n, chunk_len, 3), device=self.device, dtype=torch.float32)
        buf_reset = torch.empty((n, chunk_len), device=self.device, dtype=torch.bool)
        buf_valid = torch.empty((n, chunk_len), device=self.device, dtype=torch.bool)

        def _quat_xyzw_to_rot_wb(q_xyzw):
            qx, qy, qz, qw = q_xyzw.unbind(dim=-1)
            r0 = torch.stack([1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)], dim=-1)
            r1 = torch.stack([2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)], dim=-1)
            r2 = torch.stack([2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)], dim=-1)
            return torch.stack([r0, r1, r2], dim=-2)

        pending_reset = self.ep_steps == 0
        for t in range(chunk_len):
            self.step_counter += 1
            self.ep_steps += 1
            reset_now = pending_reset
            buf_reset[:, t] = reset_now

            # 每 96 步随机重采变指令；强制保持停下切原地转与急停切换
            change_ids = torch.nonzero((self.ep_steps % 96 == 0) & (~reset_now), as_tuple=False).flatten()
            if len(change_ids):
                self._sample_commands_gpu(change_ids, env_diff[change_ids])

            # 策略观测（来自真实物理传感）
            q_sim = self.data.joint_pos.torch
            qd_sim = self.data.joint_vel.torch
            pg_true = self.data.projected_gravity_b.torch
            gyro_true = self.imu_data.ang_vel_b.torch

            obs_pol = torch.cat(
                (
                    gyro_true * 0.25,
                    pg_true,
                    self.cmd * self.cmd_scale,
                    (q_sim - self.qdefault_sim)[:, self.moe_order],
                    qd_sim[:, self.moe_order] * 0.05,
                    self.last_action[:, self.moe_order],
                ),
                dim=1,
            )
            with torch.inference_mode():
                raw_act, latent, gates = self.policy(obs_pol)
            action = raw_act[:, self.moe_inverse].clamp(-100.0, 100.0)
            if self.is_noisy.any():
                noise = torch.randn((int(self.is_noisy.sum()), 12), device=self.device) * 0.08
                action[self.is_noisy] = (action[self.is_noisy] + noise).clamp(-100.0, 100.0)
            self.last_action.copy_(action)
            target_q_sim = self.qdefault_sim + 0.25 * action

            # 外力强推课程（纯 GPU 向量化）
            wrench = self.robot.permanent_wrench_composer
            if self.step_counter % 48 == 20:
                do_push = self.is_push_env | (
                    (env_diff >= 0.35) & self.is_hard_disturb & (torch.rand(n, device=self.device) < 0.40)
                )
                push_ids = torch.nonzero(do_push, as_tuple=False).flatten()
                if len(push_ids):
                    m = len(push_ids)
                    d_push = env_diff[push_ids]
                    force = torch.zeros((n, 1, 3), device=self.device)
                    torque = torch.zeros((n, 1, 3), device=self.device)
                    mag = torch.where(
                        self.is_push_env[push_ids],
                        65.0 + torch.rand(m, device=self.device) * (125.0 * d_push),
                        40.0 + torch.rand(m, device=self.device) * (60.0 * d_push),
                    )
                    ang = torch.rand(m, device=self.device) * (2.0 * np.pi)
                    force[push_ids, 0, 0] = mag * torch.cos(ang)
                    force[push_ids, 0, 1] = mag * torch.sin(ang)
                    tmag = torch.where(
                        self.is_push_env[push_ids],
                        12.0 + torch.rand(m, device=self.device) * (35.0 * d_push),
                        torch.zeros(m, device=self.device),
                    )
                    torque[push_ids, 0, 0] = tmag * torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
                    torque[push_ids, 0, 1] = 0.6 * tmag * torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
                    wrench.reset(push_ids)
                    wrench.add_forces_and_torques_index(forces=force, torques=torque, body_ids=self.base_id)
                    self.active_push[push_ids] = 7
            running = self.active_push > 0
            if running.any():
                self.active_push[running] -= 1
                exp_ids = torch.nonzero(running & (self.active_push == 0), as_tuple=False).flatten()
                if len(exp_ids):
                    wrench.reset(exp_ids)

            # 200 Hz 物理步进：按子步真实姿态预积分比力并在子步内注入 200 Hz 传感白噪声
            self.accel_bias.add_(torch.randn_like(self.accel_bias) * 0.002).clamp_(-0.30, 0.30)
            self.gyro_bias.add_(torch.randn_like(self.gyro_bias) * 0.0005).clamp_(-0.06, 0.06)
            self.proj_g_drift.mul_(0.95).add_(torch.randn_like(self.proj_g_drift) * 0.008)

            acc_w_sum = torch.zeros((n, 3), device=self.device)
            gyro_sum = torch.zeros((n, 3), device=self.device)
            gyro_inst_noise = torch.zeros((n, 3), device=self.device)
            for _sub in range(4):
                torque = go2hv_torque_torch(
                    target_q_sim,
                    self.data.joint_pos.torch,
                    self.data.joint_vel.torch,
                    kp=self.kp,
                    kd=self.kd,
                    strength_scale=self.strength,
                )
                self.robot.set_joint_effort_target_index(target=torque)
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(0.005)
                r_sub_wb = _quat_xyzw_to_rot_wb(self.data.root_link_quat_w.torch)
                acc_sub = self.imu_data.lin_acc_b.torch + self.accel_bias + torch.randn((n, 3), device=self.device) * 0.16
                acc_w_sum.add_(torch.bmm(r_sub_wb, acc_sub.unsqueeze(-1)).squeeze(-1))
                g_sub_noise = torch.randn((n, 3), device=self.device) * 0.036
                gyro_sum.add_(self.imu_data.ang_vel_b.torch + self.gyro_bias + g_sub_noise)
                if _sub == 3:
                    gyro_inst_noise = torch.randn((n, 3), device=self.device) * 0.018

            r_end_wb = _quat_xyzw_to_rot_wb(self.data.root_link_quat_w.torch)
            # 将世界系预积分平均比力旋回末帧机体系，确保翻滚/俯仰时不产生虚假平动加速度
            acc_obs = torch.bmm(r_end_wb.transpose(-1, -2), (acc_w_sum * 0.25).unsqueeze(-1)).squeeze(-1)
            gyro_obs = gyro_sum * 0.25
            # 末帧瞬时角速度专门匹配末帧关节 q/qd，供 FK 与位置特征使用
            gyro_fk_obs = self.imu_data.ang_vel_b.torch + self.gyro_bias + gyro_inst_noise

            pg_obs = self.data.projected_gravity_b.torch + self.proj_g_drift
            pg_obs = pg_obs / pg_obs.norm(dim=-1, keepdim=True).clamp(min=1e-6)

            q_native_obs = self.data.joint_pos.torch[:, self.native] + self.q_bias[:, self.native] + torch.randn((n, 12), device=self.device) * 0.006
            qd_native_obs = self.data.joint_vel.torch[:, self.native] + torch.randn((n, 12), device=self.device) * 0.12
            act_native = action[:, self.native]

            cur_vgt = self.data.root_link_lin_vel_b.torch
            cur_pos = self.data.root_link_pos_w.torch
            cur_quat = self.data.root_link_quat_w.torch[:, [3, 0, 1, 2]]
            cur_ba = self.accel_bias.clone()

            # 对约 35% 环境施加 1 帧 (20ms) 通信延迟，同时保存观测采样时刻真值以避免错帧旋转与双消费
            cur_obs = {
                "acc": acc_obs,
                "gyro": gyro_obs,
                "gyro_fk": gyro_fk_obs,
                "pg": pg_obs,
                "q": q_native_obs,
                "qd": qd_native_obs,
                "obs_vgt": cur_vgt,
                "obs_pos": cur_pos,
                "obs_quat": cur_quat,
                "obs_ba": cur_ba,
            }
            if not self.prev_obs_cache:
                self.prev_obs_cache = {k: v.clone() for k, v in cur_obs.items()}
            dmask = self.delay_mask & (~reset_now)
            if dmask.any():
                acc_used = torch.where(dmask[:, None], self.prev_obs_cache["acc"], cur_obs["acc"])
                gyro_used = torch.where(dmask[:, None], self.prev_obs_cache["gyro"], cur_obs["gyro"])
                gyro_fk_used = torch.where(dmask[:, None], self.prev_obs_cache["gyro_fk"], cur_obs["gyro_fk"])
                pg_used = torch.where(dmask[:, None], self.prev_obs_cache["pg"], cur_obs["pg"])
                q_used = torch.where(dmask[:, None], self.prev_obs_cache["q"], cur_obs["q"])
                qd_used = torch.where(dmask[:, None], self.prev_obs_cache["qd"], cur_obs["qd"])
                obs_vgt_used = torch.where(dmask[:, None], self.prev_obs_cache["obs_vgt"], cur_obs["obs_vgt"])
                obs_pos_used = torch.where(dmask[:, None], self.prev_obs_cache["obs_pos"], cur_obs["obs_pos"])
                obs_quat_used = torch.where(dmask[:, None], self.prev_obs_cache["obs_quat"], cur_obs["obs_quat"])
                obs_ba_used = torch.where(dmask[:, None], self.prev_obs_cache["obs_ba"], cur_obs["obs_ba"])
            else:
                acc_used, gyro_used, gyro_fk_used, pg_used, q_used, qd_used = (
                    cur_obs["acc"],
                    cur_obs["gyro"],
                    cur_obs["gyro_fk"],
                    cur_obs["pg"],
                    cur_obs["q"],
                    cur_obs["qd"],
                )
                obs_vgt_used, obs_pos_used, obs_quat_used, obs_ba_used = (
                    cur_obs["obs_vgt"],
                    cur_obs["obs_pos"],
                    cur_obs["obs_quat"],
                    cur_obs["obs_ba"],
                )
            for k, v in cur_obs.items():
                self.prev_obs_cache[k].copy_(v)

            # 实机部署侧只知标称半径 FOOT_RADIUS=0.022，用与关节同时刻的瞬时陀螺仪计算精确解析 FK
            p_foot, v_leg = go2_leg_fk_velocity_torch(q_used, qd_used, gyro_fk_used, pg_used, r_foot=FOOT_RADIUS)
            target_q_native = self.qdefault_native + 0.25 * act_native
            tau_proxy = go2hv_torque_torch(target_q_native, q_used, qd_used) / 23.4
            phys_feat = build_phys_features_torch(
                acc_used,
                gyro_fk_used,
                pg_used,
                q_used - self.qdefault_native,
                qd_used,
                tau_proxy,
                self.cmd,
                p_foot,
                v_leg,
            )

            clipped_g = gates.clamp(min=1e-8, max=1.0)
            entropy = -(clipped_g * torch.log(clipped_g)).sum(dim=-1, keepdim=True)
            g_delta = torch.where(
                reset_now[:, None],
                torch.zeros((n, 1), device=self.device),
                (gates - self.prev_gates).abs().sum(dim=-1, keepdim=True),
            )
            self.prev_gates.copy_(gates)
            moe_feat = torch.cat([latent, gates, entropy, g_delta], dim=-1)

            v_gt = cur_vgt
            disp = cur_pos - self.scene.env_origins
            fell = (self.data.projected_gravity_b.torch[:, 2] > -0.45) | (disp[:, 2] < -0.60)
            outside = disp[:, :2].abs().amax(dim=1) > 2.45
            horizon_done = self.ep_steps >= 512
            done = fell | outside | horizon_done

            buf_phys[:, t] = phys_feat
            buf_moe[:, t] = moe_feat
            buf_acc[:, t] = acc_used
            buf_gyro[:, t] = gyro_used
            buf_pg[:, t] = pg_used
            buf_vleg[:, t] = v_leg
            buf_vgt[:, t] = v_gt
            buf_pos[:, t] = cur_pos
            buf_quat[:, t] = cur_quat
            buf_obs_vgt[:, t] = obs_vgt_used
            buf_obs_pos[:, t] = obs_pos_used
            buf_obs_quat[:, t] = obs_quat_used
            buf_obs_ba[:, t] = obs_ba_used
            # 有效训练掩码：跳过刚复位第 1 帧及已倾覆无效终止后重置帧
            buf_valid[:, t] = (~reset_now) & torch.isfinite(v_gt).all(dim=-1)

            if done.any():
                done_ids = torch.nonzero(done, as_tuple=False).flatten()
                self.reset_envs(done_ids, difficulty=env_diff[done_ids])
            pending_reset = done

        return {
            "phys": buf_phys,
            "moe": buf_moe,
            "acc": buf_acc,
            "gyro": buf_gyro,
            "pg": buf_pg,
            "v_leg": buf_vleg,
            "v_gt": buf_vgt,
            "pos_world": buf_pos,
            "quat_wxyz": buf_quat,
            "obs_v_gt": buf_obs_vgt,
            "obs_pos_world": buf_obs_pos,
            "obs_quat_wxyz": buf_obs_quat,
            "obs_accel_bias": buf_obs_ba,
            "reset": buf_reset,
            "valid": buf_valid,
        }


def _split_continuous_episodes(vel_pred, vel_gt, var_vel, pos_gt, quat_wxyz, reset_mask, terrains, min_len=24):
    """按复位掩码将多环境长序列切分为独立无中断轨迹列表，供 ATE 与协方差偏差评测使用。"""
    episodes = []
    num_envs, seq_len, _ = vel_pred.shape
    for i in range(num_envs):
        r_idx = np.flatnonzero(reset_mask[i])
        cuts = sorted(set([0] + r_idx.tolist() + [seq_len]))
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a >= min_len:
                episodes.append({
                    "vel_pred": vel_pred[i, a:b],
                    "vel_gt": vel_gt[i, a:b],
                    "var_vel": var_vel[i, a:b],
                    "pos_gt": pos_gt[i, a:b],
                    "quat_wxyz": quat_wxyz[i, a:b],
                    "terrain": str(terrains[i]),
                })
    return episodes


def _summarize_eval(err_arr, var_arr, terrain_arr):
    """统计总体与各地形 RMSE、MAE、NEES、95%覆盖率及错误-方差秩相关。"""
    def _stats(e, v):
        if len(e) == 0:
            return {"frames": 0}
        err_n = np.linalg.norm(e, axis=-1)
        pstd = np.sqrt(np.maximum(v, 1e-8))
        std_n = np.sqrt(np.sum(np.maximum(v, 1e-8), axis=-1))
        nees = np.sum((e ** 2) / np.maximum(v, 1e-8), axis=-1)
        rho = 0.0
        if len(err_n) >= 10 and np.std(err_n) > 1e-7 and np.std(std_n) > 1e-7:
            c = spearmanr(err_n, std_n).statistic
            if np.isfinite(c):
                rho = float(c)
        return {
            "frames": int(len(e)),
            "vel_rmse": round(float(np.sqrt(np.mean(np.sum(e ** 2, axis=-1)))), 5),
            "vel_mae": round(float(np.mean(np.abs(e))), 5),
            "nees_3d": round(float(np.mean(nees)), 4),
            "cov_95": round(float(np.mean(nees <= 7.8147)), 4),
            "mean_std": round(float(np.mean(pstd)), 5),
            "spearman_err_std": round(rho, 4),
        }

    per_t = {}
    for t in sorted(set(terrain_arr.tolist())):
        m = terrain_arr == t
        per_t[t] = _stats(err_arr[m], var_arr[m])
    flat_std = per_t.get("flat", {}).get("mean_std", 1.0)
    hard_stds = [
        per_t[t]["mean_std"]
        for t in ("slippery_low_friction", "steep_stairs", "blocked_wall", "push_disturbance")
        if t in per_t and per_t[t]["frames"] > 0
    ]
    return {
        "overall": _stats(err_arr, var_arr),
        "per_terrain": per_t,
        "hard_over_flat_std": round(float(np.mean(hard_stds)) / max(flat_std, 1e-6), 4) if hard_stds else 1.0,
    }


def evaluate_offline_v2_dataset(observer, dataset_dir, device="cuda:0", use_moe=True):
    """在 V2 离线验证集（53 条未见轨迹）上执行整条轨迹递推评测，保证跨代 100% 同口径对比。"""
    import torch

    root = Path(dataset_dir)
    records = []
    for path in sorted(root.glob("*/episode.json")):
        if path.parent.name.startswith(".partial-"):
            continue
        meta = json.loads(path.read_text())
        if meta["frames"] >= 40:
            records.append(meta)
    _, val_ids = stratified_terrain_split(records, 0.2, 20261204)
    rec_map = {r["episode_id"]: r for r in records}

    observer.eval()
    all_err, all_var, all_ter, episodes = [], [], [], []
    qdef_np = QDEFAULT.astype(np.float32)

    with torch.no_grad():
        for eid in val_ids:
            ep_dir = root / eid
            feat = np.load(ep_dir / "features.npy")
            v_gt = np.load(ep_dir / "vel_body.npy")
            pos_gt = np.load(ep_dir / "pos_world.npy")
            quat_wxyz = np.load(ep_dir / "quat_wxyz.npy")
            pg_path = ep_dir / "projected_gravity.npy"
            if pg_path.is_file():
                pg = np.load(pg_path)
            else:
                pg = reconstruct_projected_gravity(quat_wxyz)

            acc = feat[:, 0:3]
            gyro = feat[:, 3:6]
            q = feat[:, 6:18]
            qd = feat[:, 18:30]
            act = feat[:, 30:42]
            cmd = feat[:, 42:45]

            p_foot, v_leg = go2_leg_fk_velocity_np(q, qd, gyro, pg)
            tq = qdef_np + 0.25 * act
            _, _, _, tau_est = go2hv_torque(tq, q, qd)
            tau_proxy = (tau_est / 23.4).astype("f4")

            if use_moe and (ep_dir / "policy_latent.npy").is_file() and (ep_dir / "policy_gates.npy").is_file():
                moe_np = build_moe_features(
                    np.load(ep_dir / "policy_latent.npy"), np.load(ep_dir / "policy_gates.npy")
                )
            else:
                moe_np = np.zeros((len(feat), 42), dtype="f4")

            acc_t = torch.as_tensor(acc, device=device).unsqueeze(0)
            gyro_t = torch.as_tensor(gyro, device=device).unsqueeze(0)
            pg_t = torch.as_tensor(pg, device=device).unsqueeze(0)
            q_t = torch.as_tensor(q, device=device).unsqueeze(0)
            qd_t = torch.as_tensor(qd, device=device).unsqueeze(0)
            tau_t = torch.as_tensor(tau_proxy, device=device).unsqueeze(0)
            cmd_t = torch.as_tensor(cmd, device=device).unsqueeze(0)
            pf_t = torch.as_tensor(p_foot, device=device).unsqueeze(0)
            vl_t = torch.as_tensor(v_leg, device=device).unsqueeze(0)
            moe_t = torch.as_tensor(moe_np, device=device).unsqueeze(0)
            qd_off = torch.as_tensor(qdef_np, device=device).view(1, 1, 12)

            phys = build_phys_features_torch(acc_t, gyro_t, pg_t, q_t - qd_off, qd_t, tau_t, cmd_t, pf_t, vl_t)
            out = observer(phys, acc_t, gyro_t, pg_t, vl_t, moe=moe_t)

            burn = 4
            v_pred = out["vel_body"][0].cpu().numpy()
            var = out["var_vel"][0].cpu().numpy()
            err = v_pred[burn:] - v_gt[burn:]
            all_err.append(err)
            all_var.append(var[burn:])
            all_ter.append(np.full(len(err), rec_map[eid]["terrain"]))
            episodes.append({
                "vel_pred": v_pred,
                "vel_gt": v_gt,
                "var_vel": var,
                "pos_gt": pos_gt,
                "quat_wxyz": quat_wxyz,
                "terrain": rec_map[eid]["terrain"],
            })

    summary = _summarize_eval(
        np.concatenate(all_err, axis=0),
        np.concatenate(all_var, axis=0),
        np.concatenate(all_ter, axis=0),
    )
    summary["trajectory_eval"] = evaluate_trajectory_metrics(episodes, dt=0.02)
    return summary


def benchmark_cpu_inference_latency(observer, steps=2000):
    """测量在单核 CPU 下执行真实一步 Go2 FK + GRU + EKF 的平均推理延迟（毫秒/步）。"""
    import copy
    import torch

    cpu_obs = copy.deepcopy(observer).to("cpu").eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        acc = torch.randn(1, 3)
        gyro = torch.randn(1, 3)
        pg = torch.tensor([[0.0, 0.0, -1.0]])
        q = torch.zeros(1, 12)
        qd = torch.zeros(1, 12)
        tau = torch.zeros(1, 12)
        cmd = torch.tensor([[0.5, 0.0, 0.0]])
        moe = torch.randn(1, 42)
        state = cpu_obs.init_state(1, device=torch.device("cpu"))
        with torch.inference_mode():
            for _ in range(50):
                pf, vl = go2_leg_fk_velocity_torch(q, qd, gyro, pg)
                phys = build_phys_features_torch(acc, gyro, pg, q, qd, tau, cmd, pf, vl)
                out = cpu_obs.step_one(phys, acc, gyro, pg, vl, state, moe_t=moe)
                state = out["next_state"]
            t0 = time.perf_counter()
            for _ in range(steps):
                pf, vl = go2_leg_fk_velocity_torch(q, qd, gyro, pg)
                phys = build_phys_features_torch(acc, gyro, pg, q, qd, tau, cmd, pf, vl)
                out = cpu_obs.step_one(phys, acc, gyro, pg, vl, state, moe_t=moe)
                state = out["next_state"]
            dt = time.perf_counter() - t0
        ms = 1000.0 * dt / steps
        return {"cpu_1thread_ms_per_step": round(ms, 4), "max_hz": round(1000.0 / max(ms, 1e-6), 1)}
    finally:
        torch.set_num_threads(prev_threads)


def run_online_rl_training(
    output_dir,
    *,
    num_envs=4096,
    eval_envs=256,
    num_iters=100,
    chunk_len=64,
    batch_envs=512,
    lr=1.5e-3,
    weight_decay=1e-4,
    beta_nll=0.5,
    leg_aux_weight=0.25,
    zupt_aux_weight=0.05,
    use_moe=True,
    moe_dropout=0.15,
    eval_difficulty=0.75,
    eval_offline_dataset=None,
    seed=20261204,
):
    """在 4096 并行 RL 环境中在线流式训练物理主导观测器，并运行轨迹 ATE 与协方差偏差评测。"""
    from isaaclab.app import AppLauncher
    import torch

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher(headless=True, device="cuda:0")
    exit_code = 0
    try:
        device = "cuda:0"
        env = ProprioRlVectorEnv(num_envs=num_envs, eval_envs=eval_envs, seed=seed, device=device)
        train_n = env.train_count
        observer = build_fk_ekf_observer(use_moe=use_moe, moe_dropout=moe_dropout).to(device)
        optimizer = torch.optim.AdamW(observer.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(num_iters, 1))

        # 使用前 3 个 chunk 锁定物理及 MoE 归一化统计，绝不在循环中间漂移
        for _ in range(3):
            chunk = env.collect_chunk(chunk_len=chunk_len, difficulty=0.45, eval_difficulty=eval_difficulty)
            observer.update_running_stats(chunk["phys"][:train_n], chunk["moe"][:train_n])

        tr_state = observer.init_state(train_n, device=torch.device(device))
        eval_state = observer.init_state(eval_envs, device=torch.device(device))
        eval_ter = env.terrains[train_n:]

        history = []
        eval_buf_err, eval_buf_var, eval_buf_ter = [], [], []
        best_eval_rmse = float("inf")
        best_path = out / "best_v3.pt"
        total_frames = 0
        t_start = time.time()
        ramp_iters = max(1, int(round(0.6 * num_iters)))

        for it in range(1, num_iters + 1):
            if it <= ramp_iters:
                difficulty = 0.25 + 0.75 * ((it - 1) / max(ramp_iters - 1, 1))
            else:
                difficulty = 0.70 + 0.30 * (0.5 + 0.5 * float(np.sin((it - ramp_iters) * 0.7)))
            t_col = time.time()
            chunk = env.collect_chunk(chunk_len=chunk_len, difficulty=difficulty, eval_difficulty=eval_difficulty)
            dt_col = time.time() - t_col
            frames_now = train_n * chunk_len
            total_frames += frames_now

            # 训练集切块与小批量截断 BPTT，在线连续传递隐状态（仅在 done 步清零）
            perm = torch.randperm(train_n, device=device)
            observer.train()
            losses, hubers, nlls = [], [], []
            next_h1 = torch.empty_like(tr_state[0])
            next_h2 = torch.empty_like(tr_state[1])
            next_v = torch.empty_like(tr_state[2])
            next_p = torch.empty_like(tr_state[3])

            for start in range(0, train_n, batch_envs):
                idx = perm[start : start + batch_envs]
                sub_state = tuple(s[idx].detach() for s in tr_state)
                out_tr = observer(
                    chunk["phys"][idx],
                    chunk["acc"][idx],
                    chunk["gyro"][idx],
                    chunk["pg"][idx],
                    chunk["v_leg"][idx],
                    moe=chunk["moe"][idx] if use_moe else None,
                    state=sub_state,
                    reset_mask=chunk["reset"][idx],
                )
                loss, info = fk_ekf_loss(
                    out_tr,
                    chunk["v_leg"][idx],
                    chunk["v_gt"][idx],
                    valid_mask=chunk["valid"][idx],
                    beta_nll=beta_nll,
                    leg_aux_weight=leg_aux_weight,
                    zupt_aux_weight=zupt_aux_weight,
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(observer.parameters(), 1.0)
                optimizer.step()

                losses.append(float(loss.detach()))
                hubers.append(info["huber"])
                nlls.append(info["nll"])
                nh1, nh2, nv, np_mat = out_tr["next_state"]
                next_h1[idx] = nh1.detach()
                next_h2[idx] = nh2.detach()
                next_v[idx] = nv.detach()
                next_p[idx] = np_mat.detach()

            tr_state = (next_h1, next_h2, next_v, next_p)
            scheduler.step()

            # 同步更新完全隔离的 256 eval_envs 连续状态（绝不接触任何梯度）
            observer.eval()
            with torch.no_grad():
                out_ev = observer(
                    chunk["phys"][train_n:],
                    chunk["acc"][train_n:],
                    chunk["gyro"][train_n:],
                    chunk["pg"][train_n:],
                    chunk["v_leg"][train_n:],
                    moe=chunk["moe"][train_n:] if use_moe else None,
                    state=eval_state,
                    reset_mask=chunk["reset"][train_n:],
                )
                eval_state = tuple(s.detach() for s in out_ev["next_state"])
                mask_ev = chunk["valid"][train_n:].cpu().numpy()
                err_ev = (out_ev["vel_body"] - chunk["v_gt"][train_n:]).cpu().numpy()
                var_ev = out_ev["var_vel"].cpu().numpy()
                ter_ev = np.broadcast_to(eval_ter[:, None], mask_ev.shape)
                eval_buf_err.append(err_ev[mask_ev])
                eval_buf_var.append(var_ev[mask_ev])
                eval_buf_ter.append(ter_ev[mask_ev])
                if len(eval_buf_err) > 4:
                    eval_buf_err.pop(0)
                    eval_buf_var.pop(0)
                    eval_buf_ter.pop(0)

            rec = {
                "iter": it,
                "total_frames": total_frames,
                "difficulty": round(difficulty, 3),
                "fps_all_envs": round((num_envs * chunk_len) / max(dt_col, 1e-4), 1),
                "train_loss": round(float(np.mean(losses)), 5),
                "train_huber": round(float(np.mean(hubers)), 5),
                "train_nll": round(float(np.mean(nlls)), 5),
            }
            if it % 10 == 0 or it == num_iters:
                ev_res = _summarize_eval(
                    np.concatenate(eval_buf_err, axis=0),
                    np.concatenate(eval_buf_var, axis=0),
                    np.concatenate(eval_buf_ter, axis=0),
                )
                rec["eval_overall"] = ev_res["overall"]
                rec["hard_over_flat_std"] = ev_res["hard_over_flat_std"]
                if ev_res["overall"]["vel_rmse"] < best_eval_rmse:
                    best_eval_rmse = ev_res["overall"]["vel_rmse"]
                    torch.save(observer.state_dict(), best_path)
                print(
                    f"[Iter {it:3d}/{num_iters}] frames={total_frames:,} ({rec['fps_all_envs']:.0f} ctrl/s) "
                    f"tr_hub={rec['train_huber']:.5f} tr_nll={rec['train_nll']:.3f} | "
                    f"eval_rmse={ev_res['overall']['vel_rmse']:.5f} nees={ev_res['overall']['nees_3d']:.3f} "
                    f"cov95={ev_res['overall']['cov_95']:.3f} rho={ev_res['overall']['spearman_err_std']:.3f}",
                    flush=True,
                )
            history.append(rec)

        observer.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        observer.eval()

        # 使用最优权重在恒定 eval_difficulty 下连续跑 4 个 chunk（256步=5.12s 长轨迹）做轨迹级校准与评测
        seq_vp, seq_vg, seq_vv, seq_pos, seq_quat, seq_rst, seq_vld = [], [], [], [], [], [], []
        fresh_state = observer.init_state(eval_envs, device=torch.device(device))
        with torch.no_grad():
            for _ in range(4):
                ch = env.collect_chunk(chunk_len=chunk_len, difficulty=eval_difficulty, eval_difficulty=eval_difficulty)
                out_f = observer(
                    ch["phys"][train_n:],
                    ch["acc"][train_n:],
                    ch["gyro"][train_n:],
                    ch["pg"][train_n:],
                    ch["v_leg"][train_n:],
                    moe=ch["moe"][train_n:] if use_moe else None,
                    state=fresh_state,
                    reset_mask=ch["reset"][train_n:],
                )
                fresh_state = tuple(s.detach() for s in out_f["next_state"])
                seq_vp.append(out_f["vel_body"].cpu().numpy())
                seq_vg.append(ch["v_gt"][train_n:].cpu().numpy())
                seq_vv.append(out_f["var_vel"].cpu().numpy())
                seq_pos.append(ch["pos_world"][train_n:].cpu().numpy())
                seq_quat.append(ch["quat_wxyz"][train_n:].cpu().numpy())
                seq_rst.append(ch["reset"][train_n:].cpu().numpy())
                seq_vld.append(ch["valid"][train_n:].cpu().numpy())

        cat_vp = np.concatenate(seq_vp, axis=1)
        cat_vg = np.concatenate(seq_vg, axis=1)
        cat_vv = np.concatenate(seq_vv, axis=1)
        cat_pos = np.concatenate(seq_pos, axis=1)
        cat_quat = np.concatenate(seq_quat, axis=1)
        cat_rst = np.concatenate(seq_rst, axis=1)
        cat_vld = np.concatenate(seq_vld, axis=1)

        half = max(1, eval_envs // 2)
        cal_eps = _split_continuous_episodes(
            cat_vp[:half], cat_vg[:half], cat_vv[:half], cat_pos[:half], cat_quat[:half], cat_rst[:half], eval_ter[:half]
        )
        test_eps = _split_continuous_episodes(
            cat_vp[half:], cat_vg[half:], cat_vv[half:], cat_pos[half:], cat_quat[half:], cat_rst[half:], eval_ter[half:]
        )

        cal_e_arr = (cat_vp[:half] - cat_vg[:half])[cat_vld[:half]]
        cal_v_arr = cat_vv[:half][cat_vld[:half]]
        raw_nees = float(np.mean(np.sum((cal_e_arr ** 2) / np.maximum(cal_v_arr, 1e-8), axis=-1)))
        temp_scale = float(np.clip(np.sqrt(max(raw_nees, 1e-4) / 3.0), 0.3, 3.0))
        observer.set_cov_temp(temp_scale)
        torch.save(observer.state_dict(), best_path)

        scale_sq = temp_scale ** 2
        for ep in test_eps:
            ep["var_vel"] = ep["var_vel"] * scale_sq
        corr_info = estimate_error_corr_time([ep["vel_pred"][4:] - ep["vel_gt"][4:] for ep in cal_eps], dt=0.02)

        test_err_flat = (cat_vp[half:] - cat_vg[half:])[cat_vld[half:]]
        test_var_flat = (cat_vv[half:] * scale_sq)[cat_vld[half:]]
        test_ter_flat = np.broadcast_to(eval_ter[half:, None], cat_vld[half:].shape)[cat_vld[half:]]
        online_eval = _summarize_eval(test_err_flat, test_var_flat, test_ter_flat)
        trajectory_eval_online = evaluate_trajectory_metrics(test_eps, dt=0.02, corr_time_s=corr_info["corr_time_s"])

        offline_eval = (
            evaluate_offline_v2_dataset(observer, eval_offline_dataset, device=device, use_moe=use_moe)
            if eval_offline_dataset
            else None
        )
        cpu_latency = benchmark_cpu_inference_latency(observer)
        free_b, tot_b = torch.cuda.mem_get_info()

        report = {
            "num_envs": num_envs,
            "train_envs": train_n,
            "eval_envs": eval_envs,
            "use_moe": use_moe,
            "total_train_frames": total_frames,
            "elapsed_sec": round(time.time() - t_start, 2),
            "mass_randomized_kg": env.mass_randomized,
            "free_vram_mb": round(free_b / 1e6, 1),
            "eval_difficulty": eval_difficulty,
            "cal_raw_nees": round(raw_nees, 4),
            "temp_scale": round(temp_scale, 5),
            "corr_info_cal": corr_info,
            "cpu_latency": cpu_latency,
            "online_eval": online_eval,
            "trajectory_eval_online": trajectory_eval_online,
            "offline_v2_val_eval": offline_eval,
            "checkpoint": str(best_path),
        }
        (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n")
        (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return report
    except BaseException:
        import traceback

        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        launcher.app.close(exit_code=exit_code)
