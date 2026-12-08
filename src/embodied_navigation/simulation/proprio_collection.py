"""以 50 Hz 策略和 200 Hz 物理采集 Isaac Lab 本体观测器训练轨迹。"""

from collections import Counter
import traceback

import numpy as np

from embodied_navigation.localization_mapping.proprio_observer.dataset import write_episode
from embodied_navigation.localization_mapping.proprio_observer.run_io import new_run, run_root, write_manifest
from embodied_navigation.robot.unitree.robogauge.contract import NATIVE_NAMES, go2hv_torque
from .proprio_scene import LEGS, create_scene


def allocate(weights, size, rng, remainder=None):
    """采用随机打散的最大余数分配，使小批量也尽量覆盖给定配比。"""
    names = list(weights)
    quota = np.array(list(weights.values())) * size
    if remainder is None and size < np.count_nonzero(quota):
        return rng.choice(names, size=size, replace=False, p=quota / size)
    if remainder is not None:
        quota += remainder
    counts = np.zeros(len(names), dtype=int)
    for _ in range(size):
        counts[np.argmax(quota - counts)] += 1
    if remainder is not None:
        remainder[:] = quota - counts
    return rng.permutation(np.repeat(names, counts))


def contact_state(scene, foot_ids, offset):
    """由接触点到足端球形碰撞体的距离识别触地，用接触处刚体速度计算滑移。"""
    import torch
    from isaaclab.utils.math import quat_apply

    data = scene["robot"].data
    pos = data.body_link_pos_w.torch[:, foot_ids]
    center = pos + quat_apply(data.body_link_quat_w.torch[:, foot_ids], offset.expand_as(pos))
    points = torch.cat([scene[leg].data.contact_pos_w.torch for leg in LEGS], dim=1)
    force = torch.cat([scene[leg].data.force_matrix_w.torch for leg in LEGS], dim=1)
    selected = force.norm(dim=-1).argmax(dim=2)[:, :, None, None].expand(-1, -1, 1, 3)
    point = points.gather(2, selected).squeeze(2)
    near_ball = (point - center).norm(dim=-1) < 0.034
    contact = near_ball & (force.norm(dim=-1).amax(dim=2) > 1.0)
    angular = data.body_link_ang_vel_w.torch[:, foot_ids]
    velocity = data.body_link_lin_vel_w.torch[:, foot_ids] + torch.cross(angular, point - pos, dim=-1)
    slip = (contact & (velocity[:, :, :2].norm(dim=-1) > 0.15)).any(dim=1)
    return contact, slip


def reset(scene, policy, ids, modes):
    """重置指定子集环境的机器人姿态、关节状态、外力与策略缓存。"""
    robot = scene["robot"]
    data = robot.data
    robot.permanent_wrench_composer.reset(ids)
    pose = data.default_root_pose.torch[ids].clone()
    pose[:, :3] += scene.env_origins[ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)
    robot.write_joint_position_to_sim_index(position=data.default_joint_pos.torch[ids], env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=data.default_joint_vel.torch[ids], env_ids=ids)
    scene.reset(ids)
    policy.reset(ids, modes)


def _sample_curriculum_commands(rng, count, terrains, mode_ids, difficulty, device):
    """按课程难度采样包含前进、倒退、原地高速旋转、急停及顶墙行进的多样化指令。"""
    import torch

    cmds = np.zeros((count, 3), dtype=np.float32)
    kinds = rng.random(count)
    for i in range(count):
        if int(mode_ids[i]) == 3:
            continue
        if terrains[i] == "blocked_wall":
            p = float(kinds[i])
            if p < 0.75:
                cmds[i] = [rng.uniform(0.35, 0.90), rng.uniform(-0.08, 0.08), rng.uniform(-0.15, 0.15)]
            elif p < 0.90:
                cmds[i] = [rng.uniform(-0.70, -0.35), rng.uniform(-0.08, 0.08), rng.uniform(-0.15, 0.15)]
            continue
        p = float(kinds[i])
        if p < 0.45:
            cmds[i] = [rng.uniform(0.25, 0.75 + 0.45 * difficulty),
                       rng.uniform(-0.15, 0.15), rng.uniform(-0.45, 0.45)]
        elif p < 0.65:
            cmds[i] = [rng.uniform(-(0.25 + 0.45 * difficulty), -0.15),
                       rng.uniform(-0.12, 0.12), rng.uniform(-0.35, 0.35)]
        elif p < 0.85:
            sign = float(rng.choice([-1.0, 1.0]))
            cmds[i] = [rng.uniform(-0.15, 0.25), rng.uniform(-0.20, 0.20),
                       sign * rng.uniform(0.60, 1.0 + 0.60 * difficulty)]
    return torch.as_tensor(cmds, device=device, dtype=torch.float32)


def _sample_curriculum_wrench(rng, terrains, difficulty, device):
    """生成多方向强外力推搡与滚转俯仰力矩，覆盖极难平衡恢复与真实倾覆。"""
    import torch

    n = len(terrains)
    force = np.zeros((n, 1, 3), dtype=np.float32)
    torque = np.zeros((n, 1, 3), dtype=np.float32)
    active_mask = np.zeros(n, dtype=bool)
    disturbed_terrains = {"steep_stairs", "rough", "high_friction_rough", "slippery_low_friction"}
    for i, terrain in enumerate(terrains):
        if terrain == "push_disturbance":
            mag = rng.uniform(75.0, 75.0 + 115.0 * difficulty)
            angle = rng.uniform(0.0, 2.0 * np.pi)
            force[i, 0, 0] = mag * np.cos(angle)
            force[i, 0, 1] = mag * np.sin(angle)
            torque_mag = rng.uniform(15.0, 15.0 + 35.0 * difficulty)
            torque[i, 0, 0] = torque_mag * rng.choice([-1.0, 1.0])
            torque[i, 0, 1] = 0.6 * torque_mag * rng.choice([-1.0, 1.0])
            active_mask[i] = True
        elif difficulty >= 0.35 and terrain in disturbed_terrains and rng.random() < 0.45:
            mag = rng.uniform(45.0, 45.0 + 65.0 * difficulty)
            angle = rng.uniform(0.0, 2.0 * np.pi)
            force[i, 0, 0] = mag * np.cos(angle)
            force[i, 0, 1] = mag * np.sin(angle)
            active_mask[i] = True
    return (
        torch.as_tensor(force, device=device),
        torch.as_tensor(torque, device=device),
        torch.as_tensor(active_mask, device=device, dtype=torch.bool),
    )


def record(directory, config, policy_path, device):
    """运行多环境物理步进并以 50 Hz 记录传感器、策略隐变量及失败状态标签。"""
    import torch
    from embodied_navigation.localization_mapping.proprio_observer.batch_policy import POLICY_NAMES, PolicyMixtureSampler

    n, steps = config["num_envs"], config["steps_per_env"]
    rng = np.random.default_rng(config["seed"])
    torch.manual_seed(config["seed"])
    terrains = allocate(config["terrain_mixture"], n, rng)
    assets = run_root().parents[1] / "runtime_assets"
    asset = assets / "robot/go2_description/go2_description.usda"
    sim, scene = create_scene(asset, terrains, rng, device)
    robot = scene["robot"]
    data = robot.data
    policy = PolicyMixtureSampler(n, device, robot.joint_names, assets / "models", policy_path,
                                  mixture=config["policy_mixture"], action_std=config["noise"]["action_std"])
    native = [robot.joint_names.index(name) for name in NATIVE_NAMES]
    foot_ids, _ = robot.find_bodies([leg + "_calf" for leg in LEGS], preserve_order=True)
    offset = torch.tensor([-0.002, 0., -0.213], device=device)
    all_ids = torch.arange(n, device=device)
    pushes = torch.as_tensor(terrains == "push_disturbance", device=device)
    base_id = torch.tensor(robot.find_bodies("base")[0], device=device)
    noise = config["noise"]
    curriculum = config.get("curriculum", {})
    use_curriculum = bool(curriculum.get("enabled", False))
    cmd_interval = int(curriculum.get("command_change_interval", 96))
    push_interval = int(curriculum.get("push_interval", 48))
    push_duration = int(curriculum.get("push_duration", 7))
    use_bias_rw = bool(curriculum.get("imu_bias_rw", False))
    scene.update(0.005)
    acceleration = scene["imu"].data
    totals, episode_summary = Counter(), []
    remainder = np.zeros(len(config["policy_mixture"]))
    accel_bias = torch.zeros((n, 3), device=device, dtype=torch.float32)
    gyro_bias = torch.zeros((n, 3), device=device, dtype=torch.float32)

    def _reset_biases(env_ids_tensor):
        if not use_bias_rw or len(env_ids_tensor) == 0:
            return
        accel_bias[env_ids_tensor] = (torch.rand((len(env_ids_tensor), 3), device=device) * 2.0 - 1.0) * 0.12
        gyro_bias[env_ids_tensor] = (torch.rand((len(env_ids_tensor), 3), device=device) * 2.0 - 1.0) * 0.025

    for first in range(0, steps, 256):
        difficulty = 0.25 + 0.75 * (first / max(1, steps - 256)) if use_curriculum else 0.5
        modes = allocate(config["policy_mixture"], n, rng, remainder)
        mode_ids = torch.tensor([POLICY_NAMES.index(x) for x in modes], device=device)
        reset(scene, policy, all_ids, mode_ids)
        _reset_biases(all_ids)
        active_push = torch.zeros(n, device=device, dtype=torch.long)
        starts = np.zeros(n, dtype=int)
        if use_curriculum:
            cmd = _sample_curriculum_commands(rng, n, terrains, mode_ids.cpu().numpy(), difficulty, device)
        else:
            cmd = torch.as_tensor(rng.uniform([0.25, -0.12, -0.35], [0.85, 0.12, 0.35], size=(n, 3)),
                                  device=device, dtype=torch.float32)
            cmd[mode_ids == 3] = 0
        buffer = {}
        length = min(256, steps - first)
        for t in range(length):
            if use_curriculum and t > 0 and t % cmd_interval == 0:
                cmd = _sample_curriculum_commands(rng, n, terrains, mode_ids.cpu().numpy(), difficulty, device)
            action = policy.step(acceleration.ang_vel_b.torch, data.projected_gravity_b.torch, cmd,
                                 data.joint_pos.torch, data.joint_vel.torch,
                                 action_noise=torch.randn_like(data.joint_pos.torch) * noise["action_std"])
            wrench = robot.permanent_wrench_composer
            if use_curriculum:
                if t % push_interval == 20:
                    force, torque, pushed = _sample_curriculum_wrench(rng, terrains, difficulty, device)
                    pushed_ids = torch.nonzero(pushed, as_tuple=False).flatten()
                    if len(pushed_ids):
                        wrench.reset(pushed_ids)
                        wrench.add_forces_and_torques_index(forces=force, torques=torque, body_ids=base_id)
                        active_push[pushed_ids] = push_duration
                running_push = active_push > 0
                if running_push.any():
                    active_push[running_push] -= 1
                    expired_ids = torch.nonzero(running_push & (active_push == 0), as_tuple=False).flatten()
                    if len(expired_ids):
                        wrench.reset(expired_ids)
            elif t % 64 in (24, 29):
                wrench.reset()
                if t % 64 == 24:
                    force = torch.zeros((n, 1, 3), device=device)
                    force[:, 0, 1] = pushes * rng.choice([-40., 40.])
                    wrench.add_forces_and_torques_index(forces=force, body_ids=base_id)
            for _ in range(4):
                _, _, _, torque = go2hv_torque(action.target_q.cpu().numpy(), data.joint_pos.torch.cpu().numpy(),
                                              data.joint_vel.torch.cpu().numpy())
                robot.set_joint_effort_target_index(target=torch.as_tensor(torque, dtype=torch.float32, device=device))
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(0.005)
            contact, slip = contact_state(scene, foot_ids, offset)
            vel = data.root_link_lin_vel_b.torch
            gyro = acceleration.ang_vel_b.torch
            proj_g = data.projected_gravity_b.torch
            zupt = (
                (vel.norm(dim=1) < 0.05)
                & (data.root_link_ang_vel_b.torch.norm(dim=1) < 0.12)
                & (contact.sum(1) >= 2)
                & (cmd.norm(dim=1) < 0.15)
            )
            cmd_xy_norm = cmd[:, :2].norm(dim=1)
            vel_xy_norm = vel[:, :2].norm(dim=1)
            stalled = (cmd_xy_norm > 0.20) & (vel_xy_norm < torch.clamp(0.25 * cmd_xy_norm, min=0.10))
            displacement = data.root_link_pos_w.torch - scene.env_origins
            fall_tensor = (proj_g[:, 2] > -0.45) | (displacement[:, 2] < -0.65)
            unstable = (proj_g[:, 2] > -0.85) | (gyro.norm(dim=1) > 1.8) | fall_tensor
            if use_bias_rw:
                accel_bias.add_(torch.randn_like(accel_bias) * 0.002).clamp_(-0.25, 0.25)
                gyro_bias.add_(torch.randn_like(gyro_bias) * 0.0005).clamp_(-0.06, 0.06)
            measured = {"imu_accel": acceleration.lin_acc_b.torch + accel_bias,
                        "imu_gyro": gyro + gyro_bias,
                        "joint_pos": data.joint_pos.torch[:, native], "joint_vel": data.joint_vel.torch[:, native]}
            row = {key: val + torch.randn_like(val) * noise[key + "_std"] for key, val in measured.items()}
            row.update(action=action.action[:, native], command=cmd,
                       foot_contact=contact ^ (torch.rand(contact.shape, device=device) < noise["contact_flip_probability"]),
                       pos_world=data.root_link_pos_w.torch, quat_wxyz=data.root_link_quat_w.torch[:, [3, 0, 1, 2]],
                       vel_body=vel, slip=slip, zupt=zupt, stalled=stalled, unstable=unstable,
                       projected_gravity=proj_g, policy_latent=action.latent)
            if action.gates is not None:
                row["policy_gates"] = action.gates
            for key, val in row.items():
                batch = val.cpu().numpy()
                if key not in buffer:
                    buffer[key] = np.empty((length, *batch.shape), dtype=batch.dtype)
                buffer[key][t] = batch
            # 倾覆或接近独立地形边沿时结束该轨迹，下一帧属于新的复位状态。
            fall = fall_tensor.cpu().numpy()
            outside = (displacement[:, :2].abs().amax(1) > 3.5).cpu().numpy()
            ended = fall | outside
            finished = np.arange(n) if t + 1 == length else np.flatnonzero(ended)
            for env in finished:
                seq = slice(starts[env], t + 1)
                arrays = {key: value[seq, env] for key, value in buffer.items()}
                ticks = first + np.arange(starts[env] + 1, t + 2)
                if fall[env]:
                    arrays["unstable"] = arrays["unstable"].copy()
                    arrays["unstable"][-min(12, len(ticks)):] = True
                episode_id = f"env-{env:05d}-step-{first+starts[env]:08d}"
                terrain, mode = str(terrains[env]), str(modes[env])
                write_episode(directory, episode_id, terrain, mode,
                              timestamp_ns=ticks.astype("i8") * 20_000_000, **arrays)
                counts = dict(samples=len(ticks), slip_samples=int(arrays["slip"].sum()),
                              zupt_samples=int(arrays["zupt"].sum()),
                              stalled_samples=int(arrays["stalled"].sum()),
                              unstable_samples=int(arrays["unstable"].sum()),
                              fall_episodes=int(bool(fall[env])))
                reason = "fall" if fall[env] else "boundary" if outside[env] else "horizon"
                episode_summary.append(dict(episode_id=episode_id, terrain=terrain, policy=mode,
                                            termination=reason, **counts))
                totals.update(counts)
                starts[env] = t + 1
            if len(finished) and t + 1 < length:
                ids = torch.as_tensor(finished, device=device)
                reset(scene, policy, ids, mode_ids[ids])
                _reset_biases(ids)
                active_push[ids] = 0
    metadata = policy.metadata()
    return dict(backend="isaaclab_physx", device=device, asset=str(asset), policy=metadata,
                physics_hz=200, sample_hz=50, sample_frame="base", time_base="simulation_elapsed_ns",
                imu_mount_xyz=[0, 0, 0], imu_gravity="specific_force", foot_order=list(LEGS),
                stored_joint_names=list(NATIVE_NAMES), actuator="Go2HV", episodes=len(episode_summary),
                world_frame="Z-up meters", pose="T_world_base, quaternion wxyz",
                velocity="root link origin expressed in base, m/s",
                sample_phase="action/latent/command at interval start; sensors and truth at interval end",
                contact="force > 1 N and contact point within 0.034 m of the foot sphere center",
                slip_label="contact point horizontal speed > 0.15 m/s on any loaded foot",
                zupt_label="base speed < 0.05 m/s, angular speed < 0.12 rad/s, at least two loaded feet",
                episode_summary=episode_summary, **totals)


def collect(config, output_dir, policy_path=None):
    """创建独立采集目录，分别记录运行开始、失败或成功。"""
    from isaaclab.app import AppLauncher

    if min(config["num_envs"], config["steps_per_env"]) < 1:
        raise ValueError("环境数与每环境步数必须为正")
    directory = new_run(output_dir)
    write_manifest(directory, config, status="running")
    launcher = None
    exit_code = 0
    try:
        launcher = AppLauncher(headless=True, device="cuda:0")
        result = record(directory, config, policy_path, "cuda:0")
        write_manifest(directory, config, status="complete", **result)
        print(f"采集完成，{result['episodes']} 条轨迹，{result['samples']} 帧，目录 {directory}", flush=True)
    except BaseException as error:
        exit_code = 1
        traceback.print_exc()
        write_manifest(directory, config, status="failed", error=repr(error))
        raise
    finally:
        if launcher is not None:
            launcher.app.close(exit_code=exit_code)
    return directory
