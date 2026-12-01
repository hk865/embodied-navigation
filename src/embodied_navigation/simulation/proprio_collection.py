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
    robot = scene["robot"]
    data = robot.data
    pose = data.default_root_pose.torch[ids].clone()
    pose[:, :3] += scene.env_origins[ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)
    robot.write_joint_position_to_sim_index(position=data.default_joint_pos.torch[ids], env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=data.default_joint_vel.torch[ids], env_ids=ids)
    scene.reset(ids)
    policy.reset(ids, modes)


def record(directory, config, policy_path, device):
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
    scene.update(0.005)
    acceleration = scene["imu"].data
    totals, episode_summary = Counter(), []
    remainder = np.zeros(len(config["policy_mixture"]))
    for first in range(0, steps, 256):
        modes = allocate(config["policy_mixture"], n, rng, remainder)
        mode_ids = torch.tensor([POLICY_NAMES.index(x) for x in modes], device=device)
        reset(scene, policy, all_ids, mode_ids)
        starts = np.zeros(n, dtype=int)
        cmd = torch.as_tensor(rng.uniform([0.25, -0.12, -0.35], [0.85, 0.12, 0.35], size=(n, 3)),
                              device=device, dtype=torch.float32)
        cmd[mode_ids == 3] = 0
        buffer = {}
        length = min(256, steps - first)
        for t in range(length):
            action = policy.step(acceleration.ang_vel_b.torch, data.projected_gravity_b.torch, cmd,
                                 data.joint_pos.torch, data.joint_vel.torch,
                                 action_noise=torch.randn_like(data.joint_pos.torch) * noise["action_std"])
            wrench = robot.permanent_wrench_composer
            if t % 64 in (24, 29):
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
            zupt = (vel.norm(dim=1) < 0.05) & (data.root_link_ang_vel_b.torch.norm(dim=1) < 0.12) & (contact.sum(1) >= 2)
            measured = {"imu_accel": acceleration.lin_acc_b.torch, "imu_gyro": gyro,
                        "joint_pos": data.joint_pos.torch[:, native], "joint_vel": data.joint_vel.torch[:, native]}
            row = {key: val + torch.randn_like(val) * noise[key + "_std"] for key, val in measured.items()}
            row.update(action=action.action[:, native], command=cmd,
                       foot_contact=contact ^ (torch.rand(contact.shape, device=device) < noise["contact_flip_probability"]),
                       pos_world=data.root_link_pos_w.torch, quat_wxyz=data.root_link_quat_w.torch[:, [3, 0, 1, 2]],
                       vel_body=vel, slip=slip, zupt=zupt, policy_latent=action.latent)
            for key, val in row.items():
                batch = val.cpu().numpy()
                if key not in buffer:
                    buffer[key] = np.empty((length, *batch.shape), dtype=batch.dtype)
                buffer[key][t] = batch
            # 倾覆或接近独立地形边沿时结束该轨迹，下一帧属于新的复位状态。
            displacement = data.root_link_pos_w.torch - scene.env_origins
            fall = ((data.projected_gravity_b.torch[:, 2] > -0.45)
                    | (displacement[:, 2] < -0.65)).cpu().numpy()
            outside = (displacement[:, :2].abs().amax(1) > 3.5).cpu().numpy()
            ended = fall | outside
            finished = np.arange(n) if t + 1 == length else np.flatnonzero(ended)
            for env in finished:
                seq = slice(starts[env], t + 1)
                arrays = {key: value[seq, env] for key, value in buffer.items()}
                ticks = first + np.arange(starts[env] + 1, t + 2)
                episode_id = f"env-{env:05d}-step-{first+starts[env]:08d}"
                terrain, mode = str(terrains[env]), str(modes[env])
                write_episode(directory, episode_id, terrain, mode,
                              timestamp_ns=ticks.astype("i8") * 20_000_000, **arrays)
                counts = dict(samples=len(ticks), slip_samples=int(arrays["slip"].sum()),
                              zupt_samples=int(arrays["zupt"].sum()))
                reason = "fall" if fall[env] else "boundary" if outside[env] else "horizon"
                episode_summary.append(dict(episode_id=episode_id, terrain=terrain, policy=mode,
                                            termination=reason, **counts))
                totals.update(counts)
                starts[env] = t + 1
            if len(finished) and t + 1 < length:
                ids = torch.as_tensor(finished, device=device)
                reset(scene, policy, ids, mode_ids[ids])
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
