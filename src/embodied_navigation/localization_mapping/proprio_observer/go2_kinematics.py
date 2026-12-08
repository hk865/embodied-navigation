"""Unitree Go2 精确解析腿部正运动学（含球形足端滚动修正）与纯 GPU Go2HV 力矩。"""

import numpy as np


# 以下常量严格对应 go2_description/payloads/Physics/physics.usda 及 base.usda，顺序为 FR, FL, RR, RL
HIP_OFFSET_X = (0.1934, 0.1934, -0.1934, -0.1934)
HIP_OFFSET_Y = (-0.0465, 0.0465, -0.0465, 0.0465)
THIGH_OFFSET_Y = (-0.0955, 0.0955, -0.0955, 0.0955)
THIGH_LEN = 0.213
CALF_LEN = 0.213
CALF_FOOT_X = -0.002
FOOT_RADIUS = 0.022


def go2_leg_fk_velocity_np(q12, qd12, gyro, proj_g, r_foot=FOOT_RADIUS):
    """基于 NumPy 计算四条腿的机体系足端球心位置与含足端滚动修正的机身速度观测。"""
    q_arr = np.asarray(q12, dtype=np.float32)
    qd_arr = np.asarray(qd12, dtype=np.float32)
    gyro_arr = np.asarray(gyro, dtype=np.float32)
    g_arr = np.asarray(proj_g, dtype=np.float32)
    leading = q_arr.shape[:-1]

    q = q_arr.reshape(*leading, 4, 3)
    qd = qd_arr.reshape(*leading, 4, 3)
    q0, q1, q2 = q[..., 0], q[..., 1], q[..., 2]
    qd0, qd1, qd2 = qd[..., 0], qd[..., 1], qd[..., 2]
    th1 = q1
    th12 = q1 + q2
    dth12 = qd1 + qd2

    ox = np.asarray(HIP_OFFSET_X, dtype=np.float32)
    oy = np.asarray(HIP_OFFSET_Y, dtype=np.float32)
    dy = np.asarray(THIGH_OFFSET_Y, dtype=np.float32)

    ux = -THIGH_LEN * np.sin(th1) + CALF_FOOT_X * np.cos(th12) - CALF_LEN * np.sin(th12)
    uz = -THIGH_LEN * np.cos(th1) - CALF_FOOT_X * np.sin(th12) - CALF_LEN * np.cos(th12)
    dux = -THIGH_LEN * np.cos(th1) * qd1 + (-CALF_FOOT_X * np.sin(th12) - CALF_LEN * np.cos(th12)) * dth12
    duz = THIGH_LEN * np.sin(th1) * qd1 + (-CALF_FOOT_X * np.cos(th12) + CALF_LEN * np.sin(th12)) * dth12

    c0 = np.cos(q0)
    s0 = np.sin(q0)
    px = ox + ux
    py = oy + dy * c0 - uz * s0
    pz = dy * s0 + uz * c0

    dpx = dux
    dpy = (-dy * s0 - uz * c0) * qd0 - duz * s0
    dpz = (dy * c0 - uz * s0) * qd0 + duz * c0

    p_foot = np.stack([px, py, pz], axis=-1)
    dp_foot = np.stack([dpx, dpy, dpz], axis=-1)

    w_leg_local = np.stack([qd0, dth12 * c0, dth12 * s0], axis=-1)
    w_base = gyro_arr[..., None, :]
    w_calf = w_base + w_leg_local
    r_arr = np.asarray(r_foot, dtype=np.float32)
    if r_arr.ndim == 0:
        r_scale = r_arr
    elif r_arr.shape == leading:
        r_scale = r_arr[..., None, None]
    elif r_arr.shape == (*leading, 4):
        r_scale = r_arr[..., None]
    else:
        raise ValueError(f"r_foot 形状 {r_arr.shape} 与 q12 前导维度 {leading} 不匹配")
    r_vec = r_scale * g_arr[..., None, :]

    v_leg = -(dp_foot + np.cross(w_base, p_foot, axis=-1) + np.cross(w_calf, r_vec, axis=-1))
    return p_foot.astype("f4"), v_leg.astype("f4")


def go2_leg_fk_velocity_torch(q12, qd12, gyro, proj_g, r_foot=FOOT_RADIUS):
    """纯 PyTorch GPU 批量计算 Go2 四腿解析 FK 足端位置与机身速度观测，支持任意前导维度。"""
    import torch

    device, dtype = q12.device, q12.dtype
    qd12 = qd12.to(device=device, dtype=dtype)
    gyro = gyro.to(device=device, dtype=dtype)
    proj_g = proj_g.to(device=device, dtype=dtype)
    leading = q12.shape[:-1]
    q = q12.reshape(*leading, 4, 3)
    qd = qd12.reshape(*leading, 4, 3)
    q0, q1, q2 = q[..., 0], q[..., 1], q[..., 2]
    qd0, qd1, qd2 = qd[..., 0], qd[..., 1], qd[..., 2]
    th1 = q1
    th12 = q1 + q2
    dth12 = qd1 + qd2

    ox = q12.new_tensor(HIP_OFFSET_X)
    oy = q12.new_tensor(HIP_OFFSET_Y)
    dy = q12.new_tensor(THIGH_OFFSET_Y)

    s1, c1 = torch.sin(th1), torch.cos(th1)
    s12, c12 = torch.sin(th12), torch.cos(th12)
    ux = -THIGH_LEN * s1 + CALF_FOOT_X * c12 - CALF_LEN * s12
    uz = -THIGH_LEN * c1 - CALF_FOOT_X * s12 - CALF_LEN * c12
    dux = -THIGH_LEN * c1 * qd1 + (-CALF_FOOT_X * s12 - CALF_LEN * c12) * dth12
    duz = THIGH_LEN * s1 * qd1 + (-CALF_FOOT_X * c12 + CALF_LEN * s12) * dth12

    c0, s0 = torch.cos(q0), torch.sin(q0)
    px = ox + ux
    py = oy + dy * c0 - uz * s0
    pz = dy * s0 + uz * c0

    dpx = dux
    dpy = (-dy * s0 - uz * c0) * qd0 - duz * s0
    dpz = (dy * c0 - uz * s0) * qd0 + duz * c0

    p_foot = torch.stack([px, py, pz], dim=-1)
    dp_foot = torch.stack([dpx, dpy, dpz], dim=-1)

    w_leg_local = torch.stack([qd0, dth12 * c0, dth12 * s0], dim=-1)
    w_base = gyro.unsqueeze(-2)
    w_calf = w_base + w_leg_local

    if torch.is_tensor(r_foot):
        r_tensor = r_foot.to(device=device, dtype=dtype)
        if r_tensor.ndim == 0:
            r_scale = r_tensor
        elif tuple(r_tensor.shape) == leading:
            r_scale = r_tensor.unsqueeze(-1).unsqueeze(-1)
        elif tuple(r_tensor.shape) == (*leading, 4):
            r_scale = r_tensor.unsqueeze(-1)
        else:
            raise ValueError(f"r_foot 形状 {tuple(r_tensor.shape)} 与 q12 前导维度 {leading} 不匹配")
        r_vec = r_scale * proj_g.unsqueeze(-2)
    else:
        r_vec = float(r_foot) * proj_g.unsqueeze(-2)

    v_leg = -(dp_foot + torch.cross(w_base, p_foot, dim=-1) + torch.cross(w_calf, r_vec, dim=-1))
    return p_foot, v_leg


def go2hv_torque_torch(target_q, q, qd, kp=25.0, kd=0.5, strength_scale=1.0):
    """纯 GPU 向量化 Go2HV 关节 PD 与电机外包络限幅，完全替代 CPU numpy 往返。"""
    import torch

    raw = kp * (target_q - q) - kd * qd
    base = torch.where(qd * raw > 0.0, 20.2, 23.4) * strength_scale
    qd_abs = qd.abs()
    limit = torch.where(qd_abs < 13.5, base, (base * (30.0 - qd_abs) / 16.5).clamp(min=0.0))
    return raw.clamp(-limit, limit)


def compute_pairwise_leg_disagreement_torch(v_leg):
    """计算四条腿解析速度两两之差范数 (..., 6)，零参数暴露局部打滑或腾空冲突。"""
    import torch

    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    diffs = [(v_leg[..., i, :] - v_leg[..., j, :]).norm(dim=-1) for i, j in pairs]
    return torch.stack(diffs, dim=-1)
