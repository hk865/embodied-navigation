"""相邻图块开发实验的因果更新与独立速度核验。"""

import hashlib
from pathlib import Path

import numpy as np


def decision_digest(path: Path) -> str:
    """保留 CSV 中非耗时列的逐字节值。父回放每行耗时本身会随负载改变。"""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        fields = stream.readline().rstrip(b"\r\n").split(b",")
        measure = [i for i, name in enumerate(fields) if not name.endswith(b"_ms")]
        h.update(b",".join(fields[i] for i in measure) + b"\n")
        for row in stream:
            values = row.rstrip(b"\r\n").split(b",")
            if len(values) != len(fields):
                raise ValueError(f"incomplete row in {path}")
            h.update(b",".join(values[i] for i in measure) + b"\n")
    return h.hexdigest()


def sampled_update_digest(path: Path, counts, stride: int):
    """由激光日志的每帧点数算记录长度，直接散列完整流中保留的原始帧字节。"""
    offsets = np.r_[0, np.cumsum(12 + np.asarray(counts, dtype=np.int64)*16)]
    if offsets[-1] != path.stat().st_size:
        raise ValueError("inconsistent update bytes and laser rows")
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for i in range(0, len(counts), stride):
            stream.seek(offsets[i])
            result.update(stream.read(offsets[i+1]-offsets[i]))
    return result.hexdigest()


def check_replacement(motion, visual, baseline, updated, policy):
    """同一输入下，替换前首发与母臂一致，替换时刻不能重复使用光度观测。"""
    t = motion["time"]
    times = (visual["time"], baseline[:, 0], updated[:, 0])
    if any(len(a) != len(t) or not np.allclose(t, a, atol=2e-6, rtol=0) for a in times):
        raise ValueError("image timestamp mismatch")
    ready = motion["status"] == 8
    active = motion["applied"] == 1
    expected = {
        "observe": np.zeros(len(t), bool),
        "conflict": ready & (motion["conflict"] == 1),
        "continuous": ready,
        "direct": ready & (motion["conflict"] == 1),
        "opposed": ready & (motion["conflict"] == 1),
    }[policy]
    if policy == "opposed":
        avg = motion["measured_speed"] - motion["imu_shift"]
        expected &= (np.abs(avg) >= np.maximum(.30, 2.5 * motion["sigma"]))
        expected &= avg * motion["lidar_step"] < 0.
    if not np.array_equal(expected, active):
        raise ValueError("unexpected update mask")
    if np.any((visual["updated"][active] != 1) | (visual["rows"][active] != 0)):
        raise ValueError("double count or missing state update")
    changed = np.any(updated[:, 1:] != baseline[:, 1:], axis=1)
    first = np.flatnonzero(active)
    if not np.array_equal(first[:1], np.flatnonzero(changed)[:1]):
        raise ValueError("first change differs from first intervention")
    return dict(weak=int(motion["weak"].sum()), ready=int(ready.sum()),
                conflicts=int(motion["conflict"].sum()), replaced=int(active.sum()),
                photometric=int(visual["updated"].sum() - active.sum()),
                first_s=float(t[first[0]] - t[0]) if first.size else None,
                overhead_ms_p50=float(np.median(motion["cost_ms"])),
                overhead_ms_p95=float(np.percentile(motion["cost_ms"], 95)))


def verify_position(motion, lidar, vision, policy):
    """从两条实际首发独立还原每次修正，避免仅凭过程日志判成功。"""
    use = np.flatnonzero(motion["applied"])
    if not len(use):
        return {}
    if use[0] == 0 or not np.array_equal(lidar[use, 0], vision[use, 0]):
        raise ValueError("unmatched relative step")
    w = np.column_stack([motion[k][use] for k in ("wx", "wy", "wz")])
    old = lidar[use, 1:4] - vision[use-1, 1:4]
    step = np.sum(w * old, axis=1)
    if not np.allclose(step, motion["lidar_step"][use], rtol=0, atol=1e-10):
        raise ValueError("wrong previous anchor")
    dt = motion["dt"][use]
    s = (motion["measured_speed"][use] - motion["imu_shift"][use]) * dt
    residual = s-step if policy in ("direct", "opposed") else motion["residual"][use] * dt
    correction = motion["gain"][use] * residual
    actual = vision[use, 1:4] - lidar[use, 1:4]
    error = np.max(np.abs(actual - correction[:, None]*w))
    if not error <= 1e-10:
        raise ValueError("unexpected position correction")
    return dict(max_step_error_m=error, max_correction_m=np.max(np.abs(correction)),
                opposed_before=int(((s*step) < 0.).sum()),
                opposed_after=int(((s*(step+correction)) < 0.).sum()))


def forward_windows(held, zero, camera_pose, lo=50., hi=117.):
    """使用原独立短窗和门槛，统计逆向冲突及速度误差，留出数据只在评分时读取。"""
    valid, positions, rotations = camera_pose
    pairs = held["t"]
    start = pairs[:, 0] - zero
    assess = (start >= lo) & (start < hi) & held["pnp_good"]
    if not valid.reshape(-1, 2)[assess].all() or not assess.any():
        raise ValueError("incomplete held-out trajectory")
    delta = positions[1::2] - positions[::2]
    velocity = np.sum(rotations[::2, :, 2] * delta, axis=1) / (pairs[:, 1] - pairs[:, 0])
    conflict = assess & (velocity < -.15) & (held["pnp_speed"] > .4)
    return assess, velocity, conflict


def forward_metrics(held, zero, camera_pose, lo=50., hi=117.):
    """分别用独立相机运动、陀螺消旋两项证据计数。"""
    assess, velocity, conflict = forward_windows(held, zero, camera_pose, lo, hi)
    corroborated = conflict & held["gyro_good"] & (held["speed"] > .4)
    err = np.abs(velocity[assess] - held["pnp_speed"][assess])
    return dict(valid=int(assess.sum()), reverse=int(conflict.sum()), both=int(corroborated.sum()),
                mae_median=float(np.median(err)), mae_p95=float(np.percentile(err, 95)))
