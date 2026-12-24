"""离线核对逐个惯导发布样本的锚点、位姿版本、外部校正与运动连续性。"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.lie import so3_exp, so3_log


MAX_AGE_NS = 250_000_000
PERIOD_NS = 5_000_000
# 绝对时间不能经浮点中转。后续 27 列依次为三个七元组、地图系速度和体轴角速度。
TRACKING = np.dtype([("stamp", "i8"), ("anchor", "i8"), ("revision", "i8"), ("data", "f8", (27,))])


def poses(rows):
    """将平移和四元数列转换为齐次位姿矩阵。"""
    out = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
    out[:, :3, 3] = rows[:, :3]
    out[:, :3, :3] = Rotation.from_quat(rows[:, 3:7]).as_matrix()
    return out


def stats(values):
    """统计中位数、第 95 百分位数和最大值，空样本不计分。"""
    if not len(values):
        return None
    median, p95, maximum = np.percentile(values, [50, 95, 100])
    return dict(median=median, p95=p95, maximum=maximum)


def _tail(values):
    """补记惯导相邻步长的高分位数，保留少数换图或重锚时的大幅变化。"""
    summary = stats(values)
    if summary is not None:
        summary["p99"], summary["p999"] = np.percentile(values, [99, 99.9])
    return summary


def _increments(trajectory, connected):
    """只统计同一连续发布段内的相邻步，位移用毫米，测地转角用度。"""
    step_mm = np.linalg.norm(np.diff(trajectory[:, :3, 3], axis=0)[connected], axis=1) * 1000
    rotation = trajectory[:, :3, :3]
    relative = rotation[:-1].transpose(0, 2, 1) @ rotation[1:]
    turn_deg = np.degrees(np.linalg.norm(so3_log(relative), axis=1))[connected]
    return _tail(step_mm), _tail(turn_deg)


def _verify_smoothing(smooth, target, velocity, omega, gaps):
    """逐步检验上一发布值的惯性外推和当前目标间的指数平滑，冷启动直接取目标。"""
    connected = gaps <= MAX_AGE_NS
    expected = target.copy()
    # 沿用 MotionContinuity 的末速度与体轴右乘约定，将各步的递推等式并行核对。
    if np.any(connected):
        indices = np.flatnonzero(connected) + 1
        dt = gaps[connected, None] * 1e-9
        keep = np.exp(-dt / .05)
        previous = smooth[indices - 1]
        position = previous[:, :3, 3] + velocity[indices] * dt
        rotation = previous[:, :3, :3] @ so3_exp(omega[indices] * dt)
        goal = target[indices, :3, :3]
        relative = goal.transpose(0, 2, 1) @ rotation
        expected[indices, :3, 3] += keep * (position - target[indices, :3, 3])
        expected[indices, :3, :3] = goal @ so3_exp(keep * so3_log(relative))
    np.testing.assert_allclose(smooth, expected, atol=1e-8, rtol=0, err_msg="平滑递推与发布值不一致")
    return connected


def check_stream(path: Path, t, live, correction, events):
    """核验整条高频流，返回整数纳秒、平滑世界位姿、原生传播位姿和连续性统计。"""
    rows = np.loadtxt(path / "tracking.txt", dtype=TRACKING, ndmin=1)
    stamps, anchors, data = rows["stamp"], rows["anchor"], rows["data"]
    gaps = np.diff(stamps)
    if not len(gaps) or np.any(gaps <= 0) or np.any(np.diff(anchors) < 0):
        raise ValueError("惯导流样本不足、发布时刻未递增或锚点回退")
    age = stamps - anchors
    if np.any((age < 0) | (age > MAX_AGE_NS)):
        raise ValueError("锚点来自未来或年龄超过 250 毫秒")
    camera = np.searchsorted(t, anchors)
    if np.any(camera == len(t)) or np.any(t[camera] != anchors):
        raise ValueError("锚点未出现在原生相机时间轴上")
    if events is None:
        # 原生对照不建立优化窗；有意传入空事件表的反馈臂仍须接受完整性检查。
        np.testing.assert_array_equal(rows["revision"], 0)
        np.testing.assert_array_equal(correction, np.broadcast_to(np.eye(4), live.shape))
    else:
        np.testing.assert_array_equal(events["stamp"], t[::5])
        np.testing.assert_array_equal(events["pose_revision"], np.cumsum(events["retained"]))
        np.testing.assert_array_equal(rows["revision"], events["pose_revision"][camera // 5])

    if not np.isfinite(data).all():
        raise ValueError("位姿或运动量含非有限值")
    for i in (0, 7, 14):
        np.testing.assert_allclose(np.linalg.norm(data[:, i+3:i+7], axis=1), 1, atol=1e-8, rtol=0)
    smooth, target, propagated = [poses(data[:, i:i+7]) for i in (0, 7, 14)]
    same_stamp = age == 0
    np.testing.assert_allclose(propagated[same_stamp], live[camera[same_stamp]], atol=1e-8, rtol=0)
    np.testing.assert_allclose(target, correction[camera] @ propagated, atol=1e-8, rtol=0,
                               err_msg="发布前位姿未应用对应锚点的左校正")
    connected = _verify_smoothing(smooth, target, data[:, 21:24], data[:, 24:27], gaps)
    raw_step, raw_turn = _increments(target, connected)
    smooth_step, smooth_turn = _increments(smooth, connected)
    # 仅估计首末发布之间的空缺。按 200 Hz 名义周期就近取整，不推断输入传感器丢包。
    missing = np.maximum(0, (gaps + PERIOD_NS // 2) // PERIOD_NS - 1)
    metrics = dict(samples=len(stamps), rate_hz=len(gaps) * 1e9 / float(stamps[-1] - stamps[0]),
                   max_gap_ms=float(gaps.max()) / 1e6, age_ms=_tail(age / 1e6),
                   estimated_missing=int(missing.sum()), restarts=int((~connected).sum()),
                   raw_step_mm=raw_step, raw_turn_deg=raw_turn,
                   smooth_step_mm=smooth_step, smooth_turn_deg=smooth_turn)
    return stamps, smooth, propagated, metrics
