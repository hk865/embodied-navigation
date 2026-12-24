"""只读复核 Corridor02 六臂在第 545 至 665 帧间的原生纵向速度变化。

帧号从首次完整曝光对起按零计数。端点均取视觉处理后状态，累计区间为 (545, 665]。
走廊只有首末真值，段内以 FIFO-1 原生轨迹为参照。各项速度增量是串行估计器状态差，
包含此前所有更新的影响，不能解读为隔离某个传感器后的因果效应。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


START, END = 545, 665
ARMS = [f"{mode}-{arm}" for mode in ("fifo", "adaptive") for arm in (1, 2, 3)]


def read_arm(directory: Path, reference_stamps: np.ndarray | None):
    """按同一相机戳配对激光与视觉的前后状态，并核对在线日志中未经外置变换的坐标。"""
    stamps = np.loadtxt(directory / "online.txt", usecols=0, dtype=np.int64, ndmin=1)
    xyz = np.loadtxt(directory / "online.txt", usecols=(15, 16, 17), ndmin=2)
    if len(stamps) <= END or np.any(np.diff(stamps) <= 0):
        raise ValueError(f"{directory.name} 曝光戳非递增或未覆盖区间")
    if reference_stamps is not None and not np.array_equal(stamps, reference_stamps):
        raise ValueError(f"{directory.name} 相机戳与 FIFO-1 不同")
    debug = directory / "fastlivo_debug"
    pre = np.loadtxt(debug / "mat_pre.txt")
    post = np.loadtxt(debug / "mat_out.txt")
    if pre.shape != (2 * len(stamps), 19) or post.shape != (2 * len(stamps), 20):
        raise ValueError(f"{directory.name} 原生双行日志不完整")
    if not (np.isfinite(pre).all() and np.isfinite(post).all()):
        raise ValueError(f"{directory.name} 原生状态含非有限值")

    # 本轮同戳交接中，激光处理后点数为正，视觉处理后点云已清空。
    lidar, vision = post[::2], post[1::2]
    if np.any(lidar[:, -1] <= 0) or np.any(vision[:, -1] != 0):
        raise ValueError(f"{directory.name} 激光和视觉的行序不符")
    if not np.array_equal(pre[:, 0], post[:, 0]) or not np.array_equal(lidar[:, 0], vision[:, 0]):
        raise ValueError(f"{directory.name} 前后或同帧日志时间戳不符")
    if not np.array_equal(lidar[:, :-1], pre[1::2]):
        raise ValueError(f"{directory.name} 激光后状态与视觉前状态不符")

    # 原生日志输出六位有效数字。相对时刻相减时，保留两个时刻各自的末位舍入误差。
    elapsed = (stamps - stamps[0]) * 1e-9
    logged = vision[:, 0]
    time_error = np.abs(logged - logged[0] - elapsed)
    rounding = 0.5 * 10.0 ** (np.floor(np.log10(np.maximum(np.abs(logged), 1))) - 5)
    if np.any(time_error > rounding + rounding[0]):
        raise ValueError(f"{directory.name} 原生日志相对时刻与曝光戳不符")
    if not np.allclose(vision[:, 4:7], xyz, rtol=5e-6, atol=1e-9):
        raise ValueError(f"{directory.name} 视觉后位置与在线原生位置不符")
    return stamps, xyz, pre[:, 7], post[:, 7], float(time_error.max())


def decompose(pre, post):
    """沿原生里程计系 x 轴逐帧累计帧间传播、激光更新和视觉更新的速度增量。"""
    i = 2 * np.arange(START + 1, END + 1)
    sums = {
        "propagation": float((pre[i] - post[i - 1]).sum()),
        "lio": float((post[i] - pre[i]).sum()),
        "vio": float((post[i + 1] - pre[i + 1]).sum()),
    }
    delta = float(post[2 * END + 1] - post[2 * START + 1])
    return dict(contributions_mps=sums, delta_vx_mps=delta, closure_error_mps=delta - sum(sums.values()))


def audit(root: Path):
    """跨臂比较同一对端点，以 FIFO-1 为参照保留有符号的速度差和三维位置差模长。"""
    stamps = None
    results = {}
    for arm in ARMS:
        stamps, xyz, pre, post, max_error = read_arm(root / arm, stamps)
        vx = post[1::2]
        if arm == "fifo-1":
            reference_xyz, reference_vx = xyz, vx
        result = decompose(pre, post)
        result["max_relative_time_error_s"] = max_error
        for name, frame in (("start", START), ("end", END)):
            result[name] = dict(
                vx_mps=float(vx[frame]),
                vx_minus_fifo1_mps=float(vx[frame] - reference_vx[frame]),
                position_gap_fifo1_m=float(np.linalg.norm(xyz[frame] - reference_xyz[frame])),
            )
        results[arm] = result
    return dict(
        reference="原生里程计系，以 FIFO-1 为参照。走廊段内无连续真值。",
        frames_zero_based=[START, END],
        elapsed_s=[int(stamps[i] - stamps[0]) * 1e-9 for i in (START, END)],
        verified_pairs_per_arm=len(stamps),
        arms=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="冻结的 Corridor02 六臂结果目录")
    print(json.dumps(audit(parser.parse_args().root), ensure_ascii=False, indent=2, allow_nan=False))
