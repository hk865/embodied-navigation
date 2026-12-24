#!/usr/bin/env python3
"""仅从先后两次同戳 RGB-D 观测估计右端点惯导机体系平均速度。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from eval_visual_patches import CAM, COLOR, DEPTH, compressed_images, corner_quality, decode_pair, track_points
from m3dgr_geometry import R_BC, T_BC

INTRINSIC = np.array([[CAM.fx, 0, CAM.cx], [0, CAM.fy, CAM.cy], [0, 0, 1]])
MAX_PATCHES = 160
MIN_TRACKS = 12


def paired_frames(messages):
    """同戳深度和彩色都到达才发布。采用约十赫兹的最小间隔，不等待未来彩色帧。"""
    pending, last = {}, -1
    for stamp, topic, payload in messages:
        if last >= 0 and stamp < last + 90_000_000:
            continue
        pair = pending.setdefault(stamp, {})
        pair[topic] = payload
        if len(pair) == 2:
            yield stamp, pair
            last = stamp
            pending.clear()


def select_pixels(gray, depth):
    """每个格子取梯度能量最大的有效图块，对照只改变角点门，深度单位毫米。"""
    import cv2

    def local(image):
        """计算五像素方窗均值。"""
        return cv2.blur(image, (5, 5))

    intensity = gray.astype(np.float32)
    gx = cv2.Sobel(intensity, -1, 1, 0, scale=0.125)
    gy = cv2.Sobel(intensity, -1, 0, 1, scale=0.125)
    xx, xy, yy = local(gx * gx), local(gx * gy), local(gy * gy)
    energy = xx + yy
    contrast = local(intensity * intensity) - local(intensity) ** 2
    # 深度空洞及前后景交界会导致错误的三维锚点，排除三像素邻域跨越明显深度断层的点。
    lo, hi = cv2.erode(depth, None), cv2.dilate(depth, None)
    valid = (lo >= 500) & (hi <= 8000) & (hi - lo <= 150) & (contrast >= 49)
    valid[:10] = valid[-10:] = False
    valid[:, :10] = valid[:, -10:] = False

    def best(mask):
        """十六像素格内择优，限制全帧预算。"""
        score = np.where(mask, energy, 0).reshape(30, 16, 40, 16).transpose(0, 2, 1, 3).reshape(1200, 256)
        idx = score.argmax(axis=1)
        peak = score[np.arange(len(idx)), idx]
        good = np.flatnonzero(peak > 0)
        top = good[np.argsort(-peak[good])[:MAX_PATCHES]]
        x, y = (top % 40) * 16 + idx[top] % 16, (top // 40) * 16 + idx[top] // 16
        return np.column_stack([x, y]).astype(np.float32)

    return best(valid), best(valid & corner_quality(xx, xy, yy))


def body_velocity(rotation, translation, dt):
    """由静态点的相机前帧到后帧变换求惯导原点位移，含旋转杆臂，表示在后帧机体系。"""
    lever = (rotation - np.eye(3)) @ (R_BC.T @ T_BC)
    return R_BC @ (lever - translation.reshape(3)) / dt


def velocity_sigma(jacobian, d_rotation, error, dt):
    """把重投影雅可比的联合位姿不确定度含杆臂传到速度，返回最弱轴标准差。"""
    # 光流和深度点有相关误差，按不低于 0.6 像素的残差尺度放大两倍，另加运动采样误差。
    d_arm = d_rotation.reshape(3, 3, 3) @ (R_BC.T @ T_BC)
    transform = R_BC @ np.column_stack([d_arm.T, -np.eye(3)]) / dt
    j = jacobian[:, :6]
    try:
        cov = transform @ np.linalg.solve(j.T @ j, transform.T)
    except np.linalg.LinAlgError:
        return np.inf
    return float(np.sqrt(0.08**2 + (2 * max(0.6, error))**2 * np.linalg.eigvalsh(cov)[-1]))


def estimate_motion(xyz, uv, dt):
    """三维到二维随机一致性估计与内点精化，拒绝少量内点、低一致性或高不确定度。"""
    import cv2

    if len(xyz) < MIN_TRACKS:
        return None
    ok, rot, shift, ids = cv2.solvePnPRansac(
        xyz, uv, INTRINSIC, None, iterationsCount=100, reprojectionError=2.0,
        confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(ids) < max(MIN_TRACKS, 0.5 * len(xyz)):
        return None
    xyz, uv = xyz[ids.ravel()], uv[ids.ravel()]
    rot, shift = cv2.solvePnPRefineLM(xyz, uv, INTRINSIC, None, rot, shift)
    rotation, derivative = cv2.Rodrigues(rot)
    if np.any(xyz @ rotation[2] + shift[2, 0] <= 0):
        return None
    pixels, jac = cv2.projectPoints(xyz, rot, shift, INTRINSIC, None)
    error = float(np.sqrt(np.mean((pixels.reshape(-1, 2) - uv) ** 2)))
    sigma = velocity_sigma(jac, derivative, error, dt)
    if not np.isfinite(sigma) or sigma > 0.6 or error > 1.5:
        return None
    return body_velocity(rotation, shift, dt), sigma, len(ids), error


def measure(previous, depth, current, dt, points, counts):
    """只用前帧深度和截至当前帧的双向光流建立对应关系。"""
    new, keep = track_points(previous, current, points, radius=10)
    counts["selected"] += len(points)
    counts["tracked"] += int(keep.sum())
    counts["trackable_pairs"] += int(keep.sum() >= MIN_TRACKS)
    x, y = points[keep].astype(int).T
    xyz = CAM.backproject(x, y, depth[y, x] * 0.001)
    result = estimate_motion(xyz, new[keep].astype(float), dt)
    if result:
        counts["accepted"] += 1
        counts["inliers"] += result[2]
    return result


def run(bag, output):
    """全程分臂统计，只写经过角点与位姿质量门的因果速度。"""
    import cv2

    cv2.setNumThreads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    counts = {"contrast": Counter(), "corner": Counter()}
    records, durations, n = [], [], 0
    for stamp, pair in paired_frames(compressed_images(bag, {COLOR, DEPTH})):
        tick = time.perf_counter()
        gray, depth = decode_pair(pair)
        if previous is not None:
            old, image, old_depth = previous
            dt = (stamp - old) / 1e9
            if dt <= 0.2:
                for mode, pixels in zip(counts, select_pixels(image, old_depth)):
                    # 两臂使用相同种子，防止对照臂的采样影响另一臂。
                    cv2.setRNGSeed(n)
                    obs = measure(image, old_depth, gray, dt, pixels, counts[mode])
                    if mode == "corner" and obs:
                        velocity, sigma, inliers, error = obs
                        records.append((stamp, *velocity, sigma, inliers, error))
        else:
            first = stamp
        previous = (stamp, gray, depth)
        durations.append(1000 * (time.perf_counter() - tick))
        n += 1
    if not records:
        raise ValueError("无合格的视觉速度观测")
    with output.open("x", encoding="utf-8") as stream:
        for ns, x, y, z, sigma, _, _ in records:
            stream.write(f"{ns // 10**9}.{ns % 10**9:09d} {x:.9f} {y:.9f} {z:.9f} {sigma:.9f}\n")
    rows = np.asarray(records)
    times = rows[:, 0] * 1e-9
    receipt = dict(
        status="ok", bag=str(bag), command=sys.argv, output=str(output), cv2=cv2.__version__,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        changes=subprocess.check_output(["git", "status", "--short"], text=True),
        camera=INTRINSIC.tolist(), R_BC=R_BC.tolist(), T_BC=T_BC.tolist(),
        frame="后一帧 MID360 内置惯导坐标系", clock="ROS1 消息头绝对秒", ground_truth=None,
        selected_frames=n, first_ns=first, last_ns=stamp, accepted=len(rows), counts=counts,
        max_gap_s=float(np.diff(np.r_[first * 1e-9, times, stamp * 1e-9]).max()),
        sigma_percentiles=np.percentile(rows[:, 4], [5, 50, 95]).tolist(),
        speed_percentiles=np.percentile(np.linalg.norm(rows[:, 1:4], axis=1), [5, 50, 95]).tolist(),
        both_arms_ms=np.percentile(durations, [50, 95]).tolist(),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            output, Path(__file__), Path(__file__).with_name("eval_visual_patches.py"),
            Path(__file__).with_name("m3dgr_geometry.py"), Path(__file__).with_name("corridor_rgbd.py"))},
        backup="原包和实验目录可重建", report="experiments/slam-degeneracy-guard-and-selection/REPORT.md",
    )
    data = json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False)
    with output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bag.name != "Corridor02.bag":
        parser.error("本实验仅适配 Corridor02.bag 的 RGB-D 与内置惯导标定")
    run(args.bag, args.output)
