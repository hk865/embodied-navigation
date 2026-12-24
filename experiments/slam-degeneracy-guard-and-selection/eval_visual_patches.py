#!/usr/bin/env python3
"""在 Corridor02 长廊用实测彩色图、对齐深度与激光最弱轴比较视觉选点。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from corridor_rgbd import COLOR, DEPTH, LIDAR, compressed_images, decode_pair
from m3dgr_geometry import R_BC, T_BC
from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.lie import so3_exp
from embodied_navigation.localization_mapping.midterm_map import (
    DegeneracyAnalysis, DegeneracyGuardConfig, VisualPatchCandidate, score_and_select_visual_patches,
)

# 取 M3DGR 标定表第 2 节彩色相机内参。
CAM = PinholeCamera(607.79772949218, 607.83526613281, 328.79772949218, 245.53321838378)
# 按原图人工框出白墙，固定纵向范围 [48,264)，第一个框仅用于估计灰度噪声。
WALL_X = {60: (8, 144), 75: (512, 632), 89: (8, 144), 101: (8, 144), 111: (8, 144),
          180: (8, 144), 183: (8, 144), 186: (8, 144), 189: (24, 80), 192: (536, 568)}
CFG = DegeneracyGuardConfig(base_visual_budget=48)


def image_pairs(path: Path):
    """取主廊窗及失跟前廊窗每秒首对同戳彩色图和对齐深度图。"""
    import cv2

    start, target, pending, current = None, 60, {}, None
    for stamp, topic, payload in compressed_images(path, {LIDAR, COLOR, DEPTH}):
        if topic == LIDAR:
            if start is None:
                start = stamp
            continue
        if start is None or stamp < start + target * 1_000_000_000:
            continue
        if stamp >= start + (target + 1) * 1_000_000_000:
            raise ValueError(f"第 {target} 秒缺少同戳图像对")
        pending.setdefault(stamp, {})[topic] = payload
        if current is None and len(pending[stamp]) == 2:
            current = stamp
        if current is None:
            continue
        later = [t for t in pending if t > current and COLOR in pending[t]]
        if not later:
            continue
        pair, next_stamp = pending[current], min(later)
        gray, depth = decode_pair(pair)
        next_gray = cv2.imdecode(np.frombuffer(pending[next_stamp][COLOR], np.uint8), cv2.IMREAD_GRAYSCALE)
        if next_gray is None or next_gray.shape != gray.shape or next_stamp - current > 50_000_000:
            raise ValueError("相邻彩色图缺失或帧间隔超过 50 毫秒")
        yield target, current / 1e9, gray.astype(float), depth / 1000.0, next_gray, (next_stamp - current) / 1e6
        current = None
        target += 1
        pending.clear()
        # 标定臂在 193 秒附近出现位置折返，第二窗口只取此前的直廊。
        if target == 115:
            target = 180
        if target == 193:
            return
    raise ValueError("数据包未覆盖完整长廊窗口")


def weakest_axis(row):
    """将激光白化最弱轴的世界系平移转到机体系，保留右扰动旋转。"""
    rotation = Rotation.from_quat([float(row["q" + k]) for k in "xyzw"])
    u, v = (np.array([float(row[p + k]) for k in "xyz"]) for p in "uv")
    axis = np.r_[u, rotation.inv().apply(v)]
    if not np.isclose(np.linalg.norm(axis), 1.0, atol=1e-4):
        raise ValueError("日志中最弱轴不是单位向量")
    return axis


def pixel_jacobian(u, v, z, gx, gy):
    """求像素灰度对相机载体位姿的导数，按机体系旋转、平移排列。"""
    u, v, z, gx, gy = np.broadcast_arrays(u, v, z, gx, gy)
    p_cam = CAM.backproject(u, v, z)
    p_body = p_cam @ R_BC.T + T_BC
    grad = np.stack([gx * CAM.fx, gy * CAM.fy, -gx * (u - CAM.cx) - gy * (v - CAM.cy)], axis=-1)
    grad_body = (grad / z[..., None]) @ R_BC.T
    return np.concatenate([np.cross(grad_body, p_body), -grad_body], axis=-1)


def corner_quality(xx, xy, yy):
    """结构张量最小特征值至少 9 灰度²/像素²，且不低于大特征值的 5%，排除平坦区与单边缘。"""
    gap = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    small = (xx + yy - gap) / 2
    return (small >= 9) & (small >= 0.05 * (xx + yy - small))


def candidates(gray, depth, noise_var, *, require_corners=False):
    """以 16 像素步长取 5×5 图块，排除无深度及跨明显深度断层的图块。"""
    y, x = np.mgrid[8:480:16, 8:640:16].reshape(2, -1)
    dv, du = np.mgrid[-2:3, -2:3].reshape(2, -1)
    u, v = x[:, None] + du, y[:, None] + dv
    z = depth[v, u]
    valid = (z.min(axis=1) >= 0.5) & (z.max(axis=1) <= 10) & (np.ptp(z, axis=1) < 0.25)
    u, v, z = u[valid], v[valid], z[valid]
    gx = (gray[v, u + 1] - gray[v, u - 1]) / 2
    gy = (gray[v + 1, u] - gray[v - 1, u]) / 2
    jac = pixel_jacobian(u, v, z, gx, gy)
    # 质量阈值 0.35 对应局部标准差 7 灰度级，双帧残差方差近似为单帧噪声的两倍。
    quality = np.minimum(gray[v, u].std(axis=1) / 20.0, 1.0)
    if require_corners:
        corners = corner_quality((gx * gx).mean(1), (gx * gy).mean(1), (gy * gy).mean(1))
        quality[~corners] = 0
    positions = CAM.backproject(x[valid], y[valid], z[:, 12]) @ R_BC.T + T_BC
    indices = y[valid] * 640 + x[valid]
    return [VisualPatchCandidate(int(pid), pos, j, 2 * noise_var, float(q))
            for pid, pos, j, q in zip(indices, positions, jac, quality)]


def ring_response(gray, depth, selected, direction):
    """在未参与选点的第 5 圈像素上沿白化弱轴施加正负 1 毫米，比较灰度差平方和。"""
    if not selected:
        return 0.0
    y, x = np.divmod([c.patch_id for c in selected], 640)
    dv, du = np.mgrid[-5:6, -5:6].reshape(2, -1)
    ring = np.maximum(abs(du), abs(dv)) == 5
    # 以中心深度作局部等深近似，所有图块都保留 40 个留出检查像素。
    points = CAM.backproject(x[:, None] + du[ring], y[:, None] + dv[ring], depth[y, x, None])
    points = points @ R_BC.T + T_BC

    def sample(step):
        """用针孔模型重投影并在原灰度图上双线性采样。"""
        moved = (points - step * direction[3:]) @ so3_exp(step * direction[:3])
        uv = CAM.project((moved - T_BC) @ R_BC)
        return map_coordinates(gray, np.moveaxis(uv[..., ::-1], -1, 0), order=1, mode="nearest")

    return float(np.sum((sample(0.001) - sample(-0.001)) ** 2))


def track_count(gray, next_gray, selected):
    """在下一帧做双向金字塔光流，统计仍在画面内且往返误差不超过一像素的图块。"""
    if not selected:
        return 0
    y, x = np.divmod([c.patch_id for c in selected], 640)
    points = np.column_stack([x, y]).astype(np.float32)
    return int(track_points(gray, next_gray, points, radius=5)[1].sum())


def track_points(gray, next_gray, points, *, radius):
    """双向光流返回目标像素和有效掩码，要求完整窗口与往返误差不超过一像素。"""
    import cv2

    if not len(points):
        return points, np.zeros(0, dtype=bool)
    settings = dict(winSize=(2 * radius + 1,) * 2, maxLevel=2)
    gray = gray.astype(np.uint8, copy=False)
    new, forward, _ = cv2.calcOpticalFlowPyrLK(gray, next_gray, points, None, **settings)
    old, backward, _ = cv2.calcOpticalFlowPyrLK(next_gray, gray, new, None, **settings)
    inside = ((new >= radius) & (new < [640 - radius, 480 - radius])).all(axis=1)
    success = (forward & backward).ravel().astype(bool) & inside
    return new, success & (np.linalg.norm(old - points, axis=1) <= 1)


def compare(gray, depth, patches, row, second, next_gray=None):
    """使用同一份图块和预算，对比全方向与单一最弱方向选点；另测白墙空集。"""
    axis = weakest_axis(row)
    length = float(row.get("length", CFG.scale_l0_m))
    direction = np.r_[axis[:3] / length, axis[3:]]
    # 原生日志只给最弱特征对，未导出的矩阵留空，不构造虚拟信息。
    analysis = DegeneracyAnalysis(
        H_candidate=np.empty((0, 0)), H_selected=np.empty((0, 0)),
        eigenvalues=np.array([float(row["lambda_min"])]), eigenvectors=axis[:, None],
        weak_basis_Uw=axis[:, None], observable_basis_Vf=np.empty((6, 0)),
        is_degenerate=True, is_budget_starved=False, used_batches=0,
        selected_count=0, total_count=0, early_stopped=False, scale_l0_m=length,
    )
    weak, gain = score_and_select_visual_patches(patches, analysis, CFG)
    full, _ = score_and_select_visual_patches(patches, replace(analysis, is_degenerate=False), CFG)
    full_gain = sum(np.sum((p.jacobian_pose @ direction) ** 2) / p.variance for p in full)
    result = dict(weak_n=len(weak), full_n=len(full), weak_gain=gain, full_gain=float(full_gain),
                  weak_check=ring_response(gray, depth, weak, direction),
                  full_check=ring_response(gray, depth, full, direction))
    if next_gray is not None:
        result.update(weak_tracked=track_count(gray, next_gray, weak), full_tracked=track_count(gray, next_gray, full))
    if second in WALL_X and second != 60:
        left, right = WALL_X[second]
        wall = [p for p in patches if left <= p.patch_id % 640 < right and 48 <= p.patch_id // 640 < 264]
        chosen, _ = score_and_select_visual_patches(wall, analysis, CFG)
        unfiltered, _ = score_and_select_visual_patches(wall, analysis, replace(CFG, min_patch_quality=0))
        result.update(wall_candidates=len(wall), wall_selected=len(chosen), wall_unfiltered=len(unfiltered))
        if next_gray is not None:
            result["wall_unfiltered_tracked"] = track_count(gray, next_gray, unfiltered)
    return result


def effective_threshold(row, threshold, reference_weight):
    """按实际总逆方差收缩入退化阈值，与原生前端的标定公式对齐。"""
    weight = float(row["mean_weight"]) * int(row["total"])
    return threshold * min(1.0, weight / reference_weight)


def evaluate(bag, frames, threshold, reference_weight, *, require_corners=False):
    """按最近时间戳对齐，分别汇总廊窗全部样本及低于退化阈值的子集。"""
    if bag.name != "Corridor02.bag":
        raise ValueError("白墙标注只适用于 Corridor02.bag")
    relative = reference_weight is None
    if not 0 < threshold < np.inf or (not relative and not 0 < reference_weight < np.inf):
        raise ValueError("标定阈值和参考逆方差和必须为有限正数")
    with frames.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    stamps = np.array([float(r["stamp"]) for r in rows])
    results = []
    for second, stamp, gray, depth, next_gray, next_dt in image_pairs(bag):
        if second == 60:
            left, right = WALL_X[second]
            wall = gray[48:264, left:right]
            windows = np.lib.stride_tricks.sliding_window_view(wall, (5, 5))[::5, ::5]
            noise_var = float(np.median(windows.var(axis=(-1, -2))))
        idx = int(np.argmin(abs(stamps - stamp)))
        dt = abs(stamps[idx] - stamp)
        if dt > 0.06:
            raise ValueError(f"第 {second} 秒与原生日志偏差超过 60 毫秒")
        row = rows[idx]
        if relative != ("ratio" in row):
            raise ValueError("归一化谱日志使用相对入线，旧版日志使用绝对入线及参考权重")
        if not int(row["selected"]) or float(row["lambda_min"]) < 0:
            raise ValueError("视觉评分需要有效激光谱")
        if relative:
            if any(int(row[k]) for k in ("damped", "visual", "wheel")):
                raise ValueError("请使用未校正的选点臂")
            cutoff = threshold * max(float(row["lambda_max"]), float(row["mean_weight"]) * int(row["total"]))
        else:
            if int(row["early"]) or int(row["projected"]):
                raise ValueError("旧版标定臂需要全量无投影谱")
            cutoff = effective_threshold(row, threshold, reference_weight)
        patches = candidates(gray, depth, noise_var, require_corners=require_corners)
        metrics = compare(gray, depth, patches, row, second, next_gray)
        results.append(dict(second=second, stamp=stamp, dt_ms=1000 * dt, next_ms=next_dt,
                            eigen=float(row["lambda_min"]),
                            cutoff=cutoff, **metrics))

    def summary(data):
        """按相同采样帧分别统计弱向响应比与退步帧数。"""
        stats = {"n": len(data)}
        for name in ("gain", "check"):
            weak, full = (np.array([f[p + "_" + name] for f in data]) for p in ("weak", "full"))
            valid = full > 0
            stats[name] = dict(valid=int(valid.sum()), worse=int((weak < full).sum()),
                               median_ratio=float(np.median(weak[valid] / full[valid])) if valid.any() else None)
        for key in ("weak", "full"):
            tracked = sum(f[key + "_tracked"] for f in data)
            attempted = sum(f[key + "_n"] for f in data)
            stats[key] = dict(tracked=tracked, attempted=attempted, rate=tracked / attempted if attempted else None)
        return stats

    return dict(noise_var=noise_var, threshold=threshold, reference_weight=reference_weight,
                corridor=summary([f for f in results if f["second"] < 115]),
                before_reversal=summary([f for f in results if f["second"] >= 180]),
                degenerate=summary([f for f in results if f["eigen"] < f["cutoff"]]), samples=results)


def main():
    """读取实测日志、长廊原包以及原生标定阈值，输出逐帧离线结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lambda-degenerate", type=float)
    mode.add_argument("--ratio-enter", type=float)
    parser.add_argument("--reference-weight", type=float, help="旧标定使用的激光参考逆方差和")
    parser.add_argument("--require-corners", action="store_true")
    args = parser.parse_args()
    if (args.lambda_degenerate is None) != (args.reference_weight is None):
        parser.error("旧版绝对阈值和参考权重必须成对提供")
    threshold = args.lambda_degenerate if args.ratio_enter is None else args.ratio_enter
    result = evaluate(args.bag, args.frames, threshold, args.reference_weight, require_corners=args.require_corners)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
