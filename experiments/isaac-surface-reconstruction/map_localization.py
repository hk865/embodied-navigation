"""在冻结的首圈地图上定位另一段扫描。以相同初值逐帧比较激光、颜色和联合更新。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from observations import Rig, Training, beam_measurements, read_beams, read_rgb
from surface_adjust import unit
from surface_mesh import FirstReturn, load, texture_lookup


def plane_rows(point, normal):
    """对相机到世界的变换作右扰动，点面项作用在随相机运动的测量上。"""
    return np.column_stack([normal, np.cross(point, normal)])


def image_rows(point, gradient, focal):
    """保持地图点不动，重投影到本帧。右扰动使该点在相机系中反向运动。"""
    scaled = gradient * (focal / point[:, 2:])
    dz = -np.sum(scaled * point[:, :2], axis=1) / point[:, 2]
    return -plane_rows(point, np.column_stack([scaled, dz]))


def equations(jac, residual, sigma):
    """以各自传感器的残差单位做柯西加权，不将图像灰度与米直接相加。"""
    jac = jac.astype(np.float64)
    weight = 1./(sigma**2 + residual.astype(np.float64)**2)
    lhs = jac.T * weight
    return lhs @ jac, lhs @ residual, len(residual)


def geometry_terms(surface, pose, scan, level):
    """在指定尺度构造当前扫描相对固定面的几何残差与约束。"""
    xyz, origins = scan
    directions, distances = beam_measurements(xyz, origins)
    distance, face, _ = surface.bvh.cast(pose, directions, origins)
    gap = distances-distance
    usable = (face >= 0) & (np.abs(gap) < .105*level)
    ids = np.flatnonzero(usable)
    n = surface.normals[face[ids]] @ pose[:3, :3]
    cosine = (n*directions[ids]).sum(1)
    valid = np.abs(cosine) > .18
    delta = gap[ids][valid]*cosine[valid]
    return equations(plane_rows(xyz[ids][valid], n[valid]), delta, .009*level)


def grayscale(image):
    """把彩色观测转换为光度匹配所用的灰度图。"""
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)/255.


class View:
    """预计算查询帧的灰度金字塔和像素梯度。"""

    def __init__(self, rgb, levels):
        self.data = {}
        for scale, rig in levels.items():
            frame = cv2.resize(grayscale(rgb), (rig.width, rig.height), interpolation=cv2.INTER_AREA)
            low = cv2.GaussianBlur(frame, (7, 7), 1.20)
            grad = np.dstack([cv2.Sobel(low, cv2.CV_32F, x, 1-x, ksize=3, scale=.125) for x in (1, 0)])
            self.data[scale] = low, grad


class FixedMap:
    """用网格首交提供深度。纹理与面元是并列的颜色预测源。"""

    def __init__(self, model, rig, color):
        self.bvh = FirstReturn(load(model / "painted.npz"))
        mesh = self.bvh.mesh
        a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
        self.normals = unit(np.cross(b-a, c-a))
        self.levels = {s: Rig(rig.width//s, rig.height//s, rig.focal/s) for s in (4, 2)}
        self.rays = {s: camera.rays() for s, camera in self.levels.items()}
        self.color = color
        if color == "baked":
            self.uv = np.load(model/"baked"/"uv.npy")
            self.atlas = cv2.cvtColor(cv2.imread(str(model/"baked"/"atlas.png")), cv2.COLOR_BGR2RGB)
        elif color != "none":
            from appearance_eval import Render
            self.raster = {s: Render(model, color, camera) for s, camera in self.levels.items()}

    def image_terms(self, pose, view, scale):
        """在给定位姿和尺度上计算固定地图的图像约束。"""
        rays = self.rays[scale]
        frame, grad = view.data[scale]
        depth, face, uv = self.bvh.cast(pose, rays)
        depth = depth.reshape(frame.shape)
        if self.color == "baked":
            gray = grayscale(texture_lookup(self.atlas, self.uv, face, uv, frame.shape))
            hit = depth > .10
        else:
            rgb, _, alpha = self.raster[scale].image(pose)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            hit = (depth > .10) & (alpha > .70)
        # 忽略视野边缘和未知背景。先低通再按固定间距采样，减少相邻像素的重复权重。
        inside = cv2.erode(hit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        stride = 8//scale
        mask = np.zeros_like(inside)
        mask[1:-1:stride, 1:-1:stride] = True
        selected = inside & mask & ((grad**2).sum(2) > .000025)
        delta = frame[selected]-cv2.GaussianBlur(gray, (7, 7), 1.20)[selected]
        point = rays[selected]*depth[selected, None]
        rows = image_rows(point, grad[selected], self.levels[scale].focal)
        return equations(rows, delta, .055)


def refine(surface, initial, scan, view, use_range, range_steps):
    """在一个查询帧上重线性化，不改变冻结地图。"""
    pose = initial.copy()
    n_laser, n_visual = 0, 0
    for i, scale in enumerate([4]*5+[2]*5):
        level = (4., 3., 2., 1.5, 1.25, 1., 1., 1., 1., 1.)[i]
        h = np.zeros((6, 6))
        rhs = np.zeros(6)
        if use_range:
            h, rhs, n_laser = geometry_terms(surface, pose, scan, level)
        if view is not None and i >= range_steps:
            b, y, n_visual = surface.image_terms(pose, view, scale)
            h += b
            rhs += y
        eig = np.linalg.eigvalsh(h)
        if eig[0] <= 1.e-8 * eig[-1]:
            return initial, dict(accepted=False, reason="rank", step=i, rays=n_laser, pixels=n_visual)
        update = np.linalg.solve(h, -rhs)
        step_size = max(1., np.linalg.norm(update[:3])/.065, np.linalg.norm(update[3:])/.025)
        pose = pose @ se3_exp(update/step_size)
    return pose, dict(accepted=True, rays=n_laser, pixels=n_visual)


def propagate(previous, odom, current):
    """将上一帧的地图校正左乘到当前里程计，保持局部相对位姿。"""
    return previous @ (inverse_transform(odom) @ current)


def run(args):
    """从同一初始状态比较纯几何、纯颜色和联合定位。"""
    cv2.setNumThreads(2)
    query = Training.open(args.capture)
    initial = query.poses(args.initial)
    surface = FixedMap(args.model, query.rig, args.color)
    color = args.color != "none"
    args.out.mkdir(exist_ok=False, parents=True)
    corrected, log = {}, {}
    start = time.perf_counter()
    for i in range(0, len(query.keys), args.stride):
        k = query.keys[i]
        scan = read_beams(args.capture, k) if not args.image_only else None
        view = View(read_rgb(args.capture, k), surface.levels) if color else None
        guess = initial[i]
        if args.propagate and i:
            previous = i-args.stride
            guess = propagate(np.asarray(corrected[query.keys[previous]]), initial[previous], guess)
        pose, report = refine(surface, guess, scan, view, not args.image_only, args.range_steps)
        corrected[k], log[k] = pose.tolist(), report
        if i % (20 * args.stride) == 0:
            print(i, report, round(time.perf_counter()-start, 2), flush=True)
    files = [args.model/"painted.npz", args.initial, args.capture/"training.json"]
    if color:
        files.append(args.model/args.color/("atlas.png" if args.color == "baked" else "parameters.npz"))
    atomic_write_json(args.out/"poses.json", corrected)
    atomic_write_json(args.out/"statistics.json", dict(steps=log, seconds=time.perf_counter()-start,
                      image=args.color, laser=not args.image_only, propagate=args.propagate,
                      range_steps=args.range_steps, inputs=list(map(sha256_file, files))), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "initial", "model", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--color", choices=["none", "baked", "view", "view_range", "aligned"], default="none")
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--propagate", action="store_true")
    parser.add_argument("--range-steps", type=int, choices=range(10), default=0)
    options = parser.parse_args()
    if options.image_only and options.range_steps:
        parser.error("仅视觉组不能预先使用测距校正")
    if options.image_only and options.color == "none":
        parser.error("仅视觉校正必须指定颜色预测源")
    run(options)
