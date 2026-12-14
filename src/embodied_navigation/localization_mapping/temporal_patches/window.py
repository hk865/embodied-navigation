"""在相邻观测中查找有深度锚的纹理，检验其相对静态预测的运动。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera, transform_points
from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.localization_mapping.backend.visual import (
    VisualObservation, extract_visual_features,
)

# 邻帧在预测像素附近匹配 7×7 纹理块。搜索和深度邻域均以像素计。
_SEARCH = np.array(list(product(range(-6, 7), repeat=2)), dtype=np.int32)
_DEPTH = np.array(list(product(range(-3, 4), repeat=2)), dtype=np.int32)
_DEPTH_BAND = 0.15
_GAP_NS = 200_000_000


@dataclass(frozen=True)
class PatchFrame:
    """使用相机所在时刻的局部世界系作为公共参考系。"""

    visual: VisualObservation
    T_camera_world: np.ndarray
    camera: PinholeCamera
    depth: np.ndarray
    anchors: np.ndarray
    descriptors: np.ndarray


@dataclass(frozen=True)
class Verdict:
    """每个中心帧深度锚产生一条记录，供按体素复核。"""

    stamp_ns: int
    available_ns: int
    points_world: np.ndarray
    geometry: np.ndarray
    texture: np.ndarray
    occluded: np.ndarray
    missing: np.ndarray


def _projection(camera, T_camera_world, points):
    local = transform_points(T_camera_world, points)
    front = local[:, 2] > 0.1
    pixels = np.full((len(points), 2), -1, dtype=np.int32)
    pixels[front] = np.rint(camera.project(local[front])).astype(np.int32)
    return pixels, local[:, 2]


def make_frame(stamp_ns, gray, camera, T_camera_world, points_world):
    """每个可见像素取最近深度，在每个半米体素保留至多一个高对比度实测锚。"""
    K = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    # 此处复用关键帧描述子提取器，向其传入的点与相机位姿均已在世界系中。
    visual = VisualObservation(np.asarray(gray, np.float32), K, inverse_transform(T_camera_world), stamp_ns)
    pixels, z = _projection(camera, T_camera_world, points_world)
    height, width = visual.gray.shape
    x, y = pixels.T
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(depth, (y[valid], x[valid]), z[valid])
    features = extract_visual_features(SimpleNamespace(visual=visual), points_body=points_world, max_features=400)
    # 观测点与相机有基线差，中心帧也要排除可能投到前景纹理上的后墙锚。
    uv, predicted = _projection(camera, T_camera_world, features.points_body)
    area = uv[:, None, :] + _DEPTH
    visible = np.flatnonzero(depth[area[:, :, 1], area[:, :, 0]].min(axis=1) >= predicted - _DEPTH_BAND)
    keys = np.floor(features.points_body[visible] / 0.5).astype(np.int64)
    _, unique = np.unique(keys, axis=0, return_index=True)
    selected = visible[np.sort(unique)[:96]]
    return PatchFrame(visual, T_camera_world, camera, depth, features.points_body[selected],
                      features.descriptors[selected].astype(np.float32))


def _track(gray, pixels, reference):
    """零均值归一化互相关抵消局部增益与偏置，重复纹理没有唯一峰时弃权。"""
    blocks = np.lib.stride_tricks.sliding_window_view(gray, (7, 7))
    xy = pixels[:, None, :] + _SEARCH - 3
    samples = blocks[xy[:, :, 1], xy[:, :, 0]].reshape(len(xy), len(_SEARCH), 49)
    samples -= samples.mean(axis=2, keepdims=True)
    norm = np.sqrt(np.einsum('nsi,nsi->ns', samples, samples))
    score = np.einsum('nsi,ni->ns', samples, reference) / np.maximum(norm, 1e-6)
    score[norm <= 10.] = -1.
    best = np.argmax(score, axis=1)
    peak = score[np.arange(len(score)), best]
    delta = _SEARCH[best]
    close = (np.abs(_SEARCH - delta[:, None, :]) <= 1).all(axis=2)
    runner_up = np.where(close, -1., score).max(axis=1)
    reliable = (peak >= 0.78) & (peak - runner_up >= 0.09)
    return delta, reliable


def depth_evidence(points, target):
    """投影指定位置到留出的观测，区分近遮挡、同深度和远回波。"""
    pixels, z = _projection(target.camera, target.T_camera_world, points)
    h, w = target.depth.shape
    x, y = pixels.T
    # 搜索半径 6 像素，再留 3 像素容纳整块纹理。
    inside = (x >= 9) & (x < w - 9) & (y >= 9) & (y < h - 9)
    size = len(pixels)
    region = pixels[inside, None, :] + _DEPTH
    values = target.depth[region[:, :, 1], region[:, :, 0]]
    nearest = np.full(size, np.inf)
    nearest[inside] = values.min(axis=1)
    # 相邻像素的单次远回波可能穿过结构边缘，需要至少两个有效像素。
    sampled = np.zeros(size, dtype=bool)
    sampled[inside] = np.isfinite(values).sum(axis=1) >= 2
    hidden = nearest < z - _DEPTH_BAND
    clear = sampled & (nearest > z + _DEPTH_BAND)
    hit = np.abs(nearest - z) <= _DEPTH_BAND
    return pixels, hit, clear, hidden


def _compare(source, target):
    """按静态假设寻找纹理，只在同深度投影中估计带符号的剩余像移。"""
    pixels, hit, clear, hidden = depth_evidence(source.anchors, target)
    supported = np.zeros(len(pixels), dtype=bool)
    flow = np.zeros((len(pixels), 2))
    if hit.any():
        delta, ok = _track(target.visual.gray, pixels[hit], source.descriptors[hit])
        length = np.linalg.norm(delta, axis=1)
        supported[hit] = ok & (length <= 1.5)
        moving = ok & (length >= 3.)
        flow[np.flatnonzero(hit)[moving]] = delta[moving] / length[moving, None]
    return hit, clear, hidden, supported, flow


class PatchWindow:
    """前后三帧只产生延迟证据，不回填实时轨迹。"""

    def __init__(self):
        self.frames = deque(maxlen=7)

    def push(self, frame: PatchFrame) -> Verdict | None:
        if self.frames:
            gap = frame.visual.stamp_ns - self.frames[-1].visual.stamp_ns
            if gap <= 0 or gap > _GAP_NS:
                self.frames.clear()
        self.frames.append(frame)
        if len(self.frames) < 7:
            return None
        middle = self.frames[3]
        rows = [_compare(middle, other) for i, other in enumerate(self.frames) if i != 3]
        hit, clear, hidden, supported, flow = (np.asarray(x) for x in zip(*rows))
        # 独立运动的像移相对中心帧在时间两侧应反向，拒绝单侧误匹配。
        opposed = np.einsum('inc,jnc->ijn', flow[:3], flow[3:]).min(axis=(0, 1)) < -0.8
        texture = np.full(len(middle.anchors), 'unknown', dtype='<U8')
        texture[supported[:3].any(0) & supported[3:].any(0) & ~opposed] = 'support'
        texture[opposed & (supported.sum(0) == 0)] = 'anomaly'
        geometry = np.full(len(middle.anchors), 'unknown', dtype='<U8')
        geometry[hit[:3].any(0) & hit[3:].any(0) & ~clear.any(0)] = 'support'
        geometry[clear[:3].any(0) & clear[3:].any(0)] = 'anomaly'
        return Verdict(middle.visual.stamp_ns, frame.visual.stamp_ns, middle.anchors,
                       geometry, texture, hidden.sum(0), (~(hit | clear | hidden)).sum(0))
