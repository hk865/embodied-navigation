"""固定相机或匀速平移时，模拟短窗中可见和不可见的纹理锚。"""

from collections import Counter

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera

from .window import PatchWindow, make_frame


def observations(scenario, camera_step_px, seed):
    """假定相机每帧侧移指定像素所对应的米制位移，使用时变曝光。"""
    camera = PinholeCamera(155., 155., 64., 48.)
    plane_z = 3.1
    rng = np.random.default_rng(seed)
    texture = rng.uniform(30., 215., size=(96, 128))
    if scenario == "untextured":
        texture[:] = 100.
    if scenario == "repeated":
        texture = np.tile(texture[:, :3], (1, texture.shape[1] // 3 + 1))[:, :128]
    for index in range(-3, 4):
        matrix = np.eye(4)
        matrix[0, 3] = -index * camera_step_px * plane_z / camera.fx
        displacement = 3 if scenario == "tangential" else 0
        gray = np.roll(texture, index * (displacement - camera_step_px), axis=1)
        gray = gray * (1. + 0.04 * index) + 2. * index
        anchor = np.array([[0., 0., plane_z]])
        if index and scenario == "occluded":
            anchor[0, 2] -= 0.60
        if index and scenario == "missing":
            anchor = np.empty((0, 3))
        if index and scenario == "transient":
            anchor = np.array([[0., 0., 3.4], [0., 0.03, 3.4]])
        yield make_frame((10 + index) * 100_000_000, gray, camera, matrix, anchor)


def synthetic_report():
    """分别统计模拟查询点的深度和纹理判定，不用未知样本填补成功数。"""
    report = {}
    for scenario in ("stationary", "tangential", "occluded", "missing", "transient", "repeated", "untextured"):
        for camera_step in (0, 2):
            counts = Counter()
            for seed in range(16):
                window = PatchWindow()
                for frame in observations(scenario, camera_step, seed):
                    verdict = window.push(frame)
                if not len(verdict.points_world):
                    counts["no_anchor"] += 1
                for geometric, visual in zip(verdict.geometry, verdict.texture):
                    counts[f"{geometric}/{visual}"] += 1
            report[f"{scenario}_{camera_step}px"] = dict(counts)
    return report
