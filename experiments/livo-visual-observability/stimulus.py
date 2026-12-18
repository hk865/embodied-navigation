"""独立生成未参与选点的受控位姿误差和光度观测。"""

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.localization_mapping.backend.registration import estimate_normals

CAM = PinholeCamera(607.79772949218, 607.83526613281, 328.79772949218, 245.53321838378)
RCL = np.array([[0.0722207, -0.997387, -0.0020542],
                [0.521005, 0.039482, -0.85264], [0.850493, 0.060508, 0.522494]])
TCL = np.array([-0.0442358, -0.411712, 0.168568])
OFFSETS = np.array([[-2, -2], [2, -2], [-2, 2], [2, 2]])
SCALE = np.array([1., 1., 1., 0.25, 0.25, 0.25])
SIGMA = 2.
COMMON = 2.


def cloud_rows(p, n):
    return np.hstack((n, np.cross(p, n))) * SCALE


def synthetic(scene, rng, step=1.):
    # 相机向走廊前方。平面 x=±1.5，y=±1.2 米。
    normals = np.tile(np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]), (64, 1))
    scan = rng.uniform([-1.5, -1.2, 1.], [1.5, 1.2, 8.], (len(normals), 3))
    scan = np.where(normals != 0, normals * [1.5, 1.2, 1], scan)
    lidar = cloud_rows(scan, normals)
    u, v = np.meshgrid(np.arange(60, 620, 48), np.arange(50, 450, 48))
    uv = np.stack((u.ravel(), v.ravel()), axis=1)
    dirs = CAM.backproject(uv[:, 0], uv[:, 1], 1.)
    background = np.minimum(1.5 / np.abs(dirs[:, 0]), 1.2 / np.abs(dirs[:, 1]))
    # 方向接近前消失点时无可用深度。
    ok = background < 9
    uv, background = uv[ok], background[ok]
    u, v = uv.T
    mask = (u < 230) & (v > 80) & (v < 410)
    moving = mask & (scene in ("crossing", "restart"))
    depth = np.where(moving, 2., background)
    previous = background if scene == "crossing" else depth
    hist = previous[:, None] + rng.normal(0, 0.025, (len(uv), 4))
    hist[rng.random(hist.shape) < (0.7 if scene == "occlusion" else 0.25)] = 0.
    if scene == "occlusion":
        # 已见更近回波时遮挡旧面，不将旧面当作穿空。
        depth[mask] = 0
    pixels = uv[:, None, :] + OFFSETS
    amplitude = np.where(moving, 75., rng.uniform(12., 52., len(uv)))
    if scene == "weak_texture":
        amplitude[:] = 0.8
    angle = rng.uniform(-np.pi, np.pi, len(uv))
    freq = rng.uniform(.10, .26, len(uv))
    if scene == "periodic":
        freq[:] = 2*np.pi / 4
        angle[:] = 0.
    k = np.stack([np.cos(angle), np.sin(angle)], axis=1) * freq[:, None]
    phase = rng.uniform(-np.pi, np.pi, (len(uv), 1))
    a = phase + np.sum(OFFSETS * k[:, None], axis=2)
    gradient = (amplitude[:, None] * np.cos(a))[..., None] * k[:, None]
    true_depth = np.maximum(1., depth)
    flow = displacement(pixels, np.broadcast_to(true_depth[:, None], a.shape), rng, step)
    flow.delta[moving, :, 0] += 2.5
    shifted = a + np.sum(k[:, None] * flow.delta, axis=2)
    z = amplitude[:, None] * (np.sin(shifted) - np.sin(a))
    measured = true_depth[:, None] * (1 + rng.normal(0, .18 if scene == "depth" else .01, (len(uv), 1)))
    return finish(rng, lidar, uv, pixels, measured, gradient, z, flow.state, depth > 0,
                  moving, hist, depth, exposure=15. if scene == "exposure" else 3.)


def displacement(pixels, depth, rng, step):
    # 不使用线性化观测生成响应，保持前向投影与选点的求导过程分离。
    state = rng.normal(0., 0.004, 6)
    state[2] *= 2.5
    state *= step
    transform = se3_exp(state * SCALE)
    pts = CAM.backproject(pixels[..., 0], pixels[..., 1], depth)
    delta = CAM.project(pts @ transform[:3, :3].T + transform[:3, 3]) - pixels
    return SimpleNamespace(state=state, delta=delta)


def snapshot(path, rng, step=1.):
    with np.load(path) as raw:
        gray = gaussian_filter(raw["gray"].astype(float), 1.)
        depth = raw["z"] / 1000.
        cloud = raw["lidar"] @ RCL.T + TCL
        clock = raw["stamps"]
    cloud = cloud[np.linalg.norm(cloud, axis=1) < 12.]
    normals = estimate_normals(cloud, cKDTree(cloud))
    idx = rng.choice(len(cloud), 256, replace=False)
    lidar = cloud_rows(cloud[idx], normals[idx])
    u, v = np.meshgrid(np.arange(36, 610, 32), np.arange(36, 450, 32))
    uv = np.stack((u.ravel(), v.ravel()), axis=1)
    pixels = uv[:, None] + OFFSETS
    x, y = pixels.transpose(2, 0, 1)
    z = depth[y, x]
    mask = (z.min(1) > 0.7) & (z.max(1) < 6) & (np.ptp(z, axis=1) < .10)
    z = np.maximum(z, .7)
    gy, gx = np.gradient(gray)
    gradient = np.stack((gx[y, x], gy[y, x]), axis=-1)
    flow = displacement(pixels, z, rng, step)
    cx, cy = (pixels + flow.delta).transpose(2, 0, 1)
    # 预先固定边界。扰动超出采样域则报告夹具失效，不能让真值影响选点。
    if not np.all((cx >= 1) & (cx < 639) & (cy >= 1) & (cy < 479)):
        raise ValueError("projection outside fixed margin")
    response = map_coordinates(gray, [cy, cx], order=1) - gray[y, x]
    scene = finish(rng, lidar, uv, pixels, z, gradient, response, flow.state,
                   mask, None, None, None)
    scene.skew_ms = (clock[2] + 50000000 - clock[1]) / 1e6
    return scene


def finish(rng, lidar, uv, pixels, measured, gradient, response, state, valid,
           moving, history, depth, exposure=3.):
    # 先生成公共噪声和独立像素噪声，再将候选输入与盲评字段隔离。
    response += rng.normal(0., SIGMA, response.shape)
    response += rng.normal(0., COMMON, (len(uv), 1))
    response += rng.normal(0., exposure)
    y = lidar @ state + rng.normal(0., .02, len(lidar))
    cell = (uv[:, 0] // 160 + (uv[:, 1] // 120) * 4).astype(int)
    points = CAM.backproject(pixels[..., 0], pixels[..., 1], measured)
    valid &= np.all(np.sum(gradient**2, axis=2) > 1.e-10, axis=1)
    return SimpleNamespace(points=points, gradient=gradient, cell=cell, valid=valid,
                           moving=moving, history=history, depth=depth, lidar=lidar,
                           lidar_obs=y, truth=state, photo_obs=response, skew_ms=None)
