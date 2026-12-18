"""按相机射线解析渲染有已知几何的平面，隔离验证图案和观测失配。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.perception import dynamic_slam_ablation as scene

from .archive import Observation, aligned_index
from .pairs import decisions, pair_views
from .support import Visibility, directions, observe_planes


CASES = {
    "oblique": "斜平面静态重投影",
    "false_free": "静态纹理，注入错误的激光穿空票",
    "removed": "旧面移走，后方露出异纹理表面",
    "periodic": "旧面移走，背景周期纹理具有相同视差相位",
    "slow": "每秒平移两厘米，前表面仍占据",
    "wall": "距背景墙二十厘米，前物体移走",
    "near_wall": "距背景墙五厘米，前物体移走",
    "occlusion": "中间一次遮挡后静态面重新可见",
    "occluded": "持续被前景遮挡",
    "mixed": "同帧实测视线混有近远深度",
    "flat": "灰墙，无足够纹理",
    "exposure": "增益和亮度适度改变",
    "light": "亮度强烈改变",
    "behind": "表面在镜头背面",
    "narrow": "近平行掠射",
    "same": "纯旋转无基线",
    "shift": "共同位姿横移两厘米",
    "late": "相机时间偏差八毫秒",
    "absent": "缺失所有回波",
}


def synthetic_view(case, k, plane):
    """渲染假设的当前可见物理面，单独给出有误差的估计位姿及激光观测。"""
    camera = PinholeCamera(480., 480., 95.5, 79.5)
    location = np.array([0. if case == "same" else .12 * k, 0., 0.])
    yaw = (180. if case == "behind" else -5. * k if case in ("oblique", "same") else 0.)
    r = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    v, u = np.mgrid[:160, :192]
    dirs = camera.backproject(u, v, 1.) @ r.T
    # 所有距离均为沿光轴方向的米数。控制三维表面消失、暂时遮挡及贴墙移动。
    depths = {"removed": 4.5, "periodic": 4.5, "wall": 3.2, "near_wall": 3.05,
              "occluded": 1.8, "occlusion": 1.8 if k == 1 else 3.}
    z = depths.get(case, 3.) if k else 3.
    c = np.array([0., 0., z])
    n = plane[3:6]

    def surface(rays):
        den = rays @ n
        scale = np.divide((c - location) @ n, den, out=np.zeros_like(den), where=np.abs(den) > 1e-8)
        return location + rays * scale[..., None]

    points = surface(dirs)
    x, y = points[..., 0], points[..., 1]
    if case == "periodic":
        texture = 128. + 50. * np.sin(2*np.pi*x*3./z/.04) + 35. * np.cos(2*np.pi*y*3./z/.05)
    else:
        motion = k * .02 if case == "slow" else 0.
        texture = scene._actor_texture((x-motion)*6., y*6., textured=case != "flat")
        if z != 3.:
            texture = scene._actor_texture(y*9. + .13, -x*7., textured=True)
    if k and case == "light":
        texture += 80.
    if k and case == "exposure":
        texture = .85 * texture + 28.
    image = np.clip(np.rint(texture), 0., 255.).astype(np.uint8)
    line = plane[:3] - location
    q = surface(line[None, :] + np.array([[0., 0., 0.], [.01, -.01, 0.], [-.01, .01, 0.]]))
    if case == "mixed" and k:
        q = np.concatenate([q, location + line[None, :] * 1.5])
    if case == "absent":
        q = q[:0]
    bias = np.array([.02 if case == "shift" and k else 0., 0., 0.])
    origin = location + bias
    return Observation(float(k), origin, origin + [.03, 0., 0.], r.T, camera, image, q + bias)


def evaluate(case):
    """测试纹理臂对控制的几何投票输入的反应，几何组本身不在本试验重估。"""
    n = directions(np.array([1.4 if case == "oblique" else 0., 0., 1.]))
    if case == "narrow":
        n = directions(np.array([1., 0., .04]))
    planes = np.array([[0., 0., 3., *n, 0., 0., 3., .25, .12, 40.]])
    times = (2. - np.arange(23, -1, -1) * .25)[None, :]
    votes = np.zeros((1, 24), np.uint8)
    codes = {"false_free": (1, 2, 2), "removed": (1, 2, 2), "periodic": (1, 2, 2),
             "wall": (1, 0, 0), "near_wall": (1, 1, 1), "occlusion": (1, 3, 1),
             "occluded": (1, 3, 3), "mixed": (1, 0, 0), "absent": (0, 0, 0)}
    votes[0, [15, 19, 23]] = codes.get(case, (1, 1, 1))
    geo = np.array([case in ("false_free", "periodic")])
    samples = np.arange(3.)
    aligned = aligned_index(samples + (.008 if case == "late" else 0.), samples, 2.)
    views, state = [], []
    for k in range(3):
        if aligned[k] < 0:
            state.append(Visibility.MISSING.name)
            continue
        obs = synthetic_view(case, k, planes[0])
        view = observe_planes(obs, planes, votes[:, 15+4*k], np.array([True]))
        state.append(Visibility(view.state[0]).name)
        views.append((k, view))
    pairs, _ = pair_views(planes, views, 2.)
    result = decisions(geo, (votes == 2).sum(axis=1), times, votes, pairs)
    stats = {k: bool(result[k][0]) for k in ("pair", "usable", "reappeared", "conflict",
                                             "defer", "defer_twice", "strengthen", "h", "enhanced")}
    return dict(label=CASES[case], g=bool(geo[0]), state=state, **stats,
                reference=pairs["ref"].tolist() if pairs else [],
                comparison=pairs["cur"].tolist() if pairs else [],
                qualified=pairs["usable"].tolist() if pairs else [],
                matched=pairs["repeat"].tolist() if pairs else [],
                zncc=pairs["zncc"].tolist() if pairs else [],
                translate=pairs["translate_zncc"].tolist() if pairs else [],
                raw_mae=pairs["mae"].tolist() if pairs else [],
                centered=pairs["centered"].tolist() if pairs else [])
