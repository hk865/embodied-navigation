"""在激光弱方向上，以历史图像的独立分块估计与验证有限幅度的重定位。"""

from functools import lru_cache

import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.localization_mapping.backend.visual import create_cv_detector, descriptor_indices
from embodied_navigation.localization_mapping.continuous_surface.constraints import ORDER
from embodied_navigation.localization_mapping.surface_trust import SurfaceTrust

from frozen_layers import load_masks, visual_exclusion
from photometric_factors import reprojection_rows
from visual_recovery import robust_increment


class Descriptors:
    """历史宿主按需计算，当前帧只保留一个试验段供同输入的多臂对照。"""

    def __init__(self, library):
        self.lib = library
        self.cam = library.flow.camera
        self.detector = create_cv_detector("sift", 600)
        self.host = lru_cache(maxsize=24)(self._host)
        self.queries = {}
        self.masks = None

    def extract(self, gray):
        """从灰度观测提取局部关键点和描述子。"""
        kp, desc = self.detector.detectAndCompute(gray, None)
        if not kp:
            return np.empty((0, 2)), np.empty((0, 128), np.float32)
        return np.asarray([p.pt for p in kp]), desc

    def _host(self, i):
        lib = self.lib
        pose = lib.poses[i]
        uv, feat = self.extract(lib.read(i))
        if not len(uv):
            return feat, np.empty((0, 3)), np.empty(0, int)
        rays = self.cam.backproject(*uv.T, 1.)
        depth, face, _ = lib.surface.bvh.cast(pose, rays)
        world = transform_points(pose, rays*depth[:, None])
        # 描述子独立于历史图块库，必须在匹配前复核自身的宿主。
        solid = lib.surface.trust_for_faces(face) == SurfaceTrust.SOLID
        good = solid & (depth >= .35) & (depth <= 14.)
        return feat[good], world[good], face[good]

    def gather(self, obs, camera, mode):
        """按当前视角收集历史图像中的匹配观测。"""
        if obs.image is None:
            return None
        lib = self.lib
        distance = np.linalg.norm(lib.poses[:, :3, 3]-camera[:3, 3], axis=1)
        turn = 3.-np.einsum("ijk,jk->i", lib.poses[:, :3, :3], camera[:3, :3])
        eligible = (turn < .4) & (distance < 1.8)
        if not eligible.any():
            return None
        if obs.stamp_ns not in self.queries:
            if len(self.queries) >= 16:
                self.queries.clear()
            self.queries[obs.stamp_ns] = self.extract(obs.grayscale())
        uv, feat = self.queries[obs.stamp_ns]
        top = np.argsort(distance+2.*turn, kind="stable")
        candidates = top[eligible[top]][:1 if mode == "single" else 3]
        pairs = []
        for i in candidates:
            desc, world, face = self.host(int(i))
            a, b = descriptor_indices(feat, desc, False, .78)
            if not len(a):
                continue
            # 回访侧可能新增玻璃或镜面遮挡，所有重定位策略都只接收当前可见的实体。
            cells = lib.surface.tile[face[b]]
            valid = lib.surface.visual_anchors(cells, camera[:3, 3], world[b])
            if mode == "screened":
                if self.masks is None:
                    meta, self.masks, _ = load_masks(lib.folder, refocus=True, spacing=True, boundary=True)
                    if meta["revision"] != lib.surface.revision:
                        raise ValueError("光路图与当前版本不符")
                valid = valid & ~visual_exclusion(self.masks, cells, face[b])
            if not valid.any():
                continue
            a, b = a[valid], b[valid]
            # 多宿主或同像素不同方向的描述子不能重复计票。优先保留描述子距离最小者。
            cost = np.sum((feat[a]-desc[b])**2, axis=1)
            pairs.append(np.column_stack([cost, uv[a], world[b]]))
        if not pairs:
            return None
        data = np.vstack(pairs)
        data = data[np.argsort(data[:, 0], kind="stable")]
        keep = np.unique(np.rint(data[:, 1:3]), axis=0, return_index=True)[1]
        return data[keep, 1:3], data[keep, 3:]


def bounded_component(step, addition):
    """只缩放新的弱方向增量。强方向的几何提议保持原值。"""
    fraction = 1.
    for group, radius in ((slice(0, 3), .02), (slice(3, 6), .06)):
        a = addition[group]
        x = step[group]
        limit = radius**2 - x @ x
        if limit < 0.:
            return step
        if a @ a > 0.:
            projection = a @ x
            upper = (np.sqrt(projection**2 + limit*(a @ a))-projection)/(a @ a)
            fraction = min(fraction, .95*upper)
    result = step.copy()
    result[:6] += fraction*addition
    return result


def optimize(camera, obs, pose, step, analysis, measured, points, robust=False, history=()):
    """分开空间拟合和复核，仅在复核区域也支持完整解并且限幅后仍有增益时放行。"""
    weak = analysis.weak_basis_Uw
    basis = np.asarray([1./analysis.scale_l0_m]*3+[1.]*3)[:, None]*weak

    current = len(points)
    transforms = [obs.T_body_camera]
    ranges = [slice(0, current)]
    for _, native_camera, uv, xyz in history:
        transforms.append(inverse_transform(obs.native) @ native_camera)
        ranges.append(slice(len(points), len(points)+len(xyz)))
        points = np.concatenate((points, xyz))
        measured = np.concatenate((measured, uv))

    def project(update):
        body = pose @ se3_exp(update[ORDER])
        local = np.vstack([transform_points(inverse_transform(body @ mount), points[part])
                           for mount, part in zip(transforms, ranges)])
        errors = camera.project(local)-measured
        return local, errors, np.linalg.norm(errors, axis=1)

    def rows(local, mask):
        return np.concatenate([reprojection_rows(local[part][mask[part]], mount, camera.fx)
                               for mount, part in zip(transforms, ranges) if mask[part].any()]) @ basis

    local, residual, first = project(step)
    valid = (local[:, 2] > .25) & (first < 160.)
    cells = (measured//32).astype(int)
    if history:
        reserved = np.arange(len(points)) < current
    else:
        reserved = (cells[:, 0]+2*cells[:, 1]) % 3 == 0
    fit = valid & ~reserved
    held = valid & reserved
    if fit.sum() < 8 or held.sum() < 4 or np.unique(cells[held], axis=0).shape[0] < 3:
        return step, 0
    if np.median(first[fit]) < 1.35:
        return step, 0
    full = step.copy()
    for width in (3., 1.5, 1., 1.):
        jac = rows(local, fit)
        trials = (192 if width == 3. else 48) if robust else 32
        sample = max(2, (weak.shape[1]+1)//2) if robust else 4
        adjustment = robust_increment(jac/width, residual[fit]/width, obs.stamp_ns, trials, sample)
        full[:6] += basis @ adjustment
        if np.linalg.norm(full[:3]) > .2 or np.linalg.norm(full[3:6]) > .6:
            return step, 0
        local, residual, final = project(full)
        if np.any(local[valid, 2] <= .15):
            return step, 0
    inlier = final <= 2.
    if robust:
        # 对每个保留的对应都计入截断损失，额外要求复核证据在画面上分散。
        gain = np.minimum(1., (first/3.)**2)-np.minimum(1., (final/3.)**2)
        if (np.sum(inlier & fit) < 8 or np.sum(inlier & held) < 5
                or len(np.unique(cells[inlier & held], axis=0)) < 4
                or gain[held].mean() < .08 or gain[fit].mean() < .08):
            return step, 0
    elif (inlier[fit].mean() < .6 or inlier[held].mean() < .7
          or np.median(final[held]) > .45*np.median(first[held])):
        return step, 0
    # 只认可测量能约束的弱轴。两像素误差下最不利方向的一阶标准差不得超过两厘米。
    useful = inlier & fit
    information = rows(local, useful)
    if np.linalg.svd(information.reshape(-1, weak.shape[1]), compute_uv=False)[-1] < 100.:
        return step, 0
    revised = bounded_component(step, full[:6]-step[:6])
    limited = project(revised)[2]
    if robust:
        improvement = np.log1p((first[held]/3.)**2)-np.log1p((limited[held]/3.)**2)
        if improvement.mean() <= 0.:
            return step, 0
    elif np.median(limited[held]) >= np.median(first[held]):
        return step, 0
    return revised, int((inlier & valid).sum())


def proposal(library, obs, pose, step, analysis, mode, archive):
    """在激光弱方向上提出有限位移，并用独立图块复核。"""
    if library.descriptors is None:
        library.descriptors = Descriptors(library)
    data = library.descriptors
    screened = mode in ("screened", "sequence_screened", "regions_screened")
    batch = data.gather(obs, pose @ obs.T_body_camera, "screened" if screened else mode)
    if batch is None:
        return step, 0
    sequence = mode.startswith("sequence")
    past = []
    if sequence:
        past = [x for x in archive if obs.stamp_ns-x[0] <= 800_000_000]
        archive.append((obs.stamp_ns, obs.native @ obs.T_body_camera, *batch))
        if not past:
            return step, 0
    return optimize(data.cam, obs, pose, step, analysis, *batch,
                    robust=sequence or mode.startswith("regions"), history=past)
