"""只在有锚点的方向上查询图块。按物理面层屏蔽不随近面运动的虚像。"""

from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.lie import adjoint
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import sha256_file, load_json
from embodied_navigation.localization_mapping.midterm_map.visual_motion import VisualMotionProbe, FlowConfig, PatchView
from embodied_navigation.localization_mapping.continuous_surface.constraints import ORDER
from embodied_navigation.localization_mapping.continuous_surface.geometry import image_rows
from embodied_navigation.localization_mapping.continuous_surface.reference_views import ReferenceViews, Rig

from frozen_layers import load_masks, visual_exclusion


def reprojection_rows(points, T_body_camera, focal):
    """相机右扰动来自机体右扰动的伴随变换。保护器使用旋转在前的列顺序。"""
    k = adjoint(inverse_transform(T_body_camera))[:, ORDER]
    return np.stack([image_rows(points, np.broadcast_to(a, (len(points), 2)), focal) @ k
                     for a in np.eye(2)], axis=1)


class PatchLibrary:
    """按冻结图的物理面层索引可用于重投影的历史图块。"""
    def __init__(self, surface, folder, intrinsics):
        self.surface = surface
        self.folder = folder
        self.clear = None
        self.descriptors = None
        receipt = load_json(folder/"layers.json")
        if receipt["patches"] != sha256_file(folder/"patches.npz") or receipt["revision"] != surface.revision:
            raise ValueError("图块与冻结表面不同版")
        self.train = ReferenceViews.open(surface.root)
        self.poses = self.train.poses(surface.root/"photo.json")
        self.rig = self.train.rig
        f = self.rig.focal
        if not np.allclose(intrinsics, [f, f, self.rig.width*.5, self.rig.height*.5]):
            raise ValueError("当前实验仅比较相同标定的回访")
        # 纹理坐标 0 对应中心射线 0.5，光流使用图像数组坐标。
        camera = PinholeCamera(f, f, self.rig.width/2-.5, self.rig.height/2-.5)
        self.flow = VisualMotionProbe(camera, FlowConfig(window_px=17, pyramid_levels=2, min_zncc=.83))
        self.rays = Rig(self.rig.width//4, self.rig.height//4, f/4.).rays()
        self.catalog = dict(np.load(folder/"patches.npz"))
        # 在选宿主、光流和退化方向打分之前筛掉不可建锚的面，不改变激光信息阵。
        origins = self.poses[self.catalog["frame"], :3, 3]
        self.anchor_mask = self.surface.visual_anchors(self.catalog["tile"], origins, self.catalog["x"])
        self.starts = np.searchsorted(self.catalog["frame"], np.arange(len(self.poses)+1))
        self.read = lru_cache(maxsize=8)(self.image)
        frames = self.catalog["frame"]
        self.count = np.bincount(frames[self.catalog["valid"] & self.anchor_mask], minlength=len(self.poses))
        self.anchor_count = np.bincount(frames[self.anchor_mask], minlength=len(self.poses))

    def image(self, i):
        """读取指定历史图像供图块匹配。"""
        return cv2.imread(str(self.train.root/"rgb"/(self.train.keys[i]+".png")), cv2.IMREAD_GRAYSCALE)

    def screen(self):
        """以宿主射线查首交三角面。只剔除远层、共面边界内的近背板和低频风险，不要求每点都曾有角点跟踪。"""
        if self.clear is not None:
            return self.clear
        meta, masks, _ = load_masks(self.folder, refocus=True, spacing=True, boundary=True)
        if meta["revision"] != self.surface.revision:
            raise ValueError("筛选图块时地图已换版")
        c = self.catalog
        origin = self.poses[c["frame"], :3, 3]
        _, face, _ = self.surface.bvh.trace(origin, c["x"]-origin)
        self.clear = self.anchor_mask & ~visual_exclusion(masks, c["tile"], face)
        return self.clear

    def closest(self, camera, clean):
        """在满足面层条件的历史观测中查找邻近视角。"""
        d = np.linalg.norm(self.poses[:, :3, 3]-camera[:3, 3], axis=1)
        orientation = np.einsum("ijk,jk->i", self.poses[:, :3, :3], camera[:3, :3])
        count = self.count if clean == "confirmed" else self.anchor_count
        valid = (orientation > 2.75) & (d < 1.2) & (count >= 6)
        if not valid.any():
            return None
        return int(np.argmin(np.where(valid, d+2.*(3.-orientation), np.inf)))

    def observations(self, obs, pose, clean, radius=4.):
        """按给定位姿提取有锚点的图块对应，并限制搜索半径。"""
        camera = pose @ obs.T_body_camera
        i = self.closest(camera, clean)
        if i is None or obs.image is None:
            return None
        ids = np.arange(self.starts[i], self.starts[i+1])
        ids = ids[self.anchor_mask[ids]]
        c = self.catalog
        if clean == "confirmed":
            ids = ids[c["valid"][ids]]
        elif clean == "screened":
            ids = ids[self.screen()[ids]]
        if len(ids) < 4:
            return None
        # 回访相机可能已移动到玻璃或镜面的另一侧，历史宿主可见不保证当前可见。
        ids = ids[self.surface.visual_anchors(c["tile"][ids], camera[:3, 3], c["x"][ids])]
        if len(ids) < 4:
            return None
        # 激光图只提供近面可见性，图块匹配使用当前已到达图像。
        h, w = self.rig.height, self.rig.width
        z = self.surface.bvh.cast(camera, self.rays)[0].reshape(h//4, w//4)
        view = PatchView(obs.stamp_ns, obs.grayscale(), inverse_transform(camera),
                     cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST))
        world = c["x"][ids]
        good, _, delta = self.flow.track_static_patches(
            self.read(i), world, c["uv"][ids], np.ones(len(ids), bool), view,
        )
        keep = good & (np.linalg.norm(delta, axis=1) <= radius)
        if keep.sum() < 4:
            return None
        ids = ids[keep]
        local = transform_points(view.T_cam_odom, world[keep])
        j = reprojection_rows(local, obs.T_body_camera, self.rig.focal)
        return ids, j, -delta[keep].astype(float)

    def add(self, term, obs, pose, guard, config, analysis, clean, weak_only):
        """在相同的候选预算下比较普通角点与经多视角复核的物理锚点。"""
        batch = self.observations(obs, pose, "confirmed" if clean else "all")
        if batch is None:
            return term, 0, 0
        ids, j, r = batch
        quality = np.minimum(.99, .5+20*self.catalog["corner"][ids])
        variance = 1.+np.sum(r*r, axis=1)/2.25
        candidates = [guard.VisualPatchCandidate(k, self.catalog["x"][i], j[k], variance[k], quality[k])
                      for k, i in enumerate(ids)]
        selected, _ = guard.score_and_select_visual_patches(candidates, analysis, config)
        if len(selected) < 4:
            return term, 0, 0
        rows = [candidate.patch_id for candidate in selected]
        jacobian = j[rows].reshape(-1, 6)
        if weak_only:
            d = np.array([1./analysis.scale_l0_m]*3+[1.]*3)
            weak = analysis.weak_basis_Uw
            jacobian = ((jacobian*d) @ weak @ weak.T)/d
        if len(term.g) > 6:
            jacobian = np.pad(jacobian, ((0, 0), (0, len(term.g)-6)))
        lhs = jacobian.T/np.repeat(variance[rows], 2)
        updated = replace(term, H=term.H+lhs @ jacobian, g=term.g+lhs @ r[rows].ravel())
        contaminated = int((~self.catalog["valid"][ids[rows]]).sum())
        return updated, len(rows), contaminated
