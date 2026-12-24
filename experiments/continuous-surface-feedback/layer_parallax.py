"""固定激光前层，用多视角图块比较前层、远层和镜面虚像的运动。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.localization_mapping.midterm_map.visual_motion import centered_patches
from observations import read_rgb
from surface_adjust import unit

# 深度比例是前层深度除以假设深度。前后两个方向均搜索，避免单边选择偏置。
RATIOS = np.arange(1, 35, dtype=np.float32)*.05
FRONT = 19


def neighbors(poses, i):
    """选取不同位置的共视候选。纯旋转无论转角多大，都不能证明远层视差。"""
    v = poses[:, :3, 3]-poses[i, :3, 3]
    length = np.linalg.norm(v, axis=1)
    angle = poses[:, :3, 2] @ poses[i, :3, 2]
    side = np.linalg.norm(np.cross(v, poses[i, :3, 2]), axis=1)
    eligible = (angle > .78) & (length > .085) & (length < 1.1)
    chosen = []
    for target in (.18, .35, .55, .28):
        cost = np.abs(side-target)+.12*length+1.35*(1-angle)
        if not eligible.any():
            break
        j = np.argmin(np.where(eligible, cost, np.inf))
        chosen.append(j)
        eligible &= np.linalg.norm(v-v[j], axis=1) > .115
    return chosen


def layout(gray):
    """每个影像小窗保留一个显著结构，含角点与直边。前者才用于点跟踪。"""
    c = cv2.cornerMinEigenVal(gray, 5, ksize=3)
    gx, gy = [cv2.Sobel(gray, cv2.CV_32F, k, 1-k, ksize=3, scale=.125) for k in (1, 0)]
    metric = c + (gx*gx+gy*gy)*.045/255**2
    v, u = np.mgrid[:gray.shape[0], :gray.shape[1]]
    ids = np.flatnonzero((metric > .000018) & (metric == cv2.dilate(metric, np.ones((5, 5), np.uint8)))
                         & (u >= 6) & (u+6 < gray.shape[1]) & (v >= 6) & (v+6 < gray.shape[0]))
    rank = ids[np.argsort(-metric.ravel()[ids])]
    cells = (v.ravel()[rank]//9)*gray.shape[1]+u.ravel()[rank]//9
    take = rank[np.unique(cells, return_index=True)[1]]
    return np.c_[u.ravel()[take], v.ravel()[take]].astype(np.float32), c.ravel()[take]


def mirror_depth(bvh, origin, points, normals):
    """在已测表面上反射成像射线。二次交点仅检验视差，不把虚像写成占用。"""
    ray = unit(points-origin)
    direction = ray-2.*(ray*normals).sum(1)[:, None]*normals
    length, face, _ = bvh.trace(points+.03*direction, direction)
    length += .03
    distance = np.linalg.norm(points-origin, axis=1)
    return np.where((face >= 0) & (length > .15), distance/(distance+length), -1.)


def project(point, relative, camera, ratios):
    """两视角的相对光心运动决定视差。乘深度比例后平移缩放，转动项保持不变。"""
    rays = (point @ relative[:3, :3].T)[:, None, :]+ratios[:, :, None]*relative[:3, 3]
    z = rays[:, :, 2]
    uv = rays[:, :, :2]*(camera.focal/np.maximum(z, .05))[:, :, None]
    uv += np.array([camera.width/2-.5, camera.height/2-.5], np.float32)
    return uv.astype(np.float32), z


@dataclass
class Frame:
    """参与分层视差比较的单个标定视角。"""
    gray: np.ndarray
    sheet: np.ndarray


class Sweep:
    """以激光首交为基准，在多视角图块上搜索候选光学层。"""
    def __init__(self, train, poses, bvh, graph):
        self.train = train
        self.poses = poses
        self.bvh = bvh
        self.graph = graph
        self.rig = train.rig
        self.rays = train.rig.rays(2)
        self.by_face = graph.sheet[graph.tile]
        self.load = lru_cache(maxsize=36)(self.frame)

    def frame(self, i):
        """读取指定视角及对应的投影信息。"""
        rgb = read_rgb(self.train.root, self.train.keys[i])
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        _, face, _ = self.bvh.cast(self.poses[i], self.rays)
        sheet = np.where(face >= 0, self.by_face[face], -1).reshape(self.rays.shape[:2])
        return Frame(gray, sheet)

    def compare(self, i, j, x, base, sheet, ratios):
        """每个假设都要求新视线仍穿过同一物理面，前层遮挡和视差不足单独拒判。"""
        target = self.load(j)
        transform = (inverse_transform(self.poses[j]) @ self.poses[i]).astype(np.float32)
        uv, z = project(x, transform, self.rig, ratios)
        u, v = uv.transpose(2, 0, 1)
        h, w = target.gray.shape
        visible = ((z > .25) & (u >= 5) & (u+5 < w) & (v >= 5) & (v+5 < h))
        s = target.sheet[np.clip(np.rint(v*.5).astype(int), 0, (h-1)//2),
                         np.clip(np.rint(u*.5).astype(int), 0, (w-1)//2)]
        valid = visible & (s == sheet[:, None])
        motion = np.linalg.norm(uv[:, 0]-uv[:, FRONT], axis=1)
        valid &= ((motion >= 4.) & (motion <= 45.) & valid[:, FRONT])[:, None]
        row, col = np.where(valid)
        score = np.zeros(valid.shape, np.float32)
        # OpenCV remap 对单次输出行数有短整型限制。
        for k in range(0, len(col), 24000):
            a, b = row[k:k+24000], col[k:k+24000]
            patch = centered_patches(target.gray, uv[a, b], 4)
            norm = np.linalg.norm(patch, axis=1)
            value = np.einsum("ij,ij->i", base[a], patch)/np.maximum(norm, 18.)
            score[a, b] = value
        return score, valid, motion

    def probe(self, i):
        """对该视角的图块比较前层、远层与虚像的运动。"""
        peers = neighbors(self.poses, i)
        if len(peers) < 2:
            return None
        frame = self.load(i)
        uv, corner = layout(frame.gray)
        if not len(uv):
            return None
        pose = self.poses[i]
        rays = self.rig.camera.backproject(uv[:, 0]+.5, uv[:, 1]+.5, np.ones(len(uv)))
        z, face, _ = self.bvh.cast(pose, rays)
        sheet = self.by_face[face]
        u, v = uv.T.astype(int)
        inside = (face >= 0) & (z > .35)
        for du, dv in ((-4, 0), (4, 0), (0, -4), (0, 4)):
            inside &= frame.sheet[(v+dv)//2, (u+du)//2] == sheet
        if not inside.any():
            return None
        uv, corner, sheet = uv[inside], corner[inside], sheet[inside]
        tile = self.graph.tile[face[inside]]
        x = (rays[inside]*z[inside, None]).astype(np.float32)
        world = transform_points(pose, x)
        mirror = mirror_depth(self.bvh, pose[:3, 3], world, self.graph.normal[tile])
        ratios = np.column_stack([np.broadcast_to(RATIOS, (len(tile), len(RATIOS))), mirror]).astype(np.float32)
        base = centered_patches(frame.gray, uv, 4)
        magnitude = np.linalg.norm(base, axis=1)
        base /= np.maximum(1., magnitude)[:, None]
        results = [self.compare(i, j, x, base, sheet, ratios) for j in peers]
        score, valid, motion = map(np.stack, zip(*results))
        same = valid & valid[:, :, FRONT:FRONT+1]
        count = same.sum(0)
        mean = score.sum(0)/np.maximum(count, 1)
        fixed = (score[:, :, FRONT:FRONT+1]*same).sum(0)/np.maximum(count, 1)
        advantage = mean-fixed
        multi = ((score > .68) & (score > score[:, :, FRONT:FRONT+1]+.09) & same).sum(0)
        evidence = np.where((count >= 2) & (multi >= 2), mean+.32*advantage, -2.)
        row = np.arange(len(x))
        best = evidence[:, :16].argmax(1)
        nearer = evidence[:, 23:-1].max(1)
        front = mean[:, FRONT]
        far = ((evidence[row, best] > nearer+.07) & (mean[row, best] > .73)
               & (advantage[row, best] > .20) & (magnitude > 32))
        reflected = (far & (mirror > 0) & (mirror < .8) & (multi[:, -1] >= 2)
                     & (mean[:, -1] > .68) & (np.abs(mirror-RATIOS[best]) < .14))
        reliable = (count[:, FRONT] >= 2) & (magnitude > 32)
        fixed_patch = reliable & (front > .81) & (np.max(evidence, axis=1) < front+.04)
        return dict(tile=tile, frame=np.full(len(x), i, np.int32), uv=uv, x=world.astype(np.float32),
                    corner=corner, contrast=magnitude/9, votes=count[:, FRONT].astype(np.uint8),
                    baseline=motion.max(0), front=front.astype(np.float32), far=far, reflected=reflected,
                    ratio=RATIOS[best], mirror=mirror.astype(np.float32), checked=reliable, fixed=fixed_patch,
                    score=mean[row, best].astype(np.float32), mirror_score=mean[:, -1].astype(np.float32),
                    fixed_score=fixed[row, best].astype(np.float32), peers=np.tile(
                        np.pad(peers, (0, 4-len(peers)), constant_values=-1), (len(tile), 1)).astype(np.int32))
