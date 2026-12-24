"""用多视角亚像素位移量测贴近激光首交的第二层，保留负间距假设作方向对照。"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.midterm_map.visual_motion import FlowConfig, VisualMotionProbe, PatchView
from observations import Training, read_rgb
from separate_layers import dominance
from surface_mesh import FirstReturn, load


def gap_rows(x, direction, residual, f):
    """像素差满足 r = d·f·(v_xy - x_xy v_z/x_z)/(x_z + d·v_z)。移项后直接解有符号法距。"""
    z = np.maximum(.05, x[:, 2:])
    slope = (f*(direction[:, :2]-x[:, :2]/z*direction[:, 2:])-residual*direction[:, 2:])/z
    return slope, direction[:, 2]/z.ravel()


def parallax_gap(rows, depth_change, residual, valid):
    """在同一米制间距下联合验证至少两个视角。深度精度不足、近纯旋转与错误匹配均不投票。"""
    dot = np.sum(rows*residual, axis=2)
    information = np.sum(np.sum(rows**2, axis=2)*valid, axis=0)
    gap = np.sum(dot*valid, axis=0)/np.maximum(1.e-9, information)
    residual_depth = 1.+depth_change*gap
    after = (residual-rows*gap[None, :, None])/np.maximum(.1, residual_depth)[:, :, None]
    count = valid.sum(0)

    def rms(value):
        return np.sqrt((np.sum(value**2, axis=2)*valid).sum(0)/np.maximum(1, count))

    first, final = rms(residual), rms(after)
    measured = ((count >= 2) & (information > 100.) & (final < .75)
                & ((residual_depth > .25) | ~valid).all(0))
    separated = (measured & (first > 1.) & (final < .48*first)
                 & (np.abs(gap) > .04) & (np.abs(gap) < .8))
    return dict(gap=gap, measured=measured, separated=separated, first=first, final=final,
                information=information)


class NearLayer:
    """以激光前层为基准量测贴近表面的第二层视差。"""
    def __init__(self, root, folder, graph):
        self.train = Training.open(root)
        self.poses = self.train.poses(root/"photo.json")
        self.bvh = FirstReturn(load(folder/"physical.npz"))
        self.graph = graph
        self.sheet = graph["sheet"][graph["tile"]]
        self.view = lru_cache(maxsize=20)(self.frame)
        rig = self.train.rig
        self.camera = PinholeCamera(rig.focal, rig.focal, rig.width/2-.5, rig.height/2-.5)
        self.flow = VisualMotionProbe(self.camera, FlowConfig(window_px=11, pyramid_levels=1,
                                                              min_zncc=.86, fb_limit_px=.65))
        self.rays = rig.rays(2)

    def frame(self, i):
        """读取近层匹配所需的指定视角数据。"""
        rgb = read_rgb(self.train.root, self.train.keys[i])
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        z, face, _ = self.bvh.cast(self.poses[i], self.rays)
        depth = cv2.resize(z.reshape(self.rays.shape[:2]), gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        layer = np.where(face >= 0, self.sheet[face], -1).reshape(self.rays.shape[:2])
        return PatchView(i, gray, inverse_transform(self.poses[i]), depth), layer

    def compare(self, tracks, ids, peers=None):
        """在共视帧间比较同组轨迹的亚像素位移。"""
        i = int(tracks["frame"][ids[0]])
        pts, uv, tile = (tracks[k][ids] for k in ("x", "uv", "tile"))
        source = self.view(i)[0].gray
        ray = pts-self.poses[i, :3, 3]
        dot = np.abs(np.sum(self.graph["normal"][tile]*ray, axis=1))
        direction = ray/np.maximum(.01, dot[:, None])
        eligible = dot > .45*np.linalg.norm(ray, axis=1)
        entries = []
        if peers is None:
            peers = tracks["peers"][ids[0]]
        for j in peers:
            if j < 0:
                continue
            target, sheet = self.view(j)
            good, motion, residual = self.flow.track_static_patches(source, pts, uv, eligible, target)
            u, v = np.rint((uv+motion)*.5).astype(int).T
            good &= sheet[v, u] == self.graph["sheet"][tile]
            local = transform_points(target.T_cam_odom, pts)
            rows, change = gap_rows(local, direction @ target.T_cam_odom[:3, :3].T, residual, self.train.rig.focal)
            entries.append((rows, change, residual, good))
        return parallax_gap(*(np.stack(a) for a in zip(*entries)))


def second_layer(g, tracks, ids, table, masks):
    """从多视角轨迹估计第二层相对前层的有符号间距。"""
    tile, sheet = tracks["tile"][ids], g["sheet"]
    groups = sheet[tile]
    observed = table["measured"]
    rear = table["separated"] & (table["gap"] > 0.)
    front = table["separated"] & ~rear

    def tally(mask):
        return np.bincount(groups[mask], minlength=sheet.max()+1)

    n, far, closer = map(tally, (observed, rear, front))
    host = np.unique(np.c_[groups[rear], tracks["frame"][ids[rear]]], axis=0)
    views = np.bincount(host[:, 0], minlength=len(n))
    extent = np.bincount(sheet[np.unique(tile[rear])], minlength=len(n))
    supported = np.bincount(sheet, g["area"]*masks["first"]) > .55*np.bincount(sheet, g["area"])
    proposed = ((views >= 5) & (extent >= 3) & (far > 5*closer) & (dominance(far, n) > .45)
                & supported)
    strong = proposed[sheet] & masks["first"]
    return dict(slab=strong, observations=n, rear=far, nearer=closer, views=views, extent=extent)


def evaluate(root, folder):
    """封存近层间距、负间距对照和有效支持范围。"""
    cv2.setNumThreads(1)
    graph = dict(np.load(folder/"support.npz"))
    masks = dict(np.load(folder/"layers.npz"))
    flow = NearLayer(root, folder, graph)
    tracks = dict(np.load(folder/"tracks.npz"))
    ids = np.flatnonzero(tracks["checked"] & (tracks["corner"] > .0001) & (tracks["contrast"] > 5.))
    starts = np.flatnonzero(np.diff(tracks["frame"][ids]))+1
    parts = [flow.compare(tracks, subset) for subset in np.split(ids, starts)] if len(ids) else []
    table = {k: np.concatenate([a[k] for a in parts]) if parts else np.empty(0, dtype=dtype)
             for k, dtype in dict(gap=float, measured=bool, separated=bool, first=float,
                                  final=float, information=float).items()}
    decision = second_layer(graph, tracks, ids, table, masks)
    area = graph["area"][decision["slab"] & ~masks["coherent"]].sum()
    np.savez_compressed(folder/"spacing.npz", ids=ids, **table, **decision)
    result = dict(spacing=sha256_file(folder/"spacing.npz"), input=sha256_file(folder/"layers.npz"),
                  measured=int(table["measured"].sum()), separated=int(table["separated"].sum()),
                  extra_m2=float(area))
    atomic_write_json(folder/"spacing.json", result, indent=2)
    print(folder.name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    evaluate(**vars(parser.parse_args()))
