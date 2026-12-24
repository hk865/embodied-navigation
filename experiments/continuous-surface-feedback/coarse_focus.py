"""用低频颜色在不同物距重新聚焦。保留无纹理、单边遮挡和只有颜色变化三种拒判原因。"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from layer_parallax import Sweep, neighbors, project
from observations import read_rgb, Training
from separate_layers import dominance
from surface_graph import Charts
from surface_mesh import FirstReturn, load

DEPTH = np.array([.2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.4, 1.5], np.float32)
BASE = 8


class Refocus:
    """在不同物距比较低频图像一致性，区分遮挡与纹理不足。"""
    def __init__(self, sweep):
        self.sweep = sweep
        self.rays = sweep.rig.rays(step=12)
        self.color = lru_cache(maxsize=24)(self.lowpass)

    def lowpass(self, i):
        """读取第 i 帧并提取用于跨视角比较的低频颜色。"""
        train = self.sweep.train
        img = read_rgb(train.root, train.keys[i])
        # 平方根变换减小明暗区域的量纲差，在中灰附近近似每个码值一单位。
        blurred = cv2.GaussianBlur(img, (19, 19), 3.).astype(np.float32)
        return 16.*np.sqrt(blurred+4.)

    def scan(self, i):
        """沿候选物距搜索跨视角聚焦证据并保留拒判原因。"""
        s = self.sweep
        peers = neighbors(s.poses, i)
        if len(peers) < 3:
            return None
        pose = s.poses[i]
        depth, face, _ = s.bvh.cast(pose, self.rays)
        support = (depth > .35) & (face >= 0)
        # 源图和目标图都必须远离缝隙，避免颜色低通把背板纹理带入细边框。
        center = s.by_face[face]
        labels = s.load(i).sheet
        v, u = np.mgrid[:s.rig.height:12, :s.rig.width:12].reshape(2, -1)//2
        support &= (u >= 4) & (v >= 4) & (u+4 < labels.shape[1]) & (v+4 < labels.shape[0])
        for a, b in ((4, 0), (-4, 0), (0, 4), (0, -4)):
            support &= labels[np.clip(v+a, 0, labels.shape[0]-1), np.clip(u+b, 0, labels.shape[1]-1)] == center
        if not support.any():
            return None
        tile = s.graph.tile[face[support]]
        sheet = s.graph.sheet[tile]
        source = self.color(i)[::12, ::12].reshape(-1, 3)[support].astype(np.float32)
        x = (self.rays.reshape(-1, 3)[support]*depth[support, None]).astype(np.float32)
        hypotheses = np.broadcast_to(DEPTH, (len(x), len(DEPTH)))
        cost, valid = [], []
        for j in peers:
            target = self.color(j)
            change = (inverse_transform(s.poses[j]) @ pose).astype(np.float32)
            uv, z = project(x, change, s.rig, hypotheses)
            u, v = uv.transpose(2, 0, 1)
            h, w = target.shape[:2]
            interior = ((z > .25) & (u >= 8) & (v >= 8) & (u+8 < w) & (v+8 < h))
            labels = s.load(j).sheet
            ix = np.clip(np.rint(u*.5).astype(int), 3, labels.shape[1]-4)
            iy = np.clip(np.rint(v*.5).astype(int), 3, labels.shape[0]-4)
            for a, b in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
                interior &= labels[iy+a, ix+b] == sheet[:, None]
            color = cv2.remap(target, uv, None, cv2.INTER_LINEAR).astype(np.float32)
            error = np.abs(source[:, None]-color).mean(2)
            cost.append(np.minimum(error, 60.))
            valid.append(interior & interior[:, BASE:BASE+1] &
                         (np.linalg.norm(uv[:, 0]-uv[:, BASE], axis=1)[:, None] >= 4.))
        return pool_depth(tile, np.stack(cost), np.stack(valid))


def pool_depth(tile, errors, valid):
    """按同样的目标视角比较本面、远层和更近的假设，去掉低对比及侧向视差不足的点。"""
    count = valid.sum(0)
    same = (errors[:, :, BASE:BASE+1]*valid).sum(0)/np.maximum(1, count)
    other = (errors*valid).sum(0)/np.maximum(1, count)
    gain = np.where(count >= 3, (same-other)/(same+2.), -1.)
    choice = np.argmax(gain, axis=1)
    row = np.arange(len(tile))
    tested = count[:, BASE] >= 3
    change = tested & (same[:, BASE] > 10.)
    good = ((gain[row, choice] > .48) & (same[row, choice] > 10.) &
            (gain[row, choice] > gain[:, BASE+1:].max(1)+.15))
    behind = change & good & (choice <= 6)
    return tile, tested, change, behind


def evaluate(root, folder):
    """汇总固定机位的低频重聚焦结果。"""
    cv2.setNumThreads(1)
    train = Training.open(root)
    g = dict(np.load(folder/"support.npz"))
    graph = Charts(**{k: g[k] for k in Charts.__annotations__})
    bvh = FirstReturn(load(folder/"physical.npz"))
    probe = Refocus(Sweep(train, train.poses(root/"photo.json"), bvh, graph))
    size = len(graph.sheet)
    tested, change, behind, hosts = np.zeros((4, size), np.int64)
    for i in range(len(train.keys)):
        result = probe.scan(i)
        if result is None:
            continue
        tile, valid, moved, deeper = result
        tested += np.bincount(tile[valid], minlength=size)
        change += np.bincount(tile[moved], minlength=size)
        behind += np.bincount(tile[deeper], minlength=size)
        hosts[np.unique(tile[deeper])] += 1
    sheet = graph.sheet
    obs = np.bincount(sheet, tested)
    varying = np.bincount(sheet, change)
    far = np.bincount(sheet, behind)
    repeat = np.bincount(sheet, hosts > 1) >= 3
    focus = repeat & (dominance(far, obs) > .08) & (dominance(far, varying) > .35)
    unstable = (dominance(varying, obs) > .28) & (np.bincount(sheet, change > 3) >= 6)
    masks = dict(np.load(folder/"layers.npz"))
    supported = np.bincount(sheet, graph.area*masks["first"]) > .55*np.bincount(sheet, graph.area)
    neutral = masks["first"] & ~masks["coherent"] & supported[sheet]
    addition = focus[sheet] & neutral
    uncertain = unstable[sheet] & neutral & ~addition
    output = dict(trials=tested, change=change, far=behind, hosts=hosts, focus=focus[sheet],
                  inconsistent=unstable[sheet], addition=addition, uncertain=uncertain)
    np.savez_compressed(folder/"refocus.npz", **output)
    result = dict(focus=sha256_file(folder/"refocus.npz"), input=sha256_file(folder/"layers.npz"),
                  extra_m2=float(graph.area[addition].sum()), unsteady_m2=float(graph.area[uncertain].sum()))
    atomic_write_json(folder/"refocus.json", result, indent=2)
    print(folder.name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    evaluate(**vars(parser.parse_args()))
