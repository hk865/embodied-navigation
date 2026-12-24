"""固定完整激光网格与轨迹，在同一帧数预算下选择离线精化所用的相机关键帧。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from observations import Training
from surface_adjust import unit
from surface_mesh import FirstReturn, load


def marginal_order(quality, count, slots=None):
    """最大化每个空间单元从不同机位累计的观测强度，已充分覆盖区域的边际收益递减。"""
    gain = quality.copy()
    gain.data = -np.expm1(-quality.data)
    remain = np.ones(gain.shape[1], dtype=np.float32)
    used = np.zeros(gain.shape[0], bool)
    rows = []
    for _ in range(count):
        benefit = gain @ remain
        benefit[used] = -np.inf
        choice = int(benefit.argmax())
        if slots is None:
            used[choice] = True
        else:
            # 同一时段只入选一次，避免大面积正对相机的局部平面独占预算。
            used[slots == slots[choice]] = True
        part = slice(*gain.indptr[choice:choice+2])
        remain[gain.indices[part]] *= 1.-gain.data[part]
        rows.append((choice, float(benefit[choice])))
    return rows


def predicted(geometry, poses, rig, width):
    """在激光网格上提前计算稀疏可见性，抑制远处、掠射与同一位置内的重复像素。"""
    a, b, c = geometry.vertices[geometry.faces].transpose(1, 0, 2)
    normals = unit(np.cross(b-a, c-a))
    cells = np.floor((a+b+c)/(3.*width)).astype(np.int32)
    coords, code = np.unique(cells, axis=0, return_inverse=True)
    index = FirstReturn(geometry)
    rays = rig.rays(8).reshape(-1, 3)
    directions = unit(rays)
    columns, support, offsets = [], [], [0]
    for pose in poses:
        z, face, _ = index.cast(pose, rays)
        ok = (face >= 0) & (z >= .15) & (z < 8.)
        f = face[ok]
        ray = directions[ok] @ pose[:3, :3].T
        incidence = np.abs((normals[f]*ray).sum(1))
        score = (.1+.9*incidence) / (1.+np.square(z[ok]/4.))
        ids, local = np.unique(code[f], return_inverse=True)
        peak = np.zeros(len(ids), np.float32)
        np.maximum.at(peak, local, score)
        columns.append(ids)
        support.append(.55*peak)
        offsets.append(offsets[-1]+len(ids))
    return csr_matrix((np.concatenate(support), np.concatenate(columns), offsets),
                      shape=(len(poses), len(coords)), dtype=np.float32)


def selections(quality, budget, seeds):
    """等间隔对照在每一段的中点取样。随机对照无放回，所有方法最终按原顺序处理。"""
    total = quality.shape[0]
    if not 0 < budget <= total:
        raise ValueError("所需帧数超出可用机位")
    yield "uniform", np.floor((np.arange(budget)+.5)*total/budget).astype(int)
    for seed in seeds:
        yield "random_"+str(seed), np.sort(np.random.default_rng(seed).choice(total, budget, replace=False))
    order = marginal_order(quality, budget)
    yield "coverage", np.sort([i for i, _ in order])


def distributed(quality, budget):
    """均分原始轨迹，每段取一帧。段内用全局边际增益比较候选，给远处和低处保留曝光机会。"""
    slots = np.arange(quality.shape[0])*budget//quality.shape[0]
    order = marginal_order(quality, budget, slots)
    return np.sort([i for i, _ in order])


def write_index(train, ids, output, meta):
    """只给下游投影融合和顶点拟合提供选定的帧。保留原编号，固定每帧的深度扰动。"""
    keys = [train.keys[i] for i in ids]
    info = load_json(train.root/"training.json")
    info["keys"] = keys
    output.mkdir(exist_ok=False, parents=True)
    for folder, extension in (("depth", ".png"), ("rgb", ".png"), ("laser", ".npz")):
        link = output / folder
        link.mkdir()
        for key in keys:
            path = train.root/folder/(key+extension)
            (link/path.name).symlink_to(os.path.relpath(path, link))
    atomic_write_json(output/"training.json", info)
    atomic_write_json(output/"selection.json", dict(**meta, keys=keys), indent=2)


def prepare(args):
    """在指定帧数预算内选择覆盖冻结激光网格的关键视角。"""
    train = Training.open(args.capture)
    poses = train.poses(args.poses)
    source = load_json(args.initial/"model.json")
    if (source["sensor"] != "laser" or source["poses"] != sha256_file(args.poses) or
            source["training"] != sha256_file(args.capture/"training.json") or
            load_json(args.mesh.parent/"adjust.json")["source"] != sha256_file(args.initial/"surface.npz")):
        raise ValueError("激光先验、位姿和训练帧来源不一致")
    quality = predicted(load(args.mesh), poses, train.rig, args.cell)
    variants = dict(selections(quality, args.count, args.seeds))
    variants["distributed"] = distributed(quality, args.count)
    for method, ids in variants.items():
        strength = np.asarray(quality[ids].sum(axis=0)).ravel()
        meta = dict(mesh=sha256_file(args.mesh), poses=source["poses"], source=source["training"],
                    method=method, cell=args.cell, objective=float(-np.expm1(-strength).sum()),
                    cells=int(quality.shape[1]), covered=int((strength > 0).sum()))
        write_index(train, ids, args.output/method, meta)
        print(method, len(ids), meta["covered"], round(meta["objective"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "poses", "initial", "mesh", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cell", type=float, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=[19, 31, 73])
    prepare(parser.parse_args())
