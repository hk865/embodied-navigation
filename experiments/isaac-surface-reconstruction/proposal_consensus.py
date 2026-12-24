"""用不同随机种子的生成候选互相核验。只缩减首个候选，绝不让多数投票改动实测网格。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from completion_eval import combine
from surface_adjust import unit
from surface_mesh import FirstReturn, load, save


def normals(mesh):
    """计算候选网格的表面法向。"""
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    return unit(np.cross(b-a, c-a))


def agrees(points, directions, peer, tolerance=.010):
    """用两侧短射线检验近邻表面。折角、小物件或布置接近时，法向不同不支持合并。"""
    n = normals(peer.mesh)
    hits = np.zeros(len(points), bool)
    for sign in (-1., 1.):
        vector = directions*sign
        depth, face, _ = peer.trace(points-tolerance*vector, vector)
        valid = (face >= 0) & (depth <= 2*tolerance)
        cosine = np.abs((n[face[valid]]*directions[valid]).sum(1))
        hits[valid] |= cosine >= np.cos(np.pi/6)
    return hits


def votes(base, peers):
    """每个候选只投一票，三角形中心以及靠近三个端点的样本至少三处吻合才算支持。"""
    quorum = np.ones(base.num_faces, dtype=np.int32)
    if not base.num_faces:
        return quorum
    bary = np.vstack([np.full(3, 1/3), np.eye(3)*.7+.1])
    points = (bary @ base.vertices[base.faces]).reshape(-1, 3)
    directions = np.repeat(normals(base), len(bary), axis=0)
    for other in peers:
        if other.num_faces:
            found = agrees(points, directions, FirstReturn(other)).reshape(-1, len(bary))
            quorum += found.sum(1) >= 3
    return quorum


def candidate(measured, folder):
    """读取并对齐待核验候选与实测几何。"""
    meta = load_json(folder/"proposal.json")
    info = load_json(folder/"result"/"alignment.json")
    path = folder/"result"/"gaps.npz"
    mesh = load(path)
    m = measured.num_vertices
    if (info["input"] != sha256_file(folder/"proposal.json") or
            not np.array_equal(mesh.vertices[:m], measured.vertices) or
            not np.array_equal(mesh.faces[:measured.num_faces], measured.faces)):
        raise ValueError("候选组网格与原始实测不一致")
    extra = TriangleMesh(mesh.vertices[m:], mesh.faces[measured.num_faces:]-m, mesh.colors_rgb[m:])
    inference = meta["inference"]
    return extra, dict(file=sha256_file(path), seed=inference["seed"], image=inference["source"],
                       weights=inference["weights"], measured=info["measured"], depth_seed=info["depth_seed"])


def check_inputs(rows, digest):
    """核对多次生成是否共享指定输入摘要。"""
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("生成种子重复，无法独立计票")
    if (rows[0]["measured"] != digest or
            any(len({row[key] for row in rows}) != 1 for key in ("measured", "weights", "image", "depth_seed"))):
        raise ValueError("投票要求同时固定输入图、模型、实测网格和测量噪声")


def run(args):
    """仅保留其他种子支持的首个候选区域，保持实测网格不变。"""
    mesh = load(args.measured)
    data = [candidate(mesh, path) for path in args.proposals]
    rows = [meta for _, meta in data]
    check_inputs(rows, sha256_file(args.measured))
    base = data[0][0]
    count = votes(base, [model for model, _ in data[1:]])
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for threshold, name in ((2, "majority"), (3, "unanimous")):
        kept = TriangleMesh(base.vertices, base.faces[count >= threshold], base.colors_rgb)
        save(args.out/(name+".npz"), combine(mesh, kept))
        report[name] = kept.num_faces
    print("过滤前后生成面", base.num_faces, report, flush=True)
    atomic_write_json(args.out/"consensus.json", dict(inputs=rows, initial=base.num_faces, counts=report), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("proposals", nargs=3, type=Path)
    run(parser.parse_args())
