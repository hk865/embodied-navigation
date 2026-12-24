"""核查多轮顶点位移对原始绕序的影响，局部缩短累积位移，保留同一张网格的边和面编号。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from surface_mesh import edge_counts, load, save


def areas(vertices, faces):
    """三角形面积向量，计算前转为双精度，输入仍为实际保存的顶点。"""
    a, b, c = vertices[faces].astype(float).transpose(1, 0, 2)
    return .5*np.cross(b-a, c-a)


def ratios(points, faces, base, sq):
    """计算候选三角面相对原始绕序的有向面积比例。"""
    current = areas(points, faces)
    return np.einsum("ij,ij->i", base, current) / sq


def admissible(reference, proposal, *, minimum=.05):
    """逐点回溯。原始面积过小的面没有可靠方向，保留编号但单独计数，不将本检查当作无自交证明。"""
    if (reference.vertices.shape != proposal.vertices.shape or not np.array_equal(reference.faces, proposal.faces)):
        raise ValueError("累积位移检查要求相同顶点索引与拓扑")
    original = reference.vertices
    base = areas(original, reference.faces)
    area = np.linalg.norm(base, axis=1)
    good = area > 1.e-10
    f = reference.faces[good]
    base = base[good]
    sq = np.square(area[good])
    weights = np.ones(len(original))
    shift = proposal.vertices.astype(float)-original
    trial = proposal.vertices.copy()
    before = ratios(trial, f, base, sq)
    turns = 0
    violated = before < minimum
    while violated.any():
        # 限制局部步长，重新检查共享这些顶点的整张网格。极端细长三角面可完全回到可行的起点。
        ids = np.unique(f[violated])
        weights[ids] *= .5
        weights[weights < 1.e-6] = 0.
        trial[ids] = original[ids]+weights[ids, None]*shift[ids]
        violated = ratios(trial, f, base, sq) < minimum
        turns += 1
    report = dict(total_faces=len(reference.faces), undefined=int((~good).sum()),
                  flipped_before=int((before <= 0.).sum()), flipped_after=0,
                  area_fraction=float(area[good][before <= 0.].sum()/area[good].sum()),
                  below_minimum=int((before < minimum).sum()), minimum=minimum,
                  changed=int((weights < 1.).sum()), reset=int((weights == 0.).sum()), rounds=turns)
    return TriangleMesh(trial, reference.faces, proposal.colors_rgb), report


def run(ref, proposal, folder):
    """检查面片翻转并局部缩短累计位移，保持拓扑编号。"""
    folder.mkdir(parents=True, exist_ok=False)
    original, changed = load(ref), load(proposal)
    model, stats = admissible(original, changed)
    dest = folder/"refined.npz"
    save(dest, model)
    edges, degree = edge_counts(model.faces)
    stats.update(edges=len(edges), open_edges=int((degree == 1).sum()), multi_face_edges=int((degree > 2).sum()))
    saved = areas(load(dest).vertices, model.faces)
    base = areas(original.vertices, original.faces)
    ok = np.linalg.norm(base, axis=1) > 1.e-10
    after = np.einsum("ij,ij->i", saved, base)
    remaining = int(((after <= 0.) & ok).sum())
    if remaining:
        raise ValueError(f"写出后仍有 {remaining} 个原始投影方向未恢复")
    stats.update(flipped_after=remaining, original=sha256_file(ref), proposal=sha256_file(proposal),
                 adjusted=sha256_file(dest))
    print({k: v for k, v in stats.items() if not isinstance(v, str)}, flush=True)
    atomic_write_json(folder/"orientation.json", stats, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.reference, args.proposal, args.out)
