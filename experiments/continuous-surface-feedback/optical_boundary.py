"""物理上共面的边框和玻璃可以有不同的视差，在三角网格上局部截断第二层的传播。"""

import argparse
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from surface_graph import links
from surface_mesh import load


def support(mesh, ids, samples, hosts, radius=.12):
    """图上距离限制传播，每个视角至多贡献一票，不能靠同一张图的重复纹理刷票。"""
    faces = mesh.faces[ids]
    centers = mesh.vertices[faces].mean(1)
    i, j = links(faces, len(mesh.vertices))
    distance = np.linalg.norm(centers[i]-centers[j], axis=1)
    graph = coo_matrix((distance, (i, j)), shape=(len(ids), len(ids))).tocsr()
    seeds = cKDTree(centers).query(samples)[1]
    field = np.zeros(len(ids))
    for frame in np.unique(hosts):
        near = dijkstra(graph, indices=np.unique(seeds[hosts == frame]), directed=False,
                        limit=3*radius, min_only=True)
        field += np.exp(-.5*(near/radius)**2)
    return field


def split(mesh, g, tracks, spacing):
    """只在已检出的第二层内找物理前层的独立反证。未观测区域的风险保留。"""
    index = spacing["ids"]
    sheets = g["sheet"]
    owner = sheets[g["tile"]]
    host = sheets[tracks["tile"][index]]
    selected = spacing["slab"][g["tile"]]
    votes = np.zeros((2, len(owner)), np.float32)
    gap = spacing["gap"]
    fixed = spacing["measured"] & (np.abs(gap) < .04)
    behind = spacing["separated"] & (gap > 0.)
    for layer in np.unique(owner[selected]):
        faces = np.flatnonzero(owner == layer)
        for out, good in zip(votes, (fixed, behind)):
            ids = index[good & (host == layer)]
            out[faces] = support(mesh, faces, tracks["x"][ids], tracks["frame"][ids])
    first, second = votes
    veto = selected & (first >= 1.5) & (first > 2.*second)
    return dict(veto=veto, clipped=selected & ~veto, fixed=first, behind=second)


def evaluate(folder):
    """在三角网格边界上截断与局部视差不相容的第二层传播。"""
    mesh = load(folder/"physical.npz")
    graph, tracks, spacing = (dict(np.load(folder/(k+".npz"))) for k in ("support", "tracks", "spacing"))
    result = split(mesh, graph, tracks, spacing)
    np.savez_compressed(folder/"boundary.npz", **result)
    record = dict(boundary=sha256_file(folder/"boundary.npz"), input=sha256_file(folder/"spacing.npz"),
                  excluded=int(result["veto"].sum()), retained=int(result["clipped"].sum()))
    atomic_write_json(folder/"boundary.json", record, indent=2)
    print(folder.name, record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    evaluate(**vars(parser.parse_args()))
