"""三角网格的紧凑化、二次误差简化和批量首交点查询。"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh

from embodied_navigation.localization_mapping.continuous_surface.geometry import load, FirstReturn

__all__ = (
    "FirstReturn", "compact", "edge_counts", "load", "save", "simplify", "texture_lookup",
)


def edge_counts(faces):
    """列出无向边及各边关联的三角面数量。"""
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    return np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)


def compact(vertices, faces, minimum):
    """按共享顶点筛除孤立碎片，保留小型独立构件。"""
    rows = faces[:, :2].reshape(-1)
    cols = faces[:, 1:].reshape(-1)
    graph = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(len(vertices),)*2)
    _, labels = connected_components(graph, directed=False)
    parts = labels[faces[:, 0]]
    kept = faces[np.bincount(parts)[parts] >= minimum]
    ids, inverse = np.unique(kept, return_inverse=True)
    return TriangleMesh(vertices[ids], inverse.reshape(-1, 3).astype(np.int32),
                        np.full((len(ids), 3), 160, np.uint8))


def simplify(mesh, fraction):
    """按指定比例用二次误差简化网格并紧凑化索引。"""
    import fast_simplification

    v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=int(fraction*mesh.num_faces))
    return compact(v.astype(np.float32), f.astype(np.int32), 3)


def save(path, mesh):
    """保存顶点、三角面索引与顶点颜色。"""
    np.savez(path, vertices=mesh.vertices.astype(np.float32), faces=mesh.faces, colors=mesh.colors_rgb)


def texture_lookup(image, uv, faces, weights, shape):
    """依据首交重心坐标双线性读取图集，约定纹理原点在左上。"""
    import cv2

    pixels = np.zeros((len(faces), 2), np.float32)
    valid = faces >= 0
    coords = np.einsum("ij,ijk->ik", weights[valid], uv[faces[valid]])
    pixels[valid] = coords*np.array(image.shape[1::-1], np.float32)-.5
    color = cv2.remap(image, pixels.reshape(*shape, 2), None, cv2.INTER_LINEAR)
    color[~valid.reshape(shape)] = 0
    return color
