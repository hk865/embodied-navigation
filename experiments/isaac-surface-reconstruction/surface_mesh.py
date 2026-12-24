"""三角网格的紧凑化、二次误差简化和批量首交点查询。"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh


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


def load(path):
    """从数组存档恢复三角网格及颜色。"""
    with np.load(path) as arrays:
        return TriangleMesh(arrays["vertices"], arrays["faces"], arrays["colors"])


class FirstReturn:
    """加速稠密像素与原始光束的首交查询，保留重心坐标用于传感器残差和渲染。"""

    def __init__(self, mesh):
        from embreex.rtcore_scene import EmbreeScene
        from embreex.mesh_construction import TriangleMesh as EmbreeMesh

        self.scene = EmbreeScene()
        self.shape = EmbreeMesh(self.scene, np.ascontiguousarray(mesh.vertices, dtype=np.float32),
                                np.ascontiguousarray(mesh.faces, dtype=np.int32))
        self.mesh = mesh

    def cast(self, pose, optical, offsets=None):
        """把带原点偏移的光学射线转到地图系并查询首交。"""
        directions = np.ascontiguousarray(optical.reshape(-1, 3) @ pose[:3, :3].astype(np.float32).T)
        origins = np.empty_like(directions)
        origins[:] = pose[:3, 3]
        if offsets is not None:
            origins += offsets @ pose[:3, :3].astype(np.float32).T
        return self.trace(origins, directions)

    def trace(self, origins, directions):
        """支持每束不同的射线原点，如沿支撑面法向查询回访高度。"""
        raw = self.scene.run(np.ascontiguousarray(origins, dtype=np.float32),
                             np.ascontiguousarray(directions, dtype=np.float32), query="INTERSECT", output=1)
        face, depth = raw["primID"], raw["tfar"]
        depth[face < 0] = 0.
        uv = np.column_stack((1-raw["u"]-raw["v"], raw["u"], raw["v"]))
        return depth, face, uv

    def interpolate(self, face, coeff, values):
        """按命中面和重心坐标插值顶点属性。"""
        valid = face >= 0
        result = np.zeros((len(face), 3), dtype=np.float32)
        result[valid] = np.einsum("ij,ijk->ik", coeff[valid], values[self.mesh.faces[face[valid]]])
        return result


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
