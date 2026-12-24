"""连续面几何、逐束量测与首交查询。仅构造加速器时加载射线库。"""

import numpy as np

from ..semantic_mapping.object_mesh_memory import TriangleMesh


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


def unit(vectors):
    """按最后一维把输入向量归一化。"""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1.e-9)


def face_normals(mesh):
    """按共享三角面的顶点绕序计算单位法线。"""
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    return unit(np.cross(b-a, c-a))


def plane_rows(point, normal):
    """对相机到世界的变换作右扰动，点面项作用在随相机运动的测量上。"""
    return np.column_stack([normal, np.cross(point, normal)])


def beam_measurements(endpoints, origins):
    """同一参考时刻的逐束端点与原点决定量程和单位方向，停稳数据共用零原点。"""
    rays = endpoints if origins is None else endpoints - origins
    ranges = np.linalg.norm(rays, axis=1)
    return rays/ranges[:, None], ranges


def image_rows(point, gradient, focal):
    """保持地图点不动，重投影到本帧。右扰动使该点在相机系中反向运动。"""
    scaled = gradient * (focal / point[:, 2:])
    dz = -np.sum(scaled * point[:, :2], axis=1) / point[:, 2]
    return -plane_rows(point, np.column_stack([scaled, dz]))
