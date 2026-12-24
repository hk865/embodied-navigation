"""用共视射线和网格邻接共同求解共享顶点法向位移，保留三角拓扑。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.mesh_derivation import (
    compute_vertex_normals,
)
from observations import Training, beam_measurements, read_beams
from surface_mesh import FirstReturn, edge_counts, load, save, simplify


def unit(vectors):
    """按最后一维把输入向量归一化。"""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1.e-9)


def face_normals(mesh):
    """按共享三角面的顶点绕序计算单位法线。"""
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    return unit(np.cross(b-a, c-a))


def adjacent(mesh):
    """同一张网格上的公共边跨越体素边界；按无向边去重。"""
    return edge_counts(mesh.faces)[0].T


def smooth(mesh, steps=4):
    """固定拓扑下的均匀拉普拉斯平滑对照。"""
    i, j = adjacent(mesh)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(mesh.num_vertices,)*2).tocsr()
    graph = graph + graph.T
    transition = diags(1./np.maximum(1., np.asarray(graph.sum(1)).ravel())) @ graph
    v = mesh.vertices
    for _ in range(steps):
        v = .5*v + .5*(transition @ v)
    return TriangleMesh(v.astype(np.float32), mesh.faces, mesh.colors_rgb)


class SharedVertices:
    """只建每面三个法向自由度的局部法方程，再按原顶点编号装配稀疏全局方程。"""

    def __init__(self, mesh, pitch):
        self.mesh = mesh
        self.bvh = FirstReturn(mesh)
        self.pitch = pitch
        self.normal = compute_vertex_normals(mesh.vertices, mesh.faces)
        self.face_normal = face_normals(mesh)
        self.H = np.zeros((mesh.num_faces, 3, 3))
        self.rhs = np.zeros((mesh.num_faces, 3))

    def add(self, pose, rays, measurement, laser, origins=None):
        """以第一交点为线性化点。每条射线只约束同一可见三角面的三个顶点。"""
        pred, face, coeff = self.bvh.cast(pose, rays, origins)
        diff = measurement - pred
        gate = max(3*self.pitch, .012)
        valid = (face >= 0) & (measurement > .12) & (np.abs(diff) < gate*2.)
        f = face[valid]
        normal = self.face_normal[f]
        cosine = np.einsum("ij,ij->i", rays[valid] @ pose[:3, :3].T, normal)
        residual = cosine*diff[valid]
        sigma = .003 if laser else .002+.00075*measurement[valid]**2
        variance = (.0025**2 + (sigma*cosine)**2)
        weight = (.005**2 / variance) * np.minimum(1., np.abs(cosine)*1.5)
        weight *= 1. / (1. + residual**2 / (4*variance + (.55*self.pitch)**2))
        if laser:
            weight *= 2.5
        rows = coeff[valid] * np.einsum("ij,ikj->ik", normal, self.normal[self.mesh.faces[f]])
        block = rows * weight[:, None]
        np.add.at(self.H, f, block[:, :, None]*rows[:, None, :])
        np.add.at(self.rhs, f, block * residual[:, None])
        return int(len(f))

    def solve(self, continuity):
        """相邻切平面越相近，沿边的法向起伏惩罚越强。折角和数据稀疏处保留初值约束。"""
        m = self.mesh
        a = np.broadcast_to(m.faces[:, :, None], self.H.shape)
        b = np.broadcast_to(m.faces[:, None, :], self.H.shape)
        A = coo_matrix((self.H.ravel(), (a.ravel(), b.ravel())), shape=(m.num_vertices,)*2).tocsr()
        rhs = np.bincount(m.faces.ravel(), weights=self.rhs.ravel(), minlength=m.num_vertices)
        if continuity:
            i, j = adjacent(m)
            n = self.normal
            similarity = np.einsum("ij,ij->i", n[i], n[j])
            w = continuity * np.exp(-np.maximum(1.-similarity, 0.)/.06)
            offset = np.einsum("ij,ij->i", unit(n[i]+n[j]), m.vertices[i]-m.vertices[j])
            diff = coo_matrix((np.r_[w, -w, -w, w], (np.r_[i, i, j, j], np.r_[i, j, i, j])),
                              shape=A.shape).tocsr()
            A += diff
            np.add.at(rhs, i, -w*offset)
            np.add.at(rhs, j, w*offset)
        A += diags(np.full(m.num_vertices, .6))
        solution, status = cg(A, rhs, M=diags(1./A.diagonal()), rtol=1.e-6, maxiter=100)
        if status:
            raise RuntimeError(f"共轭梯度法未收敛 {status}")
        update = np.clip(solution, -self.pitch, self.pitch)
        v = m.vertices + self.normal*update[:, None]
        # 抑制极小三角形翻转，保留共享边拓扑。
        for _ in range(4):
            p, q, r = v[m.faces].transpose(1, 0, 2)
            bad = (np.cross(q-p, r-p)*self.face_normal).sum(1) <= 0.
            if not bad.any():
                break
            idx = np.unique(m.faces[bad])
            update[idx] *= .35
            v[idx] = m.vertices[idx] + self.normal[idx]*update[idx, None]
        return TriangleMesh(v.astype(np.float32), m.faces, m.colors_rgb), np.abs(update)


def adjust(train, poses, mesh, pitch, seed, use_depth, step, regularity):
    """结合共视射线、网格邻接及传感器误差求解共享顶点的法向位移。"""
    problem = SharedVertices(mesh, pitch)
    n_laser, n_pixel = 0, 0
    directions = train.rig.rays(step).reshape(-1, 3)
    for key, pose in zip(train.keys, poses):
        scan, origins = read_beams(train.root, key)
        rays, ranges = beam_measurements(scan, origins)
        n_laser += problem.add(pose, rays, ranges, True, origins)
        if use_depth:
            z = train.depth(key, seed)[::step, ::step].ravel()
            n_pixel += problem.add(pose, directions, z, False)
    result, delta = problem.solve(regularity)
    summary = dict(laser=n_laser, pixels=n_pixel, mean_mm=float(delta.mean()*1000.),
                   p95_mm=float(np.percentile(delta, 95)*1000.))
    return result, summary


def refine(args):
    """在保持面连接关系的条件下迭代精化网格并保存结果。"""
    start = time.perf_counter()
    cv2.setNumThreads(2)
    params = load_json(args.source / "model.json")
    train = Training.open(args.capture, params["subset"])
    path = args.poses
    if params["poses"] != sha256_file(path) or params["training"] != sha256_file(train.root / "training.json"):
        raise ValueError("模型和当前轨迹或观测索引不匹配")
    poses = train.poses(path)
    mesh = load(args.source / "surface.npz")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    coarse = simplify(mesh, args.ratio)
    save(out / "compact.npz", coarse)
    save(out / "smooth.npz", smooth(coarse))
    stats = []
    for _ in range(args.steps):
        coarse, row = adjust(train, poses, coarse, params["pitch"], params["seed"],
                             params["sensor"] != "laser", args.stride, args.continuity)
        stats.append(row)
        print(row, flush=True)
    save(out / "refined.npz", coarse)
    atomic_write_json(out / "adjust.json", dict(source=sha256_file(args.source / "surface.npz"),
                                                ratio=args.ratio, iterations=stats, stride=args.stride,
                                                continuity=args.continuity, faces=coarse.num_faces,
                                                time_s=time.perf_counter()-start), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--ratio", type=float, default=.2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--continuity", type=float, default=2.)
    refine(parser.parse_args())
