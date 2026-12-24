"""在三角面上采样有父面和重心坐标的切平面高斯，按可见性融合训练图像颜色。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.mesh_derivation import (
    compute_vertex_normals,
)
from observations import Training, read_rgb
from surface_adjust import unit
from surface_mesh import FirstReturn, load, save


def sample_faces(mesh, spacing):
    """面积决定面内样本数。单样本用质心，多样本用确定性的低差异重心坐标。"""
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    area = np.linalg.norm(normal, axis=1)*.5
    count = np.ceil(area/spacing**2).astype(np.int32)
    parent = np.repeat(np.arange(len(count), dtype=np.int32), count)
    rank = np.arange(len(parent)) - (count.cumsum()-count)[parent]
    u = np.sqrt((rank+.5)/count[parent])
    v = (.5 + rank*.61803398875 + parent*.41421356237) % 1.
    weights = np.column_stack([1.-u, (1.-v)*u, v*u])
    weights[count[parent] == 1] = 1./3.
    tangent = unit(b-a)
    normal = unit(normal)
    local = np.stack([tangent, np.cross(normal, tangent), normal], axis=2)
    rotation = Rotation.from_matrix(local[count > 0]).as_quat()
    quaternion = np.repeat(rotation[:, [3, 0, 1, 2]], count[count > 0], axis=0)
    radius = np.sqrt(area[parent]/count[parent])
    radius = np.clip(radius, spacing*.42, spacing) * .89
    return dict(parent=parent, bary=weights.astype(np.float32), quaternion=quaternion.astype(np.float32),
                radius=radius.astype(np.float32))


def gpu(array):
    """将数组转为图形处理器上的单精度张量。"""
    return torch.as_tensor(array, device="cuda", dtype=torch.float32)


def coordinates(mesh, binding):
    """由父面顶点和重心权重计算面元中心。"""
    tri = mesh.vertices[mesh.faces[binding["parent"]]]
    return np.einsum("ij,ijk->ik", binding["bary"], tri)


@torch.no_grad()
def project_colors(train, poses, mesh, binding, tol, out):
    """用网格首交判断可见性，不访问真值深度或实例。存下每个视角的轮廓和可见测距。"""
    bvh = FirstReturn(mesh)
    rig = train.rig
    rays = rig.rays()
    v = mesh.vertices
    vn = compute_vertex_normals(v, mesh.faces)
    sample_normals = unit(np.einsum("ij,ijk->ik", binding["bary"], vn[mesh.faces[binding["parent"]]]))
    positions = gpu(np.vstack([v, coordinates(mesh, binding)]))
    normals = gpu(np.vstack([vn, sample_normals]))
    value = torch.zeros_like(positions)
    mass = torch.zeros_like(positions[:, 0])
    square = torch.zeros_like(value)
    count = torch.zeros_like(mass)
    out.mkdir()
    for key, pose in zip(train.keys, poses):
        rgb = read_rgb(train.root, key)
        z = bvh.cast(pose, rays)[0].reshape(rig.height, rig.width)
        cv2.imwrite(str(out/(key+".png")), np.rint(z*1000.).astype(np.uint16),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        rel = positions - gpu(pose[:3, 3])
        cam = rel @ gpu(pose[:3, :3])
        cosine = -(normals*rel).sum(1)/torch.linalg.vector_norm(rel, dim=1).clamp_min(.001)
        scale = rig.focal / cam[:, 2].clamp_min(.05)
        x = torch.floor(cam[:, 0]*scale+rig.width*.5).long()
        y = torch.floor(cam[:, 1]*scale+rig.height*.5).long()
        valid = (x >= 0) & (x < rig.width) & (y >= 0) & (y < rig.height) & (cam[:, 2] > .10)
        ids = (y * rig.width+x).clamp_(0, rig.height*rig.width-1)
        lookup = gpu(z).ravel()[ids]
        err = (lookup - cam[:, 2]).abs()
        valid &= (lookup > 0) & (err < tol)
        color = torch.as_tensor(rgb, device="cuda").reshape(-1, 3)[ids].float()/255.
        ang = torch.where(cosine >= 0., cosine, -.4*cosine)
        weight = (ang**3 + .005) / ((.5 + cam[:, 2]**2)*(1.+(err/(tol*.3))**2))
        weight = torch.where(valid, weight, 0.)
        mass += weight
        count += valid.float()
        value += weight[:, None]*color
        square += weight[:, None]*color.square()
    means = torch.where(mass[:, None] > 0, value/mass[:, None].clamp_min(1.e-9), .45)
    variation = (square/mass[:, None].clamp_min(1.e-9)-means.square()).clamp_min(0).mean(1).sqrt()
    return means.cpu().numpy(), count.cpu().numpy(), variation.cpu().numpy()


def bind(args):
    """生成面元与三角面的绑定，并融合可见训练图像的颜色。"""
    cv2.setNumThreads(2)
    start = time.perf_counter()
    train = Training.open(args.capture, args.subset)
    path = args.poses
    poses = train.poses(path)
    mesh = load(args.mesh)
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    binding = sample_faces(mesh, args.spacing)
    n = mesh.num_vertices
    print("锚定", len(binding["parent"]), "网格面", mesh.num_faces, flush=True)
    color, support, variation = project_colors(train, poses, mesh, binding, args.spacing*2.8, out / "visibility")
    mesh.colors_rgb = np.rint(color[:n]*255.).astype(np.uint8)
    save(out / "painted.npz", mesh)
    np.savez(out/"disks.npz", **binding, rgb=color[n:], views=support[n:], spread=variation[n:])
    meta = dict(mesh=sha256_file(args.mesh), training=sha256_file(train.root/"training.json"),
                poses=sha256_file(path), spacing=args.spacing, subset=args.subset,
                anchors=len(binding["parent"]), vertices=n, frames=len(train.keys),
                zero_views=int((support[n:] == 0).sum()), vertex_zero_views=int((support[:n] == 0).sum()),
                median_views=float(np.median(support[n:])), seconds=time.perf_counter()-start)
    print(meta, flush=True)
    atomic_write_json(out / "binding.json", meta, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--subset", choices=["all", "outage", "sparse"], default="all")
    bind(parser.parse_args())
