"""对同一把椅子比较缺面保留、对称补全和实测自由空间约束。仅离线评价。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets._common import _rot_z
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.completion_align import (
    AlignmentCameraView, GravityLockedSurfaceAligner, Hunyuan3DCompletionBackend,
)
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_eval import FreeSpaceRay
from assessment import geometry
from observations import Training
from surface_mesh import load, save


def combine(measured, prior):
    """保持测得的三角面原样，额外的面会竞争同一条射线。"""
    return TriangleMesh(np.vstack([measured.vertices, prior.vertices]),
                        np.vstack([measured.faces, prior.faces+measured.num_vertices]),
                        np.vstack([measured.colors_rgb, prior.colors_rgb]))


def filter_generated(train, poses, seed, prior):
    """三角形上取十个样点，两个视角证明穿入自由空间就剔除。未冲突也不能视为已观测。"""
    weights = np.array([(i, j, 3-i-j) for i in range(4) for j in range(4-i)])/3.
    points = (weights @ prior.vertices[prior.faces]).reshape(-1, 3)
    conflicts = np.zeros(prior.num_faces, dtype=int)
    for key, pose in zip(train.keys, poses):
        depth = train.depth(key, seed)
        xyz = transform_points(inverse_transform(pose), points)
        positive = np.flatnonzero(xyz[:, 2] > .15)
        uv = np.floor(train.rig.camera.project(xyz[positive])).astype(int)
        valid = (uv >= 0).all(1) & (uv < [train.rig.width, train.rig.height]).all(1)
        x, y = uv[valid].T
        measured = depth[y, x]
        ids = positive[valid]
        violation = measured - xyz[ids, 2] > .01 + 3*(.002+.00075*measured**2)
        conflicts[np.unique(ids[violation]//len(weights))] += 1
    return TriangleMesh(prior.vertices, prior.faces[conflicts < 2], prior.colors_rgb)


def ray_samples(train, poses, seed):
    """只使用拟合帧中的含噪深度，在最近观测之前划出有余量的自由线段。"""
    views, rays = [], []
    w, h, f = train.rig.width, train.rig.height, train.rig.focal
    optics = train.rig.rays(24)
    rng = np.random.default_rng(29)
    for i in np.linspace(0, len(poses)-1, min(len(poses), 10), dtype=int):
        z = train.depth(train.keys[i], seed)
        pose = poses[i]
        views.append(AlignmentCameraView(z, (f, f, w/2-.5, h/2-.5), pose))
        depth = z[::24, ::24]
        valid = depth > 0.
        pts = transform_points(pose, optics[valid]*depth[valid, None])
        ids = rng.choice(len(pts), min(96, len(pts)), replace=False)
        start = tuple(pose[:3, 3])
        rays.extend(FreeSpaceRay(start, tuple(v), surface_margin_m=.02) for v in pts[ids])
    return rays, views


def complete(args):
    """在同一物件上比较原始缺面、对称补全与自由空间约束。"""
    train = Training.open(args.training)
    poses = train.poses(args.poses)
    meta = load_json(args.model/"model.json")
    if meta["training"] != sha256_file(args.training/"training.json") or meta["poses"] != sha256_file(args.poses):
        raise ValueError("输入与角度子集不一致")
    if load_json(args.measured.parent/"adjust.json")["source"] != sha256_file(args.model/"surface.npz"):
        raise ValueError("使用了其他视角的表面")
    measured = load(args.measured)
    proposal = Hunyuan3DCompletionBackend(mode="cpu_fallback").complete(
        observed_points_world=measured.vertices, observed_colors_rgb=measured.colors_rgb,
        camera_origin_world=poses[:, :3, 3].mean(0))
    mesh = proposal.canonical_mesh
    ready = TriangleMesh(mesh.vertices @ _rot_z(proposal.init_yaw_rad).T + proposal.init_center_world,
                         mesh.faces, mesh.colors_rgb)
    rays, views = ray_samples(train, poses, meta["seed"])
    rng = np.random.default_rng(31)
    points = measured.vertices[rng.choice(measured.num_vertices, min(1600, measured.num_vertices), replace=False)]
    fit = GravityLockedSurfaceAligner(surface_sample_count=512, max_iter=36).align(
        canonical_mesh=mesh, measured_points_world=points, free_space_rays=rays, camera_views=views,
        init_center_world=proposal.init_center_world, init_yaw_rad=proposal.init_yaw_rad)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/"mirrored.npz", combine(measured, ready))
    save(args.out/"constrained.npz", combine(measured, fit.aligned_mesh))
    filtered = filter_generated(train, poses, meta["seed"], fit.aligned_mesh)
    save(args.out/"filtered.npz", combine(measured, filtered))
    return dict(backend=proposal.backend_name, frames=len(poses), measured=sha256_file(args.measured),
                filtered_faces=filtered.num_faces,
                extra_faces=mesh.num_faces, rays=len(rays), raw_intrusion=fit.initial_intrusion_rate,
                aligned_intrusion=fit.final_intrusion_rate, bounds=fit.scale_at_bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "poses", "model", "measured", "evaluation", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary = complete(args)
    print(summary, flush=True)
    atomic_write_json(args.out/"summary.json", summary, indent=2)
    for path in (args.measured, args.out/"mirrored.npz", args.out/"constrained.npz", args.out/"filtered.npz"):
        result = geometry(args.evaluation, path, 2)
        group = result["groups"]["all"]
        print(path.stem, group["coverage"], group["ok10"], result["exterior_false"], group["front30"], flush=True)
        atomic_write_json(args.out/(path.stem+".json"), result, indent=2)
