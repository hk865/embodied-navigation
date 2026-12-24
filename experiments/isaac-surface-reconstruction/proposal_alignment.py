"""只在观测扇区内估计生成候选的米制变换，并保存原始叠加、自由空间过滤和仅补缺口对照。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.completion_align import (
    GravityLockedSurfaceAligner,
)
from completion_eval import combine, filter_generated, ray_samples
from observations import Training
from surface_mesh import load, save


def separate(measured, proposal, width=.012):
    """在实测表面的近邻留出缓冲区，防止渲染或射线查询重复命中有偏差的先验。"""
    points = measured.vertices[measured.faces]
    samples = [measured.vertices, points.mean(1)]
    samples.extend(.5*(points[:, a]+points[:, b]) for a, b in [(0, 1), (1, 2), (2, 0)])
    tree = cKDTree(np.concatenate(samples))
    vertices = proposal.vertices
    face = proposal.faces
    clear = tree.query(vertices)[0] > width
    keep = clear[face].all(axis=1) & (tree.query(vertices[face].mean(1))[0] > width)
    return TriangleMesh(vertices, face[keep], proposal.colors_rgb)


def align(args):
    """在可见扇区估计米制变换，导出原始与受约束的补全对照。"""
    raw = load_json(args.proposal/"proposal.json")
    selection = raw["selections"]
    if (selection["training"] != sha256_file(args.observed/"training.json") or
            selection["poses"] != sha256_file(args.poses) or selection["mesh"] != sha256_file(args.measured) or
            raw["canonical"] != sha256_file(args.proposal/"canonical.npz")):
        raise ValueError("候选与观测扇区不一致")
    training = Training.open(args.observed)
    poses = training.poses(args.poses)
    measured = load(args.measured)
    mesh = load(args.proposal/"canonical.npz")
    rays, views = ray_samples(training, poses, args.depth_seed)
    rng = np.random.default_rng(31)
    points = measured.vertices[rng.choice(measured.num_vertices, min(1600, measured.num_vertices), replace=False)]
    facing = "mono" if raw["inference"]["input"] == "mono" else "front"
    yaw = np.pi+np.radians(selection["views"][facing]["angle"])
    height_ratio = np.ptp(measured.vertices[:, 2])/np.ptp(mesh.vertices[:, 2])
    center = (measured.vertices.max(0)+measured.vertices.min(0))*.5
    fit = GravityLockedSurfaceAligner(surface_sample_count=512, max_iter=36).align(
        canonical_mesh=mesh, measured_points_world=points, free_space_rays=rays, camera_views=views,
        init_center_world=center, init_yaw_rad=float(yaw), init_scale_xyz=np.repeat(height_ratio, 3))
    args.out.mkdir(exist_ok=False, parents=True)
    prior = fit.aligned_mesh
    filtered = filter_generated(training, poses, args.depth_seed, prior)
    missing = separate(measured, filtered)
    save(args.out/"hypothesis.npz", prior)
    for name, extra in (("combined", prior), ("filtered", filtered), ("gaps", missing)):
        save(args.out/(name+".npz"), combine(measured, extra))
    obj = dict(input=sha256_file(args.proposal/"proposal.json"), measured=raw["mesh"], depth_seed=args.depth_seed,
               poses=selection["poses"], rays=len(rays), angle_deg=np.degrees(fit.yaw_rad),
               scale=fit.scale_xyz, center=fit.translation_xyz, loss=[fit.initial_loss, fit.final_loss],
               surface=[fit.initial_surface_rmse_m, fit.final_surface_rmse_m],
               intrusion=[fit.initial_intrusion_rate, fit.final_intrusion_rate], bounds=fit.scale_at_bounds,
               faces=[p.num_faces for p in (measured, prior, filtered, missing)])
    print("表面约束", obj["surface"], obj["scale"], obj["faces"], flush=True)
    atomic_write_json(args.out/"alignment.json", obj, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observed", "poses", "measured", "proposal", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--depth-seed", type=int, default=19)
    args = parser.parse_args()
    align(args)
