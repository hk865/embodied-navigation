"""复访时用共同训练机位保持地图坐标，在重叠且同向的区域约束新网格顶点。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.trajectory_metrics import align_umeyama_se3
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.mesh_derivation import (
    compute_vertex_normals,
)
from surface_adjust import face_normals
from surface_mesh import FirstReturn, load, save


def shared_frame(old, joint):
    """通过已在旧模型中使用过的轨迹段恢复原坐标系，无需评分姿态。"""
    parent = load_json(old/"visits.json")["segments"]
    segments = load_json(joint/"visits.json")["segments"]
    if segments[:len(parent)] != parent:
        raise ValueError("旧段的来源、顺序和参与平面求解的时刻必须一致")
    before, after = [load_json(base/"planes.json") for base in (old, joint)]
    # 错配了相同目录中不同采样预算的平面结果时，不能用残缺的公共时刻拟合。
    for parts, poses in ((parent, before), (segments, after)):
        expected = {f"{i}_{k:05d}" for i, segment in enumerate(parts) for k in segment["ticks"]}
        if expected != poses.keys():
            raise ValueError("平面求解时刻与采样清单不一致")
    x, y = [np.array([poses[k] for k in before])[:, :3, 3] for poses in (after, before)]
    rotation, offset = align_umeyama_se3(x, y)
    return rotation, offset, len(before)/len(after)


def overlap_offsets(previous, mesh, pitch, weight):
    """沿新顶点法线双向首交。薄片两侧、折角和未知区域未取得一致对应时不拉动。"""
    normals = compute_vertex_normals(mesh.vertices, mesh.faces)
    reference = face_normals(previous)
    gate = .5*pitch
    bvh = FirstReturn(previous)
    lo, left, _ = bvh.trace(mesh.vertices-gate*normals, normals)
    hi, right, _ = bvh.trace(mesh.vertices+gate*normals, -normals)
    valid = ((left >= 0) & (right >= 0) & (lo < 2*gate) & (hi < 2*gate) &
             (np.abs(lo+hi-2*gate) < .01*gate))
    for ids in (left, right):
        valid &= np.einsum("ij,ij->i", reference[ids], normals) >= .96
    # 以公共机位占比为经验上限，接近门限时逐渐归零。旧面与新面共享观测，不能当作独立测量。
    distance = (lo-hi)*.5
    gain = np.where(valid, weight*(1.-np.square(np.clip(distance/gate, -1., 1.)))**2, 0.)
    return normals*(distance*gain)[:, None], valid


def preserve_orientation(mesh, shifts):
    """共享边两端统一更新，发生翻转的三角形先冻结三个顶点，再检查邻面。"""
    original = face_normals(mesh)
    moved = (mesh.vertices+shifts).astype(np.float32)
    while True:
        a, b, c = moved[mesh.faces].transpose(1, 0, 2)
        affected = np.any((moved != mesh.vertices).any(axis=1)[mesh.faces], axis=1)
        bad = affected & (np.einsum("ij,ij->i", np.cross(b-a, c-a), original) <= 0.)
        if not bad.any():
            break
        ids = np.unique(mesh.faces[bad])
        moved[ids] = mesh.vertices[ids]
    return TriangleMesh(moved, mesh.faces, mesh.colors_rgb)


def compare(parent, extension, old_mesh, new_mesh, output, pitch):
    """以共同视角配准复访网格，在同向重叠区域比较表面。"""
    prior, full = load(old_mesh), load(new_mesh)
    rotation, offset, weight = shared_frame(parent, extension)
    moved = TriangleMesh((full.vertices@rotation.T+offset).astype(np.float32), full.faces, full.colors_rgb)
    output.mkdir(parents=True)
    save(output/"aligned.npz", moved)
    report = dict(previous=sha256_file(old_mesh), joint=sha256_file(new_mesh), pitch=pitch,
                  offset_mm=(offset*1000).tolist(), degrees=float(Rotation.from_matrix(rotation).magnitude()*180/np.pi),
                  rotation=rotation.tolist(), overlap_weight=weight)
    for name, mesh in [("anchored", full), ("combined", moved)]:
        shifts, valid = overlap_offsets(prior, mesh, pitch, weight)
        result = preserve_orientation(mesh, shifts)
        save(output/(name+".npz"), result)
        distance = np.linalg.norm(result.vertices-mesh.vertices, axis=1)
        report[name] = dict(eligible=int(valid.sum()), changed=int((distance > 0).sum()),
                            vertices=len(distance), largest_mm=float(distance.max()*1.e3))
    atomic_write_json(output/"support.json", report, indent=2)
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "extension", "old_mesh", "new_mesh", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--pitch", type=float, required=True)
    compare(**vars(cli.parse_args()))
