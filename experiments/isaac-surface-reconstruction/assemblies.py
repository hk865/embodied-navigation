"""按三维邻近性剔除投影错收，将相互补足的部件登记成可撤销的组合。"""

from __future__ import annotations

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import (
    ObjectMeshConfig, cluster_foreground_objects,
)
from surface_mesh import load
from link_instances import exclusive_groups


def intact(xyz, ids, support):
    """移除远处少量误收。保留主片及其附近聚簇供后续部件组合。"""
    cfg = ObjectMeshConfig(cluster_voxel_m=.067, min_cluster_points=1, min_object_height_m=0.,
                           min_object_span_m=0., max_object_span_m=30.)
    result = ids.copy()
    for i in np.unique(ids[ids > 0]):
        idx = np.flatnonzero(ids == i)
        clusters = cluster_foreground_objects(xyz[idx], cfg)
        largest = max(clusters, key=lambda cluster: support[idx[cluster]].sum())
        tree = cKDTree(xyz[idx[largest]])
        for part in clusters:
            if part is largest:
                continue
            near = tree.query(xyz[idx[part]], distance_upper_bound=.17)[0]
            if not np.isfinite(near).any() or len(part) < 3:
                result[idx[part]] = 0
    return result


def attach(xyz, ids, classes, observations=None, min_separate=1):
    """重叠候选按空间范围和物件关系组合。保存每个组成部分，不做不可逆的网格焊接。"""
    groups = defaultdict(list)
    for i in np.unique(ids[ids > 0]):
        category = classes[i]
        groups["plant" if category in ("potted plant", "vase") else category].append(int(i))
    edges = []
    for category, members in groups.items():
        if len(members) < 2:
            continue
        bounds = {i: np.percentile(xyz[ids == i], [2, 98], axis=0) for i in members}
        for a, i in enumerate(members):
            lo, hi = bounds[i]
            for j in members[a+1:]:
                low, high = bounds[j]
                span = np.maximum(np.minimum(hi-lo, high-low), .008)
                overlap = np.minimum(hi, high) - np.maximum(lo, low)
                ratio = overlap / span
                together = (ratio > .56).all()
                if category == "plant":
                    together |= (ratio[:2] > .49).all() and overlap[2] > -.11
                if together:
                    edges.append((-float(ratio[:2].min()), i, j))
    # 同帧分离的证据达到门槛后，禁止合并两个同类实例，允许花盆和植株这类不同部件组合。
    history = observations if observations is not None else [[] for _ in classes]
    occupied = [set() for _ in classes]
    frames = [set(row) for row in history]
    for members in groups.values():
        for k, i in enumerate(members):
            for j in members[k+1:]:
                if classes[i] == classes[j] and len(frames[i] & frames[j]) >= min_separate:
                    occupied[i].add((i, j))
                    occupied[j].add((i, j))
    cluster = exclusive_groups(occupied, ((i, j) for _, i, j in sorted(edges)))
    labels, names, components = np.zeros_like(ids), ["unknown"], []
    for part in dict.fromkeys(cluster[np.unique(ids[ids > 0])]):
        children = [int(i) for i in np.flatnonzero(cluster == part)]
        name = max(children, key=lambda i: np.count_nonzero(ids == i))
        where = np.isin(ids, children)
        labels[where] = len(names)
        components.append(children)
        names.append(classes[name])
    return labels, names, components


def assemble(mesh_path, folder):
    """按三维邻近关系筛除投影误收并登记可撤销的部件组合。"""
    if load_json(folder/"components.json")["mesh"] != sha256_file(mesh_path):
        raise ValueError("使用了不同三角形索引")
    mesh = load(mesh_path)
    xyz = mesh.vertices[mesh.faces].mean(1)
    tracks = load_json(folder/"links.json")
    classes = tracks["linked"]
    old = np.load(folder/"linked.npz")["linked"]
    evidence = np.load(folder/"assignment.npz")
    # 防止过度细分的门框以三角形数量压过多视角一致的物体主体。
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    area = .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)
    support = (evidence["confidence"]*evidence["views"] + .05)*np.sqrt(area)
    variants = [(np.ones(len(support)), "assemblies", "assembly", None, 1),
                (support, "supported", "supported", None, 1),
                (support, "exclusive", "exclusive", tracks["observed"], 1),
                (support, "repeated", "repeated", tracks["observed"], 3)]
    for weight, file, report, observed, required in variants:
        cleaned = intact(xyz, old, weight)
        labels, names, children = attach(xyz, cleaned, classes, observed, required)
        np.savez_compressed(folder/(file+".npz"), cleaned=cleaned, assembled=labels)
        atomic_write_json(folder/(report+".json"), dict(cleaned=classes, assembled=names, children=children), indent=2)
        print("剔除面片", int(np.sum(cleaned != old)), "组合后物体", len(names)-1,
              "合并", [v for v in children if len(v)>1][:10])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    assemble(args.mesh, args.folder)
