"""将共视面上的二维掩码拼成跨帧实例，强制同帧不同目标互斥。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from observations import Training
from surface_mesh import load
from surface_instances import pool_masks


def membership(rows, columns):
    """将掩码与面元的对应整理为成员关系。"""
    lens = np.array([len(row) for row in rows], dtype=np.int32)
    coords = np.concatenate(rows) if rows else np.empty(0, np.int32)
    return csr_matrix((np.ones(len(coords), np.float32), coords, np.r_[0, np.cumsum(lens)]),
                      shape=(len(rows), columns))


def exclusive_groups(occupied, pairs):
    """合并任意两组前同时检查它们的全部互斥证据，防止第三个部件间接消除冲突。"""
    occupied = [set(row) for row in occupied]
    parent = np.arange(len(occupied))
    for left, right in pairs:
        i, j = parent[left], parent[right]
        if i == j or occupied[i] & occupied[j]:
            continue
        if len(occupied[i]) < len(occupied[j]):
            i, j = j, i
        parent[parent == j] = i
        occupied[i].update(occupied[j])
    _, ids = np.unique(parent, return_inverse=True)
    return ids


def associate(masks, visibility, frames, labels):
    """在两机位共同能看见的表面上算 Dice，避免拿背面缺失惩罚大视差。"""
    frames = np.asarray(frames, dtype=np.int32)
    shared = (masks @ masks.T).tocoo()
    known = (masks @ visibility.T).toarray()
    a, b, hits = shared.row, shared.col, shared.data
    enough = (a < b) & (hits >= 5) & (frames[a] != frames[b])
    a, b, hits = a[enough], b[enough], hits[enough]
    dice = 2.*hits/(known[a, frames[b]]+known[b, frames[a]])
    sizes = np.diff(masks.indptr)
    share = hits / np.minimum(sizes[a], sizes[b])
    rank = dice * np.minimum(1., share/.3)
    candidates = np.flatnonzero(rank >= np.where(labels[a] == labels[b], .53, .77))
    order = candidates[np.argsort(-rank[candidates], kind="stable")]
    return exclusive_groups([{i} for i in frames], zip(a[order], b[order]))


def resolve(tracks, masks, scores, labels, views, xyz, fg):
    """至少三个机位支持才命名实例。不同轨迹按同一面的累计支持竞争。"""
    best = np.zeros(len(xyz))
    assignment = np.zeros(len(xyz), np.int32)
    classes = ["unknown"]
    members = [[]]
    for ident in np.unique(tracks):
        ids = np.flatnonzero(tracks == ident)
        if len(ids) < 3:
            continue
        evidence = (masks[ids].T @ scores[ids]).ravel()
        wins = (evidence > best) & (evidence >= 1.25) & (evidence >= .11*views)
        if not wins.any():
            continue
        tally = Counter()
        for i in ids:
            tally[labels[i]] += scores[i]*np.sqrt(masks.indptr[i+1]-masks.indptr[i])
        best[wins] = evidence[wins]
        assignment[wins] = len(classes)
        classes.append(str(tally.most_common(1)[0][0]))
        members.append(ids.tolist())
    keep = np.bincount(assignment, minlength=len(classes)) >= 10
    keep[0] = True
    assignment[~keep[assignment]] = 0
    assigned = np.flatnonzero(assignment)
    unknown = np.flatnonzero((assignment == 0) & fg)
    if len(assigned):
        gap, nn = cKDTree(xyz[assigned]).query(xyz[unknown], distance_upper_bound=.045)
        near = np.isfinite(gap)
        assignment[unknown[near]] = assignment[assigned[nn[near]]]
    return assignment, classes, members


def fuse(args):
    """用共视表面合并跨帧实例，保留同帧互斥关系。"""
    cv2.setNumThreads(2)
    fg_data = args.source / "faces"
    model = load_json(fg_data / "components.json")
    if model["mesh"] != sha256_file(args.mesh) or model["track"] != sha256_file(args.poses):
        raise ValueError("三角面或姿态索引已改变")
    fg = np.load(fg_data / "assignment.npz")["foreground"]
    train = Training.open(args.capture)
    mesh = load(args.mesh)
    evidence = []
    _, _, views = pool_masks(train, train.poses(args.poses), args.source, mesh, args.step, evidence)
    lookup, rows, frames, labels, scores = [], [], [], [], []
    for i, (visible, projected) in enumerate(evidence):
        lookup.append(visible)
        for label, score, faces in projected:
            subset = faces[fg[faces]]
            if len(subset) >= 9 and len(subset) > .14*len(faces):
                rows.append(subset)
                frames.append(i)
                labels.append(label)
                scores.append(score)
    labels = np.asarray(labels)
    masks = membership(rows, mesh.num_faces)
    visibility = membership(lookup, mesh.num_faces)
    parents = associate(masks, visibility, np.array(frames), labels)
    xyz = mesh.vertices[mesh.faces].mean(1)
    result, names, members = resolve(parents, masks, np.array(scores), labels, views, xyz, fg)
    counts = list(map(len, members))
    observed = [[frames[i] for i in group] for group in members]
    np.savez_compressed(fg_data / "linked.npz", linked=result, groups=parents)
    atomic_write_json(fg_data / "links.json", dict(linked=names, views=counts, observed=observed, proposals=len(rows)), indent=2)
    print(len(rows), Counter(names).most_common(12))
    for i in np.argsort(np.bincount(result))[::-1][:16]:
        if i and np.any(result == i):
            points = xyz[result == i]
            print(i, names[i], counts[i], len(points), np.round(points.mean(0), 2), np.round(np.ptp(points, 0), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "poses", "mesh", "source"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--step", type=int, default=2)
    fuse(parser.parse_args())
