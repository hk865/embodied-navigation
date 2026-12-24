"""同一张激光图上将照片分为互不相交的两段，验证近背板法距能否独立重现。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from frozen_layers import load_masks
from layer_parallax import neighbors
from near_layer import NearLayer
from optical_paths import diversity, local_region, nearer_than_reflection


def disjoint_peers(poses):
    """只在各段内部重新寻找有基线的共视机位。两个估计共用激光面和标定，不共享图像。"""
    for half, ids in enumerate(np.array_split(np.arange(len(poses)), 2)):
        for local, frame in enumerate(ids):
            candidates = neighbors(poses[ids], local)
            if len(candidates) >= 2:
                yield half, frame, ids[candidates]


def consensus(frame, gap, noise, n):
    """按宿主求中位数，让同一张图中相距很近的角点只贡献一次。保留零值与负值。"""
    counts = np.bincount(frame, minlength=n)
    hosts = np.flatnonzero(counts >= 3)
    if len(hosts) < 5:
        return np.nan, np.nan, len(hosts), False
    values = np.array([np.median(gap[frame == i]) for i in hosts])
    median = np.median(values)
    mad = np.median(np.abs(values-median))*1.4826
    sigma = np.median(noise)
    good = (4*sigma < median < .8) and mad <= max(2*sigma, .15*median)
    return median, mad, len(hosts), good


def compare_intervals(left, right, sigma):
    """两段都要能复测为正，允许两份独立估计各分担一份像素和配准误差。"""
    difference = np.abs(left[:, 0]-right[:, 0])
    return ((left[:, 3] > 0) & (right[:, 3] > 0)
            & (difference <= np.maximum(2.*sigma, .15*np.minimum(left[:, 0], right[:, 0]))))


def repeat(g, tracks, flow, first):
    """在与首段分离的照片上复核近背板法距。"""
    frame, tile, sheet = tracks["frame"], tracks["tile"], g["sheet"]
    count = int(sheet.max()+1)
    eligible = ((tracks["corner"] > .0001) & (tracks["contrast"] > 5.) & first[tile] & g["use"][tile])
    # 只用各宿主自身的图像对比度、角点与激光面选点，不读跨段形成的匹配标志。
    rows = [[], []]
    for half, i, peers in disjoint_peers(flow.poses):
        lo, hi = np.searchsorted(frame, [i, i+1])
        ids = np.flatnonzero(eligible[lo:hi])+lo
        if not len(ids):
            continue
        data = flow.compare(tracks, ids, peers)
        valid = data["measured"]
        gap = data["gap"][valid]
        ids = ids[valid]
        mirror = nearer_than_reflection(g, tracks, ids, flow.poses, gap)
        rows[half].append(np.c_[ids, gap, mirror])
    votes = []
    fits = np.full((2, count, 4), np.nan)
    sigma = np.full(count, .003)
    for half, entries in enumerate(rows):
        records = np.vstack(entries) if entries else np.empty((0, 3))
        ids = records[:, 0].astype(int)
        gap = records[:, 1]
        active = records[:, 2].astype(bool)
        cells, hosts = tile[ids], frame[ids]
        groups = sheet[cells]
        enough = diversity(sheet, cells, hosts, active)
        for k in np.flatnonzero(enough):
            # 反射路径仅提供独立反证。不得只保留符合判断的间距后再估计中位数。
            take = (groups == k)
            s = g["offset_sigma"][cells[take]]
            sigma[k] = max(sigma[k], np.median(s))
            fits[half, k] = consensus(hosts[take], gap[take], s, len(flow.poses))
        ref = fits[half, groups, 0]
        accept = active & (np.abs(gap-ref) < np.maximum(4*sigma[groups], .2*ref))
        votes.append(np.bincount(cells[accept], minlength=len(sheet)))
    matched = compare_intervals(*fits, sigma)
    support = np.vstack(votes)
    local = local_region(g, (support.sum(0) >= 3) & matched[sheet])
    output = matched[sheet] & first & local
    return dict(repeated=output, fits=fits, repeat_hits=support)


def evaluate(root, folder):
    """汇总两个独立视段的近层估计和重复支持。"""
    cv2.setNumThreads(1)
    receipt, layers, _ = load_masks(folder, False, True, True, True)
    g, tracks = (dict(np.load(folder/(k+".npz"))) for k in ("support", "tracks"))
    flow = NearLayer(root, folder, g)
    result = repeat(g, tracks, flow, layers["first"])
    path = folder/"repeat.npz"
    np.savez_compressed(path, **result)
    info = dict(paths=receipt["paths"], repeat=sha256_file(path),
                area_m2=float(g["area"][result["repeated"]].sum()),
                tiles=int(result["repeated"].sum()), halves=[len(x) for x in np.array_split(flow.poses, 2)])
    atomic_write_json(folder/"repeat.json", info, indent=2)
    print(folder.name, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    evaluate(**vars(parser.parse_args()))
