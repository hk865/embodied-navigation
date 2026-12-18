"""保持标定和阈值不变，核查跨设备深度偏差与同帧同一激光点可比性。"""
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

from people_score import (
    calibration, camera_points, counts, matching, near_depth, point_records, receipt, regions, table,
)


def local(folder, t, shape):
    meta = receipt(folder)
    if "M3DGR_"+folder.parent.name not in meta["data"]:
        raise ValueError(folder)
    times, scans = point_records(folder)
    poses = np.loadtxt(folder/"aft_mapped_to_init.tum")
    calib = calibration(folder, shape)
    frames = {}
    for i, j, k in matching(t, times, poses[:, 0]):
        frames[i] = scans[j], poses[k]
    return calib, frames


def diagnostics(groups, camera, points, depth, mask):
    z = points[:, 2]
    ids = np.flatnonzero((z >= .4) & (z <= 6))
    u, v = np.rint(camera.project(points[ids])).astype(np.int64).T
    in_fov = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
    ids, u, v = ids[in_fov], u[in_fov], v[in_fov]
    d = depth[v, u] * .001
    valid = (d >= .4) & (d <= 6)
    inner, outer = regions(mask, u, v)
    left, upper = u < depth.shape[1]//2, v < depth.shape[0]//2
    residual = z[ids]-d
    limit = .08 + .025*d
    divisions = dict(all=valid, human=inner, outside=outer, upper=upper, lower=~upper,
                     left=left, right=~left, near=d<2, middle=(d>=2)&(d<4), far=d>=4)
    for key, choose in divisions.items():
        take = valid & choose
        groups[key].append(np.stack([residual[take], limit[take]], axis=1))


def error_stats(groups):
    for k, lines in groups.items():
        res, limit = np.concatenate(lines).T
        yield dict(group=k, valid=len(res), p10=float(np.percentile(res, 10)), median=float(np.median(res)),
                   p90=float(np.percentile(res, 90)), median_abs=float(np.median(abs(res))),
                   near_pct=100*np.mean(abs(res)<=limit), behind_pct=100*np.mean(res>limit),
                   front_pct=100*np.mean(res < -limit))


def pair_people(a, b):
    """在独立合格的近表面人点中选取双向唯一近邻。"""
    if not len(a) or not len(b):
        return np.array([], dtype=int), np.array([], dtype=int)
    dist, j = cKDTree(b).query(a)
    reverse = cKDTree(a).query(b)[1]
    i = np.flatnonzero((dist <= .02) & (reverse[j] == np.arange(len(a))))
    return i, j[i]


def local_people(camera, xyz, depth, mask, flags):
    ix, u, v, _, _ = near_depth(camera, xyz, depth)
    keep = ix[regions(mask, u, v)[0]]
    return xyz[keep], flags[keep]


def investigate(masks, path, output, reference_name="00O", other_path=None, comparison_name="11W"):
    output.mkdir()
    with np.load(masks / (path.name+".npz")) as data:
        t, depth, mask = (data[k] for k in ("t", "depth", "mask"))
    comparison_path = Path(other_path) if other_path else path
    if comparison_path.name != path.name or reference_name == comparison_name:
        raise ValueError("distinct arms on same sequence required")
    sources = {reference_name: local(path/reference_name, t, depth.shape[1:]),
               comparison_name: local(comparison_path/comparison_name, t, depth.shape[1:])}
    frames = sorted(set.intersection(*(set(frames) for calib, frames in sources.values())))
    groups = {name: defaultdict(list) for name in sources}
    rows = []
    for i in frames:
        local_clouds, human = [], []
        for arm, (calib, scans) in sources.items():
            scan, pose = scans[i]
            xyz = camera_points(scan["xyz"], pose, *calib[1:])
            diagnostics(groups[arm], calib[0], xyz, depth[i], mask[i])
            local_clouds.append(xyz)
            human.append(local_people(calib[0], xyz, depth[i], mask[i], scan["flags"]))
        a, b = local_clouds
        equal = len(a) == len(b)
        aligned = int(np.sum(np.linalg.norm(a-b, axis=1) <= .02)) if equal else 0
        (first, fa), (second, fb) = human
        j, k = pair_people(first, second)
        rows.append(dict(image=i, n0=len(a), n1=len(b), equal=int(equal), index_total=len(a) if equal else 0,
                         index_aligned=aligned, human0=len(first), human1=len(second), pairs=len(j),
                         **counts(fa[j], "baseline"), **counts(fb[k], "joint")))
    table(output/"pairs.csv", rows)
    stats = [dict(arm=arm, **line) for arm, by in groups.items() for line in error_stats(by)]
    table(output/"depth.csv", stats)
    totals = Counter()
    for row in rows:
        totals.update({key: value for key, value in row.items() if key != "image"})
    (output/"summary.json").write_text(json.dumps(dict(frames=len(rows), **totals), indent=2)+"\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    investigate(*map(Path, sys.argv[1:4]), *sys.argv[4:])
