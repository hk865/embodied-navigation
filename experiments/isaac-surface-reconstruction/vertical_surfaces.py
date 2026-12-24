"""从多圈原生激光提取重复立片，区分薄结构、稠密实测面和缺测区的补充回波。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from observations import Training, inside, read_laser
from surface_mesh import compact, load, save


def strips(points, region, pitch):
    """排除地面和天花板，以水平截面的重复性判断细长结构。高度只延伸到实际观测。"""
    lower, upper = region
    cells = ((points[:, :2]-lower[:2])/pitch).astype(np.int32)
    shape = tuple(np.ceil((upper[:2]-lower[:2])/pitch).astype(int)+1)
    indices = np.ravel_multi_index(cells.T, shape)
    crop = (points[:, 2] > lower[2]+.33) & (points[:, 2] < upper[2]-.41)
    mass = np.bincount(indices[crop], minlength=np.prod(shape)).reshape(shape)
    neighbor = np.ones((3, 3), bool)
    marks = ndimage.binary_closing(mass >= 5, structure=neighbor)
    regions, count = ndimage.label(marks, structure=neighbor)
    group = regions.ravel()[indices]
    sizes = np.bincount(group, minlength=count+1)
    low, high = np.full(count+1, np.inf), np.full(count+1, -np.inf)
    np.minimum.at(low, group[crop], points[crop, 2])
    np.maximum.at(high, group[crop], points[crop, 2])
    candidates = np.flatnonzero((high-low > 1.2) & (sizes > 300) & (sizes < 30000))
    valid = np.flatnonzero(np.isin(group, candidates))
    order = valid[np.argsort(group[valid])]
    hints = []
    for ids in np.split(order, sizes[candidates].cumsum()[:-1]):
        if not len(ids):
            continue
        xy = points[ids[crop[ids]], :2]
        _, axes = np.linalg.eigh(np.cov(xy.T))
        cross, along = axes.T
        extent = np.ptp(np.percentile(xy @ axes, [1, 99], axis=0), axis=0)
        if not (.06 < extent[1] < .16 and extent[0] < .03):
            continue
        a, b = np.percentile(xy @ along, [.3, 99.7])
        midway = cross*np.median(xy @ cross) + along*(a+b)/2
        bottom, top = np.percentile(points[ids, 2], [.5, 99.5])
        hints.append([*midway, *(along*(b-a)*.5), bottom, top, len(ids)])
    result = []
    for row in hints:
        center = np.array(row[:2])
        main = np.array(row[2:4])
        main = main/np.linalg.norm(main)
        repeated = 0
        for other in hints:
            delta = other[:2]-center
            distance = np.linalg.norm(delta)
            span = np.array(other[2:4])
            if (.065 < distance < .32 and abs(delta @ main) < distance*.36
                    and abs(span @ main) > np.linalg.norm(span)*.988):
                repeated += 1
        if repeated >= 2:
            result.append(row)
    return np.array(result).reshape(-1, 7)


def tessellate(rows, step):
    """宽度与高度分开采样，立片使用双面显示，厚度不由雷达散布决定。"""
    vertices, faces, start = [], [], 0
    for x, y, dx, dy, low, high, _ in rows:
        nx, nz = np.ceil(np.array([2*np.hypot(dx, dy), high-low])/step).astype(int)
        u, z = np.meshgrid(np.linspace(-1, 1, nx+1), np.linspace(low, high, nz+1))
        verts = np.column_stack([x+dx*u.ravel(), y+dy*u.ravel(), z.ravel()])
        ids = start + np.arange(len(verts)).reshape(nz+1, nx+1)[:-1, :-1].ravel()
        faces.extend([ids[:, None]+[0, 1, nx+2], ids[:, None]+[0, nx+2, nx+1]])
        start += len(verts)
        vertices.append(verts)
    if not vertices:
        return np.empty((0, 3)), np.empty((0, 3), np.int32)
    return np.vstack(vertices), np.vstack(faces).astype(np.int32)


def integrate(base, extra, panels):
    """保持原面编号，补充层可以单独取出，严禁跨过两类传感器的深度冲突缝合。"""
    p, f = panels
    pos = np.vstack((base.vertices, extra.vertices, p)).astype(np.float32)
    faces = np.vstack((base.faces, extra.faces+len(base.vertices), f+len(base.vertices)+len(extra.vertices)))
    return TriangleMesh(pos, faces.astype(np.int32), np.full_like(pos, 130, dtype=np.uint8))


def build(args):
    """从多次扫描提取重复立面，分开记录薄结构与缺测补充。"""
    train = Training.open(args.capture)
    poses = train.poses(args.poses)
    all_pts = []
    for key, pose in zip(train.keys, poses):
        pts = transform_points(pose, read_laser(args.capture, key))
        all_pts.append(pts[inside(pts, train.region)].astype(np.float32))
    rows = strips(np.vstack(all_pts), train.region, .006)
    panels = tessellate(rows, .019)
    base, extra = load(args.dense), load(args.laser)
    centers = extra.vertices[extra.faces].mean(1)
    samples = np.vstack((base.vertices, base.vertices[base.faces].mean(1)))
    distance = cKDTree(samples).query(centers, workers=4)[0]
    missing = distance > .038
    raw = compact(extra.vertices, extra.faces[missing], 10)
    if len(rows):
        proximity = cKDTree(panels[0]).query(centers, workers=4, distance_upper_bound=.057)[0]
        missing &= ~np.isfinite(proximity)
    supplement = compact(extra.vertices, extra.faces[missing], 10)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/"extended.npz", integrate(base, raw, tessellate([], .019)))
    save(args.out/"layered.npz", integrate(base, supplement, panels))
    meta = dict(poses=sha256_file(args.poses), dense=sha256_file(args.dense), laser=sha256_file(args.laser),
                base=len(base.faces), raw_added=len(raw.faces), supplement=len(supplement.faces),
                panels=len(panels[1]), components=len(rows), strips=rows.tolist())
    print({k: v for k, v in meta.items() if k != "strips"})
    atomic_write_json(args.out/"layers.json", meta, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "poses", "dense", "laser", "out"):
        parser.add_argument(name, type=Path)
    build(parser.parse_args())
