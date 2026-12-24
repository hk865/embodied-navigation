"""按预测实例移除遮挡。仅在闭合的桌面边界内，比较外推平面和回访实测。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.floor_plane import _fit_plane_pca
from export_scene import write_assets
from observations import Training, read_rgb
from surface_mesh import FirstReturn, edge_counts, load, texture_lookup
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh


def outline(kept, removed):
    """复用旧网格的整个边界。若开口连到桌边或有多重环，拒绝自动补面。"""
    edges, n = edge_counts(kept)
    boundary = edges[(n == 1) & np.isin(edges, np.unique(removed)).all(1)]
    neighbors = defaultdict(list)
    for a, b in boundary:
        neighbors[a].append(b)
        neighbors[b].append(a)
    if not neighbors or any(len(v) != 2 for v in neighbors.values()):
        raise ValueError("局部边界不闭合")
    first = min(neighbors)
    loop = [first, neighbors[first][0]]
    while True:
        a, b = neighbors[loop[-1]]
        nxt = b if a == loop[-2] else a
        if nxt == first:
            break
        loop.append(nxt)
    if len(loop) != len(neighbors):
        raise ValueError("包含多重边界")
    return np.array(loop)


def disk(points, loop, origin, first):
    """保留外缘拓扑，用共边的环带和细三角片连接实测区域。"""
    import mapbox_earcut

    border = points[loop, :2]-origin
    radius = cv2.pointPolygonTest(border.astype(np.float32), (0., 0.), True)
    if radius <= .02:
        raise ValueError("开口不足以覆盖支撑区域")
    radius -= .002
    step = .0025
    angle = np.arange(int(np.ceil(2*np.pi*radius/step)))
    angle = angle * (2*np.pi/len(angle))
    rim = radius*np.column_stack([np.cos(angle), np.sin(angle)])
    anchors = np.vstack((border, rim))
    ends = np.array([len(loop), len(anchors)], np.uint32)
    cuff = mapbox_earcut.triangulate_float64(anchors, ends).reshape(-1, 3)
    lookup = np.r_[loop, first+np.arange(len(rim))]
    xy = np.mgrid[-radius:radius:step, -radius:radius:step].reshape(2, -1).T
    inside = xy[np.linalg.norm(xy, axis=1) < radius-step]
    new_xy = np.vstack((rim, inside)) + origin
    faces = np.vstack((lookup[cuff], first + Delaunay(new_xy).simplices)).astype(np.int32)
    edges, count = edge_counts(faces)
    expected = set(map(tuple, np.sort(np.c_[loop, np.roll(loop, 1)], 1)))
    if np.any(count > 2) or set(map(tuple, edges[count == 1])) != expected:
        raise ValueError("补片未封闭所有边界")
    return new_xy, faces


def flat(plane, xy):
    """按给定水平坐标求平面预测高度。"""
    normal, offset = plane
    return np.column_stack((xy, -(xy @ normal[:2]+offset)/normal[2]))


def heights(bvh, initial):
    """沿探测方向查询首交高度。"""
    start = initial + [0., 0., .05]
    depth, face, _ = bvh.trace(start, np.broadcast_to([0., 0., -1.], start.shape))
    result = start.copy()
    result[:, 2] -= depth
    return result, face


def observe(train, poses, points, seed):
    """按回访彩色和扰动深度做可见性投票，遮挡与未命中不填色。"""
    colors = []
    for key, t in zip(train.keys, poses):
        camera = (points-t[:3, 3]) @ t[:3, :3]
        x, y = np.floor(train.rig.camera.project(camera)).astype(int).T
        valid = (x >= 0) & (y >= 0) & (x < train.rig.width) & (y < train.rig.height) & (camera[:, 2] > .1)
        x, y = x.clip(0, train.rig.width-1), y.clip(0, train.rig.height-1)
        visible = valid & (np.abs(train.depth(key, seed)[y, x]-camera[:, 2]) < .012)
        colors.append(np.where(visible[:, None], read_rgb(train.root, key)[y, x], np.nan).astype(np.float32))
    counts = np.isfinite(np.asarray(colors)[:, :, 0]).sum(0)
    if counts.min() < 3:
        raise ValueError("回访可见像素数不足")
    return np.nanmedian(colors, 0).round().astype(np.uint8), counts


def soften(image, atlas, vertices, faces, uvs, boundary, xyz, size, width):
    """按到实际接缝的距离混合两次观测。只改纹理，保持回访几何和采样标记。"""
    table = TriangleMesh(vertices, faces, np.zeros_like(vertices, dtype=np.uint8))
    bvh = FirstReturn(table)
    starts = xyz + [0., 0., .04]
    depth, face, bary = bvh.trace(starts, np.broadcast_to([0., 0., -1.], starts.shape))
    tex = uvs.copy()
    tex[:, :, 1] = 1.-tex[:, :, 1]
    old = texture_lookup(atlas, tex, face, bary, (size, size)).reshape(-1, 3)[:, ::-1]
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [boundary.round().astype(np.int32)], 1)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    a = np.clip((dist.ravel()-1.5)/width, 0., 1.)
    a = np.where((face >= 0) & (np.abs(depth-.04) < .009), a*a*(3.-2.*a), 1.)
    return np.rint(image*a[:, None]+old*(1-a[:, None])).astype(np.uint8)


def update(args):
    """移除预测遮挡物，在封闭桌面范围内比较外推与复访实测。"""
    train = Training.open(args.capture)
    poses = train.poses(args.poses)
    evidence = load_json(args.source/"model.json")
    if sha256_file(args.source/"surface.npz") != load_json(args.revisit.parent/"adjust.json")["source"]:
        raise ValueError("回访表面与测距模型不匹配")
    if evidence["poses"] != sha256_file(args.poses) or evidence["training"] != sha256_file(train.root/"training.json"):
        raise ValueError("回访模型、轨迹或图像不匹配")
    info = load_json(args.asset/"scene.json")
    cup = next(n for n in info["nodes"] if n["category"] == "cup")
    table = next(n for n in info["nodes"] if n["category"] == "dining table")
    base = np.array(info["origin"])
    center = np.array(cup["pivot"]) + base
    with np.load(args.asset/"surface.npz") as arrays:
        v = arrays["vertices"] + base
        f, tags, uv = arrays["faces"], arrays["instances"], arrays["uv"]
    c = v[f].mean(1)
    radius = np.linalg.norm(c[:, :2]-center[:2], axis=1)
    support = (tags == table["index"]) & (np.abs(c[:, 2]-center[2]) < .025)
    cut = float(max(cup["size"][:2]))
    remove = support & (radius < cut)
    ring = c[support & (radius >= cut) & (radius < 1.5*cut)]
    plane = _fit_plane_pca(ring)
    if plane is None or plane[0][2] < .98 or np.percentile(np.abs(ring @ plane[0]+plane[1]), 95) > .003:
        raise ValueError("局部邻域不足以支持平面假设")
    loop = outline(f[(tags == table["index"]) & ~remove], f[remove])
    xy, patch = disk(v, loop, center[:2], len(v))
    prior = flat(plane, xy)
    bvh = FirstReturn(load(args.revisit))
    measured, face = heights(bvh, prior)
    if (face < 0).any() or np.max(np.abs(measured[:, 2]-prior[:, 2])) > .02:
        raise ValueError("回访未覆盖或与旧面变化过大，保留未知")
    points = np.vstack([v, measured])
    triangles = np.vstack((f[~remove], patch))
    instances = np.r_[tags[~remove], np.full(len(patch), table["index"], np.int32)]
    size = 192
    origin = center[:2] - .15
    pixels = (np.indices((size, size))[::-1].reshape(2, -1).T+.5) * (.30/size) + origin
    color_pts = flat(plane, pixels)
    color_pts, seen = heights(bvh, color_pts)
    inside = np.linalg.norm(pixels-center[:2], axis=1) < cut*1.46
    if (seen[inside] < 0).any():
        raise ValueError("纹理回访范围有漏测")
    patch_color, counts = observe(train, poses, color_pts[inside], evidence["seed"])
    image = np.broadcast_to(np.median(patch_color, axis=0), (size*size, 3)).copy().astype(np.uint8)
    image[inside] = patch_color
    atlas = cv2.imread(str(args.asset/"atlas.png"))
    if args.feather > 0.:
        table_faces = tags == table["index"]
        boundary = (v[loop, :2]-origin)*size/.30-.5
        image = soften(image, atlas, v, f[table_faces], uv[table_faces], boundary,
                       color_pts, size, args.feather*size/.30)
    h, w = atlas.shape[:2]
    extra = np.broadcast_to(image[0], (size, w, 3)).copy()
    extra[:, :size] = image.reshape(size, size, 3)[:, :, ::-1]
    cropped = uv[~remove].copy()
    cropped[:, :, 1] = (cropped[:, :, 1]*h+size)/(h+size)
    new_uv = (points[patch, :2]-origin)*size/.30
    new_uv[:, :, 1] = size-new_uv[:, :, 1]
    coords = np.vstack((cropped, new_uv/[w, h+size])).astype(np.float32)
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    if not cv2.imwrite(str(out/"atlas.png"), np.vstack([atlas, extra]), [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError("写入纹理失败")
    np.savez(out/"contact.npz", prior=prior, measured=measured, faces=face, loop=loop, votes=counts, origin=center)
    record = dict(feather_m=args.feather, table=table["index"], cup=cup["index"], new_faces=len(patch), replaced=int(remove.sum()),
                  vertex_start=len(v), face_start=len(f)-int(remove.sum()), radius=cut, measured=len(prior),
                  color_votes=[int(counts.min()), float(np.median(counts)), int(counts.max())],
                  plane_difference_mm=float(np.mean(np.abs(prior[:, 2]-measured[:, 2]))*1000),
                  source=sha256_file(args.asset/"scene.json"), revisit=sha256_file(args.revisit),
                  support_plane=[plane[0].tolist(), float(plane[1])], patch=sha256_file(out/"contact.npz"))
    atomic_write_json(out/"contact.json", record, indent=2)
    print(record, flush=True)
    names = {node["index"]: node["category"] for node in info["nodes"]}
    write_assets(points, triangles, coords, instances, names, out, sha256_file(out/"contact.json"), base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("asset", "capture", "poses", "source", "revisit", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--feather", type=float, default=0.)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    update(args)
