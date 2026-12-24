"""从历史实收回波建立局部切平面和强度对照。未知区域不生成自由空间证据。"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from observations import Training, read_beams, beam_measurements
from surface_graph import Charts, local_planes, continuous_mesh, sums
from surface_mesh import FirstReturn, load, save
from surface_adjust import face_normals
from visits import prior_files, visit_key, MAPS


def intensity_control(cells, bins, intensity, cosine, size):
    """以同程、同入射角的其他回波作参照。强度差和斜率是诊断特征，不当成透射概率。"""
    # 记录整个历史图的经验响应，以免将雷达随入射角的变化误判成材料差异。
    n = np.bincount(bins)
    mean = np.bincount(bins, intensity)/np.maximum(n, 1)
    diff = intensity-mean[bins]
    std = np.sqrt(np.bincount(bins, diff**2)/np.maximum(n, 1))
    z = diff/np.maximum(std[bins], .002)
    count = np.maximum(np.bincount(cells, minlength=size), 1)
    avg = sums(cells, z, size)/count
    avg_cos = sums(cells, cosine, size)/count
    delta = cosine-avg_cos[cells]
    leverage = sums(cells, delta**2, size)
    slope = sums(cells, delta*z, size)/(leverage+1)
    return dict(mean_intensity=sums(cells, intensity, size)/count, intensity_z=avg,
                intensity_std=np.sqrt(sums(cells, (z-avg[cells])**2, size)/count),
                intensity_slope=slope, cosine_std=np.sqrt(leverage/count), mean_cosine=avg_cos,
                calibration_count=n, calibration_mu=mean, calibration_sigma=std,
                intensity_cosine_r=np.corrcoef(intensity, cosine)[0, 1])


def first_contact(bvh, normals, pose, x, origins=None):
    """实收近端与同一条射线上的首交配对。只在可靠入射角下检验距离与法向残差。"""
    rays, distance = beam_measurements(x, origins)
    predicted, f, weights = bvh.cast(pose, rays, origins)
    cosine = np.abs(((rays @ pose[:3, :3].T)*normals[f]).sum(1))
    test = (f >= 0) & (cosine >= .18)
    gap = distance-predicted
    take = test & (np.abs(gap) < .055) & (np.abs(gap)*cosine < .025)
    return distance, f, cosine, test, gap, take, weights


def observe(train, poses, bvh, graph, streams):
    """把历史回波与图中首交面片配对，收集局部几何和强度支持。"""
    size = len(graph.sheet)
    hits = np.zeros(size, np.int64)
    behind = hits.copy()
    closer = hits.copy()
    xyz = np.zeros((size, 3))
    second = np.zeros((size, 6))
    row, col = np.triu_indices(3)
    normals = face_normals(bvh.mesh)
    readings, frames = [], []
    for i, (key, pose) in enumerate(zip(train.keys, poses)):
        with np.load(train.root/"laser"/(key+".npz")) as raw:
            if streams is None:
                # 独立停稳台架由采集器按同一有效掩码写入强度与端点。
                intensity = raw["intensity"]
            else:
                visit, local = visit_key(key)
                strength = np.load(streams/visit/(local+".npy"))
                if str(raw["ray_source"]) != "deskewed" or len(strength) != len(raw["raw_index"]):
                    raise ValueError("必须通过去畸变包中的原始索引关联实收回波")
                intensity = strength[raw["raw_index"]]
        x, o = read_beams(train.root, key)
        distance, f, cosine, test, gap, take, _ = first_contact(bvh, normals, pose, x, o)
        tile = graph.tile[f[take]]
        behind += np.bincount(graph.tile[f[test & (gap > .15)]], minlength=size)
        closer += np.bincount(graph.tile[f[test & (gap < -.15)]], minlength=size)
        hits += np.bincount(tile, minlength=size)
        endpoint = x[take] @ pose[:3, :3].T + pose[:3, 3]
        xyz += sums(tile, endpoint, size)
        second += sums(tile, endpoint[:, row]*endpoint[:, col], size)
        cells = np.unique(tile)
        frames.append(np.c_[cells, np.full(len(cells), i, np.int32)])
        angle = cosine[take].astype(np.float32)
        bins = (np.minimum(distance[take], 24).astype(np.int32)*20 +
                np.minimum((angle*20).astype(np.int32), 19))
        readings.append((tile, bins, intensity[take], angle))
    tile_frames = np.vstack(frames)
    views = np.bincount(tile_frames[:, 0], minlength=size)
    planes = local_planes(graph, hits, xyz, second, views)
    data = dict(hits=hits, views=views, behind=behind, closer=closer, tile_frames=tile_frames)
    data.update(planes)
    data.update(intensity_control(*(np.concatenate(a) for a in zip(*readings)), size=size))
    radius = np.zeros(size)
    for corner in bvh.mesh.faces.T:
        delta = bvh.mesh.vertices[corner]-planes["center"][graph.tile]
        np.maximum.at(radius, graph.tile, np.linalg.norm(delta, axis=1))
    return dict(radius=radius, **data)


def build(source, run, name):
    """根据建图趟次整理历史激光支持与面片关系。"""
    inputs, path = prior_files(source, name)
    fit(inputs, path, run/"models"/name, name, run/"streams")


def fit(inputs, path, target, name, streams):
    """从实收激光邻域拟合切平面并保存可用区域。"""
    target.mkdir(parents=True)
    train = Training.open(inputs)
    mesh = load(path)
    graph = Charts.build(mesh)
    data = observe(train, train.poses(inputs/"planes.json"), FirstReturn(mesh), graph, streams)
    revised = continuous_mesh(mesh, graph, data)
    save(target/"physical.npz", revised)
    np.savez_compressed(target/"support.npz", **asdict(graph), **data, frames=train.keys)
    shift = np.linalg.norm(mesh.vertices-revised.vertices, axis=1)*1000
    report = dict(name=name, source=sha256_file(path), laser_poses=sha256_file(inputs/"planes.json"),
                  support=sha256_file(target/"support.npz"), physical=sha256_file(target/"physical.npz"),
                  frames=len(train.keys), faces=len(mesh.faces), tiles=len(graph.sheet),
                  sheets=int(graph.sheet.max()+1), hits=int(data["hits"].sum()),
                  usable_tiles=int(data["use"].sum()), supported_m2=float(graph.area[data["use"]].sum()),
                  total_m2=float(graph.area.sum()), intensity_cosine_r=float(data["intensity_cosine_r"]),
                  shifted=int((shift > 0).sum()), shift_mm=np.percentile(shift, [50, 95, 100]).tolist())
    atomic_write_json(target/"physical.json", report, indent=2)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("name", choices=MAPS)
    build(**vars(parser.parse_args()))
