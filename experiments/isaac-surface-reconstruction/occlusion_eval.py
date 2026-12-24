"""对不可观测的几何做配对反例。先用遮挡期预测平面，再只用移杯后训练视角做重建。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import load_json, atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.backend.floor_plane import _fit_plane_pca
from assessment import HeldOut, scores
from contact_reveal import flat, heights
from observations import read_rgb
from surface_mesh import FirstReturn, load


def pulse_ids(packet):
    """Isaac 返回数组会因缺测压缩。跨次采集必须匹配圈内发射时间和线号。"""
    result = (packet["offset"].astype(np.int64) << 16) | packet["channel"].astype(np.int64)
    if np.unique(result).size != len(result):
        raise ValueError("一束有多个返回，需先按回波类型分开")
    return result


def compare(a, b):
    """配对相机和同一原始射线编号，分开统计近似相等和完全相等。"""
    left, right = load_json(a/"manifest.json")["frames"], load_json(b/"manifest.json")["frames"]
    depths, changed, colors, laser, different, reach = [], [], [], [], [], []
    grazing, counts = 0, np.zeros(2, int)
    spec = load_json(a/"config.json")["coaster"]
    pivot = np.array(spec["base"])
    for f, g in zip(left, right, strict=True):
        key = f["key"]
        if key != g["key"] or f["T_world_camera"] != g["T_world_camera"]:
            raise ValueError("配对视角不一致")
        x, y = [cv2.imread(str(directory/"depth"/(key+".png")), -1) for directory in (a, b)]
        depths.append(x.size)
        changed.append(int(np.count_nonzero(x != y)))
        colors.append(np.abs(read_rgb(a, key).astype(np.int16)-read_rgb(b, key)).mean())
        with np.load(a/"laser"/(key+".npz")) as p, np.load(b/"laser"/(key+".npz")) as q:
            same, m, n = np.intersect1d(pulse_ids(p), pulse_ids(q), return_indices=True)
            first, second = p["xyz"][m], q["xyz"][n]
            r, s = np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1)
            grazing += int((np.linalg.norm(first/r[:, None]-second/s[:, None], axis=1) > .001).sum())
            gap = np.abs(r-s)
            for i, packet in enumerate((p, q)):
                delta = transform_points(np.asarray(f["T_world_lidar"]), packet["xyz"]) - pivot
                core = np.linalg.norm(delta[:, :2], axis=1) < spec["opening"]-.001
                counts[i] += (core & (delta[:, 2] > -.002) & (delta[:, 2] <= spec["height"]+.0005)).sum()
            laser.append(len(same))
            different.append(int((gap > .001).sum()))
            reach.append(len(p["xyz"])+len(q["xyz"])-2*len(same))
    return dict(frames=len(left), total_pixels=sum(depths), depth_changed=sum(changed), rgb_mae=float(np.mean(colors)),
                paired_laser=sum(laser), gap_over_mm=sum(different), unmatched_laser=sum(reach),
                direction_gap_mrad=grazing, cap_or_socket_hits=counts.tolist())


def local_plane(mesh, center):
    """在目标附近拟合局部支撑平面。"""
    points = mesh.vertices
    r = np.linalg.norm(points[:, :2]-center[:2], axis=1)
    ring = points[(r > .065) & (r < .105) & (np.abs(points[:, 2]-center[2]) < .075)]
    return _fit_plane_pca(ring[np.abs(ring[:, 2]-np.median(ring[:, 2])) < .004])


def probe(run, name, center):
    """查询指定重建结果在遮挡中心附近的表面。"""
    hidden = run/"models"/(name+"_hidden")/"screened_thin_fit"/"refined.npz"
    measured = run/"models"/(name+"_open")/"screened_thin_fit"/"refined.npz"
    plane = local_plane(load(hidden), center)
    bvh = FirstReturn(load(measured))
    n, d = plane
    grid = np.mgrid[-.06:.0601:.0005, -.06:.0601:.0005].reshape(2, -1).T
    nominal = flat(plane, grid+center[:2])
    xyz, face = heights(bvh, nominal)
    core = (np.linalg.norm(grid, axis=1) <= .010)
    gap = (nominal-xyz)[:, 2]
    sample = core & (face >= 0)
    held = HeldOut(run/"captures"/(name+"_open"), 1)
    prior, revisit, radius = [], [], []
    for key, T in held.poses.items():
        t = np.asarray(T)
        depth, masks = held.view(key, t)
        valid = masks["all"]
        z, rays = depth[valid], held.rays[valid]
        world = transform_points(t, z[:, None]*rays)
        r = np.linalg.norm(world[:, :2]-center[:2], axis=1)
        near = r < .055
        optical = rays[near]
        pred = bvh.cast(t, optical)[0]
        flat_z = -(t[:3, 3] @ n+d)/(optical @ t[:3, :3].T @ n)
        prior.append(flat_z-z[near])
        revisit.append(np.where(pred > 0, pred-z[near], np.nan))
        radius.append(r[near])
    radius = np.concatenate(radius)
    metrics = {}
    for method, ev in (("plane", prior), ("revisit", revisit)):
        errors = np.concatenate(ev)
        metrics[method] = {}
        for part, mask in dict(center=radius < .015, transition=(radius >= .015) & (radius < .025),
                               surrounding=radius >= .025).items():
            metrics[method][part] = scores(errors[mask & np.isfinite(errors)], mask.sum())
    return dict(occluded=sha256_file(hidden), measured=sha256_file(measured),
                recovered_mm=float(np.median(gap[sample])*1000), observed_fraction=float(sample.sum()/core.sum()),
                count=int(core.sum()), normal=n.tolist(), offset=float(d), groups=metrics), gap, face >= 0


def score(run):
    """配对比较遮挡时的预测与移杯后实测结果。"""
    info = load_json(run/"delivery/lounge_filtered/scene.json")
    cup = next(row for row in info["nodes"] if row["category"] == "cup")
    center = np.array(cup["pivot"]) + info["origin"]
    paired = {}
    profiles = {}
    for state in ("hidden", "open"):
        a, b = [run/"captures"/(name+"_"+state) for name in ("flat", "socket")]
        paired[state] = compare(a, b)
        print(state, paired[state])
    summary = {}
    for name in ("flat", "socket"):
        record, delta, valid = probe(run, name, center)
        summary[name] = record
        profiles[name] = np.where(valid, delta, np.nan).reshape(241, 241)
        print(name, record["recovered_mm"], record["observed_fraction"])
        for key, value in record["groups"].items():
            print(key, [(k, row["n"], round(row["ok10"]*100., 2), round(row["mae_mm"], 3))
                        for k, row in value.items()])
    np.savez(run/"scores"/"profiles.npz", **profiles)
    atomic_write_json(run/"scores"/"occlusion.json", dict(paired=paired, center=center.tolist(), cases=summary),
                      indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    cv2.setNumThreads(2)
    score(parser.parse_args().run)
