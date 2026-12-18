"""同一时轴比较位姿与留出深度。仅供离线评测。"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp
from embodied_navigation.localization_mapping.backend.trajectory_metrics import (
    align_umeyama_se3, position_errors,
)


def poses(trace, t, rotation=False):
    """只插值首末有效时间内受相邻状态支持的位置。"""
    x = trace[:, 0]
    if (np.diff(x) <= 0).any() or not np.isfinite(trace).all():
        raise ValueError("invalid pose stream")
    right = np.clip(np.searchsorted(x, t), 1, len(x)-1)
    l, r = x[right-1], x[right]
    keep = (t >= x[0]) & (t <= x[-1]) & ((r-l <= 0.16) | (l == t) | (r == t))
    xyz = np.stack([np.interp(t, x, trace[:, i]) for i in (1, 2, 3)], axis=1)
    if not rotation:
        return keep, xyz
    mat = np.full((len(t), 3, 3), np.nan)
    mat[keep] = Slerp(x, Rotation.from_quat(trace[:, 4:8]))(t[keep]).as_matrix()
    return keep, xyz, mat


def errors(t, truth, pred):
    """无尺度对齐，只考察有位置参考的世界系位移，不推断真值姿态。"""
    r, p = align_umeyama_se3(pred, truth)
    aligned = pred @ r.T + p
    d = position_errors(aligned, truth)[0]
    k = np.minimum(np.searchsorted(t, t+1.0), len(t)-1)
    k = np.where(abs(t[k-1]-t-1) < abs(t[k]-t-1), k-1, k)
    idx = np.flatnonzero(abs(t[k]-t-1) < 0.05)
    e = aligned - truth
    out = dict(n=len(t), rmse_mm=np.sqrt(np.mean(d*d))*1000,
               p95_mm=1000*np.percentile(d, 95), pairs=len(idx))
    if len(idx):
        out["delta1s_mm"] = 1000*np.sqrt(np.mean(np.sum((e[k[idx]] - e[idx])**2, axis=1)))
    return out


def location(traces, gt):
    t, pos = gt[:, 0], gt[:, 1:4]
    rows = {k: poses(v, t) for k, v in traces.items()}
    shared = np.logical_and.reduce([m for m, _ in rows.values()])
    distinct = np.r_[True, (np.diff(t) >= 0.010) | np.any(np.diff(pos, axis=0) != 0, axis=1)]
    result = {}
    for arm, (keep, p) in rows.items():
        scores = {}
        for name, use in (("all", keep), ("common", shared), ("unique", shared & distinct)):
            scores[name] = errors(t[use], pos[use], p[use])
        result[arm] = scores
    return result


def camera_poses(path, traces, times):
    def load(name):
        return yaml.safe_load((path / name).read_text())["/**"]["ros__parameters"]

    c = load("camera.yaml")
    e = load("frontend.yaml")["extrin_calib"]
    rci = np.array(e["Rcl"]).reshape(3, 3) @ np.array(e["extrinsic_R"]).reshape(3, 3).T
    pci = np.array(e["Pcl"]) - rci @ np.array(e["extrinsic_T"])
    ric = np.linalg.inv(rci)
    pic = -ric @ pci
    result = {}
    for k, tr in traces.items():
        ok, p, r = poses(tr, times, True)
        result[k] = ok, p + r @ pic, r @ ric
    return np.array([c["cam_fx"], c["cam_fy"]]), np.array([c["cam_cx"], c["cam_cy"]]), result


def project(points, target, focal, center):
    """源图每个采样点最多投一票。同像素取最近正深度，保留源点编号。"""
    h, w = target.shape
    residual = np.full(len(points), np.nan)
    idx = np.flatnonzero((points[:, 2] >= 0.4) & (points[:, 2] <= 6))
    pix = np.rint(points[idx, :2] / points[idx, 2:] * focal + center).astype(int)
    ok = (pix >= 0).all(1) & (pix < [w, h]).all(1)
    idx, pix = idx[ok], pix[ok]
    key = pix[:, 1]*w + pix[:, 0]
    order = np.lexsort((points[idx, 2], key))
    top = order[np.unique(key[order], return_index=True)[1]]
    z = target.ravel()[key[top]] / 1000.
    good = (z >= 0.4) & (z <= 6)
    ids = idx[top[good]]
    residual[ids] = np.abs(points[ids, 2] - z[good])
    return residual


def depth_test(path, traces, source):
    with np.load(source) as cache:
        t, d = cache["time"], cache["depth"]
    f, c, cameras = camera_poses(path, traces, t)
    ok = np.logical_and.reduce([p[0] for p in cameras.values()])
    v, u = np.mgrid[:d.shape[1]:4, :d.shape[2]:4]
    rays = np.stack(((u-c[0])/f[0], (v-c[1])/f[1], np.ones_like(u)), axis=2)
    result = {}
    for gap in (2, 6):
        pairs = np.flatnonzero(ok[:-gap] & ok[gap:])
        samples = {k: [] for k in cameras}
        for i in pairs:
            j = i + gap
            z = d[i, ::4, ::4] / 1000.
            good = (z >= 0.4) & (z <= 6)
            cloud = rays[good] * z[good, None]
            for k, (_, p, r) in cameras.items():
                # 相机到世界后再变换至目标相机。外参保留配置精度。
                target = (cloud @ r[i].T + p[i] - p[j]) @ np.linalg.inv(r[j]).T
                samples[k].append(project(target, d[j], f, c))
        flat = {k: np.concatenate(vals) for k, vals in samples.items()}
        common = np.logical_and.reduce([np.isfinite(a) for a in flat.values()])
        result[gap] = {k: dict(pairs=len(pairs), source=len(a), valid=int(np.isfinite(a).sum()),
                               coverage=float(np.isfinite(a).mean()), median_mm=1000*np.nanmedian(a),
                               within10cm=float(np.mean(a[np.isfinite(a)] <= 0.10)),
                               common=int(common.sum()), common_median_mm=1000*np.median(a[common]),
                               common_hit=float(np.mean(a[common] <= 0.10))) for k, a in flat.items()}
    return result


def score(root, labels, gt_path, depth):
    paths = [root / k for k in labels]
    receipts = [json.loads((d / "receipt.json").read_text()) for d in paths]
    if not all(r["complete"] and r["exits"] == [0, 0] for r in receipts):
        raise ValueError("incomplete run")
    if len({r["input_sha"] for r in receipts}) != 1 or any(
        len({(d / name).read_bytes() for d in paths}) != 1 for name in ("camera.yaml", "frontend.yaml")
    ):
        raise ValueError("different inputs")
    result = {"input_sha": receipts[0]["input_sha"], "events": {}}
    for d, r in zip(paths, receipts):
        text = (d / "frontend.log").read_text(errors="replace")
        lines = re.findall(r"REFSTAT ((?:\d+ ){4}\d+)", text)
        counts = np.zeros(5, dtype=int)
        if lines:
            counts = np.fromstring(" ".join(lines), sep=" ", dtype=int).reshape(-1, 5).sum(axis=0)
        result["events"][d.name] = dict(rows=len(lines), counts=counts.tolist(),
                                          outputs=r["outputs"], applied=r["applied"],
                                          gravity=re.findall(r"Gravity: (.+?);", text)[:1])
    gt = np.loadtxt(gt_path)
    for stage in ("aft_mapped_to_init", "post_vio_odometry"):
        traces = {d.name: np.loadtxt(d/(stage+".tum")) for d in paths}
        result[stage] = location(traces, gt)
    if depth:
        result["depth"] = depth_test(paths[0], traces, depth)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("gt", type=Path)
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--depth", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.root, args.labels, args.gt, args.depth), indent=2, allow_nan=False))
