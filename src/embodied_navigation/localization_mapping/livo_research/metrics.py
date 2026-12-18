"""同一时轴比较位姿与留出深度。仅供离线评测。"""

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
    if not keep.any():
        return keep, xyz, mat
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
