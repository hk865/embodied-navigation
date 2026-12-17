"""复用联合前端 trajectory、metrics 的同源核验与位置口径，区分首发和视觉后。"""

from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.localization_mapping.backend.trajectory_metrics import (
    align_umeyama_se3, position_errors, relative_pose_errors,
)

STAGES = ("aft_mapped_to_init", "post_vio_odometry")
SEQUENCES = ("Dynamic01", "Dynamic02", "Dynamic03", "Corridor02", "Hilti_Exp18")
MAX_GAP_S = 0.16


def _verified(folder):
    """核验同源输入和实际发布，允许各臂仅改变实验参数。"""
    receipt = load_json(folder / "receipt.json")
    if not receipt["complete"] or receipt["code"] or receipt["board"]:
        raise ValueError(f"incomplete run: {folder}")
    checks = {"windows.csv": receipt["windows"], "camera.yaml": receipt["calib"],
              "frontend.yaml": receipt["frontend"]}
    checks.update({k+".tum": receipt[k]["sha256"] for k in STAGES})
    for name, digest in checks.items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"changed: {folder/name}")
    cfg = yaml.safe_load((folder / "frontend.yaml").read_text())["/**"]["ros__parameters"]
    if cfg.pop("experiment") != receipt["config"]:
        raise ValueError(f"config mismatch: {folder}")
    inputs = receipt["input"]
    identity = (cfg, receipt["calib"], receipt["windows"], receipt["data"],
                receipt["cpu"], tuple(inputs[k] for k in ("imu", "lidar", "image", "first_ns", "last_ns")))
    return identity, receipt


def _load(path):
    """发布流不得静默去重、排序或跳过无效行。"""
    x = np.loadtxt(path, ndmin=2)
    if x.shape[1] != 8 or not np.isfinite(x).all() or np.any(np.diff(x[:, 0]) <= 0):
        raise ValueError(f"invalid TUM stream: {path}")
    return x


def poses(trace, times, rotation=False):
    """沿用联合前端的线性位置插值与四元数球插。缺口只保留精确节点。"""
    stamps = trace[:, 0]
    right = np.clip(np.searchsorted(stamps, times), 1, len(stamps)-1)
    left_t, right_t = stamps[right-1], stamps[right]
    keep = ((times >= stamps[0]) & (times <= stamps[-1]) &
            ((right_t-left_t <= MAX_GAP_S) | (left_t == times) | (right_t == times)))
    xyz = np.stack([np.interp(times, stamps, trace[:, i]) for i in (1, 2, 3)], axis=1)
    xyz[~keep] = np.nan
    if not rotation:
        return keep, xyz
    mat = np.full((len(times), 3, 3), np.nan)
    if keep.any():
        rots = Rotation.from_quat(trace[:, 4:8])
        mat[keep] = rots[0].as_matrix() if len(stamps) == 1 else Slerp(stamps, rots)(times[keep]).as_matrix()
    return keep, xyz, mat


def health(trace):
    """一秒位移超过五米沿用旧报警口径，未形成时间对不能当成无跳变。"""
    t = trace[:, 0]
    valid, p = poses(trace, t+1)
    dist = np.linalg.norm(p-trace[:, 1:4], axis=1)
    bad = np.flatnonzero(valid & (dist > 5.))
    return dict(n=len(trace), start=t[0], end=t[-1], gaps=int((np.diff(t) > MAX_GAP_S).sum()),
                jump_pairs=int(valid.sum()), max_jump1s_m=float(dist[valid].max()) if valid.any() else None,
                first_jump_at_s=float(t[bad[0]]+1-t[0]) if len(bad) else None)


def _pairs(t, lag):
    """选择最接近目标跨度的参考时刻，容差与旧一秒相对位移一致。"""
    j = np.clip(np.searchsorted(t, t+lag), 1, len(t)-1)
    j -= (abs(t[j-1]-t-lag) < abs(t[j]-t-lag)).astype(int)
    i = np.flatnonzero(abs(t[j]-t-lag) < .05)
    return i, j[i]


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def _errors(gt, pred, rot, use, trace):
    """无缩放 SE(3) 对齐。仅位置参考时只报世界系相对位移。"""
    t, truth, p = gt[use, 0], gt[use, 1:4], pred[use]
    inside = (gt[:, 0] >= trace[0, 0]) & (gt[:, 0] <= trace[-1, 0])
    n_window = int(inside.sum())
    row = dict(n=len(t), reference_n=len(gt), coverage=len(t)/len(gt), in_span=n_window,
               coverage_in_span=len(t)/n_window if n_window else None, rmse_mm=None, p95_mm=None)
    if len(t) < 3:
        return row
    r, a = align_umeyama_se3(p, truth)
    aligned = p @ r.T + a
    dist = position_errors(aligned, truth)[0]
    row.update(rmse_mm=1000*_rms(dist), p95_mm=1000*float(np.percentile(dist, 95)))
    err = aligned - truth
    for lag in (1, 5):
        i, j = _pairs(t, lag)
        delta = np.linalg.norm(err[j]-err[i], axis=1)
        row[f"delta{lag}s_mm"] = 1000*_rms(delta) if len(i) else None
        row[f"pairs{lag}s"] = len(i)
        if rot is not None and len(i):
            relative_r, relative_p = relative_pose_errors(
                rot[use], p, Rotation.from_quat(gt[use, 4:8]).as_matrix(), truth, i, j)
            row[f"rpe{lag}s_mm"] = 1000*_rms(np.linalg.norm(relative_p, axis=1))
            row[f"rpe{lag}s_deg"] = _rms(np.degrees(Rotation.from_matrix(relative_r).magnitude()))
    return row


def location(traces, gt, attitude=False):
    """分别给各自覆盖、共同支持和近重复位置去重三种分母。"""
    t = gt[:, 0]
    rows = {k: poses(v, t, attitude) for k, v in traces.items()}
    shared = np.logical_and.reduce([r[0] for r in rows.values()])
    distinct = np.r_[True, (np.diff(t) >= .010) | np.any(np.diff(gt[:, 1:4], axis=0) != 0, axis=1)]
    out = {}
    for arm, sampled in rows.items():
        masks = dict(all=sampled[0], common=shared, unique=distinct & shared)
        out[arm] = {key: _errors(gt, sampled[1], sampled[2] if attitude else None, mask, traces[arm])
                    for key, mask in masks.items()}
    return out


def control_points(trace, markers):
    """只比较轨迹可插值的控制点对，保留原控制点编号和末段缺失信息。"""
    keep, pos, r = poses(trace, markers[:, 0], True)
    tip = pos + r @ np.array([.059, -.00855, .1964])
    truth = markers[:, 1:4]
    indices = np.flatnonzero(keep).tolist()
    pairs = {}
    for i, j in combinations(indices, 2):
        pairs[f"{i}-{j}"] = float(1000*(np.linalg.norm(tip[j]-tip[i]) - np.linalg.norm(truth[j]-truth[i])))
    return dict(indices=indices, coverage=len(indices)/len(keep), signed_mm=pairs)


def corridor_endpoints(trace, calib, anchors):
    """由 IMU 位姿和冻结外参计算逆相机运动，缺首尾锚点时仅报覆盖。"""
    first, last = anchors["views"]
    times = np.array([first["end_ns"], last["start_ns"]])*1e-9
    ok, p, r = poses(trace, times, True)
    result = dict(available=ok.tolist(), coverage=float(ok.mean()))
    if not ok.all():
        return result
    rci = np.reshape(calib["Rcl"], (3, 3)) @ np.reshape(calib["extrinsic_R"], (3, 3)).T
    ric = np.linalg.inv(rci)
    pic = -ric @ (np.asarray(calib["Pcl"]) - rci @ calib["extrinsic_T"])
    p = p + r @ pic
    r = r @ ric
    tf = np.eye(4)
    tf[:3] = np.linalg.solve(r[1], np.column_stack([r[0], p[0]-p[1]]))
    result["tf"] = tf.tolist()
    for name in ("T_Cend_Cstart", "published", "center_depth_T_Cend_Cstart"):
        target = np.asarray(anchors[name])
        q = Rotation.from_matrix(tf[:3, :3].T @ target[:3, :3])
        result[name] = dict(angle_deg=float(np.degrees(q.magnitude())),
                            position_mm=float(1000*np.linalg.norm(tf[:3, 3]-target[:3, 3])))
    return result


def score(sequence, dirs, sensors):
    """传入同一序列的组名到回放目录映射，以及独立评分参考目录。"""
    if sequence not in SEQUENCES or not dirs:
        raise ValueError("unsupported sequence or no runs")
    sensors = Path(sensors)
    receipts = {arm: _verified(Path(d)) for arm, d in dirs.items()}
    identity = next(iter(receipts.values()))[0]
    if any(check != identity for check, _ in receipts.values()):
        raise ValueError("incompatible input, calibration, CPU, parameters or windows")
    hilti = sequence == "Hilti_Exp18"
    files = ["endpoint.json"] if sequence == "Corridor02" else ["gt.tum"]
    if hilti:
        files.append("control.tum")
    result = dict(sequence=sequence, windows=identity[2], cpu=identity[4], groups={},
                  references={f: sha256_file(sensors/f) for f in files})
    if sequence == "Corridor02":
        anchors = load_json(sensors/"endpoint.json")
        result["reference_kind"] = "camera_endpoints_only"
    else:
        gt = _load(sensors/"gt.tum")
        result["reference_kind"] = "partial_se3_and_controls" if hilti else "position_only"
        if hilti:
            markers = _load(sensors/"control.tum")
    for arm, (_, receipt) in receipts.items():
        result["groups"][arm] = dict(path=str(dirs[arm]), config=receipt["config"],
                                     applied=receipt["applied"], timing_ms=receipt["timing_ms"])
    for stage in STAGES:
        traces = {arm: _load(Path(d)/(stage+".tum")) for arm, d in dirs.items()}
        result[stage+"_health"] = {k: health(v) for k, v in traces.items()}
        if sequence == "Corridor02":
            result[stage+"_anchors"] = {k: corridor_endpoints(v, identity[0]["extrin_calib"], anchors)
                                        for k, v in traces.items()}
        else:
            result[stage] = location(traces, gt, hilti)
            if hilti:
                result[stage+"_control"] = {k: control_points(v, markers) for k, v in traces.items()}
    return result
