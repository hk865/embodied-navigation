"""保持输入与时轴一致的轨迹、相机端点和有效测量消融分析。"""
import hashlib
import json

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .metrics import camera_poses, location, poses, errors


def identity(d):
    """排除试验配置，单独核对原参数、测量窗口与首发位姿收据。"""
    receipt = json.loads((d/"receipt.json").read_text())
    if not receipt["complete"] or receipt["code"] or receipt["board"]:
        raise ValueError(f"failed input: {d}")
    for file, digest in [
        ("windows.csv", receipt["windows"]), ("camera.yaml", receipt["calib"]),
        ("frontend.yaml", receipt["frontend"]),
        *((name+".tum", receipt[name]["sha256"]) for name in ("aft_mapped_to_init", "post_vio_odometry")),
    ]:
        if hashlib.sha256((d/file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed: {file}")
    cfg = yaml.safe_load((d/"frontend.yaml").read_text())["/**"]["ros__parameters"]
    params = cfg.pop("experiment")
    if params != receipt["config"]:
        raise ValueError(f"changed settings: {d}")
    raw = receipt["input"]
    return (cfg, receipt["calib"], receipt["windows"], receipt["data"],
            tuple(raw[k] for k in ("imu", "lidar", "image", "first_ns", "last_ns")))


def csv(d, name):
    return np.atleast_1d(np.genfromtxt(d/(name+".csv"), names=True, delimiter=","))


def health(trace):
    """真实手持和推车不应在 1 秒内跳跃 5 米，记录首次越限与末端。"""
    t = trace[:, 0]
    valid, q = poses(trace, t+1)
    distance = np.linalg.norm(q-trace[:, 1:4], axis=1)
    out = np.flatnonzero(valid & (distance > 5.))
    return dict(n=len(trace), start=t[0], end=t[-1],
                max_jump1s_m=float(distance[valid].max()),
                first_jump_at_s=float(t[out[0]]+1-t[0]) if len(out) else None,
                final_xyz=trace[-1, 1:4].tolist())


def diagnostics(folder, trace):
    report = json.loads((folder/"receipt.json").read_text())
    diag = {**health(trace), "applied": report["applied"], "elapsed_s": report["elapsed_s"],
            "times_ms": report["timing_ms"], "config": report["config"]}
    if not (folder/"laser.csv").exists():
        return diag
    laser, image = csv(folder, "laser"), csv(folder, "visual")
    if len(trace) != len(image) or not np.allclose(trace[:, 0], image["time"], atol=2e-6, rtol=0):
        raise ValueError("image trace mismatch")
    if (image["updated"].sum() != diag["applied"] or
            (image["selected"] > image["candidates"]).any()):
        raise ValueError("bad image status")
    if not np.array_equal(laser["matched"]+laser["removed"], laser["candidates"]):
        raise ValueError("bad match accounting")
    discarded = laser["points"]-laser["inserted"]
    mode = diag["config"]["dynamic"]
    if (discarded != (laser["foreground"] if mode in (1, 3, 4, 5) else 0)).any():
        raise ValueError("bad map accounting")
    diag["laser"] = {key: int(laser[key].sum()) for key in laser.dtype.names[1:12]}
    diag["image"] = {key: int(image[key].sum()) for key in image.dtype.names[1:7]}
    diag["image"]["fallback_frames"] = int((image["fallback"] != 0).sum())
    diag["zero_matches"] = int((laser["matched"] == 0).sum())
    diag["tail_matched"] = float(laser["matched"][-20:].mean())
    post = laser["ev5"] > 0
    ratio = np.maximum(laser["ev0"][post], 0)/laser["ev5"][post]
    diag["information_ratio"] = np.percentile(ratio, [1, 25, 50, 75]).tolist()
    diag["gate_ms"] = np.percentile(laser["gate_ms"], [50, 95]).tolist()
    diag["proposal_ms"] = np.percentile(laser["proposal_ms"], [50, 95]).tolist()
    return diag


def compare_transform(estimate, target):
    R, p = estimate[:3, :3], estimate[:3, 3]
    q = Rotation.from_matrix(R.T @ target[:3, :3])
    return dict(angle_deg=np.degrees(q.magnitude()), position_mm=1000*np.linalg.norm(p-target[:3, 3]))


def corridor_endpoints(folder, traces, anchors):
    """同一固定标记板的首尾观察，报告逆相机运动。"""
    first, last = anchors["views"]
    stamps = np.array([first["end_ns"], last["start_ns"]])*1e-9
    _, _, cameras = camera_poses(folder, traces, stamps)
    result = {}
    for k, (ok, p, r) in cameras.items():
        if not ok.all():
            raise ValueError("endpoint outside trajectory")
        tf = np.eye(4)
        tf[:3] = np.linalg.solve(r[1], np.column_stack([r[0], p[0]-p[1]]))
        result[k] = {label: compare_transform(tf, np.array(anchors[label])) for label in
                     ("T_Cend_Cstart", "published", "center_depth_T_Cend_Cstart")}
        result[k]["tf"] = tf.tolist()
    return result


def control_points(traces, markers):
    """独立杆臂校正后评短基线和最后一段，不借用末点来做角度初始化。"""
    out = {}
    for arm, tr in traces.items():
        keep, pos, r = poses(tr, markers[:, 0], True)
        if not keep.all():
            raise ValueError("missing control")
        tip = pos + r @ np.array([.059, -.00855, .1964])
        truth = markers[:, 1:4]

        def baselines(p):
            return np.linalg.norm(p[[1, 2, 2]]-p[[0, 1, 0]], axis=1)

        out[arm] = dict(signed_mm=(1000*(baselines(tip)-baselines(truth))).tolist(),
                        aligned_mm=errors(markers[:, 0], truth, tip)["rmse_mm"],
                        max_nearest_s=float(np.min(abs(markers[:, :1]-tr[None, :, 0]), axis=1).max()))
    return out


def attitude(traces, gt):
    """有真实姿态支撑时比较相邻约一秒的相对旋转，消掉初始系。"""
    t = gt[:, 0]
    i = np.arange(len(t))
    j = np.searchsorted(t, t+1).clip(1, len(t)-1)
    j -= (abs(t[j-1]-t-1) < abs(t[j]-t-1)).astype(int)
    r0 = Rotation.from_quat(gt[:, 4:8])
    rows = {a: poses(v, t, True) for a, v in traces.items()}
    mask = np.logical_and.reduce([x[0] for x in rows.values()])
    good = mask & mask[j] & (abs(t[j]-t-1) < .05)
    i, j = i[good], j[good]
    ref = r0[i].inv()*r0[j]
    out = {}
    for arm, (_, _, rot) in rows.items():
        rel = Rotation.from_matrix(rot[i]).inv()*Rotation.from_matrix(rot[j])
        e = np.degrees((ref.inv()*rel).magnitude())
        out[arm] = dict(pairs=len(e), rms_deg=np.sqrt(np.mean(e**2)), median_deg=np.median(e))
    return out


def score(sequence, dirs, sensors):
    baseline = next(iter(dirs.values()))
    control = identity(baseline)
    for name, folder in dirs.items():
        if identity(folder) != control:
            raise ValueError(f"different conditions: {name}")
    result = {"sequence": sequence, "windows": control[2]}
    for key in ("aft_mapped_to_init", "post_vio_odometry"):
        traces = {arm: np.loadtxt(d/(key+".tum")) for arm, d in dirs.items()}
        if any(not np.array_equal(x[:, 0], next(iter(traces.values()))[:, 0]) for x in traces.values()):
            raise ValueError("different publication stamps")
        if (sensors/"gt.tum").is_file():
            gt = np.loadtxt(sensors/"gt.tum")
            result[key] = location(traces, gt)
            result["reference"] = dict(n=len(gt), start=gt[0, 0], end=gt[-1, 0])
            if sequence == "Hilti_Exp18":
                result[key+"_attitude"] = attitude(traces, gt)
                result[key+"_control"] = control_points(traces, np.loadtxt(sensors/"control.tum"))
        else:
            anchors = json.loads((sensors/"endpoint.json").read_text())
            result[key+"_anchors"] = corridor_endpoints(baseline, traces, anchors)
    result["diag"] = {a: diagnostics(d, traces[a]) for a, d in dirs.items()}
    return result
