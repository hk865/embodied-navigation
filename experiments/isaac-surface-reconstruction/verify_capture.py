"""离线核验渲染产品、整圈扫描和独立评分集；只发布通过校验的索引。"""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from observations import Rig, read_depth, read_laser


def ray_errors(rig, pts, depth):
    """与曝光深度做独立交叉检查，统计光轴方向的残差。"""
    pts = pts[pts[:, 2] > .15]
    uv = np.floor(rig.camera.project(pts)).astype(int)
    ok = ((uv >= 0) & (uv < [rig.width, rig.height])).all(1)
    z = depth[uv[ok, 1], uv[ok, 0]]
    return np.abs(pts[ok, 2] - z)[z > 0]


def compare_beams(root, corrected):
    """用采集时深度核对成品扫描，避免在估计射线时打开评分数据。"""
    train = load_json(root / "training.json")
    if train != load_json(corrected / "training.json"):
        raise ValueError("比较对象的曝光序列不一致")
    rig = Rig(*train["calibration"])
    vals = np.concatenate([ray_errors(rig, read_laser(corrected, key), read_depth(root, key))
                           for key in train["keys"]])
    report = dict(ray_pixels=len(vals), ray_depth_mm_p50_p90_p95_p99=np.round(
        np.percentile(vals, [50, 90, 95, 99])*1000, 3).tolist())
    atomic_write_json(corrected / "audit.json", report, indent=2)
    return report


def sweep_alignment(frame, ticks):
    """核验末次仿真步的真实起止位姿，不将这一步起点当作整圈起点。"""
    m = frame["sweep"]
    if m["coordinate"] != "SENSOR" or m["motion"] != "NONCOMPENSATED":
        raise ValueError("运动扫描须为未补偿的原生雷达坐标")
    errors = []
    for tick, loc, angle in ((ticks[-2], "start", "start_q"), (ticks[-1], "origin", "end_q")):
        view = np.asarray(tick["view"])
        axes = np.stack([-view[2, :3], -view[0, :3], view[1, :3]], axis=1)
        errors.extend([np.linalg.norm(view[3, :3]-m[loc]),
                       np.abs(Rotation.from_quat(m[angle]).as_matrix()-axes).max()])
    return float(max(errors))


def publish(root, validation=None):
    """只发布已通过采集完整性与留出隔离检查的索引。"""
    data = load_json(root / "manifest.json")
    config = load_json(root / "config.json")
    frames = data["frames"]
    moving = "ticks_per_scan" in config
    stride = config.get("ticks_per_scan", 1)
    route = config["views"][::stride]
    if moving:
        ticks = load_json(root / "motion.json")
        if (sha256_file(root / "motion.json") != data["motion"] or len(ticks) != len(frames)*stride
                or validation is None):
            raise ValueError("连续采集需有逐步时序记录和独立留出集")
        other = load_json(validation / "config.json")
        for k in ("region", "camera", "arrangement", "lights", "office", "laser"):
            if config[k] != other[k]:
                raise ValueError(f"留出集场景或标定不一致 {k}")
    if len(route) != len(frames) or any(
            sha256_file(root / (name+".json")) != data[name] for name in ("config", "labels")):
        raise ValueError("采集数量或文件摘要不匹配")
    rig = Rig(*data["calibration"])
    calib = load_json(root / "camera.json")
    actual = np.array(calib["cameraProjection"]).reshape(4, 4).diagonal()[:2]
    if not np.allclose(actual * [rig.width/2, rig.height/2], rig.focal, atol=.001, rtol=0):
        raise ValueError("相机投影和给定内参不符")
    train, test = {}, {}
    excluded = {}
    errors = []
    delta = []
    previous = -1
    for i, frame in enumerate(frames):
        key = frame["key"]
        camera = np.array(frame["T_world_camera"])
        laser = np.array(frame["T_world_lidar"])
        if (key != f"{i:04d}" or frame["split"] != route[i]["split"]
                or not np.allclose(camera[:, [2, 0, 1, 3]] * [1, -1, -1, 1], laser, atol=1e-5, rtol=0)
                or max(frame["alignment_error"]) >= 5e-5):
            raise ValueError(f"位姿、外参或编号不一致 {key}")
        if moving:
            cycle = ticks[i*stride:(i+1)*stride]
            if (not np.allclose(camera[:3, 3], route[i]["eye"], atol=1.e-6, rtol=0.)
                    or (i and previous != frame["start_ns"]) or abs(frame["end_ns"] - frame["camera_ns"]) > 1):
                raise ValueError(f"连续扫描时序或实际外参不符 {key}")
            alignment = sweep_alignment(frame, cycle)
            if alignment >= 5.e-5:
                # 运动中的雷达偶有旋转四元数保持前一步，但位置已更新。整扫退出所有估计输入。
                target = Rotation.from_matrix(laser[:3, :3])
                reported = Rotation.from_quat(frame["sweep"]["end_q"])
                angle = np.degrees((reported.inv()*target).magnitude())
                excluded[key] = dict(reason="sensor_alignment", error=alignment, angle_deg=float(angle))
        names = {f"{name}/{key}.png" for name in ("depth", "rgb", "instances")} | {f"laser/{key}.npz"}
        if set(frame["files"]) != names or any(sha256_file(root / k) != v for k, v in frame["files"].items()):
            raise ValueError(f"观测缺失或损坏 {key}")
        with np.load(root / "laser" / (key+".npz")) as packet:
            if (frame["end_ns"] - frame["start_ns"] != 100_000_000 or previous > frame["start_ns"]
                    or packet["offset"].min() < 0 or packet["offset"].max() >= 100_000_000
                    or np.unique(packet["channel"]).size != 32 or len(packet["xyz"]) != frame["hits"]
                    or not np.all(np.diff(packet["raw_index"].astype(int)) > 0)):
                raise ValueError(f"整圈时长、时序或点序不一致 {key}")
        previous = frame["end_ns"]
        delta.append((frame["camera_ns"]-previous, frame["camera_ns"]-frame["camera_aux_ns"]))
        if key in excluded:
            continue
        ({"train": train, "test": test}[frame["split"]])[key] = frame["T_world_camera"]
        errors.append(ray_errors(rig, read_laser(root, key), read_depth(root, key)))
    if moving:
        test = load_json(validation / "withheld.json")
    distinct = {tuple(np.round(np.ravel(t), 6)) for t in [*train.values(), *test.values()]}
    if (not train or not test or (not moving and max(train) >= min(test))
            or any(tuple(np.round(np.ravel(t), 6)) in {tuple(np.round(np.ravel(v), 6)) for v in train.values()}
                   for t in test.values())):
        raise ValueError("留出视角与训练视角重叠或缺少独立评价")
    limit = np.max(np.abs(delta), axis=0)
    if limit[0] > 16_666_668 or limit[1] > 1000:
        raise ValueError(f"相机产品和整圈末端时间差过大 {limit}")
    summary = dict(train=len(train), test=len(test), poses=len(distinct), max_clock_delta_ns=limit.tolist(),
                   ray_pixels=sum(map(len, errors)), ray_depth_mm_p50_p90_p95_p99=np.round(
                       np.percentile(np.concatenate(errors), [50, 90, 95, 99])*1000, 3).tolist(),
                   hit_count=sum(f["hits"] for f in frames), max_pose_error=max(max(f["alignment_error"]) for f in frames))
    atomic_write_json(root / "stamps.json", {f["key"]: [f["end_ns"], f["camera_ns"]] for f in frames
                                              if f["key"] in train})
    atomic_write_json(root / "fixed.json", train)
    if moving:
        atomic_write_json(root / "sweeps.json", {f["key"]: [f["start_ns"], f["sweep"]["raw_count"]]
                                               for f in frames if f["key"] in train})
        summary["excluded"] = excluded
        summary["kept_hits"] = sum(f["hits"] for f in frames if f["key"] in train)
        summary["independent"] = sha256_file(validation / "withheld.json")
    else:
        atomic_write_json(root / "withheld.json", test)
    atomic_write_json(root / "training.json", dict(calibration=data["calibration"], keys=list(train),
                                                 region=config["region"], anchor=next(iter(train.values()))))
    atomic_write_json(root / "audit.json", summary, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--validation", type=Path)
    group.add_argument("--compare", type=Path)
    args = parser.parse_args()
    print(compare_beams(args.capture, args.compare) if args.compare else publish(args.capture, args.validation))
