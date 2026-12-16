"""从冻结的原始激光消息和首发估计轨迹提取少量逐束测量。"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


SEQUENCES = ("Dynamic01", "Dynamic03", "Corridor02")
TOPIC = "/livox/mid360/points"
SECOND = 10**9
SPAN = 6 * SECOND
STEP = SECOND // 5
CAP = 8000


class Trajectory:
    """沿用联合评分的直线插值和球面插值，保留绝对纳秒并在相对时间上计算。"""

    def __init__(self, path):
        rows = np.loadtxt(path, dtype=str)
        self.ns = np.array([int(t.replace(".", "")) for t in rows[:, 0]], np.int64)
        values = rows[:, 1:].astype(float)
        if (any(len(t.partition(".")[2]) != 9 for t in rows[:, 0]) or
                np.any(np.diff(self.ns) <= 0) or not np.isfinite(values).all()):
            raise ValueError("首发轨迹时间或数值异常")
        self.t = (self.ns - self.ns[0]) / SECOND
        self.position = values[:, :3]
        self.rotation = Slerp(self.t, Rotation.from_quat(values[:, 3:7]))

    def valid(self, ns):
        upper = np.clip(np.searchsorted(self.ns, ns), 1, len(self.ns) - 1)
        low, high = self.ns[upper - 1], self.ns[upper]
        return ((ns >= low) & (ns <= high) &
                ((high - low <= 160_000_000) | (ns == low) | (ns == high)))

    def pose(self, ns):
        t = (ns - self.ns[0]) / SECOND
        position = np.column_stack([np.interp(t, self.t, p) for p in self.position.T])
        return position, self.rotation(t).as_matrix()


def packets(path, starts):
    """取 200 毫秒分格内首个有效包头，原始帧号按同一激光主题从零计。"""
    import rosbag2_py as ros
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points

    reader = ros.SequentialReader()
    reader.open(ros.StorageOptions(uri=str(path), storage_id="mcap"), ros.ConverterOptions("", ""))
    reader.set_filter(ros.StorageFilter(topics=[TOPIC]))
    previous, frame = -1, -1
    selected = set()
    while reader.has_next():
        topic, buffer, stamp = reader.read_next()
        frame += 1
        if stamp <= previous or topic != TOPIC:
            raise ValueError("消息时间或主题错误")
        previous = stamp
        w = int(np.searchsorted(starts, stamp, side="right") - 1)
        if w < 0 or stamp >= starts[w] + SPAN:
            continue
        key = w, (stamp - starts[w]) // STEP
        if key in selected:
            continue
        selected.add(key)
        msg = deserialize_message(buffer, PointCloud2)
        header = int(msg.header.stamp.sec) * SECOND + int(msg.header.stamp.nanosec)
        pts = read_points(msg, skip_nans=False)
        if (header != stamp or pts["t"].dtype != np.dtype("<u4") or msg.height != 1
                or msg.row_step != msg.width * msg.point_step or msg.is_bigendian):
            raise ValueError("激光时间或点布局与预期不符")
        yield w, frame, header, pts


def measure(pts, stamp, end, trace, cfg):
    """从原始消息保留可定位回波，使用首发 T_WI 和外参 T_IL 变换光心与端点。"""
    ns = stamp + pts["t"].astype(np.int64)
    lidar = np.column_stack([pts[axis] for axis in "xyz"])
    ranges = np.linalg.norm(lidar.astype(float), axis=1)
    valid = (np.isfinite(pts["intensity"]) & (pts["ring"] < cfg["preprocess"]["scan_line"])
             & (ranges >= 0.5) & (ranges <= 12) & (ns < end))
    ok = valid & trace.valid(ns)
    indices = np.flatnonzero(ok)
    if not len(indices) or not trace.valid(np.array([stamp]))[0]:
        raise ValueError("短窗所选包无可用观测或帧位姿")
    if len(indices) > CAP:
        indices = indices[np.linspace(0, len(indices) - 1, CAP, dtype=int)]
    p, rot = trace.pose(ns[indices])
    calib = cfg["extrin_calib"]
    origin = p + rot @ np.array(calib["extrinsic_T"])
    sensor = lidar[indices]
    xyz = origin + np.einsum("nij,nj->ni", rot, sensor @ np.reshape(calib["extrinsic_R"], (3, 3)).T)
    result = dict(xyz=xyz, origin=origin, time_ns=ns[indices], sample=indices.astype(np.int32),
                  lidar=sensor, ring=pts["ring"][indices])
    return result, (len(pts), int(valid.sum()), int(ok.sum()), len(indices))


def extract(data, output, name):
    run = data / "runs"
    evidence = run / "livo-replay-evidence/20261216-sensors"
    baseline = run / "livo-joint-frontend/20261216-closed-loop/matrix" / name / "00O"
    checks = evidence / "input_output_checksums.json"
    source = load_json(checks)["inputs"][name]
    if "sensor_cache" in source:
        bag = data.parent / source["sensor_cache"]
    else:
        bag = evidence / ("M3DGR_" + name) / "sensors_livo_10hz_mcap"
    receipt = load_json(baseline / "receipt.json")
    trajectory = baseline / "aft_mapped_to_init.tum"
    config = baseline / "frontend.yaml"
    if (not receipt["complete"] or receipt["arm"] != "00O" or
            Path(receipt["data"]).parts[-2:] != bag.parts[-2:] or
            sha256_file(config) != receipt["frontend"] or
            sha256_file(trajectory) != receipt["aft_mapped_to_init"]["sha256"]):
        raise ValueError("输入路径、轨迹或标定与收据不符")
    cfg = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
    if cfg["common"]["lid_topic"] != TOPIC or cfg["time_offset"].get("lidar_time_offset", 0):
        raise ValueError("激光主题或时间偏移发生变化")
    trace = Trajectory(trajectory)
    starts = trace.ns[0] + (trace.ns[-1] - trace.ns[0]) * np.array([2, 5, 8]) // 10 - SPAN // 2
    groups, packet_rows, counts = [], [], []
    for w, frame, stamp, pts in packets(bag, starts):
        points, stats = measure(pts, stamp, starts[w] + SPAN, trace, cfg)
        groups.append(points)
        packet_rows.append((w, frame, stamp))
        counts.append(stats)
    window, frame, stamp_ns = np.asarray(packet_rows, np.int64).T
    if np.any(np.bincount(window, minlength=3) != SPAN // STEP):
        raise ValueError("未覆盖所有短窗时间格")
    pos, rotation = trace.pose(stamp_ns)
    transforms = np.tile(np.eye(4), (len(frame), 1, 1))
    transforms[:, :3, :3], transforms[:, :3, 3] = rotation, pos
    offsets = np.cumsum([0] + [item[-1] for item in counts])
    arrays = {k: np.concatenate([row[k] for row in groups]) for k in groups[0]}
    arrays.update(stamp_ns=stamp_ns, T_world_body=transforms, offsets=offsets, window=window, frame=frame)
    path = output / f"{name}.npz"
    with path.open("xb") as file:
        np.savez(file, **arrays)
    paths = [checks, trajectory, config, baseline / "receipt.json", bag / "metadata.yaml", *sorted(bag.glob("*.mcap"))]
    summary = dict(name=name, raw_record=source, start_ns=starts.tolist(), extrinsic=cfg["extrin_calib"],
                   frames=len(frame), beams=int(offsets[-1]), counts=np.sum(counts, axis=0).tolist(),
                   counts_fields=["selected_packet_rows", "range_and_fields", "pose_supported", "sampled"],
                   sources={str(p.relative_to(data)): sha256_file(p) for p in paths},
                   sha256=sha256_file(path), bytes=path.stat().st_size)
    atomic_write_json(output / f"{name}.json", summary, indent=2)
    print(name, summary["counts"], summary["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for seq in SEQUENCES:
        extract(args.data, args.output, seq)
