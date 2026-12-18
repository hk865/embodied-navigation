"""给联合前端留下未使用的 Avia 原始量测，独立记录其坐标和时钟。"""

from __future__ import annotations

import json
import struct

import numpy as np

from embodied_navigation.perception.m3dgr_stream import livox_samples
from .corridor_reference import _calibration, error


def select_avia(points, per_ring=250):
    """每线只跳过原点无测距记录，等分非零有效序列并取每段中点。"""
    valid = (points["x"] != 0) | (points["y"] != 0) | (points["z"] != 0)
    if not all(np.isfinite(points[k]).all() for k in "xyz") or points["ring"].max() >= 6:
        raise ValueError("unsupported Avia data or channel layout")
    ids = []
    for ring in range(6):
        candidates = np.flatnonzero(valid & (points["ring"] == ring))
        n = min(per_ring, len(candidates))
        if n:
            positions = (2 * np.arange(n) + 1) * len(candidates) // (2 * n)
            ids.append(candidates[positions])
    if not ids:
        return np.empty(0, np.int32)
    return np.sort(np.concatenate(ids)).astype(np.int32)


def _transform(calibration):
    _, (ca, cm) = _calibration(calibration)
    row = next(s for s in calibration.read_text().splitlines() if s.startswith("| `avia` → `mid360` |"))
    translation, rotation = [json.loads(x.strip().strip("`")) for x in row.split("|")[2:4]]
    published = np.eye(4)
    published[:3, :3] = np.array(rotation).reshape(3, 3)
    published[:3, 3] = translation
    return published, np.linalg.inv(cm) @ ca


def _read(bag):
    from rosbags.rosbag1 import Reader

    samples, stamps, devices, total, indices, delays = [], [], [], [], [], []
    last = None
    with Reader(bag) as reader:
        channels = [c for c in reader.connections if c.topic == "/livox/avia/lidar"]
        if len(channels) != 1 or channels[0].digest != "e4d6829bdfe657cb6c21a746c86b21a6":
            raise ValueError("unexpected Avia input schema")
        for _, t, raw in reader.messages(connections=channels):
            seq, sec, ns, size = struct.unpack_from("<4I", raw)
            stamp = sec * 10**9 + ns
            if last is not None and (seq != last + 1 or stamp <= stamps[-1]):
                raise ValueError(f"Avia sequence or clock discontinuity at {seq}")
            last = seq
            scan, base = livox_samples(raw, 16 + size)
            ids = select_avia(scan)
            indices.append(ids)
            total.append(len(scan))
            samples.append(scan[ids])
            stamps.append(stamp)
            devices.append(base)
            delays.append(t-stamp)
        if len(samples) != channels[0].msgcount:
            raise ValueError("incomplete extraction")
    keep = np.concatenate(samples)
    return dict(scan_ns=np.asarray(stamps, np.int64), scan_index=np.arange(len(stamps), dtype=np.int32),
                offsets=np.cumsum([0] + list(map(len, indices)), dtype=np.int64),
                xyz=np.column_stack([keep[k] for k in "xyz"]), dt_ns=keep["t"],
                index=np.concatenate(indices), ring=keep["ring"], tag=keep["tag"],
                reflectivity=keep["reflectivity"], device_base_ns=np.asarray(devices, np.int64),
                record_delay_ns=np.asarray(delays, np.int64), raw_count=np.asarray(total, np.int32))


def extract_avia(bag, calibration, folder):
    """按包头时钟输出留出点，不下发 ROS 消息，不参与前端建图。"""
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "avia-part.npz"
    if (folder / "avia.npz").exists() or temp.exists() or (folder / "avia.json").exists():
        raise FileExistsError(folder)
    mount, via_camera = _transform(calibration)
    arrays = _read(bag)
    arrays["T_MID_Avia"] = mount
    np.savez(temp, **arrays)
    with np.load(temp) as review:
        for key, value in arrays.items():
            if not np.array_equal(review[key], value):
                raise ValueError(f"NPZ readback failed for {key}")
    stamp = arrays["scan_ns"]
    count = np.diff(arrays["offsets"])
    tags, frequencies = np.unique(arrays["tag"], return_counts=True)
    report = dict(source=bag.name, topic="/livox/avia/lidar", clock="ros_header_ns + dt_ns",
                  T_MID_Avia=mount.tolist(), T_MID_Avia_via_camera=via_camera.tolist(),
                  calibration_difference=error(mount, via_camera), in_frontend=False,
                  scans=len(stamp), raw_points=int(arrays["raw_count"].sum()),
                  points=int(count.sum()), scans_without_returns=int((count == 0).sum()),
                  points_per_sweep=np.percentile(count, [0, 50, 100]).tolist(),
                  tag_counts={int(k): int(v) for k, v in zip(tags, frequencies)},
                  ring_counts=np.bincount(arrays["ring"]).tolist(), stamps_ns=[int(stamp[0]), int(stamp[-1])],
                  scan_interval_ms=np.percentile(np.diff(stamp) / 1e6, [0, 50, 100]).tolist(),
                  dt_ns=[int(arrays["dt_ns"].min()), int(arrays["dt_ns"].max())],
                  device_base_ns=arrays["device_base_ns"][[0, -1]].tolist(),
                  record_delay_ms=np.percentile(arrays["record_delay_ns"] / 1e6, [0, 50, 100]).tolist())
    (folder / "avia.json").write_text(json.dumps(report, indent=2) + "\n")
    temp.rename(folder / "avia.npz")
    return report
