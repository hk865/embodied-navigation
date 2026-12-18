"""只用 HKairport01 的 Livox IMU 与双天线 RTK 交叉检查时间差。"""

import argparse
import csv
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter1d

from embodied_navigation.localization_mapping.budget_replay import _RECORD
from embodied_navigation.localization_mapping.budget_score import mars_reference


def read_imu(path):
    """跳过激光和相机，不读里程计。仅解小端 sensor_msgs/Imu 末尾的陀螺与加速度。"""
    rows = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if stream.readline(24) != b"MARSLVIG_CDR_1\n":
            raise ValueError("invalid cache")
        while header := stream.read(_RECORD.size):
            record, channel, size = _RECORD.unpack(header)
            if channel != 0:
                stream.seek(size, 1)
                continue
            raw = stream.read(size)
            sec, ns, length = struct.unpack_from("<iII", raw, 4)
            if (
                raw[:4] != b"\0\1\0\0"
                or len(raw) != 4 + ((12 + length + 7) // 8) * 8 + 296
            ):
                raise ValueError("unexpected IMU layout")
            digest.update(header + raw)
            rows.append(
                (
                    sec + ns * 1e-9,
                    record * 1e-9,
                    *struct.unpack_from("<3d72x3d", raw, -192),
                )
            )
    result = np.asarray(rows)
    meta = json.loads(path.with_name("metadata.json").read_text())
    if len(result) != meta["counts"]["imu"] or not np.all(np.isfinite(result)):
        raise ValueError("invalid IMU stream")
    return result, digest.hexdigest()


def read_gnss(folder):
    """航向仅有记录时间，要求与位置消息逐条同序且时差小于 10 ms。"""
    g, audit = mars_reference(folder)
    with (folder / "rtk_positions.csv").open() as f:
        rec = np.array([int(r["record_ns"]) for r in csv.DictReader(f)])
    with (folder / "rtk_status_events.csv").open() as f:
        events = list(csv.DictReader(f))
    for topic in ("rtk_yaw", "rtk_info_yaw"):
        pairs = [
            (int(r["record_ns"]), int(r["raw_value"]))
            for r in events
            if r["topic"] == "/dji_osdk_ros/" + topic
        ]
        times, values = np.array(pairs).T
        if (
            len(times) != len(g)
            or len(rec) != len(g)
            or np.max(abs(times - rec)) > 10_000_000
        ):
            raise ValueError("unpaired RTK data")
        audit[topic + "_max_pair_ms"] = float(np.max(abs(times - rec)) * 1e-6)
        if topic == "rtk_yaw":
            yaw = np.unwrap(np.deg2rad(values))
        elif not np.all(values == 50):
            raise ValueError("RTK yaw not fixed")
    return g, yaw, audit


def signals(imu, g, yaw):
    """传感器各自中心滤波。RTK 二阶差分与 IMU 三角核、航向一阶差分与陀螺矩形核对应。"""
    t = np.arange(10500, 70000) * 0.01
    interp = lambda a, b: np.column_stack([np.interp(t, a, x) for x in b.T])
    acc = interp(imu[:, 0], imu[:, 5:]) * 9.80665
    gyro = interp(imu[:, 0], imu[:, 2:5])
    gravity = gaussian_filter1d(acc, 35, axis=0)
    spin = -np.sum(gyro * gravity, axis=1) / np.linalg.norm(gravity, axis=1)
    force = np.linalg.norm(acc, axis=1)
    triangle = np.convolve(np.ones(20) / 20, np.ones(20) / 20)
    square = np.r_[0.5, np.ones(39), 0.5] / 40
    force = np.convolve(force, triangle, "same")
    spin = np.convolve(spin, square, "same")
    # 位置采样间隔约 0.2 s，使用实际时间间隔求导。
    dt = np.diff(g[:, 0])
    vel = np.diff(g[:, 1:], axis=0) / dt[:, None]
    acc_g = 2 * np.diff(vel, axis=0) / (dt[1:] + dt[:-1])[:, None]
    force_g = np.linalg.norm(acc_g + [0, 0, 9.80665], axis=1)
    spin_g = (yaw[2:] - yaw[:-2]) / (dt[1:] + dt[:-1])
    gnss = interp(g[1:-1, 0], np.c_[force_g, spin_g])
    return t, np.c_[force, spin], gnss


def scan(t, inertial, gnss):
    """固定支撑区间。对每个假设比较 IMU(t) 与 GNSS(t+偏移)。"""
    shifts = np.arange(-100, 101, 5)
    blocks = [(120, 690)] + [(t0, t0 + 95) for t0 in range(120, 690, 95)]
    for sigma in (0.25, 0.50, 1.0):
        a, b = [gaussian_filter1d(x, sigma * 100, axis=0) for x in (inertial, gnss)]
        for lo, hi in blocks:
            k = np.flatnonzero((t >= lo) & (t < hi))[::20]
            x, y = a[k], b[k[:, None] + shifts]
            x = x - x.mean(axis=0)
            y = y - y.mean(axis=0)
            corr = np.sum(x[:, None] * y, axis=0) / (
                np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
            )
            for j, key in enumerate(("force", "yaw_rate")):
                peak = int(np.argmax(corr[:, j]))
                yield {
                    "feature": key,
                    "sigma_s": sigma,
                    "start_s": lo,
                    "stop_s": hi,
                    "samples": len(k),
                    "std_imu": float(x[:, j].std()),
                    "std_rtk": float(y[:, 20, j].std()),
                    "peak_s": float(shifts[peak] / 100),
                    "peak_r": float(corr[peak, j]),
                    "minus": float(corr[16, j]),
                    "zero": float(corr[20, j]),
                    "plus": float(corr[24, j]),
                    "curve": corr[:, j].tolist(),
                }


def sign_check():
    """构造有解析导数的竖直和偏航运动。给 RTK 注入已知时钟差，自检符号及求导相位。"""
    t = np.arange(0, 705, 0.005)
    v = np.arange(0, 705, 0.2)
    z = lambda x: 0.4 * np.sin(1.3 * x) + 0.15 * np.cos(2.4 * x)
    ddz = -0.4 * 1.3**2 * np.sin(1.3 * t) - 0.15 * 2.4**2 * np.cos(2.4 * t)
    zero = np.zeros_like(t)
    imu = np.c_[
        t, zero, zero, zero, -1.6 * np.cos(1.6 * t), zero, zero, 1 + ddz / 9.80665
    ]
    yaw = np.sin(1.6 * v)
    checks = {}
    for delta in (-0.20, 0.0, 0.20):
        g = np.c_[v + delta, v * 0, v * 0, z(v)]
        rows = list(scan(*signals(imu, g, yaw)))
        checks[str(delta)] = sorted({r["peak_s"] for r in rows})
        if checks[str(delta)] != [delta]:
            raise RuntimeError(f"shift sign check failed: {checks}")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = (
        args.root / "derived/HKairport01_mcap_from75_full_offset_filter_v1/messages.cdr"
    )
    folder = args.root / "metadata/HKairport01_mcap_inspection_v1"
    imu, digest = read_imu(path)
    g, yaw, audit = read_gnss(folder)
    base = imu[0, 0]
    audit["imu_record_minus_header_s"] = np.quantile(
        imu[:, 1] - imu[:, 0], [0, 0.5, 1]
    ).tolist()
    for name, a in [("imu", imu), ("rtk", g)]:
        a[:, 0] -= base
        gaps = np.diff(a[:, 0])
        audit[name] = {
            "count": len(a),
            "start": a[0, 0],
            "stop": a[-1, 0],
            "gap_s": np.quantile(gaps, [0, 0.5, 1]).tolist(),
        }
        if (
            gaps.min() <= 0
            or a[0, 0] > 105
            or a[-1, 0] < 700
            or gaps.max() > (0.25 if name == "rtk" else 0.05)
        ):
            raise ValueError(f"unexpected coverage: {audit}")
    rows = list(scan(*signals(imu, g, yaw)))
    module = Path("src/embodied_navigation/localization_mapping")
    data = {
        "sign_check": sign_check(),
        "versions": [sys.version, np.__version__, scipy.__version__],
        "dependency_sha256": {
            k: hashlib.sha256((module / k).read_bytes()).hexdigest()
            for k in ("budget_score.py", "budget_replay.py")
        },
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {
            str(f.relative_to(args.root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                path.with_name("metadata.json"),
                folder / "rtk_positions.csv",
                folder / "rtk_status_events.csv",
            ]
        },
        "imu_path": str(path.relative_to(args.root)),
        "imu_records_sha256": digest,
        "imu_start_header_s": base,
        "audit": audit,
        "convention": "GNSS - IMU",
        "shifts_s": (np.arange(-100, 101, 5) / 100).tolist(),
        "rows": rows,
    }
    args.output.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(audit)
    for r in rows:
        print(
            "{feature:9s} {sigma_s:.2f} {start_s:3d} {stop_s:3d} {peak_s:+.2f} {peak_r:.4f}"
            " {minus:.4f} {zero:.4f} {plus:.4f} {std_imu:.3f} {std_rtk:.3f}".format(**r)
        )


if __name__ == "__main__":
    main()
