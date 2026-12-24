"""将 M3DGR 两个 ROS1 包冻结为共用的按测量时刻排序的原生回放流。"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import heapq
import json
from pathlib import Path
import shutil
import struct

import cv2
import numpy as np
from rosbags.rosbag1 import Reader


CHANNELS = {
    "/livox/mid360/imu": "I",
    "/livox/mid360/lidar": "O",
    "/camera/color/image_raw/compressed": "C",
}
LIVOX = np.dtype([("t", "<u4"), ("xyz", "<3f4"), ("r", "u1"), ("tag", "u1"), ("ring", "u1")])
OUSTER = np.dtype([("xyz", "<3f4"), ("intensity", "<f4"), ("t", "<u4"),
                   ("r", "<u2"), ("ring", "u1"), ("pad", "V9")])


def sha(path: Path) -> str:
    """以流式读取计算文件的 SHA-256 摘要。"""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def convert(kind: str, raw: bytes) -> tuple[int, int, bytes]:
    """返回可用时刻、头时间与载荷。整扫直到最后一束才可用。"""
    _, sec, ns, frame_length = struct.unpack_from("<4I", raw)
    stamp = sec * 1_000_000_000 + ns
    offset = 16 + frame_length
    if kind == "I":
        # sensor_msgs/Imu 的姿态及两个协方差块分别含 4、9、9 个双精度数。
        gyro = struct.unpack_from("<3d", raw, offset + 13 * 8)
        acc = struct.unpack_from("<3d", raw, offset + 25 * 8)
        return stamp, stamp, struct.pack("<6d", *(a * 9.80665 for a in acc), *gyro)
    if kind == "C":
        length, = struct.unpack_from("<I", raw, offset)
        nbytes, = struct.unpack_from("<I", raw, offset + 4 + length)
        data = np.frombuffer(raw, np.uint8, nbytes, offset + 8 + length)
        gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (480, 640):
            raise ValueError(f"相机图像损坏或尺寸与标定不符 {stamp}")
        return stamp, stamp, struct.pack("<II", 640, 480) + gray.tobytes()

    start, count, n = struct.unpack_from("<QI4xI", raw, offset)
    points = np.frombuffer(raw, LIVOX, offset=offset + 20)
    if n != count or n != len(points) or not n:
        raise ValueError(f"单扫点数与载荷不符 {start}")
    # 两包均有扫内束时回退，按原始偏移稳定排序。保留无效束，交由原生预处理筛选。
    points = points[np.argsort(points["t"], kind="stable")]
    out = np.zeros(n, OUSTER)
    for field in ("xyz", "r", "ring", "t"):
        out[field] = points[field]
    out["intensity"] = points["r"]
    return start + int(out["t"][-1]), start, out.tobytes()


def freeze(bag: Path, out: Path) -> dict:
    """允许一秒内的记录交错，遇超窗回退立即失败，避免把无序输入送到前端。"""
    seen, written = Counter(), Counter()
    pending = []
    last, first = {}, {}
    point_count = 0
    watermark = 0
    with Reader(bag) as reader, out.open("xb") as stream:
        selected = [c for c in reader.connections if c.topic in CHANNELS]
        if {c.topic for c in selected} != CHANNELS.keys():
            raise ValueError("缺少相机、惯导或激光话题")

        def emit() -> None:
            """取出最早可用的测量，核对时间顺序后写入冻结流。"""
            nonlocal watermark, point_count
            available, kind, stamp, payload = heapq.heappop(pending)
            if available < watermark or stamp <= last.get(kind, 0):
                raise ValueError(f"时间戳回退或重复 {kind} {stamp}")
            watermark = available
            first.setdefault(kind, stamp)
            last[kind] = stamp
            written[kind] += 1
            if kind == "O":
                point_count += len(payload) // OUSTER.itemsize
            stream.write(struct.pack("<cQI", kind.encode(), stamp, len(payload)))
            stream.write(payload)

        for conn, t, raw in reader.messages(selected):
            kind = CHANNELS[conn.topic]
            seen[kind] += 1
            if kind == "C" and (seen[kind] - 1) % 3:
                continue
            available, stamp, data = convert(kind, raw)
            heapq.heappush(pending, (available, kind, stamp, data))
            while pending and pending[0][0] < t - 1_000_000_000:
                emit()
        while pending:
            emit()
        if sum(seen.values()) != sum(c.msgcount for c in selected):
            raise ValueError("输入未读完")
    return dict(source_counts=seen, counts=written, points=point_count,
                first_ns=first, last_ns=last, input_sha256=sha(out))


def main() -> None:
    """校验原包，分别保存回放输入、评分参考和转换收据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=("Corridor02", "Dynamic03"))
    parser.add_argument("source", type=Path, help="M3DGR 目录")
    parser.add_argument("output", type=Path, help="本次实验的空输出父目录")
    args = parser.parse_args()
    bag = args.source / f"{args.sequence}.bag"
    out = args.output / args.sequence
    out.mkdir(parents=True, exist_ok=False)
    expected = json.loads(bag.with_suffix(".bag.receipt.json").read_text())["sha256"]
    if sha(bag) != expected:
        raise ValueError(f"原包哈希不符 {bag.name}")
    shutil.copyfile(Path(__file__).with_suffix(".yaml"), out / "config.yaml")
    receipt = freeze(bag, out / "input.bin")
    # 写完估计器输入才读真值，绝不使用相机真值或轮速选择帧。
    reference = bag.with_suffix(".txt")
    if args.sequence == "Dynamic03":
        rows = np.loadtxt(reference)
        _, ids = np.unique(rows[:, 0], return_index=True)
        np.savetxt(out / "truth.tum", rows[ids], fmt="%.9f")
        receipt.update(reference="RTK 仅位置，四元数为占位值", gt_rows=len(ids))
    else:
        shutil.copyfile(reference, out / "aruco.txt")
        receipt.update(reference="ArUco 仅首末相对变换，无逐时刻轨迹")
    receipt.update(source=bag.name, source_sha256=expected, truth_source_sha256=sha(reference),
                   config_sha256=sha(out / "config.yaml"), converter_sha256=sha(Path(__file__)),
                   channels=CHANNELS, camera_stride=3, stamp="测量纳秒，整扫以末束排序，以首束标记",
                   imu="MID-360，m/s²、rad/s", camera="D435i 灰度", status="complete")
    content = json.dumps(receipt, ensure_ascii=False, indent=2)
    (out / "manifest.json").write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
