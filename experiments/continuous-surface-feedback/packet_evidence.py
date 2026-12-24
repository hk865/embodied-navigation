"""核对实收回波、记录端到达次序，按建图帧抽取未丢源索引的强度列。"""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from read_recording import arrivals, message_stamp_ns, COMPLETE_SCAN_TOPIC, OUSTER_DTYPE
from visits import VISITS, BAGS, index_keys


def extract(source, out, name):
    """核对原始包的接收时序并按源索引提取建图回波强度。"""
    folder = out/name
    folder.mkdir(parents=True)
    bag = source/(BAGS[name]+"-input")/"bag"
    root = source/VISITS[name]/"sensors"
    wanted = index_keys(source)[name]
    stamp = np.load(root/"post_vio_odometry.npz")["stamp_ns"]
    selected = {int(round(stamp[i]/1.e8))*100000000: i for i in sorted(wanted)}
    scans = {s["end"]: s for s in load_json(root/"scans.json")}
    topics = {"/dynanav/imu": "imu", "/dynanav/camera": "camera", COMPLETE_SCAN_TOPIC: "laser",
              "/dynanav/rtx_livo/post_vio_odometry": "post", "/dynanav/backend/corrected_odometry": "backend"}
    times = defaultdict(list)
    counts = defaultdict(int)
    low, high = np.inf, -np.inf
    stored = []
    for i, (topic, msg, received) in enumerate(arrivals(bag, topics)):
        if topic == COMPLETE_SCAN_TOPIC:
            end = msg.source_end_ns
            row = scans.pop(end)
            if sha256(msg.cloud.data).hexdigest() != row["sha256"] or msg.cloud.is_bigendian or (
                    msg.cloud.point_step != OUSTER_DTYPE.itemsize):
                raise ValueError(f"{name} 雷达内容与拆包索引不符 {end}")
            packet = np.frombuffer(msg.cloud.data, dtype=OUSTER_DTYPE)
            strength = packet["intensity"]
            high, low = max(high, float(strength.max())), min(low, float(strength.min()))
            pairs = (packet["t"].astype(np.int64) << 8) + packet["ring"]
            counts["returns"] += len(packet)
            counts["repeated_pairs"] += len(packet)-len(np.unique(pairs))
            for k in ("reflectivity", "ambient"):
                counts[k+"_nonzero"] += np.count_nonzero(packet[k])
            if end in selected:
                with np.load(root/"raw"/f"{end}.npz") as saved:
                    for k in ("t", "ring"):
                        np.testing.assert_array_equal(packet[k], saved[k])
                    for j, k in enumerate(("x", "y", "z")):
                        np.testing.assert_array_equal(packet[k], saved["xyz"][:, j])
                key = f"{selected[end]:05d}"
                np.save(folder/(key+".npy"), strength, allow_pickle=False)
                stored.append(key)
            stamp_ns = end
        else:
            stamp_ns = message_stamp_ns(msg)
        times[topics[topic]].append((stamp_ns, received, i))
    if scans or len(stored) != len(wanted):
        raise ValueError("原始扫描或强度存档有缺失")
    np.savez_compressed(folder/"arrivals.npz", **{k: np.array(v, np.int64) for k, v in times.items()})
    report = dict(name=name, packets={k: len(v) for k, v in times.items()}, **counts,
                  intensity_min=low, intensity_max=high, selected=len(stored))
    atomic_write_json(folder/"coverage.json", report, indent=2)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("name", choices=VISITS)
    extract(**vars(parser.parse_args()))
