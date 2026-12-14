"""比较两次回放每个同戳位姿，核实首次变化发生在统一表面可用之后。"""

import argparse
import json
from pathlib import Path
import re

from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
import numpy as np
from embodied_navigation.localization_mapping.backend.visibility_replay import read_messages


_POSES = ("/aft_mapped_to_init", "/post_vio_odometry")
_SURFACES = "/dynanav/slam/verified_surfaces"


def read_capture(path):
    topics = {topic: Odometry for topic in _POSES}
    topics[_SURFACES] = PointCloud2
    poses = {name: {} for name in _POSES}
    first = None
    for topic, stamp, msg in read_messages(path / "output", topics):
        if msg.header.frame_id != "camera_init":
            raise ValueError(f"{topic} 坐标系不匹配")
        if topic == _SURFACES:
            if first is None and msg.width * msg.height:
                first = stamp
            continue
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        poses[topic][stamp] = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
    if first is None:
        raise ValueError("实包未观测到可见表面")
    return poses, first


def compare(reference, experiment):
    for name in ("frontend.yaml", "camera.yaml"):
        if (reference / name).read_bytes() != (experiment / name).read_bytes():
            raise ValueError(f"两次回放的 {name} 不同")
    a, ref_first = read_capture(reference)
    b, first = read_capture(experiment)
    if ref_first != first:
        raise ValueError("首次非空表面输出时刻不同")
    logs = (experiment / "frontend.log").read_text()
    feedback = re.search(r"first_lidar_ns=(\d+)", logs)
    result = {"first_surface_ns": first, "first_softening_ns": int(feedback[1]) if feedback else None}
    for topic in _POSES:
        if not a[topic] or a[topic].keys() != b[topic].keys():
            raise ValueError(f"{topic} 时序不完整")
        stamps = list(a[topic])
        delta = np.asarray(list(a[topic].values())) - np.asarray(list(b[topic].values()))
        if not np.isfinite(delta).all():
            raise ValueError(f"{topic} 非有限位姿")
        changed = np.flatnonzero(np.any(delta != 0., axis=1))
        start = stamps[changed[0]] if len(changed) else None
        if start is not None and start <= first:
            raise ValueError("位姿在首次表面反馈前已不同")
        distance = np.linalg.norm(delta[:, :3], axis=1) * 1000.
        result[topic] = dict(poses=len(stamps), changed=len(changed), first_change_ns=start,
                             first_change_index=int(changed[0]) if len(changed) else None,
                             shift_p50_mm=float(np.median(distance)),
                             shift_max_mm=float(distance.max()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("experiment", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
