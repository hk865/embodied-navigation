#!/usr/bin/env python3
"""同戳核验 Dynamic01 的位姿、点云和已验证表面快照。格数仅描述覆盖。"""

import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy

from embodied_navigation.localization_mapping.backend.visibility_replay import read_messages, window_centers
from embodied_navigation.localization_mapping.semantic_mapping.slam_reconstruction import odometry_pose


POSES = dict(lio="/aft_mapped_to_init", vio="/post_vio_odometry")
CLOUDS = dict(navigation="/cloud_registered_full", confirmed_cloud="/dynanav/slam/confirmed_cloud",
              window_dynamic="/dynanav/slam/window_dynamic", verified_surfaces="/dynanav/slam/verified_surfaces")
CELL_M = 0.5


def coverage(surface):
    """按发布的表面质心落格。没有持久表面编号，不能辨识表面迁移与地图内的真实拆分。"""
    xyz = surface[:, :3]
    views = surface[:, 3]
    key = np.ascontiguousarray(np.floor(xyz.astype(float) / CELL_M), dtype=np.int64).view("V24").ravel()
    unique, counts = np.unique(key, return_counts=True)
    groups = dict(cells=set(unique.tolist()), multi_cells=set(unique[counts > 1].tolist()),
                  textured_cells=set(key[views > 0].tolist()))
    stats = dict(textured_multi_cells=len(groups["multi_cells"] & groups["textured_cells"]),
                 surfaces=len(views), textured=int(np.count_nonzero(views)), views=int(views.sum()),
                 max_in_cell=int(counts.max(initial=0)), surfaces_in_multi=int(counts[counts > 1].sum()),
                 **{k: len(v) for k, v in groups.items()})
    return stats, groups


def load(capture, metrics):
    """校验话题时间、坐标系、评分覆盖和冻结配置，分开处理中心观测与不定期快照。"""
    scores = json.loads(metrics.read_text())
    config = {k: yaml.safe_load((capture / (k + ".yaml")).read_text()) for k in ("camera", "frontend")}
    publish = config["frontend"]["/**"]["ros__parameters"]["publish"]
    topics = {**{v: Odometry for v in POSES.values()}, **{v: PointCloud2 for v in CLOUDS.values()}}
    names = {v: k for k, v in {**POSES, **CLOUDS}.items()}
    frames = {k: {} for k in names.values()}
    for topic, ns, msg in read_messages(capture / "output", topics):
        k = names[topic]
        if msg.header.frame_id != publish["odom_frame"]:
            raise ValueError(f"{topic} 的世界坐标系与前端配置不一致")
        if k in POSES:
            pose = odometry_pose(msg, map_frame=publish["odom_frame"], sensor_frame=publish["child_frame"])
            if pose.error:
                raise ValueError(pose.error)
            frames[k][ns] = pose.transform
        elif k == "verified_surfaces":
            arr = read_points_numpy(msg, field_names=["x", "y", "z", "intensity"]).copy()
            if not np.isfinite(arr).all() or not np.isin(arr[:, 3], np.arange(5)).all():
                raise ValueError(f"表面坐标或纹理视图计数异常 {ns}")
            frames[k][ns] = arr
        else:
            xyz = read_points_numpy(msg, field_names=["x", "y", "z"])
            frames[k][ns] = (len(xyz), sha256(xyz.tobytes()).digest())
    lidar, vision = list(frames["lio"]), list(frames["vio"])
    centers = window_centers(lidar if lidar[-1] in vision else lidar[:-1])
    if (scores["status"] != "ok" or scores["matched_poses"] != len(vision)
            or scores["lio_frames"] != len(lidar) or list(frames["navigation"]) != lidar):
        raise ValueError("轨迹或导航覆盖不完整")
    for k in ("confirmed_cloud", "window_dynamic"):
        if list(frames[k]) != centers or sum(v[0] for v in frames[k].values()) != scores[k]["points"]:
            raise ValueError(f"{k} 未覆盖七帧窗口或评分点数不符")
    for k in ("confirmed_cloud", "window_dynamic", "verified_surfaces"):
        f = frames[k]
        signature = (scores[k]["frames"], scores[k]["first_ns"], scores[k]["last_ns"])
        if not f or signature != (len(f), next(iter(f)), next(reversed(f))):
            raise ValueError(f"{k} 的首尾时间或帧数与评分摘要不符")
    snapshots = frames["verified_surfaces"]
    ref = scores["verified_surfaces"]
    if not snapshots.keys() <= frames["lio"].keys():
        raise ValueError("表面快照缺失或时戳与激光位姿不一致")
    last, _ = coverage(snapshots[next(reversed(snapshots))])
    if last["surfaces"] != ref["last_surfaces"] or last["textured"] != ref["last_textured"]:
        raise ValueError("表面快照与评分摘要不符")
    return frames, scores, config


def poses(a, b):
    """世界系同戳原始位姿差，不做真值或轨迹拟合。"""
    x, y = np.stack(list(a.values())), np.stack(list(b.values()))
    dist = np.linalg.norm(x[:, :3, 3] - y[:, :3, 3], axis=1) * 1000
    rot = [Rotation.from_matrix(z[:, :3, :3]) for z in (x, y)]
    deg = np.rad2deg((rot[0].inv() * rot[1]).magnitude())
    deg[(x[:, :3, :3] == y[:, :3, :3]).all(axis=(1, 2))] = 0.
    changed = np.flatnonzero(np.any(x != y, axis=(1, 2)))
    return dict(frames=len(x), changed=len(changed), first_changed_ns=list(a)[changed[0]] if len(changed) else None,
                position_rms_mm=float(np.mean(dist**2)**0.5), position_max_mm=float(dist.max()),
                angle_rms_deg=float(np.mean(deg**2)**0.5), angle_max_deg=float(deg.max()))


def accumulate(counter, start, end):
    """累计前一时刻的占格留存分子和分母。"""
    for k, prev in start.items():
        same, total = counter.get(k, (0, 0))
        counter[k] = same + len(prev & end[k]), total + len(prev)


def fractions(counter):
    return {k: dict(held=n, previous=d, ratio=n/d if d else None) for k, (n, d) in counter.items()}


def snapshots(a, b):
    """仅统计同戳整图。连续性用前一快照占格在后一快照内仍可见的比例，按前格数加权。"""
    times = sorted(a.keys() & b.keys())
    if len(times) < 2:
        raise ValueError("缺少共同表面快照")
    stats = [[], []]
    previous = [None, None]
    retain = [{}, {}]
    sustained = [{}, {}]
    history = [deque(), deque()]
    union = [{}, {}]
    equal = pairs = intervals = 0
    for i, t in enumerate(times):
        equal += int(np.array_equal(a[t], b[t]))
        contiguous = i and t - times[i - 1] <= 500_000_000
        pairs += int(bool(contiguous))
        for arm, data in enumerate((a, b)):
            counts, cells = coverage(data[t])
            stats[arm].append(counts)
            for k, keys in cells.items():
                union[arm].setdefault(k, set()).update(keys)
            queue = history[arm]
            if contiguous:
                accumulate(retain[arm], previous[arm], cells)
            else:
                queue.clear()
            queue.append((t, cells))
            # 采样频率并非恒定，从每个起点取首次满一秒的时刻，要求其间所有快照均保留。
            while t - queue[0][0] >= 10**9:
                _, start = queue.popleft()
                common = {k: keys.intersection(*(d[k] for _, d in queue)) for k, keys in start.items()}
                accumulate(sustained[arm], start, common)
                intervals += int(arm == 0)
            previous[arm] = cells
    result = dict(common=len(times), first_ns=times[0], last_ns=times[-1], ordered_equal=equal,
                  continuous_pairs=pairs, one_second_intervals=intervals,
                  last_common_intersection={k: len(v & previous[1][k]) for k, v in previous[0].items()})
    for j, (name, data) in enumerate((("reference", a), ("candidate", b))):
        rows = stats[j]
        mean = {k: sum(s[k] for s in rows) / len(rows) for k in rows[0]}
        result[name] = dict(frames=len(data), exclusive=len(data)-len(times), last_ns=next(reversed(data)),
                            mean=mean, last_common=rows[-1],
                            cumulative={k: len(v) for k, v in union[j].items()},
                            peak={k: max(s[k] for s in rows) for k in rows[0]},
                            retained=fractions(retain[j]), sustained_1s=fractions(sustained[j]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "candidate", "reference-metrics", "candidate-metrics", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    a, sa, ca = load(args.reference, args.reference_metrics)
    b, sb, cb = load(args.candidate, args.candidate_metrics)
    if ca != cb or any(sa[k] != sb[k] for k in ("dataset", "calibration_digest", "scoring_protocol")):
        raise ValueError("冻结配置或评分口径不一致")
    result = dict(cell_m=CELL_M, reference_ate_mm=sa["umeyama_se3"]["ate_3d_rmse_mm"],
                  candidate_ate_mm=sb["umeyama_se3"]["ate_3d_rmse_mm"])
    for k in a:
        if k == "verified_surfaces":
            result[k] = snapshots(a[k], b[k])
            continue
        if list(a[k]) != list(b[k]):
            raise ValueError(f"{k} 采集时戳未逐帧配对")
        if k in POSES:
            result[k] = poses(a[k], b[k])
        else:
            counts = np.array([[a[k][t][0], b[k][t][0]] for t in a[k]])
            result[k] = dict(frames=len(counts), reference=int(counts[:, 0].sum()),
                             candidate=int(counts[:, 1].sum()),
                             count_changed=int(np.count_nonzero(counts[:, 0] != counts[:, 1])),
                             ordered_xyz_changed=sum(a[k][t] != b[k][t] for t in a[k]))
    result["identical_pose_history"] = not any(result[k]["changed"] for k in POSES)
    result["interpretation"] = ("固定轨迹下的表面覆盖对照" if result["identical_pose_history"]
                                else "位姿发生变化，世界系质心落格同时受轨迹与表面分解影响")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
