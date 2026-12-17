"""只读实测返回和前端估计，在同一历史上冻结三列逐点判定。"""

from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import os
import resource
import sys
from time import perf_counter

import numpy as np

from embodied_navigation.common.geometry import pose_transform
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import load_tum_trajectory
from embodied_navigation.localization_mapping.probability_map.revision import audit_event
from embodied_navigation.localization_mapping.semantic_mapping.four_d_tracking import (
    FourDObjectTracker, FourDObservationInput, FourDTrackingConfig,
)
from embodied_navigation.perception.dynamic_lidar_filter import (
    DynamicLidarFilterConfig, PerPointDynamicLidarFilter, Se3Trajectory,
)
from embodied_navigation.perception.dynamic_track_estimator import cluster_dynamic_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "livo-isaac-walk" / "motion"))
from dataset import scans

SWEEP_NS = 100_000_000
FILTER = DynamicLidarFilterConfig()
TRACK = FourDTrackingConfig(association_gate_m=0.55)
GATE = dict(gap_ns=200_000_000, net_m=0.08, speed_mps=0.25, straightness=0.60)


def trajectory(path):
    """沿用前端 TUM 的米制位置和单位四元数，禁止两端填充。"""
    t, p, q = load_tum_trajectory(path)
    samples = [(s, pose_transform(x, y[[3, 0, 1, 2]])) for s, x, y in zip(t, p, q)]
    return Se3Trajectory(samples, max_boundary_pad_s=0.0)


def cutoff_ns(stamp, pose_ns):
    """保留首个覆盖整扫的样本，必须在下一包到达前；初始化和尾部留空。"""
    end = stamp + SWEEP_NS
    i = np.searchsorted(pose_ns, end)
    if stamp < pose_ns[0] or i == len(pose_ns) or pose_ns[i] >= end + SWEEP_NS:
        return None
    return int(pose_ns[i])


def motion_reason(history):
    """只检查已见的最近三个无歧义水平中心，便于分解漏检。"""
    if len(history) < 3:
        return "short"
    (a, x), (b, y), (c, z) = history
    if max(b-a, c-b) > GATE["gap_ns"]:
        return "gap"
    net = np.linalg.norm(z-x)
    if net < max(GATE["net_m"], GATE["speed_mps"] * (c-a) / 1e9):
        return "slow"
    path = np.linalg.norm(y-x) + np.linalg.norm(z-y)
    return "moving" if net >= GATE["straightness"] * path else "turn"


class Motion:
    """现有四维关联给出实例身份，运动判定仅接收当前有观测的实例。"""

    def __init__(self):
        self.tracker = FourDObjectTracker(config=TRACK)
        self.history = defaultdict(lambda: deque(maxlen=3))

    def segment(self, points, end, release):
        clusters = cluster_dynamic_points(points, cluster_radius_m=FILTER.cluster_radius_m,
                                          min_cluster_points=FILTER.min_dynamic_cluster_points)
        if not clusters:
            return np.zeros(len(points), dtype=np.int32), []
        obs = [FourDObservationInput(
            observation_id=f"scan_{end}_{i}", observation_time_ns=end, system_learned_ns=release,
            submap_id="local", frame_id="odom", label="cluster", local_center_xyz=c.torso_centroid,
            extent_xyz=c.bbox_max-c.bbox_min,
        ) for i, c in enumerate(clusters)]
        self.tracker.step_observations(obs, step_time_ns=release)
        instances = self.tracker.query_state(as_of_ns=release)["instances"]
        states = {x.instance_id: x.last_existence_evidence for x in instances}
        assignments = {}
        trace = []
        for o, cl in zip(obs, clusters):
            iid = self.tracker.resolve_instance_id_for_observation(o.observation_id)
            history = self.history[iid]
            if states[iid] == "present_measured":
                history.append((end, cl.torso_centroid[:2]))
                reason = motion_reason(history)
            else:
                history.clear()
                reason = "ambiguous"
            trace.append(dict(instance=iid, points=len(cl.points_world), reason=reason,
                              center=cl.torso_centroid.tolist()))
            # 聚类器返回原坐标副本，同坐标重合点必连通。按原值回查，绝不向邻点扩张。
            code = int(iid.split("_")[1]) * (1 if reason == "moving" else -1)
            assignments.update(dict.fromkeys(map(tuple, cl.points_world), code))
        return np.array([assignments[tuple(p)] for p in points], dtype=np.int32), trace


def infer(root, output, name):
    src = root / "input" / name
    ref = root / "results" / name / "ref" / "aft_mapped_to_init.tum"
    traj = trajectory(ref)
    pose_ns = np.rint(traj.times_s * 1e9).astype(np.int64)
    extrinsic = np.array(load_json(src / "calib.json")["imu_T_lidar"]).reshape(4, 4)
    sensor = PerPointDynamicLidarFilter(FILTER)
    tracker = Motion()
    offset = 0
    masks = []
    events = []
    for frame, (stamp, cloud) in enumerate(scans(src)):
        first = offset
        offset += len(cloud)
        current = cutoff_ns(stamp, pose_ns)
        if current is None:
            continue
        end = stamp + SWEEP_NS
        release = end + SWEEP_NS
        before = sensor.scan_count
        start = perf_counter()
        times = (stamp + cloud["ns"].astype(np.int64)) / 1e9
        result = sensor.filter_scan(cloud["xyz"], times, traj, ref_time_s=current/1e9,
                                    T_body_lidar=extrinsic)
        after_filter = perf_counter()
        ids, trace = tracker.segment(result.dynamic_points_world, end, release)
        finished = perf_counter()
        # 零为连通结果之外。负值表示已关联但未确认运动，正值表示本扫确认。
        code = np.zeros(len(cloud), dtype=np.int32)
        code[result.dynamic_mask] = ids
        if not np.array_equal(code != 0, result.dynamic_mask):
            raise ValueError("聚类未能逐点映回连通结果")
        masks.append((result.ever_free_seed_mask, code))
        events.append(audit_event(name, "segmentation", frame, dict(begin=first, stop=offset),
                                  before, sensor.scan_count, head_ns=stamp,
                                  last_ray_ns=int(cloud["ns"][-1])+stamp, pose_ns=current,
                                  release_ns=release, free=result.total_ever_free_voxels,
                                  filter_ms=(after_filter-start)*1000, track_ms=(finished-after_filter)*1000,
                                  clusters=trace))
    if events[-1]["frame"] >= frame:
        raise ValueError("尾部缺少下一包，不能宣称释放")
    seed, code = map(np.concatenate, zip(*masks))
    np.savez_compressed(output / "masks.npz", seed=seed, code=code)
    atomic_write_json(output / "events.json", events)
    return dict(total=offset, scans=frame+1, accepted_scans=len(events), accepted_points=len(seed),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("sequence")
    args = p.parse_args()
    dest = args.out / args.sequence
    dest.mkdir()
    files = [f"input/{args.sequence}/{f}" for f in ("cloud.bin", "calib.json")]
    files.append(f"results/{args.sequence}/ref/aft_mapped_to_init.tum")
    hashes = {f: sha256_file(args.source / f) for f in files}
    start = perf_counter()
    summary = infer(args.source, dest, args.sequence)
    info = dict(sequence=args.sequence, source_sha256=hashes, infer_sha256=sha256_file(__file__),
                elapsed_s=perf_counter()-start, cpu=sorted(os.sched_getaffinity(0)),
                filter=asdict(FILTER), tracker=asdict(TRACK), motion=GATE, **summary)
    atomic_write_json(dest / "inference.json", info, indent=2)
    print(args.sequence, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
