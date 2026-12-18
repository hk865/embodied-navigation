"""以冻结轨迹分离记忆保留、地图修订与检索的离线影响。"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .evaluation import load_map_keyframes
from .keyframe_memory import POLICIES, balanced_retrieve, classify_ray, match, retrieve, snapshots
from ...common.geometry import transform_points


def select(history, times, query_s, centers, offset, reserve=0):
    """在早于查询至少三秒的快照上检索，位姿来自不晚于查询的最后一帧。"""
    refs = np.searchsorted(times, query_s, side="right") - 1
    cuts = np.searchsorted(times, query_s - 3.0, side="right") - 1
    if min(cuts) < 3:
        raise ValueError("not enough history")
    if reserve:
        return np.stack([balanced_retrieve(history[end], centers, centers[ref] + [offset, 0, 0],
                                           times, query, reserve)
                         for ref, end, query in zip(refs, cuts, query_s)])
    return np.stack([retrieve(history[end], centers, centers[ref] + [offset, 0, 0])
                     for ref, end in zip(refs, cuts)])


def grade_hits(t, centers, query_s, chosen):
    """只用独立真值将回访分组，要求有 120 秒前的邻近锚点。"""
    refs = np.searchsorted(t, query_s, side="right") - 1
    revisit = np.array([np.any(np.linalg.norm(centers[t <= s-120]-centers[i], axis=1) <= 1.5)
                         for i, s in zip(refs, query_s)])
    close = np.linalg.norm(centers[chosen] - centers[refs, None], axis=-1) <= 1.5
    found = np.any(close & (t[chosen] <= query_s[:, None] - 120), axis=1)
    return revisit, found


def proposals(times, query_s, centers, truth, chosen, offset):
    """将检索列表中足够近且足够早的候选作为提议，记录提议级精度和查询级召回。"""
    refs = np.searchsorted(times, query_s, side="right") - 1
    near = np.linalg.norm(centers[chosen] - centers[refs, None] - [offset, 0, 0], axis=2) <= 1.5
    old = times[chosen] <= query_s[:, None]-120
    truth_near = np.linalg.norm(truth[chosen]-truth[refs,None], axis=2) <= 1.5
    return dict(suggested=int((old & near).sum()), wrong=int((old & near & ~truth_near).sum()),
                found=int((old & near & truth_near).any(axis=1).sum()))


def summary(nearest, plane):
    good = np.isfinite(plane)
    return dict(points=nearest.size, hit=float((nearest <= .1).mean()),
                nn_median_mm=float(np.median(nearest)*1000), nn_p95_mm=float(np.percentile(nearest, 95)*1000),
                planes=int(good.sum()), plane_rmse_mm=float(np.sqrt(np.mean(plane[good]**2))*1000) if good.any() else None)


def stale_probe():
    """已离开、静止、遮挡与缺测四块各一百条射线，检验有无明确反证的差别。"""
    old = np.repeat([2., 5., 5., 5.], 100)
    sensed = np.repeat([5., 5., 2., np.nan], 100)
    states = classify_ray(old, sensed)
    return {key: int((states == key).sum()) for key in ("cleared", "support", "unknown", "occluded")}


def run(source: Path, frozen: Path, output: Path, reserve: int = 0):
    output.mkdir(parents=True, exist_ok=False)
    frames = load_map_keyframes(source / "map")
    times = np.array([f.stamp_ns * 1e-9 for f in frames])
    raw = np.stack([f.T_odom_body for f in frames])
    local = np.stack([f.points_body()[np.linspace(0, len(f.points_lidar)-1, 1024, dtype=int)] for f in frames])
    if min(len(f.points_lidar) for f in frames) < 1024:
        raise ValueError("insufficient points in keyframe")
    metrics = np.load(frozen / "arms/both/metrics.npz")
    held = np.load(frozen / "held.npz")
    np.testing.assert_allclose(times, metrics["stamps_s"], rtol=0, atol=1e-8)
    held_s = held["start_ns"] * 1e-9
    all_s = times[times >= times[0]+120]
    # 先消除评测规范变换与 IMU 杆臂。变换回原始里程计坐标后才可选帧。
    shift = np.eye(4)
    shift[:3, 3] = metrics["imu_in_base_xyz"]
    align = metrics["A_init"]
    recovered = np.linalg.inv(align) @ metrics["frontend_aligned_init_poses"] @ shift
    np.testing.assert_allclose(recovered, raw, rtol=0, atol=1e-8)
    final = np.linalg.inv(align) @ metrics["final_aligned_init_poses"] @ shift
    centers = {"raw": raw[:, :3, 3], "final": final[:, :3, 3]}
    choices, timings = {}, {}
    for policy in POLICIES:
        for seed in ((17, 31, 43) if policy in ("reservoir", "mixed") else (17,)):
            label = policy + str(seed)
            tic = perf_counter()
            history = snapshots(policy, times, centers["raw"], seed)
            build = perf_counter() - tic
            choices[label] = {}
            for version in centers:
                for offset in (0., .5):
                    for part, q in (("held", held_s), ("all", all_s)):
                        choices[label][version, offset, part] = select(history, times, q, centers[version], offset, reserve)
            timings[label] = dict(build_s=build, search_us=(perf_counter()-tic-build)*1e6/(4*(len(all_s)+len(held_s))))
    np.savez_compressed(output/"selected.npz", **{
        f"{key}_{a}_{b}_{c}": v for key, row in choices.items() for (a,b,c), v in row.items()
    })
    # 到此选帧全部冻结，再加载真值与未入图扫描。
    truth = metrics["truth_poses"][:, :3, 3]
    queries = held["query"].reshape(len(held_s), -1, 3)
    if queries.shape[1] != 1024 or np.any(held["firing_ns"].reshape(len(held_s), -1) < held["start_ns"][:,None]):
        raise ValueError("invalid held-out grouping")
    report = dict(reserve=reserve, keyframes=len(frames), scans=len(held_s), rays=queries.shape[0]*queries.shape[1],
                  query_last_s=float(held_s[-1]), end_s=float(times[-1]), time=timings, probe=stale_probe(), results={})
    errors = {}
    for label, selection in choices.items():
        for version, index in (("raw", "raw"), ("final", "raw"), ("final", "final")):
            pose = align @ (raw if version == "raw" else final)
            for offset in (0., .5):
                name = f"{label}_{version}_{index}_{offset}"
                shortlist = selection[index, offset, "held"]
                full = selection[index, offset, "all"]
                revisit, found = grade_hits(times, truth, held_s, shortlist)
                rev_full, hits_full = grade_hits(times, truth, all_s, full)
                distances = []
                for ids, query in zip(shortlist, queries):
                    cloud = np.concatenate([transform_points(pose[i], local[i]) for i in ids])
                    distances.append(match(cloud, query))
                d, e = map(np.stack, zip(*distances))
                stale = selection["raw", offset, "held"]
                delta = (np.sort(shortlist,axis=1) != np.sort(stale,axis=1)).any(axis=1)
                row = dict(proposals=proposals(times, all_s, centers[index], truth, full, offset),
                           all=summary(d, e), visit=summary(d[revisit], e[revisit]), other=summary(d[~revisit], e[~revisit]),
                           visit_n=int(revisit.sum()), visit_hit=int((found & revisit).sum()), changed=int(delta.sum()),
                           route_n=int(rev_full.sum()), route_hit=int((hits_full & rev_full).sum()), route_queries=len(all_s))
                report["results"][name] = row
                errors[name] = e
                print(name, round(row["visit"]["hit"], 4), row["route_hit"], flush=True)
    # 以主种子、无额外扰动的共同支持集比较点面误差，其他干预保留各自的覆盖和残差。
    common = [k for k in errors if "17_" in k and k.endswith("_0.0")]
    valid = np.isfinite(np.stack([errors[k] for k in common])).all(axis=0)
    report["common_n"] = int(valid.sum())
    for k in common:
        report["results"][k]["common_mm"] = float(np.sqrt(np.mean(errors[k][valid]**2))*1000)
    np.savez_compressed(output/"plane_errors.npz", **errors)
    (output/"scores.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
