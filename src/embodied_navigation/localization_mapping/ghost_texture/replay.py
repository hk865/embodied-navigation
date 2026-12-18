"""只读核验几何组输出，冻结每个面元的纹理判定与必要观测索引。"""

from __future__ import annotations

from functools import lru_cache
import json
import os
import resource
from time import perf_counter

import numpy as np

from .archive import Sequence, digest, nearest, record
from .pairs import aggregate, decisions, pair_views
from .support import observe_planes, Visibility


def load_evidence(root, sequence):
    """按原始行号联接，拒绝不同抽样版本和越界时戳。"""
    d, hist = [root / name / f"{sequence}.npz" for name in ("decisions", "history")]
    with np.load(d) as data:
        geo = {k: data[k] for k in ("frame", "row", "g", "stamp", "free_count", "hit_count",
                                     "version", "leaf", "area", "volume") if k in data}
    with np.load(hist) as data:
        if not all(np.array_equal(geo[k], data[k]) for k in ("frame", "row")):
            raise ValueError("几何历史和决策未按同一原始索引对齐")
        times, votes = data["times"], data["votes"]
    age = geo["stamp"][:, None] - times
    if (times.shape != (len(geo["frame"]), 24) or votes.shape != times.shape or
            np.any(age < -1e-6) or np.any(age > 6.) or
            np.any(np.diff(times, axis=1) <= 0) or np.any((votes != 0) & ~np.isfinite(times))):
        raise ValueError("历史观测和快照边界不符")
    return geo, times, votes


def view_summary(n, views, times):
    """保存固定 24 箱状态，帧缺失时仍保留相应分母。"""
    state = np.full((n, 24), Visibility.MISSING, np.uint8)
    summary = {k: np.zeros(n, bool) for k in ("geometric_hit", "reference", "recent_target",
                                              "past_reference", "past_version", "past_hit")}
    for _, v in views:
        if v.past:
            summary["past_version"] |= v.version_seen
            summary["past_hit"] |= v.state == Visibility.HIT
            summary["past_reference"] |= v.reference
        else:
            slot = np.nanargmin(np.abs(times - v.obs.stamp))
            state[:, slot] = v.state
            summary["geometric_hit"] |= (v.state == Visibility.HIT) & (v.vote == 1)
            summary["reference"] |= v.reference
            if slot >= 12:
                summary["recent_target"] |= (v.row >= 0) & (v.vote != 3)
    summary.update(state=state, front=np.any(state > Visibility.BEHIND, axis=1),
                   in_image=np.any(state > Visibility.OUTSIDE, axis=1),
                   footprint=np.any(state >= Visibility.OCCLUDED, axis=1))
    return summary


def versions(maps):
    """缓存最近的旧快照，身份使用完整 48 字节浮点记录。"""
    @lru_cache(maxsize=25)
    def fetch(frame):
        return set(maps[frame][1].view("S48").ravel().tolist())

    return fetch


def gather(seq, frame, planes, times, votes, known, map_times):
    cutoff = map_times[frame]
    fingerprints = np.ascontiguousarray(planes).view("S48").ravel().tolist()
    frames = []

    @lru_cache(maxsize=None)
    def same_version(idx):
        if idx < 0:
            return np.zeros(len(planes), bool)
        members = known(idx)
        return np.fromiter((x in members for x in fingerprints), bool, len(planes))

    def add(stamp, vote, past, source):
        if not np.isfinite(stamp):
            return
        index = int(nearest(seq.times, stamp))
        if abs(seq.times[index] - stamp) > 1e-6:
            raise ValueError("几何票不来自该次激光观测")
        obs = seq.observe(index, cutoff)
        if obs is not None:
            view = observe_planes(obs, planes, vote, same_version(source), past)
            frames.append((index, view))

    for k in np.flatnonzero((map_times > cutoff - 24.) & (map_times <= cutoff - 6.)):
        add(map_times[k], np.zeros(len(planes), np.uint8), True, k)
    if not np.array_equal(times, np.broadcast_to(times[0], times.shape), equal_nan=True):
        raise ValueError("同快照各行几何票时轴不同")
    for t, vote in zip(times[0], votes.T):
        k = np.searchsorted(map_times, t + 1e-6, side="right") - 1
        add(t, vote, False, k)
    return frames


def run_frame(seq, frame, geo, times, votes, known, map_times):
    cutoff, cloud = seq.maps[frame]
    if not np.all(np.abs(cutoff - geo["stamp"]) <= 1e-6):
        raise ValueError("决策时刻与地图不符")
    planes = cloud[geo["row"]]
    signature = planes.view("V48").ravel()
    if "version" in geo and not np.array_equal(signature, geo["version"]):
        raise ValueError("面元版本与几何组不符")
    geo.setdefault("version", signature)
    geo.setdefault("leaf", np.ascontiguousarray(planes[:, 6:10]).view("V16").ravel())
    views = gather(seq, frame, planes, times, votes, known, map_times)
    summary = view_summary(len(planes), views, times[0])
    pairs, stats = pair_views(planes, views, cutoff)
    args = (geo["g"], geo["free_count"], times, votes, pairs)
    main = decisions(*args)
    long = decisions(*args, long_history=True)
    result = dict(**geo, **summary, **stats, **main, **{"long_" + k: v for k, v in long.items()})
    if pairs:
        for key in ("ref", "cur"):
            ids = pairs["index"]
            xyz = planes[ids, :3] - seq.origins[pairs[key]]
            pairs[key + "_depth"] = np.einsum("ij,ij->i", xyz, seq.rotation[pairs[key], 2, :])
    return result, pairs


def replay(folder, geometry, images, output):
    """整个流程不打开评分文件，先写入逐行判定和独立可查的成对证据。"""
    start = perf_counter()
    name = folder.parent.name
    out = output / name
    out.mkdir(parents=True, exist_ok=False)
    seq = Sequence(folder, images / name)
    geo, times, votes = load_evidence(geometry, name)
    known = versions(seq.maps)
    map_times = np.array([t for t, _ in seq.maps])
    frames, pairs, intervals = [], [], []
    offset = 0
    for f in np.unique(geo["frame"]):
        begin = perf_counter()
        mask = geo["frame"] == f
        result, obs = run_frame(seq, f, {k: v[mask] for k, v in geo.items()},
                                times[mask], votes[mask], known, map_times)
        frames.append(result)
        if obs:
            obs["index"] += offset
            pairs.append(obs)
        offset += len(result["row"])
        intervals.append(perf_counter() - begin)
    data, observations = aggregate(frames), aggregate(pairs)
    if not all(np.array_equal(geo[k], data[k]) for k in ("frame", "row")):
        raise ValueError("几何帧未按时间顺序输入")
    speed = np.linalg.norm(np.diff(seq.trace[:, 1:4], axis=0), axis=1) / np.diff(seq.times)
    unstable = np.flatnonzero(speed > 10.) + 1
    instability = seq.times[unstable[0]] if len(unstable) else np.inf
    data["stable_window"] = data["stamp"] + 6 < instability
    data["stable_pose"] = data["stamp"] < instability
    # 仅作评分分层。后续位姿和强度分位数均在逐行决策生成完毕后读取。
    data["strength"] = seq.strength[nearest(seq.times, data["stamp"])]
    data["weak"] = data["strength"] <= np.nanpercentile(seq.strength, 25)
    np.savez_compressed(out / "decisions.npz", **data)
    np.savez_compressed(out / "pairs.npz", **observations)
    frozen = ["decisions.npz", "pairs.npz"]
    elapsed = perf_counter() - start
    info = dict(name=name, frames=len(frames), rows=offset, pair_count=len(observations.get("index", [])),
                source_cpu=seq.receipt["cpu"], cpu=sorted(os.sched_getaffinity(0)),
                seconds=elapsed, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frame_ms=(1000 * np.percentile(intervals, [50, 95])).tolist(),
                frame_seconds=intervals, instability_s=instability if len(unstable) else None,
                weak_threshold=float(np.nanpercentile(seq.strength, 25)),
                counts={k: int(x.sum()) for k, x in data.items() if x.dtype == bool},
                files={k: digest(out / k) for k in frozen},
                geometry={k: digest(geometry / k / f"{name}.npz") for k in ("decisions", "history")},
                inputs={k: digest(folder / k) for k in ("receipt.json", "planes.bin", "updates.bin",
                        "camera.yaml", "frontend.yaml", "laser.csv", "aft_mapped_to_init.tum")},
                images=json.loads((images / name / "cache.json").read_text()))
    record(out / "frozen.json", info)
    return info
