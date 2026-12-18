"""固定取样、历史版本匹配、窗口分离和逐面证据复核。"""

from __future__ import annotations

import numpy as np

from .records import OFFSETS, Replay, fingerprint, nearest
from .visibility import (
    FREE, HIT, STATUS, VOTES, ScanIndex, clusters, consensus,
)


def history(replay, planes, frames, mode):
    """只比较前一时刻和当前时刻，再单独记录将来是否同版。"""
    left, middle, right = frames
    if mode == "continuous":
        before = np.ones(len(planes), bool)
        after = before.copy()
        for k in range(left, middle):
            before &= replay.exists(planes, k)
        for k in range(middle+1, right+1):
            after &= replay.exists(planes, k)
        return before, after
    return replay.exists(planes, left, mode), replay.exists(planes, right, mode)


def decision(planes, before, after, votes):
    """仅过去提议与事后持续矛盾分开产生。"""
    past = consensus(votes[:, :6])
    proposal = before & (past == FREE)
    future = consensus(votes[:, 6:12])
    selected = proposal & after & (future == FREE)
    label, size = clusters(planes[:, :3], selected)
    return dict(historical=before, same=before & after, proposal=proposal, future=future,
                selected=selected, label=label, size=size, votes=votes,
                later=consensus(votes[:, 12:]))


def frame_audit(index, target, sensitivity=False):
    """复核一张快照，保留未通过各阶段的分母及原始行号。"""
    replay = index.replay
    time = replay.maps.time
    frame = int(nearest(time, target))
    if abs(time[frame]-target) > .26:
        raise ValueError(f"回放缺少所需快照 {target}")
    t = time[frame]
    wanted = t+np.array([-3., 0., 3.])
    frames = nearest(time, wanted)
    if np.max(abs(time[frames]-wanted)) > .26:
        raise ValueError(f"三时刻树未对齐 {t}")
    origin = replay.lidar[replay.map_scan[frame]]
    raw = replay.maps[frame]
    if not np.isfinite(raw).all():
        raise ValueError(f"叶几何无效 {t}")
    depth = np.linalg.norm(raw[:, :3]-origin, axis=1)
    row = np.flatnonzero((depth >= 1) & (depth <= 6) & (np.abs(raw[:, 5]) < .8))
    planes = raw[row]
    before, after = history(replay, planes, frames, "exact")
    rays, stamps, origins = index.evidence(planes, t, full=sensitivity)
    meta = dict(target_s=float(target), frame=frame, time_s=float(t), first=int(frames[0]),
                last=int(frames[2]), past_s=float(time[frames[0]]-t), future_s=float(time[frames[2]]-t),
                x=float(origin[0]), y=float(origin[1]), z=float(origin[2]), leaves=len(raw),
                missing=int(np.isnan(stamps).sum()), offset_max_s=float(np.nanmax(abs(stamps-t-OFFSETS))))
    result = dict(frame=np.full(len(row), frame, "i4"), row=row.astype("i4"), planes=planes)
    variants = {}
    if sensitivity:
        rays["imu"] = index.evidence(planes, t, use_imu=True)[0]["primary"]
    for name, votes in rays.items():
        variants[name] = decision(planes, before, after, votes)
    result.update(variants["primary"])
    if sensitivity:
        for mode in ("box", "rounded", "continuous"):
            variants[mode] = decision(planes, *history(replay, planes, frames, mode), rays["primary"])
        result.update(finite_votes=rays["finite"], cone_votes=rays["cone"],
                      finite=variants["finite"]["selected"], cone=variants["cone"]["selected"])
    return meta, result, variants, stamps, origins


def duration(replay, data, times):
    """回查同一版本连续落盘的上下界；中断不解释成删除。"""
    selected = np.flatnonzero(data["selected"])
    seen = {key: [] for key in fingerprint(data["planes"][selected]).tolist()}
    for k in range(len(replay.maps.time)):
        for key in fingerprint(replay.maps[k]).tolist():
            if key in seen:
                seen[key].append(k)
    clock = replay.maps.time
    start, end = np.full((2, len(data["planes"])), -1, "i4")
    left, right = np.zeros((2, len(start)), bool)
    span, residual = np.full((2, len(start)), np.nan)
    for i, key in zip(selected, fingerprint(data["planes"][selected]).tolist()):
        frames = seen[key]
        pos = frames.index(data["frame"][i])
        a = b = pos
        while a > 0 and frames[a] == frames[a-1]+1 and clock[frames[a]]-clock[frames[a-1]] <= 1.26:
            a -= 1
        while b+1 < len(frames) and frames[b+1] == frames[b]+1 and clock[frames[b+1]]-clock[frames[b]] <= 1.26:
            b += 1
        start[i], end[i] = frames[a], frames[b]
        left[i], right[i] = frames[a] == 0, frames[b] == len(clock)-1
        span[i] = clock[end[i]]-clock[start[i]]
        first = times[int(data["frame"][i])][np.flatnonzero(data["votes"][i] == FREE)[0]]
        residual[i] = clock[end[i]]-max(first, clock[start[i]])
    data.update(start=start, end=end, left=left, right=right, span_s=span, retained_s=residual)


def first_occurrence(data, mask, mode="exact"):
    """在序列内按时间取各指纹首次达到条件的记录。"""
    idx = np.flatnonzero(mask)
    _, first = np.unique(fingerprint(data["planes"][idx], mode), return_index=True)
    return idx[first]


def geometry(planes):
    """叶盒体积和截断平面盘面积仅近似几何分量。"""
    side = 2*planes[:, 9].astype(float)
    disk = np.pi*(3*planes[:, 10].astype(float))**2
    return dict(count=len(side), area_m2=float(np.minimum(side**2, disk).sum()),
                volume_m3=float((side**3).sum()))


def window_summary(votes):
    """三票可判、全部非未知、各类状态、逐票分布独立列出。"""
    group = consensus(votes)
    valid = ((votes == HIT) | (votes == FREE)).sum(axis=1) >= 3
    return dict(total=len(votes), informative=int(valid.sum()),
                observed=int(((votes != 0).sum(axis=1) >= 3).sum()),
                any_hit=int((votes == HIT).any(axis=1).sum()),
                **{name: int((group == i).sum()) for i, name in enumerate(STATUS)},
                votes={name: int((votes == i).sum()) for i, name in enumerate(VOTES)})


def headline(d):
    return dict(filtered=len(d["same"]), historical=int(d["historical"].sum()),
                unchanged=int(d["same"].sum()), proposal=int(d["proposal"].sum()),
                selected=int(d["selected"].sum()), clustered=int((d["size"] >= 5).sum()),
                largest=int(d["size"].max(initial=0)), continued=int(
                    (d["selected"] & (d["later"] == FREE)).sum()))


def summarize(data):
    """汇总保留原分母，不把序列重复记录当独立的物理面。"""
    result = headline(data)
    for stage in ("filtered", "historical", "same", "proposal", "selected", "clustered"):
        if stage == "filtered":
            mask = np.ones(len(data["same"]), bool)
        elif stage == "clustered":
            mask = data["size"] >= 5
        else:
            mask = data[stage]
        version = first_occurrence(data, mask)
        box = first_occurrence(data, mask, "box")
        report = dict(records=geometry(data["planes"][mask]),
                      versions=geometry(data["planes"][version]),
                      boxes=geometry(data["planes"][box]))
        if stage in ("proposal", "selected", "clustered"):
            for label, idx in (("records", mask), ("versions", version)):
                for name, start in (("past", 0), ("future", 6), ("later", 12)):
                    report[label][name] = window_summary(data["votes"][idx, start:start+6])
            if stage != "proposal" and "span_s" in data and len(version):
                report["duration"] = {
                    k: np.percentile(data[k][version], [0, 50, 90, 100]).tolist()
                    for k in ("span_s", "retained_s")}
                for k in ("left", "right"):
                    report["duration"][k] = int(data[k][version].sum())
        result[stage+"_detail"] = report
    if "finite" in data:
        mask = data["selected"]
        for mode in ("cone", "finite"):
            d = data[mode+"_votes"][mask]
            result[mode+"_on_primary"] = dict(
                selected=int((mask & data[mode]).sum()),
                past=window_summary(d[:, :6]), future=window_summary(d[:, 6:12]),
                later=window_summary(d[:, 12:]))
    return result


def audit(replay: Replay, targets, sensitivity=False, lifetime=True):
    """返回工作树之外可独立核查的原始索引、投票、汇总和取样元数据。"""
    index = ScanIndex(replay)
    frames, details, compare, stamps, origins = [], [], [], [], []
    for t in targets:
        meta, data, variants, ts, org = frame_audit(index, t, sensitivity)
        frames.append({**meta, **headline(data)})
        details.append(data)
        stamps.append(ts)
        origins.append(org)
        for key, values in variants.items():
            compare.append(dict(frame=meta["frame"], method=key, **headline(values)))
    result = {k: np.concatenate([d[k] for d in details]) for k in details[0]}
    if lifetime:
        duration(replay, result, {m["frame"]: a for m, a in zip(frames, stamps)})
    summary = summarize(result)
    summary["alternatives"] = {}
    for method in sorted({row["method"] for row in compare}):
        subset = [row for row in compare if row["method"] == method]
        summary["alternatives"][method] = {
            k: (max if k == "largest" else sum)(row[k] for row in subset) for k in headline(result)}
    result.update(sample_frame=np.array([m["frame"] for m in frames]),
                  sample_times=np.stack(stamps), sample_origins=np.stack(origins))
    return result, frames, compare, summary
