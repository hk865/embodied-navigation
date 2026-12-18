"""对实际撤销事件逐项检查独立光束及后续主雷达，禁止把未测量算作正确。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from .analysis import window_summary
from .holdout import data_path, load_scoring
from .records import OFFSETS, Replay, fingerprint, nearest
from .study import write_csv
from .visibility import FREE, HIT, ScanIndex, conservative, consensus, finite_surface


def event_planes(records):
    """事件缺少叶盒中心，以中心所属格近似，还原后与已发布快照交叉核对。"""
    planes = np.zeros((len(records), 12))
    planes[:, :6] = np.column_stack([records[k] for k in ("x", "y", "z", "nx", "ny", "nz")])
    planes[:, 9:11] = np.column_stack((records["half"], records["radius"]))
    step = planes[:, 9:10]*2
    planes[:, 6:9] = (np.floor(planes[:, :3]/step)+.5)*step
    return planes


def check_boxes(replay, planes, times):
    """用上一张树中的几何指纹核对还原叶格。期间已变化的面无法核对。"""
    previous = np.searchsorted(replay.maps.time, times, side="left")-1
    matched = np.full(len(times), -1, dtype="i1")
    for k in np.unique(previous[previous >= 0]):
        leaves = replay.maps[k]
        which = np.flatnonzero(previous == k)
        columns = [0, 1, 2, 3, 4, 5, 9, 10]
        keys = fingerprint(leaves[:, columns]).tolist()
        poses = dict(zip(keys, leaves[:, 6:9]))
        for i, key in zip(which, fingerprint(planes[which][:, columns].astype("<f4")).tolist()):
            if key in poses:
                matched[i] = np.array_equal(poses[key], planes[i, 6:9])
    return matched


def project(planes, z, origins, rays):
    """直接检查逐束时间下的有限面首交，无方向邻域筛选。"""
    rows = np.repeat(np.arange(len(planes)), len(z))
    idx = np.tile(np.arange(len(z)), len(planes))
    ok, depth = finite_surface(planes[rows], origins[idx], rays[idx])
    ok &= (depth >= .4) & (depth <= 6.)
    row, col, d = rows[ok], idx[ok], depth[ok]
    diff = z[col]-d
    full = conservative(row, diff, len(planes))
    distance = np.linalg.norm(origins[col]+d[:, None]*rays[col]-planes[row, :3], axis=1)
    core = distance <= 1.5*planes[row, 10]
    return full, conservative(row[core], diff[core], len(planes))


def subsequent(planes, times, source):
    """同一留出扫描只解码一次，限制每批同时配对的叶数。"""
    target = times[:, None]+OFFSETS
    indexes = nearest(source.time, target)
    groups = defaultdict(list)
    valid = np.abs(source.time[indexes]-target) <= .08
    for i, j in zip(*np.nonzero(valid)):
        groups[int(indexes[i, j])].append((i, j))
    primary, inner = np.zeros((2, *target.shape), "u1")
    for scan, pairs in sorted(groups.items()):
        _, z, origins, rays = source.targets(scan)
        if not len(z):
            continue
        for start in range(0, len(pairs), 32):
            rows, slots = np.asarray(pairs[start:start+32]).T
            primary[rows, slots], inner[rows, slots] = project(planes[rows], z, origins, rays)
    return primary, inner, np.where(valid, source.time[indexes], np.nan)


def risk_cases(independent):
    past, future, later = np.split(independent, 3, axis=1)
    return np.flatnonzero((consensus(past) == HIT) &
                          ((consensus(future) == HIT) | (consensus(later) == HIT)))


def event_summary(votes):
    """持续支持为反例风险，缺测及遮挡单列。"""
    past, future, later = np.split(votes, 3, axis=1)
    earlier, next_window, last_window = (consensus(v) for v in (past, future, later))
    repeated = (next_window == HIT) | (last_window == HIT)
    supported = (votes[:, 6:] == HIT).any(axis=1)
    return dict(past=window_summary(past), future=window_summary(future),
                later=window_summary(later), future_hit=int(repeated.sum()),
                future_any_hit=int(supported.sum()), static_risk=int(((earlier == HIT) & repeated).sum()),
                free_both=int(((next_window == FREE) & (last_window == FREE)).sum()),
                future_free=int(((next_window == FREE) | (last_window == FREE)).sum()),
                unknown_all=int((votes[:, 6:] == 0).all(axis=1).sum()))


def audit_events(folder: Path, seq, auxiliary, source_tree, destination):
    path = data_path(auxiliary, seq)
    replay = Replay(folder)
    query, hashes = load_scoring(source_tree)
    laser = query.Laser(path)
    laser.bind(folder, np.loadtxt(folder/"post_vio_odometry.tum", ndmin=2))
    events = folder/"ghost_events.csv"
    history = folder/"ghost.csv"
    records = np.genfromtxt(events, names=True, delimiter=",", ndmin=1)
    counts = np.genfromtxt(history, names=True, delimiter=",", ndmin=1)
    if len(records) != counts["retired"].sum():
        raise ValueError("记录事件数与前端实际退役数不一致")
    planes = event_planes(records)
    times = records["time"]
    matched = check_boxes(replay, planes, times)
    primary, inner, stamps = subsequent(planes, times, laser)
    scan = ScanIndex(replay)
    reused = np.zeros_like(primary)
    for t in np.unique(times):
        which = times == t
        votes, _, _ = scan.evidence(planes[which], t, full=True)
        reused[which] = votes["finite"]
    hashes.update({str(p): sha256_file(p) for p in (path, events, history)})
    report = dict(input=replay.identity(), sha256=hashes, events=len(planes),
                  unique_ids=np.unique(records["id"]).size, checked=int((matched >= 0).sum()),
                  discordant=int((matched == 0).sum()), missing_scans=int(np.isnan(stamps).sum()),
                  independent=event_summary(primary), core=event_summary(inner),
                  shared=event_summary(reused))
    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(destination/"events.npz", records=records, planes=planes,
                        times=stamps, checked=matched, independent=primary, core=inner, shared=reused)
    if len(records):
        rows = [dict(row=i, time_s=t, id=int(records["id"][i]), version=int(records["version"][i]),
                     previous=int(matched[i]), independent="".join(map(str, primary[i])),
                     core="".join(map(str, inner[i])), shared="".join(map(str, reused[i])))
                for i, t in enumerate(times)]
        write_csv(destination/"events.csv", rows)
    atomic_write_json(destination/"summary.json", report, indent=2, ensure_ascii=False, allow_nan=False)
    print(destination, len(records), report["independent"], flush=True)
