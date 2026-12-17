"""对归档的观测和短窗做来源核对，验证局部修订的一致性。"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, refit_plane
from embodied_navigation.localization_mapping.probability_map.revision import RevisionStore, audit_event


def lineage(source):
    def rows(table):
        with (source/(table+".csv")).open() as stream:
            return list(csv.DictReader(stream))

    sizes = np.array([int(row["count"]) for row in rows("map_digest")])
    offsets = np.r_[0, sizes.cumsum()]
    matches = np.memmap(source/"lidar_rows.bin", mode="r", dtype="<f8").reshape(-1, 12)
    hit = np.zeros(offsets[-1], bool)
    hit[offsets[matches[:, 0].astype(int)-1]+matches[:, 1].astype(int)] = True
    if hit.sum() != len(matches):
        raise ValueError("存在重复末轮匹配行")
    points = {int(v["point"]): (int(v["lidar_frame"]), int(v["pv_row"])) for v in rows("visual_sources")}
    selected = {(int(d["frame"]), int(d["solver_row"])): int(d["point"])
                for d in rows("visual_candidates") if int(d["solver_row"]) >= 0}
    used, calls = set(), Counter()
    for solve in rows("visual_uses"):
        if solve["valid"] == "0" or solve["rolled_back"] == "1":
            continue
        frame = int(solve["frame"])
        for index, ch in enumerate(solve["solver_mask"][1:]):
            if ch == "1":
                used.add((frame, selected[frame, index]))
                calls[frame] += 1
    for v in rows("visual_digest"):
        if calls[int(v["frame"])] != int(v["retained_uses"]):
            raise ValueError("未回退调用次数与摘要不匹配")
    used_points = {p for _, p in used}
    matched = {p for p, (f, i) in points.items() if hit[offsets[f-1]+i]}
    groups = {}
    for name, ids in (("final_match", matched), ("no_final_match", points.keys()-matched)):
        groups[name] = dict(created=len(ids), used=len(ids & used_points),
                            point_frames=sum(p in ids for _, p in used))
    return dict(writes=int(len(hit)), no_final_match=int((~hit).sum()), groups=groups,
                retained_calls=sum(calls.values()), point_frames=len(used))


def revise(path):
    scans = Scans.load(path)
    sel = scans.span(0, 4)
    planes = fit_planes(scans.xyz[sel])
    store = RevisionStore()
    base = store.revise(store.read(), lambda e: materialize(e, scans, 0, 4, planes))
    world = np.eye(4)
    world[1, 3] = .001
    aligned = store.align(base, world)
    if aligned.local is not base.local:
        raise AssertionError("共同平移改变局部图")
    source = scans.keyframe(1).key
    pose = world @ scans.T_world_body[1]
    t = time.perf_counter()
    try:
        commit = store.revise(aligned, lambda e: e.revise(source, pose))
    except ValueError as err:
        if "位姿修订导致平面不再成立" not in str(err):
            raise
        commit = None
    elapsed = (time.perf_counter()-t)*1000
    if (commit is None and store.read() is not aligned) or (commit is not None and store.read() is not commit):
        raise AssertionError("发布和实际快照不一致")

    # 旁路使用原始世界点和固定分组，避免从待核对的新几何反推参照。
    shifted = scans.xyz[sel].copy()
    shifted[scans.span(1, 2), 1] += .001
    ids = np.flatnonzero(planes.assignment >= 0)
    ids = ids[np.argsort(planes.assignment[ids], kind="stable")]
    grouped = np.split(ids, np.cumsum(np.bincount(planes.assignment[ids]))[:-1])
    bad, worst = [], 0.
    affected = set(aligned.local.by_frame.get(source, ()))
    if commit and set(commit.changed) != affected:
        raise AssertionError("修订范围与固定来源不一致")
    for key in aligned.local.supports:
        rebuilt = refit_plane(shifted[grouped[key.surface]])
        if not len(rebuilt):
            bad.append(key.surface)
            continue
        if commit is not None:
            ref = rebuilt.normal[0]
            actual = commit.local.supports[key].geometry
            normal = np.asarray(actual.normal)
            worst = max(worst, np.linalg.norm(actual.center-rebuilt.center[0]),
                        min(np.linalg.norm(normal-ref), np.linalg.norm(normal+ref)))
    if bool(bad) != (commit is None) or worst > 1e-8:
        raise AssertionError((bad, worst))
    return audit_event(scans.name, "local", source[1], path.name, aligned.local.epoch,
                       store.read().local.epoch, changed=0 if commit is None else len(commit.changed),
                       attempted=len(affected), supports=len(planes), invalid=bad,
                       max_error=None if commit is None else float(worst), elapsed_ms=elapsed)


if __name__ == "__main__":
    runs = Path(sys.argv[1])
    src = runs/"livo-map-belief/20261217-foundation/inputs"
    print(json.dumps(dict(lineage=lineage(runs/"livo-value-evidence/20261217-causal/detail"),
                          revisions=[revise(src/(s+".npz")) for s in ("Dynamic01","Dynamic03","Corridor02")]),
                     indent=2))
