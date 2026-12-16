"""固定首发姿态上的支撑检索、测量导出和修订对照。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from embodied_navigation.common.geometry import transform_points
from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect
from embodied_navigation.localization_mapping.probability_map.keyframe_window import SpatialWindow, FrameCache
from embodied_navigation.localization_mapping.probability_map.probability import depth_scores
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap

ARMS = ("recent", "distance", "visible", "visible_recent")
LIMIT = 4*8000*3*8


def query(scans, i):
    origin, direction, depth = scans.rays(scans.span(i, i+1))
    mask = np.arange(len(depth)) % 16 == 0
    return (origin[mask], direction[mask]), (origin[~mask], direction[~mask], depth[~mask])


def measure(index, picked, cache, provider, held):
    signs, fetch = provider
    bodies = cache.activate(picked, signs, fetch)
    xyz = np.vstack([transform_points(np.reshape(index.view.frames[k].world_body, (4, 4)), local)
                     for k, local in zip(picked, bodies)])
    planes = fit_planes(xyz)
    origin, dirs, depth = held
    hits = intersect(planes, origin, dirs)
    pred = np.full_like(depth, np.inf)
    np.minimum.at(pred, hits.ray, hits.depth)
    return depth_scores(pred, depth)


def verify_revision(store, index, probes, example, all_frames):
    before = store.view
    edit = store.edit()
    keys = tuple(before.frames)
    for key in (keys if all_frames else keys[:1]):
        T = np.reshape(before.frames[key].world_body, (4, 4)).copy()
        T[0, 3] += .55 if all_frames else .001
        edit.revise(key, T)
    start = perf_counter()
    try:
        change = store.publish(edit)
    except ValueError as exc:
        if all_frames or "平面不再成立" not in str(exc):
            raise
        return {"rejected": True, "reason": str(exc)}
    published = perf_counter()
    index.advance(before, change)
    updated = perf_counter()
    rebuilt = SpatialWindow(change.view)
    elapsed = perf_counter()
    assert rebuilt.cells == index.cells and rebuilt.links == index.links
    assert not example.current(change.view)
    total = 0
    for rays in probes:
        a, b = index.visible(*rays), rebuilt.visible(*rays)
        assert a == b and index.select(a, 2) == rebuilt.select(b, 2)
        total += len(a)
    return dict(rejected=False, modified=len(change.changed), visible=total,
                publish_ms=1000*(published-start), refresh_ms=1000*(updated-published),
                full_ms=1000*(elapsed-updated), checked=len(probes))


def run(scans, start):
    store = ProbabilityMap()
    edit = store.edit()
    planes = fit_planes(scans.xyz[scans.span(start, start+10)])
    materialize(edit, scans, start, start+10, planes)
    view = store.publish(edit).view
    index = SpatialWindow(view)
    order = tuple(reversed(tuple(view.frames)))
    ids = {scans.keyframe(i).key: i for i in range(start, start+10)}
    positions = {k: np.reshape(v.world_body, (4, 4))[:3, 3] for k, v in view.frames.items()}
    caches = {a: FrameCache(LIMIT) for a in ARMS}

    def byte_count(k):
        i = ids[k]
        return int(scans.offsets[i+1]-scans.offsets[i])*24

    def fetch(k):
        i = ids[k]
        T = scans.T_world_body[i]
        return (scans.xyz[scans.span(i, i+1)]-T[:3, 3]) @ T[:3, :3]

    rows, probes, sample = [], [], None
    for i in range(start+10, start+30):
        rays, held = query(scans, i)
        probes.append(rays)
        center = scans.T_world_body[i, :3, 3]
        for arm in ARMS:
            tic = perf_counter()
            if arm == "recent":
                chosen = order[:2]
            elif arm == "distance":
                chosen = tuple(sorted(order, key=lambda k: np.linalg.norm(positions[k]-center))[:2])
            else:
                visible = index.visible(*rays)
                chosen = index.select(visible, 2, order[:4] if arm == "visible_recent" else order)
            latency = (perf_counter()-tic)*1000
            score = measure(index, chosen, caches[arm], (byte_count, fetch), held)
            rows.append(dict(query=i-start, arm=arm, ids=[ids[k]-start for k in chosen],
                             ms=latency, **score))
            if arm == "visible" and sample is None:
                records = index.export(visible, chosen)
                assert records and all(r.current(view) for r in records)
                sample = records[0]
                obs = sample.observation
                frame = ids[obs.key.frame]
                sel = scans.span(frame, frame+1)
                j = sel.start + int(np.flatnonzero(scans.sample[sel] == obs.key.sample)[0])
                np.testing.assert_allclose(view.project(obs.key)[1], scans.xyz[j], rtol=0, atol=1e-8)
                assert obs.time_ns == scans.time_ns[j]
                proposal = dict(frame=int(obs.key.frame[1]), sample=obs.key.sample, time_ns=obs.time_ns,
                                local=obs.endpoint, model=obs.model, surface=sample.read.key.surface,
                                generation=sample.read.key.generation, revision=sample.read.revision,
                                pose_revision=sample.frame.revision, clock=sample.frame.clock,
                                calibration=sample.frame.calibration, epoch=sample.read.epoch,
                                submitted=False, rows=len(records))
    updates = [verify_revision(store, index, probes, sample, flag) for flag in (False, True)]
    return dict(name=scans.name, window=int(scans.window[start]), supports=len(planes), rows=rows,
                archive=sum(map(byte_count, ids)), updates=updates, example=proposal,
                caches={k: dict(loads=v.loads, reloads=v.reloads, peak=v.peak) for k, v in caches.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    for p in sorted(args.inputs.glob("*.npz")):
        scans = Scans.load(p)
        for i in (0, 30, 60):
            print(json.dumps(run(scans, i), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
