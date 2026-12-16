"""固定输入核验地图读写、索引、重访预测和同格多层样本量。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize, packed
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect
from embodied_navigation.localization_mapping.probability_map.probability import depth_scores
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap


def separated(xyz):
    """仅作分支可行性筛查，每格找最大坐标空隙，两侧要独立成面且法向距离可辨。"""
    cell = np.floor(xyz/.5).astype(int)
    order = np.lexsort(cell.T)
    groups = np.split(order, np.flatnonzero((np.diff(cell[order], axis=0) != 0).any(axis=1))+1)
    labels = np.full(len(xyz), -1, dtype=int)
    for group in groups:
        if len(group) < 16:
            continue
        values = np.sort(xyz[group], axis=0)
        gap = np.diff(values, axis=0)[7:len(group)-8]
        if gap.max() < .10:
            continue
        idx, axis = np.unravel_index(gap.argmax(), gap.shape)
        labels[group] = xyz[group, axis] > values[idx+7, axis]
    p = fit_planes(xyz, labels=labels)
    i = np.flatnonzero((np.diff(p.cells, axis=0) == 0).all(axis=1))
    delta = p.center[i+1] - p.center[i]
    cosine = abs((p.normal[i+1]*p.normal[i]).sum(axis=1))
    gap = np.minimum(abs((delta*p.normal[i+1]).sum(axis=1)), abs((delta*p.normal[i]).sum(axis=1)))
    return int(len(i)), int(((cosine > .95) & (gap >= .10)).sum())


def check(scans, start):
    """首十帧建面，其余二十帧全部回波留出。单独验证首帧的逐束导入和反投影。"""
    fit = scans.xyz[scans.span(start, start+10)]
    tick = time.perf_counter()
    planes = fit_planes(fit)
    elapsed = time.perf_counter() - tick
    both, layers = separated(fit)
    origin, direction, depth = scans.rays(scans.span(start+10, start+30))
    tick = time.perf_counter()
    hits = intersect(planes, origin, direction)
    ray_time = time.perf_counter() - tick
    ray, index = np.unique(hits.ray, return_index=True)
    pred = np.full_like(depth, np.nan)
    pred[ray] = hits.depth[index]
    first = scans.span(start, start+1)
    p = fit_planes(scans.xyz[first])
    store = ProbabilityMap()
    edit = store.edit()
    keys = materialize(edit, scans, start, start+1, p)
    view = store.publish(edit).view
    ids, array = packed(view)
    assert tuple(keys) == ids
    np.testing.assert_allclose(array.center, p.center)
    projected = np.asarray([view.project(src) for src in view.observations])
    np.testing.assert_allclose(projected[:, 0], scans.origin[first], atol=1e-8, rtol=0)
    np.testing.assert_allclose(projected[:, 1], scans.xyz[first], atol=1e-8, rtol=0)
    assert len(view.contributions) == (p.assignment >= 0).sum()
    for i, key in enumerate(keys):
        assert key in view.candidates(p.center[i], p.center[i])
        assert view.source_views(key) == (scans.keyframe(start).key,)
    return dict(name=scans.name, window=int(scans.window[start]), fit=len(fit), planes=len(planes),
                allocated=int((planes.assignment >= 0).sum()), split_pairs=both, parallel_pairs=layers,
                indexed=len(keys), reprojected=len(projected), fit_s=elapsed, trace_s=ray_time,
                **depth_scores(pred, depth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    for path in sorted(args.inputs.glob("*.npz")):
        batch = Scans.load(path)
        for i in (0, 30, 60):
            print(json.dumps(check(batch, i)), flush=True)
