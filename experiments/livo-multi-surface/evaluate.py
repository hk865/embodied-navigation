"""逐窗评价同格多面，保存聚合量，不写地图。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from embodied_navigation.localization_mapping.probability_map.batch import Scans
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect
from embodied_navigation.localization_mapping.probability_map.layers import (
    associate, layered_planes, limit_faces, translation_step,
)
from embodied_navigation.localization_mapping.probability_map.probability import depth_scores


MODES = ("residual", "first")


def recovery(planes, scans, i):
    # 每帧取等序子集，同一估计轨迹叠加三个方向的正负扰动。
    shift = .05 * np.vstack((np.eye(3), -np.eye(3)))
    sel = scans.span(i, i+1)
    origin, unit, z = scans.rays(slice(sel.start, sel.stop, 4))
    result = {k: [] for k in MODES}
    for dx in shift:
        hits = intersect(planes, origin+dx, unit)
        for mode in MODES:
            selected, _ = associate(planes, hits, unit, z, mode)
            correction, ratio = translation_step(planes, hits, selected, origin + dx + unit*z[:, None])
            err = None if correction is None else float(np.linalg.norm(correction+dx))
            result[mode].append((err, ratio))
    return result


def evaluate(planes, scans, start, baseline):
    frames = []
    for i in range(start+10, start+30):
        a = scans.span(i, i+1)
        origin, unit, z = scans.rays(a)
        tick = perf_counter()
        hits = intersect(planes, origin, unit)
        ms = 1000*(perf_counter()-tick)
        ray, first = np.unique(hits.ray, return_index=True)
        predicted = np.full_like(z, np.nan)
        predicted[ray] = hits.depth[first]
        ref = baseline.setdefault(i, predicted)
        common = np.isfinite(ref) & np.isfinite(predicted)
        row = dict(frame=i, layers=len(hits), trace_ms=ms, **depth_scores(predicted, z),
                   common=int(common.sum()), abs_sum=float(abs(predicted[common]-z[common]).sum()),
                   ref_sum=float(abs(ref[common]-z[common]).sum()),
                   gained=int(((abs(predicted-z) <= .10) & ~(abs(ref-z) <= .10)).sum()),
                   lost=int(((abs(ref-z) <= .10) & ~(abs(predicted-z) <= .10)).sum()))
        for mode in MODES:
            tick = perf_counter()
            sel, ambiguous = associate(planes, hits, unit, z, mode)
            row[mode] = dict(count=len(sel), ambiguous=ambiguous, ms=1000*(perf_counter()-tick))
        row["perturb"] = recovery(planes, scans, i)
        frames.append(row)
    return frames


def compare(scans, start):
    data = scans.xyz[scans.span(start, start+10)]
    origins = np.repeat(np.arange(10), np.diff(scans.offsets[start:start+11]))
    tick = perf_counter()
    single = fit_planes(data)
    t1 = perf_counter()
    multi, splits = layered_planes(data, origins)
    t2 = perf_counter()
    limited = limit_faces(multi, len(single))
    assert len(limited) == len(single)
    assert not np.any((single.assignment >= 0) & (multi.assignment < 0))
    baseline = {}
    for name, p, ms in (("single", single, t1-tick), ("multi", multi, t2-t1),
                        ("limited", limited, perf_counter()-t1)):
        result = evaluate(p, scans, start, baseline)
        yield dict(sequence=scans.name, window=start//30, arm=name, faces=len(p),
                   splits_before_limit=splits if name != "single" else 0,
                   fit_ms=1000*ms, points=len(data), deferred=int((p.assignment < 0).sum()), rows=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    for p in sorted(args.inputs.glob("*.npz")):
        scans = Scans.load(p)
        for start in (0, 30, 60):
            for row in compare(scans, start):
                print(json.dumps(row, allow_nan=False), flush=True)
