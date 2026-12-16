"""逐窗核对选帧与后端示例，定位重拟合被拒绝的支撑区。"""
from pathlib import Path
import sys
import json

import numpy as np

from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, refit_plane
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap


def diagnose(scans, start):
    store = ProbabilityMap()
    edit = store.edit()
    planes = fit_planes(scans.xyz[scans.span(start, start+10)])
    materialize(edit, scans, start, start+10, planes)
    view = store.publish(edit).view
    first = scans.keyframe(start).key
    failures = []
    for key in view.by_frame[first]:
        points = np.array([view.project(obs)[1] for obs in view.by_support[key]])
        mask = np.array([obs.frame == first for obs in view.by_support[key]])
        before = refit_plane(points)
        assert len(before)
        points[mask, 0] += .001
        if len(refit_plane(points)):
            continue
        cov = np.cov(points.T, bias=True)
        failures.append(dict(name=scans.name, window=int(scans.window[start]), surface=key.surface,
                             size=len(points), moved=int(mask.sum()),
                             before=np.linalg.eigvalsh(before.scatter[0]).tolist(),
                             after=np.linalg.eigvalsh(cov).tolist()))
    return failures


def verify(scans, window):
    start = 30*window["window"]
    example = window["example"]
    i, = np.flatnonzero(scans.frame == example["frame"])
    scan = scans.span(i, i+1)
    sample, = np.flatnonzero(scans.sample[scan] == example["sample"])
    assert scans.time_ns[scan][sample] == example["time_ns"]
    homogeneous = np.array([*example["local"], 1])
    np.testing.assert_allclose((scans.T_world_body[i] @ homogeneous)[:3],
                               scans.xyz[scan][sample], rtol=0, atol=1e-8)
    for r in window["rows"]:
        assert len(set(r["ids"])) == 2 and min(r["ids"]) >= 0 and max(r["ids"]) < 10
        k = start + r["query"]
        n = scans.offsets[k+1] - scans.offsets[k]
        assert r["valid"] == n - (n+15)//16
        if r["arm"] == "visible_recent":
            assert min(r["ids"]) >= 6
    if window["updates"][0]["rejected"]:
        return diagnose(scans, start)
    return []


if __name__ == "__main__":
    inputs = Path(sys.argv[1])
    entries = list(map(json.loads, Path(sys.argv[2]).read_text().splitlines()))
    assert len(set((w["name"], w["window"]) for w in entries)) == 9
    for sequence in sorted({w["name"] for w in entries}):
        scans = Scans.load(inputs / (sequence+".npz"))
        for item in entries:
            if item["name"] == sequence:
                for row in verify(scans, item):
                    print(json.dumps(row))
