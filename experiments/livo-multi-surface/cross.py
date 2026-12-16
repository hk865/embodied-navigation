"""只读加载同一公共基线的三份增量，在相同测量上联合复核。"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from embodied_navigation.localization_mapping import probability_map
from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize, packed
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect
from embodied_navigation.localization_mapping.probability_map.layers import layered_planes
from embodied_navigation.localization_mapping.probability_map.records import Belief, Evidence
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap
from embodied_navigation.common.runtime_io import sha256_file


def plugin(checkout, name):
    """只读取显式提供的实验模块，使用当前检出的同一份公共类型。"""
    path = checkout / "src/embodied_navigation/localization_mapping/probability_map" / (name+".py")
    spec = importlib.util.spec_from_file_location(probability_map.__name__+"."+name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, sha256_file(path)


def chain(scans, planes, window, revisit):
    store = ProbabilityMap()
    edit = store.edit()
    prior = Belief(revisit.PRIOR, model="continuous")
    keys = materialize(edit, scans, 0, 10, planes, prior)
    view = store.publish(edit).view
    ids, p = packed(view)
    assert tuple(keys) == ids
    origin, direction, z = scans.rays(scans.span(10, 11))
    samples = scans.sample[scans.span(10, 11)]
    estimator = revisit.Revisit(p)
    before = estimator.continuous.copy()
    forecast = estimator.predict(int(scans.frame[10]), samples, origin, direction)
    result = estimator.observe(forecast, z)
    llr = estimator.continuous - before
    edit = store.edit()
    kf = scans.keyframe(10)
    edit.frame(kf)
    obs = list(scans.observations(10))
    for item in obs:
        edit.observe(item)
    valid = np.isfinite(result.label)
    hits = intersect(p, origin, direction)
    _, first = np.unique(hits.ray, return_index=True)
    for i in np.unique(forecast.target[valid]):
        mask = valid & (forecast.target == i)
        src = tuple(obs[j].key for j in forecast.ray[mask])
        outcome = "hit" if np.mean(result.label[mask]) >= .5 else "pass"
        edit.evidence(Evidence(view.read(ids[i]), "packet", src, True, outcome,
                               tuple(hits.uv[first[mask]].mean(axis=0)), llr[i]))
    view = store.publish(edit).view
    posterior = [view.belief(k).existence for k in keys]
    np.testing.assert_allclose(posterior, expit(estimator.continuous), rtol=1.e-12)
    assert len(view.events) == result.groups > 0

    spatial = window.SpatialWindow(view)
    visible = spatial.visible(origin, direction)
    selected = spatial.select(visible, 2, pool=tuple(k for k in view.frames if k != kf.key))
    rows = spatial.export(visible, selected)
    assert rows and all(row.current(view) for row in rows)
    shift = np.array([.5, 0., 0.])
    edit = store.edit()
    for k, frame in view.frames.items():
        T = np.reshape(frame.world_body, (4, 4)).copy()
        T[:3, 3] += shift
        edit.revise(k, T)
    change = store.publish(edit)
    spatial.advance(view, change)
    fresh = window.SpatialWindow(change.view)
    updated = spatial.visible(origin+shift, direction)
    assert updated == fresh.visible(origin+shift, direction)
    assert spatial.cells == fresh.cells and spatial.links == fresh.links
    assert not any(row.current(change.view) for row in rows)
    assert len(change.invalidated) == result.groups and not change.view.events
    return dict(planes=len(p), posterior_groups=result.groups, rows=len(rows), invalidated=len(change.invalidated),
                visible=len(visible), revised=len(updated), changed_visible=len(updated ^ visible),
                ready_after_move=len(spatial.export(updated, selected)))


def cross(scans, start, module, window, revisit):
    selection = scans.span(start, start+10)
    points = scans.xyz[selection]
    packets = np.repeat(scans.frame[start:start+10], np.diff(scans.offsets[start:start+11]))
    layered, _ = layered_planes(points, packets)
    mid = scans.span(start+10, start+20)
    end = scans.span(start+20, start+30)
    assert scans.time_ns[selection].max() < scans.time_ns[mid].min()
    assert scans.time_ns[mid].max() < scans.time_ns[end].min()
    packet = np.repeat(scans.frame[start+10:start+20], np.diff(scans.offsets[start+10:start+21]))
    origin, unit, z = scans.rays(mid)
    org, direction, truth = scans.rays(end)
    result = dict(sequence=scans.name, window=start//30, targets=len(truth))
    if start == 0:
        result["chain"] = chain(scans, layered, window, revisit)
    reference = None
    for mode, p in (("single", fit_planes(points)), ("multi", layered)):
        evidence = module.diagnose(p, intersect(p, origin, unit), unit, z, packet)
        pred = module.predict(p, intersect(p, org, direction), len(truth), evidence)
        assert np.array_equal(np.isfinite(pred["base"]), np.isfinite(pred["backed"]))
        for method in ("base", "backed"):
            depth = pred[method]
            hit = np.abs(depth-truth) <= .1
            if reference is None:
                reference = hit
            result[mode+"_"+method] = dict(hits=int(hit.sum()), predicted=int(np.isfinite(depth).sum()),
                                          lost=int((reference & ~hit).sum()), gained=int((hit & ~reference).sum()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("inputs", "support", "keyframes", "association"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    fp, a = plugin(args.support, "footprint")
    win, b = plugin(args.keyframes, "keyframe_window")
    rev, c = plugin(args.association, "revisit")
    scores = []
    for path in sorted(args.inputs.glob("*.npz")):
        batch = Scans.load(path)
        scores.extend(cross(batch, start, fp, win, rev) for start in (0, 30, 60))
    print(json.dumps(dict(modules=[a, b, c], scores=scores), indent=2))
