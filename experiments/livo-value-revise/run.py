"""从实测来源复核历史修订，并在真实末轮行上做可控污染实验。"""
import json
from pathlib import Path
from time import perf_counter
import sys
import resource
import numpy as np
from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize, packed
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap
from embodied_navigation.localization_mapping.probability_map.keyframe_window import SpatialWindow
from embodied_navigation.localization_mapping.probability_map.local_revision import prepare, withdraw
from embodied_navigation.common.runtime_io import sha256_file


def check(scans, start):
    store = ProbabilityMap()
    edit = store.edit()
    planes = fit_planes(scans.xyz[scans.span(start, start+10)])
    materialize(edit, scans, start, start+10, planes)
    view = store.publish(edit).view
    first = scans.keyframe(start).key
    moved = np.reshape(view.frames[first].world_body, (4, 4)).copy()
    moved[0, 3] += .001
    rays = []
    for i in range(start+10, start+30):
        o, d, _ = scans.rays(scans.span(i, i+1))
        rays.append((o[::16], d[::16]))
    result = dict(seq=scans.name, window=int(start//30), original=len(planes))
    for arm in ("strict","hold","local","all"):
        branch = ProbabilityMap()
        branch.view = view
        window = SpatialWindow(view)
        old = window.export(set(view.supports), [first])[0]
        tic = perf_counter()
        edit = branch.edit()
        edit.revise(first, moved)
        held = {} if arm == "strict" else prepare(edit, arm != "hold", arm == "all")
        try:
            change = branch.publish(edit)
        except ValueError as error:
            if arm != "strict" or "平面不再成立" not in str(error):
                raise
            assert branch.view is view and old.current(view)
            result[arm] = dict(rejected=True, ms=(perf_counter()-tic)*1000)
            continue
        new = change.view
        assert old.current(view) and not old.current(new)
        window.advance(view, change)
        elapsed = (perf_counter()-tic)*1000
        assert set(new.observations) == set(view.observations)
        assert len(view.contributions)-len(new.contributions) == sum(len(v[1]) for v in held.values())
        if arm == "local":
            ref = window
            packed_ref = packed(new, sorted(new.supports))[1]
        if arm == "all":
            fresh = SpatialWindow(new)
            full = packed(new, sorted(new.supports))[1]
            assert set(ref.links) == set(fresh.links) and ref.cells == fresh.cells
            assert all(ref.links[k][:2] == fresh.links[k][:2] for k in ref.links)
            for field in ("center","normal","half"):
                np.testing.assert_allclose(getattr(full, field), getattr(packed_ref, field), atol=1.e-9, rtol=0)
            for o, d in rays:
                assert ref.visible(o,d) == fresh.visible(o,d)
            result["verified"] = len(rays)
        result[arm] = dict(rejected=False, ms=elapsed, changed=len(change.changed), live=len(new.supports),
                           held={k.surface:len(v[1]) for k,v in held.items()})
    return result


def factors(path):
    rows = np.fromfile(path, dtype="<f8").reshape(-1,12)
    result = {}
    groups = np.split(rows, 1+np.flatnonzero(np.diff(rows[:,0])))
    for shift in (0.,.05):
        differences, errors, sizes = [], [], []
        for frame in groups:
            ids, counts = np.unique(frame[:,2],return_counts=True)
            bad = frame[:,2] == ids[counts.argmax()]
            raw, adjusted, target = withdraw(frame, bad, shift)
            sizes.append(int(bad.sum()))
            differences.append(np.linalg.norm((raw-target)[3:])*1000)
            errors.append(np.max(abs(adjusted-target)))
        result[str(shift)] = dict(n=len(groups), sizes=np.quantile(sizes,[.5,.95]).tolist(),
                                  uncorrected_mm=np.quantile(differences,[.5,.95]).tolist(),
                                  max_error=float(max(errors)))
    return result


if __name__ == "__main__":
    inp, path, out = map(Path,sys.argv[1:])
    runs = []
    for seq in ("Dynamic03","Dynamic01","Corridor02"):
        scans = Scans.load(inp/(seq+".npz"))
        for start in (60,0,30):
            runs.append(check(scans, start))
            print(runs[-1],flush=True)
    stats = dict(windows=runs, factors=factors(path), rows_sha=sha256_file(path),
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"result.json").write_text(json.dumps(stats, indent=2))
