"""同一空间目录先测选帧的几何效果，再用相同请求访问两个字节受限缓存。"""
import json
import sys
import resource
from pathlib import Path
from time import perf_counter
import numpy as np
from embodied_navigation.common.geometry import transform_points
from embodied_navigation.localization_mapping.probability_map.batch import Scans, materialize
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect
from embodied_navigation.localization_mapping.probability_map.keyframe_window import SpatialWindow, FrameCache, UtilityCache, second_view
from embodied_navigation.localization_mapping.probability_map.probability import depth_scores
from embodied_navigation.localization_mapping.probability_map.store import ProbabilityMap


def window(s, i):
    store = ProbabilityMap()
    edit = store.edit()
    materialize(edit, s, i, i+10, fit_planes(s.xyz[s.span(i,i+10)]))
    index = SpatialWindow(store.publish(edit).view)
    ids = {s.keyframe(k).key:k for k in range(i,i+10)}
    anchor = s.keyframe(i+9).key
    positions = {k:s.T_world_body[t,:3,3] for k,t in ids.items()}

    def size(k):
        t = ids[k]
        return int((s.offsets[t+1]-s.offsets[t])*24)

    def fetch(k):
        t = ids[k]
        return (s.xyz[s.span(t,t+1)]-positions[k]) @ s.T_world_body[t,:3,:3]

    arms = ("recent","overlap","complement")
    caches = {(a,b):cls(3*8000*24) for a in arms for b,cls in (("lru",FrameCache),("value",UtilityCache))}
    rows = []
    for j in range(i+10,i+30):
        o, u, z = s.rays(s.span(j,j+1))
        probe = np.arange(len(z)) % 16 == 0
        visible = index.visible(o[probe],u[probe])
        for arm in arms:
            tic = perf_counter()
            keys = (anchor, second_view(index,visible,anchor,positions,arm))
            ms = (perf_counter()-tic)*1000
            row = dict(arm=arm, t=j, pick=ids[keys[-1]]-i, select_ms=ms)
            for policy in ("lru","value"):
                c = caches[arm,policy]
                loads, cold = c.loads, c.reloads
                tic = perf_counter()
                batch = c.activate(keys,size,fetch)
                elapsed = (perf_counter()-tic)*1000
                assert c.size <= c.limit
                row[policy] = [c.loads-loads, c.reloads-cold, c.size, elapsed]
                if policy == "lru":
                    bodies = batch
                else:
                    assert all(np.array_equal(x,y) for x,y in zip(bodies,batch))
            xyz = np.vstack([transform_points(s.T_world_body[ids[k]],p) for k,p in zip(keys,bodies)])
            planes = fit_planes(xyz)
            h = intersect(planes, o[~probe], u[~probe])
            pred = np.full_like(z[~probe], np.inf)
            np.minimum.at(pred, h.ray, h.depth)
            rows.append(dict(**row,**depth_scores(pred,z[~probe])))
    return dict(seq=s.name, start=i, rows=rows)


if __name__ == "__main__":
    inp, out = map(Path,sys.argv[1:])
    result = []
    for seq in ("Dynamic01","Dynamic03","Corridor02"):
        s = Scans.load(inp/(seq+".npz"))
        for i in (0,30,60):
            result.append(window(s,i))
            print(seq,i,flush=True)
    (out/"result.json").write_text(json.dumps(dict(windows=result, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
