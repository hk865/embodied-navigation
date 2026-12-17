"""用独立前段选择分辨率，固定后段所有测试射线与几何查询顺序。"""
import json
import sys
import resource
from pathlib import Path
from time import perf_counter
import numpy as np
from embodied_navigation.localization_mapping.probability_map.batch import Scans
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect
from embodied_navigation.localization_mapping.probability_map.layers import layered_planes, limit_faces, validate_split, associate


def window(s, i):
    p = s.xyz[s.span(i,i+10)]
    frames = np.repeat(np.arange(10), np.diff(s.offsets[i:i+11]))
    single = fit_planes(p)
    fixed, nf = layered_planes(p, frames, gap=.04, views=1)
    gate, ng = layered_planes(p, frames)
    tic = perf_counter()
    value, nv = validate_split(p, single, gate, (s.rays(s.span(j,j+1)) for j in range(i+10,i+15)))
    extra = (perf_counter()-tic)*1000
    maps = dict(single=single, fixed=fixed, gate=gate, value=value,
                capped=limit_faces(gate, len(single)), same=limit_faces(gate,len(value)))
    assert len(gate) >= len(value) >= len(single)
    for name, m in maps.items():
        counts = dict(faces=len(m), deferred=int((m.assignment < 0).sum()), valid=0, cover=0, hits=0,
                      false_front=0, multi=0, ambiguity=0, selected=0, gated=0, p90=[], query_ms=[])
        for j in range(i+15,i+30):
            origin, unit, z = s.rays(s.span(j,j+1))
            tic = perf_counter()
            h = intersect(m, origin, unit)
            counts["query_ms"].append((perf_counter()-tic)*1000)
            rays, idx, n = np.unique(h.ray, return_index=True, return_counts=True)
            err = h.depth[idx]-z[rays]
            counts["valid"] += len(z)
            counts["cover"] += len(err)
            counts["hits"] += int((abs(err) <= .10).sum())
            counts["false_front"] += int((err < -.30).sum())
            counts["multi"] += int((n > 1).sum())
            counts["p90"].append(float(np.percentile(abs(err),90)))
            selected, ambiguous = associate(m,h,unit,z,"residual")
            first, _ = associate(m,h,unit,z,"first")
            counts["ambiguity"] += int(ambiguous)
            counts["selected"] += len(selected)
            counts["gated"] += len(first)
        yield dict(seq=s.name, window=i//30, arm=name, fixed_splits=nf, gate_splits=ng,
                   accepted=nv, select_ms=extra, **counts)


if __name__ == "__main__":
    inp, out = map(Path,sys.argv[1:])
    rows = []
    for seq in ("Dynamic01","Dynamic03","Corridor02"):
        s = Scans.load(inp/(seq+".npz"))
        for i in (0,30,60):
            rows.extend(window(s,i))
            print(seq, i, rows[-1]["accepted"], flush=True)
    (out/"result.json").write_text(json.dumps(dict(rows=rows, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
