"""补充相同几何条件下从参考选择开始完全不依赖灰度的对照。"""

from dataclasses import replace
import numpy as np

from .archive import Sequence, record
from .pairs import decisions, pair_views
from .replay import gather, load_evidence, versions
from .scoring import categories, count, frozen, future
from .support import Visibility


def controls(folder, geometry, images, path):
    name = folder.parent.name
    seq = Sequence(folder, images / name)
    data, pairs, _ = frozen(path)
    geo, times, votes = load_evidence(geometry, name)
    if not all(np.array_equal(geo[k], data[k]) for k in ("frame", "row")):
        raise ValueError("补充对照输入已改变")
    map_times = np.array([t for t, _ in seq.maps])
    known = versions(seq.maps)
    selection = np.zeros_like(data["g"])
    refs = np.zeros_like(selection)
    for f in np.unique(data["frame"]):
        t, cloud = seq.maps[f]
        rows = data["frame"] == f
        planes = cloud[data["row"][rows]]
        views = gather(seq, f, planes, times[rows], votes[rows], known, map_times)
        geometry_views = []
        for i, view in views:
            if not view.past:
                ref = (view.vote == 1) & (view.state == Visibility.HIT)
                geometry_views.append((i, replace(view, reference=ref)))
                refs[rows] |= ref
        # 保持投影配对完全一致，只取几何返回，不读取计算出的光度值。
        matched, _ = pair_views(planes, geometry_views, t)
        result = decisions(data["g"][rows], data["free_count"][rows], times[rows], votes[rows], matched)
        selection[rows] = result["geometry_only"]
    g = data["g"]
    repeated = pairs["repeat"] & (pairs["camera"] == Visibility.HIT)
    contact = decisions(g, data["free_count"], times, votes, dict(pairs, repeat=repeated))
    if not np.array_equal(refs, data["geometric_hit"]):
        raise ValueError("参考的几何支持条件不一致")
    np.savez_compressed(path / "controls.npz", frame=data["frame"], row=data["row"],
                        physical=selection, contact=contact["h"])
    v = future(geometry / "scores" / (name + ".npz"), data)
    near, far = categories(v[:, :12]), categories(v[:, 12:])
    result = {}
    for key, chosen in (("physical", selection & ~g), ("texture_ref", data["geometry_only"] & ~g),
                        ("enhanced", data["strengthen"] & ~g), ("contact", contact["defer"] & g)):
        result[key] = dict(n=int(chosen.sum()), versions=len(np.unique(data["version"][chosen])),
                           frames=len(np.unique(data["frame"][chosen])), near=count(chosen, near),
                           far=count(chosen, far), common=int(sum(chosen & selection)))
    record(path / "controls.json", result)
    return result
