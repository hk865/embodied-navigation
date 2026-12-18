"""在各自快照处对齐两个估计世界，分解历史地图和一秒局部运动贡献。"""
from pathlib import Path

import numpy as np

from .map_query import predict
from .metrics import poses
from .validation import load_view


def relative_world(owner, query, times):
    """地图在 owner 系，原始查询轨迹在 query 系。变换整条光束含发射光心。"""
    ok_a, a, ra = poses(owner, times, True)
    ok_b, b, rb = poses(query, times, True)
    if not np.all(ok_a & ok_b):
        raise ValueError("trajectory gap at map snapshot")
    r = ra @ rb.transpose(0, 2, 1)
    return r, a-np.einsum("ijk,ik->ij", r, b)


def transfer(owner, query, reference, source, render, dst):
    """一张快照共享一个变换，仍保留发射时刻及外参导致的光心差异。"""
    with np.load(reference) as f:
        frames, offsets = f["frames"], f["offsets"]
    traces = [np.loadtxt(p/"post_vio_odometry.tum") for p in (owner, query)]
    matrices, shifts = relative_world(*traces, frames[:, 0])
    i = 0

    def cast(planes, width, origins, rays):
        nonlocal i
        if len(planes) != frames[i, 3] or len(rays) != offsets[i+1]-offsets[i]:
            raise ValueError(f"wrong map or ray count at {i}")
        r, p = matrices[i], shifts[i]
        i += 1
        if owner == query:
            return render(planes, width, origins, rays)
        return render(planes, width, origins @ r.T+p, rays @ r.T)

    predict(owner, source, cast, 1., dst, query)
    with np.load(dst) as swapped:
        np.testing.assert_array_equal(swapped["frames"], frames)
        if owner == query:
            with np.load(reference) as native:
                for key in native:
                    np.testing.assert_array_equal(swapped[key], native[key])


def split(values):
    """对 AA、AB、BA、BB 的平均边际变化做对称分摊，交互另列。"""
    a, ab, ba, b = values
    geometry = .5*((ba-a)+(b-ab))
    motion = .5*((ab-a)+(b-ba))
    np.testing.assert_allclose(geometry+motion, b-a, rtol=1e-10, atol=1e-9)
    return dict(AA=a, AB=ab, BA=ba, BB=b, net=b-a, geometry=geometry, motion=motion,
                interaction=b-ba-ab+a)


def measure(paths):
    """四种组合只在相同目标上对照，缺测不计作命中。"""
    native, *rest = [load_view(Path(p)) for p in paths]
    for item in rest:
        for key in ("frames", "offsets", "truth", "ids"):
            if not np.array_equal(item[key], native[key]):
                raise ValueError(f"different target {key}")
    errors = np.stack([x["error"] for x in [native, *rest]])
    times = native["frames"][:, 0]
    blocks = ((times-times[0])/10).astype(int)
    for block in [-1, *np.unique(blocks)]:
        ix = np.flatnonzero(blocks == block) if block >= 0 else np.arange(len(times))
        lo, hi = native["offsets"][[ix[0], ix[-1]+1]]
        e = errors[:, lo:hi]
        common = np.isfinite(e).all(axis=0)
        stats = dict(coverage_pp=100*np.isfinite(e).mean(axis=1),
                     hit_pp=100*(e <= .10).mean(axis=1))
        if common.any():
            stats["median_mm"] = 1000*np.median(e[:, common], axis=1).astype(float)
        for key, values in stats.items():
            yield dict(block=block, rays=hi-lo, common=common.sum(), metric=key, **split(values))
