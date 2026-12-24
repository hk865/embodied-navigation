"""按冻结地图汇总视角、图块、直接辐射和视差证据，不使用几何或语义评分参考。"""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from layer_parallax import Sweep
from observations import Training
from surface_graph import Charts, sums
from surface_mesh import FirstReturn, load
from visits import prior_files, MAPS


def brightness(probe, step=4):
    """先按视次聚合，避免某一帧的贴脸大像素区域淹没其他观察方向。"""
    size = len(probe.graph.sheet)
    rays = probe.rig.rays(step)
    groups = []
    for i, pose in enumerate(probe.poses):
        gray = probe.load(i).gray[::step, ::step].ravel()
        z, face, _ = probe.bvh.cast(pose, rays)
        take = (face >= 0) & (z > .25)
        ids = probe.graph.tile[face[take]]
        intensity = gray[take].astype(np.float32)
        cells, inv, count = np.unique(ids, return_inverse=True, return_counts=True)
        valid = count >= 3
        avg = sums(inv, intensity, len(cells))/count
        rms = np.sqrt(sums(inv, (intensity-avg[inv])**2, len(cells))/count)
        groups.append(np.c_[cells, avg, rms][valid])
    identity, values, rms = np.vstack(groups).T
    ids = identity.astype(np.int32)
    count = np.bincount(ids, minlength=size)
    hist = np.bincount(ids*256+np.rint(values).astype(np.int32), minlength=size*256).reshape(-1, 256)
    cdf = hist.cumsum(1)
    def quantile(q):
        return np.where(count, (cdf >= q*count[:, None]).argmax(1), -1).astype(np.int16)

    return dict(observed=count, low=quantile(.1), median=quantile(.5), high=quantile(.9),
                contrast=sums(ids, rms, size)/np.maximum(1, count))


def collect(source, run, name):
    """收集冻结地图的可见视角、纹理图块和视差观测。"""
    root, _ = prior_files(source, name)
    aggregate(root, run/"models"/name, name)


def concatenate_tracks(parts):
    """没有足够视差或纹理时保留空列，仍能交付纯几何面片与拒判结果。"""
    if parts:
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    fields = dict(tile=np.int32, frame=np.int32, votes=np.uint8, checked=bool, fixed=bool, far=bool, reflected=bool)
    for key in ("corner", "contrast", "baseline", "front", "ratio", "mirror", "score", "mirror_score", "fixed_score"):
        fields[key] = np.float32
    return dict(uv=np.empty((0, 2), np.float32), x=np.empty((0, 3), np.float32), peers=np.empty((0, 4), np.int32),
                **{k: np.empty(0, dtype) for k, dtype in fields.items()})


def aggregate(root, folder, name):
    """按物理面片汇总跨视角视觉证据。"""
    cv2.setNumThreads(1)
    train = Training.open(root)
    with np.load(folder/"support.npz") as raw:
        graph = Charts(**{k: raw[k] for k in Charts.__annotations__})
    bvh = FirstReturn(load(folder/"physical.npz"))
    probe = Sweep(train, train.poses(root/"photo.json"), bvh, graph)
    start = perf_counter()
    cards = brightness(probe)
    np.savez_compressed(folder/"light.npz", **cards)
    pile = []
    for i in range(len(train.keys)):
        d = probe.probe(i)
        if d is not None:
            pile.append(d)
        if i % 75 == 0:
            print(name, i, int(perf_counter()-start), flush=True)
    table = concatenate_tracks(pile)
    np.savez_compressed(folder/"tracks.npz", **table)
    counts = {k: int(table[k].sum()) for k in ("checked", "fixed", "far", "reflected")}
    report = dict(name=name, input=sha256_file(folder/"physical.npz"),
                  exposure=sha256_file(root/"photo.json"), tracks=sha256_file(folder/"tracks.npz"),
                  radiance=sha256_file(folder/"light.npz"), observed=int((cards["observed"] > 0).sum()),
                  hosts=len(pile), attempts=len(table["tile"]), **counts)
    atomic_write_json(folder/"visual.json", report, indent=2)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("name", choices=MAPS)
    collect(**vars(parser.parse_args()))
