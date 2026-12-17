"""从公共测量批次构造不可变记录，保留原包序号及逐束来源。"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .records import Belief, Contribution, KeyframeState, ObsKey, Observation, Plane, Support, SupportKey


@dataclass(frozen=True)
class Scans:
    name: str
    stamp_ns: np.ndarray
    T_world_body: np.ndarray
    offsets: np.ndarray
    frame: np.ndarray
    window: np.ndarray
    origin: np.ndarray
    xyz: np.ndarray
    time_ns: np.ndarray
    sample: np.ndarray

    @classmethod
    def load(cls, path):
        names = ("stamp_ns", "T_world_body", "offsets", "frame", "window", "origin",
                 "xyz", "time_ns", "sample")
        with np.load(path, allow_pickle=False) as raw:
            scans = cls(Path(path).stem, *(raw[k] for k in names))
        n, total = len(scans.frame), len(scans.xyz)
        if (scans.offsets.shape != (n+1,) or scans.offsets[0] != 0 or scans.offsets[-1] != total
                or np.any(np.diff(scans.offsets) <= 0) or scans.T_world_body.shape != (n, 4, 4)
                or scans.stamp_ns.shape != (n,) or scans.window.shape != (n,)
                or scans.origin.shape != (total, 3) or scans.xyz.shape != (total, 3)
                or scans.sample.shape != (total,) or scans.time_ns.shape != (total,)
                or np.any(np.diff(scans.stamp_ns) <= 0)):
            raise ValueError("测量批次的帧数、时序或逐束边界不一致")
        return scans

    def span(self, start, stop):
        return slice(self.offsets[start], self.offsets[stop])

    def rays(self, selection):
        origin = self.origin[selection]
        delta = self.xyz[selection] - origin
        depth = np.linalg.norm(delta, axis=-1)
        return origin, delta / depth[..., None], depth

    def keyframe(self, i):
        pose = tuple(self.T_world_body[i].ravel())
        return KeyframeState((self.name, int(self.frame[i])), int(self.stamp_ns[i]), "ros",
                             self.name, pose, pose, self.name+".json", self.name+".npz")

    def observations(self, i):
        sel = self.span(i, i+1)
        T = self.T_world_body[i]
        start = (self.origin[sel]-T[:3, 3]) @ T[:3, :3]
        end = (self.xyz[sel]-T[:3, 3]) @ T[:3, :3]
        key = self.keyframe(i).key
        for sid, ns, a, b in zip(self.sample[sel], self.time_ns[sel], start, end):
            yield Observation(ObsKey(key, "lidar", int(sid)), int(ns), tuple(a), tuple(b), "mid360")


def geometry_at(planes, i):
    return Plane(tuple(planes.center[i]), tuple(planes.normal[i]), tuple(planes.u[i]),
                 tuple(planes.v[i]), tuple(planes.scatter[i].ravel()), fit_config=planes.fit_config)


def materialize(edit, scans, start, stop, planes, prior=Belief(), first_id=0):
    """固定点分配时从批量结果导入支撑。未分配测量仍然按原始 ID 暂存。"""
    selected = scans.span(start, stop)
    if len(planes.assignment) != selected.stop - selected.start:
        raise ValueError("测量范围与拟合输入长度不一致")
    keys = []
    for i, half in enumerate(planes.half):
        key = SupportKey(scans.name, i+first_id, 0)
        edit.put(Support(key, geometry_at(planes, i), tuple(half), prior))
        keys.append(key)
    index = 0
    for i in range(start, stop):
        edit.frame(scans.keyframe(i))
        for obs in scans.observations(i):
            edit.observe(obs)
            match = planes.assignment[index]
            if match >= 0:
                edit.contribute(Contribution(obs.key, keys[match]))
            index += 1
    return keys


def refit(s, rows, frames, observations):
    """重拟合固定归属的单块平面。分区、改权或秩退化均须交给原表示重建。"""
    from .geometry import refit_plane

    if any(c.weight != 1 or c.rule != "fixed" for c in rows) or s.offset != (0., 0.):
        raise ValueError("非均匀权或局部分区需按原模型重建")
    pts = []
    for c in sorted(rows, key=lambda c: c.source):
        T = np.reshape(frames[c.source.frame].world_body, (4, 4))
        pts.append(T[:3, :3] @ observations[c.source].endpoint + T[:3, 3])
    p = refit_plane(np.asarray(pts), *s.geometry.fit_config)
    if not len(p):
        raise ValueError("位姿修订导致平面不再成立，需重新关联")
    return replace(s, geometry=geometry_at(p, 0), half=tuple(p.half[0]), revision=s.revision+1)


def packed(view, keys=None):
    """把已发布的支撑区变为求交批次，行号由同次返回的句柄表解释。"""
    from .geometry import Planes
    if keys is None:
        keys = view.supports
    ids = tuple(sorted(set(keys)))
    rows = [view.supports[k] for k in ids]

    def xyz(field):
        return np.asarray([getattr(s.geometry, field) for s in rows]).reshape(-1, 3)

    u, v = xyz("u"), xyz("v")
    offset = np.asarray([s.offset for s in rows]).reshape(-1, 2)
    center = xyz("center") + offset[:, :1]*u + offset[:, 1:]*v
    half = np.asarray([s.half for s in rows]).reshape(-1, 2)
    cov = np.asarray([s.geometry.scatter for s in rows]).reshape(-1, 3, 3)
    n = xyz("normal")
    rms = np.sqrt(np.maximum(0., np.einsum("ni,nij,nj->n", n, cov, n)))
    return ids, Planes(center, n, u, v, half, cov, np.floor(center/view.step).astype(int),
                       rms, np.empty(0, dtype=int))
