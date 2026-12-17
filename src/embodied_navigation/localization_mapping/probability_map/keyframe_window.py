"""按空间可见支撑反查共视关键帧，按字节限制解码缓存。"""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass

import numpy as np

from .batch import packed
from .geometry import intersect
from .records import KeyframeState, Observation, ReadStamp
from .store import support_center


@dataclass(frozen=True)
class BAMeasurement:
    """待复核的局部点和几何关联。保留测量模型引用，尚未经几何配准。"""
    frame: KeyframeState
    observation: Observation
    read: ReadStamp
    weight: float

    def current(self, view):
        return (self.read.epoch == view.epoch and self.read.key in view.supports
                and self.read == view.read(self.read.key)
                and self.frame == view.frames.get(self.frame.key)
                and self.observation == view.observations.get(self.observation.key))


def greedy_views(coverage, stamps, count):
    """每次增加最多的新支撑。平分优先新帧，固定编号打破时间并列。"""
    remaining, chosen, covered = set(coverage), [], set()
    while remaining and len(chosen) < count:
        key = max(remaining, key=lambda k: (len(coverage[k] - covered), stamps[k], k))
        covered.update(coverage[key])
        remaining.remove(key)
        chosen.append(key)
    return tuple(chosen)


class SpatialWindow:
    """面心格只做范围粗筛，真实有限足迹决定遮挡，旧帧可跨越任意时间重入。"""
    def __init__(self, view):
        self.view = view
        self.cells = defaultdict(set)
        self.links = {}
        self._refresh(view, view.supports)

    def _refresh(self, view, changes):
        for key in changes:
            if key in self.links:
                cell = self.links.pop(key)[0]
                self.cells[cell].remove(key)
                if not self.cells[cell]:
                    del self.cells[cell]
            if key in view.supports:
                s = view.supports[key]
                cell = tuple(np.floor(support_center(s) / view.step).astype(int))
                self.cells[cell].add(key)
                self.links[key] = (cell, view.source_views(key), s.revision, float(np.linalg.norm(s.half)))
        self.view = view
        self.radius = max((v[3] for v in self.links.values()), default=0.)
        self.locations = np.array(list(self.cells), dtype=int).reshape(-1, 3)
        self.stamps = {k: f.stamp_ns for k, f in view.frames.items()}

    def advance(self, previous, change):
        if previous is not self.view or change.view.epoch != previous.epoch + 1:
            raise ValueError("索引未跟随同一相邻发布版本")
        self._refresh(change.view, change.changed)

    def visible(self, origins, directions, far=12.):
        """只取每束最近遮挡层，同深度保留所有并列身份。"""
        if not len(directions):
            return set()
        origins = np.atleast_2d(origins)
        lower = origins.min(axis=0) - far - self.radius
        upper = origins.max(axis=0) + far + self.radius
        lo, hi = np.floor(np.stack([lower, upper])/self.view.step)
        mask = np.all((self.locations >= lo) & (self.locations <= hi), axis=1)
        keys = {k for c in self.locations[mask] for k in self.cells[tuple(c)]
                if self.view.supports[k].eligibility.retain_as_occluder}
        ids, planes = packed(self.view, keys)
        hits = intersect(planes, origins[0] if len(origins) == 1 else origins, directions, max_range=far)
        first = np.full(len(directions), np.inf)
        np.minimum.at(first, hits.ray, hits.depth)
        nearest = np.unique(hits.plane[hits.depth <= first[hits.ray] + 1e-9])
        return {ids[i] for i in nearest if self.view.supports[ids[i]].eligibility.use_for_pose}

    def select(self, visible, count, pool=None):
        """允许上层指定历史保留集合。剩余空位按最新顺序回填，未产生同面证据。"""
        frames = self.stamps if pool is None else pool
        covered = {key: set() for key in frames}
        for part in visible:
            for key in self.links[part][1]:
                if key in covered:
                    covered[key].add(part)
        return greedy_views(covered, self.stamps, count)

    def export(self, visible, active):
        """只输出当前选择内的直接贡献。一个原束至多返回一次，歧义多重归属暂缓。"""
        picked = {}
        for part in sorted(visible):
            if not self.view.supports[part].eligibility.use_for_pose:
                continue
            for source in self.view.by_support.get(part, ()):
                if source.frame not in active:
                    continue
                if source in picked:
                    picked[source] = None
                    continue
                obs = self.view.observations[source]
                if obs.parents or obs.key.sensor != "lidar":
                    continue
                weight = self.view.contributions[source, part].weight
                picked[source] = BAMeasurement(self.view.frames[source.frame], obs,
                                                self.view.read(part), weight)
        return tuple(row for row in picked.values() if row is not None)


class FrameCache:
    """长期目录持有来源，中期保留最近使用的帧内数组，活跃帧受保护。"""
    def __init__(self, limit_bytes):
        self.limit = limit_bytes
        self.local = OrderedDict()
        self.active = ()
        self.ever = set()
        self.loads = self.reloads = self.peak = 0

    @property
    def size(self):
        return sum(data.nbytes for data in self.local.values())

    def activate(self, keys, size_of, fetch):
        """只缓存不可变局部坐标。修订后必须用新快照中的姿态重投影。"""
        if sum(size_of(key) for key in keys) > self.limit:
            raise ValueError("本次活跃帧超出字节预算")
        self.active = tuple(keys)
        for key in keys:
            if key in self.local:
                self.local.move_to_end(key)
                continue
            while self.size + size_of(key) > self.limit:
                discard = next(k for k in self.local if k not in self.active)
                del self.local[discard]
            data = fetch(key)
            if data.nbytes != size_of(key):
                raise ValueError("解码后字节数与档案不符")
            data.flags.writeable = False
            self.local[key] = data
            self.loads += 1
            self.reloads += int(key in self.ever)
            self.ever.add(key)
            self.peak = max(self.peak, self.size)
        return tuple(self.local[key] for key in keys)


def second_view(index, visible, anchor, positions, policy):
    """锚点保留。另一个名额按可见面、互补覆盖和视角差异分配。"""
    keys = [k for k in index.stamps if k != anchor]
    if policy == "recent":
        return max(keys, key=index.stamps.get)
    if policy == "overlap":
        return index.select(visible, 1, keys)[0]
    gain = {k:0. for k in keys}
    for part in sorted(visible):
        sources = index.links[part][1]
        center = support_center(index.view.supports[part])
        a = center-positions[anchor]
        for k in sources:
            if k == anchor:
                continue
            b = center-positions[k]
            cosine = a @ b / max(1.e-12, np.linalg.norm(a)*np.linalg.norm(b))
            gain[k] += float(anchor not in sources)+.5*np.clip(1-cosine, 0., 1.)
    return max(keys, key=lambda k: (gain[k],index.stamps[k]))


class UtilityCache(FrameCache):
    """按已到达的访问频率估计近期复用收益，以驻留字节归一化。"""
    def __init__(self, limit_bytes):
        super().__init__(limit_bytes)
        self.scores = defaultdict(float)

    def activate(self, keys, size_of, fetch):
        for k in self.scores:
            self.scores[k] *= .8
        for k in keys:
            self.scores[k] += 1
        for k in sorted(self.local, key=lambda k: self.scores[k]/size_of(k)):
            self.local.move_to_end(k)
        return super().activate(keys, size_of, fetch)
