"""单写者、不可变快照的参考存储。批次发布时全量重建索引，便于核对增量算法。"""
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
from math import isfinite
from types import MappingProxyType

import numpy as np

from ...common.geometry import transform_points
from .probability import posterior
from .records import ReadStamp
from .batch import refit


def _index(pairs):
    rows = defaultdict(set)
    for key, value in pairs:
        rows[key].add(value)
    return MappingProxyType({key: tuple(sorted(values)) for key, values in rows.items()})


def _cells(low, high, step):
    a, b = np.floor(np.array([low, high])/step).astype(int)
    return product(*(range(start, end+1) for start, end in zip(a, b)))


def support_center(s):
    g = s.geometry
    return np.asarray(g.center) + np.array(s.offset) @ np.array([g.u, g.v])


def _addresses(s, step):
    extent = np.array(s.half) @ np.abs([s.geometry.u, s.geometry.v])
    p = support_center(s)
    return _cells(p-extent, p+extent, step)


_TABLES = ("frames", "observations", "supports", "contributions", "events", "uses", "generations")


@dataclass(frozen=True)
class Snapshot:
    epoch: int
    step: float
    frames: dict
    observations: dict
    supports: dict
    contributions: dict
    events: dict
    uses: dict
    generations: dict
    grid: dict
    by_frame: dict
    by_support: dict
    groups: dict

    def read(self, key):
        s = self.supports[key]
        return ReadStamp(self.epoch, key, s.revision, s.prior.model)

    def belief(self, key):
        return posterior(self.supports[key].prior,
                         [self.events[key, group] for group in self.groups.get(key, ())])

    def candidates(self, low, high):
        """取包围盒相交格的保守候选。实际足迹、遮挡和任务准入另查。"""
        return tuple(sorted({k for cell in _cells(low, high, self.step) for k in self.grid.get(cell, ())}))

    def project(self, source):
        obs = self.observations[source]
        pose = np.reshape(self.frames[source.frame].world_body, (4, 4))
        return transform_points(pose, np.array([obs.origin, obs.endpoint]))

    def source_views(self, key):
        return tuple(sorted({o.frame for o in self.by_support.get(key, ())}))


def _freeze(epoch, step, tables):
    data = {k: MappingProxyType(dict(v)) for k, v in tables.items()}
    return Snapshot(epoch, step, **data,
                    grid=_index((addr, s.key) for s in data["supports"].values()
                                for addr in _addresses(s, step)),
                    by_frame=_index((o.frame, k) for o, k in data["contributions"]),
                    by_support=_index((k, o) for o, k in data["contributions"]),
                    groups=_index(data["events"]))


@dataclass(frozen=True)
class ChangeSet:
    view: Snapshot
    changed: tuple
    invalidated: tuple
    lost_patches: tuple


class ProbabilityMap:
    def __init__(self, voxel_m=0.5):
        if not isfinite(voxel_m) or voxel_m <= 0:
            raise ValueError("无效索引边长")
        self.view = _freeze(0, voxel_m, {name: {} for name in _TABLES})

    def edit(self):
        return Edit(self.view)

    def publish(self, edit):
        if edit.before is not self.view:
            raise ValueError("非当前快照，请重新读取")
        result = edit.freeze()
        self.view = result.view
        return result


class Edit:
    """分开提交几何和基于已发布几何的证据，防止使用本次新面给自身评分。"""
    def __init__(self, before):
        self.before = before
        self.data = {k: dict(getattr(before, k)) for k in _TABLES}
        self.changed = set()
        self.new_events = False
        self.revised = set()
        self.live = {(k.submap, k.surface, k.part): k for k in before.supports}
        self.claims = {(key, src): group for (key, group), e in before.events.items()
                       for src in self.roots(e.sources)}
        self.geometry_dirty = False
        self.appended = set()

    def roots(self, sources):
        leaves = set()
        pending = list(sources)
        while pending:
            src = pending.pop()
            parents = self.data["observations"][src].parents
            if parents:
                pending.extend(parents)
            else:
                leaves.add(src)
        return leaves

    def _insert(self, table, key, value):
        if self.data[table].setdefault(key, value) != value:
            raise ValueError("同一来源不能静默改写")

    def frame(self, frame):
        self._insert("frames", frame.key, frame)

    def observe(self, obs):
        if obs.key.frame not in self.data["frames"]:
            raise KeyError(obs.key.frame)
        if any(p not in self.data["observations"] for p in obs.parents):
            raise KeyError("先登记观测的原始来源")
        self._insert("observations", obs.key, obs)

    def put(self, surface):
        k = surface.key
        handle = (k.submap, k.surface, k.part)
        gens = self.data["generations"]
        family = handle[:2]
        if (gens.get(family, -1) > k.generation or
                (k not in self.data["supports"] and gens.get(handle, -1) >= k.generation)):
            raise ValueError("代号已过期")
        if self.live.get(handle, k) != k:
            raise ValueError("先撤回旧代")
        self._insert("supports", k, surface)
        self.live[handle] = k
        gens[handle] = gens[family] = k.generation
        if k not in self.before.supports:
            self.geometry_dirty = True
            self.changed.add(k)

    def contribute(self, c):
        if c.key not in self.data["supports"] or c.source not in self.data["observations"]:
            raise KeyError(c)
        if (c.source, c.key) not in self.before.contributions and c.key in self.before.supports:
            self.appended.add(c.key)
        self._insert("contributions", (c.source, c.key), c)

    def _check(self, read):
        if read.key not in self.before.supports or self.before.read(read.key) != read:
            raise ValueError("读版本冲突")

    def retire(self, read):
        self._check(read)
        self.changed.add(read.key)
        self.geometry_dirty = True
        k = read.key
        if self.data["supports"].pop(k, None) is not None:
            self.live.pop((k.submap, k.surface, k.part))
        self.data["contributions"] = {k: c for k, c in self.data["contributions"].items()
                                      if c.key != read.key}

    def replace_support(self, read, support):
        self._check(read)
        if support.key != read.key or support.key not in self.data["supports"]:
            raise ValueError("跨代替换请重新建面")
        old = self.data["supports"][read.key]
        self.geometry_dirty |= ((old.geometry, old.offset, old.half, old.prior, old.eligibility) !=
                                (support.geometry, support.offset, support.half, support.prior, support.eligibility))
        self.data["supports"][read.key] = replace(support, revision=read.revision+1)
        self.changed.add(read.key)

    def revise(self, key, world_body):
        frame = self.data["frames"][key]
        self.data["frames"][key] = replace(frame, world_body=tuple(np.ravel(world_body)),
                                             revision=frame.revision+1)
        self.revised.add(key)

    def evidence(self, event):
        self._check(event.read)
        if event.outcome not in ("hit", "pass", "occluded", "unknown") or not event.sources:
            raise ValueError("缺少观测结果或来源")
        if not all(s in self.data["observations"] for s in event.sources):
            raise KeyError(event.sources)
        key = event.read.key
        if any(self.claims.get((key, src), event.group) != event.group for src in self.roots(event.sources)):
            raise ValueError("同一观测不可跨组重复计入同一面区")
        old = self.data["events"].get((key, event.group))
        if old:
            for src in self.roots(old.sources):
                self.claims.pop((key, src))
        for src in self.roots(event.sources):
            self.claims[key, src] = event.group
        self.data["events"][key, event.group] = event
        self.new_events = True

    def record_use(self, use):
        if use.source not in self.data["observations"]:
            raise KeyError(use.source)
        if use.factor:
            for read in use.factor.supports:
                self._check(read)
        self._insert("uses", use.source, use)

    def freeze(self):
        """修订按固定关联全量重投影。若遮挡顺序可能改变，保守失效所有派生证据。"""
        frames, obs = self.data["frames"], self.data["observations"]
        supports = self.data["supports"]
        if self.appended - self.changed:
            raise ValueError("已发布面新增贡献需同步更新拟合几何")
        if self.revised:
            by_plane = defaultdict(list)
            for (source, key), c in self.data["contributions"].items():
                by_plane[key].append(c)
            for key, rows in by_plane.items():
                if any(c.source.frame in self.revised for c in rows):
                    supports[key] = refit(supports[key], rows, frames, obs)
                    self.changed.add(key)
        invalidated, lost = (), ()
        families = {}
        for k, support in supports.items():
            identity = k.submap, k.surface
            value = k.generation, support.geometry
            if families.setdefault(identity, value) != value:
                raise ValueError("同面各区需要同代且共享几何，分区修订需整体重建")
        if self.geometry_dirty or self.revised:
            if self.new_events:
                raise ValueError("几何变更后须重新求交")
            invalidated = tuple(sorted(self.data["events"]))
            self.data["events"].clear()
            lost = tuple(sorted(k for k, s in supports.items()
                                if k in self.before.supports and any(p.valid for p in s.patches)))
            for k in lost:
                patches = tuple(replace(p, valid=False) for p in supports[k].patches)
                supports[k] = replace(supports[k], patches=patches, revision=supports[k].revision+1)
                self.changed.add(k)
        view = _freeze(self.before.epoch+1, self.before.step, self.data)
        return ChangeSet(view, tuple(sorted(self.changed)), invalidated, lost)
