"""原子追加日志与固定提交边界的因果读快照。"""

from __future__ import annotations

from bisect import bisect_left
from collections import ChainMap
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock

from .events import (
    DATACLASS_SLOTS, EntityObservationEvent, MemoryEvent, ObservationEvent, StateTransitionEvent,
    SubmapPoseEvent, TopologyEdgeEvent, available_ns, nonnegative, required_pose_revision,
)


def event_key(event):
    if isinstance(event, ObservationEvent):
        return "observation", event.observation_id
    if isinstance(event, SubmapPoseEvent):
        return "submap_pose", event.submap_id, event.pose_revision
    if isinstance(event, (EntityObservationEvent, StateTransitionEvent, TopologyEdgeEvent)):
        return type(event).__name__, event.event_id
    raise TypeError(f"unsupported memory event: {type(event).__name__}")


@dataclass(frozen=True, eq=False, **DATACLASS_SLOTS)
class MemorySlice:
    """共享追加表，按创建时的末端位置隔离后续补录的旧帧。"""

    as_of_ns: int | None
    pose_revision: int | None
    _end: int = field(repr=False)
    _events: list = field(repr=False)
    _positions: dict = field(repr=False)
    _poses: dict = field(repr=False)
    _entities: dict = field(repr=False)
    _watermark: tuple = field(repr=False)

    @property
    def version(self):
        if self.as_of_ns is None and self.pose_revision is None:
            return self._watermark
        ts, rev = 0, 0
        for event in self:
            ts = max(ts, available_ns(event))
            rev = max(rev, required_pose_revision(event))
        return ts, rev

    @property
    def end_offset(self):
        return self._end

    def __iter__(self) -> Iterator[MemoryEvent]:
        return self.events_from(0)

    def events_from(self, offset: int) -> Iterator[MemoryEvent]:
        for index in range(nonnegative(offset), self._end):
            event = self._events[index]
            if self.contains_version(event):
                yield event

    def contains_version(self, event):
        return ((self.as_of_ns is None or available_ns(event) <= self.as_of_ns)
                and (self.pose_revision is None or required_pose_revision(event) <= self.pose_revision))

    def entity_history(self, entity_id):
        for index in self._entities.get(entity_id, ()):
            if index >= self._end:
                break
            event = self._events[index]
            if self.contains_version(event):
                yield event

    def observation(self, observation_id: str) -> ObservationEvent | None:
        index = self._positions.get(("observation", observation_id))
        if index is None or index >= self._end:
            return None
        event = self._events[index]
        return event if self.contains_version(event) else None

    def pose(self, submap_id: str) -> SubmapPoseEvent | None:
        for index in reversed(self._poses.get(submap_id, ())):
            if index < self._end:
                event = self._events[index]
                if self.contains_version(event):
                    return event
        return None

    def world_pose(self, observation_id: str):
        observation = self.observation(observation_id)
        pose = self.pose(observation.submap_id) if observation is not None else None
        return None if pose is None else pose.T_world_submap @ observation.T_submap_obs

    def materialize(self, view):
        """将本前缀重放到调用方提供的空视图，只通知本前缀可见的位姿。"""
        self.apply_to(view, 0)
        return view

    def apply_to(self, view, offset, previous_revision=0):
        """把提交边界后的可见增量交给视图，单独投递最新子图变换。"""
        poses = {}
        for event in self.events_from(offset):
            if isinstance(event, SubmapPoseEvent):
                poses[event.submap_id] = event
        view.apply(self.events_from(offset))
        if poses:
            revision = max(previous_revision, max(p.pose_revision for p in poses.values()))
            view.on_pose_revision(revision, poses)
            return revision
        return previous_revision


class MemoryProjection:
    """单消费者游标，每次拉取一个固定前缀；视图错误与写事务相互隔离。"""

    def __init__(self, log, view):
        self._log = log
        self.view = view
        self._offset = 0
        self._revision = 0
        self._failed = False

    def refresh(self):
        if self._failed:
            raise RuntimeError("rebuild failed projection with a fresh view")
        snapshot = self._log.slice()
        if snapshot.end_offset != self._offset:
            try:
                self._revision = snapshot.apply_to(self.view, self._offset, self._revision)
            except BaseException:
                self._failed = True
                raise
            self._offset = snapshot.end_offset
        return self.view


class SpatioTemporalMemoryLog:
    """只追加已通过整批校验的事实，水位取可知时间与位姿修订的单调上界。"""

    def __init__(self, events: Iterable[MemoryEvent] = (), *, lock=None):
        self._lock = lock if lock is not None else RLock()
        self._events = []
        self._positions = {}
        self._poses = {}
        self._entities = {}
        self._version = (0, 0)
        self.append_batch(events)

    @property
    def version(self) -> tuple[int, int]:
        with self._lock:
            return self._version

    def __len__(self):
        with self._lock:
            return len(self._events)

    def append_batch(self, events: Iterable[MemoryEvent]) -> tuple[MemoryEvent, ...]:
        batch = tuple(events)
        with self._lock:
            pending = {}
            poses = {}
            ts, revision = self._version
            for event in batch:
                key = event_key(event)
                previous = pending.get(key)
                if previous is None and key in self._positions:
                    previous = self._events[self._positions[key]]
                if previous is not None:
                    if previous != event:
                        raise ValueError(f"conflicting memory event: {key}")
                    continue
                if isinstance(event, SubmapPoseEvent):
                    last = poses.get(event.submap_id)
                    if last is None and event.submap_id in self._poses:
                        last = self._events[self._poses[event.submap_id][-1]]
                    if last and (event.pose_revision <= last.pose_revision or event.published_ns < last.published_ns):
                        raise ValueError("non-monotonic submap pose publication")
                    poses[event.submap_id] = event
                pending[key] = event
                ts = max(ts, available_ns(event))
                revision = max(revision, required_pose_revision(event))

            def observation(observation_id):
                key = "observation", observation_id
                if key in pending:
                    return pending[key]
                index = self._positions.get(key)
                return None if index is None else self._events[index]

            for event in pending.values():
                if isinstance(event, EntityObservationEvent):
                    source = observation(event.observation_id)
                    if source is None or source.ts_ns != event.ts_ns:
                        raise ValueError(f"missing or mismatched source observation: {event.observation_id}")
                elif isinstance(event, TopologyEdgeEvent) and event.kind == "odometry":
                    source, target = observation(event.src_id), observation(event.dst_id)
                    if source is None or target is None or source.ts_ns > target.ts_ns or target.ts_ns > event.ts_ns:
                        raise ValueError("odometry endpoints must be available at edge timestamp")

            inserted = tuple(pending.values())
            for key, event in pending.items():
                index = len(self._events)
                self._positions[key] = index
                if isinstance(event, SubmapPoseEvent):
                    self._poses.setdefault(event.submap_id, []).append(index)
                elif isinstance(event, (EntityObservationEvent, StateTransitionEvent)):
                    self._entities.setdefault(event.entity_id, []).append(index)
                self._events.append(event)
            self._version = ts, revision
            return inserted

    def slice(self, as_of_ns: int | None = None, pose_revision: int | None = None) -> MemorySlice:
        with self._lock:
            return MemorySlice(
                None if as_of_ns is None else nonnegative(as_of_ns),
                None if pose_revision is None else nonnegative(pose_revision),
                len(self._events), self._events, self._positions, self._poses, self._entities, self._version,
            )

    @contextmanager
    def staging(self):
        """在锁内试算整帧；新增事件仅在正常退出时一次追加到父日志。"""
        with self._lock:
            start = len(self._events)
            buffer = AppendBuffer(self._events)
            positions = ChainMap({}, self._positions)
            poses = LocalHistory({}, self._poses)
            entities = LocalHistory({}, self._entities)
            draft = IndexedMemoryLog(buffer, positions, poses, entities, self._version, self._lock)
            try:
                yield draft
                self.append_batch(buffer.additions)
            finally:
                # 返回给调用方的切片可以比试算活得更久；绑定父索引的末端以隔离后续正式写入。
                for index in (positions, poses, entities):
                    index.maps[1] = PrefixIndex(index.maps[1], start)

    def replay_order(self, keys):
        """按持久化的事件顺序构造独立日志，保留同一时间戳下的写入先后。"""
        with self._lock:
            order = [tuple(key) for key in keys]
            if len(order) != len(self._positions) or set(order) != self._positions.keys():
                raise ValueError("recorded event order does not match log contents")
            return SpatioTemporalMemoryLog((self._events[self._positions[key]] for key in order), lock=self._lock)

    def follow(self, view):
        return MemoryProjection(self, view)

    def fork(self, lock=None):
        """为试算分配独立索引，复用不可变历史事实。"""
        with self._lock:
            return IndexedMemoryLog(
                list(self._events), dict(self._positions),
                {key: list(values) for key, values in self._poses.items()},
                {key: list(values) for key, values in self._entities.items()},
                self._version, RLock() if lock is None else lock,
            )


class AppendBuffer:
    """固定父前缀在同一把写锁下保持稳定，只为本批分配事件槽。"""

    def __init__(self, prefix):
        self._prefix = prefix
        self._start = len(prefix)
        self.additions = []

    def append(self, event):
        self.additions.append(event)

    def __len__(self):
        return self._start + len(self.additions)

    def __getitem__(self, index):
        if index < self._start:
            return self._prefix[index]
        return self.additions[index - self._start]


class PrefixIndex(Mapping):
    """只解析试算开始时存在的父索引，防止提交或丢弃后发生尾部槽号复用。"""

    def __init__(self, source, end):
        self._source = source
        self._end = end

    def __getitem__(self, key):
        value = self._source[key]
        if isinstance(value, int):
            if value < self._end:
                return value
        else:
            count = bisect_left(value, self._end)
            if count:
                return value[:count]
        raise KeyError(key)

    def __iter__(self):
        return (key for key in self._source if key in self)

    def __len__(self):
        return sum(1 for _ in self)


class LocalHistory(ChainMap):
    """首次追加某一子图的版本时才复制该子图的历史索引。"""

    def setdefault(self, key, default):
        changes, source = self.maps
        if key not in changes:
            changes[key] = list(source.get(key, default))
        return changes[key]


class IndexedMemoryLog(SpatioTemporalMemoryLog):
    """复用已校验的事实和索引创建分支，跳过重放与特征重建。"""

    def __init__(self, buffer, positions, poses, entities, version, lock):
        self._lock = lock
        self._events = buffer
        self._positions = positions
        self._poses = poses
        self._entities = entities
        self._version = version
