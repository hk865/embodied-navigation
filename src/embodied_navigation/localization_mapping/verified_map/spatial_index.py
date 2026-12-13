"""不可变三维空间索引、逐宿主贡献重分桶与受影响射线反查。"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from math import floor
from threading import Lock
from types import MappingProxyType
from typing import Generic, Mapping, Optional, Sequence, Tuple, TypeVar

import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points
from .moments import accumulate_moments, transform_moments
from .types import Bounds, Cell, Vec3


T = TypeVar("T")


def cell_of(point: Vec3, origin: Vec3, voxel_m: float) -> Cell:
    """三轴独立左闭右开，负坐标也向下取整。"""
    return tuple(floor((v - o) / voxel_m) for v, o in zip(point, origin))


def cell_bounds(cell: Cell, origin: Vec3, voxel_m: float) -> Bounds:
    return tuple(tuple(o + (i + side) * voxel_m for i, o in zip(cell, origin))
                 for side in (0, 1))


def bounds_of_points(points) -> Bounds:
    points = np.asarray(points, dtype=np.float64)
    return tuple(map(float, points.min(axis=0))), tuple(map(float, points.max(axis=0)))


def transform_bounds(bounds: Bounds, transform) -> Bounds:
    """变换八角点得到包含整个局部支持的世界包围盒。"""
    corners = np.asarray(list(product(*zip(*bounds))), dtype=np.float64)
    return bounds_of_points(transform_points(np.asarray(transform, dtype=np.float64), corners))


@dataclass(frozen=True)
class ProjectedBucket:
    """同桶成员的矩与计数；完整块可直接沿用源引用。"""

    cell: Cell
    moment10: Tuple[float, ...]
    point_count: int
    bounds_W: Bounds
    sample_ids: Optional[Tuple[str, ...]]
    local_moment10: Tuple[float, ...]
    bounds_K: Bounds


def project_contribution(contribution, T_W_K, origin, voxel_m, load_members) -> Tuple[ProjectedBucket, ...]:
    """仅在角点跨桶时读取成员，返回各桶实际成员的局部与世界统计。"""
    bounds = transform_bounds(contribution.bounds_K, T_W_K)
    cell = cell_of(bounds[0], origin, voxel_m)
    if cell == cell_of(bounds[1], origin, voxel_m):
        world = transform_moments(contribution.moment10, T_W_K)
        return (ProjectedBucket(cell, world, contribution.point_count, bounds, None,
                                contribution.moment10, contribution.bounds_K),)

    members = load_members(contribution.member_block)
    if not members:
        raise ValueError("跨桶重投影缺少局部成员块")
    sample_ids, points, weights = zip(*members)
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    world = transform_points(np.asarray(T_W_K, dtype=np.float64), points)
    groups = {}
    for i, key in enumerate(np.floor((world - origin) / voxel_m).astype(np.int64)):
        groups.setdefault(tuple(map(int, key)), []).append(i)
    result = []
    for key, indices in sorted(groups.items()):
        subset = points[indices]
        local_moments = accumulate_moments(subset, weights[indices])
        result.append(ProjectedBucket(
            key, transform_moments(local_moments, T_W_K), len(indices), bounds_of_points(world[indices]),
            tuple(sample_ids[i] for i in indices), local_moments, bounds_of_points(subset),
        ))
    return tuple(result)


def _frozen_bounds(bounds):
    return tuple(tuple(map(float, corner)) for corner in bounds)


def _intersects(a, b):
    return all(a[0][i] <= b[1][i] and b[0][i] <= a[1][i] for i in range(3))


def _contains(a, b):
    return all(a[0][i] <= b[0][i] and b[1][i] <= a[1][i] for i in range(3))


@dataclass(frozen=True)
class _Node:
    bounds: Bounds
    start: int
    stop: int
    children: Tuple[_Node, ...]


@dataclass(frozen=True, init=False)
class SpatialIndex(Generic[T], Sequence[T]):
    """按包围盒中心中分建树；BVH 与代次索引均在首次查询时惰性构建。"""

    _is_frozen_value = True

    _entries: Tuple[Tuple[T, Bounds], ...] = field(repr=False)
    _order: Optional[Tuple[int, ...]] = field(repr=False, compare=False)
    _root: Optional[_Node] = field(repr=False, compare=False)
    _history: Optional[Mapping] = field(repr=False, compare=False)
    _lock: Lock = field(repr=False, compare=False)

    def __init__(self, entries=(), *, _pre_frozen: bool = False):
        if _pre_frozen:
            rows = entries if isinstance(entries, tuple) else tuple(entries)
        else:
            rows = tuple((value, _frozen_bounds(box)) for value, box in entries)
        object.__setattr__(self, "_entries", rows)
        object.__setattr__(self, "_order", None)
        object.__setattr__(self, "_root", None)
        object.__setattr__(self, "_history", None)
        object.__setattr__(self, "_lock", Lock())

    def _ensure_bvh(self):
        """线程安全地按需构建包围盒层次树。"""
        order = self._order
        if order is not None:
            return self._root, order
        if not self._entries:
            return None, ()
        with self._lock:
            if self._order is not None:
                return self._root, self._order
            built_order = []
            boxes = np.asarray([box for _, box in self._entries], dtype=np.float64)
            centers = boxes.mean(axis=1)

            def build(indices):
                lo = boxes[indices, 0].min(axis=0)
                hi = boxes[indices, 1].max(axis=0)
                start = len(built_order)
                if len(indices) <= 16:
                    built_order.extend(map(int, indices))
                    children = ()
                else:
                    axis = int(np.argmax(np.ptp(centers[indices], axis=0)))
                    halves = np.argpartition(centers[indices, axis], len(indices) // 2)
                    left, right = np.split(indices[halves], [len(indices) // 2])
                    children = (build(left), build(right))
                return _Node((tuple(map(float, lo)), tuple(map(float, hi))), start, len(built_order), children)

            root = build(np.arange(len(self._entries)))
            order_tuple = tuple(built_order)
            object.__setattr__(self, "_root", root)
            object.__setattr__(self, "_order", order_tuple)
            return root, order_tuple

    def _ensure_history(self):
        """线程安全地按需构建实体代次历史表。"""
        history = self._history
        if history is not None:
            return history
        if not self._entries:
            return MappingProxyType({})
        with self._lock:
            if self._history is not None:
                return self._history
            histories = {}
            for value, _ in self._entries:
                if hasattr(value, "tau_first_ns"):
                    histories.setdefault(value.entity_id, []).append(value)
            frozen = MappingProxyType(
                {key: tuple(sorted(items, key=lambda item: item.tau_first_ns)) for key, items in histories.items()}
            )
            object.__setattr__(self, "_history", frozen)
            return frozen

    def entries(self):
        return self._entries

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        return (value for value, _ in self._entries)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(value for value, _ in self._entries[key])
        return self._entries[key][0]

    def within(self, bounds_W: Bounds) -> Tuple[T, ...]:
        """返回与闭查询盒相交的所有分量，顺序与快照一致。"""
        root, order = self._ensure_bvh()
        if root is None:
            return ()
        found = []
        pending = [root]
        while pending:
            node = pending.pop()
            if not _intersects(node.bounds, bounds_W):
                continue
            if _contains(bounds_W, node.bounds):
                found.extend(order[node.start:node.stop])
            elif node.children:
                pending.extend(node.children)
            else:
                found.extend(i for i in order[node.start:node.stop]
                             if _intersects(self._entries[i][1], bounds_W))
        return tuple(self._entries[i][0] for i in sorted(found))

    def history(self, entity_id: str, at_ns: Optional[int] = None) -> Tuple[T, ...]:
        """返回该身份各代次，给定时刻时只取覆盖该时刻的存在段。"""
        history = self._ensure_history().get(entity_id, ())
        if at_ns is None:
            return history
        return tuple(value for value in history if value.tau_first_ns <= at_ns
                     and (value.tau_last_ns is None or at_ns <= value.tau_last_ns))


class LazySpatialIndex(Generic[T], Sequence[T]):
    """按需物化的只读空间索引包装器，避免热路径预构未消费索引。"""

    _is_frozen_value = True

    def __init__(self, factory):
        self._factory = factory
        self._lock = Lock()
        self._built: Optional[SpatialIndex[T]] = None

    def _build(self) -> SpatialIndex[T]:
        """线程安全地按首次消费物化内部空间索引。"""
        built = self._built
        if built is not None:
            return built
        with self._lock:
            if self._built is None:
                self._built = self._factory()
            return self._built

    def entries(self):
        return self._build().entries()

    def __len__(self) -> int:
        return len(self._build())

    def __iter__(self):
        return iter(self._build())

    def __getitem__(self, key):
        return self._build()[key]

    def within(self, bounds_W: Bounds) -> Tuple[T, ...]:
        return self._build().within(bounds_W)

    def history(self, entity_id: str, at_ns: Optional[int] = None) -> Tuple[T, ...]:
        return self._build().history(entity_id, at_ns)

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if isinstance(other, LazySpatialIndex):
            return self._build() == other._build()
        if isinstance(other, SpatialIndex):
            return self._build() == other
        return NotImplemented


def _reverse_pairs(pairs):
    table = {}
    for key, item in pairs:
        table.setdefault(key, set()).add(item)
    return MappingProxyType({key: frozenset(items) for key, items in table.items()})


@dataclass(frozen=True, init=False)
class DependencyIndex:
    """按宿主查原始事实，按脏桶查所有与之相交的射线（包括未动宿主）。"""

    _anchor_items: Mapping
    _ray_cells: Mapping

    def __init__(self, anchor_items=(), ray_cells=()):
        object.__setattr__(self, "_anchor_items", _reverse_pairs(anchor_items))
        object.__setattr__(self, "_ray_cells", _reverse_pairs(ray_cells))

    def for_anchor(self, anchor_id):
        return self._anchor_items.get(anchor_id, frozenset())

    def rays_for(self, cells):
        return frozenset(ray for cell in cells for ray in self._ray_cells.get(cell, ()))
