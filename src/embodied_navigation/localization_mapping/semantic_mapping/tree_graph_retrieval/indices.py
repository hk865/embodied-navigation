"""位姿无关的外观矩阵索引与子图局部体素空间索引。"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import copy
from dataclasses import dataclass, replace
from itertools import groupby, product
import math
from typing import Sequence

import numpy as np

from ..causal_memory import CausalMemoryLedger
from ._common import _inverse_transform_point, _l2_normalize, _transform_point, prepare_submap_poses


def _observation_order(link):
    return (link["timestamp_ns"], link["learned_ns"], link["link_id"])


def instance_observation_changes(records, as_of_ns):
    """按因果发布顺序产出正向观测的变更记录。

    在同一跟踪器版本内，最新确认的消歧闭环结论会淘汰较早的传感器证据，
    包括乱序到达的记录。
    """
    active = {}
    version = -1
    closure = None
    ordered = sorted((h for h in records if as_of_ns is None or h["learned_ns"] <= as_of_ns),
                     key=lambda h: (h["learned_ns"], h["instance_version"], _observation_order(h)))
    for ts, batch in groupby(ordered, key=lambda h: h["learned_ns"]):
        removed, added = [], []
        for link in batch:
            if link["instance_version"] < version:
                continue
            if link["instance_version"] > version:
                removed.extend(active.values())
                active.clear()
                version, closure = link["instance_version"], None
            order = _observation_order(link)
            if closure is not None and order <= closure:
                continue
            status = link["existence_status"]
            if status in ("identity_swapped", "observed_empty_at_old_pose"):
                closure = order
                for key, prev in list(active.items()):
                    if _observation_order(prev) <= closure:
                        removed.append(active.pop(key))
            elif status == "observed":
                key = (link["observation_id"], link["appearance_key"])
                previous = active.get(key)
                if previous is None or _observation_order(previous) < order:
                    if previous is not None:
                        removed.append(previous)
                    active[key] = link
                    added.append(link)
        # 抑制在同一次发布中先插入又被撤回的中间链接。
        removed_ids = {link["link_id"] for link in removed}
        added_ids = {link["link_id"] for link in added}
        yield (ts, [link for link in removed if link["link_id"] not in added_ids],
               [link for link in added if link["link_id"] not in removed_ids])


def active_instance_observations(records, as_of_ns):
    """返回在此前缀时刻可见的同一身份的正向观测集合。"""
    active = {}
    for _, removed, added in instance_observation_changes(records, as_of_ns):
        active.update((h["link_id"], h) for h in added)
        for link in removed:
            active.pop(link["link_id"], None)
    newest = {}
    for link in active.values():
        oid = link["observation_id"]
        newest[oid] = max(newest.get(oid, ()), _observation_order(link))
    return {oid: order[1] for oid, order in newest.items()}


@dataclass(frozen=True)
class AppearanceEntry:
    """按 observation_id 索引的位姿无关视觉特征条目。"""

    appearance_key: str
    observation_id: str
    frame_id: str
    feature_model_ver: str
    produced_ns: int
    vector: np.ndarray
    entity_id: str = ""
    source_label: str = ""
    crop_id: str = ""
    entity_learned_ns: int = 0
    binding_history: tuple[tuple[int, str], ...] = ()


class AppearanceMatrixIndex:
    """按 observation_id 索引的精确 O(Nd) 位姿无关外观索引。

    设计不变量：
    - 向量仅包含视觉嵌入；调用方若显式标记包含世界坐标，将被直接拒绝。
    - 重复索引相同的 ``appearance_key`` 具有幂等性，不会触发重算。
    - 闭环升级 ``pose_revision`` 时执行 0 次向量重算。
    """

    def __init__(self) -> None:
        self._entries: dict[str, AppearanceEntry] = {}
        self._obs_to_keys: dict[str, list[str]] = {}
        self._entity_to_keys: dict[str, list[str]] = {}
        self._shards: dict[tuple[str, int], list[tuple[list[str], np.ndarray]]] = {}
        self._zero_keys: set[str] = set()
        self._positions: dict[str, tuple[int, int]] = {}
        self._pending_keys: list[str] = []
        self._rebound_keys: set[str] = set()
        self._neighbors: dict[str, dict[str, float]] = {}
        self._incoming: dict[str, set[str]] = {}
        self._neighbor_params: tuple[float, int] | None = None
        self.recompute_count = 0
        self.matrix_row_count = 0
        self.matrix_build_count = 0
        self.similarity_product_count = 0
        self.query_product_count = 0
        self.last_rebound_count: int = 0

    def __deepcopy__(self, memo: dict[int, object]) -> AppearanceMatrixIndex:
        """浅共享不可变只读外观向量与已满矩阵分片，仅复制可变映射状态。"""
        cls = self.__class__
        clone = cls.__new__(cls)
        memo[id(self)] = clone
        clone._entries = dict(self._entries)
        clone._obs_to_keys = {k: list(v) for k, v in self._obs_to_keys.items()}
        clone._entity_to_keys = {k: list(v) for k, v in self._entity_to_keys.items()}
        clone._shards = {}
        for skey, blocks in self._shards.items():
            copied_blocks: list[tuple[list[str], np.ndarray]] = []
            for keys, block in blocks:
                if len(keys) >= block.shape[0]:
                    # 已写满的只读分片矩阵直接复用，不复制向量数据也不破坏只读属性
                    copied_blocks.append((list(keys), block))
                else:
                    copied_blocks.append((list(keys), block.copy()))
            clone._shards[skey] = copied_blocks
        clone._zero_keys = set(self._zero_keys)
        clone._positions = dict(self._positions)
        clone._pending_keys = list(self._pending_keys)
        clone._rebound_keys = set(self._rebound_keys)
        clone._neighbors = {k: dict(v) for k, v in self._neighbors.items()}
        clone._incoming = {k: set(v) for k, v in self._incoming.items()}
        clone._neighbor_params = self._neighbor_params
        clone.recompute_count = int(self.recompute_count)
        clone.matrix_row_count = int(self.matrix_row_count)
        clone.matrix_build_count = int(self.matrix_build_count)
        clone.similarity_product_count = int(self.similarity_product_count)
        clone.query_product_count = int(self.query_product_count)
        clone.last_rebound_count = int(self.last_rebound_count)
        return clone

    def accept_preview(self, staged: AppearanceMatrixIndex) -> None:
        """发布预演分片与统计量，保持索引对象和只读向量的引用。"""
        self._entries = staged._entries
        self._obs_to_keys = staged._obs_to_keys
        self._entity_to_keys = staged._entity_to_keys
        self._shards = staged._shards
        self._zero_keys = staged._zero_keys
        self._positions = staged._positions
        self._pending_keys = staged._pending_keys
        self._rebound_keys = staged._rebound_keys
        self._neighbors = staged._neighbors
        self._incoming = staged._incoming
        self._neighbor_params = staged._neighbor_params
        self.recompute_count = staged.recompute_count
        self.matrix_row_count = staged.matrix_row_count
        self.matrix_build_count = staged.matrix_build_count
        self.similarity_product_count = staged.similarity_product_count
        self.query_product_count = staged.query_product_count
        self.last_rebound_count = staged.last_rebound_count

    @property
    def size(self) -> int:
        return len(self._entries)

    def add_entry(
        self,
        *,
        appearance_key: str,
        observation_id: str,
        frame_id: str,
        feature_model_ver: str,
        produced_ns: int,
        vector: Sequence[float] | np.ndarray,
        entity_id: str = "",
        source_label: str = "",
        crop_id: str = "",
        entity_learned_ns: int = 0,
        binding_history: Sequence[tuple[int, str]] = (),
        contains_world_coords: bool = False,
    ) -> bool:
        """注册外观向量；若为新增条目则返回 True。"""
        if contains_world_coords:
            raise ValueError(
                "World coordinates must never be concatenated into appearance vectors"
            )
        if not appearance_key or not observation_id:
            raise ValueError("appearance_key and observation_id are required")
        if appearance_key in self._entries:
            return False

        normed = _l2_normalize(vector)
        normed.flags.writeable = False
        # 同一时刻下，绑定后的清除操作即为最终状态。
        hist_tuple = tuple(sorted(dict(binding_history).items()))
        if hist_tuple:
            entity_learned_ns, entity_id = hist_tuple[-1]
        elif entity_id:
            hist_tuple = ((int(entity_learned_ns or produced_ns), str(entity_id)),)

        entry = AppearanceEntry(
            appearance_key=appearance_key,
            observation_id=observation_id,
            frame_id=frame_id,
            feature_model_ver=feature_model_ver,
            produced_ns=int(produced_ns),
            vector=normed,
            entity_id=entity_id,
            source_label=source_label,
            crop_id=crop_id,
            entity_learned_ns=int(entity_learned_ns),
            binding_history=hist_tuple,
        )
        self._entries[appearance_key] = entry
        blocks = self._shards.setdefault((feature_model_ver, normed.size), [])
        if not blocks or len(blocks[-1][0]) == blocks[-1][1].shape[0]:
            blocks.append(([], np.empty((256, normed.size), dtype=np.float32)))
            self.matrix_build_count += 1
        keys, block = blocks[-1]
        self._positions[appearance_key] = (len(blocks) - 1, len(keys))
        block[len(keys)] = normed
        keys.append(appearance_key)
        self.matrix_row_count += 1
        if not normed.any():
            self._zero_keys.add(appearance_key)
        self._pending_keys.append(appearance_key)
        self._obs_to_keys.setdefault(observation_id, []).append(appearance_key)
        if entity_id:
            self._entity_to_keys.setdefault(entity_id, []).append(appearance_key)
        return True

    def sync_from_ledger(
        self,
        ledger: CausalMemoryLedger,
        *,
        as_of_ns: int | None = None,
        entity_by_observation: dict[str, tuple[int, str]] | None = None,
        entity_by_appearance_key: dict[str, tuple[int, str]] | None = None,
        entity_by_crop: dict[tuple[str, str], tuple[int, str]] | None = None,
    ) -> int:
        """增量索引并重绑定外观向量，全程零向量重算。"""
        added = 0
        rebound = 0
        prefix = ledger.query_prefix(as_of_ns=as_of_ns)
        obs_events = defaultdict(list)
        app_events = defaultdict(list)
        crop_events = defaultdict(list)

        for inst in prefix["instances"]:
            entity = f"inst:{inst['instance_id']}"
            for ts, removed, added_links in instance_observation_changes(inst["history"], as_of_ns):
                for links, delta in ((removed, -1), (added_links, 1)):
                    for link in links:
                        oid = link["observation_id"]
                        event = (ts, entity, delta)
                        obs_events[oid].append(event)
                        key = link["appearance_key"]
                        if key:
                            app_events[key].append(event)
                            if "::" in key:
                                crop_events[(oid, key.split("::", 1)[1])].append(event)

        for external, events in ((entity_by_observation, obs_events),
                                 (entity_by_appearance_key, app_events),
                                 (entity_by_crop, crop_events)):
            for key, binding in (external or {}).items():
                if not isinstance(binding, tuple) or len(binding) != 2:
                    raise ValueError("External binding requires (learned_ns, entity_id)")
                ts, eid = binding
                if as_of_ns is None or ts <= as_of_ns:
                    events[key].append((ts, eid, 1))

        def timeline(events):
            active = Counter()
            states = []
            for ts, simultaneous in groupby(sorted(events), key=lambda event: event[0]):
                for _, entity, change in simultaneous:
                    active[entity] += change
                    if not active[entity]:
                        del active[entity]
                entity = next(iter(active)) if len(active) == 1 else ""
                if not states or states[-1][1] != entity:
                    states.append((ts, entity))
            return tuple(states)

        for app_key in prefix.get("appearance_keys", ()):
            rec = ledger.appearance(app_key)
            if rec is None:
                continue
            if as_of_ns is not None and int(rec.produced_ns) > int(as_of_ns):
                continue

            specific = app_events.get(app_key, []) + crop_events.get((rec.observation_id, rec.crop_id), [])
            tl = timeline(specific)
            if not rec.crop_id:
                fallback = timeline(obs_events.get(rec.observation_id, []))
                tl = tuple(event for event in fallback if not tl or event[0] < tl[0][0]) + tl

            existing = self._entries.get(app_key)
            if existing is not None and as_of_ns is not None:
                tl += tuple(event for event in existing.binding_history if event[0] > as_of_ns)
            resolved_entity, resolved_link_ns = (tl[-1][1], tl[-1][0]) if tl else ("", 0)

            if existing is not None:
                if (
                    existing.entity_id != resolved_entity
                    or existing.entity_learned_ns != resolved_link_ns
                    or existing.binding_history != tl
                ):
                    if existing.entity_id and existing.entity_id in self._entity_to_keys:
                        keys_list = self._entity_to_keys[existing.entity_id]
                        if app_key in keys_list:
                            keys_list.remove(app_key)
                    self._entries[app_key] = replace(
                        existing, entity_id=resolved_entity, entity_learned_ns=resolved_link_ns,
                        binding_history=tl,
                    )
                    self._rebound_keys.add(app_key)
                    if resolved_entity:
                        ent_keys = self._entity_to_keys.setdefault(resolved_entity, [])
                        if app_key not in ent_keys:
                            ent_keys.append(app_key)
                    rebound += 1
                continue

            if self.add_entry(
                appearance_key=rec.appearance_key,
                observation_id=rec.observation_id,
                frame_id=rec.frame_id,
                feature_model_ver=rec.feature_model_ver,
                produced_ns=int(rec.produced_ns),
                vector=rec.vector,
                entity_id=resolved_entity,
                source_label=rec.source_label,
                crop_id=rec.crop_id,
                entity_learned_ns=resolved_link_ns,
                binding_history=tl,
            ):
                added += 1
        self.last_rebound_count = rebound
        return added

    def neighbor_pairs(self):
        """枚举已有近邻证据，供重建图时复用原有相似度。"""
        for later, row in self._neighbors.items():
            for early, score in row.items():
                yield (early, later), score

    def entry(self, key: str) -> AppearanceEntry:
        return self._entries[key]

    def update_neighbors(self, *, min_similarity: float, max_neighbors: int):
        """为每一行维护时间更早的 K 个最优跨帧近邻。

        仅新增行需要计算点积；晚到条目会竞争更新更晚行上的有界近邻列表。
        它们的边以较晚向量的生成时间为起点，因此重放顺序不会改变因果图结构。
        """
        if not math.isfinite(min_similarity) or max_neighbors < 0:
            raise ValueError("Expected finite similarity threshold and nonnegative neighbor limit")
        params = (min_similarity, max_neighbors)
        rebuild = self._neighbor_params != params
        before = {}
        if rebuild:
            if self._neighbor_params is not None:
                # 这些行在旧参数配置下已计算过近邻列表。
                self.recompute_count += len(self._entries) - len(self._pending_keys)
            before = {key: row.copy() for key, row in self._neighbors.items()}
            self._neighbors.clear()
            self._incoming.clear()
        pending = list(self._entries) if rebuild else self._pending_keys
        for key in pending:
            current = self._entries[key]
            if max_neighbors and key not in self._zero_keys:
                blocks = self._shards[current.feature_model_ver, current.vector.size]
                own_block, own_row = self._positions[key]
                for block_idx in range(own_block + 1):
                    keys, matrix = blocks[block_idx]
                    stop = own_row if block_idx == own_block else len(keys)
                    # 插入顺序界定比对窗口；下面的因果时间独立决定晚到条目的边方向。
                    scores = np.einsum("ij,j->i", matrix[:stop], current.vector)
                    self.similarity_product_count += stop
                    for pos in np.flatnonzero((scores > 0) & (scores >= min_similarity)):
                        score = scores[pos]
                        peer = keys[pos]
                        if self._entries[peer].observation_id == current.observation_id:
                            continue
                        row_key, neighbor = key, peer
                        if (current.produced_ns, key) < (self._entries[peer].produced_ns, peer):
                            row_key, neighbor = peer, key
                        row = self._neighbors.setdefault(row_key, {})
                        similarity = min(1.0, float(score))
                        worst = None
                        if len(row) >= max_neighbors:
                            worst = max(row, key=lambda k: (-row[k], k))
                            if (-similarity, neighbor) >= (-row[worst], worst):
                                continue
                        if row_key not in before:
                            before[row_key] = row.copy()
                        if worst is not None:
                            del row[worst]
                            self._incoming[worst].discard(row_key)
                        row[neighbor] = similarity
                        self._incoming.setdefault(neighbor, set()).add(row_key)

        changed = {}
        removed = set()
        for later, previous in before.items():
            row = self._neighbors.get(later, {})
            removed.update((early, later) for early in previous.keys() - row.keys())
            changed.update({(early, later): sim for early, sim in row.items()
                            if previous.get(early) != sim})
        for key in self._rebound_keys:
            changed.update({(early, key): sim for early, sim in self._neighbors.get(key, {}).items()})
            for later in self._incoming.get(key, ()):
                changed[key, later] = self._neighbors[later][key]
        self._pending_keys.clear()
        self._rebound_keys.clear()
        self._neighbor_params = params
        return changed, removed

    @staticmethod
    def entity_binding_at(
        entry: AppearanceEntry, as_of_ns: int | None = None
    ) -> tuple[str, int]:
        """返回在 ``as_of_ns`` 时可见的 ``(entity_id, binding_learned_ns)``。"""
        if entry.binding_history:
            chosen: tuple[int, str] | None = None
            for ts, eid in entry.binding_history:
                if as_of_ns is not None and int(ts) > int(as_of_ns):
                    break
                chosen = (int(ts), eid)
            if chosen is None:
                return "", 0
            return chosen[1], chosen[0]
        if not entry.entity_id:
            return "", 0
        if as_of_ns is not None and int(entry.entity_learned_ns) > int(as_of_ns):
            return "", 0
        return entry.entity_id, int(entry.entity_learned_ns)

    @classmethod
    def entity_id_at(
        cls, entry: AppearanceEntry, as_of_ns: int | None = None
    ) -> str:
        """返回在 ``as_of_ns`` 时可见的 entity_id（未绑定或已清除时返回 ""）。"""
        return cls.entity_binding_at(entry, as_of_ns)[0]

    @classmethod
    def sanitized_entry_at(
        cls, entry: AppearanceEntry, as_of_ns: int | None = None
    ) -> AppearanceEntry:
        """返回遵守 ``as_of_ns`` 因果边界的条目视图（直接复用 ``vector``）。"""
        if as_of_ns is None:
            return entry
        eid, l_ns = cls.entity_binding_at(entry, as_of_ns)
        if not entry.binding_history or entry.binding_history[-1][0] <= as_of_ns:
            return entry
        return AppearanceEntry(
            appearance_key=entry.appearance_key,
            observation_id=entry.observation_id,
            frame_id=entry.frame_id,
            feature_model_ver=entry.feature_model_ver,
            produced_ns=entry.produced_ns,
            vector=entry.vector,
            entity_id=eid,
            source_label=entry.source_label,
            crop_id=entry.crop_id,
            entity_learned_ns=int(l_ns),
            binding_history=tuple(
                (ts, e) for ts, e in entry.binding_history if int(ts) <= int(as_of_ns)
            ),
        )

    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        as_of_ns: int | None = None,
        top_k: int = 10,
        feature_model_ver: str | None = None,
        allowed_observation_ids: set[str] | None = None,
        allowed_entity_ids: set[str] | None = None,
        excluded_entity_ids: set[str] | None = None,
    ) -> list[tuple[AppearanceEntry, float]]:
        """在因果前缀约束下执行精确的 O(Nd) 稠密余弦相似度检索。"""
        if top_k <= 0:
            return []
        q = _l2_normalize(query_vector)
        if not q.any():
            return []
        shards = [(model, dim) for model, dim in self._shards if dim == q.size
                  and (feature_model_ver is None or feature_model_ver == model)]
        hits = []
        visible_models = set()
        for model, dim in shards:
            for keys, matrix in self._shards[model, dim]:
                positions = []
                for idx, key in enumerate(keys):
                    entry = self._entries[key]
                    if as_of_ns is not None and entry.produced_ns > as_of_ns:
                        continue
                    if key in self._zero_keys:
                        continue
                    visible_models.add(model)
                    if len(visible_models) > 1:
                        raise ValueError("feature_model_ver required for ambiguous visual query")
                    if allowed_observation_ids is not None and entry.observation_id not in allowed_observation_ids:
                        continue
                    resolved_eid = self.entity_id_at(entry, as_of_ns)
                    if allowed_entity_ids is not None and resolved_eid not in allowed_entity_ids:
                        continue
                    if excluded_entity_ids is not None and resolved_eid and resolved_eid in excluded_entity_ids:
                        continue
                    positions.append(idx)
                if positions:
                    scores = matrix[positions] @ q
                    self.query_product_count += len(positions)
                    for pos, score in zip(positions, scores):
                        view = self.sanitized_entry_at(self._entries[keys[pos]], as_of_ns)
                        hits.append((view, float(np.clip(score, -1, 1))))
        hits.sort(key=lambda item: (-item[1], item[0].produced_ns, item[0].appearance_key))
        return hits[: int(top_k)]

    def keys_for_observation(self, observation_id: str) -> tuple[str, ...]:
        return tuple(self._obs_to_keys.get(observation_id, ()))


@dataclass
class _VoxelEntityState:
    entity_id: str
    submap_id: str
    p_submap: np.ndarray
    radius_m: float
    extent_xyz: np.ndarray | None
    rotation_submap_obb: np.ndarray | None
    learned_ns: int
    pose_revision: int

    def distance_to(self, point_submap: np.ndarray) -> float:
        offset = point_submap - self.p_submap
        if self.extent_xyz is None:
            return max(0., float(np.linalg.norm(offset)) - self.radius_m)
        local = self.rotation_submap_obb.T @ offset
        return float(np.linalg.norm(np.maximum(np.abs(local) - self.extent_xyz / 2, 0)))


class SubmapLocalVoxelIndex:
    """避免闭环时全局重建体素网格的子图局部体素哈希索引。"""

    def __init__(self, voxel_size_m: float = 0.75) -> None:
        if voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be > 0")
        self.voxel_size_m = float(voxel_size_m)
        self._submap_poses: dict[str, tuple[int, np.ndarray]] = {}
        self._submap_pose_history: dict[str, dict[int, tuple[int, np.ndarray]]] = {}
        self._entities: dict[str, _VoxelEntityState] = {}
        self._activity: dict[str, list[tuple[int, bool]]] = {}
        self._entity_history: dict[str, list[_VoxelEntityState]] = {}
        self._entity_voxel: dict[str, tuple[str, tuple[int, int, int]]] = {}
        self._buckets: dict[str, dict[int, dict[tuple[int, int, int], set[str]]]] = {}
        self._bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.last_submaps_visited = 0
        self.last_buckets_visited = 0
        self.rigid_loop_update_count: int = 0
        self.dirty_reprojected_count: int = 0

    def has_entity(self, entity_id: str) -> bool:
        return entity_id in self._entities

    def _quantize(self, p_submap: np.ndarray, level: int = 0) -> tuple[int, int, int]:
        inv = 1.0 / math.ldexp(self.voxel_size_m, level)
        return (
            int(math.floor(float(p_submap[0]) * inv)),
            int(math.floor(float(p_submap[1]) * inv)),
            int(math.floor(float(p_submap[2]) * inv)),
        )

    def set_submap_pose(
        self,
        submap_id: str,
        T_world_submap: np.ndarray,
        *,
        pose_revision: int,
        published_ns: int = 0,
    ) -> None:
        T_copy = np.asarray(T_world_submap, dtype=np.float64).reshape(4, 4).copy()
        rev = int(pose_revision)
        history = self._submap_pose_history.setdefault(submap_id, {})
        if rev in history:
            known_ns, known_pose = history[rev]
            if known_ns != published_ns or not np.array_equal(known_pose, T_copy):
                raise ValueError(f"Conflicting submap pose revision {submap_id}/{rev}")
            return
        history[rev] = (int(published_ns), T_copy)
        cur = self._submap_poses.get(submap_id)
        if cur is None or rev >= cur[0]:
            self._submap_poses[submap_id] = (rev, T_copy)

    def resolve_submap_pose(
        self,
        submap_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> np.ndarray | None:
        hist = self._submap_pose_history.get(submap_id)
        if not hist:
            entry = self._submap_poses.get(submap_id)
            return entry[1] if entry is not None else None
        best_rev = -1
        best_T: np.ndarray | None = None
        for rev, (pub_ns, T_ws) in hist.items():
            if pose_revision is not None and rev > int(pose_revision):
                continue
            if as_of_ns is not None and pub_ns > int(as_of_ns):
                continue
            if rev >= best_rev:
                best_rev = rev
                best_T = T_ws
        if best_T is not None:
            return best_T
        if pose_revision is None and as_of_ns is None:
            entry = self._submap_poses.get(submap_id)
            return entry[1] if entry is not None else None
        return None

    def upsert_entity(
        self,
        *,
        entity_id: str,
        submap_id: str,
        p_submap: Sequence[float] | np.ndarray,
        radius_m: float = 0.35,
        extent_xyz: Sequence[float] | np.ndarray | None = None,
        rotation_submap_obb: np.ndarray | None = None,
        learned_ns: int = 0,
        pose_revision: int = 0,
    ) -> None:
        p = np.asarray(p_submap, dtype=np.float64).reshape(3).copy()
        extent = None
        rotation = None
        r_ent = max(0.0, float(radius_m))
        half_width = np.full(3, r_ent)
        if extent_xyz is not None:
            extent = np.asarray(extent_xyz, dtype=np.float64).reshape(3).copy()
            if np.any(extent < 0):
                raise ValueError("OBB extent must be nonnegative")
            rotation = (np.eye(3) if rotation_submap_obb is None else
                        np.asarray(rotation_submap_obb, dtype=float).reshape(3, 3).copy())
            half_width = np.abs(rotation) @ (extent / 2)
            r_ent = float(np.linalg.norm(extent)) / 2
        state = _VoxelEntityState(
            entity_id=entity_id,
            submap_id=submap_id,
            p_submap=p,
            radius_m=r_ent,
            extent_xyz=extent,
            rotation_submap_obb=rotation,
            learned_ns=int(learned_ns),
            pose_revision=int(pose_revision),
        )
        hist = self._entity_history.setdefault(entity_id, [])
        # 若已存在完全相同的 (learned_ns, pose_revision, submap_id) 条目则替换，
        # 同时在非刚性闭环下保留不同位姿修订版本的历史状态。
        replaced = False
        for i, prev_s in enumerate(hist):
            if (
                prev_s.learned_ns == state.learned_ns
                and prev_s.pose_revision == state.pose_revision
                and prev_s.submap_id == state.submap_id
            ):
                hist[i] = state
                replaced = True
                break
        if not replaced:
            hist.append(state)
            hist.sort(key=lambda s: (s.learned_ns, s.pose_revision))

        # 索引局部 AABB 覆盖的所有体素格；选择不小于其宽度的体素边长，
        # 可将单次插入限制在最多 8 个体素格内。
        lo, hi = p - half_width, p + half_width
        width_cells = max(1.0, 2.0 * float(half_width.max()) / self.voxel_size_m)
        level = math.ceil(math.log2(width_cells))
        low, high = self._quantize(lo, level), self._quantize(hi, level)
        buckets = self._buckets.setdefault(submap_id, {}).setdefault(level, {})
        for cell in product(*(range(a, b + 1) for a, b in zip(low, high))):
            buckets.setdefault(cell, set()).add(entity_id)
        # 该保守包络并集同时覆盖历史快照，以支撑因果前缀查询。
        if submap_id in self._bounds:
            old_lo, old_hi = self._bounds[submap_id]
            lo, hi = np.minimum(lo, old_lo), np.maximum(hi, old_hi)
        self._bounds[submap_id] = lo, hi

        latest = hist[-1]
        self._entities[entity_id] = latest
        self._entity_voxel[entity_id] = (
            latest.submap_id,
            self._quantize(latest.p_submap),
        )

    def set_entity_active(self, entity_id: str, *, learned_ns: int, active: bool) -> None:
        """发布某一时刻的最终存在状态，同时保留更早前缀的历史状态。"""
        history = self._activity.setdefault(entity_id, [])
        event = (int(learned_ns), bool(active))
        pos = bisect_right(history, (event[0], True))
        if pos and history[pos - 1][0] == event[0]:
            history[pos - 1] = event
        else:
            history.insert(pos, event)

    def _resolve_entity_state(
        self,
        entity_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> _VoxelEntityState | None:
        activity = self._activity.get(entity_id, [])
        pos = len(activity) if as_of_ns is None else bisect_right(activity, (as_of_ns, True))
        if pos and not activity[pos - 1][1]:
            return None
        hist = self._entity_history.get(entity_id)
        if not hist:
            return None
        chosen: _VoxelEntityState | None = None
        for st in hist:
            if as_of_ns is not None and st.learned_ns > int(as_of_ns):
                continue
            if pose_revision is not None and st.pose_revision > int(pose_revision):
                continue
            if chosen is None or (st.learned_ns, st.pose_revision) >= (
                chosen.learned_ns,
                chosen.pose_revision,
            ):
                chosen = st
        return chosen

    resolve_entity_state = _resolve_entity_state

    def on_loop_closure(
        self,
        submap_poses: dict[str, tuple[int, np.ndarray] | tuple[int, np.ndarray, int]],
        *,
        non_rigid_local_updates: dict[
            str,
            tuple[str, Sequence[float] | np.ndarray]
            | tuple[str, Sequence[float] | np.ndarray, int],
        ]
        | None = None,
        published_ns: int | None = None,
        batch_pose_revision: int | None = None,
    ) -> int:
        """按子图 O(1) 复杂度更新位姿，并完整保留各子图自身的 ``published_ns``。"""
        prepared = prepare_submap_poses(submap_poses, self._submap_pose_history, published_ns)
        dirty = []
        for eid, upd in (non_rigid_local_updates or {}).items():
            sid, position = upd[:2]
            if eid not in self._entities:
                continue
            timestamp = published_ns
            if len(upd) == 3:
                timestamp = upd[2]
            elif sid in prepared:
                timestamp = prepared[sid][2]
            if timestamp is None:
                raise ValueError("published_ns required for a local geometry update")
            vis_rev = (
                int(batch_pose_revision)
                if batch_pose_revision is not None
                else (
                    prepared[sid][0]
                    if sid in prepared
                    else max(
                        (
                            r
                            for r, (ts, _) in self._submap_pose_history.get(sid, {}).items()
                            if ts <= timestamp
                        ),
                        default=0,
                    )
                )
            )
            previous = self._resolve_entity_state(eid, as_of_ns=timestamp, pose_revision=vis_rev)
            if previous is not None:
                point = np.asarray(position, dtype=float).reshape(3)
                if not np.isfinite(point).all():
                    raise ValueError("Local geometry update requires finite coordinates")
                dirty.append((previous, sid, point, int(timestamp), vis_rev))

        for sid, (rev, pose, timestamp) in prepared.items():
            self.set_submap_pose(sid, pose, pose_revision=rev, published_ns=timestamp)
            self.rigid_loop_update_count += 1
        for previous, sid, position, timestamp, rev in dirty:
            self.upsert_entity(entity_id=previous.entity_id, submap_id=sid, p_submap=position,
                               radius_m=previous.radius_m, extent_xyz=previous.extent_xyz,
                               rotation_submap_obb=previous.rotation_submap_obb,
                               learned_ns=timestamp, pose_revision=rev)
        self.dirty_reprojected_count += len(dirty)
        return len(dirty)

    def resolve_world_xyz(
        self,
        entity_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> np.ndarray | None:
        st = self._resolve_entity_state(
            entity_id, as_of_ns=as_of_ns, pose_revision=pose_revision
        )
        if st is None:
            return None
        T_ws = self.resolve_submap_pose(
            st.submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision
        )
        if T_ws is None:
            return None
        return _transform_point(T_ws, st.p_submap)

    def distance_to_entity(
        self,
        entity_id: str,
        world_xyz: Sequence[float] | np.ndarray,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> float | None:
        """计算到可见实体表面的距离（包括召回半径之外的候选实体）。"""
        state = self._resolve_entity_state(entity_id, as_of_ns=as_of_ns, pose_revision=pose_revision)
        if state is None:
            return None
        pose = self.resolve_submap_pose(state.submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision)
        if pose is None:
            return None
        return state.distance_to(_inverse_transform_point(pose, world_xyz))

    def query_radius(
        self,
        world_xyz: Sequence[float] | np.ndarray,
        radius_m: float,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        allowed_entity_ids: set[str] | None = None,
    ) -> list[tuple[str, float, int]]:
        """通过子图局部体素桶查找世界坐标系下位于 radius_m 范围内的实体。

        返回 ``(entity_id, distance_to_surface_m, learned_ns)``；实体内部距离为 0。
        """
        q_world = np.asarray(world_xyz, dtype=np.float64).reshape(3)
        r = float(radius_m)
        if not math.isfinite(r) or r < 0:
            raise ValueError("radius_m must be finite and nonnegative")
        results = []
        self.last_submaps_visited = 0
        self.last_buckets_visited = 0
        for sid, levels in self._buckets.items():
            pose = self.resolve_submap_pose(sid, as_of_ns=as_of_ns, pose_revision=pose_revision)
            if pose is None:
                continue
            q = _inverse_transform_point(pose, q_world)
            lo, hi = self._bounds[sid]
            if np.linalg.norm(q - np.clip(q, lo, hi)) > r:
                continue
            self.last_submaps_visited += 1
            candidates = set()
            for level, buckets in levels.items():
                low = self._quantize(np.maximum(q - r, lo), level)
                high = self._quantize(np.minimum(q + r, hi), level)
                ranges = [range(a, b + 1) for a, b in zip(low, high)]
                cell_count = math.prod(len(axis) for axis in ranges)
                if cell_count <= len(buckets):
                    self.last_buckets_visited += cell_count
                    for cell in product(*ranges):
                        candidates.update(buckets.get(cell, ()))
                else:
                    self.last_buckets_visited += len(buckets)
                    for cell, entities in buckets.items():
                        if all(v in axis for v, axis in zip(cell, ranges)):
                            candidates.update(entities)
            if allowed_entity_ids is not None:
                candidates.intersection_update(allowed_entity_ids)
            for eid in candidates:
                state = self._resolve_entity_state(eid, as_of_ns=as_of_ns, pose_revision=pose_revision)
                if state is None or state.submap_id != sid:
                    continue
                distance = state.distance_to(q)
                if distance <= r:
                    results.append((eid, distance, state.learned_ns))
        results.sort(key=lambda item: (item[1], item[0]))
        return results
