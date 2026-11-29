"""Pose-invariant appearance matrix and submap-local voxel spatial indices."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..causal_memory import CausalMemoryLedger, InstanceObservationLink
from ._common import _inverse_transform_point, _l2_normalize, _transform_point


@dataclass(frozen=True)
class AppearanceEntry:
    """Pose-invariant visual feature entry keyed by observation_id."""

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
    """Exact O(Nd) pose-invariant appearance index keyed by observation_id.

    Design invariants:
    - Vectors contain only visual embeddings; caller-supplied metadata flagged
      as containing world coordinates is explicitly rejected.
    - Re-indexing the same ``appearance_key`` is idempotent and does not trigger
      recomputation.
    - Loop-closure ``pose_revision`` upgrades perform 0 vector recomputations.
    """

    def __init__(self) -> None:
        self._entries: dict[str, AppearanceEntry] = {}
        self._obs_to_keys: dict[str, list[str]] = {}
        self._entity_to_keys: dict[str, list[str]] = {}
        self._ordered_keys: list[str] = []
        self._matrix_cache: np.ndarray | None = None
        self._matrix_dim: int | None = None
        self.recompute_count: int = 0
        self.last_rebound_count: int = 0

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
        """Registers an appearance vector. Returns True if newly added."""
        if contains_world_coords:
            raise ValueError(
                "World coordinates must never be concatenated into appearance vectors"
            )
        if not appearance_key or not observation_id:
            raise ValueError("appearance_key and observation_id are required")
        if appearance_key in self._entries:
            return False

        normed = _l2_normalize(vector)
        if self._matrix_dim is None:
            self._matrix_dim = int(normed.size)
        elif int(normed.size) != self._matrix_dim:
            raise ValueError(
                f"Appearance dimension mismatch: expected {self._matrix_dim}, got {normed.size}"
            )

        hist_tuple = tuple(sorted((int(ts), str(eid)) for ts, eid in binding_history))
        if not hist_tuple and entity_id:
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
        self._ordered_keys.append(appearance_key)
        self._obs_to_keys.setdefault(observation_id, []).append(appearance_key)
        if entity_id:
            self._entity_to_keys.setdefault(entity_id, []).append(appearance_key)
        self._matrix_cache = None
        return True

    def sync_from_ledger(
        self,
        ledger: CausalMemoryLedger,
        *,
        as_of_ns: int | None = None,
        entity_by_observation: dict[str, str] | None = None,
        entity_by_appearance_key: dict[str, str] | None = None,
        entity_by_crop: dict[tuple[str, str], str] | None = None,
    ) -> int:
        """Incrementally indexes & re-binds appearance vectors without recompute."""
        added = 0
        rebound = 0
        prefix = ledger.query_prefix(as_of_ns=as_of_ns)
        obs_events: dict[str, list[tuple[int, str]]] = {}
        app_events: dict[str, list[tuple[int, str]]] = {}
        crop_events: dict[tuple[str, str], list[tuple[int, str]]] = {}

        for inst in prefix.get("instances", ()):
            if isinstance(inst, InstanceObservationLink):
                inst_nid = f"inst:{inst.instance_id}"
                l_ns = int(inst.learned_ns)
                obs_events.setdefault(inst.observation_id, []).append((l_ns, inst_nid))
                if inst.appearance_key:
                    app_events.setdefault(inst.appearance_key, []).append((l_ns, inst_nid))
            elif isinstance(inst, dict):
                iid = str(inst.get("instance_id", ""))
                if not iid:
                    continue
                inst_nid = f"inst:{iid}"
                for h in inst.get("history", ()):
                    h_oid = str(h.get("observation_id", ""))
                    h_ns = int(h.get("learned_ns", 0))
                    obs_events.setdefault(h_oid, []).append((h_ns, inst_nid))
                    h_app = h.get("appearance_key")
                    if h_app:
                        h_app_s = str(h_app)
                        app_events.setdefault(h_app_s, []).append((h_ns, inst_nid))
                        if "::" in h_app_s:
                            _, c_id = h_app_s.split("::", 1)
                            crop_events.setdefault((h_oid, c_id), []).append((h_ns, inst_nid))

        # Construct causal transition timeline for whole-frame fallback:
        # [ts_first -> inst_A], and if a second instance arrives at ts_multi -> "".
        obs_timelines: dict[str, tuple[tuple[int, str], ...]] = {}
        for oid, evs in obs_events.items():
            evs_sorted = sorted(evs, key=lambda x: (x[0], x[1]))
            seen_insts: set[str] = set()
            tl: list[tuple[int, str]] = []
            for ts, inst_nid in evs_sorted:
                prev_cnt = len(seen_insts)
                seen_insts.add(inst_nid)
                if prev_cnt == 0 and len(seen_insts) == 1:
                    tl.append((ts, inst_nid))
                elif prev_cnt == 1 and len(seen_insts) >= 2:
                    tl.append((ts, ""))
                    break
            obs_timelines[oid] = tuple(tl)

        def _compact_timeline(evs: list[tuple[int, str]]) -> tuple[tuple[int, str], ...]:
            tl: list[tuple[int, str]] = []
            for ts, eid in sorted(evs, key=lambda x: (x[0], x[1])):
                if not tl or tl[-1][1] != eid:
                    tl.append((ts, eid))
            return tuple(tl)

        app_timelines = {k: _compact_timeline(v) for k, v in app_events.items()}
        crop_timelines = {k: _compact_timeline(v) for k, v in crop_events.items()}

        for app_key in prefix.get("appearance_keys", ()):
            rec = ledger._appearance_index.get(app_key)
            if rec is None:
                continue
            if as_of_ns is not None and int(rec.produced_ns) > int(as_of_ns):
                continue

            if rec.appearance_key in app_timelines:
                tl = app_timelines[rec.appearance_key]
            elif rec.crop_id and (rec.observation_id, rec.crop_id) in crop_timelines:
                tl = crop_timelines[(rec.observation_id, rec.crop_id)]
            elif entity_by_appearance_key and rec.appearance_key in entity_by_appearance_key:
                tl = ((int(rec.produced_ns), entity_by_appearance_key[rec.appearance_key]),)
            elif entity_by_crop and rec.crop_id and (rec.observation_id, rec.crop_id) in entity_by_crop:
                tl = ((int(rec.produced_ns), entity_by_crop[(rec.observation_id, rec.crop_id)]),)
            elif rec.observation_id in obs_timelines:
                tl = obs_timelines[rec.observation_id]
            elif entity_by_observation and rec.observation_id in entity_by_observation:
                tl = ((int(rec.produced_ns), entity_by_observation[rec.observation_id]),)
            else:
                tl = ()

            resolved_entity, resolved_link_ns = (tl[-1][1], tl[-1][0]) if tl else ("", 0)

            existing = self._entries.get(app_key)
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
                    self._entries[app_key] = AppearanceEntry(
                        appearance_key=existing.appearance_key,
                        observation_id=existing.observation_id,
                        frame_id=existing.frame_id,
                        feature_model_ver=existing.feature_model_ver,
                        produced_ns=existing.produced_ns,
                        vector=existing.vector,
                        entity_id=resolved_entity,
                        source_label=existing.source_label,
                        crop_id=existing.crop_id,
                        entity_learned_ns=int(resolved_link_ns),
                        binding_history=tl,
                    )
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

    def _ensure_matrix(self) -> np.ndarray | None:
        if not self._ordered_keys:
            return None
        if self._matrix_cache is None:
            rows = [self._entries[k].vector for k in self._ordered_keys]
            self._matrix_cache = np.vstack(rows).astype(np.float32)
        return self._matrix_cache

    @staticmethod
    def entity_binding_at(
        entry: AppearanceEntry, as_of_ns: int | None = None
    ) -> tuple[str, int]:
        """Returns ``(entity_id, binding_learned_ns)`` visible at ``as_of_ns``."""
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
        """Returns entity_id visible at ``as_of_ns`` ("" if unbound or cleared)."""
        return cls.entity_binding_at(entry, as_of_ns)[0]

    @classmethod
    def sanitized_entry_at(
        cls, entry: AppearanceEntry, as_of_ns: int | None = None
    ) -> AppearanceEntry:
        """Returns entry view whose entity_id respects ``as_of_ns`` (reusing ``vector``)."""
        if as_of_ns is None:
            return entry
        eid, l_ns = cls.entity_binding_at(entry, as_of_ns)
        if eid == entry.entity_id and l_ns == entry.entity_learned_ns:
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
    ) -> list[tuple[AppearanceEntry, float]]:
        """Exact O(Nd) dense cosine similarity search under causal prefix."""
        mat = self._ensure_matrix()
        if mat is None or top_k <= 0:
            return []
        q = _l2_normalize(query_vector)
        if int(q.size) != int(mat.shape[1]):
            raise ValueError(
                f"Query dimension mismatch: expected {mat.shape[1]}, got {q.size}"
            )
        scores = mat @ q  # Exact dense cosine O(Nd)

        hits: list[tuple[AppearanceEntry, float]] = []
        for idx, key in enumerate(self._ordered_keys):
            entry = self._entries[key]
            if as_of_ns is not None and entry.produced_ns > int(as_of_ns):
                continue
            if feature_model_ver and entry.feature_model_ver != feature_model_ver:
                continue
            if (
                allowed_observation_ids is not None
                and entry.observation_id not in allowed_observation_ids
            ):
                continue
            view = self.sanitized_entry_at(entry, as_of_ns)
            if allowed_entity_ids is not None and view.entity_id not in allowed_entity_ids:
                continue
            hits.append((view, float(scores[idx])))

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
    learned_ns: int
    pose_revision: int


class SubmapLocalVoxelIndex:
    """Submap-local voxel hash avoiding global voxel rebuilds on loop closure."""

    def __init__(self, voxel_size_m: float = 0.75) -> None:
        if voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be > 0")
        self.voxel_size_m = float(voxel_size_m)
        self._submap_poses: dict[str, tuple[int, np.ndarray]] = {}
        self._submap_pose_history: dict[str, dict[int, tuple[int, np.ndarray]]] = {}
        self._entities: dict[str, _VoxelEntityState] = {}
        self._entity_history: dict[str, list[_VoxelEntityState]] = {}
        self._entity_voxel: dict[str, tuple[str, tuple[int, int, int]]] = {}
        self._entity_all_voxels: dict[str, set[tuple[str, tuple[int, int, int]]]] = {}
        self._buckets: dict[str, dict[tuple[int, int, int], set[str]]] = {}
        self._submap_max_radius: dict[str, float] = {}
        self.rigid_loop_update_count: int = 0
        self.dirty_reprojected_count: int = 0

    def _quantize(self, p_submap: np.ndarray) -> tuple[int, int, int]:
        inv = 1.0 / self.voxel_size_m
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
        self._submap_pose_history.setdefault(submap_id, {})[rev] = (int(published_ns), T_copy)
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
        learned_ns: int = 0,
        pose_revision: int = 0,
    ) -> None:
        p = np.asarray(p_submap, dtype=np.float64).reshape(3).copy()
        r_ent = float(max(0.05, radius_m))
        state = _VoxelEntityState(
            entity_id=entity_id,
            submap_id=submap_id,
            p_submap=p,
            radius_m=r_ent,
            learned_ns=int(learned_ns),
            pose_revision=int(pose_revision),
        )
        hist = self._entity_history.setdefault(entity_id, [])
        # Replace exact (learned_ns, pose_revision, submap_id) entry if already recorded,
        # preserving distinct pose revisions across non-rigid loop closures.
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

        self._submap_max_radius[submap_id] = max(
            self._submap_max_radius.get(submap_id, 0.0), r_ent
        )

        # Sync ALL historical + latest bucket memberships without corrupting latest state
        # if an older state is re-inserted after a newer one.
        desired_voxels = {
            (s.submap_id, self._quantize(s.p_submap)) for s in hist
        }
        prev_voxels = self._entity_all_voxels.get(entity_id, set())
        for old_submap, old_voxel in prev_voxels - desired_voxels:
            bucket = self._buckets.get(old_submap, {}).get(old_voxel)
            if bucket is not None:
                bucket.discard(entity_id)
        for new_submap, new_voxel in desired_voxels - prev_voxels:
            self._buckets.setdefault(new_submap, {}).setdefault(new_voxel, set()).add(
                entity_id
            )
        self._entity_all_voxels[entity_id] = desired_voxels

        latest = hist[-1]
        self._entities[entity_id] = latest
        self._entity_voxel[entity_id] = (
            latest.submap_id,
            self._quantize(latest.p_submap),
        )

    def _resolve_entity_state(
        self,
        entity_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> _VoxelEntityState | None:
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
    ) -> int:
        """O(1)-per-submap pose update preserving each submap's own ``published_ns``."""
        submap_pub_ns: dict[str, int] = {}
        for submap_id, entry in submap_poses.items():
            if len(entry) >= 3:
                rev, T_world_submap, entry_pub_ns = int(entry[0]), entry[1], int(entry[2])
            else:
                rev, T_world_submap = int(entry[0]), entry[1]
                existing_pub = (
                    self._submap_pose_history.get(submap_id, {}).get(rev, (0, None))[0]
                )
                entry_pub_ns = int(published_ns) if published_ns is not None else int(existing_pub)
            self.set_submap_pose(
                submap_id, T_world_submap, pose_revision=rev, published_ns=entry_pub_ns
            )
            submap_pub_ns[submap_id] = entry_pub_ns
            self.rigid_loop_update_count += 1

        reprojected = 0
        fallback_pub_ns = int(published_ns) if published_ns is not None else 0
        if non_rigid_local_updates:
            for entity_id, upd in non_rigid_local_updates.items():
                if len(upd) >= 3:
                    submap_id, p_submap_new, upd_ns = upd[0], upd[1], int(upd[2])
                else:
                    submap_id, p_submap_new = upd[0], upd[1]
                    upd_ns = submap_pub_ns.get(submap_id, fallback_pub_ns)
                prev = self._entities.get(entity_id)
                if prev is None:
                    continue
                if submap_id in submap_poses:
                    rev = int(submap_poses[submap_id][0])
                elif submap_id in self._submap_poses:
                    rev = int(self._submap_poses[submap_id][0])
                else:
                    rev = int(prev.pose_revision)
                eff_ns = max(prev.learned_ns, upd_ns)
                self.upsert_entity(
                    entity_id=entity_id,
                    submap_id=submap_id,
                    p_submap=p_submap_new,
                    radius_m=prev.radius_m,
                    learned_ns=eff_ns,
                    pose_revision=rev,
                )
                reprojected += 1
                self.dirty_reprojected_count += 1
        return reprojected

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

    def query_radius(
        self,
        world_xyz: Sequence[float] | np.ndarray,
        radius_m: float,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        allowed_entity_ids: set[str] | None = None,
    ) -> list[tuple[str, float, int]]:
        """Finds entities within radius_m in world coordinates via submap-local buckets.

        Returns list of ``(entity_id, dist_m, learned_ns)``.
        """
        q_world = np.asarray(world_xyz, dtype=np.float64).reshape(3)
        r = float(max(0.05, radius_m))
        results: list[tuple[str, float, int]] = []

        for submap_id, submap_buckets in self._buckets.items():
            T_ws = self.resolve_submap_pose(
                submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision
            )
            if T_ws is None:
                continue
            q_local = _inverse_transform_point(T_ws, q_world)
            cx, cy, cz = self._quantize(q_local)
            max_ent_r = self._submap_max_radius.get(submap_id, 0.35)
            step = int(math.ceil((r + max_ent_r) / self.voxel_size_m)) + 1
            seen_in_submap: set[str] = set()
            for dx in range(-step, step + 1):
                for dy in range(-step, step + 1):
                    for dz in range(-step, step + 1):
                        candidates = submap_buckets.get((cx + dx, cy + dy, cz + dz))
                        if not candidates:
                            continue
                        for eid in candidates:
                            if eid in seen_in_submap:
                                continue
                            seen_in_submap.add(eid)
                            if allowed_entity_ids is not None and eid not in allowed_entity_ids:
                                continue
                            st = self._resolve_entity_state(
                                eid, as_of_ns=as_of_ns, pose_revision=pose_revision
                            )
                            if st is None or st.submap_id != submap_id:
                                continue
                            dist = float(np.linalg.norm(st.p_submap - q_local))
                            if dist <= r + st.radius_m:
                                results.append((eid, dist, st.learned_ns))
        results.sort(key=lambda item: (item[1], item[0]))
        return results
