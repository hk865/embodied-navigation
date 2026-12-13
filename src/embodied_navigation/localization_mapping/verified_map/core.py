"""以追加日志为事实源的地图会话，写者锁与读快照的发布锁相互独立。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from threading import Lock
from typing import Optional

from ..semantic_mapping.memory_ir.codec import decode_event, encode_event, payload
from ..semantic_mapping.memory_ir.events import ObservationEvent, SubmapPoseEvent, available_ns
from ..semantic_mapping.memory_ir.log import SpatioTemporalMemoryLog
from ..semantic_mapping.memory_ir.map_events import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, LocalSurfaceSupportEvent, MapDerivedEvent,
)
from .lifecycle import LifecycleConfig
from .projection import Projection, identifier, snapshot_changes
from .storage import MapStorage, digest
from .types import (
    CommitReceipt, FrameEvidenceBatch, MapChanges, PoseRevisionBatch, SnapshotKey, Vec3,
    VerifiedMapSnapshot, immutable,
)


@dataclass(frozen=True)
class MapSettings:
    frame_id: str
    clock_id: str
    grid_origin_W: Vec3
    voxel_m: float
    recent_obstacle_ns: int
    lifecycle: LifecycleConfig


def event_as(value, kind):
    """从并行生产者的结构化本地值复制字段，使用权威事件的输入校验。"""
    if isinstance(value, kind):
        return value
    row = payload(value)
    if not isinstance(row, dict):
        raise TypeError(f"expected {kind.__name__}")
    return decode_event({"type": kind.__name__, "fields": row})


def conclusions(projection):
    claims = {}
    for target, generation, transition, evidence in projection.transitions:
        ref = transition.evidence
        ids = tuple(dict.fromkeys(item.event_id for item in evidence[:transition.evidence_count]))
        slot = (target, generation, "state_transition", ref.event_id)
        claims[slot] = (ref.observed_ns, ids, dict(before=transition.before, after=transition.after))
    for obj in projection.snapshot.objects:
        if obj.state == "evicted":
            values = payload(obj)
            values.pop("evidence")
            ids = tuple(dict.fromkeys(item.event_id for item in obj.evidence))
            claims[obj.entity_id, obj.generation, "object_handoff", ""] = (obj.tau_last_ns, ids, values)
    return claims


def _apply_derived_updates(projection, prefix, batch_id, published_end,
                           previous_claims=None, previous_end=None, synced=False):
    """增量或全量推导地图结论事件，并返回更新后的结论缓存。"""
    new_facts = tuple(e for e in prefix.events_from(published_end)
                      if isinstance(e, SubmapPoseEvent) or hasattr(e, "evidence"))
    if (previous_claims is not None and previous_end is not None and synced
            and projection.dirty_claim_keys is not None):
        external_events = {}
        for event in prefix.events_from(previous_end):
            if isinstance(event, MapDerivedEvent) and event.event_id.startswith("map-conclusion-"):
                external_events[event.payload["claim_key"]] = event
        candidate_keys = projection.dirty_claim_keys | external_events.keys()
        if not candidate_keys:
            return [], previous_claims
        next_claims = dict(previous_claims)
        next_claims.update(external_events)
        pose_basis = projection.pose_basis
        refs = projection.evidence_refs
        claims_map = projection.claims
        changes = []
        for claim_key in sorted(k for k in candidate_keys if k in claims_map):
            slot, stamp, sources, values = claims_map[claim_key]
            target, generation, kind, _ = slot
            before = next_claims.get(claim_key)
            if (before and before.evidence_kind == kind and before.source_event_ids == sources
                    and payload(before.payload) == payload(values)):
                continue
            replaced = (before.event_id,) if before else ()
            event_id = identifier("map-conclusion", batch_id, slot, sources, replaced)
            basis = [pose_basis[refs[s].anchor_id] for s in sources]
            learned = max([stamp, *(refs[s].learned_ns for s in sources), *(ts for ts, _ in basis)])
            revision = max((r for _, r in basis), default=0)
            if before:
                learned = max(learned, before.learned_ns)
                revision = max(revision, before.basis_pose_revision)
            derived = MapDerivedEvent(event_id, sources, target, generation, kind, stamp,
                                      learned, revision, replaced, dict(values))
            changes.append(derived)
            next_claims[claim_key] = derived
        for claim_key in sorted(k for k in candidate_keys if k not in claims_map):
            before = next_claims.get(claim_key)
            if before is None or before.evidence_kind == "retracted":
                continue
            learned = max([before.learned_ns, *(available_ns(e) for e in new_facts)])
            revision = max([before.basis_pose_revision, *(e.pose_revision for e in new_facts
                                                            if isinstance(e, SubmapPoseEvent))])
            causes = tuple(e.evidence.event_id for e in new_facts if hasattr(e, "evidence"))
            retracted = MapDerivedEvent(
                identifier("map-conclusion", batch_id, before.event_id), causes, before.target_id,
                before.generation, "retracted", before.effective_ns, learned, revision,
                (before.event_id,), {"claim_key": claim_key},
            )
            changes.append(retracted)
            next_claims[claim_key] = retracted
        return changes, next_claims

    previous = {}
    refs, poses, pose_basis = {}, {}, {}
    for event in prefix:
        if isinstance(event, SubmapPoseEvent) and poses.get(event.submap_id) != event.T_world_submap:
            poses[event.submap_id] = event.T_world_submap
            pose_basis[event.submap_id] = (event.published_ns, event.pose_revision)
        elif hasattr(event, "evidence"):
            refs[event.evidence.event_id] = event.evidence
        if isinstance(event, MapDerivedEvent) and event.event_id.startswith("map-conclusion-"):
            previous[event.payload["claim_key"]] = event
    next_claims = dict(previous)
    changes = []
    for slot, (stamp, sources, values) in conclusions(projection).items():
        target, generation, kind, _ = slot
        claim_key = identifier("claim", *slot)
        values["claim_key"] = claim_key
        before = previous.pop(claim_key, None)
        if (before and before.evidence_kind == kind and before.source_event_ids == sources
                and payload(before.payload) == payload(values)):
            continue
        replaced = (before.event_id,) if before else ()
        event_id = identifier("map-conclusion", batch_id, slot, sources, replaced)
        basis = [pose_basis[refs[s].anchor_id] for s in sources]
        learned = max([stamp, *(refs[s].learned_ns for s in sources), *(ts for ts, _ in basis)])
        revision = max((r for _, r in basis), default=0)
        if before:
            learned = max(learned, before.learned_ns)
            revision = max(revision, before.basis_pose_revision)
        derived = MapDerivedEvent(event_id, sources, target, generation, kind, stamp,
                                  learned, revision, replaced, values)
        changes.append(derived)
        next_claims[claim_key] = derived
    for claim_key, before in previous.items():
        if before.evidence_kind == "retracted":
            continue
        learned = max([before.learned_ns, *(available_ns(e) for e in new_facts)])
        revision = max([before.basis_pose_revision, *(e.pose_revision for e in new_facts
                                                        if isinstance(e, SubmapPoseEvent))])
        causes = tuple(e.evidence.event_id for e in new_facts if hasattr(e, "evidence"))
        retracted = MapDerivedEvent(
            identifier("map-conclusion", batch_id, before.event_id), causes, before.target_id,
            before.generation, "retracted", before.effective_ns, learned, revision,
            (before.event_id,), {"claim_key": claim_key},
        )
        changes.append(retracted)
        next_claims[claim_key] = retracted
    return changes, next_claims


def derived_updates(projection, prefix, batch_id, published_end):
    changes, _ = _apply_derived_updates(projection, prefix, batch_id, published_end)
    return changes


class VerifiedMapCore:
    """一个地图会话的写入所有者，可与语义和 4D 消费者共享同一日志。"""

    def __init__(self, map_id, session_id, *, epoch=0, frame_id="map", clock_id="monotonic",
                 grid_origin_W=(0., 0., 0.), voxel_m=0.15, recent_obstacle_ns=1_000_000_000,
                 config=LifecycleConfig(), memory_log=None, storage_dir=None, storage_mode="loose"):
        origin = tuple(map(float, grid_origin_W))
        if (not all((map_id, session_id, frame_id, clock_id)) or epoch < 0 or len(origin) != 3
                or not all(map(isfinite, origin)) or not isfinite(voxel_m) or voxel_m <= 0
                or recent_obstacle_ns < 0):
            raise ValueError("invalid map session or grid configuration")
        self.settings = MapSettings(frame_id, clock_id, origin, float(voxel_m), recent_obstacle_ns, config)
        self.map_id, self.session_id, self.epoch = map_id, session_id, epoch
        self.config_digest = digest(payload(self.settings))
        self.memory_log = memory_log if memory_log is not None else SpatioTemporalMemoryLog()
        self._writer, self._publish = Lock(), Lock()
        self._receipts = {}
        self._blocks = {}
        self._saved_offset = 0
        self._parents = {}
        self._derived_claims = {}
        self._derived_end = 0
        self._derived_synced = False
        self.storage = None
        if storage_dir is not None:
            identity = dict(map_id=map_id, session_id=session_id, epoch=epoch,
                            config_digest=self.config_digest, settings=payload(self.settings))
            self.storage = MapStorage(storage_dir, identity, storage_mode=storage_mode)
            self._recover()
        prefix = self.memory_log.slice()
        self._projection = self._historical(prefix)
        self._blocks.update(self._projection.blocks)
        for event in prefix:
            if isinstance(event, MapDerivedEvent) and event.event_id.startswith("map-conclusion-"):
                self._derived_claims[event.payload["claim_key"]] = event
        self._derived_end = prefix.end_offset
        active_derived = {k for k, ev in self._derived_claims.items() if ev.evidence_kind != "retracted"}
        self._derived_synced = active_derived == set(self._projection.claims.keys())

    def _recover(self):
        for entry, events in self.storage.recover():
            cursor = self._saved_offset
            for end in entry["boundaries"]:
                count = end - cursor
                if count <= 0 or count > len(events):
                    raise ValueError("invalid archived transaction boundary")
                if len(self.memory_log) >= end:
                    existing = self.memory_log.slice(end_offset=end)
                    if tuple(existing.events_from(cursor)) != events[:count]:
                        raise ValueError("shared ledger diverges from durable map")
                else:
                    if len(self.memory_log) != cursor:
                        raise ValueError("shared ledger ends inside an archived transaction")
                    self.memory_log.append_batch(events[:count])
                events = events[count:]
                cursor = end
            if events or cursor != entry["end_offset"]:
                raise ValueError("map manifest and event block lengths disagree")
            parent = entry["publication_parent"]
            if cursor != parent:
                self._parents[cursor] = parent
            self._saved_offset = cursor
            receipt = CommitReceipt(entry["batch_id"], cursor, entry["pose_revision"], "committed")
            self._receipts[receipt.batch_id] = entry["fingerprint"], receipt

    def _pose_watermarks(self, prefix, previous=None):
        """增量计算前缀内子图位姿的最大修订号与最大发布时间。"""
        if previous is not None and previous.can_extend(prefix):
            revision = previous.pose_revision
            max_pub = previous.max_pose_published_ns
            for event in prefix.events_from(previous.source_end_offset):
                if isinstance(event, SubmapPoseEvent):
                    if event.pose_revision > revision:
                        revision = event.pose_revision
                    if event.published_ns > max_pub:
                        max_pub = event.published_ns
            return revision, max_pub
        revision = 0
        max_pub = -1
        for event in prefix:
            if isinstance(event, SubmapPoseEvent):
                if event.pose_revision > revision:
                    revision = event.pose_revision
                if event.published_ns > max_pub:
                    max_pub = event.published_ns
        return revision, max_pub

    def _key(self, prefix, previous=None):
        visible_ns, _ = prefix.version
        if previous is not None and previous.can_extend(prefix):
            revision = previous.pose_revision
            for event in prefix.events_from(previous.source_end_offset):
                if isinstance(event, SubmapPoseEvent) and event.pose_revision > revision:
                    revision = event.pose_revision
        else:
            revision = max((p.pose_revision for p in prefix if isinstance(p, SubmapPoseEvent)), default=0)
        return SnapshotKey(self.map_id, self.session_id, self.epoch, prefix.end_offset,
                           visible_ns if prefix.as_of_ns is None else prefix.as_of_ns, revision,
                           self.config_digest)

    def _historical(self, prefix):
        end = prefix.end_offset
        parent = None
        if end:
            last = self._parents.get(end)
            if last is None:
                last = max(b for b in self.memory_log.commit_boundaries if b < end)
            prior = self.memory_log.slice(prefix.as_of_ns, prefix.pose_revision, end_offset=last)
            parent = Projection().build(prior, self._key(prior), self.settings)
        return Projection().build(prefix, self._key(prefix, parent), self.settings, parent)

    def latest(self) -> VerifiedMapSnapshot:
        with self._publish:
            return self._projection.snapshot

    def member_block(self, block_id):
        """按不可变成员引用提取原始或精确重分桶后的局部点。"""
        with self._publish:
            members = self._blocks.get(block_id)
        if members is not None:
            return members
        if self.storage is None:
            raise KeyError(block_id)
        return immutable(self.storage.get_block(block_id))

    def slice(self, as_of_ns: int, pose_revision: int, *,
              end_offset: Optional[int] = None) -> VerifiedMapSnapshot:
        latest = self.latest()
        end = latest.key.end_offset if end_offset is None else end_offset
        if end > latest.key.end_offset:
            raise ValueError("requested prefix is not yet published")
        if (as_of_ns, pose_revision, end) == (latest.key.as_of_ns, latest.key.pose_revision,
                                              latest.key.end_offset):
            return latest
        prefix = self.memory_log.slice(as_of_ns, pose_revision, end_offset=end)
        projection = self._historical(prefix)
        with self._publish:
            self._blocks.update(projection.blocks)
        return projection.snapshot

    def changes(self, since: SnapshotKey, until: SnapshotKey) -> MapChanges:
        identity = (self.map_id, self.session_id, self.epoch, self.config_digest)
        if any((key.map_id, key.session_id, key.epoch, key.config_digest) != identity
               for key in (since, until)):
            return MapChanges(since, until, (), (), (), full_refresh=True)
        if since.end_offset > until.end_offset:
            raise ValueError("reversed commit range")
        snapshots = [self.slice(key.as_of_ns, key.pose_revision, end_offset=key.end_offset)
                     for key in (since, until)]
        if any(s.key != k for s, k in zip(snapshots, (since, until))):
            raise ValueError("unavailable snapshot revision")
        return snapshot_changes(*snapshots)

    def submit_frame(self, batch: FrameEvidenceBatch) -> CommitReceipt:
        if (batch.map_id, batch.session_id) != (self.map_id, self.session_id) or not batch.capture_id:
            raise ValueError("frame session or capture mismatch")
        events = [event_as(obs, ObservationEvent) for obs in batch.observations]
        for items, kind in ((batch.local_support, LocalSurfaceSupportEvent),
                            (batch.ray_blocks, LocalRayBlockEvent),
                            (batch.object_measurements, LocalObjectMeasurementEvent)):
            for item in items:
                fact = event_as(item, kind)
                if fact.evidence.capture_id != batch.capture_id:
                    raise ValueError("frame mixes capture identities")
                events.append(fact)
        fingerprint = digest(["frame", batch.capture_id, [encode_event(e) for e in events]])
        return self._commit(batch.batch_id, fingerprint, events)

    def publish_poses(self, batch: PoseRevisionBatch) -> CommitReceipt:
        poses = dict(batch.anchor_poses)
        if not poses or batch.pose_revision <= batch.base_pose_revision or not batch.source:
            raise ValueError("empty or non-monotonic pose batch")
        events = [SubmapPoseEvent(anchor, batch.pose_revision, batch.published_ns, poses[anchor])
                  for anchor in sorted(poses)]
        fingerprint = digest(["poses", batch.base_pose_revision, batch.source,
                              [encode_event(e) for e in events]])
        return self._commit(batch.batch_id, fingerprint, events, batch.base_pose_revision)

    def _commit(self, batch_id, fingerprint, events, base_revision=None):
        if not batch_id or not events:
            raise ValueError("empty map batch")
        with self._writer:
            if batch_id in self._receipts:
                known, receipt = self._receipts[batch_id]
                if known != fingerprint:
                    raise ValueError(f"conflicting batch: {batch_id}")
                return receipt
            while True:
                draft = self.memory_log.fork()
                start = len(draft)
                base = draft.slice()
                old = self._projection
                if base_revision is not None:
                    base_rev, max_pub = self._pose_watermarks(base, old)
                    if base_revision != base_rev:
                        raise ValueError("stale base pose revision")
                    if max_pub > events[0].published_ns:
                        raise ValueError("pose publication time precedes earlier revision")
                inserted = draft.append_batch(events)
                prefix = draft.slice()
                projection = Projection().build(prefix, self._key(prefix, old), self.settings, old)
                updates, next_derived_claims = _apply_derived_updates(
                    projection, prefix, batch_id, old.snapshot.key.end_offset,
                    previous_claims=self._derived_claims, previous_end=self._derived_end,
                    synced=self._derived_synced,
                )
                batch = (*inserted, *draft.append_batch(updates))
                with self.memory_log.staging() as staged:
                    if len(staged) != start:
                        continue
                    staged.append_batch(batch)
                    end = len(staged)
                    key = replace(projection.snapshot.key, end_offset=end)
                    coverage = replace(projection.snapshot.coverage, evidence_watermark=end)
                    projection.snapshot = (old.snapshot if old.snapshot.key == key
                                           else replace(projection.snapshot, key=key, coverage=coverage))
                    for block, members in projection.added_blocks.items():
                        existing = self._blocks.get(block)
                        if existing is not None and members != existing:
                            raise ValueError(f"conflicting member block: {block}")
                    if self.storage is not None:
                        prefix = staged.slice()
                        for block, members in projection.added_fragments.items():
                            if block not in self._blocks:
                                self.storage.put_block(members)
                        self.storage.commit(batch_id, fingerprint, end, key.pose_revision,
                                            prefix.events_from(self._saved_offset),
                                            [b for b in staged.commit_boundaries if b > self._saved_offset],
                                            old.snapshot.key.end_offset)
                with self._publish:
                    if end != old.snapshot.key.end_offset:
                        self._parents[end] = old.snapshot.key.end_offset
                    self._blocks.update(projection.added_blocks)
                    self._projection = projection
                self._derived_claims = next_derived_claims
                self._derived_end = end
                self._derived_synced = True
                self._saved_offset = end
                receipt = CommitReceipt(batch_id, end, key.pose_revision, "committed")
                self._receipts[batch_id] = fingerprint, receipt
                return receipt

    def flush(self) -> None:
        """等待持久层完成在途写盘。"""
        if self.storage is not None:
            self.storage.flush()

    def close(self) -> None:
        """刷盘并关闭持久层资源。"""
        if self.storage is not None:
            self.storage.close()
