"""为不可变事实、历史事务边界及兼容账本提供可逆的归档格式。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass

from ...verified_map.types import AnchorContribution, EvidenceRef
from .events import EntityObservationEvent, ObservationEvent, StateTransitionEvent, SubmapPoseEvent, TopologyEdgeEvent
from .log import event_key
from .map_events import LOCAL_MAP_EVENTS, LocalRayBlockEvent, LocalSurfaceSupportEvent, MapDerivedEvent, RaySample


EVENT_TYPES = {kind.__name__: kind for kind in (
    ObservationEvent, SubmapPoseEvent, EntityObservationEvent, StateTransitionEvent, TopologyEdgeEvent,
    *LOCAL_MAP_EVENTS, MapDerivedEvent,
)}


_PRIMITIVE_TYPES = (int, float, str, bool, bytes, type(None))
_FIELDS_CACHE: dict[type, tuple[str, ...]] = {}


def payload(value):
    """以普通字典与数组保存嵌套值，避开只读代理的深拷贝限制。"""
    t = type(value)
    if t in _PRIMITIVE_TYPES:
        return value
    if t is tuple or t is list:
        return [payload(item) for item in value]
    if t is dict:
        return {key: payload(item) for key, item in value.items()}
    if is_dataclass(value):
        names = _FIELDS_CACHE.get(t)
        if names is None:
            names = tuple(f.name for f in fields(t))
            _FIELDS_CACHE[t] = names
        return {name: payload(getattr(value, name)) for name in names}
    if isinstance(value, Mapping):
        return {key: payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [payload(item) for item in value]
    return value


def encode_event(event):
    """以固定类型名分派，恢复时不动态载入外部类型。"""
    name = type(event).__name__
    if type(event) is not EVENT_TYPES.get(name):
        raise TypeError(f"unsupported event: {name}")
    return {"type": name, "fields": payload(event)}


def decode_event(row):
    kind = EVENT_TYPES.get(row["type"])
    if kind is None:
        raise ValueError(f"unsupported event: {row['type']}")
    args = dict(row["fields"])
    if kind in LOCAL_MAP_EVENTS:
        args["evidence"] = EvidenceRef(**args["evidence"])
    if kind is LocalRayBlockEvent:
        args["rays"] = tuple(RaySample(**item) for item in args["rays"])
    elif kind is LocalSurfaceSupportEvent:
        contribution = dict(args["contribution"])
        contribution["evidence"] = EvidenceRef(**contribution["evidence"])
        args["contribution"] = AnchorContribution(**contribution)
    return kind(**args)


def extension_payload(log, observations, revisions, links, beliefs, chain, priors):
    """旧账本字段继续承载已有事实，新事实与原事务边界进入兼容扩展。"""
    hints = {}
    order = []
    extra = {}
    for event in log.slice():
        order.append(list(event_key(event)))
        if isinstance(event, ObservationEvent):
            if event.observation_id in observations:
                continue
            key = "observations"
        elif isinstance(event, SubmapPoseEvent):
            if any(r.pose_revision == event.pose_revision for r in revisions.get(event.submap_id, ())):
                continue
            key = "poses"
        elif isinstance(event, EntityObservationEvent) and event.event_id not in links:
            key = "entities"
        elif isinstance(event, EntityObservationEvent):
            values = {k: payload(v) for k, v in (event.kinematics_hint or {}).items()
                      if k not in {"instance_version", "existence_status"}}
            if values:
                hints[event.event_id] = values
            continue
        elif isinstance(event, StateTransitionEvent):
            if event.event_id.startswith("belief:") and event.event_id[7:] in beliefs:
                continue
            if event.event_id.startswith("state:") and event.event_id[6:] in links:
                continue
            key = "states"
        elif isinstance(event, TopologyEdgeEvent):
            if ((event.kind == "odometry" and event.event_id.startswith("odometry:")
                 and event.event_id.removeprefix("odometry:") in chain)
                    or (event.kind == "prior" and event.event_id.startswith("prior:") and event.event_id[6:] in priors)):
                continue
            key = "topology"
        else:
            extra.setdefault("map_events", []).append(encode_event(event))
            continue
        extra.setdefault(key, []).append(payload(event))
    if hints:
        extra["hints"] = hints
    if order:
        extra.update(order=order, boundaries=list(log.commit_boundaries))
    return {"memory_events": extra} if extra else {}


def restore_extensions(log, extra):
    log.append_batch([
        *(EntityObservationEvent(**row) for row in extra.get("entities", ())),
        *(StateTransitionEvent(**row) for row in extra.get("states", ())),
        *(TopologyEdgeEvent(**row) for row in extra.get("topology", ())),
        *(decode_event(row) for row in extra.get("map_events", ())),
    ])
    if "order" in extra:
        return log.replay_order(extra["order"], extra.get("boundaries"))
    return log
