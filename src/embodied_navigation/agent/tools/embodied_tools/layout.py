"""两种世界共用的几何查询、目标选择器及有据路线分派。"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from embodied_navigation.agent.contracts.world import LayoutWorldPort
from embodied_navigation.agent.runtime import ToolCall, ToolResult
from .advisories import layout_reminders

LAYOUT_QUERY_PROPERTIES = {
    "mode": {"type": "string", "enum": ["memory", "layout", "relations"]},
    "end_offset": {"type": "integer", "minimum": 0},
    "subject_id": {"type": "string"}, "object_id": {"type": "string"},
    "room_id": {"type": "string"},
    "predicate": {"type": "string", "enum": ["on_top_of", "against_wall", "next_to", "inside_room"]},
}
LAYOUT_NAV_PROPERTIES = {
    "doorway_id": {"type": "string", "pattern": "^D[0-9]+$"},
    "room_id": {"type": "string", "pattern": "^R[0-9]+$"},
    "intent": {"type": "string", "enum": ["approach", "cross"], "default": "approach"},
}


def parse_prefix_int(raw: Any) -> int:
    """严格校验日志边界，避免浮点取整或超出协议范围。"""
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or not 0 <= int(raw) < 2**63:
        raise ValueError("invalid_prefix_integer")
    return int(raw)


def _result(call, payload, *, error=False):
    return ToolResult(call.call_id, call.name, payload, is_error=error)


def selector_error(call):
    args = call.arguments
    selectors = [k for k in ("room_id", "doorway_id", "object_id", "target_id", "candidate_id", "xyz")
                 if k in args and args[k] is not None]
    if len(selectors) > 1:
        return _result(call, {"ok": False, "error": "multiple_target_selectors"}, error=True)
    if "intent" in args and (selectors != ["doorway_id"] or args["intent"] not in ("approach", "cross")):
        return _result(call, {"ok": False, "error": "invalid_door_intent"}, error=True)
    for name, prefix in (("doorway_id", "D"), ("room_id", "R")):
        if name in args:
            value = args[name]
            if not isinstance(value, str) or not (value.startswith(prefix) and value[1:].isascii()
                                                   and value[1:].isdigit()):
                return _result(call, {"ok": False, "error": "invalid_layout_id"}, error=True)
    return None


def _key(key):
    return {k: getattr(key, k) for k in ("map_id", "session_id", "epoch", "end_offset", "as_of_ns",
                                         "pose_revision", "config_digest")}


def query_layout(world: LayoutWorldPort, call: ToolCall, *, robot_xyz=None) -> ToolResult:
    args = call.arguments
    port = getattr(world, "layout_port", None)
    prefix = {}
    for name in ("as_of_ns", "pose_revision", "end_offset"):
        if name in args:
            try:
                prefix[name] = parse_prefix_int(args[name])
            except ValueError:
                return _result(call, {"error": "invalid_" + name}, error=True)
    if prefix and not {"as_of_ns", "pose_revision"} <= prefix.keys():
        return _result(call, {"error": "layout_slice_requires_time_and_revision"}, error=True)
    if port is None:
        return _result(call, {"status": "unknown", "reason": "layout_unavailable"})
    try:
        view = port.slice(**prefix) if prefix else port.latest()
        if not prefix and robot_xyz is None:
            pose = getattr(world, "agent_pose", None)
            robot_xyz = pose()[0] if callable(pose) else None
        filters = {k: args[k] for k in ("mode", "room_id", "query", "subject_id", "object_id", "predicate")
                   if k in args}
        count = min(32, max(1, parse_prefix_int(args.get("top_k", 8))))
        payload = view.compact_digest(max_bytes=1536, top_k=count,
                                      robot_xyz=None if prefix else robot_xyz, **filters)
    except LookupError:
        return _result(call, {"status": "unknown", "reason": "layout_slice_unavailable"})
    except ValueError as exc:
        return _result(call, {"error": str(exc)[:120]}, error=True)
    notes = layout_reminders(payload)
    if notes:
        payload = {**payload, "reminders": notes}
    if (len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > 5600
            or len(json.dumps(payload, ensure_ascii=True)) > 5600):
        return _result(call, {"error": "layout_reply_exceeds_budget"}, error=True)
    images = ()
    if not prefix and robot_xyz is not None and (args.get("include_floorplan") or args.get("include_local_map")):
        renderer = getattr(world, "layout_images", None)
        if renderer:
            images = tuple(renderer(view, robot_xyz, include_floorplan=bool(args.get("include_floorplan")),
                                    include_local_map=bool(args.get("include_local_map"))))
    return ToolResult(call.call_id, call.name, payload, images=images)


def navigate_layout(world: LayoutWorldPort, call: ToolCall, start) -> ToolResult:
    """行进中若同代地图新增观测，用实际位姿重新报价，并限制单次工具的重试数。"""
    origin = start
    previous_key = None
    transit = {"crossed": False}
    for attempt in range(25):
        result = _navigate_quote(world, call, start, origin, previous_key, transit)
        data = result.payload
        if attempt:
            data["replans"] = attempt
            data["quote_start_xyz"] = list(start)
        execution = data.get("execution", {})
        if (attempt == 24 or execution.get("status") != "stale"
                or execution.get("reason") != "route_snapshot_changed"):
            return result
        position = execution.get("robot_xyz")
        if position is None:
            return result
        previous_key, start = data["slice"], tuple(position)


def _navigate_quote(world, call, start, origin, previous_key, transit):
    """仅执行与当前切片、站位及目的侧一致的一次报价。"""
    error = selector_error(call)
    if error:
        return error
    args = call.arguments
    target_id = args.get("doorway_id", args.get("room_id"))
    payload = dict(target_id=target_id, intent=args.get("intent", "approach"), geodesic_m=None)

    def reply(status, reason, **fields):
        data = dict(payload, status=status, reason=reason, **fields)
        notes = layout_reminders(data)
        if notes:
            data["reminders"] = notes
        return _result(call, data)

    port = getattr(world, "layout_port", None)
    if port is None:
        return reply("unknown", "layout_unavailable")
    try:
        view = port.latest()
    except (LookupError, ValueError):
        return reply("unknown", "layout_unavailable")
    payload["slice"] = _key(view.snapshot_key)
    if previous_key is not None:
        current = payload["slice"]
        identity = ("map_id", "session_id", "epoch", "pose_revision", "config_digest")
        if (current["end_offset"] <= previous_key["end_offset"]
                or any(current[k] != previous_key[k] for k in identity)):
            return reply("stale", "route_revision_or_origin_changed")
    target = view.resolve_target(dict(args, start=origin), view.snapshot_key)
    if target.status not in ("resolved", "approach_only"):
        return reply(target.status, target.reason, aliases=list(target.aliases))
    planner = getattr(world, "layout_planner", None)
    if planner is None or start is None:
        return reply("unknown", "planner_unavailable" if planner is None else "start_unknown")
    def plan(goal):
        return planner.plan_to_region(goal, start, world.layout_footprint, view.source_snapshot)

    geometric_crossing = False
    if previous_key is not None and target.reason == "cross":
        # 重报余程时先按原目的侧规划，防止每新增一帧就折返原近侧站位。
        stance = SimpleNamespace(target_id=target.target_id, status=target.status, reason="doorway_stance",
                                 near_anchor=None, far_anchor=None, candidates_xyz=target.candidates_xyz,
                                 snapshot_key=view.snapshot_key, evidence_refs=target.evidence_refs, aliases=())
        route = plan(stance)
        legs = tuple(zip(route.waypoints_xyz, route.waypoints_xyz[1:]))
        geometric_crossing = (route.status == "reachable" and
                              not any(view.doorway_crossed(target, b, a) for a, b in legs) and
                              (transit["crossed"] or any(view.doorway_crossed(target, a, b) for a, b in legs)))
        if not geometric_crossing:
            if transit["crossed"]:
                return reply("stale", "remaining_route_to_far_stance_unverified")
            route = plan(target)
    else:
        route = plan(target)
    if route.snapshot_key is None or _key(route.snapshot_key) != payload["slice"]:
        return reply("stale", "route_snapshot_changed")
    if route.status not in ("reachable", "approach_only"):
        status = route.status if route.status in ("blocked", "unknown", "stale") else "unknown"
        return reply(status, route.reason)
    if (route.geodesic_m is None or not math.isfinite(route.geodesic_m) or route.geodesic_m < 0
            or not route.waypoints_xyz or not route.route_id):
        return reply("unknown", "incomplete_route")
    goal = route.goal_pose
    allowed_stances = target.candidates_xyz
    if target.near_anchor is not None and route.status == "approach_only":
        allowed_stances = (target.near_anchor,)
    if (goal is None or not any(math.dist(goal, p) <= 0.15 for p in allowed_stances)
            or math.dist(route.waypoints_xyz[-1], goal) > 0.15):
        return reply("unknown", "route_goal_mismatch")
    if (target.reason == "cross" and route.status == "reachable"
            and target.target_id not in route.doorway_ids and not geometric_crossing):
        return reply("unknown", "route_does_not_cross_requested_door")
    try:
        dispatch_key = port.latest().snapshot_key
    except (LookupError, ValueError):
        return reply("stale", "layout_unavailable_before_dispatch")
    if _key(dispatch_key) != payload["slice"]:
        return reply("stale", "layout_changed_before_dispatch")
    executor = getattr(world, "layout_executor", None)
    if executor is None:
        return reply("unknown", "route_executor_unavailable")
    receipt = dict(executor.execute_route(route))
    measured = receipt.pop("observed_path_xyz", ())
    if receipt.get("status") == "stale" and target.reason == "cross":
        for a, b in zip(measured, measured[1:]):
            if view.doorway_crossed(target, a, b):
                transit["crossed"] = True
            elif view.doorway_crossed(target, b, a):
                transit["crossed"] = False
    if receipt.get("status") != "reached":
        status = receipt.get("status")
        return reply(status if status in ("blocked", "stale") else "unknown",
                     receipt.get("reason", "execution_incomplete"),
                     route_id=route.route_id, execution=receipt)
    status = "approach_only" if "approach_only" in (target.status, route.status) else "reachable"
    payload.update(route_id=route.route_id, geodesic_m=route.geodesic_m)
    return reply(status, target.reason if target.status == "approach_only" else route.reason,
                 execution=receipt)


def bind_layout_planner(map_source, footprint, planner):
    """接入已安装的实测地图规划器，保留显式注入的世界规划端口。"""
    if planner is not None or map_source is None:
        return planner
    from importlib import import_module

    module = "embodied_navigation.planning.map_view"
    try:
        view_type = import_module(module).PlannerMapView
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        return None
    route_type = import_module("embodied_navigation.planning.reachability").LayoutRoutePlanner
    options = {"profile": footprint} if footprint is not None else {}
    return route_type(view_type(source=map_source, **options))
