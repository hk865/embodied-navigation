"""在同一机器人配置与不可变切片上报价和签发度量路线。"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
import math
from typing import Mapping, Optional, Tuple

import numpy as np

from .dynamic_clearance import (
    DynamicClearance, braking_distance, directional_margin, pose_health_reason,
    relative_point_covariance,
)
from .map_view import PlannerMapView, PlannerSlice, SnapshotKey
from .support_layers import RobotProfile, Vec3


@dataclass(frozen=True)
class PlanningTarget:
    target_id: str
    kind: str = "Approach"
    candidates_xyz: Tuple[Vec3, ...] = ()
    near_anchor: Optional[Vec3] = None
    far_anchor: Optional[Vec3] = None
    snapshot_key: Optional[SnapshotKey] = None
    evidence_refs: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TargetAssessment:
    target_id: str
    status: str
    reason: str
    approach_pose: Optional[Vec3]
    support_id: Optional[str]
    path_length_m: Optional[float]
    travel_time_s: Optional[float]
    cost: Optional[float]
    min_clearance_m: Optional[float]
    valid_until_ns: Optional[int]
    dependencies: tuple
    snapshot_key: SnapshotKey


@dataclass(frozen=True)
class RouteResult:
    request_id: str
    route_id: str
    status: str
    reason: str
    start_pose: Vec3
    goal_pose: Optional[Vec3]
    doorway_ids: tuple
    waypoints_xyz: tuple
    geodesic_m: Optional[float]
    risk_cost: Optional[float]
    min_clearance_m: Optional[float]
    support_ids: tuple
    inferred_segments: tuple
    valid_interval_ns: tuple
    dependencies: tuple
    snapshot_key: SnapshotKey


PlanResult = RouteResult


def _field(target, name, default=None):
    return target.get(name, default) if isinstance(target, Mapping) else getattr(target, name, default)


def _xyz(value):
    point = tuple(float(v) for v in value)
    if len(point) != 3 or not all(map(math.isfinite, point)):
        raise ValueError("expected finite support XYZ")
    return point


def _node_at(view, point):
    column = view.columns.get(view.cell_xy(*point[:2]), ())
    if not column:
        return None
    node = min(column, key=lambda n: abs(n.xyz[2] - point[2]))
    if (abs(node.xyz[2] - point[2]) > max(.03, .5 * view.resolution_m)
            or not node.footprint.contains(point[:2])):
        return None
    return (*view.cell_xy(*point[:2]), node.surface_id)


def _status(reason):
    if reason.startswith("stale"):
        return "stale"
    if reason in {"unreachable", "static_obstacle", "dynamic_obstacle", "non_walking_surface",
                  "localization_margin", "localization_lost"}:
        return "blocked"
    return "unknown"


@dataclass
class _Label:
    parent: tuple
    length: float
    risk: float
    clearance: float
    dependencies: tuple


def node_clearance(view, node, covariance_W=None):
    """沿局部距离场法向扣除定位误差；法向不可辨时取水平最坏方向。"""
    if covariance_W is None:
        return node.clearance_m
    ix, iy = view.cell_xy(*node.xyz[:2])
    gradient = []
    for dx, dy in ((1, 0), (0, 1)):
        a = view.nodes.get((ix + dx, iy + dy, node.surface_id))
        b = view.nodes.get((ix - dx, iy - dy, node.surface_id))
        gradient.append(a.signed_distance_m - b.signed_distance_m if a and b else 0.)
    if np.isfinite(gradient).all() and math.hypot(*gradient) > 1e-9:
        margin = directional_margin(covariance_W, (*gradient, 0.))
    else:
        margin = 3. * math.sqrt(max(0., np.linalg.eigvalsh(covariance_W[:2, :2])[-1]))
    return node.clearance_m - margin


class _Search:
    def __init__(self, view, start, profile, departure, health, budget):
        self.view = view
        self.start = _xyz(start)
        self.profile = profile
        self.departure = departure
        self.labels = {}
        self.failure = None
        self.expiry = health.valid_until_ns if health else None
        self.dynamic = DynamicClearance.from_slice(view)
        self.stop_m = braking_distance(profile.speed_m_s, .05, 1.)
        self.cov = None
        if profile != view.profile or departure < view.key.as_of_ns:
            self.failure = "stale_profile_or_departure"
            return
        if health is not None:
            self.failure = pose_health_reason(health, view, departure)
            if self.failure:
                return
            try:
                self.cov = relative_point_covariance(health, (profile.radius_m, 0., profile.height_m))
            except ValueError:
                self.failure = "unknown_pose_covariance"
                return
        self.origin = _node_at(view, self.start)
        if self.origin is None:
            self.failure = "unknown_start_support"
            return
        root = view.nodes[self.origin]
        if not root.traversable:
            self.failure = root.reason
            return
        self.failure = self.view.sweep_reason(self.start, root.xyz, root, root)
        if self.failure:
            return
        self.rejected = {}
        initial = self.extend(self.start, root.xyz, root, _Label((), 0., 0., math.inf, ()))
        if initial is None:
            self.failure = self.last_rejection
            return
        self.labels[self.origin] = initial
        self.exhausted = False
        pending = [(initial.length + initial.risk, self.origin)]
        visited = 0
        while pending:
            cost, current = heappop(pending)
            label = self.labels[current]
            if cost != label.length + label.risk:
                continue
            if visited >= budget:
                self.exhausted = True
                break
            visited += 1
            for neighbor in view.neighbors(current):
                node = view.nodes[neighbor]
                nxt = self.extend(view.nodes[current].xyz, node.xyz, node, label)
                if nxt is None:
                    self.rejected[neighbor] = self.last_rejection
                    continue
                nxt_cost = nxt.length + nxt.risk
                previous = self.labels.get(neighbor)
                if previous and previous.length + previous.risk <= nxt_cost:
                    continue
                nxt.parent = current
                self.labels[neighbor] = nxt
                heappush(pending, (nxt_cost, neighbor))

    def extend(self, p, q, node, label):
        self.last_rejection = None
        clearance = node_clearance(self.view, node, self.cov)
        if clearance < 0:
            self.last_rejection = "localization_margin"
            return None
        distance = math.dist(p, q)
        length = label.length + distance
        cost = 0.
        deps = ()
        if self.dynamic.predictions:
            ts = self.departure + int(1e9 * label.length / self.profile.speed_m_s)
            te = self.departure + int(1e9 * length / self.profile.speed_m_s)
            result = self.dynamic.sweep(p, q, ts, te, radius_m=self.profile.radius_m,
                                        height_m=self.profile.height_m, stop_distance_m=self.stop_m,
                                        covariance_W=self.cov)
            if result.status != "reachable":
                self.last_rejection = result.reason
                return None
            cost, deps = result.risk_cost * distance, result.dependencies
        return _Label((), length, label.risk + cost, min(label.clearance, clearance),
                      tuple(dict.fromkeys((*label.dependencies, *deps))))

    def path_to(self, key):
        path = []
        while key:
            path.append(key)
            key = self.labels[key].parent
        return path[::-1]

    def unreached_reason(self, goal):
        """区分已测支撑上的阻断与未测区域；诊断线段不签发路线。"""
        node = self.view.nodes[goal]
        steps = math.ceil(math.dist(self.start, node.xyz) / self.view.resolution_m)
        if steps > len(self.view.columns) + 1:
            return "unknown_support"
        rejected = None
        for i in range(1, steps + 1):
            point = tuple(a + (b-a) * i / steps for a, b in zip(self.start, node.xyz))
            key = _node_at(self.view, point)
            if key is None:
                return "unknown_support"
            reason = self.view.nodes[key].reason
            if reason.startswith("unknown"):
                return reason
            rejected = rejected or self.rejected.get(key)
        return rejected or "unreachable"

    def to_point(self, point):
        key = _node_at(self.view, point)
        if key is None:
            return None, "unknown_support"
        node = self.view.nodes[key]
        if not node.traversable:
            return None, node.reason
        if key not in self.labels:
            if self.exhausted:
                return None, "search_budget"
            return None, self.unreached_reason(key)
        reason = self.view.sweep_reason(node.xyz, point, node, node)
        if reason:
            return None, reason
        last = self.extend(node.xyz, point, node, self.labels[key])
        if last is None:
            return None, self.last_rejection
        path = self.path_to(key)
        return (path, [self.start, *(self.view.nodes[n].xyz for n in path), point], last), "clear"

    def cross(self, solution, near, far):
        path, points, label = solution
        path, points = list(path), list(points)
        steps = max(1, math.ceil(math.dist(near, far) / (.25 * self.view.resolution_m)))
        previous = path[-1]
        for i in range(1, steps + 1):
            point = tuple(a + (b - a) * i / steps for a, b in zip(near, far))
            current = _node_at(self.view, point)
            if current is None:
                return None, "far_side_unknown"
            node = self.view.nodes[current]
            if not node.traversable:
                return None, node.reason
            if current != previous and current not in self.view.neighbors(previous):
                return None, "doorway_blocked"
            reason = self.view.sweep_reason(points[-1], point, self.view.nodes[previous], node)
            if reason:
                return None, reason
            label = self.extend(points[-1], point, node, label)
            if label is None:
                return None, self.last_rejection
            if current != previous:
                path.append(current)
            points.append(point)
            previous = current
        return (path, points, label), "clear"

    def route(self, target, request_id):
        target_id = str(_field(target, "target_id", _field(target, "doorway_id", "")))
        key = _field(target, "snapshot_key")
        status = _field(target, "status")
        reason = _field(target, "reason", "")
        near, far = _field(target, "near_anchor"), _field(target, "far_anchor")
        doorway = (_field(target, "kind") or "").lower() == "doorway" or near is not None
        deps = tuple(_field(target, "evidence_refs", ()))
        candidates = _field(target, "candidates_xyz", ())
        solution = None
        crossed = False
        if key is not None and SnapshotKey.from_key(key) != self.view.key:
            status, reason = "stale", "stale_target"
        elif status in {"stale", "unknown", "blocked"}:
            pass
        elif self.failure:
            status, reason = _status(self.failure), self.failure
        elif doorway and near is not None:
            solution, result_reason = self.to_point(_xyz(near))
            if solution is None:
                status, reason = _status(result_reason), result_reason
            elif status == "approach_only" or (far is None and reason != "approach"):
                status, reason = "approach_only", "far_side_unknown"
            elif far is None or reason == "approach":
                status, reason = "reachable", "clear"
            else:
                crossing, result_reason = self.cross(solution, _xyz(near), _xyz(far))
                if crossing:
                    solution, status, reason = crossing, "reachable", "clear"
                    crossed = True
                else:
                    status, reason = "approach_only", result_reason
        else:
            if reason == "object":
                # 拓扑给出的是房间站位，实际观察点还须有到该物体边界的已知视线。
                candidates = self.view.approach_stances(target_id)
            outcomes = [self.to_point(_xyz(point)) for point in candidates]
            routes = [item for item, _ in outcomes if item is not None]
            if routes:
                solution = min(routes, key=lambda item: item[-1].length + item[-1].risk)
                status = "approach_only" if status == "approach_only" else "reachable"
                reason = "observed_stance"
            else:
                reason = next((why for _, why in outcomes if _status(why) == "unknown"),
                              outcomes[0][1] if outcomes else "no_observed_stance")
                status = _status(reason)

        path, points, label = solution or ((), (), None)
        support_ids = tuple(dict.fromkeys(self.view.nodes[n].surface_id for n in path))
        anchors = (self.view.nodes[n].anchor_id for n in path)
        deps = tuple(dict.fromkeys((*deps, *anchors, *support_ids, *(label.dependencies if label else ()))))
        points = tuple(p for i, p in enumerate(points) if not i or p != points[i-1])
        expiry = self.expiry
        for prediction in self.dynamic.predictions:
            track = prediction.track
            limit = track.measured_ns + self.dynamic.horizon_ns
            if track.valid_until_ns is not None:
                limit = min(limit, track.valid_until_ns)
            if self.departure <= limit:
                expiry = min(expiry, limit) if expiry is not None else limit
        identity = (self.view.key, self.profile, request_id, target_id, self.departure, points, status)
        route_id = sha256(repr(identity).encode()).hexdigest()[:24]
        return RouteResult(request_id, route_id, status, reason, self.start, points[-1] if points else None,
                           (target_id,) if crossed else (),
                           points, label.length if label else None, label.risk if label else None,
                           label.clearance if label else None, support_ids, (),
                           (self.departure, expiry), deps, self.view.key)


def routes_to_targets(snapshot: PlannerSlice, start, targets, robot_profile: RobotProfile, departure_ns: int,
                      *, request_id="", pose_health=None, max_nodes=200_000):
    """同一起点只建一次可达树，各目标在同一版本的树上回溯。"""
    search = _Search(snapshot, start, robot_profile, departure_ns, pose_health, max_nodes)
    return tuple(search.route(target, request_id) for target in targets)


def assess_targets(snapshot: PlannerSlice, start, targets, robot_profile: RobotProfile, departure_ns: int,
                   *, pose_health=None, max_nodes=200_000):
    targets = tuple(targets)
    routes = routes_to_targets(snapshot, start, targets, robot_profile, departure_ns,
                               pose_health=pose_health, max_nodes=max_nodes)
    return tuple(TargetAssessment(
        str(_field(target, "target_id", _field(target, "doorway_id", ""))), route.status, route.reason,
        route.goal_pose, route.support_ids[-1] if route.support_ids else None, route.geodesic_m,
        route.geodesic_m / robot_profile.speed_m_s if route.geodesic_m is not None else None,
        route.geodesic_m + route.risk_cost if route.risk_cost is not None else None,
        route.min_clearance_m, route.valid_interval_ns[1], route.dependencies, route.snapshot_key,
    ) for target, route in zip(targets, routes))


def plan_to_region(snapshot: PlannerSlice, start, target, robot_profile: RobotProfile, departure_ns: int,
                   *, request_id="", pose_health=None, max_nodes=200_000) -> RouteResult:
    return routes_to_targets(snapshot, start, (target,), robot_profile, departure_ns,
                             request_id=request_id, pose_health=pose_health, max_nodes=max_nodes)[0]


class LayoutRoutePlanner:
    """将拓扑端的四参数结构化请求绑定到其持有的原始地图切片。"""

    def __init__(self, view: PlannerMapView):
        self.view = view

    def plan_to_region(self, target, start, footprint, snapshot):
        key = SnapshotKey.from_key(snapshot.key)
        current = self.view.latest()
        if current is None:
            current = self.view.update(snapshot)
        if current.key != key:
            # 实时工具沿用签发时的切片标识；新版发布后，旧目标需重新解析。
            target_id = str(_field(target, "target_id", ""))
            identity = sha256(repr((key, current.key, target_id, start)).encode()).hexdigest()[:24]
            return RouteResult("", identity, "stale", "stale_map_slice", _xyz(start), None,
                               (), (), None, None, None, (), (), (key.as_of_ns, key.as_of_ns),
                               tuple(_field(target, "evidence_refs", ())), key)
        profile = footprint if footprint is not None else self.view.profile
        return plan_to_region(current, start, target, profile, key.as_of_ns,
                              pose_health=getattr(snapshot, "pose_health", None))
