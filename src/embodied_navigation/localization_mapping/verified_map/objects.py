"""按宿主位姿重拟合物体形状、语义后验及每个存在段的独立证据。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import exp, fsum, log, sqrt

import numpy as np

from embodied_navigation.common.geometry.rigid import (
    inverse_transform, quaternion_matrix, quaternion_xyzw_from_matrix, rotation_angle,
)

from .evidence import object_ray_vote
from .lifecycle import CaptureSeries, LifecycleConfig, Vote
from .types import VerifiedObjectPrimitive, static_gate_weight


def _probabilities(pairs):
    weights = dict(pairs)
    total = fsum(weights.values())
    weights["unknown"] = weights.get("unknown", 0.0) + max(0.0, 1.0 - total)
    return {name: w / max(total, 1.0) for name, w in weights.items()}


def semantic_posterior(views, prior=(), epsilon=1e-12):
    """同捕获多视角取算术平均；独立捕获按相关系数在对数域累加似然。"""
    by_capture = defaultdict(list)
    labels = set(dict(prior)) | {"unknown"}
    for capture, likelihood, beta in views:
        if likelihood and beta > 0:
            prob = _probabilities(likelihood)
            by_capture[capture].append((prob, beta))
            labels.update(prob)
    initial = _probabilities(prior) if prior else dict.fromkeys(labels, 1.0)
    scores = {label: log(max(epsilon, initial.get(label, 0.0))) for label in labels}
    for capture in sorted(by_capture):
        samples = by_capture[capture]
        total_beta = fsum(beta for _, beta in samples)
        beta = total_beta / len(samples)
        for label in labels:
            mean = fsum(weight * p.get(label, 0.0) for p, weight in samples) / total_beta
            scores[label] += beta * log(max(epsilon, mean))
    peak = max(scores.values())
    # 保留可表示的正后验，包括大量反证后的未知类质量。
    weights = {label: exp(max(value - peak, -700.0)) for label, value in scores.items()}
    total = fsum(weights.values())
    return tuple(sorted((label, w / total) for label, w in weights.items()))


_STABILITY = {
    "static_structure": 0.95, "wall": 0.95, "floor": 0.95, "ceiling": 0.95,
    "support_surface": 0.95, "stair_tread": 0.95, "stair_riser": 0.95,
    "vehicle": 0.25, "car": 0.25, "truck": 0.25, "movable_furniture": 0.25,
    "chair": 0.25, "table": 0.25, "furniture": 0.25, "person": 0.05,
    "pedestrian": 0.05, "dynamic_agent": 0.05,
}


def static_prior(probabilities):
    """以类别后验对静态性作软加权，未知类别取中性先验。"""
    return fsum(p * _STABILITY.get(label, 0.5) for label, p in _probabilities(probabilities).items())


@dataclass(frozen=True)
class SemanticFactors:
    gate: float
    static_prior: float
    agreement: float
    geometry: float

    @property
    def weight(self):
        return self.gate * self.static_prior * self.agreement * self.geometry


def semantic_factors(state, observation_p, map_p, w_geom):
    observed, mapped = _probabilities(observation_p), _probabilities(map_p)
    agreement = 1.0
    if observed.get("unknown", 0.0) < 1.0 and mapped.get("unknown", 0.0) < 1.0:
        overlap = fsum(sqrt(w * mapped.get(label, 0.0)) for label, w in observed.items())
        agreement = 0.1 + 0.9 * min(1.0, overlap)
    return SemanticFactors(static_gate_weight(state), static_prior(observation_p), agreement, w_geom)


def _rotation_mean(rotations):
    quaternions = np.array([quaternion_xyzw_from_matrix(r) for r in rotations])
    _, vectors = np.linalg.eigh(quaternions.T @ quaternions)
    x, y, z, w = vectors[:, -1]
    return quaternion_matrix(w, x, y, z)


def _align_box_rotation(rotation, reference):
    """盒与椭球的两根主轴可同时反号，融合前选取距参考旋转最近的等价表示。"""
    diagonal = (reference.T @ rotation).diagonal()
    opts = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)])
    return rotation * opts[np.argmax(opts @ diagonal)]


def _observable(axes, shape_kind, flags):
    observable = np.ones(3, dtype=bool)
    if shape_kind == "ellipsoid":
        for axis in range(3):
            a, b = axes[(axis + 1) % 3], axes[(axis + 2) % 3]
            observable[axis] = abs(a - b) > 0.01 * max(a, b)
    if flags is not None:
        observable &= flags
    return observable


def _orientation_error(rotation, reference, flags):
    """球体的自旋不可观，旋转对称体只比较可辨识主轴的方向。"""
    if not any(flags):
        return 0.0
    if sum(flags) == 2:
        axis = list(flags).index(False)
        cosine = abs(float(rotation[:, axis] @ reference[:, axis]))
        return float(np.arccos(min(1.0, cosine)))
    return rotation_angle(rotation, reference)


class _ExistenceSegment:
    def __init__(self, first, generation, config):
        self.first = first
        self.generation = generation
        self.series = CaptureSeries(config)
        self.views = []
        self.captures = 0
        self.pose = np.eye(4)
        self.quat_scatter = np.zeros((4, 4))
        self.axes = np.zeros(3)
        self.flags = np.zeros(3, dtype=bool)
        self.config = config

    def association_distance(self, world_pose, half_axes):
        """比较两个形状的保守世界支撑，允许同实例在另一个可分离位置开新段。"""
        delta = world_pose[:3, 3] - self.pose[:3, 3]
        reach = (np.abs(self.pose[:3, :3]) @ self.axes
                 + np.abs(world_pose[:3, :3]) @ half_axes + self.config.object_position_tolerance_m)
        return float(np.linalg.norm(delta)) if np.all(np.abs(delta) <= reach) else np.inf

    def observe(self, measurements, anchors):
        poses = [np.asarray(anchors[m.evidence.anchor_id]) @ m.T_K_object for m in measurements]
        half_axes = np.asarray([m.half_axes_m for m in measurements])
        reference = self.pose[:3, :3] if self.captures else poses[0][:3, :3]
        rotations = [_align_box_rotation(p[:3, :3], reference) for p in poses]
        centers = [p[:3, 3] for p in poses]
        center, axes = np.mean(centers, axis=0), half_axes.mean(axis=0)
        flags = [_observable(h, m.shape_kind, m.orientation_observable)
                 for h, m in zip(half_axes, measurements)]
        rotation = _rotation_mean(rotations)
        ref_center = self.pose[:3, 3] if self.captures else center
        ref_axes = self.axes if self.captures else axes
        consistent = all(
            m.shape_kind == self.first.shape_kind
            and np.linalg.norm(c - ref_center) <= self.config.object_position_tolerance_m
            and np.all(np.abs(h - ref_axes) <= self.config.object_size_relative_tolerance * ref_axes)
            and _orientation_error(rot, reference, observable) <= self.config.object_angle_tolerance_rad
            for m, c, h, rot, observable in zip(measurements, centers, half_axes, rotations, flags)
        )
        self.captures += 1
        self.pose[:3, 3] += (center - self.pose[:3, 3]) / self.captures
        self.axes += (axes - self.axes) / self.captures
        q = quaternion_xyzw_from_matrix(rotation)
        self.quat_scatter += np.outer(q, q)
        _, vectors = np.linalg.eigh(self.quat_scatter)
        x, y, z, w = vectors[:, -1]
        self.pose[:3, :3] = quaternion_matrix(w, x, y, z)
        self.flags |= np.any(flags, axis=0)
        self.views.extend((m.evidence.capture_id, m.semantic_p, m.beta) for m in measurements)
        self.series.accept([Vote("hit", m.evidence, consistent) for m in measurements])

    def observe_rays(self, rays):
        kind, refs = object_ray_vote(rays, self.pose, self.axes, self.first.shape_kind, self.config)
        # 匿名端点能压制穿空；只有带实例关联的正证可续写该物体的存在区间。
        if kind == "clear":
            self.series.accept([Vote("clear", ref) for ref in refs])

    def primitive(self, anchors):
        first = self.first
        history = self.series.freeze()
        closed = history.state == "evicted"
        local = inverse_transform(np.asarray(anchors[first.evidence.anchor_id])) @ self.pose
        return VerifiedObjectPrimitive(
            entity_id=first.entity_id, generation=self.generation, shape_kind=first.shape_kind,
            anchor_id=first.evidence.anchor_id, T_K_object=local, half_axes_m=tuple(self.axes),
            orientation_observable=tuple(map(bool, self.flags)), T_W_object=self.pose,
            semantic_p=semantic_posterior(self.views), state=history.state, map_role=first.map_role,
            tau_first_ns=first.evidence.observed_ns, tau_last_ns=history.last_hit_ns if closed else None,
            last_positive_ns=history.last_hit_ns, first_clear_ns=history.first_clear_ns,
            closed_learned_ns=history.closed_learned_ns, evidence=history.evidence,
            track_ref=f"{first.entity_id}/{self.generation}" if closed else None,
        )


def project_objects(measurements, anchors, rays, config=LifecycleConfig(), *, transition_sink=None):
    """用当前前缀内各宿主位姿重拟合每段；已逐出段只读，重现从新代次开始。"""
    captures = defaultdict(lambda: (defaultdict(list), []))
    times = {}

    def register(ref):
        key = (ref.observed_ns, ref.learned_ns, ref.capture_id)
        times[ref.capture_id] = min(times.get(ref.capture_id, key), key)
        return captures[ref.capture_id]

    for item in measurements:
        if item.evidence.anchor_id in anchors:
            register(item.evidence)[0][item.entity_id].append(item)
    for ray in rays:
        register(ray.evidence)[1].append(ray)

    segments = defaultdict(list)
    for capture_id in sorted(captures, key=times.__getitem__):
        by_entity, beams = captures[capture_id]
        measured = set()
        for entity_id, items in by_entity.items():
            items.sort(key=lambda m: (m.evidence.observed_ns, m.evidence.event_id))
            history = segments[entity_id]
            first = items[0]
            pose = np.asarray(anchors[first.evidence.anchor_id]) @ first.T_K_object
            candidates = [(segment.association_distance(pose, first.half_axes_m), segment)
                          for segment in history if segment.series.state != "evicted"]
            distance, segment = min(candidates, key=lambda option: option[0], default=(np.inf, None))
            if not np.isfinite(distance):
                segment = _ExistenceSegment(first, len(history), config)
                history.append(segment)
            segment.observe(items, anchors)
            measured.add(segment)
        if beams:
            for history in segments.values():
                for segment in history:
                    if segment not in measured and segment.series.state != "evicted":
                        segment.observe_rays(beams)
    objects = []
    for entity_id in sorted(segments):
        for segment in segments[entity_id]:
            primitive = segment.primitive(anchors)
            objects.append(primitive)
            if transition_sink is not None:
                for change in segment.series.transitions:
                    transition_sink.append((entity_id, segment.generation, change,
                                            primitive.evidence[:change.evidence_count]))
    return tuple(objects)
