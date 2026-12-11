"""从同次解析结果采集只读证据，保留深度、检测与记忆距离各自的来源。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import label_morphology_match

from .types import Evidence, EvidenceBundle, optional_score


def detection_payload(det):
    scores = getattr(det, "candidate_scores", None) or {}
    result = dict(label=str(getattr(det, "label", "") or ""), score=optional_score(getattr(det, "score", None)),
                  candidate_scores={str(k): optional_score(v) for k, v in scores.items()})
    for attr, key in (("det_id", "detection_id"), ("object_id", "object_id"), ("surface_distance_m", "surface_distance_m")):
        value = getattr(det, attr, None)
        if value is not None:
            result[key] = value
    box = getattr(det, "box_xyxy", None)
    if box is not None:
        result["box_xyxy"] = [int(round(float(v))) for v in box]
    return result


def score_order(det):
    score = optional_score(getattr(det, "score", None))
    return score if score is not None else float("-inf")


def strongest_per_label(scores):
    """同类竞争只展示最高实测分，整类缺分时保留缺测状态。"""
    strongest = {}
    for label, score in scores:
        previous = strongest.get(label)
        if previous is None or (score is not None and score > previous):
            strongest[label] = score
    return leading_scores(strongest)


def leading_scores(scores):
    """展示得分最高的三个候选，保留实测零分与缺测的区别。"""
    def rank(item):
        return item[1] if item[1] is not None else float("-inf")

    return dict(sorted(scores.items(), key=rank, reverse=True)[:3])


def representative_detections(detections, crop_id):
    """从冻结观测中优先展示裁切目标，再选不同类别的高分检测。"""
    by_label = {}
    ranked = sorted(detections, key=lambda det: crop_id is not None and det.get("detection_id") == crop_id,
                    reverse=True)
    for det in ranked:
        by_label.setdefault(det["label"], det)
    return [
        {**det, "candidate_scores": leading_scores(det["candidate_scores"])}
        for det in list(by_label.values())[:3]
    ]


@dataclass
class Frame:
    gate: Any
    resolution: Any
    xyz: Any
    yaw: float
    detections: list
    best: Any
    rejected: list
    crop_det: Any

    def measure(self, kf_id, *, floor_intersection=False):
        if self.best is None or not kf_id:
            return {}
        return self.gate._evaluate_surface_distance_readonly(
            surface_det=self.best, kf_id=kf_id, robot_mem=self.xyz, yaw_rad=self.yaw,
            true_floor_intersection=floor_intersection,
        )

    @classmethod
    def read(cls, gate, resolution, kf_id, xyz, yaw):
        clean, rejected = gate._evaluate_candidate_detections(
            obj_id=resolution.resolved.object_id, kf_id=kf_id, robot_mem=xyz, yaw_rad=yaw, max_surface_filter_m=None,
        )
        detections = sorted(getattr(gate.vision_provider, "current_detections", ()) or (), key=score_order, reverse=True)
        best = max(clean, key=score_order, default=None)
        crop = best or next((d for d in detections if label_morphology_match(gate.target_category, d.label)), None)
        return cls(gate, resolution, xyz, yaw, detections, best, rejected, crop)


class FrameCollector:
    def __init__(self, frame: Frame):
        self.frame = frame
        self.gate = frame.gate


class Detection(FrameCollector):
    def collect(self, claim, *, kf_id, pose_revision):
        frame = self.frame
        detections = [detection_payload(det) for det in frame.detections[:5]]
        competitors = [(label, score) for _, label, score in frame.rejected]
        target_norm, conf_set, competing_labels = self.gate._confusable_sets()
        for det in detections:
            for label, score in det["candidate_scores"].items():
                if score is None or (det["score"] is not None and score < det["score"] - 0.08):
                    continue
                if self.gate._is_confusable_label(label, target_norm=target_norm, conf_set=conf_set,
                                                  competing_labels=competing_labels):
                    competitors.append((label, score))
        return Evidence.capture("detection_evidence", kf_id, pose_revision, {
            "detections": detections, "target_detected": frame.best is not None,
            "target_score": optional_score(getattr(frame.best, "score", None)),
            "min_required": self.gate._min_target_score(), "competitors": list(dict.fromkeys(competitors)),
            "candidate_scores": detection_payload(frame.crop_det)["candidate_scores"] if frame.crop_det else {},
        })


class SurfaceGeometry(FrameCollector):
    def __init__(self, frame, measured):
        super().__init__(frame)
        self.measured = measured

    def collect(self, claim, *, kf_id, pose_revision):
        f, gate = self.frame, self.gate
        snapshot = f.resolution.snapshot
        measured = self.measured
        surface = measured.get("measured_surface_m")
        distances = gate._build_distances_payload(
            mem_dists=snapshot.get("distances"), ver=f.resolution.verification, matched_obj_id=claim.object_id,
            kf_id=kf_id, map_revision=snapshot.get("map_revision"), measured_surface_m=surface,
        )
        if surface is not None:
            distances["surface_distance_source"] = "foreground_depth"
        memory_distance = min((distances[key] for key in (
            "base_to_footprint_2d_m", "base_to_horizontal_2d_m", "base_to_anchor_3d_m"
        ) if distances[key] is not None), default=None)
        sweep = measured.get("sweep") or {}
        return Evidence.capture("geometry_evidence", kf_id, pose_revision, {
            "surface_distance_m": surface, "surface_distance_source": distances.get("surface_distance_source"),
            "memory_distance_m": memory_distance, "stop_radius_m": gate.stop_radius_m,
            "measurement_error": measured.get("reason") if measured and not measured["ok"] and surface is None else None,
            "geodesic_distance_m": snapshot.get("geodesic_distance_m", distances.get("geodesic_distance_m")),
            "obstacle_distance_m": measured.get("obstacle_m"), "forward_clearance_m": sweep.get("verified_free_m"),
            "min_clearance_m": gate.min_forward_clearance_m, "robot_xyz": list(map(float, f.xyz)),
            "distances": distances,
        })


class MemoryBelief(FrameCollector):
    def collect(self, claim, *, kf_id, pose_revision):
        gate, resolution = self.gate, self.frame.resolution
        mem = gate.daemon.memory
        node = gate._memory_objects().get(claim.object_id)
        meta = getattr(mem, "_object_meta", {}).get(claim.object_id)
        source = next((obj.subtask_id for obj in (node, meta) if getattr(obj, "subtask_id", None)), None)
        room_id = getattr(node, "room_id", None) or getattr(gate.daemon, "current_zone_id", None)
        room = getattr(getattr(mem, "graph", None), "rooms", {}).get(room_id)
        floor_fn = getattr(mem, "_floor_for_object", None)
        floor = floor_fn(node) if node is not None and callable(floor_fn) else getattr(room, "floor_id", None)
        ver = resolution.verification
        return Evidence.capture("memory_evidence", kf_id, pose_revision, {
            "object_id": claim.object_id, "target_key": claim.object_id, "label": getattr(node, "label", claim.target_label),
            "present": node is not None, "refuted": bool(claim.object_id and gate._soft_object_refuted(claim.object_id)),
            "from_prior_subtask": bool(source and str(source) != gate.subtask_id),
            "source_subtask_id": source, "subtask_index": gate.subtask_index,
            "belief_status": getattr(meta, "epistemic_status", None) or getattr(node, "status", "unknown"),
            "map_revision": resolution.snapshot.get("map_revision", gate._map_revision()),
            "verification_error": getattr(ver, "reason", "unknown") if ver is not None and not ver.allowed else None,
            "hint": getattr(ver, "hint", None), "room_id": room_id,
            "room_label": getattr(room, "alias", None) or getattr(gate.daemon, "current_zone_label", None),
            "floor_id": floor or getattr(gate.daemon, "current_floor_id", None),
        })


class Modality(FrameCollector):
    def collect(self, claim, *, kf_id, pose_revision):
        return Evidence.capture("modality", kf_id, pose_revision, {"goal_modality": self.gate.goal_modality})


def file_digest(path):
    if path:
        try:
            return sha256_file(path)
        except OSError:
            return None
    return None


class Visual(FrameCollector):
    def collect(self, claim, *, kf_id, pose_revision):
        gate = self.gate
        provider = gate.vision_provider
        front = getattr(provider, "current_raw_rgb_path", None) or getattr(provider, "current_vis_rgb_path", None)
        ref = gate.reference_image_path or getattr(provider, "soft_reference_image_path", None)
        return Evidence.capture("visual_evidence", kf_id, pose_revision, {
            "front_rgb_path": str(front) if front else None, "reference_image_path": str(ref) if ref else None,
            "front_digest": file_digest(front), "reference_digest": file_digest(ref),
            "crop_box": detection_payload(self.frame.crop_det).get("box_xyxy"),
        })


def collect_frame(frame, claim, *, kf_id, pose_revision, measured, additional=()):
    collectors = (Visual(frame), Detection(frame), SurfaceGeometry(frame, measured), MemoryBelief(frame), Modality(frame))
    return EvidenceBundle(tuple(collector.collect(claim, kf_id=kf_id, pose_revision=pose_revision)
                                for collector in collectors) + tuple(additional))
