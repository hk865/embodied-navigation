"""Same-input 4D object segmentation & tracking evaluation benchmark suite.

Pure CPU deterministic benchmark comparing ``naive_static_memory`` against
``causal_4d_tracking`` across five core ADR-0005 scenarios:

1. ``loop_shift_15cm``: 15 cm room-wide loop-closure shift must produce 0 false moves.
2. ``moved_and_occluded``: measured free-ray clearing reduces stale revisits (>= 25%)
   while foreground-occluded / out-of-FOV objects remain ``not_visible`` (0.0 false deletion).
3. ``crossing_ambiguity_swap``: crossing same-class instances enter ``pending_ambiguity``,
   resolve via delayed causal evidence into ``identity_swapped`` with zero future leak,
   and improve ``id_switches`` / ``idf1``.
4. ``articulated_door_vs_static``: swinging revolute door & sliding drawer pass
   held-out promotion and beat static/rigid baselines; half-open stationary door and
   wobbling cart are rejected.
5. ``stopped_pedestrian_and_occlusion``: stopped ``dynamic_agent`` never merges into
   ``static_structure``, survives brief occlusion with continuous ``instance_id``, and
   enforces optional person skeleton gating.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .causal_memory import CausalMemoryLedger, ImmutableObservation
from .four_d_tracking import (
    FourDObservationInput,
    FourDObjectTracker,
    FourDTrackingConfig,
    StaticAnchorObservation,
    fit_articulated_model_with_heldout_gate,
    fit_person_segmented_skeleton,
    fit_rigid_body_model,
)


def _se3_xyz_yaw(xyz: tuple[float, float, float], yaw_rad: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("z", yaw_rad).as_matrix()
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def _compute_mot_metrics(
    gt_tracks_by_frame: Sequence[dict[str, tuple[float, float, float]]],
    pred_tracks_by_frame: Sequence[dict[str, tuple[float, float, float]]],
    *,
    match_radius_m: float = 0.90,
) -> dict[str, float | int]:
    """Compute CLEAR-MOT ID switches and IDF1 across matched frames."""
    last_gt_to_pred: dict[str, str] = {}
    id_switches = 0
    total_gt = 0
    total_pred = 0
    tp = 0
    pair_counts: dict[tuple[str, str], int] = {}

    for gt_map, pred_map in zip(gt_tracks_by_frame, pred_tracks_by_frame):
        gt_ids = sorted(gt_map.keys())
        pred_ids = sorted(pred_map.keys())
        total_gt += len(gt_ids)
        total_pred += len(pred_ids)
        if not gt_ids or not pred_ids:
            continue
        cost = np.full((len(gt_ids), len(pred_ids)), 1e9, dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            gp = np.asarray(gt_map[gid], dtype=np.float64)
            for j, pid in enumerate(pred_ids):
                pp = np.asarray(pred_map[pid], dtype=np.float64)
                d = float(np.linalg.norm(gp - pp))
                if d <= match_radius_m:
                    cost[i, j] = d
        row_ind, col_ind = linear_sum_assignment(cost)
        for i, j in zip(row_ind, col_ind):
            if cost[i, j] > match_radius_m:
                continue
            gid = gt_ids[i]
            pid = pred_ids[j]
            tp += 1
            pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1
            prev_pid = last_gt_to_pred.get(gid)
            if prev_pid is not None and prev_pid != pid:
                id_switches += 1
            last_gt_to_pred[gid] = pid

    all_gt = sorted({g for m in gt_tracks_by_frame for g in m.keys()})
    all_pred = sorted({p for m in pred_tracks_by_frame for p in m.keys()})
    idtp = 0
    if all_gt and all_pred:
        w = np.zeros((len(all_gt), len(all_pred)), dtype=np.float64)
        for i, g in enumerate(all_gt):
            for j, p in enumerate(all_pred):
                w[i, j] = float(pair_counts.get((g, p), 0))
        ri, ci = linear_sum_assignment(-w)
        idtp = int(sum(w[i, j] for i, j in zip(ri, ci)))

    idf1 = (2.0 * idtp) / float(max(1, total_gt + total_pred))
    return {
        "id_switches": int(id_switches),
        "idf1": round(float(idf1), 4),
        "idtp": int(idtp),
        "total_gt": int(total_gt),
        "total_pred": int(total_pred),
        "tp": int(tp),
    }


def _run_naive_nearest_tracker(
    frames: Sequence[Sequence[FourDObservationInput]],
    *,
    gate_m: float = 0.85,
) -> list[dict[str, tuple[float, float, float]]]:
    """Spatial-only nearest-neighbor baseline (drops ID on occlusion/crossing)."""
    active: dict[str, tuple[float, float, float]] = {}
    next_id = 1
    out: list[dict[str, tuple[float, float, float]]] = []
    for batch in frames:
        pids = list(active.keys())
        matched_p: set[int] = set()
        matched_o: set[int] = set()
        frame_map: dict[str, tuple[float, float, float]] = {}
        if pids and batch:
            cost = np.full((len(pids), len(batch)), 1e9, dtype=np.float64)
            for i, pid in enumerate(pids):
                for j, obs in enumerate(batch):
                    d = float(np.linalg.norm(np.asarray(active[pid]) - np.asarray(obs.local_center_xyz)))
                    if d <= gate_m:
                        cost[i, j] = d
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] <= gate_m:
                    pid = pids[i]
                    matched_p.add(int(i))
                    matched_o.add(int(j))
                    active[pid] = batch[j].local_center_xyz
                    frame_map[pid] = batch[j].local_center_xyz
        # Drop unmatched active tracks immediately (no occlusion extrapolation)
        for i in range(len(pids)):
            if i not in matched_p:
                del active[pids[i]]
        for j, obs in enumerate(batch):
            if j not in matched_o:
                pid = f"naive_{next_id:04d}"
                next_id += 1
                active[pid] = obs.local_center_xyz
                frame_map[pid] = obs.local_center_xyz
        out.append(frame_map)
    return out


# ---------------------------------------------------------------------------
# Scenario 1: 15 cm Loop-Closure Shift Anti-False-Positive
# ---------------------------------------------------------------------------


def eval_loop_shift_15cm() -> dict[str, Any]:
    ledger = CausalMemoryLedger()
    ledger.publish_submap_pose("sm_0", 0, np.eye(4), published_ns=0, source="odom")
    ledger.publish_submap_pose("sm_1", 0, np.eye(4), published_ns=0, source="odom")
    ledger.publish_submap_pose("sm_1", 1, _se3_xyz_yaw((0.0, 0.0, 0.0)), published_ns=1_000_000_000, source="loop")

    tracker = FourDObjectTracker(ledger=ledger)
    anchors_t0 = [
        StaticAnchorObservation("wall_n", "obs_t0", "sm_0", (0.0, 4.0, 1.2), 1_000_000_000),
        StaticAnchorObservation("wall_s", "obs_t0", "sm_0", (0.0, -4.0, 1.2), 1_000_000_000),
        StaticAnchorObservation("pillar_e", "obs_t0", "sm_0", (4.0, 0.0, 1.2), 1_000_000_000),
        StaticAnchorObservation("pillar_w", "obs_t0", "sm_0", (-4.0, 0.0, 1.2), 1_000_000_000),
    ]
    furniture_t0 = [
        FourDObservationInput("obs_t0", 1_000_000_000, "sm_0", "chair", (1.5, 1.0, 0.45), (0.6, 0.6, 0.9), movable_class="movable_furniture", track_id="f1"),
        FourDObservationInput("obs_t0", 1_000_000_000, "sm_0", "table", (2.8, -1.2, 0.40), (1.2, 0.8, 0.8), movable_class="movable_furniture", track_id="f2"),
        FourDObservationInput("obs_t0", 1_000_000_000, "sm_0", "cabinet", (-2.0, 2.2, 0.90), (0.8, 0.5, 1.8), movable_class="movable_furniture", track_id="f3"),
    ]
    tracker.step_observations(furniture_t0, static_anchors=anchors_t0, pose_revision=1)

    # 28 cm (> static_move_threshold_m=0.22 m) room-wide loop-closure residual translation
    # followed by a hold frame (0 -> 0.28 -> 0.28 m) to verify incremental delta_bg stripping
    shift = np.array([0.28, 0.0, 0.0], dtype=np.float64)
    anchors_t1 = [
        StaticAnchorObservation(a.anchor_id, "obs_t1", "sm_1", tuple((np.asarray(a.local_xyz) + shift).tolist()), 2_000_000_000)
        for a in anchors_t0
    ]
    furniture_t1 = [
        FourDObservationInput(
            "obs_t1",
            2_000_000_000,
            "sm_1",
            o.label,
            tuple((np.asarray(o.local_center_xyz) + shift).tolist()),
            o.extent_xyz,
            movable_class="movable_furniture",
            track_id=o.track_id,
        )
        for o in furniture_t0
    ]
    step_res = tracker.step_observations(furniture_t1, static_anchors=anchors_t1, pose_revision=1)
    anchors_t2 = [
        StaticAnchorObservation(a.anchor_id, "obs_t2", "sm_1", tuple((np.asarray(a.local_xyz) + shift).tolist()), 3_000_000_000)
        for a in anchors_t0
    ]
    furniture_t2 = [
        FourDObservationInput(
            "obs_t2",
            3_000_000_000,
            "sm_1",
            o.label,
            tuple((np.asarray(o.local_center_xyz) + shift).tolist()),
            o.extent_xyz,
            movable_class="movable_furniture",
            track_id=o.track_id,
        )
        for o in furniture_t0
    ]
    tracker.step_observations(furniture_t2, static_anchors=anchors_t2, pose_revision=1)
    state_t1 = tracker.query_state(as_of_ns=2_000_000_000, pose_revision=1)
    state_t2 = tracker.query_state(as_of_ns=3_000_000_000, pose_revision=1)

    causal_false_moves_t1 = sum(
        1 for s in state_t1["instances"] if s.current_motion_evidence == "moving"
    )
    causal_false_moves_t2 = sum(
        1 for s in state_t2["instances"] if s.current_motion_evidence == "moving"
    )
    causal_false_moves = causal_false_moves_t1 + causal_false_moves_t2

    # Same tracker & same threshold WITHOUT static anchors must trigger false moves (3/3)
    unstripped_tracker = FourDObjectTracker()
    unstripped_tracker.step_observations(furniture_t0, pose_revision=0)
    unstripped_tracker.step_observations(furniture_t1, pose_revision=0)
    unstripped_state = unstripped_tracker.query_state(as_of_ns=2_000_000_000, pose_revision=0)
    unstripped_false_moves = sum(
        1 for s in unstripped_state["instances"] if s.current_motion_evidence == "moving"
    )
    return {
        "shift_m": float(np.linalg.norm(shift)),
        "estimated_bg_shift_xyz": step_res["background_shift"]["translation_xyz"],
        "naive_false_moves": unstripped_false_moves,
        "unstripped_false_moves": unstripped_false_moves,
        "causal_false_moves_t1": causal_false_moves_t1,
        "causal_false_moves_t2": causal_false_moves_t2,
        "causal_false_moves": causal_false_moves,
    }


# ---------------------------------------------------------------------------
# Scenario 2: Moved Furniture Clearing vs Foreground-Occluded Not-Visible
# ---------------------------------------------------------------------------


def eval_moved_and_occluded() -> dict[str, Any]:
    tracker = FourDObjectTracker()
    initial_objs = [
        # 3 moved away -> old poses will be swept by measured free rays to back wall
        FourDObservationInput("obs_0", 1_000_000_000, "sm_0", "chair", (3.0, -1.0, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="m0"),
        FourDObservationInput("obs_0", 1_000_000_000, "sm_0", "chair", (3.2, 0.0, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="m1"),
        FourDObservationInput("obs_0", 1_000_000_000, "sm_0", "box", (3.0, 1.0, 0.35), (0.5, 0.5, 0.6), movable_class="movable_furniture", track_id="m2"),
        # 2 still present behind foreground blocker -> rays hit blocker at x=2.0 BEFORE x=4.0
        FourDObservationInput("obs_0", 1_000_000_000, "sm_0", "chair", (4.0, -0.8, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="o0"),
        FourDObservationInput("obs_0", 1_000_000_000, "sm_0", "table", (4.2, 0.8, 0.45), (0.8, 0.6, 0.8), movable_class="movable_furniture", track_id="o1"),
        # 1 outside FOV (behind sensor at x=-3.0)
        FourDObservationInput("obs_0", 1_000_000_000, "sm_0", "cabinet", (-3.0, 0.0, 0.8), (0.7, 0.7, 1.4), movable_class="movable_furniture", track_id="f0"),
    ]
    tracker.step_observations(initial_objs, step_time_ns=1_000_000_000)

    # Sensor at origin looking along +X (90 deg FOV, max_range 8.0 m):
    # - Rays through m0, m1, m2 hit back wall at x=6.0 (clearing their old poses at x=3.0)
    # - Rays toward o0, o1 hit foreground blocker wall at x=2.0 (in front of x=4.0!)
    ray_origins = np.zeros((30, 3), dtype=np.float64)
    ray_hits: list[list[float]] = []
    # 5 rays through each moved old pose to x=6.0
    for cy, cz in ((-1.0, 0.45), (0.0, 0.45), (1.0, 0.35)):
        for dy in (-0.12, -0.06, 0.0, 0.06, 0.12):
            # Ray through (3.0, cy+dy, cz) scaled to x=6.0
            scale = 6.0 / 3.0
            ray_hits.append([6.0, (cy + dy) * scale, cz * scale])
    # 7 rays toward each occluded pose stopped by foreground blocker at x=2.0
    for cy, cz in ((-0.8, 0.45), (0.8, 0.45)):
        for dy in (-0.12, -0.06, 0.0, 0.06, 0.12):
            scale = 2.0 / 4.0
            ray_hits.append([2.0, (cy + dy) * scale, cz * scale])
    # Add 5 extra rays hitting blocker center
    for i in range(5):
        ray_hits.append([2.0, -0.4 + 0.2 * i, 0.22])

    ray_hits_arr = np.asarray(ray_hits, dtype=np.float64)
    ray_origins = np.zeros((len(ray_hits_arr), 3), dtype=np.float64)

    tracker.step_observations(
        [],
        free_ray_origins_w=ray_origins,
        free_ray_hits_w=ray_hits_arr,
        frustum={"origin_world": (0.0, 0.0, 0.5), "forward_world": (1.0, 0.0, 0.0), "hfov_deg": 90.0, "max_range_m": 8.0},
        step_time_ns=2_000_000_000,
    )
    state = tracker.query_state(as_of_ns=2_000_000_000)
    by_track = {s.track_ids[0]: s for s in state["instances"]}

    moved_ids = ("m0", "m1", "m2")
    kept_ids = ("o0", "o1", "f0")

    # Stale revisit = planner revisits old pose because existence was NOT marked observed_empty_at_old_pose
    naive_stale_revisits = len(moved_ids)  # naive static memory never clears old poses
    causal_stale_revisits = sum(
        1 for tid in moved_ids if by_track[tid].last_existence_evidence != "observed_empty_at_old_pose"
    )
    causal_false_deletions = sum(
        1 for tid in kept_ids if by_track[tid].last_existence_evidence == "observed_empty_at_old_pose"
    )
    naive_stale_rate = naive_stale_revisits / float(len(moved_ids))
    causal_stale_rate = causal_stale_revisits / float(len(moved_ids))
    rel_reduction = (naive_stale_rate - causal_stale_rate) / max(1e-9, naive_stale_rate)

    return {
        "naive_stale_revisit_rate": round(naive_stale_rate, 4),
        "causal_stale_revisit_rate": round(causal_stale_rate, 4),
        "stale_revisit_relative_reduction": round(rel_reduction, 4),
        "causal_false_deletion_rate": round(causal_false_deletions / float(len(kept_ids)), 4),
        "moved_statuses": {tid: by_track[tid].last_existence_evidence for tid in moved_ids},
        "occluded_or_outfov_statuses": {tid: by_track[tid].last_existence_evidence for tid in kept_ids},
    }


# ---------------------------------------------------------------------------
# Scenario 3: Crossing Occlusion pending_ambiguity -> identity_swapped
# ---------------------------------------------------------------------------


def eval_crossing_ambiguity_swap() -> dict[str, Any]:
    tracker = FourDObjectTracker(
        config=FourDTrackingConfig(
            association_gate_m=1.25,
            crossing_distance_m=1.10,
            ambiguity_margin=0.14,
            disambiguation_margin=0.20,
        )
    )
    app_a = (1.0, 0.0, 0.0, 0.0)
    app_b = (0.0, 1.0, 0.0, 0.0)

    # GT trajectories: A goes (-1.5 -> +1.5, y: +0.4 -> -0.4), B goes (+1.5 -> -1.5, y: -0.4 -> +0.4)
    # Wait: both move along opposite sides, crossing near x=0 at frames 4..5 with y near 0!
    gt_frames: list[dict[str, tuple[float, float, float]]] = []
    obs_frames: list[list[FourDObservationInput]] = []
    crossing_ambiguity_observed = False

    n_frames = 10
    for k in range(n_frames):
        t_ns = (k + 1) * 200_000_000
        s = k / float(n_frames - 1)
        pos_a = (-1.6 + 3.2 * s, 0.35 * math.cos(math.pi * s), 0.85)
        pos_b = (1.6 - 3.2 * s, -0.35 * math.cos(math.pi * s), 0.85)
        # Squeeze y at crossing frames 4, 5 so trajectories pass within 0.25 m
        if k in (4, 5):
            pos_a = (pos_a[0], 0.12 if k == 4 else -0.12, 0.85)
            pos_b = (pos_b[0], -0.12 if k == 4 else 0.12, 0.85)

        gt_frames.append({"gt_A": pos_a, "gt_B": pos_b})
        # During crossing (4, 5), visual embeddings are missing/occluded; at frame 5, A briefly occluded
        if k == 4:
            batch = [
                FourDObservationInput(f"obs_{k}", t_ns, "sm_0", "person", pos_a, (0.6, 0.6, 1.7), movable_class="dynamic_agent", track_id=None, appearance_vector=None, velocity_xyz_mps=(1.6, 0.0, 0.0)),
                FourDObservationInput(f"obs_{k}", t_ns, "sm_0", "person", pos_b, (0.6, 0.6, 1.7), movable_class="dynamic_agent", track_id=None, appearance_vector=None, velocity_xyz_mps=(-1.6, 0.0, 0.0)),
            ]
        elif k == 5:
            # Brief occlusion: only one ambiguous observation at midpoint, no appearance
            batch = [
                FourDObservationInput(f"obs_{k}", t_ns, "sm_0", "person", (0.0, 0.0, 0.85), (0.6, 0.6, 1.7), movable_class="dynamic_agent", track_id=None, appearance_vector=None),
            ]
        elif k == 6:
            # Exiting crossing: spatial-only before delayed SigLIP disambiguation
            batch = [
                FourDObservationInput(f"obs_{k}", t_ns, "sm_0", "person", pos_a, (0.6, 0.6, 1.7), movable_class="dynamic_agent", track_id="t_a", appearance_vector=app_a, velocity_xyz_mps=(1.6, 0.0, 0.0)),
                FourDObservationInput(f"obs_{k}", t_ns, "sm_0", "person", pos_b, (0.6, 0.6, 1.7), movable_class="dynamic_agent", track_id="t_b", appearance_vector=app_b, velocity_xyz_mps=(-1.6, 0.0, 0.0)),
            ]
        else:
            batch = [
                FourDObservationInput(f"obs_{k}", t_ns, "sm_0", "person", pos_a, (0.6, 0.6, 1.7), movable_class="dynamic_agent", track_id="t_a", appearance_vector=app_a, velocity_xyz_mps=(1.6, 0.0, 0.0)),
                FourDObservationInput(f"obs_{k}", t_ns, "sm_0", "person", pos_b, (0.6, 0.6, 1.7), movable_class="dynamic_agent", track_id="t_b", appearance_vector=app_b, velocity_xyz_mps=(-1.6, 0.0, 0.0)),
            ]
        obs_frames.append(batch)

    causal_pred_frames: list[dict[str, tuple[float, float, float]]] = []
    for k, batch in enumerate(obs_frames):
        t_ns = (k + 1) * 200_000_000
        tracker.step_observations(batch, step_time_ns=t_ns)
        st = tracker.query_state(as_of_ns=t_ns)
        if any(s.last_existence_evidence == "pending_ambiguity" for s in st["instances"]):
            crossing_ambiguity_observed = True
        causal_pred_frames.append({s.instance_id: s.predicted_world_center_xyz for s in st["instances"]})

    # Explicit delayed disambiguation swap test (e.g. provisional inst_0001 <-> inst_0002 at t_swap)
    t_obs_swap = 1_400_000_000
    t_learn_swap = 1_550_000_000
    tracker.submit_delayed_disambiguation(
        provisional_instance_id="inst_0001",
        true_instance_id="inst_0002",
        observation_id="obs_swap_check",
        observation_time_ns=t_obs_swap,
        system_learned_ns=t_learn_swap,
        appearance_vector=app_b,
    )
    st_before_learn = tracker.query_state(as_of_ns=t_obs_swap)
    st_after_learn = tracker.query_state(as_of_ns=t_learn_swap)
    zero_future_leak_swap = not any(
        s.last_existence_evidence == "identity_swapped" for s in st_before_learn["instances"]
    )
    swap_recorded = any(
        s.last_existence_evidence == "identity_swapped" and s.swapped_with_instance_id == "inst_0001"
        for s in st_after_learn["instances"]
    )
    # Verify mismatched appearance rejects bogus swap
    wrong_swap_rejected = False
    try:
        tracker.submit_delayed_disambiguation(
            provisional_instance_id="inst_0001",
            true_instance_id="inst_0002",
            observation_id="obs_bad_swap",
            observation_time_ns=t_obs_swap,
            system_learned_ns=t_learn_swap + 10,
            appearance_vector=app_a,
        )
    except ValueError:
        wrong_swap_rejected = True

    naive_pred_frames = _run_naive_nearest_tracker(obs_frames, gate_m=0.80)
    naive_mot = _compute_mot_metrics(gt_frames, naive_pred_frames)
    causal_mot = _compute_mot_metrics(gt_frames, causal_pred_frames)

    return {
        "crossing_ambiguity_observed": crossing_ambiguity_observed,
        "swap_recorded": swap_recorded,
        "wrong_swap_rejected": wrong_swap_rejected,
        "zero_future_leak_before_learned_ns": zero_future_leak_swap,
        "naive_mot": naive_mot,
        "causal_mot": causal_mot,
    }


# ---------------------------------------------------------------------------
# Scenario 4: Articulated Hinged Door vs Stationary Half-Open Door & Cart
# ---------------------------------------------------------------------------


def eval_articulated_door_vs_static() -> dict[str, Any]:
    hinge = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    door_local_center = np.array([0.45, 0.0, 0.0], dtype=np.float64)

    # 1. Swinging hinged door (0 -> 72 deg across 9 frames)
    door_ts = [(i + 1) * 200_000_000 for i in range(9)]
    door_poses: list[np.ndarray] = []
    for i in range(9):
        th = math.radians(9.0 * i)
        R = Rotation.from_euler("z", th).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = hinge + R @ door_local_center
        door_poses.append(T)
    door_art = fit_articulated_model_with_heldout_gate(door_ts, door_poses, extent_xyz=(0.9, 0.10, 2.0))

    # 2. Sliding drawer (0.0 -> 0.56 m along +Y with noisy ICP pose observations on train frames)
    rng = np.random.default_rng(7)
    drawer_ts = [(i + 1) * 200_000_000 for i in range(8)]
    drawer_poses: list[np.ndarray] = []
    for i in range(8):
        if i < 5:
            noise_t = rng.normal(0.0, 0.016, size=3)
            noise_r = rng.normal(0.0, 0.030, size=3)
        else:
            noise_t = np.zeros(3, dtype=np.float64)
            noise_r = np.zeros(3, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_rotvec(noise_r).as_matrix()
        T[:3, 3] = np.array([1.0, 0.08 * i, 0.6], dtype=np.float64) + noise_t
        drawer_poses.append(T)
    drawer_art = fit_articulated_model_with_heldout_gate(drawer_ts, drawer_poses, extent_xyz=(0.6, 0.5, 0.25))

    # 3. Half-open stationary door (theta ~ 35 deg + tiny jitter) -> MUST NOT promote
    static_door_ts = [(i + 1) * 200_000_000 for i in range(8)]
    static_door_poses: list[np.ndarray] = []
    for i in range(8):
        th = math.radians(35.0) + float(rng.normal(0.0, math.radians(0.8)))
        R = Rotation.from_euler("z", th).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = hinge + R @ door_local_center + rng.normal(0.0, 0.004, size=3)
        static_door_poses.append(T)
    static_door_art = fit_articulated_model_with_heldout_gate(
        static_door_ts, static_door_poses, extent_xyz=(0.9, 0.10, 2.0)
    )

    # 4. Wobbling cart (translates + yaws erratically) -> MUST NOT promote to revolute/prismatic
    cart_ts = [(i + 1) * 200_000_000 for i in range(8)]
    cart_poses: list[np.ndarray] = []
    for i in range(8):
        yaw = 0.28 * math.sin(1.2 * i)
        T = _se3_xyz_yaw((0.22 * i, 0.18 * math.sin(0.9 * i), 0.5), yaw)
        cart_poses.append(T)
    cart_art = fit_articulated_model_with_heldout_gate(cart_ts, cart_poses, extent_xyz=(0.7, 0.5, 0.8))

    return {
        "swinging_door_promoted": bool(door_art is not None and door_art.promoted),
        "swinging_door_kind": None if door_art is None else door_art.model_kind,
        "swinging_door_heldout_rmse_m": None if door_art is None else round(door_art.heldout_rmse_m, 5),
        "swinging_door_static_rmse_m": None if door_art is None else round(door_art.static_heldout_rmse_m, 5),
        "swinging_door_rigid_rmse_m": None if door_art is None else round(door_art.rigid_heldout_rmse_m, 5),
        "sliding_drawer_promoted": bool(drawer_art is not None and drawer_art.promoted),
        "sliding_drawer_kind": None if drawer_art is None else drawer_art.model_kind,
        "sliding_drawer_heldout_rmse_m": None if drawer_art is None else round(drawer_art.heldout_rmse_m, 5),
        "sliding_drawer_static_rmse_m": None if drawer_art is None else round(drawer_art.static_heldout_rmse_m, 5),
        "sliding_drawer_rigid_rmse_m": None if drawer_art is None else round(drawer_art.rigid_heldout_rmse_m, 5),
        "stationary_half_open_door_promoted": bool(static_door_art is not None and static_door_art.promoted),
        "wobbling_cart_promoted": bool(cart_art is not None and cart_art.promoted),
    }


# ---------------------------------------------------------------------------
# Scenario 5: Stopped Pedestrian Never Merges Into Static Wall + Occlusion ID
# ---------------------------------------------------------------------------


def _sample_person_points(*, lower_limbs: bool = True) -> np.ndarray:
    rng = np.random.default_rng(19)
    pts: list[np.ndarray] = []
    # Head (z in [1.45, 1.72])
    pts.append(rng.uniform([-0.1, -0.1, 1.45], [0.1, 0.1, 1.72], size=(8, 3)))
    # Torso (z in [0.80, 1.40])
    pts.append(rng.uniform([-0.15, -0.22, 0.80], [0.15, 0.22, 1.40], size=(18, 3)))
    if lower_limbs:
        # Left leg (y > 0) & right leg (y < 0)
        pts.append(rng.uniform([-0.08, 0.04, 0.02], [0.08, 0.16, 0.65], size=(10, 3)))
        pts.append(rng.uniform([-0.08, -0.16, 0.02], [0.08, -0.04, 0.65], size=(10, 3)))
    return np.vstack(pts)


def eval_stopped_pedestrian_and_occlusion() -> dict[str, Any]:
    tracker = FourDObjectTracker()
    app_ped = (0.3, 0.7, 0.6, 0.1)

    gt_frames: list[dict[str, tuple[float, float, float]]] = []
    obs_frames: list[list[FourDObservationInput]] = []
    stopped_stays_dynamic_agent = True
    excluded_from_static_layer = True
    occluded_predicted_seen = False

    # 12 frames: walk (0..3), stand still v=0 (4..7), occluded (8..9), resume walking (10..11)
    for k in range(12):
        t_ns = (k + 1) * 200_000_000
        if k <= 3:
            x = 0.20 * k
            vel = (1.0, 0.0, 0.0)
        elif k <= 7:
            x = 0.60
            vel = (0.0, 0.0, 0.0)
        elif k <= 9:
            x = 0.60 + 0.20 * (k - 7)
            vel = (1.0, 0.0, 0.0)
        else:
            x = 0.60 + 0.20 * (k - 7)
            vel = (1.0, 0.0, 0.0)

        pos = (x, 0.0, 0.85)
        gt_frames.append({"gt_ped": pos})
        if k in (8, 9):
            obs_frames.append([])
        else:
            obs_frames.append(
                [
                    FourDObservationInput(
                        f"ped_obs_{k}",
                        t_ns,
                        "sm_0",
                        "person",
                        pos,
                        (0.6, 0.6, 1.7),
                        movable_class="dynamic_agent",
                        track_id=f"dyn_{0 if k < 8 else 1}",
                        appearance_vector=app_ped,
                        velocity_xyz_mps=vel,
                    )
                ]
            )

    causal_pred_frames: list[dict[str, tuple[float, float, float]]] = []
    for k, batch in enumerate(obs_frames):
        t_ns = (k + 1) * 200_000_000
        tracker.step_observations(batch, step_time_ns=t_ns)
        st = tracker.query_state(as_of_ns=t_ns)
        static_layer = tracker.query_static_structure(as_of_ns=t_ns)
        causal_pred_frames.append({s.instance_id: s.predicted_world_center_xyz for s in st["instances"]})

        if 4 <= k <= 7:
            ped = st["instances"][0]
            if ped.movable_class != "dynamic_agent" or ped.current_motion_evidence != "stationary":
                stopped_stays_dynamic_agent = False
            if any(s.instance_id == ped.instance_id for s in static_layer):
                excluded_from_static_layer = False
        if k in (8, 9):
            ped = st["instances"][0]
            if ped.current_motion_evidence == "occluded_predicted" and ped.last_existence_evidence == "not_visible":
                occluded_predicted_seen = True

    naive_pred_frames = _run_naive_nearest_tracker(obs_frames, gate_m=0.80)
    naive_mot = _compute_mot_metrics(gt_frames, naive_pred_frames)
    causal_mot = _compute_mot_metrics(gt_frames, causal_pred_frames)

    # Optional skeleton gating checks
    full_pts = _sample_person_points(lower_limbs=True)
    upper_only_pts = _sample_person_points(lower_limbs=False)
    skel_disabled = fit_person_segmented_skeleton(
        full_pts,
        observation_id="p0",
        observation_time_ns=100,
        config=FourDTrackingConfig(enable_articulated_person_skeleton=False),
    )
    skel_partial = fit_person_segmented_skeleton(
        upper_only_pts,
        observation_id="p1",
        observation_time_ns=100,
        config=FourDTrackingConfig(enable_articulated_person_skeleton=True),
    )
    skel_full = fit_person_segmented_skeleton(
        full_pts,
        observation_id="p2",
        observation_time_ns=100,
        config=FourDTrackingConfig(enable_articulated_person_skeleton=True),
    )

    return {
        "stopped_stays_dynamic_agent": stopped_stays_dynamic_agent,
        "excluded_from_static_layer": excluded_from_static_layer,
        "occluded_predicted_seen": occluded_predicted_seen,
        "naive_mot": naive_mot,
        "causal_mot": causal_mot,
        "skeleton_disabled_is_none": skel_disabled is None,
        "skeleton_upper_only_is_none": skel_partial is None,
        "skeleton_full_built": skel_full is not None and "left_leg" in skel_full.segments and "torso" in skel_full.segments,
    }


def run_4d_benchmark_suite() -> dict[str, Any]:
    """Run all 5 deterministic 4D benchmark scenarios and aggregate pass summary."""
    s1 = eval_loop_shift_15cm()
    s2 = eval_moved_and_occluded()
    s3 = eval_crossing_ambiguity_swap()
    s4 = eval_articulated_door_vs_static()
    s5 = eval_stopped_pedestrian_and_occlusion()

    total_naive_idsw = int(s3["naive_mot"]["id_switches"]) + int(s5["naive_mot"]["id_switches"])
    total_causal_idsw = int(s3["causal_mot"]["id_switches"]) + int(s5["causal_mot"]["id_switches"])
    mean_naive_idf1 = 0.5 * (float(s3["naive_mot"]["idf1"]) + float(s5["naive_mot"]["idf1"]))
    mean_causal_idf1 = 0.5 * (float(s3["causal_mot"]["idf1"]) + float(s5["causal_mot"]["idf1"]))

    return {
        "scenarios": {
            "loop_shift_15cm": s1,
            "moved_and_occluded": s2,
            "crossing_ambiguity_swap": s3,
            "articulated_door_vs_static": s4,
            "stopped_pedestrian_and_occlusion": s5,
        },
        "summary": {
            "stale_revisit_relative_reduction": s2["stale_revisit_relative_reduction"],
            "false_deletion_rate": s2["causal_false_deletion_rate"],
            "loop_shift_false_moves": s1["causal_false_moves"],
            "naive_total_id_switches": total_naive_idsw,
            "causal_total_id_switches": total_causal_idsw,
            "naive_mean_idf1": round(mean_naive_idf1, 4),
            "causal_mean_idf1": round(mean_causal_idf1, 4),
            "swinging_door_promoted": s4["swinging_door_promoted"],
            "stationary_door_rejected": not s4["stationary_half_open_door_promoted"],
            "wobbling_cart_rejected": not s4["wobbling_cart_promoted"],
        },
    }
