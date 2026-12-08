"""Deterministic pure-CPU end-to-end 4D embodied navigation loop benchmark (Branch 8)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from embodied_navigation.agent.adapters.four_d_loop_wiring import build_four_d_embodied_loop
from embodied_navigation.agent.runtime.four_d_embodied_loop import FourDLoopStepInput
from embodied_navigation.agent.runtime.loop_clearance_gate import (
    LoopClearanceGate,
    pose_from_xyz_yaw,
)
from embodied_navigation.localization_mapping.semantic_mapping import (
    FourDObservationInput,
    StaticAnchorObservation,
)
from embodied_navigation.perception.dynamic_lidar_filter import (
    DynamicLidarFilterConfig,
    Se3Trajectory,
)
from embodied_navigation.perception.dynamic_track_estimator import IMMTrackerConfig
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker


def _make_tracker(mailbox: Path) -> NativeWaypointTracker:
    return NativeWaypointTracker(
        {
            "slam_pose_source": "livo_post_vio",
            "speed_mps": 0.6,
            "motion_end_s": 500.0,
            "interactive_mailbox": str(mailbox),
        }
    )


def _tick_tracker(
    tracker: NativeWaypointTracker,
    sim_s: float,
    pos: list[float],
    yaw_rad: float = 0.0,
) -> tuple[list[float], dict[str, Any]]:
    now_w = time.perf_counter()
    half = 0.5 * float(yaw_rad)
    quat_wxyz = [math.cos(half), 0.0, 0.0, math.sin(half)]
    return tracker.tick(
        current_sim_s=sim_s,
        odom_stamp_s=sim_s,
        position=pos,
        quat_wxyz=quat_wxyz,
        estimated_velocity=None,
        measured_yaw_rate=0.0,
        ready=True,
        now_wall=now_w,
        arrival_wall=now_w,
        frame_id="camera_init",
        child_frame_id="body",
        pose_source="livo_post_vio",
    )


def _drive_tracker_to_goal(
    tracker: NativeWaypointTracker,
    start_sim_s: float,
    start_pos: list[float],
    goal_pos: list[float],
    *,
    yaw_rad: float = 0.0,
    steps: int = 40,
) -> float:
    """Step NativeWaypointTracker smoothly along [start_pos -> goal_pos] until arrival."""
    s = np.asarray(start_pos, dtype=np.float64)
    g = np.asarray(goal_pos, dtype=np.float64)
    sim_t = float(start_sim_s)
    for k in range(1, steps + 1):
        alpha = min(1.0, float(k) / 15.0)
        pos = ((1.0 - alpha) * s + alpha * g).tolist()
        sim_t += 0.1
        _tick_tracker(tracker, sim_t, pos, yaw_rad=yaw_rad)
        if tracker.active_waypoint is None and k > 2:
            break
    return sim_t


def _read_receipts(mailbox: Path) -> list[dict[str, Any]]:
    rpath = mailbox / "receipts.jsonl"
    if not rpath.is_file():
        return []
    return [
        json.loads(line)
        for line in rpath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_corridor_rays_and_points(
    origin_w: np.ndarray,
    *,
    wall_y: float = 2.6,
    x_min: float = 1.6,
    x_max: float = 5.5,
) -> np.ndarray:
    """Create deterministic static corridor wall & back-wall points around a trajectory."""
    pts: list[list[float]] = []
    for x in np.linspace(x_min, x_max, 18):
        for z in (0.2, 0.5, 0.8, 1.1, 1.4):
            pts.append([float(x), wall_y, float(z)])
            pts.append([float(x), -wall_y, float(z)])
    for y in np.linspace(-1.4, 1.4, 15):
        for z in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 1.9, 2.2):
            pts.append([x_max + 0.5, float(y), float(z)])
    arr_w = np.asarray(pts, dtype=np.float64)
    return arr_w - origin_w[None, :]


def _make_pedestrian_cluster(center_w: np.ndarray) -> np.ndarray:
    pts: list[list[float]] = []
    for dx in (-0.12, 0.0, 0.12):
        for dy in (-0.12, 0.0, 0.12):
            for dz in (0.25, 0.40, 0.55):
                pts.append([float(center_w[0] + dx), float(center_w[1] + dy), float(dz)])
    return np.asarray(pts, dtype=np.float64)


def run_scenario_1_static_multifloor_and_loop_shift() -> dict[str, Any]:
    """Static multi-floor cruise + not_visible occlusion + 0.28 m global loop shift -> 0 false cancels."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "sc1_static_loop"
        mb = waypoint_mailbox.mailbox_for(run_dir)
        tracker = _make_tracker(mb)
        loop = build_four_d_embodied_loop(run_dir)
        try:
            _tick_tracker(tracker, 10.0, [0.0, 0.0, 0.0])
            T_sub_0 = np.eye(4, dtype=np.float64)

            # Step 1: Observe chair_1 + static anchor at rev=0, then dispatch goal
            chair_obs = FourDObservationInput(
                observation_id="obs_s1_1",
                observation_time_ns=10_000_000_000,
                submap_id="submap:0",
                label="chair",
                local_center_xyz=(3.0, 0.0, 0.0),
                extent_xyz=(0.6, 0.6, 0.8),
                movable_class="movable_furniture",
            )
            anchor_obs = StaticAnchorObservation(
                anchor_id="wall_anchor_1",
                observation_id="obs_s1_1",
                submap_id="submap:0",
                local_xyz=(2.0, 2.0, 0.5),
                observation_time_ns=10_000_000_000,
            )
            r1 = loop.step(
                FourDLoopStepInput(
                    step_time_s=10.0,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    submap_id="submap:0",
                    T_world_submap=T_sub_0,
                    object_observations=[chair_obs],
                    static_anchors=[anchor_obs],
                )
            )
            chair_iid = loop.four_d_tracker.resolve_instance_id_for_observation("obs_s1_1")
            loop.dispatch_goal(
                [3.0, 0.0, 0.0],
                target_label="chair",
                target_instance_id=chair_iid,
                submap_id="submap:0",
                T_world_submap=T_sub_0,
            )
            _tick_tracker(tracker, 10.1, [0.0, 0.0, 0.0])

            # Step 2: Temporary occlusion -> rays stop BEFORE chair (not_visible!)
            _tick_tracker(tracker, 10.5, [1.5, 0.0, 0.0])
            occ_origins = np.array([[1.5, 0.0, 0.0]] * 6, dtype=np.float64)
            occ_hits = np.array([[2.2, dy, 0.0] for dy in np.linspace(-0.2, 0.2, 6)], dtype=np.float64)
            r2 = loop.step(
                FourDLoopStepInput(
                    step_time_s=10.5,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([1.5, 0.0, 0.0], 0.0),
                    submap_id="submap:0",
                    T_world_submap=T_sub_0,
                    static_anchors=[
                        StaticAnchorObservation(
                            anchor_id="wall_anchor_1",
                            observation_id="obs_s1_2",
                            submap_id="submap:0",
                            local_xyz=(2.0, 2.0, 0.5),
                            observation_time_ns=10_500_000_000,
                        )
                    ],
                    free_ray_origins_w=occ_origins,
                    free_ray_hits_w=occ_hits,
                )
            )
            not_visible_stale = sum(1 for d in r2.scene_deltas if d.kind == "target_stale")

            # Step 3: +0.28 m global loop shift at rev=1!
            T_sub_1 = pose_from_xyz_yaw([0.28, 0.0, 0.0], 0.0)
            _tick_tracker(tracker, 11.0, [1.78, 0.0, 0.0])
            r3 = loop.step(
                FourDLoopStepInput(
                    step_time_s=11.0,
                    pose_revision=1,
                    pre_loop_T_world_body=pose_from_xyz_yaw([1.5, 0.0, 0.0], 0.0),
                    T_world_body=pose_from_xyz_yaw([1.78, 0.0, 0.0], 0.0),
                    submap_id="submap:0",
                    T_world_submap=T_sub_1,
                    submap_poses={"submap:0": (1, T_sub_1, 11_000_000_000)},
                    static_anchors=[
                        StaticAnchorObservation(
                            anchor_id="wall_anchor_1",
                            observation_id="obs_s1_3",
                            submap_id="submap:0",
                            local_xyz=(2.0, 2.0, 0.5),
                            observation_time_ns=11_000_000_000,
                        )
                    ],
                    localization_health={
                        "status": "loop_revision_jump",
                        "loop_revised": True,
                        "loop_jump_m": 0.28,
                        "pose_revision": 1,
                    },
                    post_loop_clearance_m=0.85,
                )
            )
            # Arrive at floor 1 waypoint & advance to floor 2 (+3.25 m)
            sim_t = _drive_tracker_to_goal(tracker, 11.1, [1.78, 0.0, 0.0], [3.0, 0.0, 0.0])
            p_f2 = loop.dispatch_goal(
                [5.0, 0.0, 3.25],
                target_label="chair",
                submap_id="submap:0",
                T_world_submap=T_sub_1,
                preempt=True,
            )
            _tick_tracker(tracker, sim_t + 0.1, [3.0, 0.0, 0.0])
            sim_t = _drive_tracker_to_goal(tracker, sim_t + 0.2, [3.0, 0.0, 0.0], [5.0, 0.0, 3.25])

            # Observe floor-2 chair on floor 2 and verify pre-STOP passes
            loop.step(
                FourDLoopStepInput(
                    step_time_s=sim_t,
                    pose_revision=1,
                    T_world_body=pose_from_xyz_yaw([4.2, 0.0, 3.25], 0.0),
                    submap_id="submap:0",
                    T_world_submap=T_sub_1,
                    object_observations=[
                        FourDObservationInput(
                            observation_id="obs_s1_4",
                            observation_time_ns=int(round(sim_t * 1e9)),
                            submap_id="submap:0",
                            label="chair",
                            local_center_xyz=(5.0 - 0.28, 0.0, 3.25),
                            extent_xyz=(0.6, 0.6, 0.8),
                            movable_class="movable_furniture",
                        )
                    ],
                )
            )
            chair_f2_iid = loop.four_d_tracker.resolve_instance_id_for_observation("obs_s1_4")
            stop_chk = loop.verify_stop(
                T_world_body=pose_from_xyz_yaw([4.2, 0.0, 3.25], 0.0),
                pose_revision=1,
                as_of_ns=int(round(sim_t * 1e9)),
                target_instance_id=chair_f2_iid,
                target_label="chair",
            )
            receipts = _read_receipts(mb)
            reached = any(
                r.get("seq") == p_f2["seq"] and r.get("event") == "waypoint_reached"
                for r in receipts
            )
            return {
                "static_false_cancels": r3.metrics["static_false_cancels"],
                "not_visible_false_deltas": not_visible_stale,
                "loop_gate_decision": r3.loop_gate_decision.decision if r3.loop_gate_decision else None,
                "global_loop_shift_m": round(r3.loop_gate_decision.global_pose_shift_m, 4) if r3.loop_gate_decision else 0.0,
                "rel_goal_delta_m": round(r3.loop_gate_decision.relative_translation_delta_m, 6) if r3.loop_gate_decision else 1.0,
                "step1_action": r1.action_taken,
                "step2_action": r2.action_taken,
                "step3_action": r3.action_taken,
                "arrived_multifloor": reached,
                "stop_verified": stop_chk.allowed,
            }
        finally:
            loop.close()


def run_scenario_2_dynamic_pedestrian_preempt_cancel_resume() -> dict[str, Any]:
    """Branch 6 dynamic LiDAR/IMM -> Arbiter preempt (with alt) + recoverable cancel & resume (no alt)."""
    # Part A: With safe alternate -> preempt
    with tempfile.TemporaryDirectory() as tmp_a:
        run_a = Path(tmp_a) / "sc2_preempt"
        mb_a = waypoint_mailbox.mailbox_for(run_a)
        tr_a = _make_tracker(mb_a)
        loop_a = build_four_d_embodied_loop(
            run_a,
            lidar_config=DynamicLidarFilterConfig(voxel_m=0.20, static_confirm_scans=1),
            imm_config=IMMTrackerConfig(corridor_half_width_m=0.8, corridor_block_distance_m=3.5),
        )
        try:
            _tick_tracker(tr_a, 20.0, [0.0, 0.0, 0.0])
            loop_a.dispatch_goal(
                [4.0, 0.0, 0.0],
                target_label="chair",
                candidates=[{"id": "alt_side", "goal_xyz_m": [2.5, -2.5, 0.0]}],
            )
            _tick_tracker(tr_a, 20.05, [0.0, 0.0, 0.0])

            traj_a = Se3Trajectory(
                [(t, np.eye(4)) for t in (19.9, 20.0, 20.1, 20.2, 20.3, 20.5)]
            )
            static_pts = _make_corridor_rays_and_points(np.zeros(3))
            # Scan 1: clear corridor (establish ever_free along [0,0]->[5.5,0])
            loop_a.step(
                FourDLoopStepInput(
                    step_time_s=20.1,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    lidar_points_lidar=static_pts,
                    lidar_point_times_s=np.full(len(static_pts), 20.1),
                    trajectory=traj_a,
                )
            )
            # Scan 2 & 3: pedestrian steps into corridor [2.0 -> 1.6, 0, 0] and IMM converges
            ped_pts_1 = _make_pedestrian_cluster(np.array([2.0, 0.0, 0.0]))
            scan2 = np.vstack([static_pts, ped_pts_1])
            loop_a.step(
                FourDLoopStepInput(
                    step_time_s=20.2,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    lidar_points_lidar=scan2,
                    lidar_point_times_s=np.full(len(scan2), 20.2),
                    trajectory=traj_a,
                )
            )
            ped_pts_2 = _make_pedestrian_cluster(np.array([1.6, 0.0, 0.0]))
            scan3 = np.vstack([static_pts, ped_pts_2])
            rep_preempt = loop_a.step(
                FourDLoopStepInput(
                    step_time_s=20.3,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    lidar_points_lidar=scan3,
                    lidar_point_times_s=np.full(len(scan3), 20.3),
                    trajectory=traj_a,
                )
            )
            _tick_tracker(tr_a, 20.25, [0.0, 0.0, 0.0])
            receipts_a = _read_receipts(mb_a)
            preempt_accepted = any(
                r.get("event") == "waypoint_accepted" and r.get("seq") == rep_preempt.active_seq
                for r in receipts_a
            )
        finally:
            loop_a.close()

    # Part B: No alternate -> recoverable cancel (NOT stop) -> pedestrian leaves -> resume & arrive
    with tempfile.TemporaryDirectory() as tmp_b:
        run_b = Path(tmp_b) / "sc2_cancel_resume"
        mb_b = waypoint_mailbox.mailbox_for(run_b)
        tr_b = _make_tracker(mb_b)
        loop_b = build_four_d_embodied_loop(
            run_b,
            lidar_config=DynamicLidarFilterConfig(voxel_m=0.20, static_confirm_scans=1),
            imm_config=IMMTrackerConfig(corridor_half_width_m=0.8, corridor_block_distance_m=3.5, track_timeout_s=0.6),
        )
        try:
            _tick_tracker(tr_b, 20.0, [0.0, 0.0, 0.0])
            loop_b.dispatch_goal([4.0, 0.0, 0.0], target_label="chair", candidates=[])
            _tick_tracker(tr_b, 20.05, [0.0, 0.0, 0.0])

            traj_b = Se3Trajectory(
                [(t, np.eye(4)) for t in (19.9, 20.0, 20.1, 20.2, 20.3, 20.5, 21.0, 21.2, 22.0)]
            )
            static_pts = _make_corridor_rays_and_points(np.zeros(3))
            loop_b.step(
                FourDLoopStepInput(
                    step_time_s=20.1,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    lidar_points_lidar=static_pts,
                    lidar_point_times_s=np.full(len(static_pts), 20.1),
                    trajectory=traj_b,
                )
            )
            ped_pts_1 = _make_pedestrian_cluster(np.array([2.0, 0.0, 0.0]))
            scan2 = np.vstack([static_pts, ped_pts_1])
            loop_b.step(
                FourDLoopStepInput(
                    step_time_s=20.2,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    lidar_points_lidar=scan2,
                    lidar_point_times_s=np.full(len(scan2), 20.2),
                    trajectory=traj_b,
                )
            )
            ped_pts_2 = _make_pedestrian_cluster(np.array([1.6, 0.0, 0.0]))
            scan3 = np.vstack([static_pts, ped_pts_2])
            rep_cancel = loop_b.step(
                FourDLoopStepInput(
                    step_time_s=20.3,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    lidar_points_lidar=scan3,
                    lidar_point_times_s=np.full(len(scan3), 20.3),
                    trajectory=traj_b,
                )
            )
            _tick_tracker(tr_b, 20.35, [0.0, 0.0, 0.0])
            receipts_b = _read_receipts(mb_b)
            cancel_row = next(
                (r for r in receipts_b if r.get("event") == "cancel_accepted"),
                None,
            )
            stop_emitted = any(r.get("event") == "stop_accepted" for r in receipts_b)

            # Pedestrian leaves -> track expires -> resume waypoint & arrive
            loop_b.step(
                FourDLoopStepInput(
                    step_time_s=21.2,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    lidar_points_lidar=static_pts,
                    lidar_point_times_s=np.full(len(static_pts), 21.2),
                    trajectory=traj_b,
                )
            )
            p_res = loop_b.dispatch_goal([1.2, 0.0, 0.0], target_label="chair", is_resume=True)
            _tick_tracker(tr_b, 21.25, [0.0, 0.0, 0.0])
            _drive_tracker_to_goal(tr_b, 21.3, [0.0, 0.0, 0.0], [1.2, 0.0, 0.0])
            receipts_after = _read_receipts(mb_b)
            resumed_reached = any(
                r.get("seq") == p_res["seq"] and r.get("event") == "waypoint_reached"
                for r in receipts_after
            )
        finally:
            loop_b.close()

    return {
        "preempt_action": rep_preempt.action_taken,
        "preempt_accepted": preempt_accepted,
        "cancel_action": rep_cancel.action_taken,
        "cancel_accepted": cancel_row is not None,
        "cancel_run_continues": bool(cancel_row and cancel_row.get("run_continues")),
        "terminal_stop_emitted": stop_emitted,
        "tracker_terminal_reason": tr_b.terminal_reason,
        "resumed_waypoint_reached": resumed_reached,
    }


def run_scenario_3_furniture_moved_and_pre_stop() -> dict[str, Any]:
    """Target furniture moved: free-ray clearing -> SceneDelta -> cancel old -> STOP guard -> reroute."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "sc3_moved"
        mb = waypoint_mailbox.mailbox_for(run_dir)
        tracker = _make_tracker(mb)
        loop = build_four_d_embodied_loop(run_dir)
        try:
            _tick_tracker(tracker, 30.0, [0.0, 0.0, 0.0])
            p_old = [3.0, 0.0, 0.0]
            p_new = [1.5, 2.5, 0.0]

            loop.step(
                FourDLoopStepInput(
                    step_time_s=30.0,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    object_observations=[
                        FourDObservationInput(
                            observation_id="obs_m_old",
                            observation_time_ns=30_000_000_000,
                            submap_id="submap:0",
                            label="chair",
                            local_center_xyz=(3.0, 0.0, 0.0),
                            extent_xyz=(0.6, 0.6, 0.8),
                            movable_class="movable_furniture",
                        )
                    ],
                )
            )
            old_iid = loop.four_d_tracker.resolve_instance_id_for_observation("obs_m_old")
            loop.dispatch_goal(p_old, target_label="chair", target_instance_id=old_iid)
            _tick_tracker(tracker, 30.1, [0.5, 0.0, 0.0])

            # Free rays shoot straight through P_old while chair is newly observed at P_new
            ray_origins = np.array([[0.5, dy, 0.0] for dy in (-0.1, 0.0, 0.1, -0.05, 0.05)], dtype=np.float64)
            ray_hits = np.array([[5.0, dy, 0.0] for dy in (-0.1, 0.0, 0.1, -0.05, 0.05)], dtype=np.float64)
            rep_move = loop.step(
                FourDLoopStepInput(
                    step_time_s=30.5,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.5, 0.0, 0.0], 0.0),
                    object_observations=[
                        FourDObservationInput(
                            observation_id="obs_m_new",
                            observation_time_ns=30_500_000_000,
                            submap_id="submap:0",
                            label="chair",
                            local_center_xyz=(1.5, 2.5, 0.0),
                            extent_xyz=(0.6, 0.6, 0.8),
                            movable_class="movable_furniture",
                        )
                    ],
                    free_ray_origins_w=ray_origins,
                    free_ray_hits_w=ray_hits,
                )
            )
            _tick_tracker(tracker, 30.55, [0.5, 0.0, 0.0])
            receipts = _read_receipts(mb)
            old_cancelled = any(r.get("event") == "cancel_accepted" and r.get("run_continues") for r in receipts)

            # Pre-STOP check at old pose must be REJECTED!
            stop_at_old = loop.verify_stop(
                T_world_body=pose_from_xyz_yaw([2.4, 0.0, 0.0], 0.0),
                pose_revision=0,
                as_of_ns=30_500_000_000,
                target_instance_id=old_iid,
                target_label="chair",
            )

            # Retrieve active candidate from refreshed Tree/Graph memory & reroute using retrieved pose/ID
            active_cands = loop.retrieve_targets(
                "chair", as_of_ns=30_500_000_000, pose_revision=0
            )
            chosen_cand = next(
                (c for c in active_cands if c.world_xyz is not None and c.entity_id.startswith("inst:")),
                None,
            )
            if chosen_cand is None or chosen_cand.world_xyz is None:
                raise RuntimeError(f"retrieve_targets returned no active instance candidate: {active_cands}")
            reroute_goal = [float(v) for v in chosen_cand.world_xyz]
            reroute_iid = chosen_cand.entity_id[5:] if chosen_cand.entity_id.startswith("inst:") else chosen_cand.entity_id
            loop.dispatch_goal(
                reroute_goal, target_label="chair", target_instance_id=reroute_iid, is_resume=True
            )
            _tick_tracker(tracker, 30.6, [0.5, 0.0, 0.0])
            sim_t3 = _drive_tracker_to_goal(
                tracker, 30.7, [0.5, 0.0, 0.0], reroute_goal, yaw_rad=0.5 * math.pi
            )
            stop_at_new = loop.verify_stop(
                T_world_body=pose_from_xyz_yaw(
                    [reroute_goal[0], reroute_goal[1] - 0.7, reroute_goal[2]],
                    0.5 * math.pi,
                ),
                pose_revision=0,
                as_of_ns=30_500_000_000,
                target_instance_id=reroute_iid,
                target_label="chair",
            )
            return {
                "stale_delta_emitted": any(d.kind == "target_stale" for d in rep_move.scene_deltas),
                "old_waypoint_cancelled": old_cancelled,
                "stop_old_allowed": stop_at_old.allowed,
                "stop_old_reason": stop_at_old.reason,
                "retrieved_active_ids": [c.entity_id for c in active_cands],
                "rerouted_goal_from_memory": reroute_goal,
                "stale_excluded_from_retrieval": f"inst:{old_iid}" not in {c.entity_id for c in active_cands},
                "stop_new_allowed": stop_at_new.allowed,
            }
        finally:
            loop.close()


def run_scenario_4_crossing_ambiguity_and_swap() -> dict[str, Any]:
    """Crossing occlusion pending_ambiguity -> 0 false cancel -> delayed identity_swapped -> reroute."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "sc4_swap"
        mb = waypoint_mailbox.mailbox_for(run_dir)
        tracker = _make_tracker(mb)
        loop = build_four_d_embodied_loop(run_dir)
        try:
            _tick_tracker(tracker, 40.0, [0.0, 0.0, 0.0])
            app_a = (1.0, 0.0, 0.0, 0.0)
            app_b = (0.0, 1.0, 0.0, 0.0)
            loop.step(
                FourDLoopStepInput(
                    step_time_s=40.0,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    object_observations=[
                        FourDObservationInput(
                            observation_id="obs_sw_a0",
                            observation_time_ns=40_000_000_000,
                            submap_id="submap:0",
                            label="chair",
                            local_center_xyz=(3.0, 0.5, 0.0),
                            extent_xyz=(0.6, 0.6, 0.8),
                            movable_class="movable_furniture",
                            appearance_vector=app_a,
                        ),
                        FourDObservationInput(
                            observation_id="obs_sw_b0",
                            observation_time_ns=40_000_000_000,
                            submap_id="submap:0",
                            label="chair",
                            local_center_xyz=(3.0, -0.5, 0.0),
                            extent_xyz=(0.6, 0.6, 0.8),
                            movable_class="movable_furniture",
                            appearance_vector=app_b,
                        ),
                    ],
                )
            )
            id_a = loop.four_d_tracker.resolve_instance_id_for_observation("obs_sw_a0")
            id_b = loop.four_d_tracker.resolve_instance_id_for_observation("obs_sw_b0")
            loop.dispatch_goal([3.0, 0.5, 0.0], target_label="chair", target_instance_id=id_a)
            _tick_tracker(tracker, 40.1, [0.2, 0.0, 0.0])

            # Step 2: Close crossing occlusion -> pending_ambiguity (must NOT false-cancel!)
            app_amb = (0.707, 0.707, 0.0, 0.0)
            rep_amb = loop.step(
                FourDLoopStepInput(
                    step_time_s=40.5,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.6, 0.0, 0.0], 0.0),
                    object_observations=[
                        FourDObservationInput(
                            observation_id="obs_sw_cross",
                            observation_time_ns=40_500_000_000,
                            submap_id="submap:0",
                            label="chair",
                            local_center_xyz=(3.0, 0.0, 0.0),
                            extent_xyz=(0.6, 0.6, 0.8),
                            movable_class="movable_furniture",
                            appearance_vector=app_amb,
                        )
                    ],
                )
            )
            stop_during_amb = loop.verify_stop(
                T_world_body=pose_from_xyz_yaw([2.2, 0.0, 0.0], 0.0),
                pose_revision=0,
                as_of_ns=40_500_000_000,
                target_instance_id=id_a,
                target_label="chair",
            )

            # Delayed disambiguation arrives at obs=40.6s, learned=41.0s
            loop.four_d_tracker.submit_delayed_disambiguation(
                provisional_instance_id=id_a,
                true_instance_id=id_b,
                observation_id="obs_sw_disamb",
                observation_time_ns=40_600_000_000,
                system_learned_ns=41_000_000_000,
                submap_id="submap:0",
                local_center_xyz=(2.2, -1.5, 0.0),
                appearance_vector=app_b,
                pose_revision=0,
            )
            # Zero-future-leak check at 40.8s < 41.0s across 4D, bridge/SceneDelta, retriever, and mailbox!
            future_xyz = (2.2, -1.5, 0.0)
            snap_before = loop.four_d_tracker.query_instance(id_b, as_of_ns=40_800_000_000, pose_revision=0)
            rep_before = loop.step(
                FourDLoopStepInput(
                    step_time_s=40.8,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.7, 0.0, 0.0], 0.0),
                )
            )
            deltas_before = loop.delta_stream.poll_since(0, as_of_ns=40_800_000_000, pose_revision=0)
            cands_before = loop.retrieve_targets("chair", as_of_ns=40_800_000_000, pose_revision=0)
            mb_req_before = waypoint_mailbox.read_json(mb / "request.json", {}) or {}
            zero_future_leak = (
                snap_before is not None
                and snap_before.last_existence_evidence != "identity_swapped"
                and tuple(round(v, 3) for v in snap_before.world_center_xyz) != future_xyz
                and not any(
                    d.reason == "identity_swapped"
                    or (d.world_xyz is not None and tuple(round(v, 3) for v in d.world_xyz) == future_xyz)
                    for d in deltas_before
                )
                and not any(
                    c.world_xyz is not None and tuple(round(v, 3) for v in c.world_xyz) == future_xyz
                    for c in cands_before
                )
                and rep_before.action_taken == "continue"
                and mb_req_before.get("goal_xyz_m") != list(future_xyz)
            )

            # Step at t=41.0s -> bridge refreshes memory, loop preempts to id_b
            rep_swap = loop.step(
                FourDLoopStepInput(
                    step_time_s=41.0,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.8, 0.0, 0.0], 0.0),
                )
            )
            _tick_tracker(tracker, 41.05, [0.8, 0.0, 0.0])

            # Stale id_a STOP must fail, while true id_b STOP near [2.2, -1.5, 0.0] passes
            stop_wrong_id = loop.verify_stop(
                T_world_body=pose_from_xyz_yaw([1.6, -1.5, 0.0], 0.0),
                pose_revision=0,
                as_of_ns=41_000_000_000,
                target_instance_id=id_a,
                target_label="chair",
            )
            stop_true_id = loop.verify_stop(
                T_world_body=pose_from_xyz_yaw([1.6, -1.5, 0.0], 0.0),
                pose_revision=0,
                as_of_ns=41_000_000_000,
                target_instance_id=id_b,
                target_label="chair",
            )
            return {
                "ambiguity_action": rep_amb.action_taken,
                "ambiguity_false_deltas": len(rep_amb.scene_deltas),
                "stop_during_ambiguity_allowed": stop_during_amb.allowed,
                "stop_during_ambiguity_reason": stop_during_amb.reason,
                "zero_future_leak": zero_future_leak,
                "swap_action": rep_swap.action_taken,
                "swap_reroutes": rep_swap.metrics["swap_reroutes"],
                "rerouted_instance_id": rep_swap.target_instance_id,
                "true_instance_id": id_b,
                "stop_wrong_id_allowed": stop_wrong_id.allowed,
                "stop_wrong_id_reason": stop_wrong_id.reason,
                "stop_true_id_allowed": stop_true_id.allowed,
            }
        finally:
            loop.close()


def run_scenario_5_loop_clearance_crisis() -> dict[str, Any]:
    """Post-loop corridor clearance drop or body-frame Y^(k) jump -> recoverable cancel + replan."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "sc5_loop_crisis"
        mb = waypoint_mailbox.mailbox_for(run_dir)
        tracker = _make_tracker(mb)
        loop = build_four_d_embodied_loop(
            run_dir,
            clearance_gate=LoopClearanceGate(
                max_relative_translation_m=0.25,
                max_relative_yaw_rad=math.radians(15.0),
                min_corridor_clearance_m=0.45,
            ),
        )
        try:
            _tick_tracker(tracker, 50.0, [0.0, 0.0, 0.0])
            T_sub_0 = np.eye(4, dtype=np.float64)
            loop.dispatch_goal(
                [5.0, 0.0, 0.0],
                target_label="chair",
                submap_id="submap:0",
                T_world_submap=T_sub_0,
            )
            _tick_tracker(tracker, 50.05, [0.0, 0.0, 0.0])

            loop.step(
                FourDLoopStepInput(
                    step_time_s=50.1,
                    pose_revision=0,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    submap_id="submap:0",
                    T_world_submap=T_sub_0,
                )
            )
            # Loop closure exposes narrow clearance 0.18 m < 0.45 m AND body-frame target shift 0.90 m!
            T_sub_1 = pose_from_xyz_yaw([0.90, 0.0, 0.0], 0.0)
            rep_crisis = loop.step(
                FourDLoopStepInput(
                    step_time_s=50.5,
                    pose_revision=1,
                    T_world_body=pose_from_xyz_yaw([0.0, 0.0, 0.0], 0.0),
                    submap_id="submap:0",
                    T_world_submap=T_sub_1,
                    submap_poses={"submap:0": (1, T_sub_1, 50_500_000_000)},
                    post_loop_clearance_m=0.18,
                )
            )
            _tick_tracker(tracker, 50.55, [0.0, 0.0, 0.0])
            receipts = _read_receipts(mb)
            cancel_row = next((r for r in receipts if r.get("event") == "cancel_accepted"), None)

            # Replan & resume to safe waypoint
            p_safe = loop.dispatch_goal([0.0, 1.5, 0.0], target_label="chair", is_resume=True)
            _tick_tracker(tracker, 50.6, [0.0, 0.0, 0.0])
            _drive_tracker_to_goal(tracker, 50.7, [0.0, 0.0, 0.0], [0.0, 1.5, 0.0], yaw_rad=0.5 * math.pi)
            receipts_after = _read_receipts(mb)
            replanned_arrived = any(
                r.get("seq") == p_safe["seq"] and r.get("event") == "waypoint_reached"
                for r in receipts_after
            )
            return {
                "loop_gate_decision": rep_crisis.loop_gate_decision.decision if rep_crisis.loop_gate_decision else None,
                "loop_gate_safe": rep_crisis.loop_gate_decision.safe if rep_crisis.loop_gate_decision else None,
                "loop_gate_recoverable": rep_crisis.loop_gate_decision.recoverable if rep_crisis.loop_gate_decision else None,
                "cancel_accepted": cancel_row is not None,
                "cancel_run_continues": bool(cancel_row and cancel_row.get("run_continues")),
                "replanned_arrived": replanned_arrived,
            }
        finally:
            loop.close()


def run_4d_embodied_loop_eval_suite() -> dict[str, Any]:
    """Run all 5 deterministic end-to-end 4D embodied loop scenarios."""
    s1 = run_scenario_1_static_multifloor_and_loop_shift()
    s2 = run_scenario_2_dynamic_pedestrian_preempt_cancel_resume()
    s3 = run_scenario_3_furniture_moved_and_pre_stop()
    s4 = run_scenario_4_crossing_ambiguity_and_swap()
    s5 = run_scenario_5_loop_clearance_crisis()
    return {
        "schema": "embodied_navigation.four_d_embodied_loop_eval.v1",
        "scenarios": {
            "static_multifloor_and_28cm_loop": s1,
            "dynamic_pedestrian_preempt_cancel_resume": s2,
            "furniture_moved_and_pre_stop": s3,
            "crossing_ambiguity_and_swap": s4,
            "loop_clearance_crisis": s5,
        },
        "summary": {
            "static_false_cancels": s1["static_false_cancels"],
            "not_visible_false_deltas": s1["not_visible_false_deltas"],
            "ambiguity_false_deltas": s4["ambiguity_false_deltas"],
            "all_stops_verified": bool(s1["stop_verified"] and s3["stop_new_allowed"] and s4["stop_true_id_allowed"]),
            "invalid_stops_rejected": bool((not s3["stop_old_allowed"]) and (not s4["stop_during_ambiguity_allowed"]) and (not s4["stop_wrong_id_allowed"])),
        },
    }
