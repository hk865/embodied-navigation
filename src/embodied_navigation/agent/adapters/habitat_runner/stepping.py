"""HabitatAgentRunner 的基元动作、航点导航、楼梯通行及步级接近度统计。"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    empty_radius_flags,
    compute_geodesic_dist,
)
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    hab_to_mem,
    mem_to_hab,
)


_FOLLOWER_GOAL_RADIUS_BY_PROFILE: dict[str, float] = {
    "stretch_viewpoint": 0.08,
    "strict_viewpoint": 0.12,
    "standard": 0.45,
}
_STRAIGHT_THRESH_BY_PROFILE: dict[str, float] = {
    "stretch_viewpoint": 0.18,
    "strict_viewpoint": 0.25,
    "standard": 0.65,
}


class EpisodeStepper:
    """封装有界 Habitat-Sim 步进执行与每步 oracle 接近度统计。"""

    def __init__(
        self,
        *,
        sim: Any,
        daemon: Any,
        seed: int,
        approach_profile: str,
        active_state: dict[str, Any],
        on_sim_fn: Callable[[Any, Callable[[Any], Any]], Any],
        eval_gt_proximity_fn: Callable[..., tuple[float, float, bool, Any, dict[str, bool]]],
    ) -> None:
        self.sim = sim
        self.daemon = daemon
        self.seed = int(seed)
        self.approach_profile = approach_profile
        self.active_state = active_state
        self._on_sim = on_sim_fn
        self._eval_gt_proximity = eval_gt_proximity_fn
        self._rng_seq = 0

    def seed_pathfinder(self, raw_sim: Any, tag_offset: int) -> None:
        seq_val = self._rng_seq
        self._rng_seq += 1
        raw_sim.pathfinder.seed((self.seed * 1009 + tag_offset * 97 + seq_val) & 0x7FFFFFFF)

    def record_step_proximity(self, raw_sim: Any, cur_h: np.ndarray, p: dict[str, Any]) -> None:
        e_pt, g_pt, r_pt, _, step_flags = self._eval_gt_proximity(
            raw_sim,
            cur_h,
            self.active_state["gt_list"],
            self.active_state["stop_radius_m"],
        )
        if math.isfinite(g_pt) and g_pt < float(p.get("min_geo", float("inf"))):
            p["min_geo"] = g_pt
        if math.isfinite(e_pt) and e_pt < float(p.get("min_euc", float("inf"))):
            p["min_euc"] = e_pt
        if r_pt:
            p["reached"] = True
        p_flags = p.setdefault("radius_flags", empty_radius_flags())
        for k, v in step_flags.items():
            if v:
                p_flags[k] = True

    def flush_step_proximity(self, prog: dict[str, Any]) -> None:
        if prog.get("reached"):
            self.active_state["oracle_reached"] = True
        if float(prog.get("min_geo", float("inf"))) < float(self.active_state["min_gt_geo_m"]):
            self.active_state["min_gt_geo_m"] = float(prog["min_geo"])
        if float(prog.get("min_euc", float("inf"))) < float(self.active_state["min_gt_euc_m"]):
            self.active_state["min_gt_euc_m"] = float(prog["min_euc"])
        p_flags = prog.get("radius_flags") or {}
        r_map = self.active_state["reached_by_radius"]
        for k, v in p_flags.items():
            if v:
                r_map[k] = True

    def step_goal(self, goal_mem: Sequence[float]) -> dict[str, Any]:
        self.daemon.begin_action()
        rem_prims = max(0, int(self.active_state["max_prim_budget"]) - int(self.active_state["primitives_used"]))
        max_prims = min(24, rem_prims)
        if max_prims <= 0:
            return {"status": "failed", "reason": "primitive_budget_exhausted", "traveled_m": 0.0, "primitives": 0}

        import habitat_sim

        goal_hab = np.asarray(mem_to_hab(goal_mem), dtype=np.float32)

        def _snap(raw_sim: Any) -> np.ndarray | None:
            sn = np.asarray(raw_sim.pathfinder.snap_point(goal_hab), dtype=np.float32)
            if not np.all(np.isfinite(sn)) or not raw_sim.pathfinder.is_navigable(sn):
                return None
            # 拒绝吸附到沟壑对岸或另一楼层的 NavMesh 点。
            if np.linalg.norm((sn - goal_hab)[[0, 2]]) > 0.35 or abs(sn[1] - goal_hab[1]) > 0.45:
                return None
            start = raw_sim.agents[0].get_state().position
            if not math.isfinite(compute_geodesic_dist(raw_sim, start, sn)):
                return None
            return sn

        snapped = self._on_sim(self.sim, _snap)
        if snapped is None:
            return {"status": "blocked", "reason": "unreachable_goal", "traveled_m": 0.0, "primitives": 0}
        traveled = 0.0
        taken = 0
        arrived = False
        ferr: str | None = None
        follower_box: list[Any] = [None]
        try:
            while taken < max_prims and not arrived and ferr is None:
                chunk = min(4, max_prims - taken)
                prog = {
                    "taken": 0,
                    "traveled": 0.0,
                    "arrived": False,
                    "err": None,
                    "reached": False,
                    "min_geo": float("inf"),
                    "min_euc": float("inf"),
                }

                def _run_chunk(raw_sim: Any, n_steps: int = chunk, p: dict[str, Any] = prog) -> None:
                    if follower_box[0] is None:
                        follower_radius = _FOLLOWER_GOAL_RADIUS_BY_PROFILE.get(
                            self.approach_profile, 0.45
                        )
                        follower_box[0] = habitat_sim.GreedyGeodesicFollower(
                            raw_sim.pathfinder,
                            raw_sim.agents[0],
                            goal_radius=follower_radius,
                        )
                    fol = follower_box[0]
                    prev_h = np.asarray(raw_sim.agents[0].get_state().position, dtype=np.float64)
                    for _ in range(n_steps):
                        try:
                            act = fol.next_action_along(snapped)
                        except habitat_sim.errors.GreedyFollowerError:
                            p["err"] = "follower_blocked"
                            break
                        if act is None or act == "stop":
                            p["arrived"] = True
                            break
                        raw_sim.step(act)
                        p["taken"] += 1
                        cur_h = np.asarray(raw_sim.agents[0].get_state().position, dtype=np.float64)
                        p["traveled"] += float(np.linalg.norm(cur_h - prev_h))
                        prev_h = cur_h
                        self.record_step_proximity(raw_sim, cur_h, p)

                try:
                    self._on_sim(self.sim, _run_chunk)
                finally:
                    ct = int(prog["taken"])
                    cv = float(prog["traveled"])
                    taken += ct
                    self.active_state["primitives_used"] += ct
                    traveled += cv
                    self.active_state["traveled_m"] += cv
                    self.flush_step_proximity(prog)
                arrived = bool(prog["arrived"])
                ferr = prog["err"]
                if ct >= 4 and not arrived and ferr is None:
                    self.daemon.ingest_sensor_frame(force_keyframe=False)
        finally:
            follower_box[0] = None

        end_mem, _, end_h = self.daemon.agent_pose()
        residual_geo = self._on_sim(
            self.sim, lambda raw: compute_geodesic_dist(raw, end_h, snapped)
        )
        straight_rem = math.hypot(
            float(goal_mem[0]) - float(end_mem[0]),
            float(goal_mem[1]) - float(end_mem[1]),
        )
        straight_thresh = _STRAIGHT_THRESH_BY_PROFILE.get(self.approach_profile, 0.65)
        if ferr is None and residual_geo <= straight_thresh and abs(float(end_h[1] - snapped[1])) <= 0.35:
            st_str, reason = "completed", "waypoint_reached"
        elif taken == 0:
            st_str, reason = "blocked", (ferr or "follower_no_action")
        elif ferr is not None and traveled < 0.25:
            st_str, reason = "blocked", ferr
        elif traveled < 0.25 and taken >= 4:
            st_str, reason = "stuck", "no_forward_progress"
        else:
            st_str, reason = "completed", "partial_progress"
        return {
            "status": st_str,
            "reason": reason,
            "traveled_m": traveled,
            "primitives": taken,
            "straight_line_to_goal_m": straight_rem,
            "remaining_geodesic_m": residual_geo if math.isfinite(residual_geo) else None,
            "requested_goal_xyz": list(map(float, goal_mem)),
            "snapped_goal_xyz": list(map(float, hab_to_mem(snapped))),
            "atomic_steps_used": self.active_state["primitives_used"],
            "atomic_steps_budget": self.active_state["max_prim_budget"],
        }

    def step_prims(self, act_name: str, count: int) -> dict[str, Any]:
        self.daemon.begin_action()
        rem = max(0, int(self.active_state["max_prim_budget"]) - int(self.active_state["primitives_used"]))
        if rem == 0:
            return {"status": "failed", "reason": "primitive_budget_exhausted",
                    "traveled_m": 0.0, "primitives": 0}
        n_run = min(max(1, int(count)), rem)
        traveled = 0.0
        done = 0
        while done < n_run:
            chunk = min(3, n_run - done)
            prog = {
                "taken": 0,
                "traveled": 0.0,
                "reached": False,
                "min_geo": float("inf"),
                "min_euc": float("inf"),
            }

            def _run_p(raw_sim: Any, n_steps: int = chunk, p: dict[str, Any] = prog) -> None:
                prev_h = np.asarray(raw_sim.agents[0].get_state().position, dtype=np.float64)
                for _ in range(n_steps):
                    raw_sim.step(act_name)
                    p["taken"] += 1
                    cur_h = np.asarray(raw_sim.agents[0].get_state().position, dtype=np.float64)
                    p["traveled"] += float(np.linalg.norm(cur_h - prev_h))
                    prev_h = cur_h
                    self.record_step_proximity(raw_sim, cur_h, p)

            try:
                self._on_sim(self.sim, _run_p)
            finally:
                ct = int(prog["taken"])
                cv = float(prog["traveled"])
                done += ct
                self.active_state["primitives_used"] += ct
                traveled += cv
                self.active_state["traveled_m"] += cv
                self.flush_step_proximity(prog)
            if ct >= 3:
                self.daemon.ingest_sensor_frame(force_keyframe=False)
        return {
            "status": "completed",
            "action": act_name,
            "primitives": done,
            "traveled_m": traveled,
            "atomic_steps_used": self.active_state["primitives_used"],
            "atomic_steps_budget": self.active_state["max_prim_budget"],
        }

    def step_stairs(self, direction: str, anchor_xy: Sequence[float] | None = None) -> dict[str, Any]:
        self.daemon.begin_action()
        import habitat_sim

        rem_prims = max(
            0, int(self.active_state["max_prim_budget"]) - int(self.active_state["primitives_used"])
        )
        if rem_prims <= 0:
            return {
                "status": "failed",
                "reason": "primitive_budget_exhausted",
                "traveled_m": 0.0,
                "primitives": 0,
            }
        start_mem, _, start_h = self.daemon.agent_pose()
        ax = float(anchor_xy[0]) if (anchor_xy and len(anchor_xy) >= 2) else float(start_mem[0])
        ay = float(anchor_xy[1]) if (anchor_xy and len(anchor_xy) >= 2) else float(start_mem[1])
        cur_y = float(start_h[1])

        def _find_landing(raw_sim: Any) -> np.ndarray | None:
            self.seed_pathfinder(raw_sim, 2)
            best_pt: np.ndarray | None = None
            best_sc = float("inf")
            for radius_m in (4.5, 7.5, 11.0):
                for _ in range(180):
                    cand = np.asarray(
                        raw_sim.pathfinder.get_random_navigable_point(), dtype=np.float32
                    )
                    if not np.all(np.isfinite(cand)):
                        continue
                    dy = float(cand[1]) - cur_y
                    if direction == "down" and not (-4.5 <= dy <= -1.2):
                        continue
                    if direction == "up" and not (1.2 <= dy <= 4.5):
                        continue
                    c_mem = hab_to_mem(cand)
                    hdist = math.hypot(float(c_mem[0]) - ax, float(c_mem[1]) - ay)
                    if hdist > radius_m:
                        continue
                    sp = habitat_sim.ShortestPath()
                    sp.requested_start = start_h
                    sp.requested_end = cand
                    if not raw_sim.pathfinder.find_path(sp) or not math.isfinite(
                        float(sp.geodesic_distance)
                    ):
                        continue
                    geo = float(sp.geodesic_distance)
                    if geo > 20.0:
                        continue
                    sc_val = geo + 0.35 * hdist
                    if sc_val < best_sc:
                        best_sc = sc_val
                        best_pt = cand
                if best_pt is not None:
                    break
            return best_pt

        best_landing = self._on_sim(self.sim, _find_landing)
        if best_landing is None:
            return {
                "status": "blocked",
                "reason": "no_connected_stair_landing",
                "direction": direction,
                "traveled_m": 0.0,
                "primitives": 0,
                "atomic_steps_used": self.active_state["primitives_used"],
                "atomic_steps_budget": self.active_state["max_prim_budget"],
            }

        max_prims = min(48, rem_prims)
        traveled = 0.0
        taken = 0
        arrived = False
        ferr: str | None = None
        stair_follower_box: list[Any] = [None]
        try:
            while taken < max_prims and not arrived and ferr is None:
                chunk = min(4, max_prims - taken)
                prog = {
                    "taken": 0,
                    "traveled": 0.0,
                    "arrived": False,
                    "err": None,
                    "reached": False,
                    "min_geo": float("inf"),
                    "min_euc": float("inf"),
                }

                def _run_stair_chunk(
                    raw_sim: Any, n_steps: int = chunk, p: dict[str, Any] = prog
                ) -> None:
                    if stair_follower_box[0] is None:
                        stair_follower_box[0] = habitat_sim.GreedyGeodesicFollower(
                            raw_sim.pathfinder, raw_sim.agents[0], goal_radius=0.50
                        )
                    fol = stair_follower_box[0]
                    prev_h = np.asarray(raw_sim.agents[0].get_state().position, dtype=np.float64)
                    for _ in range(n_steps):
                        try:
                            act = fol.next_action_along(best_landing)
                        except habitat_sim.errors.GreedyFollowerError:
                            p["err"] = "follower_blocked"
                            break
                        if act is None or act == "stop":
                            p["arrived"] = True
                            break
                        raw_sim.step(act)
                        p["taken"] += 1
                        cur_h = np.asarray(raw_sim.agents[0].get_state().position, dtype=np.float64)
                        p["traveled"] += float(np.linalg.norm(cur_h - prev_h))
                        prev_h = cur_h
                        self.record_step_proximity(raw_sim, cur_h, p)

                try:
                    self._on_sim(self.sim, _run_stair_chunk)
                finally:
                    ct = int(prog["taken"])
                    cv = float(prog["traveled"])
                    taken += ct
                    self.active_state["primitives_used"] += ct
                    traveled += cv
                    self.active_state["traveled_m"] += cv
                    self.flush_step_proximity(prog)
                arrived = bool(prog["arrived"])
                ferr = prog["err"]
                if ct >= 4 and not arrived and ferr is None:
                    self.daemon.ingest_sensor_frame(force_keyframe=False)
        finally:
            stair_follower_box[0] = None

        end_mem, _, _ = self.daemon.agent_pose()
        dz = float(end_mem[2]) - float(start_mem[2])
        directed_dz = -dz if direction == "down" else dz
        if directed_dz >= 1.2:
            st_str, reason = "completed", "floor_changed"
        elif directed_dz < -0.05:
            st_str, reason = "blocked", "opposite_stair_direction"
        elif directed_dz >= 0.35 or (taken > 0 and traveled >= 0.5):
            st_str, reason = "completed", "partial_stair_progress"
        else:
            st_str, reason = "blocked", (ferr or "stair_no_progress")
        return {
            "status": st_str,
            "reason": reason,
            "direction": direction,
            "dz_m": dz,
            "traveled_m": traveled,
            "primitives": taken,
            "atomic_steps_used": self.active_state["primitives_used"],
            "atomic_steps_budget": self.active_state["max_prim_budget"],
        }

    def record_zone_note(self, zone_type: str, note: str) -> None:
        robot_mem, _, _ = self.daemon.agent_pose()
        self.daemon.memory.record_zone_observation(
            robot_mem, zone_type=zone_type, summary=note
        )
        if self.daemon.region_memory.current_region_id:
            self.daemon.region_memory.annotate_region(
                self.daemon.region_memory.current_region_id,
                primary_label=zone_type,
                detailed_description=note,
                source="agent_annotated",
            )
