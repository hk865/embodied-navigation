"""Sensor-only 2.5D depth occupancy grid, frontier extraction, stair portals, and map rendering."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .geometry import _MATPLOTLIB_LOCK


class DepthOccupancyGrid:
    """Sensor-only 2D occupancy grid built incrementally from Habitat Depth frames."""

    def __init__(
        self,
        *,
        resolution_m: float = 0.10,
        hfov_deg: float = 90.0,
        camera_height_m: float = 0.88,
        max_depth_m: float = 5.5,
        floor_band_m: float = 0.25,
        obstacle_max_h_m: float = 1.60,
        body_width_m: float = 0.40,
    ) -> None:
        self.resolution_m = float(resolution_m)
        self.hfov_deg = float(hfov_deg)
        self.camera_height_m = float(camera_height_m)
        self.max_depth_m = float(max_depth_m)
        self.body_width_m = float(body_width_m)
        self._support_heights: dict[tuple[int, int, int], float] = {}
        self.floor_band_m = float(floor_band_m)
        self.obstacle_max_h_m = float(obstacle_max_h_m)
        # Per floor-bucket (rounded 1.8 m bins) cell dict: (ix, iy) -> 0 (free) or 1 (occupied)
        self._grids: dict[int, dict[tuple[int, int], int]] = {}
        self._visited_trail: list[tuple[float, float, float]] = []
        # Coarse 0.5 m stair-portal evidence per floor: (floor_key, sx, sy) -> stats dict
        self._stair_cells: dict[tuple[int, int, int], dict[str, Any]] = {}

    def _floor_key(self, z_mem: float) -> int:
        return int(round(float(z_mem) / 1.8))

    def _grid_for(self, z_mem: float) -> dict[tuple[int, int], int]:
        fk = self._floor_key(z_mem)
        return self._grids.setdefault(fk, {})

    def _to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.resolution_m)), int(math.floor(y / self.resolution_m)))

    def _from_cell(self, ix: int, iy: int) -> tuple[float, float]:
        return ((ix + 0.5) * self.resolution_m, (iy + 0.5) * self.resolution_m)

    def update(
        self,
        depth_m: np.ndarray,
        robot_xyz_mem: Sequence[float],
        yaw_rad: float,
        *,
        stride: int = 8,
    ) -> None:
        """Backproject a depth image into free/occupied 2D cells on the robot's current floor."""
        rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
        self._visited_trail.append((rx, ry, rz))
        grid = self._grid_for(rz)
        # Mark robot footprint as free
        rcx, rcy = self._to_cell(rx, ry)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if dx * dx + dy * dy <= 5:
                    grid[(rcx + dx, rcy + dy)] = 0

        if depth_m is None or depth_m.ndim < 2 or depth_m.size == 0:
            return
        arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
        h, w = arr.shape
        fx = (0.5 * w) / math.tan(math.radians(self.hfov_deg) * 0.5)
        fy = fx
        cx, cy = 0.5 * w, 0.5 * h

        sub = arr[::stride, ::stride]
        vs, us = np.mgrid[0:h:stride, 0:w:stride]
        valid = np.isfinite(sub) & (sub >= 0.25) & (sub <= self.max_depth_m)
        if not np.any(valid):
            return
        d = sub[valid].astype(np.float64)
        u = us[valid].astype(np.float64)
        v = vs[valid].astype(np.float64)

        # Camera frame (Z-up robotics): forward = +x_cam, left = +y_cam, up = +z_cam
        x_cam = d
        y_cam = -(u - cx) * d / fx
        z_cam = -(v - cy) * d / fy + self.camera_height_m

        c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
        wx = rx + c_y * x_cam - s_y * y_cam
        wy = ry + s_y * x_cam + c_y * y_cam

        is_obs = (z_cam >= self.floor_band_m) & (z_cam <= self.obstacle_max_h_m)
        is_free = (z_cam >= -0.25) & (z_cam < self.floor_band_m)

        # Pure depth-geometry stair evidence:
        # 1) Descending stairs: surfaces strictly below current floor plane (-2.4m..-0.38m)
        fk = self._floor_key(rz)
        is_stair_down = (z_cam >= -2.40) & (z_cam <= -0.38) & (d >= 0.65) & (d <= 4.5)
        if np.any(is_stair_down):
            for xw, yw, zc in zip(wx[is_stair_down], wy[is_stair_down], z_cam[is_stair_down]):
                sx, sy = int(math.floor(float(xw) / 0.5)), int(math.floor(float(yw) / 0.5))
                skey = (fk, sx, sy)
                rec = self._stair_cells.get(skey)
                zw = rz + float(zc)
                if rec is None:
                    self._stair_cells[skey] = {
                        "direction": "down",
                        "count": 1,
                        "sum_x": float(xw),
                        "sum_y": float(yw),
                        "extreme_z": zw,
                        "floor_z": rz,
                    }
                else:
                    rec["count"] += 1
                    rec["sum_x"] += float(xw)
                    rec["sum_y"] += float(yw)
                    rec["extreme_z"] = min(float(rec["extreme_z"]), zw)

        # 2) Ascending stairs: columns with sloped/stepped positive depth-vs-height gradient
        is_stair_up_mask = np.zeros_like(is_obs, dtype=bool)
        if np.any(is_obs):
            # Group valid subsampled points by image column u to distinguish sloped stairs from vertical walls
            cand_up = (z_cam >= 0.18) & (z_cam <= 1.35) & (d >= 0.65) & (d <= 4.5)
            if np.any(cand_up):
                up_idxs = np.flatnonzero(cand_up)
                u_vals = u[up_idxs]
                z_vals = z_cam[up_idxs]
                d_vals = d[up_idxs]
                for col_u in np.unique(u_vals):
                    cm = u_vals == col_u
                    if int(np.sum(cm)) < 4:
                        continue
                    cz = z_vals[cm]
                    cd = d_vals[cm]
                    dz_span = float(np.max(cz) - np.min(cz))
                    if dz_span < 0.30:
                        continue
                    order = np.argsort(cz)
                    cz_s = cz[order]
                    cd_s = cd[order]
                    dd_span = float(cd_s[-1] - cd_s[0])
                    slope = dd_span / max(1e-3, dz_span)
                    # Vertical walls have slope ~ 0; ascending stairs increase in depth with height
                    if 0.45 <= slope <= 3.0 and float(np.mean(np.diff(cd_s) >= -0.05)) >= 0.7:
                        col_global = up_idxs[cm]
                        is_stair_up_mask[col_global] = True
                        mid_i = col_global[len(col_global) // 2]
                        xw_u, yw_u = float(wx[mid_i]), float(wy[mid_i])
                        zw_u = rz + float(np.max(cz_s))
                        sx, sy = int(math.floor(xw_u / 0.5)), int(math.floor(yw_u / 0.5))
                        skey = (fk, sx, sy)
                        rec = self._stair_cells.get(skey)
                        if rec is None:
                            self._stair_cells[skey] = {
                                "direction": "up",
                                "count": 1,
                                "sum_x": xw_u,
                                "sum_y": yw_u,
                                "extreme_z": zw_u,
                                "floor_z": rz,
                            }
                        elif rec["direction"] == "up":
                            rec["count"] += 1
                            rec["sum_x"] += xw_u
                            rec["sum_y"] += yw_u
                            rec["extreme_z"] = max(float(rec["extreme_z"]), zw_u)

        # Only measured floor/ascending tread returns carry support heights.
        # Intermediate ray-carved cells prove visibility, not a supporting surface.
        support = is_free | is_stair_up_mask
        for xw, yw, zw in zip(wx[support], wy[support], z_cam[support] + rz):
            self._support_heights[(fk, *self._to_cell(xw, yw))] = float(zw)

        # Carve free space along horizontal rays up to 85% of obstacle distance
        for xw, yw in zip(wx[is_free], wy[is_free]):
            cell = self._to_cell(float(xw), float(yw))
            if grid.get(cell) != 1:
                grid[cell] = 0

        # Do not paint ascending stair treads as solid obstacle walls
        eff_obs = is_obs & (~is_stair_up_mask)
        for xw, yw in zip(wx[eff_obs], wy[eff_obs]):
            # Carve intermediate ray points as free (helps open doorways cleanly)
            dist = math.hypot(float(xw) - rx, float(yw) - ry)
            steps = max(1, int(dist / (self.resolution_m * 1.5)))
            for s in range(1, steps):
                frac = s / float(steps + 1)
                c_mid = self._to_cell(rx + frac * (float(xw) - rx), ry + frac * (float(yw) - ry))
                if grid.get(c_mid) != 1:
                    grid[c_mid] = 0
            grid[self._to_cell(float(xw), float(yw))] = 1

    def observed_support_height(self, x: float, y: float, source_floor_z: float) -> float | None:
        ix, iy = self._to_cell(x, y)
        if self._grid_for(source_floor_z).get((ix, iy)) == 1:
            return None
        return self._support_heights.get((self._floor_key(source_floor_z), ix, iy))

    def swept_clearance(self, pose_xyz_mem: Sequence[float], heading: float, *,
                        max_range_m: float = 4.5) -> dict:
        """Sweep a full body-width cross section and stop confirmed free space at unknown."""
        rx, ry, rz = pose_xyz_mem
        grid = self._grid_for(rz)
        ca, sa = math.cos(heading), math.sin(heading)
        half = self.body_width_m * 0.5
        # Test every cell touched by each swept rectangle using separating axes.
        # A forward interval is certified only when all overlapping cells are observed free.
        step = self.resolution_m
        limit = float(max_range_m)
        confirmed = 0.0
        first_unknown = None
        first_obstacle = None
        for i in range(math.ceil(limit / step)):
            start, end = i * step, min((i+1)*step, limit)
            radius = 0.5 * (end-start)
            mx, my = rx + (start+radius)*ca, ry + (start+radius)*sa
            ex, ey = radius*abs(ca)+half*abs(sa), radius*abs(sa)+half*abs(ca)
            # Exclude cells only touching the outer boundary.
            eps = 1e-9
            x0, y0 = self._to_cell(mx-ex+eps, my-ey+eps)
            x1, y1 = self._to_cell(mx+ex-eps, my+ey-eps)
            margin = 0.5*step*(abs(ca)+abs(sa))
            states = set()
            for ix in range(x0, x1+1):
                for iy in range(y0, y1+1):
                    x, y = self._from_cell(ix, iy)
                    dx, dy = x-mx, y-my
                    if (abs(dx*ca+dy*sa) < radius+margin-eps and
                            abs(dy*ca-dx*sa) < half+margin-eps):
                        states.add(grid.get((ix, iy)))
            if 1 in states:
                first_obstacle = start
                break
            if None in states and first_unknown is None:
                first_unknown = start
            if first_unknown is None:
                confirmed = end
        state = ("unknown" if first_unknown is not None else
                 "occupied" if first_obstacle is not None else "free")
        return {"state": state, "verified_free_m": confirmed,
                "obstacle_m": first_obstacle, "first_unknown_m": first_unknown,
                "range_limit_m": limit, "body_width_m": self.body_width_m}

    def estimate_clearance_profile(
        self,
        pose_xyz_mem: Sequence[float],
        *,
        num_sectors: int = 16,
        max_range_m: float = 4.5,
    ) -> tuple[float, np.ndarray]:
        """Ray-cast 360-degree obstacle clearance on the floor occupancy grid.

        Returns ``(passage_clearance_m, sector_clearances)`` where ``passage_clearance_m``
        measures minimum opposite-ray half-width across wall-bounded pairs so standing near
        one wall inside an open room is not misclassified as a doorway bottleneck.
        """
        n_sec = max(8, int(num_sectors))
        if n_sec % 2 != 0:
            n_sec += 1
        max_r = max(1.0, float(max_range_m))
        rx, ry, rz = float(pose_xyz_mem[0]), float(pose_xyz_mem[1]), float(pose_xyz_mem[2])
        grid = self._grid_for(rz)
        sectors = np.full(n_sec, max_r, dtype=np.float64)
        if not grid:
            return round(max_r * 0.5, 3), sectors

        step = max(0.05, self.resolution_m * 0.5)
        n_steps = max(1, int(math.ceil(max_r / step)))
        for k in range(n_sec):
            ang = (2.0 * math.pi * k) / float(n_sec)
            ca, sa = math.cos(ang), math.sin(ang)
            hit_d = max_r
            for s in range(1, n_steps + 1):
                r = s * step
                if r < 0.12:
                    continue
                cell = self._to_cell(rx + r * ca, ry + r * sa)
                if grid.get(cell) == 1:
                    hit_d = r
                    break
            sectors[k] = hit_d

        half = n_sec // 2
        bounded_half_widths: list[float] = []
        for k in range(half):
            d1 = float(sectors[k])
            d2 = float(sectors[k + half])
            if d1 < (max_r - 0.15) and d2 < (max_r - 0.15):
                bounded_half_widths.append(0.5 * (d1 + d2))

        if bounded_half_widths:
            clearance = min(bounded_half_widths)
        else:
            clearance = float(np.percentile(sectors, 25))
        return round(max(0.20, min(max_r, float(clearance))), 3), sectors

    def extract_frontiers(
        self,
        robot_xyz_mem: Sequence[float],
        *,
        max_candidates: int = 6,
        min_cluster_cells: int = 3,
        min_dist_m: float = 0.8,
        max_dist_m: float = 8.0,
        visited_suppress_m: float = 0.9,
    ) -> list[dict[str, Any]]:
        """Extract clustered free-to-unknown frontier candidates F1..F*."""
        rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
        grid = self._grid_for(rz)
        if not grid:
            return []

        same_floor_trail = [
            (px, py) for (px, py, pz) in self._visited_trail if abs(pz - rz) <= 1.0
        ]

        frontier_cells: set[tuple[int, int]] = set()
        for (ix, iy), val in grid.items():
            if val != 0:
                continue
            # Must touch unknown AND stay at least 2 cells away from occupied walls
            has_unknown = any(
                (ix + dx, iy + dy) not in grid for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            if not has_unknown:
                continue
            near_occ = any(
                grid.get((ix + dx, iy + dy)) == 1
                for dx in range(-2, 3)
                for dy in range(-2, 3)
            )
            if not near_occ:
                frontier_cells.add((ix, iy))

        # Connected-component clustering (8-neighborhood)
        clusters: list[list[tuple[int, int]]] = []
        unvisited = set(frontier_cells)
        while unvisited:
            seed = unvisited.pop()
            comp = [seed]
            stack = [seed]
            while stack:
                cx, cy = stack.pop()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nb = (cx + dx, cy + dy)
                        if nb in unvisited:
                            unvisited.remove(nb)
                            comp.append(nb)
                            stack.append(nb)
            if len(comp) >= min_cluster_cells:
                clusters.append(comp)

        fresh_cands: list[tuple[float, dict[str, Any]]] = []
        suppressed_cands: list[tuple[float, dict[str, Any]]] = []
        for comp in clusters:
            mx = sum(c[0] for c in comp) / len(comp)
            my = sum(c[1] for c in comp) / len(comp)
            # Pick medoid cell inside cluster so candidate is guaranteed a valid free cell
            med_ix, med_iy = min(
                comp, key=lambda c: (c[0] - mx) * (c[0] - mx) + (c[1] - my) * (c[1] - my)
            )
            wx, wy = self._from_cell(med_ix, med_iy)
            dist = math.hypot(wx - rx, wy - ry)
            if dist < min_dist_m or dist > max_dist_m:
                continue
            # Prefer larger frontiers at moderate exploration distance (~2-5 m)
            score = len(comp) * 1.5 - abs(dist - 3.0) * 2.0
            cand = {
                "kind": "frontier",
                "xy": [round(wx, 2), round(wy, 2)],
                "z": round(rz, 3),
                "dist_m": round(dist, 2),
                "frontier_cells": len(comp),
                "clearance_m": round(self.resolution_m * 2.5, 2),
                "turn_safe": True,
            }
            near_visited = (
                visited_suppress_m > 0.0
                and any(
                    math.hypot(wx - vx, wy - vy) < visited_suppress_m
                    for (vx, vy) in same_floor_trail
                )
            )
            if near_visited:
                suppressed_cands.append((dist, cand))
            else:
                fresh_cands.append((score, cand))

        if fresh_cands:
            raw_cands = sorted(fresh_cands, key=lambda item: -item[0])
        elif suppressed_cands:
            # Keep only the single farthest suppressed frontier to avoid restoring ping-pong loops
            best_sup = max(suppressed_cands, key=lambda item: item[0])
            best_sup[1]["revisit_fallback"] = True
            raw_cands = [best_sup]
        else:
            raw_cands = []
        out: list[dict[str, Any]] = []
        for idx, (_score, cand) in enumerate(raw_cands[: max(1, int(max_candidates))], start=1):
            cand["id"] = f"F{idx}"
            out.append(cand)
        return out

    def extract_stair_portals(
        self,
        robot_xyz_mem: Sequence[float],
        *,
        max_portals: int = 3,
        min_samples: int = 4,
    ) -> list[dict[str, Any]]:
        """Cluster depth-observed stair openings (S1..S*) on the current floor."""
        rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
        fk = self._floor_key(rz)
        pts: list[tuple[int, int, dict[str, Any]]] = [
            (sx, sy, rec)
            for (rfk, sx, sy), rec in self._stair_cells.items()
            if rfk == fk and int(rec.get("count", 0)) >= int(min_samples)
        ]
        if not pts:
            return []

        # Group nearby 0.5m cells of the same direction into stair portal clusters
        by_dir_key = {(sx, sy, str(rec["direction"])): rec for sx, sy, rec in pts}
        unvisited = set(by_dir_key.keys())
        clusters: list[tuple[str, list[dict[str, Any]]]] = []
        while unvisited:
            seed = unvisited.pop()
            sdir = seed[2]
            comp = [by_dir_key[seed]]
            stack = [seed]
            while stack:
                cx, cy, cd = stack.pop()
                for dx in (-2, -1, 0, 1, 2):
                    for dy in (-2, -1, 0, 1, 2):
                        nb = (cx + dx, cy + dy, cd)
                        if nb in unvisited:
                            unvisited.remove(nb)
                            comp.append(by_dir_key[nb])
                            stack.append(nb)
            clusters.append((sdir, comp))

        scored: list[tuple[float, dict[str, Any]]] = []
        for sdir, comp in clusters:
            total_cnt = sum(int(r["count"]) for r in comp)
            wx = sum(float(r["sum_x"]) for r in comp) / max(1, total_cnt)
            wy = sum(float(r["sum_y"]) for r in comp) / max(1, total_cnt)
            dist = math.hypot(wx - rx, wy - ry)
            if dist > 12.0:
                continue
            target_z = (
                min(float(r["extreme_z"]) for r in comp)
                if sdir == "down"
                else max(float(r["extreme_z"]) for r in comp)
            )
            scored.append(
                (
                    total_cnt - 0.5 * dist,
                    {
                        "kind": f"stair_{sdir}",
                        "direction": sdir,
                        "xy": [round(wx, 2), round(wy, 2)],
                        "z": round(target_z, 3),
                        "dist_m": round(dist, 2),
                        "description": f"observed staircase leading {sdir} (depth evidence={total_cnt})",
                    },
                )
            )
        scored.sort(key=lambda item: -item[0])
        out: list[dict[str, Any]] = []
        for idx, (_sc, cand) in enumerate(scored[: max(1, int(max_portals))], start=1):
            cand["id"] = f"S{idx}"
            out.append(cand)
        return out

    def render_local_map(
        self,
        out_path: str | Path,
        robot_xyz_mem: Sequence[float],
        yaw_rad: float,
        candidates: Sequence[dict[str, Any]],
        *,
        half_extent_m: float = 6.5,
    ) -> Path:
        """Render a top-down 2D annotated local map PNG for VLM spatial grounding."""
        with _MATPLOTLIB_LOCK:
            return self._render_local_map_unlocked(
                out_path, robot_xyz_mem, yaw_rad, candidates, half_extent_m=half_extent_m
            )

    def _render_local_map_unlocked(
        self,
        out_path: str | Path,
        robot_xyz_mem: Sequence[float],
        yaw_rad: float,
        candidates: Sequence[dict[str, Any]],
        *,
        half_extent_m: float = 6.5,
    ) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
        grid = self._grid_for(rz)
        fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=110)
        try:
            ax.set_facecolor("#20242b")

            fx_list, fy_list, ox_list, oy_list = [], [], [], []
            for (ix, iy), val in grid.items():
                wx, wy = self._from_cell(ix, iy)
                if abs(wx - rx) > half_extent_m or abs(wy - ry) > half_extent_m:
                    continue
                if val == 0:
                    fx_list.append(wx)
                    fy_list.append(wy)
                elif val == 1:
                    ox_list.append(wx)
                    oy_list.append(wy)

            if fx_list:
                ax.scatter(fx_list, fy_list, s=6, c="#d7dee8", marker="s", linewidths=0)
            if ox_list:
                ax.scatter(ox_list, oy_list, s=8, c="#111318", marker="s", linewidths=0)

            trail = [p for p in self._visited_trail if abs(p[2] - rz) <= 1.0]
            if len(trail) >= 2:
                ax.plot([p[0] for p in trail], [p[1] for p in trail], c="#3b82f6", lw=1.5, alpha=0.8)

            # Robot position & heading arrow
            ax.scatter([rx], [ry], s=60, c="#22c55e", edgecolors="white", zorder=6)
            ax.arrow(
                rx,
                ry,
                0.55 * math.cos(yaw_rad),
                0.55 * math.sin(yaw_rad),
                head_width=0.22,
                head_length=0.25,
                fc="#22c55e",
                ec="white",
                zorder=7,
            )

            for cand in candidates:
                xy = cand.get("xy")
                cid = cand.get("id")
                if not isinstance(xy, (list, tuple)) or len(xy) < 2 or not cid:
                    continue
                color = "#f97316" if str(cid).startswith("M") else "#eab308"
                ax.scatter([xy[0]], [xy[1]], s=55, c=color, edgecolors="black", zorder=8)
                ax.text(
                    float(xy[0]) + 0.14,
                    float(xy[1]) + 0.14,
                    str(cid),
                    color="white",
                    fontsize=8,
                    weight="bold",
                    bbox={"facecolor": color, "alpha": 0.85, "pad": 1.2, "edgecolor": "none"},
                    zorder=9,
                )

            ax.set_xlim(rx - half_extent_m, rx + half_extent_m)
            ax.set_ylim(ry - half_extent_m, ry + half_extent_m)
            ax.set_aspect("equal")
            ax.set_title(f"2D Depth Map (z={rz:.2f}m)", fontsize=9, color="white")
            ax.tick_params(colors="white", labelsize=7)
            fig.patch.set_facecolor("#15181e")
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
            return out
        finally:
            plt.close(fig)

    def render_global_floorplan(
        self,
        out_path: str | Path,
        robot_xyz_mem: Sequence[float],
        yaw_rad: float,
        *,
        candidates: Sequence[dict[str, Any]] = (),
        zones: Sequence[dict[str, Any]] = (),
        objects: Sequence[dict[str, Any]] = (),
    ) -> Path:
        """Render a global 2.5D semantic floorplan covering all explored cells on the current floor."""
        with _MATPLOTLIB_LOCK:
            return self._render_global_floorplan_unlocked(
                out_path,
                robot_xyz_mem,
                yaw_rad,
                candidates=candidates,
                zones=zones,
                objects=objects,
            )

    def _render_global_floorplan_unlocked(
        self,
        out_path: str | Path,
        robot_xyz_mem: Sequence[float],
        yaw_rad: float,
        *,
        candidates: Sequence[dict[str, Any]] = (),
        zones: Sequence[dict[str, Any]] = (),
        objects: Sequence[dict[str, Any]] = (),
    ) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
        grid = self._grid_for(rz)
        fig, ax = plt.subplots(figsize=(5.0, 5.0), dpi=115)
        try:
            ax.set_facecolor("#1d2128")

            fx_list, fy_list, ox_list, oy_list = [], [], [], []
            for (ix, iy), val in grid.items():
                wx, wy = self._from_cell(ix, iy)
                if val == 0:
                    fx_list.append(wx)
                    fy_list.append(wy)
                elif val == 1:
                    ox_list.append(wx)
                    oy_list.append(wy)

            if fx_list:
                ax.scatter(fx_list, fy_list, s=5, c="#dce3ec", marker="s", linewidths=0)
            if ox_list:
                ax.scatter(ox_list, oy_list, s=7, c="#0f1116", marker="s", linewidths=0)

            all_x = [*fx_list, *ox_list, rx]
            all_y = [*fy_list, *oy_list, ry]
            min_x, max_x = min(all_x) - 1.5, max(all_x) + 1.5
            min_y, max_y = min(all_y) - 1.5, max(all_y) + 1.5
            if (max_x - min_x) < 10.0:
                mid_x = 0.5 * (min_x + max_x)
                min_x, max_x = mid_x - 5.0, mid_x + 5.0
            if (max_y - min_y) < 10.0:
                mid_y = 0.5 * (min_y + max_y)
                min_y, max_y = mid_y - 5.0, mid_y + 5.0

            trail = [p for p in self._visited_trail if abs(p[2] - rz) <= 1.2]
            if len(trail) >= 2:
                ax.plot([p[0] for p in trail], [p[1] for p in trail], c="#3b82f6", lw=1.4, alpha=0.85)

            same_floor_zones = [
                z
                for z in zones
                if isinstance(z.get("center_xyz"), (list, tuple))
                and len(z["center_xyz"]) >= 3
                and abs(float(z["center_xyz"][2]) - rz) <= 1.5
            ]
            zone_pos_map: dict[str, tuple[float, float]] = {}
            for z in same_floor_zones[:14]:
                cxyz = z.get("center_xyz")
                zid = str(z.get("zone_id") or z.get("region_id") or "")
                if not zid:
                    continue
                zone_pos_map[zid] = (float(cxyz[0]), float(cxyz[1]))
            # Draw inter-region topological connections (doorway / open_passage / stair)
            drawn_edges: set[tuple[str, str]] = set()
            for z in same_floor_zones[:14]:
                zid = str(z.get("zone_id") or z.get("region_id") or "")
                if zid not in zone_pos_map:
                    continue
                p1 = zone_pos_map[zid]
                for conn in z.get("connected_regions") or ():
                    if not isinstance(conn, dict):
                        continue
                    to_id = str(conn.get("to") or "")
                    if to_id not in zone_pos_map:
                        continue
                    ek = (min(zid, to_id), max(zid, to_id))
                    if ek in drawn_edges:
                        continue
                    drawn_edges.add(ek)
                    p2 = zone_pos_map[to_id]
                    via = str(conn.get("via") or "")
                    ls = "--" if via == "open_passage" else "-"
                    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], c="#60a5fa", lw=1.1, ls=ls, alpha=0.6, zorder=4)
            for z in same_floor_zones[:14]:
                cxyz = z.get("center_xyz")
                zid = z.get("zone_id") or z.get("region_id")
                if not zid:
                    continue
                ztype = str(z.get("primary_label") or z.get("zone_type") or "open")[:14]
                status_tag = "*" if z.get("status") == "inspected_closeup" else "~"
                ax.text(
                    float(cxyz[0]),
                    float(cxyz[1]),
                    f"{zid}{status_tag}:{ztype}",
                    color="#93c5fd",
                    fontsize=6.8,
                    ha="center",
                    va="center",
                    bbox={"facecolor": "#0f172a", "alpha": 0.62, "pad": 1.2, "edgecolor": "#334155"},
                    zorder=5,
                )

            for obj in objects[:16]:
                oxyz = obj.get("world_xyz")
                lbl = str(obj.get("label") or "").strip()
                if not isinstance(oxyz, (list, tuple)) or len(oxyz) < 3 or not lbl:
                    continue
                if abs(float(oxyz[2]) - rz) > 1.5:
                    continue
                ax.scatter([oxyz[0]], [oxyz[1]], s=24, c="#10b981", marker="o", alpha=0.85, zorder=6)
                ax.text(
                    float(oxyz[0]) + 0.12,
                    float(oxyz[1]) - 0.14,
                    lbl[:12],
                    color="#a7f3d0",
                    fontsize=6.2,
                    zorder=6,
                )

            ax.scatter([rx], [ry], s=65, c="#22c55e", edgecolors="white", zorder=7)
            ax.arrow(
                rx,
                ry,
                0.60 * math.cos(yaw_rad),
                0.60 * math.sin(yaw_rad),
                head_width=0.25,
                head_length=0.28,
                fc="#22c55e",
                ec="white",
                zorder=8,
            )

            for cand in candidates:
                xy = cand.get("xy")
                cid = cand.get("id")
                if not isinstance(xy, (list, tuple)) or len(xy) < 2 or not cid:
                    continue
                cid_s = str(cid)
                if cid_s.startswith("M"):
                    color, marker = "#f97316", "o"
                elif cid_s.startswith("S"):
                    color, marker = "#d946ef", "D"
                else:
                    color, marker = "#eab308", "o"
                ax.scatter([xy[0]], [xy[1]], s=56, c=color, marker=marker, edgecolors="black", zorder=9)
                ax.text(
                    float(xy[0]) + 0.14,
                    float(xy[1]) + 0.14,
                    str(cid),
                    color="white",
                    fontsize=7.5,
                    weight="bold",
                    bbox={"facecolor": color, "alpha": 0.85, "pad": 1.0, "edgecolor": "none"},
                    zorder=10,
                )

            ax.set_xlim(min_x, max_x)
            ax.set_ylim(min_y, max_y)
            ax.set_aspect("equal")
            ax.set_xlabel("X (m)", fontsize=7, color="#cbd5e1")
            ax.set_ylabel("Y (m)", fontsize=7, color="#cbd5e1")
            ax.set_title(f"Global 2.5D Floorplan (z={rz:.2f}m | 1 div=grid m)", fontsize=9, color="white")
            ax.grid(color="#334155", linestyle=":", linewidth=0.5, alpha=0.45)
            ax.tick_params(colors="white", labelsize=7)
            fig.patch.set_facecolor("#15181e")
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
            return out
        finally:
            plt.close(fig)
