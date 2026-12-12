"""纯传感器驱动的 2.5D 深度占据栅格、前沿提取、楼梯入口识别与地图渲染。"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera, transform_points
from embodied_navigation.planning.dynamic_clearance import DynamicClearance, braking_distance
from embodied_navigation.planning.reachability import PlanningTarget, assess_targets
from .floorplan import render_floorplan


class DepthOccupancyGrid:
    """由 Habitat 深度帧增量构建的纯传感器 2D 占据栅格。"""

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
        self.planner_slice = None
        self._dynamic = None
        self.resolution_m = float(resolution_m)
        self.hfov_deg = float(hfov_deg)
        self.camera_height_m = float(camera_height_m)
        self.max_depth_m = float(max_depth_m)
        self.body_width_m = float(body_width_m)
        self._support_heights: dict[tuple[int, int, int], float] = {}
        self.floor_band_m = float(floor_band_m)
        self.obstacle_max_h_m = float(obstacle_max_h_m)
        # 按楼层桶（1.8 m 量化分箱）存储的栅格字典：(ix, iy) -> 0（自由）或 1（占据）
        self._grids: dict[int, dict[tuple[int, int], int]] = {}
        self._visited_trail: list[tuple[float, float, float]] = []
        # 按楼层保存的 0.5 m 粗粒度楼梯入口证据：(floor_key, sx, sy) -> 统计字典
        self._stair_cells: dict[tuple[int, int, int], dict[str, Any]] = {}

    def bind_planner_slice(self, view, floor_z):
        """按当前支撑层投影只读规划切片供旧渲染与候选接口使用。"""
        self.planner_slice = view
        self._dynamic = None if view is None else DynamicClearance.from_slice(view)
        self._grids.clear()
        self._support_heights.clear()
        self._stair_cells.clear()
        if view is None:
            return
        self.resolution_m = view.resolution_m
        fk = self._floor_key(floor_z)
        grid = self._grid_for(floor_z)
        for column in view.columns.values():
            node = min(column, key=lambda item: abs(item.xyz[2] - floor_z))
            if abs(node.xyz[2] - floor_z) > view.profile.max_step_up_m:
                continue
            cell = self._to_cell(*node.xyz[:2])
            if node.traversable:
                grid[cell] = 0
                self._support_heights[(fk, *cell)] = node.xyz[2]
            elif node.reason in ("static_obstacle", "dynamic_obstacle"):
                if node.clearance_m <= 0:
                    grid[cell] = 1

    def check_planner_step(self, start, end, observed_ns=None, clock_id=None):
        """沿整段读取已扣足迹的支撑节点；每次跨格必须存在对应的有向边。"""
        view = self.planner_slice
        if view.profile.radius_m + 1e-9 < self.body_width_m / 2:
            return "unknown"
        a, b = start[:3, 3], end[:3, 3]
        if self._dynamic.predictions:
            if observed_ns is None or clock_id != view.clock_id or observed_ns < view.key.as_of_ns:
                return "unknown"
            duration = max(0.05, math.dist(a, b) / view.profile.speed_m_s)
            clearance = self._dynamic.sweep(a, b, observed_ns, observed_ns+round(duration*1e9),
                                            radius_m=view.profile.radius_m, height_m=view.profile.height_m,
                                            stop_distance_m=braking_distance(view.profile.speed_m_s, .05, 1.))
            if clearance.status != "reachable":
                return "occupied" if clearance.status == "blocked" else "unknown"
        count = max(1, math.ceil(np.linalg.norm(b - a) / (view.resolution_m * 0.4)))
        previous = None
        previous_xyz = None
        current_z = a[2]
        for xyz in np.linspace(a, b, count + 1):
            column = view.columns.get(view.cell_xy(*xyz[:2]), ())
            if not column:
                return "unknown"
            node = min(column, key=lambda item: abs(item.xyz[2] - current_z))
            if not -view.profile.max_step_down_m <= node.xyz[2] - current_z <= view.profile.max_step_up_m:
                return "unknown"
            current_z = node.xyz[2]
            identity = (*view.cell_xy(*xyz[:2]), node.surface_id)
            if not node.traversable:
                return "occupied" if node.clearance_m <= 0 else "unknown"
            if previous is not None and previous != identity and identity not in view.neighbors(previous):
                return "occupied"
            xyz = (xyz[0], xyz[1], node.xyz[2])
            prior = node if previous is None else view.nodes[previous]
            reason = view.sweep_reason(previous_xyz or xyz, xyz, prior, node)
            if reason:
                return "occupied" if reason == "static_obstacle" else "unknown"
            previous, previous_xyz = identity, xyz
        return "free"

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
        camera_height_m: float | None = None,
        K: np.ndarray | Sequence[Sequence[float]] | None = None,
        T_body_cam_optical: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> None:
        """将深度图像反投影到机器人当前楼层的自由/占据 2D 栅格中（支持内参 K 与 6-DoF 光学外参）。"""
        rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
        self._visited_trail.append((rx, ry, rz))
        if self.planner_slice is not None:
            return
        grid = self._grid_for(rz)
        # 将机器人足印范围标记为自由空间
        rcx, rcy = self._to_cell(rx, ry)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if dx * dx + dy * dy <= 5:
                    grid[(rcx + dx, rcy + dy)] = 0

        if depth_m is None or depth_m.ndim < 2 or depth_m.size == 0:
            return
        arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
        h, w = arr.shape
        if K is not None:
            K_mat = np.asarray(K, dtype=np.float64)
            fx, fy, cx, cy = float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])
        else:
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

        # 相机坐标系（Z-up 机器人约定）：前向 = +x_cam，左向 = +y_cam，上向 = +z_cam
        eff_cam_h = float(self.camera_height_m if camera_height_m is None else camera_height_m)
        points = PinholeCamera(fx, fy, cx, cy).backproject(u, v, d)
        if T_body_cam_optical is not None:
            x_cam, y_cam, z_cam = transform_points(np.asarray(T_body_cam_optical), points).T
        else:
            x_cam, y_cam, z_cam = points[:, 2], -points[:, 0], eff_cam_h - points[:, 1]

        c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
        wx = rx + c_y * x_cam - s_y * y_cam
        wy = ry + s_y * x_cam + c_y * y_cam

        is_obs = (z_cam >= self.floor_band_m) & (z_cam <= self.obstacle_max_h_m)
        is_free = (z_cam >= -0.25) & (z_cam < self.floor_band_m)

        # 纯深度几何楼梯证据：
        # 1) 下行楼梯：严格低于当前楼层平面的表面（-2.4m..-0.38m）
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

        # 2) 上行楼梯：在深度-高度上呈现斜坡/阶梯状正梯度的图像列
        is_stair_up_mask = np.zeros_like(is_obs, dtype=bool)
        if np.any(is_obs):
            # 按图像列 u 对有效降采样点分组，以区分倾斜楼梯与竖直墙面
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
                    # 竖直墙面斜率接近 0；上行楼梯的深度随高度单调递增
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

        # 只有实测地面或上行踏步回波点才携带支撑高度；
        # 射线中间雕刻出的单元仅证明视线通畅，并不代表存在支撑平面。
        support = is_free | is_stair_up_mask
        for xw, yw, zw in zip(wx[support], wy[support], z_cam[support] + rz):
            self._support_heights[(fk, *self._to_cell(xw, yw))] = float(zw)

        # 沿水平射线在障碍物距离 85% 以内雕刻自由空间
        for xw, yw in zip(wx[is_free], wy[is_free]):
            cell = self._to_cell(float(xw), float(yw))
            if grid.get(cell) != 1:
                grid[cell] = 0

        # 不要将上行楼梯踏步绘制为实心障碍墙体
        eff_obs = is_obs & (~is_stair_up_mask)
        for xw, yw in zip(wx[eff_obs], wy[eff_obs]):
            # 将射线中间路径点雕刻为自由空间（有助于清晰打通门洞）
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

    def _footprint_offsets(self) -> tuple[tuple[int, int], ...]:
        """机身足印覆盖的栅格偏移：格心到机身中心的距离不超过机身半径。"""
        half = self.body_width_m * 0.5
        r_cells = int(math.ceil(half / self.resolution_m - 1e-9))
        return tuple((dx, dy) for dx in range(-r_cells, r_cells + 1)
                     for dy in range(-r_cells, r_cells + 1)
                     if math.hypot(dx, dy) * self.resolution_m <= half + 1e-9)

    def nearest_approach_xy(
        self, robot_xyz: Sequence[float], anchor_xy: Sequence[float],
        outward_xy: Sequence[float], standoff_m: float,
    ) -> tuple[float, float] | None:
        """找当前楼层上离期望站位最近、且机身足印完全可通行的实测自由格。

        锚点为表面/中心，outward_xy 指向观测侧；未知与占据格阻断扩展，隔墙自由格不会被
        误认为可达。1000 格扩展上限把查询控制在约 1.8 m 内；起点周围无自由足印时返回 None。
        """
        rx, ry, ax, ay = (float(robot_xyz[0]), float(robot_xyz[1]),
                         float(anchor_xy[0]), float(anchor_xy[1]))
        norm = math.hypot(float(outward_xy[0]), float(outward_xy[1]))
        dist_anchor = math.hypot(rx - ax, ry - ay)
        if norm <= 1e-9 or dist_anchor <= 1e-9:
            return None
        ux, uy = float(outward_xy[0]) / norm, float(outward_xy[1]) / norm
        reach = min(float(standoff_m), dist_anchor)
        ideal_x, ideal_y = ax + ux * reach, ay + uy * reach
        grid = self._grids.get(self._floor_key(robot_xyz[2]), {})
        start = self._to_cell(rx, ry)
        offsets = self._footprint_offsets()
        radius = int(math.ceil(min(dist_anchor + 0.6, 5.5) / self.resolution_m))
        best = None
        seen, queue, explored = {start}, deque([(start, 0)]), 0
        while queue and explored < 1000:
            cell, steps = queue.popleft()
            explored += 1
            x, y = (rx, ry) if cell == start else self._from_cell(*cell)
            if (x - ax) * ux + (y - ay) * uy >= 0 and (x - ax) ** 2 + (y - ay) ** 2 <= dist_anchor ** 2:
                score = ((x - ideal_x) ** 2 + (y - ideal_y) ** 2, steps)
                if best is None or score < best[0]:
                    best = (score, (x, y))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cell[0] + dx, cell[1] + dy)
                if nb in seen or max(abs(nb[0] - start[0]), abs(nb[1] - start[1])) > radius:
                    continue
                seen.add(nb)
                if all(grid.get((nb[0] + ox, nb[1] + oy)) == 0 for ox, oy in offsets):
                    queue.append((nb, steps + 1))
        return None if best is None or explored < 2 else best[1]

    def swept_clearance(self, pose_xyz_mem: Sequence[float], heading: float, *,
                        max_range_m: float = 4.5) -> dict:
        """按完整机身宽度扫描横截面，并在未知栅格处截断已确认自由空间。"""
        rx, ry, rz = pose_xyz_mem
        grid = self._grid_for(rz)
        ca, sa = math.cos(heading), math.sin(heading)
        half = self.body_width_m * 0.5
        # 使用分离轴定理检测每个扫描矩形覆盖到的全部栅格；
        # 仅当所有重叠栅格均已观测为自由时，该前进区间才被认证通过。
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
            # 排除仅接触外边界的栅格。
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
        """在当前楼层占据栅格上执行 360 度障碍物净空射线投射。

        返回 ``(passage_clearance_m, sector_clearances)``，其中 ``passage_clearance_m``
        统计两端均被墙体夹住的对向射线最小半宽，从而避免机器人在开阔房间内仅靠近
        单侧墙体时被误判为门洞窄口。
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
        """提取聚类后的自由-未知边界前沿候选点 F1..F*。"""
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
            # 必须邻接未知栅格，且距离占据墙体至少保持 2 个栅格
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

        # 8 邻域连通分量聚类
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
            # 在聚类内部选取中心代表栅格（medoid），确保候选点必为有效自由栅格
            med_ix, med_iy = min(
                comp, key=lambda c: (c[0] - mx) * (c[0] - mx) + (c[1] - my) * (c[1] - my)
            )
            wx, wy = self._from_cell(med_ix, med_iy)
            dist = math.hypot(wx - rx, wy - ry)
            if dist < min_dist_m or dist > max_dist_m:
                continue
            # 优先选择处于适中探索距离（约 2-5 m）内的较大前沿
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
            # 仅保留单个最远的受抑制前沿点，避免来回拉锯恢复引发乒乓振荡
            best_sup = max(suppressed_cands, key=lambda item: item[0])
            best_sup[1]["revisit_fallback"] = True
            raw_cands = [best_sup]
        else:
            raw_cands = []
        out: list[dict[str, Any]] = []
        if self.planner_slice is not None:
            view = self.planner_slice
            targets = [PlanningTarget(str(i), "Frontier", ((*cand["xy"], cand["z"]),)) for i, (_, cand)
                       in enumerate(raw_cands)]
            quotes = assess_targets(view, robot_xyz_mem, targets, view.profile, view.key.as_of_ns)
            feasible = []
            for (score, cand), quote in zip(raw_cands, quotes):
                if quote.status == "reachable":
                    cand.update(dist_m=round(quote.path_length_m, 3), clearance_m=quote.min_clearance_m,
                                route_status=quote.status, support_id=quote.support_id)
                    feasible.append((score, cand))
            raw_cands = feasible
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
        """聚类当前楼层由深度观测到的楼梯开口区域（S1..S*）。"""
        rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
        fk = self._floor_key(rz)
        pts: list[tuple[int, int, dict[str, Any]]] = [
            (sx, sy, rec)
            for (rfk, sx, sy), rec in self._stair_cells.items()
            if rfk == fk and int(rec.get("count", 0)) >= int(min_samples)
        ]
        if not pts:
            return []

        # 将相近的同方向 0.5m 栅格合并为楼梯入口聚类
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
        """渲染用于 VLM 空间定位的俯视 2D 标注局部地图 PNG。"""
        return render_floorplan(
            out_path, self._grids.get(self._floor_key(robot_xyz_mem[2]), {}), self.resolution_m,
            self._visited_trail, robot_xyz_mem, yaw_rad, candidates, half_extent=half_extent_m,
        )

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
        """渲染覆盖当前楼层全部已探索栅格的全局 2.5D 语义平面图。"""
        return render_floorplan(
            out_path, self._grids.get(self._floor_key(robot_xyz_mem[2]), {}), self.resolution_m,
            self._visited_trail, robot_xyz_mem, yaw_rad, candidates, zones=zones, objects=objects,
        )
