"""Unit tests for read-only 2D occupancy map visual overlay and Set-of-Mark candidates."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from embodied_navigation.planning.exploration.visual_map_overlay import (
    GO2_LENGTH_M,
    GO2_TURN_RADIUS_M,
    GO2_WIDTH_M,
    extract_visual_candidates,
    render_annotated_2d_maps,
    robot_footprint_polygon,
    turning_circle_clearance,
)


def _room_with_doorway_grid(res: float = 0.05):
    """Build a 6m x 6m room with walls except an open doorway on the east side leading to unknown space."""
    ix_list, iy_list, code_list = [], [], []
    # Interior free: x in [0, 5.0], y in [-2.5, 2.5]; walls at borders except doorway y in [-0.7, 0.7] at x=5.0
    xs = range(0, int(round(5.0 / res)) + 1)
    ys = range(int(round(-2.5 / res)), int(round(2.5 / res)) + 1)
    for gx in xs:
        for gy in ys:
            x, y = (gx + 0.5) * res, (gy + 0.5) * res
            is_border = gx in (xs[0], xs[-1]) or gy in (ys[0], ys[-1])
            is_door = gx == xs[-1] and -0.7 <= y <= 0.7
            if is_border and not is_door:
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(1)
            else:
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(0)
    # Add a disconnected free pocket behind the north wall (must NEVER be proposed as reachable!)
    for gx in range(20, 60):
        for gy in range(int(round(3.5 / res)), int(round(4.5 / res))):
            ix_list.append(gx)
            iy_list.append(gy)
            code_list.append(0)
    return (
        np.asarray(ix_list, dtype=np.int64),
        np.asarray(iy_list, dtype=np.int64),
        np.asarray(code_list, dtype=np.int64),
    )


class VisualMapOverlayTests(unittest.TestCase):
    def test_robot_footprint_polygon_dimensions_and_rotation(self) -> None:
        poly = robot_footprint_polygon(2.0, -1.0, math.pi / 2.0)
        self.assertEqual(poly.shape, (4, 2))
        # At yaw=+90 deg, front edge (corners 0, 1) must be at y = -1.0 + L/2
        np.testing.assert_allclose(poly[:2, 1], [-1.0 + 0.5 * GO2_LENGTH_M] * 2, atol=1e-9)
        width = float(np.linalg.norm(poly[0] - poly[1]))
        length = float(np.linalg.norm(poly[0] - poly[3]))
        self.assertAlmostEqual(width, GO2_WIDTH_M, places=6)
        self.assertAlmostEqual(length, GO2_LENGTH_M, places=6)

    def test_turning_circle_clearance_detects_clear_vs_tight(self) -> None:
        wall = np.array([[1.0, 0.0], [1.0, 0.2], [1.0, -0.2]], dtype=np.float64)
        clear = turning_circle_clearance(0.0, 0.0, wall, radius_m=GO2_TURN_RADIUS_M)
        self.assertTrue(clear["safe"])
        self.assertEqual(clear["obstacle_count"], 0)
        self.assertAlmostEqual(clear["min_obstacle_dist_m"], 1.0, places=3)

        tight = turning_circle_clearance(0.6, 0.0, wall, radius_m=GO2_TURN_RADIUS_M)
        self.assertFalse(tight["safe"])
        self.assertGreater(tight["obstacle_count"], 0)
        self.assertAlmostEqual(tight["min_obstacle_dist_m"], 0.4, places=3)

    def test_extract_candidates_finds_doorway_frontier_and_excludes_disconnected_pocket(self) -> None:
        ix, iy, codes = _room_with_doorway_grid()
        cands = extract_visual_candidates(
            ix,
            iy,
            codes,
            0.05,
            robot_xyz=[1.5, 0.0, 0.02],
            level_z_m=0.0,
            trace_xy=np.array([[0.8, 0.0], [1.5, 0.0]]),
        )
        frontiers = [c for c in cands if c["kind"] == "frontier"]
        self.assertGreaterEqual(len(frontiers), 1)
        # Doorway frontier must lie inside the room near the east opening (x ~ 4.3..4.7, |y| < 0.7)
        f1 = frontiers[0]
        self.assertEqual(f1["id"], "F1")
        self.assertGreater(f1["xy"][0], 4.0)
        self.assertLess(abs(f1["xy"][1]), 0.8)
        self.assertGreaterEqual(f1["clearance_m"], 0.45)
        # No candidate may leak into the disconnected pocket behind y=2.5 wall
        for c in cands:
            self.assertLess(c["xy"][1], 2.5)

    def test_se3_transform_and_png_rendering_produce_global_and_local_charts(self) -> None:
        ix, iy, codes = _room_with_doorway_grid()
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [10.0, -5.0, 0.0]
        with tempfile.TemporaryDirectory() as td:
            g_path = Path(td) / "height_chart_000.png"
            l_path = Path(td) / "height_chart_000_local.png"
            trace = np.array(
                [
                    [10.8, -5.0, 0.02],
                    [11.5, -5.0, 0.02],
                    [11.5, -5.0, 3.20],  # upper floor point must be filtered out of basement chart
                ],
                dtype=np.float64,
            )
            out = render_annotated_2d_maps(
                ix,
                iy,
                codes,
                0.05,
                robot_xyz=[11.5, -5.0, 0.02],
                yaw=0.25,
                level_z_m=0.0,
                global_path=g_path,
                local_path=l_path,
                title="Height chart +0.00 / active",
                trace_xyz=trace,
                transform_se3=T,
            )
            self.assertTrue(g_path.is_file() and g_path.stat().st_size > 5000)
            self.assertTrue(l_path.is_file() and l_path.stat().st_size > 5000)
            self.assertTrue(out["turning_circle"]["safe"])
            frontiers = [c for c in out["candidates"] if c["kind"] == "frontier"]
            self.assertGreaterEqual(len(frontiers), 1)
            # Coordinates must be expressed in transformed map frame (x ~ 14.3..14.7, y ~ -5.0)
            self.assertGreater(frontiers[0]["xy"][0], 14.0)
            self.assertAlmostEqual(frontiers[0]["xy"][1], -5.0, delta=0.8)

    def test_extract_candidates_recovers_from_speck_fragmented_safe_seed(self) -> None:
        # 构造大片连通广场（res=0.12m），并用稀疏动态残影柱把机器人周边安全净空带切成小孤岛，
        # 同时在北侧实体墙后放一间不连通的自由房间。
        res = 0.12
        ix_list, iy_list, code_list = [], [], []
        for gx in range(0, 60):
            for gy in range(-25, 26):
                border = (gx == 0) or (gy == -25) or (gy == 25)
                east_door = gx == 59 and -6 <= gy <= 6
                if gx == 59 and not east_door:
                    border = True
                # 在 gx=12 处间隔布置动态残影点（留出单格自由缝，不构成实墙），切碎 clr>=0.40m 的连通域。
                speck = (gx == 12) and (-20 <= gy <= 20) and (gy % 5 == 0)
                if border or speck:
                    ix_list.append(gx)
                    iy_list.append(gy)
                    code_list.append(1)
                else:
                    ix_list.append(gx)
                    iy_list.append(gy)
                    code_list.append(0)
        # 北侧封闭房间（与广场不连通）
        for gx in range(15, 35):
            for gy in range(30, 42):
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(0)

        cands = extract_visual_candidates(
            np.asarray(ix_list, dtype=np.int64),
            np.asarray(iy_list, dtype=np.int64),
            np.asarray(code_list, dtype=np.int64),
            res,
            robot_xyz=[6 * res, 0.0, 0.0],
            level_z_m=0.0,
        )
        frontiers = [c for c in cands if c["kind"] == "frontier"]
        self.assertGreaterEqual(len(frontiers), 1)
        self.assertTrue(any(f["xy"][0] > 5.0 for f in frontiers))
        for c in cands:
            self.assertLess(c["xy"][1], 25 * res)

    def test_extract_candidates_snaps_past_occupied_speck_and_tiny_pocket(self) -> None:
        # 机器人站立格为单点残影占据格，紧邻 4 格碎片口袋，0.36m 外是大片连通广场，北侧有实墙隔离房间。
        res = 0.12
        ix_list, iy_list, code_list = [], [], []
        # 大片广场: gx in [13, 55], gy in [-20, 20]，东侧留出口通往未知区
        for gx in range(13, 56):
            for gy in range(-20, 21):
                is_wall = (gx == 13) or (gy == -20) or (gy == 20) or (gx == 55 and not (-5 <= gy <= 5))
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(1 if is_wall else 0)
        # 在机器人 (10, 0) 周围构造占据点与 4 格孤立口袋
        for gx in (9, 10, 11):
            for gy in (-1, 0, 1):
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(0 if (gx == 9 and gy in (0, 1)) or (gx == 10 and gy == 1) or (gx == 11 and gy == 1) else 1)
        # 把 gx=12 设为未知/空缺，使 0.36m 外的广场 (gx=14, 14*res-10*res=0.48m, 13..14 内取 0.36m) 处于 0.85m 吸附半径内
        for gx in range(20, 35):
            for gy in range(26, 36):
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(0)

        cands = extract_visual_candidates(
            np.asarray(ix_list, dtype=np.int64),
            np.asarray(iy_list, dtype=np.int64),
            np.asarray(code_list, dtype=np.int64),
            res,
            robot_xyz=[10.5 * res, 0.5 * res, 0.0],
            level_z_m=0.0,
        )
        self.assertGreaterEqual(len(cands), 1)
        self.assertTrue(any(c["kind"] == "frontier" and c["xy"][0] > 4.0 for c in cands))
        for c in cands:
            self.assertLess(c["xy"][1], 20 * res)

    def test_extract_candidates_pulls_far_frontier_into_supported_range(self) -> None:
        # 构造一条 17m 长走廊（res=0.12m），远端通向未知区，验证前沿锚点回拉至 [7.0, 11.0]m 内。
        res = 0.12
        ix_list, iy_list, code_list = [], [], []
        max_gx = int(round(17.0 / res))
        for gx in range(0, max_gx + 1):
            for gy in range(-10, 11):
                is_wall = (gx == 0) or (gy == -10) or (gy == 10)
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(1 if is_wall else 0)
        cands = extract_visual_candidates(
            np.asarray(ix_list, dtype=np.int64),
            np.asarray(iy_list, dtype=np.int64),
            np.asarray(code_list, dtype=np.int64),
            res,
            robot_xyz=[1.0, 0.0, 0.0],
            level_z_m=0.0,
        )
        frontiers = [c for c in cands if c["kind"] == "frontier"]
        self.assertGreaterEqual(len(frontiers), 1)
        self.assertLessEqual(frontiers[0]["dist_m"], 11.0)
        self.assertGreaterEqual(frontiers[0]["dist_m"], 7.0)
        self.assertGreaterEqual(frontiers[0]["clearance_m"], 0.40)

    def test_extract_candidates_keeps_standoff_from_unguarded_cliff_edge(self) -> None:
        # 西侧 x=0 直接毗邻未知区（无实墙护栏），东侧 x=3.6m 为建筑墙体；验证任何候选不得贴近悬崖边。
        res = 0.12
        ix_list, iy_list, code_list = [], [], []
        for gx in range(0, 31):
            for gy in range(-40, 41):
                is_east_wall = gx == 30
                ix_list.append(gx)
                iy_list.append(gy)
                code_list.append(1 if is_east_wall else 0)
        cands = extract_visual_candidates(
            np.asarray(ix_list, dtype=np.int64),
            np.asarray(iy_list, dtype=np.int64),
            np.asarray(code_list, dtype=np.int64),
            res,
            robot_xyz=[1.4, 0.0, 0.0],
            level_z_m=0.0,
        )
        self.assertGreaterEqual(len(cands), 1)
        for c in cands:
            self.assertGreaterEqual(c["xy"][0], 0.60, msg=f"候选 {c} 过于靠近西侧悬崖边缘")


if __name__ == "__main__":
    unittest.main()
