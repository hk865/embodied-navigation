"""6.2 Astra 精停几何：可通行贴靠点、M* 精停投影、goto_pixel 裁剪与停止口径单测。"""

from __future__ import annotations

import math
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.prompts import build_agent_system_prompt
from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools import build_agent_tools
from embodied_navigation.localization_mapping.semantic_mapping import (
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
)
from embodied_navigation.planning.exploration.habitat import (
    DepthOccupancyGrid,
)
from test_habitat_official_episodes import _StrictVerifierFakeDaemon


def _se3_zup(xyz: tuple[float, float, float]) -> np.ndarray:
    """构造 4x4 齐次位姿矩阵（无旋转），用作关键帧世界位姿。"""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = xyz
    return pose


def _body_occupancy(occupied_ix: range):
    """生成填充回调：开阔自由地面，并挖出柜体实体占据格。"""

    def _fill(grid: DepthOccupancyGrid) -> None:
        cells = grid._grid_for(0.0)
        for ix in range(-4, 46):
            for iy in range(-12, 13):
                cells[(ix, iy)] = 0
        for ix in occupied_ix:
            for iy in range(-6, 7):
                cells[(ix, iy)] = 1

    return _fill


def _make_daemon(output_dir: Path, *, profile: str, occupancy=None) -> HabitatWorldDaemon:
    """不依赖仿真器的精停 daemon 桩：只保留候选投影用到的记忆、栅格与剖面字段。"""
    from world_transport_fixtures import InMemoryFake

    daemon = HabitatWorldDaemon(sim=InMemoryFake().sim, output_dir=output_dir, approach_profile=profile)
    daemon.pose_xyz = [0.05, 0.05, 0.0]
    daemon.agent_pose = types.MethodType(
        lambda self: (list(self.pose_xyz), 0.0, np.zeros(3)), daemon
    )
    daemon.memory = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=1.8)
    daemon.memory.graph.add_keyframe("kf_0001", _se3_zup((0.0, 0.0, 0.0)))
    daemon.occ_grid = DepthOccupancyGrid(resolution_m=0.10, body_width_m=0.40)
    if occupancy is not None:
        occupancy(daemon.occ_grid)
    daemon.total_tree_candidate_queries = 0
    daemon.vision_client = None
    daemon.vision_ok = False
    return daemon


class TestNearestApproachGeometry(unittest.TestCase):
    def test_wall_adjacent_stand_point_uses_reachable_side(self) -> None:
        """理想站位压墙时选同侧连通区内最近的完整自由足印，隔墙点不得入选。"""
        grid = DepthOccupancyGrid(resolution_m=0.10, body_width_m=0.40)
        cells = grid._grid_for(0.0)
        # 机器人一侧的自由带（x 0.0-1.45 m）；1.5-1.7 m 为实体墙；墙后仍有自由格。
        for ix in range(0, 15):
            for iy in range(-8, 9):
                cells[(ix, iy)] = 0
        for ix in range(15, 17):
            for iy in range(-8, 9):
                cells[(ix, iy)] = 1
        for ix in range(17, 24):
            for iy in range(-8, 9):
                cells[(ix, iy)] = 0
        # 未知缺口：删除机器人一侧右上角自由格，未知格必须阻断扩展。
        for ix in range(8, 12):
            for iy in range(5, 9):
                del cells[(ix, iy)]
        xy = grid.nearest_approach_xy((0.25, 0.25, 0.0), (2.0, 0.25), (-1.0, 0.0), 0.40)
        self.assertIsNotNone(xy)
        assert xy is not None
        self.assertAlmostEqual(xy[0], 1.25, delta=1e-6)
        self.assertAlmostEqual(xy[1], 0.25, delta=1e-6)
        self.assertLess(xy[0], 1.50)

        # 未知格阻断：机器人被一圈未知格封住时必须返回 None，由调用方回退解析退让。
        blocked = DepthOccupancyGrid(resolution_m=0.10, body_width_m=0.40)
        band = blocked._grid_for(0.0)
        for ix in range(0, 6):
            for iy in range(-8, 9):
                band[(ix, iy)] = 0
        for ix in range(6, 9):
            for iy in range(-8, 9):
                band[(ix, iy)] = 1
        self.assertIsNone(
            blocked.nearest_approach_xy((0.05, 0.05, 0.0), (2.0, 0.05), (-1.0, 0.0), 0.15)
        )
        self.assertIsNone(
            DepthOccupancyGrid().nearest_approach_xy(
                (0.05, 0.05, 0.0), (2.0, 0.05), (-1.0, 0.0), 0.15
            )
        )


class TestPreciseApproachCandidates(unittest.TestCase):
    def test_flat_and_tree_share_precise_xy_and_stand_outside_body(self) -> None:
        """扁平与树图 M* 给出同一精停 XY：近距 0.8 m 与大件中心落在实体内部两种子例。"""
        cases = (
            ("near_0_8m", 0.90, range(7, 11), 0.70, 0.45),
            ("center_inside_body", 2.00, range(14, 27), 1.40, 1.15),
        )
        for label, center_x, occupied, body_left, expected_x in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temp:
                robot = [0.10, 0.05, 0.0] if label == "near_0_8m" else [0.05, 0.05, 0.0]
                daemon = _make_daemon(
                    Path(temp), profile="strict_viewpoint", occupancy=_body_occupancy(occupied)
                )
                daemon.memory.add_object(
                    "obj_cabinet", "cabinet", "kf_0001", [center_x, 0.0, 0.4]
                )
                flat = daemon.memory.memory_goal_candidates(
                    robot,
                    target_label="cabinet",
                    standoff_m=0.9,
                    approach_xy=daemon._precise_approach_xy(),
                )
                # current_candidates 的真实接线确实把精停回调传给了扁平检索。
                daemon.pose_xyz = robot
                wired = [
                    c for c in daemon.current_candidates("cabinet")
                    if c.get("object_id") == "obj_cabinet"
                ]
                daemon.query_world_memory = types.MethodType(
                    lambda self, label, **kwargs: {
                        "top_objects": [
                            {
                                "object_id": "obj_cabinet",
                                "label": "cabinet",
                                "world_xyz": [center_x, 0.0, 0.4],
                            }
                        ],
                        "top_keyframes": [],
                    },
                    daemon,
                )
                tree = daemon._tree_graph_goal_candidates("cabinet", robot)
                self.assertEqual(len(flat), 1)
                self.assertEqual(len(tree), 1)
                self.assertEqual(len(wired), 1)
                self.assertEqual(wired[0]["xy"], flat[0]["xy"])
                self.assertEqual(flat[0]["xy"], tree[0]["xy"])
                self.assertAlmostEqual(flat[0]["xy"][0], expected_x, delta=0.06)
                self.assertLess(flat[0]["xy"][0], body_left - 0.10)  # 最终站在柜体实体之外
                self.assertGreater(flat[0]["xy"][0], robot[0] + 0.20)  # 有更近自由足印时确实前进
                self.assertEqual(flat[0]["object_xyz"], [center_x, 0.0, 0.4])
                self.assertEqual(tree[0]["object_xyz"], [center_x, 0.0, 0.4])
                # 缺省调用（无精停回调）复现旧解析投影。
                span = math.hypot(robot[0] - center_x, robot[1])
                legacy = daemon.memory.memory_goal_candidates(
                    robot, target_label="cabinet", standoff_m=0.5
                )
                expected_legacy_x = center_x + (robot[0] - center_x) / span * 0.5
                self.assertAlmostEqual(legacy[0]["xy"][0], expected_legacy_x, delta=0.02)


class TestGotoPixelPreciseStandoff(unittest.TestCase):
    def _daemon_behind_wall(self, out_dir: Path) -> _StrictVerifierFakeDaemon:
        """深度 1.0 m 的墙面点击；0.0-1.0 m 为自由带，1.0-1.6 m 为实体墙。"""
        daemon = _StrictVerifierFakeDaemon(out_dir, depth_val=1.0)
        cells = daemon.occ_grid._grid_for(0.0)
        for ix in range(-6, 10):
            for iy in range(-8, 9):
                cells[(ix, iy)] = 0
        for ix in range(10, 16):
            for iy in range(-8, 9):
                cells[(ix, iy)] = 1
        return daemon

    def test_clamped_standoff_reaches_measured_standable_cell(self) -> None:
        """显式 1.3 m 在两种精停 profile 下都收至 0.15 m 并落到实测可站点，旧 profile 保留覆盖语义。"""
        cases = (
            ("strict_viewpoint", 0.15, 0.75),
            ("stretch_viewpoint", 0.15, 0.75),
            ("standard", 1.30, 0.00),
        )
        for profile, expected_standoff, expected_x in cases:
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                daemon = self._daemon_behind_wall(Path(td))
                captured: list[list[float]] = []

                def _step_goal(goal_mem):
                    captured.append([float(v) for v in goal_mem])
                    return {"status": "completed", "traveled_m": 0.2, "primitives": 1}

                tools = {
                    spec.name: fn
                    for spec, fn in build_agent_tools(
                        daemon=daemon,
                        active_target_getter=lambda: "chair",
                        step_goal_fn=_step_goal,
                        step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c},
                        approach_profile=profile,
                    )
                }
                res = tools["goto_pixel"](
                    ToolCall(
                        "g_wall",
                        "goto_pixel",
                        {"pixel_xy": [32, 8], "view": "front", "standoff_m": 1.3},
                    )
                )
                query = res.payload["pixel_query"]
                self.assertAlmostEqual(query["effective_standoff_m"], expected_standoff, delta=1e-6)
                self.assertAlmostEqual(captured[-1][0], expected_x, delta=1e-6)
                if profile != "standard":
                    self.assertLess(captured[-1][0], 1.0)  # 未落进墙体
                    # 正对镜头的平墙面给出朝相机侧的法向退让方向
                    self.assertEqual(query["standoff_direction_source"], "surface_normal")


class TestTreeGraphPreciseCandidates(unittest.TestCase):
    def test_ranked_mixed_hits_keep_only_compatible_objects(self) -> None:
        """精停树图只保留类别相容的真实物体，kf:* 与关键帧补位不得冒充目标实例。"""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        temp = directory.name
        daemon = _make_daemon(Path(temp), profile="strict_viewpoint", occupancy=_body_occupancy(range(30, 34)))
        daemon.memory.add_object("obj_table", "table", "kf_0001", [1.0, 0.0, 0.4])
        daemon.memory.add_object("obj_sofa", "sofa", "kf_0001", [1.0, 0.5, 0.4])
        rows = [
            {"object_id": "obj_sofa", "label": "sofa", "world_xyz": [1.0, 0.5, 0.4]},
            {"object_id": "kf:kf_0099", "label": "table", "world_xyz": [0.6, 0.0, 0.4]},
            {"object_id": "obj_table", "label": "table", "world_xyz": [1.0, 0.0, 0.4]},
        ]
        keyframes = [{"keyframe_id": "kf_0001", "coarse_score": 0.9}]
        daemon.query_world_memory = types.MethodType(
            lambda self, label, **kwargs: {
                "top_objects": rows,
                "top_keyframes": keyframes,
            },
            daemon,
        )
        cands = daemon._tree_graph_goal_candidates("table", [0.05, 0.05, 0.0])
        self.assertEqual([c["object_id"] for c in cands], ["obj_table"])
        self.assertEqual([c["id"] for c in cands], ["M1"])
        self.assertEqual(cands[0]["label"], "table")
        self.assertEqual(cands[0]["xy"], [0.85, 0.05])
        self.assertEqual(daemon.total_tree_candidate_queries, 1)

        daemon.query_world_memory = types.MethodType(
            lambda self, label, **kwargs: {
                "top_objects": rows[:2],
                "top_keyframes": keyframes,
            },
            daemon,
        )
        self.assertEqual(daemon._tree_graph_goal_candidates("table", [0.05, 0.05, 0.0]), [])


class TestPreciseStopGuidance(unittest.TestCase):
    def test_system_prompt_and_finish_tool_share_stop_rule(self) -> None:
        """系统提示与 finish_task 工具描述共用同一精停停靠口径，standard 保留原语义。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _StrictVerifierFakeDaemon(Path(td), depth_val=1.0)

            def _tools(profile: str):
                return {
                    spec.name: spec
                    for spec, _fn in build_agent_tools(
                        daemon=daemon,
                        active_target_getter=lambda: "chair",
                        step_goal_fn=lambda g: {"status": "completed"},
                        step_primitives_fn=lambda a, c: {"status": "completed"},
                        approach_profile=profile,
                    )
                }

            for profile in ("strict_viewpoint", "stretch_viewpoint"):
                with self.subTest(profile=profile):
                    prompt = build_agent_system_prompt(approach_profile=profile)
                    desc = _tools(profile)["finish_task"].description
                    self.assertIn("nearest walkable stand point", prompt)
                    self.assertIn("Never back off", prompt)
                    self.assertIn("nearest walkable stand point", desc)
                    self.assertIn("Never back off", desc)
                    self.assertIn("stop_radius_m", desc)
                    self.assertIn("map_report", desc)
                    standoff_desc = _tools(profile)["goto_pixel"].parameters["properties"][
                        "standoff_m"
                    ]["description"]
                    self.assertIn("omit", standoff_desc)

            standard_prompt = build_agent_system_prompt(approach_profile="standard")
            standard_desc = _tools("standard")["finish_task"].description
            self.assertNotIn("nearest walkable stand point", standard_prompt)
            self.assertNotIn("nearest walkable stand point", standard_desc)
            self.assertIn("stop_radius_m", standard_desc)
            self.assertIn("map_report", standard_desc)


if __name__ == "__main__":
    unittest.main()
