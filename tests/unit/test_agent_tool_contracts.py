"""具身工具契约、持久 object_id、动作语义、像素表面告警与记忆防静默截断单元测试。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import empty_radius_flags
from embodied_navigation.agent.adapters.habitat_runner.stepping import EpisodeStepper
from embodied_navigation.agent.runtime import ToolCall, default_after_tool_hook
from embodied_navigation.agent.tools import build_agent_tools
from embodied_navigation.localization_mapping.semantic_mapping import (
    GlobalRegionMemory,
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
    TextureKeyframeSelector,
)
from embodied_navigation.perception.vision_tools import GroundedDetection
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    DepthOccupancyGrid,
    hab_to_mem,
)


class _FakeSim:
    """最小确定性仿真替身：提供可定制深度/RGB 与位姿状态。"""

    def __init__(self, *, depth_val: float = 2.0, img_size: int = 64) -> None:
        self.pos_hab = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        # 单位四元数对应 Habitat -Z 朝向，在记忆坐标系中为 +Y（yaw = +90°）；
        # 此处使用绕 +Y 旋转 -90° 的四元数，使机器人沿记忆 +X 方向（yaw = 0°）正视目标。
        c45 = math.cos(-math.pi / 4.0)
        s45 = math.sin(-math.pi / 4.0)
        self.rot_wxyz = (c45, 0.0, s45, 0.0)
        self.depth_arr = np.full((img_size, img_size), float(depth_val), dtype=np.float32)
        self.color_arr = np.full((img_size, img_size, 3), 120, dtype=np.uint8)
        self._agent = SimpleNamespace(get_state=self._get_state)
        self.agents = [self._agent]

    def _get_state(self) -> SimpleNamespace:
        w, x, y, z = self.rot_wxyz
        return SimpleNamespace(
            position=self.pos_hab.copy(),
            rotation=SimpleNamespace(w=w, x=x, y=y, z=z),
        )

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        return {
            "color_sensor": self.color_arr.copy(),
            "depth_sensor": self.depth_arr.copy(),
            "color_right": self.color_arr.copy(),
            "depth_right": self.depth_arr.copy(),
            "color_back": self.color_arr.copy(),
            "depth_back": self.depth_arr.copy(),
            "color_left": self.color_arr.copy(),
            "depth_left": self.depth_arr.copy(),
        }


class _ContractFakeDaemon:
    """轻量工具契约测试 daemon，具备真实 HierarchicalMemoryStore 与 RegionMemory。"""

    def __init__(self, output_dir: Path, *, depth_val: float = 2.0) -> None:
        self.output_dir = Path(output_dir)
        self.frames_dir = self.output_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.sim = _FakeSim(depth_val=depth_val)
        self.stop_radius_m = 1.8
        self.memory_backend = "legacy"
        self.approach_profile = "standard"
        self.ingest_views = "front"
        self.vision_client = None
        self.vision_ok = False
        self.vision_backend = "sam3"
        self.vision_has_seg = True
        self.vision_has_embed = False
        self.memory = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=1.8)
        self.memory.graph.add_keyframe("kf_0001", np.eye(4, dtype=np.float64), rgb_path=str(self.frames_dir / "kf1.png"))
        self.occ_grid = DepthOccupancyGrid(resolution_m=0.10, body_width_m=0.40)
        # 在机器人周边填入开阔自由格，使 is_within_observed_map 覆盖测试航点
        cells = self.occ_grid._grid_for(0.0)
        for ix in range(-60, 80):
            for iy in range(-60, 60):
                cells[(ix, iy)] = 0
        self.texture_selector = TextureKeyframeSelector()
        self.region_memory = GlobalRegionMemory(self.memory, self.texture_selector)
        self.current_kf_id: str | None = "kf_0001"
        self.current_raw_rgb_path: Path | None = None
        self.current_vis_rgb_path: Path | None = None
        self.current_zone_id: str | None = "Z1"
        self.current_detections: list[GroundedDetection] = []
        self.total_refutations = 0
        self.pose_xyz = [0.0, 0.0, 0.0]
        self.yaw_rad = 0.0
        self._emitted_rank_bindings: dict[str, dict[str, object]] = {}
        self._emitted_object_coords: dict[str, list[float]] = {}

    def agent_pose(self) -> tuple[list[float], float, np.ndarray]:
        return list(self.pose_xyz), float(self.yaw_rad), np.zeros(3, dtype=np.float64)

    def is_within_observed_map(self, goal_mem, *, max_margin_m: float = 1.2) -> bool:
        del max_margin_m
        return abs(float(goal_mem[0])) <= 12.0 and abs(float(goal_mem[1])) <= 12.0

    def current_candidates(self, target_label: str) -> list[dict[str, object]]:
        m_cands = self.memory.memory_goal_candidates(
            self.pose_xyz,
            target_label=target_label,
            standoff_m=0.5,
            max_candidates=3,
        )
        return [
            {
                "id": c["id"],
                "kind": c["kind"],
                "xy": c["xy"],
                "z": c["z"],
                "dist_m": c["dist_m"],
                "label": c["label"],
                "object_id": c["object_id"],
                "obs": c.get("observation_count", 1),
            }
            for c in m_cands
        ]

    def ingest_sensor_frame(
        self,
        *,
        force_keyframe: bool = False,
        run_baseline_vision: bool = False,
        active_target: str = "",
    ) -> dict[str, object]:
        del force_keyframe, run_baseline_vision, active_target
        return {
            "robot_mem": [round(v, 3) for v in self.pose_xyz],
            "yaw_deg": round(math.degrees(self.yaw_rad), 1),
            "zone_id": self.current_zone_id or "Z1",
            "region_label": "living_room",
            "zone_changed": False,
            "keyframe_id": self.current_kf_id,
        }

    def deferred_scan_keyframes(self, query: str, top_keyframes, *, max_kfs: int = 2):
        del query, top_keyframes, max_kfs
        return [], []

    def render_floorplan_if_needed(self, target_label: str, *, force: bool = False):
        del target_label, force
        return None


class TestAgentToolContracts(unittest.TestCase):
    """覆盖持久 object_id、5 个动作/工具契约修复与防静默截断。"""

    def _build_tools(
        self,
        daemon: _ContractFakeDaemon,
        *,
        target: str = "refrigerator",
        step_goal_fn=None,
        step_primitives_fn=None,
        turn_step_deg: float = 30.0,
    ) -> dict[str, object]:
        """构建完整工具处理器字典与工具规范字典。"""
        tools = build_agent_tools(
            daemon=daemon,
            active_target_getter=lambda: target,
            step_goal_fn=step_goal_fn
            or (lambda g: {"status": "completed", "reason": "waypoint_reached", "traveled_m": 0.5, "primitives": 2}),
            step_primitives_fn=step_primitives_fn
            or (lambda a, c: {"status": "completed", "action": a, "primitives": int(c), "traveled_m": 0.0 if "turn" in a else 0.25 * c}),
            turn_step_deg=turn_step_deg,
        )
        return {
            "specs": {sp.name: sp for sp, _ in tools},
            "handlers": {sp.name: fn for sp, fn in tools},
        }

    def test_persistent_object_id_priority_reassignment_and_coordinate_drift_warning(self) -> None:
        """验证持久 object_id 优先解析、回执回显、M* 重排与坐标跳变告警。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            n1 = daemon.memory.add_object(
                "obj_fridge_a",
                "refrigerator",
                "kf_0001",
                [3.0, 0.0, 0.8],
                local_extent_xyz=(0.8, 0.8, 1.8),
                producer="sam3_depth_grounded",
            )
            n2 = daemon.memory.add_object(
                "obj_fridge_b",
                "refrigerator",
                "kf_0001",
                [5.0, 0.0, 0.8],
                local_extent_xyz=(0.8, 0.8, 1.8),
                producer="sam3_depth_grounded",
            )
            captured_goals: list[list[float]] = []

            def _step_goal(goal_mem):
                captured_goals.append([float(v) for v in goal_mem])
                return {"status": "completed", "reason": "waypoint_reached", "traveled_m": 1.0, "primitives": 4}

            bundle = self._build_tools(daemon, target="refrigerator", step_goal_fn=_step_goal)
            handlers = bundle["handlers"]

            # 1) query_world 返回持久 object_id、展示槽位 candidate_rank 与稳定主键说明
            q_res = handlers["query_world"](ToolCall("q1", "query_world", {"query": "refrigerator"}))
            self.assertIn("id_contract_note", q_res.payload)
            cands = q_res.payload["candidates"]
            self.assertEqual(cands[0]["candidate_rank"], "M1")
            self.assertEqual(cands[0]["object_id"], n1.object_id)
            self.assertEqual(cands[0]["primary_id"], n1.object_id)
            self.assertTrue(cands[0]["rank_is_volatile"])
            self.assertIn("candidate_surface_distance_m", cands[0])
            self.assertIn("anchor_distance_m", cands[0])
            self.assertIn("waypoint_residual_m", cands[0])

            # 2) 使用持久 object_id 导航（即使后续 M* 重排也不受影响）
            nav_oid = handlers["navigate_to"](ToolCall("n_oid", "navigate_to", {"object_id": n2.object_id}))
            self.assertFalse(nav_oid.is_error)
            self.assertEqual(nav_oid.payload["resolved_object_id"], n2.object_id)
            self.assertEqual(nav_oid.payload["candidate_rank"], "M2")
            self.assertIsNotNone(nav_oid.payload["resolved_goal_xyz"])
            self.assertFalse(nav_oid.payload["id_reassigned_warning"])
            self.assertAlmostEqual(captured_goals[-1][0], 4.5, delta=0.05)

            # 3) 新增更近对象使 M1 重排为 obj_fridge_c，旧 M1 传参必须触发 id_reassigned_warning
            n3 = daemon.memory.add_object(
                "obj_fridge_c",
                "refrigerator",
                "kf_0001",
                [1.2, 0.0, 0.8],
                producer="sam3_depth_grounded",
            )
            nav_m1 = handlers["navigate_to"](ToolCall("n_m1", "navigate_to", {"target_id": "M1"}))
            self.assertFalse(nav_m1.is_error)
            self.assertEqual(nav_m1.payload["resolved_object_id"], n3.object_id)
            self.assertEqual(nav_m1.payload["candidate_rank"], "M1")
            self.assertTrue(nav_m1.payload["id_reassigned_warning"])
            self.assertEqual(nav_m1.payload["reassigned_from_object_id"], n1.object_id)
            self.assertGreater(float(nav_m1.payload["coordinate_drift_m"]), 1.0)

            # 4) 即使持久 object_id 不在 Top-3 候选（如第 4 个远距对象），也能通过 target_id 或 object_id 直接导航
            # （stop_radius_m=1.8 时自动退让量为 min(1.0, 1.8*0.5)=0.9m，故 8.0-0.9=7.1m）
            n4 = daemon.memory.add_object(
                "obj_fridge_far",
                "refrigerator",
                "kf_0001",
                [8.0, 0.0, 0.8],
                producer="sam3_depth_grounded",
            )
            nav_far = handlers["navigate_to"](ToolCall("n_far", "navigate_to", {"target_id": n4.object_id}))
            self.assertFalse(nav_far.is_error)
            self.assertEqual(nav_far.payload["resolved_object_id"], n4.object_id)
            self.assertIsNone(nav_far.payload["candidate_rank"])
            self.assertAlmostEqual(captured_goals[-1][0], 7.1, delta=0.05)

            # 5) 同一对象坐标漂移 > 1.0m 时，兜底 finish_task 必须拒绝 (allowed=False) 并回显漂移告警
            daemon.memory.graph.objects[n3.object_id].world_center_xyz = (3.5, 0.0, 0.8)
            fin_drift = handlers["finish_task"](
                ToolCall("f_drift", "finish_task", {"object_id": n3.object_id, "target_label": "refrigerator"})
            )
            self.assertFalse(fin_drift.payload["allowed"])
            self.assertEqual(fin_drift.payload["reason"], "target_id_reassigned_or_drifted")
            self.assertEqual(fin_drift.payload["resolved_object_id"], n3.object_id)
            self.assertTrue(fin_drift.payload["id_reassigned_warning"])
            self.assertGreater(float(fin_drift.payload["coordinate_drift_m"]), 1.0)

            # 6) 未知 ID、前沿 F1（无持久 object_id）与冲突 ID（object_id vs target_id）均必须在兜底 finish_task 被拒绝
            fin_unknown = handlers["finish_task"](
                ToolCall("f_unk", "finish_task", {"object_id": "obj_missing_999"})
            )
            self.assertFalse(fin_unknown.payload["allowed"])
            self.assertEqual(fin_unknown.payload["reason"], "unresolved_target_identifier")

            orig_cands = daemon.current_candidates
            daemon.current_candidates = lambda target: [
                *orig_cands(target),
                {"id": "F1", "kind": "frontier", "xy": [1.0, 1.0], "z": 0.0, "dist_m": 1.4},
            ]
            fin_frontier = handlers["finish_task"](
                ToolCall("f_front", "finish_task", {"target_id": "F1"})
            )
            daemon.current_candidates = orig_cands
            self.assertFalse(fin_frontier.payload["allowed"])
            self.assertEqual(fin_frontier.payload["reason"], "unresolved_target_identifier")

            fin_conflict = handlers["finish_task"](
                ToolCall("f_conf", "finish_task", {"object_id": n1.object_id, "target_id": n2.object_id})
            )
            self.assertFalse(fin_conflict.payload["allowed"])
            self.assertEqual(fin_conflict.payload["reason"], "conflicting_target_identifiers")

            # 7) 有效且未漂移的持久 object_id 可正常通过兜底 finish_task
            fin_ok = handlers["finish_task"](
                ToolCall("f_ok", "finish_task", {"target_object_id": n2.object_id, "target_label": "refrigerator"})
            )
            self.assertTrue(fin_ok.payload["allowed"])
            self.assertEqual(fin_ok.payload["resolved_object_id"], n2.object_id)

    def test_strict_viewpoint_rerank_matches_only_by_persistent_object_id(self) -> None:
        """验证精停重排时若有持久 object_id，仅按 object_id 匹配，绝不因槽号碰撞走向另一实例。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            daemon.approach_profile = "strict_viewpoint"
            n_a = daemon.memory.add_object(
                "obj_a", "chair", "kf_0001", [2.5, 0.0, 0.5], producer="sam3_depth_grounded"
            )
            n_b = daemon.memory.add_object(
                "obj_b", "chair", "kf_0001", [1.0, 2.0, 0.5], producer="sam3_depth_grounded"
            )
            # 模拟初始候选里 M1=obj_a，而精停 memory_goal_candidates 重排后 M1=obj_b、M2=obj_a
            daemon.current_candidates = lambda target: [
                {
                    "id": "M1",
                    "kind": "memory_target",
                    "xy": [2.0, 0.0],
                    "z": 0.0,
                    "dist_m": 2.5,
                    "label": "chair",
                    "object_id": n_a.object_id,
                }
            ]
            daemon.memory.memory_goal_candidates = lambda *a, **kw: [
                {
                    "id": "M1",
                    "kind": "memory_target",
                    "xy": [0.85, 2.0],
                    "z": 0.0,
                    "dist_m": 2.2,
                    "label": "chair",
                    "object_id": n_b.object_id,
                },
                {
                    "id": "M2",
                    "kind": "memory_target",
                    "xy": [2.12, 0.0],
                    "z": 0.0,
                    "dist_m": 2.5,
                    "label": "chair",
                    "object_id": n_a.object_id,
                },
            ]
            captured: list[list[float]] = []
            tools = build_agent_tools(
                daemon=daemon,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: captured.append([float(v) for v in g]) or {"status": "completed", "reason": "waypoint_reached", "traveled_m": 0.5, "primitives": 2},
                step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c, "traveled_m": 0.0},
                approach_profile="strict_viewpoint",
            )
            nav_fn = {sp.name: fn for sp, fn in tools}["navigate_to"]
            res = nav_fn(ToolCall("n_strict", "navigate_to", {"object_id": n_a.object_id}))
            self.assertFalse(res.is_error)
            self.assertEqual(res.payload["resolved_object_id"], n_a.object_id)
            # 必须走向 obj_a 的精停坐标 [2.12, 0.0]，而非槽号同为 M1 的 obj_b [0.85, 2.0]
            self.assertAlmostEqual(captured[-1][0], 2.12, delta=0.02)
            self.assertAlmostEqual(captured[-1][1], 0.0, delta=0.02)

    def test_update_belief_explicit_status_reassigned_abort_and_producer_whitelist(self) -> None:
        """验证 update_belief 显式 status、旧槽重排拒绝误改 B、白名单来源与禁自写 confirmed。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            daemon.memory.graph.add_keyframe("kf_old", np.eye(4, dtype=np.float64), rgb_path=str(Path(td) / "old.png"))
            obs_node = daemon.memory.add_object(
                "obj_chair_sensor",
                "chair",
                "kf_old",
                [1.5, 0.0, 0.5],
                producer="sam3_depth_grounded",
                range_source="vision_mask_depth_backproj",
            )
            unver_node = daemon.memory.add_object(
                "obj_chair_guess",
                "chair",
                "kf_old",
                [4.0, 0.0, 0.5],
                producer="opencode_vlm_unverified",
                range_source="vlm_unverified_guess",
            )
            # agent_relabeled 与缺失单帧 producer 字段（长度<3）的对象必须按未验证处理
            relabel_node = daemon.memory.add_object(
                "obj_chair_relabeled",
                "chair",
                "kf_0001",
                [2.5, 0.0, 0.5],
                producer="agent_relabeled",
            )
            missing_prod_node = daemon.memory.add_object(
                "obj_chair_noprod",
                "chair",
                "kf_0001",
                [3.0, 0.0, 0.5],
                producer="sam3_depth_grounded",
            )
            daemon.memory._object_meta[missing_prod_node.object_id].keyframe_verified_obs = {
                "kf_0001": ("chair", (3.0, 0.0, 0.5))  # type: ignore[dict-item]
            }

            # SAM3 模式下 vlm_depth_grounded 与自定义任意后缀均不得视为传感器已验证（对齐 verifiers.py）
            vlm_node = daemon.memory.add_object(
                "obj_chair_vlm",
                "chair",
                "kf_0001",
                [3.2, 0.0, 0.5],
                producer="vlm_depth_grounded",
            )
            custom_suf_node = daemon.memory.add_object(
                "obj_chair_custom",
                "chair",
                "kf_0001",
                [3.5, 0.0, 0.5],
                producer="spoofed_custom_depth_grounded",
            )

            bundle = self._build_tools(daemon, target="chair")
            specs = bundle["specs"]
            handlers = bundle["handlers"]

            # 0) Schema 词表统一为 tentative/candidate/refuted，省略 status 或外部传 confirmed 必须报错
            self.assertEqual(
                specs["update_belief"].parameters["properties"]["status"]["enum"],
                ["tentative", "candidate", "refuted"],
            )
            no_status = handlers["update_belief"](
                ToolCall("ub_missing", "update_belief", {"object_id": obs_node.object_id})
            )
            self.assertTrue(no_status.is_error)
            self.assertEqual(no_status.payload["error"], "missing_or_invalid_status")

            direct_conf = handlers["update_belief"](
                ToolCall("ub_conf_direct", "update_belief", {"object_id": obs_node.object_id, "status": "confirmed"})
            )
            self.assertTrue(direct_conf.is_error)
            self.assertEqual(direct_conf.payload["error"], "invalid_belief_status")

            # 1) 对未验证/agent_relabeled/缺失单帧来源/SAM3下vlm_depth_grounded/任意后缀/kf:* 候选执行 refute 全部拦截
            for bad_oid in (
                unver_node.object_id,
                relabel_node.object_id,
                missing_prod_node.object_id,
                vlm_node.object_id,
                custom_suf_node.object_id,
                "kf:kf_old",
            ):
                blk = handlers["update_belief"](
                    ToolCall(f"ub_blk_{bad_oid}", "update_belief", {"object_id": bad_oid, "status": "refuted"})
                )
                self.assertFalse(blk.is_error)
                self.assertFalse(blk.payload["ok"])
                self.assertEqual(blk.payload["status"], "refute_blocked_unverified")
            self.assertEqual(daemon.total_refutations, 0)

            # 2) 外部传 confirmed（无论是否携带 new_label）一律报错拒绝，与 schema 100% 对齐
            for bad_oid in (obs_node.object_id, unver_node.object_id, relabel_node.object_id, "kf:kf_old"):
                blk_conf = handlers["update_belief"](
                    ToolCall(
                        f"ub_conf_{bad_oid}",
                        "update_belief",
                        {"object_id": bad_oid, "status": "confirmed", "new_label": "armchair"},
                    )
                )
                self.assertTrue(blk_conf.is_error)
                self.assertFalse(blk_conf.payload["ok"])
                self.assertEqual(blk_conf.payload["error"], "invalid_belief_status")

            # 2b) 当前帧实测为 chair 的对象重标为 microwave 后，帧内三元组仍为 chair，不得报 current_frame_verified；
            #     且模拟写入期间并发新增传感器帧观测时，不得覆盖/丢失新帧记录！
            cur_chair = daemon.memory.add_object(
                "obj_cur_chair",
                "chair",
                "kf_0001",
                [1.8, 0.0, 0.5],
                producer="sam3_depth_grounded",
            )
            daemon.memory.graph.add_keyframe("kf_conc", np.eye(4, dtype=np.float64), rgb_path=str(Path(td) / "conc.png"))
            orig_update = daemon.memory.update_object_belief

            def _update_with_concurrent_ingest(*a, **kw):
                res_u = orig_update(*a, **kw)
                # 模拟并发新帧传感器观测在信念写回后立即落入 keyframe_verified_obs
                daemon.memory._object_meta[cur_chair.object_id].keyframe_verified_obs["kf_conc"] = (
                    "chair",
                    (1.82, 0.01, 0.5),
                    "sam3_depth_grounded",
                )
                return res_u

            daemon.memory.update_object_belief = _update_with_concurrent_ingest  # type: ignore[method-assign]
            try:
                relabel_cur = handlers["update_belief"](
                    ToolCall(
                        "ub_relabel_cur",
                        "update_belief",
                        {"object_id": cur_chair.object_id, "status": "candidate", "new_label": "microwave"},
                    )
                )
            finally:
                daemon.memory.update_object_belief = orig_update  # type: ignore[method-assign]
            self.assertTrue(relabel_cur.payload["ok"])
            self.assertEqual(relabel_cur.payload["requested_status"], "candidate")
            self.assertEqual(relabel_cur.payload["epistemic_status"], "tentative")
            self.assertFalse(relabel_cur.payload["current_frame_sensor_verified"])
            self.assertEqual(relabel_cur.payload["verification_state"], "agent_relabeled_unverified")
            # 验证并发入库的新帧传感器三元组完整保留（键值全匹配）
            self.assertEqual(
                daemon.memory._object_meta[cur_chair.object_id].keyframe_verified_obs["kf_conc"],
                ("chair", (1.82, 0.01, 0.5), "sam3_depth_grounded"),
            )
            self.assertEqual(
                daemon.memory._object_meta[cur_chair.object_id].keyframe_verified_obs["kf_0001"][:1],
                ("chair",),
            )

            # 3) 先发布 M1，随后插入更近的 obj_chair_new 使 M1 重排为 B；
            #    验证批级冻结与通用 default_after_tool_hook(6000) 交付边界提取绑定：
            #    (a) 若同批先调 query_world 再调 update_belief(M1, refuted)，批级冻结必须拦住误改 B；
            #    (b) 若大回执被 6KB 通用 hook 裁成 preview（候选未进入模型上下文），旧 M1 绑定不得被覆写！
            from embodied_navigation.agent.tools.embodied_tools.navigation import (
                abort_candidate_rank_snapshot,
                commit_candidate_rank_snapshot,
                freeze_candidate_rank_snapshot,
            )

            qw_bind = handlers["query_world"](ToolCall("qw_bind", "query_world", {"query": "chair"}))
            prev_m1_oid = qw_bind.payload["candidates"][0]["object_id"]
            new_node = daemon.memory.add_object(
                "obj_chair_new",
                "chair",
                "kf_0001",
                [0.8, 0.0, 0.5],
                producer="sam3_depth_grounded",
            )
            self.assertNotEqual(prev_m1_oid, new_node.object_id)

            # 场景 (b)：超大工具回执被真实 default_after_tool_hook(6000) 裁成 preview，交付边界提交不得覆写旧 M1
            hook_6k = default_after_tool_hook(max_payload_chars=6000)
            freeze_candidate_rank_snapshot(daemon)
            nav_oversized = handlers["navigate_to"](
                ToolCall("n_big", "navigate_to", {"object_id": new_node.object_id})
            )
            nav_oversized.payload["giant_padding"] = "z" * 7000
            delivered_preview = hook_6k(ToolCall("n_big", "navigate_to", {}), nav_oversized)
            self.assertTrue(delivered_preview.payload.get("truncated"))
            self.assertIn("preview", delivered_preview.payload)
            commit_candidate_rank_snapshot(daemon, delivered_results=[delivered_preview])
            # 因候选被 6KB preview 裁掉，旧 M1 绑定仍必须保持 prev_m1_oid
            self.assertEqual(daemon._emitted_rank_bindings["M1"]["object_id"], prev_m1_oid)

            # 场景 (a)：同批 query_world -> update_belief(M1, refuted)，批末以真实可见回执提交
            freeze_candidate_rank_snapshot(daemon)
            qw_batch = handlers["query_world"](ToolCall("qw_same_batch", "query_world", {"query": "chair"}))
            rej_swap = handlers["update_belief"](
                ToolCall("ub_swap", "update_belief", {"object_id": "M1", "status": "refuted"})
            )
            delivered_batch = [
                hook_6k(ToolCall("qw_same_batch", "query_world", {"query": "chair"}), qw_batch),
                hook_6k(ToolCall("ub_swap", "update_belief", {"object_id": "M1", "status": "refuted"}), rej_swap),
            ]
            commit_candidate_rank_snapshot(daemon, delivered_results=delivered_batch)
            self.assertFalse(rej_swap.payload["ok"])
            self.assertFalse(rej_swap.payload["updated"])
            self.assertEqual(rej_swap.payload["status"], "rejected_id_reassigned_or_drifted")
            self.assertTrue(rej_swap.payload["id_reassigned_warning"])
            self.assertEqual(rej_swap.payload["reassigned_from_object_id"], prev_m1_oid)
            self.assertEqual(daemon.memory._object_meta[new_node.object_id].epistemic_status, "tentative")
            self.assertEqual(daemon.total_refutations, 0)
            # 批末交付边界提交后，下一轮可见绑定已刷新为新 M1=obj_chair_new
            self.assertEqual(daemon._emitted_rank_bindings["M1"]["object_id"], new_node.object_id)

            # 异常中止 abort_candidate_rank_snapshot 不得污染旧绑定
            freeze_candidate_rank_snapshot(daemon)
            abort_candidate_rank_snapshot(daemon)
            self.assertIsNone(daemon._frozen_rank_bindings)
            self.assertEqual(daemon._emitted_rank_bindings["M1"]["object_id"], new_node.object_id)

            # 4) 用明确的持久 object_id 可正常 refute 已由传感器观测的对象
            ref_ok = handlers["update_belief"](
                ToolCall("ub_ref_ok", "update_belief", {"object_id": obs_node.object_id, "status": "refuted", "note": "wrong instance"})
            )
            self.assertTrue(ref_ok.payload["ok"])
            self.assertEqual(ref_ok.payload["resolved_object_id"], obs_node.object_id)
            self.assertEqual(daemon.total_refutations, 1)

    def test_maneuver_rejects_non_positive_steps_and_annotates_turn_in_place(self) -> None:
        """验证 maneuver 拦截 steps<=0，且明确标注 left/right 为 turn_in_place 而非横移。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            prim_calls: list[tuple[str, int]] = []

            def _step_prims(act: str, steps: int):
                prim_calls.append((act, steps))
                return {
                    "status": "completed",
                    "action": act,
                    "primitives": steps,
                    "traveled_m": 0.0 if "turn" in act else round(0.25 * steps, 2),
                }

            bundle = self._build_tools(daemon, step_primitives_fn=_step_prims, turn_step_deg=30.0)
            specs = bundle["specs"]
            handlers = bundle["handlers"]

            # Schema 明确说明原地转向与非正步数拒绝
            self.assertIn("TURN IN PLACE", specs["maneuver"].description)
            self.assertIn("turn_left", specs["maneuver"].parameters["properties"]["motion"]["enum"])

            # 负步数、零步数、超上限与字符串类型必须严格拦截，绝不执行前进动作
            for bad_steps in (-3, 0, -1):
                res = handlers["maneuver"](
                    ToolCall(f"m_bad_{bad_steps}", "maneuver", {"motion": "forward", "steps": bad_steps})
                )
                self.assertTrue(res.is_error)
                self.assertFalse(res.payload["ok"])
                self.assertEqual(res.payload["error"], "invalid_steps_must_be_positive")
            res_over = handlers["maneuver"](
                ToolCall("m_over", "maneuver", {"motion": "forward", "steps": 17})
            )
            self.assertTrue(res_over.is_error)
            self.assertEqual(res_over.payload["error"], "invalid_steps_exceeds_maximum")
            res_str = handlers["maneuver"](
                ToolCall("m_str", "maneuver", {"motion": "forward", "steps": "2"})
            )
            self.assertTrue(res_str.is_error)
            self.assertEqual(res_str.payload["error"], "invalid_or_missing_steps")
            self.assertEqual(prim_calls, [])

            # 底层步进失败且缺少 primitives 时，不覆写 ok=True 且 executed_steps/executed_angle_deg 标 None
            bundle_fail = self._build_tools(
                daemon,
                step_primitives_fn=lambda a, c: {"status": "failed", "reason": "primitive_budget_exhausted", "traveled_m": 0.0},
            )
            fail_res = bundle_fail["handlers"]["maneuver"](
                ToolCall("m_fail", "maneuver", {"motion": "left", "steps": 2})
            )
            self.assertFalse(fail_res.payload["ok"])
            self.assertEqual(fail_res.payload["status"], "failed")
            self.assertIsNone(fail_res.payload["executed_steps"])
            self.assertIsNone(fail_res.payload["executed_angle_deg"])

            # left/right 回执必须标明 turn_in_place、executed_angle_deg 与 traveled_m=0
            turn_res = handlers["maneuver"](ToolCall("m_turn", "maneuver", {"motion": "left", "steps": 2}))
            self.assertFalse(turn_res.is_error)
            self.assertEqual(turn_res.payload["motion_type"], "turn_in_place")
            self.assertEqual(turn_res.payload["executed_angle_deg"], 60.0)
            self.assertEqual(turn_res.payload["traveled_m"], 0.0)
            self.assertIn("turn_in_place", turn_res.payload["motion_note"])

            # forward 回执标明 translate_forward 与位移
            fwd_res = handlers["maneuver"](ToolCall("m_fwd", "maneuver", {"motion": "forward", "steps": 3}))
            self.assertFalse(fwd_res.is_error)
            self.assertEqual(fwd_res.payload["motion_type"], "translate_forward")
            self.assertEqual(fwd_res.payload["executed_angle_deg"], 0.0)
            self.assertAlmostEqual(fwd_res.payload["traveled_m"], 0.75, places=2)

    def test_navigate_to_rejects_2d_xyz_with_clear_error(self) -> None:
        """验证 navigate_to 严格拦截 2D xyz 列表并返回格式提示。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            bundle = self._build_tools(daemon)
            handlers = bundle["handlers"]

            res_2d = handlers["navigate_to"](ToolCall("n_2d", "navigate_to", {"xyz": [1.2, -0.5]}))
            self.assertTrue(res_2d.is_error)
            self.assertFalse(res_2d.payload["ok"])
            self.assertEqual(res_2d.payload["error"], "invalid_xyz_dimension")
            self.assertEqual(res_2d.payload["received_length"], 2)
            self.assertIn("[x, y, z]", res_2d.payload["expected_format"])

            res_nan = handlers["navigate_to"](ToolCall("n_nan", "navigate_to", {"xyz": [1.0, float("nan"), 0.0]}))
            self.assertTrue(res_nan.is_error)
            self.assertEqual(res_nan.payload["error"], "invalid_xyz_values")

            # 字符串列表 ["1", "2", "3"] 必须按 JSON 类型拒绝，不可隐式转型
            res_str = handlers["navigate_to"](ToolCall("n_str", "navigate_to", {"xyz": ["1", "2", "3"]}))
            self.assertTrue(res_str.is_error)
            self.assertEqual(res_str.payload["error"], "invalid_xyz_values")

    def test_scan_surroundings_exposes_requested_and_executed_angle_quantization(self) -> None:
        """验证 scan_surroundings 显式透出 requested_angle_deg、executed_angle_deg 与 yaw_deg。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            daemon.yaw_rad = math.radians(60.0)
            bundle = self._build_tools(daemon, turn_step_deg=30.0)
            handlers = bundle["handlers"]

            # 请求 75° 被量化为 2 步 = 60°
            res_q = handlers["scan_surroundings"](
                ToolCall("sc_q", "scan_surroundings", {"direction": "left", "angle_deg": 75})
            )
            self.assertEqual(res_q.payload["requested_angle_deg"], 75.0)
            self.assertEqual(res_q.payload["executed_angle_deg"], 60.0)
            self.assertEqual(res_q.payload["yaw_deg"], 60.0)
            self.assertTrue(res_q.payload["angle_quantized"])
            self.assertIn("angle_quantization_note", res_q.payload)

            # 请求 60° 无需量化
            res_exact = handlers["scan_surroundings"](
                ToolCall("sc_ex", "scan_surroundings", {"direction": "right", "angle_deg": 60})
            )
            self.assertEqual(res_exact.payload["requested_angle_deg"], 60.0)
            self.assertEqual(res_exact.payload["executed_angle_deg"], 60.0)
            self.assertFalse(res_exact.payload["angle_quantized"])
            self.assertNotIn("angle_quantization_note", res_exact.payload)

    def test_partial_progress_split_from_completed_in_stepper_and_navigate_to(self) -> None:
        """验证 partial_progress 与 partial_stair_progress 不再误标为到达，返回 reached_goal=False。"""
        # 1) EpisodeStepper.step_goal 走满步数但仍有 2.2m 残距 -> partial_progress
        state = SimpleNamespace(position=np.zeros(3, dtype=np.float64), rotation=np.array([1, 0, 0, 0]))
        agent = mock.Mock()
        agent.get_state.return_value = state
        sim = mock.Mock(agents=[agent])
        sim.pathfinder.snap_point.side_effect = lambda xyz: np.asarray(xyz, dtype=np.float32)
        sim.pathfinder.is_navigable.return_value = True
        sim.pathfinder.find_path.side_effect = (
            lambda q: setattr(q, "geodesic_distance", 2.2) or True
        )

        def _step_forward(act: str) -> None:
            del act
            state.position = state.position + np.array([0.25, 0.0, 0.0], dtype=np.float64)

        sim.step.side_effect = _step_forward
        daemon_mock = mock.Mock()
        daemon_mock.agent_pose.side_effect = lambda: (
            list(hab_to_mem(state.position)),
            0.0,
            state.position.copy(),
        )
        active_state = dict(
            max_prim_budget=4,
            primitives_used=0,
            traveled_m=0.0,
            min_gt_geo_m=float("inf"),
            min_gt_euc_m=float("inf"),
            reached_by_radius=empty_radius_flags(),
            gt_list=[],
            stop_radius_m=1.0,
        )
        stepper = EpisodeStepper(
            sim=sim,
            daemon=daemon_mock,
            seed=1,
            approach_profile="standard",
            active_state=active_state,
            on_sim_fn=lambda s, fn: fn(s),
            eval_gt_proximity_fn=lambda *a: (2.0, 2.0, False, None, empty_radius_flags()),
        )
        hab = mock.Mock()
        hab.ShortestPath = SimpleNamespace
        hab.GreedyGeodesicFollower.return_value.next_action_along.return_value = "move_forward"
        with mock.patch.dict(sys.modules, {"habitat_sim": hab}):
            partial_res = stepper.step_goal([3.2, 0.0, 0.0])

        self.assertEqual(partial_res["status"], "partial_progress")
        self.assertEqual(partial_res["reason"], "partial_progress")
        self.assertFalse(partial_res["reached_goal"])
        self.assertEqual(partial_res["outcome"], "partial_progress")
        self.assertEqual(partial_res["navigation_outcome"], "partial_progress")
        self.assertAlmostEqual(partial_res["waypoint_residual_m"], 2.2, places=2)
        self.assertEqual(partial_res["requested_goal_xyz"], [3.2, 0.0, 0.0])
        self.assertIsNotNone(partial_res["snapped_goal_xyz"])
        self.assertIn("warning", partial_res)

        # 2) EpisodeStepper.step_stairs 仅走半截楼梯（dz=0.6m < 1.2m）-> partial_stair_progress
        state.position = np.zeros(3, dtype=np.float64)
        active_state["max_prim_budget"] = 10
        active_state["primitives_used"] = 4
        sim.pathfinder.get_random_navigable_point.return_value = np.array([1.0, 2.0, 0.0], dtype=np.float32)

        def _step_stair(act: str) -> None:
            del act
            state.position = state.position + np.array([0.1, 0.1, 0.0], dtype=np.float64)

        sim.step.side_effect = _step_stair
        with mock.patch.dict(sys.modules, {"habitat_sim": hab}):
            stair_partial = stepper.step_stairs("up")
        self.assertEqual(stair_partial["status"], "partial_progress")
        self.assertEqual(stair_partial["reason"], "partial_stair_progress")
        self.assertFalse(stair_partial["reached_goal"])
        self.assertFalse(stair_partial["floor_transition_progressed"])
        self.assertEqual(stair_partial["outcome"], "partial_stair_progress")
        self.assertIn("warning", stair_partial)

        # 2b) 长楼梯中段（directed_dz=1.5m >= 1.2m，但距平台仍有 2.2m 残距与高度差）绝不能误报 reached_goal=True
        state.position = np.zeros(3, dtype=np.float64)
        active_state["max_prim_budget"] = 14
        active_state["primitives_used"] = 10
        sim.pathfinder.get_random_navigable_point.return_value = np.array([2.5, 2.5, 0.0], dtype=np.float32)

        def _step_mid_long_stair(act: str) -> None:
            del act
            state.position = np.array([0.5, 1.5, 0.0], dtype=np.float64)

        sim.step.side_effect = _step_mid_long_stair
        with mock.patch.dict(sys.modules, {"habitat_sim": hab}):
            mid_stair = stepper.step_stairs("up")
        self.assertEqual(mid_stair["status"], "partial_progress")
        self.assertTrue(mid_stair["floor_transition_progressed"])
        self.assertFalse(mid_stair["reached_goal"])
        self.assertEqual(mid_stair["outcome"], "partial_stair_progress")

        # 2b2) 隔墙无穷测地距（水平直线仅 0.5m）与未舍入 0.7504m 均严禁误报 reached_goal=True
        state.position = np.zeros(3, dtype=np.float64)
        active_state["max_prim_budget"] = 24
        active_state["primitives_used"] = 14
        sim.pathfinder.get_random_navigable_point.return_value = np.array([0.5, 1.6, 0.0], dtype=np.float32)

        def _step_near_wall_landing(act: str) -> None:
            del act
            state.position = np.array([0.0, 1.5, 0.0], dtype=np.float64)

        sim.step.side_effect = _step_near_wall_landing
        # 找平台时先返回有限测地距 2.0，步进结束算残差时返回无穷大（模拟隔墙断路）
        call_idx = {"n": 0}

        def _find_path_inf_after(q):
            call_idx["n"] += 1
            q.geodesic_distance = 2.0 if call_idx["n"] <= 180 else float("inf")
            return True

        sim.pathfinder.find_path.side_effect = _find_path_inf_after
        with mock.patch.dict(sys.modules, {"habitat_sim": hab}):
            inf_stair = stepper.step_stairs("up")
        self.assertEqual(inf_stair["status"], "partial_progress")
        self.assertFalse(inf_stair["reached_goal"])
        self.assertIsNone(inf_stair["remaining_geodesic_m"])

        # 未舍入 0.7504m > 0.75m 严格不通过
        state.position = np.zeros(3, dtype=np.float64)
        active_state["max_prim_budget"] = 34
        active_state["primitives_used"] = 24
        call_idx2 = {"n": 0}

        def _find_path_07504(q):
            call_idx2["n"] += 1
            q.geodesic_distance = 2.0 if call_idx2["n"] <= 180 else 0.7504
            return True

        sim.pathfinder.find_path.side_effect = _find_path_07504
        with mock.patch.dict(sys.modules, {"habitat_sim": hab}):
            edge_stair = stepper.step_stairs("up")
        self.assertEqual(edge_stair["status"], "partial_progress")
        self.assertFalse(edge_stair["reached_goal"])

        # 2c) step_prims 剩余预算不足导致部分执行时，必须返回 status="partial_progress" 与 reached_goal=False
        active_state["max_prim_budget"] = 36
        active_state["primitives_used"] = 34
        sim.step.side_effect = lambda act: None
        partial_prims = stepper.step_prims("move_forward", 4)
        self.assertEqual(partial_prims["status"], "partial_progress")
        self.assertFalse(partial_prims["reached_goal"])
        self.assertEqual(partial_prims["requested_primitives"], 4)
        self.assertEqual(partial_prims["primitives"], 2)

        # 3) handle_navigate_to 对旧格式 partial_progress 回执亦能兜底拆出 reached_goal=False
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            bundle = self._build_tools(
                daemon,
                step_goal_fn=lambda g: {
                    "status": "completed",
                    "reason": "partial_progress",
                    "traveled_m": 1.2,
                    "primitives": 6,
                    "remaining_geodesic_m": 2.2,
                },
            )
            nav_res = bundle["handlers"]["navigate_to"](
                ToolCall("n_part", "navigate_to", {"xyz": [3.0, 0.0, 0.0]})
            )
            self.assertEqual(nav_res.payload["status"], "partial_progress")
            self.assertFalse(nav_res.payload["reached_goal"])
            self.assertEqual(nav_res.payload["outcome"], "partial_progress")
            self.assertAlmostEqual(nav_res.payload["waypoint_residual_m"], 2.2, places=2)
            self.assertIn("warning", nav_res.payload)

    def test_query_pixel_3d_and_goto_pixel_surface_warnings(self) -> None:
        """验证 query_pixel_3d/goto_pixel 回显视图解析字段并对地板、天花板与远墙发告警。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td), depth_val=2.0)
            bundle = self._build_tools(daemon)
            handlers = bundle["handlers"]

            # 1) 图像下方像素命中地板（height < 0.08m）
            res_floor = handlers["query_pixel_3d"](
                ToolCall("qp_fl", "query_pixel_3d", {"pixel_xy": [32, 58], "view": "front"})
            )
            self.assertTrue(res_floor.payload["valid"])
            self.assertEqual(res_floor.payload["requested_view"], "front")
            self.assertEqual(res_floor.payload["resolved_view"], "front")
            self.assertEqual(len(res_floor.payload["resolved_pixel_xy"]), 2)
            self.assertLess(res_floor.payload["hit_height_m"], 0.08)
            self.assertIn("upward_facing_surface", res_floor.payload)
            self.assertIn("surface_warning", res_floor.payload)
            self.assertEqual(res_floor.payload["surface_class"], "floor")

            # 2) 图像上方像素命中天花板（height > 2.2m，深 3.0m 时顶部高度远超 2.2m）
            daemon.sim.depth_arr[:] = 3.0
            res_ceil = handlers["query_pixel_3d"](
                ToolCall("qp_cl", "query_pixel_3d", {"pixel_xy": [32, 2], "view": "front"})
            )
            self.assertTrue(res_ceil.payload["valid"])
            self.assertGreater(res_ceil.payload["hit_height_m"], 2.2)
            self.assertIn("surface_warning", res_ceil.payload)
            self.assertEqual(res_ceil.payload["surface_class"], "ceiling")

            # 3) 过远墙面（depth=6.0m，中线高度 0.88m）触发远墙告警
            daemon.sim.depth_arr[:] = 6.0
            res_wall = handlers["query_pixel_3d"](
                ToolCall("qp_wl", "query_pixel_3d", {"pixel_xy": [32, 32], "view": "front"})
            )
            self.assertTrue(res_wall.payload["valid"])
            self.assertIn("surface_warning", res_wall.payload)
            self.assertEqual(res_wall.payload["surface_class"], "far_wall_or_background")

            # 4) 近处垂直墙面（depth=0.6m）必须发出 near_vertical_wall 表面告警
            daemon.sim.depth_arr[:] = 0.6
            res_near_wall = handlers["query_pixel_3d"](
                ToolCall("qp_nw", "query_pixel_3d", {"pixel_xy": [32, 32], "view": "front"})
            )
            self.assertTrue(res_near_wall.payload["valid"])
            self.assertEqual(res_near_wall.payload["surface_class"], "near_vertical_wall")
            self.assertIn("surface_warning", res_near_wall.payload)

            # 5) 中距垂直平面（depth=1.5m，中线高度 0.88m）区分几何属性与未知语义，不误报地板/天花板/远墙
            daemon.sim.depth_arr[:] = 1.5
            res_obj = handlers["query_pixel_3d"](
                ToolCall("qp_ok", "query_pixel_3d", {"pixel_xy": [32, 32], "view": "front"})
            )
            self.assertTrue(res_obj.payload["valid"])
            self.assertNotIn("surface_warning", res_obj.payload)
            self.assertEqual(res_obj.payload["surface_class"], "vertical_surface")
            self.assertIn("surface_geometry_note", res_obj.payload)

            # 6) goto_pixel 命中地板时同样透出 requested_view/resolved_view/hit_height_m/surface_warning
            daemon.sim.depth_arr[:] = 2.0
            goto_fl = handlers["goto_pixel"](
                ToolCall("gp_fl", "goto_pixel", {"pixel_xy": [32, 58], "view": "front"})
            )
            self.assertEqual(goto_fl.payload["requested_view"], "front")
            self.assertEqual(goto_fl.payload["resolved_view"], "front")
            self.assertLess(goto_fl.payload["hit_height_m"], 0.08)
            self.assertIn("surface_warning", goto_fl.payload)

    def test_query_world_compact_topk_anti_silent_truncation_and_distance_fields(self) -> None:
        """验证 query_world 返回精炼 Top-K、防静默截断提醒，且不被 6KB after_tool_hook 盲截断。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = _ContractFakeDaemon(Path(td))
            for idx in range(1, 13):
                daemon.memory.add_object(
                    f"obj_item_{idx:02d}",
                    "chair" if idx <= 8 else "lamp",
                    "kf_0001",
                    [1.0 + 0.5 * idx, 0.2, 0.5],
                    local_extent_xyz=(0.6, 0.6, 0.9),
                    producer="sam3_depth_grounded",
                    description=f"wooden chair number {idx} with detailed cushion " * 3,
                )
            # 构造 10 个包含长描述的区域，验证紧凑化后不再撑爆 6KB 载荷上限
            for r_idx in range(1, 11):
                rid = f"R{r_idx}"
                long_desc = "long scene description text " * 25
                obj_list = [f"chair_{k}" for k in range(15)]
                centroid = (float(r_idx), 0.0, 0.0)
                reg = daemon.region_memory.regions.setdefault(
                    rid,
                    type(
                        "_RegStub",
                        (),
                        {
                            "region_id": rid,
                            "primary_label": f"room_{r_idx}",
                            "status": "glimpsed",
                            "coverage_status": "glimpsed",
                            "detailed_description": long_desc,
                            "objects": obj_list,
                            "centroid_xyz": centroid,
                            "unexplored_exits_count": 1,
                            "to_dict": lambda self, _rid=rid, _i=r_idx, _objs=obj_list, _desc=long_desc: {
                                "region_id": _rid,
                                "primary_label": f"room_{_i}",
                                "coverage_status": "glimpsed",
                                "centroid_xyz": [float(_i), 0.0, 0.0],
                                "connected_regions": [f"R{_i + k}" for k in range(1, 7)],
                                "objects": list(_objs),
                                "detailed_description": _desc,
                                "texture_keyframe_ids": [f"kf_{k:04d}" for k in range(8)],
                                "unexplored_exits_count": 1,
                            },
                        },
                    )(),
                )
                del reg

            bundle = self._build_tools(daemon, target="chair")
            qw_res = bundle["handlers"]["query_world"](
                ToolCall("qw_trunc", "query_world", {"query": "chair"})
            )
            payload = qw_res.payload
            self.assertEqual(payload["total_objects"], 12)
            self.assertEqual(payload["returned_objects"], 5)
            self.assertTrue(payload["truncated"])
            self.assertIn(
                "记忆被截断，仅展示前 K 项，切勿视为记忆中不存在该物体，请用关键词重试",
                payload["truncation_warning"],
            )
            self.assertEqual(len(payload["objects_summary"]), 5)
            first_sum = payload["objects_summary"][0]
            for req_key in (
                "object_id",
                "candidate_rank",
                "label",
                "score",
                "dist",
                "anchor_distance_m",
                "candidate_surface_distance_m",
                "verification_state",
            ):
                self.assertIn(req_key, first_sum)
            self.assertEqual(first_sum["verification_state"], "current_frame_verified")

            # 验证 connected_regions 拓扑连通字段保留且截断可识别（6 条截为 4 条并标总数）
            self.assertEqual(len(payload["global_regions"][0]["connected_regions"]), 4)
            self.assertEqual(payload["global_regions"][0]["connected_regions_total"], 6)
            self.assertTrue(payload["global_regions"][0]["connected_regions_truncated"])

            # 经 default_after_tool_hook(6000) 过滤后仍保留完整结构，绝不被替换为 raw preview 截断块
            hook = default_after_tool_hook(max_payload_chars=6000)
            after = hook(ToolCall("qw_trunc", "query_world", {"query": "chair"}), qw_res)
            self.assertNotIn("preview", after.payload)
            self.assertIn("objects_summary", after.payload)
            encoded_after = json.dumps(after.payload, ensure_ascii=False, separators=(",", ":"))
            self.assertLessEqual(len(encoded_after), 5800)
            self.assertLessEqual(len(encoded_after.encode("utf-8")), 5800)

            # 2) 超长 7000 字符 query + top_k=10 + 超大字典 map_digest：实时与历史前缀均严格 <= 5800 字节
            #    且若候选被裁剪清空，绝不覆盖此前已登记的旧槽位绑定
            daemon._emitted_rank_bindings["M1"] = {"object_id": "obj_preserved", "world_xyz": [1.0, 0.0, 0.5]}
            huge_q = "chair " * 1200
            with mock.patch(
                "embodied_navigation.agent.tools.embodied_tools.memory_vision.build_compact_map_digest",
                return_value={"map_rev": 9, "giant_blob": "x" * 7000},
            ):
                qw_huge = bundle["handlers"]["query_world"](
                    ToolCall("qw_huge", "query_world", {"query": huge_q, "top_k": 10})
                )
            after_huge = hook(ToolCall("qw_huge", "query_world", {"query": huge_q, "top_k": 10}), qw_huge)
            self.assertNotIn("preview", after_huge.payload)
            self.assertTrue(after_huge.payload["truncated"])
            self.assertEqual(after_huge.payload["returned_objects"], len(after_huge.payload["top_objects"]))
            enc_huge = json.dumps(after_huge.payload, ensure_ascii=False, separators=(",", ":"))
            self.assertLessEqual(len(enc_huge.encode("utf-8")), 5800)
            # 当 candidates 被裁剪清空但 objects_summary 仍向模型展示 M1 时，必须同步提取 objects_summary 绑定；
            # 若两者均为空（未向模型展示任何 M*），则原有已发布绑定必须完好无损
            if not qw_huge.payload["candidates"] and qw_huge.payload["objects_summary"]:
                self.assertEqual(
                    daemon._emitted_rank_bindings["M1"]["object_id"],
                    qw_huge.payload["objects_summary"][0]["object_id"],
                )
            elif not qw_huge.payload["candidates"] and not qw_huge.payload["objects_summary"]:
                self.assertEqual(daemon._emitted_rank_bindings["M1"]["object_id"], "obj_preserved")

            # 模拟历史前缀查询同样超长 query + 10 个对象时也受同一预算保护
            daemon.query_world_memory = lambda q, **kw: {
                "query": q,
                "map_revision": 1,
                "pose_revision": 0,
                "as_of_ns": 100,
                "total_objects": 12,
                "top1_prob": 0.5,
                "confidence_margin": 0.1,
                "needs_l3_verification": False,
                "l3_verify_rgb_paths": [],
                "zone_coverage": [{"zone_id": f"Z{i}", "status": "glimpsed"} for i in range(10)],
                "top_objects": [
                    {
                        "object_id": f"obj_p_{i:02d}",
                        "label": "chair",
                        "keyframe_id": "kf_0001",
                        "world_xyz": [float(i), 0.0, 0.5],
                        "coarse_score": 90.0 - i,
                        "description": "historical prefix long object description " * 5,
                        "distance_m": float(i),
                        "prob": 0.1,
                    }
                    for i in range(10)
                ],
                "top_keyframes": [
                    {"keyframe_id": f"kf_{i}", "pose_xyz": [float(i), 0.0, 0.0], "coarse_score": 50.0, "distance_m": 1.0}
                    for i in range(3)
                ],
            }
            daemon.deferred_scan_keyframes = lambda q, kfs, **kw: ([], [])
            qw_pref = bundle["handlers"]["query_world"](
                ToolCall("qw_pref", "query_world", {"query": huge_q, "top_k": 10, "as_of_ns": 100})
            )
            after_pref = hook(ToolCall("qw_pref", "query_world", {"query": huge_q, "top_k": 10, "as_of_ns": 100}), qw_pref)
            self.assertNotIn("preview", after_pref.payload)
            self.assertTrue(after_pref.payload["truncated"])
            self.assertEqual(after_pref.payload["returned_objects"], len(after_pref.payload["top_objects"]))
            enc_pref = json.dumps(after_pref.payload, ensure_ascii=False, separators=(",", ":"))
            self.assertLessEqual(len(enc_pref.encode("utf-8")), 5800)

            # 3) 超 64 位协议整型拦截，且直接向裁剪函数注入 3000 位超大整型仍满足绝对字节上界 <= 5600
            bad_int = bundle["handlers"]["query_world"](
                ToolCall("qw_big_int", "query_world", {"query": "chair", "as_of_ns": 10**3000})
            )
            self.assertTrue(bad_int.is_error)
            self.assertEqual(bad_int.payload["error"], "invalid_as_of_ns")

            from embodied_navigation.agent.tools.embodied_tools.memory_vision import (
                _trim_query_world_payload_to_budget,
            )

            extreme_payload: dict[str, object] = {
                "query": "chair",
                "map_revision": 1,
                "map_digest": "x" * 1000,
                "id_contract_note": "note",
                "top1_prob": 0.0,
                "confidence_margin": 0.0,
                "needs_l3_verification": False,
                "total_objects": 12,
                "returned_objects": 0,
                "truncated": False,
                "truncation_warning": "",
                "objects_summary": [],
                "top_objects": [],
                "top_keyframes": [],
                "deferred_vision_hits": [],
                "matched_regions": [],
                "global_regions": [],
                "zone_coverage": [],
                "candidates": [],
                "as_of_ns": 10**3000,
                "pose_revision": 10**3000,
            }
            _trim_query_world_payload_to_budget(extreme_payload, total_objects=12, max_budget=5600)
            enc_ext = json.dumps(extreme_payload, ensure_ascii=False, separators=(",", ":"))
            self.assertLessEqual(len(enc_ext.encode("utf-8")), 5600)
            self.assertTrue(extreme_payload["truncated"])

    def test_first_frame_binding_subtask_isolation_and_oriented_surface_distance(self) -> None:
        """验证 current_candidates 无副作用、显式发布登记、跨子任务隔离、缺表面距留 None 及有向包围盒表面距。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=_FakeSim(), output_dir=Path(td), memory_backend="legacy")
            daemon.memory.graph.add_keyframe("kf_0001", np.eye(4, dtype=np.float64), rgb_path=str(Path(td) / "k1.png"))
            # local_extent_xyz 为零（缺表面尺寸）的对象
            n1 = daemon.memory.add_object(
                "obj_lamp_a", "lamp", "kf_0001", [3.0, 0.0, 0.8], producer="sam3_depth_grounded"
            )
            # current_candidates 纯只读，不产生发布副作用
            first_cands = daemon.current_candidates("lamp")
            self.assertEqual(first_cands[0]["id"], "M1")
            self.assertEqual(daemon._emitted_rank_bindings, {})

            # 显式通过 publish_candidates_snapshot（如首帧 init_obs）登记已发布绑定
            daemon.publish_candidates_snapshot(first_cands)
            self.assertEqual(daemon._emitted_rank_bindings["M1"]["object_id"], n1.object_id)

            # 新增更近对象使 M1 重排为 obj_lamp_b，首轮 navigate_to(M1) 即可检出重排告警
            n2 = daemon.memory.add_object(
                "obj_lamp_b", "lamp", "kf_0001", [1.0, 0.0, 0.8], producer="sam3_depth_grounded"
            )
            tools = build_agent_tools(
                daemon=daemon,
                active_target_getter=lambda: "lamp",
                step_goal_fn=lambda g: {"status": "completed", "reason": "waypoint_reached", "traveled_m": 0.5, "primitives": 2},
                step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c, "traveled_m": 0.0},
            )
            nav_fn = {sp.name: fn for sp, fn in tools}["navigate_to"]
            res = nav_fn(ToolCall("n_first_swap", "navigate_to", {"target_id": "M1"}))
            self.assertTrue(res.payload["id_reassigned_warning"])
            self.assertEqual(res.payload["reassigned_from_object_id"], n1.object_id)
            self.assertEqual(res.payload["resolved_object_id"], n2.object_id)
            # 缺足印尺寸时 candidate_surface_distance_m 必须保留 None，不得用 anchor_distance_m 填补
            self.assertIsNotNone(res.payload["anchor_distance_m"])
            self.assertIsNone(res.payload["candidate_surface_distance_m"])

            # 有向二维包围盒距离验证：狭长物体 4.0m x 0.5m 位于 (0, 1.0)，机器人在短轴外 (0, 0) 距边界应为 0.75m 而非 0m
            from embodied_navigation.agent.tools.embodied_tools.navigation import compute_object_distances

            narrow_node = daemon.memory.add_object(
                "obj_sofa_narrow",
                "sofa",
                "kf_0001",
                [0.0, 1.0, 0.4],
                local_extent_xyz=(4.0, 0.5, 0.8),
                producer="sam3_depth_grounded",
            )
            dists_narrow = compute_object_distances(daemon, narrow_node.object_id, [0.0, 0.0, 0.0])
            self.assertAlmostEqual(float(dists_narrow["candidate_surface_distance_m"]), 0.75, delta=0.02)

            # 切换子任务目标时自动清空旧槽位绑定，防止跨子任务误报重排
            daemon.set_active_target("chair")
            self.assertEqual(daemon._emitted_rank_bindings, {})
            self.assertEqual(daemon._emitted_object_coords, {})

    def test_available_candidates_rejection_tracks_aba_rank_swap_and_blocks_wrong_refute(self) -> None:
        """验证导航拒绝回执中的 available_candidates 被送达边界提取，A->B->A 重排时 update_belief(M1, refuted) 绝不误改 A。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=_FakeSim(), output_dir=Path(td), memory_backend="legacy")
            daemon.memory.graph.add_keyframe("kf_0001", np.eye(4, dtype=np.float64), rgb_path=str(Path(td) / "k1.png"))
            daemon.current_kf_id = "kf_0001"
            obj_a = daemon.memory.add_object(
                "obj_chair_a", "chair", "kf_0001", [1.5, 0.0, 0.4], producer="sam3_depth_grounded"
            )
            obj_b = daemon.memory.add_object(
                "obj_chair_b", "chair", "kf_0001", [3.0, 0.0, 0.4], producer="sam3_depth_grounded"
            )
            daemon.memory._object_meta[obj_a.object_id].keyframe_verified_obs["kf_0001"] = (
                "chair",
                (1.5, 0.0, 0.4),
                "sam3_depth_grounded",
            )
            daemon.memory._object_meta[obj_b.object_id].keyframe_verified_obs["kf_0001"] = (
                "chair",
                (3.0, 0.0, 0.4),
                "sam3_depth_grounded",
            )

            tools = {
                sp.name: fn
                for sp, fn in build_agent_tools(
                    daemon=daemon,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed", "reason": "waypoint_reached", "traveled_m": 0.2, "primitives": 1},
                    step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c, "traveled_m": 0.0},
                )
            }

            # 1) 初始已发布绑定为 M1 = obj_chair_a
            cand_a_first = [
                {"id": "M1", "kind": "memory_target", "object_id": obj_a.object_id, "label": "chair", "xy": [1.5, 0.0], "z": 0.4},
                {"id": "M2", "kind": "memory_target", "object_id": obj_b.object_id, "label": "chair", "xy": [3.0, 0.0], "z": 0.4},
            ]
            cand_b_first = [
                {"id": "M1", "kind": "memory_target", "object_id": obj_b.object_id, "label": "chair", "xy": [3.0, 0.0], "z": 0.4},
                {"id": "M2", "kind": "memory_target", "object_id": obj_a.object_id, "label": "chair", "xy": [1.5, 0.0], "z": 0.4},
            ]
            daemon.publish_candidates_snapshot(cand_a_first)
            self.assertEqual(daemon._emitted_rank_bindings["M1"]["object_id"], obj_a.object_id)

            # 2) 导航拒绝回执在 available_candidates 中清晰展示 M1 = obj_chair_b
            daemon.current_candidates = lambda _target=None: list(cand_b_first)  # type: ignore[method-assign]
            daemon.freeze_candidate_rank_snapshot()
            rej_res = tools["navigate_to"](ToolCall("nav_rej", "navigate_to", {"target_id": "UNKNOWN_ID"}))
            self.assertTrue(rej_res.is_error)
            self.assertEqual(rej_res.payload["available_candidates"][0]["object_id"], obj_b.object_id)

            from embodied_navigation.agent.tools.embodied_tools.navigation import (
                extract_visible_rank_bindings_from_tool_result,
            )

            extracted = extract_visible_rank_bindings_from_tool_result(rej_res)
            self.assertTrue(any(r.get("object_id") == obj_b.object_id and r.get("candidate_rank") == "M1" for r in extracted))
            daemon.commit_candidate_rank_snapshot(delivered_results=[rej_res])
            self.assertEqual(daemon._emitted_rank_bindings["M1"]["object_id"], obj_b.object_id)

            # 3) 下一轮实时排序回到 M1 = obj_chair_a（A->B->A），update_belief(M1, refuted) 必须拦截且绝不误改 A
            daemon.current_candidates = lambda _target=None: list(cand_a_first)  # type: ignore[method-assign]
            upd_res = tools["update_belief"](
                ToolCall("upd_aba", "update_belief", {"target_id": "M1", "status": "refuted"})
            )
            self.assertFalse(upd_res.payload["ok"])
            self.assertFalse(upd_res.payload["updated"])
            self.assertEqual(upd_res.payload["status"], "rejected_id_reassigned_or_drifted")
            self.assertTrue(upd_res.payload["id_reassigned_warning"])
            self.assertEqual(upd_res.payload["reassigned_from_object_id"], obj_b.object_id)
            self.assertEqual(upd_res.payload["resolved_object_id"], obj_a.object_id)
            # obj_chair_a 必须完全未被污染
            self.assertNotEqual(daemon.memory._object_meta[obj_a.object_id].epistemic_status, "refuted")
            self.assertFalse(daemon.memory._object_meta[obj_a.object_id].stale)

    def test_bedside_table_frame_label_contradiction_not_current_frame_verified(self) -> None:
        """验证工具验证态与 retrieval/verifiers 共用统一帧内混淆判据：table 节点面对本帧 bedside table 不报 current_frame_verified。"""
        from embodied_navigation.agent.tools.embodied_tools.navigation import get_object_verification_state

        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=_FakeSim(), output_dir=Path(td), memory_backend="legacy")
            daemon.memory.graph.add_keyframe("kf_0001", np.eye(4, dtype=np.float64), rgb_path=str(Path(td) / "k1.png"))
            daemon.memory.graph.add_keyframe("kf_0002", np.eye(4, dtype=np.float64), rgb_path=str(Path(td) / "k2.png"))
            daemon.current_kf_id = "kf_0002"

            tbl = daemon.memory.add_object(
                "obj_tbl_confuse", "table", "kf_0002", [1.0, 0.0, 0.5], producer="sam3_depth_grounded"
            )
            meta = daemon.memory._object_meta[tbl.object_id]
            meta.keyframe_verified_obs = {
                "kf_0002": ("bedside table", (1.0, 0.0, 0.5), "sam3_depth_grounded"),
            }
            # 仅有混淆本帧观测时绝不报 current_frame_verified
            state_only_bedside = get_object_verification_state(daemon, tbl.object_id)
            self.assertNotEqual(state_only_bedside, "current_frame_verified")
            self.assertEqual(state_only_bedside, "agent_relabeled_unverified")

            # 即便历史帧曾观测到 table，本帧为 bedside table 仍不得报 current_frame_verified
            meta.keyframe_verified_obs["kf_0001"] = ("table", (1.0, 0.0, 0.5), "sam3_depth_grounded")
            state_hist_table = get_object_verification_state(daemon, tbl.object_id)
            self.assertNotEqual(state_hist_table, "current_frame_verified")
            self.assertEqual(state_hist_table, "sensor_verified")

            # 合法子类 dining table 命中本帧时正常报告 current_frame_verified
            meta.keyframe_verified_obs["kf_0002"] = ("dining table", (1.0, 0.0, 0.5), "sam3_depth_grounded")
            self.assertEqual(get_object_verification_state(daemon, tbl.object_id), "current_frame_verified")

    def test_causal_ledger_belief_event_dedup_late_demotion_and_world_memory_three_timestamps(self) -> None:
        """验证 CausalMemoryLedger 原子去重信念事件、晚到历史降级不覆写后续 refuted，及真实 query_world_memory 三时点读回。"""
        from embodied_navigation.localization_mapping.semantic_mapping.causal_memory import CausalMemoryLedger

        # 1) 账本原子去重、乱序插入与序列化往返
        ledger = CausalMemoryLedger()
        self.assertTrue(
            ledger.record_belief_event(
                "obj_1", status="confirmed", event_ns=100, event_id="ev_c1", source_revision=1, note="c1"
            )
        )
        # 同 event_id 幂等重放 -> False
        self.assertFalse(
            ledger.record_belief_event(
                "obj_1", status="confirmed", event_ns=100, event_id="ev_c1", source_revision=1, note="c1"
            )
        )
        # 同 (object_id, source_revision, status) 不同 event_id -> 原子去重 False
        self.assertFalse(
            ledger.record_belief_event(
                "obj_1", status="confirmed", event_ns=105, event_id="ev_c1_dup", source_revision=1, note="dup"
            )
        )
        # 同 event_id 冲突载荷 -> ValueError
        with self.assertRaises(ValueError):
            ledger.record_belief_event(
                "obj_1", status="refuted", event_ns=100, event_id="ev_c1", source_revision=1
            )
        # refuted 先入账（t=300），晚到历史降级后入账（t=200）
        self.assertTrue(
            ledger.record_belief_event(
                "obj_1", status="refuted", event_ns=300, event_id="ev_r3", source_revision=3, note="disproven"
            )
        )
        self.assertTrue(
            ledger.record_belief_event(
                "obj_1", status="tentative", event_ns=200, event_id="ev_d2", source_revision=2, note="late demote"
            )
        )
        self.assertEqual(ledger.belief_status_as_of("obj_1", 100), "confirmed")
        self.assertEqual(ledger.belief_status_as_of("obj_1", 200), "tentative")
        self.assertEqual(ledger.belief_status_as_of("obj_1", 300), "refuted")
        self.assertEqual(len(ledger.belief_events_for_object("obj_1")), 3)
        reloaded = CausalMemoryLedger.from_dict(ledger.to_dict())
        self.assertEqual(reloaded.to_dict(), ledger.to_dict())
        self.assertEqual(reloaded.belief_status_as_of("obj_1", 200), "tentative")
        self.assertEqual(reloaded.belief_status_as_of("obj_1", 300), "refuted")

        # 2) 真实 tree_graph HabitatWorldDaemon 三时点 query_world_memory 读回 belief_status
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=_FakeSim(), output_dir=Path(td), memory_backend="tree_graph")
            daemon.ingest_sensor_frame(force_keyframe=True)
            kf_id = daemon.current_kf_id
            assert kf_id is not None
            obj_ref, _ = daemon.memory.add_or_fuse_object(
                label="refrigerator",
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.0, 0.8],
                confidence=0.92,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_ref.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.0, 0.8],
                extent_xyz=[0.6, 0.6, 1.5],
                label="refrigerator",
                confidence=0.92,
            )
            t_obs = max(
                int(lnk.learned_ns)
                for lnk in daemon.causal_ledger._instance_links.values()
                if lnk.instance_id == obj_ref.object_id
            )
            t_conf = t_obs + 10
            t_demote = t_obs + 20
            t_refute = t_obs + 30

            # t_conf 确认
            daemon.memory.update_object_belief(obj_ref.object_id, status="confirmed", note="sub1")
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_ref.object_id,
                    status="confirmed",
                    event_id="ev_sub1_conf",
                    source_revision=1,
                    event_ns=t_conf,
                    note="sub1",
                )
            )
            # 先写 t_refute 的 refuted，再晚到补写 t_demote 的 tentative（并重复重放验证零重复）
            daemon.memory.update_object_belief(obj_ref.object_id, status="refuted", note="disproven")
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_ref.object_id,
                    status="refuted",
                    event_id="ev_sub2_refute",
                    source_revision=3,
                    event_ns=t_refute,
                    note="disproven",
                )
            )
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_ref.object_id,
                    status="tentative",
                    event_id="ev_sub2_demote",
                    source_revision=2,
                    event_ns=t_demote,
                    note="late demote",
                )
            )
            self.assertFalse(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_ref.object_id,
                    status="tentative",
                    event_id="ev_sub2_demote",
                    source_revision=2,
                    event_ns=t_demote,
                    note="late demote",
                )
            )
            self.assertEqual(len(daemon.causal_ledger.belief_events_for_object(obj_ref.object_id)), 3)

            # 真实 query_world_memory 三时点直接读回 belief_status：默认检索 T3 过滤 refuted，按 object_id 入口直读完整三态字面值
            q_conf = daemon.query_world_memory("refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_conf)
            q_demote = daemon.query_world_memory("refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_demote)
            q_refute = daemon.query_world_memory("refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_refute)

            row_conf = next((o for o in q_conf["top_objects"] if o["object_id"] == obj_ref.object_id), None)
            row_demote = next((o for o in q_demote["top_objects"] if o["object_id"] == obj_ref.object_id), None)
            self.assertIsNotNone(row_conf)
            self.assertIsNotNone(row_demote)
            assert row_conf is not None and row_demote is not None
            self.assertEqual(row_conf["belief_status"], "confirmed")
            self.assertEqual(row_demote["belief_status"], "tentative")
            self.assertFalse(any(o["object_id"] == obj_ref.object_id for o in q_refute["top_objects"]))

            # 按对象精准查询入口在三时点直接返回 confirmed / tentative / refuted 三个字面值，且观测前无未来泄漏
            q_obj_pre = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=max(0, t_obs - 1), object_id=obj_ref.object_id
            )
            q_obj_conf = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_conf, object_id=obj_ref.object_id
            )
            q_obj_demote = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_demote, object_id=obj_ref.object_id
            )
            q_obj_refute = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_refute, object_id=obj_ref.object_id
            )
            self.assertEqual(q_obj_pre["top_objects"], [])
            self.assertEqual(q_obj_conf["top_objects"][0]["belief_status"], "confirmed")
            self.assertEqual(q_obj_demote["top_objects"][0]["belief_status"], "tentative")
            self.assertEqual(q_obj_refute["top_objects"][0]["belief_status"], "refuted")
            self.assertEqual(q_obj_refute["top_objects"][0]["existence_status"], "identity_swapped")

    def test_belief_transition_atomic_rollback_and_missing_close_link_completion(self) -> None:
        """验证信念事件与反证关闭边原子提交：写关闭边前抛错不留半状态，且已有事件缺关闭边时同 event_id 重试自动补齐并过滤。"""
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=_FakeSim(), output_dir=Path(td), memory_backend="tree_graph")
            daemon.ingest_sensor_frame(force_keyframe=True)
            kf_id = daemon.current_kf_id
            assert kf_id is not None

            # 对象 A：测试写关闭边抛错时的原子回滚 + 同 event_id 重试完整落账
            obj_a, _ = daemon.memory.add_or_fuse_object(
                label="refrigerator",
                keyframe_id=kf_id,
                local_xyz=[1.5, 0.0, 0.8],
                confidence=0.90,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_a.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.5, 0.0, 0.8],
                extent_xyz=[0.6, 0.6, 1.5],
                label="refrigerator",
                confidence=0.90,
            )
            t_a = max(
                int(lnk.learned_ns)
                for lnk in daemon.causal_ledger._instance_links.values()
                if lnk.instance_id == obj_a.object_id
            ) + 50

            orig_attach = daemon.causal_ledger.attach_instance_observation
            fail_once = {"raised": False}

            def _flaky_attach(link):
                if link.instance_id == obj_a.object_id and link.existence_status == "identity_swapped" and not fail_once["raised"]:
                    fail_once["raised"] = True
                    raise RuntimeError("injected_close_link_failure")
                return orig_attach(link)

            with mock.patch.object(daemon.causal_ledger, "attach_instance_observation", side_effect=_flaky_attach):
                with self.assertRaises(RuntimeError):
                    daemon.sync_object_belief_to_causal_ledger(
                        obj_a.object_id,
                        status="refuted",
                        event_id="ev_ref_atomic_a",
                        source_revision=5,
                        event_ns=t_a,
                        note="fail before close link",
                    )

            # 首次写关闭边抛错后：账本绝不残留孤立 refuted 信念事件（零撕裂）
            self.assertIsNone(daemon.causal_ledger.belief_status_as_of(obj_a.object_id, t_a))
            self.assertEqual(daemon.causal_ledger.belief_events_for_object(obj_a.object_id), [])

            # 使用同一 event_id 重试：信念事件与 identity_swapped 关闭边完整提交，默认检索不再误返 obj_a
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_a.object_id,
                    status="refuted",
                    event_id="ev_ref_atomic_a",
                    source_revision=5,
                    event_ns=t_a,
                    note="fail before close link",
                )
            )
            q_a_default = daemon.query_world_memory("refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_a)
            self.assertFalse(any(o["object_id"] == obj_a.object_id for o in q_a_default["top_objects"]))
            q_a_direct = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_a, object_id=obj_a.object_id
            )
            self.assertEqual(q_a_direct["top_objects"][0]["belief_status"], "refuted")

            # 对象 B：模拟“信念事件已写入、关闭边缺失”的半状态，验证同 event_id 重试不提前返回 False，自动补齐关闭边且零重复
            obj_b, _ = daemon.memory.add_or_fuse_object(
                label="microwave",
                keyframe_id=kf_id,
                local_xyz=[2.0, 0.0, 0.9],
                confidence=0.88,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_b.object_id,
                keyframe_id=kf_id,
                local_xyz=[2.0, 0.0, 0.9],
                extent_xyz=[0.5, 0.4, 0.3],
                label="microwave",
                confidence=0.88,
            )
            t_b = max(
                int(lnk.learned_ns)
                for lnk in daemon.causal_ledger._instance_links.values()
                if lnk.instance_id == obj_b.object_id
            ) + 50
            # 人为先写孤立信念事件（缺少 identity_swapped 关闭边）
            self.assertTrue(
                daemon.causal_ledger.record_belief_event(
                    obj_b.object_id,
                    status="refuted",
                    event_ns=t_b,
                    event_id="ev_ref_half_b",
                    source_revision=6,
                    note="half written",
                )
            )
            # 补齐前默认检索仍会误返 obj_b
            q_b_before = daemon.query_world_memory("microwave", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_b)
            self.assertTrue(any(o["object_id"] == obj_b.object_id for o in q_b_before["top_objects"]))

            # 用同一 event_id 重试 sync_object_belief_to_causal_ledger：必须补齐缺失关闭边并返回 True
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_b.object_id,
                    status="refuted",
                    event_id="ev_ref_half_b",
                    source_revision=6,
                    event_ns=t_b,
                    note="half written",
                )
            )
            # 再次重放必须幂等返回 False，且信念事件零重复
            self.assertFalse(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_b.object_id,
                    status="refuted",
                    event_id="ev_ref_half_b",
                    source_revision=6,
                    event_ns=t_b,
                    note="half written",
                )
            )
            self.assertEqual(len(daemon.causal_ledger.belief_events_for_object(obj_b.object_id)), 1)
            q_b_after = daemon.query_world_memory("microwave", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_b)
            self.assertFalse(any(o["object_id"] == obj_b.object_id for o in q_b_after["top_objects"]))
            q_b_direct = daemon.query_world_memory(
                "microwave", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_b, object_id=obj_b.object_id
            )
            self.assertEqual(q_b_direct["top_objects"][0]["belief_status"], "refuted")

    def test_belief_transition_rolls_back_written_edge_on_event_failure_and_blocks_t3_logical_dup(self) -> None:
        """验证写边成功后写信念事件抛错时完整回滚已写关闭边，且 T1 反证->T2 重开->T3 逻辑重复重投绝不关闭已确认对象。"""
        from embodied_navigation.localization_mapping.semantic_mapping.causal_memory import (
            InstanceObservationLink,
        )

        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=_FakeSim(), output_dir=Path(td), memory_backend="tree_graph")
            daemon.ingest_sensor_frame(force_keyframe=True)
            kf_id = daemon.current_kf_id
            assert kf_id is not None

            # 1) 写边已真正写入账本后，在写信念事件阶段抛错 -> 必须完整回滚关闭边与事件索引
            obj_roll, _ = daemon.memory.add_or_fuse_object(
                label="refrigerator",
                keyframe_id=kf_id,
                local_xyz=[1.4, 0.0, 0.8],
                confidence=0.91,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_roll.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.4, 0.0, 0.8],
                extent_xyz=[0.6, 0.6, 1.5],
                label="refrigerator",
                confidence=0.91,
            )
            t_roll = max(
                int(lnk.learned_ns)
                for lnk in daemon.causal_ledger._instance_links.values()
                if lnk.instance_id == obj_roll.object_id
            ) + 40

            observed_edge_before_event_fail = {"present": False}

            def _fail_on_event_write(*_args, **_kwargs):
                # 确认关闭边此刻确实已写入账本，再触发信念事件阶段异常
                observed_edge_before_event_fail["present"] = (
                    "link_belief:ev_roll_edge:close" in daemon.causal_ledger._instance_links
                )
                raise RuntimeError("injected_event_write_failure")

            with mock.patch.object(daemon.causal_ledger, "record_belief_event", side_effect=_fail_on_event_write):
                with self.assertRaises(RuntimeError):
                    daemon.sync_object_belief_to_causal_ledger(
                        obj_roll.object_id,
                        status="refuted",
                        event_id="ev_roll_edge",
                        source_revision=7,
                        event_ns=t_roll,
                        note="fail after edge write",
                    )

            self.assertTrue(observed_edge_before_event_fail["present"])
            # 回滚后账本内绝不可残留孤立关闭边或孤立信念事件
            self.assertNotIn("link_belief:ev_roll_edge:close", daemon.causal_ledger._instance_links)
            self.assertEqual(
                [
                    lnk
                    for lnk in daemon.causal_ledger._instance_links.values()
                    if lnk.instance_id == obj_roll.object_id and lnk.existence_status == "identity_swapped"
                ],
                [],
            )
            self.assertEqual(daemon.causal_ledger.belief_events_for_object(obj_roll.object_id), [])
            q_still_open = daemon.query_world_memory("refrigerator", robot_xyz=[0.0, 0.0, 0.0])
            self.assertTrue(any(o["object_id"] == obj_roll.object_id for o in q_still_open["top_objects"]))

            # 2) T1 反证 -> T2 确认重开 -> T3 用新 event_id + 同 (object_id, source_revision, "refuted") 重投 T1 反证
            obj_reopen, _ = daemon.memory.add_or_fuse_object(
                label="sofa",
                keyframe_id=kf_id,
                local_xyz=[2.2, 0.0, 0.5],
                confidence=0.92,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_reopen.object_id,
                keyframe_id=kf_id,
                local_xyz=[2.2, 0.0, 0.5],
                extent_xyz=[1.2, 0.7, 0.8],
                label="sofa",
                confidence=0.92,
            )
            t_base = max(
                int(lnk.learned_ns)
                for lnk in daemon.causal_ledger._instance_links.values()
                if lnk.instance_id == obj_reopen.object_id
            )
            t1_refute = t_base + 10
            t2_confirm = t_base + 20
            t3_dup = t_base + 30

            # T1: 原始反证落账并关闭实例
            daemon.memory.update_object_belief(obj_reopen.object_id, status="refuted", note="t1 refute")
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_reopen.object_id,
                    status="refuted",
                    event_id="ev_sofa_t1_orig",
                    source_revision=10,
                    event_ns=t1_refute,
                    note="t1 refute",
                )
            )
            # T2: 重新确认并重开实例
            daemon.memory.update_object_belief(obj_reopen.object_id, status="confirmed", note="t2 reopen")
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_reopen.object_id,
                    status="confirmed",
                    event_id="ev_sofa_t2_confirm",
                    source_revision=11,
                    event_ns=t2_confirm,
                    note="t2 reopen",
                )
            )
            links_count_after_t2 = len(
                [lnk for lnk in daemon.causal_ledger._instance_links.values() if lnk.instance_id == obj_reopen.object_id]
            )

            # T3: 以新 event_id、相同 (object_id, source_revision=10, "refuted") 晚到重投 T1 反证
            self.assertFalse(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_reopen.object_id,
                    status="refuted",
                    event_id="ev_sofa_t3_logical_dup",
                    source_revision=10,
                    event_ns=t3_dup,
                    note="late duplicate of t1",
                )
            )
            # 直接对账本传入携带 T3 伪造关闭边的逻辑重复事件也必须被拦截
            orig_close = daemon.causal_ledger._instance_links["link_belief:ev_sofa_t1_orig:close"]
            forged_t3_link = InstanceObservationLink(
                link_id="link_belief:ev_sofa_t3_forged:close",
                instance_id=obj_reopen.object_id,
                observation_id=orig_close.observation_id,
                frame_id=orig_close.frame_id,
                timestamp_ns=orig_close.timestamp_ns,
                learned_ns=t3_dup,
                local_center_xyz=orig_close.local_center_xyz,
                local_extent_xyz=orig_close.local_extent_xyz,
                label=orig_close.label,
                confidence=orig_close.confidence,
                feature_model_ver=orig_close.feature_model_ver,
                appearance_key=orig_close.appearance_key,
                action_epoch=orig_close.action_epoch,
                existence_status="identity_swapped",
                instance_version=2,
                in_fov=True,
                occluded=False,
                within_range=True,
            )
            self.assertFalse(
                daemon.causal_ledger.commit_belief_transition(
                    obj_reopen.object_id,
                    status="refuted",
                    event_ns=t3_dup,
                    event_id="ev_sofa_t3_forged",
                    source_revision=10,
                    note="forged t3 dup",
                    links=[forged_t3_link],
                )
            )
            # 直调账本传入精确 T1 原 event_id + 原 T1 时点，但配新 link_id 或 T3 晚到关闭边，同样必须被拒绝
            forged_exact_new_lid = InstanceObservationLink(
                link_id="link_forged_exact_ev_new_lid",
                instance_id=obj_reopen.object_id,
                observation_id=orig_close.observation_id,
                frame_id=orig_close.frame_id,
                timestamp_ns=orig_close.timestamp_ns,
                learned_ns=t3_dup,
                local_center_xyz=orig_close.local_center_xyz,
                local_extent_xyz=orig_close.local_extent_xyz,
                label=orig_close.label,
                confidence=orig_close.confidence,
                feature_model_ver=orig_close.feature_model_ver,
                appearance_key=orig_close.appearance_key,
                action_epoch=orig_close.action_epoch,
                existence_status="identity_swapped",
                instance_version=2,
                in_fov=True,
                occluded=False,
                within_range=True,
            )
            forged_exact_orig_prefix_t3 = InstanceObservationLink(
                link_id="link_belief:ev_sofa_t1_orig:close_late",
                instance_id=obj_reopen.object_id,
                observation_id=orig_close.observation_id,
                frame_id=orig_close.frame_id,
                timestamp_ns=orig_close.timestamp_ns,
                learned_ns=t3_dup,
                local_center_xyz=orig_close.local_center_xyz,
                local_extent_xyz=orig_close.local_extent_xyz,
                label=orig_close.label,
                confidence=orig_close.confidence,
                feature_model_ver=orig_close.feature_model_ver,
                appearance_key=orig_close.appearance_key,
                action_epoch=orig_close.action_epoch,
                existence_status="identity_swapped",
                instance_version=2,
                in_fov=True,
                occluded=False,
                within_range=True,
            )
            self.assertFalse(
                daemon.causal_ledger.commit_belief_transition(
                    obj_reopen.object_id,
                    status="refuted",
                    event_ns=t1_refute,
                    event_id="ev_sofa_t1_orig",
                    source_revision=10,
                    note="exact event_id forged new link_id",
                    links=[forged_exact_new_lid, forged_exact_orig_prefix_t3],
                )
            )
            links_after_t3 = [
                lnk for lnk in daemon.causal_ledger._instance_links.values() if lnk.instance_id == obj_reopen.object_id
            ]
            # 绝不产生新关闭边，且 T3 时刻仍返回 confirmed 且可正常检索
            self.assertEqual(len(links_after_t3), links_count_after_t2)
            self.assertNotIn("link_belief:ev_sofa_t3_logical_dup:close", daemon.causal_ledger._instance_links)
            self.assertNotIn("link_belief:ev_sofa_t3_forged:close", daemon.causal_ledger._instance_links)
            self.assertNotIn("link_forged_exact_ev_new_lid", daemon.causal_ledger._instance_links)
            self.assertNotIn("link_belief:ev_sofa_t1_orig:close_late", daemon.causal_ledger._instance_links)
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(obj_reopen.object_id, t3_dup), "confirmed")
            q_live = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0])
            row_live = next((o for o in q_live["top_objects"] if o["object_id"] == obj_reopen.object_id), None)
            self.assertIsNotNone(row_live)
            assert row_live is not None
            self.assertEqual(row_live["belief_status"], "confirmed")

            # 3) 省略 event_ns 时同事件两次调用 sync_object_belief_to_causal_ledger 必须幂等返回 False 且绝不抛 ValueError
            obj_omit, _ = daemon.memory.add_or_fuse_object(
                label="lamp",
                keyframe_id=kf_id,
                local_xyz=[1.8, 0.2, 0.9],
                confidence=0.86,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_omit.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.8, 0.2, 0.9],
                extent_xyz=[0.3, 0.3, 0.6],
                label="lamp",
                confidence=0.86,
            )
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_omit.object_id,
                    status="refuted",
                    event_id="ev_omit_ns_1",
                    source_revision=20,
                    note="omit event_ns first",
                )
            )
            orig_omit_ev = daemon.causal_ledger.belief_events_for_object(obj_omit.object_id)[0]
            # 第二次省略 event_ns 重试必须幂等返回 False，不抛 ValueError，且原始时间戳与事件数保持不变
            self.assertFalse(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_omit.object_id,
                    status="refuted",
                    event_id="ev_omit_ns_1",
                    source_revision=20,
                    note="omit event_ns retry",
                )
            )
            events_after_omit = daemon.causal_ledger.belief_events_for_object(obj_omit.object_id)
            self.assertEqual(len(events_after_omit), 1)
            self.assertEqual(events_after_omit[0]["event_ns"], orig_omit_ev["event_ns"])

    def test_r9_p1_7_t3_observation_close_link_rejected_and_late_confirmed_sync_preserves_order(self) -> None:
        """验证 R9 P1-7：原事件借 T3 新观测与新后缀补关闭边被严格拒收，且晚投递无 event_ns 的 confirmed 同步不反超后续降级。"""
        from embodied_navigation.localization_mapping.semantic_mapping.causal_memory import (
            ImmutableObservation,
            InstanceObservationLink,
        )

        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=_FakeSim(), output_dir=Path(td), memory_backend="tree_graph")
            daemon.ingest_sensor_frame(force_keyframe=True)
            kf_id = daemon.current_kf_id
            assert kf_id is not None

            # 1) T1 反证 -> T2 重开 -> T3 合法版本 2 新观测 -> 用 T1 原事件 ID 引用 T3 观测提交关闭边必须被拒
            obj_s, _ = daemon.memory.add_or_fuse_object(
                label="sofa",
                keyframe_id=kf_id,
                local_xyz=[2.0, 0.0, 0.5],
                confidence=0.92,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_s.object_id,
                keyframe_id=kf_id,
                local_xyz=[2.0, 0.0, 0.5],
                extent_xyz=[1.2, 0.7, 0.8],
                label="sofa",
                confidence=0.92,
            )
            t_obs1 = max(
                int(lnk.learned_ns)
                for lnk in daemon.causal_ledger._instance_links.values()
                if lnk.instance_id == obj_s.object_id
            )
            t1_refute = t_obs1 + 10
            t2_reopen = t_obs1 + 20
            t3_obs_ns = t_obs1 + 50

            # T1 反证 + T2 确认重开
            daemon.memory.update_object_belief(obj_s.object_id, status="refuted", note="t1")
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_s.object_id,
                    status="refuted",
                    event_id="ev_s_t1",
                    source_revision=1,
                    event_ns=t1_refute,
                )
            )
            daemon.memory.update_object_belief(obj_s.object_id, status="confirmed", note="t2")
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_s.object_id,
                    status="confirmed",
                    event_id="ev_s_t2",
                    source_revision=2,
                    event_ns=t2_reopen,
                )
            )

            # T3 合法版本 2 新观测入账
            orig_obs = daemon.causal_ledger.get_observation(kf_id)
            assert orig_obs is not None
            obs_t3 = ImmutableObservation(
                observation_id="kf_t3_v2",
                timestamp_ns=t3_obs_ns,
                frame_id="frame_t3_v2",
                submap_id=orig_obs.submap_id,
                rgb_ref=orig_obs.rgb_ref,
                T_submap_obs=orig_obs.T_submap_obs,
            )
            self.assertTrue(daemon.causal_ledger.record_observation(obs_t3))
            v2_t3_link = InstanceObservationLink(
                link_id="link_v2_obs_t3",
                instance_id=obj_s.object_id,
                observation_id=obs_t3.observation_id,
                frame_id=obs_t3.frame_id,
                timestamp_ns=obs_t3.timestamp_ns,
                learned_ns=t3_obs_ns,
                local_center_xyz=(2.0, 0.0, 0.5),
                local_extent_xyz=(1.2, 0.7, 0.8),
                label="sofa",
                confidence=0.95,
                feature_model_ver=daemon.feature_model_ver,
                existence_status="observed",
                instance_version=2,
                in_fov=True,
                occluded=False,
                within_range=True,
            )
            self.assertTrue(daemon.causal_ledger.attach_instance_observation(v2_t3_link))
            daemon._last_ledger_ts_ns = max(daemon._last_ledger_ts_ns, t3_obs_ns)
            daemon._ledger_mutation_gen += 1
            daemon._retriever_dirty = True

            links_before_attack = len(daemon.causal_ledger._instance_links)
            # 攻击 1：原前缀新后缀 + 引用 T3 观测（版本 2、learned_ns=T3）
            forged_t3_suffix = InstanceObservationLink(
                link_id="link_belief:ev_s_t1:close_v2_t3",
                instance_id=obj_s.object_id,
                observation_id=obs_t3.observation_id,
                frame_id=obs_t3.frame_id,
                timestamp_ns=obs_t3.timestamp_ns,
                learned_ns=t3_obs_ns,
                local_center_xyz=(2.0, 0.0, 0.5),
                local_extent_xyz=(1.2, 0.7, 0.8),
                label="sofa",
                confidence=0.95,
                feature_model_ver=daemon.feature_model_ver,
                existence_status="identity_swapped",
                instance_version=2,
                in_fov=True,
                occluded=False,
                within_range=True,
            )
            self.assertFalse(
                daemon.causal_ledger.commit_belief_transition(
                    obj_s.object_id,
                    status="refuted",
                    event_ns=t1_refute,
                    event_id="ev_s_t1",
                    source_revision=1,
                    links=[forged_t3_suffix],
                )
            )
            self.assertEqual(len(daemon.causal_ledger._instance_links), links_before_attack)
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(obj_s.object_id, t3_obs_ns), "confirmed")
            q_t3 = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t3_obs_ns)
            row_t3 = next((o for o in q_t3["top_objects"] if o["object_id"] == obj_s.object_id), None)
            self.assertIsNotNone(row_t3)
            assert row_t3 is not None
            self.assertEqual(row_t3["belief_status"], "confirmed")
            q_t3_direct = daemon.query_world_memory(
                "sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t3_obs_ns, object_id=obj_s.object_id
            )
            self.assertEqual(q_t3_direct["top_objects"][0]["belief_status"], "confirmed")

            # 攻击 2（半状态对象）：真缺原始 :close 边时，借 T3 观测补边必拒，而补原始 T1 观测/版本 1 边可正常自愈
            obj_h, _ = daemon.memory.add_or_fuse_object(
                label="desk",
                keyframe_id=kf_id,
                local_xyz=[1.7, 0.0, 0.7],
                confidence=0.88,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_h.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.7, 0.0, 0.7],
                extent_xyz=[1.0, 0.6, 0.7],
                label="desk",
                confidence=0.88,
            )
            t_h_obs = max(
                int(lnk.learned_ns)
                for lnk in daemon.causal_ledger._instance_links.values()
                if lnk.instance_id == obj_h.object_id
            )
            t_h1 = t_h_obs + 10
            t_h3 = t_h_obs + 60
            obs_h3 = ImmutableObservation(
                observation_id="kf_h3_future",
                timestamp_ns=t_h3,
                frame_id="frame_h3_future",
                submap_id=orig_obs.submap_id,
                rgb_ref=orig_obs.rgb_ref,
                T_submap_obs=orig_obs.T_submap_obs,
            )
            self.assertTrue(daemon.causal_ledger.record_observation(obs_h3))
            # 先制造仅含事件、缺少原始 :close 边的半状态
            self.assertTrue(
                daemon.causal_ledger.record_belief_event(
                    obj_h.object_id,
                    status="refuted",
                    event_ns=t_h1,
                    event_id="ev_h_t1",
                    source_revision=30,
                )
            )
            # 用精确 :close ID 但引用未来 T3 观测补边 -> 必须拒收
            forged_h_exact_future = InstanceObservationLink(
                link_id="link_belief:ev_h_t1:close",
                instance_id=obj_h.object_id,
                observation_id=obs_h3.observation_id,
                frame_id=obs_h3.frame_id,
                timestamp_ns=obs_h3.timestamp_ns,
                learned_ns=t_h3,
                local_center_xyz=(1.7, 0.0, 0.7),
                local_extent_xyz=(1.0, 0.6, 0.7),
                label="desk",
                confidence=0.88,
                feature_model_ver=daemon.feature_model_ver,
                existence_status="identity_swapped",
                instance_version=2,
                in_fov=True,
                occluded=False,
                within_range=True,
            )
            self.assertFalse(
                daemon.causal_ledger.commit_belief_transition(
                    obj_h.object_id,
                    status="refuted",
                    event_ns=t_h1,
                    event_id="ev_h_t1",
                    source_revision=30,
                    links=[forged_h_exact_future],
                )
            )
            self.assertNotIn("link_belief:ev_h_t1:close", daemon.causal_ledger._instance_links)
            # 通过正常同步自愈补回原始 T1 观测/版本 1 的 :close 边 -> 正常成功
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_h.object_id,
                    status="refuted",
                    event_id="ev_h_t1",
                    source_revision=30,
                    event_ns=t_h1,
                )
            )
            healed_close = daemon.causal_ledger._instance_links["link_belief:ev_h_t1:close"]
            self.assertEqual(healed_close.observation_id, kf_id)
            self.assertEqual(healed_close.instance_version, 1)
            self.assertEqual(healed_close.learned_ns, t_h1)

            # 2) 反向交错：线程 1 写 confirmed 暂停 -> 线程 2 降级 tentative 并落账 -> 线程 1 恢复无 event_ns 同步 confirmed
            obj_ord, _ = daemon.memory.add_or_fuse_object(
                label="chair",
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.3, 0.4],
                confidence=0.90,
                producer="sam3_depth_grounded",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_ord.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.3, 0.4],
                extent_xyz=[0.5, 0.5, 0.8],
                label="chair",
                confidence=0.90,
            )
            # 步骤 1：存储侧先写入 confirmed（固定较小 step_seq），但暂缓同步账本
            res_conf = daemon.memory.update_object_belief(obj_ord.object_id, status="confirmed", note="t1 conf")
            # 步骤 2：存储侧随后降级为 tentative（固定更大 step_seq）并抢先同步账本
            res_demote = daemon.memory.update_object_belief(obj_ord.object_id, status="tentative", note="t2 demote")
            self.assertGreater(int(res_demote["step_seq"]), int(res_conf["step_seq"]))
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_ord.object_id,
                    status="tentative",
                    event_id=f"subtask_demote:{obj_ord.object_id}:rev{res_demote['source_revision']}",
                    source_revision=int(res_demote["source_revision"]),
                    event_ns=daemon.event_ns_for_step_seq(int(res_demote["step_seq"])),
                    note="t2 demote",
                )
            )
            # 步骤 3：线程 1 恢复并以省略 event_ns 的旧接口同步 confirmed，必须确定性落回更早的 step_seq 时点
            self.assertTrue(
                daemon.sync_object_belief_to_causal_ledger(
                    obj_ord.object_id,
                    status="confirmed",
                    note="t1 conf late sync",
                )
            )
            evs_ord = daemon.causal_ledger.belief_events_for_object(obj_ord.object_id)
            ev_conf = next(e for e in evs_ord if e["status"] == "confirmed")
            ev_tent = next(e for e in evs_ord if e["status"] == "tentative")
            self.assertLess(int(ev_conf["event_ns"]), int(ev_tent["event_ns"]))
            self.assertEqual(daemon.memory._object_meta[obj_ord.object_id].epistemic_status, "tentative")
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(obj_ord.object_id), "tentative")
            q_ord_live = daemon.query_world_memory(
                "chair", robot_xyz=[0.0, 0.0, 0.0], object_id=obj_ord.object_id
            )
            self.assertEqual(q_ord_live["top_objects"][0]["belief_status"], "tentative")


if __name__ == "__main__":
    unittest.main()
