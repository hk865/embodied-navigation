"""具身工具契约、持久 object_id、动作语义与记忆防静默截断单元测试。"""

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
from embodied_navigation.planning.exploration.habitat_memory_runner import hab_to_mem

from agent_tool_contracts_fixtures import AgentToolContractsBase, _ContractFakeDaemon, _FakeSim


class TestAgentToolContracts(AgentToolContractsBase):
    """具身工具契约、持久 object_id、动作语义与记忆防静默截断单元测试。"""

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

if __name__ == "__main__":
    unittest.main()
