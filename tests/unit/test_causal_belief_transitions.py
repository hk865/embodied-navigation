"""因果信念转移单元测试：事件去重、原子回滚、T3 逻辑重复与时序保持。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon

from agent_tool_contracts_fixtures import AgentToolContractsBase, _FakeSim


class TestCausalBeliefTransitions(AgentToolContractsBase):
    """因果信念转移单元测试：事件去重、原子回滚、T3 逻辑重复与时序保持。"""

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
