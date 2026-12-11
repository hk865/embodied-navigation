"""因果信念转移单元测试：事件去重、原子回滚、T3 逻辑重复与时序保持。"""

from __future__ import annotations

from pathlib import Path
import math
import threading
import tempfile
import unittest
from unittest import mock

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon

from embodied_navigation.agent.adapters.habitat_runner.runner_belief_sync import (
    invalidate_subtask_confirmed_beliefs, query_belief_status_as_of, reset_subtask_rank_bindings,
)
from embodied_navigation.localization_mapping.semantic_mapping import RoomNode
from prompt_stop_test_fixtures import DummySimForSubtaskSwitch

from agent_tool_contracts_fixtures import AgentToolContractsBase, FakeSensorSim


class TestCausalBeliefTransitions(AgentToolContractsBase):
    """因果信念转移单元测试：事件去重、原子回滚、T3 逻辑重复与时序保持。"""

    def test_invalidate_subtask_confirmed_beliefs_cas_idempotent_and_prefix_history(self) -> None:
        """作废 confirmed 必须持锁条件更新、不覆写并发 refuted、支持幂等重试，并可按前缀读出降级前后状态。"""
        sim = DummySimForSubtaskSwitch()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=td,
                memory_backend="tree_graph",
            )
            # 保留生产原生记忆锁路径（不人工替换为 RLock），确保原生锁下条件降级无死锁
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            daemon.memory.graph.rooms["room_1"] = RoomNode(
                room_id="room_1",
                floor_id="floor_0",
                alias="kitchen",
                anchor_keyframe_ids=[kf_id],
                representative_rgb_paths=[],
                centroid_xyz=[1.0, 2.0, 0.0],
                bounds_min_xyz=[0.0, 0.0, 0.0],
                bounds_max_xyz=[2.0, 4.0, 2.5],
                clearance_m=1.2,
            )

            obj_conf, _ = daemon.memory.add_or_fuse_object(
                label="refrigerator",
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.0, 0.8],
                confidence=0.92,
                producer="sam3",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_conf.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.2, 0.0, 0.8],
                extent_xyz=[0.6, 0.6, 1.5],
                label="refrigerator",
                confidence=0.92,
            )
            obj_ref, _ = daemon.memory.add_or_fuse_object(
                label="chair",
                keyframe_id=kf_id,
                local_xyz=[2.5, 0.0, 0.4],
                confidence=0.80,
                producer="sam3",
            )
            daemon.memory.update_object_belief(obj_conf.object_id, status="confirmed", note="sub1 target")
            daemon.sync_object_belief_to_causal_ledger(
                obj_conf.object_id, status="confirmed", note="sub1 target"
            )
            daemon.memory.update_object_belief(
                obj_ref.object_id, status="refuted", new_label="table", note="actually table"
            )
            daemon._emitted_rank_bindings["M1"] = {"object_id": obj_conf.object_id, "label": "refrigerator"}

            t_before = int(daemon.events.ledger_ns)
            rev_before = daemon.memory.map_revision

            # 1) 真实账本写入之后再抛错，重试必须向账本透传同一 event_id/source_revision/event_ns 且账本零重复条目
            sync_calls: list[dict] = []
            orig_sync = daemon.sync_object_belief_to_causal_ledger

            def _post_write_flaky_sync(
                oid: str,
                *,
                status: str,
                new_label: str | None = None,
                note: str = "",
                event_id: str | None = None,
                source_revision: int | None = None,
                event_ns: int | None = None,
            ) -> bool:
                sync_calls.append(
                    {
                        "oid": oid,
                        "status": status,
                        "new_label": new_label,
                        "note": note,
                        "event_id": event_id,
                        "source_revision": source_revision,
                        "event_ns": event_ns,
                    }
                )
                wrote = orig_sync(
                    oid,
                    status=status,
                    new_label=new_label,
                    note=note,
                    event_id=event_id,
                    source_revision=source_revision,
                    event_ns=event_ns,
                )
                if len(sync_calls) == 1:
                    raise RuntimeError("transient_post_write_error")
                return wrote

            with mock.patch.object(
                daemon, "sync_object_belief_to_causal_ledger", side_effect=_post_write_flaky_sync
            ):
                with self.assertRaises(RuntimeError):
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g02")
                rev_after_first = daemon.memory.map_revision
                # 重试必须幂等补完账本同步、零重复条目且不再递增 map_revision
                demoted_retry = invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g02")

            reset_subtask_rank_bindings(daemon, subtask_key="ep_1_g02")
            self.assertEqual(demoted_retry, 0)
            self.assertGreater(rev_after_first, rev_before)
            self.assertEqual(daemon.memory.map_revision, rev_after_first)
            self.assertEqual(len(sync_calls), 2)
            # 纯降级绝不传 new_label，且两次调用透传同一确定性 event_id / source_revision / event_ns
            self.assertIsNone(sync_calls[0]["new_label"])
            self.assertIsNone(sync_calls[1]["new_label"])
            self.assertIsNotNone(sync_calls[0]["event_id"])
            self.assertEqual(sync_calls[0]["event_id"], sync_calls[1]["event_id"])
            self.assertEqual(sync_calls[0]["source_revision"], sync_calls[1]["source_revision"])
            self.assertEqual(sync_calls[0]["event_ns"], sync_calls[1]["event_ns"])
            tent_events = [
                ev
                for ev in daemon.causal_ledger.belief_events_for_object(obj_conf.object_id)
                if (ev.get("status") if isinstance(ev, dict) else getattr(ev, "status", None)) == "tentative"
            ]
            self.assertEqual(len(tent_events), 1)
            t_demote = int(daemon._subtask_belief_revision_log[-1]["as_of_ns"])
            self.assertGreater(t_demote, t_before)
            self.assertTrue(str(daemon._subtask_belief_revision_log[-1]["event_id"]).startswith("subtask_demote:"))

            # 降级之后再执行一次真实 refuted 写入并同步因果账本，检验三时点（confirmed -> tentative -> refuted）
            daemon.memory.update_object_belief(obj_conf.object_id, status="refuted", note="later disproven")
            daemon.sync_object_belief_to_causal_ledger(obj_conf.object_id, status="refuted", note="later disproven")
            rev_after_refute = daemon.memory.map_revision
            t_refute = int(daemon.events.ledger_ns)
            self.assertGreater(t_refute, t_demote)

            # 三时点信念状态精确回放：降级前 confirmed -> 降级后 tentative -> 后续 refuted
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, as_of_ns=t_before), "confirmed")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, as_of_ns=t_demote), "tentative")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, as_of_ns=t_refute), "refuted")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, map_revision=rev_before), "confirmed")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, map_revision=rev_after_first), "tentative")
            self.assertEqual(query_belief_status_as_of(daemon, obj_conf.object_id, map_revision=rev_after_refute), "refuted")

            # 从真实 daemon.query_world_memory 直接读出三时点 belief_status：confirmed -> tentative -> refuted/过滤
            pref_before = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_before
            )
            pref_demote = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_demote
            )
            pref_refute = daemon.query_world_memory(
                "refrigerator", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_refute
            )
            row_before = next(o for o in pref_before["top_objects"] if o["object_id"] == obj_conf.object_id)
            row_demote = next(o for o in pref_demote["top_objects"] if o["object_id"] == obj_conf.object_id)
            self.assertEqual(row_before.get("belief_status"), "confirmed")
            self.assertEqual(row_demote.get("belief_status"), "tentative")
            self.assertFalse(any(o["object_id"] == obj_conf.object_id for o in pref_refute["top_objects"]))
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(obj_conf.object_id, t_refute), "refuted")

            # 2) refuted 先入账后补写历史降级事件：补写仍按原始 event_ns 有序归档，绝不静默跳过也不覆写后续 refuted
            obj_late, _ = daemon.memory.add_or_fuse_object(
                label="sofa",
                keyframe_id=kf_id,
                local_xyz=[1.8, 0.5, 0.5],
                confidence=0.90,
                producer="sam3",
            )
            daemon.record_landmark_to_causal_ledger(
                object_id=obj_late.object_id,
                keyframe_id=kf_id,
                local_xyz=[1.8, 0.5, 0.5],
                extent_xyz=[1.2, 0.8, 0.8],
                label="sofa",
                confidence=0.90,
            )
            daemon.memory.update_object_belief(obj_late.object_id, status="confirmed", note="sub2 sofa")
            daemon.sync_object_belief_to_causal_ledger(obj_late.object_id, status="confirmed", note="sub2 sofa")
            t_late_before = int(daemon.events.ledger_ns)

            def _fail_before_write(*_args, **_kwargs):
                raise RuntimeError("pre_write_failure")

            with mock.patch.object(daemon, "sync_object_belief_to_causal_ledger", side_effect=_fail_before_write):
                with self.assertRaises(RuntimeError):
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g03")
            t_late_demote = int(daemon._subtask_belief_revision_log[-1]["as_of_ns"])
            self.assertGreater(t_late_demote, t_late_before)

            # 在补写之前先把 refuted 落账到 t_late_refute > t_late_demote
            daemon.memory.update_object_belief(obj_late.object_id, status="refuted", note="sofa disproven first")
            daemon.sync_object_belief_to_causal_ledger(
                obj_late.object_id, status="refuted", note="sofa disproven first"
            )
            t_late_refute = int(daemon.events.ledger_ns)
            self.assertGreater(t_late_refute, t_late_demote)

            # 触发补写历史降级事件：必须按原始 t_late_demote 归档，三时点严格有序
            invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_1_g03")
            late_q_before = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_late_before)
            late_q_demote = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_late_demote)
            late_q_refute = daemon.query_world_memory("sofa", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_late_refute)
            late_row_before = next(o for o in late_q_before["top_objects"] if o["object_id"] == obj_late.object_id)
            late_row_demote = next(o for o in late_q_demote["top_objects"] if o["object_id"] == obj_late.object_id)
            self.assertEqual(late_row_before.get("belief_status"), "confirmed")
            self.assertEqual(late_row_demote.get("belief_status"), "tentative")
            self.assertFalse(any(o["object_id"] == obj_late.object_id for o in late_q_refute["top_objects"]))
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(obj_late.object_id, t_late_refute), "refuted")

            # 拓扑房间、refuted 记录与槽位隔离均正确
            self.assertEqual(daemon.memory._object_meta[obj_ref.object_id].epistemic_status, "refuted")
            self.assertIn("room_1", daemon.memory.graph.rooms)
            self.assertEqual(daemon._emitted_rank_bindings, {})

    def test_r7_native_store_concurrent_demote_and_refute_no_deadlock_and_nonzero_ts(self) -> None:
        """R7/R8 P1-7/P2-1：未经替换的生产原生 store._lock 上用 Barrier 强制并发降级与反证无死锁且顺序不反转。"""
        sim = DummySimForSubtaskSwitch()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(sim=sim, output_dir=td, memory_backend="tree_graph")
            # 显式验证生产原生 HierarchicalMemoryStore 持有原生可重入锁 _lock
            native_lock = getattr(daemon.memory, "_lock", None)
            self.assertIsNotNone(native_lock)
            ing = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            kf_id = str(ing["keyframe_id"])
            oids: list[str] = []
            for idx in range(4):
                node, _ = daemon.memory.add_or_fuse_object(
                    label="chair",
                    keyframe_id=kf_id,
                    local_xyz=[0.5 + idx * 1.2, 0.0, 0.55],
                    confidence=0.92,
                    producer="sam3",
                )
                daemon.record_landmark_to_causal_ledger(
                    object_id=node.object_id,
                    keyframe_id=kf_id,
                    local_xyz=[0.5 + idx * 1.2, 0.0, 0.55],
                    extent_xyz=[0.5, 0.5, 0.6],
                    label="chair",
                    confidence=0.92,
                )
                daemon.memory.update_object_belief(node.object_id, status="confirmed", note="init")
                daemon.sync_object_belief_to_causal_ledger(node.object_id, status="confirmed", note="init")
                oids.append(node.object_id)

            # (1) 正向交错：线程 1 持生产锁完成降级并定序（暂停在同步账本前），线程 2 随后反证并落账，再放行线程 1 补同步
            demote_lock_done = threading.Event()
            refute_done = threading.Event()
            wait_results_fwd: dict[str, bool] = {}
            orig_sync = daemon.sync_object_belief_to_causal_ledger

            def _interleaved_sync(oid, *args, **kwargs):
                if (
                    str(oid) == oids[-1]
                    and str(kwargs.get("status") or "") == "tentative"
                    and "subtask_switch_reset" in str(kwargs.get("note") or "")
                ):
                    demote_lock_done.set()
                    wait_results_fwd["refute_done"] = refute_done.wait(timeout=3.0)
                return orig_sync(oid, *args, **kwargs)

            start_barrier = threading.Barrier(2)
            errors: list[Exception] = []

            def _do_demote() -> None:
                try:
                    start_barrier.wait(timeout=3.0)
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_conc_g02")
                except Exception as exc:
                    errors.append(exc)

            def _do_refute() -> None:
                try:
                    start_barrier.wait(timeout=3.0)
                    wait_results_fwd["demote_lock_done"] = demote_lock_done.wait(timeout=3.0)
                    daemon.memory.update_object_belief(oids[-1], status="refuted", note="conc_refute")
                    orig_sync(oids[-1], status="refuted", note="conc_refute")
                except Exception as exc:
                    errors.append(exc)
                finally:
                    refute_done.set()

            with mock.patch.object(daemon, "sync_object_belief_to_causal_ledger", side_effect=_interleaved_sync):
                t1 = threading.Thread(target=_do_demote)
                t2 = threading.Thread(target=_do_refute)
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(wait_results_fwd.get("demote_lock_done"))
            self.assertTrue(wait_results_fwd.get("refute_done"))
            for ev in getattr(daemon, "_subtask_belief_revision_log", []):
                self.assertGreater(int(ev.get("as_of_ns", 0)), 0)
            # 显式核对同一对象两条事件的实际时点：降级时点严格早于反证时点，活体与账本直读均保持 refuted
            evs_fwd = daemon.causal_ledger.belief_events_for_object(oids[-1])
            demote_evs = [e for e in evs_fwd if e.get("status") == "tentative"]
            refute_evs = [e for e in evs_fwd if e.get("status") == "refuted"]
            self.assertTrue(demote_evs)
            self.assertTrue(refute_evs)
            self.assertLess(int(demote_evs[-1]["event_ns"]), int(refute_evs[-1]["event_ns"]))
            self.assertEqual(daemon.memory._object_meta[oids[-1]].epistemic_status, "refuted")
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(oids[-1]), "refuted")

            # (2) 反向交错（R9 P1-7）：线程 1 调普通 update_object_belief(confirmed) 返回后暂停 → 线程 2 完成跨题降级 tentative 并同步账本
            # → 线程 1 恢复后以省略 event_ns 的旧接口同步 confirmed -> 必须满足 t_confirmed < t_tentative 且活体与账本均为 tentative
            target_rev_oid = oids[0]
            confirm_written = threading.Event()
            demote_synced = threading.Event()
            wait_results_rev: dict[str, bool] = {}
            rev_errors: list[Exception] = []
            rev_barrier = threading.Barrier(2)

            def _do_confirm_then_pause() -> None:
                try:
                    rev_barrier.wait(timeout=3.0)
                    daemon.memory.update_object_belief(target_rev_oid, status="confirmed", note="r9_late_confirm")
                    confirm_written.set()
                    wait_results_rev["demote_synced"] = demote_synced.wait(timeout=3.0)
                    # 省略 event_ns 延迟同步：必须读取存储临界区已固定的早先 step_seq 映射，而非拿当前未来时点
                    daemon.sync_object_belief_to_causal_ledger(
                        target_rev_oid, status="confirmed", note="r9_late_confirm"
                    )
                except Exception as exc:
                    rev_errors.append(exc)

            def _do_demote_after_confirm() -> None:
                try:
                    rev_barrier.wait(timeout=3.0)
                    wait_results_rev["confirm_written"] = confirm_written.wait(timeout=3.0)
                    invalidate_subtask_confirmed_beliefs(daemon, subtask_id="ep_conc_g03")
                except Exception as exc:
                    rev_errors.append(exc)
                finally:
                    demote_synced.set()

            rt1 = threading.Thread(target=_do_confirm_then_pause)
            rt2 = threading.Thread(target=_do_demote_after_confirm)
            rt1.start()
            rt2.start()
            rt1.join(timeout=5.0)
            rt2.join(timeout=5.0)
            self.assertFalse(rt1.is_alive())
            self.assertFalse(rt2.is_alive())
            self.assertEqual(rev_errors, [])
            self.assertTrue(wait_results_rev.get("confirm_written"))
            self.assertTrue(wait_results_rev.get("demote_synced"))
            evs_rev = daemon.causal_ledger.belief_events_for_object(target_rev_oid)
            conf_late = [
                e for e in evs_rev if e.get("status") == "confirmed" and "r9_late_confirm" in str(e.get("note") or "")
            ]
            demote_g03 = [
                e for e in evs_rev if e.get("status") == "tentative" and "ep_conc_g03" in str(e.get("note") or "")
            ]
            self.assertTrue(conf_late)
            self.assertTrue(demote_g03)
            self.assertLess(int(conf_late[-1]["event_ns"]), int(demote_g03[-1]["event_ns"]))
            self.assertEqual(daemon.memory._object_meta[target_rev_oid].epistemic_status, "tentative")
            self.assertEqual(daemon.causal_ledger.belief_status_as_of(target_rev_oid), "tentative")

    @staticmethod
    def _memory_store_with_keyframes(*kf_entries, same_floor_dz_m: float = 1.0):
        """构造带关键帧位姿（支持自定义偏航角）的真实层级记忆，用于分形态停前测距端到端单测。"""
        import numpy as np
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
            HierarchicalMemoryStore,
        )
        from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
            KeyframeSceneGraph,
        )

        graph = KeyframeSceneGraph()
        for entry in kf_entries:
            if len(entry) == 3:
                kf_id, xyz, yaw_rad = entry
            else:
                kf_id, xyz = entry
                yaw_rad = 0.0
            pose = np.eye(4, dtype=np.float64)
            c_y, s_y = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
            pose[0, 0], pose[0, 1] = c_y, -s_y
            pose[1, 0], pose[1, 1] = s_y, c_y
            pose[:3, 3] = [float(v) for v in xyz]
            graph.add_keyframe(kf_id, pose, rgb_path=f'{kf_id}.png')
        return HierarchicalMemoryStore(
            graph, default_stop_radius_m=0.9, same_floor_dz_m=same_floor_dz_m
        )

    def test_r7_p1_4_verify_stop_claim_by_object_id_omitting_target_label_rejects_rug(self):
        """R7 P1-4：按 target_object_id 省略 target_label 调用 verify_stop_claim 时以对象自身标签校验，rug 判为 contradicted。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
            compute_memory_stop_distances,
        )

        store = self._memory_store_with_keyframes(('kf0', (0.0, 0.0, 0.0)), ('kf1', (0.0, 0.0, 0.0)))
        carpet_id = store.add_object(
            'carpet_id_only', 'carpet', 'kf0', [2.0, 0.0, 0.0], local_extent_xyz=(0.5, 0.5, 0.05), producer='sam3',
        ).object_id
        store._object_meta[carpet_id].keyframe_verified_obs['kf0'] = ('carpet', (2.0, 0.0, 0.0), 'sam3')
        # 本帧 kf1 可信记录报告 rug 且给极近假坐标 0.10m
        store._object_meta[carpet_id].keyframe_verified_obs['kf1'] = ('rug', (0.10, 0.0, 0.0), 'sam3')

        ver, snap = store.verify_stop_claim_with_snapshot(
            [0.0, 0.0, 0.0],
            target_object_id=carpet_id,
            stop_radius_m=0.9,
            require_current_keyframe_id='kf1',
        )
        self.assertFalse(ver.allowed)
        self.assertEqual(ver.reason, 'requires_current_frame_visual_confirmation')
        self.assertEqual(snap.get('current_keyframe_obs_state'), 'contradicted')
        self.assertFalse(snap.get('floor_overlap_ok'))
        # 绝不采用被反证 rug 帧记录的 0.10m 坐标
        self.assertGreater(float(snap['distances']['base_to_horizontal_2d_m']), 1.5)

        ver_plain = store.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_object_id=carpet_id,
            stop_radius_m=0.9,
            require_current_keyframe_id='kf1',
        )
        self.assertFalse(ver_plain.allowed)
        md = compute_memory_stop_distances(
            store, [0.0, 0.0, 0.0], object_id=carpet_id, keyframe_id='kf1', target_label=None
        )
        self.assertGreater(float(md['base_to_horizontal_2d_m']), 1.5)

    def test_r8_p1_7_p2_1_native_store_rlock_reentrant_and_concurrent_belief_safe(self):
        """R8 P1-7/P2-1：生产原生 HierarchicalMemoryStore._lock 为可重入 RLock，重入与并发信念更新/快照读均无死锁。"""
        import threading

        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('chair_1', 'chair', 'kf1', [0.50, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (0.50, 0.0, 0.0), 'sam3')

        self.assertTrue(hasattr(store, '_lock'))
        # 1) 可重入性验证：持 store._lock 时嵌套调用 allocate_step_seq / update_object_belief / verify_stop_claim_with_snapshot 无死锁。
        with store._lock:
            seq1 = store.allocate_step_seq()
            upd = store.update_object_belief(oid, status='confirmed')
            ver, snap = store.verify_stop_claim_with_snapshot(
                [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0, require_current_keyframe_id='kf1',
            )
        self.assertGreaterEqual(seq1, 1)
        self.assertEqual(upd['epistemic_status'], 'confirmed')
        self.assertTrue(ver.allowed)
        self.assertEqual(snap['map_revision'], store.map_revision)

        # 2) 多线程并发读写交错验证（Barrier 同步启动）：无死锁、无撕裂、序号严格唯一。
        barrier = threading.Barrier(2)
        errors = []
        seqs = []

        def _worker_update():
            try:
                barrier.wait(timeout=5.0)
                for _ in range(15):
                    seqs.append(store.allocate_step_seq())
                    store.update_object_belief(oid, status='tentative')
            except Exception as exc:  # pragma: no cover - 仅失败诊断
                errors.append(exc)

        def _worker_read():
            try:
                barrier.wait(timeout=5.0)
                for _ in range(15):
                    seqs.append(store.allocate_step_seq())
                    _, s_out = store.verify_stop_claim_with_snapshot(
                        [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0,
                        require_current_keyframe_id='kf1', readonly=True,
                    )
                    self.assertIsNotNone(s_out.get('map_revision'))
            except Exception as exc:  # pragma: no cover - 仅失败诊断
                errors.append(exc)

        t1 = threading.Thread(target=_worker_update)
        t2 = threading.Thread(target=_worker_read)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(seqs), len(set(seqs)))

    def test_r5_p2_1_verify_stop_claim_with_snapshot_retries_on_mid_read_revision_mutation(self):
        """R5 P2-1：快照读取中途遭遇修订推进时自动重取，绝不产生旧修订+新距离的撕裂快照；持续冲突安全拒停。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('chair_m', 'chair', 'kf1', [2.0, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (2.0, 0.0, 0.0), 'sam3')
        orig_once = store._verify_stop_claim_snapshot_once
        calls = {'n': 0}

        def _mutate_on_first_read(*args, **kwargs):
            calls['n'] += 1
            res = orig_once(*args, **kwargs)
            if calls['n'] == 1:
                # 模拟第 1 次读取期间并发更新坐标为 0.40m 并推进 map_revision
                store.graph.objects[oid].world_center_xyz = (0.40, 0.0, 0.0)
                store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (0.40, 0.0, 0.0), 'sam3')
                store.map_revision += 1
            return res

        with mock.patch.object(store, '_verify_stop_claim_snapshot_once', side_effect=_mutate_on_first_read):
            ver, snap = store.verify_stop_claim_with_snapshot(
                [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0, require_current_keyframe_id='kf1',
            )
        self.assertEqual(calls['n'], 2)
        self.assertTrue(ver.allowed)
        self.assertEqual(snap['map_revision'], store.map_revision)
        self.assertAlmostEqual(float(snap['distances']['base_to_anchor_3d_m']), 0.40, places=3)
        self.assertEqual(store._premature_stop_rejects, 0)

        # 持续每次读取均被改写时安全返回 snapshot_revision_conflict，绝不返回撕裂距离。
        def _always_mutate(*args, **kwargs):
            res = orig_once(*args, **kwargs)
            store.map_revision += 1
            return res

        with mock.patch.object(store, '_verify_stop_claim_snapshot_once', side_effect=_always_mutate):
            ver_c, snap_c = store.verify_stop_claim_with_snapshot(
                [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0, require_current_keyframe_id='kf1',
            )
        self.assertFalse(ver_c.allowed)
        self.assertEqual(ver_c.reason, 'snapshot_revision_conflict')
        self.assertIsNone(snap_c['distances'])

    def test_elevated_memory_range(self):
        store_loose_dz = self._memory_store_with_keyframes(
            ('kf_hi', (0.0, 0.0, 0.0)), same_floor_dz_m=3.5
        )
        store_loose_dz.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf_hi',
            local_xyz=[0.17, 0.0, 2.3],
            confidence=0.9,
            producer='sam3',
        )
        ver_hi = store_loose_dz.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_label='mirror',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_hi',
        )
        self.assertFalse(ver_hi.allowed)
        self.assertEqual(ver_hi.reason, 'different_floor_z_mismatch')

        # 负例 2（P2-6 未舍入阈值比较）：0.9004m > 0.900m 绝不可因四舍五入绕过 0.900m 门控。
        store_eps = self._memory_store_with_keyframes(('kf_eps', (0.0, 0.0, 0.0)))
        store_eps.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf_eps',
            local_xyz=[0.9004, 0.0, 1.2],
            confidence=0.9,
            producer='sam3',
        )
        ver_eps = store_eps.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_label='mirror',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_eps',
        )
        self.assertFalse(ver_eps.allowed)
        self.assertEqual(ver_eps.reason, 'target_beyond_stop_radius')

    def test_rotated_carpet_memory_range(self):
        # 用例 4（P1-2 旋转 90° 狭长地毯）：局部尺寸 (3.0, 0.6, 0.05) 在 +90° 朝向下世界 X 跨度 0.6m、Y 跨度 3.0m。
        store_rot = self._memory_store_with_keyframes(
            ('kf_rot', (0.0, 0.0, 0.0), math.pi / 2.0),
            ('kf_short_out', (1.0, 0.0, 0.0), 0.0),
            ('kf_long_in', (0.0, 1.4, 0.0), 0.0),
        )
        store_rot.add_or_fuse_object(
            label='carpet',
            keyframe_id='kf_rot',
            local_xyz=[0.0, 0.0, 0.02],
            local_extent_xyz=(3.0, 0.6, 0.05),
            confidence=0.9,
            producer='sam3',
        )
        # 在世界 X=1.0（短轴外 0.7m）处必须拒绝，不得因轴向颠倒误判 0m！
        ver_short_out = store_rot.verify_stop_claim(
            [1.0, 0.0, 0.0],
            target_label='carpet',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_short_out',
        )
        self.assertFalse(ver_short_out.allowed)
        self.assertEqual(ver_short_out.reason, 'requires_current_frame_visual_confirmation')
        self.assertAlmostEqual(float(ver_short_out.distance_m), 0.7, places=2)
        # 在世界 Y=1.4（长轴内部 0m）处允许足印相交通过！
        ver_long_in = store_rot.verify_stop_claim(
            [0.0, 1.4, 0.0],
            target_label='carpet',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_long_in',
        )
        self.assertTrue(ver_long_in.allowed)
        self.assertEqual(ver_long_in.range_source, 'floor_footprint_overlap')

    def test_r4_p2_1_single_snapshot_distances_and_revision_exclude_unverified_kf_obs(self):
        """R4 P2-1：verify_stop_claim_with_snapshot 在同一快照返回距离与修订，绝不采信未校验或错类当前帧坐标。"""
        store = self._memory_store_with_keyframes(('kf0', (0.0, 0.0, 0.0)), ('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_or_fuse_object(
            label='chair', keyframe_id='kf0', local_xyz=[2.0, 0.0, 0.0], confidence=0.90, producer='sam3',
        )[0].object_id
        # 1) 在 kf1 写入未校验来源 opencode_vlm 的极近假坐标（0.30m）-> 被拒且绝不返回 0.30m。
        store._object_meta[oid].keyframe_verified_obs['kf1'] = (
            'chair', (0.30, 0.0, 0.0), 'opencode_vlm',
        )
        ver_unv, snap_unv = store.verify_stop_claim_with_snapshot(
            [0.0, 0.0, 0.0],
            target_label='chair',
            stop_radius_m=1.0,
            require_current_keyframe_id='kf1',
            excluded_producers=('opencode_vlm', 'opencode_vlm_unverified', 'agent_relabeled', 'unknown'),
        )
        self.assertFalse(ver_unv.allowed)
        self.assertEqual(ver_unv.reason, 'unverified_self_reported_evidence')
        self.assertIsNone(snap_unv['distances'])

        # 2) 在 kf1 写入可信来源但标签不匹配的假坐标（table @ 0.30m）-> 回退至已验节点坐标 2.0m 而非 0.30m。
        store._object_meta[oid].keyframe_verified_obs['kf1'] = (
            'table', (0.30, 0.0, 0.0), 'sam3',
        )
        ver, snap = store.verify_stop_claim_with_snapshot(
            [0.0, 0.0, 0.0],
            target_label='chair',
            stop_radius_m=1.0,
            require_current_keyframe_id='kf1',
            excluded_producers=('opencode_vlm', 'opencode_vlm_unverified', 'agent_relabeled', 'unknown'),
        )
        self.assertFalse(ver.allowed)
        self.assertEqual(ver.reason, 'requires_current_frame_visual_confirmation')
        self.assertEqual(snap['map_revision'], store.map_revision)
        self.assertAlmostEqual(float(snap['distances']['base_to_anchor_3d_m']), 2.0, places=3)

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
            daemon = HabitatWorldDaemon(sim=FakeSensorSim(), output_dir=Path(td), memory_backend="tree_graph")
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
            daemon = HabitatWorldDaemon(sim=FakeSensorSim(), output_dir=Path(td), memory_backend="tree_graph")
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
            daemon = HabitatWorldDaemon(sim=FakeSensorSim(), output_dir=Path(td), memory_backend="tree_graph")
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
            daemon = HabitatWorldDaemon(sim=FakeSensorSim(), output_dir=Path(td), memory_backend="tree_graph")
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
            daemon.events.ledger_ns = max(daemon.events.ledger_ns, t3_obs_ns)
            daemon.memory_views.mark_mutation()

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
