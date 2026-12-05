"""B1 + B3 + B4 跨队列延迟召回、断点续跑防篡改、汇总隔离与停前标定门控单元测试。"""

from __future__ import annotations

from typing import Any, Sequence

from b1_b3_b4_test_fixtures import *  # noqa: F401,F403
from b1_b3_b4_test_fixtures import (
    _SurroundDummySim,
    _ToolContext,
)


class TestB1B3B4ResumeAndRanking(unittest.TestCase):
    """验证跨队列召回、离线/续跑规格核对、汇总隔离与表面门标定校验。"""

    def test_deferred_cross_queue_ranking_resume_tamper_unreachable_skip_and_depth_gates(self) -> None:
        """覆盖跨队列分级召回排序、续跑全字段篡改、全不可达预跳过与实数/标定溢出拒停门控。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 5) 延迟扫描四级召回：同一 prompt "desk lamp" 下 exact(0.55) 胜过两帧提示词全词重合(0.95/0.92)，且 sofa/couch 同义、有序 > 无序
            d5 = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d5",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            kfs5: list[str] = []
            for idx5 in range(6):
                d5.sim.agents[0].pos_hab = (0.0, 0.0, -2.0 * idx5)
                d5.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
                kfs5.append(d5.current_kf_id or "")
            specs5 = (
                ("desk chair", "desk lamp", 0.95),
                ("desk chair", "desk lamp", 0.92),
                ("lamp on desk", "desk lamp", 0.88),
                ("wooden desk lamp", "desk lamp", 0.72),
                ("desk lamp", "desk lamp", 0.55),
                ("couch", "sofa", 0.51),
            )
            for idx5, (lbl5, qry5, sc5) in enumerate(specs5):
                obs5 = d5.causal_ledger.get_observation(kfs5[idx5])
                assert obs5 is not None
                ns5 = d5._next_event_ns(d5.memory.allocate_step_seq())
                d5.causal_ledger.record_deferred_discovery(
                    DeferredScanDiscovery(
                        discovery_id=f"def5_{idx5}",
                        observation_id=kfs5[idx5],
                        frame_id=obs5.frame_id,
                        timestamp_ns=obs5.timestamp_ns,
                        learned_ns=ns5,
                        query=qry5,
                        label=lbl5,
                        score=sc5,
                        box_px=(5, 5, 25, 25),
                        backend="sam3",
                        verified_instance_id=None,
                    )
                )
            ctx5 = _ToolContext(
                daemon=d5,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d5",
                frames_dir=root / "d5" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            q_lamp = handle_query_world(
                ctx5,
                ToolCall("ql", "query_world", {"query": "desk lamp", "as_of_ns": d5._last_ledger_ts_ns}),
            )
            self.assertFalse(q_lamp.is_error)
            self.assertEqual(q_lamp.payload["top_keyframes"][0]["keyframe_id"], kfs5[4])
            self.assertEqual(q_lamp.payload["deferred_vision_hits"][0]["keyframe_id"], kfs5[4])
            hits_order, _ = d5.deferred_scan_keyframes(
                "desk lamp",
                [{"keyframe_id": k} for k in kfs5[:5]],
                max_kfs=5,
                as_of_ns=d5._last_ledger_ts_ns,
            )
            self.assertEqual(
                [h["keyframe_id"] for h in hits_order[:3]],
                [kfs5[4], kfs5[3], kfs5[2]],
            )
            q_sofa = handle_query_world(
                ctx5,
                ToolCall("qs", "query_world", {"query": "sofa", "as_of_ns": d5._last_ledger_ts_ns}),
            )
            self.assertFalse(q_sofa.is_error)
            self.assertEqual(q_sofa.payload["top_keyframes"][0]["keyframe_id"], kfs5[5])
            self.assertEqual(q_sofa.payload["deferred_vision_hits"][0]["label"], "couch")

            # 5b) 跨队列限额抢占与实时检测器竞争：两张高分 desk chair 延迟帧绝不得在 max_kfs=2 下挤掉精确 desk lamp 普通实例帧，且 hit_rgbs[0] 同步对齐
            d5_cq = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d5_cq",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            kfs_cq: list[str] = []
            for idx_c in range(3):
                d5_cq.sim.agents[0].pos_hab = (0.0, 0.0, -2.0 * idx_c)
                d5_cq.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="desk lamp")
                kfs_cq.append(d5_cq.current_kf_id or "")
            for idx_c, sc_c in ((0, 0.95), (1, 0.92)):
                obs_c = d5_cq.causal_ledger.get_observation(kfs_cq[idx_c])
                assert obs_c is not None
                ns_c = d5_cq._next_event_ns(d5_cq.memory.allocate_step_seq())
                d5_cq.causal_ledger.record_deferred_discovery(
                    DeferredScanDiscovery(
                        discovery_id=f"def_cq_{idx_c}",
                        observation_id=kfs_cq[idx_c],
                        frame_id=obs_c.frame_id,
                        timestamp_ns=obs_c.timestamp_ns,
                        learned_ns=ns_c,
                        query="desk lamp",
                        label="desk chair",
                        score=sc_c,
                        box_px=(5, 5, 25, 25),
                        backend="sam3",
                        verified_instance_id=None,
                    )
                )
            obs_lamp_inst = d5_cq.causal_ledger.get_observation(kfs_cq[2])
            assert obs_lamp_inst is not None
            ns_inst_lamp = d5_cq._next_event_ns(d5_cq.memory.allocate_step_seq())
            d5_cq.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_cq_lamp",
                    instance_id="inst_cq_lamp",
                    observation_id=kfs_cq[2],
                    frame_id=obs_lamp_inst.frame_id,
                    timestamp_ns=obs_lamp_inst.timestamp_ns,
                    learned_ns=ns_inst_lamp,
                    local_center_xyz=(1.5, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.6),
                    label="desk lamp",
                    confidence=0.55,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            d5_cq._ledger_mutation_gen += 1
            d5_cq.sync_tree_graph_retriever()
            q_cq_mem = d5_cq.query_world_memory("desk lamp", top_k_keyframes=2)
            self.assertEqual(q_cq_mem["top_keyframes"][0]["keyframe_id"], kfs_cq[2])
            ctx_cq = _ToolContext(
                daemon=d5_cq,
                active_target_getter=lambda: "desk lamp",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d5_cq",
                frames_dir=root / "d5_cq" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            q_cq_tool = handle_query_world(
                ctx_cq,
                ToolCall("q_cq", "query_world", {"query": "desk lamp", "as_of_ns": d5_cq._last_ledger_ts_ns}),
            )
            self.assertFalse(q_cq_tool.is_error)
            self.assertEqual(q_cq_tool.payload["top_keyframes"][0]["keyframe_id"], kfs_cq[2])
            self.assertEqual(q_cq_tool.payload["deferred_vision_hits"][0]["keyframe_id"], kfs_cq[2])
            self.assertEqual(
                Path(q_cq_tool.images[0].path).resolve(),
                Path(obs_lamp_inst.rgb_ref).resolve(),  # type: ignore[arg-type]
            )

            # 实时检测器竞争与 hit_rgbs[0] 对齐
            class _LiveCompetingVis:
                def health(self) -> dict[str, Any]:
                    return {"ok": True, "backend": "sam3", "embed_model": ""}

                def segment_text(self, image: Any, _prompts: Sequence[str], **_kw: Any) -> list[VisionDetection]:
                    s_path = str(image)
                    if Path(obs_c_map[0].rgb_ref).name in s_path:
                        return [VisionDetection(label="desk chair", score=0.95, box_xyxy=(5, 5, 25, 25), backend="sam3")]
                    if Path(obs_c_map[1].rgb_ref).name in s_path:
                        return [VisionDetection(label="desk chair", score=0.92, box_xyxy=(5, 5, 25, 25), backend="sam3")]
                    return [VisionDetection(label="desk lamp", score=0.55, box_xyxy=(10, 10, 30, 30), backend="sam3")]

            d5_live = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d5_live",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            obs_c_map: list[Any] = []
            for idx_l in range(3):
                d5_live.sim.agents[0].pos_hab = (0.0, 0.0, -2.0 * idx_l)
                d5_live.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="desk lamp")
                obs_c_map.append(d5_live.causal_ledger.get_observation(d5_live.current_kf_id or ""))
            d5_live.vision_client = _LiveCompetingVis()  # type: ignore[assignment]
            d5_live.vision_ok = True
            d5_live.vision_has_seg = True
            hits_live, rgbs_live = d5_live.deferred_scan_keyframes(
                "desk lamp",
                [{"keyframe_id": o.observation_id} for o in obs_c_map],
                max_kfs=3,
            )
            self.assertEqual(hits_live[0]["keyframe_id"], obs_c_map[2].observation_id)
            self.assertEqual(rgbs_live[0], str(Path(obs_c_map[2].rgb_ref).resolve()))

            # 5b) 退役历史帧不挤占 max_kfs；同帧高分实例与低分 discovery 合并保留 box_px；14 个高分干扰物不挤出低分目标
            d5_evict = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d5_evict",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            kfs_ev: list[str] = []
            for idx_e in range(4):
                d5_evict.sim.agents[0].pos_hab = (0.0, 0.0, -2.0 * idx_e)
                d5_evict.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="desk lamp")
                kfs_ev.append(d5_evict.current_kf_id or "")
            assert d5_evict.causal_ledger is not None
            # A/B 曾关联 inst_evict (v=1, 0.99/0.98)，随后 D 以 v=2 (0.10) 闭合旧区间 -> A/B 仅留 history、不在 active observation_ids
            for idx_e, sc_e, ver_e in ((0, 0.99, 1), (1, 0.98, 1), (3, 0.10, 2)):
                obs_e = d5_evict.causal_ledger.get_observation(kfs_ev[idx_e])
                assert obs_e is not None
                ns_e = d5_evict._next_event_ns(d5_evict.memory.allocate_step_seq())
                d5_evict.causal_ledger.attach_instance_observation(
                    InstanceObservationLink(
                        link_id=f"link_ev_{idx_e}",
                        instance_id="inst_evict",
                        observation_id=kfs_ev[idx_e],
                        frame_id=obs_e.frame_id,
                        timestamp_ns=obs_e.timestamp_ns,
                        learned_ns=ns_e,
                        local_center_xyz=(1.0, 0.0, 0.0),
                        local_extent_xyz=(0.4, 0.4, 0.6),
                        label="desk lamp",
                        confidence=sc_e,
                        feature_model_ver="v1",
                        appearance_key=None,
                        action_epoch=0,
                        instance_version=ver_e,
                    )
                )
            obs_c_act = d5_evict.causal_ledger.get_observation(kfs_ev[2])
            assert obs_c_act is not None
            ns_c_act = d5_evict._next_event_ns(d5_evict.memory.allocate_step_seq())
            d5_evict.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_ev_active_c",
                    instance_id="inst_active_c",
                    observation_id=kfs_ev[2],
                    frame_id=obs_c_act.frame_id,
                    timestamp_ns=obs_c_act.timestamp_ns,
                    learned_ns=ns_c_act,
                    local_center_xyz=(1.5, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.6),
                    label="desk lamp",
                    confidence=0.55,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            # 同一帧 C 额外挂一条验证绑定到 inst_active_c 的低分 deferred discovery (0.10 + box_px)，最终保留 0.55 并记录框来源/时间
            ns_c_def = d5_evict._next_event_ns(d5_evict.memory.allocate_step_seq())
            d5_evict.causal_ledger.record_deferred_discovery(
                DeferredScanDiscovery(
                    discovery_id="def_ev_c_box",
                    observation_id=kfs_ev[2],
                    frame_id=obs_c_act.frame_id,
                    timestamp_ns=obs_c_act.timestamp_ns,
                    learned_ns=ns_c_def,
                    query="desk lamp",
                    label="desk lamp",
                    score=0.10,
                    box_px=(1, 2, 3, 4),
                    backend="sam3",
                    verified_instance_id="inst_active_c",
                )
            )
            d5_evict._ledger_mutation_gen += 1
            d5_evict.sync_tree_graph_retriever()
            hits_ev, _ = d5_evict.deferred_scan_keyframes(
                "desk lamp",
                [{"keyframe_id": k} for k in kfs_ev],
                max_kfs=2,
                as_of_ns=d5_evict._last_ledger_ts_ns,
                pose_revision=0,
            )
            self.assertEqual([h["keyframe_id"] for h in hits_ev], [kfs_ev[2], kfs_ev[3]])
            self.assertAlmostEqual(float(hits_ev[0]["score"]), 0.55, places=6)
            self.assertEqual(hits_ev[0].get("box_px"), [1, 2, 3, 4])
            self.assertEqual(hits_ev[0].get("box_source"), "verified_deferred_discovery")
            self.assertEqual(hits_ev[0].get("box_source_discovery_id"), "def_ev_c_box")
            self.assertEqual(hits_ev[0].get("box_learned_ns"), ns_c_def)

            # 同帧双同级目标（floor lamp 0.99 实例 + 未验证归属的 desk lamp 0.10 发现）与 1 实例 + 2 同标签同 learned_ns 发现查 lamp 时均保留独立条目
            d_ambig_frame = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_ambig_frame",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_ambig_frame.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="lamp")
            kf_st = d_ambig_frame.current_kf_id or ""
            assert d_ambig_frame.causal_ledger is not None
            obs_st = d_ambig_frame.causal_ledger.get_observation(kf_st)
            assert obs_st is not None
            ns_fl = d_ambig_frame._next_event_ns(d_ambig_frame.memory.allocate_step_seq())
            d_ambig_frame.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_floor_lamp",
                    instance_id="inst_floor_lamp",
                    observation_id=kf_st,
                    frame_id=obs_st.frame_id,
                    timestamp_ns=obs_st.timestamp_ns,
                    learned_ns=ns_fl,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 1.2),
                    label="floor lamp",
                    confidence=0.99,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            ns_dl = d_ambig_frame._next_event_ns(d_ambig_frame.memory.allocate_step_seq())
            d_ambig_frame.causal_ledger.record_deferred_discovery(
                DeferredScanDiscovery(
                    discovery_id="def_desk_lamp_unverified",
                    observation_id=kf_st,
                    frame_id=obs_st.frame_id,
                    timestamp_ns=obs_st.timestamp_ns,
                    learned_ns=ns_dl,
                    query="lamp",
                    label="desk lamp",
                    score=0.10,
                    box_px=(10, 20, 30, 40),
                    backend="sam3",
                    verified_instance_id=None,
                )
            )
            d_ambig_frame._ledger_mutation_gen += 1
            d_ambig_frame.sync_tree_graph_retriever()
            hits_st, _ = d_ambig_frame.deferred_scan_keyframes(
                "lamp",
                [{"keyframe_id": kf_st}],
                max_kfs=1,
                as_of_ns=d_ambig_frame._last_ledger_ts_ns,
                pose_revision=0,
            )
            self.assertEqual(len(hits_st), 2)
            self.assertEqual(hits_st[0]["label"], "floor lamp")
            self.assertAlmostEqual(float(hits_st[0]["score"]), 0.99, places=6)
            self.assertNotIn("box_px", hits_st[0])
            self.assertEqual(hits_st[1]["label"], "desk lamp")
            self.assertAlmostEqual(float(hits_st[1]["score"]), 0.10, places=6)
            self.assertEqual(hits_st[1].get("box_px"), [10, 20, 30, 40])

            # 同帧 1 个未框 lamp 实例 + 2 个同标签同 learned_ns 未绑定 lamp 发现 (0.40/0.30)：
            # 覆盖实例最高 (0.99)、发现最高 (0.20 vs 0.40/0.30) 与同分并列 (0.40 vs 0.40/0.30) 三种排序，全部必留 3 条（2 框发现 + 1 无框实例）
            for ord_tag, inst_sc in (("inst_top", 0.99), ("disc_top", 0.20), ("tie", 0.40)):
                d_dual_disc = HabitatWorldDaemon(
                    sim=_SurroundDummySim(use_sensor_states=True),
                    output_dir=root / f"d_dual_disc_{ord_tag}",
                    vision_client=None,
                    memory_backend="tree_graph",
                    ingest_views="front",
                )
                d_dual_disc.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="lamp")
                kf_dd = d_dual_disc.current_kf_id or ""
                assert d_dual_disc.causal_ledger is not None
                obs_dd = d_dual_disc.causal_ledger.get_observation(kf_dd)
                assert obs_dd is not None
                ns_dd = d_dual_disc._next_event_ns(d_dual_disc.memory.allocate_step_seq())
                d_dual_disc.causal_ledger.attach_instance_observation(
                    InstanceObservationLink(
                        link_id=f"link_lamp_single_{ord_tag}",
                        instance_id=f"inst_lamp_single_{ord_tag}",
                        observation_id=kf_dd,
                        frame_id=obs_dd.frame_id,
                        timestamp_ns=obs_dd.timestamp_ns,
                        learned_ns=ns_dd,
                        local_center_xyz=(1.0, 0.0, 0.0),
                        local_extent_xyz=(0.4, 0.4, 1.0),
                        label="lamp",
                        confidence=inst_sc,
                        feature_model_ver="v1",
                        appearance_key=None,
                        action_epoch=0,
                        instance_version=1,
                    )
                )
                for disc_tag, sc_dd, bpx_dd in (
                    (f"def_lamp_a_{ord_tag}", 0.40, (1, 1, 10, 10)),
                    (f"def_lamp_b_{ord_tag}", 0.30, (20, 20, 30, 30)),
                ):
                    d_dual_disc.causal_ledger.record_deferred_discovery(
                        DeferredScanDiscovery(
                            discovery_id=disc_tag,
                            observation_id=kf_dd,
                            frame_id=obs_dd.frame_id,
                            timestamp_ns=obs_dd.timestamp_ns,
                            learned_ns=ns_dd,
                            query="lamp",
                            label="lamp",
                            score=sc_dd,
                            box_px=bpx_dd,
                            backend="sam3",
                            verified_instance_id=None,
                        )
                    )
                d_dual_disc._ledger_mutation_gen += 1
                d_dual_disc.sync_tree_graph_retriever()
                hits_dd, _ = d_dual_disc.deferred_scan_keyframes(
                    "lamp",
                    [{"keyframe_id": kf_dd}],
                    max_kfs=1,
                    as_of_ns=d_dual_disc._last_ledger_ts_ns,
                    pose_revision=0,
                )
                self.assertEqual(len(hits_dd), 3, msg=ord_tag)
                boxed_dd = [h for h in hits_dd if "box_px" in h]
                unboxed_dd = [h for h in hits_dd if "box_px" not in h]
                self.assertEqual(len(boxed_dd), 2, msg=ord_tag)
                self.assertEqual(len(unboxed_dd), 1, msg=ord_tag)
                self.assertAlmostEqual(float(unboxed_dd[0]["score"]), round(inst_sc, 2), places=6, msg=ord_tag)
                self.assertEqual([h.get("box_px") for h in boxed_dd], [[1, 1, 10, 10], [20, 20, 30, 30]], msg=ord_tag)
                if ord_tag == "inst_top":
                    self.assertNotIn("box_px", hits_dd[0])
                elif ord_tag == "disc_top":
                    self.assertEqual(hits_dd[0].get("box_px"), [1, 1, 10, 10])
                    self.assertNotIn("box_px", hits_dd[2])
                else:
                    self.assertEqual(hits_dd[0].get("box_px"), [1, 1, 10, 10])
                    self.assertNotIn("box_px", hits_dd[1])
                    self.assertEqual(hits_dd[2].get("box_px"), [20, 20, 30, 30])

            # 14 个高视觉相似度且近距离 lamp 干扰实例与 1 个 desk lamp 共享同一 feature_model_ver="v1"、前缀与区域提示：
            # 仅改变 top_k (10 vs 64/全池)，分别断言窄池落选、query_world_memory 召回、emit_deltas 截断为 5
            d_crowd = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_crowd",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_crowd.feature_model_ver = "v1"
            kfs_cr: list[str] = []
            for idx_r in range(15):
                d_crowd.sim.agents[0].pos_hab = (0.0, 0.0, -1.5 * idx_r)
                d_crowd.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="desk lamp")
                kfs_cr.append(d_crowd.current_kf_id or "")
            assert d_crowd.causal_ledger is not None
            for idx_r in range(14):
                obs_r = d_crowd.causal_ledger.get_observation(kfs_cr[idx_r])
                assert obs_r is not None
                ns_r = d_crowd._next_event_ns(d_crowd.memory.allocate_step_seq())
                vec = [1.0, 0.05 * (idx_r + 1), 0.0, 0.0]
                app_k, _ = d_crowd.causal_ledger.attach_appearance_embedding(
                    kfs_cr[idx_r],
                    obs_r.frame_id,
                    "v1",
                    vec,
                    produced_ns=ns_r,
                    crop_id=f"cr_{idx_r}",
                    source_label="lamp",
                )
                d_crowd.causal_ledger.attach_instance_observation(
                    InstanceObservationLink(
                        link_id=f"link_cr_{idx_r}",
                        instance_id=f"inst_cr_lamp_{idx_r}",
                        observation_id=kfs_cr[idx_r],
                        frame_id=obs_r.frame_id,
                        timestamp_ns=obs_r.timestamp_ns,
                        learned_ns=ns_r,
                        local_center_xyz=(0.5, 0.0, 0.0),
                        local_extent_xyz=(0.5, 0.5, 0.8),
                        label="lamp",
                        confidence=0.95,
                        feature_model_ver="v1",
                        appearance_key=app_k,
                        action_epoch=0,
                        instance_version=1,
                    )
                )
            obs_cr_lamp = d_crowd.causal_ledger.get_observation(kfs_cr[14])
            assert obs_cr_lamp is not None
            ns_cr_lamp = d_crowd._next_event_ns(d_crowd.memory.allocate_step_seq())
            app_target_k, _ = d_crowd.causal_ledger.attach_appearance_embedding(
                kfs_cr[14],
                obs_cr_lamp.frame_id,
                "v1",
                (0.0, 1.0, 0.0, 0.0),
                produced_ns=ns_cr_lamp,
                crop_id="cr_target",
                source_label="desk lamp",
            )
            d_crowd.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_cr_lamp",
                    instance_id="inst_cr_lamp",
                    observation_id=kfs_cr[14],
                    frame_id=obs_cr_lamp.frame_id,
                    timestamp_ns=obs_cr_lamp.timestamp_ns,
                    learned_ns=ns_cr_lamp,
                    local_center_xyz=(1.2, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.6),
                    label="desk lamp",
                    confidence=0.60,
                    feature_model_ver="v1",
                    appearance_key=app_target_k,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            d_crowd._ledger_mutation_gen += 1
            d_crowd.sync_tree_graph_retriever()
            assert d_crowd.tree_retriever is not None
            q_vec = [1.0, 0.0, 0.0, 0.0]
            eff_cr_ns = int(d_crowd._last_ledger_ts_ns)
            ret_narrow = d_crowd.tree_retriever.retrieve(
                "desk lamp",
                query_visual_vec=q_vec,
                feature_model_ver="v1",
                query_world_xyz=[0.0, 0.0, 0.0],
                region_hints=(),
                floor_hints=(),
                as_of_ns=eff_cr_ns,
                pose_revision=0,
                max_hops=2,
                top_k=10,
                emit_deltas=False,
            )
            self.assertFalse(any(c.label == "desk lamp" for c in ret_narrow.candidates))
            q_cr = d_crowd.query_world_memory(
                "desk lamp",
                query_embedding=q_vec,
                robot_xyz=[0.0, 0.0, 0.0],
                region_hints=(),
                floor_hints=(),
                as_of_ns=eff_cr_ns,
                pose_revision=0,
                top_k_keyframes=5,
            )
            self.assertEqual(q_cr["top_keyframes"][0]["keyframe_id"], kfs_cr[14])
            self.assertEqual(q_cr["top_objects"][0]["label"], "desk lamp")
            self.assertLessEqual(int(q_cr["emitted_deltas_count"]), 12)
            ret_cr = d_crowd.tree_retriever.retrieve(
                "desk lamp",
                query_visual_vec=q_vec,
                feature_model_ver="v1",
                query_world_xyz=[0.0, 0.0, 0.0],
                region_hints=(),
                floor_hints=(),
                as_of_ns=eff_cr_ns,
                pose_revision=0,
                max_hops=2,
                top_k=64,
                emit_deltas=True,
                max_emit_deltas=5,
            )
            self.assertEqual(len(ret_cr.emitted_deltas), 5)
            self.assertTrue(any(c.label == "desk lamp" for c in ret_cr.candidates))

            # 6) 断点续跑校验：completed+skipped 正例复用；删 valid_gt、改 headline_metrics/episode SR、10**500 溢出 JSON 均拒绝/不崩溃重跑
            ep_scene = root / "scene_6.glb"
            ep_scene.write_bytes(b"g")
            ep_cfg = root / "cfg_6.json"
            ep_cfg.write_text("{}", encoding="utf-8")
            class _LocalZeroChat:
                model = "mock"

                def clone_for_session(self) -> "_LocalZeroChat":
                    return self

            ep6 = official.OfficialEpisodeSpec(
                benchmark="objectnav_v2",
                episode_id="ep_6",
                scene_id=str(ep_scene),
                scene_code="sc6",
                scene_dataset_config=str(ep_cfg),
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=(
                    official.OfficialSubtaskGoal(
                        subtask_index=0,
                        subtask_id="sub_1",
                        target_category="chair",
                        goal_type="objectnav",
                        instruction="Find chair",
                        official_geodesic_m=1.0,
                        official_euclidean_m=1.0,
                        closest_goal_object_id="g1",
                        goals=(
                            official.OfficialGoalObject(
                                object_id="g1",
                                category="chair",
                                position_hab=(0.0, 0.0, -1.0),
                                view_points_hab=((0.0, 0.0, -1.0),),
                            ),
                        ),
                        stop_radius_m=1.2,
                    ),
                    official.OfficialSubtaskGoal(
                        subtask_index=1,
                        subtask_id="sub_2",
                        target_category="chair",
                        goal_type="objectnav",
                        instruction="Find chair 2",
                        goals=(),
                        stop_radius_m=1.2,
                    ),
                ),
            )

            class _ResumeRunner:
                runs = 0

                def __init__(self, **_kw: Any) -> None:
                    pass

                def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                    _ResumeRunner.runs += 1
                    return {
                        "status": "ok",
                        "observed_ingest_view_names": ["front"],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                        "subtasks": [
                            {
                                "subtask_id": subtasks[0].subtask_id,
                                "valid_gt": True,
                                "stop_called": True,
                                "optimal_geodesic_m": 1.0,
                                "traveled_m": 1.0,
                                "first_stop_traveled_m": 1.0,
                                "first_stop_gt_geo_m": 0.1,
                                "end_gt_geo_m": 0.1,
                                "first_stop_status": "reachable",
                                "sr": 1.0,
                                "osr": 1.0,
                                "spl": 1.0,
                                "first_stop_sr": 1.0,
                            },
                            {
                                "subtask_id": subtasks[1].subtask_id,
                                "valid_gt": False,
                                "skipped_reason": "missing_gt",
                                "stop_called": False,
                                "steps_used": 0,
                                "traveled_m": 0.0,
                                "first_stop_attempted": False,
                                "first_stop_status": "not_attempted",
                            },
                        ],
                    }

            res_dir = root / "resume_6"
            with patch.object(official, "resolve_scene_path", return_value=str(ep_scene)), patch.object(
                official, "SharedHabitatSceneHost", lambda **_kw: nullcontext()
            ), patch.object(official, "official_subtask_to_private_gt", return_value={}):
                official.run_official_benchmark(
                    [ep6],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=res_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    runner_factory_override=_ResumeRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ResumeRunner.runs, 1)
                official.run_official_benchmark(
                    [ep6],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=res_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_ResumeRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ResumeRunner.runs, 1)

                art6 = next((res_dir / "episodes").rglob("*.json"))
                base_doc = json.loads(art6.read_text(encoding="utf-8"))

                def _assert_tamper_reruns(tampered_payload: str | dict[str, Any], exp_runs: int) -> None:
                    art6.write_text(
                        tampered_payload if isinstance(tampered_payload, str) else json.dumps(tampered_payload),
                        encoding="utf-8",
                    )
                    official.run_official_benchmark(
                        [ep6],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=res_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=True,
                        runner_factory_override=_ResumeRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(_ResumeRunner.runs, exp_runs)

                # 基于同一份未经篡改的“完成+缺失真值”双子任务回执做逐字段单点变异，全部必须拒用并触发重跑
                # (a) 删完成行 valid_gt
                m1 = copy.deepcopy(base_doc)
                m1["subtasks"][0].pop("valid_gt")
                _assert_tamper_reruns(m1, 2)
                # (b) 把 missing_gt 行 [1] 的 valid_gt=False 改成 True
                m2 = copy.deepcopy(base_doc)
                m2["subtasks"][1]["valid_gt"] = True
                _assert_tamper_reruns(m2, 3)
                # (c) 子任务 official_geodesic_m=10**400（JSON 溢出整数字段不得在汇总崩溃）
                m3 = copy.deepcopy(base_doc)
                m3["subtasks"][0]["official_geodesic_m"] = 10**400
                _assert_tamper_reruns(m3, 4)
                # (d) 子任务 first_stop_radius_flags=[1]（嵌套类型错误不得在评分器抛 AttributeError）
                m4 = copy.deepcopy(base_doc)
                m4["subtasks"][0]["first_stop_radius_flags"] = [1]
                _assert_tamper_reruns(m4, 5)
                # (e) 删除整集 episode_headline_sr
                m5 = copy.deepcopy(base_doc)
                m5.pop("episode_headline_sr")
                _assert_tamper_reruns(m5, 6)
                # (f) 子任务 sr 改成 1e-12 企图绕过正值校验
                m6 = copy.deepcopy(base_doc)
                m6["subtasks"][0]["sr"] = 1e-12
                _assert_tamper_reruns(m6, 7)
                # (g) 篡改子任务 headline_metrics.sr
                m7 = copy.deepcopy(base_doc)
                m7["subtasks"][0]["headline_metrics"]["sr"] = 0.0
                _assert_tamper_reruns(m7, 8)
                # (h) 篡改整集 episode_all_subtasks_sr_1_0m（由 0.0 改 1.0）
                m8 = copy.deepcopy(base_doc)
                m8["episode_all_subtasks_sr_1_0m"] = 1.0
                _assert_tamper_reruns(m8, 9)
                # (i) 含 10**500 溢出数值的损坏 JSON 不得崩溃批量运行，直接重跑该 episode
                _assert_tamper_reruns(
                    '{"status":"ok","scene_id":' + json.dumps(str(ep_scene))
                    + ',"episode_id":"ep_6","subtasks":[{"subtask_id":"sub_1","valid_gt":true,"stop_called":true,"optimal_geodesic_m":'
                    + ("9" * 500) + '}]}',
                    10,
                )
                # (j) 合法 GT 子任务伪报 missing_gt、缺 benchmark、整数 scene_code、缺 goal_type、任意 skipped_reason 均必须拒绝续跑
                m_missing_gt = copy.deepcopy(base_doc)
                m_missing_gt["subtasks"][0]["valid_gt"] = False
                m_missing_gt["subtasks"][0]["skipped_reason"] = "missing_gt"
                m_missing_gt["subtasks"][0]["stop_called"] = False
                _assert_tamper_reruns(m_missing_gt, 11)

                m_no_bench = copy.deepcopy(base_doc)
                m_no_bench.pop("benchmark", None)
                _assert_tamper_reruns(m_no_bench, 12)

                m_int_sc = copy.deepcopy(base_doc)
                m_int_sc["scene_code"] = 123
                _assert_tamper_reruns(m_int_sc, 13)

                m_no_goal_type = copy.deepcopy(base_doc)
                m_no_goal_type["subtasks"][0].pop("goal_type", None)
                _assert_tamper_reruns(m_no_goal_type, 14)

                m_arb_skip = copy.deepcopy(base_doc)
                m_arb_skip["subtasks"][0]["skipped_reason"] = "arbitrary_skip"
                m_arb_skip["subtasks"][0]["stop_called"] = False
                _assert_tamper_reruns(m_arb_skip, 15)

                # (k) 离线 replay_run_directory 遇以下任一篡改均必须标 corrupt 且不计入成功
                for off_tag, off_mut_fn in (
                    ("str_bool_flag", lambda d: d["subtasks"][0].__setitem__("first_stop_radius_flags", {"vp_geo_0_25m": "false"})),
                    ("null_valid_gt", lambda d: d["subtasks"][0].__setitem__("valid_gt", None)),
                    ("false_missing_gt", lambda d: (
                        d["subtasks"][0].__setitem__("valid_gt", False),
                        d["subtasks"][0].__setitem__("skipped_reason", "missing_gt"),
                        d["subtasks"][0].__setitem__("stop_called", False),
                        d["subtasks"][0].__setitem__("sr", 0.0),
                        d["subtasks"][0].__setitem__("osr", 0.0),
                        d["subtasks"][0].__setitem__("spl", 0.0),
                        d["subtasks"][0].__setitem__("first_stop_sr", 0.0),
                    )),
                    ("tamper_opt_geo", lambda d: d["subtasks"][0].__setitem__("official_geodesic_m", 99.0)),
                    ("tamper_goal_type", lambda d: d["subtasks"][0].__setitem__("goal_type", "eqa")),
                    ("missing_status", lambda d: d.pop("status", None)),
                ):
                    m_off = copy.deepcopy(base_doc)
                    off_mut_fn(m_off)
                    art6.write_text(json.dumps(m_off), encoding="utf-8")
                    rep_off_bad = replay_run_directory(res_dir)
                    self.assertTrue(rep_off_bad["denominator_reconciliation"]["reports_corrupt"], msg=off_tag)
                    self.assertEqual(rep_off_bad["denominator_reconciliation"]["subtasks_included"], 0, msg=off_tag)
                art6.write_text(json.dumps(base_doc), encoding="utf-8")

                # (l) 两集批次（ep6 成功 + ep6_bad 真实未 STOP 零分行）与直接调用 summarize_official_benchmark_records 隔离坏集对账
                ep6_bad = official.OfficialEpisodeSpec(
                    benchmark=ep6.benchmark,
                    episode_id="ep_6_bad",
                    scene_id=ep6.scene_id,
                    scene_code=ep6.scene_code,
                    scene_dataset_config=ep6.scene_dataset_config,
                    start_position_hab=ep6.start_position_hab,
                    start_rotation_xyzw=ep6.start_rotation_xyzw,
                    subtasks=ep6.subtasks,
                )

                class _MixedZeroNoStopRunner:
                    runs = 0

                    def __init__(self, **_kw: Any) -> None:
                        pass

                    def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                        _MixedZeroNoStopRunner.runs += 1
                        sub_rows = [
                            {
                                "subtask_id": subtasks[0].subtask_id,
                                "valid_gt": True,
                                "stop_called": False,
                                "optimal_geodesic_m": 1.0,
                                "traveled_m": 1.0,
                                "end_gt_geo_m": 2.0,
                                "first_stop_attempted": False,
                                "first_stop_status": "not_attempted",
                                "termination_reason": "max_turns_reached",
                                "sr": 0.0,
                                "osr": 0.0,
                                "spl": 0.0,
                                "first_stop_sr": 0.0,
                            }
                        ]
                        if len(subtasks) > 1:
                            sub_rows.append(
                                {
                                    "subtask_id": subtasks[1].subtask_id,
                                    "valid_gt": False,
                                    "skipped_reason": "missing_gt",
                                    "stop_called": False,
                                    "steps_used": 0,
                                    "traveled_m": 0.0,
                                    "first_stop_attempted": False,
                                    "first_stop_status": "not_attempted",
                                }
                            )
                        return {
                            "status": "ok",
                            "observed_ingest_view_names": ["front"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                            "subtasks": sub_rows,
                        }

                two_dir = root / "resume_two_6"
                official.run_official_benchmark(
                    [ep6, ep6_bad],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=two_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    runner_factory_override=_MixedZeroNoStopRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_MixedZeroNoStopRunner.runs, 2)
                art_good_two = next(p for p in (two_dir / "episodes").rglob("*.json") if p.name.endswith("_ep_6.json") or p.name == "ep_6.json")
                art_bad = next(p for p in (two_dir / "episodes").rglob("*.json") if "ep_6_bad" in p.name)
                good_rec_doc = json.loads(art_good_two.read_text(encoding="utf-8"))
                bad_base = json.loads(art_bad.read_text(encoding="utf-8"))

                # 直接调用 summarize_official_benchmark_records([good, bad])：good 取真 STOP 命中回执(base_doc)，bad 取真未 STOP 零分行并单点损坏
                pure_good_sum = official.summarize_official_benchmark_records(
                    [base_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=2,
                )
                good_upper = copy.deepcopy(base_doc)
                good_upper["status"] = "OK"
                upper_sum = official.summarize_official_benchmark_records(
                    [good_upper],
                    benchmark="objectnav_v2",
                    total_target_episodes=2,
                )
                self.assertEqual(upper_sum["episodes_completed_ok"], pure_good_sum["episodes_completed_ok"])
                self.assertEqual(upper_sum["completed_ok_episode_sr_1_0m"], pure_good_sum["completed_ok_episode_sr_1_0m"])
                self.assertEqual(upper_sum["headline_metrics"], pure_good_sum["headline_metrics"])

                for bad_tag_sum, bad_mut in (
                    ("overflow_opt_geo", lambda d: d["subtasks"][0].__setitem__("optimal_geodesic_m", 10**400)),
                    ("null_ep_sr", lambda d: d.__setitem__("episode_all_subtasks_sr_1_0m", None)),
                    ("bad_vlm_calls", lambda d: d.__setitem__("vlm_region_summary_metrics", {"calls": "bad"})),
                    ("non_mapping_subtask", lambda d: d.__setitem__("subtasks", [d["subtasks"][0], 123])),
                    ("null_subtasks", lambda d: d.__setitem__("subtasks", None)),
                    ("empty_subtasks_ok", lambda d: (d.__setitem__("subtasks", []), d.__setitem__("subtasks_count", 0))),
                    ("bad_ep_sr_3", lambda d: d.__setitem__("episode_all_subtasks_sr_1_0m", 3.0)),
                    ("neg_vlm_calls", lambda d: d.__setitem__("vlm_region_summary_metrics", {"calls": -1})),
                ):
                    bad_case = copy.deepcopy(bad_base)
                    bad_case["vlm_region_summary_metrics"] = {"calls": 7}
                    bad_mut(bad_case)
                    dir_sum = official.summarize_official_benchmark_records(
                        [base_doc, bad_case],
                        benchmark="objectnav_v2",
                        total_target_episodes=2,
                    )
                    self.assertEqual(dir_sum["episodes_completed_ok"], 1, msg=bad_tag_sum)
                    self.assertEqual(dir_sum["episodes_corrupt"], 1, msg=bad_tag_sum)
                    self.assertEqual(dir_sum["corrupt_episodes"][0]["episode_id"], "ep_6_bad", msg=bad_tag_sum)
                    self.assertEqual(dir_sum["headline_metrics"]["n_included_ok"], 1, msg=bad_tag_sum)
                    self.assertEqual(dir_sum["headline_metrics"]["sr_completed_ok"], 1.0, msg=bad_tag_sum)
                    self.assertEqual(dir_sum["headline_metrics"], pure_good_sum["headline_metrics"], msg=bad_tag_sum)
                    self.assertEqual(dir_sum["vp_geo_0_1m"], pure_good_sum["vp_geo_0_1m"], msg=bad_tag_sum)
                    self.assertEqual(
                        dir_sum["completed_ok_episode_sr_1_0m"],
                        pure_good_sum["completed_ok_episode_sr_1_0m"],
                        msg=bad_tag_sum,
                    )
                    self.assertEqual(
                        dir_sum["vlm_region_summary_metrics"],
                        pure_good_sum["vlm_region_summary_metrics"],
                        msg=bad_tag_sum,
                    )
                    self.assertEqual(
                        dir_sum["observed_ingest_view_names"],
                        pure_good_sum["observed_ingest_view_names"],
                        msg=bad_tag_sum,
                    )

                # 仅删双子任务 front 回执第 2 个 missing_gt 行的 first_stop_status：官方生成、真 ok 缓存命中后单删键续跑、直接汇总、无计划回放与有计划回放必须全部拦截
                class _MissingFsRunner(_ResumeRunner):
                    def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                        out = super().run_sequential_episode(subtasks, **_kw)
                        out["subtasks"][1].pop("first_stop_status", None)
                        return out

                gen_fs_dir = root / "gen_missing_fs"
                sum_gen_fs = official.run_official_benchmark(
                    [ep6],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=gen_fs_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    runner_factory_override=_MissingFsRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(sum_gen_fs["episodes_crashed"], 1)
                gen_fs_doc = json.loads(next((gen_fs_dir / "episodes").rglob("*.json")).read_text(encoding="utf-8"))
                self.assertEqual(
                    gen_fs_doc.get("error"),
                    "invalid_skipped_subtask:missing_first_stop_status_on_skipped",
                )

                # 先生成完好 status="ok" 目录，原样续跑验证计数不变，再保持 status="ok" 仅删 first_stop_status 验证续跑重跑并恢复该键
                ok_fs_dir = root / "ok_resume_fs"
                official.run_official_benchmark(
                    [ep6],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=ok_fs_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    runner_factory_override=_ResumeRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                prev_resume_cnt = _ResumeRunner.runs
                sum_ok_fs_hit = official.run_official_benchmark(
                    [ep6],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=ok_fs_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_ResumeRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ResumeRunner.runs, prev_resume_cnt)
                self.assertEqual(sum_ok_fs_hit["episodes_completed_ok"], 1)

                ok_fs_art = next((ok_fs_dir / "episodes").rglob("*.json"))
                ok_fs_bad = json.loads(ok_fs_art.read_text(encoding="utf-8"))
                self.assertEqual(ok_fs_bad["status"], "ok")
                ok_fs_bad["subtasks"][1].pop("first_stop_status", None)
                ok_fs_art.write_text(json.dumps(ok_fs_bad), encoding="utf-8")
                sum_ok_fs_rerun = official.run_official_benchmark(
                    [ep6],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=ok_fs_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_ResumeRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ResumeRunner.runs, prev_resume_cnt + 1)
                self.assertEqual(sum_ok_fs_rerun["episodes_completed_ok"], 1)
                ok_fs_restored = json.loads(ok_fs_art.read_text(encoding="utf-8"))
                self.assertEqual(ok_fs_restored["subtasks"][1].get("first_stop_status"), "not_attempted")
                bad_fs_only = copy.deepcopy(good_rec_doc)
                bad_fs_only["subtasks"][1].pop("first_stop_status", None)
                sum_fs_only = official.summarize_official_benchmark_records(
                    [bad_fs_only],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_fs_only["episodes_corrupt"], 1)
                planless_fs_dir = root / "planless_fs_dir"
                (planless_fs_dir / "ep_fs").mkdir(parents=True)
                (planless_fs_dir / "ep_fs" / "habitat_eval_report.json").write_text(
                    json.dumps(bad_fs_only),
                    encoding="utf-8",
                )
                rep_planless_fs = replay_run_directory(planless_fs_dir)
                self.assertTrue(rep_planless_fs["denominator_reconciliation"]["reports_corrupt"])

                # 官方 crashed 非最小占位回执若保留 skipped_reason 与规格但删 first_stop_status，直接汇总与回放也必拒认
                bad_crashed_skip = copy.deepcopy(good_rec_doc)
                bad_crashed_skip["status"] = "crashed"
                bad_crashed_skip["subtasks"][1].pop("first_stop_status", None)
                self.assertEqual(
                    official.summarize_official_benchmark_records(
                        [bad_crashed_skip],
                        benchmark="objectnav_v2",
                        total_target_episodes=1,
                    )["episodes_corrupt"],
                    1,
                )
                art_good_two.write_text(json.dumps(bad_crashed_skip), encoding="utf-8")
                self.assertTrue(replay_run_directory(two_dir)["denominator_reconciliation"]["reports_corrupt"])

                # 保留 status="ok"、总里程与 subtasks_count，把有效 GT 行缩为 3 键最小占位并制造视角缺失：有/无计划两路均必进 reports_corrupt 且零崩溃
                ok_shrunk_parity = copy.deepcopy(good_rec_doc)
                ok_shrunk_parity["ingest_views"] = "surround4"
                ok_shrunk_parity["observed_ingest_view_names"] = ["front"]
                if isinstance(ok_shrunk_parity.get("run_config"), dict):
                    rc_sh = dict(ok_shrunk_parity["run_config"])
                    rc_sh["ingest_views"] = "surround4"
                    rc_sh.pop("fingerprint_sha256", None)
                    import hashlib as _hashlib

                    rc_sh["fingerprint_sha256"] = _hashlib.sha256(
                        json.dumps(rc_sh, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    ok_shrunk_parity["run_config"] = rc_sh
                ok_shrunk_parity["subtasks"] = [
                    {
                        "subtask_id": "sub_1",
                        "valid_gt": True,
                        "termination_reason": "timeout",
                    },
                    copy.deepcopy(good_rec_doc["subtasks"][1]),
                ]
                art_good_two.write_text(json.dumps(ok_shrunk_parity), encoding="utf-8")
                rep_ok_shrunk = replay_run_directory(two_dir)
                self.assertTrue(rep_ok_shrunk["denominator_reconciliation"]["reports_corrupt"])
                self.assertEqual(rep_ok_shrunk["denominator_reconciliation"]["scenes_crashed"], 0)
                self.assertEqual(rep_ok_shrunk["splits"]["all"]["overall"]["n_crashed"], 0)
                planless_shrunk_dir = root / "planless_shrunk_dir"
                (planless_shrunk_dir / "ep_sh").mkdir(parents=True)
                (planless_shrunk_dir / "ep_sh" / "habitat_eval_report.json").write_text(
                    json.dumps(ok_shrunk_parity),
                    encoding="utf-8",
                )
                rep_planless_shrunk = replay_run_directory(planless_shrunk_dir)
                self.assertTrue(rep_planless_shrunk["denominator_reconciliation"]["reports_corrupt"])
                self.assertEqual(rep_planless_shrunk["denominator_reconciliation"]["scenes_crashed"], 0)
                self.assertEqual(rep_planless_shrunk["splits"]["all"]["overall"]["n_crashed"], 0)

                # 1) 裁剪子任务却保留双子任务冻结 run_config.subtask_ids 的回执，必须在离线无计划回放与在线汇总双入口均判 corrupt 且 n_crashed=0
                from dataclasses import replace as _dc_replace
                import hashlib as _hashlib2

                clipped_win_doc = copy.deepcopy(base_doc)
                clipped_win_doc["subtasks"] = [copy.deepcopy(base_doc["subtasks"][0])]
                clipped_win_doc["subtasks_count"] = 1
                clipped_win_doc["episode_all_subtasks_sr_0_25m"] = 1.0
                clipped_win_doc["episode_all_subtasks_sr_1_0m"] = 1.0
                clipped_win_doc["episode_headline_sr"] = 1.0
                clipped_dir = root / "clipped_frozen_subtask_ids"
                (clipped_dir / "episodes" / "sc6").mkdir(parents=True, exist_ok=True)
                (clipped_dir / "episodes" / "sc6" / "ep_6.json").write_text(
                    json.dumps(clipped_win_doc),
                    encoding="utf-8",
                )
                rep_clipped = replay_run_directory(clipped_dir)
                self.assertTrue(rep_clipped["denominator_reconciliation"]["reports_corrupt"])
                self.assertEqual(rep_clipped["denominator_reconciliation"]["scenes_crashed"], 0)
                self.assertEqual(rep_clipped["splits"]["all"]["overall"]["n_crashed"], 0)
                sum_clipped = official.summarize_official_benchmark_records(
                    [clipped_win_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_clipped["episodes_corrupt"], 1)
                self.assertEqual(sum_clipped["episodes_completed_ok"], 0)
                self.assertEqual(sum_clipped["episodes_crashed"], 0)

                # 2) 用真实单任务规格 + 正式 run_official_benchmark 入口生成完整 100% 满分正例 full_win_doc，并验证同夹具缓存命中
                import hashlib as _hashlib2

                ep_single = _dc_replace(
                    ep6,
                    episode_id="ep_single",
                    subtasks=(ep6.subtasks[0],),
                )
                raw_single_win = {
                    "subtasks": [copy.deepcopy(base_doc["subtasks"][0])],
                    "total_traveled_m": float(base_doc["total_traveled_m"]),
                    "sr": 1.0,
                    "first_stop_sr": 1.0,
                    "osr": 1.0,
                    "spl": 1.0,
                    "wall_s": 0.5,
                    "false_stops": 0,
                    "total_primitives": 1,
                    "observed_ingest_view_names": ["front"],
                    "missing_ingest_view_names": [],
                    "incomplete_surround_frames": 0,
                    "vlm_region_summary_metrics": {"calls": 0, "skipped_budget": 0, "prompt_tokens": 0, "completion_tokens": 0},
                    "dual_radius_summary": {"n_included": 1},
                }
                single_dir = root / "official_single_win"
                single_runs = [0]

                class _SingleWinOfficialRunner(_ResumeRunner):
                    def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                        single_runs[0] += 1
                        return copy.deepcopy(raw_single_win)

                official.run_official_benchmark(
                    [ep_single],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=single_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    runner_factory_override=_SingleWinOfficialRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(single_runs[0], 1)
                official.run_official_benchmark(
                    [ep_single],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=single_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_SingleWinOfficialRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(single_runs[0], 1)
                art_single = next((single_dir / "episodes").rglob("*.json"))
                full_win_doc = json.loads(art_single.read_text(encoding="utf-8"))
                rc_single = copy.deepcopy(full_win_doc["run_config"])

                sum_full_win = official.summarize_official_benchmark_records(
                    [full_win_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_full_win["episodes_completed_ok"], 1)
                self.assertEqual(sum_full_win["episode_all_subtasks_sr_0_25m"], 1.0)
                self.assertEqual(sum_full_win["episode_all_subtasks_sr_1_0m"], 1.0)
                self.assertEqual(sum_full_win["episode_headline_sr"], 1.0)
                self.assertEqual(sum_full_win["headline_metrics"]["sr_completed_ok"], 1.0)

                # 经 runner_factory_override 直接返回显式 null 顶层字段（wall_s / vlm_region_summary_metrics / total_steps）：
                # run_official_benchmark 不得清洗成 ok 复用，必须记为失败、落盘可重放且 resume=True 不复用
                for bad_runner_tag, bad_runner_field in (
                    ("runner_wall_s_null", "wall_s"),
                    ("runner_vlm_metrics_null", "vlm_region_summary_metrics"),
                    ("runner_total_steps_null", "total_steps"),
                ):
                    bad_r_dir = root / f"official_{bad_runner_tag}"
                    bad_r_runs = [0]

                    class _BadNullRunner(_ResumeRunner):
                        _bad_field = bad_runner_field
                        _healthy = False

                        def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                            bad_r_runs[0] += 1
                            out = copy.deepcopy(raw_single_win)
                            if not type(self)._healthy:
                                out[self._bad_field] = None
                            return out

                    sum_bad_r = official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=bad_r_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        runner_factory_override=_BadNullRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(bad_r_runs[0], 1, msg=bad_runner_tag)
                    self.assertEqual(sum_bad_r["episodes_completed_ok"], 0, msg=bad_runner_tag)
                    self.assertEqual(sum_bad_r["episodes_crashed"], 1, msg=bad_runner_tag)
                    rep_bad_r = replay_run_directory(bad_r_dir)
                    self.assertEqual(rep_bad_r["denominator_reconciliation"]["reports_corrupt"], {}, msg=bad_runner_tag)
                    self.assertEqual(rep_bad_r["denominator_reconciliation"]["scenes_crashed"], 1, msg=bad_runner_tag)
                    _BadNullRunner._healthy = True
                    sum_repaired = official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=bad_r_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=True,
                        runner_factory_override=_BadNullRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(bad_r_runs[0], 2, msg=bad_runner_tag)
                    self.assertEqual(sum_repaired["episodes_completed_ok"], 1, msg=bad_runner_tag)

                ok_bad_views = copy.deepcopy(full_win_doc)
                ok_bad_views["ingest_views"] = "surround4"
                ok_bad_views["observed_ingest_view_names"] = ["front"]
                if isinstance(ok_bad_views.get("run_config"), dict):
                    rc_bv = dict(ok_bad_views["run_config"])
                    rc_bv["ingest_views"] = "surround4"
                    rc_bv["subtasks_count"] = 1
                    rc_bv["subtask_ids"] = [full_win_doc["subtasks"][0]["subtask_id"]]
                    rc_bv.pop("fingerprint_sha256", None)
                    rc_bv["fingerprint_sha256"] = _hashlib2.sha256(
                        json.dumps(rc_bv, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    ok_bad_views["run_config"] = rc_bv
                sum_bad_views = official.summarize_official_benchmark_records(
                    [ok_bad_views],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_bad_views["episodes_completed_ok"], 0)
                self.assertEqual(sum_bad_views["episodes_crashed"], 1)
                self.assertEqual(sum_bad_views["episode_all_subtasks_sr_1_0m"], 0.0)
                self.assertEqual(sum_bad_views["headline_metrics"]["n_included_ok"], 0)
                self.assertEqual(sum_bad_views["dual_radius_summary"]["n_crashed"], 1)

                # 顶层结构在线汇总与离线回放同口径：1) front 完好 ok 回执单删 total_traveled_m 双向均判 corrupt；
                # 2) runner_summary 单删 scene_id 双向均判 corrupt；3) 完整 runner_summary 胜出摘要不缺整集 dual SR=1.0
                no_ttm_front = copy.deepcopy(full_win_doc)
                no_ttm_front.pop("total_traveled_m", None)
                sum_no_ttm = official.summarize_official_benchmark_records(
                    [no_ttm_front],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_no_ttm["episodes_corrupt"], 1)
                self.assertEqual(sum_no_ttm["episodes_crashed"], 0)
                self.assertEqual(sum_no_ttm["episodes_completed_ok"], 0)

                raw_runner_win = {
                    "scene_id": str(ep_scene),
                    "session_id": "sess_raw_win",
                    "runtime": "standalone_embodied_agent_runtime_v1",
                    "executor_mode": full_win_doc.get("executor_mode", "habitat_native"),
                    "memory_backend": "tree_graph",
                    "ingest_views": "front",
                    "observed_ingest_view_names": ["front"],
                    "missing_ingest_view_names": [],
                    "incomplete_surround_frames": 0,
                    "dual_radius_summary": {"n_included": 1},
                    "subtasks": [
                        {
                            "subtask_id": "goal_01",
                            "target": "chair",
                            "valid_gt": True,
                            "stop_called": True,
                            "optimal_geodesic_m": 2.0,
                            "traveled_m": 2.0,
                            "end_gt_geo_m": 0.1,
                            "end_gt_euc_m": 0.1,
                            "min_gt_geo_m": 0.1,
                            "min_gt_euc_m": 0.1,
                            "first_stop_gt_geo_m": 0.1,
                            "first_stop_gt_euc_m": 0.1,
                            "first_stop_traveled_m": 2.0,
                            "sr": 1.0,
                            "first_stop_sr": 1.0,
                            "osr": 1.0,
                            "spl": 1.0,
                        }
                    ],
                }
                sum_raw_win = official.summarize_official_benchmark_records(
                    [raw_runner_win],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_raw_win["episodes_completed_ok"], 1)
                self.assertEqual(sum_raw_win["episodes_corrupt"], 0)
                self.assertEqual(sum_raw_win["headline_metrics"]["sr_completed_ok"], 1.0)
                self.assertEqual(sum_raw_win["episode_all_subtasks_sr_0_25m"], 1.0)
                self.assertEqual(sum_raw_win["episode_all_subtasks_sr_1_0m"], 1.0)
                self.assertEqual(sum_raw_win["episode_headline_sr"], 1.0)

                # 同一 runner 输出（含 0.15m < 0.25m 与 0.50m ∈ (0.25, 1.0) 双子任务）生成的官方回执与原始 runner_summary，
                # 在单集及跨集均值上三项整集 SR 与 episode_headline_sr 必须 1:1 相等，且正确区分 0.25m 与 1.0m 两列
                from dataclasses import replace as _dc_replace

                ep_mid = _dc_replace(
                    ep6,
                    episode_id="ep_mid",
                    subtasks=(
                        ep6.subtasks[0],
                        _dc_replace(ep6.subtasks[0], subtask_id="goal_02"),
                    ),
                )
                raw_runner_mid = copy.deepcopy(raw_runner_win)
                raw_runner_mid["subtasks"] = [
                    {
                        **raw_runner_win["subtasks"][0],
                        "subtask_id": ep_mid.subtasks[0].subtask_id,
                        "end_gt_geo_m": 0.15,
                        "first_stop_gt_geo_m": 0.15,
                    },
                    {
                        **raw_runner_win["subtasks"][0],
                        "subtask_id": "goal_02",
                        "end_gt_geo_m": 0.50,
                        "first_stop_gt_geo_m": 0.50,
                    },
                ]
                raw_runner_mid["total_traveled_m"] = 4.0
                rc_mid = dict(full_win_doc["run_config"])
                rc_mid["episode_id"] = "ep_mid"
                rc_mid["subtasks_count"] = 2
                rc_mid["subtask_ids"] = [ep_mid.subtasks[0].subtask_id, "goal_02"]
                rc_mid.pop("fingerprint_sha256", None)
                import hashlib as _hashlib3

                rc_mid["fingerprint_sha256"] = _hashlib3.sha256(
                    json.dumps(rc_mid, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                persisted_mid = official._enrich_episode_record(
                    ep_mid,
                    raw_runner_mid,
                    resolved_scene=str(full_win_doc["resolved_scene_path"]),
                    run_config=rc_mid,
                )
                sum_raw_mid = official.summarize_official_benchmark_records(
                    [raw_runner_mid],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                sum_pers_mid = official.summarize_official_benchmark_records(
                    [persisted_mid],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                for cmp_k in (
                    "episode_all_subtasks_sr_0_25m",
                    "episode_all_subtasks_sr_1_0m",
                    "episode_headline_sr",
                    "completed_ok_episode_sr_0_25m",
                    "completed_ok_episode_sr_1_0m",
                    "completed_ok_episode_headline_sr",
                ):
                    self.assertEqual(sum_raw_mid[cmp_k], sum_pers_mid[cmp_k], msg=cmp_k)
                self.assertEqual(sum_raw_mid["episode_all_subtasks_sr_0_25m"], 0.0)
                self.assertEqual(sum_raw_mid["episode_all_subtasks_sr_1_0m"], 1.0)
                self.assertEqual(sum_raw_mid["episode_headline_sr"], 0.0)
                # 切换评分口径 hm3d_objectnav_legacy_1m (vp_geo_1_0m)：同源 0.50m 样本的 runner 与正式回执 headline SR 均必须为 1.0
                for prof_name, exp_hl in (("hm3d_objectnav_v2", 0.0), ("hm3d_objectnav_legacy_1m", 1.0)):
                    s_r_p = official.summarize_official_benchmark_records(
                        [raw_runner_mid],
                        benchmark="objectnav_v2",
                        total_target_episodes=1,
                        parity_profile=prof_name,
                    )
                    s_p_p = official.summarize_official_benchmark_records(
                        [persisted_mid],
                        benchmark="objectnav_v2",
                        total_target_episodes=1,
                        parity_profile=prof_name,
                    )
                    self.assertEqual(s_r_p["episode_headline_sr"], exp_hl, msg=prof_name)
                    self.assertEqual(s_p_p["episode_headline_sr"], exp_hl, msg=prof_name)
                    self.assertEqual(s_r_p["completed_ok_episode_headline_sr"], exp_hl, msg=prof_name)
                    self.assertEqual(s_p_p["completed_ok_episode_headline_sr"], exp_hl, msg=prof_name)

                sum_pair_raw = official.summarize_official_benchmark_records(
                    [raw_runner_win, raw_runner_mid],
                    benchmark="objectnav_v2",
                    total_target_episodes=2,
                )
                sum_pair_pers = official.summarize_official_benchmark_records(
                    [full_win_doc, persisted_mid],
                    benchmark="objectnav_v2",
                    total_target_episodes=2,
                )
                self.assertEqual(sum_pair_raw["episode_all_subtasks_sr_0_25m"], 0.5)
                self.assertEqual(sum_pair_raw["episode_all_subtasks_sr_1_0m"], 1.0)
                self.assertEqual(sum_pair_raw["episode_headline_sr"], 0.5)
                self.assertEqual(sum_pair_pers["episode_all_subtasks_sr_0_25m"], 0.5)
                self.assertEqual(sum_pair_pers["episode_all_subtasks_sr_1_0m"], 1.0)
                self.assertEqual(sum_pair_pers["episode_headline_sr"], 0.5)

                # 失败 runner_summary（首停 2.5 m）即使被注入 episode_all_subtasks_sr_1_0m=1.0 也必须按子任务重算覆盖归零
                raw_runner_fail = copy.deepcopy(raw_runner_win)
                raw_runner_fail["episode_all_subtasks_sr_1_0m"] = 1.0
                raw_runner_fail["episode_headline_sr"] = 1.0
                raw_runner_fail["subtasks"][0]["end_gt_geo_m"] = 2.5
                raw_runner_fail["subtasks"][0]["first_stop_gt_geo_m"] = 2.5
                raw_runner_fail["subtasks"][0]["sr"] = 0.0
                raw_runner_fail["subtasks"][0]["first_stop_sr"] = 0.0
                raw_runner_fail["subtasks"][0]["spl"] = 0.0
                sum_raw_fail = official.summarize_official_benchmark_records(
                    [raw_runner_fail],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_raw_fail["episodes_completed_ok"], 1)
                self.assertEqual(sum_raw_fail["episode_all_subtasks_sr_0_25m"], 0.0)
                self.assertEqual(sum_raw_fail["episode_all_subtasks_sr_1_0m"], 0.0)
                self.assertEqual(sum_raw_fail["episode_headline_sr"], 0.0)

                # 单点损坏（崩溃官方回执删 subtasks、崩溃空 subtasks=[]/subtasks_count=0、删整集 SR、数值 null、三项 SR 单比特 0<->1 翻转）
                # 在离线 replay_run_directory（含 scenes_crashed==0）与在线 summarize_official_benchmark_records 中同口径判 corrupt，并核对错误原因键名
                crashed_no_subs = copy.deepcopy(full_win_doc)
                crashed_no_subs["status"] = "crashed"
                crashed_no_subs["subtasks_count"] = 1
                crashed_no_subs.pop("subtasks", None)

                crashed_empty_subs = copy.deepcopy(full_win_doc)
                crashed_empty_subs.pop("run_config", None)
                crashed_empty_subs["status"] = "crashed"
                crashed_empty_subs["subtasks"] = []
                crashed_empty_subs["subtasks_count"] = 0

                ok_no_ep10 = copy.deepcopy(full_win_doc)
                ok_no_ep10.pop("episode_all_subtasks_sr_1_0m", None)

                ok_null_sr = copy.deepcopy(full_win_doc)
                ok_null_sr["sr"] = None

                ok_null_wall = copy.deepcopy(full_win_doc)
                ok_null_wall["wall_s"] = None

                ok_null_fs = copy.deepcopy(full_win_doc)
                ok_null_fs["false_stops"] = None

                ok_null_prim = copy.deepcopy(full_win_doc)
                ok_null_prim["total_primitives"] = None

                clipped_rc_null = copy.deepcopy(clipped_win_doc)
                clipped_rc_null["run_config"] = None

                clipped_rc_list = copy.deepcopy(clipped_win_doc)
                clipped_rc_list["run_config"] = ["bad"]

                clipped_stale_fp = copy.deepcopy(clipped_win_doc)
                clipped_stale_fp["run_config"] = {
                    **clipped_win_doc["run_config"],
                    "subtasks_count": 1,
                    "subtask_ids": [clipped_win_doc["subtasks"][0]["subtask_id"]],
                }

                swapped_sids = copy.deepcopy(base_doc)
                swapped_sids["subtasks"] = [
                    copy.deepcopy(base_doc["subtasks"][1]),
                    copy.deepcopy(base_doc["subtasks"][0]),
                ]

                mut_cases: list[tuple[str, dict[str, Any], str | None]] = [
                    ("crashed_missing_subtasks", crashed_no_subs, None),
                    ("crashed_empty_subtasks", crashed_empty_subs, None),
                    ("clipped_run_config_null", clipped_rc_null, "run_config"),
                    ("clipped_run_config_list", clipped_rc_list, "run_config"),
                    ("clipped_stale_fingerprint", clipped_stale_fp, "fingerprint_sha256"),
                    ("swapped_equal_length_subtask_ids", swapped_sids, "subtask_ids"),
                    ("ok_missing_ep_sr_1_0m", ok_no_ep10, "episode_all_subtasks_sr_1_0m"),
                    ("ok_null_top_sr", ok_null_sr, "sr"),
                    ("ok_null_wall_s", ok_null_wall, "wall_s"),
                    ("ok_null_false_stops", ok_null_fs, "false_stops"),
                    ("ok_null_total_primitives", ok_null_prim, "total_primitives"),
                ]
                raw_single_fail = copy.deepcopy(raw_single_win)
                raw_single_fail["subtasks"][0]["end_gt_geo_m"] = 2.5
                raw_single_fail["subtasks"][0]["first_stop_gt_geo_m"] = 2.5
                raw_single_fail["subtasks"][0]["sr"] = 0.0
                raw_single_fail["subtasks"][0]["first_stop_sr"] = 0.0
                raw_single_fail["subtasks"][0]["spl"] = 0.0
                full_zero_doc = official._enrich_episode_record(
                    ep_single,
                    raw_single_fail,
                    resolved_scene=str(base_doc["resolved_scene_path"]),
                    run_config=rc_single,
                )
                for sr_key in (
                    "episode_all_subtasks_sr_0_25m",
                    "episode_all_subtasks_sr_1_0m",
                    "episode_headline_sr",
                ):
                    flip_to_zero = copy.deepcopy(full_win_doc)
                    flip_to_zero[sr_key] = 0.0
                    mut_cases.append((f"flip_1_to_0_{sr_key}", flip_to_zero, sr_key))
                    flip_to_one = copy.deepcopy(full_zero_doc)
                    flip_to_one[sr_key] = 1.0
                    mut_cases.append((f"flip_0_to_1_{sr_key}", flip_to_one, sr_key))

                for mut_tag, mut_doc, exp_err_substr in mut_cases:
                    mut_dir = root / f"parity_corrupt_{mut_tag}"
                    (mut_dir / "episodes" / "sc6").mkdir(parents=True, exist_ok=True)
                    (mut_dir / "episodes" / "sc6" / "ep_6.json").write_text(
                        json.dumps(mut_doc),
                        encoding="utf-8",
                    )
                    rep_mut = replay_run_directory(mut_dir)
                    corrupt_map = rep_mut["denominator_reconciliation"]["reports_corrupt"]
                    self.assertTrue(corrupt_map, msg=mut_tag)
                    self.assertEqual(rep_mut["denominator_reconciliation"]["scenes_crashed"], 0, msg=mut_tag)
                    self.assertEqual(rep_mut["splits"]["all"]["overall"]["n_crashed"], 0, msg=mut_tag)
                    sum_mut_doc = official.summarize_official_benchmark_records(
                        [mut_doc],
                        benchmark="objectnav_v2",
                        total_target_episodes=1,
                    )
                    self.assertEqual(sum_mut_doc["episodes_corrupt"], 1, msg=mut_tag)
                    self.assertEqual(sum_mut_doc["episodes_crashed"], 0, msg=mut_tag)
                    self.assertEqual(sum_mut_doc["episodes_completed_ok"], 0, msg=mut_tag)
                    if exp_err_substr is not None:
                        self.assertIn(exp_err_substr, next(iter(corrupt_map.values())), msg=mut_tag)
                        self.assertIn(exp_err_substr, sum_mut_doc["corrupt_episodes"][0]["error"], msg=mut_tag)

                # 同单任务夹具闭环校验：先缓存命中 -> 单点损坏 (wall_s=null / sr=null / subtasks=[] / run_config=null) 触发重跑 1 次 -> 恢复后再缓存命中
                def _mutate_wall_null(d: dict[str, Any]) -> None:
                    d["wall_s"] = None

                def _mutate_sr_null(d: dict[str, Any]) -> None:
                    d["sr"] = None

                def _mutate_subtasks_empty(d: dict[str, Any]) -> None:
                    d["subtasks"] = []
                    d["subtasks_count"] = 0

                def _mutate_rc_null(d: dict[str, Any]) -> None:
                    d["run_config"] = None

                for resume_null_tag, resume_mut_fn in (
                    ("wall_s_null", _mutate_wall_null),
                    ("sr_null", _mutate_sr_null),
                    ("subtasks_empty", _mutate_subtasks_empty),
                    ("run_config_null", _mutate_rc_null),
                ):
                    r_null_dir = root / f"resume_{resume_null_tag}"
                    null_runs = [0]

                    class _SingleNullResumeRunner(_ResumeRunner):
                        def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                            null_runs[0] += 1
                            return copy.deepcopy(raw_single_win)

                    official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=r_null_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        runner_factory_override=_SingleNullResumeRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(null_runs[0], 1, msg=resume_null_tag)
                    official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=r_null_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=True,
                        runner_factory_override=_SingleNullResumeRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(null_runs[0], 1, msg=f"{resume_null_tag} pre_corrupt_hit")
                    art_null = next((r_null_dir / "episodes").rglob("*.json"))
                    doc_null = json.loads(art_null.read_text(encoding="utf-8"))
                    resume_mut_fn(doc_null)
                    art_null.write_text(json.dumps(doc_null), encoding="utf-8")
                    official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=r_null_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=True,
                        runner_factory_override=_SingleNullResumeRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(null_runs[0], 2, msg=resume_null_tag)
                    official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=r_null_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=True,
                        runner_factory_override=_SingleNullResumeRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(null_runs[0], 2, msg=f"{resume_null_tag} post_recover_hit")

                raw_no_scene_dir = root / "raw_runner_no_scene"
                raw_no_scene_dir.mkdir(parents=True)
                raw_no_scene_doc = copy.deepcopy(raw_runner_win)
                raw_no_scene_doc.pop("scene_id", None)
                (raw_no_scene_dir / "habitat_eval_report.json").write_text(
                    json.dumps(raw_no_scene_doc),
                    encoding="utf-8",
                )
                rep_raw_no_scene = replay_run_directory(raw_no_scene_dir)
                self.assertTrue(rep_raw_no_scene["denominator_reconciliation"]["reports_corrupt"])
                self.assertEqual(rep_raw_no_scene["splits"]["all"]["overall"]["n_crashed"], 0)
                sum_raw_no_scene = official.summarize_official_benchmark_records(
                    [raw_no_scene_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_raw_no_scene["episodes_corrupt"], 1)
                self.assertEqual(sum_raw_no_scene["episodes_crashed"], 0)

                # 无 manifest 计划且目录采用真实官方布局 episodes/<scene>/ep_6.json（并含 sessions/ 干扰摘要）：
                # 1) 完好时仅读取 episodes/<scene>/ep_6.json，不重复计入 sessions/
                # 2) 单点损坏 episodes/<scene>/ep_6.json 必进入 reports_corrupt 且 n_crashed == 0
                planless_ep_dir = root / "planless_real_episodes"
                planless_ep_file = planless_ep_dir / "episodes" / "sc6" / "ep_6.json"
                planless_ep_file.parent.mkdir(parents=True)
                planless_ep_file.write_text(json.dumps(base_doc), encoding="utf-8")
                planless_sess_file = planless_ep_dir / "sessions" / "sc6__ep_6__deadbeef" / "habitat_eval_report.json"
                planless_sess_file.parent.mkdir(parents=True)
                planless_sess_file.write_text(
                    json.dumps(
                        {
                            "scene_id": str(ep_scene),
                            "status": "ok",
                            "runtime": "standalone_embodied_agent_runtime_v1",
                            "subtasks": copy.deepcopy(base_doc["subtasks"]),
                        }
                    ),
                    encoding="utf-8",
                )
                rep_planless_real_ok = replay_run_directory(planless_ep_dir)
                self.assertEqual(rep_planless_real_ok["denominator_reconciliation"]["reports_corrupt"], {})
                self.assertEqual(rep_planless_real_ok["denominator_reconciliation"]["subtasks_read"], 2)
                self.assertEqual(list(rep_planless_real_ok["per_scene"].keys()), ["episodes/sc6/ep_6.json"])

                bad_planless_ep = copy.deepcopy(base_doc)
                bad_planless_ep["subtasks"][1].pop("first_stop_status", None)
                planless_ep_file.write_text(json.dumps(bad_planless_ep), encoding="utf-8")
                rep_planless_real_bad = replay_run_directory(planless_ep_dir)
                self.assertIn("episodes/sc6/ep_6.json", rep_planless_real_bad["denominator_reconciliation"]["reports_corrupt"])
                self.assertEqual(rep_planless_real_bad["denominator_reconciliation"]["scenes_crashed"], 0)
                self.assertEqual(rep_planless_real_bad["splits"]["all"]["overall"]["n_crashed"], 0)

                # 保留合法执行行仅篡改 official_parity["vp_geo_1_0m"] 为列表，叠加 surround4->["front"] 视角违规：
                # 直接汇总、有计划回放、无计划真实路径回放均必须判为损坏且 n_crashed == 0；续跑亦必拒绝复用
                bad_nested_parity = copy.deepcopy(ok_bad_views)
                bad_nested_parity["subtasks"][0]["official_parity"]["vp_geo_1_0m"] = []
                sum_nested_bad = official.summarize_official_benchmark_records(
                    [bad_nested_parity],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_nested_bad["episodes_corrupt"], 1)
                self.assertEqual(sum_nested_bad["episodes_crashed"], 0)
                planless_ep_file.write_text(json.dumps(bad_nested_parity), encoding="utf-8")
                rep_nested_planless = replay_run_directory(planless_ep_dir)
                self.assertIn("episodes/sc6/ep_6.json", rep_nested_planless["denominator_reconciliation"]["reports_corrupt"])
                self.assertEqual(rep_nested_planless["splits"]["all"]["overall"]["n_crashed"], 0)
                bad_nested_two = copy.deepcopy(bad_nested_parity)
                bad_nested_two["subtasks"] = [
                    bad_nested_parity["subtasks"][0],
                    copy.deepcopy(base_doc["subtasks"][1]),
                ]
                bad_nested_two["subtasks_count"] = 2
                if isinstance(bad_nested_two.get("run_config"), dict):
                    rc_bn2 = dict(bad_nested_two["run_config"])
                    rc_bn2["subtasks_count"] = 2
                    rc_bn2["subtask_ids"] = [s["subtask_id"] for s in bad_nested_two["subtasks"]]
                    rc_bn2.pop("fingerprint_sha256", None)
                    rc_bn2["fingerprint_sha256"] = _hashlib2.sha256(
                        json.dumps(rc_bn2, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    bad_nested_two["run_config"] = rc_bn2
                art6.write_text(json.dumps(bad_nested_two), encoding="utf-8")
                rep_nested_planned = replay_run_directory(res_dir)
                self.assertTrue(rep_nested_planned["denominator_reconciliation"]["reports_corrupt"])
                self.assertEqual(rep_nested_planned["splits"]["all"]["overall"]["n_crashed"], 0)
                # 续跑测试使用与调用方完全匹配的 front 配置，确保重跑确实由损坏嵌套 official_parity["vp_geo_1_0m"]=[] 触发
                bad_nested_front = copy.deepcopy(base_doc)
                bad_nested_front["subtasks"][0]["official_parity"]["vp_geo_1_0m"] = []
                art6.write_text(json.dumps(bad_nested_front), encoding="utf-8")
                prev_bn_runs = _ResumeRunner.runs
                official.run_official_benchmark(
                    [ep6],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=res_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_ResumeRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ResumeRunner.runs, prev_bn_runs + 1)

                # 直接汇总零子任务且缺 status 记录（如 {"episode_all_subtasks_sr_1_0m": 1.0}）必须判为损坏且完成数与整集 SR 均为 0
                for zero_sub_bad in (
                    {"episode_all_subtasks_sr_1_0m": 1.0},
                    {"episode_all_subtasks_sr_1_0m": 1.0, "subtasks": []},
                ):
                    sum_zero_sub = official.summarize_official_benchmark_records(
                        [zero_sub_bad],
                        benchmark="objectnav_v2",
                        total_target_episodes=1,
                    )
                    self.assertEqual(sum_zero_sub["episodes_corrupt"], 1)
                    self.assertEqual(sum_zero_sub["episodes_completed_ok"], 0)
                    self.assertEqual(sum_zero_sub["episode_all_subtasks_sr_1_0m"], 0.0)

                # #216 P1 #4/#5:
                # 1) 原生 runner 摘要仅带 executor_mode + episode_id（无 status/benchmark）不得误判为 persisted_receipt，并可断点命中；
                native_exec_dir = root / "official_native_exec_ep_only"
                native_exec_runs = [0]

                class _NativeExecEpRunner(_ResumeRunner):
                    def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                        native_exec_runs[0] += 1
                        out = copy.deepcopy(raw_single_win)
                        out["executor_mode"] = "standalone_embodied_agent_runtime_v1"
                        out["episode_id"] = ep_single.episode_id
                        return out

                sum_native_exec = official.run_official_benchmark(
                    [ep_single],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=native_exec_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=False,
                    runner_factory_override=_NativeExecEpRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(sum_native_exec["episodes_completed_ok"], 1)
                self.assertEqual(sum_native_exec["episodes_crashed"], 0)
                sum_native_exec_res = official.run_official_benchmark(
                    [ep_single],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=native_exec_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_NativeExecEpRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(native_exec_runs[0], 1)
                self.assertEqual(sum_native_exec_res["episodes_completed_ok"], 1)

                # 2) runner 摘要显式上报 status="crashed" / "error" + error="runner_failed" 时必须透传为 crashed 且 resume=True 重跑；
                for fail_st in ("crashed", "error"):
                    fail_dir = root / f"official_runner_status_{fail_st}"
                    fail_runs = [0]

                    class _FailedStatusRunner(_ResumeRunner):
                        _st = fail_st

                        def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                            fail_runs[0] += 1
                            out = copy.deepcopy(raw_single_win)
                            out["status"] = self._st
                            out["error"] = "runner_failed"
                            return out

                    sum_fail = official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=fail_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=False,
                        runner_factory_override=_FailedStatusRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(sum_fail["episodes_completed_ok"], 0, msg=fail_st)
                    self.assertEqual(sum_fail["episodes_crashed"], 1, msg=fail_st)
                    self.assertEqual(sum_fail["episodes_corrupt"], 0, msg=fail_st)
                    self.assertEqual(sum_fail["episode_headline_sr"], 0.0, msg=fail_st)
                    fail_art = next((fail_dir / "episodes").rglob("*.json"))
                    fail_doc = json.loads(fail_art.read_text(encoding="utf-8"))
                    self.assertEqual(fail_doc["status"], "crashed", msg=fail_st)
                    self.assertEqual(fail_doc["error"], "runner_failed", msg=fail_st)
                    self.assertEqual(fail_doc["sr"], 0.0, msg=fail_st)
                    rep_fail = replay_run_directory(fail_dir)
                    self.assertEqual(rep_fail["denominator_reconciliation"]["reports_corrupt"], {}, msg=fail_st)
                    self.assertEqual(rep_fail["denominator_reconciliation"]["scenes_crashed"], 1, msg=fail_st)
                    self.assertEqual(rep_fail["splits"]["all"]["overall"]["n_crashed"], 1, msg=fail_st)
                    official.run_official_benchmark(
                        [ep_single],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=fail_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=True,
                        runner_factory_override=_FailedStatusRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(fail_runs[0], 2, msg=fail_st)

                # 3) 从已匹配单行数的 clipped_stale_fp 复制并仅删 run_config.fingerprint_sha256，精确验证报错含 missing run_config fingerprint_sha256；
                clipped_no_fp_doc = copy.deepcopy(clipped_stale_fp)
                clipped_no_fp_doc["run_config"].pop("fingerprint_sha256", None)
                sum_no_fp = official.summarize_official_benchmark_records(
                    [clipped_no_fp_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_no_fp["episodes_corrupt"], 1)
                self.assertEqual(sum_no_fp["episodes_completed_ok"], 0)
                self.assertEqual(sum_no_fp["episodes_crashed"], 0)
                self.assertIn("missing run_config fingerprint_sha256", sum_no_fp["corrupt_episodes"][0]["error"])
                clipped_no_fp_dir = root / "clipped_no_fp"
                (clipped_no_fp_dir / "episodes" / "sc6").mkdir(parents=True, exist_ok=True)
                (clipped_no_fp_dir / "episodes" / "sc6" / "ep_6.json").write_text(
                    json.dumps(clipped_no_fp_doc),
                    encoding="utf-8",
                )
                rep_no_fp = replay_run_directory(clipped_no_fp_dir)
                self.assertIn(
                    "missing run_config fingerprint_sha256",
                    rep_no_fp["denominator_reconciliation"]["reports_corrupt"]["episodes/sc6/ep_6.json"],
                )
                self.assertEqual(rep_no_fp["splits"]["all"]["overall"]["n_crashed"], 0)

                # 4) 当前协议 crashed/error 双子任务回执删 1 行且顶层 subtasks_count 改 1（保留完整双任务 run_config 与指纹）必在两入口判为 corrupt；
                for cr_state in ("crashed", "error"):
                    crashed_trimmed = copy.deepcopy(base_doc)
                    crashed_trimmed["status"] = cr_state
                    crashed_trimmed["error"] = "runner_failed"
                    crashed_trimmed["episode_all_subtasks_sr_0_25m"] = 0.0
                    crashed_trimmed["episode_all_subtasks_sr_1_0m"] = 0.0
                    crashed_trimmed["episode_headline_sr"] = 0.0
                    crashed_trimmed["subtasks"] = [copy.deepcopy(base_doc["subtasks"][0])]
                    crashed_trimmed["subtasks"][0]["sr"] = 0.0
                    crashed_trimmed["subtasks"][0]["first_stop_sr"] = 0.0
                    crashed_trimmed["subtasks"][0]["termination_reason"] = "runner_failed"
                    crashed_trimmed["subtasks_count"] = 1
                    sum_ct = official.summarize_official_benchmark_records(
                        [crashed_trimmed],
                        benchmark="objectnav_v2",
                        total_target_episodes=1,
                    )
                    self.assertEqual(sum_ct["episodes_corrupt"], 1, msg=cr_state)
                    self.assertEqual(sum_ct["episodes_crashed"], 0, msg=cr_state)
                    self.assertIn("subtasks_count mismatch", sum_ct["corrupt_episodes"][0]["error"], msg=cr_state)
                    ct_dir = root / f"crashed_trimmed_{cr_state}"
                    (ct_dir / "episodes" / "sc6").mkdir(parents=True, exist_ok=True)
                    (ct_dir / "episodes" / "sc6" / "ep_6.json").write_text(
                        json.dumps(crashed_trimmed),
                        encoding="utf-8",
                    )
                    rep_ct = replay_run_directory(ct_dir)
                    self.assertIn("episodes/sc6/ep_6.json", rep_ct["denominator_reconciliation"]["reports_corrupt"], msg=cr_state)
                    self.assertEqual(rep_ct["splits"]["all"]["overall"]["n_crashed"], 0, msg=cr_state)

                # 5) 混合子任务（1 正常 + 1 unreachable_from_start，均 valid_gt=True）下 runner status="error" 且视角完整 -> 三口一致 n_crashed=1, n_included=1；
                #    若同时发生 transport_error 与 surround4 视角不完整，保留原始 error/termination_reason 且 n_transport_errors=1, n_crashed=2, n_included=0
                ep_mix_vgt = _dc_replace(
                    ep6,
                    episode_id="ep_mix_vgt",
                    subtasks=(
                        ep6.subtasks[0],
                        _dc_replace(
                            ep6.subtasks[1],
                            goals=ep6.subtasks[0].goals,
                            official_geodesic_m=1.0,
                            official_euclidean_m=1.0,
                            closest_goal_object_id="g1",
                        ),
                    ),
                )
                mix_dir = root / "official_mixed_runner_fail"

                class _MixedRunnerCrash(_ResumeRunner):
                    def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                        rows = copy.deepcopy(base_doc["subtasks"])
                        rows[1] = {
                            "subtask_id": rows[1]["subtask_id"],
                            "valid_gt": True,
                            "skipped_reason": "unreachable_from_start",
                            "stop_called": False,
                            "steps_used": 0,
                            "traveled_m": 0.0,
                            "first_stop_attempted": False,
                            "first_stop_status": "not_attempted",
                        }
                        return {
                            "status": "error",
                            "error": "runner_failed",
                            "total_traveled_m": 1.0,
                            "wall_s": 0.2,
                            "observed_ingest_view_names": ["front", "right", "back", "left"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                            "subtasks": rows,
                        }

                sum_mix = official.run_official_benchmark(
                    [ep_mix_vgt],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=mix_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    resume=False,
                    runner_factory_override=_MixedRunnerCrash,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                art_mix = next((mix_dir / "episodes").rglob("*.json"))
                mix_doc = json.loads(art_mix.read_text(encoding="utf-8"))
                self.assertEqual(mix_doc["dual_radius_summary"]["n_included"], 1)
                self.assertEqual(mix_doc["dual_radius_summary"]["columns"]["vp_geo_1_0m"]["n_valid_gt_with_crashed"], 2)
                self.assertEqual(sum_mix["headline_metrics"]["n_crashed_subtasks"], 1)
                self.assertEqual(sum_mix["headline_metrics"]["n_included_ok"], 1)
                self.assertEqual(sum_mix["dual_radius_summary"]["n_included"], 1)
                sum_mix_direct = official.summarize_official_benchmark_records(
                    [mix_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_mix_direct["headline_metrics"]["n_crashed_subtasks"], 1)
                self.assertEqual(sum_mix_direct["headline_metrics"]["n_included_ok"], 1)
                self.assertEqual(sum_mix_direct["dual_radius_summary"]["n_included"], 1)
                rep_mix_disk = replay_run_directory(mix_dir)
                self.assertEqual(rep_mix_disk["denominator_reconciliation"]["reports_corrupt"], {})
                self.assertEqual(rep_mix_disk["splits"]["all"]["overall"]["n_crashed"], 1)
                self.assertEqual(rep_mix_disk["splits"]["all"]["overall"]["n_included"], 1)

                mix_tr_dir = root / "official_mixed_transport_and_parity"

                class _MixedTransportParityCrash(_ResumeRunner):
                    def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                        rows = copy.deepcopy(base_doc["subtasks"])
                        rows[0]["termination_reason"] = "transport_error:http_400:bad_req"
                        rows[1] = {
                            "subtask_id": rows[1]["subtask_id"],
                            "valid_gt": True,
                            "skipped_reason": "unreachable_from_start",
                            "stop_called": False,
                            "steps_used": 0,
                            "traveled_m": 0.0,
                            "first_stop_attempted": False,
                            "first_stop_status": "not_attempted",
                        }
                        return {
                            "status": "error",
                            "error": "transport_error:http_400:bad_req",
                            "total_traveled_m": 1.0,
                            "wall_s": 0.2,
                            "observed_ingest_view_names": ["front"],
                            "missing_ingest_view_names": ["right", "back", "left"],
                            "incomplete_surround_frames": 1,
                            "subtasks": rows,
                        }

                sum_tr_mix = official.run_official_benchmark(
                    [ep_mix_vgt],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=mix_tr_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    resume=False,
                    runner_factory_override=_MixedTransportParityCrash,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                art_tr_mix = next((mix_tr_dir / "episodes").rglob("*.json"))
                tr_mix_doc = json.loads(art_tr_mix.read_text(encoding="utf-8"))
                self.assertEqual(tr_mix_doc["error"], "transport_error:http_400:bad_req")
                self.assertEqual(tr_mix_doc["runner_error"], "transport_error:http_400:bad_req")
                self.assertTrue(str(tr_mix_doc.get("ingest_parity_error") or "").startswith("ingest_parity_violation:"))
                self.assertEqual(tr_mix_doc["dual_radius_summary"]["n_included"], 0)
                self.assertEqual(sum_tr_mix["n_transport_errors"], 1)
                self.assertEqual(sum_tr_mix["headline_metrics"]["n_crashed_subtasks"], 2)
                self.assertEqual(sum_tr_mix["headline_metrics"]["n_included_ok"], 0)
                self.assertEqual(sum_tr_mix["dual_radius_summary"]["n_included"], 0)
                sum_tr_direct = official.summarize_official_benchmark_records(
                    [tr_mix_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_tr_direct["n_transport_errors"], 1)
                self.assertEqual(sum_tr_direct["headline_metrics"]["n_crashed_subtasks"], 2)
                self.assertEqual(sum_tr_direct["headline_metrics"]["n_included_ok"], 0)
                self.assertEqual(sum_tr_direct["dual_radius_summary"]["n_included"], 0)
                rep_tr_disk = replay_run_directory(mix_tr_dir)
                self.assertEqual(rep_tr_disk["denominator_reconciliation"]["reports_corrupt"], {})
                self.assertEqual(rep_tr_disk["splits"]["all"]["overall"]["n_crashed"], 2)
                self.assertEqual(rep_tr_disk["splits"]["all"]["overall"]["n_included"], 0)

                # status=" ERROR " 合法崩溃（timeout 终态、无视角违规）必计入 episodes_crashed=1 且保留原错误原因
                err_status_doc = copy.deepcopy(full_win_doc)
                err_status_doc["status"] = " ERROR "
                err_status_doc["error"] = "TimeoutError: step_budget"
                err_status_doc["episode_all_subtasks_sr_0_25m"] = 0.0
                err_status_doc["episode_all_subtasks_sr_1_0m"] = 0.0
                err_status_doc["episode_headline_sr"] = 0.0
                err_status_doc["subtasks"][0]["termination_reason"] = "timeout"
                err_status_doc["subtasks"][0]["sr"] = 0.0
                err_status_doc["subtasks"][0]["osr"] = 0.0
                err_status_doc["subtasks"][0]["spl"] = 0.0
                err_status_doc["subtasks"][0]["first_stop_sr"] = 0.0
                sum_err_status = official.summarize_official_benchmark_records(
                    [err_status_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_err_status["episodes_recorded"], 1)
                self.assertEqual(sum_err_status["episodes_completed_ok"], 0)
                self.assertEqual(sum_err_status["episodes_crashed"], 1)
                self.assertEqual(sum_err_status["episodes_corrupt"], 0)
                self.assertEqual(sum_err_status["headline_metrics"]["n_crashed_subtasks"], 1)
                planless_ep_file.write_text(json.dumps(err_status_doc), encoding="utf-8")
                rep_err_status = replay_run_directory(planless_ep_dir)
                self.assertEqual(rep_err_status["denominator_reconciliation"]["reports_corrupt"], {})
                self.assertEqual(rep_err_status["denominator_reconciliation"]["scenes_crashed"], 1)
                self.assertEqual(
                    rep_err_status["denominator_reconciliation"]["crashed_scene_details"][0]["error"],
                    "TimeoutError: step_budget",
                )

                crashed_inv_gt = copy.deepcopy(good_rec_doc)
                crashed_inv_gt["status"] = " CRASHED "
                crashed_inv_gt["subtasks"] = [
                    {"subtask_id": "sub_2", "valid_gt": False, "termination_reason": "worker_crash"}
                ]
                crashed_inv_gt["subtasks_count"] = 1
                sum_crashed_inv = official.summarize_official_benchmark_records(
                    [crashed_inv_gt],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_crashed_inv["episodes_crashed"], 1)
                self.assertEqual(sum_crashed_inv["headline_metrics"]["n_crashed_subtasks"], 1)
                art_good_two.write_text(json.dumps(good_rec_doc), encoding="utf-8")

                # 跳过子任务缺失/置空四键、以及 crashed 集附带停止证据却缺规格键均必须判 corrupt
                for sk_k in ("steps_used", "traveled_m", "first_stop_attempted", "first_stop_status"):
                    for sk_mode in ("pop", "null"):
                        bad_sk = copy.deepcopy(good_rec_doc)
                        if sk_mode == "pop":
                            bad_sk["subtasks"][1].pop(sk_k, None)
                        else:
                            bad_sk["subtasks"][1][sk_k] = None
                        art_good_two.write_text(json.dumps(bad_sk), encoding="utf-8")
                        rep_sk = replay_run_directory(two_dir)
                        self.assertTrue(rep_sk["denominator_reconciliation"]["reports_corrupt"], msg=f"{sk_mode}:{sk_k}")
                bad_crash_stop = copy.deepcopy(good_rec_doc)
                bad_crash_stop["status"] = "crashed"
                bad_crash_stop["subtasks"] = [
                    {
                        "subtask_id": "sub_1",
                        "valid_gt": True,
                        "termination_reason": "timeout",
                        "first_stop_attempted": True,
                        "first_stop_gt_geo_m": 0.1,
                    },
                    good_rec_doc["subtasks"][1],
                ]
                art_good_two.write_text(json.dumps(bad_crash_stop), encoding="utf-8")
                rep_crash_stop = replay_run_directory(two_dir)
                self.assertTrue(rep_crash_stop["denominator_reconciliation"]["reports_corrupt"])
                art_good_two.write_text(json.dumps(good_rec_doc), encoding="utf-8")

                # 正常 front 完成回执删 total_traveled_m、顶层 status 篡改为 crashed 后改规格、跳过行写非零步数均必须拦截
                art_good_orig = art_good_two.read_text(encoding="utf-8")
                no_ttm = copy.deepcopy(good_rec_doc)
                no_ttm.pop("total_traveled_m", None)
                art_good_two.write_text(json.dumps(no_ttm), encoding="utf-8")
                rep_no_ttm = replay_run_directory(two_dir)
                self.assertTrue(rep_no_ttm["denominator_reconciliation"]["reports_corrupt"])
                prev_r_ttm = _MixedZeroNoStopRunner.runs
                official.run_official_benchmark(
                    [ep6, ep6_bad],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=two_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_MixedZeroNoStopRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_MixedZeroNoStopRunner.runs, prev_r_ttm + 1)

                crashed_spoof = copy.deepcopy(good_rec_doc)
                crashed_spoof["status"] = "crashed"
                crashed_spoof["subtasks"][0]["goal_type"] = "eqa"
                crashed_spoof["subtasks"][0]["official_geodesic_m"] = 99.0
                art_good_two.write_text(json.dumps(crashed_spoof), encoding="utf-8")
                rep_crash_spoof = replay_run_directory(two_dir)
                self.assertTrue(rep_crash_spoof["denominator_reconciliation"]["reports_corrupt"])
                art_good_two.write_text(art_good_orig, encoding="utf-8")

                # GOAT 类别池 closest_goal_object_id=None 冻结校验：改成 "wrong-object" 或删键均必判 corrupt 并重跑
                ep_goat = official.OfficialEpisodeSpec(
                    benchmark="goat",
                    episode_id="ep_goat_pool",
                    scene_id=str(ep_scene),
                    scene_code="sc6",
                    scene_dataset_config=str(ep_cfg),
                    start_position_hab=(0.0, 0.0, 0.0),
                    start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                    goat_object_category_pool=True,
                    subtasks=(
                        official.OfficialSubtaskGoal(
                            subtask_index=0,
                            subtask_id="goat_obj_1",
                            target_category="chair",
                            goal_type="object",
                            instruction="Find chair",
                            official_geodesic_m=1.0,
                            official_euclidean_m=1.0,
                            closest_goal_object_id=None,
                            goals=ep6.subtasks[0].goals,
                            category_goal_pool=ep6.subtasks[0].goals,
                            stop_radius_m=1.2,
                        ),
                    ),
                )
                goat_dir = root / "goat_pool_dir"
                official.run_official_benchmark(
                    [ep_goat],
                    benchmark="goat",
                    scene_dataset_config=ep_cfg,
                    output_dir=goat_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    goat_object_category_pool=True,
                    runner_factory_override=_MixedZeroNoStopRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                art_goat = next((goat_dir / "episodes").rglob("*.json"))
                goat_base = json.loads(art_goat.read_text(encoding="utf-8"))
                for g_mut in (
                    lambda d: d["subtasks"][0].__setitem__("closest_goal_object_id", "wrong-object"),
                    lambda d: d["subtasks"][0].pop("closest_goal_object_id", None),
                ):
                    g_tamper = copy.deepcopy(goat_base)
                    g_mut(g_tamper)
                    art_goat.write_text(json.dumps(g_tamper), encoding="utf-8")
                    rep_g_bad = replay_run_directory(goat_dir)
                    self.assertTrue(rep_g_bad["denominator_reconciliation"]["reports_corrupt"])
                    prev_g_runs = _MixedZeroNoStopRunner.runs
                    official.run_official_benchmark(
                        [ep_goat],
                        benchmark="goat",
                        scene_dataset_config=ep_cfg,
                        output_dir=goat_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        goat_object_category_pool=True,
                        resume=True,
                        runner_factory_override=_MixedZeroNoStopRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(_MixedZeroNoStopRunner.runs, prev_g_runs + 1)

                # 由真实 HabitatAgentRunner 写出的原始 habitat_eval_report.json（正常 surround4 与真实全跳过两例）离线回放必须正常通过并严格核对 ingest_views
                from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
                from embodied_navigation.agent.runtime import AssistantTurn, TurnUsage
                from embodied_navigation.planning.exploration.habitat_memory_runner import HabitatSubtaskSpec
                import sys
                import types

                class _RawQuatMod(types.ModuleType):
                    def __init__(self) -> None:
                        super().__init__("quaternion")

                    @staticmethod
                    def quaternion(w: float, x: float, y: float, z: float) -> _QuatObj:
                        return _QuatObj(w, x, y, z)

                    @staticmethod
                    def from_rotation_vector(_vec: Sequence[float]) -> _QuatObj:
                        return _QuatObj(1.0, 0.0, 0.0, 0.0)

                class _RawPF:
                    def seed(self, _s: int) -> None:
                        pass

                    def get_random_navigable_point(self):
                        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

                class _RawSim(_SurroundDummySim):
                    def __init__(self) -> None:
                        super().__init__(use_sensor_states=True)
                        self.pathfinder = _RawPF()
                        agent0 = self.agents[0]
                        agent0.set_state = lambda st: setattr(  # type: ignore[attr-defined]
                            agent0, "pos_hab", tuple(float(v) for v in st.position)
                        )

                class _RawHost:
                    gt_precomputed = True
                    private_gt = {"goal_01": [object()]}

                    def create_session(self, _sid: str):
                        return _RawSim()

                    def drop_session(self, _sid: str) -> None:
                        pass

                class _RawStopChat:
                    model = "dummy-stop"
                    config = LlmClientConfig(provider="opencode", base_url="http://localhost", api_key="k", model="dummy-stop")
                    fallback_configs = ()

                    def clone_for_session(self) -> "_RawStopChat":
                        return self

                    def complete_turn(self, *_args: Any, **_kw: Any) -> AssistantTurn:
                        return AssistantTurn(
                            content="done",
                            tool_calls=(ToolCall("fin", "finish_task", {"target": "chair"}),),
                            usage=TurnUsage(),
                        )

                raw_runner_dir = root / "raw_runner_ok"
                raw_skip_dir = root / "raw_runner_all_skip"
                with patch.dict(sys.modules, {"quaternion": _RawQuatMod()}), patch.object(
                    HabitatAgentRunner, "_eval_gt_proximity", return_value=(0.1, 0.1, True, None, {})
                ):
                    runner_raw = HabitatAgentRunner(
                        scene_dataset_config=str(ep_cfg),
                        scene_id=str(ep_scene),
                        chat_client=_RawStopChat(),  # type: ignore[arg-type]
                        output_dir=raw_runner_dir,
                        vision_client=None,
                        memory_backend="tree_graph",
                        ingest_views="surround4",
                        surround_mode="separate4",
                        pre_stop_sensor_gate=False,
                        strict_ingest_parity=True,
                    )
                    runner_raw.run_sequential_episode(
                        [HabitatSubtaskSpec(subtask_id="goal_01", target_category="chair", instruction="Find chair", stop_radius_m=1.2, max_steps=2)],
                        private_gt_override={"goal_01": [object()]},
                        start_hab=(0.0, 0.0, 0.0),
                        shared_scene_host=_RawHost(),  # type: ignore[arg-type]
                    )
                    runner_raw_skip = HabitatAgentRunner(
                        scene_dataset_config=str(ep_cfg),
                        scene_id=str(ep_scene),
                        chat_client=_RawStopChat(),  # type: ignore[arg-type]
                        output_dir=raw_skip_dir,
                        vision_client=None,
                        memory_backend="tree_graph",
                        ingest_views="surround4",
                        surround_mode="separate4",
                        pre_stop_sensor_gate=False,
                        strict_ingest_parity=True,
                    )
                    runner_raw_skip.run_sequential_episode(
                        [HabitatSubtaskSpec(subtask_id="skip_01", target_category="chair", instruction="Skip chair", stop_radius_m=1.2, max_steps=2)],
                        private_gt_override={},
                        start_hab=(0.0, 0.0, 0.0),
                        shared_scene_host=_RawHost(),  # type: ignore[arg-type]
                    )
                rep_raw_ok = replay_run_directory(raw_runner_dir)
                self.assertEqual(rep_raw_ok["denominator_reconciliation"]["reports_corrupt"], {})
                self.assertEqual(rep_raw_ok["splits"]["all"]["overall"]["n_included"], 1)
                self.assertEqual(rep_raw_ok["splits"]["all"]["overall"]["n_crashed"], 0)
                rep_raw_skip = replay_run_directory(raw_skip_dir)
                self.assertEqual(rep_raw_skip["denominator_reconciliation"]["reports_corrupt"], {})
                self.assertEqual(rep_raw_skip["denominator_reconciliation"]["subtasks_read"], 1)
                self.assertEqual(rep_raw_skip["denominator_reconciliation"]["scenes_crashed"], 0)
                self.assertEqual(rep_raw_skip["splits"]["all"]["overall"]["n_crashed"], 0)
                self.assertEqual(next(iter(rep_raw_skip["per_scene"].values()))["status"], "ok")
                raw_skip_path = next(raw_skip_dir.rglob("habitat_eval_report.json"))
                raw_skip_orig = raw_skip_path.read_text(encoding="utf-8")
                raw_skip_ok_doc = json.loads(raw_skip_orig)
                self.assertNotIn("status", raw_skip_ok_doc)
                self.assertIn("executor_mode", raw_skip_ok_doc)
                # 先验同一份完好原始 runner 摘要在直接汇总与目录回放两入口均可通过（不误拒为缺失 status）
                sum_raw_ok = official.summarize_official_benchmark_records(
                    [raw_skip_ok_doc],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_raw_ok["episodes_corrupt"], 0)
                self.assertEqual(sum_raw_ok["episodes_completed_ok"], 1)
                raw_skip_bad = copy.deepcopy(raw_skip_ok_doc)
                raw_skip_bad.pop("executor_mode", None)
                raw_skip_bad["subtasks"][0].pop("first_stop_status", None)
                raw_skip_path.write_text(json.dumps(raw_skip_bad), encoding="utf-8")
                rep_raw_skip_bad = replay_run_directory(raw_skip_dir)
                self.assertTrue(rep_raw_skip_bad["denominator_reconciliation"]["reports_corrupt"])
                sum_raw_skip_bad = official.summarize_official_benchmark_records(
                    [raw_skip_bad],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_raw_skip_bad["episodes_corrupt"], 1)
                raw_skip_path.write_text(raw_skip_orig, encoding="utf-8")
                raw_report_path = next(raw_runner_dir.rglob("habitat_eval_report.json"))
                raw_report_doc = json.loads(raw_report_path.read_text(encoding="utf-8"))
                raw_report_doc["observed_ingest_view_names"] = ["front"]
                raw_report_path.write_text(json.dumps(raw_report_doc), encoding="utf-8")
                rep_raw_bad = replay_run_directory(raw_runner_dir)
                self.assertEqual(rep_raw_bad["splits"]["all"]["overall"]["n_crashed"], 1)

                # 官方 episode_id="habitat_eval_report" 落盘为同名 JSON 时绝不能混作原始 runner 汇总而绕过官方校验
                ep_named_raw = official.OfficialEpisodeSpec(
                    benchmark="objectnav_v2",
                    episode_id="habitat_eval_report",
                    scene_id=str(ep_scene),
                    scene_code="sc6",
                    scene_dataset_config=str(ep_cfg),
                    start_position_hab=(0.0, 0.0, 0.0),
                    start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                    subtasks=ep6.subtasks,
                )
                named_raw_dir = root / "ep_named_raw"
                official.run_official_benchmark(
                    [ep_named_raw],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=named_raw_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    runner_factory_override=_ResumeRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                art_named_raw = next((named_raw_dir / "episodes").rglob("*.json"))
                self.assertEqual(art_named_raw.name, "habitat_eval_report.json")
                bad_named = json.loads(art_named_raw.read_text(encoding="utf-8"))
                self.assertEqual(bad_named.get("status"), "ok")
                bad_named.pop("total_traveled_m", None)
                art_named_raw.write_text(json.dumps(bad_named), encoding="utf-8")
                rep_named_bad = replay_run_directory(named_raw_dir)
                self.assertTrue(rep_named_bad["denominator_reconciliation"]["reports_corrupt"])
                # 无 manifest 计划且同名 episodes/sc6/habitat_eval_report.json 同时删 run_config、executor_mode 与 total_traveled_m 也必入 corrupt 且 n_crashed=0
                (named_raw_dir / "manifest.json").unlink(missing_ok=True)
                bad_named_stripped = copy.deepcopy(bad_named)
                bad_named_stripped.pop("run_config", None)
                bad_named_stripped.pop("executor_mode", None)
                art_named_raw.write_text(json.dumps(bad_named_stripped), encoding="utf-8")
                rep_named_planless_bad = replay_run_directory(named_raw_dir)
                self.assertIn(
                    "episodes/sc6/habitat_eval_report.json",
                    rep_named_planless_bad["denominator_reconciliation"]["reports_corrupt"],
                )
                self.assertEqual(rep_named_planless_bad["splits"]["all"]["overall"]["n_crashed"], 0)

                for mut_fn in (
                    lambda d: d.__setitem__("subtasks_count", None),
                    lambda d: d["subtasks"][0].__setitem__("optimal_geodesic_m", 10**400),
                    lambda d: d.__setitem__("benchmark", "eqa_v0"),
                ):
                    bad_mut = copy.deepcopy(bad_base)
                    mut_fn(bad_mut)
                    art_bad.write_text(json.dumps(bad_mut), encoding="utf-8")
                    prev_runs = _MixedZeroNoStopRunner.runs
                    sum_two = official.run_official_benchmark(
                        [ep6, ep6_bad],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=two_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="front",
                        resume=True,
                        runner_factory_override=_MixedZeroNoStopRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(_MixedZeroNoStopRunner.runs, prev_runs + 1)
                    self.assertEqual(sum_two["episodes_completed_ok"], 2)

            # 6b) 首帧摄入前全子任务均因起点不可达合法跳过（observed_ingest_view_names=[]）不得误判 crashed；
            #     而只要包含可运行子任务却零视角，仍必须严格判 crashed
            ep6_unreach = official.OfficialEpisodeSpec(
                benchmark=ep6.benchmark,
                episode_id="ep_6_unreach",
                scene_id=ep6.scene_id,
                scene_code=ep6.scene_code,
                scene_dataset_config=ep6.scene_dataset_config,
                start_position_hab=ep6.start_position_hab,
                start_rotation_xyzw=ep6.start_rotation_xyzw,
                subtasks=(ep6.subtasks[0],),
            )
            unreach_dir = root / "all_unreach"
            unreach_runs = [0]

            class _AllUnreachRunner:
                mode = "all_skipped"

                def __init__(self, **_kw: Any) -> None:
                    pass

                def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                    unreach_runs[0] += 1
                    sub_rows = [
                        {
                            "subtask_id": st.subtask_id,
                            "valid_gt": True,
                            "skipped_reason": (
                                "unreachable_from_start"
                                if _AllUnreachRunner.mode == "all_skipped"
                                else ""
                            ),
                            "stop_called": False,
                            "steps_used": 0,
                            "traveled_m": 0.0,
                            "first_stop_attempted": False,
                            "first_stop_status": "not_attempted",
                        }
                        for st in subtasks
                    ]
                    return {
                        "status": "ok",
                        "observed_ingest_view_names": [],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                        "subtasks": sub_rows,
                    }

            with patch.object(official, "resolve_scene_path", return_value=str(ep_scene)), patch.object(
                official, "SharedHabitatSceneHost", lambda **_kw: nullcontext()
            ), patch.object(official, "official_subtask_to_private_gt", return_value={}):
                sum_unreach = official.run_official_benchmark(
                    [ep6_unreach],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=unreach_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    runner_factory_override=_AllUnreachRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(sum_unreach["episodes_completed_ok"], 1)
                self.assertEqual(sum_unreach["episodes_crashed"], 0)
                self.assertEqual(unreach_runs[0], 1)
                official.run_official_benchmark(
                    [ep6_unreach],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=unreach_dir,
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    resume=True,
                    runner_factory_override=_AllUnreachRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(unreach_runs[0], 1)

                # 若实际存在非跳过子任务却零视角，仍必须严格判定为 ingest_parity_violation crashed
                _AllUnreachRunner.mode = "runnable_zero_views"
                sum_bad_zero = official.run_official_benchmark(
                    [ep6_unreach],
                    benchmark="objectnav_v2",
                    scene_dataset_config=ep_cfg,
                    output_dir=root / "bad_zero_views",
                    chat_client=_LocalZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    runner_factory_override=_AllUnreachRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(sum_bad_zero["episodes_crashed"], 1)

                # 首帧前全跳过但携带任一反向伪造字段（真实位移/错误终止/缺步数/空位移/空 status）必须全数判 crashed
                _AllUnreachRunner.mode = "all_skipped"
                for bad_tag, runner_cls_mut in (
                    ("total_traveled_m", lambda s: s.__setitem__("total_traveled_m", 1.0)),
                    ("top_termination_reason", lambda s: s.__setitem__("termination_reason", "sensor_error")),
                    ("sub_termination_reason", lambda s: s["subtasks"][0].__setitem__("termination_reason", "sensor_error")),
                    ("missing_steps", lambda s: [r.pop("steps_used", None) for r in s["subtasks"]]),
                    ("none_traveled", lambda s: [r.__setitem__("traveled_m", None) for r in s["subtasks"]]),
                    ("none_status", lambda s: s.__setitem__("status", None)),
                ):
                    class _MutUnreachRunner(_AllUnreachRunner):
                        _mut = staticmethod(runner_cls_mut)

                        def run_sequential_episode(self, subtasks: Sequence[Any], **_kw: Any) -> dict[str, Any]:
                            out = super().run_sequential_episode(subtasks, **_kw)
                            self._mut(out)
                            return out

                    sum_mut = official.run_official_benchmark(
                        [ep6_unreach],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=root / f"bad_unreach_{bad_tag}",
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="surround4",
                        runner_factory_override=_MutUnreachRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(sum_mut["episodes_crashed"], 1, msg=bad_tag)

                # 已落盘的全跳过官方回执若仅删 status 或仅删 total_traveled_m：离线 replay 与续跑均必须拒认豁免
                art_unreach = next((unreach_dir / "episodes").rglob("*.json"))
                orig_unreach_doc = json.loads(art_unreach.read_text(encoding="utf-8"))
                mut_skip_steps = copy.deepcopy(orig_unreach_doc)
                mut_skip_steps["subtasks"][0]["steps_used"] = 2
                art_unreach.write_text(json.dumps(mut_skip_steps), encoding="utf-8")
                rep_skip_steps = replay_run_directory(unreach_dir)
                self.assertTrue(rep_skip_steps["denominator_reconciliation"]["reports_corrupt"])
                for del_key in ("status", "total_traveled_m"):
                    mut_persisted = copy.deepcopy(orig_unreach_doc)
                    mut_persisted.pop(del_key, None)
                    art_unreach.write_text(json.dumps(mut_persisted), encoding="utf-8")
                    rep_del = replay_run_directory(unreach_dir)
                    self.assertTrue(rep_del["denominator_reconciliation"]["reports_corrupt"], msg=del_key)
                    self.assertEqual(rep_del["splits"]["all"]["overall"]["n_crashed"], 0, msg=del_key)
                    prev_u_runs = unreach_runs[0]
                    official.run_official_benchmark(
                        [ep6_unreach],
                        benchmark="objectnav_v2",
                        scene_dataset_config=ep_cfg,
                        output_dir=unreach_dir,
                        chat_client=_LocalZeroChat(),
                        memory_backend="tree_graph",
                        ingest_views="surround4",
                        resume=True,
                        runner_factory_override=_AllUnreachRunner,
                        sim_factory_override=lambda _s: (lambda: None),
                    )
                    self.assertEqual(unreach_runs[0], prev_u_runs + 1, msg=del_key)
                art_unreach.write_text(json.dumps(orig_unreach_doc), encoding="utf-8")
                # 合法全跳过 surround4 回执携带 status="OK"（大写）时，汇总与离线回放均必须规范化小写并保持整集完成、valid_gt=True 行不判崩溃
                upper_unreach = copy.deepcopy(orig_unreach_doc)
                upper_unreach["status"] = "OK"
                sum_upper_unreach = official.summarize_official_benchmark_records(
                    [upper_unreach],
                    benchmark="objectnav_v2",
                    total_target_episodes=1,
                )
                self.assertEqual(sum_upper_unreach["episodes_completed_ok"], 1)
                self.assertEqual(sum_upper_unreach["episodes_crashed"], 0)
                self.assertEqual(sum_upper_unreach["episodes_corrupt"], 0)
                self.assertEqual(sum_upper_unreach["dual_radius_summary"]["n_crashed"], 0)
                self.assertEqual(sum_upper_unreach["dual_radius_summary"]["n_included"], 1)
                self.assertEqual(sum_upper_unreach["headline_metrics"]["n_included_ok"], 1)
                art_unreach.write_text(json.dumps(upper_unreach), encoding="utf-8")
                rep_upper_unreach = replay_run_directory(unreach_dir)
                self.assertEqual(rep_upper_unreach["denominator_reconciliation"]["reports_corrupt"], {})
                self.assertEqual(rep_upper_unreach["denominator_reconciliation"]["scenes_crashed"], 0)
                self.assertEqual(rep_upper_unreach["splits"]["all"]["overall"]["n_crashed"], 0)
                art_unreach.write_text(json.dumps(orig_unreach_doc), encoding="utf-8")

            # 7) 深度有效性门控：全零拒检、12m 远景正常通过、0.5m 近景正常通过
            class _CountingVis:
                def __init__(self) -> None:
                    self.calls = 0

                def health(self) -> dict[str, Any]:
                    return {"ok": True, "backend": "sam3", "embed_model": ""}

                def segment_text(self, _img: Any, _prompts: Sequence[str], **_kw: Any) -> list[GroundedDetection]:
                    self.calls += 1
                    return []

            vis7 = _CountingVis()
            sim7 = _SurroundDummySim(use_sensor_states=True)
            d7 = HabitatWorldDaemon(
                sim=sim7,
                output_dir=root / "d7",
                vision_client=vis7,  # type: ignore[arg-type]
                memory_backend="tree_graph",
                ingest_views="front",
            )
            sim7.obs["depth_sensor"] = np.zeros((64, 64), dtype=np.float32)
            self.assertFalse(HabitatWorldDaemon._has_valid_depth_samples(sim7.obs["depth_sensor"]))
            d7.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            d7.run_contrastive_vision(["chair"], active_target="chair")
            self.assertEqual(vis7.calls, 0)
            sim7.agents[0].pos_hab = (0.0, 0.0, -1.0)
            sim7.obs["depth_sensor"] = np.full((64, 64), 12.0, dtype=np.float32)
            self.assertTrue(HabitatWorldDaemon._has_valid_depth_samples(sim7.obs["depth_sensor"]))
            d7.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            d7.run_contrastive_vision(["chair"], active_target="chair")
            self.assertEqual(vis7.calls, 1)
            sim7.agents[0].pos_hab = (0.0, 0.0, -2.0)
            sim7.obs["depth_sensor"] = np.full((64, 64), 0.5, dtype=np.float32)
            d7.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            d7.run_contrastive_vision(["chair"], active_target="chair")
            self.assertEqual(vis7.calls, 2)

            # 8) STOP 表面门控遇实时布尔/字符串深度数组时即使磁盘有完整冻结 PNG 也必须直接拒停
            sim8 = _SurroundDummySim(use_sensor_states=True)
            d8 = HabitatWorldDaemon(
                sim=sim8,
                output_dir=root / "d8",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d8.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            kf8 = d8.current_kf_id or ""
            d8.memory.add_or_fuse_object(
                label="chair",
                keyframe_id=kf8,
                local_xyz=[0.8, 0.0, 0.0],
                local_extent_xyz=(0.5, 0.5, 0.8),
                confidence=0.95,
                producer="sam3",
                range_source="vision_mask_depth_backproj",
                evidence_frame="habitat_world",
                evidence_stamp_s=1.0,
            )
            d8.latest_disambiguated_ok = True
            d8.current_detections = [
                GroundedDetection(
                    det_id="det_8",
                    label="chair",
                    score=0.95,
                    box_xyxy=(24.0, 24.0, 40.0, 40.0),
                    local_xyz=(0.8, 0.0, 0.0),
                    extent_xyz_m=(0.5, 0.5, 0.8),
                    surface_distance_m=0.8,
                    planar_depth_m=0.8,
                    bearing_deg=0.0,
                    valid_pixels=100,
                    range_source="vision_mask_depth_backproj",
                    backend="sam3",
                )
            ]
            for surface_limit_m in (None, 1.5):
                sv = ObjectNavFinishVerifier(
                    daemon=d8,
                    target_category="chair",
                    stop_radius_m=1.2,
                    stop_advances_subtask=False,
                    pre_stop_sensor_gate=True,
                    max_surface_distance_m=surface_limit_m,
                )
                for bad_arr in (
                    np.ones((64, 64), dtype=bool),
                    np.full((64, 64), "bad"),
                    np.full((64, 64), 1, dtype="timedelta64[s]"),
                ):
                    sim8.obs["depth_sensor"] = bad_arr  # type: ignore[assignment]
                    chk = sv(ToolCall("stop_8", "finish_task", {"target_label": "chair"}))
                    self.assertFalse(chk.allowed, msg=f"max_surf={surface_limit_m}")
                    self.assertEqual(chk.reason, "corrupt_live_depth_for_surface_gate")
                    # 移除 _resolve_view_pose_mem 对照第 3 分支也必须直接拒停
                    with patch.object(d8, "_resolve_view_pose_mem", None):
                        chk3 = sv(ToolCall("stop_8b", "finish_task", {"target_label": "chair"}))
                        self.assertFalse(chk3.allowed, msg=f"max_surf={surface_limit_m}")
                        self.assertEqual(chk3.reason, "corrupt_live_depth_for_surface_gate")

                # 实时深度有效但标定损坏（10**400 溢出 K、2x2 K 无冻结 PNG、fx=0 无冻结 PNG、NaN K 无冻结 PNG、全零 T_body_cam_optical 有冻结 PNG）必须均在门控内安全拒停
                sim8.obs["depth_sensor"] = np.full((64, 64), 0.8, dtype=np.float32)
                obs8 = d8.causal_ledger._observations[kf8]
                orig_meta8 = dict(obs8.metadata or {})
                orig_png8 = obs8.depth_16bit_png_ref
                for cal_tag, meta_patch, png_override in (
                    ("overflow_K", {"K": [[10**400, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]]}, orig_png8),
                    ("shape_2x2_K_no_png", {"K": [[1.0, 0.0], [0.0, 1.0]]}, None),
                    ("zero_fx_K_no_png", {"K": [[0.0, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]]}, None),
                    ("zero_T_bc_with_png", {"T_body_cam_optical": np.zeros((4, 4), dtype=np.float64).tolist()}, orig_png8),
                ):
                    d8.causal_ledger._observations[kf8] = ImmutableObservation(
                        observation_id=obs8.observation_id,
                        frame_id=obs8.frame_id,
                        submap_id=obs8.submap_id,
                        timestamp_ns=obs8.timestamp_ns,
                        T_submap_obs=obs8.T_submap_obs,
                        rgb_ref=obs8.rgb_ref,
                        depth_16bit_png_ref=png_override,
                        depth_scale_m_per_unit=obs8.depth_scale_m_per_unit,
                        metadata={**orig_meta8, **meta_patch},
                    )
                    chk_cal = sv(ToolCall("stop_8k", "finish_task", {"target_label": "chair"}))
                    self.assertFalse(chk_cal.allowed, msg=f"{cal_tag} max_surf={surface_limit_m}")
                    self.assertEqual(chk_cal.reason, "corrupt_calibration_for_surface_gate", msg=f"{cal_tag} max_surf={surface_limit_m}")
                # 含 NaN 的非 JSON 合规 K 且无冻结 PNG 时同样必须拒判 corrupt_calibration_for_surface_gate
                class _NanObs:
                    depth_16bit_png_ref = None
                    depth_scale_m_per_unit = obs8.depth_scale_m_per_unit
                    metadata = {**orig_meta8, "K": [[float("nan"), 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]]}

                with patch.object(d8.causal_ledger, "get_observation", return_value=_NanObs()):
                    chk_nan = sv(ToolCall("stop_8nan", "finish_task", {"target_label": "chair"}))
                    self.assertFalse(chk_nan.allowed, msg=f"nan_K_no_png max_surf={surface_limit_m}")
                    self.assertEqual(chk_nan.reason, "corrupt_calibration_for_surface_gate", msg=f"nan_K_no_png max_surf={surface_limit_m}")
                d8.causal_ledger._observations[kf8] = obs8



if __name__ == "__main__":
    unittest.main()
