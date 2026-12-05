"""B1 + B3 + B4 因果前缀、拓扑几何签名与骨架历史重放单元测试。"""

from __future__ import annotations

from typing import Any, Sequence

from b1_b3_b4_test_fixtures import *  # noqa: F401,F403
from b1_b3_b4_test_fixtures import (
    _AgentStateObj,
    _DummyCamState,
    _QuatObj,
    _SurroundDummyAgent,
    _SurroundDummySim,
    _ToolContext,
    _TrackingVisionClient,
    _VLM_KEYFRAME_WHITELIST,
    _VLM_OBJECT_WHITELIST,
    _hab_yaw_quat,
    _se3_zup,
)


class TestB1B3B4CausalTopology(unittest.TestCase):
    """验证因果前缀隔离、有序骨架签名、非零修订继承与删边重投影一致性。"""

    def test_explicit_prefix_deferred_scan_and_clean_cache_reprojection_parity(self) -> None:
        """验证显式前缀 deferred_scan 零副作用、低可信屏蔽、严格帧实测门及干净缓存重投影保持骨架与局部修正。"""
        sim = _SurroundDummySim()
        sim.obs["color_sensor"] = np.full((128, 128, 3), (20, 40, 200), dtype=np.uint8)
        sim.obs["depth_sensor"] = np.full((128, 128), 2.0, dtype=np.float32)
        vis = _TrackingVisionClient()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=vis,
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            kf1 = daemon.current_kf_id
            assert kf1 is not None
            sim.agents[0].pos_hab = (4.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            kf2 = daemon.current_kf_id
            assert kf2 is not None
            sid = next(iter(daemon.causal_ledger._submap_revisions))

            # 插入一条仅属于 kf1->kf2 的门洞，先 sync 清空 _hybrid_dirty 使后续走干净缓存分支
            daemon.memory.graph.doorways.append(
                DoorwayEdge(
                    room_a="room_0",
                    room_b="room_1",
                    gateway_xyz=[2.0, 0.0, 0.0],
                    clearance_m=1.1,
                    bottleneck_anchor_ids=(kf1, kf2),
                )
            )
            daemon.sync_tree_graph_retriever()
            assert daemon.tree_retriever is not None
            assert daemon.hybrid_store is not None
            target_nid = next(
                nid
                for nid in sorted(daemon.tree_retriever.voxel_index._entities)
                if nid.startswith(("geom:", "inst:"))
            )
            door_eids_before = [
                eid for eid in daemon.tree_retriever.graph._edges if "door_" in eid and not eid.endswith("::rev")
            ]
            self.assertGreaterEqual(len(door_eids_before), 1)

            # 1) 在 rev=1 发出 delta 后（learned_ns > _last_ledger_ts_ns），以 t_last == _last_ledger_ts_ns
            # 调用 deferred_scan_keyframes 必须严格只读账本前缀且永不触发 segment_text
            vis.segment_calls = 0
            t_last = int(daemon._last_ledger_ts_ns)
            kfs_payload = [{"keyframe_id": kf1, "pose_xyz": [0.0, 0.0, 0.0]}]
            res_before = daemon.deferred_scan_keyframes("chair", kfs_payload, as_of_ns=t_last)
            self.assertEqual(vis.segment_calls, 0)
            self.assertEqual(daemon.total_deferred_hits, 0)

            # 2) rev=1 施加局部修正到 target_nid，随后写一帧新观测（t_last + ...），原 as_of_ns=t_last 回放结果必须完全不变
            daemon.reproject_pose_revision(
                {sid: _se3_zup((0.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                non_rigid_local_updates={target_nid: (sid, [5.5, 0.0, 0.0])},
            )
            res_same_after_rev1 = daemon.deferred_scan_keyframes("chair", kfs_payload, as_of_ns=t_last)
            self.assertEqual(res_before, res_same_after_rev1)
            self.assertEqual(vis.segment_calls, 0)

            # 3) 干净缓存分支（_hybrid_dirty == False）：移除门洞并升级 rev=2 后，
            # 旧门洞骨架边必须在 rev=2 撤销且 target_nid 非刚体局部修正 [5.5, 0, 0] 必须保留
            daemon.memory.graph.doorways.clear()
            daemon.reproject_pose_revision(
                {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                pose_revision=2,
            )
            self.assertEqual(daemon.hybrid_store.skeleton_edges, [])
            door_eids_after = [
                eid for eid in daemon.tree_retriever.graph._edges if "door_" in eid and not eid.endswith("::rev")
            ]
            self.assertEqual(door_eids_after, [])
            # 历史前缀 (rev=1) 仍保留旧门洞边
            hist_door = daemon.tree_retriever.graph._edge_at(door_eids_before[0], None, 1)
            self.assertIsNotNone(hist_door)
            node_rev2 = daemon.tree_retriever.graph._nodes[target_nid].resolve_snapshot(
                as_of_ns=daemon._last_ledger_ts_ns, pose_revision=2
            )
            vox_rev2 = daemon.tree_retriever.voxel_index._resolve_entity_state(
                target_nid, as_of_ns=daemon._last_ledger_ts_ns, pose_revision=2
            )
            self.assertIsNotNone(node_rev2)
            self.assertIsNotNone(vox_rev2)
            np.testing.assert_allclose(node_rev2.p_submap, [5.5, 0.0, 0.0], atol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(vox_rev2.p_submap, [5.5, 0.0, 0.0], atol=1e-4)  # type: ignore[union-attr]

            # 4) blocked_low_trust 绝不能向传感器对象泄露 height_unknown 属性，保证上下距 1.0 m 的新对象不被强行合并
            sensor_obj, _ = daemon.memory.add_or_fuse_object_with_status(
                label="chair",
                keyframe_id=kf2,
                local_xyz=[0.0, 0.0, 0.0],
                producer="sam3_depth_grounded",
                attributes=("floor_contact",),
            )
            _, st_blk = daemon.memory.add_or_fuse_object_with_status(
                label="chair",
                keyframe_id=kf2,
                local_xyz=[0.05, 0.0, 0.0],
                producer="vlm_depth_grounded",
                attributes=("height_unknown",),
            )
            self.assertEqual(st_blk, "blocked_low_trust")
            sensor_meta = daemon.memory._object_meta[sensor_obj.object_id]
            self.assertNotIn("height_unknown", sensor_meta.attributes)
            upper_obj, st_up = daemon.memory.add_or_fuse_object_with_status(
                label="chair",
                keyframe_id=kf2,
                local_xyz=[0.0, 0.0, 1.0],
                producer="sam3_depth_grounded",
            )
            self.assertEqual(st_up, "created")
            self.assertNotEqual(upper_obj.object_id, sensor_obj.object_id)

            # 5) 缺少当前帧 keyframe_verified_obs 三元组的旧格式对象不得凭 anchor_keyframe_id 放行 STOP
            desk_obj, _ = daemon.memory.add_or_fuse_object_with_status(
                label="desk",
                keyframe_id=kf2,
                local_xyz=[0.1, 0.0, 0.0],
                producer="sam3_depth_grounded",
            )
            daemon.memory._object_meta[desk_obj.object_id].keyframe_verified_obs.pop(kf2, None)
            ver_missing_obs = daemon.memory.verify_stop_claim(
                [4.0, 0.0, 0.0],
                target_label="desk",
                stop_radius_m=5.0,
                require_current_keyframe_id=kf2,
            )
            self.assertFalse(ver_missing_obs.allowed)
            self.assertEqual(ver_missing_obs.reason, "requires_current_frame_visual_confirmation")

    def test_deferred_scan_causal_replay_stair_swap_and_cross_submap_parity(self) -> None:
        """验证延迟扫描入账三组回放、断网/删图解耦、楼梯换端点图树撤销、同修订防漂移与跨子图局部修正对齐。"""
        from embodied_navigation.perception.vision_tools import GroundedDetection

        class _DeferredSpyVis:
            def __init__(self) -> None:
                self.segment_calls = 0
                self.deferred_hits_enabled = True

            def health(self):  # type: ignore[no-untyped-def]
                return {"ok": True, "has_segmentation": True, "has_embed": False, "backend": "sam3"}

            def segment_text(self, image_input, prompts, **kwargs):  # type: ignore[no-untyped-def]
                self.segment_calls += 1
                p_list = [str(p).lower() for p in prompts]
                if "microwave" in p_list and self.deferred_hits_enabled:
                    return [
                        GroundedDetection(
                            det_id="def1",
                            label="microwave",
                            score=0.88,
                            box_xyxy=(24.0, 24.0, 40.0, 40.0),
                            local_xyz=(2.0, 0.0, 0.0),
                            extent_xyz_m=(0.4, 0.4, 0.3),
                            surface_distance_m=2.0,
                            planar_depth_m=2.0,
                            bearing_deg=0.0,
                            valid_pixels=64,
                            backend="sam3",
                        )
                    ]
                return []

        sim = _SurroundDummySim()
        vis = _DeferredSpyVis()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=vis,
            )
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="microwave")
            kf1 = daemon.current_kf_id
            assert kf1 is not None
            t_before = int(daemon._last_ledger_ts_ns)

            # 1) 学习前：显式前缀查询 microwave 必须为空且零 segment_text 调用
            vis.segment_calls = 0
            pre_hits, _ = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}], as_of_ns=t_before
            )
            self.assertEqual(pre_hits, [])
            self.assertEqual(vis.segment_calls, 0)

            # 2) 实时触发延迟扫描命中 microwave -> 写入因果账本（含 3D 实例验证）且实时返回口径与 legacy 一致
            live_hits, live_rgbs = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}], max_kfs=1
            )
            self.assertEqual(len(live_hits), 1)
            self.assertEqual(len(live_rgbs), 1)
            self.assertNotIn("learned_ns", live_hits[0])
            self.assertEqual(len(daemon.causal_ledger._deferred_discoveries), 1)
            t_learned = int(next(iter(daemon.causal_ledger._deferred_discoveries.values())).learned_ns)
            self.assertGreater(t_learned, t_before)
            mw_links = [
                lk for lk in daemon.causal_ledger._instance_links.values() if lk.label == "microwave"
            ]
            self.assertEqual(len(mw_links), 1)

            # 3) handle_query_world 透传显式前缀 (as_of_ns=t_before vs as_of_ns=t_learned)
            ctx = _ToolContext(
                daemon=daemon,
                active_target_getter=lambda: "microwave",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=Path(td),
                frames_dir=Path(td) / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            vis.segment_calls = 0
            q_before = handle_query_world(
                ctx, ToolCall("qw1", "query_world", {"query": "microwave", "as_of_ns": t_before})
            )
            self.assertEqual(q_before.payload["deferred_vision_hits"], [])
            self.assertEqual(vis.segment_calls, 0)
            q_after = handle_query_world(
                ctx, ToolCall("qw2", "query_world", {"query": "microwave", "as_of_ns": t_learned})
            )
            self.assertEqual(len(q_after.payload["deferred_vision_hits"]), 1)  # type: ignore[arg-type]
            self.assertEqual(vis.segment_calls, 0)

            # 4) 删除磁盘 RGB 后以 as_of_ns=t_learned 回放：账本命中不得被抹除，仅 hit_rgbs 为空
            obs_kf1 = daemon.causal_ledger.get_observation(kf1)
            assert obs_kf1 is not None
            Path(obs_kf1.rgb_ref).unlink()
            detached_hits, detached_rgbs = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}], as_of_ns=t_learned
            )
            self.assertEqual(len(detached_hits), 1)
            self.assertEqual(detached_hits[0]["label"], "microwave")
            self.assertEqual(detached_rgbs, [])

            # 5) 仅传 pose_revision=1 查询在同修订下继续追加新观测/新发现后不得漂移
            sim.agents[0].pos_hab = (3.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="microwave")
            kf2 = daemon.current_kf_id
            assert kf2 is not None
            sid = next(iter(daemon.causal_ledger._submap_revisions))
            daemon.reproject_pose_revision({sid: _se3_zup((0.0, 0.0, 0.0), 0.0)}, pose_revision=1)
            rev1_hits_before, _ = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}, {"keyframe_id": kf2}], pose_revision=1
            )
            sim.agents[0].pos_hab = (6.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="microwave")
            kf3 = daemon.current_kf_id
            assert kf3 is not None
            daemon.deferred_scan_keyframes("microwave", [{"keyframe_id": kf3}], max_kfs=1)
            rev1_hits_after, _ = daemon.deferred_scan_keyframes(
                "microwave",
                [{"keyframe_id": kf1}, {"keyframe_id": kf2}, {"keyframe_id": kf3}],
                pose_revision=1,
            )
            self.assertEqual(rev1_hits_before, rev1_hits_after)

            # 6) 干净缓存分支（楼梯同 edge_id="stair_00" 换端点）+ 图/树撤销 + 公开 query_world_memory 零里程计重算
            daemon.memory.graph.stairs.append(
                StairEdge(
                    edge_id="stair_00",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=[kf1, kf2],
                    start_xyz=[0.0, 0.0, 0.0],
                    end_xyz=[3.0, 0.0, 2.0],
                )
            )
            daemon.sync_tree_graph_retriever()
            assert daemon.tree_retriever is not None
            inst_nid = f"inst:{mw_links[0].instance_id}"
            prune_f1_before = daemon.tree_retriever.tree.prune_candidates(
                "microwave", floor_hints=["floor_1"]
            )
            self.assertIn(inst_nid, prune_f1_before.leaf_ids)
            self.assertFalse(prune_f1_before.fallback_triggered)

            # 楼梯 stair_00 换端点到 (floor_0 -> floor_2, [kf2, kf3]) 后升级 pose_revision=2
            daemon.memory.graph.stairs = [
                StairEdge(
                    edge_id="stair_00",
                    from_floor="floor_0",
                    to_floor="floor_2",
                    keyframe_ids=[kf2, kf3],
                    start_xyz=[3.0, 0.0, 0.0],
                    end_xyz=[6.0, 0.0, 3.0],
                )
            ]
            daemon.reproject_pose_revision({sid: _se3_zup((1.0, 0.0, 0.0), 0.0)}, pose_revision=2)
            pub_q = daemon.query_world_memory("microwave", robot_xyz=[0.0, 0.0, 0.0])
            self.assertEqual(pub_q["odometry_edge_recompute_count"], 0)
            # 旧 gateway:stair_stair_00:kf1 与树上次级父关系 floor:floor_1 必须均已撤销
            old_gw_key = f"gateway:stair_stair_00:{kf1}:floor:floor_1"
            self.assertNotIn(old_gw_key, daemon.tree_retriever.graph._edges)
            prune_f1_after = daemon.tree_retriever.tree.prune_candidates(
                "microwave", floor_hints=["floor_1"]
            )
            # floor_1 在 rev=2 已无任何可见叶子，触发全局回退（fallback_triggered=True）
            self.assertTrue(prune_f1_after.fallback_triggered)

            # 7) 局部修正之后若有更新的关键帧观测同一 inst，不得用旧局部修正覆写新观测；且跨子图局部修正修订号对齐
            t_local_upd = int(daemon._last_ledger_ts_ns) + 100
            daemon.reproject_pose_revision(
                {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                pose_revision=3,
                published_ns=t_local_upd,
                non_rigid_local_updates={inst_nid: (sid, [9.9, 0.0, 0.0])},
            )
            # 历史前缀 rev=2 不应泄漏 rev=3 的非刚体修正
            snap_rev2 = daemon.tree_retriever.graph._nodes[inst_nid].resolve_snapshot(
                as_of_ns=t_local_upd, pose_revision=2
            )
            self.assertIsNotNone(snap_rev2)
            self.assertFalse(np.allclose(snap_rev2.p_submap, [9.9, 0.0, 0.0], atol=1e-3))  # type: ignore[union-attr]
            # 对同实体 inst_nid 在更大 learned_ns 追加新实测 [2.2, 0.0, 0.0] 后再做 rev=4 刚体更新：必须保留 [2.2, 0.0, 0.0]
            self._append_verified_obs = daemon.causal_ledger.get_observation(kf3)
            assert self._append_verified_obs is not None
            daemon.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_newer_mw",
                    instance_id=mw_links[0].instance_id,
                    observation_id=kf3,
                    frame_id=self._append_verified_obs.frame_id,
                    timestamp_ns=self._append_verified_obs.timestamp_ns,
                    learned_ns=t_local_upd + 50,
                    local_center_xyz=(2.2, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.3),
                    label="microwave",
                    confidence=0.95,
                    feature_model_ver=daemon.feature_model_ver,
                    appearance_key=None,
                    action_epoch=daemon.action_epoch,
                    instance_version=1,
                )
            )
            daemon._last_ledger_ts_ns = max(daemon._last_ledger_ts_ns, t_local_upd + 50)
            daemon.reproject_pose_revision(
                {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                pose_revision=4,
                published_ns=t_local_upd + 100,
            )
            snap_rev4 = daemon.tree_retriever.graph._nodes[inst_nid].resolve_snapshot(
                as_of_ns=t_local_upd + 100, pose_revision=4
            )
            self.assertIsNotNone(snap_rev4)
            np.testing.assert_allclose(snap_rev4.p_submap, [6.0, 2.2, 0.0], atol=1e-4)  # type: ignore[union-attr]

    def test_dual_submap_secondary_retraction_swapped_stair_reachability_and_direct_loop_closure(self) -> None:
        """验证双子图 A/B 下次级连接撤销不复活、换端楼梯在新修订可直达、历史回放保留前缀楼梯与局部修正对齐。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            depth = np.full((64, 64), 2.0, dtype=np.float32)
            from embodied_navigation.localization_mapping.semantic_mapping import save_depth_16bit_png

            dpath = root / "d.png"
            rpath = root / "r.png"
            save_depth_16bit_png(dpath, depth, scale_m_per_unit=0.001)
            rpath.write_bytes(b"png")

            # 1) 双子图 A/B + 撤销正向实例 link_id 后再次同步，次级 floor/room 父链接不得复活；
            #    且在 submap_B 升版但 stair 换到 submap_C (旧版本时间戳) 时，替换边在批次时间下必须可达
            ledger = CausalMemoryLedger()
            ledger.publish_submap_pose("sm_A", 0, _se3_zup((0.0, 0.0, 0.0), 0.0), published_ns=5)
            ledger.publish_submap_pose("sm_B", 0, _se3_zup((4.0, 0.0, 0.0), 0.0), published_ns=6)
            ledger.publish_submap_pose("sm_C", 0, _se3_zup((8.0, 0.0, 0.0), 0.0), published_ns=7)
            for oid, sid, ts in (("kf_A", "sm_A", 10), ("kf_B", "sm_B", 15), ("kf_C", "sm_C", 18)):
                ledger.record_observation(
                    ImmutableObservation(
                        observation_id=oid,
                        timestamp_ns=ts,
                        frame_id=oid,
                        submap_id=sid,
                        rgb_ref=str(rpath),
                        depth_16bit_png_ref=str(dpath),
                        depth_scale_m_per_unit=0.001,
                        extrinsic_ver="v1",
                        feature_model_ver="m1",
                        lighting_anchor="static",
                        T_submap_obs=np.eye(4, dtype=np.float64),
                    )
                )
            ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="lk_pos",
                    instance_id="chair_x",
                    observation_id="kf_A",
                    frame_id="kf_A",
                    timestamp_ns=10,
                    learned_ns=12,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.4),
                    label="chair",
                    confidence=0.9,
                    feature_model_ver="m1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                    existence_status="observed",
                )
            )
            hybrid = HybridSceneStore.build_from_causal_ledger(ledger, as_of_ns=20, pose_revision=0, published_ns=20)
            g_skel = KeyframeSceneGraph()
            g_skel.stairs.append(
                StairEdge(
                    edge_id="stair_ab",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=["kf_A", "kf_B"],
                    start_xyz=[0.0, 0.0, 0.0],
                    end_xyz=[4.0, 0.0, 2.0],
                )
            )
            hybrid.attach_scene_graph_skeleton(g_skel)
            ret = TreeGraphRetriever()
            ret.sync_from_sources(ledger, hybrid_store=hybrid, hybrid_published_ns=20, as_of_ns=20, pose_revision=0)
            self.assertFalse(ret.tree.prune_candidates("chair", floor_hints=["floor_1"]).fallback_triggered)

            # 直接调用 on_loop_closure 配对 2 元组局部修正时，voxel_index 与 graph 修订时间戳必须对齐
            ret.on_loop_closure(
                {
                    "sm_A": (1, _se3_zup((0.0, 0.0, 0.0), 0.0), 25),
                    "sm_B": (1, _se3_zup((4.5, 0.0, 0.0), 0.0), 25),
                },
                published_ns=None,
                non_rigid_local_updates={"inst:chair_x": ("sm_A", [1.8, 0.2, 0.0])},
            )
            node_snap = ret.graph._nodes["inst:chair_x"].resolve_snapshot(as_of_ns=25, pose_revision=1)
            vox_snap = ret.voxel_index._resolve_entity_state("inst:chair_x", as_of_ns=25, pose_revision=1)
            self.assertIsNotNone(node_snap)
            self.assertIsNotNone(vox_snap)
            self.assertEqual((node_snap.ts_ns, node_snap.pose_revision), (25, 1))  # type: ignore[union-attr]
            self.assertEqual((vox_snap.learned_ns, vox_snap.pose_revision), (25, 1))  # type: ignore[union-attr]
            # 同版本 (instance_version=1) 有效负观测撤销（in_fov=True, occluded=False, within_range=True），并在异地 kf_C 复现
            ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="lk_close",
                    instance_id="chair_x",
                    observation_id="kf_A",
                    frame_id="kf_A",
                    timestamp_ns=10,
                    learned_ns=26,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.4),
                    label="chair",
                    confidence=0.9,
                    feature_model_ver="m1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                    existence_status="observed_empty_at_old_pose",
                    in_fov=True,
                    occluded=False,
                    within_range=True,
                )
            )
            # 换端楼梯 stair_ab 从 [kf_A, kf_B] 改到 [kf_A, kf_C]（均为 rev=0 观测），仅 sm_B 升级到 (rev=2, ts=30)
            ledger.publish_submap_pose("sm_B", 2, _se3_zup((4.5, 0.0, 0.0), 0.0), published_ns=30)
            hybrid.reproject_from_ledger(ledger, as_of_ns=30, pose_revision=2)
            g_skel.stairs = [
                StairEdge(
                    edge_id="stair_ab",
                    from_floor="floor_0",
                    to_floor="floor_2",
                    keyframe_ids=["kf_A", "kf_C"],
                    start_xyz=[0.0, 0.0, 0.0],
                    end_xyz=[8.0, 0.0, 3.0],
                )
            ]
            hybrid.attach_scene_graph_skeleton(g_skel)
            ret.sync_from_sources(ledger, hybrid_store=hybrid, hybrid_published_ns=30, as_of_ns=30, pose_revision=2)
            # 已撤销的正向 link 不会在再次同步时被重新挂到 floor_2 下，且同版本于 kf_C 复现后旧 floor_1 仍不复活
            prune_f2 = ret.tree.prune_candidates("chair", floor_hints=["floor_2"])
            self.assertNotIn("inst:chair_x", prune_f2.leaf_ids)
            self.assertNotIn(("floor:floor_2", "inst:chair_x"), ret.tree._links)
            # 换端后的楼梯边本身及网关必须保持非过期且从 obs:kf_A 到 obs:kf_C 图遍历实际可达
            swapped_edge = ret.graph._edge_at("topo_skel:stair_stair_ab", 30, 2)
            self.assertIsNotNone(swapped_edge)
            self.assertEqual((swapped_edge.src_id, swapped_edge.dst_id), ("floor:floor_0", "floor:floor_2"))  # type: ignore[union-attr]
            gw_new = ret.graph._edge_at("gateway:stair_stair_ab:kf_C:floor:floor_2", 30, 2)
            self.assertIsNotNone(gw_new)
            bfs_q = ["obs:kf_A"]
            bfs_seen = {"obs:kf_A"}
            while bfs_q:
                cur_n = bfs_q.pop(0)
                for e in ret.graph.outgoing_edges(cur_n, as_of_ns=30, pose_revision=2):
                    if e.dst_id not in bfs_seen:
                        bfs_seen.add(e.dst_id)
                        bfs_q.append(e.dst_id)
            self.assertIn("obs:kf_C", bfs_seen)
            diff_hits = ret.graph.diffuse({"obs:kf_A": 1.0}, max_hops=6, as_of_ns=30, max_pose_revision=2)
            self.assertIn("obs:kf_C", diff_hits)

            # 异地 kf_C 复现（instance_version=2）+ 先梯后实例补挂次级连接
            ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="lk_reappear",
                    instance_id="chair_x",
                    observation_id="kf_C",
                    frame_id="kf_C",
                    timestamp_ns=18,
                    learned_ns=32,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.4),
                    label="chair",
                    confidence=0.9,
                    feature_model_ver="m1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=2,
                    existence_status="observed",
                )
            )
            ret.sync_from_sources(ledger, hybrid_store=hybrid, hybrid_published_ns=30, as_of_ns=35, pose_revision=2)
            self.assertIn(("floor:floor_2", "inst:chair_x"), ret.tree._links)
            self.assertIn("inst:chair_x", ret.tree.prune_candidates("chair", floor_hints=["floor_2"]).leaf_ids)
            # 复现并同步后再次查旧 floor_1 来源仍必须保持失效且不得复活（floor_1 无有效子节点而触发全局回退）
            self.assertTrue(
                all(
                    hist[max((k for k in hist if k[0] <= 35 and k[1] <= 2))] <= 0.0
                    for hist in ret.tree._links.get(("floor:floor_1", "inst:chair_x"), {}).values()
                    if any(k[0] <= 35 and k[1] <= 2 for k in hist)
                )
            )
            self.assertTrue(ret.tree.prune_candidates("chair", floor_hints=["floor_1"]).fallback_triggered)

            # 2) HabitatWorldDaemon 隔离历史前缀保留前缀阶段楼梯，同账本时间走正式 query_world_memory 改图后旧前缀不漂移，
            #    且仅改拓扑不覆写已提交的 geom:* 局部修正，缺/歧义/多对一碰撞 geom:* 修正拒止且不改图/体素/修订
            sim = _SurroundDummySim(use_sensor_states=True)
            sim.obs["color_sensor"] = np.full((256, 256, 3), 120, dtype=np.uint8)
            d_256 = np.full((256, 256), 2.5, dtype=np.float32)
            d_256[96:176, 96:176] = 1.4
            sim.obs["depth_sensor"] = d_256
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=root / "d_iso",
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            kf1 = daemon.current_kf_id
            sim.agents[0].pos_hab = (3.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            kf2 = daemon.current_kf_id
            assert kf1 is not None and kf2 is not None
            daemon.memory.graph.stairs.append(
                StairEdge(
                    edge_id="stair_iso",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=[kf1, kf2],
                    start_xyz=[0.0, 0.0, 0.0],
                    end_xyz=[3.0, 0.0, 2.0],
                )
            )
            q_live_init = daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0])
            t_snap = int(q_live_init["as_of_ns"])
            q_hist_t_snap = daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_snap)
            # 在无新观测、缓存完全干净情况下修改楼梯后，显式边界 sync_tree_graph_retriever(as_of_ns=t_snap / pose_revision=0) 必须拒止；
            # 直接调用正式实时入口 query_world_memory() 则自动检测到拓扑变更并分配新发布时间（> t_snap），且再次回放 t_snap 绝不读到 stair_v2
            daemon.memory.graph.stairs = [
                StairEdge(
                    edge_id="stair_v2",
                    from_floor="floor_0",
                    to_floor="floor_3",
                    keyframe_ids=[kf1, kf2],
                    start_xyz=[0.0, 0.0, 0.0],
                    end_xyz=[3.0, 0.0, 4.0],
                )
            ]
            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(as_of_ns=t_snap)
            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(pose_revision=0)
            self.assertEqual(daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_snap), q_hist_t_snap)

            q_live_after_topo = daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0])
            self.assertGreater(int(q_live_after_topo["as_of_ns"]), t_snap)
            self.assertEqual(daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_snap), q_hist_t_snap)

            # 保持 edge_id/楼层/锚帧不变，仅修改楼梯 end_xyz 或门洞 clearance_m 必须触发签名变化与新发版
            t_before_end_edit = int(q_live_after_topo["as_of_ns"])
            daemon.memory.graph.stairs[0].end_xyz = [3.0, 0.0, 9.5]
            q_after_end_edit = daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0])
            self.assertGreater(int(q_after_end_edit["as_of_ns"]), t_before_end_edit)

            from embodied_navigation.localization_mapping.semantic_mapping.scene_graph.models import DoorwayEdge

            daemon.memory.graph.doorways.append(
                DoorwayEdge(room_a="Z1", room_b="Z2", gateway_xyz=[1.5, 0.0, 0.0], clearance_m=0.9, bottleneck_anchor_ids=[kf1, kf2])
            )
            t_after_door_add = int(daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0])["as_of_ns"])
            daemon.memory.graph.doorways[0].clearance_m = 0.45
            t_after_clr_edit = int(daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0])["as_of_ns"])
            self.assertGreater(t_after_clr_edit, t_after_door_add)

            # 单独验证：t1 发布楼梯 A、t2 保留 A 新增楼梯 B、t3 在 kf_A 上新增实例后，
            # 实时与隔离前缀下 A 均严格保持 t1、B 保持 t2，后补次级边均取 edge_ts 与 link_ns 上界 t3（绝不漂移到 t2）
            d_ab = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_ab_sep",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_ab.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            ab_kf1 = d_ab.current_kf_id
            d_ab.sim.agents[0].pos_hab = (3.0, 0.0, 0.0)
            d_ab.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            ab_kf2 = d_ab.current_kf_id
            assert ab_kf1 is not None and ab_kf2 is not None
            d_ab.memory.graph.stairs = [
                StairEdge("stair_A", "floor_0", "floor_1", [ab_kf1, ab_kf2], [0.0, 0.0, 0.0], [3.0, 0.0, 2.0])
            ]
            t_pub_A = int(d_ab.query_world_memory("chair")["as_of_ns"])
            d_ab.memory.graph.stairs.append(
                StairEdge("stair_B", "floor_1", "floor_2", [ab_kf1, ab_kf2], [0.0, 0.0, 2.0], [3.0, 0.0, 4.0])
            )
            t_pub_B = int(d_ab.query_world_memory("chair")["as_of_ns"])
            self.assertGreater(t_pub_B, t_pub_A)
            obs_ab1 = d_ab.causal_ledger.get_observation(ab_kf1)
            assert obs_ab1 is not None
            t_inst_3 = d_ab._next_event_ns(d_ab.memory.allocate_step_seq())
            d_ab.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="lk_ab_lamp",
                    instance_id="lamp_ab_1",
                    observation_id=ab_kf1,
                    frame_id=obs_ab1.frame_id,
                    timestamp_ns=obs_ab1.timestamp_ns,
                    learned_ns=t_inst_3,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.3, 0.3, 0.3),
                    label="lamp",
                    confidence=0.9,
                    feature_model_ver="m1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                    existence_status="observed",
                )
            )
            d_ab._ledger_mutation_gen += 1
            d_ab._retriever_dirty = True
            d_ab.query_world_memory("lamp")
            assert d_ab.tree_retriever is not None
            iso_ab, _ = d_ab._build_isolated_prefix_retriever(t_inst_3, 0)
            live_edge_A = d_ab.tree_retriever.graph._edge_at("topo_skel:stair_stair_A", t_inst_3, 0)
            iso_edge_A = iso_ab.graph._edge_at("topo_skel:stair_stair_A", t_inst_3, 0)
            live_edge_B = d_ab.tree_retriever.graph._edge_at("topo_skel:stair_stair_B", t_inst_3, 0)
            iso_edge_B = iso_ab.graph._edge_at("topo_skel:stair_stair_B", t_inst_3, 0)
            self.assertIsNotNone(live_edge_A)
            self.assertIsNotNone(iso_edge_A)
            self.assertEqual((live_edge_A.learned_ns, live_edge_A.pose_revision), (t_pub_A, 0))  # type: ignore[union-attr]
            self.assertEqual((iso_edge_A.learned_ns, iso_edge_A.pose_revision), (t_pub_A, 0))  # type: ignore[union-attr]
            self.assertEqual((live_edge_B.learned_ns, live_edge_B.pose_revision), (t_pub_B, 0))  # type: ignore[union-attr]
            self.assertEqual((iso_edge_B.learned_ns, iso_edge_B.pose_revision), (t_pub_B, 0))  # type: ignore[union-attr]
            live_sec = d_ab.tree_retriever.tree._links[("floor:floor_0", "inst:lamp_ab_1")]["stair_stair_A::lk_ab_lamp"]
            iso_sec = iso_ab.tree._links[("floor:floor_0", "inst:lamp_ab_1")]["stair_stair_A::lk_ab_lamp"]
            self.assertEqual(live_sec, iso_sec)
            self.assertEqual(max(k[0] for k in live_sec), t_inst_3)
            self.assertEqual(max(k[1] for k in live_sec), 0)
            iso_old, _ = daemon._build_isolated_prefix_retriever(t_snap, 0)
            self.assertIsNotNone(iso_old.graph._edge_at("topo_skel:stair_stair_iso", t_snap, 0))
            self.assertNotIn("topo_skel:stair_stair_v2", iso_old.graph._edge_history)
            self.assertFalse(
                any(
                    e.edge_id == "topo_skel:stair_stair_v2"
                    for e in iso_old.graph.outgoing_edges("floor:floor_0", as_of_ns=t_snap, pose_revision=0)
                )
            )
            iso_new, _ = daemon._build_isolated_prefix_retriever(int(q_live_after_topo["as_of_ns"]), 0)
            self.assertIsNotNone(iso_new.graph._edge_at("topo_skel:stair_stair_v2", int(q_live_after_topo["as_of_ns"]), 0))

            sid = next(iter(daemon._submap_poses_world))
            assert daemon.hybrid_store is not None and daemon.tree_retriever is not None
            self.assertTrue(daemon.hybrid_store.objects or daemon.hybrid_store.planar_patches)
            use_obj = bool(daemon.hybrid_store.objects)
            pool = daemon.hybrid_store.objects if use_obj else daemon.hybrid_store.planar_patches
            orig_rec = pool[0]
            orig_raw_id = orig_rec.object_id if use_obj else orig_rec.plane_id  # type: ignore[union-attr]
            target_geom_nid = f"geom:{orig_raw_id}"

            # 提交唯一匹配 geom:* 局部修正 rev=1 后再单改楼梯并同步：绝不可因推进拓扑发布时间而把原始几何中心覆写回图和体素
            daemon.reproject_pose_revision(
                {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                non_rigid_local_updates={target_geom_nid: (sid, [5.5, -1.2, 0.3])},
            )
            daemon.memory.graph.stairs = [
                StairEdge(
                    edge_id="stair_v3",
                    from_floor="floor_0",
                    to_floor="floor_4",
                    keyframe_ids=[kf1, kf2],
                    start_xyz=[0.0, 0.0, 0.0],
                    end_xyz=[3.0, 0.0, 5.0],
                )
            ]
            q_after_topo_lu = daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0])
            live_xyz, _ = daemon.tree_retriever.graph.resolve_node_world_xyz(
                daemon.tree_retriever.graph._nodes[target_geom_nid]
            )
            self.assertIsNotNone(live_xyz)
            # submap (1.0, 0.0, 0.0) @ local (5.5, -1.2, 0.3) = world (6.5, -1.2, 0.3)
            np.testing.assert_allclose(live_xyz, [6.5, -1.2, 0.3], atol=1e-5)  # type: ignore[arg-type]
            live_vox = daemon.tree_retriever.voxel_index._resolve_entity_state(target_geom_nid)
            self.assertIsNotNone(live_vox)
            np.testing.assert_allclose(live_vox.p_submap, [5.5, -1.2, 0.3], atol=1e-5)  # type: ignore[union-attr]
            iso_after_lu, _ = daemon._build_isolated_prefix_retriever(int(q_after_topo_lu["as_of_ns"]), 1)
            iso_xyz, _ = iso_after_lu.graph.resolve_node_world_xyz(iso_after_lu.graph._nodes[target_geom_nid])
            np.testing.assert_allclose(iso_xyz, live_xyz, atol=1e-5)  # type: ignore[arg-type]

            with self.assertRaisesRegex(ValueError, "missing pre-rebuild descriptor"):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                    pose_revision=2,
                    non_rigid_local_updates={"geom:nonexistent_cluster": (sid, [1.0, 0.0, 0.0])},
                )
            self.assertEqual(daemon.pose_revision, 1)

            # 模糊二选一与多对一碰撞检测：同一描述符匹配两个集群（ambiguous）及两个源键坍缩到同一集群（many-to-one）均按准确原因拒止，
            # 且失败后图、体素与 pose_revision 必须完全不被改写
            from dataclasses import replace as _dc_replace

            dup_raw_id = f"{orig_raw_id}_dup"
            dup_kw = {"object_id": dup_raw_id} if use_obj else {"plane_id": dup_raw_id}
            dup_rec = _dc_replace(
                orig_rec,
                center_anchor_xyz=(
                    float(orig_rec.center_anchor_xyz[0]) + 0.1,
                    float(orig_rec.center_anchor_xyz[1]),
                    float(orig_rec.center_anchor_xyz[2]),
                ),
                **dup_kw,
            )
            pool = daemon.hybrid_store.objects if use_obj else daemon.hybrid_store.planar_patches
            pool.append(dup_rec)  # type: ignore[arg-type]
            daemon.tree_retriever.sync_from_sources(
                daemon.causal_ledger,
                hybrid_store=daemon.hybrid_store,
                hybrid_published_ns=daemon.hybrid_store.published_ns,
                as_of_ns=int(daemon._last_ledger_ts_ns),
                pose_revision=1,
            )
            snap_before_err = daemon.tree_retriever.graph._nodes[target_geom_nid].snapshots[-1].p_submap.copy()  # type: ignore[union-attr]
            vox_before_err = daemon.tree_retriever.voxel_index._resolve_entity_state(target_geom_nid).p_submap.copy()  # type: ignore[union-attr]
            # 1) 不重聚（_hybrid_dirty=False）时存在两个候选，匹配数量 len(matches)==2 -> ambiguous ValueError
            daemon._hybrid_dirty = False
            with self.assertRaisesRegex(ValueError, "missing or ambiguous"):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                    pose_revision=2,
                    non_rigid_local_updates={target_geom_nid: (sid, [9.0, 0.0, 0.0])},
                )
            self.assertEqual(daemon.pose_revision, 1)
            np.testing.assert_allclose(
                daemon.tree_retriever.graph._nodes[target_geom_nid].snapshots[-1].p_submap,  # type: ignore[arg-type]
                snap_before_err,
            )
            np.testing.assert_allclose(
                daemon.tree_retriever.voxel_index._resolve_entity_state(target_geom_nid).p_submap,  # type: ignore[arg-type,union-attr]
                vox_before_err,
            )
            # 2) 重聚（_hybrid_dirty=True）后合并回单个集群时，传入两个相邻键 -> many-to-one collision ValueError
            daemon._hybrid_dirty = True
            with self.assertRaisesRegex(ValueError, "many-to-one local anchor collision"):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                    pose_revision=2,
                    non_rigid_local_updates={
                        target_geom_nid: (sid, [1.0, 0.0, 0.0]),
                        f"geom:{dup_raw_id}": (sid, [1.2, 0.0, 0.0]),
                    },
                )
            self.assertEqual(daemon.pose_revision, 1)
            np.testing.assert_allclose(
                daemon.tree_retriever.graph._nodes[target_geom_nid].snapshots[-1].p_submap,  # type: ignore[arg-type]
                snap_before_err,
            )
            np.testing.assert_allclose(
                daemon.tree_retriever.voxel_index._resolve_entity_state(target_geom_nid).p_submap,  # type: ignore[arg-type,union-attr]
                vox_before_err,
            )

    def test_causal_prefix_cutoff_micro_topology_anchor_order_revision_and_stair_deletion(self) -> None:
        """覆盖因果前缀防回滚、微米级/换锚序拓扑签名、只传发布时钟修订推导、删除重挂时序与脏库删梯重投影。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) 失败的 sync_tree_graph_retriever(pose_revision=0) 绝不可锁定 _revision_cutoff_ns[0]
            d1 = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d1",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d1.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            kf_a = d1.current_kf_id
            assert kf_a is not None
            d1.sync_tree_graph_retriever()
            d1.sim.agents[0].pos_hab = (0.0, 0.0, -2.0)
            d1.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            kf_b = d1.current_kf_id
            assert kf_b is not None
            d1.memory.graph.doorways.append(
                DoorwayEdge(
                    room_a="r0",
                    room_b="r1",
                    gateway_xyz=(0.0, 1.0, 0.0),
                    clearance_m=0.9,
                    bottleneck_anchor_ids=(kf_a, kf_b),
                )
            )
            with self.assertRaises(ValueError):
                d1.sync_tree_graph_retriever(pose_revision=0)
            self.assertNotIn(0, d1._revision_cutoff_ns)
            d1.sync_tree_graph_retriever()
            d1.sim.agents[0].pos_hab = (0.0, 0.0, -4.0)
            d1.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            kf_c = d1.current_kf_id
            assert kf_c is not None
            d1.sync_tree_graph_retriever()
            q1 = d1.query_world_memory("chair", pose_revision=0, top_k_keyframes=5)
            self.assertEqual(int(q1["as_of_ns"]), int(d1._last_ledger_ts_ns))
            self.assertIn(
                kf_c,
                {o["observation_id"] for o in d1.causal_prefix_query(pose_revision=0)["observations"]},
            )

            # 2) 微小拓扑变更（0.9 -> 0.900001 及 end_xyz 1e-6）与换锚序 [A,B,C] -> [B,A,C] 均不得被合并抹平
            d1.memory.graph.doorways = [
                DoorwayEdge(
                    room_a="r0",
                    room_b="r1",
                    gateway_xyz=(0.0, 1.0, 0.0),
                    clearance_m=0.9,
                    bottleneck_anchor_ids=(kf_a, kf_b),
                )
            ]
            d1.sync_tree_graph_retriever()
            d1.memory.graph.doorways[0].clearance_m = 0.900001
            t_before_micro = int(d1._last_ledger_ts_ns)
            with self.assertRaises(ValueError):
                d1.sync_tree_graph_retriever(as_of_ns=t_before_micro, pose_revision=0)
            d1.sync_tree_graph_retriever()
            assert d1.tree_retriever is not None
            door_edges = [
                e for eid, e in d1.tree_retriever.graph._edges.items() if eid.startswith("topo_skel:")
            ]
            self.assertEqual(len(door_edges), 2)
            self.assertGreater(int(door_edges[0].learned_ns), t_before_micro)
            hist_door = d1.tree_retriever.graph._edge_at(door_edges[0].edge_id, t_before_micro, 0)
            self.assertIsNotNone(hist_door)
            assert hist_door is not None
            self.assertLessEqual(int(hist_door.learned_ns), t_before_micro)
            self.assertNotEqual(hist_door.metadata, door_edges[0].metadata)

            # 换锚序 [A,B,C] -> [B,A,C]（局部端点皆 0）及真实 end_xyz 微调（0.0 -> 1e-6）必须在双时刻下各自独立解析
            d_ord = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_ord",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_ord.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            ka_o = d_ord.current_kf_id or ""
            d_ord.sim.agents[0].pos_hab = (0.0, 0.0, -1.0)
            d_ord.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            kb_o = d_ord.current_kf_id or ""
            d_ord.sim.agents[0].pos_hab = (0.0, 0.0, -2.0)
            d_ord.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            kc_o = d_ord.current_kf_id or ""
            d_ord.memory.graph.stairs = [
                StairEdge(
                    edge_id="ord_s",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=(ka_o, kb_o, kc_o),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(0.0, 0.0, 0.0),
                )
            ]
            d_ord.sync_tree_graph_retriever()
            assert d_ord.tree_retriever is not None
            t_ord_1 = int(d_ord.tree_retriever.graph._edges["topo_skel:stair_ord_s"].learned_ns)
            d_ord.memory.graph.stairs = [
                StairEdge(
                    edge_id="ord_s",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=(kb_o, ka_o, kc_o),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(0.0, 0.0, 0.0),
                )
            ]
            d_ord.sync_tree_graph_retriever()
            t_ord_2 = int(d_ord.tree_retriever.graph._edges["topo_skel:stair_ord_s"].learned_ns)
            self.assertGreater(t_ord_2, t_ord_1)
            e_ord_old = d_ord.tree_retriever.graph._edge_at("topo_skel:stair_ord_s", t_ord_1, 0)
            e_ord_new = d_ord.tree_retriever.graph._edge_at("topo_skel:stair_ord_s", t_ord_2, 0)
            self.assertIsNotNone(e_ord_old)
            self.assertIsNotNone(e_ord_new)
            assert e_ord_old is not None and e_ord_new is not None
            self.assertEqual(int(e_ord_old.learned_ns), t_ord_1)
            self.assertEqual(int(e_ord_new.learned_ns), t_ord_2)
            self.assertNotEqual(e_ord_old.metadata["geom_sig"], e_ord_new.metadata["geom_sig"])
            gw_eid_ord = f"gateway:stair_ord_s:{ka_o}:floor:floor_0"
            gw_old = d_ord.tree_retriever.graph._edge_at(gw_eid_ord, t_ord_1, 0)
            gw_new = d_ord.tree_retriever.graph._edge_at(gw_eid_ord, t_ord_2, 0)
            assert gw_old is not None and gw_new is not None
            self.assertEqual(int(gw_old.learned_ns), t_ord_1)
            self.assertEqual(int(gw_new.learned_ns), t_ord_2)
            # 再改 end_xyz 1e-6 并双时刻核验
            d_ord.memory.graph.stairs = [
                StairEdge(
                    edge_id="ord_s",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=(kb_o, ka_o, kc_o),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(0.0, 0.0, 0.000001),
                )
            ]
            d_ord.sync_tree_graph_retriever()
            t_ord_3 = int(d_ord.tree_retriever.graph._edges["topo_skel:stair_ord_s"].learned_ns)
            self.assertGreater(t_ord_3, t_ord_2)
            e_ord_prev = d_ord.tree_retriever.graph._edge_at("topo_skel:stair_ord_s", t_ord_2, 0)
            e_ord_curr = d_ord.tree_retriever.graph._edge_at("topo_skel:stair_ord_s", t_ord_3, 0)
            assert e_ord_prev is not None and e_ord_curr is not None
            self.assertEqual(int(e_ord_prev.learned_ns), t_ord_2)
            self.assertEqual(int(e_ord_curr.learned_ns), t_ord_3)
            gw_prev = d_ord.tree_retriever.graph._edge_at(gw_eid_ord, t_ord_2, 0)
            gw_curr = d_ord.tree_retriever.graph._edge_at(gw_eid_ord, t_ord_3, 0)
            assert gw_prev is not None and gw_curr is not None
            self.assertEqual(int(gw_prev.learned_ns), t_ord_2)
            self.assertEqual(int(gw_curr.learned_ns), t_ord_3)

            # 2b) 仅传 skeleton_published_ns 而不传 skeleton_pose_revision 时必须从该时刻账本位姿修订推导（rev=2 非 0）
            led_r2 = CausalMemoryLedger()
            led_r2.publish_submap_pose("sm2", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_r2.record_observation(
                ImmutableObservation(
                    observation_id="obs_r2",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm2",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_r2.publish_submap_pose("sm2", 2, np.eye(4, dtype=np.float64), published_ns=40, source="loop")
            sc_r2 = KeyframeSceneGraph(keyframe_poses={"obs_r2": np.eye(4, dtype=np.float64)})
            sc_r2.stairs.append(
                StairEdge(
                    edge_id="s_rev2",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=("obs_r2",),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(1.0, 0.0, 1.0),
                )
            )
            st_r2 = HybridSceneStore(
                anchor_poses_world={"obs_r2": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_r2": "sm2"},
                pose_revision=2,
            )
            st_r2.attach_scene_graph_skeleton(sc_r2)
            ret_r2 = TreeGraphRetriever()
            ret_r2.sync_from_sources(
                led_r2,
                hybrid_store=st_r2,
                skeleton_published_ns=50,
                as_of_ns=50,
                pose_revision=2,
            )
            self.assertEqual(int(ret_r2.graph._edges["topo_skel:stair_s_rev2"].pose_revision), 2)
            self.assertEqual(
                int(ret_r2.graph._edges["gateway:stair_s_rev2:obs_r2:floor:floor_0"].pose_revision),
                2,
            )

            # 3a) A -> B 后（参数化覆盖 rev=0 与 rev=2）再摄入无关帧 C 重建 hybrid_store，A/B 骨架边必须保持各自原始发布时间与修订（< t3）
            for rev_case in (0, 2):
                d_rev = HabitatWorldDaemon(
                    sim=_SurroundDummySim(use_sensor_states=True),
                    output_dir=root / f"d_rev_{rev_case}",
                    vision_client=None,
                    memory_backend="tree_graph",
                    ingest_views="front",
                )
                d_rev.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
                k1 = d_rev.current_kf_id or ""
                d_rev.sim.agents[0].pos_hab = (0.0, 0.0, -2.0)
                d_rev.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
                k2 = d_rev.current_kf_id or ""
                sid_rev = d_rev.causal_ledger.get_observation(k1).submap_id  # type: ignore[union-attr]
                if rev_case != 0:
                    d_rev.reproject_pose_revision({sid_rev: np.eye(4, dtype=np.float64)}, pose_revision=rev_case)
                d_rev.memory.graph.stairs.append(
                    StairEdge(
                        edge_id="stair_A",
                        from_floor="floor_0",
                        to_floor="floor_1",
                        keyframe_ids=(k1, k2),
                        start_xyz=(0.0, 0.0, 0.0),
                        end_xyz=(0.0, 2.0, 1.5),
                    )
                )
                d_rev.sync_tree_graph_retriever()
                assert d_rev.tree_retriever is not None
                ts_a = int(d_rev.tree_retriever.graph._edges["topo_skel:stair_stair_A"].learned_ns)
                rev_a = int(d_rev.tree_retriever.graph._edges["topo_skel:stair_stair_A"].pose_revision)
                self.assertEqual(rev_a, rev_case)
                d_rev.memory.graph.stairs.append(
                    StairEdge(
                        edge_id="stair_B",
                        from_floor="floor_1",
                        to_floor="floor_2",
                        keyframe_ids=(k1, k2),
                        start_xyz=(0.0, 2.0, 1.5),
                        end_xyz=(0.0, 4.0, 3.0),
                    )
                )
                d_rev.sync_tree_graph_retriever()
                ts_b = int(d_rev.tree_retriever.graph._edges["topo_skel:stair_stair_B"].learned_ns)
                saved_stairs = list(d_rev.memory.graph.stairs)
                d_rev.sim.agents[0].pos_hab = (0.0, 0.0, -4.0)
                d_rev.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
                # 手动注入的测试楼梯不经真实楼层高差生成，ingest_sensor_frame 重建拓扑后予以恢复以专注验证脏库重建对旧边时钟与修订的影响
                d_rev.memory.graph.stairs = saved_stairs
                t3 = int(d_rev._last_ledger_ts_ns)
                d_rev.sync_tree_graph_retriever()
                self.assertEqual(int(d_rev.tree_retriever.graph._edges["topo_skel:stair_stair_A"].learned_ns), ts_a)
                self.assertEqual(
                    int(d_rev.tree_retriever.graph._edges["topo_skel:stair_stair_A"].pose_revision),
                    rev_case,
                )
                self.assertEqual(int(d_rev.tree_retriever.graph._edges["topo_skel:stair_stair_B"].learned_ns), ts_b)
                self.assertLess(ts_a, t3)
                self.assertLess(ts_b, t3)
                iso_rev, _ = d_rev._build_isolated_prefix_retriever(t3, rev_case)
                self.assertEqual(int(iso_rev.graph._edges["topo_skel:stair_stair_A"].learned_ns), ts_a)
                self.assertEqual(int(iso_rev.graph._edges["topo_skel:stair_stair_A"].pose_revision), rev_case)
                self.assertEqual(int(iso_rev.graph._edges["topo_skel:stair_stair_B"].learned_ns), ts_b)

            # 3b) t1 建 stair_A -> t2 删 stair_A -> t3 在 kf_A 上新建实例，实例本身可检索到但绝不可写回已删骨架次级父链
            d3b = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d3b",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d3b.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            ka = d3b.current_kf_id or ""
            obs_ka = d3b.causal_ledger.get_observation(ka)
            assert obs_ka is not None
            d3b.memory.graph.stairs.append(
                StairEdge(
                    edge_id="stair_del",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=(ka,),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(0.0, 1.0, 1.0),
                )
            )
            d3b.sync_tree_graph_retriever()
            d3b.memory.graph.stairs.clear()
            d3b.sync_tree_graph_retriever()
            t_inst = d3b._next_event_ns(d3b.memory.allocate_step_seq())
            d3b.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_late_3b",
                    instance_id="inst_chair_3b",
                    observation_id=ka,
                    frame_id=obs_ka.frame_id,
                    timestamp_ns=obs_ka.timestamp_ns,
                    learned_ns=t_inst,
                    local_center_xyz=(1.2, 0.0, 0.0),
                    local_extent_xyz=(0.5, 0.5, 0.8),
                    label="chair",
                    confidence=0.9,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            d3b._ledger_mutation_gen += 1
            d3b.sync_tree_graph_retriever()
            assert d3b.tree_retriever is not None
            iso_3b, _ = d3b._build_isolated_prefix_retriever(t_inst, 0)
            for label_tag, ret_chk in (("live", d3b.tree_retriever), ("isolated", iso_3b)):
                self.assertIn("inst:inst_chair_3b", ret_chk.tree._nodes, msg=label_tag)
                ret_3b = ret_chk.retrieve("chair", as_of_ns=t_inst, pose_revision=0)
                self.assertTrue(
                    any(c.entity_id == "inst:inst_chair_3b" for c in ret_3b.candidates),
                    msg=f"{label_tag} failed to retrieve inst:inst_chair_3b",
                )
                links_inst = ret_chk.tree._links
                bad_sec = [
                    (pid, cid, src)
                    for (pid, cid), src_map in links_inst.items()
                    for src in src_map
                    if cid == "inst:inst_chair_3b" and src.startswith("stair_stair_del::")
                ]
                if bad_sec:
                    # 即便历史出现过记录，在 t_inst 处也绝不可仍有效
                    for pid, cid, src in bad_sec:
                        created_keys = list(links_inst[(pid, cid)][src].keys())
                        stale_keys = list(ret_chk.tree._source_stale.get(src, ()))
                        self.assertTrue(
                            any(sk[0] <= t_inst and sk >= max(created_keys) for sk in stale_keys),
                            msg=f"{label_tag} revived secondary link on deleted stair: {(pid, cid, src)}",
                        )

            # 3c) 建 stair -> 摄入脏帧 -> 删 stair -> reproject_pose_revision 必须确保 stair 已撤销
            d3c = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d3c",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d3c.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            kc = d3c.current_kf_id or ""
            d3c.memory.graph.stairs.append(
                StairEdge(
                    edge_id="stair_reproj",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=(kc,),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(0.0, 1.0, 1.0),
                )
            )
            d3c.sync_tree_graph_retriever()
            t_stair_on = int(d3c._last_ledger_ts_ns)
            d3c.sim.agents[0].pos_hab = (0.0, 0.0, -2.0)
            d3c.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            d3c.memory.graph.stairs.clear()
            sid_3c = d3c.causal_ledger.get_observation(kc).submap_id  # type: ignore[union-attr]
            d3c.reproject_pose_revision({sid_3c: np.eye(4, dtype=np.float64)}, pose_revision=1)
            assert d3c.tree_retriever is not None
            self.assertIsNone(d3c.tree_retriever.graph._edge_at("topo_skel:stair_stair_reproj", None, None))
            self.assertIsNotNone(d3c.tree_retriever.graph._edge_at("topo_skel:stair_stair_reproj", max(t_stair_on, d3c._skeleton_history[0][0]), 0))

            # 3d) 骨架发布时刻 t=50 即使外层 as_of_ns=80/pose_revision=3，若锚观测在 t=80 才入账或绑定修订 A:3 在 t=80 才发布，均必须拒收
            led_miss = CausalMemoryLedger()
            led_miss.publish_submap_pose("sm_a", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_miss.record_observation(
                ImmutableObservation(
                    observation_id="obs_a",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_a",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_miss.publish_submap_pose("sm_b", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_miss.record_observation(
                ImmutableObservation(
                    observation_id="obs_b",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_b",
                    timestamp_ns=80,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            sc_miss = KeyframeSceneGraph(
                keyframe_poses={"obs_a": np.eye(4, dtype=np.float64), "obs_b": np.eye(4, dtype=np.float64)}
            )
            sc_miss.stairs.append(
                StairEdge(
                    edge_id="miss_b",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=("obs_a", "obs_b"),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(1.0, 0.0, 1.5),
                )
            )
            # 单因子隔离：obs_a/obs_b 均仅在 rev=0@t=10 发布，仅 obs_b 晚于 t=80 到达，验证缺锚点时间门独立生效
            st_miss = HybridSceneStore(
                anchor_poses_world={"obs_a": np.eye(4, dtype=np.float64), "obs_b": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_a": "sm_a", "obs_b": "sm_b"},
                resolved_revisions={"obs_a": 0, "obs_b": 0},
                pose_revision=0,
            )
            st_miss.attach_scene_graph_skeleton(sc_miss)
            from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.types import (
                SkeletonEdge,
                skeleton_edge_version_sig,
            )

            ret_miss = TreeGraphRetriever()
            ret_miss.sync_from_sources(
                led_miss,
                hybrid_store=st_miss,
                skeleton_published_ns=50,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertNotIn("topo_skel:stair_miss_b", ret_miss.graph._edge_history)
            self.assertNotIn("topo_skel:stair_miss_b", ret_miss.graph._edges)
            ret_miss.sync_from_sources(
                led_miss,
                hybrid_store=st_miss,
                skeleton_published_ns=80,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertIsNotNone(ret_miss.graph._edge_at("topo_skel:stair_miss_b", 80, 3))

            # 锚 A 在 t=10 建 rev=0、t=80 升 rev=3，绑定 A:3 的边以 skeleton_published_ns=50, as_of_ns=80, pose_revision=3 回放必拒收
            led_rev_bnd = CausalMemoryLedger()
            led_rev_bnd.publish_submap_pose("sm_r", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_rev_bnd.record_observation(
                ImmutableObservation(
                    observation_id="obs_r",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_r",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_rev_bnd.publish_submap_pose("sm_r", 3, np.eye(4, dtype=np.float64), published_ns=80, source="loop")
            sc_rb = KeyframeSceneGraph(keyframe_poses={"obs_r": np.eye(4, dtype=np.float64)})
            sc_rb.stairs.append(
                StairEdge(
                    edge_id="a_rev3",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=("obs_r",),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(1.0, 0.0, 1.0),
                )
            )
            st_rb = HybridSceneStore(
                anchor_poses_world={"obs_r": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_r": "sm_r"},
                resolved_revisions={"obs_r": 3},
                pose_revision=3,
            )
            st_rb.attach_scene_graph_skeleton(sc_rb)
            self.assertNotEqual(
                skeleton_edge_version_sig(st_rb.skeleton_edges[0]),
                skeleton_edge_version_sig(
                    SkeletonEdge(
                        edge_id=st_rb.skeleton_edges[0].edge_id,
                        parent_id=st_rb.skeleton_edges[0].parent_id,
                        child_id=st_rb.skeleton_edges[0].child_id,
                        relation=st_rb.skeleton_edges[0].relation,
                        submap_id=st_rb.skeleton_edges[0].submap_id,
                        anchor_observation_id=st_rb.skeleton_edges[0].anchor_observation_id,
                        joint_origin_anchor=st_rb.skeleton_edges[0].joint_origin_anchor,
                        end_anchor_xyz=st_rb.skeleton_edges[0].end_anchor_xyz,
                        end_anchor_observation_id=st_rb.skeleton_edges[0].end_anchor_observation_id,
                        source_observation_ids=st_rb.skeleton_edges[0].source_observation_ids,
                        anchor_revisions=(("obs_r", 0),),
                    )
                ),
            )
            ret_rb = TreeGraphRetriever()
            ret_rb.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_rb,
                skeleton_published_ns=50,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertNotIn("topo_skel:stair_a_rev3", ret_rb.graph._edge_history)
            ret_rb.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_rb,
                skeleton_published_ns=80,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertIsNotNone(ret_rb.graph._edge_at("topo_skel:stair_a_rev3", 80, 3))

            # 旧档同时缺 anchor_revisions 与 resolved_revisions 时：三条路径（rev=3 常规同步、reproject_poses(rev=2) 降级拒绝、(80,3) 显式回放）均不得放行或复活
            arch_dir = root / "legacy_arch"
            st_rb.save(arch_dir)
            man_path = arch_dir / "hybrid_store.json"
            man_doc = json.loads(man_path.read_text(encoding="utf-8"))
            man_doc["skeleton_edges"][0].pop("anchor_revisions", None)
            man_path.write_text(json.dumps(man_doc), encoding="utf-8")
            st_rec = HybridSceneStore.load(arch_dir)
            self.assertEqual(st_rec.skeleton_edges[0].anchor_revisions, (("obs_r", 3),))
            self.assertFalse(st_rec.legacy_missing_revisions)
            man_doc.pop("resolved_revisions", None)
            man_path.write_text(json.dumps(man_doc), encoding="utf-8")
            st_unrec = HybridSceneStore.load(arch_dir)
            self.assertEqual(st_unrec.skeleton_edges[0].anchor_revisions, ())
            self.assertEqual(st_unrec.resolved_revisions, {})
            self.assertTrue(st_unrec.legacy_missing_revisions)
            self.assertEqual(int(st_unrec.pose_revision), 3)
            ret_unrec_low = TreeGraphRetriever()
            ret_unrec_low.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_unrec,
                pose_revision=2,
            )
            self.assertNotIn("topo_skel:stair_a_rev3", ret_unrec_low.graph._edge_history)
            ret_unrec_early = TreeGraphRetriever()
            ret_unrec_early.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_unrec,
                as_of_ns=50,
                pose_revision=3,
            )
            self.assertNotIn("topo_skel:stair_a_rev3", ret_unrec_early.graph._edge_history)
            ret_unrec_live = TreeGraphRetriever()
            ret_unrec_live.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_unrec,
                pose_revision=3,
            )
            e_unrec_live = ret_unrec_live.graph._edge_at("topo_skel:stair_a_rev3", 80, 3)
            self.assertIsNotNone(e_unrec_live)
            assert e_unrec_live is not None
            self.assertEqual(int(e_unrec_live.pose_revision), 3)
            with self.assertRaises(ValueError):
                st_unrec.reproject_poses(
                    dict(st_unrec.anchor_poses_world),
                    pose_revision=2,
                )
            ret_unrec = TreeGraphRetriever()
            ret_unrec.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_unrec,
                skeleton_published_ns=80,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertNotIn("topo_skel:stair_a_rev3", ret_unrec.graph._edge_history)

            # 同份缺修订旧档存后再重载与空更新：必须持久化原始下界（不丢失 legacy_missing_revisions）、保留显式回放未知语义、且空重投影不把修订降为 0
            resaved_dir = root / "legacy_arch_resaved"
            st_unrec.save(resaved_dir)
            st_reloaded = HybridSceneStore.load(resaved_dir)
            self.assertTrue(st_reloaded.legacy_missing_revisions)
            self.assertEqual(st_reloaded.legacy_revision_floor, 3)
            self.assertEqual(st_reloaded.resolved_revisions, {})
            self.assertEqual(st_reloaded.skeleton_edges[0].anchor_revisions, ())
            self.assertEqual(int(st_reloaded.pose_revision), 3)
            with self.assertRaises(ValueError):
                st_reloaded.reproject_poses(
                    dict(st_reloaded.anchor_poses_world),
                    pose_revision=2,
                )
            ret_reload_low = TreeGraphRetriever()
            ret_reload_low.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_reloaded,
                pose_revision=2,
            )
            self.assertNotIn("topo_skel:stair_a_rev3", ret_reload_low.graph._edge_history)
            ret_reload_live = TreeGraphRetriever()
            ret_reload_live.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_reloaded,
                pose_revision=3,
            )
            e_reload_live = ret_reload_live.graph._edge_at("topo_skel:stair_a_rev3", 80, 3)
            self.assertIsNotNone(e_reload_live)
            assert e_reload_live is not None
            self.assertEqual(int(e_reload_live.pose_revision), 3)
            ret_reload_explicit = TreeGraphRetriever()
            ret_reload_explicit.sync_from_sources(
                led_rev_bnd,
                hybrid_store=st_reloaded,
                skeleton_published_ns=80,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertNotIn("topo_skel:stair_a_rev3", ret_reload_explicit.graph._edge_history)
            st_empty_reproj = HybridSceneStore(pose_revision=3)
            st_empty_reproj.reproject_poses({}, pose_revision=2)
            self.assertEqual(int(st_empty_reproj.pose_revision), 3)
            st_reloaded.reproject_poses({}, pose_revision=2)
            self.assertEqual(int(st_reloaded.pose_revision), 3)

            # 3e) AB-v1@(45,2) -> (80,3) 同 ID 换版发 AB-v2 且独立 C@(80,3) -> 再回放 (50,2) 空快照：
            #     AB@45 可见 v1、AB@50 必须不可见、AB@80 保留 v2、C@80 保留独立边
            led_iso = CausalMemoryLedger()
            led_iso.publish_submap_pose("sm_ab", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_iso.record_observation(
                ImmutableObservation(
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_ab",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_iso.publish_submap_pose("sm_ab", 2, np.eye(4, dtype=np.float64), published_ns=40, source="loop")
            led_iso.publish_submap_pose("sm_ab", 3, np.eye(4, dtype=np.float64), published_ns=80, source="loop_v2")
            led_iso.publish_submap_pose("sm_c", 3, np.eye(4, dtype=np.float64), published_ns=80, source="future_loop")
            led_iso.record_observation(
                ImmutableObservation(
                    observation_id="obs_c",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_c",
                    timestamp_ns=80,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            sc_iso_v1 = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
            sc_iso_v1.stairs.append(
                StairEdge(
                    edge_id="ab",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=("obs_ab",),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(1.0, 0.0, 1.0),
                )
            )
            st_iso_v1 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab"},
                resolved_revisions={"obs_ab": 2},
                pose_revision=2,
            )
            st_iso_v1.attach_scene_graph_skeleton(sc_iso_v1)
            ret_iso = TreeGraphRetriever()
            ret_iso.sync_from_sources(
                led_iso,
                hybrid_store=st_iso_v1,
                skeleton_published_ns=45,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertIsNotNone(ret_iso.graph._edge_at("topo_skel:stair_ab", 45, 2))
            self.assertIsNotNone(ret_iso.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_0", 45, 2))

            sc_iso_v2 = KeyframeSceneGraph(
                keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64), "obs_c": np.eye(4, dtype=np.float64)}
            )
            sc_iso_v2.stairs.extend(
                [
                    StairEdge(
                        edge_id="ab",
                        from_floor="floor_0",
                        to_floor="floor_1",
                        keyframe_ids=("obs_ab",),
                        start_xyz=(0.0, 0.0, 0.0),
                        end_xyz=(2.0, 0.0, 1.5),
                    ),
                    StairEdge(
                        edge_id="c",
                        from_floor="floor_1",
                        to_floor="floor_2",
                        keyframe_ids=("obs_c",),
                        start_xyz=(2.0, 0.0, 1.0),
                        end_xyz=(3.0, 0.0, 2.0),
                    ),
                ]
            )
            st_iso_v2 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64), "obs_c": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab", "obs_c": "sm_c"},
                resolved_revisions={"obs_ab": 3, "obs_c": 3},
                pose_revision=3,
            )
            st_iso_v2.attach_scene_graph_skeleton(sc_iso_v2)
            ret_iso.sync_from_sources(
                led_iso,
                hybrid_store=st_iso_v2,
                skeleton_published_ns=80,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertIsNotNone(ret_iso.graph._edge_at("topo_skel:stair_ab", 80, 3))
            self.assertIsNotNone(ret_iso.graph._edge_at("topo_skel:stair_c", 80, 3))

            # 后补 t=50 空快照（删除了 AB-v1），必须只对 AB-v1 在 (50,2) 写撤销，并完整保留 AB-v2@(80,3) 与独立 C@(80,3)
            st_empty_prefix = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab"},
                resolved_revisions={"obs_ab": 2},
                pose_revision=2,
            )
            ret_iso.sync_from_sources(
                led_iso,
                hybrid_store=st_empty_prefix,
                skeleton_published_ns=50,
                as_of_ns=80,
                pose_revision=3,
            )
            self.assertIsNotNone(ret_iso.graph._edge_at("topo_skel:stair_ab", 45, 2))
            self.assertIsNone(ret_iso.graph._edge_at("topo_skel:stair_ab", 50, 2))
            self.assertIsNone(ret_iso.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_0", 50, 2))
            e_ab_v2 = ret_iso.graph._edge_at("topo_skel:stair_ab", 80, 3)
            self.assertIsNotNone(e_ab_v2)
            assert e_ab_v2 is not None
            self.assertEqual(int(e_ab_v2.learned_ns), 80)
            self.assertEqual(int(e_ab_v2.pose_revision), 3)
            self.assertIsNotNone(ret_iso.graph._edge_at("topo_skel:stair_c", 80, 3))

            # 3f) 乱序写入 AB@(80,2)->AB@(45,2)（含同签名与换端点）、跨版本替换 AB-v2@(80,3)->AB-v1@(45,2) 再发真 [] 空快照 @(90,2)：
            #     在修订 2 与修订 3 分别断言主边、两端网关与树父链接一致性
            led_ooo = CausalMemoryLedger()
            led_ooo.publish_submap_pose("sm_ab", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_ooo.record_observation(
                ImmutableObservation(
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_ab",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_ooo.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_ooo_chair",
                    instance_id="inst_ooo_chair",
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    timestamp_ns=20,
                    learned_ns=25,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.8),
                    label="chair",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            led_ooo.publish_submap_pose("sm_ab", 2, np.eye(4, dtype=np.float64), published_ns=40, source="loop")
            led_ooo.publish_submap_pose("sm_ab", 3, np.eye(4, dtype=np.float64), published_ns=80, source="loop_v2")

            # 先写 floor_2@(80, 2)，再乱序补发换端点 floor_8@(45, 2)
            ret_ooo_same_rev = TreeGraphRetriever()
            st_ooo_80 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab"},
                resolved_revisions={"obs_ab": 2},
                pose_revision=2,
            )
            sc_ooo_80 = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
            sc_ooo_80.stairs.append(
                StairEdge(
                    edge_id="ab",
                    from_floor="floor_0",
                    to_floor="floor_2",
                    keyframe_ids=("obs_ab",),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(3.0, 0.0, 2.5),
                )
            )
            st_ooo_80.attach_scene_graph_skeleton(sc_ooo_80)
            ret_ooo_same_rev.sync_from_sources(
                led_ooo,
                hybrid_store=st_ooo_80,
                skeleton_published_ns=80,
                skeleton_pose_revision=2,
                as_of_ns=80,
                pose_revision=2,
            )
            st_ooo_45 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab"},
                resolved_revisions={"obs_ab": 2},
                pose_revision=2,
            )
            sc_ooo_45 = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
            sc_ooo_45.stairs.append(
                StairEdge(
                    edge_id="ab",
                    from_floor="floor_0",
                    to_floor="floor_8",
                    keyframe_ids=("obs_ab",),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(4.0, 0.0, 3.0),
                )
            )
            st_ooo_45.attach_scene_graph_skeleton(sc_ooo_45)
            ret_ooo_same_rev.sync_from_sources(
                led_ooo,
                hybrid_store=st_ooo_45,
                skeleton_published_ns=45,
                skeleton_pose_revision=2,
                as_of_ns=80,
                pose_revision=2,
            )
            e_same_45 = ret_ooo_same_rev.graph._edge_at("topo_skel:stair_ab", 50, 2)
            self.assertIsNotNone(e_same_45)
            assert e_same_45 is not None
            self.assertEqual(e_same_45.dst_id, "floor:floor_8")
            self.assertIsNotNone(ret_ooo_same_rev.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_0", 50, 2))
            self.assertIsNotNone(ret_ooo_same_rev.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_8", 50, 2))
            self.assertIsNone(ret_ooo_same_rev.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 50, 2))
            self.assertFalse(ret_ooo_same_rev.tree.prune_candidates("chair", floor_hints=("floor_8",), as_of_ns=50, pose_revision=2).fallback_triggered)
            self.assertTrue(ret_ooo_same_rev.tree.prune_candidates("chair", floor_hints=("floor_2",), as_of_ns=50, pose_revision=2).fallback_triggered)

            e_same_80 = ret_ooo_same_rev.graph._edge_at("topo_skel:stair_ab", 80, 2)
            self.assertIsNotNone(e_same_80)
            assert e_same_80 is not None
            self.assertEqual(e_same_80.dst_id, "floor:floor_2")
            self.assertIsNotNone(ret_ooo_same_rev.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_0", 80, 2))
            self.assertIsNotNone(ret_ooo_same_rev.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 80, 2))
            self.assertIsNone(ret_ooo_same_rev.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_8", 80, 2))
            self.assertFalse(ret_ooo_same_rev.tree.prune_candidates("chair", floor_hints=("floor_2",), as_of_ns=80, pose_revision=2).fallback_triggered)
            self.assertTrue(ret_ooo_same_rev.tree.prune_candidates("chair", floor_hints=("floor_8",), as_of_ns=80, pose_revision=2).fallback_triggered)

            # 同签名乱序补发：先发 floor_2@(80,2)，再同签名补发 floor_2@(45,2) -> (50,2) 与 (80,2) 主边、两端网关、树父链接均可见
            ret_ooo_samesig = TreeGraphRetriever()
            ret_ooo_samesig.sync_from_sources(
                led_ooo,
                hybrid_store=st_ooo_80,
                skeleton_published_ns=80,
                skeleton_pose_revision=2,
                as_of_ns=80,
                pose_revision=2,
            )
            ret_ooo_samesig.sync_from_sources(
                led_ooo,
                hybrid_store=st_ooo_80,
                skeleton_published_ns=45,
                skeleton_pose_revision=2,
                as_of_ns=80,
                pose_revision=2,
            )
            for ts_chk in (50, 80):
                e_ss = ret_ooo_samesig.graph._edge_at("topo_skel:stair_ab", ts_chk, 2)
                self.assertIsNotNone(e_ss)
                assert e_ss is not None
                self.assertEqual(e_ss.dst_id, "floor:floor_2")
                self.assertIsNotNone(ret_ooo_samesig.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_0", ts_chk, 2))
                self.assertIsNotNone(ret_ooo_samesig.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", ts_chk, 2))
                self.assertFalse(ret_ooo_samesig.tree.prune_candidates("chair", floor_hints=("floor_2",), as_of_ns=ts_chk, pose_revision=2).fallback_triggered)

            # 先写 AB-v2@(80,3) 再乱序写回 AB-v1@(45,2)（换楼层端点与 end_xyz），再以 (skel=90, skel_rev=2, as_of=90, rev=3) 回放与发真 [] 空快照 @(90,2)
            ret_ooo_cross = TreeGraphRetriever()
            st_v2 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab"},
                resolved_revisions={"obs_ab": 3},
                pose_revision=3,
            )
            sc_v2 = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
            stair_v2 = StairEdge(
                edge_id="ab",
                from_floor="floor_7",
                to_floor="floor_1",
                keyframe_ids=("obs_ab",),
                start_xyz=(0.0, 0.0, 0.0),
                end_xyz=(2.0, 0.0, 1.5),
            )
            sc_v2.stairs.append(stair_v2)
            st_v2.attach_scene_graph_skeleton(sc_v2)
            ret_ooo_cross.sync_from_sources(
                led_ooo,
                hybrid_store=st_v2,
                skeleton_published_ns=80,
                skeleton_pose_revision=3,
                as_of_ns=80,
                pose_revision=3,
            )

            st_v1 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab"},
                resolved_revisions={"obs_ab": 2},
                pose_revision=2,
            )
            sc_v1 = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
            stair_v1 = StairEdge(
                edge_id="ab",
                from_floor="floor_7",
                to_floor="floor_9",
                keyframe_ids=("obs_ab",),
                start_xyz=(0.0, 0.0, 0.0),
                end_xyz=(5.0, 0.0, 4.0),
            )
            sc_v1.stairs.append(stair_v1)
            st_v1.attach_scene_graph_skeleton(sc_v1)
            ret_ooo_cross.sync_from_sources(
                led_ooo,
                hybrid_store=st_v1,
                skeleton_published_ns=45,
                skeleton_pose_revision=2,
                as_of_ns=90,
                pose_revision=3,
            )
            ret_ooo_cross.sync_from_sources(
                led_ooo,
                hybrid_store=st_v1,
                skeleton_published_ns=90,
                skeleton_pose_revision=2,
                as_of_ns=90,
                pose_revision=3,
            )
            e_r2 = ret_ooo_cross.graph._edge_at("topo_skel:stair_ab", 90, 2)
            self.assertIsNotNone(e_r2)
            assert e_r2 is not None
            self.assertEqual(e_r2.dst_id, "floor:floor_9")
            self.assertEqual(e_r2.metadata.get("geom_sig"), skeleton_edge_version_sig(st_v1.skeleton_edges[0])[3:])
            self.assertIsNotNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_7", 90, 2))
            self.assertIsNotNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_9", 90, 2))
            self.assertIsNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_1", 90, 2))
            self.assertFalse(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_7",), as_of_ns=90, pose_revision=2).fallback_triggered)
            self.assertFalse(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_9",), as_of_ns=90, pose_revision=2).fallback_triggered)
            self.assertTrue(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_1",), as_of_ns=90, pose_revision=2).fallback_triggered)

            e_r3 = ret_ooo_cross.graph._edge_at("topo_skel:stair_ab", 90, 3)
            self.assertIsNotNone(e_r3)
            assert e_r3 is not None
            self.assertEqual(e_r3.dst_id, "floor:floor_1")
            self.assertEqual(e_r3.metadata.get("geom_sig"), skeleton_edge_version_sig(st_v2.skeleton_edges[0])[3:])
            self.assertIsNotNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_7", 90, 3))
            self.assertIsNotNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_1", 90, 3))
            self.assertIsNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_9", 90, 3))
            self.assertFalse(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_7",), as_of_ns=90, pose_revision=3).fallback_triggered)
            self.assertFalse(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_1",), as_of_ns=90, pose_revision=3).fallback_triggered)
            self.assertTrue(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_9",), as_of_ns=90, pose_revision=3).fallback_triggered)

            # 再在 (90, 2) 发真 [] 空快照：仅撤销 rev=2 对应 v1 主边/网关/树父链接，rev=3 的 v2 主边、两端网关及树父链接必须全部保持完整
            st_empty_90 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_ab": "sm_ab"},
                resolved_revisions={"obs_ab": 2},
                pose_revision=2,
            )
            ret_ooo_cross.sync_from_sources(
                led_ooo,
                hybrid_store=st_empty_90,
                skeleton_published_ns=90,
                skeleton_pose_revision=2,
                as_of_ns=90,
                pose_revision=3,
            )
            self.assertIsNone(ret_ooo_cross.graph._edge_at("topo_skel:stair_ab", 90, 2))
            self.assertIsNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_7", 90, 2))
            self.assertIsNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_9", 90, 2))
            self.assertIsNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_1", 90, 2))
            self.assertTrue(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_9",), as_of_ns=90, pose_revision=2).fallback_triggered)
            self.assertTrue(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_7",), as_of_ns=90, pose_revision=2).fallback_triggered)

            e_r3_after = ret_ooo_cross.graph._edge_at("topo_skel:stair_ab", 90, 3)
            self.assertIsNotNone(e_r3_after)
            assert e_r3_after is not None
            self.assertEqual(e_r3_after.dst_id, "floor:floor_1")
            self.assertEqual(e_r3_after.metadata.get("geom_sig"), skeleton_edge_version_sig(st_v2.skeleton_edges[0])[3:])
            self.assertIsNotNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_7", 90, 3))
            self.assertIsNotNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_1", 90, 3))
            self.assertIsNone(ret_ooo_cross.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_9", 90, 3))
            pr_r3_f7 = ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_7",), as_of_ns=90, pose_revision=3)
            pr_r3_f1 = ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_1",), as_of_ns=90, pose_revision=3)
            self.assertFalse(pr_r3_f7.fallback_triggered)
            self.assertFalse(pr_r3_f1.fallback_triggered)
            self.assertIn("obs:obs_ab", pr_r3_f1.leaf_ids)
            self.assertIn("inst:inst_ooo_chair", pr_r3_f1.leaf_ids)
            self.assertGreater(pr_r3_f1.leaf_membership["obs:obs_ab"], 0.0)
            self.assertGreater(pr_r3_f1.leaf_membership["inst:inst_ooo_chair"], 0.0)
            self.assertTrue(ret_ooo_cross.tree.prune_candidates("chair", floor_hints=("floor_9",), as_of_ns=90, pose_revision=3).fallback_triggered)

            # 3g) 超前显式快照不篡改修订、v2->[]->v1 到达序等价、A@45->A@80->B@60 重复签名保序、三端点 C@100->B@120->A@45、与“实例∩骨架”交集区间
            # (1) 超出 pose_revision=2 前缀的 skeleton_pose_revision=3 空快照不得被写为 (90,2)
            ret_future_guard = TreeGraphRetriever()
            ret_future_guard.sync_from_sources(
                led_ooo,
                hybrid_store=st_v1,
                skeleton_published_ns=45,
                skeleton_pose_revision=2,
                as_of_ns=45,
                pose_revision=2,
            )
            ret_future_guard.sync_from_sources(
                led_ooo,
                hybrid_store=st_empty_90,
                skeleton_published_ns=90,
                skeleton_pose_revision=3,
                as_of_ns=90,
                pose_revision=2,
            )
            self.assertIsNotNone(ret_future_guard.graph._edge_at("topo_skel:stair_ab", 90, 2))
            self.assertIsNotNone(ret_future_guard.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_9", 90, 2))
            pr_fg_before = ret_future_guard.tree.prune_candidates("chair", floor_hints=("floor_9",), as_of_ns=90, pose_revision=2)
            self.assertFalse(pr_fg_before.fallback_triggered)
            self.assertIn("inst:inst_ooo_chair", pr_fg_before.leaf_ids)
            # 当查询前缀推进到 pose_revision=3 后，@(90,3) 空快照在 rev=3 生效，同时 rev=2 仍保持完整
            ret_future_guard.sync_from_sources(
                led_ooo,
                hybrid_store=st_empty_90,
                skeleton_published_ns=90,
                skeleton_pose_revision=3,
                as_of_ns=90,
                pose_revision=3,
            )
            self.assertIsNotNone(ret_future_guard.graph._edge_at("topo_skel:stair_ab", 90, 2))
            self.assertIsNone(ret_future_guard.graph._edge_at("topo_skel:stair_ab", 90, 3))
            self.assertIsNone(ret_future_guard.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_9", 90, 3))

            # (2) v2@(80,3) -> []@(90,2) -> v1@(45,2) 乱序到达（空快照先于低修订旧边），与正序 v1->[]->v2 完全等价
            ret_rev_order = TreeGraphRetriever()
            ret_rev_order.sync_from_sources(
                led_ooo, hybrid_store=st_v2, skeleton_published_ns=80, skeleton_pose_revision=3, as_of_ns=90, pose_revision=3
            )
            ret_rev_order.sync_from_sources(
                led_ooo, hybrid_store=st_empty_90, skeleton_published_ns=90, skeleton_pose_revision=2, as_of_ns=90, pose_revision=3
            )
            ret_rev_order.sync_from_sources(
                led_ooo, hybrid_store=st_v1, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=90, pose_revision=3
            )
            e_ro_50 = ret_rev_order.graph._edge_at("topo_skel:stair_ab", 50, 2)
            self.assertIsNotNone(e_ro_50)
            assert e_ro_50 is not None
            self.assertEqual(e_ro_50.dst_id, "floor:floor_9")
            self.assertIsNone(ret_rev_order.graph._edge_at("topo_skel:stair_ab", 90, 2))
            self.assertIsNone(ret_rev_order.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_9", 90, 2))
            e_ro_90_3 = ret_rev_order.graph._edge_at("topo_skel:stair_ab", 90, 3)
            self.assertIsNotNone(e_ro_90_3)
            assert e_ro_90_3 is not None
            self.assertEqual(e_ro_90_3.dst_id, "floor:floor_1")
            pr_ro_90_3 = ret_rev_order.tree.prune_candidates("chair", floor_hints=("floor_1",), as_of_ns=90, pose_revision=3)
            self.assertFalse(pr_ro_90_3.fallback_triggered)
            self.assertIn("obs:obs_ab", pr_ro_90_3.leaf_ids)
            self.assertIn("inst:inst_ooo_chair", pr_ro_90_3.leaf_ids)

            # (3) 同修订 A@45 -> A@80 -> B@60：重复签名 A@80 不可被去重吞掉，查 50/65/80 必依次得 A/B/A
            ret_aba = TreeGraphRetriever()
            ret_aba.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            ret_aba.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, skeleton_published_ns=80, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            ret_aba.sync_from_sources(led_ooo, hybrid_store=st_ooo_45, skeleton_published_ns=60, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            self.assertEqual(ret_aba.graph._edge_at("topo_skel:stair_ab", 50, 2).dst_id, "floor:floor_2")  # type: ignore[union-attr]
            self.assertEqual(ret_aba.graph._edge_at("topo_skel:stair_ab", 65, 2).dst_id, "floor:floor_8")  # type: ignore[union-attr]
            self.assertEqual(ret_aba.graph._edge_at("topo_skel:stair_ab", 80, 2).dst_id, "floor:floor_2")  # type: ignore[union-attr]
            self.assertIsNone(ret_aba.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_8", 80, 2))
            self.assertIsNotNone(ret_aba.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 80, 2))

            # (4) 三端点乱序 C@(100,4) -> B@(120,3) -> A@(45,2)：A 在 (100,4) 与 (120,3) 双后继均必须关闭独有网关
            led_3ep = CausalMemoryLedger()
            led_3ep.publish_submap_pose("sm_3", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_3ep.record_observation(
                ImmutableObservation(
                    observation_id="obs_3",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_3",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            for r_i, p_i in ((2, 40), (3, 80), (4, 90)):
                led_3ep.publish_submap_pose("sm_3", r_i, np.eye(4, dtype=np.float64), published_ns=p_i, source=f"r{r_i}")
            st_a3 = HybridSceneStore(anchor_poses_world={"obs_3": np.eye(4)}, anchor_submaps={"obs_3": "sm_3"}, resolved_revisions={"obs_3": 2}, pose_revision=2)
            sc_a3 = KeyframeSceneGraph(keyframe_poses={"obs_3": np.eye(4)}); sc_a3.stairs.append(StairEdge("3", "floor_7", "floor_A", ("obs_3",), (0,0,0), (1,0,1)))
            st_a3.attach_scene_graph_skeleton(sc_a3)
            st_b3 = HybridSceneStore(anchor_poses_world={"obs_3": np.eye(4)}, anchor_submaps={"obs_3": "sm_3"}, resolved_revisions={"obs_3": 3}, pose_revision=3)
            sc_b3 = KeyframeSceneGraph(keyframe_poses={"obs_3": np.eye(4)}); sc_b3.stairs.append(StairEdge("3", "floor_7", "floor_B", ("obs_3",), (0,0,0), (2,0,2)))
            st_b3.attach_scene_graph_skeleton(sc_b3)
            st_c3 = HybridSceneStore(anchor_poses_world={"obs_3": np.eye(4)}, anchor_submaps={"obs_3": "sm_3"}, resolved_revisions={"obs_3": 4}, pose_revision=4)
            sc_c3 = KeyframeSceneGraph(keyframe_poses={"obs_3": np.eye(4)}); sc_c3.stairs.append(StairEdge("3", "floor_7", "floor_C", ("obs_3",), (0,0,0), (3,0,3)))
            st_c3.attach_scene_graph_skeleton(sc_c3)
            ret_3ep = TreeGraphRetriever()
            ret_3ep.sync_from_sources(led_3ep, hybrid_store=st_c3, skeleton_published_ns=100, skeleton_pose_revision=4, as_of_ns=120, pose_revision=4)
            ret_3ep.sync_from_sources(led_3ep, hybrid_store=st_b3, skeleton_published_ns=120, skeleton_pose_revision=3, as_of_ns=120, pose_revision=4)
            ret_3ep.sync_from_sources(led_3ep, hybrid_store=st_a3, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=120, pose_revision=4)
            self.assertEqual(ret_3ep.graph._edge_at("topo_skel:stair_3", 90, 4).dst_id, "floor:floor_A")  # type: ignore[union-attr]
            self.assertEqual(ret_3ep.graph._edge_at("topo_skel:stair_3", 100, 4).dst_id, "floor:floor_C")  # type: ignore[union-attr]
            self.assertIsNone(ret_3ep.graph._edge_at("gateway:stair_3:obs_3:floor:floor_A", 100, 4))
            self.assertIsNotNone(ret_3ep.graph._edge_at("gateway:stair_3:obs_3:floor:floor_C", 100, 4))
            self.assertEqual(ret_3ep.graph._edge_at("topo_skel:stair_3", 120, 3).dst_id, "floor:floor_B")  # type: ignore[union-attr]
            self.assertIsNone(ret_3ep.graph._edge_at("gateway:stair_3:obs_3:floor:floor_A", 120, 3))
            self.assertIsNotNone(ret_3ep.graph._edge_at("gateway:stair_3:obs_3:floor:floor_B", 120, 3))

            # (5) 同修订实例 learned_ns=85 与骨架有效期 [45, 80) 交集为空：无论正序还是乱序补发均绝不让实例在 t=90 仍挂旧 floor_8
            led_isect = CausalMemoryLedger()
            led_isect.publish_submap_pose("sm_is", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_isect.record_observation(
                ImmutableObservation(
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_is",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_isect.publish_submap_pose("sm_is", 2, np.eye(4, dtype=np.float64), published_ns=40, source="loop")
            led_isect.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_late_inst",
                    instance_id="inst_late_85",
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    timestamp_ns=20,
                    learned_ns=85,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.8),
                    label="desk",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            st_is_80 = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_is"}, resolved_revisions={"obs_ab": 2}, pose_revision=2)
            st_is_80.attach_scene_graph_skeleton(sc_ooo_80)
            st_is_45 = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_is"}, resolved_revisions={"obs_ab": 2}, pose_revision=2)
            st_is_45.attach_scene_graph_skeleton(sc_ooo_45)
            isect_results: list[tuple[tuple[str, ...], dict[str, float]]] = []
            for first_st, first_ts, second_st, second_ts in (
                (st_is_80, 80, st_is_45, 45),
                (st_is_45, 45, st_is_80, 80),
            ):
                ret_is = TreeGraphRetriever()
                ret_is.sync_from_sources(led_isect, hybrid_store=first_st, skeleton_published_ns=first_ts, skeleton_pose_revision=2, as_of_ns=90, pose_revision=2)
                ret_is.sync_from_sources(led_isect, hybrid_store=second_st, skeleton_published_ns=second_ts, skeleton_pose_revision=2, as_of_ns=90, pose_revision=2)
                pr_is_f8 = ret_is.tree.prune_candidates("desk", floor_hints=("floor_8",), as_of_ns=90, pose_revision=2)
                self.assertTrue(pr_is_f8.fallback_triggered)
                pr_is_f2 = ret_is.tree.prune_candidates("desk", floor_hints=("floor_2",), as_of_ns=90, pose_revision=2)
                self.assertFalse(pr_is_f2.fallback_triggered)
                self.assertIn("inst:inst_late_85", pr_is_f2.leaf_ids)
                self.assertGreater(pr_is_f2.leaf_membership["inst:inst_late_85"], 0.0)
                isect_results.append((pr_is_f2.leaf_ids, dict(pr_is_f2.leaf_membership)))
            self.assertEqual(isect_results[0], isect_results[1])

            # 3h) 补全审计反例：交替撤销、历史 identity_swapped + daemon 跨修订、anchored_to 双向到达序、
            #     同签名双顺序 edge_evidence/DiffusionHit.evidence_ns、省略 skeleton_pose_revision 宽窄对照与 revision_ordered 标旧冲突
            # (1) 普通同步 <-> 显式快照交替撤销
            ret_ord_then_empty = TreeGraphRetriever()
            ret_ord_then_empty.sync_from_sources(
                led_ooo,
                hybrid_store=st_ooo_80,
                hybrid_published_ns=40,
                as_of_ns=40,
                pose_revision=2,
            )
            self.assertIsNotNone(ret_ord_then_empty.graph._edge_at("topo_skel:stair_ab", 40, 2))
            ret_ord_then_empty.sync_from_sources(
                led_ooo,
                hybrid_store=st_empty_90,
                skeleton_published_ns=60,
                skeleton_pose_revision=2,
                as_of_ns=60,
                pose_revision=2,
            )
            self.assertIsNotNone(ret_ord_then_empty.graph._edge_at("topo_skel:stair_ab", 50, 2))
            self.assertIsNone(ret_ord_then_empty.graph._edge_at("topo_skel:stair_ab", 60, 2))
            self.assertIsNone(ret_ord_then_empty.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 60, 2))
            self.assertTrue(ret_ord_then_empty.tree.prune_candidates("chair", floor_hints=("floor_2",), as_of_ns=60, pose_revision=2).fallback_triggered)

            ret_exp_then_ord = TreeGraphRetriever()
            ret_exp_then_ord.sync_from_sources(
                led_ooo,
                hybrid_store=st_ooo_80,
                skeleton_published_ns=45,
                skeleton_pose_revision=2,
                as_of_ns=45,
                pose_revision=2,
            )
            self.assertIsNotNone(ret_exp_then_ord.graph._edge_at("topo_skel:stair_ab", 50, 2))
            ret_exp_then_ord.sync_from_sources(
                led_ooo,
                hybrid_store=st_empty_90,
                hybrid_published_ns=60,
                as_of_ns=60,
                pose_revision=2,
            )
            self.assertIsNone(ret_exp_then_ord.graph._edge_at("topo_skel:stair_ab", 60, 2))
            # 再次重放显式 A@(45, 2)，普通同步在 t=60 的撤销绝不得被清空而令 (60, 2) 复现
            ret_exp_then_ord.sync_from_sources(
                led_ooo,
                hybrid_store=st_ooo_80,
                skeleton_published_ns=45,
                skeleton_pose_revision=2,
                as_of_ns=60,
                pose_revision=2,
            )
            self.assertIsNotNone(ret_exp_then_ord.graph._edge_at("topo_skel:stair_ab", 50, 2))
            self.assertIsNone(ret_exp_then_ord.graph._edge_at("topo_skel:stair_ab", 60, 2))
            self.assertIsNone(ret_exp_then_ord.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 60, 2))

            # (2a) 历史 identity_swapped 关闭区间 + 跨修订骨架重编（floor_2@(80,2) 配 learned_ns=85，t=95 关闭后同步 floor_3@(100,3)）
            led_hist_swap = CausalMemoryLedger()
            led_hist_swap.publish_submap_pose("sm_hs", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_hist_swap.record_observation(
                ImmutableObservation(
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_hs",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_hist_swap.publish_submap_pose("sm_hs", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
            led_hist_swap.publish_submap_pose("sm_hs", 3, np.eye(4, dtype=np.float64), published_ns=98, source="r3")
            led_hist_swap.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_hs_85",
                    instance_id="inst_hs_85",
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    timestamp_ns=20,
                    learned_ns=85,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.8),
                    label="lamp",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            led_hist_swap.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_hs_95_swap",
                    instance_id="inst_hs_85",
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    timestamp_ns=20,
                    learned_ns=95,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.8),
                    label="lamp",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                    existence_status="identity_swapped",
                )
            )
            st_hs_r2 = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_hs"}, resolved_revisions={"obs_ab": 2}, pose_revision=2)
            st_hs_r2.attach_scene_graph_skeleton(sc_ooo_80)
            sc_hs_r3 = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4)})
            sc_hs_r3.stairs.append(StairEdge("ab", "floor_0", "floor_3", ("obs_ab",), (0, 0, 0), (3, 0, 3)))
            st_hs_r3 = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_hs"}, resolved_revisions={"obs_ab": 3}, pose_revision=3)
            st_hs_r3.attach_scene_graph_skeleton(sc_hs_r3)
            ret_hs = TreeGraphRetriever()
            ret_hs.sync_from_sources(led_hist_swap, hybrid_store=st_hs_r2, skeleton_published_ns=80, skeleton_pose_revision=2, as_of_ns=100, pose_revision=3)
            ret_hs.sync_from_sources(led_hist_swap, hybrid_store=st_hs_r3, skeleton_published_ns=100, skeleton_pose_revision=3, as_of_ns=100, pose_revision=3)
            pr_hs_90 = ret_hs.tree.prune_candidates("lamp", floor_hints=("floor_2",), as_of_ns=90, pose_revision=2)
            self.assertFalse(pr_hs_90.fallback_triggered)
            self.assertIn("inst:inst_hs_85", pr_hs_90.leaf_ids)
            self.assertGreater(pr_hs_90.leaf_membership["inst:inst_hs_85"], 0.0)
            pr_hs_95 = ret_hs.tree.prune_candidates("lamp", floor_hints=("floor_2",), as_of_ns=95, pose_revision=2)
            self.assertNotIn("inst:inst_hs_85", pr_hs_95.leaf_ids)

            # (2b) daemon 跨修订替换 A@(45,2) -> B@(80,3) 后，learned_ns=85 实例在修订 2 高时间 (90,2) 回查仍有效
            d_cross = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_cross_rev",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_cross.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="lamp")
            k_cr = d_cross.current_kf_id or ""
            sid_cr = d_cross.causal_ledger.get_observation(k_cr).submap_id  # type: ignore[union-attr]
            d_cross.reproject_pose_revision({sid_cr: np.eye(4, dtype=np.float64)}, pose_revision=2, published_ns=40_000_000_000)
            d_cross.memory.graph.stairs.append(
                StairEdge(
                    edge_id="cr",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=(k_cr,),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(0.0, 2.0, 1.5),
                )
            )
            d_cross.sync_tree_graph_retriever()
            # 确认 A 在 <= 45s 入库
            self.assertLessEqual(int(d_cross._skeleton_history[-1][0]), 45_000_000_000)
            # 在 t=80s, rev=3 替换 B，并追加 learned_ns=85s 实例，使 (90s, rev=2) 处于 A@(45s,2) 之下但高于 80s
            d_cross.reproject_pose_revision({sid_cr: np.eye(4, dtype=np.float64)}, pose_revision=3, published_ns=80_000_000_000)
            d_cross.memory.graph.stairs[0] = StairEdge(
                edge_id="cr",
                from_floor="floor_0",
                to_floor="floor_2",
                keyframe_ids=(k_cr,),
                start_xyz=(0.0, 0.0, 0.0),
                end_xyz=(1.0, 2.0, 2.5),
            )
            d_cross.sync_tree_graph_retriever()
            obs_cr = d_cross.causal_ledger.get_observation(k_cr)
            assert obs_cr is not None
            d_cross.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_cr_85",
                    instance_id="inst_cr_85",
                    observation_id=k_cr,
                    frame_id=obs_cr.frame_id,
                    timestamp_ns=int(obs_cr.timestamp_ns),
                    learned_ns=85_000_000_000,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.6),
                    label="vase",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            ret_cr_r2, _ = d_cross._build_isolated_prefix_retriever(90_000_000_000, 2)
            pr_cr_r2 = ret_cr_r2.tree.prune_candidates("vase", floor_hints=("floor_1",), as_of_ns=90_000_000_000, pose_revision=2)
            self.assertFalse(pr_cr_r2.fallback_triggered)
            self.assertIn("inst:inst_cr_85", pr_cr_r2.leaf_ids)
            ret_cr_r3, _ = d_cross._build_isolated_prefix_retriever(90_000_000_000, 3)
            self.assertFalse(ret_cr_r3.tree.prune_candidates("vase", floor_hints=("floor_2",), as_of_ns=90_000_000_000, pose_revision=3).fallback_triggered)
            self.assertTrue(ret_cr_r3.tree.prune_candidates("vase", floor_hints=("floor_1",), as_of_ns=90_000_000_000, pose_revision=3).fallback_triggered)
            # 直接在含 rev=3 替代边的高修订隔离检索器 ret_cr_r3 上回查 (90s, rev=2)，必须仍命中 rev=2 的 floor_1 与实例
            pr_cr_r3_back2 = ret_cr_r3.tree.prune_candidates("vase", floor_hints=("floor_1",), as_of_ns=90_000_000_000, pose_revision=2)
            self.assertFalse(pr_cr_r3_back2.fallback_triggered)
            self.assertIn("inst:inst_cr_85", pr_cr_r3_back2.leaf_ids)

            # (3) 几何骨架边 anchored_to 双向到达序：(80,3)->[](45,2) vs [](45,2)->(80,3) 均保留正/反边与最新缓存
            from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.types import HybridObjectRecord

            led_anch = CausalMemoryLedger()
            led_anch.publish_submap_pose("sm_an", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_anch.record_observation(
                ImmutableObservation(
                    observation_id="obs_an",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_an",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            led_anch.publish_submap_pose("sm_an", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
            led_anch.publish_submap_pose("sm_an", 3, np.eye(4, dtype=np.float64), published_ns=70, source="r3")
            obj_an = HybridObjectRecord(
                object_id="geom_chair_an",
                geometric_category="chair",
                submap_id="sm_an",
                anchor_observation_id="obs_an",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(1.0, 0.0, 0.0),
                center_world_xyz=(1.0, 0.0, 0.0),
                obb_extent_lwh_m=(0.5, 0.5, 0.8),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=12,
                semantic_label="chair",
                observation_ids=("obs_an",),
            )
            anch_edge = SkeletonEdge(
                edge_id="anch_obs_chair",
                parent_id="obs_an",
                child_id="geom_chair_an",
                relation="anchored_to",
                submap_id="sm_an",
                anchor_observation_id="obs_an",
                source_observation_ids=("obs_an",),
            )
            st_an_80 = HybridSceneStore(
                objects=[obj_an],
                skeleton_edges=[anch_edge],
                anchor_poses_world={"obs_an": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_an": "sm_an"},
                resolved_revisions={"obs_an": 3},
                pose_revision=3,
                published_ns=80,
            )
            st_an_45 = HybridSceneStore(
                objects=[],
                skeleton_edges=[],
                anchor_poses_world={"obs_an": np.eye(4, dtype=np.float64)},
                anchor_submaps={"obs_an": "sm_an"},
                resolved_revisions={"obs_an": 2},
                pose_revision=2,
                published_ns=45,
            )
            anch_results: list[tuple[tuple[str, str], tuple[str, str], tuple[str, str]]] = []
            for seq_calls in (
                ((st_an_80, 80, 3), (st_an_45, 45, 2)),
                ((st_an_45, 45, 2), (st_an_80, 80, 3)),
            ):
                ret_an = TreeGraphRetriever()
                for st_cur, sk_ts, sk_rev in seq_calls:
                    ret_an.sync_from_sources(
                        led_anch,
                        hybrid_store=st_cur,
                        skeleton_published_ns=sk_ts,
                        skeleton_pose_revision=sk_rev,
                        as_of_ns=80,
                        pose_revision=3,
                    )
                ef = ret_an.graph._edge_at("topo_skel:anch_obs_chair", 80, 3)
                er = ret_an.graph._edge_at("topo_skel:anch_obs_chair::rev", 80, 3)
                ec = ret_an.graph._edges.get("topo_skel:anch_obs_chair")
                ecr = ret_an.graph._edges.get("topo_skel:anch_obs_chair::rev")
                self.assertIsNotNone(ef)
                self.assertIsNotNone(er)
                self.assertIsNotNone(ec)
                self.assertIsNotNone(ecr)
                assert ef is not None and er is not None and ec is not None and ecr is not None
                anch_results.append(((ef.src_id, ef.dst_id), (er.src_id, er.dst_id), (ec.src_id, ec.dst_id)))
                self.assertEqual((ecr.src_id, ecr.dst_id), ("geom:geom_chair_an", "obs:obs_an"))
            self.assertEqual(anch_results[0], anch_results[1])
            self.assertEqual(anch_results[0][0], ("obs:obs_an", "geom:geom_chair_an"))

            # 同库 st_an_80 宽建(80,3) -> 窄同步(45,2) 不可写撤销毁掉 (80,3) 正/反边与最新缓存；且窄同步内不可提前泄边
            ret_same_wn = TreeGraphRetriever()
            ret_same_wn.sync_from_sources(led_anch, hybrid_store=st_an_80, as_of_ns=80, pose_revision=3)
            ret_same_wn.sync_from_sources(led_anch, hybrid_store=st_an_80, as_of_ns=45, pose_revision=2)
            self.assertIsNotNone(ret_same_wn.graph._edge_at("topo_skel:anch_obs_chair", 80, 3))
            self.assertIsNotNone(ret_same_wn.graph._edge_at("topo_skel:anch_obs_chair::rev", 80, 3))
            self.assertIn("topo_skel:anch_obs_chair", ret_same_wn.graph._edges)
            self.assertIn("topo_skel:anch_obs_chair::rev", ret_same_wn.graph._edges)
            ret_same_narrow_first = TreeGraphRetriever()
            ret_same_narrow_first.sync_from_sources(led_anch, hybrid_store=st_an_80, as_of_ns=45, pose_revision=2)
            self.assertNotIn("topo_skel:anch_obs_chair", ret_same_narrow_first.graph._edges)
            ret_same_narrow_first.sync_from_sources(led_anch, hybrid_store=st_an_80, as_of_ns=80, pose_revision=3)
            self.assertIsNotNone(ret_same_narrow_first.graph._edge_at("topo_skel:anch_obs_chair", 80, 3))

            # 同 ID 几何边换锚点 (obs_a->obj@(45,2) vs obs_b->obj@(80,2)) 乱序到达，双顺序正/反边、_edges 与 _active_geom_edges 必须完全一致
            led_reanch = CausalMemoryLedger()
            led_reanch.publish_submap_pose("sm_ra", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
            led_reanch.record_observation(ImmutableObservation("obs_ra", 20, "habitat_rgbd:front", "sm_ra", T_submap_obs=np.eye(4)))
            led_reanch.record_observation(ImmutableObservation("obs_rb", 25, "habitat_rgbd:front", "sm_ra", T_submap_obs=np.eye(4)))
            led_reanch.publish_submap_pose("sm_ra", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
            obj_ra = HybridObjectRecord(
                object_id="geom_table_ra",
                geometric_category="table",
                submap_id="sm_ra",
                anchor_observation_id="obs_ra",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(0.5, 0.0, 0.0),
                center_world_xyz=(0.5, 0.0, 0.0),
                obb_extent_lwh_m=(0.8, 0.8, 0.8),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=12,
                semantic_label="table",
                observation_ids=("obs_ra", "obs_rb"),
            )
            e_ra_45 = SkeletonEdge("anch_ra", "obs_ra", "geom_table_ra", "anchored_to", "sm_ra", "obs_ra", source_observation_ids=("obs_ra",))
            e_ra_80 = SkeletonEdge("anch_ra", "obs_rb", "geom_table_ra", "anchored_to", "sm_ra", "obs_rb", source_observation_ids=("obs_rb",))
            e_sup_80 = SkeletonEdge("sup_ra", "geom_table_ra", "geom_chair_ra", "supports", "sm_ra", "obs_rb", source_observation_ids=("obs_rb",))
            obj_ra_ch = HybridObjectRecord(
                object_id="geom_chair_ra",
                geometric_category="chair",
                submap_id="sm_ra",
                anchor_observation_id="obs_rb",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(1.0, 0.0, 0.0),
                center_world_xyz=(1.0, 0.0, 0.0),
                obb_extent_lwh_m=(0.5, 0.5, 0.8),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=12,
                semantic_label="chair",
                observation_ids=("obs_rb",),
            )
            st_ra_45 = HybridSceneStore(
                objects=[obj_ra],
                skeleton_edges=[e_ra_45],
                anchor_poses_world={"obs_ra": np.eye(4)},
                anchor_submaps={"obs_ra": "sm_ra"},
                resolved_revisions={"obs_ra": 2},
                pose_revision=2,
                published_ns=45,
            )
            st_ra_80 = HybridSceneStore(
                objects=[obj_ra, obj_ra_ch],
                skeleton_edges=[e_ra_80, e_sup_80],
                anchor_poses_world={"obs_ra": np.eye(4), "obs_rb": np.eye(4)},
                anchor_submaps={"obs_ra": "sm_ra", "obs_rb": "sm_ra"},
                resolved_revisions={"obs_ra": 2, "obs_rb": 2},
                pose_revision=2,
                published_ns=80,
            )
            ra_results: list[tuple[tuple[str, str, str, str], tuple[str, str, str, str], tuple[str, str, str, str], tuple[Any, ...], tuple[str, str, str, str]]] = []
            for seq_ra in ((st_ra_45, st_ra_80), (st_ra_80, st_ra_45)):
                ret_ra = TreeGraphRetriever()
                for st_cur in seq_ra:
                    ret_ra.sync_from_sources(led_reanch, hybrid_store=st_cur, as_of_ns=80, pose_revision=2)
                ea_45 = ret_ra.graph._edge_at("topo_skel:anch_ra", 50, 2)
                ear_45 = ret_ra.graph._edge_at("topo_skel:anch_ra::rev", 50, 2)
                ea_80 = ret_ra.graph._edge_at("topo_skel:anch_ra", 80, 2)
                ear_80 = ret_ra.graph._edge_at("topo_skel:anch_ra::rev", 80, 2)
                eac = ret_ra.graph._edges.get("topo_skel:anch_ra")
                eacr = ret_ra.graph._edges.get("topo_skel:anch_ra::rev")
                esup = ret_ra.graph._edge_at("topo_skel:sup_ra", 80, 2)
                esupr = ret_ra.graph._edge_at("topo_skel:sup_ra::rev", 80, 2)
                assert ea_45 is not None and ear_45 is not None and ea_80 is not None and ear_80 is not None
                assert eac is not None and eacr is not None and esup is not None and esupr is not None
                ra_results.append((
                    (ea_45.src_id, ea_45.dst_id, ear_45.src_id, ear_45.dst_id),
                    (ea_80.src_id, ea_80.dst_id, ear_80.src_id, ear_80.dst_id),
                    (eac.src_id, eac.dst_id, eacr.src_id, eacr.dst_id),
                    tuple(ret_ra._active_geom_edges["anch_ra"]),
                    (esup.src_id, esup.dst_id, esupr.src_id, esupr.dst_id),
                ))
            self.assertEqual(ra_results[0], ra_results[1])
            self.assertEqual(ra_results[0][0], ("obs:obs_ra", "geom:geom_table_ra", "geom:geom_table_ra", "obs:obs_ra"))
            self.assertEqual(ra_results[0][1], ("obs:obs_rb", "geom:geom_table_ra", "geom:geom_table_ra", "obs:obs_rb"))
            self.assertEqual(ra_results[0][2], ("obs:obs_rb", "geom:geom_table_ra", "geom:geom_table_ra", "obs:obs_rb"))
            self.assertEqual(
                ra_results[0][3],
                (skeleton_edge_version_sig(e_ra_80), "obs:obs_rb", "geom:geom_table_ra", 80, 2),
            )
            self.assertEqual(ra_results[0][4], ("geom:geom_table_ra", "geom:geom_chair_ra", "geom:geom_chair_ra", "geom:geom_table_ra"))

            # (4) 同签名 45->80 vs 80->45：edge_evidence 与 DiffusionHit.evidence_ns 必须完全相等
            ret_fwd = TreeGraphRetriever()
            ret_fwd.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            ret_fwd.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, skeleton_published_ns=80, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            e_fwd = ret_fwd.graph._edge_at("topo_skel:stair_ab", 80, 2)
            e_bwd = ret_ooo_samesig.graph._edge_at("topo_skel:stair_ab", 80, 2)
            assert e_fwd is not None and e_bwd is not None
            self.assertEqual(
                ret_fwd.graph.edge_evidence(e_fwd, as_of_ns=80, pose_revision=2),
                ret_ooo_samesig.graph.edge_evidence(e_bwd, as_of_ns=80, pose_revision=2),
            )
            diff_fwd = ret_fwd.graph.diffuse({"obs:obs_ab": 1.0}, max_hops=1, as_of_ns=80, max_pose_revision=2)
            diff_bwd = ret_ooo_samesig.graph.diffuse({"obs:obs_ab": 1.0}, max_hops=1, as_of_ns=80, max_pose_revision=2)
            self.assertEqual(diff_fwd["floor:floor_2"].evidence_ns, diff_bwd["floor:floor_2"].evidence_ns)
            self.assertEqual(diff_bwd["floor:floor_2"].evidence_ns, 45)

            # (5a) 省略 skeleton_pose_revision 时，t=80 快照含独立 rev=2 边 A 与 rev=3 边 C，宽/窄前缀对照必须保留 A 各自 rev=2
            led_indep = CausalMemoryLedger()
            led_indep.publish_submap_pose("sm_a", 0, np.eye(4), published_ns=10, source="init")
            led_indep.publish_submap_pose("sm_c", 0, np.eye(4), published_ns=10, source="init")
            led_indep.record_observation(
                ImmutableObservation(
                    observation_id="obs_a",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_a",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4),
                )
            )
            led_indep.record_observation(
                ImmutableObservation(
                    observation_id="obs_c",
                    frame_id="habitat_rgbd:front",
                    submap_id="sm_c",
                    timestamp_ns=20,
                    T_submap_obs=np.eye(4),
                )
            )
            led_indep.publish_submap_pose("sm_a", 2, np.eye(4), published_ns=40, source="r2")
            led_indep.publish_submap_pose("sm_c", 3, np.eye(4), published_ns=70, source="r3")
            sc_indep = KeyframeSceneGraph(keyframe_poses={"obs_a": np.eye(4), "obs_c": np.eye(4)})
            sc_indep.stairs.extend([
                StairEdge("edge_a", "floor_0", "floor_1", ("obs_a",), (0, 0, 0), (1, 0, 1)),
                StairEdge("edge_c", "floor_1", "floor_2", ("obs_c",), (1, 0, 1), (2, 0, 2)),
            ])
            st_indep = HybridSceneStore(
                anchor_poses_world={"obs_a": np.eye(4), "obs_c": np.eye(4)},
                anchor_submaps={"obs_a": "sm_a", "obs_c": "sm_c"},
                resolved_revisions={"obs_a": 2, "obs_c": 3},
                pose_revision=3,
            )
            st_indep.attach_scene_graph_skeleton(sc_indep)
            ret_wide = TreeGraphRetriever()
            ret_wide.sync_from_sources(led_indep, hybrid_store=st_indep, skeleton_published_ns=80, as_of_ns=80, pose_revision=3)
            ret_narrow = TreeGraphRetriever()
            ret_narrow.sync_from_sources(led_indep, hybrid_store=st_indep, skeleton_published_ns=80, as_of_ns=80, pose_revision=2)
            ea_wide_r2 = ret_wide.graph._edge_at("topo_skel:stair_edge_a", 80, 2)
            ea_narrow_r2 = ret_narrow.graph._edge_at("topo_skel:stair_edge_a", 80, 2)
            self.assertIsNotNone(ea_wide_r2)
            self.assertIsNotNone(ea_narrow_r2)
            assert ea_wide_r2 is not None and ea_narrow_r2 is not None
            self.assertEqual(int(ea_wide_r2.pose_revision), 2)
            self.assertEqual(int(ea_narrow_r2.pose_revision), 2)
            self.assertIsNone(ret_wide.graph._edge_at("topo_skel:stair_edge_c", 80, 2))
            self.assertIsNotNone(ret_wide.graph._edge_at("topo_skel:stair_edge_c", 80, 3))
            self.assertNotIn("topo_skel:stair_edge_c", ret_narrow.graph._edge_history)
            self.assertNotIn("topo_skel:stair_edge_c", ret_narrow.graph._edges)

            # (5b) revision_ordered 图边 @(80,3) 调 mark_edge_stale(..., 90, 2) 绝不可被 rev=2 压住
            from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval._common import EDGE_TOPO_ADJACENCY
            from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval.graph import (
                GraphEdge as _GEdge,
                GraphNode as _GNode,
                SpatioTemporalMemoryGraph as _STGraph,
            )

            g_rev_ord = _STGraph()
            g_rev_ord.upsert_node(_GNode("n1", "region", "r1", "s1", created_ns=10))
            g_rev_ord.upsert_node(_GNode("n2", "region", "r2", "s1", created_ns=10))
            g_rev_ord.add_edge(
                _GEdge("rev_e", "n1", "n2", EDGE_TOPO_ADJACENCY, 0.8, learned_ns=80, pose_revision=3),
                bidirectional=True,
                revision_ordered=True,
            )
            g_rev_ord.mark_edge_stale("rev_e", stale_since_ns=90, required_revision=2)
            self.assertIsNotNone(g_rev_ord._edge_at("rev_e", 90, 3))
            self.assertIsNotNone(g_rev_ord._edge_at("rev_e::rev", 90, 3))
            self.assertIn("rev_e", g_rev_ord._edges)
            self.assertFalse(g_rev_ord._edges["rev_e"].stale)
            g_rev_ord.mark_edge_stale("rev_e", stale_since_ns=90, required_revision=3)
            self.assertIsNone(g_rev_ord._edge_at("rev_e", 90, 3))
            self.assertTrue(g_rev_ord._edges["rev_e"].stale)

            # (6) 补全审计第 1-5 项新状态机反例与共享区域保留验证
            # 6a) 骨架撤销/同键空替换后，共享区域 floor:floor_0 上的非骨架观测快照必须仍可解析，而纯骨架引入区域 floor:floor_2 在无有效边版本时被清理
            ret_shared_reg = TreeGraphRetriever()
            ret_shared_reg.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_shared_reg.graph._nodes["floor:floor_0"].resolve_snapshot(as_of_ns=80, pose_revision=2))
            self.assertIsNotNone(ret_shared_reg.graph._nodes["floor:floor_2"].resolve_snapshot(as_of_ns=80, pose_revision=2))
            ret_shared_reg.sync_from_sources(led_ooo, hybrid_store=st_empty_90, skeleton_published_ns=80, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_shared_reg.graph._nodes["floor:floor_0"].resolve_snapshot(as_of_ns=20, pose_revision=0))
            self.assertIsNotNone(ret_shared_reg.graph._nodes["floor:floor_0"].resolve_snapshot(as_of_ns=80, pose_revision=2))
            self.assertIsNone(ret_shared_reg.graph._edge_at("topo_skel:stair_ab", 80, 2))
            ret_shared_reg.sync_from_sources(led_ooo, hybrid_store=st_empty_90, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_shared_reg.graph._nodes["floor:floor_0"].resolve_snapshot(as_of_ns=80, pose_revision=2))
            self.assertNotIn("floor:floor_2", ret_shared_reg.graph._nodes)

            # 6b) 同修订普通 A@45 -> 普通同签名 A@80 -> 补显式 []@60 重编：(50,2) 见 A、(60,2) 为 None、(80,2) 复现 A
            ret_ord_rerep = TreeGraphRetriever()
            ret_ord_rerep.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
            ret_ord_rerep.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, hybrid_published_ns=80, as_of_ns=80, pose_revision=2)
            ret_ord_rerep.sync_from_sources(led_ooo, hybrid_store=st_empty_90, skeleton_published_ns=60, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_ord_rerep.graph._edge_at("topo_skel:stair_ab", 50, 2))
            self.assertIsNone(ret_ord_rerep.graph._edge_at("topo_skel:stair_ab", 60, 2))
            self.assertIsNotNone(ret_ord_rerep.graph._edge_at("topo_skel:stair_ab", 80, 2))

            # 6c) 显式 A@(45,2) -> 显式 B@(80,3) -> 补普通 []@(60,2)：(50,2) 见 A、(70,2) 撤销、(80,3) 见 B
            ret_exp_ord_cross = TreeGraphRetriever()
            ret_exp_ord_cross.sync_from_sources(led_ooo, hybrid_store=st_v1, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=80, pose_revision=3)
            ret_exp_ord_cross.sync_from_sources(led_ooo, hybrid_store=st_v2, skeleton_published_ns=80, skeleton_pose_revision=3, as_of_ns=80, pose_revision=3)
            ret_exp_ord_cross.sync_from_sources(led_ooo, hybrid_store=st_empty_90, hybrid_published_ns=60, as_of_ns=80, pose_revision=2)
            self.assertEqual(ret_exp_ord_cross.graph._edge_at("topo_skel:stair_ab", 50, 2).dst_id, "floor:floor_9")  # type: ignore[union-attr]
            self.assertIsNone(ret_exp_ord_cross.graph._edge_at("topo_skel:stair_ab", 70, 2))
            self.assertEqual(ret_exp_ord_cross.graph._edge_at("topo_skel:stair_ab", 80, 3).dst_id, "floor:floor_1")  # type: ignore[union-attr]

            # 6d) 关最后骨架后补录实例（显式与纯普通双路径）：A@(45,2) -> []@(80,2) 后补录 learned_ns=60 实例并 sync_from_sources(hybrid_store=None)，回查 (70,2) 必命中
            for use_explicit_close in (True, False):
                led_post_inst = CausalMemoryLedger()
                led_post_inst.publish_submap_pose("sm_pi", 0, np.eye(4), published_ns=10, source="init")
                led_post_inst.record_observation(ImmutableObservation("obs_ab", 20, "habitat_rgbd:front", "sm_pi", T_submap_obs=np.eye(4)))
                led_post_inst.publish_submap_pose("sm_pi", 2, np.eye(4), published_ns=40, source="r2")
                st_pi_45 = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_pi"}, resolved_revisions={"obs_ab": 2}, pose_revision=2)
                st_pi_45.attach_scene_graph_skeleton(sc_ooo_80)
                st_pi_empty = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_pi"}, resolved_revisions={"obs_ab": 2}, pose_revision=2)
                ret_pi = TreeGraphRetriever()
                if use_explicit_close:
                    ret_pi.sync_from_sources(led_post_inst, hybrid_store=st_pi_45, skeleton_published_ns=45, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
                    ret_pi.sync_from_sources(led_post_inst, hybrid_store=st_pi_empty, skeleton_published_ns=80, skeleton_pose_revision=2, as_of_ns=80, pose_revision=2)
                else:
                    ret_pi.sync_from_sources(led_post_inst, hybrid_store=st_pi_45, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
                    ret_pi.sync_from_sources(led_post_inst, hybrid_store=st_pi_empty, hybrid_published_ns=80, as_of_ns=80, pose_revision=2)
                led_post_inst.attach_instance_observation(
                    InstanceObservationLink(
                        link_id="link_post_60",
                        instance_id="inst_post_60",
                        observation_id="obs_ab",
                        frame_id="habitat_rgbd:front",
                        timestamp_ns=20,
                        learned_ns=60,
                        local_center_xyz=(1.0, 0.0, 0.0),
                        local_extent_xyz=(0.4, 0.4, 0.8),
                        label="sofa",
                        confidence=0.95,
                        feature_model_ver="v1",
                        appearance_key=None,
                        action_epoch=0,
                        instance_version=1,
                    )
                )
                ret_pi.sync_from_sources(led_post_inst, hybrid_store=None, as_of_ns=100, pose_revision=2)
                pr_pi_59 = ret_pi.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=59, pose_revision=2)
                self.assertNotIn("inst:inst_post_60", pr_pi_59.leaf_ids, msg=f"explicit={use_explicit_close}")
                pr_pi_70 = ret_pi.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=70, pose_revision=2)
                self.assertFalse(pr_pi_70.fallback_triggered, msg=f"explicit={use_explicit_close}")
                self.assertIn("inst:inst_post_60", pr_pi_70.leaf_ids, msg=f"explicit={use_explicit_close}")
                pr_pi_80 = ret_pi.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=80, pose_revision=2)
                self.assertTrue(pr_pi_80.fallback_triggered, msg=f"explicit={use_explicit_close}")

            # 6e) 省略 skeleton_pose_revision 同键 (45, rev=2) 用 [] 替换 A：必须彻底清除逐边事件，不得残留回写 A；且保留其他来源(如普通同步 @30)
            ret_samekey_rep = TreeGraphRetriever()
            ret_samekey_rep.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, skeleton_published_ns=45, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_samekey_rep.graph._edge_at("topo_skel:stair_ab", 45, 2))
            ret_samekey_rep.sync_from_sources(led_ooo, hybrid_store=st_empty_90, skeleton_published_ns=45, as_of_ns=80, pose_revision=2)
            self.assertNotIn("topo_skel:stair_ab", ret_samekey_rep.graph._edge_history)
            self.assertNotIn("topo_skel:stair_ab", ret_samekey_rep.graph._edges)

            ret_samekey_mix = TreeGraphRetriever()
            ret_samekey_mix.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, hybrid_published_ns=42, as_of_ns=42, pose_revision=2)
            ret_samekey_mix.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, skeleton_published_ns=45, as_of_ns=80, pose_revision=2)
            ret_samekey_mix.sync_from_sources(led_ooo, hybrid_store=st_empty_90, skeleton_published_ns=45, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_samekey_mix.graph._edge_at("topo_skel:stair_ab", 43, 2))
            self.assertIsNone(ret_samekey_mix.graph._edge_at("topo_skel:stair_ab", 45, 2))

            # 7) 反例全覆盖（普通空快照窄查询伪装、同键普通空替换、instances_changed 快路径跳过重编、
            #    非拓扑窄查询丢正事件、supports 未来账本实例泄露、无 skeleton_pose_revision 窄同步漏登归属）
            # 7a) 普通空快照 (pose_revision=3) 在窄查询 pose_revision=2 下不可伪造 (45,2)/(80,2) 删边，且同次窄同步 []@(80,3) 后直接查 (80,2)/(80,3) 必须分流；同键普通 []@(45,2) 替换 A@(45,2) 必清零
            ret_ord_cap = TreeGraphRetriever()
            ret_ord_cap.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
            st_empty_r3 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4)},
                anchor_submaps={"obs_ab": "sm_o"},
                resolved_revisions={"obs_ab": 3},
                pose_revision=3,
                published_ns=80,
            )
            ret_ord_cap.sync_from_sources(led_ooo, hybrid_store=st_empty_r3, hybrid_published_ns=80, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_ord_cap.graph._edge_at("topo_skel:stair_ab", 80, 2))
            self.assertIsNone(ret_ord_cap.graph._edge_at("topo_skel:stair_ab", 80, 3))
            ret_ord_cap_tree = TreeGraphRetriever()
            led_cap_tree = CausalMemoryLedger()
            led_cap_tree.publish_submap_pose("sm_o", 0, np.eye(4), published_ns=10, source="init")
            led_cap_tree.record_observation(ImmutableObservation("obs_ab", 20, "habitat_rgbd:front", "sm_o", T_submap_obs=np.eye(4)))
            led_cap_tree.publish_submap_pose("sm_o", 2, np.eye(4), published_ns=40, source="r2")
            led_cap_tree.publish_submap_pose("sm_o", 3, np.eye(4), published_ns=70, source="r3")
            led_cap_tree.attach_instance_observation(
                InstanceObservationLink(
                    link_id="lnk_cap_30",
                    instance_id="inst_cap_30",
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    timestamp_ns=20,
                    learned_ns=30,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.8),
                    label="chair",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            ret_ord_cap_tree.sync_from_sources(led_cap_tree, hybrid_store=st_ooo_80, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
            ret_ord_cap_tree.sync_from_sources(led_cap_tree, hybrid_store=st_empty_r3, hybrid_published_ns=80, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_ord_cap_tree.graph._edge_at("topo_skel:stair_ab", 80, 2))
            self.assertIsNone(ret_ord_cap_tree.graph._edge_at("topo_skel:stair_ab", 80, 3))
            self.assertFalse(ret_ord_cap_tree.tree.prune_candidates("chair", floor_hints=("floor_2",), as_of_ns=80, pose_revision=2).fallback_triggered)
            self.assertTrue(ret_ord_cap_tree.tree.prune_candidates("chair", floor_hints=("floor_2",), as_of_ns=80, pose_revision=3).fallback_triggered)

            ret_ord_samekey = TreeGraphRetriever()
            ret_ord_samekey.sync_from_sources(led_ooo, hybrid_store=st_ooo_80, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
            self.assertIsNotNone(ret_ord_samekey.graph._edge_at("topo_skel:stair_ab", 45, 2))
            st_empty_r2 = HybridSceneStore(
                anchor_poses_world={"obs_ab": np.eye(4)},
                anchor_submaps={"obs_ab": "sm_o"},
                resolved_revisions={"obs_ab": 2},
                pose_revision=2,
                published_ns=45,
            )
            ret_ord_samekey.sync_from_sources(led_ooo, hybrid_store=st_empty_r2, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
            self.assertNotIn("topo_skel:stair_ab", ret_ord_samekey.graph._edge_history)
            self.assertNotIn("topo_skel:stair_ab", ret_ord_samekey.graph._edges)

            # 7b) instances_changed=True + 普通同步：A(floor_2)@45 -> B(floor_3)@80 -> 补录 learned_ns=60 依赖 A 的实例 -> 再带同一 B@80 命中快路径同步，
            #     t=60 历史快照仍必须挂上 A 的 floor_2（若恢复 recompiled_ord.add(edge_key) 此测试必败）
            led_fast_hist = CausalMemoryLedger()
            led_fast_hist.publish_submap_pose("sm_fh", 0, np.eye(4), published_ns=10, source="init")
            led_fast_hist.record_observation(ImmutableObservation("obs_ab", 20, "habitat_rgbd:front", "sm_fh", T_submap_obs=np.eye(4)))
            led_fast_hist.publish_submap_pose("sm_fh", 2, np.eye(4), published_ns=40, source="r2")
            sc_fh_B = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4)})
            sc_fh_B.stairs.append(StairEdge("ab", "floor_0", "floor_3", ("obs_ab",), (0.0, 0.0, 0.0), (1.0, 0.0, 1.0)))
            st_fh_A = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_fh"}, resolved_revisions={"obs_ab": 2}, pose_revision=2)
            st_fh_A.attach_scene_graph_skeleton(sc_ooo_80)
            st_fh_B = HybridSceneStore(anchor_poses_world={"obs_ab": np.eye(4)}, anchor_submaps={"obs_ab": "sm_fh"}, resolved_revisions={"obs_ab": 2}, pose_revision=2)
            st_fh_B.attach_scene_graph_skeleton(sc_fh_B)
            ret_fh = TreeGraphRetriever()
            ret_fh.sync_from_sources(led_fast_hist, hybrid_store=st_fh_A, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
            ret_fh.sync_from_sources(led_fast_hist, hybrid_store=st_fh_B, hybrid_published_ns=80, as_of_ns=80, pose_revision=2)
            led_fast_hist.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_fh_60",
                    instance_id="inst_fh_60",
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    timestamp_ns=20,
                    learned_ns=60,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.8),
                    label="lamp",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            ret_fh.sync_from_sources(led_fast_hist, hybrid_store=st_fh_B, hybrid_published_ns=80, as_of_ns=80, pose_revision=2)
            pr_fh_59 = ret_fh.tree.prune_candidates("lamp", floor_hints=("floor_2",), as_of_ns=59, pose_revision=2)
            self.assertNotIn("inst:inst_fh_60", pr_fh_59.leaf_ids)
            pr_fh_60 = ret_fh.tree.prune_candidates("lamp", floor_hints=("floor_2",), as_of_ns=60, pose_revision=2)
            self.assertFalse(pr_fh_60.fallback_triggered)
            self.assertIn("inst:inst_fh_60", pr_fh_60.leaf_ids)
            self.assertTrue(ret_fh.tree.prune_candidates("lamp", floor_hints=("floor_3",), as_of_ns=60, pose_revision=2).fallback_triggered)
            self.assertTrue(ret_fh.tree.prune_candidates("lamp", floor_hints=("floor_2",), as_of_ns=80, pose_revision=2).fallback_triggered)
            pr_fh_80_f3 = ret_fh.tree.prune_candidates("lamp", floor_hints=("floor_3",), as_of_ns=80, pose_revision=2)
            self.assertFalse(pr_fh_80_f3.fallback_triggered)
            self.assertIn("inst:inst_fh_60", pr_fh_80_f3.leaf_ids)

            # 7c) 非拓扑几何边 store.pose_revision=3 != edge rev=2，在 pose_revision=2 窄同步发射后，即使后续 empty@(100,3)+empty@(60,2) 乱序重编也必须保留 (80,2)，
            #     同时核对 _active_geom_edges、同键替换清理、以及跨修订乱序 []@(60,3)->A@(80,2)->[]@(100,3) 与查询图 (ts,rev) 排序一致
            led_g_narrow = CausalMemoryLedger()
            led_g_narrow.publish_submap_pose("sm_gn", 0, np.eye(4), published_ns=10, source="init")
            led_g_narrow.record_observation(ImmutableObservation("obs_gn", 80, "habitat_rgbd:front", "sm_gn", T_submap_obs=np.eye(4)))
            led_g_narrow.publish_submap_pose("sm_gn", 2, np.eye(4), published_ns=40, source="r2")
            led_g_narrow.publish_submap_pose("sm_gn", 3, np.eye(4), published_ns=90, source="r3")
            obj_gn = HybridObjectRecord(
                object_id="geom_obj_gn",
                geometric_category="table",
                submap_id="sm_gn",
                anchor_observation_id="obs_gn",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(0.5, 0.0, 0.0),
                center_world_xyz=(0.5, 0.0, 0.0),
                obb_extent_lwh_m=(0.8, 0.8, 0.8),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=12,
                semantic_label="table",
                observation_ids=("obs_gn",),
            )
            e_gn = SkeletonEdge("anch_gn", "obs_gn", "geom_obj_gn", "anchored_to", "sm_gn", "obs_gn", source_observation_ids=("obs_gn",))
            st_gn_wide = HybridSceneStore(
                objects=[obj_gn],
                skeleton_edges=[e_gn],
                anchor_poses_world={"obs_gn": np.eye(4)},
                anchor_submaps={"obs_gn": "sm_gn"},
                resolved_revisions={"obs_gn": 2},
                pose_revision=3,
                published_ns=80,
            )
            st_gn_empty_100 = HybridSceneStore(anchor_poses_world={"obs_gn": np.eye(4)}, anchor_submaps={"obs_gn": "sm_gn"}, resolved_revisions={"obs_gn": 3}, pose_revision=3, published_ns=100)
            st_gn_empty_60 = HybridSceneStore(anchor_poses_world={"obs_gn": np.eye(4)}, anchor_submaps={"obs_gn": "sm_gn"}, resolved_revisions={"obs_gn": 2}, pose_revision=2, published_ns=60)
            ret_gn = TreeGraphRetriever()
            ret_gn.sync_from_sources(led_g_narrow, hybrid_store=st_gn_wide, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_gn.graph._edge_at("topo_skel:anch_gn", 80, 2))
            self.assertEqual(
                ret_gn._active_geom_edges.get("anch_gn"),
                (skeleton_edge_version_sig(e_gn), "obs:obs_gn", "geom:geom_obj_gn", 80, 2),
            )
            ret_gn.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_100, as_of_ns=100, pose_revision=3)
            self.assertNotIn("anch_gn", ret_gn._active_geom_edges)
            ret_gn.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_60, as_of_ns=100, pose_revision=3)
            self.assertIsNone(ret_gn.graph._edge_at("topo_skel:anch_gn", 70, 2))
            eg_85 = ret_gn.graph._edge_at("topo_skel:anch_gn", 85, 2)
            egr_85 = ret_gn.graph._edge_at("topo_skel:anch_gn::rev", 85, 2)
            assert eg_85 is not None and egr_85 is not None
            self.assertEqual((eg_85.src_id, eg_85.dst_id), ("obs:obs_gn", "geom:geom_obj_gn"))
            self.assertEqual((egr_85.src_id, egr_85.dst_id), ("geom:geom_obj_gn", "obs:obs_gn"))
            self.assertIsNone(ret_gn.graph._edge_at("topo_skel:anch_gn", 100, 3))
            self.assertNotIn("anch_gn", ret_gn._active_geom_edges)
            self.assertNotIn("topo_skel:anch_gn", ret_gn.graph._edges)

            # 7c-2) 几何同键替换：窄发射 A@(80,2)（全库 rev=3）后以 []@(80,3) 同键宽替换，必须清除正/反边历史与邻接、活动缓存及 (80,2)/(80,3)
            st_gn_empty_80 = HybridSceneStore(anchor_poses_world={"obs_gn": np.eye(4)}, anchor_submaps={"obs_gn": "sm_gn"}, resolved_revisions={"obs_gn": 3}, pose_revision=3, published_ns=80)
            ret_gn_samekey = TreeGraphRetriever()
            ret_gn_samekey.sync_from_sources(led_g_narrow, hybrid_store=st_gn_wide, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_gn_samekey.graph._edge_at("topo_skel:anch_gn", 80, 2))
            ret_gn_samekey.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_80, as_of_ns=80, pose_revision=3)
            self.assertNotIn("topo_skel:anch_gn", ret_gn_samekey.graph._edge_history)
            self.assertNotIn("topo_skel:anch_gn::rev", ret_gn_samekey.graph._edge_history)
            self.assertNotIn("topo_skel:anch_gn", ret_gn_samekey.graph._edges)
            self.assertNotIn("topo_skel:anch_gn::rev", ret_gn_samekey.graph._edges)
            self.assertEqual(list(ret_gn_samekey.graph.outgoing_edges("obs:obs_gn", as_of_ns=80, pose_revision=2)), [])
            self.assertEqual(list(ret_gn_samekey.graph.outgoing_edges("geom:geom_obj_gn", as_of_ns=80, pose_revision=2)), [])
            self.assertNotIn("anch_gn", ret_gn_samekey._active_geom_edges)

            # 7c-3) 几何跨修订乱序：[]@(60,3) -> 补正事件 A@(80,2) -> []@(100,3)，(ts,rev) 下 (85,2)/(85,3) 均可见正/反边与两端 outgoing，且 (100,3) 准确关闭
            st_gn_empty_60_r3 = HybridSceneStore(anchor_poses_world={"obs_gn": np.eye(4)}, anchor_submaps={"obs_gn": "sm_gn"}, resolved_revisions={"obs_gn": 3}, pose_revision=3, published_ns=60)
            ret_gn_cross = TreeGraphRetriever()
            ret_gn_cross.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_60_r3, as_of_ns=60, pose_revision=3)
            ret_gn_cross.sync_from_sources(led_g_narrow, hybrid_store=st_gn_wide, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_gn_cross.graph._edge_at("topo_skel:anch_gn", 80, 2))
            ret_gn_cross.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_100, as_of_ns=100, pose_revision=3)
            for q_rev in (2, 3):
                ef_c = ret_gn_cross.graph._edge_at("topo_skel:anch_gn", 85, q_rev)
                er_c = ret_gn_cross.graph._edge_at("topo_skel:anch_gn::rev", 85, q_rev)
                assert ef_c is not None and er_c is not None
                self.assertEqual((ef_c.src_id, ef_c.dst_id), ("obs:obs_gn", "geom:geom_obj_gn"))
                self.assertEqual((er_c.src_id, er_c.dst_id), ("geom:geom_obj_gn", "obs:obs_gn"))
                self.assertEqual(
                    [e.edge_id for e in ret_gn_cross.graph.outgoing_edges("obs:obs_gn", as_of_ns=85, pose_revision=q_rev)],
                    ["topo_skel:anch_gn"],
                )
                self.assertEqual(
                    [e.edge_id for e in ret_gn_cross.graph.outgoing_edges("geom:geom_obj_gn", as_of_ns=85, pose_revision=q_rev)],
                    ["topo_skel:anch_gn::rev"],
                )
            self.assertIsNone(ret_gn_cross.graph._edge_at("topo_skel:anch_gn", 100, 3))
            self.assertIsNone(ret_gn_cross.graph._edge_at("topo_skel:anch_gn::rev", 100, 3))
            self.assertEqual(list(ret_gn_cross.graph.outgoing_edges("obs:obs_gn", as_of_ns=100, pose_revision=3)), [])
            self.assertEqual(list(ret_gn_cross.graph.outgoing_edges("geom:geom_obj_gn", as_of_ns=100, pose_revision=3)), [])
            self.assertNotIn("topo_skel:anch_gn", ret_gn_cross.graph._edges)
            self.assertNotIn("topo_skel:anch_gn::rev", ret_gn_cross.graph._edges)
            self.assertNotIn("anch_gn", ret_gn_cross._active_geom_edges)

            # 7c-4) 几何连续两次空快照 A@(80,2)->[]@(100,3)->[]@(110,2) 与 同键换回 A@(80,2)->[]@(80,3)->A@(80,3)
            st_gn_r2_80 = HybridSceneStore(
                objects=[obj_gn],
                skeleton_edges=[e_gn],
                anchor_poses_world={"obs_gn": np.eye(4)},
                anchor_submaps={"obs_gn": "sm_gn"},
                resolved_revisions={"obs_gn": 2},
                pose_revision=2,
                published_ns=80,
            )
            st_gn_empty_110_r2 = HybridSceneStore(anchor_poses_world={"obs_gn": np.eye(4)}, anchor_submaps={"obs_gn": "sm_gn"}, resolved_revisions={"obs_gn": 2}, pose_revision=2, published_ns=110)
            ret_gn_2empty = TreeGraphRetriever()
            ret_gn_2empty.sync_from_sources(led_g_narrow, hybrid_store=st_gn_r2_80, as_of_ns=80, pose_revision=2)
            ret_gn_2empty.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_100, as_of_ns=100, pose_revision=3)
            ret_gn_2empty.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_110_r2, as_of_ns=110, pose_revision=2)
            self.assertIsNotNone(ret_gn_2empty.graph._edge_at("topo_skel:anch_gn", 85, 2))
            self.assertIsNone(ret_gn_2empty.graph._edge_at("topo_skel:anch_gn", 100, 3))
            self.assertIsNone(ret_gn_2empty.graph._edge_at("topo_skel:anch_gn", 110, 2))
            self.assertIsNone(ret_gn_2empty.graph._edge_at("topo_skel:anch_gn::rev", 110, 2))
            self.assertEqual(list(ret_gn_2empty.graph.outgoing_edges("obs:obs_gn", as_of_ns=110, pose_revision=2)), [])
            self.assertEqual(list(ret_gn_2empty.graph.outgoing_edges("geom:geom_obj_gn", as_of_ns=110, pose_revision=2)), [])
            self.assertNotIn("topo_skel:anch_gn", ret_gn_2empty.graph._edges)
            self.assertNotIn("anch_gn", ret_gn_2empty._active_geom_edges)

            ret_gn_restore = TreeGraphRetriever()
            ret_gn_restore.sync_from_sources(led_g_narrow, hybrid_store=st_gn_r2_80, as_of_ns=80, pose_revision=2)
            ret_gn_restore.sync_from_sources(led_g_narrow, hybrid_store=st_gn_empty_80, as_of_ns=80, pose_revision=3)
            self.assertIsNone(ret_gn_restore.graph._edge_at("topo_skel:anch_gn", 80, 3))
            ret_gn_restore.sync_from_sources(led_g_narrow, hybrid_store=st_gn_wide, as_of_ns=80, pose_revision=3)
            for q_rev in (2, 3):
                ef_r = ret_gn_restore.graph._edge_at("topo_skel:anch_gn", 80, q_rev)
                er_r = ret_gn_restore.graph._edge_at("topo_skel:anch_gn::rev", 80, q_rev)
                assert ef_r is not None and er_r is not None
                self.assertEqual((ef_r.src_id, ef_r.dst_id), ("obs:obs_gn", "geom:geom_obj_gn"))
                self.assertEqual((er_r.src_id, er_r.dst_id), ("geom:geom_obj_gn", "obs:obs_gn"))
                self.assertEqual(
                    [e.edge_id for e in ret_gn_restore.graph.outgoing_edges("obs:obs_gn", as_of_ns=80, pose_revision=q_rev)],
                    ["topo_skel:anch_gn"],
                )
                self.assertEqual(
                    [e.edge_id for e in ret_gn_restore.graph.outgoing_edges("geom:geom_obj_gn", as_of_ns=80, pose_revision=q_rev)],
                    ["topo_skel:anch_gn::rev"],
                )
            self.assertIn("topo_skel:anch_gn", ret_gn_restore.graph._edges)
            self.assertEqual(
                ret_gn_restore._active_geom_edges.get("anch_gn"),
                (skeleton_edge_version_sig(e_gn), "obs:obs_gn", "geom:geom_obj_gn", 80, 2),
            )

            # 7c-5) 同边 ID 按序 A@(45,2)->B@(60,3)->A@(80,2)（B 换端点）再补早先 []@(30,2) 触发重编：重编前后 (80,2)/(80,3) 均指向 A
            led_aba_g = CausalMemoryLedger()
            led_aba_g.publish_submap_pose("sm_aba", 0, np.eye(4), published_ns=10, source="init")
            led_aba_g.publish_submap_pose("sm_aba", 2, np.eye(4), published_ns=45, source="r2")
            led_aba_g.publish_submap_pose("sm_aba", 3, np.eye(4), published_ns=60, source="r3")
            led_aba_g.record_observation(ImmutableObservation("obs_gn_e", 20, "habitat_rgbd:front", "sm_aba", T_submap_obs=np.eye(4)))
            led_aba_g.record_observation(ImmutableObservation("obs_gn2", 55, "habitat_rgbd:front", "sm_aba", T_submap_obs=np.eye(4)))
            led_aba_g.record_observation(ImmutableObservation("obs_gn_sup80", 80, "habitat_rgbd:front", "sm_aba", T_submap_obs=np.eye(4)))
            obj_gn_45 = HybridObjectRecord(
                object_id="geom_obj_gn",
                geometric_category="table",
                submap_id="sm_aba",
                anchor_observation_id="obs_gn_e",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(0.5, 0.0, 0.0),
                center_world_xyz=(0.5, 0.0, 0.0),
                obb_extent_lwh_m=(0.8, 0.8, 0.8),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=12,
                semantic_label="table",
                observation_ids=("obs_gn_e",),
            )
            obj_gn_60 = HybridObjectRecord(
                object_id="geom_obj_gn",
                geometric_category="table",
                submap_id="sm_aba",
                anchor_observation_id="obs_gn2",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(0.5, 0.0, 0.0),
                center_world_xyz=(0.5, 0.0, 0.0),
                obb_extent_lwh_m=(0.8, 0.8, 0.8),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=12,
                semantic_label="table",
                observation_ids=("obs_gn2",),
            )
            obj_gn_80 = HybridObjectRecord(
                object_id="geom_obj_gn",
                geometric_category="table",
                submap_id="sm_aba",
                anchor_observation_id="obs_gn_e",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(0.5, 0.0, 0.0),
                center_world_xyz=(0.5, 0.0, 0.0),
                obb_extent_lwh_m=(0.8, 0.8, 0.8),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=12,
                semantic_label="table",
                observation_ids=("obs_gn_e", "obs_gn_sup80"),
            )
            e_gn_a = SkeletonEdge("anch_gn", "obs_gn_e", "geom_obj_gn", "anchored_to", "sm_aba", "obs_gn_e", source_observation_ids=("obs_gn_e",))
            e_gn_b = SkeletonEdge("anch_gn", "obs_gn2", "geom_obj_gn", "anchored_to", "sm_aba", "obs_gn2", source_observation_ids=("obs_gn2",))
            st_gn_a_45 = HybridSceneStore(
                objects=[obj_gn_45],
                skeleton_edges=[e_gn_a],
                anchor_poses_world={"obs_gn_e": np.eye(4)},
                anchor_submaps={"obs_gn_e": "sm_aba"},
                resolved_revisions={"obs_gn_e": 2},
                pose_revision=2,
                published_ns=45,
            )
            st_gn_b_60 = HybridSceneStore(
                objects=[obj_gn_60],
                skeleton_edges=[e_gn_b],
                anchor_poses_world={"obs_gn2": np.eye(4)},
                anchor_submaps={"obs_gn2": "sm_aba"},
                resolved_revisions={"obs_gn2": 3},
                pose_revision=3,
                published_ns=60,
            )
            st_gn_a_80 = HybridSceneStore(
                objects=[obj_gn_80],
                skeleton_edges=[e_gn_a],
                anchor_poses_world={"obs_gn_e": np.eye(4), "obs_gn_sup80": np.eye(4)},
                anchor_submaps={"obs_gn_e": "sm_aba", "obs_gn_sup80": "sm_aba"},
                resolved_revisions={"obs_gn_e": 2, "obs_gn_sup80": 2},
                pose_revision=2,
                published_ns=80,
            )
            st_gn_empty_30_r2 = HybridSceneStore(anchor_poses_world={"obs_gn_e": np.eye(4)}, anchor_submaps={"obs_gn_e": "sm_aba"}, resolved_revisions={"obs_gn_e": 2}, pose_revision=2, published_ns=30)
            ret_aba_geom = TreeGraphRetriever()
            ret_aba_geom.sync_from_sources(led_aba_g, hybrid_store=st_gn_a_45, as_of_ns=80, pose_revision=3)
            ret_aba_geom.sync_from_sources(led_aba_g, hybrid_store=st_gn_b_60, as_of_ns=80, pose_revision=3)
            ret_aba_geom.sync_from_sources(led_aba_g, hybrid_store=st_gn_a_80, as_of_ns=80, pose_revision=3)
            for phase_tag in ("before_recomp", "after_recomp"):
                if phase_tag == "after_recomp":
                    ret_aba_geom.sync_from_sources(led_aba_g, hybrid_store=st_gn_empty_30_r2, as_of_ns=80, pose_revision=3)
                    self.assertEqual(ret_aba_geom.graph._edge_at("topo_skel:anch_gn", 50, 2).src_id, "obs:obs_gn_e")  # type: ignore[union-attr]
                    self.assertEqual(ret_aba_geom.graph._edge_at("topo_skel:anch_gn", 65, 3).src_id, "obs:obs_gn2")  # type: ignore[union-attr]
                for q_rev in (2, 3):
                    ef_aba = ret_aba_geom.graph._edge_at("topo_skel:anch_gn", 80, q_rev)
                    er_aba = ret_aba_geom.graph._edge_at("topo_skel:anch_gn::rev", 80, q_rev)
                    assert ef_aba is not None and er_aba is not None
                    self.assertEqual((ef_aba.src_id, ef_aba.dst_id), ("obs:obs_gn_e", "geom:geom_obj_gn"), msg=f"{phase_tag} rev={q_rev}")
                    self.assertEqual((er_aba.src_id, er_aba.dst_id), ("geom:geom_obj_gn", "obs:obs_gn_e"), msg=f"{phase_tag} rev={q_rev}")
                    self.assertEqual(
                        [e.edge_id for e in ret_aba_geom.graph.outgoing_edges("obs:obs_gn_e", as_of_ns=80, pose_revision=q_rev)],
                        ["topo_skel:anch_gn"],
                        msg=f"{phase_tag} rev={q_rev}",
                    )
                    self.assertEqual(
                        [e.edge_id for e in ret_aba_geom.graph.outgoing_edges("geom:geom_obj_gn", as_of_ns=80, pose_revision=q_rev)],
                        ["topo_skel:anch_gn::rev"],
                        msg=f"{phase_tag} rev={q_rev}",
                    )
                self.assertEqual(ret_aba_geom.graph._edges["topo_skel:anch_gn"].src_id, "obs:obs_gn_e", msg=phase_tag)
                self.assertEqual(
                    ret_aba_geom._active_geom_edges.get("anch_gn"),
                    (skeleton_edge_version_sig(e_gn_a), "obs:obs_gn_e", "geom:geom_obj_gn", 80, 2),
                    msg=phase_tag,
                )

            # 7f) 普通 A@(45,2)->[]@(80,3) 后给同观测补录 learned_ns=90 实例并同步到 90：
            #     同一检索器直查 (90,2) 保留旧 floor_2 与双向网关，直查 (90,3) 必须彻底撤销
            led_late_90 = CausalMemoryLedger()
            led_late_90.publish_submap_pose("sm_o", 0, np.eye(4), published_ns=10, source="init")
            led_late_90.record_observation(ImmutableObservation("obs_ab", 20, "habitat_rgbd:front", "sm_o", T_submap_obs=np.eye(4)))
            led_late_90.publish_submap_pose("sm_o", 2, np.eye(4), published_ns=40, source="r2")
            led_late_90.publish_submap_pose("sm_o", 3, np.eye(4), published_ns=70, source="r3")
            ret_late_90 = TreeGraphRetriever()
            ret_late_90.sync_from_sources(led_late_90, hybrid_store=st_ooo_80, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
            ret_late_90.sync_from_sources(led_late_90, hybrid_store=st_empty_r3, hybrid_published_ns=80, as_of_ns=80, pose_revision=3)
            led_late_90.attach_instance_observation(
                InstanceObservationLink(
                    link_id="lnk_late_90",
                    instance_id="inst_late_90",
                    observation_id="obs_ab",
                    frame_id="habitat_rgbd:front",
                    timestamp_ns=20,
                    learned_ns=90,
                    local_center_xyz=(1.0, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.8),
                    label="sofa",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            ret_late_90.sync_from_sources(led_late_90, hybrid_store=None, as_of_ns=90, pose_revision=3)
            pr_l90_r2 = ret_late_90.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=90, pose_revision=2)
            self.assertFalse(pr_l90_r2.fallback_triggered)
            self.assertIn("inst:inst_late_90", pr_l90_r2.leaf_ids)
            self.assertIsNotNone(ret_late_90.graph._edge_at("topo_skel:stair_ab", 90, 2))
            self.assertIsNotNone(ret_late_90.graph._edge_at("topo_skel:stair_ab::rev", 90, 2))
            self.assertIsNotNone(ret_late_90.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 90, 2))
            self.assertIsNotNone(ret_late_90.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2::rev", 90, 2))

            pr_l90_r3 = ret_late_90.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=90, pose_revision=3)
            self.assertTrue(pr_l90_r3.fallback_triggered)
            self.assertIsNone(ret_late_90.graph._edge_at("topo_skel:stair_ab", 90, 3))
            self.assertIsNone(ret_late_90.graph._edge_at("topo_skel:stair_ab::rev", 90, 3))
            self.assertIsNone(ret_late_90.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 90, 3))
            self.assertIsNone(ret_late_90.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2::rev", 90, 3))

            # 7d) 非 anchored_to 几何边 supports 引用账本实例（存在 t=40 与 t=90 快照）且在 t=100 后同步 st_45：必须取 <=45 快照，并与直连 t=50 检索器在端点坐标/修订/正反边证据完全一致
            led_sup = CausalMemoryLedger()
            led_sup.publish_submap_pose("sm_sp", 0, np.eye(4), published_ns=10, source="init")
            led_sup.record_observation(ImmutableObservation("obs_sp", 20, "habitat_rgbd:front", "sm_sp", T_submap_obs=np.eye(4)))
            led_sup.publish_submap_pose("sm_sp", 2, np.eye(4), published_ns=30, source="r2")
            for link_id, lns, x_off in (("lnk_40", 40, 1.0), ("lnk_90", 90, 3.0)):
                led_sup.attach_instance_observation(
                    InstanceObservationLink(
                        link_id=link_id,
                        instance_id="tbl_sup",
                        observation_id="obs_sp",
                        frame_id="habitat_rgbd:front",
                        timestamp_ns=20,
                        learned_ns=lns,
                        local_center_xyz=(x_off, 0.0, 0.0),
                        local_extent_xyz=(0.8, 0.8, 0.8),
                        label="table",
                        confidence=0.95,
                        feature_model_ver="v1",
                        appearance_key=None,
                        action_epoch=0,
                        instance_version=1,
                    )
                )
            obj_cup = HybridObjectRecord(
                object_id="geom_cup_sp",
                geometric_category="cup",
                submap_id="sm_sp",
                anchor_observation_id="obs_sp",
                mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                center_anchor_xyz=(1.0, 0.0, 0.0),
                center_world_xyz=(1.0, 0.0, 0.0),
                obb_extent_lwh_m=(0.2, 0.2, 0.2),
                obb_yaw_anchor_rad=0.0,
                height_above_floor_m=0.8,
                point_count=8,
                semantic_label="cup",
                observation_ids=("obs_sp",),
            )
            e_sup_sp = SkeletonEdge("sup_tbl_cup", "tbl_sup", "geom_cup_sp", "supports", "sm_sp", "obs_sp", source_observation_ids=("obs_sp",))
            st_sup_45 = HybridSceneStore(
                objects=[obj_cup],
                skeleton_edges=[e_sup_sp],
                anchor_poses_world={"obs_sp": np.eye(4)},
                anchor_submaps={"obs_sp": "sm_sp"},
                resolved_revisions={"obs_sp": 2},
                pose_revision=2,
                published_ns=45,
            )
            ret_sup = TreeGraphRetriever()
            ret_sup.sync_from_sources(led_sup, hybrid_store=None, as_of_ns=100, pose_revision=2)
            ret_sup.sync_from_sources(led_sup, hybrid_store=st_sup_45, as_of_ns=100, pose_revision=2)
            ret_sup_direct = TreeGraphRetriever()
            ret_sup_direct.sync_from_sources(led_sup, hybrid_store=st_sup_45, as_of_ns=50, pose_revision=2)
            esup_50 = ret_sup.graph._edge_at("topo_skel:sup_tbl_cup", 50, 2)
            esup_50_r = ret_sup.graph._edge_at("topo_skel:sup_tbl_cup::rev", 50, 2)
            ed_50 = ret_sup_direct.graph._edge_at("topo_skel:sup_tbl_cup", 50, 2)
            ed_50_r = ret_sup_direct.graph._edge_at("topo_skel:sup_tbl_cup::rev", 50, 2)
            assert esup_50 is not None and esup_50_r is not None and ed_50 is not None and ed_50_r is not None
            self.assertEqual((esup_50.src_id, esup_50.dst_id), ("inst:tbl_sup", "geom:geom_cup_sp"))
            self.assertEqual((esup_50_r.src_id, esup_50_r.dst_id), ("geom:geom_cup_sp", "inst:tbl_sup"))
            self.assertLessEqual(int(esup_50.learned_ns), 45)
            self.assertEqual(
                (esup_50.src_id, esup_50.dst_id, esup_50.learned_ns, esup_50.pose_revision),
                (ed_50.src_id, ed_50.dst_id, ed_50.learned_ns, ed_50.pose_revision),
            )
            self.assertEqual(
                (esup_50_r.src_id, esup_50_r.dst_id, esup_50_r.learned_ns, esup_50_r.pose_revision),
                (ed_50_r.src_id, ed_50_r.dst_id, ed_50_r.learned_ns, ed_50_r.pose_revision),
            )
            self.assertEqual(
                ret_sup.graph.edge_evidence(esup_50, as_of_ns=50, pose_revision=2),
                ret_sup_direct.graph.edge_evidence(ed_50, as_of_ns=50, pose_revision=2),
            )
            self.assertEqual(
                ret_sup.graph.edge_evidence(esup_50_r, as_of_ns=50, pose_revision=2),
                ret_sup_direct.graph.edge_evidence(ed_50_r, as_of_ns=50, pose_revision=2),
            )
            w_sup, s_sup = ret_sup.graph.resolve_node_world_xyz(ret_sup.graph._nodes["inst:tbl_sup"], as_of_ns=50, pose_revision=2)
            w_dir, s_dir = ret_sup_direct.graph.resolve_node_world_xyz(ret_sup_direct.graph._nodes["inst:tbl_sup"], as_of_ns=50, pose_revision=2)
            assert w_sup is not None and w_dir is not None and s_sup is not None and s_dir is not None
            self.assertTrue(np.allclose(w_sup, w_dir))
            self.assertAlmostEqual(float(w_sup[0]), 1.0, places=5)
            self.assertEqual((s_sup.ts_ns, s_sup.pose_revision), (s_dir.ts_ns, s_dir.pose_revision))

            # 7e) 省略 skeleton_pose_revision 窄同步 st_indep (pose_revision=3) 于 pose_revision=2 后，再在同键 (80,3) 用 [] 全量替换必须彻底清理 A
            ret_exp_narrow_own = TreeGraphRetriever()
            ret_exp_narrow_own.sync_from_sources(led_indep, hybrid_store=st_indep, skeleton_published_ns=80, as_of_ns=80, pose_revision=2)
            self.assertIsNotNone(ret_exp_narrow_own.graph._edge_at("topo_skel:stair_edge_a", 80, 2))
            st_indep_empty = HybridSceneStore(
                anchor_poses_world={"obs_a": np.eye(4), "obs_c": np.eye(4)},
                anchor_submaps={"obs_a": "sm_a", "obs_c": "sm_c"},
                resolved_revisions={"obs_a": 2, "obs_c": 3},
                pose_revision=3,
            )
            ret_exp_narrow_own.sync_from_sources(led_indep, hybrid_store=st_indep_empty, skeleton_published_ns=80, as_of_ns=80, pose_revision=3)
            self.assertNotIn("topo_skel:stair_edge_a", ret_exp_narrow_own.graph._edge_history)
            self.assertNotIn("topo_skel:stair_edge_a", ret_exp_narrow_own.graph._edges)


if __name__ == "__main__":
    unittest.main()
