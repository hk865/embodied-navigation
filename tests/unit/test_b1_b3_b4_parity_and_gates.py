"""B1 + B3 + B4 一致性校验、断点续跑、延迟召回与停前门控单元测试。"""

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


class TestB1B3B4ParityAndGates(unittest.TestCase):
    """验证入库一致性、续跑防篡改、分级延迟召回与严格停前深度校验。"""

    def test_sensor_lock_resolution_invalidation_cam_offset_and_verifier_parity(self) -> None:
        """验证传感器锁阻断 VLM 写账本、unknown 默认拒绝、分辨率切换作废缓存及基座偏置/斜相机 STOP 门控。"""
        sim = _SurroundDummySim()
        vis = _TrackingVisionClient()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=vis,
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            table_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "table")
            links_before = len(daemon.causal_ledger._instance_links)
            lm_ctx = _ToolContext(
                daemon=daemon,
                active_target_getter=lambda: "table",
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
            lm_res = handle_observe_landmark(
                lm_ctx, ToolCall("lm_blk", "observe_landmark", {"label": "table", "bearing_deg": 0.0})
            )
            self.assertFalse(lm_res.payload["grounded"])
            self.assertEqual(lm_res.payload["reason"], "sensor_evidence_preserved")
            self.assertEqual(len(daemon.causal_ledger._instance_links), links_before)

            # 默认 verify_stop_claim（不显式传 excluded_producers）也必须拒绝 "unknown" 来源
            table_meta = daemon.memory._object_meta[table_node.object_id]
            table_meta.keyframe_verified_obs[daemon.current_kf_id] = (  # type: ignore[index]
                "table",
                table_node.world_center_xyz,
                "unknown",
            )
            ver_unk = daemon.memory.verify_stop_claim(
                [0.0, 0.0, 0.0],
                target_label="table",
                stop_radius_m=5.0,
                require_current_keyframe_id=daemon.current_kf_id,
            )
            self.assertFalse(ver_unk.allowed)

            # 机位不变但分辨率 (64x64 -> 96x96) 改变时，run_contrastive_vision 不得复用旧缓存
            old_kf = daemon.current_kf_id
            rgb_hi = np.zeros((96, 96, 3), dtype=np.uint8)
            rgb_hi[:, :] = (20, 40, 200)
            depth_hi = np.full((96, 96), 2.0, dtype=np.float32)
            sim.obs["color_sensor"] = rgb_hi
            sim.obs["depth_sensor"] = depth_hi
            daemon.run_contrastive_vision(["table"], active_target="table")
            self.assertNotEqual(daemon.current_kf_id, old_kf)

            # 相机前移 +0.25m 且低头 20 度时，_resolve_view_pose_mem 保留基座偏置，且 ObjectNavFinishVerifier 按基座距拒止过远 STOP
            pitch_rad = math.radians(20.0)
            q_pitch_hab = (
                math.cos(0.5 * (-pitch_rad)),
                math.sin(0.5 * (-pitch_rad)),
                0.0,
                0.0,
            )
            orig_get_state = sim.agents[0].get_state

            def _offset_tilted_state() -> _AgentStateObj:
                st = orig_get_state()
                for k, v in st.sensor_states.items():  # type: ignore[attr-defined]
                    # Habitat -Z 为前向，相机装在基座前 0.25 m（z_hab = -0.25, y_hab = +1.4）
                    v.position = np.array([st.position[0], st.position[1] + 1.4, st.position[2] - 0.25], dtype=np.float32)
                    if k == "depth_sensor":
                        v.rotation = _QuatObj(*q_pitch_hab)
                return st

            sim.agents[0].get_state = _offset_tilted_state  # type: ignore[method-assign]
            robot_mem, yaw_rad, _ = daemon.agent_pose()
            v_xyz, _, _, _, T_bc_off, has_sp = daemon._resolve_view_pose_mem(
                daemon._resolve_view_pose_mem.__globals__["SURROUND_VIEW_SPECS"][0],
                robot_mem,
                yaw_rad,
                {"depth_sensor": (_offset_tilted_state().sensor_states["depth_sensor"].position, q_pitch_hab)},  # type: ignore[attr-defined]
            )
            self.assertTrue(has_sp)
            self.assertEqual(tuple(v_xyz), tuple(robot_mem))
            self.assertAlmostEqual(float(T_bc_off[0, 3]), 0.25, places=3)

            sim.obs["depth_sensor"] = np.full((96, 96), 2.5, dtype=np.float32)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            # 基座水平表面距 = 0.25 + 2.5 * cos(20deg) ≈ 2.60 m > max_surface_distance_m=2.0 m
            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="table",
                stop_radius_m=4.0,
                max_surface_distance_m=2.0,
                min_forward_clearance_m=0.0,
                pre_stop_sensor_gate=False,
            )
            ver_tilt = verifier(ToolCall("f_tilt", "finish_task", {"target": "table"}))
            self.assertFalse(ver_tilt.allowed)
            self.assertEqual(ver_tilt.reason, "target_surface_too_far")

    def test_flock_concurrency_strict_surround4_and_timeout_crash_parity(self) -> None:
        """验证同臂 fcntl.flock 互斥、surround4 严校验上报、以及 TimeoutError 整集崩溃在线离线 1:1 对账。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_cfg = root / "scene_dataset.json"
            ds_cfg.write_text("{}", encoding="utf-8")
            scene_rel = "00801-s1/s1.basis.glb"
            (root / scene_rel).parent.mkdir(parents=True, exist_ok=True)
            (root / scene_rel).write_bytes(b"glb")
            ep_gz = root / "episodes.json.gz"
            ep_doc = {
                "episodes": [
                    {
                        "episode_id": "ep_1",
                        "scene_id": scene_rel,
                        "start_position": [0.0, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "chair",
                        "info": {"geodesic_distance": 2.0},
                    }
                ],
                "goals_by_category": {
                    "s1.basis.glb_chair": [{"object_id": 0, "position": [2.0, 0.0, 0.0], "view_points": [{"agent_state": {"position": [1.5, 0.0, 0.0]}}]}]
                },
            }
            with gzip.open(ep_gz, "wt", encoding="utf-8") as fh:
                json.dump(ep_doc, fh)
            loaded = official.load_official_episodes(ep_gz, benchmark="objectnav_v2")
            arm_dir = root / "arm_lock"
            arm_dir.mkdir(parents=True, exist_ok=True)
            lock_fd = os.open(arm_dir / ".arm_run.lock", os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        loaded,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=arm_dir,
                        chat_client=object(),
                        benchmark="objectnav_v2",
                        max_workers=1,
                        memory_backend="legacy",
                        ingest_views="front",
                    )
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

            # strict_ingest_parity=True 时缺侧视相机在 surround4 下立刻报错；非严格模式精确登记缺失视角
            sim_missing = _SurroundDummySim()
            del sim_missing.obs["color_left"]
            d_strict = HabitatWorldDaemon(
                sim=sim_missing,
                output_dir=root / "d_strict",
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=True,
            )
            with self.assertRaises(RuntimeError):
                d_strict.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            d_non = HabitatWorldDaemon(
                sim=sim_missing,
                output_dir=root / "d_non",
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=False,
            )
            ret_non = d_non.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertEqual(ret_non["missing_views"], ["left"])
            self.assertEqual(d_non.missing_ingest_view_names, {"left"})
            self.assertEqual(d_non.incomplete_surround_frames, 1)

            # TimeoutError 整集崩溃 + ok 命中 + invalid_gt 崩溃：在线与离线 sr_completed_ok (1/1) 与 sr_including_crashed (1/2) 1:1 一致
            mix_dir = root / "timeout_parity"
            (mix_dir / "episodes" / "00801").mkdir(parents=True, exist_ok=True)
            rec_ok = {
                "status": "ok",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_1",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "subtasks_count": 1,
                "observed_ingest_view_names": ["front"],
                "missing_ingest_view_names": [],
                "incomplete_surround_frames": 0,
                "subtasks": [
                    {
                        "subtask_id": "sub_1",
                        "target_category": "chair",
                        "valid_gt": True,
                        "stop_called": True,
                        "termination_reason": "task_finished",
                        "optimal_geodesic_m": 2.0,
                        "traveled_m": 2.0,
                        "first_stop_gt_geo_m": 0.05,
                        "first_stop_traveled_m": 2.0,
                        "end_gt_geo_m": 0.05,
                        "min_gt_geo_m": 0.05,
                        "end_gt_euc_m": 0.05,
                        "min_gt_euc_m": 0.05,
                    }
                ],
            }
            rec_timeout_crash = {
                "status": "crashed",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_to",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "error": "TimeoutError: gateway timed out",
                "subtasks_count": 2,
                "subtasks": [
                    {"subtask_id": "sub_1", "valid_gt": True, "termination_reason": "TimeoutError: gateway timed out"},
                    {"subtask_id": "sub_2", "valid_gt": False, "termination_reason": "no_valid_official_viewpoints"},
                ],
            }
            (mix_dir / "episodes" / "00801" / "ep_1.json").write_text(json.dumps(rec_ok), encoding="utf-8")
            (mix_dir / "episodes" / "00801" / "ep_to.json").write_text(json.dumps(rec_timeout_crash), encoding="utf-8")
            (mix_dir / "manifest.json").write_text(
                json.dumps({
                    "planned_subtasks": [
                        {"benchmark": "objectnav_v2", "scene_id": rec_ok["scene_id"], "episode_id": "ep_1", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_1.json"},
                        {"benchmark": "objectnav_v2", "scene_id": rec_timeout_crash["scene_id"], "episode_id": "ep_to", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_to.json"},
                        {"benchmark": "objectnav_v2", "scene_id": rec_timeout_crash["scene_id"], "episode_id": "ep_to", "subtask_id": "sub_2", "report_path": "episodes/00801/ep_to.json"},
                    ]
                }),
                encoding="utf-8",
            )
            on_sum = official.summarize_official_benchmark_records(
                [rec_ok, rec_timeout_crash], benchmark="objectnav_v2", total_target_episodes=2
            )
            off_rep = replay_run_directory(mix_dir)
            on_c = on_sum["vp_geo_0_1m"]
            off_c = off_rep["splits"]["all"]["overall"]["columns"]["vp_geo_0_1m"]
            self.assertEqual(on_c["n_included_ok"], 1)
            self.assertEqual(on_c["n_included_ok"], off_c["n_included_ok"])
            self.assertEqual(on_c["n_valid_gt_with_crashed"], 2)
            self.assertEqual(on_c["n_valid_gt_with_crashed"], off_c["n_valid_gt_with_crashed"])
            self.assertEqual(on_c["sr_completed_ok"], 1.0)
            self.assertEqual(on_c["sr_completed_ok"], off_c["sr_completed_ok"])
            self.assertEqual(on_c["sr_including_crashed"], 0.5)
            self.assertEqual(on_c["sr_including_crashed"], off_c["sr_including_crashed"])
            self.assertEqual(on_sum["observed_ingest_view_names"], ["front"])

    def test_strict_surround4_runtime_abort_resume_guard_and_verifier_world_base(self) -> None:
        """验证 StrictIngestParityError 不污染栅格且穿透运行时、resume 拦截缺视角回执、及错位表面距按当前基座重算。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) 缺侧视相机在 strict_ingest_parity=True 时必须先报错而不污染 occ_grid，并穿透 EmbodiedAgentRuntime 工具循环
            sim_missing = _SurroundDummySim()
            del sim_missing.obs["color_left"]
            d_strict = HabitatWorldDaemon(
                sim=sim_missing,
                output_dir=root / "d_strict",
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=True,
            )
            occ_before = sum(len(g) for g in d_strict.occ_grid._grids.values())
            with self.assertRaises(StrictIngestParityError) as ctx_err:
                d_strict.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertEqual(ctx_err.exception.missing_views, ("left",))
            self.assertEqual(sum(len(g) for g in d_strict.occ_grid._grids.values()), occ_before)
            self.assertEqual(len(d_strict.occ_grid._visited_trail), 0)
            self.assertEqual(d_strict.incomplete_surround_frames, 1)

            class _OneShotMoveClient:
                def complete_turn(self, messages, tools):  # type: ignore[no-untyped-def]
                    return AssistantTurn(
                        tool_calls=(ToolCall("t1", "move_forward", {"steps": 1}),),
                        usage=TurnUsage(),
                    )

            runtime = EmbodiedAgentRuntime(
                chat_client=_OneShotMoveClient(),  # type: ignore[arg-type]
                context=PrefixStableContextManager(
                    system_prompt="test",
                    initial_task_prompt="find chair",
                ),
            )
            runtime.register_tool(
                ToolSpec("move_forward", "move forward", {"type": "object", "properties": {}}),
                lambda _c: d_strict.ingest_sensor_frame(active_target="chair"),  # type: ignore[arg-type, return-value]
            )
            with self.assertRaises(StrictIngestParityError):
                runtime.run_task(task_label="chair", max_turns=2)

            # 2) resume=True 严禁复用 incomplete_surround_frames > 0 或视角集合不完整的 surround4 历史回执
            bench_dir = root / "bench_resume"
            cfg_path = root / "hm3d_cfg.json"
            cfg_path.write_text("{}", encoding="utf-8")
            scene_glb = root / "scene.basis.glb"
            scene_glb.write_text("stub", encoding="utf-8")
            ep_spec = official.OfficialEpisodeSpec(
                benchmark="objectnav_v2",
                scene_id="hm3d/val/00801-scene/scene.basis.glb",
                scene_code="00801",
                scene_dataset_config=str(cfg_path),
                episode_id="ep_r",
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=(
                    official.OfficialSubtaskGoal(
                        subtask_index=0,
                        subtask_id="sub_1",
                        target_category="chair",
                        goal_type="objectnav",
                        instruction="Find chair",
                        goals=(
                            official.OfficialGoalObject(
                                object_id="g1",
                                category="chair",
                                position_hab=(1.0, 0.0, 0.0),
                                view_points_hab=((1.0, 0.0, 0.0),),
                            ),
                        ),
                        stop_radius_m=1.2,
                    ),
                ),
            )

            class _ZeroChat:
                model = "mock"
                def clone_for_session(self): return self  # type: ignore[no-untyped-def]

            class _ReplayRunner:
                calls = 0
                def __init__(self, **_kw): pass  # type: ignore[no-untyped-def]
                def run_sequential_episode(self, subtasks, **_kw):  # type: ignore[no-untyped-def]
                    _ReplayRunner.calls += 1
                    return {
                        "status": "ok",
                        "observed_ingest_view_names": ["front", "right", "back", "left"],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                        "subtasks": [{"subtask_id": st.subtask_id, "stop_called": False, "path_points_hab": [[0, 0, 0]]} for st in subtasks],
                    }

            with patch.object(official, "resolve_scene_path", return_value=str(scene_glb)), patch.object(
                official, "SharedHabitatSceneHost", lambda **_kw: nullcontext()
            ), patch.object(
                official, "official_subtask_to_private_gt", return_value={}
            ):
                # 先跑一次拿到含 ablation_protocol_version=3 的标准 run_config，然后篡改为残缺视角历史回执
                sum1 = official.run_official_benchmark(
                    [ep_spec],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_path,
                    output_dir=bench_dir,
                    chat_client=_ZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    strict_ingest_parity=True,
                    runner_factory_override=_ReplayRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(sum1["episodes_completed_ok"], 1)
                self.assertEqual(_ReplayRunner.calls, 1)
                art_p = next((bench_dir / "episodes").rglob("*.json"))
                old_rec = json.loads(art_p.read_text(encoding="utf-8"))
                self.assertEqual(old_rec["run_config"].get("ablation_protocol_version"), 3)
                old_rec["incomplete_surround_frames"] = 1
                old_rec["observed_ingest_view_names"] = ["front", "right", "back"]
                art_p.write_text(json.dumps(old_rec), encoding="utf-8")

                # 第二次 resume=True 必须拒绝复用残缺回执并触发重跑
                sum2 = official.run_official_benchmark(
                    [ep_spec],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_path,
                    output_dir=bench_dir,
                    chat_client=_ZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    strict_ingest_parity=True,
                    resume=True,
                    runner_factory_override=_ReplayRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ReplayRunner.calls, 2)
                self.assertEqual(sum2["incomplete_surround_frames"], 0)

            # 3) 机器人移走后 cur_obs 仍指向旧关键帧冻结深度时，Verifier 必须按当前机器人基座测量世界距离；
            #    若冻结深度文件丢失则必须拒停并报 stale_current_keyframe_for_surface_gate；
            #    且 handle_observe_landmark 必须遵循机位前偏置 + 俯仰外参
            sim_v = _SurroundDummySim()
            sim_v.obs["depth_sensor"] = np.full((64, 64), 1.0, dtype=np.float32)
            pitch_rad = math.radians(20.0)
            q_pitch_hab = (math.cos(0.5 * (-pitch_rad)), math.sin(0.5 * (-pitch_rad)), 0.0, 0.0)
            orig_state_v = sim_v.agents[0].get_state

            def _cam_offset_state():  # type: ignore[no-untyped-def]
                st = orig_state_v()
                for v in st.sensor_states.values():  # type: ignore[attr-defined]
                    v.position = np.array([st.position[0], st.position[1] + 0.88, st.position[2] - 0.25], dtype=np.float32)
                    v.rotation = _QuatObj(*q_pitch_hab)
                return st

            sim_v.agents[0].get_state = _cam_offset_state  # type: ignore[method-assign]

            class _ChairVis:
                def health(self):  # type: ignore[no-untyped-def]
                    return {"ok": True, "has_segmentation": True, "backend": "sam3"}

                def embed_image(self, _rgb):  # type: ignore[no-untyped-def]
                    return [1.0, 0.0, 0.0]

                def segment_text(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                    from embodied_navigation.perception.vision_tools import GroundedDetection
                    m = np.zeros((64, 64), dtype=bool)
                    m[20:44, 20:44] = True
                    return [
                        GroundedDetection(
                            det_id="c1",
                            label="chair",
                            score=0.9,
                            box_xyxy=(20.0, 20.0, 44.0, 44.0),
                            local_xyz=(1.2, 0.0, 0.5),
                            extent_xyz_m=(0.5, 0.5, 0.5),
                            surface_distance_m=1.2,
                            planar_depth_m=1.0,
                            bearing_deg=0.0,
                            valid_pixels=int(m.sum()),
                            backend="sam3",
                            mask=m,
                        )
                    ]

            d_ver = HabitatWorldDaemon(
                sim=sim_v,
                output_dir=root / "d_ver",
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=_ChairVis(),
            )
            d_ver.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            # 确认 observe_landmark 遵循 0.25 m 前移 + 20 deg 俯仰外参（0.25 + 1.0*cos(20) ≈ 1.19 m）
            lm_ctx = _ToolContext(
                daemon=d_ver,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d_ver",
                frames_dir=root / "d_ver" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            d_ver.memory.add_or_fuse_object_with_status(
                label="armchair", keyframe_id=d_ver.current_kf_id or "", local_xyz=[5.0, 5.0, 0.0], producer="sam3"
            )
            lm_off = handle_observe_landmark(
                lm_ctx, ToolCall("lm_off", "observe_landmark", {"label": "stool", "bearing_deg": 0.0})
            )
            self.assertTrue(lm_off.payload["grounded"])
            self.assertGreater(lm_off.payload["surface_dist_m"], 1.15)

            # 机器人沿 Habitat +Z（Memory 后退 -Y）移动 3.0 m 但不刷新关键帧，cur_obs 冻结深度仍在 [0, +1.19, ...]
            sim_v.agents[0].pos_hab = (0.0, 0.0, 3.0)
            verifier = ObjectNavFinishVerifier(
                daemon=d_ver,
                target_category="chair",
                stop_radius_m=8.0,
                max_surface_distance_m=2.0,
                min_forward_clearance_m=0.0,
                pre_stop_sensor_gate=False,
            )
            v_moved = verifier(ToolCall("f_m", "finish_task", {"target": "chair"}))
            self.assertFalse(v_moved.allowed)
            self.assertEqual(v_moved.reason, "target_surface_too_far")
            self.assertGreater(v_moved.metadata["measured_surface_m"], 4.0)

            # 删除 cur_obs 冻结深度图后再次 STOP：错位状态下绝不把旧框套到当前深度图，直接拒绝
            cur_obs = d_ver.causal_ledger.get_observation(d_ver.current_kf_id or "")
            assert cur_obs is not None
            Path(cur_obs.depth_16bit_png_ref).unlink()
            v_stale = verifier(ToolCall("f_s", "finish_task", {"target": "chair"}))
            self.assertFalse(v_stale.allowed)
            self.assertEqual(v_stale.reason, "stale_current_keyframe_for_surface_gate")

    def test_parity_pipeline_e2e_legacy_meta_and_rotated_landmark_extent(self) -> None:
        """验证畸形(0,W,3)预拦截、front/crashed/resume/scorer 统一校验、旧图无meta保护、二元组保留与旋转90度地标跨度。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) 单条件断点：(0, 64, 3) 零高度侧视 RGB 必须在改写 _active_target / _vision_request / occ_grid 前抛 StrictIngestParityError
            sim_bad = _SurroundDummySim()
            sim_bad.obs["color_left"] = np.zeros((0, 64, 3), dtype=np.uint8)
            d_bad = HabitatWorldDaemon(
                sim=sim_bad,
                output_dir=root / "d_bad",
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=True,
            )
            d_bad.set_active_target("chair")
            req_before = d_bad._vision_request
            with self.assertRaises(StrictIngestParityError):
                d_bad.ingest_sensor_frame(force_keyframe=True, active_target="sofa")
            self.assertEqual(d_bad._active_target, "chair")
            self.assertEqual(d_bad._vision_request, req_before)
            self.assertEqual(sum(len(g) for g in d_bad.occ_grid._grids.values()), 0)

            # 2) end-to-end: mixed benchmark 拒跑 + StrictIngestParityError -> crashed -> summary -> resume + front 阳性对照
            cfg_p = root / "ds.json"
            cfg_p.write_text("{}", encoding="utf-8")
            glb_p = root / "scene.basis.glb"
            glb_p.write_text("stub", encoding="utf-8")
            ep_obj = official.OfficialEpisodeSpec(
                benchmark="objectnav_v2",
                scene_id="hm3d/val/00801-scene/scene.basis.glb",
                scene_code="00801",
                scene_dataset_config=str(cfg_p),
                episode_id="ep_e2e",
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=(
                    official.OfficialSubtaskGoal(
                        subtask_index=0,
                        subtask_id="sub_1",
                        target_category="chair",
                        goal_type="objectnav",
                        instruction="Find chair",
                        goals=(
                            official.OfficialGoalObject(
                                object_id="g1",
                                category="chair",
                                position_hab=(1.0, 0.0, 0.0),
                                view_points_hab=((1.0, 0.0, 0.0),),
                            ),
                        ),
                        stop_radius_m=1.2,
                    ),
                ),
            )
            ep_other = official.OfficialEpisodeSpec(
                benchmark="hm3d_ovon",
                scene_id="hm3d/val/00801-scene/scene.basis.glb",
                scene_code="00801",
                scene_dataset_config=str(cfg_p),
                episode_id="ep_mix",
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=ep_obj.subtasks,
            )

            class _ZeroChat:
                model = "mock"
                def clone_for_session(self): return self  # type: ignore[no-untyped-def]

            with self.assertRaises(ValueError):
                official.run_official_benchmark(
                    [ep_obj, ep_other],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_p,
                    output_dir=root / "mix_fail",
                    chat_client=_ZeroChat(),
                )

            class _ParityRunner:
                mode = "crash"
                runs = 0
                def __init__(self, **_kw): pass  # type: ignore[no-untyped-def]
                def run_sequential_episode(self, subtasks, **_kw):  # type: ignore[no-untyped-def]
                    _ParityRunner.runs += 1
                    if _ParityRunner.mode == "crash":
                        raise StrictIngestParityError(
                            "missing right",
                            missing_views=("right",),
                            observed_views=("front", "back", "left"),
                            incomplete_frames=1,
                        )
                    return {
                        "status": "ok",
                        "observed_ingest_view_names": ["front"],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                        "subtasks": [{"subtask_id": subtasks[0].subtask_id, "stop_called": False, "path_points_hab": [[0, 0, 0]]}],
                    }

            e2e_dir = root / "e2e_parity"
            with patch.object(official, "resolve_scene_path", return_value=str(glb_p)), patch.object(
                official, "SharedHabitatSceneHost", lambda **_kw: nullcontext()
            ), patch.object(official, "official_subtask_to_private_gt", return_value={}):
                s_crash = official.run_official_benchmark(
                    [ep_obj],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_p,
                    output_dir=e2e_dir,
                    chat_client=_ZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    runner_factory_override=_ParityRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(s_crash["episodes_crashed"], 1)
                self.assertEqual(s_crash["observed_ingest_view_names"], ["back", "front", "left"])
                self.assertEqual(s_crash["missing_ingest_view_names"], ["right"])
                self.assertEqual(s_crash["incomplete_surround_frames"], 1)

                # crashed 记录在 resume=True 时触发重跑；切为 ok 后再 resume=True 命中缓存
                front_dir = root / "front_ok"
                _ParityRunner.mode = "ok"
                s_front = official.run_official_benchmark(
                    [ep_obj],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_p,
                    output_dir=front_dir,
                    chat_client=_ZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    runner_factory_override=_ParityRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(s_front["episodes_completed_ok"], 1)
                runs_before_resume = _ParityRunner.runs
                official.run_official_benchmark(
                    [ep_obj],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_p,
                    output_dir=front_dir,
                    chat_client=_ZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="front",
                    resume=True,
                    runner_factory_override=_ParityRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ParityRunner.runs, runs_before_resume)
                # 若磁盘报告被篡改为多视角 front_dir（violation），offline replay_run_directory 必降级为 crashed
                art_f = next((front_dir / "episodes").rglob("*.json"))
                rec_tamper = json.loads(art_f.read_text(encoding="utf-8"))
                rec_tamper["observed_ingest_view_names"] = ["front", "left"]
                art_f.write_text(json.dumps(rec_tamper), encoding="utf-8")
                rep_tamper = replay_run_directory(front_dir)
                self.assertEqual(rep_tamper["denominator_reconciliation"]["scenes_crashed"], 1)

            # 3) from_dict 缺 object_meta 时 blocked_low_trust 零 _object_meta 写入 + 二元组保留 unknown 跨 sync_poses & save/load
            g_old = KeyframeSceneGraph()
            g_old.add_keyframe("kf_1", np.eye(4, dtype=np.float64))
            g_old.add_keyframe("kf_2", _se3_zup((1.0, 0.0, 0.0), 0.0))
            mem_old = HierarchicalMemoryStore(g_old, default_stop_radius_m=2.5)
            obj_raw = mem_old.add_object(
                object_id="obj_legacy",
                label="chair",
                keyframe_id="kf_1",
                local_xyz=[1.0, 0.0, 0.0],
                producer="sam3",
            )
            raw_dict = mem_old.to_dict()
            raw_dict["object_meta"] = {}
            mem_loaded = HierarchicalMemoryStore.from_dict(raw_dict)
            self.assertNotIn(obj_raw.object_id, mem_loaded._object_meta)
            _, blk_st = mem_loaded.add_or_fuse_object_with_status(
                label="chair",
                keyframe_id="kf_1",
                local_xyz=[1.05, 0.0, 0.0],
                producer="vlm_depth_grounded",
            )
            self.assertEqual(blk_st, "blocked_low_trust")
            self.assertNotIn(obj_raw.object_id, mem_loaded._object_meta)

            # 二元组 (label, xyz) 经 sync_poses 与 to_dict/from_dict 必须一直保持 unknown
            obj_t, _ = mem_loaded.add_or_fuse_object_with_status(
                label="sofa",
                keyframe_id="kf_2",
                local_xyz=[0.5, 0.0, 0.0],
                producer="sam3_depth_grounded",
            )
            mem_loaded._object_meta[obj_t.object_id].keyframe_verified_obs["kf_2"] = (  # type: ignore[assignment]
                "sofa",
                (1.5, 0.0, 0.0),
            )
            mem_loaded.sync_poses({"kf_2": _se3_zup((2.0, 0.0, 0.0), 0.0)})
            self.assertEqual(mem_loaded._object_meta[obj_t.object_id].keyframe_verified_obs["kf_2"][2], "unknown")
            mem_reloaded = HierarchicalMemoryStore.from_dict(mem_loaded.to_dict())
            self.assertEqual(mem_reloaded._object_meta[obj_t.object_id].keyframe_verified_obs["kf_2"][2], "unknown")
            self.assertFalse(
                mem_reloaded.verify_stop_claim([2.0, 0.0, 0.0], target_label="sofa", require_current_keyframe_id="kf_2").allowed
            )

            # 4) 90° FOV 边界 (bearing_deg=45) 与旋转 90° 后锚点局部跨度 (local_extent_xyz) 精确旋转 + 实时帧记录
            depth_box = np.full((64, 64), 3.0, dtype=np.float32)
            # 在左侧条带与中央行制造明显宽度差以便验证 dx/dy 跨度经 90° 旋转对调
            depth_box[16:48, 28:36] = np.linspace(1.5, 2.5, 8, dtype=np.float32)[None, :]
            bp_edge = backproject_bearing_depth_to_body_xyz(depth_box, 45.0, hfov_deg=90.0)
            self.assertIsNotNone(bp_edge)
            # 构造旋转 +90° 的 T_anchor_body（绕 Z 逆时针 90°）：机体系 X_live -> 锚点 Y_anchor，Y_live -> -X_anchor
            T_rot90 = _se3_zup((0.0, 0.0, 0.0), math.pi / 2.0)
            bp_unrot = backproject_bearing_depth_to_body_xyz(depth_box, 0.0, hfov_deg=90.0)
            bp_rot90 = backproject_bearing_depth_to_body_xyz(depth_box, 0.0, hfov_deg=90.0, T_anchor_body=T_rot90)
            assert bp_unrot is not None and bp_rot90 is not None
            # 中心旋转 (+x -> +y), extent dx/dy 精确交换，dz 与高度符号保持一致
            self.assertAlmostEqual(bp_rot90[0][1], bp_unrot[0][0], places=4)
            self.assertAlmostEqual(bp_rot90[0][2], bp_unrot[0][2], places=4)
            self.assertAlmostEqual(bp_rot90[1][0], bp_unrot[1][1], places=2)
            self.assertAlmostEqual(bp_rot90[1][1], bp_unrot[1][0], places=2)

            # 无实时 depth_sensor 且仅保留冻结深度 + 转向后方位重算：Verifier 按当前朝向算方位且全 NaN 深度拒停
            sim_nod = _SurroundDummySim()
            d_nod = HabitatWorldDaemon(
                sim=sim_nod,
                output_dir=root / "d_nod",
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_nod.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            d_nod.memory.add_or_fuse_object_with_status(
                label="chair", keyframe_id=d_nod.current_kf_id or "", local_xyz=[0.5, 0.0, 0.0], producer="sam3"
            )
            from embodied_navigation.perception.vision_tools import GroundedDetection
            m_nod = np.zeros((64, 64), dtype=bool)
            m_nod[20:44, 20:44] = True
            d_nod.current_detections = [
                GroundedDetection(
                    det_id="n1", label="chair", score=0.9, box_xyxy=(20.0, 20.0, 44.0, 44.0),
                    local_xyz=(1.0, 0.0, 0.0), extent_xyz_m=(0.4, 0.4, 0.4),
                    surface_distance_m=1.0, planar_depth_m=1.0, bearing_deg=0.0,
                    valid_pixels=int(m_nod.sum()), backend="sam3", mask=m_nod,
                )
            ]
            # 机器人后退并分别左转 +90° 与右转 -90°，同时清空实时 depth_sensor：依然通过冻结深度测出 >3.5m 与有符号世界航向并拒停
            sim_nod.agents[0].pos_hab = (0.0, 0.0, 3.0)
            sim_nod.agents[0].yaw_hab_rad = math.pi / 2.0
            sim_nod.obs.pop("depth_sensor", None)
            ver_nod = ObjectNavFinishVerifier(
                daemon=d_nod, target_category="chair", stop_radius_m=8.0,
                max_surface_distance_m=1.5, min_forward_clearance_m=0.0, pre_stop_sensor_gate=False,
            )
            nod_headings: list[float] = []
            orig_nod_swept = d_nod.occ_grid.swept_clearance

            def _cap_nod_swept(pos, hdg_rad, *a, **kw):
                nod_headings.append(float(hdg_rad))
                return orig_nod_swept(pos, hdg_rad, *a, **kw)

            with patch.object(d_nod.occ_grid, "swept_clearance", side_effect=_cap_nod_swept):
                res_nod = ver_nod(ToolCall("f_n", "finish_task", {"target": "chair"}))
                sim_nod.agents[0].yaw_hab_rad = -math.pi / 2.0
                res_nod_neg = ver_nod(ToolCall("f_n_neg", "finish_task", {"target": "chair"}))
            self.assertFalse(res_nod.allowed)
            self.assertEqual(res_nod.reason, "target_surface_too_far")
            self.assertFalse(res_nod_neg.allowed)
            self.assertEqual(res_nod_neg.reason, "target_surface_too_far")
            # 冻结分支转向 +90° / -90° 后方位角符号相反且不再沿用旧 bearing_deg=0.0
            self.assertLess(float(res_nod.metadata["bearing_deg"]), -45.0)
            self.assertGreater(float(res_nod_neg.metadata["bearing_deg"]), 45.0)
            self.assertEqual(len(nod_headings), 2)
            # 两次旋转相反方向后目标世界视线仍指向 -Z_hab（即 Memory +Y，90°）；符号变换若出错会偏到 ±180°/0°
            self.assertAlmostEqual(math.degrees(nod_headings[0]), 90.0, delta=15.0)
            self.assertAlmostEqual(math.degrees(nod_headings[1]), 90.0, delta=15.0)
            sim_nod.agents[0].yaw_hab_rad = math.pi / 2.0

            # 全 NaN 实时深度且当前帧与实时一致时必须拒停（unmeasurable_surface_distance_for_gate），不得跳过门控放行
            sim_nod.agents[0].pos_hab = (0.0, 0.0, 0.0)
            sim_nod.agents[0].yaw_hab_rad = 0.0
            sim_nod.obs["depth_sensor"] = np.full((64, 64), np.nan, dtype=np.float32)
            res_nan = ver_nod(ToolCall("f_nan", "finish_task", {"target": "chair"}))
            self.assertFalse(res_nan.allowed)
            self.assertEqual(res_nan.reason, "unmeasurable_surface_distance_for_gate")

            # 旋转 90° 后再调 handle_observe_landmark：必须记录真实当前源帧而非沿用旧姿态帧
            kf_before_rot = d_nod.current_kf_id
            sim_nod.agents[0].yaw_hab_rad = math.pi / 2.0
            sim_nod.obs["depth_sensor"] = depth_box
            lm_ctx_rot = _ToolContext(
                daemon=d_nod,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d_nod",
                frames_dir=root / "d_nod" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            lm_rot_res = handle_observe_landmark(
                lm_ctx_rot, ToolCall("lm_rot", "observe_landmark", {"label": "bench", "bearing_deg": 0.0})
            )
            self.assertTrue(lm_rot_res.payload["grounded"])
            self.assertNotEqual(d_nod.current_kf_id, kf_before_rot)

    def test_prefix_query_zero_live_leak_schema_rev0_cutoff_and_deferred_2d_before_3d(self) -> None:
        """验证显式前缀工具零实时读取、Schema 字段、rev=0 定界、未发布修订拒止及 2D 优先入账与并列消歧。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=root / "daemon",
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            tools = {
                spec.name: spec
                for spec, _ in build_agent_tools(
                    frame_store=ObservationFrameStore(),
                    daemon=daemon,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                )
            }
            qw_props = tools["query_world"].parameters["properties"]
            self.assertEqual(qw_props["as_of_ns"], {"type": "integer", "minimum": 0})
            self.assertEqual(qw_props["pose_revision"], {"type": "integer", "minimum": 0})

            # 空账本首查 pose_revision=0 锁定截止时间 0，随后摄入新帧也绝不漂移
            q_empty_rev0 = daemon.query_world_memory("chair", pose_revision=0)
            self.assertEqual(q_empty_rev0["as_of_ns"], 0)
            self.assertEqual(q_empty_rev0["top_objects"], [])

            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            kf1 = daemon.current_kf_id
            assert kf1 is not None
            t1 = daemon._last_ledger_ts_ns
            self.assertEqual(daemon.query_world_memory("chair", pose_revision=0), q_empty_rev0)

            # 另一台非空 daemon：rev=0 首查后再追加新观测，完整 query_world_memory 与 causal_prefix_query 结果必须保持完全一致
            d_nonempty_rev0 = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_nonempty_rev0",
                vision_client=_TrackingVisionClient(),
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_nonempty_rev0.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            q0_before = d_nonempty_rev0.query_world_memory("chair", pose_revision=0)
            p0_before = d_nonempty_rev0.causal_prefix_query(pose_revision=0)
            d_nonempty_rev0.sim.agents[0].pos_hab = (0.0, 0.0, -3.5)
            d_nonempty_rev0.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            self.assertEqual(d_nonempty_rev0.query_world_memory("chair", pose_revision=0), q0_before)
            self.assertEqual(d_nonempty_rev0.causal_prefix_query(pose_revision=0), p0_before)

            # 另一台 daemon：先摄入帧并发布 pose_revision=1（此前从未查过 rev=0），再查 rev=0 不得抛 UnboundLocalError
            d_pub_first = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_pub_first",
                vision_client=_TrackingVisionClient(),
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_pub_first.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            t_pf0 = d_pub_first._last_ledger_ts_ns
            sid_pf = next(iter(d_pub_first._submap_poses_world))
            d_pub_first.reproject_pose_revision({sid_pf: _se3_zup((1.0, 0.0, 0.0), 0.0)}, pose_revision=1)
            q_pf0 = d_pub_first.query_world_memory("chair", pose_revision=0)
            self.assertLessEqual(int(q_pf0["as_of_ns"]), t_pf0)
            self.assertEqual(q_pf0["pose_revision"], 0)

            # Daemon 公开前缀入口显式传入 None（含 legacy 与 tree_graph）一律拒止，不再落入实时分支
            with self.assertRaises(ValueError):
                daemon.query_world_memory("chair", as_of_ns=None)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                daemon.query_world_memory("chair", pose_revision=None)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                daemon.deferred_scan_keyframes("chair", [{"keyframe_id": kf1}], as_of_ns=None)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                daemon.causal_prefix_query(as_of_ns=None)  # type: ignore[arg-type]
            d_leg_none = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_leg_none",
                vision_client=None,
                memory_backend="legacy",
                ingest_views="front",
            )
            with self.assertRaises(ValueError):
                d_leg_none.query_world_memory("chair", as_of_ns=None)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                d_leg_none.sync_tree_graph_retriever(as_of_ns=None)  # type: ignore[arg-type]

            # 非连续修订跳号与未来 as_of_ns 均必须拒绝
            with self.assertRaises(ValueError):
                daemon.query_world_memory("chair", as_of_ns=t1 + 999_000)

            sim.agents[0].pos_hab = (0.0, 0.0, -4.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            kf2 = daemon.current_kf_id
            assert kf2 is not None

            # 未发布 pose_revision 与类型欺骗在三个公开入口均必须被拒绝
            for bad_rev in (-1, 5, True, 0.5, "1"):
                with self.assertRaises(ValueError):
                    daemon.query_world_memory("chair", pose_revision=bad_rev)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    daemon.causal_prefix_query(pose_revision=bad_rev)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    daemon.deferred_scan_keyframes("chair", [{"keyframe_id": kf1}], pose_revision=bad_rev)  # type: ignore[arg-type]
            for bad_ns in (-1, True, 0.5, "1"):
                with self.assertRaises(ValueError):
                    daemon.query_world_memory("chair", as_of_ns=bad_ns)  # type: ignore[arg-type]

            # 非法参数类型（含显式 None、"1"、bool、float）必须被 handle_query_world 拒绝且不触碰实时 agent_pose
            active_tgt_holder = ["chair"]
            ctx = _ToolContext(
                daemon=daemon,
                active_target_getter=lambda: active_tgt_holder[0],
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "daemon",
                frames_dir=root / "daemon" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            with patch.object(daemon, "agent_pose", side_effect=AssertionError("must not read live pose")):
                for bad_arg in (None, True, 1.5, "-2", "1", "abc"):
                    res_bad_ns = handle_query_world(ctx, ToolCall("qbad1", "query_world", {"query": "chair", "as_of_ns": bad_arg}))
                    self.assertTrue(res_bad_ns.is_error)
                    res_bad_rev = handle_query_world(ctx, ToolCall("qbad2", "query_world", {"query": "chair", "pose_revision": bad_arg}))
                    self.assertTrue(res_bad_rev.is_error)
                res_unpub = handle_query_world(ctx, ToolCall("qunpub", "query_world", {"query": "chair", "pose_revision": 9}))
                self.assertTrue(res_unpub.is_error)
                t_latest = int(daemon._last_ledger_ts_ns)
                res_future = handle_query_world(ctx, ToolCall("qfut", "query_world", {"query": "chair", "as_of_ns": t_latest + 999_000_000}))
                self.assertTrue(res_future.is_error)

            # 显式前缀调用即使传 include_floorplan/include_local_map 且切换实时目标也绝不改变历史结果或 map_digest
            with (
                patch.object(daemon, "agent_pose", side_effect=AssertionError("live pose leak")),
                patch.object(vis, "embed_text", side_effect=AssertionError("live embed_text leak")),
                patch("embodied_navigation.agent.tools.embodied_tools.memory_vision.build_compact_map_digest", side_effect=AssertionError("live digest leak")),
                patch("embodied_navigation.agent.tools.embodied_tools.memory_vision.render_map_attachments", side_effect=AssertionError("live render leak")),
                patch.object(daemon.region_memory, "search_regions", side_effect=AssertionError("live regions leak")),
                patch.object(daemon, "current_candidates", side_effect=AssertionError("live candidates leak")),
            ):
                pref_tool = handle_query_world(
                    ctx,
                    ToolCall(
                        "qpref",
                        "query_world",
                        {
                            "query": "chair",
                            "as_of_ns": t1,
                            "include_floorplan": True,
                            "include_local_map": True,
                        },
                    ),
                )
                active_tgt_holder[0] = "bed"
                pref_tool_switched = handle_query_world(
                    ctx,
                    ToolCall("qpref2", "query_world", {"query": "chair", "as_of_ns": t1}),
                )
            self.assertFalse(pref_tool.is_error)
            self.assertEqual(pref_tool.payload, pref_tool_switched.payload)
            self.assertEqual(pref_tool.payload["matched_regions"], [])
            self.assertEqual(pref_tool.payload["global_regions"], [])
            self.assertEqual(pref_tool.payload["candidates"], [])
            self.assertEqual(pref_tool.images, ())

            # 2D-before-3D 与公开 handle_query_world 回放：kf3 位于 top-2 之外（无文本种子、无语义节点）且冻结深度 PNG 损坏时，
            # 仍保留纯 2D DeferredScanDiscovery、公开 handle_query_world(as_of_ns=...) 必须召回 kf3/box_px/query/learned_ns；
            # 替换成可解码 32x32 PNG（异尺寸）及删掉深度文件后仍必须无异常保留独立 2D 召回，且未舍入前分数精确决胜
            sim.agents[0].pos_hab = (0.0, 0.0, -8.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="toaster")
            kf3 = daemon.current_kf_id
            assert kf3 is not None
            obs_kf3 = daemon.causal_ledger.get_observation(kf3)
            assert obs_kf3 is not None
            Path(obs_kf3.depth_16bit_png_ref).write_bytes(b"corrupt_png_payload")
            vis_toaster = _TrackingVisionClient()
            vis_toaster.segment_text = lambda *_a, **_kw: [
                VisionDetection(label="toaster", score=0.884, box_xyxy=(16.0, 16.0, 48.0, 48.0), backend="sam3")
            ]
            daemon.vision_client = vis_toaster
            hits_2d, _ = daemon.deferred_scan_keyframes(
                "toaster",
                [{"keyframe_id": kf3}],
                max_kfs=1,
            )
            self.assertTrue(any(h["keyframe_id"] == kf3 and h["label"] == "toaster" for h in hits_2d))
            hit_kf3 = next(h for h in hits_2d if h["keyframe_id"] == kf3)
            self.assertNotIn("learned_ns", hit_kf3)
            disc_kf3 = [d for d in daemon.causal_ledger._deferred_discoveries.values() if d.observation_id == kf3]
            self.assertEqual(len(disc_kf3), 1)
            self.assertIsNone(disc_kf3[0].verified_instance_id)
            # 即使没有传入 kf3 给检索器、且无文本种子（c2f 只会优先前几帧普通帧），公开 handle_query_world(as_of_ns=...) 仍必须召回 kf3
            ctx.daemon.vision_client = None
            with patch.object(daemon, "query_world_memory", wraps=daemon.query_world_memory):
                hq_2d = handle_query_world(
                    ctx,
                    ToolCall("q_2d", "query_world", {"query": "toaster", "as_of_ns": disc_kf3[0].learned_ns}),
                )
            self.assertFalse(hq_2d.is_error)
            hq_hits = hq_2d.payload["deferred_vision_hits"]
            self.assertEqual(len(hq_hits), 1)
            self.assertEqual(hq_hits[0]["keyframe_id"], kf3)
            self.assertEqual(hq_hits[0]["box_px"], [16, 16, 48, 48])
            self.assertEqual(hq_hits[0]["query"], "toaster")
            self.assertEqual(hq_hits[0]["learned_ns"], disc_kf3[0].learned_ns)

            # 同帧同 2 位小数舍入区间的竞争：较早 0.884 必须击败较晚 0.881（不可先 round(0.88) 再让后写覆前）
            from embodied_navigation.localization_mapping.semantic_mapping import (
                DeferredScanDiscovery,
                save_depth_16bit_png,
            )

            daemon.causal_ledger.record_deferred_discovery(
                DeferredScanDiscovery(
                    discovery_id="def_tie_later_0881",
                    observation_id=kf3,
                    frame_id=obs_kf3.frame_id,
                    timestamp_ns=obs_kf3.timestamp_ns,
                    learned_ns=int(disc_kf3[0].learned_ns) + 50,
                    query="toaster",
                    label="toaster",
                    score=0.881,
                    box_px=(4, 4, 12, 12),
                    backend="sam3",
                    verified_instance_id=None,
                )
            )
            daemon._last_ledger_ts_ns = max(int(daemon._last_ledger_ts_ns), int(disc_kf3[0].learned_ns) + 50)
            hq_raw_tie = handle_query_world(
                ctx,
                ToolCall("q_raw_tie", "query_world", {"query": "toaster", "as_of_ns": int(disc_kf3[0].learned_ns) + 50}),
            )
            self.assertFalse(hq_raw_tie.is_error)
            self.assertEqual(hq_raw_tie.payload["deferred_vision_hits"][0]["box_px"], [16, 16, 48, 48])
            self.assertEqual(hq_raw_tie.payload["deferred_vision_hits"][0]["learned_ns"], disc_kf3[0].learned_ns)

            # 替换为可解码但异尺寸 32x32 PNG 以及彻底删除深度文件 -> 均不可崩于旧 K 反投影或 FileNotFoundError，且保留 2D 命中
            save_depth_16bit_png(
                Path(obs_kf3.depth_16bit_png_ref),
                np.full((32, 32), 2.0, dtype=np.float32),
                scale_m_per_unit=0.001,
            )
            hq_32 = handle_query_world(
                ctx,
                ToolCall("q_32", "query_world", {"query": "toaster", "as_of_ns": disc_kf3[0].learned_ns}),
            )
            self.assertFalse(hq_32.is_error)
            self.assertEqual(hq_32.payload["deferred_vision_hits"][0]["keyframe_id"], kf3)
            Path(obs_kf3.depth_16bit_png_ref).unlink()
            hq_unlinked = handle_query_world(
                ctx,
                ToolCall("q_del", "query_world", {"query": "toaster", "as_of_ns": disc_kf3[0].learned_ns}),
            )
            self.assertFalse(hq_unlinked.is_error)
            self.assertEqual(hq_unlinked.payload["deferred_vision_hits"][0]["keyframe_id"], kf3)

            # 纯单帧无语义夹具 + 残缺标定（缺 height 仅留 width=64 并换 32x32 PNG）+ K 含 10**400 溢出：
            # 隔离重建零 3D 贡献且不中断公开回放，top_keyframes 与 deferred_vision_hits 均精确召回
            d_pure_2d = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_pure_2d",
                vision_client=vis_toaster,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            # 先用单故障隔离的预写入账本验证 HybridSceneStore 容错：正常帧 > 0，而缺高/缺宽/非整数尺寸/32x32错位/溢出K均跳过且 raw_points_count == 0
            ok_img_dir = root / "isolated_faults"
            ok_img_dir.mkdir(parents=True, exist_ok=True)
            png64 = ok_img_dir / "d64.png"
            png32 = ok_img_dir / "d32.png"
            png64x32 = ok_img_dir / "d64x32.png"
            png32x64 = ok_img_dir / "d32x64.png"
            save_depth_16bit_png(png64, np.full((64, 64), 2.0, dtype=np.float32), scale_m_per_unit=0.001)
            save_depth_16bit_png(png32, np.full((32, 32), 2.0, dtype=np.float32), scale_m_per_unit=0.001)
            save_depth_16bit_png(png64x32, np.full((64, 32), 2.0, dtype=np.float32), scale_m_per_unit=0.001)
            save_depth_16bit_png(png32x64, np.full((32, 64), 2.0, dtype=np.float32), scale_m_per_unit=0.001)
            base_k = [[32.0, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]]
            base_t_bc = [
                [0.0, 0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.88],
                [0.0, 0.0, 0.0, 1.0],
            ]

            def _build_single_frame_hybrid(tag: str, meta_override: dict[str, Any], png_path: Path) -> HybridSceneStore:
                led = CausalMemoryLedger()
                led.publish_submap_pose("sm0", 0, np.eye(4, dtype=np.float64), published_ns=100, source="init")
                led.record_observation(
                    ImmutableObservation(
                        observation_id=f"obs_{tag}",
                        frame_id="habitat_rgbd:front",
                        submap_id="sm0",
                        timestamp_ns=100,
                        T_submap_obs=np.eye(4, dtype=np.float64),
                        rgb_ref=str(png_path),
                        depth_16bit_png_ref=str(png_path),
                        depth_scale_m_per_unit=0.001,
                        metadata=meta_override,
                    )
                )
                return HybridSceneStore.build_from_causal_ledger(
                    led, as_of_ns=100, pose_revision=0, tolerate_invalid_frames=True
                )

            h_norm = _build_single_frame_hybrid(
                "norm",
                {"height": 64, "width": 64, "K": base_k, "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"},
                png64,
            )
            self.assertGreater(h_norm.raw_points_count, 0)
            for f_tag, f_meta, f_png in (
                ("missing_h", {"width": 64, "K": base_k, "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png64),
                ("missing_w", {"height": 64, "K": base_k, "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png64),
                ("float_h", {"height": 64.5, "width": 64, "K": base_k, "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png64),
                ("mismatch_32", {"height": 64, "width": 64, "K": base_k, "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png32),
                ("mismatch_64x32", {"height": 64, "width": 64, "K": base_k, "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png64x32),
                ("mismatch_32x64", {"height": 64, "width": 64, "K": base_k, "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png32x64),
                ("overflow_K", {"height": 64, "width": 64, "K": [[10**400, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]], "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png64),
            ):
                h_bad = _build_single_frame_hybrid(f_tag, f_meta, f_png)
                self.assertEqual(h_bad.raw_points_count, 0, msg=f"expected raw_points_count==0 for {f_tag}")
                self.assertEqual(h_bad.objects, [])
                self.assertEqual(h_bad.planar_patches, [])

            # 实时 deferred_scan_keyframes 遇溢出 K（10**400）仍返回 2D 命中且零实例链接写入，并可通过 handle_query_world 召回
            d_pure_2d.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="toaster")
            kf_only = d_pure_2d.current_kf_id
            assert kf_only is not None
            self.assertEqual(len(d_pure_2d.causal_ledger._instance_links), 0)
            obs_internal = d_pure_2d.causal_ledger._observations[kf_only]
            d_pure_2d.causal_ledger._observations[kf_only] = ImmutableObservation(
                observation_id=obs_internal.observation_id,
                frame_id=obs_internal.frame_id,
                submap_id=obs_internal.submap_id,
                timestamp_ns=obs_internal.timestamp_ns,
                T_submap_obs=obs_internal.T_submap_obs,
                rgb_ref=obs_internal.rgb_ref,
                depth_16bit_png_ref=obs_internal.depth_16bit_png_ref,
                depth_scale_m_per_unit=obs_internal.depth_scale_m_per_unit,
                metadata={
                    **dict(obs_internal.metadata or {}),
                    "K": [[10**400, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]],
                },
            )
            live_hits_ovf, live_rgbs_ovf = d_pure_2d.deferred_scan_keyframes(
                "toaster", [{"keyframe_id": kf_only}], max_kfs=1
            )
            self.assertEqual(len(live_hits_ovf), 1)
            self.assertEqual(live_hits_ovf[0]["keyframe_id"], kf_only)
            self.assertEqual(len(live_rgbs_ovf), 1)
            self.assertEqual(len(d_pure_2d.causal_ledger._instance_links), 0)
            d_pure_2d.vision_client = None
            d_pure_ctx = _ToolContext(
                daemon=d_pure_2d,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d_pure_2d",
                frames_dir=root / "d_pure_2d" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            disc_only = next(iter(d_pure_2d.causal_ledger._deferred_discoveries.values()))
            h_only = HybridSceneStore.build_from_causal_ledger(
                d_pure_2d.causal_ledger, as_of_ns=disc_only.learned_ns, pose_revision=0, tolerate_invalid_frames=True
            )
            self.assertEqual(h_only.raw_points_count, 0)
            self.assertEqual(h_only.objects, [])
            self.assertEqual(h_only.planar_patches, [])
            hq_only = handle_query_world(
                d_pure_ctx,
                ToolCall("q_only", "query_world", {"query": "toaster", "as_of_ns": disc_only.learned_ns}),
            )
            self.assertFalse(hq_only.is_error)
            self.assertEqual([r["keyframe_id"] for r in hq_only.payload["top_keyframes"]], [kf_only])
            self.assertEqual(hq_only.payload["deferred_vision_hits"][0]["keyframe_id"], kf_only)

            # 分级召回：查 "desk lamp" 时两张高分 (0.95) "desk chair" 绝不得挤掉低分 (0.55) 真实 "desk lamp"
            d_tier = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_tier",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            tier_kfs: list[str] = []
            for idx_t in range(3):
                d_tier.sim.agents[0].pos_hab = (0.0, 0.0, -2.0 * idx_t)
                d_tier.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
                tier_kfs.append(d_tier.current_kf_id or "")
            for idx_t, (lbl_t, sc_t) in enumerate((("desk chair", 0.95), ("desk chair", 0.92), ("desk lamp", 0.55))):
                obs_t = d_tier.causal_ledger.get_observation(tier_kfs[idx_t])
                assert obs_t is not None
                t_ns = d_tier._next_event_ns(d_tier.memory.allocate_step_seq())
                d_tier.causal_ledger.record_deferred_discovery(
                    DeferredScanDiscovery(
                        discovery_id=f"def_tier_{idx_t}",
                        observation_id=tier_kfs[idx_t],
                        frame_id=obs_t.frame_id,
                        timestamp_ns=obs_t.timestamp_ns,
                        learned_ns=t_ns,
                        query=lbl_t,
                        label=lbl_t,
                        score=sc_t,
                        box_px=(10, 10, 30, 30),
                        backend="sam3",
                        verified_instance_id=None,
                    )
                )
            d_tier_ctx = _ToolContext(
                daemon=d_tier,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d_tier",
                frames_dir=root / "d_tier" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            hq_lamp = handle_query_world(
                d_tier_ctx,
                ToolCall("q_lamp", "query_world", {"query": "desk lamp", "as_of_ns": d_tier._last_ledger_ts_ns}),
            )
            self.assertFalse(hq_lamp.is_error)
            lamp_hits = hq_lamp.payload["deferred_vision_hits"]
            self.assertTrue(any(h["keyframe_id"] == tier_kfs[2] and h["label"] == "desk lamp" for h in lamp_hits))
            self.assertEqual(hq_lamp.payload["top_keyframes"][0]["keyframe_id"], tier_kfs[2])

            # 在同 learned_ns 下追加更高分 (0.95 > 0.884) InstanceObservationLink 测试：必须仍优先返回带 box_px/query 的发现
            daemon.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_tie_001",
                    instance_id="obj_tie_toaster",
                    observation_id=kf3,
                    frame_id=obs_kf3.frame_id,
                    timestamp_ns=obs_kf3.timestamp_ns,
                    learned_ns=disc_kf3[0].learned_ns,
                    local_center_xyz=(1.5, 0.0, 0.0),
                    local_extent_xyz=(0.3, 0.3, 0.3),
                    label="toaster",
                    confidence=0.95,
                    feature_model_ver="v1",
                    appearance_key=None,
                    action_epoch=0,
                    instance_version=1,
                )
            )
            hist_tie, _ = daemon.deferred_scan_keyframes(
                "toaster", [{"keyframe_id": kf3}], max_kfs=1, as_of_ns=disc_kf3[0].learned_ns
            )
            self.assertEqual(len(hist_tie), 1)
            self.assertIn("box_px", hist_tie[0])
            self.assertEqual(hist_tie[0]["query"], "toaster")

    def test_strict_ingest_parity_real_daemon_scoring_resume_and_sha_tamper(self) -> None:
        """验证真实 daemon 首帧正常 -> 次帧多通道畸形缺视严格报错、在线/离线零计分、断点重跑及 SHA/arm 篡改检出。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=root / "d_parity",
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=True,
            )
            res_ok = daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertEqual(res_ok["keyframe_id"], daemon.current_kf_id)
            self.assertEqual(sorted(daemon.observed_ingest_view_names), ["back", "front", "left", "right"])

            # 第 2 帧同时损坏前视深度为 2 通道 (H, W, 2) 且缺失 right 视角，必须在改写 seq/occ_grid 前报错并记录全缺失视角
            seq_before = daemon.memory._next_step_seq
            occ_before = dict(daemon.occ_grid._grids)
            sim.obs["depth_sensor"] = np.ones((64, 64, 2), dtype=np.float32)
            sim.obs.pop("depth_right", None)
            with self.assertRaises(StrictIngestParityError) as ctx_err:
                daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertEqual(sorted(ctx_err.exception.missing_views), ["front", "right"])
            self.assertEqual(daemon.memory._next_step_seq, seq_before)
            self.assertEqual(daemon.occ_grid._grids, occ_before)

            # 即使某个 episode 子任务1曾报告 task_finished/sr=1.0，只要存在 ingest_parity_violation 均必须全票崩溃清零并在 resume 时重跑
            scene_root = root / "scenes"
            scene_dir = scene_root / "hm3d" / "val" / "00800-a"
            scene_dir.mkdir(parents=True)
            (scene_root / "hm3d.scene_dataset_config.json").write_text("{}", encoding="utf-8")
            (scene_dir / "a.basis.glb").write_bytes(b"glb")
            ep = official.OfficialEpisodeSpec(
                benchmark="objectnav_v2",
                episode_id="ep_p1",
                scene_id="hm3d/val/00800-a/a.basis.glb",
                scene_code="00800",
                scene_dataset_config=str(scene_root / "hm3d.scene_dataset_config.json"),
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=(
                    official.OfficialSubtaskGoal(
                        subtask_index=0,
                        subtask_id="g1",
                        target_category="chair",
                        goal_type="object",
                        instruction="Find chair",
                        goals=(
                            official.OfficialGoalObject(
                                object_id="g1_chair",
                                category="chair",
                                position_hab=(0.0, 0.0, -2.0),
                                view_points_hab=((0.0, 0.0, -2.0),),
                            ),
                        ),
                        stop_radius_m=1.0,
                        max_primitive_steps=40,
                    ),
                ),
            )

            class _SimWrap(_SurroundDummySim):
                def close(self) -> None:
                    pass

            class _ParityChatClient:
                model = "dummy"
                config = LlmClientConfig(provider="opencode", base_url="http://localhost", api_key="k", model="dummy")
                fallback_configs = ()

                def clone_for_session(self):
                    return self

            attempt = [0]

            class _ParityRunner:
                def __init__(self, **_kw) -> None:
                    pass

                def run_sequential_episode(self, subtasks, **_kw):
                    attempt[0] += 1
                    st = subtasks[0]
                    is_first = attempt[0] == 1
                    return {
                        "sr": 1.0,
                        "first_stop_sr": 1.0,
                        "osr": 1.0,
                        "spl": 0.9,
                        "false_stops": 0,
                        "observed_ingest_view_names": ["front"] if is_first else ["back", "front", "left", "right"],
                        "missing_ingest_view_names": ["right"] if is_first else [],
                        "incomplete_surround_frames": 1 if is_first else 0,
                        "subtasks": [
                            {
                                "subtask_id": st.subtask_id,
                                "target_category": st.target_category,
                                "valid_gt": True,
                                "stop_called": True,
                                "termination_reason": "task_finished",
                                "optimal_geodesic_m": 2.0,
                                "traveled_m": 2.2,
                                "end_gt_geo_m": 0.2,
                                "end_gt_euc_m": 0.5,
                                "first_stop_sr": 1.0,
                                "first_stop_gt_geo_m": 0.2,
                                "first_stop_gt_euc_m": 0.5,
                                "first_stop_traveled_m": 2.2,
                            }
                        ],
                    }

            bench_dir = root / "bench"
            sum1 = official.run_official_benchmark(
                [ep],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=bench_dir,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _ParityRunner(**kw),
            )
            self.assertEqual(attempt[0], 1)
            self.assertEqual(sum1["episodes_crashed"], 1)
            self.assertEqual(sum1["headline_metrics"]["sr_hits"], 0)
            self.assertEqual(sum1["headline_metrics"]["n_included_ok"], 0)
            rep_off = replay_run_directory(bench_dir)
            self.assertEqual(rep_off["splits"]["all"]["overall"]["columns"]["vp_geo_0_25m"]["sr_hits"], 0)
            self.assertEqual(rep_off["denominator_reconciliation"]["subtasks_included"], 0)

            # resume=True 必须自动重跑之前 parity 违规的 episode
            sum2 = official.run_official_benchmark(
                [ep],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=bench_dir,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _ParityRunner(**kw),
            )
            self.assertEqual(attempt[0], 2)
            self.assertEqual(sum2["episodes_completed_ok"], 1)
            self.assertEqual(sum2["headline_metrics"]["sr_hits"], 1)

            # 篡改落盘 report 的 run_config 后不更新 fingerprint_sha256 -> replay_run_directory 标记为 corrupt；
            # 修改 arm_signature -> 标记为 stale；篡改 incomplete_surround_frames 为 bool/str -> 拒判 crashed
            ep_file = bench_dir / "episodes" / "00800" / "ep_p1.json"
            orig_bytes = ep_file.read_text(encoding="utf-8")
            doc_bad_tel = json.loads(orig_bytes)
            doc_bad_tel["incomplete_surround_frames"] = False
            ep_file.write_text(json.dumps(doc_bad_tel), encoding="utf-8")
            rep_bad_tel = replay_run_directory(bench_dir)
            self.assertEqual(rep_bad_tel["denominator_reconciliation"]["subtasks_included"], 0)

            doc_tamper = json.loads(orig_bytes)
            doc_tamper["run_config"]["memory_backend"] = "tree_graph"
            ep_file.write_text(json.dumps(doc_tamper), encoding="utf-8")
            rep_tamper = replay_run_directory(bench_dir)
            self.assertTrue(rep_tamper["denominator_reconciliation"]["reports_corrupt"])

            # 恢复 report 原样后仅篡改 strict_ingest_parity 为 int 1 (True == 1 陷阱) -> 必须标记为 corrupt；
            # 即便重算 fingerprint_sha256，resume=True 仍必须拒绝复用并重跑，且 replay_run_directory 标为 stale
            ep_file.write_text(orig_bytes, encoding="utf-8")
            doc_bool_int = json.loads(orig_bytes)
            doc_bool_int["run_config"]["strict_ingest_parity"] = 1
            ep_file.write_text(json.dumps(doc_bool_int), encoding="utf-8")
            rep_bool_int = replay_run_directory(bench_dir)
            self.assertTrue(rep_bool_int["denominator_reconciliation"]["reports_corrupt"])

            import hashlib as _hashlib

            cfg_rehash = {k: v for k, v in doc_bool_int["run_config"].items() if k != "fingerprint_sha256"}
            doc_bool_int["run_config"]["fingerprint_sha256"] = _hashlib.sha256(
                json.dumps(cfg_rehash, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            ep_file.write_text(json.dumps(doc_bool_int), encoding="utf-8")
            rep_bool_int_stale = replay_run_directory(bench_dir)
            self.assertEqual(rep_bool_int_stale["denominator_reconciliation"]["subtask_receipts"][0]["status"], "stale")
            sum3 = official.run_official_benchmark(
                [ep],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=bench_dir,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _ParityRunner(**kw),
            )
            self.assertEqual(attempt[0], 3)
            self.assertEqual(sum3["episodes_completed_ok"], 1)

            # 双子任务回执删除一个子任务但保留完整 run_config 指纹 -> _resume_matches 仍必须拒用并重跑
            ep_2sub = official.OfficialEpisodeSpec(
                benchmark="objectnav_v2",
                episode_id="ep_2sub",
                scene_id="hm3d/val/00800-a/a.basis.glb",
                scene_code="00800",
                scene_dataset_config=str(scene_root / "hm3d.scene_dataset_config.json"),
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=(
                    ep.subtasks[0],
                    official.OfficialSubtaskGoal(
                        subtask_index=1,
                        subtask_id="g2",
                        target_category="bed",
                        goal_type="object",
                        instruction="Find bed",
                        goals=(
                            official.OfficialGoalObject(
                                object_id="g2_bed",
                                category="bed",
                                position_hab=(0.0, 0.0, -3.0),
                                view_points_hab=((0.0, 0.0, -3.0),),
                            ),
                        ),
                        stop_radius_m=1.0,
                        max_primitive_steps=40,
                    ),
                ),
            )
            dir_2sub = root / "bench_2sub"
            calls_2sub = [0]

            class _Runner2Sub:
                def __init__(self, **_kw) -> None:
                    pass

                def run_sequential_episode(self, subtasks, **_kw):
                    calls_2sub[0] += 1
                    return {
                        "sr": 1.0,
                        "first_stop_sr": 1.0,
                        "osr": 1.0,
                        "spl": 0.9,
                        "false_stops": 0,
                        "observed_ingest_view_names": ["back", "front", "left", "right"],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                        "subtasks": [
                            {
                                "subtask_id": st.subtask_id,
                                "target_category": st.target_category,
                                "valid_gt": True,
                                "stop_called": True,
                                "termination_reason": "task_finished",
                                "optimal_geodesic_m": 2.0,
                                "traveled_m": 2.0,
                                "end_gt_geo_m": 0.2,
                                "end_gt_euc_m": 0.5,
                            }
                            for st in subtasks
                        ],
                    }

            official.run_official_benchmark(
                [ep_2sub],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=dir_2sub,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _Runner2Sub(**kw),
            )
            self.assertEqual(calls_2sub[0], 1)
            # 完整双子任务回执续跑阳性对照：不篡改时命中缓存不重跑
            official.run_official_benchmark(
                [ep_2sub],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=dir_2sub,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _Runner2Sub(**kw),
            )
            self.assertEqual(calls_2sub[0], 1)

            f2sub = dir_2sub / "episodes" / "00800" / "ep_2sub.json"
            orig_2sub_text = f2sub.read_text(encoding="utf-8")

            # 反序 [g2, g1]、带空白 ID " g1 "、删除行内评分字段、以及删除一个子任务均必须拒用续跑
            doc_rev = json.loads(orig_2sub_text)
            doc_rev["subtasks"] = [doc_rev["subtasks"][1], doc_rev["subtasks"][0]]
            f2sub.write_text(json.dumps(doc_rev), encoding="utf-8")
            official.run_official_benchmark(
                [ep_2sub],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=dir_2sub,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _Runner2Sub(**kw),
            )
            self.assertEqual(calls_2sub[0], 2)

            doc_ws = json.loads(orig_2sub_text)
            doc_ws["subtasks"][0]["subtask_id"] = " g1 "
            f2sub.write_text(json.dumps(doc_ws), encoding="utf-8")
            official.run_official_benchmark(
                [ep_2sub],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=dir_2sub,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _Runner2Sub(**kw),
            )
            self.assertEqual(calls_2sub[0], 3)

            doc_nometric = json.loads(orig_2sub_text)
            doc_nometric["subtasks"][0].pop("end_gt_geo_m", None)
            f2sub.write_text(json.dumps(doc_nometric), encoding="utf-8")
            official.run_official_benchmark(
                [ep_2sub],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=dir_2sub,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _Runner2Sub(**kw),
            )
            self.assertEqual(calls_2sub[0], 4)

            doc2sub = json.loads(orig_2sub_text)
            doc2sub["subtasks"].pop()
            f2sub.write_text(json.dumps(doc2sub), encoding="utf-8")
            official.run_official_benchmark(
                [ep_2sub],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=dir_2sub,
                chat_client=_ParityChatClient(),
                benchmark="objectnav_v2",
                ingest_views="surround4",
                resume=True,
                sim_factory_override=lambda _scene_path: (lambda: _SimWrap()),
                runner_factory_override=lambda **kw: _Runner2Sub(**kw),
            )
            self.assertEqual(calls_2sub[0], 5)

            # 真实 HabitatAgentRunner 驱动双子任务：验证 memory_carryover=False, reset_occupancy_per_subtask=False 时报告 occupancy_carryover=False；
            # 且第 2 帧破坏前/右视角时触发 StrictIngestParityError 并以全 0 计分落盘
            from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
            from embodied_navigation.agent.runtime import AssistantTurn, TurnUsage
            import sys
            import types

            class _DummyQuatMod(types.ModuleType):
                def __init__(self) -> None:
                    super().__init__("quaternion")

                @staticmethod
                def quaternion(w: float, x: float, y: float, z: float) -> _QuatObj:
                    return _QuatObj(w, x, y, z)

                @staticmethod
                def from_rotation_vector(_vec: Sequence[float]) -> _QuatObj:
                    return _QuatObj(1.0, 0.0, 0.0, 0.0)

            class _DummyPF:
                def seed(self, _s: int) -> None:
                    pass

                def get_random_navigable_point(self):
                    return np.array([0.0, 0.0, 0.0], dtype=np.float32)

            class _RunnerSim(_SimWrap):
                def __init__(self, drop_second: bool = False) -> None:
                    super().__init__(use_sensor_states=True)
                    self.pathfinder = _DummyPF()
                    self.drop_second = drop_second
                    self.calls = 0
                    agent0 = self.agents[0]
                    agent0.set_state = lambda st: setattr(  # type: ignore[attr-defined]
                        agent0, "pos_hab", tuple(float(v) for v in st.position)
                    )

                def get_sensor_observations(self):
                    self.calls += 1
                    if self.drop_second and self.calls >= 3:
                        self.obs.pop("depth_right", None)
                    return super().get_sensor_observations()

            class _StopChat:
                model = "dummy-stop"
                config = LlmClientConfig(provider="opencode", base_url="http://localhost", api_key="k", model="dummy-stop")
                fallback_configs = ()

                def clone_for_session(self):
                    return self

                def complete_turn(self, *_args, **_kw):
                    return AssistantTurn(
                        content="done",
                        tool_calls=(ToolCall("fin", "finish_task", {"target": "chair"}),),
                        usage=TurnUsage(),
                    )

            real_dir = root / "real_runner_bench"
            from embodied_navigation.planning.exploration.habitat_memory_runner import HabitatSubtaskSpec

            class _RunnerHost:
                gt_precomputed = True
                private_gt = {"s1": [object()], "s2": [object()], "g1": [object()], "g2": [object()]}

                def __init__(self, drop_second: bool = False) -> None:
                    self._drop_second = drop_second

                def __enter__(self):
                    return self

                def __exit__(self, *_args) -> None:
                    pass

                def create_session(self, _sid: str):
                    return _RunnerSim(drop_second=self._drop_second)

                def drop_session(self, _sid: str) -> None:
                    pass

            with (
                patch.dict(sys.modules, {"quaternion": _DummyQuatMod()}),
                patch.object(HabitatAgentRunner, "_eval_gt_proximity", return_value=(0.2, 0.2, True, None, {})),
                patch.object(
                    official,
                    "official_subtask_to_private_gt",
                    return_value={"g1": [object()], "g2": [object()], "chair": [object()], "bed": [object()]},
                ),
                patch.object(
                    official,
                    "SharedHabitatSceneHost",
                    lambda **_kw: _RunnerHost(drop_second=True),
                ),
            ):
                runner_real = HabitatAgentRunner(
                    scene_dataset_config=str(scene_root / "hm3d.scene_dataset_config.json"),
                    scene_id="hm3d/val/00800-a/a.basis.glb",
                    chat_client=_StopChat(),
                    output_dir=real_dir,
                    vision_client=_TrackingVisionClient(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    surround_mode="separate4",
                    memory_carryover=False,
                    reset_occupancy_per_subtask=False,
                    pre_stop_sensor_gate=False,
                    strict_ingest_parity=True,
                )
                reset_calls: list[dict[str, Any]] = []
                orig_reset = HabitatWorldDaemon.reset_world

                def _spy_reset(d_self, **kw):
                    reset_calls.append({"had_occ_before": bool(d_self.occ_grid._grids), **kw})
                    res = orig_reset(d_self, **kw)
                    reset_calls[-1]["occ_after"] = dict(d_self.occ_grid._grids)
                    return res

                with patch.object(HabitatWorldDaemon, "reset_world", _spy_reset):
                    rep_real = runner_real.run_sequential_episode(
                        [
                            HabitatSubtaskSpec(subtask_id="s1", target_category="chair", instruction="Find chair", stop_radius_m=1.5, max_steps=2),
                            HabitatSubtaskSpec(subtask_id="s2", target_category="bed", instruction="Find bed", stop_radius_m=1.5, max_steps=2),
                        ],
                        private_gt_override={"s1": [object()], "s2": [object()]},
                        start_hab=(0.0, 0.0, 0.0),
                        independent_subtasks=False,
                        shared_scene_host=_RunnerHost(drop_second=False),
                    )
                self.assertEqual(len(reset_calls), 1)
                self.assertTrue(reset_calls[0]["had_occ_before"])
                self.assertFalse(reset_calls[0]["keep_occupancy"])
                self.assertEqual(reset_calls[0]["occ_after"], {})
                self.assertFalse(rep_real["memory_carryover"])
                self.assertFalse(rep_real["occupancy_carryover"])

                # 再通过 run_official_benchmark 驱动真实 HabitatAgentRunner（2 子任务）在第 2 帧损视角触发 StrictIngestParityError
                sum_real_fail = official.run_official_benchmark(
                    [ep_2sub],
                    scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                    scene_root=scene_root,
                    output_dir=root / "real_parity_fail",
                    chat_client=_StopChat(),
                    vision_client=_TrackingVisionClient(),
                    benchmark="objectnav_v2",
                    ingest_views="surround4",
                    strict_ingest_parity=True,
                    pre_stop_sensor_gate=False,
                    max_subtask_turns=2,
                    sim_factory_override=lambda _s: (lambda: _RunnerSim(drop_second=True)),
                    runner_factory_override=lambda **kw: HabitatAgentRunner(**kw),
                )
            self.assertEqual(sum_real_fail["episodes_crashed"], 1)
            self.assertEqual(sum_real_fail["headline_metrics"]["sr_hits"], 0)
            rep_real_fail = replay_run_directory(root / "real_parity_fail")
            real_fail_doc = json.loads((root / "real_parity_fail" / "episodes" / "00800" / "ep_2sub.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(real_fail_doc["observed_ingest_view_names"]), ["back", "front", "left", "right"])
            self.assertEqual(real_fail_doc["missing_ingest_view_names"], ["right"])
            self.assertEqual(real_fail_doc["incomplete_surround_frames"], 1)
            for _col, cstats in rep_real_fail["splits"]["all"]["overall"]["columns"].items():
                self.assertEqual(cstats["sr_hits"], 0)
                self.assertEqual(cstats["osr_hits"], 0)
                self.assertEqual(cstats["spl_sum"], 0.0)

            # 恢复 report 原样后仅篡改 manifest.arm_signature -> reconciliation 标为 stale
            ep_file.write_text(orig_bytes, encoding="utf-8")
            man_path = bench_dir / "manifest.json"
            man_doc = json.loads(man_path.read_text(encoding="utf-8"))
            man_doc["arm_signature"]["memory_backend"] = "tree_graph"
            man_path.write_text(json.dumps(man_doc), encoding="utf-8")
            rep_arm_stale = replay_run_directory(bench_dir)
            self.assertEqual(rep_arm_stale["denominator_reconciliation"]["subtask_receipts"][0]["status"], "stale")

            # 多子图违规整集清零与普通崩溃阳性对照（含仅子任务内 termination_reason 违规、skipped_reason 与 task_finished 共存）
            off_mix_dir = root / "off_mix"
            (off_mix_dir / "episodes" / "00800" / "ep_viol").mkdir(parents=True)
            (off_mix_dir / "episodes" / "00800" / "ep_sub_viol").mkdir(parents=True)
            (off_mix_dir / "episodes" / "00855" / "ep_crash_pos").mkdir(parents=True)
            (off_mix_dir / "episodes" / "00800" / "ep_viol" / "habitat_eval_report.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "benchmark": "objectnav_v2",
                        "scene_id": "00800-a",
                        "episode_id": "ep_viol",
                        "error": "ingest_parity_violation:missing_right",
                        "subtasks": [
                            {"subtask_id": "s1", "valid_gt": True, "skipped_reason": "unreachable_from_start", "sr": 0.0},
                            {"subtask_id": "s2", "valid_gt": True, "termination_reason": "task_finished", "sr": 1.0, "osr": 1.0, "spl": 0.9},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (off_mix_dir / "episodes" / "00800" / "ep_sub_viol" / "habitat_eval_report.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "benchmark": "objectnav_v2",
                        "scene_id": "00800-a",
                        "episode_id": "ep_sub_viol",
                        "subtasks": [
                            {"subtask_id": "s1", "valid_gt": True, "termination_reason": "task_finished", "sr": 1.0, "osr": 1.0, "spl": 0.9},
                            {"subtask_id": "s2", "valid_gt": True, "termination_reason": "ingest_parity_violation:missing_left", "sr": 0.0},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (off_mix_dir / "episodes" / "00855" / "ep_crash_pos" / "habitat_eval_report.json").write_text(
                json.dumps(
                    {
                        "status": "error",
                        "benchmark": "objectnav_v2",
                        "scene_id": "00855-b",
                        "episode_id": "ep_crash_pos",
                        "error": "RuntimeError: EGL_BAD_ALLOC",
                        "subtasks": [
                            {
                                "subtask_id": "s1",
                                "valid_gt": True,
                                "termination_reason": "verified_object_proximity",
                                "sr": 1.0,
                                "first_stop_sr": 1.0,
                                "osr": 1.0,
                                "spl": 0.8,
                                "optimal_geodesic_m": 2.0,
                                "traveled_m": 2.5,
                                "end_gt_geo_m": 0.2,
                                "end_gt_euc_m": 0.5,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rep_mix = replay_run_directory(off_mix_dir)
            viol_overall = rep_mix["splits"]["dev_5scenes"]["overall"]
            self.assertEqual(viol_overall["n_total"], 4)
            self.assertEqual(viol_overall["n_crashed"], 4)
            self.assertEqual(viol_overall["n_included"], 0)
            for _col, viol_cols in viol_overall["columns"].items():
                self.assertEqual(viol_cols["sr_hits"], 0)
                self.assertEqual(viol_cols["osr_hits"], 0)
                self.assertEqual(viol_cols["spl_sum"], 0.0)
            pos_overall = rep_mix["splits"]["unseen"]["overall"]
            pos_cols = pos_overall["columns"]["vp_geo_0_25m"]
            self.assertEqual(pos_overall["n_included"], 1)
            self.assertEqual(pos_cols["sr_hits"], 1)
            self.assertEqual(pos_cols["osr_hits"], 1)
            self.assertGreater(pos_cols["spl_sum"], 0.0)

            # run_contrastive_vision 在损坏/全零冻结 PNG、全零与全 NaN 浮点实时深度、以及字符串深度与缺 RGB 下均不得改写状态
            d_cv = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_cv",
                vision_client=_TrackingVisionClient(),
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_cv.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            Path(d_cv.current_depth_path).write_bytes(b"corrupt")  # type: ignore[arg-type]
            req_b4_str = d_cv._vision_request
            seq_b4_str = d_cv.memory._next_step_seq
            saved_depth_cv = d_cv.sim.obs["depth_sensor"]
            for bad_live_d in (
                np.full((64, 64), "2.0"),
                np.zeros((64, 64), dtype=np.float32),
                np.full((64, 64), np.nan, dtype=np.float32),
            ):
                d_cv.sim.obs["depth_sensor"] = bad_live_d
                d_cv.run_contrastive_vision(["table"], active_target="table")
                self.assertEqual(d_cv._active_target, "chair")
                self.assertEqual(d_cv._vision_request, req_b4_str)
                self.assertEqual(d_cv.memory._next_step_seq, seq_b4_str)
            # 若仅冻结 PNG 被写为全零而实时深度亦为全零，同样不得改写状态
            from embodied_navigation.localization_mapping.semantic_mapping import save_depth_16bit_png

            save_depth_16bit_png(Path(d_cv.current_depth_path), np.zeros((64, 64), dtype=np.float32), scale_m_per_unit=0.001)  # type: ignore[arg-type]
            d_cv.sim.obs["depth_sensor"] = np.zeros((64, 64), dtype=np.float32)
            d_cv.run_contrastive_vision(["table"], active_target="table")
            self.assertEqual(d_cv._active_target, "chair")
            self.assertEqual(d_cv._vision_request, req_b4_str)
            self.assertEqual(d_cv.memory._next_step_seq, seq_b4_str)
            d_cv.sim.obs["depth_sensor"] = saved_depth_cv
            d_cv.sim.obs.pop("color_sensor", None)
            req_b4 = d_cv._vision_request
            seq_b4 = d_cv.memory._next_step_seq
            d_cv.run_contrastive_vision(["table"], active_target="table")
            self.assertEqual(d_cv._active_target, "chair")
            self.assertEqual(d_cv._vision_request, req_b4)
            self.assertEqual(d_cv.memory._next_step_seq, seq_b4)

            # 跨子图 memory_carryover=False 时 preserve_ingest_telemetry=True 清理占据图与运动索引且保留视角遥测
            daemon.motion_index.append(daemon.motion_index[-1] if daemon.motion_index else (0, [0.0, 0.0, 0.0], 0.0))  # type: ignore[arg-type]
            daemon.reset_world(keep_memory=False, keep_occupancy=False, preserve_ingest_telemetry=True)
            self.assertEqual(daemon.observed_ingest_view_names, {"front", "right", "back", "left"})
            self.assertEqual(daemon.occ_grid._grids, {})
            self.assertEqual(daemon.motion_index, [])
            daemon.reset_world(keep_memory=False)
            self.assertEqual(daemon.observed_ingest_view_names, set())

    def test_stop_gate_camera_yaw_offset_fov_bounds_none_producer_and_observe_landmark_rgbd(self) -> None:
        """验证严格 STOP 门控全边界、相机偏航外参对 swept_clearance 对齐、45° 视场角精确边界及 None producer 序列化。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) 公开写入口 add_or_fuse_object_with_status/add_object(producer=None/"None") 归一化为 "unknown" 且完整 to_dict 往返一致
            mem = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=2.0)
            mem.graph.add_keyframe("kf_1", _se3_zup((0.0, 0.0, 0.0), 0.0))
            node, st_none = mem.add_or_fuse_object_with_status(
                label="chair", keyframe_id="kf_1", local_xyz=[0.5, 0.0, 0.0], producer=None  # type: ignore[arg-type]
            )
            self.assertEqual(st_none, "created")
            self.assertEqual(node.producer, "unknown")
            self.assertEqual(mem._object_meta[node.object_id].producer, "unknown")
            node_str_none = mem.add_object("obj_sn", "lamp", "kf_1", [0.4, 0.0, 0.0], producer="None")
            self.assertEqual(node_str_none.producer, "unknown")
            full_dict = mem.to_dict()
            mem_rt = HierarchicalMemoryStore.from_dict(full_dict)
            self.assertEqual(mem_rt.to_dict(), full_dict)
            ver_none_prod = mem_rt.verify_stop_claim(
                [0.0, 0.0, 0.0],
                target_label="chair",
                stop_radius_m=2.0,
                require_current_keyframe_id="kf_1",
                excluded_producers=(),
            )
            self.assertFalse(ver_none_prod.allowed)

            # 旧档案直接带 null/""/"NoNe" 反序列化：KeyframeSceneGraph.from_dict / to_dict 必须归一化为 "unknown"
            legacy_sg_dict = mem_rt.graph.to_dict()
            for idx_r, p_val in enumerate((None, "", "NoNe")):
                legacy_sg_dict["objects"].append(
                    {
                        "object_id": f"legacy_bad_{idx_r}",
                        "label": "vase",
                        "anchor_keyframe_id": "kf_1",
                        "local_center_xyz": [0.3, 0.0, 0.0],
                        "local_extent_xyz": [0.2, 0.2, 0.2],
                        "world_center_xyz": [0.3, 0.0, 0.0],
                        "confidence": 0.9,
                        "producer": p_val,
                    }
                )
            sg_loaded = KeyframeSceneGraph.from_dict(legacy_sg_dict)
            for idx_r in range(3):
                oid_l = f"legacy_bad_{idx_r}"
                self.assertEqual(sg_loaded.objects[oid_l].producer, "unknown")
            sg_reexported = sg_loaded.to_dict()
            by_oid = {row["object_id"]: row for row in sg_reexported["objects"]}
            for idx_r in range(3):
                self.assertEqual(by_oid[f"legacy_bad_{idx_r}"]["producer"], "unknown")
            mem_legacy_store = HierarchicalMemoryStore(sg_loaded, default_stop_radius_m=2.0)
            self.assertFalse(
                mem_legacy_store.verify_stop_claim(
                    [0.0, 0.0, 0.0],
                    target_label="vase",
                    stop_radius_m=2.0,
                    require_current_keyframe_id="kf_1",
                    excluded_producers=("unknown",),
                ).allowed
            )

            # 2) exact ±45° 视场角边界检验（90° HFOV, 64x64: ±45° 内有效，超过 ±45° 返回 None）
            depth_90 = np.full((64, 64), 2.0, dtype=np.float32)
            bp_in = backproject_bearing_depth_to_body_xyz(depth_90, 44.0, hfov_deg=90.0)
            bp_edge_neg = backproject_bearing_depth_to_body_xyz(depth_90, -45.0, hfov_deg=90.0)
            bp_edge_pos = backproject_bearing_depth_to_body_xyz(depth_90, 45.0, hfov_deg=90.0)
            bp_out_pos = backproject_bearing_depth_to_body_xyz(depth_90, 45.1, hfov_deg=90.0)
            bp_out_neg = backproject_bearing_depth_to_body_xyz(depth_90, -45.1, hfov_deg=90.0)
            self.assertIsNotNone(bp_in)
            self.assertIsNotNone(bp_edge_neg)
            self.assertIsNotNone(bp_edge_pos)
            self.assertIsNone(bp_out_pos)
            self.assertIsNone(bp_out_neg)
            self.assertAlmostEqual(math.degrees(math.atan2(bp_in[0][1], bp_in[0][0])), 44.0, delta=2.5)  # type: ignore[index]
            self.assertAlmostEqual(math.degrees(math.atan2(bp_edge_neg[0][1], bp_edge_neg[0][0])), -45.0, delta=2.5)  # type: ignore[index]

            # 3) 相机相对机身存在 +30° 水平偏航时，aligned_live 分支传给 swept_clearance 的世界航向必须等于机身+世界视角方向
            sim = _SurroundDummySim(use_sensor_states=True)
            # 覆盖前视传感器为相对机身向左偏航 +30°（Habitat +Y）
            sim.agents[0].get_state = lambda: _AgentStateObj(  # type: ignore[method-assign]
                (0.0, 0.0, 0.0),
                _hab_yaw_quat(0.0),
                sensor_states={
                    "depth_sensor": _DummyCamState((0.0, 0.88, 0.0), _hab_yaw_quat(math.radians(30.0)))
                },
            )
            sim.obs["depth_sensor"] = np.full((64, 64), 2.0, dtype=np.float32)
            daemon = HabitatWorldDaemon(
                sim=sim, output_dir=root / "d_camyaw", vision_client=None, memory_backend="legacy", ingest_views="front"
            )
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            from embodied_navigation.perception.vision_tools import GroundedDetection

            m_center = np.zeros((64, 64), dtype=bool)
            m_center[28:36, 28:36] = True
            det_c = GroundedDetection(
                det_id="dc", label="chair", score=0.95, box_xyxy=(28.0, 28.0, 36.0, 36.0),
                local_xyz=(1.7, 1.0, 0.0), extent_xyz_m=(0.4, 0.4, 0.4),
                surface_distance_m=2.0, planar_depth_m=2.0, bearing_deg=0.0,
                valid_pixels=int(m_center.sum()), backend="sam3", mask=m_center,
            )
            daemon.current_detections = [det_c]
            daemon.memory.add_or_fuse_object_with_status(
                label="chair", keyframe_id=daemon.current_kf_id or "", local_xyz=[1.7, 1.0, 0.0], producer="sam3"
            )
            recorded_headings: list[float] = []
            orig_swept = daemon.occ_grid.swept_clearance

            def _capture_swept(pos, hdg_rad, *a, **kw):
                recorded_headings.append(float(hdg_rad))
                return orig_swept(pos, hdg_rad, *a, **kw)

            verifier = ObjectNavFinishVerifier(
                daemon=daemon, target_category="chair", stop_radius_m=5.0,
                max_surface_distance_m=1.2, min_forward_clearance_m=0.0, pre_stop_sensor_gate=False,
            )
            with patch.object(daemon.occ_grid, "swept_clearance", side_effect=_capture_swept):
                res_yaw = verifier(ToolCall("s_yaw", "finish_task", {"target": "chair"}))
            self.assertFalse(res_yaw.allowed)
            self.assertEqual(res_yaw.reason, "target_surface_too_far")
            self.assertAlmostEqual(float(res_yaw.metadata["bearing_deg"]), 30.0, delta=3.0)
            self.assertEqual(len(recorded_headings), 1)
            # yaw_hab=0 对应 Z-up 机身航向 +90°，相机左偏 +30° 对应世界方向 +120°
            self.assertAlmostEqual(math.degrees(recorded_headings[0]), 120.0, delta=3.0)

            # 4) 无当前检测、尺寸不符 mask/PNG、损坏冻结 PNG、以及 limit bypass 对缺帧/缺检测的不放行验证
            # 尺寸不符分割 mask (32x32 vs 64x64 深度) 必须拒绝测量，绝不回退 box_xyxy
            bad_mask_det = GroundedDetection(
                det_id="bm", label="chair", score=0.95, box_xyxy=(28.0, 28.0, 36.0, 36.0),
                local_xyz=(1.7, 1.0, 0.0), extent_xyz_m=(0.4, 0.4, 0.4),
                surface_distance_m=2.0, planar_depth_m=2.0, bearing_deg=0.0,
                valid_pixels=64, backend="sam3", mask=np.ones((32, 32), dtype=bool),
            )
            daemon.current_detections = [bad_mask_det]
            res_bad_mask = verifier(ToolCall("s_bm", "finish_task", {"target": "chair"}))
            self.assertFalse(res_bad_mask.allowed)
            self.assertEqual(res_bad_mask.reason, "unmeasurable_surface_distance_for_gate")

            daemon.current_detections = []
            res_nodet = verifier(ToolCall("s_nd", "finish_task", {"target": "chair"}))
            self.assertFalse(res_nodet.allowed)
            self.assertEqual(res_nodet.reason, "missing_current_detection_for_surface_gate")

            # 官方 standard 配置（max_surface_distance_m=None, pre_stop_sensor_gate=True）：
            # 清空 current_detections、错位 mask 或布尔/字符串深度均必须拒停（allowed=False），补回有效检测与实数深度后才允许 STOP
            ver_standard = ObjectNavFinishVerifier(
                daemon=daemon, target_category="chair", stop_radius_m=5.0,
                max_surface_distance_m=None, min_forward_clearance_m=0.0, pre_stop_sensor_gate=True,
            )
            res_std_nd = ver_standard(ToolCall("s_std_nd", "finish_task", {"target": "chair"}))
            self.assertFalse(res_std_nd.allowed)
            self.assertEqual(res_std_nd.reason, "missing_current_detection_for_surface_gate")
            daemon.current_detections = [bad_mask_det]
            res_std_bm = ver_standard(ToolCall("s_std_bm", "finish_task", {"target": "chair"}))
            self.assertFalse(res_std_bm.allowed)
            self.assertEqual(res_std_bm.reason, "unmeasurable_surface_distance_for_gate")
            daemon.current_detections = [det_c]
            saved_std_d = sim.obs["depth_sensor"]
            Path(daemon.current_depth_path).write_bytes(b"corrupt")  # type: ignore[arg-type]
            for bad_d in (np.ones((64, 64), dtype=bool), np.full((64, 64), "2.0")):
                sim.obs["depth_sensor"] = bad_d
                res_std_bad = ver_standard(ToolCall("s_std_badd", "finish_task", {"target": "chair"}))
                self.assertFalse(res_std_bad.allowed)
            sim.obs["depth_sensor"] = saved_std_d
            self.assertTrue(ver_standard(ToolCall("s_std_ok", "finish_task", {"target": "chair"})).allowed)
            daemon.current_detections = []

            # stop_advances_subtask=True, pre_stop_sensor_gate=True, max_pre_stop_rejects=0 下仍不得放行缺检测或无帧 STOP
            ver_strict_cap = ObjectNavFinishVerifier(
                daemon=daemon, target_category="chair", stop_radius_m=5.0,
                max_surface_distance_m=1.2, min_forward_clearance_m=0.0,
                stop_advances_subtask=True, pre_stop_sensor_gate=True, max_pre_stop_rejects=0,
            )
            self.assertFalse(ver_strict_cap(ToolCall("s_cap_nd", "finish_task", {"target": "chair"})).allowed)

            # 尺寸不符可解码 16-bit PNG (32x32 vs obs_meta 64x64) 必须拒绝
            from embodied_navigation.localization_mapping.semantic_mapping import save_depth_16bit_png

            daemon.current_detections = [det_c]
            sim.obs.pop("depth_sensor", None)
            save_depth_16bit_png(Path(daemon.current_depth_path), np.full((32, 32), 2.0, dtype=np.float32), scale_m_per_unit=0.001)  # type: ignore[arg-type]
            res_wrong_dim_png = verifier(ToolCall("s_wd", "finish_task", {"target": "chair"}))
            self.assertFalse(res_wrong_dim_png.allowed)
            self.assertEqual(res_wrong_dim_png.reason, "corrupt_frozen_depth_for_surface_gate")

            Path(daemon.current_depth_path).write_bytes(b"bad_png")  # type: ignore[arg-type]
            res_bad_png = verifier(ToolCall("s_bp", "finish_task", {"target": "chair"}))
            self.assertFalse(res_bad_png.allowed)
            self.assertEqual(res_bad_png.reason, "corrupt_frozen_depth_for_surface_gate")

            daemon.current_kf_id = None
            daemon.vision_has_seg = False
            self.assertFalse(ver_strict_cap(ToolCall("s_cap_nk", "finish_task", {"target": "chair"})).allowed)
            res_nokf = verifier(ToolCall("s_nk", "finish_task", {"target": "chair"}))
            self.assertFalse(res_nokf.allowed)
            self.assertEqual(res_nokf.reason, "missing_current_keyframe")

            # 5) handle_observe_landmark：pose_aligned=True 时移除实时 RGB 并换掉深度仍用该帧冻结深度；切帧时清理旧检测并写新账本帧
            sim2 = _SurroundDummySim(use_sensor_states=True)
            sim2.obs["depth_sensor"] = np.full((64, 64), 2.0, dtype=np.float32)
            d_lm = HabitatWorldDaemon(
                sim=sim2, output_dir=root / "d_lm", vision_client=None, memory_backend="tree_graph", ingest_views="front"
            )
            d_lm.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            kf_init = d_lm.current_kf_id
            lm_ctx = _ToolContext(
                daemon=d_lm,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d_lm",
                frames_dir=root / "d_lm" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            # 同位姿移除实时 RGB 并篡改实时深度为 5.0 m -> 必须回读 kf_init 冻结深度 2.0 m（绝不把 5.0 m 写到 kf_init）
            saved_rgb = sim2.obs.pop("color_sensor")
            sim2.obs["depth_sensor"] = np.full((64, 64), 5.0, dtype=np.float32)
            r_reuse_frozen = handle_observe_landmark(lm_ctx, ToolCall("lm_rf", "observe_landmark", {"label": "stool", "bearing_deg": 0.0}))
            self.assertTrue(r_reuse_frozen.payload["grounded"])
            self.assertEqual(d_lm.current_kf_id, kf_init)
            self.assertAlmostEqual(float(r_reuse_frozen.payload["planar_depth_m"]), 2.0, delta=0.1)

            # 同位姿且实时深度保持 2.0 m 不变、仅更换实时 RGB 图像并预置有效消歧 -> 必须写入新帧、落盘新 RGB/depth/T_submap_obs/链接并失效旧消歧
            from PIL import Image as _PilImage

            d_lm.current_detections = [det_c]
            d_lm.latest_disambiguated_ok = True
            d_lm.latest_disambiguated_kf = kf_init
            d_lm.latest_disambiguated_target = "chair"
            distinct_rgb = np.full((64, 64, 3), (200, 15, 35), dtype=np.uint8)
            sim2.obs["color_sensor"] = distinct_rgb
            sim2.obs["depth_sensor"] = np.full((64, 64), 2.0, dtype=np.float32)
            r_new_rgb = handle_observe_landmark(lm_ctx, ToolCall("lm_nrgb", "observe_landmark", {"label": "cabinet", "bearing_deg": 0.0}))
            self.assertTrue(r_new_rgb.payload["grounded"])
            kf_rgb_changed = d_lm.current_kf_id
            self.assertIsNotNone(kf_rgb_changed)
            self.assertNotEqual(kf_rgb_changed, kf_init)
            self.assertEqual(d_lm.current_detections, [])
            self.assertFalse(d_lm.latest_disambiguated_ok)
            obs_rgb_changed = d_lm.causal_ledger.get_observation(kf_rgb_changed or "")
            self.assertIsNotNone(obs_rgb_changed)
            with _PilImage.open(obs_rgb_changed.rgb_ref) as im_chk:  # type: ignore[union-attr]
                np.testing.assert_array_equal(np.asarray(im_chk.convert("RGB"), dtype=np.uint8), distinct_rgb)
            np.testing.assert_allclose(obs_rgb_changed.T_submap_obs, d_lm.memory.graph.keyframe_poses[kf_init or ""], atol=1e-6)  # type: ignore[union-attr]
            self.assertTrue(
                any(
                    lk.observation_id == kf_rgb_changed
                    and lk.label == "cabinet"
                    and abs(float(lk.local_center_xyz[0]) - 2.0) < 0.2
                    for lk in d_lm.causal_ledger._instance_links.values()
                )
            )
            saved_rgb = distinct_rgb

            # 旋转后缺少实时 RGB 或畸形深度必须拒绝，补齐匹配实时 RGB-D 后新建账本帧并清理旧检测
            d_lm.current_detections = [det_c]
            sim2.agents[0].yaw_hab_rad = math.pi / 2.0
            sim2.obs.pop("color_sensor")
            r_no_rgb = handle_observe_landmark(lm_ctx, ToolCall("lm_no_rgb", "observe_landmark", {"label": "bench", "bearing_deg": 0.0}))
            self.assertFalse(r_no_rgb.payload["grounded"])
            self.assertEqual(d_lm.current_kf_id, kf_rgb_changed)

            sim2.obs["color_sensor"] = saved_rgb
            sim2.obs["depth_sensor"] = np.ones((64, 64, 2), dtype=np.float32)
            r_bad_d = handle_observe_landmark(lm_ctx, ToolCall("lm_bad_d", "observe_landmark", {"label": "bench", "bearing_deg": 0.0}))
            self.assertFalse(r_bad_d.payload["grounded"])
            self.assertEqual(d_lm.current_kf_id, kf_rgb_changed)

            sim2.obs["depth_sensor"] = np.full((64, 64), 2.0, dtype=np.float32)
            r_ok_lm = handle_observe_landmark(lm_ctx, ToolCall("lm_ok", "observe_landmark", {"label": "bench", "bearing_deg": 0.0}))
            self.assertTrue(r_ok_lm.payload["grounded"])
            new_kf_id = d_lm.current_kf_id
            self.assertIsNotNone(new_kf_id)
            self.assertNotEqual(new_kf_id, kf_rgb_changed)
            self.assertEqual(d_lm.current_detections, [])
            new_obs_lm = d_lm.causal_ledger.get_observation(new_kf_id or "")
            self.assertIsNotNone(new_obs_lm)
            self.assertEqual((new_obs_lm.metadata["height"], new_obs_lm.metadata["width"]), (64, 64))  # type: ignore[union-attr]
            self.assertTrue(any(lk.observation_id == new_kf_id and lk.label == "bench" for lk in d_lm.causal_ledger._instance_links.values()))
            # 同位姿同 RGB-D 对照：再次调用 observe_landmark 必须复用当前帧 new_kf_id
            r_same_rgbd = handle_observe_landmark(lm_ctx, ToolCall("lm_same", "observe_landmark", {"label": "lamp", "bearing_deg": 0.0}))
            self.assertTrue(r_same_rgbd.payload["grounded"])
            self.assertEqual(d_lm.current_kf_id, new_kf_id)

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

            # 同帧双同级目标（floor lamp 0.99 实例 + 未验证归属的 desk lamp 0.10 发现）查 lamp 时，绝不错拼 box_px 到 floor lamp 并保留独立发现
            d5_same_tier = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d5_same_tier",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d5_same_tier.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="lamp")
            kf_st = d5_same_tier.current_kf_id or ""
            assert d5_same_tier.causal_ledger is not None
            obs_st = d5_same_tier.causal_ledger.get_observation(kf_st)
            assert obs_st is not None
            ns_fl = d5_same_tier._next_event_ns(d5_same_tier.memory.allocate_step_seq())
            d5_same_tier.causal_ledger.attach_instance_observation(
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
            ns_dl = d5_same_tier._next_event_ns(d5_same_tier.memory.allocate_step_seq())
            d5_same_tier.causal_ledger.record_deferred_discovery(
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
            d5_same_tier._ledger_mutation_gen += 1
            d5_same_tier.sync_tree_graph_retriever()
            hits_st, _ = d5_same_tier.deferred_scan_keyframes(
                "lamp",
                [{"keyframe_id": kf_st}],
                max_kfs=1,
                as_of_ns=d5_same_tier._last_ledger_ts_ns,
                pose_revision=0,
            )
            self.assertEqual(len(hits_st), 2)
            self.assertEqual(hits_st[0]["label"], "floor lamp")
            self.assertAlmostEqual(float(hits_st[0]["score"]), 0.99, places=6)
            self.assertNotIn("box_px", hits_st[0])
            self.assertEqual(hits_st[1]["label"], "desk lamp")
            self.assertAlmostEqual(float(hits_st[1]["score"]), 0.10, places=6)
            self.assertEqual(hits_st[1].get("box_px"), [10, 20, 30, 40])

            # 14 个高视觉相似度且近距离 lamp 干扰实例会挤占 retrieve(top_k=10)，但 query_world_memory 全池重排仍召回精确 desk lamp，且 emit_deltas 精确截断为 5
            d5_crowd = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d5_crowd",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            kfs_cr: list[str] = []
            for idx_r in range(15):
                d5_crowd.sim.agents[0].pos_hab = (0.0, 0.0, -1.5 * idx_r)
                d5_crowd.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="desk lamp")
                kfs_cr.append(d5_crowd.current_kf_id or "")
            assert d5_crowd.causal_ledger is not None
            for idx_r in range(14):
                obs_r = d5_crowd.causal_ledger.get_observation(kfs_cr[idx_r])
                assert obs_r is not None
                ns_r = d5_crowd._next_event_ns(d5_crowd.memory.allocate_step_seq())
                vec = [1.0, 0.05 * (idx_r + 1), 0.0, 0.0]
                app_k, _ = d5_crowd.causal_ledger.attach_appearance_embedding(
                    kfs_cr[idx_r],
                    obs_r.frame_id,
                    "v1",
                    vec,
                    produced_ns=ns_r,
                    crop_id=f"cr_{idx_r}",
                    source_label="lamp",
                )
                d5_crowd.causal_ledger.attach_instance_observation(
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
            obs_cr_lamp = d5_crowd.causal_ledger.get_observation(kfs_cr[14])
            assert obs_cr_lamp is not None
            ns_cr_lamp = d5_crowd._next_event_ns(d5_crowd.memory.allocate_step_seq())
            app_target_k, _ = d5_crowd.causal_ledger.attach_appearance_embedding(
                kfs_cr[14],
                obs_cr_lamp.frame_id,
                "v1",
                (0.0, 1.0, 0.0, 0.0),
                produced_ns=ns_cr_lamp,
                crop_id="cr_target",
                source_label="desk lamp",
            )
            d5_crowd.causal_ledger.attach_instance_observation(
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
            d5_crowd._ledger_mutation_gen += 1
            d5_crowd.sync_tree_graph_retriever()
            assert d5_crowd.tree_retriever is not None
            q_vec = [1.0, 0.0, 0.0, 0.0]
            ret_narrow = d5_crowd.tree_retriever.retrieve(
                "desk lamp",
                query_visual_vec=q_vec,
                feature_model_ver="v1",
                query_world_xyz=[0.0, 0.0, 0.0],
                top_k=10,
                emit_deltas=False,
            )
            self.assertFalse(any(c.label == "desk lamp" for c in ret_narrow.candidates))
            q_cr = d5_crowd.query_world_memory(
                "desk lamp",
                query_embedding=q_vec,
                robot_xyz=[0.0, 0.0, 0.0],
                top_k_keyframes=5,
            )
            self.assertEqual(q_cr["top_keyframes"][0]["keyframe_id"], kfs_cr[14])
            self.assertEqual(q_cr["top_objects"][0]["label"], "desk lamp")
            self.assertLessEqual(int(q_cr["emitted_deltas_count"]), 12)
            ret_cr = d5_crowd.tree_retriever.retrieve(
                "desk lamp",
                query_visual_vec=q_vec,
                feature_model_ver="v1",
                query_world_xyz=[0.0, 0.0, 0.0],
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
                        return {
                            "status": "ok",
                            "observed_ingest_view_names": ["front"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                            "subtasks": [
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
                                },
                                {
                                    "subtask_id": subtasks[1].subtask_id,
                                    "valid_gt": False,
                                    "skipped_reason": "missing_gt",
                                    "stop_called": False,
                                },
                            ],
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

                # 直接调用 summarize_official_benchmark_records([good, bad]) 遇未 STOP 零分行 optimal_geodesic_m=10**400 必隔离坏集且不崩溃
                bad_ovf_only = copy.deepcopy(bad_base)
                bad_ovf_only["subtasks"][0]["optimal_geodesic_m"] = 10**400
                dir_sum = official.summarize_official_benchmark_records(
                    [good_rec_doc, bad_ovf_only],
                    benchmark="objectnav_v2",
                    total_target_episodes=2,
                )
                self.assertEqual(dir_sum["episodes_completed_ok"], 1)
                self.assertEqual(dir_sum["episodes_corrupt"], 1)
                self.assertEqual(dir_sum["headline_metrics"]["n_included_ok"], 1)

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
                for del_key in ("status", "total_traveled_m"):
                    mut_persisted = copy.deepcopy(orig_unreach_doc)
                    mut_persisted.pop(del_key, None)
                    art_unreach.write_text(json.dumps(mut_persisted), encoding="utf-8")
                    rep_del = replay_run_directory(unreach_dir)
                    if del_key == "status":
                        self.assertTrue(rep_del["denominator_reconciliation"]["reports_corrupt"])
                    else:
                        self.assertEqual(rep_del["splits"]["all"]["overall"]["n_crashed"], 1)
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
