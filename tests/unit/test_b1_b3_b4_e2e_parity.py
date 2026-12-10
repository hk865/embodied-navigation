"""B1 + B3 + B4 端到端流水线、严格摄入对齐与双底图回撤单元测试。"""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
from embodied_navigation.agent.runtime import (
    AssistantTurn,
    StrictIngestParityError,
    ToolCall,
    TurnUsage,
)
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    backproject_bearing_depth_to_body_xyz,
    build_agent_tools,
    replay_run_directory,
)
from embodied_navigation.agent.tools.embodied_tools.context import ToolContext
from embodied_navigation.agent.tools.embodied_tools.memory_vision import (
    handle_observe_landmark,
    handle_query_world,
)
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger,
    HierarchicalMemoryStore,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    TreeGraphRetriever,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    StairEdge,
    KeyframeSceneGraph,
)
from embodied_navigation.perception.vision_tools import VisionDetection

from b1_b3_b4_test_fixtures import (
    _AgentStateObj,
    _DummyCamState,
    _QuatObj,
    _SurroundDummySim,
    _TrackingVisionClient,
    _hab_yaw_quat,
    _se3_zup,
)


class TestB1B3B4E2EParity(unittest.TestCase):
    """B1 + B3 + B4 端到端流水线、严格摄入对齐与双底图回撤单元测试。"""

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
            req_before = d_bad.vision_request
            with self.assertRaises(StrictIngestParityError):
                d_bad.ingest_sensor_frame(force_keyframe=True, active_target="sofa")
            self.assertEqual(d_bad.active_target, "chair")
            self.assertEqual(d_bad.vision_request, req_before)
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
            lm_ctx_rot = ToolContext(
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
            t1 = daemon.events.ledger_ns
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
            t_pf0 = d_pub_first.events.ledger_ns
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
            ctx = ToolContext(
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
                t_latest = int(daemon.events.ledger_ns)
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
            daemon.events.ledger_ns = max(int(daemon.events.ledger_ns), int(disc_kf3[0].learned_ns) + 50)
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
                        goals=(),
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
                        goals=(),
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
            f2sub = dir_2sub / "episodes" / "00800" / "ep_2sub.json"
            doc2sub = json.loads(f2sub.read_text(encoding="utf-8"))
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
            self.assertEqual(calls_2sub[0], 2)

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

                def __init__(self):
                    self.usages = []

                def clone_for_session(self):
                    return self

                def complete_turn(self, *_args, **_kw):
                    n = len(self.usages) + 1
                    usage = TurnUsage(prompt_tokens=101 * n, completion_tokens=7 * n, reasoning_tokens=n, cached_tokens=23 * n)
                    self.usages.append(usage)
                    return AssistantTurn(
                        content="done",
                        tool_calls=(ToolCall("fin", "finish_task", {"target": "chair"}),),
                        usage=usage,
                    )

            real_dir = root / "real_runner_bench"
            from embodied_navigation.planning.exploration.habitat import HabitatSubtaskSpec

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
                metered_chat = _StopChat()
                runner_real = HabitatAgentRunner(
                    scene_dataset_config=str(scene_root / "hm3d.scene_dataset_config.json"),
                    scene_id="hm3d/val/00800-a/a.basis.glb",
                    chat_client=metered_chat,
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
                self.assertFalse(rep_real["memory_carryover"])
                self.assertFalse(rep_real["occupancy_carryover"])
                # 两次冷启动各执行两轮，上报量必须精确等于四个网关响应的总和。
                self.assertEqual(len(metered_chat.usages), 4)
                for field in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens"):
                    self.assertEqual(
                        rep_real["runtime_metrics"]["total_" + field],
                        sum(getattr(usage, field) for usage in metered_chat.usages),
                    )
                self.assertEqual(rep_real["runtime_metrics"]["effective_turns"], 4)
                self.assertEqual(rep_real["runtime_metrics"]["cache_hit_rate"], round(23 / 101, 4))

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

            # run_contrastive_vision 在损坏冻结 PNG、缺实时 RGB、以及实时非实数字符串 (64,64) 深度下均不得改写状态
            d_cv = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d_cv",
                vision_client=_TrackingVisionClient(),
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d_cv.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            Path(d_cv.current_depth_path).write_bytes(b"corrupt")  # type: ignore[arg-type]
            req_b4_str = d_cv.vision_request
            seq_b4_str = d_cv.memory._next_step_seq
            saved_depth_cv = d_cv.sim.obs["depth_sensor"]
            d_cv.sim.obs["depth_sensor"] = np.full((64, 64), "2.0")
            d_cv.run_contrastive_vision(["table"], active_target="table")
            self.assertEqual(d_cv.active_target, "chair")
            self.assertEqual(d_cv.vision_request, req_b4_str)
            self.assertEqual(d_cv.memory._next_step_seq, seq_b4_str)
            d_cv.sim.obs["depth_sensor"] = saved_depth_cv
            d_cv.sim.obs.pop("color_sensor", None)
            req_b4 = d_cv.vision_request
            seq_b4 = d_cv.memory._next_step_seq
            d_cv.run_contrastive_vision(["table"], active_target="table")
            self.assertEqual(d_cv.active_target, "chair")
            self.assertEqual(d_cv.vision_request, req_b4)
            self.assertEqual(d_cv.memory._next_step_seq, seq_b4)

            # 跨子图 memory_carryover=False 时 preserve_ingest_telemetry=True 清理占据图与运动索引且保留视角遥测
            daemon.motion_index.append(daemon.motion_index[-1] if daemon.motion_index else (0, [0.0, 0.0, 0.0], 0.0))  # type: ignore[arg-type]
            daemon.reset_world(keep_memory=False, keep_occupancy=False, preserve_ingest_telemetry=True)
            self.assertEqual(daemon.observed_ingest_view_names, {"front", "right", "back", "left"})
            self.assertEqual(daemon.occ_grid._grids, {})
            self.assertEqual(daemon.motion_index, [])
            daemon.reset_world(keep_memory=False)
            self.assertEqual(daemon.observed_ingest_view_names, set())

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
            # 在无新观测、缓存完全干净情况下修改楼梯后直接调用正式实时入口 query_world_memory()：
            # 必须自动检测到拓扑变更并分配新发布时间（> t_snap），且再次回放 t_snap 绝不读到 stair_v2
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
            q_live_after_topo = daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0])
            self.assertGreater(int(q_live_after_topo["as_of_ns"]), t_snap)
            self.assertEqual(daemon.query_world_memory("chair", robot_xyz=[0.0, 0.0, 0.0], as_of_ns=t_snap), q_hist_t_snap)
            iso_old, _ = daemon.memory_views.isolated_prefix_retriever(t_snap, 0)
            self.assertIsNotNone(iso_old.graph._edge_at("topo_skel:stair_stair_iso", t_snap, 0))
            self.assertNotIn("topo_skel:stair_stair_v2", iso_old.graph._edge_history)
            self.assertFalse(
                any(
                    e.edge_id == "topo_skel:stair_stair_v2"
                    for e in iso_old.graph.outgoing_edges("floor:floor_0", as_of_ns=t_snap, pose_revision=0)
                )
            )
            iso_new, _ = daemon.memory_views.isolated_prefix_retriever(int(q_live_after_topo["as_of_ns"]), 0)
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
            iso_after_lu, _ = daemon.memory_views.isolated_prefix_retriever(int(q_after_topo_lu["as_of_ns"]), 1)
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
                as_of_ns=int(daemon.events.ledger_ns),
                pose_revision=1,
            )
            snap_before_err = daemon.tree_retriever.graph._nodes[target_geom_nid].snapshots[-1].p_submap.copy()  # type: ignore[union-attr]
            vox_before_err = daemon.tree_retriever.voxel_index._resolve_entity_state(target_geom_nid).p_submap.copy()  # type: ignore[union-attr]
            # 1) 不重聚（_hybrid_dirty=False）时存在两个候选，匹配数量 len(matches)==2 -> ambiguous ValueError
            daemon.memory_views._hybrid_dirty = False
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
            daemon.memory_views._hybrid_dirty = True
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
            # 清空 current_detections 或错位 mask 仍必须拒停，补回有效检测后才允许 STOP
            ver_standard = ObjectNavFinishVerifier(
                daemon=daemon, target_category="chair", stop_radius_m=5.0,
                max_surface_distance_m=None, min_forward_clearance_m=0.0, pre_stop_sensor_gate=True,
            )
            self.assertEqual(ver_standard(ToolCall("s_std_nd", "finish_task", {"target": "chair"})).reason, "missing_current_detection_for_surface_gate")
            daemon.current_detections = [bad_mask_det]
            self.assertEqual(ver_standard(ToolCall("s_std_bm", "finish_task", {"target": "chair"})).reason, "unmeasurable_surface_distance_for_gate")
            daemon.current_detections = [det_c]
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
            lm_ctx = ToolContext(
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
            self.assertNotEqual(new_kf_id, kf_init)
            self.assertEqual(d_lm.current_detections, [])
            new_obs_lm = d_lm.causal_ledger.get_observation(new_kf_id or "")
            self.assertIsNotNone(new_obs_lm)
            self.assertEqual((new_obs_lm.metadata["height"], new_obs_lm.metadata["width"]), (64, 64))  # type: ignore[union-attr]
            self.assertTrue(any(lk.observation_id == new_kf_id and lk.label == "bench" for lk in d_lm.causal_ledger._instance_links.values()))

if __name__ == "__main__":
    unittest.main()
