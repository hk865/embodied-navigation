"""B1 + B3 + B4 整合与 2×2 消融流水线纯 CPU 单元测试。"""

from __future__ import annotations

from contextlib import nullcontext
import gzip
import importlib.util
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
from embodied_navigation.agent.prompts import build_vlm_region_summarizer
from embodied_navigation.agent.runtime import AssistantTurn, ToolCall, TurnUsage
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    backproject_pixel_3d,
    build_agent_tools,
    replay_run_directory,
    resolve_ingest_and_surround_modes,
)
from embodied_navigation.agent.tools.embodied_tools.context import _ToolContext
from embodied_navigation.agent.tools.embodied_tools.memory_vision import (
    _VLM_KEYFRAME_WHITELIST,
    _VLM_OBJECT_WHITELIST,
    handle_observe_landmark,
)
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping import (
    EDGE_APPEARANCE_CROSS_VIEW,
    RegionArchiveEntry,
    backproject_depth_16bit_to_points,
    extract_rgbd_surface_voxels,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import DoorwayEdge
from embodied_navigation.perception.vision_tools import VisionDetection


def _hab_yaw_quat(yaw_hab_rad: float) -> tuple[float, float, float, float]:
    """构造绕 Habitat +Y 轴旋转的 (w, x, y, z) 四元数。"""
    half = 0.5 * float(yaw_hab_rad)
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _se3_zup(xyz: tuple[float, float, float], yaw_rad: float = 0.0) -> np.ndarray:
    """构造 Z-up 刚体 SE(3) 变换矩阵。"""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0], mat[0, 1] = c, -s
    mat[1, 0], mat[1, 1] = s, c
    mat[:3, 3] = list(xyz)
    return mat


class _DummyCamState:
    def __init__(self, position: tuple[float, float, float], rotation_wxyz: tuple[float, float, float, float]) -> None:
        self.position = np.asarray(position, dtype=np.float32)
        self.rotation = _QuatObj(*rotation_wxyz)


class _QuatObj:
    def __init__(self, w: float, x: float, y: float, z: float) -> None:
        self.w, self.x, self.y, self.z = float(w), float(x), float(y), float(z)


class _AgentStateObj:
    def __init__(
        self,
        pos: tuple[float, float, float],
        rot_wxyz: tuple[float, float, float, float],
        sensor_states: dict[str, _DummyCamState] | None = None,
    ) -> None:
        self.position = np.asarray(pos, dtype=np.float32)
        self.rotation = _QuatObj(*rot_wxyz)
        if sensor_states is not None:
            self.sensor_states = sensor_states


class _SurroundDummyAgent:
    def __init__(self, *, use_sensor_states: bool = True) -> None:
        self.pos_hab: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.yaw_hab_rad: float = 0.0
        self.use_sensor_states = use_sensor_states

    def get_state(self) -> _AgentStateObj:
        q_agent = _hab_yaw_quat(self.yaw_hab_rad)
        sensor_states: dict[str, _DummyCamState] | None = None
        if self.use_sensor_states:
            cam_pos = (self.pos_hab[0], self.pos_hab[1] + 0.88, self.pos_hab[2])
            sensor_states = {
                "depth_sensor": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad + 0.0)),
                "depth_right": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad - math.pi / 2.0)),
                "depth_back": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad + math.pi)),
                "depth_left": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad + math.pi / 2.0)),
            }
        return _AgentStateObj(self.pos_hab, q_agent, sensor_states=sensor_states)


class _SurroundDummySim:
    """提供四向 64x64 RGB-D 传感器观测的纯 CPU 仿真桩。"""

    def __init__(self, *, use_sensor_states: bool = True) -> None:
        self.agents = [_SurroundDummyAgent(use_sensor_states=use_sensor_states)]
        self.obs: dict[str, np.ndarray] = {}
        for c_key, d_key, fill_rgb, center_depth in (
            ("color_sensor", "depth_sensor", (20, 40, 200), 2.0),
            ("color_right", "depth_right", (200, 30, 30), 1.5),
            ("color_back", "depth_back", (30, 200, 30), 2.5),
            ("color_left", "depth_left", (220, 220, 30), 3.0),
        ):
            rgb = np.zeros((64, 64, 3), dtype=np.uint8)
            rgb[:, :] = fill_rgb
            depth = np.full((64, 64), 4.5, dtype=np.float32)
            # 在画面正中心构造一块目标深度块（u=28..36, v=28..36）
            depth[26:38, 26:38] = float(center_depth)
            self.obs[c_key] = rgb
            self.obs[d_key] = depth

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.obs.items()}


class _TrackingVisionClient:
    """按画面主色调区分不同视角语义与外观特征向量，并统计 embed_image 调用次数。"""

    def __init__(self, *, detect_on_blue: bool = True, detect_on_red: bool = True, detect_on_green: bool = True, detect_on_yellow: bool = True) -> None:
        self.embed_image_calls = 0
        self.segment_calls = 0
        self.detect_flags = {
            "blue": detect_on_blue,
            "red": detect_on_red,
            "green": detect_on_green,
            "yellow": detect_on_yellow,
        }

    def health(self) -> dict[str, object]:
        return {"ok": True, "backend": "sam3", "embed_model": "siglip-b4-test"}

    @staticmethod
    def _load_arr(image: object) -> np.ndarray:
        if isinstance(image, np.ndarray):
            return image
        from PIL import Image

        with Image.open(image) as im:  # type: ignore[arg-type]
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def _classify_color(self, arr: np.ndarray) -> str:
        mean_rgb = arr.reshape(-1, 3).mean(axis=0)
        r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
        if b > 150 and r < 80:
            return "blue"
        if r > 150 and g < 80:
            return "red"
        if g > 150 and r < 80:
            return "green"
        return "yellow"

    def embed_text(self, text: str) -> tuple[float, ...]:
        t = text.lower()
        if "chair" in t:
            return (0.0, 1.0, 0.0, 0.0)
        if "couch" in t:
            return (0.0, 0.0, 1.0, 0.0)
        if "bed" in t:
            return (0.0, 0.0, 0.0, 1.0)
        return (1.0, 0.0, 0.0, 0.0)

    def embed_image(self, image: object) -> tuple[float, ...]:
        self.embed_image_calls += 1
        arr = self._load_arr(image)
        color = self._classify_color(arr)
        mapping = {
            "blue": (1.0, 0.0, 0.0, 0.0),
            "red": (0.0, 1.0, 0.0, 0.0),   # right 视角的“chair”外观
            "green": (0.0, 0.0, 1.0, 0.0), # back 视角的“couch”外观
            "yellow": (0.0, 0.0, 0.0, 1.0),# left 视角的“bed”外观
        }
        return mapping[color]

    def segment_text(self, image: object, prompts: list[str], **kwargs: object) -> list[VisionDetection]:
        self.segment_calls += 1
        arr = self._load_arr(image)
        color = self._classify_color(arr)
        if not self.detect_flags.get(color, False):
            return []
        label_by_color = {
            "blue": "table",
            "red": "chair",
            "green": "couch",
            "yellow": "bed",
        }
        lbl = label_by_color[color]
        if prompts and lbl not in [p.lower() for p in prompts]:
            return []
        mask = np.zeros((64, 64), dtype=bool)
        mask[26:38, 26:38] = True
        return [
            VisionDetection(
                label=lbl,
                score=0.92,
                box_xyxy=(26.0, 26.0, 38.0, 38.0),
                mask=mask,
                embedding=self.embed_image(arr) if kwargs.get("include_crop_embeddings") else None,
                backend="sam3",
            )
        ]


class TestB1B3B4Integration(unittest.TestCase):
    def test_surround4_yaw_extrinsics_transform_to_memory_xyz_with_and_without_sensor_states(self) -> None:
        """验证四向环视 (0/-90/180/+90 deg) 外参向 Memory (x, -z, y) 投影几何精确一致。"""
        for use_states in (True, False):
            with self.subTest(use_sensor_states=use_states), tempfile.TemporaryDirectory() as td:
                sim = _SurroundDummySim(use_sensor_states=use_states)
                # 设定机器人在 Habitat 位于 (1, 0, -2) -> Memory 为 (1, 2, 0)，
                # 且先绕 +Y 旋转 +90 deg（Memory yaw = pi，朝向 -X_mem）
                sim.agents[0].pos_hab = (1.0, 0.0, -2.0)
                sim.agents[0].yaw_hab_rad = math.pi / 2.0
                vis = _TrackingVisionClient()
                daemon = HabitatWorldDaemon(
                    sim=sim,
                    output_dir=Path(td),
                    vision_client=vis,
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                )
                ing = daemon.ingest_sensor_frame(
                    force_keyframe=True,
                    run_baseline_vision=True,
                    active_target="table",
                )
                # current_kf_id 与 current_detections 必须始终锚定到 front 视角
                self.assertEqual(ing["keyframe_id"], "kf_0001")
                self.assertEqual([d.label for d in daemon.current_detections], ["table"])

                # 四个视角的深度中心投影世界坐标必须与各自 yaw 外参在 (x, -z, y) 精确对齐：
                # 机器人位姿: Memory (1, 2, 0), front yaw = pi (-X_mem)
                # - front (0 deg, yaw=pi, d=2.0) -> (1 - 2.0, 2.0, 0.88) = (-1.0, 2.0, 0.88)
                # - right (-90 deg, yaw=pi/2, d=1.5) -> (1.0, 2.0 + 1.5, 0.88) = (1.0, 3.5, 0.88)
                # - back (180 deg, yaw=0, d=2.5) -> (1 + 2.5, 2.0, 0.88) = (3.5, 2.0, 0.88)
                # - left (+90 deg, yaw=-pi/2, d=3.0) -> (1.0, 2.0 - 3.0, 0.88) = (1.0, -1.0, 0.88)
                expected_by_label = {
                    "table": (-1.0, 2.0, 0.88),
                    "chair": (1.0, 3.5, 0.88),
                    "couch": (3.5, 2.0, 0.88),
                    "bed": (1.0, -1.0, 0.88),
                }
                # 同时验证 query_world_memory（TreeGraphRetriever）解析出的世界坐标
                for lbl, exp_xyz in expected_by_label.items():
                    objs = [o for o in daemon.memory.graph.objects.values() if o.label == lbl]
                    self.assertEqual(len(objs), 1, f"missing fused object {lbl}")
                    np.testing.assert_allclose(objs[0].world_center_xyz, exp_xyz, atol=0.12)

                    res = daemon.query_world_memory(
                        lbl,
                        robot_xyz=(1.0, 2.0, 0.0),
                        query_embedding=vis.embed_text(lbl),
                    )
                    self.assertEqual(res["memory_backend"], "tree_graph")
                    self.assertGreaterEqual(len(res["top_objects"]), 1)
                    self.assertEqual(res["top_objects"][0]["label"], lbl)
                    np.testing.assert_allclose(res["top_objects"][0]["world_xyz"], exp_xyz, atol=0.12)

                    # 验证不可变账本的 16-bit 深度反投影与检测世界坐标方向一致
                    kf_id = objs[0].anchor_keyframe_id
                    obs_rec = daemon.causal_ledger.get_observation(kf_id)
                    self.assertIsNotNone(obs_rec)
                    assert obs_rec is not None
                    from embodied_navigation.localization_mapping.semantic_mapping import load_depth_16bit_png

                    d_arr = load_depth_16bit_png(obs_rec.depth_16bit_png_ref)  # type: ignore[arg-type]
                    pts_w = backproject_depth_16bit_to_points(
                        d_arr,
                        obs_rec.T_submap_obs,
                        K=obs_rec.metadata["K"],
                        T_body_cam_optical=obs_rec.metadata["T_body_cam_optical"],
                        convention="pinhole_optical",
                        stride=4,
                    )
                    self.assertGreater(len(pts_w), 0)
                    # 目标块处于中心，点云质心应偏向前方投影点一侧
                    nearest = pts_w[np.argmin(np.linalg.norm(pts_w - np.asarray(exp_xyz), axis=1))]
                    self.assertLess(float(np.linalg.norm(nearest - np.asarray(exp_xyz))), 0.15)

    def test_tree_graph_query_world_causal_prefix_deferred_scan_and_belief_refutation(self) -> None:
        """验证 tree_graph 下因果前缀完全不变性、零 delta 泄漏、deferred_scan_keyframes 与 VLM 输入公平性。"""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            sim = _SurroundDummySim(use_sensor_states=True)
            # 先关闭 right 视图分割检测，模拟仅通过外观向量 + deferred_scan_keyframes 召回侧向目标
            vis = _TrackingVisionClient(detect_on_red=False)
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=out_dir,
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="surround4",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t_early = daemon._last_ledger_ts_ns
            early_before = daemon.query_world_memory(
                "table",
                robot_xyz=(0.0, 0.0, 0.0),
                as_of_ns=t_early,
            )
            self.assertGreaterEqual(len(early_before["top_objects"]), 1)
            self.assertEqual(early_before["emitted_deltas_count"], 0)
            self.assertEqual(len(daemon.tree_retriever.delta_stream._events), 0)  # type: ignore[union-attr]

            # 前进后写入未来观测，并额外修改未来区域记忆与否定 t_early 的物体，验证历史查询比特级不变
            sim.agents[0].pos_hab = (0.0, 0.0, -4.0)
            daemon.begin_action()
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t_late = daemon._last_ledger_ts_ns
            self.assertGreater(t_late, t_early)
            daemon.memory.record_zone_observation((0.0, 12.0, 0.0), median_depth_m=2.0, step_seq=99)

            table_objs = [o for o in daemon.memory.graph.objects.values() if o.label == "table"]
            self.assertGreaterEqual(len(table_objs), 1)
            table_id = table_objs[0].object_id
            tools = dict(
                (spec.name, handler)
                for spec, handler in build_agent_tools(
                    frame_store=ObservationFrameStore(),
                    daemon=daemon,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                    surround_mode="separate4",
                )
            )
            tools["update_belief"](
                ToolCall(
                    "c_refute",
                    "update_belief",
                    {"object_id": table_id, "status": "refuted", "note": "false positive later"},
                )
            )

            # 未来事件（含否定/新区域/新观测）追加后，同一 t_early 查询的完整返回体必须完全一致
            delta_cnt_before_hist = len(daemon.tree_retriever.delta_stream._events)  # type: ignore[union-attr]
            early_after = daemon.query_world_memory(
                "table",
                robot_xyz=(0.0, 0.0, 0.0),
                as_of_ns=t_early,
            )
            self.assertEqual(early_after, early_before)
            self.assertEqual(len(daemon.tree_retriever.delta_stream._events), delta_cnt_before_hist)  # type: ignore[union-attr]
            self.assertEqual(
                [o["keyframe_id"] for o in early_after["top_objects"] if "kf_0002" in o.get("keyframe_id", "")],
                [],
            )
            self.assertEqual(
                [kf["keyframe_id"] for kf in early_after["top_keyframes"] if "kf_0002" in kf.get("keyframe_id", "")],
                [],
            )

            # as_of_ns=0 必须返回空前缀且不泄漏当前 map_revision / zone_coverage
            zero_res = daemon.query_world_memory("table", robot_xyz=(0.0, 0.0, 0.0), as_of_ns=0)
            self.assertEqual(zero_res["map_revision"], 0)
            self.assertEqual(zero_res["zone_coverage"], [])
            self.assertEqual(zero_res["top_objects"], [])

            # 历史查询之后执行实时查询，不得遗漏 t_late 的新观测 kf_0002
            live_after_hist = daemon.query_world_memory("table", robot_xyz=(0.0, 4.0, 0.0))
            self.assertTrue(
                any("kf_0002" in str(kf.get("keyframe_id", "")) for kf in live_after_hist["top_keyframes"])
            )
            self.assertFalse(any(o["object_id"] == table_id for o in live_after_hist["top_objects"]))

            # deferred_scan_keyframes 严格守卫 as_of_ns 并只读取 ledger obs_rec.rgb_ref
            vis.detect_flags["red"] = True
            bogus_hits, _ = daemon.deferred_scan_keyframes(
                "chair",
                [{"keyframe_id": "kf_0002__right", "rgb_path": str(out_dir / "frames/frame_00001_kf_0001_rgb.png")}],
                as_of_ns=t_early,
            )
            self.assertEqual(bogus_hits, [])
            no_id_hits, _ = daemon.deferred_scan_keyframes(
                "chair",
                [{"keyframe_id": "", "rgb_path": str(out_dir / "frames/frame_00001_kf_0001_rgb.png")}],
                as_of_ns=t_late,
            )
            self.assertEqual(no_id_hits, [])

            # handle_query_world 返回给 VLM 的载荷不得暴露任何 memory_backend 或 tree_* 内部诊断字段
            q_res = tools["query_world"](ToolCall("c1", "query_world", {"query": "chair"}))
            self.assertNotIn("memory_backend", q_res.payload)
            self.assertNotIn("pose_revision", q_res.payload)
            self.assertNotIn("as_of_ns", q_res.payload)
            self.assertFalse(any(k.startswith("tree_") for k in q_res.payload))
            self.assertGreaterEqual(len(q_res.payload["top_keyframes"]), 1)
            self.assertGreaterEqual(len(q_res.payload["deferred_vision_hits"]), 1)
            self.assertGreaterEqual(len(q_res.images), 1)
            self.assertNotIn("gt", q_res.payload)

            # legacy 后端必须显式拒绝历史前缀查询，且与 tree_graph 的 query_world 顶层载荷键严格同构
            legacy_daemon = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=False),
                output_dir=out_dir / "legacy_arm",
                vision_client=vis,
                memory_backend="legacy",
                ingest_views="front",
            )
            legacy_daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            with self.assertRaises(ValueError):
                legacy_daemon.query_world_memory("table", as_of_ns=0)
            with self.assertRaises(ValueError):
                legacy_daemon.deferred_scan_keyframes("table", [], as_of_ns=0)
            legacy_tools = dict(
                (spec.name, handler)
                for spec, handler in build_agent_tools(
                    frame_store=ObservationFrameStore(),
                    daemon=legacy_daemon,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                    surround_mode="none",
                )
            )
            legacy_q = legacy_tools["query_world"](ToolCall("c_leg", "query_world", {"query": "table"}))
            self.assertEqual(set(legacy_q.payload.keys()), set(q_res.payload.keys()))
            # 验证嵌套对象/关键帧行同样严格遵守两臂公共白名单，不泄露任何树图专属键
            for obj_row in q_res.payload["top_objects"]:
                self.assertTrue(set(obj_row.keys()).issubset(_VLM_OBJECT_WHITELIST))
                for leak_k in ("entity_id", "hop", "via_edge_kinds", "learned_ns", "required_revision", "rerank_score"):
                    self.assertNotIn(leak_k, obj_row)
            for kf_row in q_res.payload["top_keyframes"]:
                self.assertTrue(set(kf_row.keys()).issubset(_VLM_KEYFRAME_WHITELIST))
                for leak_k in ("hop", "via_edge_kinds", "rerank_score", "rgb_path"):
                    self.assertNotIn(leak_k, kf_row)

    def test_pose_revision_zero_recompute_and_cross_episode_reset_isolation(self) -> None:
        """验证 pose_revision 升级时外观特征零重算、几何重投影正确且跨 episode 完全隔离。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="surround4",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            before = daemon.query_world_memory(
                "chair",
                robot_xyz=(0.0, 0.0, 0.0),
                query_embedding=vis.embed_text("chair"),
            )
            self.assertGreaterEqual(len(before["top_objects"]), 1)
            self.assertEqual(before["top_objects"][0]["label"], "chair")
            xyz_rev0 = np.asarray(before["top_objects"][0]["world_xyz"], dtype=np.float64)
            embed_calls_before = vis.embed_image_calls

            # 将 submap_0 整体平移 (+10.0, -5.0, +3.0) 并升级至 pose_revision=1
            submap_ids = list(daemon._submap_poses_world.keys())
            self.assertGreaterEqual(len(submap_ids), 1)
            T_shift = _se3_zup((10.0, -5.0, 3.0), 0.0)
            reproj = daemon.reproject_pose_revision(
                {sid: T_shift for sid in submap_ids},
                pose_revision=1,
            )
            self.assertEqual(reproj["pose_revision"], 1)
            self.assertEqual(reproj["appearance_recompute_count"], 0)
            self.assertEqual(vis.embed_image_calls, embed_calls_before)

            after = daemon.query_world_memory(
                "chair",
                robot_xyz=(10.0, -5.0, 3.0),
                query_embedding=vis.embed_text("chair"),
            )
            self.assertEqual(after["pose_revision"], 1)
            self.assertEqual(after["appearance_recompute_count"], 0)
            self.assertEqual(after["top_objects"][0]["label"], "chair")
            xyz_rev1 = np.asarray(after["top_objects"][0]["world_xyz"], dtype=np.float64)
            np.testing.assert_allclose(xyz_rev1 - xyz_rev0, [10.0, -5.0, 3.0], atol=1e-3)

            # 跨 episode 完全状态重置必须清空所有账本/检索器/revision 残留
            daemon.reset_world(keep_memory=False, keep_occupancy=False)
            self.assertEqual(daemon.pose_revision, 0)
            self.assertEqual(len(daemon.causal_ledger._observations), 0)
            self.assertEqual(daemon.total_tree_queries, 0)
            self.assertEqual(daemon.tree_retriever.tree.node_count, 0)  # type: ignore[union-attr]
            empty_res = daemon.query_world_memory("chair", robot_xyz=(0.0, 0.0, 0.0))
            self.assertEqual(empty_res["top_objects"], [])
            self.assertEqual(empty_res["top_keyframes"], [])

    def test_2x2_cli_parsing_episodes_manifest_freeze_and_duplicate_scene_code_no_overwrite(self) -> None:
        """验证 2×2 CLI 参数解析、冻结同构清单采样与同 (scene_code, episode_id) 防覆盖落盘。"""
        # 1. resolve_ingest_and_surround_modes 同口径守卫
        self.assertEqual(resolve_ingest_and_surround_modes("front", None, strict_match=True), ("front", "none"))
        self.assertEqual(
            resolve_ingest_and_surround_modes("surround4", None, strict_match=True),
            ("surround4", "separate4"),
        )
        with self.assertRaises(ValueError):
            resolve_ingest_and_surround_modes("surround4", "none", strict_match=True)
        with self.assertRaises(ValueError):
            resolve_ingest_and_surround_modes("front", "separate4", strict_match=True)

        cli_path = (
            Path(__file__).resolve().parents[2] / "scripts" / "run_habitat_official_benchmark.py"
        )
        self.assertLess(len(cli_path.read_text(encoding="utf-8").splitlines()), 300)
        spec = importlib.util.spec_from_file_location("cli_b1_b4", cli_path)
        assert spec is not None and spec.loader is not None
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_cfg = root / "hm3d.scene_dataset_config.json"
            ds_cfg.write_text("{}", encoding="utf-8")
            # 构造 2 个场景、且包含同 (scene_code, episode_id) 来自不同路径的数据
            ep_gz = root / "val.json.gz"
            payload = {
                "episodes": [
                    {
                        "episode_id": "ep_shared",
                        "scene_id": "val/00801-AAA/AAA.basis.glb",
                        "start_position": [0.0, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "chair",
                    },
                    {
                        "episode_id": "ep_shared",
                        "scene_id": "train/00801-AAA/AAA.basis.glb",
                        "start_position": [1.0, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "chair",
                    },
                    {
                        "episode_id": "ep_2",
                        "scene_id": "val/00802-BBB/BBB.basis.glb",
                        "start_position": [0.5, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "bed",
                    },
                ],
                "goals_by_category": {
                    "AAA.basis.glb_chair": [
                        {"object_id": "c1", "position": [1.0, 0.5, -1.0], "view_points": [{"agent_state": {"position": [0.5, 0.0, -0.5]}}]}
                    ],
                    "BBB.basis.glb_bed": [
                        {"object_id": "b1", "position": [2.0, 0.5, -1.0], "view_points": [{"agent_state": {"position": [1.5, 0.0, -0.5]}}]}
                    ],
                },
            }
            with gzip.open(ep_gz, "wt", encoding="utf-8") as fh:
                json.dump(payload, fh)
            # 创建对应假场景文件以便 resolve_scene_path 解析
            for rel_scene in ("val/00801-AAA/AAA.basis.glb", "train/00801-AAA/AAA.basis.glb", "val/00802-BBB/BBB.basis.glb"):
                sp = root / rel_scene
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_bytes(b"glb")

            manifest_file = root / "frozen_manifest.json"
            rc = cli_mod.main(
                [
                    "--benchmark", "objectnav_v2",
                    "--episodes", str(ep_gz),
                    "--scene-dataset", str(ds_cfg),
                    "--episodes-manifest", str(manifest_file),
                    "--freeze-episodes-manifest",
                    "--max-episodes", "3",
                    "--seed", "42",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(manifest_file.is_file())
            man_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(man_data["count"], 3)

            loaded_eps = official.load_official_episodes(ep_gz, benchmark="objectnav_v2")
            selected = official.select_episodes_from_manifest(loaded_eps, manifest_file)
            self.assertEqual(len(selected), 3)
            expected_manifest_keys = [
                (row["scene_code"], row["episode_id"], row["episode_sha256"])
                for row in man_data["episodes"]
            ]
            actual_selected_keys = [
                (e.scene_code, e.episode_id, official._episode_sha256(e))
                for e in selected
            ]
            self.assertEqual(actual_selected_keys, expected_manifest_keys)
            self.assertEqual(len({(e.scene_id, e.episode_id) for e in selected}), 3)

            # 测试 2×2 四臂解析、同 (scene_code, episode_id) 防覆盖落盘、strict_match、manifest 核对与防跨臂覆写
            arm_configs = [
                ("legacy", "front", "none"),
                ("legacy", "surround4", "separate4"),
                ("tree_graph", "front", "none"),
                ("tree_graph", "surround4", "separate4"),
            ]
            fingerprints: list[str] = []
            seen_max_steps: list[int | None] = []

            class _FakeClient:
                model = "mock-vlm"
                config = LlmClientConfig(provider="opencode", model="mock-vlm")

                def clone_for_session(self):
                    return self

            class _FakeRunner:
                def __init__(self, **kw):
                    self.kw = kw

                def run_sequential_episode(self, subtasks, **kwargs):
                    seen_max_steps.extend(st.max_steps for st in subtasks)
                    return {
                        "subtasks": [
                            {
                                "subtask_id": subtasks[0].subtask_id,
                                "valid_gt": True,
                                "stop_called": True,
                                "first_stop_gt_geo_m": 0.08,
                                "first_stop_traveled_m": 1.0,
                                "optimal_geodesic_m": 1.0,
                            }
                        ]
                    }

            for idx, (mb, iv, exp_sm) in enumerate(arm_configs):
                ns = cli_mod.parse_args(
                    [
                        "--benchmark", "objectnav_v2",
                        "--episodes", str(ep_gz),
                        "--scene-dataset", str(ds_cfg),
                        "--output-dir", str(root / f"arm_{idx}"),
                        "--memory-backend", mb,
                        "--ingest-views", iv,
                        "--max-subtask-turns", "77",
                        "--episodes-manifest", str(manifest_file),
                    ]
                )
                self.assertEqual(ns.memory_backend, mb)
                self.assertEqual(ns.ingest_views, iv)
                self.assertEqual(ns.max_subtask_turns, 77)
                self.assertEqual(resolve_ingest_and_surround_modes(ns.ingest_views, ns.surround_mode, strict_match=True), (iv, exp_sm))

                arm_dir = root / f"arm_{idx}"
                with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
                    summary = official.run_official_benchmark(
                        selected,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=arm_dir,
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        max_workers=1,
                        memory_backend=mb,
                        ingest_views=iv,
                        max_subtask_turns=77,
                        episodes_manifest=manifest_file,
                        sim_factory_override=lambda scene: lambda: None,
                        runner_factory_override=lambda **kw: _FakeRunner(**kw),
                    )
                self.assertEqual(summary["memory_backend"], mb)
                self.assertEqual(summary["ingest_views"], iv)
                self.assertEqual(summary["surround_mode"], exp_sm)
                self.assertEqual(summary["max_subtask_turns"], 77)
                self.assertEqual(summary["episodes_completed_ok"], 3)
                # 验证同 (scene_code=00801, episode_id=ep_shared) 两条记录均独立落盘
                self.assertTrue((arm_dir / "episodes/00801/ep_shared.json").is_file())
                self.assertTrue((arm_dir / "episodes/00801/ep_shared__dup2.json").is_file())
                self.assertTrue((arm_dir / "episodes/00802/ep_2.json").is_file())

                replay = replay_run_directory(arm_dir)
                recon = replay["denominator_reconciliation"]
                self.assertEqual(recon["subtasks_planned"], 3)
                self.assertEqual(recon["subtasks_read"], 3)
                self.assertEqual(recon["subtasks_included"], 3)
                off_col = replay["splits"]["all"]["overall"]["columns"]["vp_geo_0_1m"]
                on_col = summary["vp_geo_0_1m"]
                self.assertEqual(off_col["sr_completed_ok"], on_col["sr_completed_ok"])
                self.assertEqual(off_col["sr_including_crashed"], on_col["sr_including_crashed"])
                self.assertEqual(off_col["spl_completed_ok"], on_col["spl_completed_ok"])
                self.assertEqual(off_col["spl_including_crashed"], on_col["spl_including_crashed"])
                run_man = json.loads((arm_dir / "manifest.json").read_text(encoding="utf-8"))
                fingerprints.append(run_man["planned_subtasks"][0]["run_config_sha256"])

            self.assertEqual(seen_max_steps, [77] * len(seen_max_steps))
            # 四臂配置指纹必须两两互异，避免 resume 误复用
            self.assertEqual(len(set(fingerprints)), 4)

            # 损坏 .arm_claim.json、禁用 strict_ingest_parity、或非法步数上限必须立即拒跑
            (root / "arm_0" / ".arm_claim.json").write_text("{corrupt", encoding="utf-8")
            with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        selected,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=root / "arm_0",
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        memory_backend="legacy",
                        ingest_views="front",
                        episodes_manifest=manifest_file,
                    )
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        selected,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=root / "bad_strict_off",
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        strict_ingest_parity=False,
                    )
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        selected,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=root / "bad_max_turns",
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        max_subtask_turns=0,
                    )

            # 跨臂写同一 output_dir 必须直接拒绝（防跨臂污染），direct call 也必须强制 strict_ingest_parity 和 manifest 一致性
            with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        selected,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=root / "arm_0",
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        max_workers=1,
                        memory_backend="tree_graph",
                        ingest_views="front",
                        episodes_manifest=manifest_file,
                        sim_factory_override=lambda scene: lambda: None,
                        runner_factory_override=lambda **kw: _FakeRunner(**kw),
                    )
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        selected,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=root / "bad_parity",
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        memory_backend="legacy",
                        ingest_views="front",
                        surround_mode="separate4",
                    )
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        list(reversed(selected)),
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=root / "bad_manifest_order",
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        memory_backend="legacy",
                        ingest_views="front",
                        episodes_manifest=manifest_file,
                    )

    def test_habitat_runner_wires_memory_backend_and_ingest_views(self) -> None:
        """验证 HabitatAgentRunner 构造参数验证与配置摘要透传。"""
        with tempfile.TemporaryDirectory() as td:
            cfg = LlmClientConfig(provider="opencode", model="mock-vlm")
            from embodied_navigation.agent.runtime import OpenCodeToolChatClient

            client = OpenCodeToolChatClient(cfg)
            runner = HabitatAgentRunner(
                scene_dataset_config="dummy.json",
                scene_id="dummy.glb",
                chat_client=client,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="surround4",
                surround_mode="separate4",
            )
            self.assertEqual(runner.memory_backend, "tree_graph")
            self.assertEqual(runner.ingest_views, "surround4")
            self.assertEqual(runner.surround_mode, "separate4")
            with self.assertRaises(ValueError):
                HabitatAgentRunner(
                    scene_dataset_config="dummy.json",
                    scene_id="dummy.glb",
                    chat_client=client,
                    output_dir=Path(td),
                    memory_backend="invalid_backend",
                )
            with self.assertRaises(ValueError):
                HabitatAgentRunner(
                    scene_dataset_config="dummy.json",
                    scene_id="dummy.glb",
                    chat_client=client,
                    output_dir=Path(td),
                    ingest_views="invalid_views",
                )

    def test_surround4_cross_view_fusion_preserves_front_stop_anchor_and_missing_kf_gate(self) -> None:
        """验证 surround4 侧视二次融合同一物体时，STOP 仍精确锚定前视观测且缺失 current_kf_id 时立即拒绝。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            # 构造前视与右视均可看到同一个位于机器人前方 (0, +1.0) 的物体（右相机距物体亦在 fusion_radius 内）
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="surround4",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            # 手动在同一物体位置模拟来自 right 辅助关键帧的同标签二次融合（使 anchor_keyframe_id 漂移到 right）
            front_kf = daemon.current_kf_id
            assert front_kf is not None
            right_kf = f"{front_kf}__right"
            table_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "table")
            # 将 table 坐标以 right 局部坐标再次融合到 right_kf（距离极近 -> 触发融合覆盖 anchor_keyframe_id）
            right_pose = daemon.memory.graph.keyframe_poses[right_kf]
            right_local = (np.linalg.inv(right_pose) @ np.array([*table_node.world_center_xyz, 1.0]))[:3]
            daemon.memory.add_or_fuse_object(
                label="table",
                keyframe_id=right_kf,
                local_xyz=right_local.tolist(),
                local_extent_xyz=table_node.local_extent_xyz,
                confidence=0.92,
                producer="sam3_depth_grounded",
            )
            self.assertEqual(table_node.anchor_keyframe_id, right_kf)

            # 此时当前机器人的前视帧仍是 front_kf，ObjectNavFinishVerifier 必须放行 STOP（因为 front_kf 实测过该物体）
            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="table",
                stop_radius_m=3.0,
                pre_stop_sensor_gate=False,
            )
            ok = verifier(ToolCall("f1", "finish_task", {"target": "table"}))
            self.assertTrue(ok.allowed, f"Front-anchored STOP unexpectedly rejected: {ok.reason}")

            # 若 current_kf_id 缺失（None），前向门控必须立即拒绝而非跳过校验
            daemon.current_kf_id = None
            denied = verifier(ToolCall("f2", "finish_task", {"target": "table"}))
            self.assertFalse(denied.allowed)
            self.assertEqual(denied.reason, "missing_current_keyframe")

    def test_belief_relabel_suppressed_redetection_and_observe_landmark_sync(self) -> None:
        """验证 refuted+new_label / confirmed+new_label / 抑制重复检测与 observe_landmark 跨库同步。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            table_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "table")
            oid = table_node.object_id

            tools = dict(
                (spec.name, handler)
                for spec, handler in build_agent_tools(
                    frame_store=ObservationFrameStore(),
                    daemon=daemon,
                    active_target_getter=lambda: "desk",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                    surround_mode="none",
                )
            )
            # 1. refuted + new_label 应在树图索引中关闭旧标签并激活新标签（instance_version=2）
            tools["update_belief"](
                ToolCall(
                    "u1",
                    "update_belief",
                    {"object_id": oid, "status": "refuted", "new_label": "desk", "note": "actually desk"},
                )
            )
            self.assertEqual(daemon.memory._object_meta[oid].instance_version, 2)
            desk_res = daemon.query_world_memory("desk", robot_xyz=(0.0, 0.0, 0.0))
            self.assertTrue(any(o["object_id"] == oid and o["label"] == "desk" for o in desk_res["top_objects"]))
            old_table_res = daemon.query_world_memory("table", robot_xyz=(0.0, 0.0, 0.0))
            self.assertFalse(any(o["object_id"] == oid for o in old_table_res["top_objects"]))

            # 2. 原地再检测到已被否定的 "table" 时，不得向 causal_ledger 追加正观测也不得递增 total_vision_fused
            fused_before = daemon.total_vision_fused
            links_before = len(daemon.causal_ledger._instance_links)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            self.assertEqual(daemon.total_vision_fused, fused_before)
            self.assertEqual(len(daemon.causal_ledger._instance_links), links_before)

            # 3. confirmed + new_label 升级 version 至 3，再检测仍保持可见；observe_landmark 同步进 causal_ledger
            tools["update_belief"](
                ToolCall("u2", "update_belief", {"object_id": oid, "status": "confirmed", "new_label": "study desk"})
            )
            self.assertEqual(daemon.memory._object_meta[oid].instance_version, 3)
            study_res = daemon.query_world_memory("study desk", robot_xyz=(0.0, 0.0, 0.0))
            self.assertTrue(any(o["object_id"] == oid for o in study_res["top_objects"]))

            lm_ctx = _ToolContext(
                daemon=daemon,
                active_target_getter=lambda: "bookshelf",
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
                lm_ctx,
                ToolCall("lm1", "observe_landmark", {"label": "bookshelf", "bearing_deg": 0.0}),
            )
            self.assertTrue(lm_res.payload["grounded"])
            bs_res = daemon.query_world_memory("bookshelf", robot_xyz=(0.0, 0.0, 0.0))
            self.assertTrue(any(o["label"] == "bookshelf" for o in bs_res["top_objects"]))

    def test_atomic_reproject_pose_revision_updates_memory_and_guards_failures(self) -> None:
        """验证 reproject_pose_revision 原子校验、失败零污染及同步更新 memory.sync_poses 与候选坐标。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            ts_before = daemon._last_ledger_ts_ns
            submaps = list(daemon._submap_poses_world.keys())
            sid = submaps[0]
            obj = next(o for o in daemon.memory.graph.objects.values() if o.label == "table")
            obj_xyz_before = np.asarray(obj.world_center_xyz, dtype=np.float64)
            ver_xyz_before = np.asarray(
                daemon.memory._object_meta[obj.object_id].last_verified_world_xyz, dtype=np.float64
            )
            cand_before_obj = next(
                c for c in daemon.current_candidates("table") if c.get("object_id") == obj.object_id
            )
            xyz_before = np.array(
                [cand_before_obj["xy"][0], cand_before_obj["xy"][1], cand_before_obj["z"]],
                dtype=np.float64,
            )

            # 非刚体矩阵必须原子失败且不能前推 _last_ledger_ts_ns 或写入半截修订
            bad_mat = np.eye(4, dtype=np.float64)
            bad_mat[0, 0] = 2.5
            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision({sid: bad_mat}, pose_revision=1)
            self.assertEqual(daemon.pose_revision, 0)
            self.assertEqual(daemon._last_ledger_ts_ns, ts_before)
            self.assertEqual(len(daemon.causal_ledger._submap_revisions[sid]), 1)

            # 合法刚体平移 + 非法局部修正必须整体回滚（不留半提交且允许后续正确重试）
            T_shift = _se3_zup((5.0, -3.0, 1.5), 0.0)
            map_rev_before = daemon.memory.map_revision
            with self.assertRaises(KeyError):
                daemon.reproject_pose_revision(
                    {sid: T_shift},
                    pose_revision=1,
                    non_rigid_local_updates={"inst:does_not_exist": (sid, [1.0, 2.0, 3.0])},
                )
            self.assertEqual(daemon.pose_revision, 0)
            self.assertEqual(daemon._last_ledger_ts_ns, ts_before)
            self.assertEqual(daemon.memory.map_revision, map_rev_before)
            self.assertEqual(len(daemon.causal_ledger._submap_revisions[sid]), 1)

            # 合法刚体平移 (+5, -3, +1.5) 后，memory.sync_poses 与 current_candidates 必须同步偏移
            daemon.reproject_pose_revision({sid: T_shift}, pose_revision=1)
            np.testing.assert_allclose(
                np.asarray(obj.world_center_xyz, dtype=np.float64) - obj_xyz_before,
                [5.0, -3.0, 1.5],
                atol=1e-4,
            )
            np.testing.assert_allclose(
                np.asarray(daemon.memory._object_meta[obj.object_id].last_verified_world_xyz, dtype=np.float64)
                - ver_xyz_before,
                [5.0, -3.0, 1.5],
                atol=1e-4,
            )
            # 机器人位姿同步平移 (hab (5.0, 1.5, 3.0) -> mem (5.0, -3.0, 1.5)) 后 standoff 候选坐标亦完全一致
            sim.agents[0].pos_hab = (5.0, 1.5, 3.0)
            cand_after_obj = next(
                c for c in daemon.current_candidates("table") if c.get("id") == cand_before_obj["id"]
            )
            xyz_after = np.array(
                [cand_after_obj["xy"][0], cand_after_obj["xy"][1], cand_after_obj["z"]],
                dtype=np.float64,
            )
            np.testing.assert_allclose(xyz_after - xyz_before, [5.0, -3.0, 1.5], atol=1e-2)

    def test_6dof_tilted_camera_extrinsic_and_principal_point_parity(self) -> None:
        """验证 6-DoF 俯仰相机外参、((w-1)/2) 主点及动态相机高度在栅格/账本/反投影工具中的一致性。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            pitch_rad = -math.radians(20.0)
            # 绕 Habitat -X (local pitch down) 旋转，且相机高度改为 1.25 m（区别于默认 0.88 m）
            half = 0.5 * pitch_rad
            q_pitch = (math.cos(half), math.sin(half), 0.0, 0.0)

            def _tilted_get_state() -> _AgentStateObj:
                cam_pos = (0.0, 1.25, 0.0)
                return _AgentStateObj(
                    (0.0, 0.0, 0.0),
                    (1.0, 0.0, 0.0, 0.0),
                    sensor_states={"depth_sensor": _DummyCamState(cam_pos, q_pitch)},
                )

            sim.agents[0].get_state = _tilted_get_state  # type: ignore[method-assign]
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=_TrackingVisionClient(),
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            obs_rec = daemon.causal_ledger.get_observation(daemon.current_kf_id or "")
            assert obs_rec is not None
            K = np.asarray(obs_rec.metadata["K"], dtype=np.float64)
            self.assertAlmostEqual(float(K[0, 2]), 0.5 * 63.0, places=6)
            self.assertAlmostEqual(float(K[1, 2]), 0.5 * 63.0, places=6)
            T_bc = np.asarray(obs_rec.metadata["T_body_cam_optical"], dtype=np.float64)
            self.assertAlmostEqual(float(T_bc[2, 3]), 1.25, places=4)
            # 相机光轴 (+Z_opt) 应显式向下俯仰 20 deg（Z 分量为 sin(-20 deg)）
            z_opt_in_body = T_bc[:3, 2]
            self.assertAlmostEqual(float(z_opt_in_body[2]), math.sin(pitch_rad), places=4)

            # 在同一个整数像素 (32, 32) 上对比 ledger 反投影、表面体素与 backproject_pixel_3d 的严格一致性
            sp_tuple = (np.array([0.0, 1.25, 0.0]), np.array(q_pitch))
            px_res = backproject_pixel_3d(
                sim.obs["depth_sensor"],
                (32.0, 32.0),
                robot_xyz_mem=(0.0, 0.0, 0.0),
                robot_yaw_rad=math.pi / 2.0,
                view="front",
                sensor_pose=sp_tuple,
            )
            assert px_res is not None
            from embodied_navigation.localization_mapping.semantic_mapping import load_depth_16bit_png

            d_arr = load_depth_16bit_png(obs_rec.depth_16bit_png_ref)  # type: ignore[arg-type]
            # 对 (u=32, v=32) 用与账本完全一致的 K 与 T_body_cam_optical 直接反投影该像素
            d_px = float(d_arr[32, 32])
            x_opt = (32.0 - float(K[0, 2])) * d_px / float(K[0, 0])
            y_opt = (32.0 - float(K[1, 2])) * d_px / float(K[1, 1])
            exact_px_world = (
                obs_rec.T_submap_obs @ T_bc @ np.array([x_opt, y_opt, d_px, 1.0], dtype=np.float64)
            )[:3]
            np.testing.assert_allclose(exact_px_world, np.asarray(px_res["world_xyz"]), atol=0.002)

            # 同倾斜像素所在的体素必须出现在 extract_rgbd_surface_voxels 输出中
            vox_tilted = extract_rgbd_surface_voxels(
                sim.obs["depth_sensor"],
                obs_rec.T_submap_obs,
                voxel_m=0.20,
                stride=4,
                K=obs_rec.metadata["K"],
                T_body_cam_optical=obs_rec.metadata["T_body_cam_optical"],
            )
            exp_vox = tuple(int(math.floor(float(c) / 0.20)) for c in px_res["world_xyz"])
            self.assertIn(exp_vox, vox_tilted)

    def test_vlm_region_summarizer_budget_and_metrics(self) -> None:
        """验证后台区域 VLM 摘要器的调用上限与 prompt/completion token 统计。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_path = root / "kf1.png"
            from PIL import Image

            Image.new("RGB", (32, 32), (100, 150, 200)).save(img_path)
            reg = RegionArchiveEntry(
                region_id="reg_1",
                floor_id="floor_0",
                centroid_xyz=(0.0, 0.0, 0.0),
                primary_label="living_room",
                label_confidence=0.8,
                label_source="vision",
                detailed_description="Living room.",
            )
            cfg = LlmClientConfig(provider="opencode", model="qwen3.8-flash", api_key="test-key")
            fake_turn = AssistantTurn(
                content='{"primary_label": "kitchen", "detailed_description": "Compact kitchen."}',
                tool_calls=(),
                usage=TurnUsage(prompt_tokens=120, completion_tokens=30),
            )
            with patch("embodied_navigation.agent.prompts.embodied_prompts.OpenCodeToolChatClient") as mock_cls:
                mock_cls.return_value.complete_turn.return_value = fake_turn
                summarizer = build_vlm_region_summarizer(cfg, root, max_calls=2)
                assert summarizer is not None
                for _ in range(3):
                    summarizer(reg, [str(img_path)])
                metrics = summarizer.metrics_dict()  # type: ignore[attr-defined]
                self.assertEqual(metrics["calls"], 2)
                self.assertEqual(metrics["max_calls"], 2)
                self.assertEqual(metrics["skipped_budget"], 1)
                self.assertEqual(metrics["prompt_tokens"], 240)
                self.assertEqual(metrics["completion_tokens"], 60)

    def test_historical_replay_blocks_future_doorway_and_pose_revision_leak(self) -> None:
        """验证在 t1 后追加门洞拓扑边与 pose_revision=1，重查 as_of_ns=t1 时修订号与候选零泄漏。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t1 = daemon._last_ledger_ts_ns
            kf1 = daemon.current_kf_id
            assert kf1 is not None
            snap_before = daemon.query_world_memory("table", robot_xyz=(0.0, 0.0, 0.0), as_of_ns=t1)
            self.assertEqual(snap_before["pose_revision"], 0)

            # 未来才识别出绑定到早期锚帧 kf1 的门洞边，且随后升级子图位姿到 pose_revision=1
            daemon.memory.graph.doorways.append(
                DoorwayEdge(
                    room_a="kitchen",
                    room_b="hallway",
                    gateway_xyz=[1.0, 1.0, 0.0],
                    clearance_m=1.1,
                    bottleneck_anchor_ids=[kf1],
                )
            )
            sim.agents[0].pos_hab = (0.0, 0.0, -3.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            sid = next(iter(daemon._submap_poses_world.keys()))
            daemon.reproject_pose_revision({sid: _se3_zup((3.0, 0.0, 0.0), 0.0)}, pose_revision=1)

            # 仅传 as_of_ns=t1 不传 pose_revision 时，必须按 t1 账本解析 pose_revision=0 且完整匹配 snap_before
            snap_after = daemon.query_world_memory("table", robot_xyz=(0.0, 0.0, 0.0), as_of_ns=t1)
            self.assertEqual(snap_after["pose_revision"], 0)
            self.assertEqual(snap_after, snap_before)

    def test_tree_rebuild_preserves_existing_appearance_edges_after_new_keyframe(self) -> None:
        """验证摄入 C 触发全前缀重建后，先前 A-B 跨视角外观边仍完整保留在图索引中。"""

        class _SeqEmbedVision(_TrackingVisionClient):
            def __init__(self) -> None:
                super().__init__()
                self._vecs = [
                    (1.0, 0.0, 0.0, 0.0),
                    (0.99, 0.14, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                ]
                self._idx = 0

            def embed_image(self, image: object) -> tuple[float, ...]:
                self.embed_image_calls += 1
                v = self._vecs[min(self._idx, len(self._vecs) - 1)]
                self._idx += 1
                return v

        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _SeqEmbedVision()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            # 摄入 A 与 B（外观相似），先同步一次并验证 A-B 外观边已建立
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            sim.agents[0].pos_hab = (0.0, 0.0, -3.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            daemon.sync_tree_graph_retriever()
            assert daemon.tree_retriever is not None
            ab_edges_before = [
                e for e in daemon.tree_retriever.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and "kf_0001" in e.edge_id and "kf_0002" in e.edge_id
            ]
            self.assertGreaterEqual(len(ab_edges_before), 1)
            recompute_before = daemon.tree_retriever.appearance_index.recompute_count

            # 摄入正交外观 C 触发全前缀重建后，原 A-B 外观边必须依然存在且零特征重算
            sim.agents[0].pos_hab = (0.0, 0.0, -6.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            daemon.sync_tree_graph_retriever()
            ab_edges_after = [
                e for e in daemon.tree_retriever.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and "kf_0001" in e.edge_id and "kf_0002" in e.edge_id
            ]
            self.assertGreaterEqual(len(ab_edges_after), 1)
            self.assertEqual(daemon.tree_retriever.appearance_index.recompute_count, recompute_before)

    def test_per_frame_producer_provenance_landmark_suppression_and_9plus_kf_sync(self) -> None:
        """验证逐帧 producer 防借用、否定地标抑制、以及第 9 帧以上融合仍随 sync_poses 同步重投影。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            table_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "table")
            daemon.memory.update_object_belief(table_node.object_id, status="refuted", note="bad")
            daemon.sync_object_belief_to_causal_ledger(table_node.object_id, status="refuted")

            # 1. observe_landmark 对已被否定的标签必须被抑制，绝不能写入 causal_ledger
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
            links_before = len(daemon.causal_ledger._instance_links)
            sup_res = handle_observe_landmark(
                lm_ctx, ToolCall("lm_sup", "observe_landmark", {"label": "table", "bearing_deg": 0.0})
            )
            self.assertFalse(sup_res.payload["grounded"])
            self.assertEqual(sup_res.payload["reason"], "refuted_label_suppressed")
            self.assertEqual(len(daemon.causal_ledger._instance_links), links_before)

            # 2. 新物体先在前视由 vlm_depth_grounded 锚定，再在侧视由 sam3_depth_grounded 融合；
            #    当前帧为前视时，STOP 门控不得借用侧视 SAM3 producer 放行前视未验证地标
            front_kf = daemon.current_kf_id
            assert front_kf is not None
            daemon.memory.graph.add_keyframe("kf_side", _se3_zup((0.0, 0.0, 0.0), -math.pi / 2.0))
            lm_chair = handle_observe_landmark(
                lm_ctx, ToolCall("lm_ch", "observe_landmark", {"label": "armchair", "bearing_deg": 0.0})
            )
            self.assertTrue(lm_chair.payload["grounded"])
            daemon.memory.add_or_fuse_object(
                label="armchair",
                keyframe_id="kf_side",
                local_xyz=[0.0, 2.0, 0.88],
                confidence=0.9,
                producer="sam3_depth_grounded",
            )
            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="armchair",
                stop_radius_m=4.0,
                pre_stop_sensor_gate=False,
            )
            ver_res = verifier(ToolCall("f_prov", "finish_task", {"target": "armchair"}))
            self.assertFalse(ver_res.allowed)

            # 3. 连续 10 帧融合后，第 10 帧仍保留在 keyframe_local_obs 且 sync_poses 时必须重投影第 10 帧坐标
            for idx in range(1, 11):
                kid = f"kf_multi_{idx:02d}"
                daemon.memory.graph.add_keyframe(kid, _se3_zup((0.0, 0.0, 0.0), 0.0))
                daemon.memory.add_or_fuse_object(
                    label="sofa",
                    keyframe_id=kid,
                    local_xyz=[2.0, 0.0, 0.5],
                    confidence=0.9,
                    producer="sam3_depth_grounded",
                )
            sofa_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "sofa")
            sofa_meta = daemon.memory._object_meta[sofa_node.object_id]
            self.assertIn("kf_multi_10", sofa_meta.keyframe_local_obs)
            daemon.memory.sync_poses(
                {f"kf_multi_{idx:02d}": _se3_zup((4.0, 0.0, 0.0), 0.0) for idx in range(1, 11)}
            )
            self.assertAlmostEqual(sofa_meta.keyframe_verified_obs["kf_multi_10"][1][0], 6.0, places=3)


if __name__ == "__main__":
    unittest.main()
