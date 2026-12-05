"""B1 + B3 + B4 整合与 2×2 消融流水线纯 CPU 单元测试。"""

from __future__ import annotations

from contextlib import nullcontext
import copy
import fcntl
import gzip
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
from embodied_navigation.agent.prompts import build_vlm_region_summarizer
from embodied_navigation.agent.runtime import (
    AssistantTurn,
    EmbodiedAgentRuntime,
    PrefixStableContextManager,
    StrictIngestParityError,
    ToolCall,
    ToolSpec,
    TurnUsage,
)
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    backproject_bearing_depth_to_body_xyz,
    backproject_pixel_3d,
    build_agent_tools,
    measure_detection_foreground_depth_m,
    replay_run_directory,
    resolve_ingest_and_surround_modes,
)
from embodied_navigation.agent.tools.embodied_tools.context import _ToolContext
from embodied_navigation.agent.tools.embodied_tools.memory_vision import (
    _VLM_KEYFRAME_WHITELIST,
    _VLM_OBJECT_WHITELIST,
    handle_observe_landmark,
    handle_query_world,
)
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping import (
    EDGE_APPEARANCE_CROSS_VIEW,
    CausalMemoryLedger,
    DeferredScanDiscovery,
    HierarchicalMemoryStore,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    RegionArchiveEntry,
    TreeGraphRetriever,
    backproject_depth_16bit_to_points,
    extract_rgbd_surface_voxels,
)
from embodied_navigation.planning.exploration.habitat_memory_runner.occupancy_grid import (
    DepthOccupancyGrid,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    DoorwayEdge,
    StairEdge,
    KeyframeSceneGraph,
)
from embodied_navigation.perception.vision_tools import GroundedDetection, VisionDetection, ground_mask_with_depth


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
        h, w = int(arr.shape[0]), int(arr.shape[1])
        mask = np.zeros((h, w), dtype=bool)
        r0, r1 = min(h, 26), min(h, 38)
        c0, c1 = min(w, 26), min(w, 38)
        if r1 > r0 and c1 > c0:
            mask[r0:r1, c0:c1] = True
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
                    iv_arg = self.kw.get("ingest_views", "front")
                    obs_views = ["front"] if iv_arg == "front" else ["front", "right", "back", "left"]
                    return {
                        "observed_ingest_view_names": obs_views,
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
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

            # 验证正常 arm 目录下拒绝跨臂覆写，且缺省 sha256 的清单条目会被默认拒绝
            with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        selected,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=root / "arm_0",
                        chat_client=_FakeClient(),
                        benchmark="objectnav_v2",
                        memory_backend="tree_graph",
                        ingest_views="front",
                        episodes_manifest=manifest_file,
                    )

            bad_sha_manifest = root / "bad_sha_manifest.json"
            bad_man_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
            bad_man_doc["episodes"][0]["episode_sha256"] = ""
            bad_sha_manifest.write_text(json.dumps(bad_man_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                official.select_episodes_from_manifest(loaded_eps, bad_sha_manifest)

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

            # 合法刚体平移 (+5, -3, +1.5) 后，memory.sync_poses 与原 obj 引用必须原地同步偏移
            daemon.reproject_pose_revision({sid: T_shift}, pose_revision=1)
            self.assertIs(daemon.memory.graph.objects[obj.object_id], obj)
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

            # 2. 新物体先在前视由 vlm_depth_grounded 锚定，再在侧视同一物理世界坐标由 sam3_depth_grounded 融合；
            #    当前帧为前视时，STOP 门控不得借用侧视 SAM3 producer 放行前视未验证地标
            front_kf = daemon.current_kf_id
            assert front_kf is not None
            lm_chair = handle_observe_landmark(
                lm_ctx, ToolCall("lm_ch", "observe_landmark", {"label": "armchair", "bearing_deg": 0.0})
            )
            self.assertTrue(lm_chair.payload["grounded"])
            armchair_id = lm_chair.payload["object_id"]
            armchair_world = daemon.memory.graph.objects[armchair_id].world_center_xyz
            kf_side_pose = _se3_zup((0.0, 0.0, 0.88), -math.pi / 2.0)
            daemon.memory.graph.add_keyframe("kf_side", kf_side_pose)
            side_local = (
                np.linalg.inv(kf_side_pose)
                @ np.array([armchair_world[0], armchair_world[1], armchair_world[2], 1.0])
            )[:3]
            side_node, side_fused = daemon.memory.add_or_fuse_object(
                label="armchair",
                keyframe_id="kf_side",
                local_xyz=side_local.tolist(),
                confidence=0.9,
                producer="sam3_depth_grounded",
            )
            self.assertTrue(side_fused)
            self.assertEqual(side_node.object_id, armchair_id)
            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="armchair",
                stop_radius_m=4.0,
                pre_stop_sensor_gate=False,
            )
            ver_res = verifier(ToolCall("f_prov", "finish_task", {"target": "armchair"}))
            self.assertFalse(ver_res.allowed)

            # 同帧保护：在已有 sam3_depth_grounded 验证三元组的关键帧上再调 observe_landmark，不得覆盖传感器来源
            daemon.memory.graph.add_keyframe("kf_same_lock", _se3_zup((0.0, 0.0, 0.88), 0.0))
            daemon.current_kf_id = "kf_same_lock"
            sam_local = list(daemon.memory.graph.objects[armchair_id].local_center_xyz)
            sam_node, _ = daemon.memory.add_or_fuse_object_with_status(
                label="ottoman",
                keyframe_id="kf_same_lock",
                local_xyz=sam_local,
                confidence=0.95,
                producer="sam3_depth_grounded",
            )
            handle_observe_landmark(
                lm_ctx, ToolCall("lm_same_over", "observe_landmark", {"label": "ottoman", "bearing_deg": 0.0})
            )
            ottoman_meta = daemon.memory._object_meta[sam_node.object_id]
            self.assertEqual(ottoman_meta.producer, "sam3_depth_grounded")
            self.assertEqual(ottoman_meta.keyframe_verified_obs["kf_same_lock"][2], "sam3_depth_grounded")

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

    def test_causal_prefix_rejects_backdated_reproject_and_past_sync(self) -> None:
        """验证 reproject_pose_revision 倒流时间戳与 sync_tree_graph_retriever 过去前缀均会被严格拒绝。"""
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            t0 = int(daemon._last_ledger_ts_ns)
            sid = next(iter(daemon._submap_poses_world))

            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=t0,
                )
            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=max(0, t0 - 1),
                )
            self.assertEqual(daemon.pose_revision, 0)
            self.assertEqual(daemon._last_ledger_ts_ns, t0)

            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(as_of_ns=max(0, t0 - 1))

            res_ok = daemon.reproject_pose_revision(
                {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                published_ns=t0 + 100,
            )
            self.assertEqual(res_ok["pose_revision"], 1)
            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(as_of_ns=t0)
            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(pose_revision=0)

    def test_incremental_partial_appearance_sync_A_then_B_then_C(self) -> None:
        """验证外观索引已见 A/B 但仅 A 在当前图中时，B 后续入图仍会补建 (A, B) 跨视角边并随 C 保留。"""
        with tempfile.TemporaryDirectory() as td:
            depth = np.full((32, 32), 2.0, dtype=np.float32)
            depth_path = Path(td) / "d.png"
            from embodied_navigation.localization_mapping.semantic_mapping import save_depth_16bit_png

            save_depth_16bit_png(depth_path, depth, scale_m_per_unit=0.001)
            ledger = CausalMemoryLedger()
            ledger.publish_submap_pose("sm_a", 0, _se3_zup((0.0, 0.0, 0.0), 0.0), published_ns=5)
            ledger.publish_submap_pose("sm_b", 0, _se3_zup((4.0, 0.0, 0.0), 0.0), published_ns=5)
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_a",
                    timestamp_ns=10,
                    frame_id="f_a",
                    submap_id="sm_a",
                    rgb_ref=str(Path(td) / "a.png"),
                    depth_16bit_png_ref=str(depth_path),
                    depth_scale_m_per_unit=0.001,
                    extrinsic_ver="v1",
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_b",
                    timestamp_ns=20,
                    frame_id="f_b",
                    submap_id="sm_b",
                    rgb_ref=str(Path(td) / "b.png"),
                    depth_16bit_png_ref=str(depth_path),
                    depth_scale_m_per_unit=0.001,
                    extrinsic_ver="v1",
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            vec = [1.0, 0.0, 0.0, 0.0]
            ledger.attach_appearance_embedding("obs_a", "f_a", "siglip", vec, produced_ns=11)
            ledger.attach_appearance_embedding("obs_b", "f_b", "siglip", vec, produced_ns=21)

            ret = TreeGraphRetriever()
            # 模拟外部分步调用：appearance_index 先看见 t<=25 的 B，但 graph 只同步了 t<=15 的 A
            ret.appearance_index.sync_from_ledger(ledger, as_of_ns=25)
            ret.sync_from_sources(ledger, as_of_ns=15)
            self.assertIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)

            # B 在 t=25 正式入图后必须补建 A<->B 边并清除待补建标记；随后引入 C 亦不得丢失 A<->B 边
            ret.sync_from_sources(ledger, as_of_ns=25)
            self.assertNotIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)
            ab_edges = [
                e
                for e in ret.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and {e.src_id, e.dst_id} == {"obs:obs_a", "obs:obs_b"}
            ]
            self.assertGreaterEqual(len(ab_edges), 1)
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_c",
                    timestamp_ns=30,
                    frame_id="f_c",
                    submap_id="sm_a",
                    rgb_ref=str(Path(td) / "c.png"),
                    depth_16bit_png_ref=str(depth_path),
                    depth_scale_m_per_unit=0.001,
                    extrinsic_ver="v1",
                    T_submap_obs=_se3_zup((1.0, 0.0, 0.0), 0.0),
                )
            )
            ret.sync_from_sources(ledger, as_of_ns=35)
            ab_after_c = [
                e
                for e in ret.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and {e.src_id, e.dst_id} == {"obs:obs_a", "obs:obs_b"}
            ]
            self.assertGreaterEqual(len(ab_after_c), 1)

    def test_reproject_pose_revision_atomic_rollback_and_local_update_replay(self) -> None:
        """验证提交阶段局部更新失败时全状态零污染回滚，以及成功提交的非刚体更新在后续图重建时保留。"""
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=_TrackingVisionClient(),
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            daemon.sync_tree_graph_retriever()
            sid = next(iter(daemon._submap_poses_world))
            kf_before = {k: v.copy() for k, v in daemon.memory.graph.keyframe_poses.items()}
            ts_before = int(daemon._last_ledger_ts_ns)
            inst_nids = sorted(n for n in daemon.tree_retriever.voxel_index._entities if n.startswith("inst:"))  # type: ignore[union-attr]
            target_nid = inst_nids[0]

            # 注入会在提交阶段 on_loop_closure 中抛出异常的非法局部更新，验证全状态零污染回滚
            with self.assertRaises((ValueError, TypeError)):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((2.5, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    non_rigid_local_updates={target_nid: (sid, [1.0, 2.0])},
                )
            self.assertEqual(daemon.pose_revision, 0)
            self.assertEqual(daemon._last_ledger_ts_ns, ts_before)
            self.assertEqual(daemon.causal_ledger.resolve_submap_pose(sid).pose_revision, 0)  # type: ignore[union-attr]
            for kid, pose_mat in kf_before.items():
                self.assertTrue(np.allclose(daemon.memory.graph.keyframe_poses[kid], pose_mat, atol=1e-9))

            # 合法非刚体局部更新提交后，即使后续摄入新帧触发全前缀重建，也必须完整重放并保持外观零重算
            daemon.reproject_pose_revision(
                {sid: _se3_zup((2.5, 0.0, 0.0), 0.0)},
                pose_revision=1,
                non_rigid_local_updates={target_nid: (sid, [0.5, 0.75, 0.0])},
            )
            sim.agents[0].pos_hab = (1.5, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="table")
            daemon.sync_tree_graph_retriever()
            replayed_snap = daemon.tree_retriever.graph._nodes[target_nid].resolve_snapshot()  # type: ignore[union-attr]
            self.assertIsNotNone(replayed_snap)
            self.assertTrue(np.allclose(replayed_snap.world_xyz, (3.0, 0.75, 0.0), atol=1e-5))  # type: ignore[union-attr]
            self.assertEqual(daemon.tree_retriever.appearance_index.recompute_count, 0)  # type: ignore[union-attr]

    def test_belief_confirm_without_new_label_and_legacy_unknown_triple_rejected(self) -> None:
        """验证无新标签确认会清除 refuted_labels，且历史缺省 producer 三元组统一降为 unknown 并被拒绝。"""
        graph = KeyframeSceneGraph()
        graph.add_keyframe("kf1", _se3_zup((0.0, 0.0, 0.0), 0.0))
        mem = HierarchicalMemoryStore(graph)
        node, status = mem.add_or_fuse_object_with_status(
            label="chair", keyframe_id="kf1", local_xyz=[1.0, 0.0, 0.0], producer="sam3_depth_grounded"
        )
        self.assertEqual(status, "created")
        mem.update_object_belief(node.object_id, status="refuted", note="wrong_guess")
        mem.update_object_belief(node.object_id, status="confirmed", note="reverified")
        self.assertEqual(mem._object_meta[node.object_id].refuted_labels, ())
        node2, status2 = mem.add_or_fuse_object_with_status(
            label="chair", keyframe_id="kf1", local_xyz=[1.0, 0.0, 0.0], producer="sam3_depth_grounded"
        )
        self.assertEqual(status2, "fused")
        self.assertEqual(node2.object_id, node.object_id)

        # 构造缺省三元组 producer 的历史序列化 JSON，反序列化后不得继承对象级 sam3 身份
        serialized = mem.to_dict()
        raw_entry = serialized["object_meta"][node.object_id]["keyframe_verified_obs"]["kf1"]
        del raw_entry["producer"]
        restored = HierarchicalMemoryStore.from_dict(serialized)
        self.assertEqual(restored._object_meta[node.object_id].keyframe_verified_obs["kf1"][2], "unknown")
        ver = restored.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_label="chair",
            stop_radius_m=2.0,
            require_current_keyframe_id="kf1",
            excluded_producers=("opencode_vlm", "opencode_vlm_unverified", "agent_relabeled", "unknown"),
        )
        self.assertFalse(ver.allowed)

    def test_live_delta_emit_timestamp_and_6dof_stop_surface_consistency(self) -> None:
        """验证实时 delta emit_at_ns 严格领先已封存账本时刻，且 6-DoF 俯仰相机在缓存/栅格/掩码/STOP 门控上一致。"""
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=_TrackingVisionClient(),
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t0 = int(daemon._last_ledger_ts_ns)
            res_live = daemon.query_world_memory("table", robot_xyz=[0.0, 0.0, 0.0])
            self.assertGreater(res_live["emitted_deltas_count"], 0)
            last_delta = daemon.tree_retriever.delta_stream._events[-1]  # type: ignore[union-attr]
            self.assertGreater(last_delta.learned_ns, t0)
            self.assertEqual(daemon._last_delta_emit_ns, last_delta.learned_ns)

            # 即使刚触发增量事件，后续摄入新帧的时间戳仍必须严格高于 _last_delta_emit_ns
            sim.agents[0].pos_hab = (0.8, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertGreater(daemon._last_ledger_ts_ns, daemon._last_delta_emit_ns)

            # 俯仰 20 度（绕 +Y 正向低头）相机：验证 run_contrastive_vision 在机体位姿不变但相机高度/外参变化时立即作废旧缓存，
            # 且 DepthOccupancyGrid / ground_mask_with_depth / measure_detection_foreground_depth_m 水平距离完全一致
            pitch_rad = math.radians(20.0)
            cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
            R_pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
            T_base_opt = np.array(
                [[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.4], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            T_bc_tilt = np.eye(4, dtype=np.float64)
            T_bc_tilt[:3, :3] = R_pitch @ T_base_opt[:3, :3]
            T_bc_tilt[:3, 3] = T_base_opt[:3, 3]
            h_img, w_img = 64, 64
            K_tilt = daemon._build_camera_K(np.empty((h_img, w_img), dtype=np.uint8), has_sensor_pose=True)
            depth_tilt = np.full((h_img, w_img), 8.0, dtype=np.float32)
            depth_tilt[26:38, 26:38] = 3.0
            mask = np.zeros((h_img, w_img), dtype=bool)
            mask[29:35, 29:35] = True
            det = VisionDetection(label="chair", score=0.9, box_xyxy=(29.0, 29.0, 35.0, 35.0), mask=mask)
            gm = ground_mask_with_depth(
                mask, depth_tilt, K=K_tilt, T_body_cam_optical=T_bc_tilt, camera_height_m=1.4
            )
            self.assertIsNotNone(gm)
            stop_horiz = measure_detection_foreground_depth_m(
                depth_tilt, det, K=K_tilt, T_body_cam_optical=T_bc_tilt, percentile=50.0
            )
            naive_horiz = measure_detection_foreground_depth_m(depth_tilt, det, percentile=50.0)
            self.assertIsNotNone(stop_horiz)
            self.assertIsNotNone(naive_horiz)
            expected_horiz = math.hypot(gm["local_xyz"][0], gm["local_xyz"][1])  # type: ignore[index]
            self.assertAlmostEqual(float(stop_horiz), expected_horiz, delta=0.02)  # type: ignore[arg-type]
            # 未传入 6-DoF 外参时水平模型误算为 ~3.0m（误差 > 0.15m），传入后与 3D 反投影精确一致
            self.assertGreater(abs(float(naive_horiz) - expected_horiz), 0.15)  # type: ignore[arg-type]

            # 占据栅格对同一俯仰深度图所投射线障碍距也应匹配同一 3D 水平投影距离
            grid = DepthOccupancyGrid(resolution_m=0.1, body_width_m=0.4, camera_height_m=1.4)
            grid.update(depth_tilt, (0.0, 0.0, 0.0), 0.0, camera_height_m=1.4, K=K_tilt, T_body_cam_optical=T_bc_tilt)
            sweep = grid.swept_clearance((0.0, 0.0, 0.0), 0.0, max_range_m=5.0)
            self.assertIsNotNone(sweep["obstacle_m"])
            self.assertAlmostEqual(float(sweep["obstacle_m"]), expected_horiz, delta=0.15)

            # 模拟 sensor_states 俯仰角改变而机体 pose 不变：run_contrastive_vision 不得复用旧缓存
            daemon.current_kf_id = daemon.current_kf_id
            daemon.run_contrastive_vision(["chair"], active_target="chair")
            # 将 sim 的 sensor_states 替换为一个带 0.999 m 新高度（body pose 不变）的 agent
            orig_get_state = sim.agents[0].get_state
            def _raised_cam_state() -> _AgentStateObj:
                st = orig_get_state()
                for v in st.sensor_states.values():  # type: ignore[attr-defined]
                    v.position = np.array([st.position[0], st.position[1] + 1.35, st.position[2]], dtype=np.float32)
                return st
            sim.agents[0].get_state = _raised_cam_state  # type: ignore[method-assign]
            old_kf = daemon.current_kf_id
            daemon.run_contrastive_vision(["chair"], active_target="chair")
            self.assertNotEqual(daemon.current_kf_id, old_kf)

    def test_vlm_strict_whitelist_observed_views_and_crashed_valid_gt_parity(self) -> None:
        """验证 VLM 严交集白名单、实测入库视角上报、以及混合无效真值与崩溃/413 桶的在线离线 1:1 对账。"""
        self.assertEqual(
            _VLM_OBJECT_WHITELIST,
            frozenset({"object_id", "label", "keyframe_id", "world_xyz", "coarse_score", "description", "distance_m", "prob"}),
        )
        self.assertEqual(
            _VLM_KEYFRAME_WHITELIST,
            frozenset({"keyframe_id", "pose_xyz", "coarse_score", "distance_m"}),
        )

        # 验证 tree_graph 与 legacy 在 handle_query_world 返回给 VLM 的对象/关键帧键集完全一致
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            res_keys: dict[str, tuple[set[str], set[str]]] = {}
            for mb in ("legacy", "tree_graph"):
                sub_dir = Path(td) / mb
                daemon = HabitatWorldDaemon(
                    sim=sim,
                    output_dir=sub_dir,
                    memory_backend=mb,
                    ingest_views="surround4",
                    vision_client=_TrackingVisionClient(),
                )
                ret_ing = daemon.ingest_sensor_frame(
                    force_keyframe=True, run_baseline_vision=True, active_target="chair"
                )
                self.assertEqual(set(ret_ing["ingested_views"]), {"front", "right", "back", "left"})
                self.assertEqual(daemon.observed_ingest_view_names, {"front", "right", "back", "left"})
                ctx = _ToolContext(
                    daemon=daemon,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                    step_stairs_fn=None,
                    record_zone_annotation_fn=None,
                    out_root=sub_dir,
                    frames_dir=sub_dir / "frames",
                    surround_norm="separate4",
                    map_feed_norm="global_only",
                    approach_norm="standard",
                    cam_hfov_deg=90.0,
                    turn_step_val=30.0,
                    frame_store=ObservationFrameStore(),
                )
                tr = handle_query_world(ctx, ToolCall("qw_eq", "query_world", {"query": "chair"}))
                obj_keys = set(tr.payload["top_objects"][0].keys())  # type: ignore[index]
                kf_keys = set(tr.payload["top_keyframes"][0].keys())  # type: ignore[index]
                self.assertTrue(obj_keys.issubset(_VLM_OBJECT_WHITELIST))
                self.assertTrue(kf_keys.issubset(_VLM_KEYFRAME_WHITELIST))
                res_keys[mb] = (obj_keys, kf_keys)
            self.assertEqual(res_keys["legacy"], res_keys["tree_graph"])

            # 在线汇总 vs 离线 replay_run_directory 混合 valid_gt=False 崩溃 episode 与 http_413 子任务分母对账
            run_dir = Path(td) / "parity_mix"
            (run_dir / "episodes" / "00801").mkdir(parents=True, exist_ok=True)
            ep_ok = {
                "status": "ok",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_ok",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "subtasks_count": 2,
                "episode_all_subtasks_sr_1_0m": 0.0,
                "episode_all_subtasks_sr_0_25m": 0.0,
                "subtasks": [
                    {
                        "subtask_id": "sub_1",
                        "target_category": "chair",
                        "valid_gt": True,
                        "stop_called": True,
                        "termination_reason": "task_finished",
                        "optimal_geodesic_m": 2.0,
                        "traveled_m": 2.0,
                        "end_viewpoint_geodesic_m": 0.08,
                        "min_viewpoint_geodesic_m": 0.08,
                        "end_euclidean_m": 0.08,
                        "min_euclidean_m": 0.08,
                    },
                    {
                        "subtask_id": "sub_2",
                        "target_category": "table",
                        "valid_gt": True,
                        "stop_called": False,
                        "termination_reason": "http_413_payload_too_large",
                        "optimal_geodesic_m": 3.0,
                        "traveled_m": 1.0,
                        "end_viewpoint_geodesic_m": 2.5,
                        "min_viewpoint_geodesic_m": 2.5,
                        "end_euclidean_m": 2.5,
                        "min_euclidean_m": 2.5,
                    },
                ],
            }
            ep_crashed = {
                "status": "crashed",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_crash",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "error": "worker_crash",
                "subtasks_count": 2,
                "subtasks": [
                    {"subtask_id": "sub_1", "valid_gt": False, "termination_reason": "worker_crash"},
                    {"subtask_id": "sub_2", "valid_gt": True, "termination_reason": "worker_crash"},
                ],
            }
            (run_dir / "episodes" / "00801" / "ep_ok.json").write_text(json.dumps(ep_ok), encoding="utf-8")
            (run_dir / "episodes" / "00801" / "ep_crash.json").write_text(json.dumps(ep_crashed), encoding="utf-8")
            (run_dir / "manifest.json").write_text(
                json.dumps({
                    "planned_subtasks": [
                        {"benchmark": "objectnav_v2", "scene_id": ep_ok["scene_id"], "episode_id": "ep_ok", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_ok.json"},
                        {"benchmark": "objectnav_v2", "scene_id": ep_ok["scene_id"], "episode_id": "ep_ok", "subtask_id": "sub_2", "report_path": "episodes/00801/ep_ok.json"},
                        {"benchmark": "objectnav_v2", "scene_id": ep_crashed["scene_id"], "episode_id": "ep_crash", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_crash.json"},
                        {"benchmark": "objectnav_v2", "scene_id": ep_crashed["scene_id"], "episode_id": "ep_crash", "subtask_id": "sub_2", "report_path": "episodes/00801/ep_crash.json"},
                    ]
                }),
                encoding="utf-8",
            )
            online_sum = official.summarize_official_benchmark_records(
                [ep_ok, ep_crashed], benchmark="objectnav_v2", total_target_episodes=2
            )
            offline_rep = replay_run_directory(run_dir)
            off_col = offline_rep["splits"]["all"]["overall"]["columns"]["vp_geo_0_1m"]
            on_col = online_sum["vp_geo_0_1m"]
            # 分母应为: ok_included(1) + http_413_crashed(1) + crashed_valid_gt(1) = 3；crashed episode 中 valid_gt=False 的不计入
            self.assertEqual(on_col["n_valid_gt_with_crashed"], 3)
            self.assertEqual(off_col["n_valid_gt_with_crashed"], 3)
            self.assertEqual(on_col["sr_completed_ok"], off_col["sr_completed_ok"])
            self.assertEqual(on_col["sr_including_crashed"], off_col["sr_including_crashed"])
            self.assertEqual(offline_rep["splits"]["all"]["overall"]["n_crashed"], 2)

    def test_delta_clock_local_override_and_historical_deferred_scan(self) -> None:
        """验证 delta 时钟回流拦截、局部修正时间戳旁路拒绝、以及历史 deferred_scan 不调实时分割器。"""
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
            t0 = int(daemon._last_ledger_ts_ns)
            res_live = daemon.query_world_memory("table", robot_xyz=[0.0, 0.0, 0.0])
            self.assertGreater(res_live["emitted_deltas_count"], 0)
            t_delta = int(daemon._last_delta_emit_ns)
            self.assertGreater(t_delta, t0)
            sid = next(iter(daemon._submap_poses_world))

            # P0-1: 即使 published_ns > t0，只要 <= _last_delta_emit_ns 也必须拒绝；且 3 元组不得覆盖批次时间
            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=t_delta,
                )
            inst_nids = sorted(n for n in daemon.tree_retriever.voxel_index._entities if n.startswith("inst:"))  # type: ignore[union-attr]
            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=t_delta + 100,
                    non_rigid_local_updates={inst_nids[0]: (sid, [0.1, 0.2, 0.0], t0)},
                )

            # 推进到 t1 后对历史 t0 调 deferred_scan_keyframes：segment_calls 不得增加且只返因果账本历史记录
            daemon.reproject_pose_revision(
                {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                published_ns=t_delta + 100,
            )
            sim.agents[0].pos_hab = (2.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="table")
            seg_before = vis.segment_calls
            hist_hits, _ = daemon.deferred_scan_keyframes(
                "table",
                [{"keyframe_id": "kf_0001"}],
                as_of_ns=t0,
                pose_revision=0,
            )
            self.assertEqual(vis.segment_calls, seg_before)
            self.assertEqual(len(hist_hits), 1)
            self.assertEqual(hist_hits[0]["backend"], "causal_ledger_prefix")
            self.assertLessEqual(int(hist_hits[0]["learned_ns"]), t0)

    def test_partial_pair_eviction_and_sandbox_identity_rollback(self) -> None:
        """验证部分可见跨视角分段边淘汰不留死边、原引用与只读属性保持、以及前缀孤立重放与失败重试。"""
        with tempfile.TemporaryDirectory() as td:
            depth = np.full((32, 32), 2.0, dtype=np.float32)
            depth_path = Path(td) / "d.png"
            from embodied_navigation.localization_mapping.semantic_mapping import (
                InstanceObservationLink,
                save_depth_16bit_png,
            )

            save_depth_16bit_png(depth_path, depth, scale_m_per_unit=0.001)
            ledger = CausalMemoryLedger()
            ledger.publish_submap_pose("sm_a", 0, _se3_zup((0.0, 0.0, 0.0), 0.0), published_ns=5)
            ledger.publish_submap_pose("sm_b", 0, _se3_zup((4.0, 0.0, 0.0), 0.0), published_ns=5)
            for oid, sid, ts in (("obs_a", "sm_a", 10), ("obs_b", "sm_b", 20), ("obs_c", "sm_b", 30)):
                ledger.record_observation(
                    ImmutableObservation(
                        observation_id=oid,
                        timestamp_ns=ts,
                        frame_id=f"f_{oid}",
                        submap_id=sid,
                        rgb_ref=str(Path(td) / f"{oid}.png"),
                        depth_16bit_png_ref=str(depth_path),
                        depth_scale_m_per_unit=0.001,
                        extrinsic_ver="v1",
                        T_submap_obs=np.eye(4, dtype=np.float64),
                    )
                )
            # obs_a ([0.9, 0.43589, 0, 0]) 与 obs_b ([1, 0, 0, 0]) 相似度 0.90 >= 0.82；
            # 先同步 t=22 使 obs:obs_a 与 obs:obs_b 入图并建立 t0=21 第一段边，再注入一个端点尚未入图的未来绑定，
            # 触发部分可见（_pair_edges 保留第 1 段边且 _pending_appearance_pairs 登记待补建）。
            ledger.attach_appearance_embedding("obs_a", "f_obs_a", "siglip", [0.9, math.sqrt(1.0 - 0.81), 0.0, 0.0], produced_ns=11)
            ledger.attach_appearance_embedding("obs_b", "f_obs_b", "siglip", [1.0, 0.0, 0.0, 0.0], produced_ns=21)
            ledger.attach_appearance_embedding("obs_c", "f_obs_c", "siglip", [0.99, math.sqrt(1.0 - 0.99**2), 0.0, 0.0], produced_ns=31)

            ret = TreeGraphRetriever()
            ret.sync_from_sources(ledger, as_of_ns=22, max_cross_view_neighbors=1)
            ret.appearance_index.sync_from_ledger(
                ledger,
                as_of_ns=25,
                entity_by_observation={"obs_b": (23, "inst:missing")},
            )
            ret._build_appearance_cross_view_edges(min_similarity=0.82, max_neighbors=1)
            self.assertIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)
            self.assertTrue(len(ret._pair_edges.get(("obs_a", "obs_b"), set())) >= 1)

            # 提高相似度阈值触发 (obs_a, obs_b) 淘汰时，第 1 段边与待补建标记必须彻底清除，不留死边
            ret.sync_from_sources(
                ledger,
                as_of_ns=25,
                appearance_edge_threshold=0.95,
                max_cross_view_neighbors=1,
            )
            ab_leftover = [
                e for e in ret.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and "obs_a" in e.edge_id and "obs_b" in e.edge_id
            ]
            self.assertEqual(ab_leftover, [])
            self.assertNotIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)

            # legacy 模式拒绝局部更新；tree_graph 保持原 memory/appearance_index 引用与只读标志并在提交期失败回滚
            sim = _SurroundDummySim()
            leg_d = HabitatWorldDaemon(sim=sim, output_dir=Path(td) / "leg", memory_backend="legacy")
            leg_d.ingest_sensor_frame(force_keyframe=True, active_target="table")
            leg_sid = next(iter(leg_d._submap_poses_world))
            with self.assertRaises(ValueError):
                leg_d.reproject_pose_revision(
                    {leg_sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    non_rigid_local_updates={"inst:x": (leg_sid, [1.0, 0.0, 0.0])},
                )

            tg_d = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td) / "tg",
                memory_backend="tree_graph",
                vision_client=_TrackingVisionClient(),
            )
            tg_d.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            tg_d.sync_tree_graph_retriever()
            mem_ref = tg_d.memory
            graph_ref = tg_d.memory.graph
            app_ref = tg_d.tree_retriever.appearance_index  # type: ignore[union-attr]
            sid = next(iter(tg_d._submap_poses_world))
            inst_nid = sorted(n for n in tg_d.tree_retriever.voxel_index._entities if n.startswith("inst:"))[0]  # type: ignore[union-attr]

            # 注入沙箱同步尾部崩溃：必须 0 污染回滚且允许同修订号重试
            with patch.object(TreeGraphRetriever, "on_loop_closure", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    tg_d.reproject_pose_revision(
                        {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                        pose_revision=1,
                        non_rigid_local_updates={inst_nid: (sid, [0.4, 0.5, 0.0])},
                    )
            self.assertEqual(tg_d.pose_revision, 0)
            self.assertEqual(tg_d._applied_local_updates, [])

            res = tg_d.reproject_pose_revision(
                {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                non_rigid_local_updates={inst_nid: (sid, [0.4, 0.5, 0.0])},
            )
            t1 = int(res["as_of_ns"])
            self.assertIs(tg_d.memory, mem_ref)
            self.assertIs(tg_d.memory.graph, graph_ref)
            self.assertIs(tg_d.tree_retriever.appearance_index, app_ref)  # type: ignore[union-attr]
            for entry in app_ref._entries.values():
                self.assertFalse(entry.vector.flags.writeable)

            # 后续再升级到 rev=2 修改局部坐标，但孤立历史回放 (t1, rev=1) 仍只见 [2.4, 0.5, 0.0]
            tg_d.reproject_pose_revision(
                {sid: _se3_zup((3.0, 0.0, 0.0), 0.0)},
                pose_revision=2,
                non_rigid_local_updates={inst_nid: (sid, [9.0, 9.0, 0.0])},
            )
            iso_ret, _ = tg_d._build_isolated_prefix_retriever(t1, 1)
            snap_t1 = iso_ret.graph._nodes[inst_nid].resolve_snapshot(as_of_ns=t1, pose_revision=1)
            self.assertIsNotNone(snap_t1)
            self.assertTrue(np.allclose(snap_t1.world_xyz, (2.4, 0.5, 0.0), atol=1e-5))  # type: ignore[union-attr]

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
            save_depth_16bit_png(png64, np.full((64, 64), 2.0, dtype=np.float32), scale_m_per_unit=0.001)
            save_depth_16bit_png(png32, np.full((32, 32), 2.0, dtype=np.float32), scale_m_per_unit=0.001)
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
                ("overflow_K", {"height": 64, "width": 64, "K": [[10**400, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]], "T_body_cam_optical": base_t_bc, "camera_convention": "pinhole_optical"}, png64),
            ):
                h_bad = _build_single_frame_hybrid(f_tag, f_meta, f_png)
                self.assertEqual(h_bad.raw_points_count, 0, msg=f"expected raw_points_count==0 for {f_tag}")
                self.assertEqual(h_bad.objects, [])
                self.assertEqual(h_bad.planar_patches, [])

            # 实时 deferred_scan_keyframes 遇溢出 K（10**400）或形状错位时仍落盘 2D 发现并通过 handle_query_world 召回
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
            d_pure_2d.deferred_scan_keyframes("toaster", [{"keyframe_id": kf_only}], max_kfs=1)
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

    def test_audit_182_causal_topology_matching_depth_resume_and_verifier_gates(self) -> None:
        """覆盖 #182 全部反例：rev=0 失败回滚、微米级拓扑精度与时间保留、删除重挂时序、四级召回、续跑篡改与实时损坏深度拒停。"""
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

            # 2) 微小拓扑变更（0.9 -> 0.900001 及 end_xyz 1e-6）不可被 round(...,5) 或 _edge_at 合并抹平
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

            # 3a) A -> B 后再摄入无关帧 C 重建 hybrid_store，A/B 骨架边必须保持各自原始发布时间（< t3）
            d3a = HabitatWorldDaemon(
                sim=_SurroundDummySim(use_sensor_states=True),
                output_dir=root / "d3a",
                vision_client=None,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            d3a.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            k1 = d3a.current_kf_id or ""
            d3a.sim.agents[0].pos_hab = (0.0, 0.0, -2.0)
            d3a.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            k2 = d3a.current_kf_id or ""
            d3a.memory.graph.stairs.append(
                StairEdge(
                    edge_id="stair_A",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=(k1, k2),
                    start_xyz=(0.0, 0.0, 0.0),
                    end_xyz=(0.0, 2.0, 1.5),
                )
            )
            d3a.sync_tree_graph_retriever()
            assert d3a.tree_retriever is not None
            ts_a = int(d3a.tree_retriever.graph._edges["topo_skel:stair_stair_A"].learned_ns)
            d3a.memory.graph.stairs.append(
                StairEdge(
                    edge_id="stair_B",
                    from_floor="floor_1",
                    to_floor="floor_2",
                    keyframe_ids=(k1, k2),
                    start_xyz=(0.0, 2.0, 1.5),
                    end_xyz=(0.0, 4.0, 3.0),
                )
            )
            d3a.sync_tree_graph_retriever()
            ts_b = int(d3a.tree_retriever.graph._edges["topo_skel:stair_stair_B"].learned_ns)
            saved_stairs_3a = list(d3a.memory.graph.stairs)
            d3a.sim.agents[0].pos_hab = (0.0, 0.0, -4.0)
            d3a.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False, active_target="chair")
            # 手动注入的测试楼梯不经真实楼层高差生成，ingest_sensor_frame 重建拓扑后予以恢复以专注验证脏库重建对旧边时钟的影响
            d3a.memory.graph.stairs = saved_stairs_3a
            t3 = int(d3a._last_ledger_ts_ns)
            d3a.sync_tree_graph_retriever()
            self.assertEqual(int(d3a.tree_retriever.graph._edges["topo_skel:stair_stair_A"].learned_ns), ts_a)
            self.assertEqual(int(d3a.tree_retriever.graph._edges["topo_skel:stair_stair_B"].learned_ns), ts_b)
            self.assertLess(ts_a, t3)
            self.assertLess(ts_b, t3)
            iso_3a, _ = d3a._build_isolated_prefix_retriever(t3, 0)
            self.assertEqual(int(iso_3a.graph._edges["topo_skel:stair_stair_A"].learned_ns), ts_a)
            self.assertEqual(int(iso_3a.graph._edges["topo_skel:stair_stair_B"].learned_ns), ts_b)

            # 3b) t1 建 stair_A -> t2 删 stair_A -> t3 在 kf_A 上新建实例，绝不可重放时写回已删骨架次级父链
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
                        goals=(
                            official.OfficialGoalObject(
                                object_id="g2",
                                category="chair",
                                position_hab=(0.0, 0.0, -2.0),
                                view_points_hab=((0.0, 0.0, -2.0),),
                            ),
                        ),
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
                # (a) 删 valid_gt 必须触发重跑
                d_del_vgt = copy.deepcopy(base_doc)
                d_del_vgt["subtasks"][0].pop("valid_gt")
                art6.write_text(json.dumps(d_del_vgt), encoding="utf-8")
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
                self.assertEqual(_ResumeRunner.runs, 2)

                # (b) 篡改子任务 headline_metrics.sr 必须触发重跑
                d_hl = json.loads(art6.read_text(encoding="utf-8"))
                d_hl["subtasks"][0]["headline_metrics"]["sr"] = 0.0
                art6.write_text(json.dumps(d_hl), encoding="utf-8")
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
                self.assertEqual(_ResumeRunner.runs, 3)

                # (c) 篡改整集 episode_all_subtasks_sr_1_0m 必须触发重跑
                d_epsr = json.loads(art6.read_text(encoding="utf-8"))
                d_epsr["episode_all_subtasks_sr_1_0m"] = 1.0
                art6.write_text(json.dumps(d_epsr), encoding="utf-8")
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
                self.assertEqual(_ResumeRunner.runs, 4)

                # (d) 含 10**500 溢出数值的损坏 JSON 不得崩溃批量运行，直接重跑该 episode
                art6.write_text(
                    '{"status":"ok","scene_id":' + json.dumps(str(ep_scene))
                    + ',"episode_id":"ep_6","subtasks":[{"subtask_id":"sub_1","valid_gt":true,"stop_called":true,"optimal_geodesic_m":'
                    + ("9" * 500) + '}]}',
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
                self.assertEqual(_ResumeRunner.runs, 5)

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
            sv = ObjectNavFinishVerifier(
                daemon=d8,
                target_category="chair",
                stop_radius_m=1.2,
                stop_advances_subtask=False,
                pre_stop_sensor_gate=True,
                max_surface_distance_m=1.5,
            )
            for bad_arr in (np.ones((64, 64), dtype=bool), np.full((64, 64), "bad")):
                sim8.obs["depth_sensor"] = bad_arr  # type: ignore[assignment]
                chk = sv(ToolCall("stop_8", "finish_task", {"target_label": "chair"}))
                self.assertFalse(chk.allowed)
                self.assertEqual(chk.reason, "corrupt_live_depth_for_surface_gate")
                # 移除 _resolve_view_pose_mem 对照第 3 分支也必须直接拒停
                with patch.object(d8, "_resolve_view_pose_mem", None):
                    chk3 = sv(ToolCall("stop_8b", "finish_task", {"target_label": "chair"}))
                    self.assertFalse(chk3.allowed)
                    self.assertEqual(chk3.reason, "corrupt_live_depth_for_surface_gate")


if __name__ == "__main__":
    unittest.main()
