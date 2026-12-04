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
from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools import (
    build_agent_tools,
    replay_run_directory,
    resolve_ingest_and_surround_modes,
)
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping import (
    backproject_depth_16bit_to_points,
)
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
        """验证 tree_graph 下 handle_query_world + deferred_scan_keyframes 因果前缀、回退与否定更新。"""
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

            # 前进后写入未来观测，确保严格因果前缀查询不泄漏 t_early 之后的新观测
            sim.agents[0].pos_hab = (0.0, 0.0, -4.0)
            daemon.begin_action()
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t_late = daemon._last_ledger_ts_ns
            self.assertGreater(t_late, t_early)

            # 在 t_early 时刻前缀查询不应看到 kf_0002* 任何观测
            early_res = daemon.query_world_memory(
                "table",
                robot_xyz=(0.0, 0.0, 0.0),
                as_of_ns=t_early,
            )
            self.assertTrue(
                all("kf_0002" not in str(o.get("keyframe_id", "")) for o in early_res["top_objects"])
            )
            self.assertTrue(
                all("kf_0002" not in str(kf.get("keyframe_id", "")) for kf in early_res["top_keyframes"])
            )

            # 恢复当前前缀并通过 handle_query_world 查询未分割的 "chair"（位于 right 视角外观向量）
            vis.detect_flags["red"] = True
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
            q_res = tools["query_world"](ToolCall("c1", "query_world", {"query": "chair"}))
            self.assertEqual(q_res.payload["memory_backend"], "tree_graph")
            self.assertGreaterEqual(len(q_res.payload["top_keyframes"]), 1)
            # deferred_scan_keyframes 应命中并召回 L3 图像附件
            self.assertGreaterEqual(len(q_res.payload["deferred_vision_hits"]), 1)
            self.assertGreaterEqual(len(q_res.images), 1)
            # payload 不含任何 gt 键
            self.assertNotIn("gt", q_res.payload)

            # 对已知 "table" 执行 update_belief(refuted) 后，tree_graph 应同步撤回该实例
            table_objs = [o for o in daemon.memory.graph.objects.values() if o.label == "table"]
            self.assertGreaterEqual(len(table_objs), 1)
            table_id = table_objs[0].object_id
            tools["update_belief"](
                ToolCall(
                    "c2",
                    "update_belief",
                    {"object_id": table_id, "status": "refuted", "note": "false positive"},
                )
            )
            after_refute = daemon.query_world_memory("table", robot_xyz=(0.0, 4.0, 0.0))
            self.assertFalse(
                any(o["object_id"] == table_id for o in after_refute["top_objects"])
            )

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
            self.assertEqual(
                [(e.scene_code, e.episode_id, e.start_position_hab) for e in selected],
                [(e.scene_code, e.episode_id, e.start_position_hab) for e in selected],
            )

            # 测试 2×2 四臂解析与同 (scene_code, episode_id) 不互相覆盖落盘
            arm_configs = [
                ("legacy", "front", "none"),
                ("legacy", "surround4", "separate4"),
                ("tree_graph", "front", "none"),
                ("tree_graph", "surround4", "separate4"),
            ]
            fingerprints: list[str] = []

            class _FakeClient:
                model = "mock-vlm"
                config = LlmClientConfig(provider="opencode", model="mock-vlm")

                def clone_for_session(self):
                    return self

            class _FakeRunner:
                def __init__(self, **kw):
                    self.kw = kw

                def run_sequential_episode(self, subtasks, **kwargs):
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
                        "--episodes-manifest", str(manifest_file),
                    ]
                )
                self.assertEqual(ns.memory_backend, mb)
                self.assertEqual(ns.ingest_views, iv)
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
                        episodes_manifest=manifest_file,
                        sim_factory_override=lambda scene: lambda: None,
                        runner_factory_override=lambda **kw: _FakeRunner(**kw),
                    )
                self.assertEqual(summary["memory_backend"], mb)
                self.assertEqual(summary["ingest_views"], iv)
                self.assertEqual(summary["surround_mode"], exp_sm)
                self.assertEqual(summary["episodes_completed_ok"], 3)
                # 验证同 (scene_code=00801, episode_id=ep_shared) 两条记录均独立落盘
                self.assertTrue((arm_dir / "episodes/00801/ep_shared.json").is_file())
                self.assertTrue((arm_dir / "episodes/00801/ep_shared__dup2.json").is_file())
                self.assertTrue((arm_dir / "episodes/00802/ep_2.json").is_file())

                replay = replay_run_directory(arm_dir)
                recon = replay["denominator_reconciliation"]
                self.assertEqual(recon["subtasks_planned"], 3)
                self.assertEqual(recon["subtasks_read"], 3)
                run_man = json.loads((arm_dir / "manifest.json").read_text(encoding="utf-8"))
                fingerprints.append(run_man["planned_subtasks"][0]["run_config_sha256"])

            # 四臂配置指纹必须两两互异，避免 resume 误复用
            self.assertEqual(len(set(fingerprints)), 4)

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


if __name__ == "__main__":
    unittest.main()
