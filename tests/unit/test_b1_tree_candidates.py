"""B1 记忆检索自动接入每轮候选的集成测试：tree_graph 臂 M* 候选与 legacy 基线不变性。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import test_b1_b3_b4_integration as _base

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon

_INTERNAL_CANDIDATE_KEYS = {
    "id",
    "kind",
    "xy",
    "z",
    "dist_m",
    "label",
    "object_id",
    "description",
    "obs",
    "blacklisted",
}


class _CountingVisionClient(_base._TrackingVisionClient):
    """统计文本嵌入请求次数，用于验证目标文本向量缓存。"""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.embed_text_calls = 0

    def embed_text(self, text: str) -> tuple[float, ...]:
        self.embed_text_calls += 1
        return super().embed_text(text)


def _build_daemon(
    out_dir: Path,
    *,
    memory_backend: str,
    vision: _base._TrackingVisionClient,
    ingest_views: str = "surround4",
    front_rgb: tuple[int, int, int] | None = None,
) -> tuple[HabitatWorldDaemon, _base._SurroundDummySim]:
    """构造指定记忆后端的最小 CPU 仿真 daemon。"""
    sim = _base._SurroundDummySim(use_sensor_states=True)
    if front_rgb is not None:
        sim.obs["color_sensor"][:] = front_rgb
    daemon = HabitatWorldDaemon(
        sim=sim,
        output_dir=out_dir,
        vision_client=vision,
        memory_backend=memory_backend,
        ingest_views=ingest_views,
    )
    return daemon, sim


def _memory_targets(cands: list[dict]) -> list[dict]:
    """只保留候选中的记忆目标 M* 行。"""
    return [c for c in cands if c.get("kind") == "memory_target"]


class TestTreeGraphCurrentCandidates(unittest.TestCase):
    def test_tree_graph_candidates_query_retriever_and_hide_backend(self) -> None:
        """tree_graph 臂每轮候选自动触发树图检索，返回标准 M* 且不泄露实验臂字段。"""
        with tempfile.TemporaryDirectory() as td:
            vis = _CountingVisionClient(detect_on_red=False)
            daemon, _ = _build_daemon(Path(td), memory_backend="tree_graph", vision=vis)
            daemon.ingest_sensor_frame(
                force_keyframe=True, run_baseline_vision=True, active_target="table"
            )
            embed_calls_before = vis.embed_text_calls
            cands = daemon.current_candidates("chair")
            self.assertGreaterEqual(daemon.total_tree_queries, 1)
            self.assertGreaterEqual(daemon.total_tree_candidate_queries, 1)
            mem = _memory_targets(cands)
            self.assertGreaterEqual(len(mem), 1)
            self.assertEqual([c["id"] for c in mem], [f"M{i}" for i in range(1, len(mem) + 1)])
            for cand in cands:
                self.assertNotIn("memory_backend", cand)
                self.assertTrue(set(cand).issubset(_INTERNAL_CANDIDATE_KEYS))
            # 归一化目标文本向量按标签缓存：同一目标再次生成候选不再请求嵌入服务
            daemon.current_candidates("chair")
            self.assertEqual(vis.embed_text_calls, embed_calls_before + 1)

    def test_tree_graph_keyframe_cross_modal_candidates_legacy_empty(self) -> None:
        """未融合同名 l2 物体时，tree_graph 仍可从高相关历史关键帧产出 M*，legacy 记忆候选为空。"""
        with tempfile.TemporaryDirectory() as td:
            # 前视图为红色：其外观向量与 chair 文本向量一致；本轮不做主动分割，故没有任何 l2 物体
            tree_daemon, sim = _build_daemon(
                Path(td) / "tree",
                memory_backend="tree_graph",
                vision=_base._TrackingVisionClient(),
                ingest_views="front",
                front_rgb=(200, 30, 30),
            )
            tree_daemon.ingest_sensor_frame(
                force_keyframe=True, run_baseline_vision=False, active_target="chair"
            )
            self.assertEqual(len(tree_daemon.memory.graph.objects), 0)
            sim.agents[0].pos_hab = (0.0, 0.0, -2.0)
            mem = _memory_targets(tree_daemon.current_candidates("chair"))
            self.assertGreaterEqual(len(mem), 1)
            self.assertEqual(mem[0]["label"], "chair")
            self.assertEqual(mem[0]["object_id"], "kf:kf_0001")
            self.assertEqual(tree_daemon.total_tree_candidate_queries, 1)

            legacy_daemon, _ = _build_daemon(
                Path(td) / "legacy",
                memory_backend="legacy",
                vision=_base._TrackingVisionClient(),
                ingest_views="front",
                front_rgb=(200, 30, 30),
            )
            legacy_daemon.ingest_sensor_frame(
                force_keyframe=True, run_baseline_vision=False, active_target="chair"
            )
            self.assertEqual(_memory_targets(legacy_daemon.current_candidates("chair")), [])
            self.assertEqual(legacy_daemon.total_tree_candidate_queries, 0)

    def test_legacy_candidates_match_legacy_baseline(self) -> None:
        """legacy 臂候选与旧的扁平 memory_goal_candidates 完全一致且不触发树图检索。"""
        with tempfile.TemporaryDirectory() as td:
            daemon, _ = _build_daemon(
                Path(td),
                memory_backend="legacy",
                vision=_base._TrackingVisionClient(),
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(
                force_keyframe=True, run_baseline_vision=True, active_target="table"
            )
            robot_mem, _, _ = daemon.agent_pose()
            expected = daemon.memory.memory_goal_candidates(
                robot_mem,
                target_label="table",
                standoff_m=min(1.0, daemon.stop_radius_m * 0.5),
            )
            mem = _memory_targets(daemon.current_candidates("table"))
            self.assertEqual(
                [(c["id"], c["object_id"], c["xy"], c["z"]) for c in mem],
                [(c["id"], c["object_id"], c["xy"], c["z"]) for c in expected],
            )
            self.assertEqual(daemon.total_tree_queries, 0)
            self.assertEqual(daemon.total_tree_candidate_queries, 0)


if __name__ == "__main__":
    unittest.main()
