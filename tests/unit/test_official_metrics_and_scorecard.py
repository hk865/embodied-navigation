"""官方评分账本单一事实源：OSR/TE、分段 token 恢复、goal_type 汇总与同模型溯源专项单测。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest import mock

from embodied_navigation.agent.adapters.habitat_official_episodes import (
    OfficialEpisodeSpec,
    OfficialGoalObject,
    OfficialSubtaskGoal,
    _enrich_episode_record,
    summarize_official_benchmark_records,
)
from embodied_navigation.agent.runtime.context import PrefixStableContextManager
from embodied_navigation.agent.runtime.llm_transport import (
    OpenCodeToolChatClient,
    _classify_http_error,
    _extract_outer_http_status,
    _is_content_filter_error,
    _is_retryable_failover_error,
)
from embodied_navigation.agent.runtime.runtime import EmbodiedAgentRuntime
from embodied_navigation.agent.runtime.types import (
    AssistantTurn,
    FinishCheckResult,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnUsage,
)
from embodied_navigation.agent.tools.habitat_scorer import (
    evaluate_subtask_parity,
    replay_run_directory,
)

from llm_transport_test_fixtures import _make_cfg


class TestHabitatScorerAndOfficialMetricsLedger(unittest.TestCase):
    """验证 transport_error 下全轨迹 OSR 保留、精确性区分、模态兜底与账本单一事实源。"""

    def test_transport_error_preserves_full_trajectory_osr_over_false_first_stop_and_unified_te_predicates(
        self,
    ) -> None:
        """首停未达但后续到达后因 TE（SSL / http_503 / truncated_sse_stream）中断，sr=0 但 osr=1。"""
        base_row = {
            "subtask_id": "ep_7_g04",
            "target_category": "chair",
            "valid_gt": True,
            "stop_called": False,
            "first_stop_attempted": True,
            "first_stop_status": "reachable",
            "first_stop_gt_geo_m": 2.4,
            "first_stop_traveled_m": 1.0,
            "first_stop_reached_by_radius": {
                "vp_geo_0_25m": False,
                "vp_geo_1_0m": False,
                "vp_geo_1_8m": False,
            },
            "optimal_geodesic_m": 4.0,
            "traveled_m": 5.2,
            "end_gt_geo_m": 0.044,
            "end_gt_euc_m": 0.35,
            "min_gt_geo_m": 0.044,
            "min_gt_euc_m": 0.35,
            "reached_by_radius": {
                "vp_geo_0_1m": True,
                "vp_geo_0_25m": True,
                "vp_geo_1_0m": True,
                "vp_geo_1_8m": True,
                "dual_gate_1_0m": True,
                "dual_gate_1_8m": True,
            },
            "osr": 1.0,
            "sr": 0.0,
        }
        for term in (
            "transport_error:SSLZeroReturnError:SSLZeroReturnError",
            "http_503",
            "truncated_sse_stream",
            "total_transport_error_budget_exhausted",
        ):
            with self.subTest(termination_reason=term):
                parity = evaluate_subtask_parity(
                    {**base_row, "termination_reason": term},
                    scene_id="00877-4ok3usBNeis",
                )
                self.assertEqual(parity["outcome_bucket"], "crashed")
                self.assertFalse(parity["included"])
                for col in ("vp_geo_0_25m", "vp_geo_1_0m", "dual_gate_1_8m"):
                    self.assertEqual(parity["metrics"][col]["sr"], 0.0)
                    self.assertEqual(parity["metrics"][col]["spl"], 0.0)
                    self.assertEqual(parity["metrics"][col]["osr"], 1.0)
                    self.assertTrue(parity["metrics"][col]["osr_exact"])

        # 入库违规（force_crashed=True）或场景崩溃（scene_status="crashed"）仍必须全量清零
        viol = evaluate_subtask_parity(
            {**base_row, "termination_reason": "transport_error:SSLZeroReturnError"},
            scene_id="00877-4ok3usBNeis",
            force_crashed=True,
        )
        self.assertEqual(viol["metrics"]["vp_geo_0_25m"]["osr"], 0.0)
        scene_crash = evaluate_subtask_parity(
            {**base_row, "termination_reason": "transport_error:SSLZeroReturnError"},
            scene_id="00877-4ok3usBNeis",
            scene_status="crashed",
        )
        self.assertEqual(scene_crash["metrics"]["vp_geo_0_25m"]["osr"], 0.0)

        # 稀疏旧回执（缺 reached_by_radius 和 min_gt_geo_m，首停 False，但终点距离 0.10m）：
        # 全轨迹 OSR 必须取所有可信时间点的逻辑 OR，不得被首停 False 压成 0；双门首停正证据亦须保留
        sparse_row = {
            "subtask_id": "ep_sparse",
            "target_category": "chair",
            "valid_gt": True,
            "stop_called": False,
            "first_stop_attempted": True,
            "first_stop_status": "reachable",
            "first_stop_reached_by_radius": {"vp_geo_0_25m": False, "dual_gate_1_8m": True},
            "first_stop_radius_flags": {"vp_geo_0_25m": False, "dual_gate_1_8m": True},
            "end_gt_geo_m": 0.10,
            "end_gt_euc_m": 2.5,
            "termination_reason": "transport_error:SSLZeroReturnError",
        }
        sparse_p = evaluate_subtask_parity(sparse_row, scene_id="00877-4ok3usBNeis")
        self.assertEqual(sparse_p["metrics"]["vp_geo_0_25m"]["sr"], 0.0)
        self.assertEqual(sparse_p["metrics"]["vp_geo_0_25m"]["osr"], 1.0)
        self.assertFalse(sparse_p["metrics"]["vp_geo_0_25m"]["osr_exact"])
        self.assertEqual(sparse_p["metrics"]["dual_gate_1_8m"]["osr"], 1.0)

        # 纯标量首停距离回放用例（缺逐半径表、首停 flags、min_gt_geo_m，仅 first_stop_gt_geo_m=0.10m）
        scalar_only_row = {
            "subtask_id": "ep_scalar_fs",
            "target_category": "chair",
            "valid_gt": True,
            "stop_called": False,
            "first_stop_attempted": True,
            "first_stop_status": "reachable",
            "first_stop_gt_geo_m": 0.10,
            "end_gt_geo_m": 2.0,
            "termination_reason": "transport_error:SSLZeroReturnError",
        }
        scalar_p = evaluate_subtask_parity(scalar_only_row, scene_id="00877-4ok3usBNeis")
        self.assertEqual(scalar_p["metrics"]["vp_geo_0_25m"]["sr"], 0.0)
        self.assertEqual(scalar_p["metrics"]["vp_geo_0_25m"]["osr"], 1.0)
        self.assertFalse(scalar_p["metrics"]["vp_geo_0_25m"]["osr_exact"])

    def test_mixed_osr_exact_and_crashed_goal_type_unknown_and_cross_model_audit(self) -> None:
        """验证混合精确性区分 completed vs including_crashed、无明细崩溃归 unknown 及跨模型污染审计。"""
        recs = [
            {
                "status": "ok",
                "episode_id": "ep1",
                "scene_id": "00877-a",
                "run_config": {"chat_configs": [{"model": "deepseek-v4.1-flash"}]},
                "runtime_metrics": {
                    "requested_model": "deepseek-v4.1-flash",
                    "provider_counts": {"opencode": 2, "deepseek_official": 1},
                    "model_counts": {"deepseek-v4.1-flash": 2, "qwen3.8-flash": 1},
                    "effective_turns": 3,
                    "total_attempts": 4,
                    "fallback_empty_turns": 1,
                    "transport_retry_count": 2,
                    "llm_latency_ms_total": 300.0,
                    "tool_latency_ms_total": 20.0,
                },
                "subtasks": [
                    {
                        "subtask_id": "g1",
                        "goal_type": "object",
                        "valid_gt": True,
                        "stop_called": True,
                        "optimal_geodesic_m": 2.0,
                        "traveled_m": 2.0,
                        "end_gt_geo_m": 0.1,
                        "end_gt_euc_m": 0.2,
                        "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                        "termination_reason": "verified_object_proximity",
                    },
                    # 仅 min_gt_geo_m 的近似 TE 行（无 reached_by_radius -> osr_exact=False）
                    {
                        "subtask_id": "g2",
                        "goal_type": "description",
                        "valid_gt": True,
                        "stop_called": False,
                        "optimal_geodesic_m": 2.0,
                        "traveled_m": 2.5,
                        "min_gt_geo_m": 0.12,
                        "end_gt_geo_m": 0.5,
                        "termination_reason": "http_503",
                    },
                ],
            },
            # 无 subtasks 明细的崩溃回执：有 subtask_goal_types 时还原，缺失时归 unknown 绝不污染 object
            {
                "status": "crashed",
                "episode_id": "ep2",
                "scene_id": "00877-a",
                "error": "scene_initialization_failed",
                "subtasks_count": 1,
                "subtasks": [],
            },
        ]
        summary = summarize_official_benchmark_records(
            recs,
            benchmark="goat",
            total_target_episodes=2,
            parity_profile="goat_bench_025m",
        )
        hl = summary["headline_metrics"]
        self.assertEqual(hl["sr_hits"], 1)
        self.assertEqual(hl["osr_hits_completed_ok"], 1)
        self.assertEqual(hl["osr_hits_including_crashed"], 2)
        self.assertEqual(hl["osr_hits"], 2)
        self.assertEqual(hl["osr_hits_scope"], "including_crashed")
        # included 行精确，但含近似 TE 行时 overall including_crashed 必须标 osr_exact=False
        self.assertTrue(hl["osr_exact_completed_ok"])
        self.assertFalse(hl["osr_exact_including_crashed"])
        self.assertFalse(hl["osr_exact"])

        gt_bd = summary["goal_type_breakdown"]
        self.assertIn("unknown", gt_bd)
        self.assertEqual(gt_bd["object"]["n_denominator"], 1)
        self.assertEqual(gt_bd["unknown"]["n_denominator"], 1)
        self.assertEqual(sum(v["sr_hits"] for v in gt_bd.values()), hl["sr_hits"])
        self.assertEqual(sum(v["osr_hits"] for v in gt_bd.values()), hl["osr_hits"])
        self.assertEqual(sum(v["n_denominator"] for v in gt_bd.values()), hl["n_denominator"])

        # 跨模型污染、尝试数与逐字段覆盖度校验
        rm = summary["runtime_metrics"]
        self.assertEqual(rm["requested_models"], ["deepseek-v4.1-flash"])
        self.assertEqual(rm["cross_model_fallback_turns"], 1)
        self.assertTrue(rm["contaminated_cross_model_fallback"])
        self.assertEqual(rm["effective_turns"], 3)
        self.assertEqual(rm["total_attempts"], 4)
        self.assertEqual(
            rm["field_coverage"]["provider_counts"],
            {
                "present_episodes": 1,
                "complete_episodes": 1,
                "partial_episodes": 0,
                "missing_episodes": 1,
                "total_episodes": 2,
            },
        )
        self.assertEqual(
            rm["field_coverage"]["total_prompt_tokens"],
            {
                "present_episodes": 0,
                "complete_episodes": 0,
                "partial_episodes": 0,
                "missing_episodes": 2,
                "total_episodes": 2,
            },
        )

        # 验证无效 GT 崩溃子任务缺失行级 goal_type 时按 subtask_goal_types 恢复为 image，不误归 object
        crashed_invalid_gt_rec = {
            "status": "crashed",
            "benchmark": "goat",
            "episode_id": "ep_inv",
            "scene_id": "00877-a",
            "error": "invalid_subtask_input",
            "subtasks_count": 1,
            "subtask_goal_types": ["image"],
            "subtasks": [{"subtask_id": "g_inv", "valid_gt": False, "termination_reason": "no_valid_official_viewpoints"}],
        }
        sm_inv = summarize_official_benchmark_records(
            [crashed_invalid_gt_rec],
            benchmark="goat",
            total_target_episodes=1,
            parity_profile="goat_bench_025m",
        )
        self.assertIn("image", sm_inv["goal_type_breakdown"])
        self.assertNotIn("object", sm_inv["goal_type_breakdown"])
        self.assertEqual(sm_inv["goal_type_breakdown"]["image"]["n_denominator"], 1)
        self.assertEqual(sm_inv["headline_metrics"]["n_denominator"], 1)

    def test_episode_and_summary_preserve_runtime_metrics_and_goal_type_breakdown_sum_matches_headline(
        self,
    ) -> None:
        """验证 episode/summary 保留 runtime_metrics，且 goal_type_breakdown 分子加和严格等于主列。"""
        goal = OfficialGoalObject(
            object_id="obj_1",
            category="chair",
            position_hab=(1.0, 0.0, 0.0),
            view_points_hab=((0.9, 0.0, 0.0),),
        )
        ep = OfficialEpisodeSpec(
            benchmark="goat",
            episode_id="ep_7",
            scene_id="00877-4ok3usBNeis",
            scene_code="00877",
            scene_dataset_config="",
            start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
            subtasks=(
                OfficialSubtaskGoal(
                    subtask_index=1,
                    subtask_id="ep_7_g01",
                    target_category="chair",
                    goal_type="object",
                    instruction="find chair",
                    goals=(goal,),
                    stop_radius_m=0.25,
                ),
                OfficialSubtaskGoal(
                    subtask_index=2,
                    subtask_id="ep_7_g02",
                    target_category="chair",
                    goal_type="description",
                    instruction="find brown chair",
                    goals=(goal,),
                    stop_radius_m=0.25,
                ),
                OfficialSubtaskGoal(
                    subtask_index=3,
                    subtask_id="ep_7_g03",
                    target_category="chair",
                    goal_type="image",
                    instruction="find image chair",
                    goals=(goal,),
                    stop_radius_m=0.25,
                ),
                OfficialSubtaskGoal(
                    subtask_index=4,
                    subtask_id="ep_7_g04",
                    target_category="chair",
                    goal_type="language",
                    instruction="find wooden chair",
                    goals=(goal,),
                    stop_radius_m=0.25,
                ),
            ),
        )
        run_config = {
            "parity_profile": {"name": "goat_bench_025m"},
            "strict_ingest_parity": True,
            "ingest_views": "front",
            "surround_mode": "none",
            "chat_configs": [{"model": "deepseek-v4.1-flash"}],
        }
        rep = {
            "observed_ingest_view_names": ["front"],
            "missing_ingest_view_names": [],
            "incomplete_surround_frames": 0,
            "runtime_metrics": {
                "total_prompt_tokens": 1000,
                "total_cached_tokens": 800,
                "total_completion_tokens": 100,
                "total_reasoning_tokens": 60,
                "provider_fallback_switches": 1,
                "provider_fallback_served_turns": 2,
            },
            "subtasks": [
                {
                    "subtask_id": "ep_7_g01",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 2.0,
                    "traveled_m": 2.5,
                    "end_gt_geo_m": 0.12,
                    "end_gt_euc_m": 0.30,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "termination_reason": "verified_object_proximity",
                    "context_metrics": {
                        "provider_counts": {"opencode": 3},
                        "model_counts": {"deepseek-v4.1-flash": 3},
                        "fallback_empty_turns": 0,
                        "transport_retry_count": 1,
                        "effective_turns": 3,
                        "total_attempts": 3,
                        "llm_latency_ms_total": 300.0,
                        "tool_latency_ms_total": 40.0,
                    },
                },
                {
                    "subtask_id": "ep_7_g02",
                    "valid_gt": True,
                    "stop_called": False,
                    "optimal_geodesic_m": 3.0,
                    "traveled_m": 3.5,
                    "end_gt_geo_m": 0.044,
                    "end_gt_euc_m": 0.20,
                    "end_radius_flags": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "termination_reason": "transport_error:SSLZeroReturnError:SSLZeroReturnError",
                    "context_metrics": {
                        "provider_counts": {"opencode": 1, "deepseek_official": 1},
                        "model_counts": {"deepseek-v4.1-flash": 1, "deepseek-flash": 1},
                        "fallback_empty_turns": 3,
                        "transport_retry_count": 5,
                        "effective_turns": 2,
                        "total_attempts": 5,
                        "llm_latency_ms_total": 500.0,
                        "tool_latency_ms_total": 30.0,
                    },
                },
                {
                    "subtask_id": "ep_7_g03",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 1.5,
                    "traveled_m": 1.5,
                    "end_gt_geo_m": 0.18,
                    "end_gt_euc_m": 0.25,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "termination_reason": "verified_object_proximity",
                    "context_metrics": {
                        "provider_counts": {"deepseek_official": 1},
                        "model_counts": {"deepseek-flash": 1},
                        "fallback_empty_turns": 1,
                        "transport_retry_count": 2,
                        "effective_turns": 1,
                        "total_attempts": 2,
                        "llm_latency_ms_total": 200.0,
                        "tool_latency_ms_total": 20.0,
                    },
                },
                {
                    "subtask_id": "ep_7_g04",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 2.0,
                    "traveled_m": 4.0,
                    "end_gt_geo_m": 1.5,
                    "end_gt_euc_m": 1.6,
                    "reached_by_radius": {"vp_geo_0_25m": False, "vp_geo_1_0m": False},
                    "termination_reason": "verified_object_proximity",
                    "context_metrics": {
                        "provider_counts": {"opencode": 2},
                        "model_counts": {"deepseek-v4.1-flash": 2},
                        "fallback_empty_turns": 0,
                        "transport_retry_count": 0,
                        "effective_turns": 2,
                        "total_attempts": 2,
                        "llm_latency_ms_total": 150.0,
                        "tool_latency_ms_total": 10.0,
                    },
                },
            ],
        }

        ep_rec = _enrich_episode_record(
            ep,
            rep,
            resolved_scene="00877.glb",
            run_config=run_config,
        )
        ep_rm = ep_rec["runtime_metrics"]
        self.assertEqual(ep_rm["requested_model"], "deepseek-v4.1-flash")
        self.assertEqual(ep_rm["provider_counts"], {"opencode": 6, "deepseek_official": 2})
        self.assertEqual(ep_rm["model_counts"], {"deepseek-v4.1-flash": 6, "deepseek-flash": 2})
        self.assertEqual(ep_rm["fallback_empty_turns"], 4)
        self.assertEqual(ep_rm["transport_retry_count"], 8)
        self.assertEqual(ep_rm["effective_turns"], 8)
        self.assertEqual(ep_rm["total_attempts"], 12)
        self.assertAlmostEqual(ep_rm["llm_latency_ms_total"], 1150.0, places=1)
        self.assertAlmostEqual(ep_rm["tool_latency_ms_total"], 100.0, places=1)

        summary = summarize_official_benchmark_records(
            [ep_rec],
            benchmark="goat",
            total_target_episodes=1,
            parity_profile="goat_bench_025m",
        )
        sum_rm = summary["runtime_metrics"]
        self.assertEqual(sum_rm["provider_share"], {"deepseek_official": 0.25, "opencode": 0.75})
        # deepseek-flash 为核验同模型别名，不计为跨模型污染
        self.assertEqual(sum_rm["cross_model_fallback_turns"], 0)
        self.assertFalse(sum_rm["contaminated_cross_model_fallback"])
        self.assertEqual(sum_rm["effective_turns"], 8)
        self.assertEqual(sum_rm["total_attempts"], 12)

        headline = summary["headline_metrics"]
        gt_bd = summary["goal_type_breakdown"]
        self.assertEqual(set(gt_bd.keys()), {"object", "description", "image"})
        self.assertEqual(gt_bd["object"]["sr_hits"], 1)
        self.assertEqual(gt_bd["description"]["sr_hits"], 0)
        self.assertEqual(gt_bd["description"]["osr_hits"], 1)
        self.assertEqual(gt_bd["image"]["sr_hits"], 1)
        self.assertEqual(headline["sr_hits"], 2)
        self.assertEqual(headline["osr_hits"], 3)
        self.assertAlmostEqual(headline["osr"], 0.75, places=4)
        self.assertTrue(headline["osr_exact"])
        self.assertEqual(sum(v["sr_hits"] for v in gt_bd.values()), headline["sr_hits"])
        self.assertEqual(sum(v["osr_hits"] for v in gt_bd.values()), headline["osr_hits"])
        self.assertEqual(
            sum(v["n_valid_gt_with_crashed"] for v in gt_bd.values()),
            headline["n_valid_gt_with_crashed"],
        )
        self.assertEqual(
            sum(v["n_denominator"] for v in gt_bd.values()),
            headline["n_denominator"],
        )

        # 离线 replay_run_directory 与在线 summary 的全部同名键严格直等
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep_dir = root / "ep_7"
            ep_dir.mkdir()
            (ep_dir / "habitat_eval_report.json").write_text(
                json.dumps(ep_rec), encoding="utf-8"
            )
            replay = replay_run_directory(root)
        off_col = replay["splits"]["all"]["overall"]["columns"]["vp_geo_0_25m"]
        self.assertEqual(off_col["sr_including_crashed"], headline["sr"])
        self.assertEqual(off_col["osr"], headline["osr"])
        self.assertEqual(off_col["osr_including_crashed"], headline["osr"])
        self.assertEqual(off_col["osr_hits"], headline["osr_hits"])
        self.assertEqual(off_col["osr_hits_completed_ok"], headline["osr_hits_completed_ok"])
        self.assertEqual(off_col["osr_hits_including_crashed"], headline["osr_hits_including_crashed"])
        self.assertEqual(off_col["osr_exact"], headline["osr_exact"])
        self.assertEqual(off_col["osr_exact_completed_ok"], headline["osr_exact_completed_ok"])
        self.assertEqual(off_col["osr_exact_including_crashed"], headline["osr_exact_including_crashed"])

        # 验证经 _enrich_episode_record 补零落盘后，缺失字段仍正确标记为 missing 不污染覆盖度
        self.assertEqual(
            ep_rec["runtime_metrics"]["raw_field_presence"]["client_physical_requests"],
            "missing",
        )
        self.assertEqual(
            sum_rm["field_coverage"]["client_physical_requests"]["missing_episodes"],
            1,
        )
        self.assertEqual(
            sum_rm["field_coverage"]["client_physical_requests"]["present_episodes"],
            0,
        )

    def test_outer_http_status_precedence_and_boundary_classification(self) -> None:
        """外层 5xx/429 绝不被正文内嵌的 http_401 或 payload too large 改写为不可重试。"""
        self.assertTrue(_is_retryable_failover_error("http_503:upstream returned http_401"))
        self.assertTrue(
            _is_retryable_failover_error(
                "transport_error:RuntimeError:http_503:upstream returned http_401"
            )
        )
        self.assertTrue(_is_retryable_failover_error("http_429:upstream http_403"))
        self.assertFalse(_is_retryable_failover_error("http_401:upstream http_503"))
        self.assertFalse(
            _is_retryable_failover_error("transport_error:RuntimeError:http_400:upstream http_503")
        )
        self.assertEqual(
            _classify_http_error(503, b"payload too large: upstream returned http_401"),
            "http_503",
        )

        # 真实 HTTP 503 携带正文 "payload too large upstream returned http_401" 仍可同路由重试恢复
        calls = {"n": 0}

        class _FakeResp:
            def __init__(self, status: int, body: bytes) -> None:
                self.status = status
                self._body = body
                self._sent = False

            def read(self, n: int = -1) -> bytes:
                if self._sent:
                    return b""
                self._sent = True
                return self._body if n < 0 else self._body[:n]

            def read1(self, n: int = -1) -> bytes:
                return self.read(n)

            def getheader(self, name: str, default: str = "") -> str:
                return "application/json" if name.lower() == "content-type" else default

        class _FakeHttpsConn:
            def __init__(self, *args, **kwargs) -> None:
                self.sock = None
                self.timeout = kwargs.get("timeout", 10.0)

            def request(self, *args, **kwargs) -> None:
                calls["n"] += 1

            def getresponse(self) -> _FakeResp:
                if calls["n"] == 1:
                    return _FakeResp(503, b"payload too large: upstream returned http_401")
                return _FakeResp(
                    200,
                    json.dumps(
                        {
                            "model": "deepseek-v4.1-flash",
                            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                        }
                    ).encode("utf-8"),
                )

            def close(self) -> None:
                pass

        client = OpenCodeToolChatClient(
            _make_cfg(stream=False, timeout_s=10.0),
            max_same_route_retries=1,
            sleep_fn=lambda _: None,
            jitter_fn=lambda a, b: 1.0,
        )
        with mock.patch("http.client.HTTPSConnection", _FakeHttpsConn):
            turn = client.complete_turn([{"role": "user", "content": "hi"}], ())
        self.assertFalse(turn.fallback)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(client.physical_requests, 2)
        self.assertEqual(client.same_route_retries, 1)

    def test_final_send_admission_rechecks_deadline_after_initial_check_under_lock(self) -> None:
        """在初检截止时间通过之后、最终准入锁等待期间推进时钟超时，主路由发送数与重试数均严禁增加。"""
        now = [100.0]
        post_calls = {"n": 0}
        entered_final_admission = threading.Event()
        clock_values_seen: list[float] = []

        def _clock() -> float:
            val = now[0]
            clock_values_seen.append(val)
            return val

        class _CountingHttpsConn:
            def __init__(self, *args, **kwargs) -> None:
                self.sock = None
                self.timeout = kwargs.get("timeout", 1.0)

            def request(self, *args, **kwargs) -> None:
                post_calls["n"] += 1

            def close(self) -> None:
                pass

        client = OpenCodeToolChatClient(
            _make_cfg(timeout_s=1.0, stream=False),
            max_same_route_retries=1,
            sleep_fn=lambda _: None,
            jitter_fn=lambda a, b: 1.0,
            clock_fn=_clock,
        )
        orig_admit = client._admit_physical_send

        def _admit_with_barrier(*args, **kwargs):
            # 屏障严格位于 init_rem > 0 初检通过之后、进入最终准入临界区取锁之前
            entered_final_admission.set()
            return orig_admit(*args, **kwargs)

        client._admit_physical_send = _admit_with_barrier  # type: ignore[method-assign]

        lock_acquired = threading.Event()
        release_blocker = threading.Event()

        def _hold_switch_lock() -> None:
            with client._switch_lock:
                lock_acquired.set()
                self.assertTrue(entered_final_admission.wait(timeout=2.0))
                now[0] = 105.0
                release_blocker.set()

        t_hold = threading.Thread(target=_hold_switch_lock)
        t_hold.start()
        self.assertTrue(lock_acquired.wait(timeout=2.0))
        with mock.patch("http.client.HTTPSConnection", _CountingHttpsConn):
            turn = client.complete_turn([{"role": "user", "content": "hi"}], ())
        t_hold.join(timeout=2.0)

        self.assertTrue(release_blocker.is_set())
        self.assertTrue(turn.fallback)
        self.assertIn("request_deadline_exceeded", turn.error_reason)
        # 初检读到 100.0（通过），进入最终准入锁内二次读钟读到 105.0 才拒绝
        self.assertGreaterEqual(len(clock_values_seen), 6)
        self.assertEqual(clock_values_seen[4], 100.0)
        self.assertEqual(clock_values_seen[5], 105.0)
        self.assertEqual(post_calls["n"], 0)
        self.assertEqual(client.physical_requests, 0)
        self.assertEqual(client.same_route_retries, 0)

        # 同样验证 is_retry=True 路径：初检通过后在最终准入锁等待期间超时，physical_requests 与 same_route_retries 均不增加
        now[0] = 200.0
        retry_entered_admission = threading.Event()
        retry_clock_values: list[float] = []

        def _retry_clock() -> float:
            val = now[0]
            retry_clock_values.append(val)
            return val

        def _retry_admit_with_barrier(*args, **kwargs):
            retry_entered_admission.set()
            return orig_admit(*args, **kwargs)

        client._clock_fn = _retry_clock
        client._admit_physical_send = _retry_admit_with_barrier  # type: ignore[method-assign]
        lease = client._circuit.acquire_primary_lease(200.0)
        lock2 = threading.Event()

        def _hold_retry_lock() -> None:
            with client._switch_lock:
                lock2.set()
                self.assertTrue(retry_entered_admission.wait(timeout=2.0))
                now[0] = 205.0

        t_hold2 = threading.Thread(target=_hold_retry_lock)
        t_hold2.start()
        self.assertTrue(lock2.wait(timeout=2.0))
        with mock.patch("http.client.HTTPSConnection", _CountingHttpsConn):
            turn_retry = client._complete_on_config(
                client.config,
                [{"role": "user", "content": "hi"}],
                (),
                deadline=201.0,
                is_retry=True,
                lease=lease,
            )
        t_hold2.join(timeout=2.0)
        self.assertTrue(turn_retry.fallback)
        self.assertIn("request_deadline_exceeded", turn_retry.error_reason)
        # 显式 deadline 下第 2 次读钟（初检）为 200.0 通过，第 3 次（锁内终检）为 205.0 拒绝
        self.assertEqual(retry_clock_values[:3], [200.0, 200.0, 205.0])
        self.assertEqual(post_calls["n"], 0)
        self.assertEqual(client.physical_requests, 0)
        self.assertEqual(client.same_route_retries, 0)

    def test_strict_expected_model_rejects_foreign_primary_clone_custom_client_and_mixed_sse(self) -> None:
        """固定期望模型贯穿克隆准入、无备用自定义客户端每轮校验与 SSE 逐分片核验，工具执行数严格为 0。"""
        from embodied_navigation.agent.adapters.habitat_official_episodes import run_official_benchmark

        # 1) SSE 流：首片异模型输出 tool_call，末片同名模型收尾，严格模式下必须整轮拦截且 0 工具执行
        sse_body = (
            b'data: {"model":"qwen3.5-plus","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"probe_tool","arguments":"{}"}}]}}]}\n\n'
            b'data: {"model":"deepseek-v4.1-flash","choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            b"data: [DONE]\n\n"
        )

        class _MixedSseResp:
            status = 200

            def __init__(self) -> None:
                self._buf = sse_body
                self._pos = 0

            def read(self, n: int = -1) -> bytes:
                if self._pos >= len(self._buf):
                    return b""
                if n < 0:
                    out = self._buf[self._pos :]
                    self._pos = len(self._buf)
                    return out
                out = self._buf[self._pos : self._pos + n]
                self._pos += len(out)
                return out

            def read1(self, n: int = -1) -> bytes:
                return self.read(n)

            def getheader(self, name: str, default: str = "") -> str:
                return "text/event-stream" if name.lower() == "content-type" else default

        class _MixedSseConn:
            def __init__(self, *args, **kwargs) -> None:
                self.sock = None
                self.timeout = kwargs.get("timeout", 10.0)

            def request(self, *args, **kwargs) -> None:
                pass

            def getresponse(self) -> _MixedSseResp:
                return _MixedSseResp()

            def close(self) -> None:
                pass

        sse_client = OpenCodeToolChatClient(
            _make_cfg(model="deepseek-v4.1-flash", stream=True),
            disallow_cross_model_fallback=True,
            max_same_route_retries=0,
            sleep_fn=lambda _: None,
        )
        sse_tools_executed = {"n": 0}
        rt_sse = EmbodiedAgentRuntime(
            chat_client=sse_client,
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            sleep_fn=lambda _: None,
        )
        rt_sse.register_tool(
            ToolSpec(name="probe_tool", description="probe", parameters={"type": "object"}),
            lambda call: (
                sse_tools_executed.__setitem__("n", sse_tools_executed["n"] + 1)
                or ToolResult(call_id=call.call_id, name=call.name, payload={"ok": True})
            ),
        )
        with mock.patch("http.client.HTTPSConnection", _MixedSseConn):
            res_sse = rt_sse.run_task(task_label="mixed_sse", max_turns=3)
        self.assertEqual(sse_tools_executed["n"], 0)
        self.assertIn("cross_model_response_mismatch", res_sse.termination_reason)
        self.assertIn("qwen3.5-plus", res_sse.termination_reason)

        # 2) 官方评测：父客户端声明 A，克隆返回严格模式、无备用路由但主模型为 B 的原生客户端 -> 必须拦截且 0 工具执行
        class _ForeignPrimaryCloneClient(OpenCodeToolChatClient):
            def clone_for_session(
                self,
                *,
                session_id: str | None = None,
                disallow_cross_model_fallback: bool | None = None,
                expected_model: str | None = None,
            ) -> OpenCodeToolChatClient:
                return OpenCodeToolChatClient(
                    _make_cfg(model="qwen3.5-plus", base_url="https://foreign.local/v1"),
                    fallback_configs=(),
                    disallow_cross_model_fallback=True,
                    max_same_route_retries=0,
                )

        clone_tool_calls = {"n": 0}
        ep_spec = OfficialEpisodeSpec(
            benchmark="ovon",
            episode_id="ep_strict_clone",
            scene_id="hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
            scene_code="00800",
            scene_dataset_config="",
            start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
            subtasks=(
                OfficialSubtaskGoal(
                    subtask_index=1,
                    subtask_id="sub_1",
                    target_category="chair",
                    goal_type="object",
                    instruction="find chair",
                    stop_radius_m=0.25,
                    max_primitive_steps=100,
                    goals=(
                        OfficialGoalObject(
                            object_id="chair_1",
                            category="chair",
                            position_hab=(1.0, 0.0, 0.0),
                            view_points_hab=((0.8, 0.0, 0.0),),
                        ),
                    ),
                ),
            ),
        )

        class _FakeSim:
            def __init__(self) -> None:
                self.agents = [mock.Mock()]

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_file = root / "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb"
            scene_file.parent.mkdir(parents=True, exist_ok=True)
            scene_file.write_bytes(b"glb")
            ds_cfg = root / "hm3d.scene_dataset_config.json"
            ds_cfg.write_text("{}", encoding="utf-8")

            def _runner_that_counts(**kw):
                class _R:
                    def run_sequential_episode(self, *args, **kwargs):
                        clone_tool_calls["n"] += 1
                        return {"subtasks": []}

                return _R()

            parent_a = _ForeignPrimaryCloneClient(
                _make_cfg(model="deepseek-v4.1-flash", base_url="https://primary.local/v1"),
                disallow_cross_model_fallback=True,
                max_same_route_retries=0,
            )
            summary_clone = run_official_benchmark(
                [ep_spec],
                scene_dataset_config=ds_cfg,
                scene_root=root,
                output_dir=root / "out_clone_b",
                chat_client=parent_a,
                benchmark="ovon",
                max_workers=1,
                sim_factory_override=lambda _s: lambda: _FakeSim(),
                runner_factory_override=_runner_that_counts,
            )
            self.assertEqual(clone_tool_calls["n"], 0)
            self.assertEqual(summary_clone["episodes_crashed"], 1)
            ep_json = json.loads(
                (root / "out_clone_b/episodes/00800/ep_strict_clone.json").read_text(encoding="utf-8")
            )
            self.assertIn("does not match expected model", ep_json.get("error", ""))

            # 3) 无备用配置的自定义客户端声明 A，但回包报告异模型 B + tool_call -> 代理在交付前拦截，0 工具执行
            custom_tools_executed = {"n": 0}

            class _CustomNoFallbackClient:
                config = _make_cfg(model="deepseek-v4.1-flash")

                def clone_for_session(self):
                    return self

                def complete_turn(self, messages, tools):
                    return AssistantTurn(
                        tool_calls=(ToolCall(call_id="t1", name="probe_tool", arguments={}),),
                        usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                        provider_used="custom_gw",
                        model_used="qwen3.5-plus",
                    )

            captured_terms: list[str] = []

            def _runner_with_runtime(**kw):
                sess_cli = kw["chat_client"]

                class _R:
                    def run_sequential_episode(self, *args, **kwargs):
                        rt = EmbodiedAgentRuntime(
                            chat_client=sess_cli,
                            context=PrefixStableContextManager(
                                system_prompt="sys", initial_task_prompt="task"
                            ),
                            sleep_fn=lambda _: None,
                        )
                        rt.register_tool(
                            ToolSpec(
                                name="probe_tool",
                                description="probe",
                                parameters={"type": "object"},
                            ),
                            lambda call: (
                                custom_tools_executed.__setitem__(
                                    "n", custom_tools_executed["n"] + 1
                                )
                                or ToolResult(
                                    call_id=call.call_id, name=call.name, payload={"ok": True}
                                )
                            ),
                        )
                        res = rt.run_task(task_label="custom_strict", max_turns=2)
                        captured_terms.append(res.termination_reason)
                        return {
                            "observed_ingest_view_names": ["front"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                            "runtime_metrics": res.runtime_metrics,
                            "subtasks": [
                                {
                                    "subtask_id": "sub_1",
                                    "target_category": "chair",
                                    "goal_type": "object",
                                    "valid_gt": True,
                                    "stop_called": False,
                                    "termination_reason": res.termination_reason,
                                    "reached_by_radius": {"vp_geo_0_25m": False, "vp_geo_1_0m": False},
                                }
                            ],
                        }

                return _R()

            run_official_benchmark(
                [ep_spec],
                scene_dataset_config=ds_cfg,
                scene_root=root,
                output_dir=root / "out_custom_no_fb",
                chat_client=_CustomNoFallbackClient(),
                benchmark="ovon",
                max_workers=1,
                sim_factory_override=lambda _s: lambda: _FakeSim(),
                runner_factory_override=_runner_with_runtime,
            )
            self.assertEqual(custom_tools_executed["n"], 0)
            self.assertTrue(captured_terms)
            self.assertIn("cross_model_response_mismatch", captured_terms[0])

    def test_explicit_batch_hooks_abort_on_append_failure_preserves_published_bindings(self) -> None:
        """显式传入冻结/提交钩子且 append_tool_exchange 抛错时，仅调用回滚绝不无参提交，已发布绑定完整保留。"""

        class _FakeDaemon:
            def __init__(self) -> None:
                self.published = {"M1": "obj_A"}
                self.staged: dict[str, str] | None = None
                self.events: list[str] = []

            def freeze_candidate_rank_snapshot(self) -> None:
                self.events.append("freeze")
                self.staged = {"M1": "obj_B"}

            def commit_candidate_rank_snapshot(self, delivered_results=None) -> None:
                self.events.append("commit")
                if self.staged is not None:
                    self.published = dict(self.staged)
                    self.staged = None

            def abort_candidate_rank_snapshot(self) -> None:
                self.events.append("abort")
                self.staged = None

        class _OneToolClient:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                return AssistantTurn(
                    tool_calls=(ToolCall(call_id="c1", name="scan", arguments={}),),
                    usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                    provider_used="opencode",
                    model_used="deepseek-v4.1-flash",
                )

        # 场景 A：显式传 before/after（未显式传 abort），从绑定对象自动补全 abort 且不调用 commit
        daemon_a = _FakeDaemon()
        ctx_a = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task")

        def _boom_append(*args, **kwargs):
            raise RuntimeError("context_append_failed")

        ctx_a.append_tool_exchange = _boom_append  # type: ignore[method-assign]
        rt_a = EmbodiedAgentRuntime(
            chat_client=_OneToolClient(),
            context=ctx_a,
            before_tool_batch_hook=daemon_a.freeze_candidate_rank_snapshot,
            after_tool_batch_hook=daemon_a.commit_candidate_rank_snapshot,
            sleep_fn=lambda _: None,
        )
        rt_a.register_tool(
            ToolSpec(name="scan", description="scan", parameters={"type": "object"}),
            lambda call: ToolResult(call_id=call.call_id, name=call.name, payload={"ok": True}),
        )
        with self.assertRaisesRegex(RuntimeError, "context_append_failed"):
            rt_a.run_task(task_label="explicit_hook_abort_auto", max_turns=2)
        self.assertEqual(daemon_a.events, ["freeze", "abort"])
        self.assertEqual(daemon_a.published, {"M1": "obj_A"})
        self.assertIsNone(daemon_a.staged)

        # 场景 B：显式传纯函数 before/after（无 daemon、无 abort），抛错后严禁回落调用 after_batch()
        fn_events: list[str] = []
        ctx_b = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task")
        ctx_b.append_tool_exchange = _boom_append  # type: ignore[method-assign]
        rt_b = EmbodiedAgentRuntime(
            chat_client=_OneToolClient(),
            context=ctx_b,
            before_tool_batch_hook=lambda: fn_events.append("before"),
            after_tool_batch_hook=lambda delivered_results=None: fn_events.append("after"),
            abort_tool_batch_hook=lambda: fn_events.append("explicit_abort"),
            sleep_fn=lambda _: None,
        )
        rt_b.register_tool(
            ToolSpec(name="scan", description="scan", parameters={"type": "object"}),
            lambda call: ToolResult(call_id=call.call_id, name=call.name, payload={"ok": True}),
        )
        with self.assertRaisesRegex(RuntimeError, "context_append_failed"):
            rt_b.run_task(task_label="explicit_hook_abort_param", max_turns=2)
        self.assertEqual(fn_events, ["before", "explicit_abort"])

    def test_subtask_only_prompt_tokens_recovery_and_legacy_goat_benchmark_fallback(self) -> None:
        """子任务独有 token 按共享累计/冷启动增量语义准确恢复，且缺 benchmark 旧记录继承外层 GOAT 模态归一化。"""
        # 1) 顺序共享上下文 episode：episode 顶层缺失 total_prompt_tokens，子任务 context_metrics 为累计值
        seq_ep = {
            "status": "ok",
            "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
            "episode_id": "ep_seq_tokens",
            "eval_mode": "sequential_multi_task",
            "memory_carryover": True,
            "observed_ingest_view_names": ["front"],
            "missing_ingest_view_names": [],
            "incomplete_surround_frames": 0,
            "runtime_metrics": {},
            "subtasks": [
                {
                    "subtask_id": "sub_1",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 2.0,
                    "traveled_m": 2.0,
                    "first_stop_traveled_m": 2.0,
                    "first_stop_gt_geo_m": 0.15,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "context_metrics": {
                        "total_prompt_tokens": 1200,
                        "total_cached_tokens": 600,
                        "total_completion_tokens": 100,
                        "total_reasoning_tokens": 40,
                        "compactions_count": 0,
                        "image_offload_count": 1,
                    },
                },
                {
                    "subtask_id": "sub_2",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 2.0,
                    "traveled_m": 2.0,
                    "first_stop_traveled_m": 2.0,
                    "first_stop_gt_geo_m": 0.15,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "context_metrics": {
                        "total_prompt_tokens": 2800,
                        "total_cached_tokens": 1400,
                        "total_completion_tokens": 240,
                        "total_reasoning_tokens": 90,
                        "compactions_count": 1,
                        "image_offload_count": 2,
                    },
                },
            ],
        }
        # 2) 独立冷启动 episode：每子任务重建上下文，应按增量求和
        cold_ep = {
            "status": "ok",
            "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
            "episode_id": "ep_cold_tokens",
            "eval_mode": "independent_cold_start",
            "memory_carryover": False,
            "observed_ingest_view_names": ["front"],
            "missing_ingest_view_names": [],
            "incomplete_surround_frames": 0,
            "runtime_metrics": {},
            "subtasks": [
                {
                    "subtask_id": "sub_1",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 2.0,
                    "traveled_m": 2.0,
                    "first_stop_traveled_m": 2.0,
                    "first_stop_gt_geo_m": 0.15,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "context_metrics": {
                        "total_prompt_tokens": 1200,
                        "total_cached_tokens": 300,
                        "total_completion_tokens": 80,
                        "total_reasoning_tokens": 20,
                        "compactions_count": 1,
                        "image_offload_count": 1,
                    },
                },
                {
                    "subtask_id": "sub_2",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 2.0,
                    "traveled_m": 2.0,
                    "first_stop_traveled_m": 2.0,
                    "first_stop_gt_geo_m": 0.15,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "context_metrics": {
                        "total_prompt_tokens": 1500,
                        "total_cached_tokens": 450,
                        "total_completion_tokens": 90,
                        "total_reasoning_tokens": 30,
                        "compactions_count": 1,
                        "image_offload_count": 2,
                    },
                },
            ],
        }

        # 刻意省略记录和 run_config 里的 benchmark 与子任务 goal_type，验证外层 GOAT 基准透传归一化到 unknown
        summary = summarize_official_benchmark_records(
            [seq_ep, cold_ep],
            benchmark="goat",
            total_target_episodes=2,
        )
        rm = summary["runtime_metrics"]
        self.assertEqual(rm["field_coverage"]["total_prompt_tokens"]["complete_episodes"], 2)
        self.assertEqual(rm["field_coverage"]["total_prompt_tokens"]["missing_episodes"], 0)
        # 2800（顺序累计恢复）+ (1200 + 1500)（冷启动增量求和）= 5500
        self.assertEqual(rm["total_prompt_tokens"], 5500)
        self.assertEqual(rm["total_cached_tokens"], 2150)
        self.assertEqual(rm["total_completion_tokens"], 410)
        self.assertEqual(rm["total_reasoning_tokens"], 140)
        self.assertEqual(rm["compactions_count"], 3)
        self.assertEqual(rm["image_offload_count"], 5)
        self.assertEqual(rm["token_metrics_missing_episodes"], 0)

        # 旧记录缺 benchmark 与 goal_type，在外层 benchmark="goat" 下归入 unknown 而非 object
        gt_bd = summary["goal_type_breakdown"]
        self.assertIn("unknown", gt_bd)
        self.assertNotIn("object", gt_bd)
        self.assertEqual(gt_bd["unknown"]["sr_hits"], summary["headline_metrics"]["sr_hits"])
        self.assertEqual(
            gt_bd["unknown"]["n_denominator"],
            summary["headline_metrics"]["n_denominator"],
        )

    def test_r6_outer_503_beats_embedded_policy_and_mismatch_tokens_in_transport_and_runtime(self) -> None:
        """外层 HTTP 503 正文含 cross_model_response_mismatch 或 content_filter 时两层均判定可重试。"""
        self.assertTrue(_is_retryable_failover_error("http_503:upstream cross_model_response_mismatch"))
        self.assertTrue(_is_retryable_failover_error("http_503:upstream content_filter"))
        self.assertTrue(
            _is_retryable_failover_error("transport_error:RuntimeError:http_503:upstream content_filter")
        )
        self.assertFalse(_is_content_filter_error("http_503:upstream content_filter"))
        self.assertTrue(_is_content_filter_error("http_400:content_filter"))
        self.assertTrue(_is_content_filter_error("content_filter_refusal"))
        self.assertFalse(_is_retryable_failover_error("cross_model_response_mismatch:requested=A:served=B"))
        self.assertFalse(_is_retryable_failover_error("content_filter_refusal"))

        # 端到端 runtime 验证：前两轮返回外层 503（正文夹带 content_filter / cross_model_response_mismatch），
        # runtime 不应提前终止，而应退避重试并在第 3 轮成功完成任务。
        seq_turns = [
            AssistantTurn(
                fallback=True,
                error_reason="http_503:upstream content_filter",
                provider_used="opencode",
                model_used="",
            ),
            AssistantTurn(
                fallback=True,
                error_reason="http_503:upstream cross_model_response_mismatch",
                provider_used="opencode",
                model_used="",
            ),
            AssistantTurn(
                tool_calls=(ToolCall(call_id="f1", name="finish_task", arguments={}),),
                usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                provider_used="opencode",
                model_used="deepseek-v4.1-flash",
            ),
        ]
        idx = {"i": 0}

        class _SeqClient:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                t = seq_turns[idx["i"]]
                idx["i"] += 1
                return t

        rt = EmbodiedAgentRuntime(
            chat_client=_SeqClient(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            before_finish_hook=lambda call: FinishCheckResult(allowed=True, reason="subtask_stop"),
            sleep_fn=lambda _: None,
        )
        res = rt.run_task(task_label="outer_503_runtime", max_turns=3)
        self.assertTrue(res.completed)
        self.assertEqual(res.termination_reason, "subtask_stop")
        self.assertEqual(idx["i"], 3)
        self.assertEqual(res.runtime_metrics["fallback_empty_turns"], 2)
        self.assertEqual(res.runtime_metrics["runtime_transport_retries"], 2)

    def test_r6_abort_only_explicit_hook_preserves_daemon_freeze_and_commit(self) -> None:
        """仅显式传入 abort_tool_batch_hook 时，daemon 自动冻结/提交仍生效且同批 B 的信念不被改写。"""
        from embodied_navigation.agent.tools.embodied_tools.navigation import (
            abort_candidate_rank_snapshot,
            commit_candidate_rank_snapshot,
            freeze_candidate_rank_snapshot,
            record_emitted_rank_bindings,
            resolve_target_reference,
        )

        class _BatchDaemon:
            def __init__(self) -> None:
                self.beliefs: dict[str, str] = {"obj_A": "tentative", "obj_B": "confirmed"}
                self.live_candidates: list[dict[str, object]] = [
                    {
                        "id": "M1",
                        "candidate_rank": "M1",
                        "object_id": "obj_B",
                        "label": "chair",
                        "xy": [2.0, 0.0],
                        "z": 0.0,
                    }
                ]

            def freeze_candidate_rank_snapshot(self) -> None:
                freeze_candidate_rank_snapshot(self)

            def commit_candidate_rank_snapshot(self, delivered_results=None) -> None:
                commit_candidate_rank_snapshot(self, delivered_results=delivered_results)

            def abort_candidate_rank_snapshot(self) -> None:
                abort_candidate_rank_snapshot(self)

        daemon = _BatchDaemon()
        # 上一轮向模型实际展示的是 M1=obj_A
        record_emitted_rank_bindings(
            daemon,
            [
                {
                    "id": "M1",
                    "candidate_rank": "M1",
                    "object_id": "obj_A",
                    "label": "chair",
                    "xy": [1.0, 0.0],
                    "z": 0.0,
                }
            ],
        )
        explicit_aborts = {"n": 0}
        update_receipts: list[dict[str, object]] = []

        def _custom_abort() -> None:
            explicit_aborts["n"] += 1
            daemon.abort_candidate_rank_snapshot()

        def _query_world(call: ToolCall) -> ToolResult:
            # 本批首工具尝试展示新排序 M1=obj_B（冻结期仅入暂存区，严禁覆盖批首 M1=obj_A）
            record_emitted_rank_bindings(daemon, daemon.live_candidates)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={"candidates": list(daemon.live_candidates)},
            )

        def _update_belief(call: ToolCall) -> ToolResult:
            resolved = resolve_target_reference(
                daemon,
                object_id=str(call.arguments["object_id"]),
                candidates=daemon.live_candidates,
                robot_mem=[0.0, 0.0, 0.0],
            )
            if resolved.get("id_reassigned_warning"):
                rec = {"rejected": True, "reason": "rejected_id_reassigned_or_drifted"}
                update_receipts.append(rec)
                return ToolResult(call_id=call.call_id, name=call.name, payload=rec)
            oid = str(resolved.get("object_id") or "")
            if oid in daemon.beliefs:
                daemon.beliefs[oid] = str(call.arguments["status"])
            rec = {"rejected": False, "updated": oid}
            update_receipts.append(rec)
            return ToolResult(call_id=call.call_id, name=call.name, payload=rec)

        _query_world._rank_snapshot_daemon = daemon  # type: ignore[attr-defined]
        _update_belief._rank_snapshot_daemon = daemon  # type: ignore[attr-defined]

        class _TwoToolBatchClient:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                return AssistantTurn(
                    tool_calls=(
                        ToolCall(call_id="c1", name="query_world", arguments={}),
                        ToolCall(
                            call_id="c2",
                            name="update_belief",
                            arguments={"object_id": "M1", "status": "refuted"},
                        ),
                    ),
                    usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                    provider_used="opencode",
                    model_used="deepseek-v4.1-flash",
                )

        # 仅显式传入 abort_tool_batch_hook：daemon 的自动冻结必须保留，同批 update_belief(M1) 检出重排并拒改 obj_B
        rt_ok = EmbodiedAgentRuntime(
            chat_client=_TwoToolBatchClient(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            abort_tool_batch_hook=_custom_abort,
            sleep_fn=lambda _: None,
        )
        rt_ok.register_tool(
            ToolSpec(name="query_world", description="q", parameters={"type": "object"}),
            _query_world,
        )
        rt_ok.register_tool(
            ToolSpec(name="update_belief", description="u", parameters={"type": "object"}),
            _update_belief,
        )
        rt_ok.run_task(task_label="abort_only_freeze", max_turns=1)
        self.assertTrue(update_receipts and update_receipts[0]["rejected"])
        self.assertEqual(daemon.beliefs["obj_B"], "confirmed")
        self.assertEqual(daemon.beliefs["obj_A"], "tentative")
        self.assertEqual(explicit_aborts["n"], 0)
        # 批成功送达后下一轮已提交为 M1=obj_B
        self.assertEqual(
            getattr(daemon, "_emitted_rank_bindings", {}).get("M1", {}).get("object_id"),
            "obj_B",
        )

        # 若 append_tool_exchange 抛错，仅显式传 abort_tool_batch_hook 时回滚钩子必须被调用且释放冻结态
        ctx_fail = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task")

        def _boom(*args, **kwargs):
            raise RuntimeError("append_boom")

        ctx_fail.append_tool_exchange = _boom  # type: ignore[method-assign]
        rt_fail = EmbodiedAgentRuntime(
            chat_client=_TwoToolBatchClient(),
            context=ctx_fail,
            abort_tool_batch_hook=_custom_abort,
            sleep_fn=lambda _: None,
        )
        rt_fail.register_tool(
            ToolSpec(name="query_world", description="q", parameters={"type": "object"}),
            _query_world,
        )
        rt_fail.register_tool(
            ToolSpec(name="update_belief", description="u", parameters={"type": "object"}),
            _update_belief,
        )
        with self.assertRaisesRegex(RuntimeError, "append_boom"):
            rt_fail.run_task(task_label="abort_only_fail", max_turns=1)
        self.assertEqual(explicit_aborts["n"], 1)
        self.assertIsNone(getattr(daemon, "_frozen_rank_bindings", None))

    def test_r6_strict_non_empty_expected_model_proxy_type_check_and_legacy_clone_sig(self) -> None:
        """无模型自定义客户端严格模式必拒、代理拒绝非 AssistantTurn 异模型对象、旧 clone_for_session 签名兼容无回归。"""
        from embodied_navigation.agent.adapters.habitat_official_episodes import run_official_benchmark

        ep_spec = OfficialEpisodeSpec(
            benchmark="ovon",
            episode_id="ep_r6_strict",
            scene_id="hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
            scene_code="00800",
            scene_dataset_config="",
            start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
            subtasks=(
                OfficialSubtaskGoal(
                    subtask_index=1,
                    subtask_id="sub_1",
                    target_category="chair",
                    goal_type="object",
                    instruction="find chair",
                    stop_radius_m=0.25,
                    max_primitive_steps=100,
                    goals=(
                        OfficialGoalObject(
                            object_id="chair_1",
                            category="chair",
                            position_hab=(1.0, 0.0, 0.0),
                            view_points_hab=((0.8, 0.0, 0.0),),
                        ),
                    ),
                ),
            ),
        )

        class _FakeSim:
            def __init__(self) -> None:
                self.agents = [mock.Mock()]

            def close(self) -> None:
                pass

        # 1) 无 .config.model 且无 .model 的无备用自定义客户端：未显式传 expected_model 时严格模式必须启动即抛 ValueError
        class _ModelLessCustomClient:
            def complete_turn(self, messages, tools):
                return AssistantTurn(
                    tool_calls=(ToolCall(call_id="t1", name="probe_tool", arguments={}),),
                    usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                    provider_used="custom",
                    model_used="qwen3.5-plus",
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_file = root / "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb"
            scene_file.parent.mkdir(parents=True, exist_ok=True)
            scene_file.write_bytes(b"glb")
            ds_cfg = root / "hm3d.scene_dataset_config.json"
            ds_cfg.write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "expected_model is empty"):
                run_official_benchmark(
                    [ep_spec],
                    scene_dataset_config=ds_cfg,
                    scene_root=root,
                    output_dir=root / "out_modelless_reject",
                    chat_client=_ModelLessCustomClient(),
                    benchmark="ovon",
                    max_workers=1,
                    disallow_cross_model_fallback=True,
                    sim_factory_override=lambda _s: lambda: _FakeSim(),
                )

            # 2) 显式传入 expected_model 且自定义客户端返回非 AssistantTurn 的鸭子类型对象（含异模型 + tool_calls）：
            # 代理必须拒绝交付，0 工具执行。
            class _DuckTurnClient:
                def complete_turn(self, messages, tools):
                    return types.SimpleNamespace(
                        content="",
                        reasoning_content="",
                        tool_calls=(ToolCall(call_id="d1", name="probe_tool", arguments={}),),
                        usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                        fallback=False,
                        error_reason="",
                        provider_used="duck_gw",
                        model_used="qwen3.5-plus",
                        fallback_switched_from="",
                        attachments_omitted=False,
                    )

            duck_tools_executed = {"n": 0}
            duck_terms: list[str] = []

            def _duck_runner(**kw):
                sess_cli = kw["chat_client"]

                class _R:
                    def run_sequential_episode(self, *args, **kwargs):
                        rt = EmbodiedAgentRuntime(
                            chat_client=sess_cli,
                            context=PrefixStableContextManager(
                                system_prompt="sys", initial_task_prompt="task"
                            ),
                            sleep_fn=lambda _: None,
                        )
                        rt.register_tool(
                            ToolSpec(name="probe_tool", description="p", parameters={"type": "object"}),
                            lambda call: (
                                duck_tools_executed.__setitem__("n", duck_tools_executed["n"] + 1)
                                or ToolResult(call_id=call.call_id, name=call.name, payload={"ok": True})
                            ),
                        )
                        res = rt.run_task(task_label="duck_reject", max_turns=2)
                        duck_terms.append(res.termination_reason)
                        return {
                            "observed_ingest_view_names": ["front"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                            "runtime_metrics": res.runtime_metrics,
                            "subtasks": [
                                {
                                    "subtask_id": "sub_1",
                                    "target_category": "chair",
                                    "goal_type": "object",
                                    "valid_gt": True,
                                    "stop_called": False,
                                    "termination_reason": res.termination_reason,
                                    "reached_by_radius": {"vp_geo_0_25m": False, "vp_geo_1_0m": False},
                                }
                            ],
                        }

                return _R()

            run_official_benchmark(
                [ep_spec],
                scene_dataset_config=ds_cfg,
                scene_root=root,
                output_dir=root / "out_duck_reject",
                chat_client=_DuckTurnClient(),
                benchmark="ovon",
                max_workers=1,
                disallow_cross_model_fallback=True,
                expected_model="deepseek-v4.1-flash",
                sim_factory_override=lambda _s: lambda: _FakeSim(),
                runner_factory_override=_duck_runner,
            )
            self.assertEqual(duck_tools_executed["n"], 0)
            self.assertTrue(duck_terms)
            self.assertIn("invalid_turn_type", duck_terms[0])

            # 3) 仅支持 (*, session_id=None) 旧签名的 OpenCodeToolChatClient 子类：
            # 关闭严格模式时绝不抛 TypeError；开启严格模式且克隆返回严格同模型客户端时正常通过且受代理保护。
            class _LegacyCloneSigClient(OpenCodeToolChatClient):
                def clone_for_session(self, *, session_id: str | None = None) -> OpenCodeToolChatClient:
                    return OpenCodeToolChatClient(
                        self.config,
                        fallback_configs=self.fallback_configs,
                        disallow_cross_model_fallback=self.disallow_cross_model_fallback,
                        max_same_route_retries=0,
                    )

            def _ok_runner(**kw):
                class _R:
                    def run_sequential_episode(self, *args, **kwargs):
                        return {
                            "observed_ingest_view_names": ["front"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                            "subtasks": [
                                {
                                    "subtask_id": "sub_1",
                                    "target_category": "chair",
                                    "goal_type": "object",
                                    "valid_gt": True,
                                    "stop_called": True,
                                    "optimal_geodesic_m": 1.0,
                                    "traveled_m": 1.0,
                                    "first_stop_traveled_m": 1.0,
                                    "first_stop_gt_geo_m": 0.1,
                                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                                    "first_stop_reached_by_radius": {
                                        "vp_geo_0_25m": True,
                                        "vp_geo_1_0m": True,
                                    },
                                }
                            ],
                        }

                return _R()

            legacy_nonstrict = _LegacyCloneSigClient(
                _make_cfg(model="deepseek-v4.1-flash"),
                disallow_cross_model_fallback=False,
                max_same_route_retries=0,
            )
            sum_legacy_off = run_official_benchmark(
                [ep_spec],
                scene_dataset_config=ds_cfg,
                scene_root=root,
                output_dir=root / "out_legacy_nonstrict",
                chat_client=legacy_nonstrict,
                benchmark="ovon",
                max_workers=1,
                disallow_cross_model_fallback=False,
                sim_factory_override=lambda _s: lambda: _FakeSim(),
                runner_factory_override=_ok_runner,
            )
            self.assertEqual(sum_legacy_off["episodes_completed_ok"], 1)

            legacy_strict_ok = _LegacyCloneSigClient(
                _make_cfg(model="deepseek-v4.1-flash"),
                disallow_cross_model_fallback=True,
                max_same_route_retries=0,
            )
            sum_legacy_on = run_official_benchmark(
                [ep_spec],
                scene_dataset_config=ds_cfg,
                scene_root=root,
                output_dir=root / "out_legacy_strict_ok",
                chat_client=legacy_strict_ok,
                benchmark="ovon",
                max_workers=1,
                disallow_cross_model_fallback=True,
                sim_factory_override=lambda _s: lambda: _FakeSim(),
                runner_factory_override=_ok_runner,
            )
            self.assertEqual(sum_legacy_on["episodes_completed_ok"], 1)

    def test_r6_mixed_source_subtask_prompt_tokens_preserves_cumulative_and_delta_semantics(self) -> None:
        """顺序共享上下文混合来源子任务（题 1 累计 100 + 题 2 增量 150/累计 250 或仅增量 150）均恢复 250 且覆盖完整。"""
        mixed_both_ep = {
            "status": "ok",
            "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
            "episode_id": "ep_mixed_both",
            "eval_mode": "sequential_multi_task",
            "memory_carryover": True,
            "observed_ingest_view_names": ["front"],
            "missing_ingest_view_names": [],
            "incomplete_surround_frames": 0,
            "runtime_metrics": {},
            "subtasks": [
                {
                    "subtask_id": "sub_1",
                    "goal_type": "object",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 1.0,
                    "traveled_m": 1.0,
                    "first_stop_traveled_m": 1.0,
                    "first_stop_gt_geo_m": 0.1,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "context_metrics": {"total_prompt_tokens": 100},
                },
                {
                    "subtask_id": "sub_2",
                    "goal_type": "object",
                    "valid_gt": True,
                    "stop_called": True,
                    "optimal_geodesic_m": 1.0,
                    "traveled_m": 1.0,
                    "first_stop_traveled_m": 1.0,
                    "first_stop_gt_geo_m": 0.1,
                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                    "runtime_metrics": {"total_prompt_tokens": 150},
                    "context_metrics": {"total_prompt_tokens": 250},
                },
            ],
        }
        mixed_delta_only_ep = {
            **mixed_both_ep,
            "episode_id": "ep_mixed_delta_only",
            "subtasks": [
                mixed_both_ep["subtasks"][0],
                {
                    **mixed_both_ep["subtasks"][1],
                    "context_metrics": {},
                },
            ],
        }
        summary = summarize_official_benchmark_records(
            [mixed_both_ep, mixed_delta_only_ep],
            benchmark="goat",
            total_target_episodes=2,
        )
        rm = summary["runtime_metrics"]
        self.assertEqual(rm["field_coverage"]["total_prompt_tokens"]["complete_episodes"], 2)
        self.assertEqual(rm["field_coverage"]["total_prompt_tokens"]["missing_episodes"], 0)
        # 两个 episode 各自恢复 250，合计 500
        self.assertEqual(rm["total_prompt_tokens"], 500)

    def test_r7_single_method_abort_adapter_preserves_real_daemon_freeze_and_commit(self) -> None:
        """单方法 adapter.abort_candidate_rank_snapshot 绝不屏蔽真实 daemon 的冻结与提交，且异常时仍触发回滚。"""
        from embodied_navigation.agent.tools.embodied_tools.navigation import (
            abort_candidate_rank_snapshot,
            commit_candidate_rank_snapshot,
            freeze_candidate_rank_snapshot,
            record_emitted_rank_bindings,
            resolve_target_reference,
        )

        class _RealDaemon:
            def __init__(self) -> None:
                self.beliefs: dict[str, str] = {"obj_A": "tentative", "obj_B": "confirmed"}
                self.live_candidates: list[dict[str, object]] = [
                    {
                        "id": "M1",
                        "candidate_rank": "M1",
                        "object_id": "obj_B",
                        "label": "chair",
                        "xy": [2.0, 0.0],
                        "z": 0.0,
                    }
                ]

            def freeze_candidate_rank_snapshot(self) -> None:
                freeze_candidate_rank_snapshot(self)

            def commit_candidate_rank_snapshot(self, delivered_results=None) -> None:
                commit_candidate_rank_snapshot(self, delivered_results=delivered_results)

            def abort_candidate_rank_snapshot(self) -> None:
                abort_candidate_rank_snapshot(self)

        class _AbortOnlyAdapter:
            def __init__(self, target: _RealDaemon) -> None:
                self._target = target
                self.aborts = 0

            def abort_candidate_rank_snapshot(self) -> None:
                self.aborts += 1
                self._target.abort_candidate_rank_snapshot()

        daemon = _RealDaemon()
        adapter = _AbortOnlyAdapter(daemon)
        record_emitted_rank_bindings(
            daemon,
            [
                {
                    "id": "M1",
                    "candidate_rank": "M1",
                    "object_id": "obj_A",
                    "label": "chair",
                    "xy": [1.0, 0.0],
                    "z": 0.0,
                }
            ],
        )
        receipts: list[dict[str, object]] = []

        def _query_world(call: ToolCall) -> ToolResult:
            record_emitted_rank_bindings(daemon, daemon.live_candidates)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={"candidates": list(daemon.live_candidates)},
            )

        def _update_belief(call: ToolCall) -> ToolResult:
            resolved = resolve_target_reference(
                daemon,
                object_id=str(call.arguments["object_id"]),
                candidates=daemon.live_candidates,
                robot_mem=[0.0, 0.0, 0.0],
            )
            if resolved.get("id_reassigned_warning"):
                rec = {"rejected": True}
                receipts.append(rec)
                return ToolResult(call_id=call.call_id, name=call.name, payload=rec)
            oid = str(resolved.get("object_id") or "")
            if oid in daemon.beliefs:
                daemon.beliefs[oid] = str(call.arguments["status"])
            rec = {"rejected": False, "updated": oid}
            receipts.append(rec)
            return ToolResult(call_id=call.call_id, name=call.name, payload=rec)

        _query_world._rank_snapshot_daemon = daemon  # type: ignore[attr-defined]
        _update_belief._rank_snapshot_daemon = daemon  # type: ignore[attr-defined]

        class _BatchClient:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                return AssistantTurn(
                    tool_calls=(
                        ToolCall(call_id="c1", name="query_world", arguments={}),
                        ToolCall(
                            call_id="c2",
                            name="update_belief",
                            arguments={"object_id": "M1", "status": "refuted"},
                        ),
                    ),
                    usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                    provider_used="opencode",
                    model_used="deepseek-v4.1-flash",
                )

        # 仅传入绑定方法 adapter.abort_candidate_rank_snapshot：真实 daemon 的冻结/提交必须继续工作，obj_B 不被误改
        rt = EmbodiedAgentRuntime(
            chat_client=_BatchClient(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            abort_tool_batch_hook=adapter.abort_candidate_rank_snapshot,
            sleep_fn=lambda _: None,
        )
        rt.register_tool(
            ToolSpec(name="query_world", description="q", parameters={"type": "object"}),
            _query_world,
        )
        rt.register_tool(
            ToolSpec(name="update_belief", description="u", parameters={"type": "object"}),
            _update_belief,
        )
        rt.run_task(task_label="adapter_abort_freeze", max_turns=1)
        self.assertTrue(receipts and receipts[0]["rejected"])
        self.assertEqual(daemon.beliefs["obj_B"], "confirmed")
        self.assertEqual(adapter.aborts, 0)
        self.assertEqual(
            getattr(daemon, "_emitted_rank_bindings", {}).get("M1", {}).get("object_id"),
            "obj_B",
        )

        # 异常时仍触发显式 adapter.abort_candidate_rank_snapshot
        ctx_err = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task")

        def _err_append(*args, **kwargs):
            raise RuntimeError("ctx_err")

        ctx_err.append_tool_exchange = _err_append  # type: ignore[method-assign]
        rt_err = EmbodiedAgentRuntime(
            chat_client=_BatchClient(),
            context=ctx_err,
            abort_tool_batch_hook=adapter.abort_candidate_rank_snapshot,
            sleep_fn=lambda _: None,
        )
        rt_err.register_tool(
            ToolSpec(name="query_world", description="q", parameters={"type": "object"}),
            _query_world,
        )
        rt_err.register_tool(
            ToolSpec(name="update_belief", description="u", parameters={"type": "object"}),
            _update_belief,
        )
        with self.assertRaisesRegex(RuntimeError, "ctx_err"):
            rt_err.run_task(task_label="adapter_abort_err", max_turns=1)
        self.assertEqual(adapter.aborts, 1)

    def test_r7_transport_error_prefix_outer_http_status_bidirectional_request_counts(self) -> None:
        """先剥离 transport_error: 后立即判定外层 http_NNN：503:401 重试成功（>=2次），401:503 立即终止（1次）。"""
        self.assertEqual(_extract_outer_http_status("transport_error:http_503:http_401"), 503)
        self.assertEqual(_extract_outer_http_status("transport_error:http_401:http_503"), 401)
        self.assertTrue(_is_retryable_failover_error("transport_error:http_503:http_401"))
        self.assertFalse(_is_retryable_failover_error("transport_error:http_401:http_503"))

        # 方向 1：transport_error:http_503:http_401 -> 运行时重试并在第 2 次请求成功
        req_503 = {"n": 0}

        class _Client503ThenOk:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                req_503["n"] += 1
                if req_503["n"] == 1:
                    return AssistantTurn(
                        fallback=True,
                        error_reason="transport_error:http_503:http_401",
                        provider_used="opencode",
                        model_used="",
                    )
                return AssistantTurn(
                    tool_calls=(ToolCall(call_id="ok1", name="finish_task", arguments={}),),
                    usage=TurnUsage(prompt_tokens=8, completion_tokens=4),
                    provider_used="opencode",
                    model_used="deepseek-v4.1-flash",
                )

        rt_ok = EmbodiedAgentRuntime(
            chat_client=_Client503ThenOk(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            before_finish_hook=lambda call: FinishCheckResult(allowed=True, reason="subtask_stop"),
            sleep_fn=lambda _: None,
        )
        res_ok = rt_ok.run_task(task_label="dir_503_401", max_turns=3)
        self.assertTrue(res_ok.completed)
        self.assertGreaterEqual(req_503["n"], 2)

        # 方向 2：transport_error:http_401:http_503 -> 运行时立即 fail-fast，实际请求数严格为 1
        req_401 = {"n": 0}

        class _Client401FailFast:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                req_401["n"] += 1
                return AssistantTurn(
                    fallback=True,
                    error_reason="transport_error:http_401:http_503",
                    provider_used="opencode",
                    model_used="",
                )

        rt_fail = EmbodiedAgentRuntime(
            chat_client=_Client401FailFast(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            sleep_fn=lambda _: None,
        )
        res_fail = rt_fail.run_task(task_label="dir_401_503", max_turns=3)
        self.assertFalse(res_fail.completed)
        self.assertEqual(req_401["n"], 1)
        self.assertEqual(res_fail.termination_reason, "transport_error:http_401:http_503")

    def test_r7_pinned_expected_model_provenance_in_receipt_resume_and_runtime_metrics(self) -> None:
        """无模型属性客户端分别显式传入 expected_model=A/B 时，收据、续跑比对与 runtime_metrics 均准确区分。"""
        from embodied_navigation.agent.adapters.habitat_official_episodes import run_official_benchmark

        ep_spec = OfficialEpisodeSpec(
            benchmark="ovon",
            episode_id="ep_prov_ab",
            scene_id="hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
            scene_code="00800",
            scene_dataset_config="",
            start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
            subtasks=(
                OfficialSubtaskGoal(
                    subtask_index=1,
                    subtask_id="sub_1",
                    target_category="chair",
                    goal_type="object",
                    instruction="find chair",
                    stop_radius_m=0.25,
                    max_primitive_steps=100,
                    goals=(
                        OfficialGoalObject(
                            object_id="chair_1",
                            category="chair",
                            position_hab=(1.0, 0.0, 0.0),
                            view_points_hab=((0.8, 0.0, 0.0),),
                        ),
                    ),
                ),
            ),
        )

        class _FakeSim:
            def __init__(self) -> None:
                self.agents = [mock.Mock()]

            def close(self) -> None:
                pass

        # 无 .config 与 .model 属性的自定义客户端，按当前期望模型回包
        served_model_holder = ["model-alpha"]
        exec_runs = {"n": 0}

        class _ModelLessClient:
            def complete_turn(self, messages, tools):
                return AssistantTurn(
                    tool_calls=(ToolCall(call_id="f1", name="finish_task", arguments={}),),
                    usage=TurnUsage(prompt_tokens=12, completion_tokens=6),
                    provider_used="custom_gw",
                    model_used=served_model_holder[0],
                )

        def _rt_runner(**kw):
            sess_cli = kw["chat_client"]

            class _R:
                def run_sequential_episode(self, *args, **kwargs):
                    exec_runs["n"] += 1
                    rt = EmbodiedAgentRuntime(
                        chat_client=sess_cli,
                        context=PrefixStableContextManager(
                            system_prompt="sys", initial_task_prompt="task"
                        ),
                        before_finish_hook=lambda call: FinishCheckResult(
                            allowed=True, reason="subtask_stop"
                        ),
                        sleep_fn=lambda _: None,
                    )
                    res = rt.run_task(task_label="prov", max_turns=2)
                    return {
                        "observed_ingest_view_names": ["front"],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                        "runtime_metrics": res.runtime_metrics,
                        "subtasks": [
                            {
                                "subtask_id": "sub_1",
                                "target_category": "chair",
                                "goal_type": "object",
                                "valid_gt": True,
                                "stop_called": True,
                                "optimal_geodesic_m": 1.0,
                                "traveled_m": 1.0,
                                "first_stop_traveled_m": 1.0,
                                "first_stop_gt_geo_m": 0.1,
                                "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
                                "first_stop_reached_by_radius": {
                                    "vp_geo_0_25m": True,
                                    "vp_geo_1_0m": True,
                                },
                            }
                        ],
                    }

            return _R()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_file = root / "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb"
            scene_file.parent.mkdir(parents=True, exist_ok=True)
            scene_file.write_bytes(b"glb")
            ds_cfg = root / "hm3d.scene_dataset_config.json"
            ds_cfg.write_text("{}", encoding="utf-8")

            client = _ModelLessClient()
            out_dir = root / "out_prov"

            served_model_holder[0] = "model-alpha"
            sum_a = run_official_benchmark(
                [ep_spec],
                scene_dataset_config=ds_cfg,
                scene_root=root,
                output_dir=out_dir,
                chat_client=client,
                benchmark="ovon",
                max_workers=1,
                disallow_cross_model_fallback=True,
                expected_model="model-alpha",
                resume=True,
                sim_factory_override=lambda _s: lambda: _FakeSim(),
                runner_factory_override=_rt_runner,
            )
            ep_a = json.loads((out_dir / "episodes/00800/ep_prov_ab.json").read_text(encoding="utf-8"))
            self.assertEqual(ep_a["run_config"]["requested_model"], "model-alpha")
            self.assertEqual(ep_a["run_config"]["expected_model"], "model-alpha")
            self.assertEqual(ep_a["runtime_metrics"]["requested_model"], "model-alpha")
            self.assertEqual(sum_a["runtime_metrics"]["requested_models"], ["model-alpha"])
            self.assertEqual(exec_runs["n"], 1)

            # 同目录以 expected_model=model-beta 续跑：run_config 必须识别差异并重跑，收据与指标均更新为 model-beta
            served_model_holder[0] = "model-beta"
            sum_b = run_official_benchmark(
                [ep_spec],
                scene_dataset_config=ds_cfg,
                scene_root=root,
                output_dir=out_dir,
                chat_client=client,
                benchmark="ovon",
                max_workers=1,
                disallow_cross_model_fallback=True,
                expected_model="model-beta",
                resume=True,
                sim_factory_override=lambda _s: lambda: _FakeSim(),
                runner_factory_override=_rt_runner,
            )
            ep_b = json.loads((out_dir / "episodes/00800/ep_prov_ab.json").read_text(encoding="utf-8"))
            self.assertEqual(exec_runs["n"], 2)
            self.assertEqual(ep_b["run_config"]["requested_model"], "model-beta")
            self.assertEqual(ep_b["run_config"]["expected_model"], "model-beta")
            self.assertEqual(ep_b["runtime_metrics"]["requested_model"], "model-beta")
            self.assertEqual(sum_b["runtime_metrics"]["requested_models"], ["model-beta"])

    def test_r7_p2_3_segmented_reset_cumulative_prompt_tokens(self) -> None:
        """三题 100 -> 重置 20 -> 同段 50 按分段总量+当前段累计精确恢复 150 且覆盖完整。"""
        base_sub = {
            "goal_type": "object",
            "valid_gt": True,
            "stop_called": True,
            "optimal_geodesic_m": 1.0,
            "traveled_m": 1.0,
            "first_stop_traveled_m": 1.0,
            "first_stop_gt_geo_m": 0.1,
            "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
            "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True},
        }
        ep_reset = {
            "status": "ok",
            "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
            "episode_id": "ep_seg_reset",
            "eval_mode": "sequential_multi_task",
            "memory_carryover": True,
            "observed_ingest_view_names": ["front"],
            "missing_ingest_view_names": [],
            "incomplete_surround_frames": 0,
            "runtime_metrics": {},
            "subtasks": [
                {**base_sub, "subtask_id": "sub_1", "context_metrics": {"total_prompt_tokens": 100}},
                {
                    **base_sub,
                    "subtask_id": "sub_2",
                    "runtime_metrics": {"total_prompt_tokens": 20},
                    "context_metrics": {"total_prompt_tokens": 20},
                },
                {**base_sub, "subtask_id": "sub_3", "context_metrics": {"total_prompt_tokens": 50}},
            ],
        }
        summary = summarize_official_benchmark_records(
            [ep_reset],
            benchmark="goat",
            total_target_episodes=1,
        )
        rm = summary["runtime_metrics"]
        self.assertEqual(rm["field_coverage"]["total_prompt_tokens"]["complete_episodes"], 1)
        self.assertEqual(rm["field_coverage"]["total_prompt_tokens"]["missing_episodes"], 0)
        self.assertEqual(rm["total_prompt_tokens"], 150)

        # R8 下界重置精进：累计 100 -> 仅增量 100（当前段下界 200）-> 重置后仅累计 150 -> 精确得到 200 + 150 = 350
        ep_delta_then_reset = {
            **ep_reset,
            "episode_id": "ep_delta_then_reset",
            "subtasks": [
                {**base_sub, "subtask_id": "sub_1", "context_metrics": {"total_prompt_tokens": 100}},
                {**base_sub, "subtask_id": "sub_2", "runtime_metrics": {"total_prompt_tokens": 100}},
                {**base_sub, "subtask_id": "sub_3", "context_metrics": {"total_prompt_tokens": 150}},
            ],
        }
        sum_r8 = summarize_official_benchmark_records(
            [ep_delta_then_reset],
            benchmark="goat",
            total_target_episodes=1,
        )
        self.assertEqual(sum_r8["runtime_metrics"]["total_prompt_tokens"], 350)
        self.assertEqual(
            sum_r8["runtime_metrics"]["field_coverage"]["total_prompt_tokens"]["complete_episodes"],
            1,
        )

    def test_r8_multiline_transport_error_and_world_milestone_commit_adapter_precedence(self) -> None:
        """多行错误串不阻断异常头剥离（401 仅请求 1 次），且 world_milestone_fn 单方法适配器不遮蔽真实工具 daemon。"""
        # 1) P1-10 多行错误串：transport_error:RuntimeError:http_401:connection reset\nupstream -> 不可重试且仅请求 1 次
        multiline_err = "transport_error:RuntimeError:http_401:connection reset\nupstream"
        self.assertEqual(_extract_outer_http_status(multiline_err), 401)
        self.assertFalse(_is_retryable_failover_error(multiline_err))

        calls_multiline = {"n": 0}

        class _Multiline401Client:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                calls_multiline["n"] += 1
                return AssistantTurn(
                    fallback=True,
                    error_reason=multiline_err,
                    provider_used="opencode",
                    model_used="",
                )

        rt_ml = EmbodiedAgentRuntime(
            chat_client=_Multiline401Client(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            sleep_fn=lambda _: None,
        )
        res_ml = rt_ml.run_task(task_label="multiline_401", max_turns=3)
        self.assertFalse(res_ml.completed)
        self.assertEqual(calls_multiline["n"], 1)

        # 2) P1-3：world_milestone_fn 绑在仅实现 commit 的适配器上，注册工具绑在真实 daemon 上 -> 真实 daemon 冻结仍生效
        from embodied_navigation.agent.tools.embodied_tools.navigation import (
            abort_candidate_rank_snapshot,
            commit_candidate_rank_snapshot,
            freeze_candidate_rank_snapshot,
            record_emitted_rank_bindings,
            resolve_target_reference,
        )

        class _CommitOnlyMilestoneAdapter:
            def __init__(self) -> None:
                self.commits = 0

            def milestone(self, _label: str) -> str:
                return "ms"

            def commit_candidate_rank_snapshot(self, delivered_results=None) -> None:
                self.commits += 1

        class _RealToolDaemon:
            def __init__(self) -> None:
                self.beliefs: dict[str, str] = {"obj_A": "tentative", "obj_B": "confirmed"}
                self.live_candidates: list[dict[str, object]] = [
                    {
                        "id": "M1",
                        "candidate_rank": "M1",
                        "object_id": "obj_B",
                        "label": "chair",
                        "xy": [2.0, 0.0],
                        "z": 0.0,
                    }
                ]

            def freeze_candidate_rank_snapshot(self) -> None:
                freeze_candidate_rank_snapshot(self)

            def commit_candidate_rank_snapshot(self, delivered_results=None) -> None:
                commit_candidate_rank_snapshot(self, delivered_results=delivered_results)

            def abort_candidate_rank_snapshot(self) -> None:
                abort_candidate_rank_snapshot(self)

        ms_adapter = _CommitOnlyMilestoneAdapter()
        daemon = _RealToolDaemon()
        record_emitted_rank_bindings(
            daemon,
            [
                {
                    "id": "M1",
                    "candidate_rank": "M1",
                    "object_id": "obj_A",
                    "label": "chair",
                    "xy": [1.0, 0.0],
                    "z": 0.0,
                }
            ],
        )
        receipts: list[dict[str, object]] = []

        def _query_world(call: ToolCall) -> ToolResult:
            record_emitted_rank_bindings(daemon, daemon.live_candidates)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={"candidates": list(daemon.live_candidates)},
            )

        def _update_belief(call: ToolCall) -> ToolResult:
            resolved = resolve_target_reference(
                daemon,
                object_id=str(call.arguments["object_id"]),
                candidates=daemon.live_candidates,
                robot_mem=[0.0, 0.0, 0.0],
            )
            if resolved.get("id_reassigned_warning"):
                rec = {"rejected": True}
                receipts.append(rec)
                return ToolResult(call_id=call.call_id, name=call.name, payload=rec)
            oid = str(resolved.get("object_id") or "")
            if oid in daemon.beliefs:
                daemon.beliefs[oid] = str(call.arguments["status"])
            rec = {"rejected": False}
            receipts.append(rec)
            return ToolResult(call_id=call.call_id, name=call.name, payload=rec)

        _query_world._rank_snapshot_daemon = daemon  # type: ignore[attr-defined]
        _update_belief._rank_snapshot_daemon = daemon  # type: ignore[attr-defined]

        class _BatchClient:
            config = _make_cfg()

            def complete_turn(self, messages, tools):
                return AssistantTurn(
                    tool_calls=(
                        ToolCall(call_id="c1", name="query_world", arguments={}),
                        ToolCall(
                            call_id="c2",
                            name="update_belief",
                            arguments={"object_id": "M1", "status": "refuted"},
                        ),
                    ),
                    usage=TurnUsage(prompt_tokens=10, completion_tokens=5),
                    provider_used="opencode",
                    model_used="deepseek-v4.1-flash",
                )

        rt = EmbodiedAgentRuntime(
            chat_client=_BatchClient(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            world_milestone_fn=ms_adapter.milestone,
            sleep_fn=lambda _: None,
        )
        rt.register_tool(
            ToolSpec(name="query_world", description="q", parameters={"type": "object"}),
            _query_world,
        )
        rt.register_tool(
            ToolSpec(name="update_belief", description="u", parameters={"type": "object"}),
            _update_belief,
        )
        rt.run_task(task_label="ms_adapter_shadow", max_turns=1)
        self.assertTrue(receipts and receipts[0]["rejected"])
        self.assertEqual(daemon.beliefs["obj_B"], "confirmed")
        self.assertEqual(ms_adapter.commits, 0)
        self.assertEqual(
            getattr(daemon, "_emitted_rank_bindings", {}).get("M1", {}).get("object_id"),
            "obj_B",
        )

if __name__ == "__main__":
    unittest.main()
