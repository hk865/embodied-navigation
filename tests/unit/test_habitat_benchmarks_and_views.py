"""CPU unit tests for Official Habitat Scorer Parity, 360 surround views, map feeds, and PixelGoal."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from embodied_navigation.agent.prompts import (
    AGENT_RUNTIME_SYSTEM_PROMPT,
    build_agent_system_prompt,
)
from embodied_navigation.agent.runtime import (
    AssistantTurn,
    EmbodiedAgentRuntime,
    FinishCheckResult,
    PrefixStableContextManager,
    ToolCall,
    TurnUsage,
)
from embodied_navigation.agent.tools import (
    audit_cot_trace_file,
    backproject_pixel_3d,
    build_agent_tools,
    build_compact_map_digest,
    classify_scene_split,
    compute_body_4dir_clearance,
    evaluate_subtask_parity,
    extract_scene_code,
    format_reconciliation_markdown,
    render_map_attachments,
    render_surround_images,
    replay_run_directory,
    resolve_pixel_in_view,
    update_surround_occupancy,
    wilson_ci,
)
from embodied_navigation.localization_mapping.semantic_mapping import (
    GlobalRegionMemory,
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
    TextureKeyframeSelector,
)
from embodied_navigation.planning.exploration.habitat import (
    DepthOccupancyGrid,
)


class TestHabitatOfficialScorerParity(unittest.TestCase):
    def test_scene_split_and_wilson_ci(self) -> None:
        self.assertEqual(extract_scene_code("/data/hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb"), "00800")
        self.assertEqual(classify_scene_split("00800-TEEsavR23oF"), "dev_5scenes")
        self.assertEqual(classify_scene_split("00810"), "dev_5scenes")
        self.assertEqual(classify_scene_split("00855-xyz"), "unseen")

        lo, hi = wilson_ci(13, 16)
        self.assertAlmostEqual(lo, 0.5699, places=3)
        self.assertAlmostEqual(hi, 0.9341, places=3)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_parity_columns_stop_requirement_and_dual_radius(self) -> None:
        # 1) Reached 0.20 m but failed to call STOP (budget_exhausted) -> SR=0, OSR=1 when same-step flags given
        row_no_stop = {
            "subtask_id": "goal_01",
            "target_category": "bed",
            "valid_gt": True,
            "sr": 0.0,
            "osr": 1.0,
            "optimal_geodesic_m": 6.0,
            "traveled_m": 12.0,
            "end_gt_geo_m": 0.20,
            "end_gt_euc_m": 0.40,
            "min_gt_geo_m": 0.18,
            "min_gt_euc_m": 0.35,
            "reached_by_radius": {
                "vp_geo_0_25m": True,
                "vp_geo_1_0m": True,
                "vp_geo_1_8m": True,
                "dual_gate_1_0m": True,
                "dual_gate_1_8m": True,
            },
            "stop_called": False,
            "termination_reason": "environment_budget_exhausted",
        }
        p1 = evaluate_subtask_parity(row_no_stop, scene_id="00800-TEEsavR23oF", subtask_index=1)
        self.assertEqual(p1["outcome_bucket"], "budget_exhausted")
        for col in ("vp_geo_0_25m", "vp_geo_1_0m", "dual_gate_1_0m", "dual_gate_1_8m"):
            self.assertEqual(p1["metrics"][col]["sr"], 0.0)
            self.assertEqual(p1["metrics"][col]["spl"], 0.0)
            self.assertEqual(p1["metrics"][col]["osr"], 1.0)
            self.assertTrue(p1["metrics"][col]["osr_exact"])

        # 2) Valid single-stop at geo=0.98 m, euc=2.34 m (no false_stops) -> passes vp_geo@1.0m, fails dual_gate@1.8m & vp_geo@0.25m
        row_vp_only = {
            "subtask_id": "goal_01",
            "target_category": "chair",
            "valid_gt": True,
            "sr": 0.0,
            "osr": 0.0,
            "optimal_geodesic_m": 2.5,
            "traveled_m": 5.0,
            "end_gt_geo_m": 0.98,
            "end_gt_euc_m": 2.34,
            "termination_reason": "verified_object_proximity",
            "false_stops": 0,
        }
        p2 = evaluate_subtask_parity(row_vp_only, scene_id="00810-CrMo8WxCyVb", subtask_index=1)
        self.assertTrue(p2["stop_called"])
        self.assertEqual(p2["metrics"]["vp_geo_0_25m"]["sr"], 0.0)
        self.assertEqual(p2["metrics"]["vp_geo_1_0m"]["sr"], 1.0)
        self.assertAlmostEqual(p2["metrics"]["vp_geo_1_0m"]["spl"], 0.5, places=4)
        self.assertEqual(p2["metrics"]["dual_gate_1_0m"]["sr"], 0.0)
        self.assertEqual(p2["metrics"]["dual_gate_1_8m"]["sr"], 0.0)

        # 3) Official single-stop vp_geo_* must NOT allow retry after rejected/false first STOP
        row_retry_after_reject = {
            "subtask_id": "goal_03",
            "target_category": "couch",
            "valid_gt": True,
            "sr": 1.0,
            "first_stop_sr": 0.0,
            "osr": 1.0,
            "stop_radius_m": 1.8,
            "optimal_geodesic_m": 2.0,
            "traveled_m": 8.0,
            "end_gt_geo_m": 0.20,
            "end_gt_euc_m": 0.45,
            "termination_reason": "verified_object_proximity",
            "false_stops": 0,
        }
        p3 = evaluate_subtask_parity(
            row_retry_after_reject,
            scene_id="00800-TEEsavR23oF",
            subtask_index=3,
            trace_audit={"finish_rejected_count": 1, "stop_called_accepted": True},
        )
        self.assertEqual(p3["metrics"]["dual_gate_1_8m"]["sr"], 1.0)
        self.assertEqual(p3["metrics"]["vp_geo_0_25m"]["sr"], 0.0)
        self.assertEqual(p3["metrics"]["vp_geo_1_0m"]["sr"], 0.0)

        # New runner format with explicit first_stop_gt_geo_m & frozen first_stop_reached_by_radius:
        # Even if agent later walked to 0.20m after rejected first stop, vp_geo_* OSR uses frozen first-stop flags!
        row_first_stop_logged = {
            **row_retry_after_reject,
            "first_stop_gt_geo_m": 3.5,
            "first_stop_traveled_m": 2.0,
            "reached_by_radius": {
                "vp_geo_0_25m": True,
                "vp_geo_1_0m": True,
                "vp_geo_1_8m": True,
                "dual_gate_1_0m": True,
                "dual_gate_1_8m": True,
            },
            "first_stop_reached_by_radius": {
                "vp_geo_0_25m": False,
                "vp_geo_1_0m": False,
                "vp_geo_1_8m": False,
                "dual_gate_1_0m": False,
                "dual_gate_1_8m": False,
            },
        }
        p3b = evaluate_subtask_parity(row_first_stop_logged, scene_id="00800-TEEsavR23oF", subtask_index=3)
        self.assertEqual(p3b["metrics"]["vp_geo_0_25m"]["sr"], 0.0)
        self.assertEqual(p3b["metrics"]["vp_geo_0_25m"]["osr"], 0.0)
        self.assertTrue(p3b["metrics"]["vp_geo_0_25m"]["osr_exact"])
        self.assertEqual(p3b["metrics"]["vp_geo_1_0m"]["sr"], 0.0)
        self.assertEqual(p3b["metrics"]["dual_gate_1_0m"]["osr"], 1.0)
        self.assertTrue(p3b["metrics"]["dual_gate_1_0m"]["osr_exact"])
        self.assertEqual(p3b["metrics"]["dual_gate_1_8m"]["sr"], 1.0)

        # Legacy report without min_gt_geo_m and stop_called=False still counts end_gt_geo_m for vp_geo_* OSR
        row_legacy_no_stop_end = {
            "subtask_id": "goal_04",
            "target_category": "bed",
            "valid_gt": True,
            "sr": 0.0,
            "osr": 1.0,
            "optimal_geodesic_m": 4.0,
            "traveled_m": 10.0,
            "end_gt_geo_m": 0.20,
            "end_gt_euc_m": 1.40,
            "stop_called": False,
            "termination_reason": "environment_budget_exhausted",
        }
        p3c = evaluate_subtask_parity(row_legacy_no_stop_end, scene_id="00800-TEEsavR23oF", subtask_index=4)
        self.assertEqual(p3c["metrics"]["vp_geo_0_25m"]["sr"], 0.0)
        self.assertEqual(p3c["metrics"]["vp_geo_0_25m"]["osr"], 1.0)
        self.assertFalse(p3c["metrics"]["vp_geo_0_25m"]["osr_exact"])

        # 6-decimal rounding parity preserves dual_gate_1_0m boundary (0.6004 > 0.600 -> False)
        row_6dec = {
            "subtask_id": "goal_01",
            "target_category": "chair",
            "valid_gt": True,
            "sr": 1.0,
            "optimal_geodesic_m": round(2.123456, 6),
            "traveled_m": round(2.234567, 6),
            "end_gt_geo_m": round(0.6004, 6),
            "end_gt_euc_m": round(0.80, 6),
            "termination_reason": "verified_object_proximity",
        }
        p6 = evaluate_subtask_parity(row_6dec, scene_id="00800-TEEsavR23oF", subtask_index=1)
        self.assertEqual(p6["metrics"]["dual_gate_1_0m"]["sr"], 0.0)

        # 4) Unsynchronized min_gt_geo_m + min_gt_euc_m without same-step reached_by_radius MUST NOT fake dual_gate OSR or osr_exact
        row_unsync = {
            "subtask_id": "goal_01",
            "target_category": "chair",
            "valid_gt": True,
            "sr": 0.0,
            "osr": 1.0,
            "optimal_geodesic_m": 4.0,
            "traveled_m": 10.0,
            "end_gt_geo_m": 5.0,
            "end_gt_euc_m": 5.0,
            "min_gt_geo_m": 0.10,
            "min_gt_euc_m": 0.40,
            "stop_called": False,
            "termination_reason": "environment_budget_exhausted",
        }
        p4 = evaluate_subtask_parity(row_unsync, scene_id="00800-TEEsavR23oF", subtask_index=1)
        self.assertEqual(p4["metrics"]["dual_gate_1_0m"]["osr"], 0.0)
        self.assertFalse(p4["metrics"]["dual_gate_1_0m"]["osr_exact"])
        self.assertFalse(p4["metrics"]["dual_gate_1_8m"]["osr_exact"])
        self.assertFalse(p4["metrics"]["vp_geo_0_25m"]["osr_exact"])

        # 5) Strict `<` threshold on official viewpoint_geodesic (0.2504 or exact 0.25 must be False)
        row_exact_boundary = {
            "subtask_id": "goal_01",
            "target_category": "chair",
            "valid_gt": True,
            "sr": 1.0,
            "optimal_geodesic_m": 2.0,
            "traveled_m": 2.0,
            "end_gt_geo_m": 0.2504,
            "end_gt_euc_m": 0.50,
            "first_stop_gt_geo_m": 0.2500,
            "first_stop_traveled_m": 2.0,
            "termination_reason": "verified_object_proximity",
        }
        p5 = evaluate_subtask_parity(row_exact_boundary, scene_id="00800-TEEsavR23oF", subtask_index=1)
        self.assertEqual(p5["metrics"]["vp_geo_0_25m"]["sr"], 0.0)
        self.assertEqual(p5["metrics"]["vp_geo_1_0m"]["sr"], 1.0)

    def test_replay_run_directory_splits_dev_unseen_and_reconciles_denominators(self) -> None:
        from scripts.eval_habitat_scorer import main as scorer_cli_main

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Scene 1: Dev 00800 (2 subtasks: 1 success, 1 excluded no_gt)
            d0 = root / "00800-TEEsavR23oF"
            d0.mkdir(parents=True)
            (d0 / "habitat_eval_report.json").write_text(
                json.dumps(
                    {
                        "scene_id": "00800-TEEsavR23oF",
                        "status": "ok",
                        "sr": 1.0,
                        "osr": 1.0,
                        "spl": 0.8,
                        "subtasks": [
                            {
                                "subtask_id": "goal_01",
                                "target_category": "chair",
                                "valid_gt": True,
                                "sr": 1.0,
                                "first_stop_sr": 1.0,
                                "osr": 1.0,
                                "optimal_geodesic_m": 4.0,
                                "traveled_m": 5.0,
                                "end_gt_geo_m": 0.22,
                                "end_gt_euc_m": 0.60,
                                "min_gt_geo_m": 0.22,
                                "min_gt_euc_m": 0.60,
                                "termination_reason": "verified_object_proximity",
                            },
                            {
                                "subtask_id": "goal_02",
                                "target_category": "couch",
                                "valid_gt": False,
                                "skipped_reason": "no_reachable_gt",
                                "sr": 0.0,
                                "osr": 0.0,
                                "traveled_m": 0.0,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (d0 / "agent_cot_traces.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "subtask_id": "goal_01",
                                "turn": 1,
                                "provider_used": "opencode",
                                "tool_calls": [{"id": "c1", "name": "goto_pixel", "arguments": {"pixel_xy": [256, 256]}}],
                                "tool_results": [{"name": "goto_pixel", "payload": {"robot_xyz": [0.0, 0.0, 0.0], "traveled_m": 2.0}}],
                            }
                        ),
                        json.dumps(
                            {
                                "subtask_id": "goal_01",
                                "turn": 2,
                                "provider_used": "deepseek_official",
                                "fallback_switched_from": "opencode:http_504",
                                "tool_calls": [{"id": "c2", "name": "finish_task", "arguments": {"target_label": "chair"}}],
                                "tool_results": [{"name": "finish_task", "payload": {"allowed": True, "robot_xyz": [3.0, 0.0, 0.0]}}],
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            # Scene 2: Unseen 00855 (subtask_1 success @ 1.0m, subtask_2 timed out)
            d1 = root / "00855-unseenA"
            d1.mkdir(parents=True)
            (d1 / "habitat_eval_report.json").write_text(
                json.dumps(
                    {
                        "scene_id": "00855-unseenA",
                        "status": "ok",
                        "subtasks": [
                            {
                                "subtask_id": "goal_01",
                                "target_category": "table",
                                "valid_gt": True,
                                "sr": 1.0,
                                "first_stop_sr": 1.0,
                                "osr": 1.0,
                                "optimal_geodesic_m": 3.0,
                                "traveled_m": 3.0,
                                "end_gt_geo_m": 0.45,
                                "end_gt_euc_m": 0.90,
                                "min_gt_geo_m": 0.45,
                                "min_gt_euc_m": 0.90,
                                "termination_reason": "verified_object_proximity",
                            },
                            {
                                "subtask_id": "goal_02",
                                "target_category": "bed",
                                "valid_gt": True,
                                "sr": 0.0,
                                "osr": 0.0,
                                "optimal_geodesic_m": 5.0,
                                "traveled_m": 2.0,
                                "end_gt_geo_m": 4.2,
                                "end_gt_euc_m": 4.5,
                                "min_gt_geo_m": 4.0,
                                "min_gt_euc_m": 4.1,
                                "termination_reason": "http_504_timeout",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Scene 3: Unseen partially-crashed scene (1 completed subtask before crash)
            d2 = root / "00877-crashedB"
            d2.mkdir(parents=True)
            (d2 / "habitat_eval_report.json").write_text(
                json.dumps(
                    {
                        "scene_id": "00877-crashedB",
                        "status": "error",
                        "error": "RuntimeError: EGL_BAD_ALLOC",
                        "subtasks": [
                            {
                                "subtask_id": "goal_01",
                                "target_category": "chair",
                                "valid_gt": True,
                                "sr": 1.0,
                                "first_stop_sr": 1.0,
                                "osr": 1.0,
                                "optimal_geodesic_m": 2.0,
                                "traveled_m": 2.0,
                                "end_gt_geo_m": 0.40,
                                "end_gt_euc_m": 0.80,
                                "termination_reason": "verified_object_proximity",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            audits = audit_cot_trace_file(d0 / "agent_cot_traces.jsonl")
            self.assertTrue(audits["goal_01"]["stop_called_accepted"])
            self.assertEqual(audits["goal_01"]["provider_fallback_turns"], 1)
            self.assertAlmostEqual(audits["goal_01"]["step_displacement_m"], 3.0, places=3)

            rep = replay_run_directory(root, expected_scenes=["00800", "00855", "00877", "00999"])
            denom = rep["denominator_reconciliation"]
            self.assertEqual(denom["scenes_expected"], 4)
            self.assertEqual(denom["scenes_found"], 3)
            self.assertEqual(denom["scenes_crashed"], 1)
            self.assertEqual(denom["scenes_missing"], ["00999"])
            self.assertEqual(denom["subtasks_total"], 5)
            self.assertEqual(denom["subtasks_included"], 4)
            self.assertEqual(denom["subtasks_excluded_no_gt"], 1)
            self.assertEqual(denom["subtasks_timed_out"], 1)

            dev_over = rep["splits"]["dev_5scenes"]["overall"]
            unseen_over = rep["splits"]["unseen"]["overall"]
            self.assertEqual(dev_over["n_included"], 1)
            self.assertEqual(dev_over["columns"]["vp_geo_0_25m"]["sr"], 1.0)
            self.assertEqual(unseen_over["n_included"], 3)
            self.assertAlmostEqual(unseen_over["columns"]["dual_gate_1_0m"]["sr"], round(2 / 3, 4), places=4)
            self.assertEqual(rep["splits"]["unseen"]["subtask_1"]["columns"]["dual_gate_1_0m"]["sr"], 1.0)
            self.assertEqual(rep["splits"]["unseen"]["subtasks_2_plus"]["columns"]["dual_gate_1_0m"]["sr"], 0.0)

            md = format_reconciliation_markdown(rep)
            self.assertIn("dev_5scenes", md)
            self.assertIn("unseen", md)

            out_json = root / "parity.json"
            out_md = root / "parity.md"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = scorer_cli_main(
                    [
                        "--run-dir",
                        str(root),
                        "--expected-scenes",
                        "00800",
                        "00855",
                        "00877",
                        "00999",
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())


class TestSurroundViewsMapFeedsAndPixelGoal(unittest.TestCase):
    def test_mosaic_and_pixel_backprojection_geometry(self) -> None:
        # Mosaic coordinate mapping (W=64, H=64 -> 128x128)
        self.assertEqual(resolve_pixel_in_view([10, 12], view="mosaic", img_width=64, img_height=64), ("front", 10.0, 12.0))
        self.assertEqual(resolve_pixel_in_view([74, 12], view="mosaic", img_width=64, img_height=64), ("right", 10.0, 12.0))
        self.assertEqual(resolve_pixel_in_view([10, 76], view="mosaic", img_width=64, img_height=64), ("left", 10.0, 12.0))
        self.assertEqual(resolve_pixel_in_view([74, 76], view="mosaic", img_width=64, img_height=64), ("back", 10.0, 12.0))
        self.assertEqual(
            resolve_pixel_in_view([0.5, 0.5], view="front", img_width=100, img_height=100, normalized=True),
            ("front", 49.5, 49.5),
        )
        with self.assertRaises(ValueError):
            resolve_pixel_in_view([200, 10], view="front", img_width=100, img_height=100)

        # Pinhole backprojection: robot at (1.0, 2.0, 0.0), yaw = +pi/2 (+Y world forward)
        depth = np.full((64, 64), 3.0, dtype=np.float32)
        # Center pixel in front view -> +Y world at (1.0, 5.0, 0.88)
        p_front = backproject_pixel_3d(
            depth, (32.0, 32.0), robot_xyz_mem=[1.0, 2.0, 0.0], robot_yaw_rad=math.pi / 2.0, view="front"
        )
        self.assertIsNotNone(p_front)
        self.assertAlmostEqual(p_front["world_xyz"][0], 1.0, places=2)
        self.assertAlmostEqual(p_front["world_xyz"][1], 5.0, places=2)
        self.assertAlmostEqual(p_front["world_xyz"][2], 0.88, places=2)
        self.assertAlmostEqual(p_front["bearing_deg"], 0.0, places=1)

        # Center pixel in right view (-90 deg from +Y = +X world) -> (4.0, 2.0, 0.88)
        p_right = backproject_pixel_3d(
            depth, (32.0, 32.0), robot_xyz_mem=[1.0, 2.0, 0.0], robot_yaw_rad=math.pi / 2.0, view="right"
        )
        self.assertIsNotNone(p_right)
        self.assertAlmostEqual(p_right["world_xyz"][0], 4.0, places=2)
        self.assertAlmostEqual(p_right["world_xyz"][1], 2.0, places=2)
        self.assertAlmostEqual(p_right["bearing_deg"], -90.0, places=1)

        # Invalid NaN depth returns None
        bad_depth = np.full((64, 64), np.nan, dtype=np.float32)
        self.assertIsNone(
            backproject_pixel_3d(bad_depth, (32.0, 32.0), robot_xyz_mem=[0.0, 0.0, 0.0], robot_yaw_rad=0.0)
        )

        # Thin foreground pixel (1.0m) surrounded by 4.0m background wall in 9x9 patch must keep d_center=1.0m
        thin_fg = np.full((64, 64), 4.0, dtype=np.float32)
        thin_fg[32, 32] = 1.0
        p_thin = backproject_pixel_3d(
            thin_fg, (32.0, 32.0), robot_xyz_mem=[0.0, 0.0, 0.0], robot_yaw_rad=0.0, view="front"
        )
        self.assertIsNotNone(p_thin)
        self.assertAlmostEqual(p_thin["planar_depth_m"], 1.0, places=3)
        self.assertAlmostEqual(p_thin["world_xyz"][0], 1.0, places=3)

    def test_surround_rendering_map_panel_and_body_clearance(self) -> None:
        obs = {
            "color_sensor": np.full((64, 64, 3), 200, dtype=np.uint8),
            "color_right": np.full((64, 64, 3), 150, dtype=np.uint8),
            "color_back": np.full((64, 64, 3), 100, dtype=np.uint8),
            "color_left": np.full((64, 64, 3), 50, dtype=np.uint8),
            "depth_sensor": np.full((64, 64), 3.0, dtype=np.float32),
            "depth_right": np.full((64, 64), 3.0, dtype=np.float32),
            "depth_back": np.full((64, 64), 3.0, dtype=np.float32),
            "depth_left": np.full((64, 64), 3.0, dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td) / "frames"
            sep = render_surround_images(obs=obs, frames_dir=fdir, seq=1, surround_mode="separate4")
            self.assertEqual(len(sep), 4)
            self.assertTrue(all(att.path.is_file() for att in sep))

            mos_init = render_surround_images(
                obs=obs, frames_dir=fdir, seq=1, surround_mode="mosaic2x2", prefix="init"
            )
            mos_tool = render_surround_images(
                obs=obs, frames_dir=fdir, seq=1, surround_mode="mosaic2x2", prefix="tool"
            )
            self.assertEqual(len(mos_init), 1)
            self.assertEqual(len(mos_tool), 1)
            self.assertNotEqual(mos_init[0].path, mos_tool[0].path)
            with Image.open(mos_init[0].path) as im:
                self.assertEqual(im.size, (128, 128))

            # Graceful fallback when side cameras missing
            mono_fallback = render_surround_images(
                obs={"color_sensor": obs["color_sensor"]},
                frames_dir=fdir,
                seq=3,
                surround_mode="mosaic2x2",
            )
            self.assertEqual(len(mono_fallback), 1)
            self.assertIn("front RGB", mono_fallback[0].label)

            # 4-dir clearance rotation check: place obstacle wall at world +Y (0, 1.0)
            grid = DepthOccupancyGrid(resolution_m=0.10, max_depth_m=4.5)
            for ix in range(-5, 6):
                grid._grid_for(0.0)[(ix, 10)] = 1
            clr_yaw0 = compute_body_4dir_clearance(grid, [0.0, 0.0, 0.0], yaw_rad=0.0)
            clr_yaw90 = compute_body_4dir_clearance(grid, [0.0, 0.0, 0.0], yaw_rad=math.pi / 2.0)
            self.assertLess(clr_yaw0["left"], 1.3)
            self.assertGreater(clr_yaw0["front"], 3.0)
            self.assertLess(clr_yaw90["front"], 1.3)

    def test_pixel_goal_tools_runtime_and_compact_map_feed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            frames_dir = out_dir / "frames"
            frames_dir.mkdir(parents=True)

            mem = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=1.8)
            tex = TextureKeyframeSelector()
            reg_mem = GlobalRegionMemory(mem, tex)
            grid = DepthOccupancyGrid(resolution_m=0.10, max_depth_m=5.5)

            front_rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
            front_depth = np.full((64, 64), 3.0, dtype=np.float32)
            # Lower half (rows 45..64) sees walkable floor at 2.0m; upper rows see chair/obstacle at 3.0m
            front_depth[48:, :] = 2.0
            right_rgb = np.full((64, 64, 3), 90, dtype=np.uint8)
            right_depth = np.full((64, 64), 2.5, dtype=np.float32)

            front_png = frames_dir / "front_0.png"
            Image.fromarray(front_rgb).save(front_png)

            class _FakeSim:
                def get_sensor_observations(self) -> dict[str, np.ndarray]:
                    return {
                        "color_sensor": front_rgb,
                        "depth_sensor": front_depth,
                        "color_right": right_rgb,
                        "depth_right": right_depth,
                        "color_back": front_rgb,
                        "depth_back": front_depth,
                        "color_left": front_rgb,
                        "depth_left": front_depth,
                    }

            class _FakeDaemon:
                def read_observation(self):
                    return self.sim.get_sensor_observations()

                def sensor_poses(self):
                    from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
                    return capture_sensor_poses(self.sim)

                def __init__(self) -> None:
                    self.sim = _FakeSim()
                    self.output_dir = out_dir
                    self.frames_dir = frames_dir
                    self.memory = mem
                    self.occ_grid = grid
                    self.texture_selector = tex
                    self.region_memory = reg_mem
                    self.vision_client = None
                    self.vision_has_seg = False
                    self.vision_has_embed = False
                    self.vision_backend = "none"
                    self.current_kf_id = "kf_0001"
                    self.current_raw_rgb_path = front_png
                    self.current_vis_rgb_path = front_png
                    self.current_zone_id = "R1"
                    self.current_detections = []
                    self.pose = [0.0, 0.0, 0.0]
                    self.yaw = 0.0

                def agent_pose(self) -> tuple[list[float], float, np.ndarray]:
                    return list(self.pose), self.yaw, np.zeros(3)

                def current_candidates(self, target_label: str) -> list[dict]:
                    return self.occ_grid.extract_frontiers(self.pose, max_candidates=4)

                def is_within_observed_map(self, goal_mem, *, max_margin_m: float = 1.2) -> bool:
                    return True

                def ingest_sensor_frame(self, **_kwargs) -> dict:
                    return {
                        "seq": 1,
                        "robot_mem": list(self.pose),
                        "yaw_deg": math.degrees(self.yaw),
                        "zone_id": "R1",
                        "region_label": "living_room",
                        "zone_changed": False,
                        "keyframe_id": "kf_0001",
                    }

                def render_floorplan_if_needed(self, target_label: str, *, force: bool = False) -> Path | None:
                    return self.occ_grid.render_global_floorplan(
                        self.frames_dir / "fp_test.png", self.pose, self.yaw
                    )

                def deferred_scan_keyframes(self, q, kfs, max_kfs=2):
                    return [], []

            daemon = _FakeDaemon()
            grid.update(front_depth, [0.0, 0.0, 0.0], 0.0)
            extra = update_surround_occupancy(daemon, daemon.sim.get_sensor_observations())
            self.assertEqual(extra, 3)

            digest = build_compact_map_digest(daemon, "chair")
            self.assertIn("clearance_4dir_m", digest)
            self.assertIn("candidates_count", digest)

            panel_atts = render_map_attachments(
                daemon,
                "chair",
                frames_dir=frames_dir,
                seq=1,
                map_feed_mode="compact_panel",
                include_floorplan=True,
                force_floorplan=True,
            )
            self.assertEqual(len(panel_atts), 1)
            self.assertTrue(panel_atts[0].path.is_file())

            goal_calls: list[list[float]] = []

            def _step_goal(gmem):
                goal_calls.append([float(v) for v in gmem])
                daemon.pose = [float(gmem[0]), float(gmem[1]), float(gmem[2])]
                return {"status": "completed", "reason": "waypoint_reached", "traveled_m": 2.4, "primitives": 10}

            tools = build_agent_tools(
                daemon=daemon,
                active_target_getter=lambda: "chair",
                step_goal_fn=_step_goal,
                step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c, "traveled_m": 0.0},
                surround_mode="mosaic2x2",
                map_feed_mode="compact_panel",
                enable_pixel_goal=True,
            )

            class _ScriptedClient:
                def __init__(self) -> None:
                    self.turns = [
                        AssistantTurn(
                            tool_calls=(
                                ToolCall(
                                    "t1",
                                    "query_pixel_3d",
                                    {"pixel_xy": [32, 32], "view": "right"},
                                ),
                                ToolCall(
                                    "t2",
                                    "goto_pixel",
                                    {"pixel_xy": [32, 32], "view": "front"},
                                ),
                            ),
                            usage=TurnUsage(prompt_tokens=200, cached_tokens=100),
                        ),
                        AssistantTurn(
                            tool_calls=(ToolCall("t3", "finish_task", {"target_label": "chair"}),),
                            usage=TurnUsage(prompt_tokens=300, cached_tokens=200),
                        ),
                    ]

                def complete_turn(self, messages, tools_arg):
                    return self.turns.pop(0)

            sys_prompt = build_agent_system_prompt(
                surround_mode="mosaic2x2",
                map_feed_mode="compact_panel",
                enable_pixel_goal=True,
            )
            self.assertIn("mosaic2x2", sys_prompt)
            self.assertIn("goto_pixel", sys_prompt)
            self.assertNotIn("mosaic2x2", AGENT_RUNTIME_SYSTEM_PROMPT)

            ctx = PrefixStableContextManager(
                system_prompt=sys_prompt,
                initial_task_prompt="Find chair",
                allowed_image_roots=[out_dir],
            )
            rt = EmbodiedAgentRuntime(
                chat_client=_ScriptedClient(),
                context=ctx,
                before_finish_hook=lambda _c: FinishCheckResult(allowed=True, reason="verified"),
            )
            for sp, hd in tools:
                rt.register_tool(sp, hd)
            res = rt.run_task(task_label="chair", initial_observation_text="init", max_turns=4)
            self.assertTrue(res.completed)
            # t1 queried right view (depth=2.5m, -Y=2.5m)
            t1_payload = res.traces[0]["tool_results"][0]["payload"]
            self.assertTrue(t1_payload["valid"])
            self.assertEqual(t1_payload["view"], "right")
            self.assertAlmostEqual(t1_payload["world_xyz"][1], -2.5, places=1)
            # t2 navigated to front obstacle at 3.0m with automatic 0.60m standoff -> x=2.40m
            self.assertEqual(len(goal_calls), 1)
            self.assertAlmostEqual(goal_calls[0][0], 2.4, places=2)
            t2_payload = res.traces[0]["tool_results"][1]["payload"]
            self.assertIn("map_digest", t2_payload)
            self.assertNotIn("rgb_path", json.dumps(t2_payload))

            # Additional direct tool checks: floor click (0 standoff), mosaic BR->back, local map in query_world, blacklist
            tool_map = {sp.name: hd for sp, hd in tools}
            daemon.pose = [0.0, 0.0, 0.0]
            res_floor = tool_map["goto_pixel"](
                ToolCall("g_fl", "goto_pixel", {"pixel_xy": [32, 56], "view": "front"})
            )
            self.assertEqual(res_floor.payload["status"], "completed")
            # Floor pixel is at depth 2.0 m with height_above_floor_m < 0.25 -> 0 standoff
            self.assertAlmostEqual(goal_calls[-1][0], 2.0, places=2)

            daemon.pose = [0.0, 0.0, 0.0]
            res_mos = tool_map["query_pixel_3d"](
                ToolCall("q_mos", "query_pixel_3d", {"pixel_xy": [96, 96], "view": "mosaic"})
            )
            self.assertTrue(res_mos.payload["valid"])
            self.assertEqual(res_mos.payload["view"], "back")

            res_qw = tool_map["query_world"](
                ToolCall("qw1", "query_world", {"query": "chair", "include_local_map": True})
            )
            self.assertTrue(any("local 2D" in att.label for att in res_qw.images))
            self.assertIn("map_digest", res_qw.payload)

            # Blacklist blocks goto_pixel targeting that location
            mem.record_attempt(
                "goto_pixel",
                [2.4, 0.0, 0.0],
                "blocked",
                reason="stuck_here",
                radius_m=0.8,
                blocks_location=True,
            )
            daemon.pose = [0.0, 0.0, 0.0]
            res_blk = tool_map["goto_pixel"](
                ToolCall("g_blk", "goto_pixel", {"pixel_xy": [32, 32], "view": "front"})
            )
            self.assertEqual(res_blk.payload["status"], "blocked_by_blacklist")

    def test_habitat_runner_create_sim_surround_adds_only_rgb_depth_no_extra_semantic(self) -> None:
        from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner

        captured_cfgs: list[object] = []

        class _FakeSensorType:
            COLOR = "COLOR"
            DEPTH = "DEPTH"
            SEMANTIC = "SEMANTIC"

        class _FakeCamSpec:
            def __init__(self) -> None:
                self.uuid = ""
                self.sensor_type = ""
                self.resolution = [512, 512]
                self.position = [0.0, 0.0, 0.0]
                self.orientation = [0.0, 0.0, 0.0]

        class _FakeAgentCfg:
            def __init__(self) -> None:
                self.sensor_specifications = []
                self.action_space = {}

        fake_hab = types.ModuleType("habitat_sim")
        fake_hab.SimulatorConfiguration = lambda: types.SimpleNamespace()
        fake_hab.SensorType = _FakeSensorType
        fake_hab.CameraSensorSpec = _FakeCamSpec
        fake_hab.Configuration = lambda sc, acs: (sc, acs)
        fake_hab.Simulator = lambda cfg: captured_cfgs.append(cfg) or cfg
        fake_hab.agent = types.SimpleNamespace(
            AgentConfiguration=_FakeAgentCfg,
            ActionSpec=lambda name, act: (name, act),
            ActuationSpec=lambda amount=0.0: amount,
        )

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"habitat_sim": fake_hab}):
            runner = HabitatAgentRunner(
                scene_dataset_config="dummy.json",
                scene_id="00800-TEEsavR23oF",
                chat_client=object(),  # type: ignore[arg-type]
                output_dir=td,
                surround_mode="mosaic2x2",
                map_feed_mode="compact_panel",
            )
            _, agent_cfgs = runner._create_sim()
            specs = agent_cfgs[0].sensor_specifications
            uuids = [s.uuid for s in specs]
            self.assertEqual(len(uuids), 9)
            self.assertEqual(sum(1 for s in specs if s.sensor_type == "SEMANTIC"), 1)
            self.assertIn("color_right", uuids)
            self.assertIn("depth_back", uuids)
            self.assertIn("color_left", uuids)
            self.assertNotIn("semantic_right", uuids)


if __name__ == "__main__":
    unittest.main()
