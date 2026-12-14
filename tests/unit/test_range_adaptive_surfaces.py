"""距离自适应表面三模式评测模块、完整性校验、消融汇总与薄 CLI 单测。"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from embodied_navigation.localization_mapping.verified_map import range_adaptive_eval
from embodied_navigation.localization_mapping.verified_map.range_adaptive_eval import (
    EVAL_SCHEMA,
    HONEST_BOUNDARIES,
    METRICS_SCHEMA,
    RANGE_ADAPTIVE_BUCKETS,
    RANGE_ADAPTIVE_MODES,
    RANGE_ADAPTIVE_POSE_SOURCES,
    evaluate_range_adaptive_run,
    run_eval_range_adaptive,
    summarize_range_adaptive_ablation,
    validate_range_adaptive_eval,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts/eval_range_adaptive_surfaces.py"


def _bucket(probes: int, matched: int, mae_mm: float, rmse_mm: float, *,
            visual_probes: int = 0, visual_matched: int = 0, patch_rmse: float = 0.0,
            pixel_rmse: float = 0.0, zncc: float = 0.0, multi: int = 0,
            disputes: int = 0, archives: int = 0, verified: int = 0,
            far_joint: int = 0, patch_side: int = 8) -> dict:
    """构造自洽的单距离桶 JSON，覆盖率与抖动率由计数推导。"""
    return {
        "lidar_probes": probes,
        "lidar_matched": matched,
        "lidar_coverage_pct": 100.0 * matched / probes if probes else 0.0,
        "lidar_mae_mm": mae_mm if matched else 0.0,
        "lidar_rmse_mm": rmse_mm if matched else 0.0,
        "far_joint_matches": far_joint,
        "visual_probes": visual_probes,
        "visual_matched": visual_matched,
        "visual_pixel_count": visual_matched * patch_side ** 2,
        "visual_coverage_pct": 100.0 * visual_matched / visual_probes if visual_probes else 0.0,
        "visual_patch_rmse": patch_rmse if visual_matched else 0.0,
        "visual_pixel_rmse": pixel_rmse if visual_matched else 0.0,
        "visual_mean_zncc": zncc if visual_matched else 0.0,
        "multi_slot_surfaces": multi,
        "dispute_events": disputes,
        "archive_events": archives,
        "jitter_events": disputes + archives,
        "surfaces_ever_verified": verified,
        "jitter_rate_pct": 100.0 * (disputes + archives) / verified if verified else 0.0,
    }


def _combine_buckets(*parts: dict) -> dict:
    """由近、中、远桶的样本数和残差恢复全距指标。"""
    def count(key: str) -> int:
        return sum(part[key] for part in parts)

    matched = count("lidar_matched")
    blocks = count("visual_matched")
    pixels = count("visual_pixel_count")
    all_bucket = _bucket(
        count("lidar_probes"), matched,
        mae_mm=sum(b["lidar_matched"] * b["lidar_mae_mm"] for b in parts) / matched,
        rmse_mm=math.sqrt(sum(b["lidar_matched"] * b["lidar_rmse_mm"]**2 for b in parts) / matched),
        visual_probes=count("visual_probes"), visual_matched=blocks,
        patch_rmse=sum(b["visual_matched"] * b["visual_patch_rmse"] for b in parts) / blocks,
        pixel_rmse=math.sqrt(sum(b["visual_pixel_count"] * b["visual_pixel_rmse"]**2
                                 for b in parts) / pixels),
        zncc=sum(b["visual_matched"] * b["visual_mean_zncc"] for b in parts) / blocks,
        multi=count("multi_slot_surfaces"), disputes=count("dispute_events"),
        archives=count("archive_events"), verified=count("surfaces_ever_verified"),
        far_joint=count("far_joint_matches"))
    all_bucket["visual_pixel_count"] = pixels
    return all_bucket


def _make_arm(mode: str, specs: dict, *, pose_source: str, warmup: int = 5,
              frames: int = 10) -> dict:
    """按模式规格构造合法的 C++ 评测单模式结果。"""
    near = _bucket(**specs["near"])
    mid = _bucket(**specs["mid"])
    far = _bucket(**specs["far"])
    structural = dict(specs["structural"])
    all_bucket = _combine_buckets(near, mid, far)
    timing = specs["timing"]
    return {
        "mode": mode,
        "pose_source": pose_source,
        "frames_evaluated": frames - warmup,
        "frames_ingested": frames,
        "buckets": {"near": near, "mid": mid, "far": far, "all": all_bucket},
        "structural": structural,
        "timing_ms_per_frame": {"query": timing[0], "update": timing[1],
                                "total": timing[0] + timing[1]},
    }


def _structure(*, split: int, merge: int, texture: int, far_joint: int,
               far_joint_voxels: int, needs_split: int, multi: int, multi_active: int,
               max_slots: int, disputes: int, archives: int, verified: int,
               free_rays: int, free_passes: int) -> dict:
    """构造结构统计字典，保持非负计数与槽位上限一致。"""
    return {
        "split_events": split, "merge_events": merge,
        "texture_assisted_splits": texture, "far_joint_calls": far_joint,
        "far_joint_successes": far_joint, "far_joint_voxels": far_joint_voxels,
        "needs_split_voxels": needs_split, "needs_split_surfaces": needs_split,
        "multi_slot_voxels": multi, "multi_slot_surfaces": multi,
        "multi_slot_active_surfaces": multi_active, "max_slots_used": max_slots,
        "candidate": 100, "active": 10, "verified": 100, "disputed": 0, "archived": 0,
        "dispute_events": disputes, "archive_events": archives,
        "surfaces_ever_verified": verified, "free_rays_tested": free_rays,
        "free_ray_passes": free_passes,
    }


def _make_eval(pose_source: str = "online_pose", *, warmup: int = 5, frames: int = 10) -> dict:
    """构造三模式完整评测 JSON，供完整性校验与消融汇总测试复用。"""
    baseline = _make_arm("fixed_grid_baseline", {
        "near": dict(probes=6000, matched=5550, mae_mm=19.3, rmse_mm=36.9,
                     visual_probes=1000, visual_matched=930, patch_rmse=21.8,
                     pixel_rmse=34.7, zncc=0.35, disputes=389, archives=340, verified=359),
        "mid": dict(probes=13000, matched=12200, mae_mm=13.7, rmse_mm=26.8,
                    visual_probes=1500, visual_matched=1400, patch_rmse=36.7,
                    pixel_rmse=54.1, zncc=0.26, disputes=265, archives=89, verified=1639),
        "far": dict(probes=500, matched=423, mae_mm=19.0, rmse_mm=31.7,
                    visual_probes=100, visual_matched=100, patch_rmse=4.97,
                    pixel_rmse=9.57, zncc=0.78, disputes=0, archives=0, verified=295),
        "structural": _structure(split=0, merge=0, texture=0, far_joint=0,
                                 far_joint_voxels=0, needs_split=169, multi=0,
                                 multi_active=0, max_slots=1, disputes=654,
                                 archives=429, verified=2293, free_rays=3062,
                                 free_passes=1215),
        "timing": (1.76, 1.20),
    }, pose_source=pose_source, warmup=warmup, frames=frames)
    intra = _make_arm("intra_voxel_multi_slot", {
        "near": dict(probes=6000, matched=5840, mae_mm=11.3, rmse_mm=23.3,
                     visual_probes=1000, visual_matched=930, patch_rmse=25.0,
                     pixel_rmse=38.1, zncc=0.33, multi=593, disputes=693,
                     archives=649, verified=2237),
        "mid": dict(probes=13000, matched=12783, mae_mm=8.9, rmse_mm=15.1,
                    visual_probes=1500, visual_matched=1420, patch_rmse=34.2,
                    pixel_rmse=49.0, zncc=0.26, multi=399, disputes=429,
                    archives=129, verified=4588),
        "far": dict(probes=500, matched=457, mae_mm=13.6, rmse_mm=21.3,
                    visual_probes=100, visual_matched=100, patch_rmse=5.42,
                    pixel_rmse=10.57, zncc=0.77, multi=73, disputes=0,
                    archives=0, verified=440),
        "structural": _structure(split=41715, merge=368, texture=2, far_joint=0,
                                 far_joint_voxels=0, needs_split=1, multi=1065,
                                 multi_active=782, max_slots=6, disputes=1122,
                                 archives=778, verified=7265, free_rays=3062,
                                 free_passes=2226),
        "timing": (1.99, 14.20),
    }, pose_source=pose_source, warmup=warmup, frames=frames)
    full = _make_arm("full_range_adaptive", {
        "near": dict(probes=6000, matched=5854, mae_mm=9.9, rmse_mm=20.9,
                     visual_probes=1000, visual_matched=933, patch_rmse=25.4,
                     pixel_rmse=38.7, zncc=0.32, multi=1013, disputes=855,
                     archives=827, verified=4492),
        "mid": dict(probes=13000, matched=12784, mae_mm=8.4, rmse_mm=13.8,
                    visual_probes=1500, visual_matched=1420, patch_rmse=34.3,
                    pixel_rmse=48.8, zncc=0.26, multi=509, disputes=469,
                    archives=149, verified=5976),
        "far": dict(probes=500, matched=468, mae_mm=13.3, rmse_mm=21.0,
                    visual_probes=101, visual_matched=100, patch_rmse=5.45, patch_side=4,
                    pixel_rmse=10.54, zncc=0.78, multi=58, disputes=0,
                    archives=0, verified=418, far_joint=8),
        "structural": _structure(split=71039, merge=9860, texture=397, far_joint=8,
                                 far_joint_voxels=1, needs_split=1, multi=1580,
                                 multi_active=1100, max_slots=8, disputes=1324,
                                 archives=976, verified=10886, free_rays=3062,
                                 free_passes=2730),
        "timing": (2.02, 20.13),
    }, pose_source=pose_source, warmup=warmup, frames=frames)
    return {
        "schema": EVAL_SCHEMA,
        "pose_source": pose_source,
        "stream": "observations.umcobs",
        "warmup": warmup,
        "stride": 1,
        "allow_legacy_v1": False,
        "modes": {
            "fixed_grid_baseline": baseline,
            "intra_voxel_multi_slot": intra,
            "full_range_adaptive": full,
        },
    }


class RangeAdaptiveSurfacesTest(unittest.TestCase):
    """覆盖模式常量、CLI 调用、完整性校验、消融汇总与端到端落盘。"""

    def test_public_constants_and_boundaries(self) -> None:
        """公开常量、模式顺序与诚实边界应与任务书约定一致。"""
        self.assertEqual(RANGE_ADAPTIVE_MODES,
                         ("fixed_grid_baseline", "intra_voxel_multi_slot",
                          "full_range_adaptive"))
        self.assertEqual(RANGE_ADAPTIVE_POSE_SOURCES, ("online_pose", "ref_pose"))
        self.assertEqual(RANGE_ADAPTIVE_BUCKETS, ("near", "mid", "far", "all"))
        self.assertTrue(HONEST_BOUNDARIES)
        self.assertTrue(any("因果" in item for item in HONEST_BOUNDARIES))

    def test_run_eval_argv_and_error_paths(self) -> None:
        """run_eval_range_adaptive 应拼出正确参数并拒绝缺文件、错误退出与非法 JSON。"""
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            binary = tmp / "eval_range_adaptive_surfaces"
            binary.write_text("", encoding="utf-8")
            stream = tmp / "observations.umcobs"
            stream.write_bytes(b"stream")
            ref = tmp / "ref.tum"
            ref.write_text("0 0 0 0 0 0 0 1\n", encoding="utf-8")
            online = _make_eval("online_pose")
            completed = subprocess_result(json.dumps(online))
            with patch.object(range_adaptive_eval.subprocess, "run",
                              return_value=completed) as run:
                parsed = run_eval_range_adaptive(binary, stream, pose_source="online_pose",
                                                 warmup=3, stride=2)
            self.assertEqual(parsed["pose_source"], "online_pose")
            argv = run.call_args.args[0]
            self.assertIn("--online-pose", argv)
            self.assertNotIn("--ref-tum", argv)
            self.assertEqual(argv[argv.index("--warmup") + 1], "3")
            self.assertEqual(argv[argv.index("--stride") + 1], "2")
            ref_result = subprocess_result(json.dumps(_make_eval("ref_pose")))
            with patch.object(range_adaptive_eval.subprocess, "run",
                              return_value=ref_result) as run:
                parsed_ref = run_eval_range_adaptive(binary, stream, pose_source="ref_pose",
                                                     ref_tum_path=ref,
                                                     allow_constant_ref=True,
                                                     allow_legacy_v1=True)
            self.assertEqual(parsed_ref["pose_source"], "ref_pose")
            argv = run.call_args.args[0]
            self.assertIn("--ref-tum", argv)
            self.assertIn("--allow-constant-ref", argv)
            self.assertIn("--allow-legacy-v1", argv)
            with self.assertRaises(ValueError):
                run_eval_range_adaptive(binary, stream, pose_source="ref_pose")
            with self.assertRaises(ValueError):
                run_eval_range_adaptive(binary, stream, pose_source="online_pose",
                                        ref_tum_path=ref)
            with self.assertRaises(ValueError):
                run_eval_range_adaptive(binary, stream, pose_source="bad")
            with self.assertRaises(FileNotFoundError):
                run_eval_range_adaptive(tmp / "missing_bin", stream,
                                        pose_source="online_pose")
            failed = subprocess_result("", returncode=2, stderr="boom")
            with patch.object(range_adaptive_eval.subprocess, "run", return_value=failed):
                with self.assertRaises(RuntimeError):
                    run_eval_range_adaptive(binary, stream, pose_source="online_pose")
            bad_json = subprocess_result("not-json")
            with patch.object(range_adaptive_eval.subprocess, "run", return_value=bad_json):
                with self.assertRaises(ValueError):
                    run_eval_range_adaptive(binary, stream, pose_source="online_pose")
            nan_json = subprocess_result('{"x": NaN}')
            with patch.object(range_adaptive_eval.subprocess, "run", return_value=nan_json):
                with self.assertRaises(ValueError):
                    run_eval_range_adaptive(binary, stream, pose_source="online_pose")

    def test_validate_integrity_and_rejections(self) -> None:
        """完整性校验应接受自洽结果并拒绝帧数、分桶、覆盖率与槽位违例。"""
        result = _make_eval("online_pose")
        validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5,
                                     expected_frames=10)
        cases = []
        broken = copy.deepcopy(result)
        broken["modes"]["fixed_grid_baseline"]["frames_evaluated"] = 4
        cases.append(broken)
        broken = copy.deepcopy(result)
        broken["modes"]["intra_voxel_multi_slot"]["buckets"]["all"]["lidar_matched"] += 1
        cases.append(broken)
        broken = copy.deepcopy(result)
        del broken["modes"]["full_range_adaptive"]
        cases.append(broken)
        broken = copy.deepcopy(result)
        broken["modes"]["full_range_adaptive"]["buckets"]["near"]["lidar_coverage_pct"] = 1.0
        cases.append(broken)
        broken = copy.deepcopy(result)
        broken["modes"]["full_range_adaptive"]["buckets"]["all"]["jitter_rate_pct"] = 0.0
        cases.append(broken)
        broken = copy.deepcopy(result)
        broken["modes"]["fixed_grid_baseline"]["structural"]["max_slots_used"] = 2
        cases.append(broken)
        broken = copy.deepcopy(result)
        broken["modes"]["full_range_adaptive"]["timing_ms_per_frame"]["update"] = float("nan")
        cases.append(broken)
        broken = copy.deepcopy(result)
        broken["modes"]["full_range_adaptive"]["buckets"]["all"]["visual_mean_zncc"] = 1.5
        cases.append(broken)
        for broken_result in cases:
            with self.assertRaises(ValueError):
                validate_range_adaptive_eval(broken_result, pose_source="online_pose",
                                             warmup=5, expected_frames=10)
        with self.assertRaises(ValueError):
            validate_range_adaptive_eval(result, pose_source="ref_pose", warmup=5,
                                         expected_frames=10)
        with self.assertRaises(ValueError):
            validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5,
                                         expected_frames=11)

    def test_consistent_probes_across_modes(self) -> None:
        """臂内计数和覆盖率自洽时，丢失激光探针或换桶仍应被发现。"""
        for changes in ({"near": -1, "all": -1}, {"near": -1, "far": 1}):
            with self.subTest(changes=changes):
                result = _make_eval()
                buckets = result["modes"]["full_range_adaptive"]["buckets"]
                for name, delta in changes.items():
                    bucket = buckets[name]
                    bucket["lidar_probes"] += delta
                    bucket["lidar_coverage_pct"] = 100 * bucket["lidar_matched"] / bucket["lidar_probes"]
                with self.assertRaisesRegex(ValueError, "激光探针数"):
                    validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5,
                                                 expected_frames=10)

    def test_common_probe_denominators_and_errors(self) -> None:
        """三模式交集须逐桶一致，不能把本臂全部匹配点的误差冒充交集误差。"""
        result = _make_eval()
        for arm in result["modes"].values():
            for name, bucket in arm["buckets"].items():
                bucket.update(common_lidar_matched=30 if name == "all" else 10,
                              common_lidar_mae_mm=10.0, common_lidar_rmse_mm=12.0)
        validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5, expected_frames=10)
        buckets = result["modes"]["full_range_adaptive"]["buckets"]
        buckets["all"]["common_lidar_rmse_mm"] = 11.0
        with self.assertRaisesRegex(ValueError, "common_lidar_rmse_mm"):
            validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5, expected_frames=10)
        buckets["all"]["common_lidar_rmse_mm"] = 12.0
        for name in ("near", "all"):
            buckets[name]["common_lidar_matched"] -= 1
        with self.assertRaisesRegex(ValueError, "共同匹配数"):
            validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5, expected_frames=10)

    def test_weighted_errors_and_event_counts(self) -> None:
        """识别未按匹配数加权的指标、不同大小的视觉块以及迁移或槽位计数漏桶。"""
        for key in ("lidar_mae_mm", "lidar_rmse_mm", "visual_patch_rmse",
                    "visual_pixel_rmse", "visual_mean_zncc"):
            with self.subTest(key=key):
                result = _make_eval()
                buckets = result["modes"]["full_range_adaptive"]["buckets"]
                buckets["all"][key] = sum(buckets[name][key] for name in ("near", "mid", "far")) / 3
                with self.assertRaisesRegex(ValueError, key):
                    validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5,
                                                 expected_frames=10)
        for key in ("multi_slot_surfaces", "visual_pixel_count", "dispute_events",
                    "archive_events", "surfaces_ever_verified"):
            with self.subTest(key=key):
                result = _make_eval()
                bucket = result["modes"]["intra_voxel_multi_slot"]["buckets"]["mid"]
                bucket[key] += 1
                bucket["jitter_events"] = bucket["dispute_events"] + bucket["archive_events"]
                bucket["jitter_rate_pct"] = 100 * bucket["jitter_events"] / bucket["surfaces_ever_verified"]
                with self.assertRaisesRegex(ValueError, "分桶和"):
                    validate_range_adaptive_eval(result, pose_source="online_pose", warmup=5,
                                                 expected_frames=10)

    def test_ablation_summary_and_needs_split_elimination(self) -> None:
        """消融汇总应给出覆盖率增益、误差下降、needs_split 消除率与耗时倍率。"""
        result = _make_eval("online_pose")
        summary = summarize_range_adaptive_ablation(result)
        intra = summary["comparisons"]["intra_voxel_multi_slot"]["vs_fixed_grid_baseline"]
        full = summary["comparisons"]["full_range_adaptive"]["vs_fixed_grid_baseline"]
        self.assertAlmostEqual(intra["needs_split_elimination_pct"],
                               100.0 * (169 - 1) / 169, places=4)
        self.assertAlmostEqual(full["needs_split_elimination_pct"],
                               100.0 * (169 - 1) / 169, places=4)
        self.assertGreater(full["buckets"]["all"]["lidar_coverage_pp"], 0.0)
        self.assertLess(full["buckets"]["all"]["lidar_mae_mm_delta"], 0.0)
        self.assertGreater(full["buckets"]["all"]["lidar_mae_reduction_pct"], 40.0)
        self.assertEqual(full["far_joint_successes"], 8)
        self.assertEqual(intra["far_joint_successes"], 0)
        self.assertGreater(full["multi_slot_surfaces"], intra["multi_slot_surfaces"])
        self.assertAlmostEqual(full["update_slowdown_x"], 20.13 / 1.20, places=4)
        vs_intra = summary["comparisons"]["full_range_adaptive"]["vs_intra_voxel_multi_slot"]
        self.assertLess(vs_intra["buckets"]["far"]["lidar_mae_mm_delta"], 0.0)
        self.assertGreater(vs_intra["buckets"]["far"]["lidar_coverage_pp"], 0.0)
        self.assertEqual(vs_intra["far_joint_successes"], 8)

    def test_evaluate_run_writes_metrics_with_hashes(self) -> None:
        """端到端编排应写出合并 metrics.json、输入 SHA-256 与两路消融。"""
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            stream = tmp / "observations.umcobs"
            stream.write_bytes(b"stream-bytes")
            summary_path = tmp / "observations.umcobs.summary.json"
            summary_path.write_text(json.dumps({
                "stream_frames_written": 10, "frames_observed": 11,
                "in_progress": False, "flush_ok": True, "worker_failed": False,
                "ledger_lifecycle": {"verified": 3},
            }), encoding="utf-8")
            binary = tmp / "eval_range_adaptive_surfaces"
            binary.write_bytes(b"binary")
            ref = tmp / "reference_imu_in_slam_world.tum"
            ref.write_text("0 0 0 0 0 0 0 1\n", encoding="utf-8")
            out = tmp / "metrics.json"
            online = _make_eval("online_pose")
            ref_result = _make_eval("ref_pose")
            with patch.object(range_adaptive_eval, "run_eval_range_adaptive",
                              side_effect=[online, ref_result]) as run:
                result = evaluate_range_adaptive_run(
                    stream, out, binary_path=binary, ref_tum_path=ref,
                    dataset="M3DGR_Dynamic01", warmup=5, stride=1)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(result["schema"], METRICS_SCHEMA)
            self.assertEqual(result["dataset"], "M3DGR_Dynamic01")
            self.assertEqual(result["parameters"]["pose_sources"],
                             ["online_pose", "ref_pose"])
            self.assertEqual(set(result["pose_branches"]), {"online_pose", "ref_pose"})
            self.assertEqual(set(result["ablation"]), {"online_pose", "ref_pose"})
            self.assertTrue(out.is_file())
            disk = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(disk["inputs"]["stream"]["sha256"],
                             hashlib.sha256(b"stream-bytes").hexdigest())
            self.assertEqual(disk["inputs"]["stream"]["bytes"], len(b"stream-bytes"))
            self.assertEqual(disk["inputs"]["summary"]["bytes"],
                             summary_path.stat().st_size)
            self.assertEqual(disk["inputs"]["binary"]["sha256"],
                             hashlib.sha256(b"binary").hexdigest())
            self.assertEqual(disk["inputs"]["ref_tum"]["bytes"], ref.stat().st_size)
            self.assertIn("--ref-tum", disk["reproduction"]["command"])
            self.assertEqual(disk["honest_boundaries"], list(HONEST_BOUNDARIES))
            self.assertAlmostEqual(
                disk["ablation"]["online_pose"]["comparisons"]["full_range_adaptive"]
                ["vs_fixed_grid_baseline"]["needs_split_elimination_pct"],
                100.0 * 168 / 169, places=4)

    def test_evaluate_run_rejects_bad_inputs_and_summary(self) -> None:
        """缺摘要、非健康摘要、覆盖输入路径与流帧数不符应被拒绝。"""
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            stream = tmp / "observations.umcobs"
            stream.write_bytes(b"data")
            binary = tmp / "eval_range_adaptive_surfaces"
            binary.write_bytes(b"bin")
            out = tmp / "metrics.json"
            with self.assertRaises(FileNotFoundError):
                evaluate_range_adaptive_run(stream, out, binary_path=binary)
            summary_path = tmp / "observations.umcobs.summary.json"
            summary_path.write_text(json.dumps({"stream_frames_written": 10}), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_range_adaptive_run(stream, stream, binary_path=binary)
            with patch.object(range_adaptive_eval, "run_eval_range_adaptive",
                              return_value=_make_eval("online_pose")):
                result = evaluate_range_adaptive_run(stream, out, binary_path=binary)
            self.assertEqual(result["parameters"]["pose_sources"], ["online_pose"])
            self.assertIsNone(result["pose_branches"]["ref_pose"])
            summary_path.write_text(json.dumps({"stream_frames_written": 10,
                                                "in_progress": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_range_adaptive_run(stream, out, binary_path=binary)
            summary_path.write_text(json.dumps({"stream_frames_written": 11,
                                                "in_progress": False}), encoding="utf-8")
            with patch.object(range_adaptive_eval, "run_eval_range_adaptive",
                              return_value=_make_eval("online_pose", frames=10)):
                with self.assertRaises(ValueError):
                    evaluate_range_adaptive_run(stream, out, binary_path=binary)

    def test_cli_delegates_and_prints_summary(self) -> None:
        """薄 CLI 应透传参数、调用编排入口并打印不含完整原始结果的摘要 JSON。"""
        spec = importlib.util.spec_from_file_location("eval_range_adaptive_surfaces",
                                                      SCRIPT_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = {
            "schema": METRICS_SCHEMA, "dataset": "M3DGR_Dynamic01",
            "parameters": {"pose_sources": ["online_pose", "ref_pose"]},
            "ablation": {"online_pose": {"comparisons": {}}},
        }
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            argv = [
                "--stream", str(tmp / "observations.umcobs"),
                "--umc-build-dir", str(tmp / "build"),
                "--ref-tum", str(tmp / "ref.tum"),
                "--out", str(tmp / "metrics.json"),
                "--dataset", "M3DGR_Dynamic01", "--warmup", "4", "--stride", "2",
                "--allow-constant-ref", "--allow-legacy-v1",
            ]
            with patch.object(module, "evaluate_range_adaptive_run",
                              return_value=result) as call:
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(module.main(argv), 0)
            printed = json.loads(output.getvalue())
            self.assertEqual(printed["schema"], METRICS_SCHEMA)
            self.assertEqual(printed["dataset"], "M3DGR_Dynamic01")
            call.assert_called_once()
            args, kwargs = call.call_args
            self.assertEqual(args[0], tmp / "observations.umcobs")
            self.assertEqual(args[1], tmp / "metrics.json")
            self.assertEqual(kwargs["binary_path"], tmp / "build" / "eval_range_adaptive_surfaces")
            self.assertEqual(kwargs["ref_tum_path"], tmp / "ref.tum")
            self.assertEqual(kwargs["warmup"], 4)
            self.assertEqual(kwargs["stride"], 2)
            self.assertTrue(kwargs["allow_constant_ref"])
            self.assertTrue(kwargs["allow_legacy_v1"])
            with patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    module.main(["--stream", str(tmp / "stream"),
                                 "--out", str(tmp / "out.json")])


def subprocess_result(stdout: str, *, returncode: int = 0, stderr: str = ""):
    """构造 subprocess.CompletedProcess 替身，避免真实启动评测进程。"""
    from subprocess import CompletedProcess
    return CompletedProcess(args=["stub"], returncode=returncode, stdout=stdout, stderr=stderr)


if __name__ == "__main__":
    unittest.main()
