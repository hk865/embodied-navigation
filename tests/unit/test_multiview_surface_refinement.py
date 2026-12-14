"""多视角表面优化评测模块与薄 CLI 的离线单元测试。"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from embodied_navigation.localization_mapping.verified_map import multiview_refinement_eval as mve

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts/eval_multiview_surface_refinement.py"
DELETE = object()

# fake 可执行文件：记录 argv、按需模拟非零退出，并把载荷文件原样写到 stdout。
FAKE_BINARY_SOURCE = """#!/usr/bin/env python3
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
(here / "fake_argv.json").write_text(
    json.dumps(sys.argv[1:], ensure_ascii=False), encoding="utf-8")
fail = here / "fake_fail.txt"
if fail.exists():
    sys.stderr.write(fail.read_text(encoding="utf-8"))
    raise SystemExit(3)
sys.stdout.buffer.write((here / "fake_payload.json").read_bytes())
"""


def _mode_metrics(mode: str, pose_source: str, *, warmup: int = 5) -> dict:
    """构造单个模式通过校验的完整指标，桶值随重访档位单调变化。"""
    buckets = {}
    for index, label in enumerate(mve.BUCKET_LABELS):
        buckets[label] = {
            "lidar_total": 100,
            "lidar_matched": 90 - 5 * index,
            "lidar_mae_mm": 10.0 + index,
            "lidar_rmse_mm": 14.0 + index,
            "visual_total": 40,
            "visual_matched": 36 - index,
            "visual_photometric_rmse": 6.0 + index,
            "visual_mean_zncc": 0.8 - 0.05 * index,
            "valid_completeness_pct": 90.0 - index,
            "e_prediction_joint": 1.0 + 0.1 * index,
            "normal_convergence_deg": 4.0 + index,
            "normal_samples": 20 + index,
            "observation_events": 10 + index,
        }
    return {
        "mode": mode,
        "mode_name": f"mode_{mode}",
        "pose_source": pose_source,
        "frames_evaluated": 10,
        "frames_ingested": 10 + warmup,
        "optimization_calls": 4,
        "total_optimization_ms": 25.0,
        "avg_optimization_ms": 6.25,
        "lidar_total_probes": 500,
        "lidar_matched_probes": 450,
        "lidar_coverage_pct": 90.0,
        "lidar_mae_mm": 11.5,
        "lidar_rmse_mm": 16.0,
        "lidar_nis_mean": 0.45,
        "visual_total_probes": 200,
        "visual_matched_probes": 180,
        "visual_coverage_pct": 90.0,
        "visual_photometric_rmse": 6.5,
        "visual_pixel_rmse": 12.0,
        "visual_mean_zncc": 0.72,
        "visual_nis_mean": 0.8,
        "valid_completeness_pct": 89.0,
        "e_prediction_joint": 1.35,
        "normal_convergence_deg": 5.0,
        "normal_samples": 100,
        "surfaces_tracked": 30,
        "visual_tracks": 25,
        "buckets": buckets,
    }


def _result_fixture(*, warmup: int = 5, stride: int = 1, with_ref: bool = True) -> dict:
    """构造一次合法评测结果夹具；with_ref=False 时 ref_pose 为 null。"""
    online = {mode: _mode_metrics(mode, "online_pose", warmup=warmup) for mode in mve.MODES}
    results = {"online_pose": online, "ref_pose": None}
    if with_ref:
        results["ref_pose"] = {
            mode: _mode_metrics(mode, "ref_pose", warmup=warmup) for mode in mve.MODES
        }
    return {
        "schema": mve.SCHEMA_VERSION,
        "warmup": warmup,
        "stride": stride,
        "synthetic": {"checks": 4, "passed": True},
        "results": results,
    }


def _mutate(payload: dict, path: str, value) -> dict:
    """按点路径修改深拷贝夹具，用于批量构造非法结果。"""
    target = copy.deepcopy(payload)
    node = target
    keys = path.split(".")
    for key in keys[:-1]:
        node = node[key]
    if value is DELETE:
        del node[keys[-1]]
    else:
        node[keys[-1]] = value
    return target


class MultiviewRefinementEvalTest(unittest.TestCase):
    """覆盖工具调用、严格校验、溯源写盘、摘要行与 CLI 行为。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="multiview-refinement-eval-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.build_dir = self.tmp / "build"
        self.build_dir.mkdir()
        self.binary = self.build_dir / "eval_multiview_refinement"
        self.stream = self.tmp / "observations.umcobs"
        self.stream.write_bytes(b"UMCOBS01 fake stream bytes")
        self.ref_tum = self.tmp / "reference_imu.tum"
        self.ref_tum.write_text("0.0 0 0 0 0 0 0 1\n", encoding="utf-8")
        self.payload_path = self.build_dir / "fake_payload.json"
        self.argv_path = self.build_dir / "fake_argv.json"
        self.fail_path = self.build_dir / "fake_fail.txt"
        self.binary.write_text(FAKE_BINARY_SOURCE, encoding="utf-8")
        self.binary.chmod(0o755)
        self._set_payload(_result_fixture())

    def _set_payload(self, payload: dict) -> None:
        """把合法夹具写入 fake 可执行文件读取的载荷文件。"""
        self.payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _set_payload_text(self, text: str) -> None:
        """写入原始 stdout 文本，用于非 JSON 或非有限常量反例。"""
        self.payload_path.write_text(text, encoding="utf-8")

    def _out_path(self, name: str = "metrics.json") -> Path:
        """返回独立输出目录下的目标路径，便于核对失败时无残留。"""
        return self.tmp / f"out_{name}" / name

    def _summary_path(self) -> Path:
        """返回观测流同目录的摘要路径。"""
        return Path(f"{self.stream}.summary.json")

    def _sha256(self, path: Path) -> str:
        """计算文件 SHA-256 以核对 provenance。"""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _load_cli_module(self):
        """按文件路径加载薄 CLI 脚本模块，不经过 scripts 包导入。"""
        spec = importlib.util.spec_from_file_location(
            "eval_multiview_surface_refinement", SCRIPT_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_run_with_reference_writes_metrics_and_provenance(self) -> None:
        """提供参考轨迹时应传 both、把结果写盘并记录输入与命令溯源。"""
        fixture = _result_fixture()
        self._set_payload(fixture)
        out = self._out_path()
        result = mve.run_multiview_refinement_eval(
            self.stream, out, umc_build_dir=self.build_dir,
            ref_tum_path=self.ref_tum, warmup=5, stride=1)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8")), result)
        self.assertEqual(result["results"], fixture["results"])
        expected_argv = [
            str(self.binary), "--stream", str(self.stream), "--ref-tum", str(self.ref_tum),
            "--mode", "all", "--pose-source", "both", "--warmup", "5", "--stride", "1", "--synthetic",
        ]
        self.assertEqual(result["provenance"]["command"], expected_argv)
        self.assertEqual(json.loads(self.argv_path.read_text(encoding="utf-8")), expected_argv[1:])
        provenance = result["provenance"]
        self.assertEqual(
            provenance["stream"], {"path": str(self.stream), "sha256": self._sha256(self.stream)})
        self.assertEqual(
            provenance["ref_tum"], {"path": str(self.ref_tum), "sha256": self._sha256(self.ref_tum)})
        self.assertEqual(
            provenance["binary"], {"path": str(self.binary), "sha256": self._sha256(self.binary)})
        self.assertEqual(sorted(path.name for path in out.parent.iterdir()), ["metrics.json"])
        self.assertEqual(mve.summarize_refinement_rows(result)[0]["pose_source"], "online_pose")

    def test_run_without_reference_uses_online_pose_and_null_ref(self) -> None:
        """未提供参考轨迹时应传 online 且 provenance.ref_tum 与 results.ref_pose 为空。"""
        fixture = _result_fixture(with_ref=False)
        self._set_payload(fixture)
        out = self._out_path()
        result = mve.run_multiview_refinement_eval(self.stream, out, umc_build_dir=self.build_dir)
        expected_argv = [
            str(self.binary), "--stream", str(self.stream),
            "--mode", "all", "--pose-source", "online", "--warmup", "5", "--stride", "1", "--synthetic",
        ]
        self.assertEqual(result["provenance"]["command"], expected_argv)
        self.assertIsNone(result["provenance"]["ref_tum"])
        self.assertIsNone(result["results"]["ref_pose"])
        self.assertEqual(json.loads(self.argv_path.read_text(encoding="utf-8")), expected_argv[1:])
        rows = mve.summarize_refinement_rows(result)
        self.assertEqual(len(rows), len(mve.MODES) * (1 + len(mve.BUCKET_LABELS)))
        self.assertEqual({row["pose_source"] for row in rows}, {"online_pose"})

    def test_summary_frames_binding(self) -> None:
        """同目录摘要存在时强制 frames_ingested 等于 stream_frames_written。"""
        self._set_payload(_result_fixture(with_ref=False))
        summary = self._summary_path()
        summary.write_text(json.dumps({"stream_frames_written": 15}), encoding="utf-8")
        out = self._out_path("match.json")
        mve.run_multiview_refinement_eval(self.stream, out, umc_build_dir=self.build_dir)
        self.assertTrue(out.is_file())
        bad_out = self._out_path("mismatch.json")
        summary.write_text(json.dumps({"stream_frames_written": 16}), encoding="utf-8")
        with self.assertRaises(ValueError):
            mve.run_multiview_refinement_eval(self.stream, bad_out, umc_build_dir=self.build_dir)
        self.assertFalse(bad_out.exists())
        missing_out = self._out_path("missing_key.json")
        summary.write_text(json.dumps({"frames_written": 15}), encoding="utf-8")
        with self.assertRaises(ValueError):
            mve.run_multiview_refinement_eval(self.stream, missing_out, umc_build_dir=self.build_dir)
        self.assertFalse(missing_out.exists())

    def test_validate_refinement_metrics_accepts_valid_and_rejects_violations(self) -> None:
        """校验器应接受合法夹具并拒绝 schema、缺失、越界、非有限与守恒违约。"""
        with_ref = _result_fixture()
        mve.validate_refinement_metrics(with_ref, expected_stream_frames=15)
        mve.validate_refinement_metrics(_result_fixture(with_ref=False))
        with self.assertRaises(ValueError):
            mve.validate_refinement_metrics(with_ref, expected_stream_frames=16)
        with self.assertRaises(ValueError):
            mve.validate_refinement_metrics([])
        cases = [
            ("schema", "schema", "multiview-surface-refinement/v2"),
            ("missing_online", "results.online_pose", DELETE),
            ("missing_ref_key", "results.ref_pose", DELETE),
            ("null_online", "results.online_pose", None),
            ("unknown_pose", "results.other_pose", {}),
            ("missing_mode", "results.online_pose.C", DELETE),
            ("unknown_mode", "results.online_pose.E", {}),
            ("missing_bucket", "results.online_pose.A.buckets.5", DELETE),
            ("unknown_bucket", "results.online_pose.A.buckets.20+", {}),
            ("frames_sum", "results.online_pose.B.frames_evaluated", 9),
            ("nan_metric", "results.online_pose.A.lidar_mae_mm", float("nan")),
            ("inf_bucket", "results.online_pose.A.buckets.1.e_prediction_joint", float("inf")),
            ("nan_synthetic", "synthetic.checks", float("nan")),
            ("negative_count", "results.online_pose.D.surfaces_tracked", -1),
            ("bool_count", "results.online_pose.A.normal_samples", True),
            ("coverage_high", "results.online_pose.A.lidar_coverage_pct", 100.01),
            ("coverage_low", "results.online_pose.A.visual_coverage_pct", -0.01),
            ("completeness_high", "results.online_pose.A.valid_completeness_pct", 101.0),
            ("zncc_high", "results.online_pose.A.visual_mean_zncc", 1.01),
            ("bucket_zncc_low", "results.online_pose.A.buckets.10+.visual_mean_zncc", -1.01),
            ("normal_high", "results.online_pose.A.normal_convergence_deg", 181.0),
            ("matched_over_total", "results.online_pose.A.lidar_matched_probes", 501),
            ("bucket_matched_over_total", "results.online_pose.A.buckets.3.visual_matched", 41),
            ("optimization_zero", "results.online_pose.A.optimization_calls", 0),
            ("missing_metric", "results.online_pose.A.normal_samples", DELETE),
            ("missing_bucket_metric", "results.online_pose.A.buckets.2.observation_events", DELETE),
            ("mode_label", "results.online_pose.A.mode", "B"),
            ("pose_label", "results.online_pose.A.pose_source", "ref_pose"),
            ("empty_mode_name", "results.online_pose.A.mode_name", ""),
        ]
        for name, path, value in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    mve.validate_refinement_metrics(_mutate(with_ref, path, value))

    def test_summarize_refinement_rows_covers_modes_and_buckets(self) -> None:
        """摘要行应覆盖位姿源、四模式与五个重访桶，并统一列集合。"""
        fixture = _result_fixture()
        rows = mve.summarize_refinement_rows(fixture)
        per_arm = 1 + len(mve.BUCKET_LABELS)
        self.assertEqual(len(rows), len(mve.POSE_SOURCES) * len(mve.MODES) * per_arm)
        self.assertEqual(
            [(row["pose_source"], row["mode"], row["bucket"]) for row in rows[:6]],
            [("online_pose", "A", "all"), ("online_pose", "A", "1"), ("online_pose", "A", "2"),
             ("online_pose", "A", "3"), ("online_pose", "A", "5"), ("online_pose", "A", "10+")])
        self.assertEqual((rows[-1]["pose_source"], rows[-1]["mode"], rows[-1]["bucket"]),
                         ("ref_pose", "D", "10+"))
        expected_fields = {
            "pose_source", "mode", "mode_name", "bucket", "frames_evaluated", "frames_ingested",
            "optimization_calls", "total_optimization_ms", "avg_optimization_ms", "surfaces_tracked",
            "visual_tracks", "lidar_total", "lidar_matched", "lidar_coverage_pct", "lidar_mae_mm",
            "lidar_rmse_mm", "lidar_nis_mean", "visual_total", "visual_matched", "visual_coverage_pct",
            "visual_photometric_rmse", "visual_pixel_rmse", "visual_mean_zncc", "visual_nis_mean",
            "valid_completeness_pct", "e_prediction_joint", "normal_convergence_deg", "normal_samples",
            "observation_events",
        }
        for row in rows:
            self.assertEqual(set(row), expected_fields)
        aggregate = rows[0]
        self.assertEqual(aggregate["mode_name"], "mode_A")
        self.assertEqual((aggregate["frames_evaluated"], aggregate["frames_ingested"]), (10, 15))
        self.assertEqual((aggregate["lidar_total"], aggregate["lidar_matched"]), (500, 450))
        self.assertEqual(aggregate["lidar_coverage_pct"], 90.0)
        self.assertEqual((aggregate["lidar_nis_mean"], aggregate["visual_pixel_rmse"]), (0.45, 12.0))
        self.assertEqual(aggregate["observation_events"], 60)
        bucket = rows[3]
        self.assertEqual(bucket["bucket"], "3")
        self.assertEqual((bucket["lidar_total"], bucket["lidar_matched"]), (100, 80))
        self.assertEqual(bucket["lidar_coverage_pct"], 80.0)
        self.assertEqual((bucket["visual_matched"], bucket["visual_coverage_pct"]), (34, 85.0))
        self.assertIsNone(bucket["lidar_nis_mean"])
        self.assertIsNone(bucket["visual_pixel_rmse"])
        self.assertIsNone(bucket["visual_nis_mean"])
        self.assertEqual((bucket["normal_samples"], bucket["observation_events"]), (22, 12))
        self.assertEqual(bucket["optimization_calls"], 4)
        self.assertEqual(
            len(mve.summarize_refinement_rows(_result_fixture(with_ref=False))),
            len(mve.MODES) * per_arm)
        with self.assertRaises(ValueError):
            mve.summarize_refinement_rows(_mutate(fixture, "results.ref_pose.A.buckets.5", DELETE))
        enriched = dict(fixture)
        enriched["provenance"] = {"command": ["eval_multiview_refinement"]}
        self.assertEqual(len(mve.summarize_refinement_rows(enriched)), len(rows))

    def test_missing_inputs_and_binary_rejected_without_output(self) -> None:
        """缺失二进制、观测流或参考轨迹时应抛出 FileNotFoundError 且不写盘。"""
        cases = {
            "missing_binary": lambda: mve.run_multiview_refinement_eval(
                self.stream, self._out_path("missing_binary.json"),
                umc_build_dir=self.tmp / "no_build"),
            "missing_stream": lambda: mve.run_multiview_refinement_eval(
                self.tmp / "absent.umcobs", self._out_path("missing_stream.json"),
                umc_build_dir=self.build_dir),
            "missing_ref": lambda: mve.run_multiview_refinement_eval(
                self.stream, self._out_path("missing_ref.json"),
                umc_build_dir=self.build_dir, ref_tum_path=self.tmp / "absent.tum"),
        }
        for name, call in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(FileNotFoundError):
                    call()
        for name in cases:
            target = self._out_path(f"{name}.json")
            self.assertFalse(target.exists())
            self.assertFalse(target.parent.exists())
        self.assertFalse(self.argv_path.exists())

    def test_invalid_tool_outputs_and_validation_failures_leave_no_output(self) -> None:
        """工具失败、非法 JSON、契约违约与校验失败均应拒绝且不改动既有输出。"""
        out_existing = self._out_path("existing.json")
        out_existing.parent.mkdir(parents=True)
        out_existing.write_text("old", encoding="utf-8")
        summary = self._summary_path()
        base = _result_fixture()
        def prepare_fail():
            self.fail_path.write_text("boom", encoding="utf-8")
        def prepare_bad_json():
            self.fail_path.unlink(missing_ok=True)
            summary.unlink(missing_ok=True)
            self._set_payload_text("{not json")
        def prepare_array():
            self._set_payload_text("[1, 2]")
        def prepare_nan():
            self._set_payload_text(json.dumps(base).replace("11.5", "NaN", 1))
        def prepare_schema():
            self._set_payload(_mutate(base, "schema", "wrong/v1"))
        def prepare_missing_bucket():
            self._set_payload(_mutate(base, "results.online_pose.A.buckets.5", DELETE))
        def prepare_summary_mismatch():
            summary.write_text(json.dumps({"stream_frames_written": 16}), encoding="utf-8")
        def prepare_ref_missing():
            summary.unlink(missing_ok=True)
            self._set_payload(_result_fixture(with_ref=False))
        def prepare_ref_unexpected():
            self._set_payload(base)
        def prepare_stride_echo():
            summary.unlink(missing_ok=True)
            self._set_payload(_mutate(base, "stride", 2))
        cases = [
            ("nonzero_exit", prepare_fail, {}),
            ("bad_json", prepare_bad_json, {}),
            ("non_object", prepare_array, {}),
            ("nan_literal", prepare_nan, {}),
            ("bad_schema", prepare_schema, {}),
            ("missing_bucket", prepare_missing_bucket, {}),
            ("summary_mismatch", prepare_summary_mismatch, {}),
            ("ref_missing", prepare_ref_missing, {"ref_tum_path": self.ref_tum}),
            ("ref_unexpected", prepare_ref_unexpected, {}),
            ("stride_echo", prepare_stride_echo, {}),
        ]
        for name, prepare, extra in cases:
            with self.subTest(case=name):
                prepare()
                out = self._out_path(f"{name}.json")
                with self.assertRaises(ValueError):
                    mve.run_multiview_refinement_eval(self.stream, out, umc_build_dir=self.build_dir, **extra)
                self.assertFalse(out.exists())
                self.assertEqual(out_existing.read_text(encoding="utf-8"), "old")

    def test_output_alias_and_directory_conflicts_rejected(self) -> None:
        """输出与输入重合、硬链接/软链接别名及目录冲突必须在调用二进制前拒绝。"""
        hardlink = self.tmp / "stream_alias.umcobs"
        os.link(self.stream, hardlink)
        symlink = self.tmp / "stream_symlink.umcobs"
        symlink.symlink_to(self.stream)
        blocker = self.tmp / "blocker"
        blocker.write_text("x", encoding="utf-8")
        existing_dir = self.tmp / "existing_dir"
        existing_dir.mkdir()
        targets = {
            "stream": self.stream,
            "ref": self.ref_tum,
            "binary": self.binary,
            "hardlink": hardlink,
            "symlink": symlink,
            "existing_dir": existing_dir,
            "file_parent": blocker / "metrics.json",
        }
        for name, target in targets.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    mve.run_multiview_refinement_eval(
                        self.stream, target, umc_build_dir=self.build_dir, ref_tum_path=self.ref_tum)
        self.assertFalse(self.argv_path.exists())
        self.assertEqual(self.stream.read_bytes(), b"UMCOBS01 fake stream bytes")
        self.assertEqual(self.ref_tum.read_text(encoding="utf-8"), "0.0 0 0 0 0 0 0 1\n")
        self.assertTrue(self.binary.is_file())
        summary = self._summary_path()
        summary.write_text(json.dumps({"stream_frames_written": 15}), encoding="utf-8")
        with self.assertRaises(ValueError):
            mve.run_multiview_refinement_eval(self.stream, summary, umc_build_dir=self.build_dir)
        self.assertEqual(json.loads(summary.read_text(encoding="utf-8")), {"stream_frames_written": 15})
        self.assertFalse(self.argv_path.exists())

    def test_timeout_and_argument_bounds_rejected(self) -> None:
        """超时应转为 ValueError；非法 warmup/stride/timeout_s 应在执行前拒绝。"""
        out = self._out_path("timeout.json")
        with patch.object(mve.subprocess, "run", side_effect=subprocess.TimeoutExpired("cmd", 1.0)):
            with self.assertRaises(ValueError):
                mve.run_multiview_refinement_eval(
                    self.stream, out, umc_build_dir=self.build_dir, timeout_s=0.5)
        self.assertFalse(out.exists())
        for kwargs in ({"warmup": -1}, {"stride": 0}, {"timeout_s": 0},
                       {"warmup": True}, {"stride": False}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    mve.run_multiview_refinement_eval(
                        self.stream, self._out_path("arg.json"),
                        umc_build_dir=self.build_dir, **kwargs)
        self.assertFalse(self.argv_path.exists())

    def test_cli_forwards_arguments_and_prints_json(self) -> None:
        """CLI 应把参数透传给模块并打印返回 JSON；缺省 warmup/stride 为 5/1。"""
        module = self._load_cli_module()
        expected = {"schema": mve.SCHEMA_VERSION, "sentinel": True}
        out = self._out_path("cli.json")
        argv = [
            "--stream", str(self.stream), "--out", str(out),
            "--umc-build-dir", str(self.build_dir), "--ref-tum", str(self.ref_tum),
            "--warmup", "4", "--stride", "2",
        ]
        with patch.object(module, "run_multiview_refinement_eval", return_value=expected) as call:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(module.main(argv), 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        call.assert_called_once()
        args, kwargs = call.call_args
        self.assertEqual((args[0], args[1]), (self.stream, out))
        self.assertEqual(kwargs["umc_build_dir"], self.build_dir)
        self.assertEqual(kwargs["ref_tum_path"], self.ref_tum)
        self.assertEqual((kwargs["warmup"], kwargs["stride"]), (4, 2))
        minimal = [
            "--stream", str(self.stream), "--out", str(self._out_path("cli_min.json")),
            "--umc-build-dir", str(self.build_dir),
        ]
        with patch.object(module, "run_multiview_refinement_eval", return_value=expected) as call:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(minimal), 0)
        _, kwargs = call.call_args
        self.assertIsNone(kwargs["ref_tum_path"])
        self.assertEqual((kwargs["warmup"], kwargs["stride"]), (5, 1))

    def test_cli_end_to_end_writes_json_and_prints_same_result(self) -> None:
        """CLI 通过 fake 二进制端到端写出指标，并把同一结果打印到 stdout。"""
        module = self._load_cli_module()
        out = self._out_path("cli_e2e.json")
        argv = [
            "--stream", str(self.stream), "--out", str(out),
            "--umc-build-dir", str(self.build_dir), "--ref-tum", str(self.ref_tum),
        ]
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(module.main(argv), 0)
        printed = json.loads(output.getvalue())
        self.assertEqual(printed, json.loads(out.read_text(encoding="utf-8")))
        self.assertEqual(printed["schema"], mve.SCHEMA_VERSION)
        self.assertEqual(printed["provenance"]["binary"]["path"], str(self.binary))
        self.assertEqual(printed["results"]["ref_pose"]["A"]["mode"], "A")


if __name__ == "__main__":
    unittest.main()
