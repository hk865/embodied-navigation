"""联合表面估计评测封装、CLI 委托与 C++ 报告适配的单元测试。"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import shutil
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import load_tum_trajectory
from embodied_navigation.localization_mapping.verified_map import joint_estimation_eval as evaluation

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts/eval_joint_surface_estimation.py"
N, DELTA = 20, 0.005
IDENTITY_Q = np.array([0.0, 0.0, 0.0, 1.0])

STUB_SOURCE = """#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ARGS = sys.argv[1:]
val = lambda flag: ARGS[ARGS.index(flag) + 1] if flag in ARGS else None
(HERE / "argv.json").write_text(json.dumps(ARGS), encoding="utf-8")
P = json.loads((HERE / "payload.json").read_text(encoding="utf-8"))
if P.get("sleep"): time.sleep(float(P["sleep"]))
if P.get("exit_code"):
    sys.stderr.write(P.get("stderr", "")); raise SystemExit(int(P["exit_code"]))
text = P["raw_out"] if "raw_out" in P else json.dumps(P["report"]) if "report" in P else ""
if P.get("stdout_report"): sys.stdout.write(text)
else: Path(val("--out")).write_text(text, encoding="utf-8")
for name, content in P.get("files", {}).items(): (Path(val("--traj-dir")) / name).write_text(content, encoding="utf-8")
"""

def _tum_text(stamps, positions, quats):
    """按标准 TUM 8 列格式序列化轨迹。"""
    return "".join(
        f"{t:.9f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n"
        for t, p, q in zip(stamps, positions, quats))

def _fixture(root: Path) -> dict:
    """构造合成走廊 npz、参考 TUM、C++ 轨迹与报告载荷。"""
    run_dir, build_dir = root / "run", root / "build"
    run_dir.mkdir(parents=True); build_dir.mkdir()
    stamps_ns = np.rint((1737472023.36 + np.arange(N) * 1.2) * 1e9).astype(np.int64)
    c_t = stamps_ns.astype(np.float64) * 1e-9
    c_p = np.stack([np.arange(N, dtype=float), np.zeros(N), np.zeros(N)], axis=1)
    c_q = np.tile(IDENTITY_Q, (N, 1))
    corridor_npz = root / "M3DGR_Corridor02.npz"
    np.savez_compressed(corridor_npz, stamps_ns=stamps_ns, poses_pq=np.hstack([c_p, c_q]),
                        points_flat=np.arange(18, dtype=np.float32).reshape(6, 3), lengths=np.array([2, 4], dtype=np.int32))
    dyn_t = 1732437229.406543 + np.arange(N) * 1.0
    dyn_p = np.stack([np.zeros(N), np.arange(N, dtype=float), np.zeros(N)], axis=1)
    dyn_q = np.tile(IDENTITY_Q, (N, 1))
    stream = run_dir / "observations.umcobs"; stream.write_bytes(b"UMCOBS01stub")
    ref_tum = run_dir / "reference_imu_in_slam_world.tum"
    ref_tum.write_text(_tum_text(dyn_t, dyn_p, dyn_q), encoding="utf-8")
    rad = math.radians(30.0)
    rot = np.array([[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]])
    rot_q = np.array([0.0, 0.0, math.sin(rad / 2), math.cos(rad / 2)])
    serial_p = c_p @ rot.T + np.array([1.0, -2.0, 0.5])
    joint_p = c_p.copy(); joint_p[:5, 1], joint_p[5:15, 1], joint_p[15:, 1] = DELTA, -DELTA, DELTA
    files = {"corridor_serial.tum": _tum_text(c_t, serial_p, np.tile(rot_q, (N, 1))),
             "corridor_joint.tum": _tum_text(c_t, joint_p, c_q)}
    specs = (
        ("corridor_lag_online", c_t, c_p, c_q, (0.020, 0.0, 0.0)), ("corridor_lag_delayed", c_t, c_p, c_q, (0.0, 0.005, 0.0)),
        ("dynamic_serial", dyn_t, dyn_p, dyn_q, (0.0, 0.0, 0.0)), ("dynamic_joint", dyn_t, dyn_p, dyn_q, (0.010, 0.0, 0.0)),
        ("dynamic_lag_online", dyn_t, dyn_p, dyn_q, (0.0, 0.004, 0.0)), ("dynamic_lag_delayed", dyn_t, dyn_p, dyn_q, (0.0, -0.008, 0.0)),
        ("ablation_serial", dyn_t, dyn_p, dyn_q, (0.0, 0.0, 0.0)), ("ablation_joint", dyn_t, dyn_p, dyn_q, (0.0, 0.012, 0.0)),
        ("ablation_lag_online", dyn_t, dyn_p, dyn_q, (0.015, 0.0, 0.0)), ("ablation_lag_delayed", dyn_t, dyn_p, dyn_q, (0.0, -0.020, 0.0)),
        ("ablation_visual_weak", dyn_t, dyn_p, dyn_q, (0.0, 0.002, 0.0)), ("ablation_visual_gradient", dyn_t, dyn_p, dyn_q, (0.006, 0.0, 0.0)),
        ("ablation_visual_random", dyn_t, dyn_p, dyn_q, (0.001, -0.003, 0.0)))
    for name, stamps, base, quats, offset in specs:
        if name.endswith("_lag_delayed"):
            stamps, base, quats = stamps[3:-3], base[3:-3], quats[3:-3]
        files[f"{name}.tum"] = _tum_text(stamps, base + np.asarray(offset)[None, :], quats)
    def summary(name):
        return {"frames_processed": N, "matched_reference": N, "trajectory_file": name}
    report = {"config": {"max_stream_frames": 0, "ablation_frames": 0, "mask_threshold": 0.7},
              "jacobian": {"lidar_max_abs_error": 1e-8, "passed": True},
              "zupt": {"constant_velocity_false_triggers": 0, "stationary_triggered": True}}
    for section, prefix in (("corridor", "corridor"), ("dynamic_stream", "dynamic"), ("ablation", "ablation")):
        report[section] = {"frames": N, "serial": summary(f"{prefix}_serial.tum"), "joint": summary(f"{prefix}_joint.tum"),
                           "lag": {**summary(f"{prefix}_lag_online.tum"), "lag_frames_processed": N - 6,
                                   "lag_trajectory_file": f"{prefix}_lag_delayed.tum"}}
    report["ablation"]["visual_arms"] = [{"name": name, "trajectory_file": f"ablation_visual_{tag}.tum", "selected_visual_total": total}
                                         for name, tag, total in (("weak_subspace", "weak", 7), ("gradient_magnitude", "gradient", 8), ("random", "random", 9))]
    binary = build_dir / "eval_joint_surface_estimation"
    binary.write_text(STUB_SOURCE, encoding="utf-8"); binary.chmod(0o755)
    (build_dir / "payload.json").write_text(json.dumps({"files": files, "report": report}), encoding="utf-8")
    err = serial_p - c_p
    expected_serial = {"raw": 1000.0 * float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
                       "fwd": 1000.0 * float(np.sqrt(np.mean(err[:, 0]**2))),
                       "lat": 1000.0 * float(np.sqrt(np.mean(err[:, 1]**2 + err[:, 2]**2)))}
    return {"root": root, "run_dir": run_dir, "build_dir": build_dir, "binary": binary, "corridor_npz": corridor_npz,
            "stream": stream, "ref_tum": ref_tum, "out": root / "out" / "metrics.json", "stamps_ns": stamps_ns,
            "corridor_p": c_p, "corridor_q": c_q, "report": report, "expected_serial": expected_serial}

class JointSurfaceEstimationEvalTests(unittest.TestCase):
    """覆盖封装正常流程、错误路径、诊断降级与 CLI 参数委托。"""

    def _case(self, mutate=None) -> dict:
        """创建独立临时夹具并按需修改 C++ 桩载荷。"""
        root = Path(tempfile.mkdtemp(prefix="joint-eval-"))
        self.addCleanup(shutil.rmtree, root, True)
        case = _fixture(root)
        if mutate is not None:
            payload_path = case["build_dir"] / "payload.json"
            payload = json.loads(payload_path.read_text(encoding="utf-8")); mutate(payload)
            payload_path.write_text(json.dumps(payload), encoding="utf-8")
        return case

    def _run(self, case, **kwargs):
        """以夹具路径调用评测入口，允许覆盖输出与其余参数。"""
        out = kwargs.pop("out_metrics_path", case["out"])
        return evaluation.evaluate_joint_surface_estimation_run(
            case["run_dir"], case["corridor_npz"], case["build_dir"], out, **kwargs)

    def _check_offset(self, entry, *, raw_mm, forward=0.0, lateral=0.0):
        """校验常值偏移轨迹的对齐零误差与未对齐前向/横向指标。"""
        self.assertEqual(entry["status"], "ok")
        self.assertAlmostEqual(entry["ate_umeyama"]["ate_3d_rmse_mm"], 0.0, delta=0.02)
        self.assertAlmostEqual(entry["rpe_umeyama"]["1m"]["trans_rmse_mm"], 0.0, delta=0.02)
        unaligned = entry["unaligned_same_world"]
        self.assertAlmostEqual(unaligned["raw_ate_3d_rmse_mm"], raw_mm, delta=0.02)
        self.assertAlmostEqual(unaligned["forward_error_bias_mm"], forward, delta=0.02)
        self.assertAlmostEqual(unaligned["forward_error_rms_mm"], abs(forward), delta=0.02)
        self.assertAlmostEqual(unaligned["lateral_error_rms_mm"], abs(lateral), delta=0.02)

    def test_full_run_metrics_artifacts_and_atomic_publish(self):
        """正常流程：npz 转存、参考 TUM、指标数值、原子落盘与字段完整性。"""
        case = self._case()
        calls, original_replace = [], os.replace
        def spy(src, dst):
            calls.append((Path(src), Path(dst))); return original_replace(src, dst)
        with patch.object(evaluation.os, "replace", side_effect=spy):
            result = self._run(case)
        text = case["out"].read_text(encoding="utf-8")
        metrics = json.loads(text, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        self.assertEqual(result, metrics)
        out_resolved = case["out"].resolve()
        out_replaces = [(src, dst) for src, dst in calls if dst == out_resolved]
        self.assertEqual(len(out_replaces), 1)
        src, _ = out_replaces[0]
        self.assertEqual((src.parent, src.name.endswith(".tmp")), (out_resolved.parent, True))
        self.assertEqual(list(case["out"].parent.rglob("*.tmp")), [])
        self.assertEqual((metrics["schema"], metrics["official_scorable"], metrics["diagnostic_mode"],
                          metrics["diagnostic_reasons"]), (evaluation.SCHEMA, True, False, []))
        self.assertEqual(metrics["cpp_report"], case["report"])
        inputs, artifacts = metrics["inputs"], metrics["artifacts"]
        for key, path in (("corridor_npz", case["corridor_npz"]), ("stream", case["stream"]),
                          ("reference_tum", case["ref_tum"]), ("cpp_binary", case["binary"])):
            self.assertEqual((inputs[key]["sha256"], inputs[key]["bytes"]), (sha256_file(path), path.stat().st_size))
        stored = Path(artifacts["corridor_stored_npz"]["path"])
        self.assertEqual((stored, artifacts["corridor_stored_npz"]["transcode"], artifacts["corridor_stored_npz"]["source_sha256"], artifacts["corridor_stored_npz"]["sha256"]),
                         (case["out"].parent / "work" / "M3DGR_Corridor02_stored.npz", "numpy.savez_zip_stored", inputs["corridor_npz"]["sha256"], sha256_file(stored)))
        with zipfile.ZipFile(case["corridor_npz"]) as archive:
            self.assertEqual({item.compress_type for item in archive.infolist()}, {zipfile.ZIP_DEFLATED})
        with zipfile.ZipFile(stored) as archive:
            self.assertEqual({item.compress_type for item in archive.infolist()}, {zipfile.ZIP_STORED})
        with np.load(case["corridor_npz"]) as source, np.load(stored) as copied:
            self.assertEqual(set(source.files), set(copied.files))
            self.assertTrue(all(np.array_equal(source[name], copied[name]) for name in source.files))
        ref_tum = Path(artifacts["corridor_reference_tum"]["path"])
        loaded_t, loaded_p, loaded_q = load_tum_trajectory(ref_tum)
        np.testing.assert_allclose(loaded_t, case["stamps_ns"].astype(float) * 1e-9, atol=1e-5)
        np.testing.assert_allclose(loaded_p, case["corridor_p"], atol=1e-6)
        np.testing.assert_allclose(loaded_q, case["corridor_q"], atol=1e-6)
        argv = metrics["reproduce"]["cpp_argv"]
        self.assertEqual(argv[0], str(case["binary"].resolve()))
        self.assertEqual(Path(argv[argv.index("--corridor-npz") + 1]), stored)
        self.assertEqual(Path(argv[argv.index("--traj-dir") + 1]), case["out"].parent / "trajectories")
        self.assertEqual(json.loads((case["build_dir"] / "argv.json").read_text()), argv[1:])
        labels = {f"{s}.{k}" for s in ("corridor", "dynamic_stream", "ablation") for k in ("serial", "joint", "lag_online", "lag_delayed")} | {
            f"ablation.visual_arms.{a}" for a in ("weak_subspace", "gradient_magnitude", "random")}
        trajectory_artifacts = artifacts["trajectories"]
        self.assertEqual({item["label"] for item in trajectory_artifacts}, labels)
        for item in trajectory_artifacts:
            self.assertEqual((item["sha256"], item["bytes"]), (sha256_file(Path(item["path"])), Path(item["path"]).stat().st_size))
        self.assertEqual(artifacts["cpp_report"]["sha256"], sha256_file(artifacts["cpp_report"]["path"]))
        sections = metrics["trajectory_metrics"]
        refs = (Path(sections["corridor"]["reference_tum"]), Path(sections["dynamic_stream"]["reference_tum"]),
                Path(sections["ablation"]["reference_tum"]))
        self.assertEqual(refs, (ref_tum, case["ref_tum"].resolve(), case["ref_tum"].resolve()))
        serial = sections["corridor"]["serial"]
        self.assertLess(max(serial["ate_umeyama"]["ate_3d_rmse_mm"], serial["ate_umeyama"]["aoe_rmse_deg"]), 0.02)
        self.assertLess(serial["rpe_umeyama"]["1m"]["trans_rmse_mm"], 0.05)
        raw, expected = serial["unaligned_same_world"], case["expected_serial"]
        self.assertAlmostEqual(raw["raw_ate_3d_rmse_mm"], expected["raw"], delta=0.05)
        self.assertAlmostEqual(raw["forward_error_rms_mm"], expected["fwd"], delta=0.05)
        self.assertAlmostEqual(raw["lateral_error_rms_mm"], expected["lat"], delta=0.05)
        joint = sections["corridor"]["joint"]
        for field, value in (("ate_3d_rmse_mm", 5.0), ("ate_3d_median_mm", 5.0), ("aoe_rmse_deg", 0.0)):
            self.assertAlmostEqual(joint["ate_umeyama"][field], value, delta=0.01)
        joint_raw = joint["unaligned_same_world"]
        for field, value in (("raw_ate_3d_rmse_mm", 5.0), ("forward_error_rms_mm", 0.0),
                             ("forward_error_bias_mm", 0.0), ("lateral_error_rms_mm", 5.0)):
            self.assertAlmostEqual(joint_raw[field], value, delta=0.01)
        self.assertEqual(joint_raw["forward_valid_frames"], N)
        for key, pairs, rmse in (("1m", 19, 2000.0 * DELTA * math.sqrt(2.0 / 19.0)),
                                 ("5m", 15, 2000.0 * DELTA * math.sqrt(10.0 / 15.0)), ("10m", 10, 2000.0 * DELTA)):
            self.assertEqual(joint["rpe_umeyama"][key]["pair_count"], pairs)
            self.assertAlmostEqual(joint["rpe_umeyama"][key]["trans_rmse_mm"], rmse, delta=0.01)
            self.assertAlmostEqual(joint["rpe_umeyama"][key]["rot_rmse_deg"], 0.0, delta=0.01)
        self.assertEqual(joint["cpp_summary"]["frames_processed"], N)
        corridor, dynamic, ablation = (sections[k] for k in ("corridor", "dynamic_stream", "ablation"))
        offset_cases = ((corridor["lag_online"], 20.0, 20.0, 0.0), (corridor["lag_delayed"], 5.0, 0.0, 5.0), (dynamic["serial"], 0.0, 0.0, 0.0),
                        (dynamic["joint"], 10.0, 0.0, 10.0), (dynamic["lag_online"], 4.0, 4.0, 0.0), (dynamic["lag_delayed"], 8.0, -8.0, 0.0),
                        (ablation["joint"], 12.0, 12.0, 0.0), (ablation["lag_online"], 15.0, 0.0, 15.0), (ablation["lag_delayed"], 20.0, -20.0, 0.0),
                        (ablation["visual_arms"]["weak_subspace"], 2.0, 2.0, 0.0), (ablation["visual_arms"]["gradient_magnitude"], 6.0, 0.0, 6.0), (ablation["visual_arms"]["random"], math.sqrt(10.0), -3.0, 1.0))
        for entry, raw_mm, forward, lateral in offset_cases:
            with self.subTest(raw_mm=raw_mm, forward=forward):
                self._check_offset(entry, raw_mm=raw_mm, forward=forward, lateral=lateral)
        self.assertEqual(ablation["visual_arms"]["weak_subspace"]["cpp_summary"]["selected_visual_total"], 7)
        self.assertEqual(dynamic["lag_delayed"]["est_frames"], N - 6)

    def test_incomplete_trajectories_and_missing_visual_arm(self):
        """仅缺一行时关联仍可成功，须对照各组计数拒收，缺失整个视觉臂也须拒收。"""
        for name in ("dynamic_joint.tum", "corridor_lag_delayed.tum", "ablation_visual_gradient.tum"):
            def truncate(payload):
                rows = payload["files"][name].splitlines(keepends=True)
                payload["files"][name] = "".join(rows[:-1])
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "TUM 有效帧数"):
                self._run(self._case(truncate))
        with self.assertRaisesRegex(RuntimeError, "ablation.visual_arms.random"):
            self._run(self._case(lambda p: p["report"]["ablation"]["visual_arms"].pop()))

    def test_jacobian_failure_is_diagnostic(self):
        """即使全部轨迹都能评分，未通过雅可比自检时也只保留诊断结果。"""
        for jacobian in ({"passed": False}, {}):
            with self.subTest(jacobian=jacobian):
                result = self._run(self._case(lambda p: p["report"].update(jacobian=jacobian)))
                self.assertFalse(result["official_scorable"])
                self.assertTrue(result["diagnostic_mode"])
                self.assertIn("jacobian_not_passed", result["diagnostic_reasons"])

    def test_diagnostic_flags_options_and_empty_sections(self):
        """可选参数透传、诊断降级原因与跳过/仅雅可比空节容错。"""
        case = self._case()
        stream2, ref2 = case["root"] / "stream.bin", case["root"] / "ref.tum"
        shutil.copyfile(case["stream"], stream2); shutil.copyfile(case["ref_tum"], ref2)
        result = self._run(case, stream_path=stream2, ref_tum_path=ref2, traj_dir=case["root"] / "traj",
                           work_dir=case["root"] / "work", max_stream_frames=5, ablation_frames=7,
                           mask_threshold=0.8, forward_bias_mps2=0.1, corridor_velocity_offset=0.02, timeout_s=10.0)
        argv = result["reproduce"]["cpp_argv"]
        for flag, value in (("--max-stream-frames", "5"), ("--ablation-frames", "7"), ("--mask-threshold", "0.8"),
                            ("--forward-bias-mps2", "0.1"), ("--corridor-velocity-offset", "0.02")):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertEqual(Path(argv[argv.index("--traj-dir") + 1]), (case["root"] / "traj").resolve())
        self.assertTrue((case["root"] / "work" / "M3DGR_Corridor02_stored.npz").is_file())
        self.assertEqual(result["inputs"]["stream"]["sha256"], sha256_file(stream2))
        self.assertFalse(result["official_scorable"])
        for tag in ("max_stream_frames_limited", "ablation_frames_limited"):
            self.assertIn(tag, result["diagnostic_reasons"])
        self.assertNotIn("trajectories_incomplete", result["diagnostic_reasons"])
        def mute(section):
            def apply(payload):
                payload["report"][section] = {}
                payload["report"]["ablation"] = {"serial": {}, "joint": {}, "lag": {}, "visual_arms": []}
            return apply
        skipped = self._run(self._case(mute("dynamic_stream")), skip_dynamic=True)
        self.assertIn("--skip-dynamic", skipped["reproduce"]["cpp_argv"])
        self.assertEqual(skipped["diagnostic_reasons"], ["dynamic_skipped"])
        self.assertTrue(skipped["trajectory_metrics"]["dynamic_stream"]["serial"] is None
                        and skipped["trajectory_metrics"]["ablation"]["serial"] is None)
        self.assertEqual(skipped["trajectory_metrics"]["corridor"]["status"], "evaluated")
        skipped_c = self._run(self._case(mute("corridor")), skip_corridor=True)
        self.assertEqual(skipped_c["diagnostic_reasons"], ["corridor_skipped"])
        self.assertEqual(skipped_c["trajectory_metrics"]["dynamic_stream"]["status"], "evaluated")
        case_j = self._case(lambda p: p.update(report={"config": {}, "jacobian": {"passed": True}}))
        jacobian_only = self._run(case_j, jacobian_only=True)
        self.assertEqual((jacobian_only["diagnostic_reasons"], jacobian_only["artifacts"]["trajectories"]), (["jacobian_only"], []))

    def test_trajectory_and_report_failures(self):
        """轨迹缺失/为空/无有效行、非零退出、损坏 JSON、超时、完整模式缺组、非法 npz 与输入冲突均报明确错误。"""
        cases = (
            (lambda p: p["files"].pop("corridor_lag_delayed.tum"), FileNotFoundError, "corridor_lag_delayed.tum", {}),
            (lambda p: p["files"].__setitem__("corridor_serial.tum", ""), ValueError, "轨迹文件为空", {}),
            (lambda p: p["files"].__setitem__("corridor_serial.tum", "# header\n"), ValueError, "没有有效位姿行", {}),
            (lambda p: p.update(exit_code=3, stderr="c++ failed detail"), RuntimeError, "c++ failed detail", {}),
            (lambda p: p.update(raw_out="{broken"), RuntimeError, "不是合法 JSON", {}),
            (lambda p: p["report"].update(dynamic_stream={}), RuntimeError, "缺少期望的轨迹组", {}),
            (lambda p: p.update(sleep=5.0), RuntimeError, "超过超时", {"timeout_s": 0.2}),
        )
        for mutate, exc_type, needle, kwargs in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(exc_type) as ctx:
                    self._run(self._case(mutate), **kwargs)
                self.assertIn(needle, str(ctx.exception))
        case = self._case(lambda p: p.update(stdout_report=True))
        result = self._run(case)
        self.assertEqual(result["reproduce"]["cpp_report_source"], "stdout")
        self.assertIsNone(result["artifacts"]["cpp_report"]["sha256"])
        self.assertEqual(result["cpp_report"], case["report"])
        # 非法 npz、缺失输入、输出冲突与关联不足。
        case = self._case()
        np.savez_compressed(case["corridor_npz"], stamps_ns=case["stamps_ns"], points_flat=np.zeros((2, 3)))
        with self.assertRaises(ValueError) as ctx:
            self._run(case)
        self.assertIn("stamps_ns 与 poses_pq", str(ctx.exception))
        case["corridor_npz"].write_bytes(b"not a zip archive")
        with self.assertRaises(ValueError) as ctx:
            self._run(case)
        self.assertIn("无法读取走廊 npz", str(ctx.exception))
        case2 = self._case()
        with self.assertRaises(FileNotFoundError):
            self._run(case2, stream_path=case2["root"] / "missing.umcobs")
        with self.assertRaises(ValueError) as ctx:
            self._run(case2, out_metrics_path=case2["corridor_npz"])
        self.assertIn("冲突", str(ctx.exception))
        shutil.rmtree(case2["build_dir"])
        with self.assertRaises(FileNotFoundError):
            self._run(case2)
        def shift(payload):
            rows = payload["files"]["dynamic_lag_delayed.tum"].splitlines()
            payload["files"]["dynamic_lag_delayed.tum"] = "".join(
                f"{float(row.split()[0]) + 0.4:.9f} " + " ".join(row.split()[1:]) + "\n" for row in rows)
        result = self._run(self._case(shift))
        entry = result["trajectory_metrics"]["dynamic_stream"]["lag_delayed"]
        self.assertEqual((entry["status"], entry["matched_frames"]), ("insufficient_matches", 0))
        self.assertTrue(all(entry[field] is None for field in ("ate_umeyama", "rpe_umeyama", "unaligned_same_world")))
        self.assertFalse(result["official_scorable"])
        self.assertIn("trajectories_insufficient_matches", result["diagnostic_reasons"])
        self.assertIn("trajectories_incomplete", result["diagnostic_reasons"])

    def test_script_cli_delegates_and_prints_summary(self):
        """CLI 解析全部参数并委托封装，stdout 打印简要摘要。"""
        spec = importlib.util.spec_from_file_location("eval_joint_surface_estimation", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        root = Path(tempfile.mkdtemp(prefix="joint-eval-cli-"))
        self.addCleanup(shutil.rmtree, root, True)
        expected = {"schema": evaluation.SCHEMA, "official_scorable": True, "diagnostic_reasons": [],
                    "reproduce": {"cpp_report_source": "out_file"}}
        argv = ["--run-dir", str(root / "run"), "--corridor-npz", str(root / "c.npz"), "--umc-build-dir", str(root / "build"),
                "--out", str(root / "metrics.json"), "--stream", str(root / "s.umcobs"), "--ref-tum", str(root / "r.tum"),
                "--traj-dir", str(root / "traj"), "--work-dir", str(root / "work"), "--max-stream-frames", "5",
                "--ablation-frames", "7", "--mask-threshold", "0.8", "--forward-bias-mps2", "0.1", "--corridor-velocity-offset", "0.02",
                "--skip-dynamic", "--skip-corridor", "--jacobian-only", "--timeout-s", "9.5"]
        with patch.object(module, "evaluate_joint_surface_estimation_run", return_value=expected) as call:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(module.main(argv), 0)
        self.assertEqual(call.call_args.args, (root / "run", root / "c.npz", root / "build", root / "metrics.json"))
        self.assertEqual(call.call_args.kwargs, {
            "stream_path": root / "s.umcobs", "ref_tum_path": root / "r.tum", "traj_dir": root / "traj",
            "work_dir": root / "work", "max_stream_frames": 5, "ablation_frames": 7,
            "mask_threshold": 0.8, "forward_bias_mps2": 0.1, "corridor_velocity_offset": 0.02,
            "skip_dynamic": True, "skip_corridor": True, "jacobian_only": True, "timeout_s": 9.5,
        })
        self.assertEqual(json.loads(output.getvalue()), {"schema": evaluation.SCHEMA, "official_scorable": True, "diagnostic_reasons": [],
                                                          "metrics_path": str(root / "metrics.json"), "cpp_report_source": "out_file"})
        with patch.object(module, "evaluate_joint_surface_estimation_run", return_value=expected) as call:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(argv[:8]), 0)
        self.assertEqual([key for key, value in call.call_args.kwargs.items() if value], [])


if __name__ == "__main__":
    unittest.main()
