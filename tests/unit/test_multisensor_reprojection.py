"""多传感器重投影 Python 封装、薄 CLI 与真实二进制集成测试。"""

from __future__ import annotations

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

import numpy as np

from embodied_navigation.localization_mapping.backend.baseline_benchmark import save_tum_trajectory
from embodied_navigation.localization_mapping.verified_map import reprojection_eval

ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "src/embodied_navigation/localization_mapping/unified_map_core"
SCRIPT_PATH = ROOT / "scripts/eval_multisensor_reprojection.py"
STAMPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
CORE_NAMES = ("observations.umcobs", "observations.umcobs.summary.json",
              "aft_mapped_to_init.tum", "post_vio_odometry.tum")
THREAD_ENV = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
FIXTURE_CPP = r'''#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include <Eigen/Geometry>
#include <cstdint>
#include <string>
using namespace embodied_navigation::unified_map;
// 生成 5 帧静态平面激光点与视觉块观测流，供真实二进制集成测试。
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    ObservationStreamWriter writer(argv[1]);
    for (uint64_t i = 0; i < 5; ++i) {
        ObservationFrameRecord f;
        f.scan_seq = i + 1; f.keyframe_id = i + 1;
        f.stamp_ns = static_cast<int64_t>(i) * 250000000LL;
        f.T_W_I = Eigen::Isometry3d::Identity(); f.T_C_W = Eigen::Isometry3d::Identity();
        f.fx = 80.0; f.fy = 80.0; f.cx = 50.0; f.cy = 50.0;
        f.has_camera = true; f.map_lidar_admitted = true; f.calibration_revision = 1;
        for (int ix = 0; ix < 5; ++ix) for (int iy = 0; iy < 5; ++iy) {
            const Eigen::Vector3d p(0.05 + 0.04 * ix, 0.05 + 0.04 * iy, 2.0);
            ObservationFrameRecord::LidarPointObs obs;
            obs.surface_id = encode_surface_id_from_point(p, 0.5, 0);
            obs.point_I = p; obs.point_W = p; obs.is_static = true;
            f.lidar_points.push_back(obs);
        }
        VisualPatchObservation patch;
        patch.surface_id = encode_surface_id_from_point(Eigen::Vector3d(0.25, 0.25, 2.0), 0.5, 0);
        patch.visual_point_id = 100; patch.keyframe_id = f.keyframe_id; patch.stamp_ns = f.stamp_ns;
        patch.point_W = Eigen::Vector3d(0.25, 0.25, 2.0); patch.normal_W = Eigen::Vector3d(0.0, 0.0, 1.0);
        patch.uv_px = Eigen::Vector2d(60.0, 60.0);
        patch.fx = 80.0; patch.fy = 80.0; patch.cx = 50.0; patch.cy = 50.0;
        patch.T_C_W = Eigen::Isometry3d::Identity(); patch.exposure_a = 1.0; patch.exposure_b = 0.0;
        patch.intensity_sigma = 4.0; patch.zncc_score = 1.0; patch.patch_side = 8;
        patch.ref_patch.assign(64, 128.0F);
        f.visual_patches.push_back(patch);
        f.heldout_gray_image.width = 100; f.heldout_gray_image.height = 100;
        f.heldout_gray_image.intensities.assign(10000, 128.0F);
        writer.write_frame(f);
    }
    writer.finish();
    return 0;
}'''
def _sha(path: Path) -> str:
    """计算文件 SHA-256 十六进制摘要。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _write_tum(path: Path, *, const_orientation: bool = False) -> Path:
    """写出 5 帧合成 TUM 轨迹，默认带变化偏航以通过 GT 姿态有效判定。"""
    positions = np.column_stack((0.2 * STAMPS, 0.05 * np.sin(STAMPS), np.zeros_like(STAMPS)))
    if const_orientation:
        quats = np.tile([0.0, 0.0, 0.0, 1.0], (len(STAMPS), 1))
    else:
        half = 0.4 * STAMPS
        quats = np.column_stack((np.zeros_like(half), np.zeros_like(half), np.sin(half), np.cos(half)))
    save_tum_trajectory(Path(path), STAMPS, positions, quats)
    return Path(path)
def _write_manifest(job: dict, *, exclude: str | None = None,
                    sha_override: tuple[str, str] | None = None) -> Path:
    """按 files 映射写出同跑清单，可删减条目或篡改指定摘要。"""
    paths = {"observations.umcobs": job["stream"], "observations.umcobs.summary.json": job["summary"],
             "aft_mapped_to_init.tum": job["aft"], "post_vio_odometry.tum": job["vio"]}
    files = {name: {"sha256": _sha(path), "bytes": path.stat().st_size}
             for name, path in paths.items() if name != exclude}
    if sha_override is not None:
        files[sha_override[0]]["sha256"] = sha_override[1]
    manifest = job["run_dir"] / "run_manifest.json"
    manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
    return manifest
def _prepare(root: Path, *, const_orientation: bool = False, manifest: bool = True,
             summary_overrides: dict | None = None) -> dict:
    """准备小型回放目录、GT/标定文件、摘要与默认清单；无需真实观测流内容。"""
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = root / "out"
    job = {"root": root, "run_dir": run_dir, "out_dir": out_dir, "out": out_dir / "metrics.json",
           "ref": out_dir / "reference_imu_in_slam_world.tum",
           "stream": run_dir / "observations.umcobs", "summary": run_dir / "observations.umcobs.summary.json",
           "aft": _write_tum(run_dir / "aft_mapped_to_init.tum"), "vio": run_dir / "post_vio_odometry.tum",
           "gt": _write_tum(root / "gt.tum", const_orientation=const_orientation),
           "calib": root / "calib.json"}
    job["stream"].write_bytes(b"synthetic-stream")
    job["vio"].write_bytes(b"synthetic-vio")
    job["calib"].write_text(json.dumps({"evaluation_recording": "M3DGR_Dynamic01"}), encoding="utf-8")
    summary = {"stream_path": str(job["stream"]), "calibration_revision": 1, "frames_observed": 5,
               "frames_enqueued": 5, "frames_committed": 5, "frames_aborted": 0, "frames_rejected": 0,
               "frames_worker_failed": 0, "frames_unconsumed": 0, "frames_rejected_or_failed": 0,
               "stream_frames_written": 5, "worker_failed": False, "worker_error": "",
               "in_progress": False, "flush_ok": True, "summary_ok": True, **(summary_overrides or {})}
    job["summary"].write_text(json.dumps(summary), encoding="utf-8")
    if manifest:
        job["manifest"] = _write_manifest(job)
    return job
def _fake_align(records: list | None = None):
    """构造模拟公开对齐函数：在临时路径写出参考轨迹并返回对齐摘要。"""
    def align(est, gt, calib, out, *, dataset=None, scoring_as_of_ns=None, max_diff_s=0.05):
        if records is not None:
            records.append({"est": Path(est), "gt": Path(gt), "calib": Path(calib), "out": Path(out),
                            "dataset": dataset, "scoring_as_of_ns": scoring_as_of_ns,
                            "max_diff_s": max_diff_s})
        Path(out).write_text("0.0 0 0 0 0 0 0 1\n", encoding="utf-8")
        return {"out_ref_tum": str(out), "matched_poses": 5, "est_poses": 5, "gt_poses": 5,
                "calibration_digest": "digest", "calibration_recording": "rec", "time_offset_s": 0.0}
    return align
def _leaf(mode: str, filt: str, pose: str, frames: int, warmup: int) -> dict:
    """构造满足包装层帧计数校验的最小 metrics 对象。"""
    return {"match_mode": mode, "filter_mode": filt, "pose_source": pose,
            "frames_evaluated": max(0, frames - warmup), "frames_ingested": frames,
            "lidar": {"total_probes": 25}, "visual": {"total_probes": 1},
            "joint": {"scorable": True, "e_prediction_joint": 0.0},
            "final_lifecycle": {"keyframes": frames}}
def _tool_payload(frames: int = 5, warmup: int = 2, *, pose: str = "online_pose") -> dict:
    """构造 run_eval 返回的最小工具 JSON 对象。"""
    filt, mode = "verified_or_active", "same_voxel_nearest"
    return {"schema": "multisensor_reprojection.v1",
            "config": {"warmup_frames": warmup, "lidar_holdout_stride": 1},
            "results": {pose: {filt: {mode: _leaf(mode, filt, pose, frames, warmup)}}}}
def _fake_run_eval(records: list | None = None, payload: dict | None = None):
    """构造模拟工具调用：记录入参并按当前 warmup 返回满足帧计数的结果。"""
    def fake(bin_path, stream_path, **kwargs):
        if records is not None:
            records.append({"bin_path": Path(bin_path), "stream_path": Path(stream_path), **kwargs})
        return payload if payload is not None else _tool_payload(5, kwargs.get("warmup", 0))
    return fake
def _run_checked(argv: list[str], *, env: dict | None = None) -> subprocess.CompletedProcess:
    """执行构建或夹具命令，失败时携带完整输出抛出断言错误。"""
    proc = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0:
        raise AssertionError(f"命令失败: {argv}\nstdout={proc.stdout}\nstderr={proc.stderr}")
    return proc
def _eigen_flags() -> list[str]:
    """通过 pkg-config 定位 Eigen3 头文件目录，避免写入宿主绝对路径。"""
    proc = subprocess.run(["pkg-config", "--cflags-only-I", "eigen3"], capture_output=True, text=True, check=False)
    flags = proc.stdout.split()
    if proc.returncode != 0 or not flags:
        raise AssertionError(f"pkg-config 未能定位 Eigen3: {proc.stderr.strip()}")
    return flags
class ReprojectionWrapperTest(unittest.TestCase):
    """覆盖 run_eval 参数透传/解析、清单绑定、摘要健康、对齐与原子输出。"""
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="multisensor-reprojection-")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmp = Path(cls._tmp.name)
        cls.build_dir = cls.tmp / "fake_build"
        cls.build_dir.mkdir()
        (cls.build_dir / "eval_multisensor_reprojection").write_bytes(b"#!/bin/sh\n")
    def _root(self) -> Path:
        """为当前用例创建独立临时根目录。"""
        root = self.tmp / self.id().split(".")[-1]
        root.mkdir(parents=True)
        return root
    def _evaluate(self, job: dict, **overrides) -> dict:
        """以默认参数调用完整评测封装，允许按需覆盖关键字。"""
        params = {"run_dir": job["run_dir"], "gt_tum_path": job["gt"],
                  "calib_json_path": job["calib"], "umc_build_dir": self.build_dir,
                  "out_metrics_path": job["out"], "warmup": 2, "scoring_as_of_ns": 5000}
        params.update(overrides)
        positional = (params.pop("run_dir"), params.pop("gt_tum_path"), params.pop("calib_json_path"),
                      params.pop("umc_build_dir"), params.pop("out_metrics_path"))
        return reprojection_eval.evaluate_multisensor_reprojection_run(*positional, **params)
    def _assert_no_outputs(self, job: dict) -> None:
        """断言失败路径未留下指标、参考轨迹或隐藏临时文件。"""
        self.assertFalse(job["out"].exists())
        self.assertFalse(job["ref"].exists())
        if job["out_dir"].exists():
            self.assertEqual(list(job["out_dir"].iterdir()), [])
    def test_run_eval_argv_and_parse(self) -> None:
        completed = subprocess.CompletedProcess([], 0, stdout=json.dumps(_tool_payload()), stderr="")
        binary, stream = self.tmp / "bin", self.tmp / "stream.umcobs"
        binary.write_bytes(b"")
        stream.write_bytes(b"")
        with patch.object(reprojection_eval.subprocess, "run", return_value=completed) as run:
            result = reprojection_eval.run_eval_multisensor_reprojection(
                binary, stream, ref_tum_path=self.tmp / "ref.tum", warmup=3, stride=2,
                modes=["same_voxel", "predictive_occlusion_dda"], filters="verified_only",
                poses="online_pose,ref_pose", allow_constant_ref=True, allow_legacy_v1=True,
                max_surfaces=100, retain_radius_m=12.5, max_ref_gap_s=0.25)
        self.assertEqual(result["schema"], "multisensor_reprojection.v1")
        argv = run.call_args.args[0]
        expected = {"--stream": str(stream), "--ref-tum": str(self.tmp / "ref.tum"), "--warmup": "3",
                    "--stride": "2", "--max-surfaces": "100", "--retain-radius-m": "12.5",
                    "--modes": "same_voxel_nearest,predictive_occlusion_dda",
                    "--filters": "verified_only", "--poses": "online_pose,ref_pose",
                    "--max-ref-gap-s": "0.25"}
        for flag, value in expected.items():
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertTrue(all(flag in argv for flag in ("--allow-constant-ref", "--allow-legacy-v1")))
        with patch.object(reprojection_eval.subprocess, "run", return_value=completed) as run:
            reprojection_eval.run_eval_multisensor_reprojection(binary, stream, modes="all")
        argv = run.call_args.args[0]
        self.assertEqual(argv[0], str(binary))
        defaults = {"--warmup": "5", "--stride": "1", "--max-surfaces": "0",
                    "--retain-radius-m": "0.0", "--max-ref-gap-s": "0.5"}
        for flag, value in defaults.items():
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertFalse(any(flag in argv for flag in (
            "--ref-tum", "--modes", "--filters", "--poses", "--allow-constant-ref", "--allow-legacy-v1")))
    def test_run_eval_errors(self) -> None:
        binary, stream = self.tmp / "err_bin", self.tmp / "err.umcobs"
        binary.write_bytes(b"")
        stream.write_bytes(b"")
        with self.assertRaises(FileNotFoundError):
            reprojection_eval.run_eval_multisensor_reprojection(self.tmp / "missing", stream)
        for completed in (
            subprocess.CompletedProcess([], 1, stdout="", stderr="参数非法"),
            subprocess.CompletedProcess([], 0, stdout="not-json", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="[]", stderr=""),
            subprocess.CompletedProcess([], 0, stdout=json.dumps({"schema": "wrong"}), stderr=""),
        ):
            with self.subTest(stdout=completed.stdout), patch.object(
                    reprojection_eval.subprocess, "run", return_value=completed):
                with self.assertRaises(RuntimeError):
                    reprojection_eval.run_eval_multisensor_reprojection(binary, stream)
        for kwargs in ({"modes": "unknown"}, {"filters": "bad"}, {"poses": "bad"}, {"warmup": -1},
                       {"stride": 0}, {"max_surfaces": -1}, {"retain_radius_m": -0.1},
                       {"max_ref_gap_s": 0.0}, {"max_ref_gap_s": float("nan")},
                       {"modes": "all,same_voxel_nearest"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reprojection_eval.run_eval_multisensor_reprojection(binary, stream, **kwargs)
    def test_evaluate_manifest_hash_alignment_and_atomic_outputs(self) -> None:
        root = self._root()
        job = _prepare(root)
        custom_ref = job["out_dir"] / "custom_ref.tum"
        align_records, run_records = [], []
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world",
                          side_effect=_fake_align(align_records)), \
             patch.object(reprojection_eval, "run_eval_multisensor_reprojection",
                          side_effect=_fake_run_eval(run_records)):
            result = self._evaluate(job, dataset="M3DGR_Dynamic01", scoring_as_of_ns=777,
                                    max_diff_s=0.02, out_ref_tum_path=custom_ref,
                                    modes="all", filters="all", poses="all")
        manifest = job["run_dir"] / "run_manifest.json"
        self.assertEqual((result["schema"], result["official_scorable"], result["diagnostic_mode"],
                          result["ref_pose_disabled_reason"], result["dataset"], result["run_dir"],
                          result["stream_path"]), ("multisensor_reprojection_eval.v1", True, False,
                          None, "M3DGR_Dynamic01", str(job["run_dir"]), str(job["stream"])))
        self.assertEqual(result["observation_summary"], json.loads(job["summary"].read_text(encoding="utf-8")))
        self.assertEqual(result["manifest"], {"path": str(manifest), "sha256": _sha(manifest), "verified": True})
        self.assertEqual(result["inputs_sha256"], {
            "stream": _sha(job["stream"]), "summary": _sha(job["summary"]),
            "aft_tum": _sha(job["aft"]), "vio_tum": _sha(job["vio"]),
            "gt_tum": _sha(job["gt"]), "calib_json": _sha(job["calib"]),
            "manifest": _sha(manifest), "reference_imu": _sha(custom_ref)})
        self.assertEqual(result["config"], {"warmup_frames": 2, "lidar_holdout_stride": 1})
        self.assertTrue(result["predictions"]["online_pose"]["verified_or_active"]["same_voxel_nearest"])
        align_call = align_records[0]
        self.assertEqual((align_call["out"].parent, align_call["out"] != custom_ref, align_call["out"].exists(),
                          align_call["dataset"], align_call["scoring_as_of_ns"], align_call["max_diff_s"]),
                         (custom_ref.parent, True, False, "M3DGR_Dynamic01", 777, 0.02))
        self.assertEqual((result["alignment"]["out_ref_tum"], result["alignment"]["matched_poses"]),
                         (str(custom_ref), 5))
        run_call = run_records[0]
        self.assertEqual((run_call["bin_path"], run_call["ref_tum_path"], run_call["warmup"]),
                         (self.build_dir / "eval_multisensor_reprojection", align_call["out"], 2))
        self.assertTrue(all(run_call[key] is None for key in ("modes", "filters", "poses")))
        self.assertTrue(custom_ref.is_file())
        self.assertEqual(json.loads(job["out"].read_text(encoding="utf-8")), result)
        self.assertEqual(sorted(path.name for path in job["out_dir"].iterdir()), ["custom_ref.tum", "metrics.json"])
    def test_manifest_rejects_mismatch_missing_entry_and_bad_json(self) -> None:
        root = self._root()
        job = _prepare(root)
        _write_manifest(job, sha_override=("post_vio_odometry.tum", hashlib.sha256(b"tampered").hexdigest()))
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()):
            with self.assertRaises(ValueError):
                self._evaluate(job)
        self._assert_no_outputs(job)
        for index, missing in enumerate(CORE_NAMES):
            root = self.tmp / f"manifest_missing_{index}"
            root.mkdir()
            job = _prepare(root)
            _write_manifest(job, exclude=missing)
            with self.subTest(missing=missing), patch.object(
                    reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()):
                with self.assertRaises(ValueError):
                    self._evaluate(job)
            self._assert_no_outputs(job)
        root = self.tmp / "manifest_bad_json"
        root.mkdir()
        job = _prepare(root)
        (job["run_dir"] / "run_manifest.json").write_text("{broken", encoding="utf-8")
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()):
            with self.assertRaises(ValueError):
                self._evaluate(job)
        self._assert_no_outputs(job)
    def test_missing_manifest_rejected_and_diagnostic_opt_in(self) -> None:
        root = self._root()
        job = _prepare(root, manifest=False)
        with self.assertRaises(FileNotFoundError):
            self._evaluate(job)
        self._assert_no_outputs(job)
        align_records, run_records = [], []
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world",
                          side_effect=_fake_align(align_records)), \
             patch.object(reprojection_eval, "run_eval_multisensor_reprojection",
                          side_effect=_fake_run_eval(run_records)):
            result = self._evaluate(job, allow_missing_manifest=True)
        self.assertEqual((result["official_scorable"], result["diagnostic_mode"], result["manifest"],
                          "manifest" in result["inputs_sha256"], "reference_imu" in result["inputs_sha256"],
                          job["out"].is_file()), (False, True, None, False, True, True))
        root = self.tmp / "tampered_with_opt_in"
        root.mkdir()
        job = _prepare(root)
        _write_manifest(job, sha_override=("aft_mapped_to_init.tum", hashlib.sha256(b"x").hexdigest()))
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()):
            with self.assertRaises(ValueError):
                self._evaluate(job, allow_missing_manifest=True)
        self._assert_no_outputs(job)
    def test_summary_health_and_diagnostic_flags(self) -> None:
        root = self._root()
        job = _prepare(root)
        run_records = []
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()), \
             patch.object(reprojection_eval, "run_eval_multisensor_reprojection",
                          side_effect=_fake_run_eval(run_records)):
            result = self._evaluate(job, allow_legacy_v1=True, modes=["same_voxel"],
                                    filters="verified_only", poses=["online_pose"])
        self.assertEqual((result["official_scorable"], result["diagnostic_mode"]), (False, True))
        call = run_records[0]
        self.assertEqual((call["allow_legacy_v1"], call["modes"], call["filters"], call["poses"]),
                         (True, ["same_voxel_nearest"], ["verified_only"], ["online_pose"]))
        for index, override in enumerate((
            {"summary_ok": False}, {"flush_ok": False}, {"worker_failed": True},
            {"worker_error": "flush failed"}, {"in_progress": True}, {"frames_rejected_or_failed": 1},
        )):
            root = self.tmp / f"unhealthy_{index}"
            root.mkdir()
            job = _prepare(root, summary_overrides=override)
            with self.subTest(override=override), patch.object(
                    reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()), \
                    patch.object(reprojection_eval, "run_eval_multisensor_reprojection",
                                 side_effect=_fake_run_eval()):
                result = self._evaluate(job)
            self.assertEqual((result["official_scorable"], result["diagnostic_mode"], job["out"].is_file()),
                             (False, True, True))
        mutations = (
            lambda payload: payload.pop("stream_frames_written"),
            lambda payload: payload.update({"stream_frames_written": True}),
            lambda payload: payload.pop("flush_ok"),
            lambda payload: payload.update({"stream_path": "/other/not-matching.bin"}),
        )
        for index, mutate in enumerate(mutations):
            root = self.tmp / f"bad_summary_{index}"
            root.mkdir()
            job = _prepare(root, manifest=False)
            payload = json.loads(job["summary"].read_text(encoding="utf-8"))
            mutate(payload)
            job["summary"].write_text(json.dumps(payload), encoding="utf-8")
            with self.subTest(index=index), patch.object(
                    reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()):
                with self.assertRaises(ValueError):
                    self._evaluate(job, allow_missing_manifest=True)
            self._assert_no_outputs(job)
    def test_missing_gt_orientation_disables_reference_arm(self) -> None:
        root = self._root()
        job = _prepare(root, const_orientation=True)
        run_records = []
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world",
                          side_effect=AssertionError("不应调用对齐")) as align, \
             patch.object(reprojection_eval, "run_eval_multisensor_reprojection",
                          side_effect=_fake_run_eval(run_records)):
            result = self._evaluate(job, poses="ref_pose,online_pose")
        align.assert_not_called()
        disabled = "missing_gt_orientation"
        self.assertEqual((result["ref_pose_disabled_reason"], result["alignment"],
                          job["ref"].exists(), "reference_imu" in result["inputs_sha256"],
                          result["official_scorable"], result["diagnostic_mode"]),
                         (disabled, {"out_ref_tum": None, "ref_pose_disabled_reason": disabled},
                          False, False, True, False))
        call = run_records[0]
        self.assertEqual((call["ref_tum_path"], call["poses"]), (None, ["online_pose"]))
    def test_failure_cleans_temps_and_rolls_back_reference(self) -> None:
        root = self._root()
        job = _prepare(root)
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()), \
             patch.object(reprojection_eval, "run_eval_multisensor_reprojection",
                          side_effect=RuntimeError("tool failed")):
            with self.assertRaises(RuntimeError):
                self._evaluate(job)
        self._assert_no_outputs(job)
        root = self.tmp / "bad_frames"
        root.mkdir()
        job = _prepare(root)
        bad = _tool_payload()
        leaf = bad["results"]["online_pose"]["verified_or_active"]["same_voxel_nearest"]
        leaf["frames_ingested"] = 4
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()), \
             patch.object(reprojection_eval, "run_eval_multisensor_reprojection",
                          side_effect=_fake_run_eval(payload=bad)):
            with self.assertRaises(ValueError):
                self._evaluate(job)
        self._assert_no_outputs(job)
        root = self.tmp / "replace_failure"
        root.mkdir()
        job = _prepare(root)
        real_replace = os.replace
        calls = []
        def flaky_replace(src, dst):
            """第一次发布参考轨迹成功，第二次发布指标时模拟磁盘失败。"""
            calls.append((Path(src), Path(dst)))
            if len(calls) == 2:
                raise OSError("disk full")
            return real_replace(src, dst)
        with patch.object(reprojection_eval, "align_gt_tum_to_slam_world", side_effect=_fake_align()), \
             patch.object(reprojection_eval, "run_eval_multisensor_reprojection", side_effect=_fake_run_eval()), \
             patch.object(reprojection_eval.os, "replace", side_effect=flaky_replace):
            with self.assertRaises(OSError):
                self._evaluate(job)
        self.assertEqual((len(calls), calls[0][1], calls[1][1]), (2, job["ref"], job["out"]))
        self._assert_no_outputs(job)
class ReprojectionCliTest(unittest.TestCase):
    """覆盖薄 CLI 参数透传与 stdout JSON 输出。"""
    def test_cli_forwards_all_arguments_and_prints_json(self) -> None:
        spec = importlib.util.spec_from_file_location("eval_multisensor_reprojection", SCRIPT_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        expected = {"schema": "multisensor_reprojection_eval.v1", "ok": True}
        out_ref = Path("/tmp/cli-ref.tum")
        argv = ["--run-dir", "/tmp/cli-run", "--gt-tum", "/tmp/gt.tum", "--calib-json", "/tmp/calib.json",
                "--umc-build-dir", "/tmp/build", "--out", "/tmp/metrics.json", "--out-ref-tum", str(out_ref),
                "--stream", "/tmp/stream.umcobs", "--aft-tum", "/tmp/aft.tum", "--dataset", "M3DGR_Dynamic01",
                "--warmup", "4", "--stride", "2", "--max-diff-s", "0.02", "--scoring-as-of-ns", "5000",
                "--allow-constant-ref", "--allow-legacy-v1", "--allow-missing-manifest", "--modes",
                "same_voxel_nearest,predictive_occlusion_dda", "--filters", "verified_only",
                "--poses", "online_pose", "--max-surfaces", "6000", "--retain-radius-m", "30.0"]
        with patch.object(module, "evaluate_multisensor_reprojection_run", return_value=expected) as call:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(module.main(argv), 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        args, kwargs = call.call_args
        self.assertEqual(args, (Path("/tmp/cli-run"), Path("/tmp/gt.tum"), Path("/tmp/calib.json"),
                                Path("/tmp/build"), Path("/tmp/metrics.json")))
        self.assertEqual(kwargs, {
            "dataset": "M3DGR_Dynamic01", "warmup": 4, "stride": 2, "max_diff_s": 0.02, "scoring_as_of_ns": 5000,
            "out_ref_tum_path": out_ref, "stream_path": Path("/tmp/stream.umcobs"), "aft_tum_path": Path("/tmp/aft.tum"),
            "allow_constant_ref": True, "allow_legacy_v1": True, "allow_missing_manifest": True,
            "modes": "same_voxel_nearest,predictive_occlusion_dda", "filters": "verified_only",
            "poses": "online_pose", "max_surfaces": 6000, "retain_radius_m": 30.0})
        minimal = ["--run-dir", "/tmp/r", "--gt-tum", "/tmp/g", "--calib-json", "/tmp/c",
                   "--umc-build-dir", "/tmp/b", "--out", "/tmp/o"]
        with patch.object(module, "evaluate_multisensor_reprojection_run", return_value=expected) as call:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(minimal), 0)
        kwargs = call.call_args.kwargs
        self.assertEqual((kwargs["warmup"], kwargs["stride"], kwargs["max_diff_s"]), (5, 1, 0.05))
        self.assertTrue(all(kwargs[key] is None for key in ("modes", "filters", "poses")))
        self.assertFalse(any(kwargs[key] for key in ("allow_constant_ref", "allow_legacy_v1", "allow_missing_manifest")))
class ReprojectionBinaryIntegrationTest(unittest.TestCase):
    """在隔离临时目录构建真实 C++ 二进制并校验冻结 JSON 契约。"""
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="multisensor-binary-")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmp = Path(cls._tmp.name)
        cls.build_dir = cls.tmp / "build"
        env = {**os.environ, **THREAD_ENV}
        _run_checked(["cmake", "-S", str(CORE_DIR), "-B", str(cls.build_dir), "-DCMAKE_BUILD_TYPE=Release",
                      "-DBUILD_TESTING=OFF"], env=env)
        _run_checked(["cmake", "--build", str(cls.build_dir), "--target", "eval_multisensor_reprojection", "-j", "2"], env=env)
        cls.binary = cls.build_dir / "eval_multisensor_reprojection"
        libraries = sorted(cls.build_dir.rglob("libunified_map_core.a"))
        if not cls.binary.is_file() or not libraries:
            raise AssertionError(f"CMake 未生成评测二进制或静态库: {cls.build_dir}")
        source = cls.tmp / "fixture.cpp"
        source.write_text(FIXTURE_CPP, encoding="utf-8")
        cls.fixture = cls.tmp / "fixture"
        _run_checked(["c++", "-std=c++17", "-O2", f"-I{CORE_DIR / 'include'}", *_eigen_flags(),
                      str(source), str(libraries[0]), "-o", str(cls.fixture)], env=env)
        cls.stream = cls.tmp / "observations.umcobs"
        _run_checked([str(cls.fixture), str(cls.stream)], env=env)
    def test_run_eval_real_binary_contract(self) -> None:
        ref = self.tmp / "identity_ref.tum"
        save_tum_trajectory(ref, STAMPS, np.zeros((len(STAMPS), 3)), np.tile([0.0, 0.0, 0.0, 1.0], (len(STAMPS), 1)))
        with patch.dict(os.environ, THREAD_ENV):
            payload = reprojection_eval.run_eval_multisensor_reprojection(
                self.binary, self.stream, ref_tum_path=ref, warmup=2, stride=1,
                modes="all", filters="all", poses="all", allow_constant_ref=True)
            online_only = reprojection_eval.run_eval_multisensor_reprojection(
                self.binary, self.stream, warmup=2, stride=1, poses="online_pose,ref_pose")
        self.assertEqual((payload["schema"], payload["has_ref_tum"],
                          payload["config"]["warmup_frames"], payload["config"]["lidar_holdout_stride"]),
                         ("multisensor_reprojection.v1", True, 2, 1))
        for key in ("max_visual_probes_per_frame", "min_hit_range_m", "occlusion_margin_m",
                    "unmatched_probe_penalty", "include_occluded_probes_in_joint_loss", "max_surfaces",
                    "retain_radius_m", "allow_legacy_v1"):
            self.assertIn(key, payload["config"])
        results = payload["results"]
        self.assertEqual(list(results), ["online_pose", "ref_pose"])
        for pose in ("online_pose", "ref_pose"):
            self.assertEqual(list(results[pose]), ["verified_or_active", "verified_only"])
            for filt in ("verified_or_active", "verified_only"):
                self.assertEqual(list(results[pose][filt]), ["same_voxel_nearest", "predictive_occlusion_dda"])
                arms = list(results[pose][filt].values())
                self.assertEqual(arms[0]["final_lifecycle"], arms[1]["final_lifecycle"])
                self.assertEqual(arms[0]["visual"]["occlusion_truth_total"],
                                 arms[1]["visual"]["occlusion_truth_total"])
                for arm in arms:
                    joint = arm["joint"]
                    count = arm["lidar"]["total_probes"] + arm["visual"]["total_probes"]
                    self.assertEqual(joint["probe_count"], count)
                    self.assertAlmostEqual(joint["e_prediction_joint"] * count,
                                           joint["lidar_loss_sum"] + joint["visual_loss_sum"])
                    self.assertLessEqual(joint["lidar_occluded_loss_sum"], joint["lidar_loss_sum"])
        metrics = results["online_pose"]["verified_or_active"]["predictive_occlusion_dda"]
        self.assertEqual((metrics["frames_evaluated"], metrics["frames_ingested"], metrics["match_mode"],
                          metrics["filter_mode"], metrics["pose_source"]),
                         (3, 5, "predictive_occlusion_dda", "verified_or_active", "online_pose"))
        self.assertTrue({"total_probes", "visible_hits", "occluded", "unmapped", "coverage_pct", "explained_pct",
                         "mae_m", "bias_m", "rmse_m", "nis_mean", "normal_residual_count",
                         "normal_residual_mean", "normal_residual_p95", "same_surface_hits",
                         "same_surface_mae_m", "same_surface_rmse_m", "same_surface_nis_mean",
                         "cross_surface_hits", "cross_surface_mae_m", "cross_surface_rmse_m",
                         "cross_surface_nis_mean"} <= set(metrics["lidar"]))
        self.assertEqual(metrics["lidar"]["same_surface_hits"] + metrics["lidar"]["cross_surface_hits"], metrics["lidar"]["visible_hits"])
        self.assertTrue({"total_probes", "visible_matched", "occluded", "unmatched", "coverage_pct",
                         "photometric_rmse", "pixel_rmse", "mean_zncc", "nis_mean", "predicted_depth_mean_m",
                         "occlusion_intercepted", "occlusion_intercept_pct", "occlusion_truth_total",
                         "occlusion_truth_occluded", "occlusion_true_positive", "occlusion_false_positive",
                         "occlusion_false_negative", "occlusion_accuracy_pct", "occlusion_recall_pct",
                         "occlusion_precision_pct"} <= set(metrics["visual"]))
        self.assertTrue({"scorable", "e_prediction_joint", "unmatched_penalty", "occluded_penalty",
                         "include_occluded_probes_in_joint_loss"} <= set(metrics["joint"]))
        self.assertTrue({"keyframes", "candidate", "active", "verified", "disputed", "archived"}
                        <= set(metrics["final_lifecycle"]))
        active = results["online_pose"]["verified_or_active"]["predictive_occlusion_dda"]
        verified = results["online_pose"]["verified_only"]["predictive_occlusion_dda"]
        self.assertGreater(active["lidar"]["total_probes"], 0)
        self.assertGreaterEqual(active["lidar"]["total_probes"], verified["lidar"]["total_probes"])
        self.assertGreater(active["visual"]["total_probes"], 0)
        self.assertEqual((online_only["schema"], online_only["has_ref_tum"]), ("multisensor_reprojection.v1", False))
        self.assertEqual(list(online_only["results"]), ["online_pose"])

if __name__ == "__main__":
    unittest.main()
