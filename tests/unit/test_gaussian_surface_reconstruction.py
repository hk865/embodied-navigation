"""高斯表面重建 Python 评测、COLMAP 轻量数据束、2DGS 协议与端到端编排单测。"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from embodied_navigation.localization_mapping.verified_map import gaussian_recon_eval as eval_mod
from embodied_navigation.localization_mapping.verified_map.objects import semantic_posterior

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts/eval_gaussian_surface_reconstruction.py"
METHOD_STEPS = {"SurfelDirect0": 0, "GaussianInit0": 0, "GaussianOpt1": 1, "GaussianOpt5": 5,
                "GaussianOpt20": 20, "OfflineGlobal2DGS": 120}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _receipt(path: Path) -> dict[str, object]:
    return {"sha256": _digest(path.read_bytes()), "bytes": path.stat().st_size}


def _strict_json(path: Path) -> object:
    def reject(token: str) -> None:
        raise AssertionError(f"JSON 含非法非有限常量: {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _assert_finite_tree(value: object, label: str = "json") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_tree(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_tree(item, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise AssertionError(f"{label} 含非有限数值: {value}")


def _make_run_dir(run_dir: Path, *, stream_bytes: bytes = b"fake-umcobs-stream-v1") -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "observations.umcobs").write_bytes(stream_bytes)
    (run_dir / "observations.umcobs.summary.json").write_text('{"summary": true}', encoding="utf-8")
    files = {name: _receipt(run_dir / name) for name in ("observations.umcobs", "observations.umcobs.summary.json")}
    manifest = {"version": 1, "run_uuid": "test-uuid", "dataset": "M3DGR_Dynamic01_TEST", "files": files}
    _write_json(run_dir / "run_manifest.json", manifest)
    return manifest


def _method(name: str, synthetic: bool) -> dict:
    steps = METHOD_STEPS[name]
    return {
        "method": name, "opt_steps": steps,
        "geometry": {"evaluated_points": 100, "covered_points": 80, "coverage_pct": 80.0, "surface_mae_mm": 12.5,
                     "surface_rmse_mm": 18.0, "depth_pixels": 1000, "depth_covered_pixels": 900,
                     "depth_coverage_pct": 90.0, "depth_mae_mm": 5.0, "depth_rmse_mm": 7.0},
        "heldout": {"views": 8, "eval_pixels": 5120, "coverage_pct": 88.0, "psnr_db": 21.0, "ssim": 0.72,
                    "psnr_raw_db": 19.0, "mask_policy": "common_final_intersection"},
        "revisit": {"views": 8, "eval_pixels": 5120, "before_psnr_db": 18.0, "before_ssim": 0.6,
                    "ingest_only_psnr_db": 19.0, "ingest_only_ssim": 0.65, "after_psnr_db": 21.0,
                    "after_ssim": 0.72, "delta_psnr_db": 3.0, "delta_ssim": 0.12},
        "timing": {"init_ms": 1.0, "revisit_ingest_ms": 2.0, "opt_ms_total": float(steps),
                   "opt_ms_per_step": 1.0 if steps else 0.0, "revisit_update_ms_per_frame": 0.25,
                   "opt_steps": steps, "revisit_frames": 8, "offline_batch": name == "OfflineGlobal2DGS"},
        "memory": {"gaussian_count": 120, "bytes_per_gaussian": 128, "gaussian_table_bytes": 15360,
                   "gaussian_table_mb": 0.0146484375},
        "semantic": ({"available": True, "reason": ""} if synthetic
                     else {"available": False, "reason": "stream_has_no_semantic_updates"}),
    }


def _branch(name: str, synthetic: bool) -> dict:
    return {"name": name, "synthetic": synthetic, "frames_read": 180, "base_frames": 120, "revisit_frames": 8,
            "heldout_views": 8, "heldout_frame_indices": list(range(128, 136)),
            "training_max_stamp_ns": 127000, "heldout_min_stamp_ns": 128000,
            "training_max_scan_seq": 127, "heldout_min_scan_seq": 128,
            "revisit_frame_indices": list(range(120, 128)), "gaussian_count": 120, "keyframes": 120,
            "lifecycle": {"keyframes": 120, "candidate": 10, "active": 90, "verified": 110,
                          "disputed": 2, "archived": 1},
            "methods": {m: _method(m, synthetic) for m in eval_mod.DEFAULT_METHODS}}


def _default_observations() -> list:
    return [{"surface_id": 1, "gt_class": 0, "views": [[0, {"0": 0.8, "1": 0.2}, 1.0]], "cpp_posterior": [0.8, 0.2]},
            {"surface_id": 2, "gt_class": 1, "views": [[0, {"0": 0.2, "1": 0.8}, 1.0]], "cpp_posterior": [0.2, 0.8]}]


def _contract_payload(*, pose_mode: str = "online", synthetic_only: bool = False,
                      observations: list | None = None, semantic_cpp: dict | None = None) -> dict:
    observations = _default_observations() if observations is None else observations
    if semantic_cpp is None:
        semantic_cpp = {"available": True, "reason": "", "surfaces_with_evidence": 2, "surfaces_evaluated": 2,
                        "surface_top1_agreement_pct": 100.0, "surface_cross_entropy": -math.log(0.8),
                        "pixel_count": 0, "pixel_top1_agreement_pct": 0.0, "pixel_cross_entropy": 0.0}
    branches: dict = {}
    if not synthetic_only:
        branches["online_pose"] = _branch("online_pose", False)
        if pose_mode in ("ref", "both"):
            branches["ref_pose"] = _branch("ref_pose", False)
    synthetic = {"available": True, "gaussian_count": 120, "base_frames": 6, "revisit_frames": 4,
                 "heldout_views": 4, "semantic_classes": 2,
                 "heldout_frame_indices": list(range(10, 14)), "revisit_frame_indices": list(range(6, 10)),
                 "training_max_stamp_ns": 9000, "heldout_min_stamp_ns": 10000,
                 "training_max_scan_seq": 9, "heldout_min_scan_seq": 10,
                 "methods": {m: _method(m, True) for m in eval_mod.DEFAULT_METHODS},
                 "semantic_observations": observations, "semantic_cpp": semantic_cpp}
    for method in synthetic["methods"].values():
        method["semantic"] = dict(semantic_cpp)
    config = {"stream": None if synthetic_only else "observations.umcobs", "ref_tum": None, "pose_mode": pose_mode,
              "start_frame": 0, "max_frames": 180, "base_frames": 120, "heldout_views": 8, "revisit_frames": 8,
              "voxel_size_m": 0.5, "methods": list(eval_mod.DEFAULT_METHODS)}
    return {"schema": eval_mod.RECON_SCHEMA, "config": config,
            "real": {"available": not synthetic_only, "pose_branches": branches}, "synthetic": synthetic}


def _install_fake_binary(directory: Path, payload: dict, *, fail: bool = False,
                         filename: str = "eval_gaussian_reconstruction") -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    script, marker = directory / filename, directory / "invoked.marker"
    _write_json(directory / "payload_template.json", payload)
    if fail:
        body = ["#!/usr/bin/env python3", "import sys", "from pathlib import Path",
                "Path(__file__).with_name('invoked.marker').write_text('1', encoding='utf-8')",
                "sys.stderr.write('simulated eval failure\\n')", "raise SystemExit(7)"]
    else:
        body = ["#!/usr/bin/env python3", "import json, sys", "from pathlib import Path",
                "Path(__file__).with_name('invoked.marker').write_text('1', encoding='utf-8')",
                "template = json.loads(Path(__file__).with_name('payload_template.json').read_text(encoding='utf-8'))",
                "if '--out' in sys.argv:",
                "    Path(sys.argv[sys.argv.index('--out') + 1]).write_text(json.dumps(template, ensure_ascii=False), encoding='utf-8')",
                "print(json.dumps(template, ensure_ascii=False))"]
    script.write_text("\n".join(body) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return script, marker


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_gaussian_surface_reconstruction", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GaussianReconEvalTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="gaussian_recon_eval_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def assertReceipt(self, receipt: dict, path: Path) -> None:
        self.assertEqual(receipt["sha256"], _digest(path.read_bytes()))
        self.assertEqual(receipt["bytes"], path.stat().st_size)

    def test_verify_run_manifest_success_and_tamper(self) -> None:
        run_dir = self.tmp / "run"
        manifest = _make_run_dir(run_dir)
        manifest_path = run_dir / "run_manifest.json"
        receipt = eval_mod.verify_run_manifest(run_dir)
        self.assertTrue(receipt["verified"])
        self.assertEqual(receipt["manifest_sha256"], _digest(manifest_path.read_bytes()))
        self.assertEqual(receipt["manifest_bytes"], manifest_path.stat().st_size)
        self.assertEqual(receipt["run_uuid"], "test-uuid")
        self.assertEqual(receipt["dataset"], "M3DGR_Dynamic01_TEST")
        self.assertEqual(receipt["file_count"], 2)
        self.assertEqual(receipt["files"], manifest["files"])
        self.assertEqual(receipt["observations_umcobs"]["path"], "observations.umcobs")
        self.assertReceipt(receipt["observations_umcobs"], run_dir / "observations.umcobs")
        self.assertEqual(receipt["total_bytes"], sum(item["bytes"] for item in manifest["files"].values()))
        # 同长度内容篡改：bytes 不变而 sha256 必须失配。
        stream = run_dir / "observations.umcobs"
        original = stream.read_bytes()
        stream.write_bytes(original[:-1] + b"2")
        with self.assertRaises(eval_mod.ManifestVerificationError) as caught:
            eval_mod.verify_run_manifest(run_dir)
        self.assertIsInstance(caught.exception, ValueError)
        self.assertIn("sha256", str(caught.exception))
        # 清单声明的 bytes 与实际不符。
        stream.write_bytes(original)
        tampered = {"files": {key: dict(value) for key, value in manifest["files"].items()}}
        tampered["files"]["observations.umcobs"]["bytes"] += 1
        _write_json(manifest_path, tampered)
        with self.assertRaises(eval_mod.ManifestVerificationError) as caught_bytes:
            eval_mod.verify_run_manifest(run_dir)
        self.assertIn("bytes", str(caught_bytes.exception))
        # 缺少 observations.umcobs 核心条目。
        _write_json(manifest_path, {"files": {"observations.umcobs.summary.json": manifest["files"]["observations.umcobs.summary.json"]}})
        with self.assertRaises(eval_mod.ManifestVerificationError):
            eval_mod.verify_run_manifest(run_dir)

    def test_semantic_projection_consistency_hand_computed(self) -> None:
        observations = [
            {"surface_id": 10, "gt_class": 0, "views": [[0, {"0": 0.7, "1": 0.2, "2": 0.1}, 1.0],
                                                        [1, {"0": 0.6, "1": 0.3, "2": 0.1}, 1.0]]},
            {"surface_id": 11, "gt_class": "1", "views": [[0, {"0": 0.2, "1": 0.8}, 1.0],
                                                          [1, {"0": 0.7, "1": 0.3}, 1.0]]},
            {"surface_id": 12, "gt_class": 2, "views": [[0, {"0": 0.8, "1": 0.2}, 1.0]]},
            {"surface_id": 13, "gt_class": 0, "views": [[0, {"0": 0.2}, 1.0]]},
            {"surface_id": 14, "gt_class": 0, "views": []},
        ]
        result = eval_mod.semantic_projection_consistency(observations)
        _assert_finite_tree(result, "semantic")
        self.assertEqual(result["surfaces_total"], 5)
        self.assertEqual(result["surfaces_with_evidence"], 4)
        self.assertEqual(result["surfaces_evaluated"], 4)
        self.assertEqual(result["views_evaluated"], 6)
        self.assertEqual(result["skipped_surface_ids"], [14])
        self.assertAlmostEqual(result["surface_top1_agreement_pct"], 50.0, places=9)
        self.assertAlmostEqual(result["per_view_top1_agreement_pct"], 50.0, places=9)
        expected_ce = (math.log(7.0 / 6.0) + math.log(19.0 / 12.0) - math.log(1e-12) + math.log(5.0)) / 4.0
        self.assertAlmostEqual(result["surface_cross_entropy"], expected_ce, places=9)
        self.assertAlmostEqual(expected_ce, 7.4635355093, places=8)
        surfaces = {item["surface_id"]: item for item in result["per_surface"]}
        self.assertEqual(surfaces[10]["posterior_top1"], "0")
        self.assertTrue(surfaces[10]["top1_agree"])
        self.assertAlmostEqual(surfaces[10]["gt_probability"], 6.0 / 7.0, places=9)
        self.assertAlmostEqual(surfaces[10]["cross_entropy"], math.log(7.0 / 6.0), places=9)
        self.assertEqual(surfaces[10]["view_top1_agreements"], 2)
        direct = dict(semantic_posterior(observations[0]["views"]))
        self.assertAlmostEqual(surfaces[10]["gt_probability"], direct["0"], places=12)
        self.assertEqual(surfaces[11]["gt_class"], "1")
        self.assertEqual(surfaces[11]["posterior_top1"], "1")
        self.assertTrue(surfaces[11]["top1_agree"])
        self.assertAlmostEqual(surfaces[11]["gt_probability"], 12.0 / 19.0, places=9)
        self.assertEqual(surfaces[11]["view_top1_agreements"], 1)  # 视角 1 的噪声后验 Top-1 为 0
        self.assertEqual(surfaces[12]["posterior_top1"], "0")
        self.assertFalse(surfaces[12]["top1_agree"])
        self.assertLess(surfaces[12]["gt_probability"], 1e-11)
        self.assertAlmostEqual(surfaces[12]["cross_entropy"], -math.log(1e-12), places=9)
        self.assertEqual(surfaces[13]["posterior_top1"], "unknown")
        self.assertFalse(surfaces[13]["top1_agree"])
        self.assertAlmostEqual(surfaces[13]["gt_probability"], 1.0 / 5.0, places=9)
        self.assertAlmostEqual(surfaces[13]["cross_entropy"], math.log(5.0), places=9)

    def test_matching_averages_cannot_hide_wrong_surface_posteriors(self) -> None:
        # 汇总 Top-1 与交叉熵沿用正确结果，逐表面的错配仍应被发现。
        observations = _default_observations()
        observations[0]["cpp_posterior"] = [0.2, 0.8]
        with self.assertRaisesRegex(ValueError, "表面 1 的 C[+][+] 后验"):
            eval_mod.semantic_projection_consistency(observations, cpp_classes=2)
        with self.assertRaisesRegex(ValueError, "重复计算表面"):
            eval_mod.semantic_projection_consistency([observations[1], observations[1]], cpp_classes=2)
        # 64 位表面编号有时相差一个槽位，按浮点相对误差比较会把它们误认作同一表面。
        self.assertFalse(eval_mod._json_close({"surface_id": 2**60}, {"surface_id": 2**60 + 1}))

    def test_build_lightweight_colmap_bundle(self) -> None:
        out = self.tmp / "colmap"
        info = eval_mod.build_lightweight_colmap_bundle(out)
        self.assertTrue(out.is_dir() and not out.is_symlink())
        self.assertFalse(any(p.name.startswith(".colmap-") for p in self.tmp.iterdir()))
        for rel in ("colmap_manifest.json", "sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt"):
            self.assertTrue((out / rel).is_file(), msg=rel)
            self.assertReceipt(info["files"][rel], out / rel)
        manifest = _strict_json(out / "colmap_manifest.json")
        self.assertEqual(info["colmap_manifest"], manifest)
        self.assertEqual(info["num_cameras"], 4)
        self.assertEqual(info["num_images"], 4)
        self.assertEqual(info["source"], "independent_synthetic_fixture")
        self.assertEqual(info["num_points3d"], 48)
        self.assertLessEqual(info["verification"]["max_reprojection_error_px"], 0.001)
        self.assertEqual(manifest["num_cameras"], 4)
        self.assertEqual(manifest["num_images"], 4)
        self.assertEqual(info["num_points3d"], manifest["num_points3d"])
        self.assertTrue(0 < info["num_points3d"] <= 200)
        self.assertFalse(info["copy_images"])
        self.assertEqual(manifest["copied_images_count"], 0)
        self.assertEqual(len(manifest["unverified_image_sizes"]), 4)
        cameras = [ln for ln in (out / "sparse/0/cameras.txt").read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
        images = [ln for ln in (out / "sparse/0/images.txt").read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
        points = [ln for ln in (out / "sparse/0/points3D.txt").read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
        self.assertEqual(len(cameras), 4)
        self.assertEqual(len(images), 8)  # 每张图像一行位姿与一行 2D 观测
        self.assertEqual(len(points), info["num_points3d"])
        self.assertTrue(all("PINHOLE 160 120" in line for line in cameras))
        self.assertTrue(all(len(images[i].split()) >= 3 for i in range(1, len(images), 2)))
        self.assertTrue(all(len(line.split()) > 8 for line in points))  # 每个 3D 点至少有一条 2D 跟踪
        self.assertEqual(info["verification"]["track_entries"], sum((len(line.split()) - 8) // 2 for line in points))
        texts = "".join((out / rel).read_text(encoding="utf-8") for rel in ("sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt"))
        self.assertNotIn(str(out), texts)

    def test_colmap_tracks_and_reprojection_are_verified(self) -> None:
        info = eval_mod.build_lightweight_colmap_bundle(self.tmp / "colmap")
        sparse_dir = Path(info["sparse_dir"])
        points = sparse_dir / "points3D.txt"
        rows = points.read_text(encoding="utf-8").splitlines()
        first = next(i for i, row in enumerate(rows) if row and not row.startswith("#"))
        for column, replacement, message in ((9, "1000", "双向索引"), (1, "3.5", "重投影")):
            with self.subTest(column=column):
                tampered = rows.copy()
                tokens = rows[first].split()
                tokens[column] = replacement
                tampered[first] = " ".join(tokens)
                points.write_text("\n".join(tampered), encoding="utf-8")
                with self.assertRaisesRegex(eval_mod.ReconstructionRunError, message):
                    eval_mod._verify_colmap_fixture(sparse_dir, info["colmap_manifest"])

    def test_check_two_dgs_protocol(self) -> None:
        colmap_dir, out_dir = self.tmp / "colmap", self.tmp / "two_dgs_run"
        colmap_dir.mkdir()
        record = eval_mod.check_two_dgs_protocol(colmap_dir, out_dir)
        self.assertEqual(record["status"], "planned_dry_run")
        self.assertEqual(record["backend"], "2dgs")
        self.assertEqual(record["iterations"], 7000)
        self.assertEqual(record["depth_ratio"], 0)
        self.assertFalse(record["external_training_executed"])
        self.assertTrue(out_dir.is_dir())
        self.assertIn("未运行外部 CUDA 训练", record["honest_boundary"])
        self.assertIn("planned_dry_run", record["honest_boundary"])
        command = record["command"]
        self.assertTrue(any(Path(token).name == "train.py" for token in command))
        self.assertEqual(Path(command[command.index("-s") + 1]).resolve(), colmap_dir.resolve())
        self.assertEqual(Path(command[command.index("-m") + 1]).resolve(), out_dir.resolve())
        self.assertEqual(command[command.index("--iterations") + 1], "7000")
        self.assertEqual(command[command.index("--depth_ratio") + 1], "0")
        self.assertEqual(record["protocol"]["backend"], "2dgs")
        self.assertTrue(record["protocol"]["serial_only"])
        self.assertTrue(record["protocol"]["forbid_concurrent_gpu_jobs"])
        custom = eval_mod.check_two_dgs_protocol(colmap_dir, out_dir, iterations=123)
        self.assertEqual(custom["iterations"], 123)
        self.assertEqual(custom["command"][custom["command"].index("--iterations") + 1], "123")
        self.assertEqual(custom["command"][custom["command"].index("--depth_ratio") + 1], "0")
        with self.assertRaises(ValueError):
            eval_mod.check_two_dgs_protocol(colmap_dir, out_dir, iterations=0)

    def test_reject_future_training_and_mismatched_splits(self) -> None:
        payload = _contract_payload(pose_mode="both")
        ref = payload["real"]["pose_branches"]["ref_pose"]
        for key, value, message in (
            ("training_max_stamp_ns", 128000, "严格晚于"),
            ("revisit_frame_indices", list(range(120, 127)) + [129], "严格晚于"),
            ("heldout_frame_indices", list(range(128, 135)) + [136], "不一致"),
        ):
            with self.subTest(key=key), patch.dict(ref, {key: value}):
                with self.assertRaisesRegex(eval_mod.ReconstructionRunError, message):
                    eval_mod._validate_recon_payload(payload, pose_mode="both", expect_real=True, expect_synthetic=True)

    def test_run_gaussian_reconstruction_injected_runner(self) -> None:
        binary, stream, raw = self.tmp / "fake_bin", self.tmp / "observations.umcobs", self.tmp / "raw.json"
        binary.write_text("", encoding="utf-8")
        stream.write_bytes(b"stream")
        payload = _contract_payload(pose_mode="online")
        calls: list[tuple] = []
        def runner(argv: list[str], **kwargs: object) -> SimpleNamespace:
            calls.append((argv, kwargs))
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        result = eval_mod.run_gaussian_reconstruction(binary, stream=stream, pose_mode="online", max_frames=123,
                                                       synthetic=True, out_path=raw, runner=runner)
        self.assertEqual(result, payload)
        self.assertEqual(_strict_json(raw), payload)  # --out 缺失时由 stdout 原子补写
        argv, kwargs = calls[0]
        self.assertEqual(argv[0], str(binary))
        self.assertEqual(argv[argv.index("--stream") + 1], str(stream))
        self.assertEqual(argv[argv.index("--pose-mode") + 1], "online")
        self.assertEqual(argv[argv.index("--max-frames") + 1], "123")
        self.assertIn("--synthetic", argv)
        self.assertEqual(argv[argv.index("--out") + 1], str(raw))
        self.assertLess(argv.index("--stream"), argv.index("--pose-mode"))
        self.assertLess(argv.index("--synthetic"), argv.index("--out"))
        self.assertTrue(kwargs["capture_output"] and kwargs["text"] and kwargs["check"] is False)
        # 注入 runner 返回非零退出码、非有限 JSON 与缺失方法时必须报错。
        failing = lambda argv, **kwargs: SimpleNamespace(returncode=3, stdout="", stderr="boom")
        with self.assertRaises(eval_mod.ReconstructionRunError) as caught:
            eval_mod.run_gaussian_reconstruction(binary, stream=stream, synthetic=True, runner=failing)
        self.assertIn("boom", str(caught.exception))
        nan_stdout = json.dumps(payload).replace('"surface_mae_mm": 12.5', '"surface_mae_mm": NaN')
        with self.assertRaises(eval_mod.ReconstructionRunError):
            eval_mod.run_gaussian_reconstruction(binary, stream=stream, synthetic=True,
                                                 runner=lambda argv, **kw: SimpleNamespace(returncode=0, stdout=nan_stdout, stderr=""))
        broken = _contract_payload()
        broken["synthetic"]["methods"].pop("GaussianOpt1")
        with self.assertRaises(eval_mod.ReconstructionRunError) as caught_methods:
            eval_mod.run_gaussian_reconstruction(binary, stream=stream, synthetic=True,
                                                 runner=lambda argv, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(broken), stderr=""))
        self.assertIn("六档方法", str(caught_methods.exception))
        # 预存 --out 与 stdout 不一致时必须拒绝。
        mismatch_raw = self.tmp / "mismatch.json"
        mismatch = _contract_payload(pose_mode="online")
        mismatch["synthetic"]["gaussian_count"] = 999
        _write_json(mismatch_raw, mismatch)
        with self.assertRaises(eval_mod.ReconstructionRunError) as caught_out:
            eval_mod.run_gaussian_reconstruction(binary, stream=stream, synthetic=True, out_path=mismatch_raw,
                                                 runner=runner)
        self.assertIn("不一致", str(caught_out.exception))
        # ref/both 缺少 ref_tum 时在调用前报错。
        with self.assertRaises(ValueError):
            eval_mod.run_gaussian_reconstruction(binary, stream=stream, pose_mode="both", synthetic=True, runner=runner)

    def test_evaluate_end_to_end_real_fake_binary(self) -> None:
        run_dir = self.tmp / "run"
        manifest = _make_run_dir(run_dir)
        ref_tum = run_dir / "reference_imu.tum"
        ref_tum.write_text("0.0 0 0 0 0 0 0 1\n", encoding="utf-8")
        payload = _contract_payload(pose_mode="both")
        binary, marker = _install_fake_binary(self.tmp / "bin", payload)
        out_dir = self.tmp / "out"
        metrics = eval_mod.evaluate_gaussian_surface_reconstruction(
            out_dir, binary=binary, run_dir=run_dir, stream=run_dir / "observations.umcobs",
            ref_tum=ref_tum, pose_mode="both", start_frame=0, max_frames=180, base_frames=120, heldout_views=8,
            revisit_frames=8)
        self.assertTrue(marker.is_file())
        self.assertEqual(metrics["schema"], eval_mod.EVAL_SCHEMA)
        self.assertEqual(metrics["mode"], "real")
        self.assertEqual(_strict_json(out_dir / "metrics.json"), metrics)
        _assert_finite_tree(_strict_json(out_dir / "metrics.json"), "metrics")
        manifest_receipt = metrics["inputs"]["manifest"]
        self.assertTrue(manifest_receipt["verified"])
        self.assertEqual(manifest_receipt["manifest_sha256"], _digest((run_dir / "run_manifest.json").read_bytes()))
        self.assertEqual(manifest_receipt["observations_umcobs"]["sha256"], manifest["files"]["observations.umcobs"]["sha256"])
        self.assertEqual(manifest_receipt["observations_umcobs"]["bytes"], manifest["files"]["observations.umcobs"]["bytes"])
        self.assertEqual(metrics["inputs"]["stream"]["path"], str((run_dir / "observations.umcobs").resolve()))
        self.assertReceipt(metrics["inputs"]["binary"], binary)
        self.assertReceipt(metrics["inputs"]["ref_tum"], ref_tum)
        self.assertEqual(metrics["inputs"]["pose_mode"], "both")
        command = metrics["inputs"]["command"]
        self.assertEqual(command[0], str(binary))
        self.assertEqual(command[command.index("--stream") + 1], str((run_dir / "observations.umcobs").resolve()))
        self.assertEqual(command[command.index("--ref-tum") + 1], str(ref_tum.resolve()))
        self.assertEqual(command[command.index("--pose-mode") + 1], "both")
        self.assertIn("--synthetic", command)
        self.assertEqual(command[command.index("--out") + 1], str((out_dir / "reconstruction.json").resolve()))
        self.assertEqual(metrics["cpp"], payload)
        self.assertEqual(set(metrics["cpp"]["real"]["pose_branches"]), {"online_pose", "ref_pose"})
        semantic = metrics["semantic_python"]
        self.assertEqual(semantic["surfaces_evaluated"], 2)
        self.assertAlmostEqual(semantic["surface_top1_agreement_pct"], 100.0, places=9)
        self.assertAlmostEqual(semantic["surface_cross_entropy"], -math.log(0.8), places=9)
        self.assertTrue(semantic["cpp_comparison"]["consistent"])
        self.assertEqual(semantic["cpp_posterior_check"]["surfaces"], 2)
        self.assertEqual(semantic["cpp_posterior_check"]["classes"], 2)
        self.assertLess(semantic["cpp_posterior_check"]["max_abs_diff"], 1e-9)
        self.assertLess(abs(semantic["cpp_comparison"]["cross_entropy_diff"]), 1e-9)
        dry_run = metrics["colmap_dry_run"]
        self.assertEqual(_strict_json(out_dir / "colmap_dry_run.json"), dry_run)
        self.assertEqual(dry_run["status"], "planned_dry_run")
        self.assertEqual(dry_run["iterations"], 7000)
        colmap_dir = out_dir / "colmap"
        self.assertEqual(Path(dry_run["command"][dry_run["command"].index("-s") + 1]).resolve(), colmap_dir.resolve())
        self.assertEqual(Path(dry_run["command"][dry_run["command"].index("-m") + 1]).resolve(), (out_dir / "two_dgs_run").resolve())
        self.assertEqual(dry_run["command"][dry_run["command"].index("--depth_ratio") + 1], "0")
        self.assertEqual(dry_run["colmap_bundle"]["num_cameras"], 4)
        self.assertEqual(dry_run["colmap_bundle"]["num_images"], 4)
        self.assertTrue(0 < dry_run["colmap_bundle"]["num_points3d"] <= 200)
        self.assertFalse(dry_run["external_training_executed"])
        self.assertIn("未运行外部 CUDA 训练", dry_run["honest_boundary"])
        self.assertIn("独立合成夹具", dry_run["honest_boundary"])
        self.assertEqual(dry_run["colmap_bundle"]["source"], "independent_synthetic_fixture")
        self.assertEqual(len(metrics["honest_boundaries"]), 3)
        boundary_text = "".join(metrics["honest_boundaries"])
        for token in ("planned_dry_run", "120 步 OfflineGlobal2DGS", "M3DGR_Dynamic01", "合成"):
            self.assertIn(token, boundary_text)
        artifacts = metrics["artifacts"]
        self.assertEqual(artifacts["metrics_json"], "metrics.json")
        self.assertEqual(artifacts["colmap_dry_run_json"], "colmap_dry_run.json")
        self.assertEqual(artifacts["reconstruction_json"], "reconstruction.json")
        self.assertEqual(set(artifacts["files"]), {"reconstruction.json", "colmap_dry_run.json",
                         "colmap/colmap_manifest.json", "colmap/sparse/0/cameras.txt",
                         "colmap/sparse/0/images.txt", "colmap/sparse/0/points3D.txt"})
        for rel, artifact_receipt in artifacts["files"].items():
            self.assertReceipt(artifact_receipt, out_dir / rel)
        self.assertTrue((out_dir / "metrics.json").is_file())
        self.assertTrue((out_dir / "reconstruction.json").is_file())
        self.assertTrue((out_dir / "two_dgs_run").is_dir())

    def test_evaluate_synthetic_only_uses_build_dir(self) -> None:
        payload = _contract_payload(synthetic_only=True)
        build_dir = self.tmp / "build"
        _binary, marker = _install_fake_binary(build_dir, payload)
        out_dir = self.tmp / "synthetic_out"
        metrics = eval_mod.evaluate_gaussian_surface_reconstruction(out_dir, build_dir=build_dir, synthetic_only=True)
        self.assertTrue(marker.is_file())
        self.assertEqual(metrics["mode"], "synthetic_only")
        self.assertEqual(metrics["inputs"]["manifest"], {"verified": False, "skipped_reason": "synthetic_only"})
        self.assertEqual(metrics["inputs"]["stream"], None)
        self.assertEqual(metrics["inputs"]["ref_tum"], None)
        self.assertEqual(metrics["inputs"]["run_dir"], None)
        command = metrics["inputs"]["command"]
        self.assertNotIn("--stream", command)
        self.assertIn("--synthetic", command)
        self.assertFalse(metrics["cpp"]["real"]["available"])
        self.assertEqual(metrics["cpp"]["synthetic"]["semantic_observations"], payload["synthetic"]["semantic_observations"])
        self.assertEqual(metrics["honest_boundaries"][0], eval_mod.HONEST_BOUNDARY_SYNTHETIC_ONLY)
        self.assertEqual(len(metrics["honest_boundaries"]), 4)
        self.assertEqual(metrics["colmap_dry_run"]["status"], "planned_dry_run")
        self.assertEqual(_strict_json(out_dir / "metrics.json"), metrics)
        for rel in metrics["artifacts"]["files"]:
            self.assertTrue((out_dir / rel).is_file(), msg=rel)
        # 真实模式缺少 run_dir 及 synthetic_only 与 stream 冲突时在落盘前报错。
        with self.assertRaises(ValueError):
            eval_mod.evaluate_gaussian_surface_reconstruction(self.tmp / "bad_args", binary=self.tmp / "build/eval_gaussian_reconstruction")
        with self.assertRaises(ValueError):
            eval_mod.evaluate_gaussian_surface_reconstruction(self.tmp / "bad_args", binary=build_dir / "eval_gaussian_reconstruction",
                                                              synthetic_only=True, stream=self.tmp / "observations.umcobs")
        self.assertFalse((self.tmp / "bad_args").exists())

    def test_evaluate_failures_leave_no_partial_artifacts(self) -> None:
        run_dir = self.tmp / "run"
        _make_run_dir(run_dir)
        payload = _contract_payload()
        binary, marker = _install_fake_binary(self.tmp / "bin", payload)
        # 1) 清单篡改：必须在校验阶段失败且不调用二进制、不创建输出目录。
        stream = run_dir / "observations.umcobs"
        original = stream.read_bytes()
        stream.write_bytes(original[:-1] + b"2")
        out_manifest = self.tmp / "out_bad_manifest"
        with self.assertRaises(eval_mod.ManifestVerificationError):
            eval_mod.evaluate_gaussian_surface_reconstruction(out_manifest, binary=binary, run_dir=run_dir)
        self.assertFalse(marker.exists())
        self.assertFalse(out_manifest.exists())
        stream.write_bytes(original)
        # 2) 显式 stream 与清单绑定不一致：同样在调用二进制前拒绝。
        foreign = self.tmp / "foreign.umcobs"
        foreign.write_bytes(b"other-stream")
        with self.assertRaises(eval_mod.ManifestVerificationError):
            eval_mod.evaluate_gaussian_surface_reconstruction(self.tmp / "out_foreign", binary=binary, run_dir=run_dir, stream=foreign)
        self.assertFalse(marker.exists())
        self.assertFalse((self.tmp / "out_foreign").exists())
        # 3) 二进制失败：已存在输出目录也不留半成品文件。
        failing, fail_marker = _install_fake_binary(self.tmp / "fail_bin", payload, fail=True)
        out_fail = self.tmp / "out_fail"
        out_fail.mkdir()
        with self.assertRaises(eval_mod.ReconstructionRunError) as caught:
            eval_mod.evaluate_gaussian_surface_reconstruction(out_fail, binary=failing, run_dir=run_dir)
        self.assertIn("simulated eval failure", str(caught.exception))
        self.assertTrue(fail_marker.is_file())
        self.assertEqual(list(out_fail.iterdir()), [])
        # 4) 语义复算与 C++ semantic_cpp 超差：报错并清理新建输出目录。
        mismatch_cpp = {"available": True, "reason": "", "surfaces_with_evidence": 2, "surfaces_evaluated": 2,
                        "surface_top1_agreement_pct": 100.0, "surface_cross_entropy": -math.log(0.8) + 0.5,
                        "pixel_count": 0, "pixel_top1_agreement_pct": 0.0, "pixel_cross_entropy": 0.0}
        bad_binary, _ = _install_fake_binary(self.tmp / "semantic_bin", _contract_payload(semantic_cpp=mismatch_cpp))
        out_semantic = self.tmp / "out_semantic"
        with self.assertRaises(ValueError) as caught_ce:
            eval_mod.evaluate_gaussian_surface_reconstruction(out_semantic, binary=bad_binary, run_dir=run_dir)
        self.assertIn("交叉熵差", str(caught_ce.exception))
        self.assertFalse(out_semantic.exists())

    def test_cli_delegates_arguments(self) -> None:
        module = _load_script()
        sentinel = {"ok": True, "schema": "sentinel"}
        argv = ["--build-dir", str(self.tmp / "build"), "--run-dir", str(self.tmp / "run"),
                "--stream", str(self.tmp / "stream.umcobs"), "--ref-tum", str(self.tmp / "ref.tum"),
                "--pose-mode", "both", "--start-frame", "3", "--max-frames", "22", "--base-frames", "12",
                "--heldout-views", "4", "--revisit-frames", "5", "--out-dir", str(self.tmp / "out")]
        with patch.object(module, "evaluate_gaussian_surface_reconstruction", return_value=sentinel) as call:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(module.main(argv), 0)
        self.assertEqual(json.loads(output.getvalue()), sentinel)
        call.assert_called_once()
        positional, kwargs = call.call_args
        self.assertEqual(positional[0], self.tmp / "out")
        self.assertEqual(kwargs["build_dir"], self.tmp / "build")
        self.assertEqual(kwargs["binary"], None)
        self.assertEqual(kwargs["run_dir"], self.tmp / "run")
        self.assertEqual(kwargs["stream"], self.tmp / "stream.umcobs")
        self.assertEqual(kwargs["ref_tum"], self.tmp / "ref.tum")
        self.assertEqual(kwargs["pose_mode"], "both")
        self.assertEqual((kwargs["start_frame"], kwargs["max_frames"], kwargs["base_frames"]), (3, 22, 12))
        self.assertEqual((kwargs["heldout_views"], kwargs["revisit_frames"]), (4, 5))
        self.assertFalse(kwargs["synthetic_only"])
        synthetic_argv = ["--binary", str(self.tmp / "bin"), "--out-dir", str(self.tmp / "out2"), "--synthetic-only"]
        with patch.object(module, "evaluate_gaussian_surface_reconstruction", return_value=sentinel) as call2:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(synthetic_argv), 0)
        positional2, kwargs2 = call2.call_args
        self.assertEqual(positional2[0], self.tmp / "out2")
        self.assertEqual(kwargs2["binary"], self.tmp / "bin")
        self.assertEqual(kwargs2["build_dir"], None)
        self.assertTrue(kwargs2["synthetic_only"])
        self.assertEqual(kwargs2["pose_mode"], "online")
        self.assertEqual(kwargs2["max_frames"], 180)
        self.assertEqual(kwargs2["run_dir"], None)


if __name__ == "__main__":
    unittest.main()
