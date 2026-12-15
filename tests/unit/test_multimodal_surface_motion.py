"""多模态表面运动评测 Python 封装与 CLI 的单元测试。"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.verified_map import multimodal_motion_eval as motion_eval

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts/eval_multimodal_surface_motion.py"
SCHEMA_CALIBRATION = "embodied_navigation.mount_calibration.v1"
SCHEMA_CORE = "embodied_navigation.multimodal_surface_motion_core.v1"
SCHEMA_EVAL = "embodied_navigation.multimodal_surface_motion_eval.v1"
ARM_NAMES = ("lidar_voxel_visibility_only", "lidar_subvoxel_geometry_and_visibility", "full_multimodal_surface_motion")
_UNSET = object()

def _mount() -> np.ndarray:
    return np.array([[0.0, -1.0, 0.0, 0.1], [1.0, 0.0, 0.0, -0.2], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]])

def _calibration_payload(mount: np.ndarray | None = None, **overrides) -> dict:
    """构造独立安装标定 JSON 对象。"""
    payload = {"schema": SCHEMA_CALIBRATION, "T_sensor_body": (_mount() if mount is None else mount).tolist(),
               "time_offset_s": 0.25, "calibration_recording": "M3DGR_Dynamic02",
               "evaluation_recording": "M3DGR_Dynamic01"}
    return {**payload, **overrides}

def _write_tum(path: Path, text: str = "0.0 1 2 3 0 0 0 1\n0.1 1.1 2.1 3.1 0 0 0 1\n") -> Path:
    path.write_text(text, encoding="utf-8")
    return path

def _dynamic03_arrays() -> dict[str, np.ndarray]:
    """构造两帧非单位四元数与非零安装标定的 Dynamic03 数组。"""
    quarter = np.sqrt(2.0) / 2.0
    return {"stamps_ns": np.array([1_000_000_000, 2_000_000_000], dtype=np.int64),
            "poses_pq": np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 2.0],
                                  [4.0, 5.0, 6.0, 0.0, 0.0, 2.0 * quarter, 2.0 * quarter]], dtype=np.float64),
            "points_flat": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float32),
            "lengths": np.array([2, 1], dtype=np.int32)}

def _write_npz(path: Path, arrays: dict[str, np.ndarray] | None = None) -> Path:
    np.savez(path, **(arrays if arrays is not None else _dynamic03_arrays()))
    return path

def _arm_metrics() -> dict:
    return {"frames_evaluated": 5, "e_prediction_joint": 0.25, "mean_frame_ms": 1.5}

def _core_payload(*, with_npz: bool = True, scenes: str = "all") -> dict:
    """构造符合契约的 C++ 核心输出 JSON。"""
    scenes_tuple = ("slow_subvoxel_foreground", "temporary_occlusion", "disappeared_static_object", "relocated_stopped_object")
    benchmark = None if scenes == "none" else {"arms": {
        arm: {"scenes": {scene: {"confusion_matrix": np.eye(6, dtype=int).tolist(),
                                 "confusion_total": 6} for scene in scenes_tuple},
              "confusion_matrix": (4 * np.eye(6, dtype=int)).tolist(), "confusion_total": 24,
              "macro_accuracy_pct": 100.0, "overall_accuracy_pct": 100.0,
              "residual_ghost_rate_pct": 0.0} for arm in ARM_NAMES}}
    dynamic03 = None if not with_npz else {
        "available": True, "frames": 2, "warmup_frames": 1, "frames_evaluated": 1,
        "image_channel_available": False,
        "arms": {arm: {**_arm_metrics(), "frames_evaluated": 1, "e_prediction_joint": None,
                       "e_labeled_probes": 0, "lidar_static_labeled_probes": 0} for arm in ARM_NAMES[:2]}}
    state_names = ["static_background", "newly_appeared_foreground", "moving_foreground",
                   "temporary_occlusion", "disappeared_structure", "relocated_stopped_object"]
    return {"schema": SCHEMA_CORE, "config": {"warmup_frames": 5, "arms": list(ARM_NAMES),
                                             "state_names": state_names, "visual_probe_cap": 256},
            "controlled_benchmark": benchmark,
            "dynamic01": {"frames": 10, "warmup_frames": 5, "frames_evaluated": 5,
                          "online_pose": {arm: _arm_metrics() for arm in ARM_NAMES},
                          "ref_pose": {arm: _arm_metrics() for arm in ARM_NAMES}},
            "dynamic03": dynamic03}

def _completed(payload=None, *, returncode=0, stdout=None, stderr=""):
    """构造 subprocess.run 的完成结果夹具。"""
    return subprocess.CompletedProcess([], returncode, stdout=stdout if stdout is not None else json.dumps(payload), stderr=stderr)

class MultimodalSurfaceMotionTest(unittest.TestCase):
    """覆盖标定/TUM 校验、NPZ 转换、C++ 调用封装与 CLI 委派。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="multimodal-surface-motion-test-")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmp = Path(cls._tmp.name)

    def setUp(self) -> None:
        self.root = self.tmp / self._testMethodName
        self.root.mkdir(parents=True, exist_ok=True)

    def _make_inputs(self, *, npz: str | None = None) -> dict:
        """创建评测输入、假可执行二进制与输出路径。"""
        stream = self.root / "observations.umcobs"
        stream.write_bytes(b"UMCOBS01-fixture")
        ref_tum = _write_tum(self.root / "reference_imu_in_slam_world.tum")
        calib = self.root / "dynamic02_vrpn_calib.json"
        calib.write_text(json.dumps(_calibration_payload()), encoding="utf-8")
        build = self.root / "build"
        build.mkdir(exist_ok=True)
        binary = build / "eval_multimodal_surface_motion"
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary.chmod(0o755)
        npz_file = npz_arg = None
        if npz == "dir":
            npz_arg = self.root / "npz"
            npz_arg.mkdir()
            npz_file = _write_npz(npz_arg / "M3DGR_Dynamic03.npz")
        elif npz == "file":
            npz_file = npz_arg = _write_npz(self.root / "custom_dynamic03.npz")
        return {"stream": stream, "ref_tum": ref_tum, "calib": calib, "build": build, "binary": binary,
                "npz_arg": npz_arg, "npz_file": npz_file, "out": self.root / "metrics.json"}

    def _evaluate(self, inputs, npz_arg=_UNSET, build=_UNSET, out=_UNSET, **kwargs):
        """按输入字典默认值调用评测封装，可显式覆盖 NPZ、构建目录与输出路径。"""
        return motion_eval.evaluate_multimodal_surface_motion_run(
            inputs["stream"], inputs["ref_tum"], inputs["calib"],
            inputs["npz_arg"] if npz_arg is _UNSET else npz_arg,
            inputs["build"] if build is _UNSET else build, inputs["out"] if out is _UNSET else out, **kwargs)

    def test_calibration_and_tum_validation(self) -> None:
        path = self.root / "calibration.json"
        payload = _calibration_payload()
        path.write_text(json.dumps(payload), encoding="utf-8")
        result = motion_eval.load_calibration_identity(path)
        self.assertEqual(result["schema"], SCHEMA_CALIBRATION)
        np.testing.assert_allclose(result["T_sensor_body"], _mount())
        self.assertEqual((result["time_offset_s"], result["calibration_recording"],
                          result["evaluation_recording"]), (0.25, "M3DGR_Dynamic02", "M3DGR_Dynamic01"))
        self.assertEqual(result["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        mutations = {"missing_schema": lambda p: p.pop("schema"),
                     "wrong_schema": lambda p: p.__setitem__("schema", "other"),
                     "bad_matrix": lambda p: p.__setitem__("T_sensor_body", [[1.0, 0.0], [0.0, 1.0]]),
                     "scaled_rotation": lambda p: p["T_sensor_body"][0].__setitem__(1, -2.0),
                     "nonfinite_matrix": lambda p: p["T_sensor_body"][0].__setitem__(0, float("nan")),
                     "singular_matrix": lambda p: p.__setitem__("T_sensor_body", [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                     "nonfinite_offset": lambda p: p.__setitem__("time_offset_s", float("inf")),
                     "empty_recording": lambda p: p.__setitem__("calibration_recording", " "),
                     "missing_recording": lambda p: p.pop("evaluation_recording")}
        for name, mutate in mutations.items():
            bad = copy.deepcopy(payload)
            mutate(bad)
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.subTest(case=name), self.assertRaises(ValueError):
                motion_eval.load_calibration_identity(path)
        path.write_text("not-json", encoding="utf-8")
        with self.assertRaises(ValueError):
            motion_eval.load_calibration_identity(path)
        with self.assertRaises(FileNotFoundError):
            motion_eval.load_calibration_identity(self.root / "missing.json")
        tum_path = _write_tum(self.root / "ref.tum", "# note\n\n0.0 1 2 3 0 0 0 1 extra\n0.5 4 5 6 0 0 0 1\n")
        stamps, positions, quats = motion_eval.parse_reference_tum(tum_path)
        np.testing.assert_allclose(stamps, [0.0, 0.5])
        np.testing.assert_allclose(positions, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_allclose(quats, [[0, 0, 0, 1], [0, 0, 0, 1]])
        invalid_tum = {"empty": "# comment only\n", "short_row": "0.0 1 2 3 0 0 0\n",
                       "zero_quaternion": "0.0 1 2 3 0 0 0 0\n",
                       "nonfinite": "0.0 1 2 3 0 0 0 1\n0.5 nan 2 3 0 0 0 1\n",
                       "duplicate": "0.0 1 2 3 0 0 0 1\n0.0 1 2 3 0 0 0 1\n"}
        for name, text in invalid_tum.items():
            tum_path.write_text(text, encoding="utf-8")
            with self.subTest(case=f"tum_{name}"), self.assertRaises(ValueError):
                motion_eval.parse_reference_tum(tum_path)

    def test_convert_dynamic03_npz_layout_and_validation(self) -> None:
        arrays = _dynamic03_arrays()
        npz_path = _write_npz(self.root / "dynamic03.npz", arrays)
        calib_path = self.root / "calibration.json"
        calib_path.write_text(json.dumps(_calibration_payload()), encoding="utf-8")
        out_scan = self.root / "scan" / "M3DGR_Dynamic03.umcscan"
        summary = motion_eval.convert_dynamic03_npz(npz_path, out_scan, calib_json_path=calib_path)
        raw = out_scan.read_bytes()
        self.assertEqual(raw[:8], b"UMCSCN01")
        self.assertEqual(struct.unpack_from("<IQ", raw, 8), (1, 2))
        body_sensor = np.linalg.inv(_mount())
        rotations = (np.eye(3), np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
        offset = 20
        for index, (stamp, position, rotation, count) in enumerate(zip(
                arrays["stamps_ns"], arrays["poses_pq"][:, :3], rotations, arrays["lengths"])):
            values = struct.unpack_from("<q16dI", raw, offset)
            self.assertEqual((values[0], values[17]), (int(stamp), int(count)))
            body = np.eye(4)
            body[:3, :3], body[:3, 3] = rotation, position
            np.testing.assert_allclose(np.asarray(values[1:17]).reshape(4, 4), body @ body_sensor, atol=1e-12)
            point_offset = offset + 140
            points = np.frombuffer(raw, dtype="<f4", count=int(count) * 3, offset=point_offset).reshape(int(count), 3)
            start = int(sum(int(v) for v in arrays["lengths"][:index]))
            np.testing.assert_array_equal(points, arrays["points_flat"][start:start + int(count)])
            offset = point_offset + 12 * int(count)
        self.assertEqual(raw[offset:offset + 8], b"UMCSEND1")
        self.assertEqual(struct.unpack_from("<Q", raw, offset + 8)[0], 2)
        self.assertEqual(offset + 16, len(raw))
        self.assertEqual((summary["frames"], summary["points"], summary["stamps_ns"]), (2, 3, [1_000_000_000, 2_000_000_000]))
        self.assertEqual(summary["calibration_sha256"], hashlib.sha256(calib_path.read_bytes()).hexdigest())
        def changed(**updates):
            changed_arrays = {key: value.copy() for key, value in arrays.items()}
            for key, value in updates.items():
                changed_arrays.pop(key, None) if value is None else changed_arrays.__setitem__(key, value)
            return changed_arrays
        cases = {"missing_lengths": changed(lengths=None),
                 "decreasing_stamps": changed(stamps_ns=np.array([2, 1], dtype=np.int64)),
                 "negative_lengths": changed(lengths=np.array([3, -1], dtype=np.int64)),
                 "length_mismatch": changed(lengths=np.array([2, 2], dtype=np.int32)),
                 "nonfinite_points": changed(points_flat=np.array([[1.0, np.nan, 0.0]] * 3, dtype=np.float32)),
                 "zero_quaternion": changed(poses_pq=np.array([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1]], dtype=float)),
                 "bad_pose_shape": changed(poses_pq=np.zeros((2, 6), dtype=float)),
                 "float_stamps": changed(stamps_ns=np.array([1.0, 2.0], dtype=float))}
        for name, bad_arrays in cases.items():
            bad_npz = _write_npz(self.root / f"{name}.npz", bad_arrays)
            bad_out = self.root / f"{name}.umcscan"
            with self.subTest(case=name), self.assertRaises(ValueError) as ctx:
                motion_eval.convert_dynamic03_npz(bad_npz, bad_out, calib_json_path=calib_path)
            self.assertRegex(str(ctx.exception), r"[\u4e00-\u9fff]")
            self.assertFalse(bad_out.exists())

    def test_evaluate_run_normal_path(self) -> None:
        inputs = self._make_inputs(npz="dir")
        payload = _core_payload()
        seen = {}
        def fake_run(argv, **kwargs):
            seen["argv"], seen["kwargs"] = argv, kwargs
            scan = Path(argv[argv.index("--npz-dir") + 1]) / "M3DGR_Dynamic03.umcscan"
            seen["scan"], seen["scan_dir"] = scan.is_file(), scan.parent
            seen["scan_bytes"] = scan.stat().st_size if scan.is_file() else 0
            return _completed(payload)
        with patch.object(motion_eval.subprocess, "run", side_effect=fake_run) as run:
            result = self._evaluate(inputs)
        run.assert_called_once()
        self.assertEqual(seen["kwargs"], {"capture_output": True, "text": True, "check": False})
        self.assertEqual(json.loads(inputs["out"].read_text(encoding="utf-8")), result)
        self.assertEqual(result["schema"], SCHEMA_EVAL)
        self.assertRegex(result["generated_at_utc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        for key, path in (("stream", inputs["stream"]), ("reference_tum", inputs["ref_tum"])):
            self.assertEqual(result["inputs"][key], {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.assertEqual(result["inputs"]["calibration"]["sha256"], hashlib.sha256(inputs["calib"].read_bytes()).hexdigest())
        np.testing.assert_allclose(result["calibration"]["T_sensor_body"], _mount())
        self.assertEqual((result["inputs"]["dynamic03_npz"]["frames"], result["inputs"]["dynamic03_npz"]["points"]), (2, 3))
        self.assertEqual((result["config"], result["controlled_benchmark"], result["dynamic01"], result["dynamic03"]), (payload["config"], payload["controlled_benchmark"], payload["dynamic01"], payload["dynamic03"]))
        provenance = result["provenance"]
        self.assertEqual(provenance["binary_sha256"], hashlib.sha256(inputs["binary"].read_bytes()).hexdigest())
        self.assertEqual((provenance["binary_path"], provenance["scenes"], provenance["warmup"], provenance["visual_probes"]),
                         (str(inputs["binary"]), "all", 5, 256))
        self.assertEqual(provenance["dynamic03_conversion"]["bytes"], seen["scan_bytes"])
        argv = seen["argv"]
        self.assertEqual(argv[:3], [str(inputs["binary"]), "--stream", str(inputs["stream"])])
        flags = {flag: argv[argv.index(flag) + 1] for flag in ("--ref-tum", "--scenes", "--warmup", "--visual-probes")}
        self.assertEqual(flags, {"--ref-tum": str(inputs["ref_tum"]), "--scenes": "all", "--warmup": "5", "--visual-probes": "256"})
        self.assertTrue(seen["scan"])
        self.assertEqual(seen["scan_dir"].parent, inputs["out"].parent)
        self.assertFalse(seen["scan_dir"].exists())
        self.assertEqual([p.name for p in self.root.iterdir() if ".tmp" in p.name], [])

    def test_evaluate_run_npz_file_and_skip(self) -> None:
        for mode, label in (("file", "file"), (None, "skip")):
            with self.subTest(mode=label):
                self.root = self.tmp / f"{self._testMethodName}-{label}"
                self.root.mkdir()
                inputs = self._make_inputs(npz=mode)
                payload = _core_payload(with_npz=mode is not None)
                payload["dynamic01"]["online_pose"][ARM_NAMES[0]]["e_prediction_joint"] = None
                seen = {}
                def fake_run(argv, **kwargs):
                    seen["argv"] = argv
                    seen["scan"] = None if mode is None else (Path(argv[argv.index("--npz-dir") + 1]) / "M3DGR_Dynamic03.umcscan").is_file()
                    return _completed(payload)
                with patch.object(motion_eval.subprocess, "run", side_effect=fake_run):
                    result = self._evaluate(inputs)
                self.assertIsNone(result["dynamic01"]["online_pose"][ARM_NAMES[0]]["e_prediction_joint"])
                argv = seen["argv"]
                if mode is None:
                    self.assertNotIn("--npz-dir", argv)
                    self.assertIsNone(result["inputs"]["dynamic03_npz"])
                    self.assertIsNone(result["provenance"]["dynamic03_conversion"])
                else:
                    self.assertTrue(seen["scan"])
                    self.assertEqual(result["inputs"]["dynamic03_npz"]["path"], str(inputs["npz_file"]))

    def test_evaluate_run_rejects_malformed_core_payload(self) -> None:
        inputs = self._make_inputs()
        base = _core_payload(with_npz=False)
        bad_dynamic03 = copy.deepcopy(_core_payload()["dynamic03"])
        bad_dynamic03["arms"][ARM_NAMES[0]] = {"frames_evaluated": 1, "e_prediction_joint": 0.0}
        mutations = {"wrong_schema": lambda p: p.__setitem__("schema", "other"),
                     "benchmark_null": lambda p: p.__setitem__("controlled_benchmark", None),
                     "missing_arm": lambda p: p["controlled_benchmark"]["arms"].pop(ARM_NAMES[0]),
                     "missing_scene": lambda p: p["controlled_benchmark"]["arms"][ARM_NAMES[0]]["scenes"].pop("temporary_occlusion"),
                     "missing_matrix": lambda p: p["controlled_benchmark"]["arms"][ARM_NAMES[0]]["scenes"]["disappeared_static_object"].pop("confusion_matrix"),
                     "wrong_total": lambda p: p["controlled_benchmark"]["arms"][ARM_NAMES[1]].update(confusion_total=23),
                     "wrong_distribution": lambda p: p["controlled_benchmark"]["arms"][ARM_NAMES[1]]["confusion_matrix"].reverse(),
                     "null_ref": lambda p: p["dynamic01"].update(ref_pose=None),
                     "missing_ref_arm": lambda p: p["dynamic01"]["ref_pose"].pop(ARM_NAMES[2]),
                     "bad_confusion": lambda p: p["controlled_benchmark"]["arms"][ARM_NAMES[0]].__setitem__("confusion_matrix", [[0]]),
                     "missing_e_joint": lambda p: p["dynamic01"]["online_pose"][ARM_NAMES[0]].pop("e_prediction_joint"),
                     "missing_mean_frame_ms": lambda p: p["dynamic01"]["online_pose"][ARM_NAMES[0]].pop("mean_frame_ms"),
                     "nonfinite_e_joint": lambda p: p["dynamic01"]["online_pose"][ARM_NAMES[0]].__setitem__("e_prediction_joint", float("nan")),
                     "bool_frames_evaluated": lambda p: p["dynamic01"]["online_pose"][ARM_NAMES[0]].__setitem__("frames_evaluated", True),
                     "bad_dynamic03_available": lambda p: p.__setitem__("dynamic03", {"available": "yes"}),
                     "dynamic03_missing_metric": lambda p: p.__setitem__("dynamic03", bad_dynamic03)}
        for name, mutate in mutations.items():
            payload = copy.deepcopy(base)
            mutate(payload)
            with self.subTest(case=name), patch.object(motion_eval.subprocess, "run", return_value=_completed(payload)):
                with self.assertRaises(ValueError):
                    self._evaluate(inputs, None)
            self.assertFalse(inputs["out"].exists())
        with patch.object(motion_eval.subprocess, "run", return_value=_completed(_core_payload(with_npz=False, scenes="none"))):
            result = self._evaluate(inputs, None, scenes="none")
        self.assertIsNone(result["controlled_benchmark"])

    def test_dynamic03_requires_two_unlabeled_lidar_arms(self) -> None:
        """拒绝缺臂、忽略已请求的序列和伪造静态标签的输出，保留原指标。"""
        inputs = self._make_inputs(npz="dir")
        inputs["out"].write_text("{}", encoding="utf-8")
        for case in ("null", "unavailable", "missing_arm", "fake_score", "labeled", "static_lidar"):
            payload = _core_payload()
            sequence = payload["dynamic03"]
            metrics = sequence["arms"][ARM_NAMES[0]]
            if case == "null":
                payload["dynamic03"] = None
            elif case == "unavailable":
                sequence["available"] = False
            elif case == "missing_arm":
                sequence["arms"].pop(ARM_NAMES[1])
            elif case == "fake_score":
                metrics["e_prediction_joint"] = 0.0
            elif case == "labeled":
                metrics["e_labeled_probes"] = 1
            else:
                metrics["lidar_static_labeled_probes"] = 1
            with self.subTest(case=case), patch.object(motion_eval.subprocess, "run", return_value=_completed(payload)):
                with self.assertRaises(ValueError):
                    self._evaluate(inputs)
                self.assertEqual(inputs["out"].read_text(encoding="utf-8"), "{}")

    def test_evaluate_run_error_paths(self) -> None:
        inputs = self._make_inputs()
        with patch.object(motion_eval.subprocess, "run",
                          return_value=_completed(returncode=7, stdout="", stderr="core failure")):
            with self.assertRaises(RuntimeError) as ctx:
                self._evaluate(inputs, None)
        self.assertIn("core failure", str(ctx.exception))
        self.assertFalse(inputs["out"].exists())
        with patch.object(motion_eval.subprocess, "run", return_value=_completed(stdout="not-json")):
            with self.assertRaises(RuntimeError):
                self._evaluate(inputs, None)
        empty_build = self.root / "empty-build"
        empty_build.mkdir()
        with self.assertRaises(FileNotFoundError):
            self._evaluate(inputs, None, build=empty_build)
        with self.assertRaises(FileNotFoundError):
            self._evaluate(inputs, self.root / "missing-npz")
        before = inputs["stream"].read_bytes()
        with patch.object(motion_eval.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                self._evaluate(inputs, None, out=inputs["stream"])
            run.assert_not_called()
        self.assertEqual(inputs["stream"].read_bytes(), before)

    def test_cli_delegates_to_evaluate_run(self) -> None:
        spec = importlib.util.spec_from_file_location("eval_multimodal_surface_motion", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        expected = {"schema": SCHEMA_EVAL}
        argv = ["--stream", "a.umcobs", "--ref-tum", "ref.tum", "--calib-json", "calib.json",
                "--npz-dir", "npz", "--umc-build-dir", "build", "--out", "metrics.json",
                "--warmup", "4", "--visual-probes", "128", "--scenes", "none"]
        with patch.object(module, "evaluate_multimodal_surface_motion_run", return_value=expected) as call, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(module.main(argv), 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        self.assertEqual(call.call_args.args, (Path("a.umcobs"), Path("ref.tum"), Path("calib.json"), Path("npz"), Path("build"), Path("metrics.json")))
        self.assertEqual(call.call_args.kwargs, {"warmup": 4, "visual_probes": 128, "scenes": "none"})
        with patch.object(module, "evaluate_multimodal_surface_motion_run", return_value=expected) as call, redirect_stdout(io.StringIO()):
            self.assertEqual(module.main(["--stream", "a", "--ref-tum", "b", "--calib-json", "c", "--umc-build-dir", "d", "--out", "e"]), 0)
        self.assertIsNone(call.call_args.args[3])
        self.assertEqual(call.call_args.kwargs, {"warmup": 5, "visual_probes": 256, "scenes": "all"})

if __name__ == "__main__":
    unittest.main()
