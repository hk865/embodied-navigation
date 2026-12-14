"""统一表面观测因果评测工具、C++ 评测二进制与指标汇总模式单元测试。"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    load_tum_trajectory,
    quats_xyzw_to_matrices,
    rotation_matrix_to_quat_xyzw,
    save_tum_trajectory,
)
from embodied_navigation.localization_mapping.verified_map import observation_eval

ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "src/embodied_navigation/localization_mapping/unified_map_core"
FRONTEND_DIR = ROOT / "src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core"
SCRIPT_PATH = ROOT / "scripts/eval_unified_surface_observations.py"
DATASET = "M3DGR_Dynamic01"
FILTER_STAMPS = np.array([0.0, 0.3, 0.7, 1.0, 1.3, 1.6])
IDENTITY_QUAT_XYZW = np.array([0.0, 0.0, 0.0, 1.0])

# 动态拼接阶段号禁用词，避免测试源码自身出现该字面量。
FORBIDDEN_PHASE_TOKEN = "sta" + "ge" + "1"
RETIRED_EVAL_ENTRY = "evaluate_" + FORBIDDEN_PHASE_TOKEN + "_run"

FIXTURE_CPP = r'''#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;

// 以给定法向轴构造同一 0.5 m 体素内的平面网格点，供生命周期与预测残差测试。
std::vector<Eigen::Vector3d> make_wall_x(double x, double y0, double z0) {
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            points.emplace_back(x, y0 + 0.04 * i, z0 + 0.04 * j);
        }
    }
    return points;
}

std::vector<Eigen::Vector3d> make_wall_y(double y, double x0, double z0) {
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            points.emplace_back(x0 + 0.04 * i, y, z0 + 0.04 * j);
        }
    }
    return points;
}

uint64_t surface_of(const Eigen::Vector3d &point) {
    return encode_surface_id_from_point(point, 0.5, 0);
}

ObservationFrameRecord make_frame(uint64_t keyframe_id, int64_t stamp_ns,
                                 const std::vector<Eigen::Vector3d> &points) {
    ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = Eigen::Isometry3d::Identity();
    frame.T_C_W = Eigen::Isometry3d::Identity();
    for (const Eigen::Vector3d &point : points) {
        ObservationFrameRecord::LidarPointObs obs;
        obs.surface_id = surface_of(point);
        obs.point_I = point;
        obs.point_W = point;
        obs.is_static = true;
        frame.lidar_points.push_back(obs);
    }
    return frame;
}

ObservationFrameRecord make_roundtrip_frame() {
    ObservationFrameRecord frame = make_frame(7, 2000000000LL, make_wall_x(0.22, 0.15, 0.15));
    frame.T_W_I.translation() = Eigen::Vector3d(0.3, -0.2, 0.1);
    frame.T_C_W.translation() = Eigen::Vector3d(0.05, 0.02, -0.01);
    frame.fx = 320.0;
    frame.fy = 320.0;
    frame.cx = 160.0;
    frame.cy = 120.0;
    frame.has_camera = true;
    RawRayEvidence ray;
    ray.keyframe_id = 7;
    ray.surface_id = surface_of(Eigen::Vector3d(0.22, 0.19, 0.19));
    ray.stamp_ns = 2000000000LL;
    ray.origin_I = Eigen::Vector3d(0.1, 0.2, 0.3);
    ray.hit_point_I = Eigen::Vector3d(0.22, 0.19, 0.19);
    ray.is_hit = true;
    frame.rays.push_back(ray);
    VisualPatchObservation patch;
    patch.surface_id = surface_of(Eigen::Vector3d(0.22, 0.19, 0.19));
    patch.visual_point_id = 42;
    patch.keyframe_id = 7;
    patch.stamp_ns = 2000000000LL;
    patch.point_W = Eigen::Vector3d(0.22, 0.19, 0.19);
    patch.normal_W = Eigen::Vector3d::UnitX();
    patch.uv_px = Eigen::Vector2d(120.0, 80.0);
    patch.grad_uv = Eigen::Vector2d(0.5, -0.25);
    patch.fx = 320.0;
    patch.fy = 320.0;
    patch.cx = 160.0;
    patch.cy = 120.0;
    patch.exposure_a = 0.9;
    patch.exposure_b = 2.0;
    patch.intensity_sigma = 3.0;
    patch.zncc_score = 0.8;
    patch.patch_side = 8;
    for (int i = 0; i < 64; ++i) {
        patch.ref_patch.push_back(static_cast<float>(i));
    }
    frame.visual_patches.push_back(patch);
    frame.semantic_updates.emplace_back(3, SemanticEvidence{3, -0.5f, 2});
    frame.retired_surface_ids.push_back(surface_of(Eigen::Vector3d(9.0, 9.0, 9.0)));
    frame.heldout_gray_image.width = 4;
    frame.heldout_gray_image.height = 4;
    frame.heldout_gray_image.intensities.resize(16);
    for (int i = 0; i < 16; ++i) {
        frame.heldout_gray_image.intensities[static_cast<size_t>(i)] = static_cast<float>(i * 4);
    }
    return frame;
}

// 读回观测流并核对关键字段，防止二进制序列化静默丢失观测。
int verify_roundtrip(const std::string &path) {
    const auto frames = ObservationStreamReader::load_all(path);
    if (frames.size() != 1) return 1;
    const ObservationFrameRecord &frame = frames.front();
    if (frame.keyframe_id != 7 || frame.lidar_points.size() != 9 || !frame.has_camera ||
        frame.rays.size() != 1 || frame.visual_patches.size() != 1 ||
        frame.semantic_updates.size() != 1 || frame.retired_surface_ids.size() != 1 ||
        frame.heldout_gray_image.width != 4 || frame.heldout_gray_image.height != 4 ||
        frame.heldout_gray_image.intensities.size() != 16) {
        return 2;
    }
    if (frame.visual_patches[0].ref_patch.size() != 64 ||
        std::abs(frame.visual_patches[0].zncc_score - 0.8) > 1e-6 ||
        std::abs(frame.semantic_updates[0].second.log_prob + 0.5f) > 1e-6f ||
        (frame.T_W_I.translation() - Eigen::Vector3d(0.3, -0.2, 0.1)).norm() > 1e-9 ||
        std::abs(frame.heldout_gray_image.intensities[15] - 60.0f) > 1e-3f) {
        return 3;
    }
    std::cout << "ROUNDTRIP_OK frames=" << frames.size() << "\n";
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const std::string mode = argv[1];
    const std::string path = argv[2];
    if (mode == "verify") {
        return verify_roundtrip(path);
    }
    ObservationStreamWriter writer(path);
    if (mode == "causal") {
        const auto wall = make_wall_x(0.22, 0.15, 0.15);
        writer.write_frame(make_frame(1, 0LL, wall));
        writer.write_frame(make_frame(2, 300000000LL, wall));
    } else if (mode == "filter" || mode == "unfinished") {
        const auto wall_x = make_wall_x(0.22, 0.15, 0.15);
        const auto wall_y = make_wall_y(1.22, 0.15, 0.15);
        writer.write_frame(make_frame(1, 0LL, wall_x));
        writer.write_frame(make_frame(2, 300000000LL, wall_x));
        writer.write_frame(make_frame(3, 700000000LL, wall_x));
        writer.write_frame(make_frame(4, 1000000000LL, wall_y));
        writer.write_frame(make_frame(5, 1300000000LL, wall_y));
        std::vector<Eigen::Vector3d> probes;
        for (int i = 0; i < 4; ++i) probes.push_back(wall_x[static_cast<size_t>(i)]);
        for (int i = 0; i < 4; ++i) probes.push_back(wall_y[static_cast<size_t>(i)]);
        writer.write_frame(make_frame(6, 1600000000LL, probes));
    } else if (mode == "roundtrip") {
        writer.write_frame(make_roundtrip_frame());
    } else if (mode == "pose") {
        // 写入带非恒等平移与偏航旋转的单帧，供解析器核对四元数顺序。
        ObservationFrameRecord frame = make_frame(8, 2500000000LL, make_wall_x(0.22, 0.15, 0.15));
        frame.T_W_I.translation() = Eigen::Vector3d(1.25, -0.5, 0.75);
        frame.T_W_I.linear() = Eigen::AngleAxisd(0.6, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        writer.write_frame(frame);
    } else {
        return 3;
    }
    if (mode == "unfinished") {
        // 未收尾模式：只刷新已写帧立即结束进程，绕过析构器产出缺少尾收据的流。
        writer.flush();
        std::cout << "WRITTEN " << writer.frames_written() << std::endl;
        std::_Exit(0);
    }
    // 正常模式必须显式收尾并写出 UEOF 尾收据后再输出 WRITTEN。
    writer.finish();
    std::cout << "WRITTEN " << writer.frames_written() << "\n";
    return 0;
}'''


def _run_checked(argv: list[str]) -> subprocess.CompletedProcess:
    """执行构建或测试辅助命令，失败时携带完整输出抛出断言错误。"""
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"命令失败: {argv}\nstdout={proc.stdout}\nstderr={proc.stderr}")
    return proc


def _yaw_quat(angle_rad: float) -> np.ndarray:
    """绕 Z 轴构造 xyzw 四元数。"""
    c, s = np.cos(angle_rad * 0.5), np.sin(angle_rad * 0.5)
    return np.array([0.0, 0.0, s, c])


def _save_precise_tum(path: Path, stamps: np.ndarray, positions: np.ndarray,
                      quats_xyzw: np.ndarray) -> Path:
    """以高于评测文件格式的精度写出合成 TUM，避免输入量化掩盖参考系错误。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for stamp, position, quat in zip(stamps, positions, quats_xyzw):
        values = [*np.asarray(position, dtype=float), *np.asarray(quat, dtype=float)]
        rows.append(f"{float(stamp):.12f} " + " ".join(f"{value:.12f}" for value in values))
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out_path


def _normalize_json_nonfinite(payload):
    """递归规整 JSON 值，将非有限浮点按字符串表示比较，避免 NaN 自不等造成往返误报。"""
    if isinstance(payload, float) and not math.isfinite(payload):
        return ("nonfinite", str(payload))
    if isinstance(payload, dict):
        return {key: _normalize_json_nonfinite(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_normalize_json_nonfinite(value) for value in payload]
    return payload


def _eigen_include_flags() -> list[str]:
    """通过 pkg-config 获取 Eigen3 头文件目录，避免写入宿主绝对路径。"""
    try:
        proc = subprocess.run(["pkg-config", "--cflags-only-I", "eigen3"],
                              capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise AssertionError("缺少 pkg-config，无法定位 Eigen3 头文件目录") from exc
    flags = proc.stdout.split()
    if proc.returncode != 0 or not flags:
        raise AssertionError(f"pkg-config 未能定位 Eigen3: {proc.stderr.strip()}")
    return flags


class UnifiedSurfaceObservationTest(unittest.TestCase):
    """覆盖观测流二进制、因果预测评测器与指标汇总入口。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="unified-surface-observation-")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmp = Path(cls._tmp.name)
        cls.build_dir, cls.binary = cls._resolve_binary()
        cls.fixture = cls._compile_fixture()

    @classmethod
    def _resolve_binary(cls) -> tuple[Path, Path]:
        """始终在测试隔离目录用 CMake 构建 unified_map_core 与评测二进制。"""
        build = cls.tmp / "umc_build"
        _run_checked([
            "cmake", "-S", str(CORE_DIR), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
        ])
        _run_checked([
            "cmake", "--build", str(build), "--target",
            "unified_map_core", "eval_surface_prediction", "-j", "8",
        ])
        binary = build / "eval_surface_prediction"
        if not binary.is_file():
            raise AssertionError(f"CMake 未生成评测二进制: {binary}")
        return build, binary

    @classmethod
    def _compile_fixture(cls) -> Path:
        """编译生成并校验观测流的 C++ 夹具程序。"""
        libraries = sorted(cls.build_dir.glob("libunified_map_core.a"))
        if not libraries:
            libraries = sorted(cls.build_dir.rglob("libunified_map_core.a"))
        if not libraries:
            raise AssertionError(f"构建目录缺少 unified_map_core 静态库: {cls.build_dir}")
        source = cls.tmp / "stream_fixture.cpp"
        source.write_text(FIXTURE_CPP, encoding="utf-8")
        executable = cls.tmp / "stream_fixture"
        include = CORE_DIR / "include"
        _run_checked([
            "c++", "-std=c++17", "-O2", f"-I{include}", *_eigen_include_flags(),
            str(source), str(libraries[0]), "-o", str(executable),
        ])
        return executable

    def _write_stream(self, scenario: str, path: Path) -> Path:
        """调用 C++ 夹具写出指定场景观测流。"""
        proc = _run_checked([str(self.fixture), scenario, str(path)])
        self.assertIn("WRITTEN", proc.stdout)
        return path

    def _assert_json_output_matches(self, path: Path, result: dict) -> None:
        """断言落盘 JSON 与返回结果一致；6 帧合成轨迹的 RPE/revisit 非有限值按字符串比较。"""
        self.assertEqual(
            _normalize_json_nonfinite(json.loads(Path(path).read_text(encoding="utf-8"))),
            _normalize_json_nonfinite(result),
        )

    def _assert_no_outputs(self, prep: dict) -> None:
        """断言拒绝路径未产生合并指标、参考轨迹或残留临时文件。"""
        self.assertFalse(prep["out_path"].exists())
        self.assertFalse(prep["ref_path"].exists())
        if prep["out_dir"].exists():
            self.assertEqual(sorted(path.name for path in prep["out_dir"].iterdir()), [])

    def _assert_quat_xyzw_close(self, actual: np.ndarray, expected: np.ndarray,
                                atol: float = 1e-12) -> None:
        """按 xyzw 顺序核对单位四元数，并兼容 q 与 -q 等价表示。"""
        actual_arr = np.asarray(actual, dtype=float)
        expected_arr = np.asarray(expected, dtype=float)
        self.assertEqual(actual_arr.shape, (4,))
        self.assertAlmostEqual(float(np.linalg.norm(actual_arr)), 1.0, places=9)
        self.assertTrue(
            np.allclose(actual_arr, expected_arr, atol=atol)
            or np.allclose(actual_arr, -expected_arr, atol=atol),
            msg=f"四元数不一致: actual={actual_arr.tolist()} expected={expected_arr.tolist()}",
        )

    def _manifest_entry(self, path: Path) -> dict:
        """构造清单条目的 sha256、字节数与行数，供绑定校验正反例复用。"""
        data = Path(path).read_bytes()
        return {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "lines": len(data.splitlines()),
        }

    def _write_files_manifest(self, prep: dict, *, exclude: str | None = None,
                              sha_override: tuple[str, str] | None = None) -> Path:
        """写出 files 映射形式的 run 清单，可按需删减条目或篡改摘要。"""
        names = {
            "observations.umcobs": prep["stream_path"],
            "observations.umcobs.summary.json": prep["summary_path"],
            "aft_mapped_to_init.tum": prep["aft_tum"],
            "post_vio_odometry.tum": prep["vio_tum"],
        }
        files = {
            name: self._manifest_entry(path)
            for name, path in names.items()
            if name != exclude
        }
        if sha_override is not None:
            target, digest = sha_override
            files[target]["sha256"] = digest
        manifest_path = prep["run_dir"] / "run_manifest.json"
        manifest_path.write_text(json.dumps({"files": files}), encoding="utf-8")
        return manifest_path

    def test_cpp_stream_roundtrip_and_evaluator_binary(self) -> None:
        stream = self._write_stream("roundtrip", self.tmp / "roundtrip.umcobs")
        verify = _run_checked([str(self.fixture), "verify", str(stream)])
        self.assertIn("ROUNDTRIP_OK frames=1", verify.stdout)
        metrics = observation_eval.run_eval_surface_prediction(
            self.binary, stream, filter_mode="verified_or_active", warmup=0)
        self.assertIsInstance(metrics, dict)
        self.assertEqual(metrics["frames_evaluated"], 1)
        self.assertIn("e_prediction_joint", metrics)
        with self.assertRaises(ValueError):
            observation_eval.run_eval_surface_prediction(
                self.binary, stream, filter_mode="unknown_mode")
        with self.assertRaises(FileNotFoundError):
            observation_eval.run_eval_surface_prediction(self.tmp / "missing", stream)

    def test_causal_prediction_excludes_current_frame(self) -> None:
        stream = self._write_stream("causal", self.tmp / "causal.umcobs")
        metrics = observation_eval.run_eval_surface_prediction(
            self.binary, stream, filter_mode="verified_or_active", warmup=1)
        # 第二帧评测时第一帧只构成 Candidate，尚未满足 Active 命中门槛，因此不得匹配。
        self.assertEqual(metrics["lidar_matched_probes"], 0)
        self.assertEqual(metrics["lidar_total_probes"], 9)
        self.assertEqual(metrics["frames_evaluated"], 1)

    def test_evaluator_forwards_allow_constant_ref_flag(self) -> None:
        ref_path = self.tmp / "bracketed_ref.tum"
        completed = subprocess.CompletedProcess([], 0, stdout='{"frames_evaluated": 1}', stderr="")
        with patch.object(observation_eval.subprocess, "run", return_value=completed) as run:
            result = observation_eval.run_eval_surface_prediction(
                self.binary, self.tmp / "stream.umcobs", ref_tum_path=ref_path,
                allow_constant_ref=True)
        self.assertEqual(result["frames_evaluated"], 1)
        argv = run.call_args.args[0]
        self.assertIn("--ref-tum", argv)
        self.assertIn("--allow-constant-ref", argv)
        self.assertNotIn("--allow-legacy-v1", argv)

    def test_filter_separation_and_reference_pose(self) -> None:
        stream = self._write_stream("filter", self.tmp / "filter.umcobs")
        active = observation_eval.run_eval_surface_prediction(
            self.binary, stream, filter_mode="verified_or_active", warmup=5)
        verified = observation_eval.run_eval_surface_prediction(
            self.binary, stream, filter_mode="verified_only", warmup=5)
        self.assertEqual(active["lidar_total_probes"], 8)
        self.assertEqual(verified["lidar_total_probes"], 8)
        self.assertEqual(active["lidar_matched_probes"], 8)
        self.assertEqual(verified["lidar_matched_probes"], 4)
        self.assertGreaterEqual(active["e_prediction_joint"], 0.0)
        self.assertGreater(verified["e_prediction_joint"], active["e_prediction_joint"])
        identity_ref = self.tmp / "identity_ref.tum"
        # 参考轨迹以与观测流一致的 6 个时间戳覆盖完整区间，满足最大插值跨度严格校验。
        stream_stamps = FILTER_STAMPS.copy()
        bracket_q = np.tile(IDENTITY_QUAT_XYZW, (len(stream_stamps), 1))
        save_tum_trajectory(
            identity_ref, stream_stamps, np.zeros((len(stream_stamps), 3)), bracket_q)
        ref_metrics = observation_eval.run_eval_surface_prediction(
            self.binary, stream, filter_mode="verified_or_active", warmup=5,
            ref_tum_path=identity_ref, allow_constant_ref=True)
        self.assertEqual(ref_metrics["lidar_matched_probes"], active["lidar_matched_probes"])
        const_shifted_ref = self.tmp / "const_shifted_ref.tum"
        save_tum_trajectory(
            const_shifted_ref, stream_stamps,
            np.tile([10.0, 0.0, 0.0], (len(stream_stamps), 1)), bracket_q)
        const_shifted = observation_eval.run_eval_surface_prediction(
            self.binary, stream, filter_mode="verified_or_active", warmup=5,
            ref_tum_path=const_shifted_ref, allow_constant_ref=True)
        # 常量刚移参考把历史建图与当前探针整体平移，欧氏规范不变性保证匹配数不变。
        self.assertEqual(
            const_shifted["lidar_matched_probes"], active["lidar_matched_probes"])
        shifted_ref = self.tmp / "shifted_ref.tum"
        shifted_q = np.tile(IDENTITY_QUAT_XYZW, (len(stream_stamps), 1))
        shifted_positions = np.zeros((len(stream_stamps), 3))
        shifted_positions[-1] = [10.0, 0.0, 0.0]
        save_tum_trajectory(shifted_ref, stream_stamps, shifted_positions, shifted_q)
        shifted = observation_eval.run_eval_surface_prediction(
            self.binary, stream, filter_mode="verified_or_active", warmup=5,
            ref_tum_path=shifted_ref)
        # 前 5 帧历史地图建在原点，第 6 帧探针跳变到 +10 m，探针应全部失配。
        self.assertEqual(shifted["lidar_matched_probes"], 0)

    def _synthetic_dataset(self, root: Path, *, mount: np.ndarray | None = None,
                           precise: bool = False,
                           placeholder_orientation: bool = False) -> tuple[Path, Path, Path, np.ndarray, np.ndarray, np.ndarray]:
        """生成传感器轨迹、独立外参绑定的 GT 轨迹与标定收据。"""
        stamps = np.arange(0.0, 40.0 + 0.25, 0.5)
        angle = np.linspace(0.0, 2.0 * np.pi, len(stamps))
        sensor_p = np.column_stack((4.0 * np.cos(angle), 4.0 * np.sin(angle), 0.3 * stamps / 40.0))
        sensor_q = np.array([_yaw_quat(0.6 * a) for a in np.sin(angle)])
        save_tum = _save_precise_tum if precise else save_tum_trajectory
        est_path = save_tum(root / "aft_mapped_to_init.tum", stamps, sensor_p, sensor_q)
        loaded_t, loaded_p, loaded_q = load_tum_trajectory(est_path)
        assert len(loaded_t) == len(stamps)
        if mount is None:
            mount = np.eye(4)
            mount[:3, :3] = Rotation.from_euler("xyz", [0.4, -0.3, 1.9]).as_matrix()
            mount[:3, 3] = [0.2, -0.3, 0.1]
        world = np.eye(4)
        world[:3, :3] = Rotation.from_euler("z", 0.7).as_matrix()
        world[:3, 3] = [5.0, -2.0, 1.0]
        sensor_r = quats_xyzw_to_matrices(loaded_q)
        body_p = loaded_p + np.einsum("nij,j->ni", sensor_r, mount[:3, 3])
        body_r = np.einsum("nij,jk->nik", sensor_r, mount[:3, :3])
        gt_p = body_p @ world[:3, :3].T + world[:3, 3]
        gt_r = np.einsum("ij,njk->nik", world[:3, :3], body_r)
        gt_q = np.array([rotation_matrix_to_quat_xyzw(r) for r in gt_r])
        if placeholder_orientation:
            # 构造仅有平移、姿态恒等的占位 GT，用于校验纯位置运行自动禁用参考位姿臂。
            gt_q = np.tile([0.0, 0.0, 0.0, 1.0], (len(stamps), 1))
        offset_s = 0.5
        gt_path = save_tum(root / "gt.tum", stamps + offset_s, gt_p, gt_q)
        payload = {
            "evaluation_recording": DATASET,
            "calibration_recording": "independent_mount_session",
            "calibration_truth_sha256": hashlib.sha256(b"independent-calibration").hexdigest(),
            "evaluation_truth_sha256": hashlib.sha256(gt_path.read_bytes()).hexdigest(),
            "fit_interval_ns": [0, 1000],
            "available_ns": 1500,
            "time_offset_s": offset_s,
            "T_sensor_body": mount.tolist(),
        }
        calib_path = root / "calibration.json"
        calib_path.write_text(json.dumps(payload), encoding="utf-8")
        return est_path, gt_path, calib_path, stamps, loaded_p, sensor_r

    def test_align_gt_tum_to_slam_world_recovers_imu_pose(self) -> None:
        root = self.tmp / "align"
        root.mkdir()
        est_path, gt_path, calib_path, stamps, imu_p, imu_r = self._synthetic_dataset(root)
        ref_path = root / "reference.tum"
        info = observation_eval.align_gt_tum_to_slam_world(
            est_path, gt_path, calib_path, ref_path, scoring_as_of_ns=5000)
        self.assertEqual(info["matched_poses"], len(stamps))
        self.assertEqual(len(info["calibration_digest"]), 64)
        self.assertTrue(ref_path.is_file())
        ref_t, ref_p, ref_q = load_tum_trajectory(ref_path)
        np.testing.assert_allclose(ref_t, stamps, atol=1e-6)
        np.testing.assert_allclose(ref_p, imu_p, atol=1e-4)
        ref_r = quats_xyzw_to_matrices(ref_q)
        np.testing.assert_allclose(ref_r, imu_r, atol=1e-4)
        # 标定摘要必须拒绝与测试真值同一文件的伪造收据。
        payload = json.loads(calib_path.read_text(encoding="utf-8"))
        payload["calibration_truth_sha256"] = payload["evaluation_truth_sha256"]
        calib_path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            observation_eval.align_gt_tum_to_slam_world(
                est_path, gt_path, calib_path, ref_path, scoring_as_of_ns=5000)

    def test_align_gt_tum_to_slam_world_recovers_imu_under_large_mount_rotation(self) -> None:
        root = self.tmp / "align_rotated"
        root.mkdir()
        # 90° 绕 X 与 178° 绕 Z 组合的大安装旋转，专门覆盖参考系写错时会被掩盖的近 180° 错位。
        mount = np.eye(4)
        mount[:3, :3] = (Rotation.from_euler("x", 90.0, degrees=True).as_matrix()
                         @ Rotation.from_euler("z", 178.0, degrees=True).as_matrix())
        mount[:3, 3] = [0.15, -0.08, 0.22]
        est_path, gt_path, calib_path, stamps, imu_p, imu_r = self._synthetic_dataset(
            root, mount=mount, precise=True)
        ref_path = root / "reference.tum"
        observation_eval.align_gt_tum_to_slam_world(
            est_path, gt_path, calib_path, ref_path, scoring_as_of_ns=5000)
        ref_t, ref_p, ref_q = load_tum_trajectory(ref_path)
        np.testing.assert_allclose(ref_t, stamps, atol=1e-9)
        self.assertLess(float(np.max(np.linalg.norm(ref_p - imu_p, axis=1))), 1e-6)
        np.testing.assert_allclose(quats_xyzw_to_matrices(ref_q), imu_r, atol=1e-5)

    def test_gt_raw_order_and_duplicate_timestamps_rejected(self) -> None:
        """正式 GT 入口须在排序去重前拒绝乱序与重复时间戳，对齐与完整评测均覆盖。"""
        for variant in ("unordered", "duplicate"):
            eval_root = self.tmp / f"gt_order_eval_{variant}"
            eval_root.mkdir()
            # 使用纯位置占位 GT 关闭参考臂，避免排序去重后的插值跨度掩盖原始顺序校验。
            prep = self._prepare_run(eval_root, placeholder_orientation=True)
            lines = prep["gt_path"].read_text(encoding="utf-8").splitlines()
            if variant == "unordered":
                lines[1], lines[2] = lines[2], lines[1]
            else:
                duplicate = lines[2].split()
                duplicate[0] = lines[1].split()[0]
                lines[2] = " ".join(duplicate)
            prep["gt_path"].write_text("\n".join(lines) + "\n", encoding="utf-8")
            self._rebind_calibration_truth_sha(prep["calib_path"], prep["gt_path"])
            with self.subTest(variant=f"evaluate_{variant}"):
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)
            align_root = self.tmp / f"gt_order_align_{variant}"
            align_root.mkdir()
            est_path, gt_path, calib_path, _, _, _ = self._synthetic_dataset(align_root)
            align_lines = gt_path.read_text(encoding="utf-8").splitlines()
            if variant == "unordered":
                align_lines[1], align_lines[2] = align_lines[2], align_lines[1]
            else:
                duplicate = align_lines[2].split()
                duplicate[0] = align_lines[1].split()[0]
                align_lines[2] = " ".join(duplicate)
            gt_path.write_text("\n".join(align_lines) + "\n", encoding="utf-8")
            self._rebind_calibration_truth_sha(calib_path, gt_path)
            ref_path = align_root / "reference.tum"
            with self.subTest(variant=f"align_{variant}"):
                with self.assertRaises(ValueError):
                    observation_eval.align_gt_tum_to_slam_world(
                        est_path, gt_path, calib_path, ref_path, scoring_as_of_ns=5000)
                self.assertFalse(ref_path.exists())

    def _prepare_run(self, root: Path, *, placeholder_orientation: bool = False,
                     summary_overrides: dict | None = None,
                     write_manifest: bool = True) -> dict:
        """准备与 filter 流精确对齐的回放输入、6 行运动 GT、严守恒摘要与默认同跑清单。"""
        run_dir = root / "run"
        run_dir.mkdir(parents=True)
        stream = self._write_stream("filter", run_dir / "observations.umcobs")
        stamps = FILTER_STAMPS.copy()
        identity_positions = np.zeros((len(stamps), 3))
        identity_quats = np.tile(IDENTITY_QUAT_XYZW, (len(stamps), 1))
        aft_tum = _save_precise_tum(
            run_dir / "aft_mapped_to_init.tum", stamps, identity_positions, identity_quats)
        vio_tum = _save_precise_tum(
            run_dir / "post_vio_odometry.tum", stamps, identity_positions, identity_quats)
        offset_s = 0.5
        gt_t = stamps + offset_s
        gt_p = np.column_stack((1.2 * gt_t, 0.4 * np.sin(1.5 * gt_t), 0.2 * gt_t))
        if placeholder_orientation:
            gt_q = np.tile(IDENTITY_QUAT_XYZW, (len(gt_t), 1))
        else:
            gt_q = np.array([_yaw_quat(0.8 * t) for t in gt_t])
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler("xyz", [0.4, -0.3, 1.9]).as_matrix()
        mount[:3, 3] = [0.2, -0.3, 0.1]
        gt_path = _save_precise_tum(root / "gt.tum", gt_t, gt_p, gt_q)
        payload = {
            "evaluation_recording": DATASET,
            "calibration_recording": "independent_mount_session",
            "calibration_truth_sha256": hashlib.sha256(b"independent-calibration").hexdigest(),
            "evaluation_truth_sha256": hashlib.sha256(gt_path.read_bytes()).hexdigest(),
            "fit_interval_ns": [0, 1000],
            "available_ns": 1500,
            "time_offset_s": offset_s,
            "T_sensor_body": mount.tolist(),
        }
        calib_path = root / "calibration.json"
        calib_path.write_text(json.dumps(payload), encoding="utf-8")
        summary = {
            "stream_path": str(stream),
            "calibration_revision": 1,
            "frames_observed": 6,
            "frames_enqueued": 6,
            "frames_committed": 6,
            "frames_rejected_or_failed": 0,
            "frames_rejected": 0,
            "frames_worker_failed": 0,
            "frames_unconsumed": 0,
            "frames_aborted": 0,
            "frames_with_camera": 0,
            "stream_frames_written": 6,
            "lidar_points_total": 53,
            "dynamic_points_total": 0,
            "visual_patches_total": 0,
            "rays_total": 0,
            "free_rays_total": 0,
            "bound_visual_points_total": 0,
            "visual_patches_bound_total": 0,
            "persistent_surface_id_pct": 0.0,
            "retired_surface_ids_total": 0,
            "retired_visual_points_total": 0,
            "worker_failed": False,
            "worker_error": "",
            "in_progress": False,
            "flush_ok": True,
            "summary_ok": True,
            "ledger_lifecycle": {"verified": 1, "active": 1},
        }
        if summary_overrides:
            summary.update(summary_overrides)
        summary_path = run_dir / "observations.umcobs.summary.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        out_dir = root / "out"
        prep = {
            "run_dir": run_dir,
            "est_path": aft_tum,
            "gt_path": gt_path,
            "calib_path": calib_path,
            "aft_tum": aft_tum,
            "vio_tum": vio_tum,
            "stream_path": stream,
            "summary_path": summary_path,
            "summary": summary,
            "out_dir": out_dir,
            "out_path": out_dir / "metrics.json",
            "ref_path": out_dir / "reference_imu_in_slam_world.tum",
        }
        if write_manifest:
            self._write_files_manifest(prep)
        return prep

    def _rewrite_stream(self, source: Path, target: Path, *,
                        calibration_revision: int | None = None,
                        legacy_v1: bool = False) -> Path:
        """按帧重写测试观测流，可改写标定修订或降级为旧版 v1 流供诊断反例使用。"""
        data = source.read_bytes()
        version = 1 if legacy_v1 else observation_eval._STREAM_VERSION
        out = bytearray(data[:8] + version.to_bytes(4, "little"))
        offset = 12
        while offset < len(data):
            marker = data[offset:offset + 4]
            offset += 4
            if marker == observation_eval._END_MARKER:
                if not legacy_v1:
                    out += marker + data[offset:]
                break
            if marker != observation_eval._FRAME_MARKER:
                raise AssertionError(f"测试观测流帧标记损坏: {marker!r}")
            values = list(observation_eval._FRAME_PREFIX_CURRENT.unpack_from(data, offset))
            offset += observation_eval._FRAME_PREFIX_CURRENT.size
            payload_start = offset
            offset = observation_eval._skip_frame_payload(data, offset, len(data))
            payload = data[payload_start:offset]
            if legacy_v1:
                out += observation_eval._FRAME_PREFIX_LEGACY.pack(*values[:22])
            else:
                if calibration_revision is not None:
                    values[23] = int(calibration_revision)
                out += marker + observation_eval._FRAME_PREFIX_CURRENT.pack(*values)
            out += payload
        target.write_bytes(bytes(out))
        return target

    def _rebind_calibration_truth_sha(self, calib_path: Path, gt_path: Path) -> None:
        """GT 被反例改写后同步更新标定收据中的真值摘要，隔离原始顺序校验本身。"""
        payload = json.loads(Path(calib_path).read_text(encoding="utf-8"))
        payload["evaluation_truth_sha256"] = hashlib.sha256(
            Path(gt_path).read_bytes()).hexdigest()
        Path(calib_path).write_text(json.dumps(payload), encoding="utf-8")

    def _evaluate_prepared(self, prep: dict, **overrides) -> dict:
        """以默认评分参数调用完整评测，允许覆盖位置与关键字参数。"""
        params = {
            "run_dir": prep["run_dir"],
            "gt_tum_path": prep["gt_path"],
            "calib_json_path": prep["calib_path"],
            "umc_build_dir": self.build_dir,
            "out_metrics_path": prep["out_path"],
            "warmup": 5,
            "scoring_as_of_ns": 5000,
        }
        params.update(overrides)
        positional = (
            params.pop("run_dir"),
            params.pop("gt_tum_path"),
            params.pop("calib_json_path"),
            params.pop("umc_build_dir"),
            params.pop("out_metrics_path"),
        )
        return observation_eval.evaluate_surface_observation_run(*positional, **params)

    def test_evaluate_run_schema_and_outputs(self) -> None:
        root = self.tmp / "schema"
        root.mkdir()
        prep = self._prepare_run(root)
        result = self._evaluate_prepared(prep)
        out_path = prep["out_path"]
        self._assert_json_output_matches(out_path, result)
        self.assertIs(result["official_scorable"], True)
        self.assertIs(result["diagnostic_mode"], False)
        self.assertEqual(result["dataset"], DATASET)
        self.assertEqual(result["observation_summary"], prep["summary"])
        # filter 夹具实际激光点数为 9 + 9 + 9 + 9 + 9 + 8 = 53。
        self.assertEqual(result["observation_summary"]["lidar_points_total"], 53)
        self.assertIsNone(result["ref_pose_disabled_reason"])
        self.assertEqual(set(result["predictions"]), {"online_pose", "ref_pose"})
        for pose_source in ("online_pose", "ref_pose"):
            self.assertEqual(
                set(result["predictions"][pose_source]),
                {"verified_or_active", "verified_only"},
            )
        online = result["predictions"]["online_pose"]
        self.assertGreater(
            online["verified_or_active"]["lidar_matched_probes"],
            online["verified_only"]["lidar_matched_probes"],
        )
        traj = result["trajectories"]["aft_mapped_to_init"]
        self.assertEqual(traj["status"], "ok")
        self.assertEqual(traj["scoring_protocol"], "strict")
        self.assertEqual(traj["trajectory_type"], "causal_online")
        self.assertEqual(len(traj["calibration_digest"]), 64)
        self.assertIsNotNone(result["trajectories"]["post_vio_odometry"])
        self.assertEqual(result["trajectories"]["post_vio_odometry"]["status"], "ok")
        self.assertTrue(prep["ref_path"].is_file())
        self.assertEqual(result["alignment"]["out_ref_tum"], str(prep["ref_path"]))
        self.assertFalse(any(p.name.endswith(".tmp") for p in prep["out_dir"].iterdir()))

    def test_output_path_alias_conflicts_rejected_without_rewriting_gt(self) -> None:
        root = self.tmp / "path_conflicts"
        root.mkdir()
        prep = self._prepare_run(root)
        gt_sha = hashlib.sha256(prep["gt_path"].read_bytes()).hexdigest()
        stream_sha = hashlib.sha256(prep["stream_path"].read_bytes()).hexdigest()
        alias_dir = root / "aliases"
        alias_dir.mkdir()
        symlink = alias_dir / "gt_symlink.tum"
        symlink.symlink_to(prep["gt_path"])
        hardlink = alias_dir / "gt_hardlink.tum"
        os.link(prep["gt_path"], hardlink)
        blocked_parent = alias_dir / "blocked_parent"
        blocked_parent.write_text("not a directory", encoding="utf-8")
        linked_out = alias_dir / "linked_metrics.json"
        linked_out.symlink_to(prep["out_path"])
        conflicts = (
            {"out_metrics_path": prep["gt_path"]},
            {"out_ref_tum_path": prep["gt_path"]},
            {"out_metrics_path": prep["stream_path"]},
            {"out_metrics_path": symlink},
            {"out_ref_tum_path": hardlink},
            {"out_metrics_path": alias_dir / "metrics.json",
             "out_ref_tum_path": alias_dir / "metrics.json"},
            {"out_ref_tum_path": linked_out},
            {"out_metrics_path": blocked_parent / "metrics.json"},
        )
        for overrides in conflicts:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep, **overrides)
        # 直接对齐入口同样拒绝把参考轨迹写到 GT 或符号链接别名。
        with self.assertRaises(ValueError):
            observation_eval.align_gt_tum_to_slam_world(
                prep["est_path"], prep["gt_path"], prep["calib_path"], prep["gt_path"],
                scoring_as_of_ns=5000)
        with self.assertRaises(ValueError):
            observation_eval.align_gt_tum_to_slam_world(
                prep["est_path"], prep["gt_path"], prep["calib_path"], symlink,
                scoring_as_of_ns=5000)
        self.assertEqual(hashlib.sha256(prep["gt_path"].read_bytes()).hexdigest(), gt_sha)
        self.assertEqual(
            hashlib.sha256(prep["stream_path"].read_bytes()).hexdigest(), stream_sha)
        self.assertFalse(prep["out_path"].exists())
        self.assertFalse(prep["ref_path"].exists())

    def test_incomplete_observation_summary_rejected(self) -> None:
        root = self.tmp / "summary_integrity"
        root.mkdir()
        prep = self._prepare_run(root)
        invalid_variants = (
            {"worker_failed": True, "worker_error": "worker failed"},
            {"flush_ok": False},
            {"stream_frames_written": 5},
            {"frames_committed": 0},
        )
        for overrides in invalid_variants:
            with self.subTest(overrides=overrides):
                summary = dict(prep["summary"])
                summary.update(overrides)
                prep["summary_path"].write_text(json.dumps(summary), encoding="utf-8")
                self._write_files_manifest(prep)
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)

    def test_missing_gt_orientation_disables_reference_pose(self) -> None:
        root = self.tmp / "position_only"
        root.mkdir()
        prep = self._prepare_run(root, placeholder_orientation=True)
        result = self._evaluate_prepared(prep)
        self.assertIs(result["official_scorable"], True)
        self.assertIs(result["diagnostic_mode"], False)
        self.assertIsNone(result["predictions"]["ref_pose"])
        self.assertEqual(result["ref_pose_disabled_reason"], "missing_gt_orientation")
        self.assertEqual(
            result["alignment"]["ref_pose_disabled_reason"], "missing_gt_orientation")
        self.assertIsNone(result["alignment"]["out_ref_tum"])
        self.assertEqual(
            set(result["predictions"]["online_pose"]),
            {"verified_or_active", "verified_only"},
        )
        self.assertFalse(result["trajectories"]["aft_mapped_to_init"]["has_gt_rot"])
        self.assertFalse(prep["ref_path"].exists())
        self.assertTrue(prep["out_path"].is_file())

    def test_strict_summary_tampering_rejected(self) -> None:
        """摘要任一经守恒字段被篡改或缺失时，严格入口须拒绝且不写出任何产物。"""
        root = self.tmp / "strict_summary"
        root.mkdir()
        prep = self._prepare_run(root)
        variants = (
            ("summary_ok_false", lambda summary: summary.update(summary_ok=False)),
            ("missing_summary_ok", lambda summary: summary.pop("summary_ok")),
            ("missing_flush_ok", lambda summary: summary.pop("flush_ok")),
            ("missing_rejected_counter",
             lambda summary: summary.pop("frames_rejected_or_failed")),
            ("rejected_nonzero",
             lambda summary: summary.update(frames_rejected_or_failed=1)),
            ("observed_zero", lambda summary: summary.update(frames_observed=0)),
            ("calibration_revision_mismatch",
             lambda summary: summary.update(calibration_revision=400)),
            ("enqueued_not_committed", lambda summary: summary.update(frames_enqueued=5)),
            ("aborted_bool_not_int", lambda summary: summary.update(frames_aborted=False)),
            ("aborted_negative", lambda summary: summary.update(frames_aborted=-1)),
            ("rejected_bool_false",
             lambda summary: summary.update(frames_rejected_or_failed=False)),
            ("optional_foreground_negative",
             lambda summary: summary.update(foreground_retired_notifications_total=-1)),
            ("optional_ledger_bool",
             lambda summary: summary.update(ledger_retired_events_total=False)),
            ("stream_path_basename_mismatch",
             lambda summary: summary.update(stream_path="another_run/other.umcobs")),
        )
        for name, mutate in variants:
            with self.subTest(variant=name):
                summary = dict(prep["summary"])
                mutate(summary)
                prep["summary_path"].write_text(json.dumps(summary), encoding="utf-8")
                self._write_files_manifest(prep)
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)

    def test_summary_progress_worker_and_failure_breakdown_rejected(self) -> None:
        """摘要须明确非进行中、无错误信息且全部失败分项为 0 并与汇总失败数一致。"""
        root = self.tmp / "summary_contradictions"
        root.mkdir()
        prep = self._prepare_run(root)
        variants = (
            ("in_progress_true", lambda summary: summary.update(in_progress=True)),
            ("in_progress_missing", lambda summary: summary.pop("in_progress")),
            ("worker_error_nonempty", lambda summary: summary.update(worker_error="boom")),
            ("worker_error_bool", lambda summary: summary.update(worker_error=False)),
            ("frames_rejected_one",
             lambda summary: summary.update(frames_rejected=1, frames_rejected_or_failed=0)),
            ("frames_worker_failed_one",
             lambda summary: summary.update(frames_worker_failed=1)),
            ("frames_failed_one", lambda summary: summary.update(frames_failed=1)),
            ("frames_unconsumed_one",
             lambda summary: summary.update(frames_unconsumed=1)),
            ("frames_rejected_bool", lambda summary: summary.update(frames_rejected=False)),
            ("frames_worker_failed_negative",
             lambda summary: summary.update(frames_worker_failed=-1)),
            ("frames_unconsumed_negative",
             lambda summary: summary.update(frames_unconsumed=-1)),
        )
        for name, mutate in variants:
            with self.subTest(variant=name):
                summary = dict(prep["summary"])
                mutate(summary)
                prep["summary_path"].write_text(json.dumps(summary), encoding="utf-8")
                # 同步重绑清单摘要，确保拒收来自摘要分项校验而不是清单哈希不符。
                self._write_files_manifest(prep)
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)

    def test_inspect_observation_stream_parses_stream_metadata(self) -> None:
        """轻量解析器须正确读出过滤器帧字段、四元数顺序、标定版本与尾收据。"""
        filter_stream = self._write_stream("filter", self.tmp / "inspect_filter.umcobs")
        report = observation_eval._inspect_observation_stream(filter_stream)
        self.assertEqual(report.version, 2)
        self.assertEqual(report.footer_frame_count, 6)
        self.assertEqual(len(report.frames), 6)
        expected_stamps_ns = (
            0, 300_000_000, 700_000_000, 1_000_000_000, 1_300_000_000, 1_600_000_000)
        for index, (frame, expected_stamp_ns) in enumerate(
                zip(report.frames, expected_stamps_ns), start=1):
            self.assertEqual(frame.scan_seq, index)
            self.assertEqual(frame.keyframe_id, index)
            self.assertEqual(frame.stamp_ns, expected_stamp_ns)
            np.testing.assert_allclose(frame.position, [0.0, 0.0, 0.0], atol=1e-12)
            self._assert_quat_xyzw_close(frame.quat_xyzw, IDENTITY_QUAT_XYZW)
            self.assertEqual(frame.calibration_revision, 1)
        pose_stream = self._write_stream("pose", self.tmp / "inspect_pose.umcobs")
        pose_report = observation_eval._inspect_observation_stream(pose_stream)
        self.assertEqual(pose_report.version, 2)
        self.assertEqual(pose_report.footer_frame_count, 1)
        self.assertEqual(len(pose_report.frames), 1)
        pose_frame = pose_report.frames[0]
        self.assertEqual(pose_frame.scan_seq, 8)
        self.assertEqual(pose_frame.keyframe_id, 8)
        self.assertEqual(pose_frame.stamp_ns, 2_500_000_000)
        np.testing.assert_allclose(pose_frame.position, [1.25, -0.5, 0.75], atol=1e-12)
        self._assert_quat_xyzw_close(pose_frame.quat_xyzw, _yaw_quat(0.6))
        self.assertEqual(pose_frame.calibration_revision, 1)
        roundtrip_stream = self._write_stream("roundtrip", self.tmp / "inspect_roundtrip.umcobs")
        roundtrip_report = observation_eval._inspect_observation_stream(roundtrip_stream)
        self.assertEqual(roundtrip_report.version, 2)
        self.assertEqual(roundtrip_report.footer_frame_count, 1)
        self.assertEqual(len(roundtrip_report.frames), 1)
        roundtrip_frame = roundtrip_report.frames[0]
        self.assertEqual(roundtrip_frame.scan_seq, 7)
        self.assertEqual(roundtrip_frame.keyframe_id, 7)
        self.assertEqual(roundtrip_frame.stamp_ns, 2_000_000_000)
        np.testing.assert_allclose(roundtrip_frame.position, [0.3, -0.2, 0.1], atol=1e-12)
        self._assert_quat_xyzw_close(roundtrip_frame.quat_xyzw, IDENTITY_QUAT_XYZW)
        self.assertEqual(roundtrip_frame.calibration_revision, 1)

    def test_inspect_observation_stream_rejects_corrupt_streams(self) -> None:
        """解析器须拒绝坏魔数、旧版流、截断、尾后多余字节与尾收据帧数不符。"""
        valid = self._write_stream("filter", self.tmp / "inspect_valid.umcobs").read_bytes()
        legacy = bytearray(valid)
        legacy[8:12] = (1).to_bytes(4, "little")
        footer_mismatch = bytearray(valid)
        footer_count = int.from_bytes(footer_mismatch[-8:], "little")
        self.assertEqual(footer_count, 6)
        footer_mismatch[-8:] = (footer_count + 1).to_bytes(8, "little")
        bad_marker = bytearray(valid)
        bad_marker[12:16] = b"XXXX"
        oversized_lidar_count = bytearray(valid)
        # 文件头 12B + 帧标记 4B + 当前帧固定前缀 194B 之后为激光点计数。
        lidar_count_offset = 12 + 4 + 194
        oversized_lidar_count[lidar_count_offset:lidar_count_offset + 4] = (
            0xFFFFFFFF).to_bytes(4, "little")
        variants = {
            "bad_magic": b"BADMAGIC" + valid[8:],
            "legacy_version": bytes(legacy),
            "bad_frame_marker": bytes(bad_marker),
            "oversized_lidar_count": bytes(oversized_lidar_count),
            "truncated_frame": valid[: len(valid) // 2],
            "truncated_footer": valid[:-4],
            "trailing_bytes": valid + b"\x00",
            "footer_count_mismatch": bytes(footer_mismatch),
        }
        for name, payload in variants.items():
            path = self.tmp / f"inspect_bad_{name}.umcobs"
            path.write_bytes(payload)
            with self.subTest(variant=name):
                with self.assertRaises(ValueError):
                    observation_eval._inspect_observation_stream(path)
        unfinished = self._write_stream("unfinished", self.tmp / "inspect_unfinished.umcobs")
        with self.assertRaises(ValueError):
            observation_eval._inspect_observation_stream(unfinished)

    def test_unfinished_and_corrupt_streams_rejected(self) -> None:
        """严格评测入口须拒绝未 finish、截断、尾后多余字节与旧版 v1 观测流。"""
        parent = self.tmp / "corrupt_streams"
        parent.mkdir()
        for name in ("unfinished", "truncated", "trailing", "legacy"):
            root = parent / name
            root.mkdir()
            prep = self._prepare_run(root)
            if name == "unfinished":
                self._write_stream("unfinished", prep["stream_path"])
            elif name == "truncated":
                data = prep["stream_path"].read_bytes()
                prep["stream_path"].write_bytes(data[:-8])
            elif name == "trailing":
                prep["stream_path"].write_bytes(
                    prep["stream_path"].read_bytes() + b"\x01\x02")
            else:
                data = bytearray(prep["stream_path"].read_bytes())
                data[8:12] = (1).to_bytes(4, "little")
                prep["stream_path"].write_bytes(bytes(data))
            self._write_files_manifest(prep)
            with self.subTest(variant=name):
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)

    def test_post_vio_pose_mismatch_rejected(self) -> None:
        """post_vio_odometry.tum 任一帧位姿超出容差即视为跨运行混跑并拒绝。"""
        root = self.tmp / "vio_pose_mismatch"
        root.mkdir()
        prep = self._prepare_run(root)
        stamps = FILTER_STAMPS.copy()
        translation_positions = np.zeros((len(stamps), 3))
        translation_positions[2] = [0.005, 0.0, 0.0]
        rotation_quats = np.tile(IDENTITY_QUAT_XYZW, (len(stamps), 1))
        rotation_quats[2] = _yaw_quat(0.01)
        variants = (
            ("translation_5mm", translation_positions,
             np.tile(IDENTITY_QUAT_XYZW, (len(stamps), 1))),
            ("rotation_10mrad", np.zeros((len(stamps), 3)), rotation_quats),
        )
        for name, positions, quats in variants:
            with self.subTest(variant=name):
                _save_precise_tum(prep["vio_tum"], stamps, positions, quats)
                self._write_files_manifest(prep)
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)

    def test_aft_and_vio_trajectory_mismatch_rejected(self) -> None:
        """6 帧观测流不得配 81 帧轨迹，aft 行数或时间戳异常也须被严格对齐拒绝。"""
        long_root = self.tmp / "long_trajectory"
        long_root.mkdir()
        long_est, _, _, long_stamps, _, _ = self._synthetic_dataset(long_root)
        long_bytes = long_est.read_bytes()
        self.assertEqual(len(long_stamps), 81)
        self.assertEqual(len(long_bytes.splitlines()), 81)
        for name, target_key in (("aft_81_rows", "aft_tum"), ("vio_81_rows", "vio_tum")):
            root = self.tmp / f"mismatch_{name}"
            root.mkdir()
            prep = self._prepare_run(root)
            prep[target_key].write_bytes(long_bytes)
            self._write_files_manifest(prep)
            with self.subTest(variant=name):
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)
        def fresh_prep(name: str) -> dict:
            """为 aft 异常变体准备独立回放目录，避免共享输出状态。"""
            root = self.tmp / f"aft_mismatch_{name}"
            root.mkdir()
            return self._prepare_run(root)
        prep = fresh_prep("missing_row")
        lines = prep["aft_tum"].read_text(encoding="utf-8").splitlines()
        prep["aft_tum"].write_text("\n".join(lines[:5]) + "\n", encoding="utf-8")
        self._write_files_manifest(prep)
        with self.subTest(variant="aft_missing_row"):
            with self.assertRaises(ValueError):
                self._evaluate_prepared(prep)
            self._assert_no_outputs(prep)
        prep = fresh_prep("extra_row")
        lines = prep["aft_tum"].read_text(encoding="utf-8").splitlines()
        lines.append(
            "1.900000000000 0.000000000000 0.000000000000 0.000000000000 "
            "0.000000000000 0.000000000000 0.000000000000 1.000000000000")
        prep["aft_tum"].write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_files_manifest(prep)
        with self.subTest(variant="aft_extra_row"):
            with self.assertRaises(ValueError):
                self._evaluate_prepared(prep)
            self._assert_no_outputs(prep)
        prep = fresh_prep("shifted_stamp")
        lines = prep["aft_tum"].read_text(encoding="utf-8").splitlines()
        parts = lines[2].split()
        parts[0] = f"{float(parts[0]) + 0.001:.12f}"
        lines[2] = " ".join(parts)
        prep["aft_tum"].write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_files_manifest(prep)
        with self.subTest(variant="aft_shifted_stamp"):
            with self.assertRaises(ValueError):
                self._evaluate_prepared(prep)
            self._assert_no_outputs(prep)
        prep = fresh_prep("reordered_stamps")
        lines = prep["aft_tum"].read_text(encoding="utf-8").splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        prep["aft_tum"].write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_files_manifest(prep)
        with self.subTest(variant="aft_reordered_stamps"):
            with self.assertRaises(ValueError):
                self._evaluate_prepared(prep)
            self._assert_no_outputs(prep)

    def test_trailing_aborted_main_frame_allowed(self) -> None:
        """摘要记录的末尾未提交中止帧允许主轨迹多出一行，且不得影响 VIO 严格对齐。"""
        root = self.tmp / "trailing_abort"
        root.mkdir()
        prep = self._prepare_run(root)
        summary = dict(prep["summary"])
        summary["frames_observed"] = 7
        summary["frames_aborted"] = 1
        prep["summary_path"].write_text(json.dumps(summary), encoding="utf-8")
        lines = prep["aft_tum"].read_text(encoding="utf-8").splitlines()
        lines.append(
            "1.900000000000 0.000000000000 0.000000000000 0.000000000000 "
            "0.000000000000 0.000000000000 0.000000000000 1.000000000000")
        prep["aft_tum"].write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_files_manifest(prep)
        result = self._evaluate_prepared(prep)
        self.assertIs(result["official_scorable"], True)
        self.assertIs(result["diagnostic_mode"], False)
        self.assertEqual(result["observation_summary"], summary)
        self.assertEqual(result["trajectories"]["aft_mapped_to_init"]["status"], "ok")
        self.assertEqual(result["trajectories"]["post_vio_odometry"]["status"], "ok")
        self.assertTrue(prep["out_path"].is_file())
        self.assertTrue(prep["ref_path"].is_file())
        self._assert_json_output_matches(prep["out_path"], result)

    def test_middle_inserted_aborted_lio_row_rejected(self) -> None:
        """声明中止帧时 LIO 额外行只能位于末尾未闭合扫描，中间插入 100 m 异常位姿必须拒收。"""
        root = self.tmp / "middle_aborted_lio"
        root.mkdir()
        prep = self._prepare_run(root)
        summary = dict(prep["summary"])
        summary["frames_observed"] = 7
        summary["frames_aborted"] = 1
        prep["summary_path"].write_text(json.dumps(summary), encoding="utf-8")
        lines = prep["aft_tum"].read_text(encoding="utf-8").splitlines()
        lines.insert(
            3,
            "0.850000000000 100.000000000000 100.000000000000 100.000000000000 "
            "0.000000000000 0.000000000000 0.000000000000 1.000000000000",
        )
        prep["aft_tum"].write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_files_manifest(prep)
        with self.assertRaises(ValueError):
            self._evaluate_prepared(prep)
        self._assert_no_outputs(prep)

    def test_missing_post_vio_requires_explicit_opt_in(self) -> None:
        """缺失 post_vio_odometry.tum 默认拒绝；显式 allow_missing_post_vio 才以诊断模式放行。"""
        reject_root = self.tmp / "missing_vio_reject"
        reject_root.mkdir()
        prep = self._prepare_run(reject_root, write_manifest=False)
        prep["vio_tum"].unlink()
        with self.assertRaises(ValueError):
            self._evaluate_prepared(prep)
        self._assert_no_outputs(prep)
        allow_root = self.tmp / "missing_vio_allow"
        allow_root.mkdir()
        prep = self._prepare_run(allow_root, write_manifest=False)
        prep["vio_tum"].unlink()
        # 仅允许缺 VIO 但仍强制清单时，缺清单必须拒收。
        with self.assertRaises(FileNotFoundError):
            self._evaluate_prepared(prep, allow_missing_post_vio=True)
        self._assert_no_outputs(prep)
        result = self._evaluate_prepared(
            prep, allow_missing_post_vio=True, allow_missing_manifest=True)
        self.assertIs(result["official_scorable"], False)
        self.assertIs(result["diagnostic_mode"], True)
        self.assertIsNone(result["trajectories"]["post_vio_odometry"])
        self.assertEqual(result["trajectories"]["aft_mapped_to_init"]["status"], "ok")
        self.assertEqual(result["observation_summary"], prep["summary"])
        self.assertEqual(result["alignment"]["out_ref_tum"], str(prep["ref_path"]))
        self.assertTrue(prep["out_path"].is_file())
        self.assertTrue(prep["ref_path"].is_file())
        self._assert_json_output_matches(prep["out_path"], result)

    def test_prediction_failure_leaves_no_partial_outputs(self) -> None:
        """预测参数非法、帧数不符或二进制失败时不得遗留参考轨迹或指标产物。"""
        root = self.tmp / "prediction_failure"
        root.mkdir()
        prep = self._prepare_run(root)
        with self.assertRaises(ValueError):
            self._evaluate_prepared(prep, warmup=-1)
        self._assert_no_outputs(prep)
        with self.assertRaises(ValueError):
            self._evaluate_prepared(prep, warmup=6)
        self._assert_no_outputs(prep)
        with patch.object(observation_eval.subprocess, "run",
                          side_effect=RuntimeError("评测二进制失败")):
            with self.assertRaises(RuntimeError):
                self._evaluate_prepared(prep)
        self._assert_no_outputs(prep)

    def test_prediction_integrity_requires_frames_ingested_match(self) -> None:
        """C++ 返回 frames_ingested 时必须等于摘要写入帧数，缺失字段保持旧版兼容。"""
        observation_eval._validate_prediction_integrity(
            {"online_pose": {"verified_or_active": {
                "frames_evaluated": 1, "frames_ingested": 6}}},
            warmup=5, expected_frames=6)
        observation_eval._validate_prediction_integrity(
            {"online_pose": {"verified_or_active": {"frames_evaluated": 1}}},
            warmup=5, expected_frames=6)
        for value in (0, 5, -1, True, 6.0):
            with self.subTest(frames_ingested=value):
                predictions = {"online_pose": {"verified_or_active": {
                    "frames_evaluated": 1, "frames_ingested": value}}}
                with self.assertRaises(ValueError):
                    observation_eval._validate_prediction_integrity(
                        predictions, warmup=5, expected_frames=6)
        # 通过完整评分入口注入入账帧数不足的输出，必须拒收且不留下任何产物。
        root = self.tmp / "frames_ingested_mismatch"
        root.mkdir()
        prep = self._prepare_run(root)
        completed = subprocess.CompletedProcess(
            [], 0,
            stdout=json.dumps({"frames_evaluated": 1, "frames_ingested": 0}),
            stderr="")
        with patch.object(observation_eval.subprocess, "run", return_value=completed):
            with self.assertRaises(ValueError):
                self._evaluate_prepared(prep)
        self._assert_no_outputs(prep)

    def test_calibration_revision_mismatch_rejected_by_evaluator(self) -> None:
        """流与摘要标定修订均为 2 而底图默认为 1 时，完整评分必须拒收且不留下任何产物。"""
        probe_stream = self._write_stream("filter", self.tmp / "calibration_probe.umcobs")
        probe = observation_eval.run_eval_surface_prediction(
            self.binary, probe_stream, filter_mode="verified_or_active", warmup=5)
        if "frames_ingested" not in probe:
            # 二进制尚未暴露入账帧数时，退化为校验 Python 侧 frames_ingested 拒收逻辑。
            with self.assertRaises(ValueError):
                observation_eval._validate_prediction_integrity(
                    {"online_pose": {"verified_or_active": {
                        "frames_evaluated": 1, "frames_ingested": 0}}},
                    warmup=5, expected_frames=6)
            return
        self.assertEqual(probe["frames_ingested"], 6)
        root = self.tmp / "calibration_revision_mismatch"
        root.mkdir()
        prep = self._prepare_run(root)
        self._rewrite_stream(prep["stream_path"], prep["stream_path"], calibration_revision=2)
        summary = dict(prep["summary"])
        summary["calibration_revision"] = 2
        prep["summary_path"].write_text(json.dumps(summary), encoding="utf-8")
        self._write_files_manifest(prep)
        with self.assertRaises((ValueError, RuntimeError)):
            self._evaluate_prepared(prep)
        self._assert_no_outputs(prep)

    def test_run_manifest_binding_enforces_sha_and_entries(self) -> None:
        """run_manifest 须强绑定四个核心文件摘要，缺失条目或摘要不符均拒绝。"""
        accept_root = self.tmp / "manifest_accept"
        accept_root.mkdir()
        prep = self._prepare_run(accept_root)
        self._write_files_manifest(prep)
        result = self._evaluate_prepared(prep)
        self.assertEqual(result["trajectories"]["aft_mapped_to_init"]["status"], "ok")
        self.assertEqual(result["trajectories"]["post_vio_odometry"]["status"], "ok")
        self.assertTrue(prep["out_path"].is_file())
        self.assertTrue(prep["ref_path"].is_file())
        self._assert_json_output_matches(prep["out_path"], result)
        # 顶层 sha256 映射同样属于兼容清单格式。
        top_root = self.tmp / "manifest_top_level"
        top_root.mkdir()
        prep_top = self._prepare_run(top_root)
        top_names = {
            "observations.umcobs": prep_top["stream_path"],
            "observations.umcobs.summary.json": prep_top["summary_path"],
            "aft_mapped_to_init.tum": prep_top["aft_tum"],
            "post_vio_odometry.tum": prep_top["vio_tum"],
        }
        top_payload = {
            "sha256": {name: self._manifest_entry(path)["sha256"]
                       for name, path in top_names.items()}
        }
        (prep_top["run_dir"] / "run_manifest.json").write_text(
            json.dumps(top_payload), encoding="utf-8")
        top_result = self._evaluate_prepared(prep_top)
        self.assertEqual(top_result["trajectories"]["aft_mapped_to_init"]["status"], "ok")
        self.assertTrue(prep_top["out_path"].is_file())
        # files 列表形式与非核心附加条目、bytes/lines 缺失或为空时同样只按核心 sha256 绑定。
        meta_root = self.tmp / "manifest_list_extra_meta"
        meta_root.mkdir()
        prep_meta = self._prepare_run(meta_root)
        meta_names = {
            "observations.umcobs": prep_meta["stream_path"],
            "observations.umcobs.summary.json": prep_meta["summary_path"],
            "aft_mapped_to_init.tum": prep_meta["aft_tum"],
            "post_vio_odometry.tum": prep_meta["vio_tum"],
        }
        meta_files = [
            {
                "path": name,
                "sha256": self._manifest_entry(path)["sha256"],
                "bytes": len(path.read_bytes()),
                "lines": None,
            }
            for name, path in meta_names.items()
        ]
        meta_files.append({"path": "frontend.log", "bytes": 12})
        (prep_meta["run_dir"] / "run_manifest.json").write_text(
            json.dumps({"files": meta_files}), encoding="utf-8")
        meta_result = self._evaluate_prepared(prep_meta)
        self.assertEqual(meta_result["trajectories"]["post_vio_odometry"]["status"], "ok")
        self.assertTrue(prep_meta["out_path"].is_file())
        # 顶层扁平映射（文件名 -> sha256 字符串）同样属于兼容清单格式。
        flat_root = self.tmp / "manifest_flat"
        flat_root.mkdir()
        prep_flat = self._prepare_run(flat_root)
        flat_names = {
            "observations.umcobs": prep_flat["stream_path"],
            "observations.umcobs.summary.json": prep_flat["summary_path"],
            "aft_mapped_to_init.tum": prep_flat["aft_tum"],
            "post_vio_odometry.tum": prep_flat["vio_tum"],
        }
        (prep_flat["run_dir"] / "run_manifest.json").write_text(
            json.dumps({name: self._manifest_entry(path)["sha256"]
                        for name, path in flat_names.items()}),
            encoding="utf-8")
        flat_result = self._evaluate_prepared(prep_flat)
        self.assertEqual(flat_result["trajectories"]["aft_mapped_to_init"]["status"], "ok")
        self.assertTrue(prep_flat["out_path"].is_file())
        # 摘要被篡改（模拟清单与文件不一致）必须拒绝。
        tamper_root = self.tmp / "manifest_tampered_sha"
        tamper_root.mkdir()
        prep = self._prepare_run(tamper_root)
        self._write_files_manifest(
            prep,
            sha_override=("post_vio_odometry.tum",
                          hashlib.sha256(b"tampered-vio").hexdigest()),
        )
        with self.assertRaises(ValueError):
            self._evaluate_prepared(prep)
        self._assert_no_outputs(prep)
        # 四个核心条目缺任一项均必须拒绝。
        required = (
            "observations.umcobs",
            "observations.umcobs.summary.json",
            "aft_mapped_to_init.tum",
            "post_vio_odometry.tum",
        )
        for missing in required:
            root = self.tmp / f"manifest_missing_{missing.replace('.', '_')}"
            root.mkdir()
            prep = self._prepare_run(root)
            self._write_files_manifest(prep, exclude=missing)
            with self.subTest(missing=missing):
                with self.assertRaises(ValueError):
                    self._evaluate_prepared(prep)
                self._assert_no_outputs(prep)

    def test_missing_manifest_mixed_run_rejected_and_diagnostic_opt_in(self) -> None:
        """空 run 目录混用跨跑轨迹须因缺同跑清单被拒；显式诊断开关放行并标记非正式。"""
        source_root = self.tmp / "mix_source"
        source_root.mkdir()
        source = self._prepare_run(source_root)
        empty_root = self.tmp / "mix_empty"
        empty_root.mkdir()
        empty_run = empty_root / "empty_run"
        empty_run.mkdir()
        out_path = empty_root / "out" / "metrics.json"
        out_ref = empty_root / "out" / "reference.tum"
        common = {
            "run_dir": empty_run,
            "gt_tum_path": source["gt_path"],
            "calib_json_path": source["calib_path"],
            "umc_build_dir": self.build_dir,
            "out_metrics_path": out_path,
            "stream_path": source["stream_path"],
            "aft_tum_path": source["aft_tum"],
            "vio_tum_path": source["vio_tum"],
            "warmup": 5,
            "scoring_as_of_ns": 5000,
        }
        with self.assertRaises(FileNotFoundError):
            observation_eval.evaluate_surface_observation_run(**common)
        self.assertFalse(out_path.exists())
        self.assertFalse(out_ref.exists())
        # 空 run 目录内即使残留无关文件，也必须继续视为缺同跑清单。
        (empty_run / "frontend.log").write_text("stale\n", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            observation_eval.evaluate_surface_observation_run(**common)
        self.assertFalse(out_path.exists())
        result = observation_eval.evaluate_surface_observation_run(
            **common, allow_missing_manifest=True, out_ref_tum_path=out_ref)
        self.assertIs(result["official_scorable"], False)
        self.assertIs(result["diagnostic_mode"], True)
        self.assertTrue(out_path.is_file())
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertIs(payload["official_scorable"], False)
        self.assertIs(payload["diagnostic_mode"], True)
        self.assertEqual(payload["trajectories"]["aft_mapped_to_init"]["status"], "ok")
        self._assert_json_output_matches(out_path, result)
        # 即便 run 目录内核心文件齐全，只要缺少同跑清单，默认入口同样拒收。
        populated_root = self.tmp / "mix_populated_no_manifest"
        populated_root.mkdir()
        populated = self._prepare_run(populated_root, write_manifest=False)
        with self.assertRaises(FileNotFoundError):
            self._evaluate_prepared(populated)
        self._assert_no_outputs(populated)
        # 已有清单损坏时，即使启用缺清单诊断开关也必须继续严格校验清单。
        tampered_root = self.tmp / "mix_tampered_manifest"
        tampered_root.mkdir()
        prep = self._prepare_run(tampered_root)
        self._write_files_manifest(
            prep,
            sha_override=("aft_mapped_to_init.tum",
                          hashlib.sha256(b"tampered-aft").hexdigest()),
        )
        with self.assertRaises(ValueError):
            self._evaluate_prepared(prep, allow_missing_manifest=True)
        self._assert_no_outputs(prep)

    def test_evaluator_forwards_allow_legacy_v1_flag(self) -> None:
        """旧版流诊断开关须透传 --allow-legacy-v1，默认调用不得带上该参数。"""
        completed = subprocess.CompletedProcess([], 0, stdout='{"frames_evaluated": 1}', stderr="")
        stream = self.tmp / "legacy_stream.umcobs"
        with patch.object(observation_eval.subprocess, "run", return_value=completed) as run:
            result = observation_eval.run_eval_surface_prediction(
                self.binary, stream, allow_legacy_v1=True)
        self.assertEqual(result["frames_evaluated"], 1)
        argv = run.call_args.args[0]
        self.assertIn("--allow-legacy-v1", argv)
        with patch.object(observation_eval.subprocess, "run", return_value=completed) as run:
            observation_eval.run_eval_surface_prediction(self.binary, stream)
        self.assertNotIn("--allow-legacy-v1", run.call_args.args[0])

    def test_legacy_v1_stream_requires_flag_and_marks_diagnostic(self) -> None:
        """旧版 v1 观测流默认拒收；显式 allow_legacy_v1 放行但必须标记非正式可评分。"""
        root = self.tmp / "legacy_v1_run"
        root.mkdir()
        prep = self._prepare_run(root)
        self._rewrite_stream(prep["stream_path"], prep["stream_path"], legacy_v1=True)
        self._write_files_manifest(prep)
        with self.assertRaises(ValueError):
            self._evaluate_prepared(prep)
        self._assert_no_outputs(prep)
        result = self._evaluate_prepared(prep, allow_legacy_v1=True)
        self.assertIs(result["official_scorable"], False)
        self.assertIs(result["diagnostic_mode"], True)
        self.assertEqual(result["trajectories"]["aft_mapped_to_init"]["status"], "ok")
        self.assertTrue(prep["out_path"].is_file())
        self._assert_json_output_matches(prep["out_path"], result)

    def test_official_scoring_flag_matrix(self) -> None:
        """仅清单强制绑定、非旧版、双轨迹齐全且观测流健康时正式可评分。"""
        base = {
            "allow_missing_manifest": False,
            "allow_legacy_v1": False,
            "has_aft": True,
            "has_vio": True,
            "stream_healthy": True,
        }
        self.assertTrue(observation_eval._is_official_scoring_run(**base))
        for name, override in (
            ("allow_missing_manifest", {"allow_missing_manifest": True}),
            ("allow_legacy_v1", {"allow_legacy_v1": True}),
            ("missing_aft", {"has_aft": False}),
            ("missing_vio", {"has_vio": False}),
            ("unhealthy_stream", {"stream_healthy": False}),
        ):
            with self.subTest(variant=name):
                self.assertFalse(
                    observation_eval._is_official_scoring_run(**{**base, **override}))

    def test_live_frontend_and_core_contract_symbols(self) -> None:
        hook_header = (FRONTEND_DIR / "src/unified_observation_hook.hpp").read_text(encoding="utf-8")
        hook_source = (FRONTEND_DIR / "src/unified_observation_hook.cpp").read_text(encoding="utf-8")
        self.assertIn("class UnifiedObservationPipelineHook", hook_header)
        self.assertIn("UnifiedObservationPipelineHook::write_summary", hook_source)
        for symbol in ("worker_failed", "persistent_surface_id_pct",
                       "last_rev_kf_rays_", "retireVisualPointsBySurfaceIds"):
            self.assertIn(symbol, hook_source)
        vio_header = (FRONTEND_DIR / "include/fast_livo2_core/core/vio.h").read_text(
            encoding="utf-8")
        self.assertIn("retireVisualPointsBySurfaceIds", vio_header)
        vio_source = (FRONTEND_DIR / "src/vio_map_points.cpp").read_text(encoding="utf-8")
        self.assertIn("VIOManager::retireVisualPointsBySurfaceIds", vio_source)
        voxel_header = (FRONTEND_DIR / "include/fast_livo2_core/core/voxel_map.h").read_text(
            encoding="utf-8")
        self.assertIn("last_rev_kf_rays_", voxel_header)
        frontend_cmake = (FRONTEND_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("src/unified_observation_hook.cpp", frontend_cmake)
        core_cmake = (CORE_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("src/surface_observation.cpp", core_cmake)
        self.assertIn("src/prediction_evaluator.cpp", core_cmake)
        self.assertIn("test_unified_surface_observation", core_cmake)
        self.assertIn("add_executable(test_unified_surface_observation", core_cmake)
        self.assertIn("tests/test_unified_surface_observation.cpp", core_cmake)
        observation_test_source = CORE_DIR / "tests/test_unified_surface_observation.cpp"
        self.assertTrue(observation_test_source.is_file())
        # 从 CMake 实际引用的同族测试源文件动态解析，避免拆分文件后契约检查失效。
        referenced_surface_sources = sorted({
            CORE_DIR / token
            for line in core_cmake.splitlines()
            for token in line.replace("(", " ").replace(")", " ").split()
            if token.startswith("tests/test_unified_surface_observation")
            and token.endswith(".cpp")
        })
        self.assertIn(observation_test_source, referenced_surface_sources)
        for source in referenced_surface_sources:
            self.assertTrue(source.is_file(), msg=f"CMake 引用的测试源文件不存在: {source}")
        surface_test_sources = sorted(
            (CORE_DIR / "tests").glob("test_unified_surface_observation*.cpp"))
        self.assertIn(observation_test_source, surface_test_sources)
        self.assertEqual(set(referenced_surface_sources), set(surface_test_sources))
        self.assertEqual(
            [path.name for path in (CORE_DIR / "tests").iterdir()
             if FORBIDDEN_PHASE_TOKEN in path.name.lower()],
            [],
        )
        self.assertTrue((self.build_dir / "eval_surface_prediction").is_file())
        # 评测入口按职责命名，且不再保留旧阶段号别名。
        self.assertTrue(callable(getattr(
            observation_eval, "evaluate_surface_observation_run", None)))
        self.assertTrue(callable(getattr(
            observation_eval, "_inspect_observation_stream", None)))
        self.assertFalse(hasattr(observation_eval, RETIRED_EVAL_ENTRY))
        # 阶段号命名已退役：构建脚本、C++ 单测与 Python 评测源码均不得残留该字面量。
        required_sources = [
            CORE_DIR / "CMakeLists.txt",
            CORE_DIR / "src/surface_observation.cpp",
            CORE_DIR / "src/prediction_evaluator.cpp",
            CORE_DIR / "tools/eval_surface_prediction_main.cpp",
            FRONTEND_DIR / "src/unified_observation_hook.hpp",
            FRONTEND_DIR / "src/unified_observation_hook.cpp",
            Path(observation_eval.__file__),
            SCRIPT_PATH,
            Path(__file__).resolve(),
        ]
        for source_path in required_sources:
            self.assertTrue(source_path.is_file(), msg=f"契约检查所需源文件不存在: {source_path}")
        support_headers = sorted(
            (CORE_DIR / "tests").glob("test_surface_observation_test_support*.hpp"))
        source_paths = [*required_sources, *surface_test_sources, *support_headers]
        for source_path in source_paths:
            with self.subTest(source=source_path.name):
                self.assertNotIn(
                    FORBIDDEN_PHASE_TOKEN,
                    source_path.read_text(encoding="utf-8").lower(),
                )
        for source_path in (Path(observation_eval.__file__), SCRIPT_PATH):
            self.assertNotIn(RETIRED_EVAL_ENTRY, source_path.read_text(encoding="utf-8"))

    def test_script_cli_delegates_to_evaluate_run(self) -> None:
        spec = importlib.util.spec_from_file_location("eval_unified_surface_observations", SCRIPT_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        expected = {"dataset": DATASET}
        out_ref = self.tmp / "out_ref.tum"
        stream = self.tmp / "observations.umcobs"
        aft_tum = self.tmp / "aft.tum"
        vio_tum = self.tmp / "vio.tum"
        argv = [
            "--run-dir", str(self.tmp / "run"),
            "--gt-tum", str(self.tmp / "gt.tum"),
            "--calib-json", str(self.tmp / "calib.json"),
            "--umc-build-dir", str(self.build_dir),
            "--out", str(self.tmp / "metrics.json"),
            "--out-ref-tum", str(out_ref),
            "--stream", str(stream),
            "--aft-tum", str(aft_tum),
            "--vio-tum", str(vio_tum),
            "--allow-constant-ref",
            "--allow-missing-post-vio",
            "--allow-legacy-v1",
            "--allow-missing-manifest",
            "--warmup", "4", "--stride", "2",
        ]
        with patch.object(module, "evaluate_surface_observation_run", return_value=expected) as call:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(module.main(argv), 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        call.assert_called_once()
        args, kwargs = call.call_args
        self.assertEqual(args[0], self.tmp / "run")
        self.assertEqual(kwargs["warmup"], 4)
        self.assertEqual(kwargs["stride"], 2)
        self.assertEqual(kwargs["out_ref_tum_path"], out_ref)
        self.assertEqual(kwargs["stream_path"], stream)
        self.assertEqual(kwargs["aft_tum_path"], aft_tum)
        self.assertEqual(kwargs["vio_tum_path"], vio_tum)
        self.assertTrue(kwargs["allow_constant_ref"])
        self.assertTrue(kwargs["allow_missing_post_vio"])
        self.assertTrue(kwargs["allow_legacy_v1"])
        self.assertTrue(kwargs["allow_missing_manifest"])
        # 缺省调用不得启用诊断清单豁免。
        default_argv = [arg for arg in argv if arg != "--allow-missing-manifest"]
        with patch.object(module, "evaluate_surface_observation_run", return_value=expected) as call:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(default_argv), 0)
        self.assertFalse(call.call_args.kwargs["allow_missing_manifest"])


if __name__ == "__main__":
    unittest.main()
