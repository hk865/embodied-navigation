"""多模态表面运动消融评测封装：标定校验、NPZ 转换与 C++ 指标聚合。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ...common.geometry.rigid import SE3, quaternion_matrix
from ...common.runtime_io import atomic_write_json, sha256_file
from .observation_eval import _load_strict_alignment_trajectory, _validate_output_targets

__all__ = ["convert_dynamic03_npz", "evaluate_multimodal_surface_motion_run", "load_calibration_identity", "parse_reference_tum"]

_SCHEMA_EVAL = "embodied_navigation.multimodal_surface_motion_eval.v1"
_SCHEMA_CORE = "embodied_navigation.multimodal_surface_motion_core.v1"
_SCHEMA_CALIBRATION = "embodied_navigation.mount_calibration.v1"
_BINARY_NAME = "eval_multimodal_surface_motion"
_DYNAMIC03_NPZ_NAME = "M3DGR_Dynamic03.npz"
_DYNAMIC03_SCAN_NAME = "M3DGR_Dynamic03.umcscan"
_SCAN_HEADER, _SCAN_FRAME, _SCAN_FOOTER = struct.Struct("<8sIQ"), struct.Struct("<q16dI"), struct.Struct("<8sQ")
_SCAN_MAGIC, _SCAN_VERSION, _SCAN_END_MAGIC = b"UMCSCN01", 1, b"UMCSEND1"
_ARM_NAMES = ("lidar_voxel_visibility_only", "lidar_subvoxel_geometry_and_visibility", "full_multimodal_surface_motion")
_SCENE_NAMES = ("slow_subvoxel_foreground", "temporary_occlusion",
                "disappeared_static_object", "relocated_stopped_object")
_STATE_NAMES = ("static_background", "newly_appeared_foreground", "moving_foreground", "temporary_occlusion", "disappeared_structure", "relocated_stopped_object")


def _finite_number(value, name: str) -> float:
    """校验有限数值字段并返回浮点数。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须为有限数值")
    return float(value)


def parse_reference_tum(ref_tum_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """沿用统一观测的严格 TUM 解析，返回时戳、位置与归一化四元数。"""
    return _load_strict_alignment_trajectory(ref_tum_path, label="参考")


def load_calibration_identity(calib_json_path) -> dict:
    """读取并严格校验动态02独立安装标定 JSON，返回序列身份与文件摘要。"""
    path = Path(calib_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"标定文件不存在: {path}")
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"标定文件不是合法 UTF-8 JSON: {path}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != _SCHEMA_CALIBRATION:
        raise ValueError(f"标定文件必须为含 schema={_SCHEMA_CALIBRATION} 的 JSON 对象")
    mount = payload.get("T_sensor_body")
    if not isinstance(mount, (list, tuple)) or len(mount) != 4 or any(
            not isinstance(row, (list, tuple)) or len(row) != 4
            or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in row)
            for row in mount):
        raise ValueError("标定 T_sensor_body 必须为 4x4 有限数值矩阵")
    # 与扫描流读取器一致，安装外参必须是刚体变换，不能把尺度或镜像带入点云。
    matrix = SE3(mount).matrix
    recordings = [payload.get(key) for key in ("calibration_recording", "evaluation_recording")]
    if any(not isinstance(value, str) or not value.strip() for value in recordings):
        raise ValueError("标定文件缺少非空字符串 calibration_recording/evaluation_recording")
    return {
        "schema": _SCHEMA_CALIBRATION, "T_sensor_body": matrix.tolist(),
        "time_offset_s": _finite_number(payload.get("time_offset_s"), "time_offset_s"),
        "calibration_recording": recordings[0], "evaluation_recording": recordings[1],
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _file_summary(path) -> dict:
    """返回输入文件路径、字节数与 SHA-256 收据。"""
    source = Path(path)
    return {"path": str(source), "bytes": source.stat().st_size, "sha256": sha256_file(source)}


def _convert_dynamic03_arrays(npz_path, T_sensor_body: np.ndarray):
    """读取校验 Dynamic03 NPZ，返回逐帧时间戳、T_W_I、分帧长度与 float32 点数据。"""
    names = ("stamps_ns", "poses_pq", "points_flat", "lengths")
    try:
        archive = np.load(Path(npz_path), allow_pickle=False)
        if not hasattr(archive, "files"):
            raise ValueError("Dynamic03 输入不是 NPZ 归档")
        missing = [name for name in names if name not in archive.files]
        if missing:
            raise ValueError(f"Dynamic03 NPZ 缺少数组: {', '.join(missing)}")
        with archive:
            stamps_raw, poses_raw, points_raw, lengths_raw = [archive[name] for name in names]
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"无法读取 Dynamic03 NPZ 文件 {npz_path}: {exc}") from exc
    if stamps_raw.ndim != 1 or stamps_raw.dtype.kind not in "iu" or stamps_raw.size == 0:
        raise ValueError("Dynamic03 stamps_ns 必须为非空一维整数数组")
    if stamps_raw.dtype.kind == "u" and int(stamps_raw.max()) > np.iinfo(np.int64).max:
        raise ValueError("Dynamic03 stamps_ns 超出 int64 范围")
    stamps = stamps_raw.astype(np.int64)
    if np.any(stamps[1:] <= stamps[:-1]):
        raise ValueError("Dynamic03 stamps_ns 必须严格递增")
    frames = int(stamps.size)
    if poses_raw.dtype.kind not in "iuf" or poses_raw.shape != (frames, 7):
        raise ValueError(f"Dynamic03 poses_pq 必须为 ({frames}, 7) 有限数值数组")
    poses = poses_raw.astype(np.float64)
    norms = np.linalg.norm(poses[:, 3:7], axis=1)
    if not np.isfinite(poses).all() or not np.isfinite(norms).all() or np.any(norms <= 1e-6):
        raise ValueError("Dynamic03 poses_pq 必须有限且四元数范数大于 1e-6")
    if lengths_raw.dtype.kind not in "iu" or lengths_raw.shape != (frames,):
        raise ValueError(f"Dynamic03 lengths 必须为 ({frames},) 整数数组")
    lengths = lengths_raw.astype(np.int64)
    if ((lengths_raw.dtype.kind == "u" and int(lengths_raw.max()) > 0xFFFFFFFF)
            or np.any(lengths < 0) or np.any(lengths > 0xFFFFFFFF)):
        raise ValueError("Dynamic03 lengths 必须为非负且不超过 uint32 上限")
    total = int(lengths.sum())
    if total == 0 or points_raw.dtype.kind not in "iuf" or points_raw.shape != (total, 3):
        raise ValueError(f"Dynamic03 points_flat 必须为 ({total}, 3) 有限数值数组")
    points, points_f32 = points_raw.astype(np.float64), points_raw.astype(np.float32)
    if not np.isfinite(points).all() or not np.isfinite(points_f32).all():
        raise ValueError("Dynamic03 points_flat 必须为有限数值且可转为 float32")
    transforms = np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()
    for index in range(frames):
        qx, qy, qz, qw = poses[index, 3:7] / norms[index]
        transforms[index, :3, :3] = quaternion_matrix(qw, qx, qy, qz)
        transforms[index, :3, 3] = poses[index, :3]
    transforms = transforms @ np.linalg.inv(T_sensor_body)
    if not np.isfinite(transforms).all():
        raise ValueError("Dynamic03 T_W_I 计算出现非有限数值")
    return stamps, transforms, lengths, np.ascontiguousarray(points_f32, dtype="<f4")


def _write_umcscan(out_path, stamps, transforms, lengths, points) -> int:
    """按 UMCSCN01 格式写出扫描流并返回字节数。"""
    target = Path(out_path)

    # 使用同一文件系统的私有目录，写完扫描和尾部计数后再发布。
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        temporary = Path(staging) / _DYNAMIC03_SCAN_NAME
        with temporary.open("wb") as stream:
            stream.write(_SCAN_HEADER.pack(_SCAN_MAGIC, _SCAN_VERSION, len(stamps)))
            offset = 0
            for index, stamp in enumerate(stamps):
                count = int(lengths[index])
                stream.write(_SCAN_FRAME.pack(int(stamp), *transforms[index].ravel(), count))
                stream.write(points[offset:offset + count].tobytes(order="C"))
                offset += count
            stream.write(_SCAN_FOOTER.pack(_SCAN_END_MAGIC, len(stamps)))

        temporary.replace(target)
    return target.stat().st_size


def _convert_dynamic03_scan(npz_path, out_scan_path, T_sensor_body, calib_sha: str) -> dict:
    """执行 NPZ 到 UMCSCN01 的转换并返回转换摘要。"""
    stamps, transforms, lengths, points = _convert_dynamic03_arrays(npz_path, T_sensor_body)
    size = _write_umcscan(out_scan_path, stamps, transforms, lengths, points)
    return {"frames": int(len(stamps)), "points": int(len(points)), "stamps_ns": [int(stamps[0]), int(stamps[-1])],
            "bytes": int(size), "calibration_sha256": calib_sha}


def convert_dynamic03_npz(npz_path, out_scan_path, *, calib_json_path) -> dict:
    """校验 Dynamic03 NPZ 与安装标定，再写出 UMCSCN01 扫描流。"""
    _validate_output_targets([npz_path, calib_json_path], {"scan": out_scan_path})
    calib = load_calibration_identity(calib_json_path)
    return _convert_dynamic03_scan(
        npz_path, out_scan_path, np.asarray(calib["T_sensor_body"], dtype=np.float64), calib["sha256"])


def _confusion_counts(entry, label: str) -> np.ndarray:
    """拒绝缺失、截断或非计数的六态混淆矩阵。"""
    matrix = entry.get("confusion_matrix") if isinstance(entry, dict) else None
    if (not isinstance(matrix, list) or len(matrix) != len(_STATE_NAMES)
            or any(not isinstance(row, list) or len(row) != len(_STATE_NAMES)
                   or any(type(value) is not int or value < 0 for value in row)
                   for row in matrix)):
        raise ValueError(f"{label} 的 confusion_matrix 必须是六行六列的非负整数计数")
    counts = np.asarray(matrix)
    if entry.get("confusion_total") != counts.sum():
        raise ValueError(f"{label} 的样本总数与混淆矩阵不符")
    return counts


def _validate_real_arms(arms, label: str, *, unlabeled: bool = False) -> None:
    """核对实际请求的评测臂。无图像和静态标签的扫描流不能产出联合预测分数。"""
    expected = _ARM_NAMES[:2] if unlabeled else _ARM_NAMES
    if not isinstance(arms, dict) or set(arms) != set(expected):
        raise ValueError(f"{label} 需要评测臂 {', '.join(expected)}")
    for arm, metrics in arms.items():
        if not isinstance(metrics, dict):
            raise ValueError(f"{label}/{arm} 必须为 JSON 对象")
        if type(metrics.get("frames_evaluated")) is not int or metrics["frames_evaluated"] < 0:
            raise ValueError(f"{label}/{arm} 缺少非负整数 frames_evaluated")
        if "e_prediction_joint" not in metrics:
            raise ValueError(f"{label}/{arm} 缺少 e_prediction_joint")
        score = metrics["e_prediction_joint"]
        if unlabeled:
            if (score is not None or metrics.get("e_labeled_probes") != 0
                    or metrics.get("lidar_static_labeled_probes") != 0):
                raise ValueError(f"{label}/{arm} 无逐点静态标签，E 必须为 null，带标签探针数必须为零")
        elif score is not None:
            _finite_number(score, f"{label}/{arm}.e_prediction_joint")
        _finite_number(metrics.get("mean_frame_ms"), f"{label}/{arm}.mean_frame_ms")


def _validate_core_payload(payload: dict, *, scenes: str, with_npz: bool) -> None:
    """按调用参数校验 C++ 实际返回的场景、序列与位姿臂，避免发布缺项的评测。"""
    if payload.get("schema") != _SCHEMA_CORE:
        raise ValueError(f"C++ 输出 schema 必须为 {_SCHEMA_CORE}，实际 {payload.get('schema')!r}")
    if not isinstance(payload.get("config"), dict):
        raise ValueError("C++ 输出缺少 config 对象")
    if any(key not in payload for key in ("controlled_benchmark", "dynamic01", "dynamic03")):
        raise ValueError("C++ 输出缺少受控基准或真实序列区段")
    benchmark = payload["controlled_benchmark"]
    if scenes == "all":
        if not isinstance(benchmark, dict) or not isinstance(benchmark.get("arms"), dict):
            raise ValueError("C++ 输出 controlled_benchmark 缺少 arms 对象")
        for arm in _ARM_NAMES:
            entry = benchmark["arms"].get(arm)
            if not isinstance(entry, dict) or not isinstance(entry.get("scenes"), dict):
                raise ValueError(f"controlled_benchmark/{arm} 缺少 scenes 对象")
            totals = _confusion_counts(entry, arm)
            by_scene = [_confusion_counts(entry["scenes"].get(name), f"{arm}/{name}")
                        for name in _SCENE_NAMES]
            if not np.array_equal(totals, np.sum(by_scene, axis=0)):
                raise ValueError(f"{arm} 的汇总混淆矩阵与四个场景之和不符")
    elif benchmark is not None:
        raise ValueError("未请求受控场景，controlled_benchmark 必须为 null")

    dynamic01 = payload["dynamic01"]
    if not isinstance(dynamic01, dict):
        raise ValueError("C++ 输出缺少 dynamic01")
    for pose in ("online_pose", "ref_pose"):
        _validate_real_arms(dynamic01.get(pose), f"dynamic01.{pose}")
    dynamic03 = payload["dynamic03"]
    if with_npz:
        if not isinstance(dynamic03, dict) or dynamic03.get("available") is not True:
            raise ValueError("传入了 NPZ，但缺少 Dynamic03 评测结果")
        if dynamic03.get("image_channel_available") is not False:
            raise ValueError("dynamic03.image_channel_available 必须为 false")
        _validate_real_arms(dynamic03.get("arms"), "dynamic03.arms", unlabeled=True)
    elif dynamic03 is not None:
        raise ValueError("未传入 NPZ，dynamic03 必须为 null")


def _run_core_binary(argv: list[str]) -> dict:
    """调用 C++ 评测二进制并解析其 stdout 单行 JSON。"""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"无法执行 {_BINARY_NAME}: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{_BINARY_NAME} 退出码 {proc.returncode}: {proc.stderr.strip()}")
    try:
        payload = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{_BINARY_NAME} 输出不是合法 JSON: {proc.stdout.strip()[:200]!r}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{_BINARY_NAME} 输出顶层必须为 JSON 对象")
    return payload


def evaluate_multimodal_surface_motion_run(
    stream_path, ref_tum_path, calib_json_path, npz_dir, umc_build_dir, out_metrics_path,
    *, warmup: int = 5, visual_probes: int = 256, scenes: str = "all",
) -> dict:
    """校验输入、按需转换 Dynamic03 NPZ、调用 C++ 并原子发布合并指标 JSON。"""
    if scenes not in ("all", "none"):
        raise ValueError(f"scenes 必须为 all 或 none，实际 {scenes!r}")
    for name, value in (("warmup", warmup), ("visual_probes", visual_probes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} 必须为非负整数")
    stream, ref_tum, calib_path = Path(stream_path), Path(ref_tum_path), Path(calib_json_path)
    binary, out_path = Path(umc_build_dir) / _BINARY_NAME, Path(out_metrics_path)
    if not binary.is_file():
        raise FileNotFoundError(f"未找到评测二进制: {binary}")
    if not os.access(binary, os.X_OK):
        raise PermissionError(f"评测二进制不可执行: {binary}")
    for label, path in (("观测流", stream), ("参考 TUM", ref_tum), ("标定文件", calib_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label}不存在: {path}")
    calib = load_calibration_identity(calib_path)
    parse_reference_tum(ref_tum)
    npz_file = npz_entry = None
    if npz_dir is not None:
        npz_file = Path(npz_dir)
        if npz_file.is_dir():
            npz_file = npz_file / _DYNAMIC03_NPZ_NAME
        if not npz_file.is_file():
            raise FileNotFoundError(f"未找到 Dynamic03 NPZ: {npz_file}")
        npz_entry = _file_summary(npz_file)
    inputs = [stream, ref_tum, calib_path, binary] + ([npz_file] if npz_file else [])
    _validate_output_targets(inputs, {"metrics": out_path})
    binary_sha, stream_entry, ref_entry = sha256_file(binary), _file_summary(stream), _file_summary(ref_tum)
    conversion = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="multimodal-surface-motion-", dir=out_path.parent) as temp_dir:
        argv = [str(binary), "--stream", str(stream), "--ref-tum", str(ref_tum)]
        if npz_file is not None:
            conversion = _convert_dynamic03_scan(
                npz_file, Path(temp_dir) / _DYNAMIC03_SCAN_NAME,
                np.asarray(calib["T_sensor_body"], dtype=np.float64), calib["sha256"])
            argv.extend(["--npz-dir", temp_dir])
        argv.extend(["--scenes", scenes, "--warmup", str(warmup), "--visual-probes", str(visual_probes)])
        payload = _run_core_binary(argv)
        _validate_core_payload(payload, scenes=scenes, with_npz=npz_file is not None)
    calib_meta = {"sha256": calib["sha256"], "time_offset_s": calib["time_offset_s"],
                  "calibration_recording": calib["calibration_recording"], "evaluation_recording": calib["evaluation_recording"]}
    result = {
        "schema": _SCHEMA_EVAL, "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {
            "stream": stream_entry, "reference_tum": ref_entry,
            "calibration": {"path": str(calib_path), "bytes": calib["bytes"], "schema": calib["schema"], **calib_meta},
            "dynamic03_npz": None if npz_entry is None else {
                **npz_entry, "frames": conversion["frames"], "points": conversion["points"]},
        },
        "calibration": {"T_sensor_body": calib["T_sensor_body"], **calib_meta},
        "config": payload["config"],
        "controlled_benchmark": payload["controlled_benchmark"],
        "dynamic01": payload["dynamic01"],
        "dynamic03": payload["dynamic03"],
        "provenance": {
            "binary_path": str(binary), "binary_sha256": binary_sha, "argv": argv,
            "scenes": scenes, "warmup": warmup, "visual_probes": visual_probes,
            "dynamic03_conversion": None if conversion is None else {**conversion, "scan_name": _DYNAMIC03_SCAN_NAME}},
    }
    atomic_write_json(out_path, result, indent=2, ensure_ascii=False, allow_nan=False)
    return result
