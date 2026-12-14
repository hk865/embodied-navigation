"""高斯表面重建六档对照的 Python 侧评测编排、清单校验与语义复算。"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ...common.geometry.camera import PinholeCamera
from ...common.geometry.rigid import pose_from_xyz_yaw, pose_transform, transform_points
from ...common.runtime_io import atomic_write_json, sha256_file
from ..semantic_mapping import (
    CausalMemoryLedger, ImmutableObservation, TwoDGSComparisonRunner, export_colmap_dataset,
)
from .objects import semantic_posterior

RECON_SCHEMA = "gaussian-surface-reconstruction.v1"
EVAL_SCHEMA = "gaussian-surface-reconstruction-eval.v1"
DEFAULT_METHODS = ("SurfelDirect0", "GaussianInit0", "GaussianOpt1", "GaussianOpt5", "GaussianOpt20", "OfflineGlobal2DGS")
POSE_MODES = ("online", "ref", "both")
SEMANTIC_PROBABILITY_FLOOR = 1e-12
SEMANTIC_TOP1_TOLERANCE_PCT, SEMANTIC_CE_TOLERANCE = 1e-4, 1e-3
SEMANTIC_POSTERIOR_TOLERANCE = 1e-5
HONEST_BOUNDARY_TRAINING = (
    "未运行外部 CUDA 训练。"
    "TwoDGSComparisonRunner 仅执行 planned_dry_run 协议。COLMAP 数据束核验使用独立合成夹具，"
    "无图像副本，与真实流及六档重建结果无关。批优化对照基线由同输入 120 步 OfflineGlobal2DGS 提供。")
HONEST_BOUNDARY_SEMANTICS = "真实 M3DGR_Dynamic01 观测流不含语义更新，语义一致性只在合成多视角带语义基准上评估。"
HONEST_BOUNDARY_WINDOW = "真实实验结果限定为选定窗口、留出视角与局部重访帧，不外推全序列。"
HONEST_BOUNDARY_SYNTHETIC_ONLY = "本次为 synthetic_only 模式：跳过真实观测流与 run_manifest 强校验，结果仅覆盖合成语义基准。"

_METHOD_STEPS = {"SurfelDirect0": 0, "GaussianInit0": 0, "GaussianOpt1": 1, "GaussianOpt5": 5, "GaussianOpt20": 20,
                 "OfflineGlobal2DGS": 120}
_METHOD_SECTIONS = ("geometry", "heldout", "revisit", "timing", "memory", "semantic")
_SYNTHETIC_KEYS = ("available", "gaussian_count", "base_frames", "revisit_frames", "heldout_views", "semantic_classes",
                   "methods", "semantic_observations", "semantic_cpp")
_MANIFEST_NAME, _OBSERVATIONS_NAME = "run_manifest.json", "observations.umcobs"
_RAW_OUTPUT_NAME, _COLMAP_BUNDLE_DIR, _TWO_DGS_PLANNED_DIR = "reconstruction.json", "colmap", "two_dgs_run"
_COLMAP_ITERATIONS, _COLMAP_WIDTH, _COLMAP_HEIGHT, _COLMAP_FOCALS = 7000, 160, 120, (112.0, 114.0, 116.0, 118.0)


class ManifestVerificationError(ValueError):
    """run_manifest 缺失、格式非法或文件摘要与声明不一致。"""

class ReconstructionRunError(RuntimeError):
    """C++ 评测二进制失败或输出不符合契约。"""

def _require(condition: object, message: str, error_cls: type[Exception] = ReconstructionRunError) -> None:
    """条件不满足时抛出指定异常；用于外部输入与二进制输出契约校验。"""
    if not condition:
        raise error_cls(message)

def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"JSON 不允许非有限常量 {token}")

def _loads_json(text: str, label: str, error_cls: type[Exception]) -> Any:
    """解析严格有限 JSON 文本，失败时抛出指定异常类型。"""
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise error_cls(f"{label} 不是合法 JSON: {exc}") from exc

def _read_json_file(path: Path, label: str, error_cls: type[Exception]) -> Any:
    """读取并解析严格 JSON 文件，捕获读取、解码与格式错误。"""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise error_cls(f"{label} 读取失败: {path}") from exc
    return _loads_json(text, label, error_cls)

def _assert_finite_numbers(value: Any, label: str) -> None:
    """递归拒绝 JSON 树中的 NaN/Inf 等非有限数值。"""
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite_numbers(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite_numbers(item, f"{label}[{index}]")
    elif isinstance(value, float):
        _require(math.isfinite(value), f"{label} 含非有限数值: {value}")

def _manifest_relative_path(raw: object) -> str:
    """规范化 run_manifest 文件条目路径，拒绝绝对路径与越界父目录。"""
    _require(isinstance(raw, str) and bool(raw.strip()), "run_manifest 文件条目名必须为非空字符串", ManifestVerificationError)
    rel = PurePosixPath(raw.strip().replace("\\", "/"))
    _require(not rel.is_absolute() and ".." not in rel.parts and rel.name not in ("", "."),
             f"run_manifest 条目路径非法: {raw!r}", ManifestVerificationError)
    return rel.as_posix()


def verify_run_manifest(run_dir: Path | str) -> dict[str, Any]:
    """校验 run_manifest.json 中 files 每一项的字节数与 SHA-256，并返回绑定收据。"""
    run_path = Path(run_dir)
    manifest_path = run_path / _MANIFEST_NAME
    _require(manifest_path.is_file(), f"缺少同跑清单: {manifest_path}", ManifestVerificationError)
    manifest_sha, manifest_bytes = sha256_file(manifest_path), manifest_path.stat().st_size
    payload = _read_json_file(manifest_path, "run_manifest", ManifestVerificationError)
    _require(isinstance(payload, Mapping), "run_manifest 顶层必须为 JSON 对象", ManifestVerificationError)
    files = payload.get("files")
    if isinstance(files, Mapping):
        raw_items = list(files.items())
    elif isinstance(files, list):
        _require(all(isinstance(item, Mapping) for item in files), "run_manifest files 列表项必须为对象", ManifestVerificationError)
        raw_items = [(item.get("path", item.get("name")), item) for item in files]
    else:
        raise ManifestVerificationError("run_manifest 缺少 files 映射或列表")
    _require(bool(raw_items), "run_manifest files 为空，无法绑定运行输入", ManifestVerificationError)
    entries: dict[str, dict[str, Any]] = {}
    for raw_name, entry in raw_items:
        rel = _manifest_relative_path(raw_name)
        _require(rel not in entries, f"run_manifest 重复声明条目 {rel}", ManifestVerificationError)
        _require(isinstance(entry, Mapping), f"run_manifest 条目 {rel} 必须为对象", ManifestVerificationError)
        declared_sha, declared_bytes = entry.get("sha256"), entry.get("bytes")
        _require(isinstance(declared_sha, str) and len(declared_sha) == 64
                 and all(ch in "0123456789abcdef" for ch in declared_sha.lower()),
                 f"run_manifest 条目 {rel} 的 sha256 不是 64 位十六进制", ManifestVerificationError)
        _require(type(declared_bytes) is int and declared_bytes >= 0,
                 f"run_manifest 条目 {rel} 的 bytes 必须为非负整数", ManifestVerificationError)
        target = run_path / rel
        _require(target.is_file(), f"run_manifest 声明的文件不存在: {target}", ManifestVerificationError)
        actual_bytes, actual_sha = target.stat().st_size, sha256_file(target)
        _require(actual_bytes == declared_bytes,
                 f"run_manifest 条目 {rel} 的 bytes={declared_bytes} 与实际文件 {actual_bytes} 不一致", ManifestVerificationError)
        _require(actual_sha == declared_sha.lower(), f"run_manifest 条目 {rel} 的 sha256 与实际文件不一致", ManifestVerificationError)
        entries[rel] = {"sha256": actual_sha, "bytes": actual_bytes}
    _require(_OBSERVATIONS_NAME in entries, f"run_manifest 缺少核心条目 {_OBSERVATIONS_NAME}", ManifestVerificationError)
    return {"verified": True, "run_dir": str(run_path), "manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
            "manifest_bytes": manifest_bytes, "run_uuid": payload.get("run_uuid"), "dataset": payload.get("dataset"),
            "file_count": len(entries), "total_bytes": sum(item["bytes"] for item in entries.values()),
            "observations_umcobs": {"path": _OBSERVATIONS_NAME, **entries[_OBSERVATIONS_NAME]}, "files": entries}

def _posterior_top1(pairs: Sequence[tuple[str, float]]) -> str:
    """按后验概率取 Top-1；并列时取排序靠前的标签（已知类排在 unknown 前）。"""
    best_label, best_prob = pairs[0]
    for label, prob in pairs[1:]:
        if prob > best_prob: best_label, best_prob = label, prob
    return best_label

def _normalize_views(raw_views: Any, index: int) -> list[tuple[int, dict[str, float], float]]:
    """校验并规范化单表面的多视角语义观测，过滤无似然或非正系数视角。"""
    _require(isinstance(raw_views, (list, tuple)), f"semantic_observations[{index}].views 必须为列表", ValueError)
    views: list[tuple[int, dict[str, float], float]] = []
    for view in raw_views:
        _require(isinstance(view, (list, tuple)) and len(view) == 3,
                 f"semantic_observations[{index}] 的 view 必须为 [capture, likelihood, beta]", ValueError)
        capture, likelihood, beta = view
        _require(isinstance(capture, int) and not isinstance(capture, bool) and isinstance(likelihood, Mapping)
                 and isinstance(beta, (int, float)) and not isinstance(beta, bool) and math.isfinite(float(beta)),
                 f"semantic_observations[{index}] 的 view 字段类型非法", ValueError)
        weights: dict[str, float] = {}
        for label, prob in likelihood.items():
            _require(isinstance(prob, (int, float)) and not isinstance(prob, bool) and math.isfinite(float(prob)) and float(prob) >= 0.0,
                     f"semantic_observations[{index}] 的似然 {label!r} 必须为非负有限数", ValueError)
            weights[str(label)] = float(prob)
        if weights and float(beta) > 0.0:
            views.append((int(capture), weights, float(beta)))
    return views


def semantic_projection_consistency(observations: Sequence[Mapping[str, Any]], *,
                                    cpp_classes: int | None = None) -> dict[str, Any]:
    """用公开 semantic_posterior 复算合成语义，评测时还逐表面核对 C++ 后验。"""
    _require(isinstance(observations, (list, tuple)), "observations 必须为列表", ValueError)
    per_surface: list[dict[str, Any]] = []
    seen: set[int] = set()
    max_difference = 0.0
    skipped: list[int] = []
    agreements = views_total = view_agreements = 0
    ce_values: list[float] = []
    for index, obs in enumerate(observations):
        _require(isinstance(obs, Mapping), f"semantic_observations[{index}] 必须为对象", ValueError)
        surface_id = obs.get("surface_id")
        _require(isinstance(surface_id, int) and not isinstance(surface_id, bool), f"semantic_observations[{index}].surface_id 必须为整数", ValueError)
        _require(surface_id not in seen, f"语义观测重复计算表面 {surface_id}", ValueError)
        seen.add(surface_id)
        _require("gt_class" in obs, f"semantic_observations[{index}] 缺少 gt_class", ValueError)
        gt_label = str(obs["gt_class"])
        views = _normalize_views(obs.get("views"), index)
        if not views:
            skipped.append(surface_id)
            continue
        posterior = semantic_posterior(views)
        probability = dict(posterior)
        top1 = _posterior_top1(posterior)
        if cpp_classes is not None:
            actual = obs.get("cpp_posterior")
            _require(isinstance(actual, list) and len(actual) == cpp_classes and cpp_classes > 0,
                     f"表面 {surface_id} 的 cpp_posterior 与类别数不一致", ValueError)
            expected = [probability.get(str(c), 0.0) for c in range(cpp_classes)]
            difference = max(abs(p - q) for p, q in zip(actual, expected))
            _require(difference <= SEMANTIC_POSTERIOR_TOLERANCE,
                     f"表面 {surface_id} 的 C++ 后验与 semantic_posterior 相差 {difference:.6g}", ValueError)
            max_difference = max(max_difference, difference)
        cross_entropy = -math.log(max(probability.get(gt_label, 0.0), SEMANTIC_PROBABILITY_FLOOR))
        agree = top1 == gt_label
        agreements += int(agree)
        ce_values.append(cross_entropy)
        view_agree = sum(int(_posterior_top1(semantic_posterior([view])) == gt_label) for view in views)
        views_total += len(views)
        view_agreements += view_agree
        per_surface.append({"surface_id": surface_id, "gt_class": gt_label, "posterior_top1": top1, "top1_agree": agree,
                            "gt_probability": probability.get(gt_label, 0.0), "cross_entropy": cross_entropy, "views": len(views), "view_top1_agreements": view_agree})
    evaluated = len(ce_values)
    result = {"surfaces_total": len(observations), "surfaces_with_evidence": evaluated, "surfaces_evaluated": evaluated,
            "surface_top1_agreement_pct": 100.0 * agreements / evaluated if evaluated else 0.0,
            "surface_cross_entropy": math.fsum(ce_values) / evaluated if evaluated else 0.0,
            "views_evaluated": views_total,
            "per_view_top1_agreement_pct": 100.0 * view_agreements / views_total if views_total else 0.0,
            "probability_floor": SEMANTIC_PROBABILITY_FLOOR, "skipped_surface_ids": skipped, "per_surface": per_surface}
    if cpp_classes is not None:
        result["cpp_posterior_check"] = {"surfaces": evaluated, "classes": cpp_classes,
                                         "max_abs_diff": max_difference, "tolerance": SEMANTIC_POSTERIOR_TOLERANCE}
    return result


def _verify_colmap_fixture(sparse_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """读取独立合成夹具的文本，核验相机、双向观测索引与重投影。"""
    def rows(name: str) -> list[list[str]]:
        return [line.split() for line in (sparse_dir / name).read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#")]

    cameras, images, points = rows("cameras.txt"), rows("images.txt"), rows("points3D.txt")
    _require(len(cameras) == manifest["num_cameras"] and len(images) == 2 * manifest["num_images"]
             and len(points) == manifest["num_points3d"], "COLMAP 文本记录数与清单不一致")
    intrinsics = {}
    for row in cameras:
        _require(row[1:4] == ["PINHOLE", str(_COLMAP_WIDTH), str(_COLMAP_HEIGHT)], "COLMAP 相机型号或尺寸不符")
        intrinsics[int(row[0])] = PinholeCamera(*map(float, row[4:]))
    xyz = {}
    tracks = []
    for row in points:
        point_id = int(row[0])
        xyz[point_id] = list(map(float, row[1:4]))
        _require(len(row) >= 10 and len(row) % 2 == 0, f"COLMAP 三维点 {point_id} 缺少完整轨迹")
        tracks.extend((int(i), int(j), point_id) for i, j in zip(row[8::2], row[9::2]))
    _require(len(intrinsics) == len(cameras) and len(xyz) == len(points), "COLMAP 相机或三维点编号重复")
    projected = []
    errors = []
    for pose, matches in zip(images[::2], images[1::2]):
        image_id, camera_id = int(pose[0]), int(pose[8])
        transform = pose_transform(pose[5:8], pose[1:5])
        ids = list(map(int, matches[2::3]))
        _require(ids and len(matches) == 3 * len(ids) and camera_id in intrinsics and all(p in xyz for p in ids),
                 f"COLMAP 视图 {image_id} 引用的相机或三维点无效")
        projected.extend((image_id, j, p) for j, p in enumerate(ids))
        camera_points = transform_points(transform, np.array([xyz[p] for p in ids]))
        _require(np.all(camera_points[:, 2] > 0), f"COLMAP 视图 {image_id} 含相机后方投影")
        uv = np.array(matches, dtype=float).reshape(-1, 3)[:, :2]
        errors.extend(np.linalg.norm(intrinsics[camera_id].project(camera_points) - uv, axis=1))
    _require(sorted(projected) == sorted(tracks), "COLMAP 二维观测和三维点轨迹的双向索引不一致")
    # 导出器写入三位小数像素坐标，容许文本舍入与位姿精度引起的误差。
    max_error = float(np.max(errors))
    _require(max_error <= 0.001, f"COLMAP 最大重投影偏差 {max_error:.6g} 像素超出导出精度")
    return {"track_entries": len(tracks), "max_reprojection_error_px": max_error}


def build_lightweight_colmap_bundle(out_dir: Path | str) -> dict[str, Any]:
    """用公开 COLMAP 导出生成 4 相机、48 点、无图像副本的轻量数据束并返回文件收据。"""
    bundle_root = Path(out_dir)
    _require(not bundle_root.exists() or bundle_root.is_dir(), f"COLMAP 数据束输出路径不是目录: {bundle_root}", ValueError)
    ledger = CausalMemoryLedger()
    ledger.publish_submap_pose("sm_gaussian", 0, np.eye(4, dtype=np.float64), published_ns=0, source="odom")
    width, height = _COLMAP_WIDTH, _COLMAP_HEIGHT
    camera_specs = (("gobs_0", 100, (0.0, 0.0, 0.0), 0.0), ("gobs_1", 200, (0.0, 0.0, 0.0), 0.28),
                    ("gobs_2", 300, (0.18, 0.0, 0.0), -0.24), ("gobs_3", 400, (0.08, 0.10, 0.0), 0.12))
    intrinsics: dict[str, np.ndarray] = {}
    for index, (obs_id, timestamp_ns, translation, yaw_rad) in enumerate(camera_specs):
        ledger.record_observation(ImmutableObservation(
            observation_id=obs_id, timestamp_ns=timestamp_ns, frame_id=f"cam:{index}", submap_id="sm_gaussian",
            rgb_ref=f"refs/{obs_id}.png", T_submap_obs=pose_from_xyz_yaw(translation, yaw_rad),
            metadata={"width": width, "height": height, "camera_convention": "robotics_zup"}))
        focal = _COLMAP_FOCALS[index]
        intrinsics[obs_id] = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    points_world = np.array([[2.5, y, z] for y in np.linspace(-0.6, 0.6, 8) for z in np.linspace(0.25, 1.5, 6)])
    export_colmap_dataset(
        ledger, bundle_root, as_of_ns=1000, pose_revision=0, K=intrinsics, convention="robotics_zup",
        width=width, height=height, hfov_deg=70.0, camera_height_m=0.88, base_dir=bundle_root,
        copy_images=False, depth_stride=8, max_points3d=200, points_world=points_world,
        point_observation_ids=["gobs_0"] * len(points_world), point_pose_revisions=[0] * len(points_world))
    # 公开导出器以原子符号链接发布版本目录；此处落地为普通目录，避免产物内隐藏版本目录。
    if bundle_root.is_symlink():
        resolved = bundle_root.resolve()
        bundle_root.unlink()
        os.replace(resolved, bundle_root)
    relative_files = ("colmap_manifest.json", "sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt")
    files: dict[str, dict[str, Any]] = {}
    for rel in relative_files:
        path = bundle_root / rel
        _require(path.is_file(), f"COLMAP 轻量数据束缺少文件: {rel}", RuntimeError)
        files[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = _read_json_file(bundle_root / "colmap_manifest.json", "colmap_manifest", RuntimeError)
    _require(isinstance(manifest, Mapping) and manifest.get("num_cameras") == manifest.get("num_images") == len(camera_specs)
             and manifest.get("num_points3d") == len(points_world) and manifest.get("copied_images_count") == 0
             and not any((bundle_root / "images").iterdir()), "COLMAP 合成夹具应有 4 相机、4 视图、48 点且无图像副本")
    sparse_dir = bundle_root / "sparse" / "0"
    return {"output_dir": str(bundle_root), "sparse_dir": str(sparse_dir), "source": "independent_synthetic_fixture",
            "verification": _verify_colmap_fixture(sparse_dir, manifest),
            "num_cameras": manifest["num_cameras"], "num_images": manifest["num_images"],
            "num_points3d": manifest["num_points3d"], "copy_images": False,
            "copied_images_count": manifest["copied_images_count"], "colmap_manifest": dict(manifest), "files": files}

def _command_flag_value(command: Sequence[str], flag: str) -> str:
    """提取 TwoDGS 命令中唯一指定参数后面的取值。"""
    positions = [index for index, token in enumerate(command) if token == flag]
    _require(len(positions) == 1 and positions[0] + 1 < len(command), f"TwoDGS planned_dry_run 命令缺少唯一参数 {flag}", ValueError)
    return command[positions[0] + 1]


def check_two_dgs_protocol(colmap_dir: Path | str, out_dir: Path | str, *, iterations: int = _COLMAP_ITERATIONS) -> dict[str, Any]:
    """执行 TwoDGSComparisonRunner 的 planned_dry_run 协议校验，绝不运行外部训练。"""
    _require(isinstance(iterations, int) and not isinstance(iterations, bool) and iterations > 0, "iterations 必须为正整数", ValueError)
    result = TwoDGSComparisonRunner(backend="2dgs", iterations=iterations).run(colmap_dir=colmap_dir, output_dir=out_dir, dry_run=True)
    _require(isinstance(result, Mapping) and result.get("status") == "planned_dry_run",
             f"TwoDGSComparisonRunner 未返回 planned_dry_run: {result!r}", ValueError)
    command = [str(token) for token in result.get("command", ())]
    _require(bool(command) and any(Path(token).name == "train.py" for token in command),
             "TwoDGS planned_dry_run 命令缺少 train.py", ValueError)
    _require(Path(_command_flag_value(command, "-s")).resolve() == Path(colmap_dir).resolve(),
             "TwoDGS 命令的 -s 与 COLMAP 数据束目录不一致", ValueError)
    _require(Path(_command_flag_value(command, "-m")).resolve() == Path(out_dir).resolve(),
             "TwoDGS 命令的 -m 与计划输出目录不一致", ValueError)
    _require(_command_flag_value(command, "--iterations") == str(iterations), "TwoDGS 命令的 --iterations 与请求不一致", ValueError)
    _require(_command_flag_value(command, "--depth_ratio") == "0", "TwoDGS 命令缺少 --depth_ratio 0", ValueError)
    protocol = result.get("protocol")
    _require(isinstance(protocol, Mapping) and protocol.get("backend") == "2dgs" and protocol.get("serial_only") is True
             and bool(protocol.get("forbid_concurrent_gpu_jobs")), "TwoDGS 协议字段不符合 2dgs 串行预算约定", ValueError)
    train_path = Path(command[1])
    boundary = HONEST_BOUNDARY_TRAINING
    if not train_path.is_file():
        boundary = "本机评测环境未安装外部 CUDA 2DGS 仓库 2d-gaussian-splatting，训练入口 train.py 不可用。" + boundary
    return {"status": "planned_dry_run", "backend": "2dgs", "iterations": iterations, "depth_ratio": 0,
            "colmap_dir": str(Path(colmap_dir)), "output_dir": str(Path(out_dir)), "command": command,
            "protocol": protocol, "external_training_executed": False, "train_script_available": train_path.is_file(),
            "honest_boundary": boundary}

def _validate_methods(methods: Any, label: str) -> None:
    """校验六档方法映射完整、方法名与步数一致且指标段齐全。"""
    _require(isinstance(methods, Mapping) and set(methods) == set(DEFAULT_METHODS),
             f"{label}.methods 必须完整包含六档方法: {list(DEFAULT_METHODS)}")
    for name in DEFAULT_METHODS:
        entry = methods[name]
        _require(isinstance(entry, Mapping) and entry.get("method") == name, f"{label}.methods.{name}.method 与键不一致")
        _require(entry.get("opt_steps") == _METHOD_STEPS[name], f"{label}.methods.{name}.opt_steps 应为 {_METHOD_STEPS[name]}")
        _require(all(isinstance(entry.get(key), Mapping) for key in _METHOD_SECTIONS), f"{label}.methods.{name} 缺少指标段")
        _require(isinstance(entry["semantic"].get("available"), bool), f"{label}.methods.{name}.semantic.available 必须为布尔值")

def _validate_frame_split(branch: Mapping[str, Any]) -> None:
    """从二进制收据复核重访与留出边界，避免旧版交错切分混入新评分。"""
    revisit, heldout = branch.get("revisit_frame_indices"), branch.get("heldout_frame_indices")
    _require(isinstance(revisit, list) and isinstance(heldout, list) and revisit and heldout
             and len(revisit) == branch["revisit_frames"] and len(heldout) == branch["heldout_views"],
             "重访与留出清单缺失或数量不符")
    last, first = branch.get("training_max_stamp_ns"), branch.get("heldout_min_stamp_ns")
    _require(type(last) is int and type(first) is int and last < first
             and max(revisit) == branch.get("training_max_scan_seq")
             and min(heldout) == branch.get("heldout_min_scan_seq") and max(revisit) < min(heldout),
             "留出视角必须严格晚于训练帧")


def _validate_recon_payload(payload: Any, *, pose_mode: str, expect_real: bool, expect_synthetic: bool) -> None:
    """按契约校验 C++ 输出：schema、六档方法、可用分支、语义块与数值有限性。"""
    _require(isinstance(payload, Mapping), "C++ 评测输出顶层必须为 JSON 对象")
    _assert_finite_numbers(payload, "cpp")
    _require(payload.get("schema") == RECON_SCHEMA, f"C++ 评测输出 schema 应为 {RECON_SCHEMA}")
    config = payload.get("config")
    _require(isinstance(config, Mapping) and list(config.get("methods", ())) == list(DEFAULT_METHODS), "C++ config.methods 必须为六档方法完整有序列表")
    _require(config.get("pose_mode") == pose_mode, f"C++ config.pose_mode={config.get('pose_mode')!r} 与请求 {pose_mode!r} 不一致")
    real = payload.get("real")
    _require(isinstance(real, Mapping) and isinstance(real.get("available"), bool), "C++ 评测输出缺少 real.available 布尔字段")
    if expect_real:
        _require(real["available"] is True, "C++ 输出 real.available=false，但本次请求了真实观测流")
        branches = real.get("pose_branches")
        _require(isinstance(branches, Mapping) and bool(branches), "C++ 真实分支缺少 pose_branches")
        required = {"online": ("online_pose",), "ref": ("ref_pose",), "both": ("online_pose", "ref_pose")}[pose_mode]
        _require(all(name in branches for name in required), f"C++ 真实分支缺少 {required}")
        for name, branch in branches.items():
            _require(isinstance(branch, Mapping) and branch.get("name") == name, f"real.pose_branches.{name} 缺少分支对象或 name 不一致")
            _validate_methods(branch.get("methods"), f"real.pose_branches.{name}")
            _validate_frame_split(branch)
        if pose_mode == "both":
            for key in ("revisit_frame_indices", "heldout_frame_indices"):
                _require(branches["online_pose"][key] == branches["ref_pose"][key], f"位姿分支的 {key} 不一致")
    else:
        _require(real["available"] is False, "synthetic_only 模式不应产出 real.available=true")
    synthetic = payload.get("synthetic")
    _require(isinstance(synthetic, Mapping) and isinstance(synthetic.get("available"), bool), "C++ 评测输出缺少 synthetic.available 布尔字段")
    _require(not expect_synthetic or synthetic["available"] is True, "C++ 输出 synthetic.available=false，但本次需要合成基准与语义复算")
    if synthetic["available"] is True:
        _require(all(key in synthetic for key in _SYNTHETIC_KEYS), f"synthetic 缺少字段: {_SYNTHETIC_KEYS}")
        _validate_methods(synthetic["methods"], "synthetic")
        _validate_frame_split(synthetic)
        _require(isinstance(synthetic["semantic_observations"], list) and bool(synthetic["semantic_observations"]), "synthetic.semantic_observations 必须为非空列表")
        semantic_cpp = synthetic["semantic_cpp"]
        required_cpp = ("available", "surfaces_evaluated", "surface_top1_agreement_pct", "surface_cross_entropy")
        _require(isinstance(semantic_cpp, Mapping) and all(key in semantic_cpp for key in required_cpp), "synthetic.semantic_cpp 缺少必需字段")
        _require(semantic_cpp["available"] is True, "synthetic.semantic_cpp.available 必须为 true")

def _validate_recon_arguments(*, pose_mode: str, has_stream: bool, has_ref_tum: bool, synthetic: bool, start_frame: int,
                              max_frames: int, base_frames: int, heldout_views: int, revisit_frames: int, voxel_size_m: float) -> None:
    """校验位姿模式、输入来源与窗口/重访/体素参数。"""
    _require(pose_mode in POSE_MODES, f"未知位姿模式: {pose_mode!r}，可选 {POSE_MODES}", ValueError)
    _require(pose_mode not in ("ref", "both") or has_ref_tum, f"--pose-mode {pose_mode} 需要提供 ref_tum", ValueError)
    _require(has_stream or synthetic, "至少提供 stream 或启用 synthetic", ValueError)
    _require(int(start_frame) >= 0 and int(max_frames) > 0 and int(base_frames) >= 0 and int(heldout_views) >= 0 and int(revisit_frames) >= 0,
             "帧窗口与留出/重访帧参数必须非负，且 max_frames 必须为正", ValueError)
    _require(math.isfinite(float(voxel_size_m)) and float(voxel_size_m) > 0.0, "voxel_size_m 必须为正有限数", ValueError)

def _build_recon_argv(binary: Path, *, stream: Path | str | None, ref_tum: Path | str | None, pose_mode: str,
                      start_frame: int, max_frames: int, base_frames: int, heldout_views: int, revisit_frames: int,
                      voxel_size_m: float, synthetic: bool, out_path: Path | str | None) -> list[str]:
    """按契约顺序拼接 eval_gaussian_reconstruction 命令行参数。"""
    argv = [str(binary)]
    for flag, value in (("--stream", stream), ("--ref-tum", ref_tum)):
        if value is not None: argv.extend([flag, str(value)])
    argv.extend(["--pose-mode", pose_mode, "--start-frame", str(int(start_frame)), "--max-frames", str(int(max_frames)),
                 "--base-frames", str(int(base_frames)), "--heldout-views", str(int(heldout_views)),
                 "--revisit-frames", str(int(revisit_frames)), "--voxel-size", str(float(voxel_size_m))])
    if synthetic:
        argv.append("--synthetic")
    if out_path is not None:
        argv.extend(["--out", str(out_path)])
    return argv

def _json_close(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    """递归比较两个 JSON 值；数值按容差比较，布尔与字符串严格相等。"""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_json_close(left[key], right[key], tolerance) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_close(a, b, tolerance) for a, b in zip(left, right))
    return left == right


def run_gaussian_reconstruction(
    binary: Path | str, *, stream: Path | str | None = None, ref_tum: Path | str | None = None, pose_mode: str = "online",
    start_frame: int = 0, max_frames: int = 180, base_frames: int = 120, heldout_views: int = 8, revisit_frames: int = 8,
    voxel_size_m: float = 0.5, synthetic: bool = False, out_path: Path | str | None = None,
    runner: Callable[..., Any] | None = None) -> dict[str, Any]:
    """调用 C++ eval_gaussian_reconstruction 二进制并解析校验契约 JSON；runner 可注入 subprocess.run 替身。"""
    binary_path = Path(binary)
    _require(binary_path.is_file(), f"未找到高斯重建评测二进制: {binary_path}", FileNotFoundError)
    _validate_recon_arguments(pose_mode=pose_mode, has_stream=stream is not None, has_ref_tum=ref_tum is not None,
                              synthetic=synthetic, start_frame=start_frame, max_frames=max_frames, base_frames=base_frames,
                              heldout_views=heldout_views, revisit_frames=revisit_frames, voxel_size_m=voxel_size_m)
    argv = _build_recon_argv(binary_path, stream=stream, ref_tum=ref_tum, pose_mode=pose_mode, start_frame=start_frame,
                             max_frames=max_frames, base_frames=base_frames, heldout_views=heldout_views,
                             revisit_frames=revisit_frames, voxel_size_m=voxel_size_m, synthetic=synthetic, out_path=out_path)
    proc = (runner or subprocess.run)(argv, capture_output=True, text=True, check=False)
    returncode = getattr(proc, "returncode", None)
    if returncode != 0:
        raise ReconstructionRunError(f"eval_gaussian_reconstruction 退出码 {returncode}: {str(getattr(proc, 'stderr', '') or '').strip()}")
    stdout = str(getattr(proc, "stdout", "") or "").strip()
    _require(bool(stdout), "eval_gaussian_reconstruction 未输出 JSON")
    payload = _loads_json(stdout, "eval_gaussian_reconstruction stdout", ReconstructionRunError)
    _validate_recon_payload(payload, pose_mode=pose_mode, expect_real=stream is not None, expect_synthetic=synthetic)
    if out_path is not None:
        out_file = Path(out_path)
        if out_file.is_file():
            raw_payload = _read_json_file(out_file, "C++ --out JSON", ReconstructionRunError)
            _require(_json_close(raw_payload, payload), "C++ --out 文件与 stdout JSON 不一致")
        else:
            atomic_write_json(out_file, payload, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return payload

def _compare_semantic(python_metrics: Mapping[str, Any], cpp_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """对比 Python 复算与 C++ semantic_cpp，超差时抛错并返回收据。"""
    _require(cpp_metrics.get("available") is True, "synthetic.semantic_cpp.available=false，无法完成 C++/Python 语义一致性对照", ValueError)
    evaluated = cpp_metrics.get("surfaces_evaluated")
    _require(isinstance(evaluated, int) and not isinstance(evaluated, bool), "synthetic.semantic_cpp.surfaces_evaluated 必须为整数", ValueError)
    _require(evaluated == python_metrics["surfaces_evaluated"] == python_metrics["surfaces_total"] > 0
             and cpp_metrics.get("surfaces_with_evidence") == evaluated,
             f"语义对照 surfaces_evaluated 不一致: C++={evaluated}, Python={python_metrics['surfaces_evaluated']}", ValueError)
    cpp_agreement = float(cpp_metrics.get("surface_top1_agreement_pct", math.nan))
    cpp_ce = float(cpp_metrics.get("surface_cross_entropy", math.nan))
    _require(math.isfinite(cpp_agreement) and math.isfinite(cpp_ce), "synthetic.semantic_cpp 语义指标必须为有限数值", ValueError)
    agreement_diff = cpp_agreement - python_metrics["surface_top1_agreement_pct"]
    ce_diff = cpp_ce - python_metrics["surface_cross_entropy"]
    _require(abs(agreement_diff) <= SEMANTIC_TOP1_TOLERANCE_PCT and abs(ce_diff) <= SEMANTIC_CE_TOLERANCE,
             f"语义复算与 C++ 不一致: Top-1 差 {agreement_diff:.6g} pct, 交叉熵差 {ce_diff:.6g}", ValueError)
    return {"consistent": True, "cpp_surfaces_evaluated": evaluated, "surfaces_evaluated_diff": 0,
            "cpp_surface_top1_agreement_pct": cpp_agreement, "top1_agreement_diff_pct": agreement_diff,
            "cpp_surface_cross_entropy": cpp_ce, "cross_entropy_diff": ce_diff,
            "top1_tolerance_pct": SEMANTIC_TOP1_TOLERANCE_PCT, "cross_entropy_tolerance": SEMANTIC_CE_TOLERANCE}

def _remove_path(path: Path) -> None:
    """清理临时或新发布产物：符号链接/文件直接删除，普通目录递归删除。"""
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir(): shutil.rmtree(path, ignore_errors=True)


def evaluate_gaussian_surface_reconstruction(
    out_dir: Path | str, *, build_dir: Path | str | None = None, binary: Path | str | None = None,
    run_dir: Path | str | None = None, stream: Path | str | None = None, ref_tum: Path | str | None = None,
    pose_mode: str = "online", start_frame: int = 0, max_frames: int = 180, base_frames: int = 120,
    heldout_views: int = 8, revisit_frames: int = 8, voxel_size_m: float = 0.5, synthetic_only: bool = False,
    colmap_iterations: int = _COLMAP_ITERATIONS, runner: Callable[..., Any] | None = None) -> dict[str, Any]:
    """编排清单强校验、C++ 六档对照、语义复算、COLMAP 数据束与 2DGS dry-run 并原子发布产物。"""
    out_path = Path(out_dir).resolve()
    _require(not out_path.exists() or out_path.is_dir(), f"输出路径不是目录: {out_path}", ValueError)
    _require(build_dir is not None or binary is not None, "必须提供 binary 或 build_dir", ValueError)
    binary_path = Path(binary) if binary is not None else Path(build_dir) / "eval_gaussian_reconstruction"
    _require(binary_path.is_file(), f"未找到 eval_gaussian_reconstruction 二进制: {binary_path}", FileNotFoundError)
    _require(isinstance(colmap_iterations, int) and not isinstance(colmap_iterations, bool) and colmap_iterations > 0,
             "colmap_iterations 必须为正整数", ValueError)
    if synthetic_only:
        _require(stream is None and ref_tum is None, "synthetic_only 模式不能同时指定 stream 或 ref_tum", ValueError)
        _require(pose_mode == "online", "synthetic_only 模式仅支持 pose_mode=online", ValueError)
    else:
        _require(run_dir is not None, "真实模式必须提供 run_dir 以严格校验 run_manifest.json；仅合成基准请使用 synthetic_only", ValueError)
    _validate_recon_arguments(pose_mode=pose_mode, has_stream=not synthetic_only, has_ref_tum=ref_tum is not None, synthetic=True,
                              start_frame=start_frame, max_frames=max_frames, base_frames=base_frames, heldout_views=heldout_views,
                              revisit_frames=revisit_frames, voxel_size_m=voxel_size_m)
    run_path = Path(run_dir).resolve() if run_dir is not None else None
    ref_path = Path(ref_tum).resolve() if ref_tum is not None else None
    stream_info = ref_info = None
    stream_path: Path | None = None
    if synthetic_only:
        manifest_info: dict[str, Any] = {"verified": False, "skipped_reason": "synthetic_only"}
    else:
        assert run_path is not None
        manifest_info = verify_run_manifest(run_path)
        bound, bound_path = manifest_info["observations_umcobs"], run_path / _OBSERVATIONS_NAME
        stream_path = bound_path if stream is None else Path(stream).resolve()
        if stream_path == bound_path.resolve():
            stream_sha, stream_bytes = bound["sha256"], bound["bytes"]
        else:
            _require(stream_path.is_file(), f"显式观测流不存在: {stream_path}", FileNotFoundError)
            stream_sha, stream_bytes = sha256_file(stream_path), stream_path.stat().st_size
            _require(stream_sha == bound["sha256"] and stream_bytes == bound["bytes"],
                     "显式 stream 与 run_manifest 绑定的 observations.umcobs 不一致", ManifestVerificationError)
        stream_info = {"path": str(stream_path), "sha256": stream_sha, "bytes": stream_bytes}
        if ref_path is not None:
            _require(ref_path.is_file(), f"参考 TUM 轨迹不存在: {ref_path}", FileNotFoundError)
            ref_info = {"path": str(ref_path), "sha256": sha256_file(ref_path), "bytes": ref_path.stat().st_size}
    binary_info = {"path": str(binary_path), "sha256": sha256_file(binary_path), "bytes": binary_path.stat().st_size}
    request = {"binary": str(binary_path), "run_dir": str(run_path) if run_path is not None else None,
               "stream": str(stream_path) if stream_path is not None else None,
               "ref_tum": str(ref_path) if ref_path is not None else None, "pose_mode": pose_mode,
               "start_frame": int(start_frame), "max_frames": int(max_frames), "base_frames": int(base_frames),
               "heldout_views": int(heldout_views), "revisit_frames": int(revisit_frames), "voxel_size_m": float(voxel_size_m),
               "synthetic_only": bool(synthetic_only), "colmap_iterations": int(colmap_iterations)}
    pre_existing = {entry.name for entry in out_path.iterdir()} if out_path.exists() else None
    effective_stream = None if synthetic_only else stream_path
    raw_path = out_path / _RAW_OUTPUT_NAME
    run_args = {"stream": effective_stream, "ref_tum": ref_path, "pose_mode": pose_mode, "start_frame": start_frame,
                "max_frames": max_frames, "base_frames": base_frames, "heldout_views": heldout_views,
                "revisit_frames": revisit_frames, "voxel_size_m": voxel_size_m}
    command = _build_recon_argv(binary_path, synthetic=True, out_path=raw_path, **run_args)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        payload = run_gaussian_reconstruction(binary_path, synthetic=True, out_path=raw_path, runner=runner, **run_args)
        synthetic = payload["synthetic"]
        semantic_python = semantic_projection_consistency(synthetic["semantic_observations"], cpp_classes=synthetic["semantic_classes"])
        semantic_python["cpp_comparison"] = _compare_semantic(semantic_python, synthetic["semantic_cpp"])
        # 六档仅改变渲染和几何外观参数，像素指标各异，表面语义统计应来自同一批证据。
        for name, method in synthetic["methods"].items():
            for key in ("surfaces_with_evidence", "surfaces_evaluated", "surface_top1_agreement_pct", "surface_cross_entropy"):
                _require(method["semantic"].get(key) == synthetic["semantic_cpp"][key], f"{name} 的 {key} 与 semantic_cpp 不一致")
        colmap_dir, planned_dir = out_path / _COLMAP_BUNDLE_DIR, out_path / _TWO_DGS_PLANNED_DIR
        bundle = build_lightweight_colmap_bundle(colmap_dir)
        dry_run = check_two_dgs_protocol(colmap_dir, planned_dir, iterations=colmap_iterations)
        dry_run["colmap_bundle"] = bundle
        atomic_write_json(out_path / "colmap_dry_run.json", dry_run, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        artifact_files: dict[str, dict[str, Any]] = {}
        for rel in (_RAW_OUTPUT_NAME, "colmap_dry_run.json", "colmap/colmap_manifest.json",
                    "colmap/sparse/0/cameras.txt", "colmap/sparse/0/images.txt", "colmap/sparse/0/points3D.txt"):
            artifact_path = out_path / rel
            _require(artifact_path.is_file(), f"评测产物缺失: {rel}", RuntimeError)
            artifact_files[rel] = {"sha256": sha256_file(artifact_path), "bytes": artifact_path.stat().st_size}
        boundaries = ([HONEST_BOUNDARY_SYNTHETIC_ONLY] if synthetic_only else []) + [
            dry_run["honest_boundary"], HONEST_BOUNDARY_SEMANTICS, HONEST_BOUNDARY_WINDOW]
        metrics = {
            "schema": EVAL_SCHEMA, "mode": "synthetic_only" if synthetic_only else "real",
            "inputs": {"manifest": manifest_info, "binary": binary_info, "stream": stream_info, "ref_tum": ref_info,
                       "run_dir": str(run_path) if run_path is not None else None, "pose_mode": pose_mode,
                       "command": command, "request": request},
            "cpp": payload, "semantic_python": semantic_python, "colmap_dry_run": dry_run,
            "honest_boundaries": boundaries,
            "artifacts": {"metrics_json": "metrics.json", "colmap_dry_run_json": "colmap_dry_run.json",
                          "reconstruction_json": _RAW_OUTPUT_NAME, "colmap_bundle_dir": _COLMAP_BUNDLE_DIR,
                          "two_dgs_planned_output_dir": _TWO_DGS_PLANNED_DIR, "files": artifact_files}}
        _assert_finite_numbers(metrics, "metrics")
        atomic_write_json(out_path / "metrics.json", metrics, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return metrics
    except BaseException:
        if pre_existing is None:
            shutil.rmtree(out_path, ignore_errors=True)
        else:
            for entry in out_path.iterdir():
                if entry.name not in pre_existing:
                    _remove_path(entry)
        raise
