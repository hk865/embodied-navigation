"""多传感器重投影离线评测：C++ 工具调用、同跑清单绑定、参考位姿对齐与原子指标输出。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .observation_eval import align_gt_tum_to_slam_world, sha256_file
from ..backend.baseline_benchmark import gt_has_valid_orientation, load_tum_trajectory

# C++ 工具名、观测流契约文件名与评测 schema 标识。
BINARY_NAME = "eval_multisensor_reprojection"
STREAM_FILE_NAME = "observations.umcobs"
SUMMARY_FILE_NAME = "observations.umcobs.summary.json"
AFT_TRAJECTORY_FILE_NAME = "aft_mapped_to_init.tum"
VIO_TRAJECTORY_FILE_NAME = "post_vio_odometry.tum"
MANIFEST_FILE_NAME = "run_manifest.json"
REFERENCE_TUM_FILE_NAME = "reference_imu_in_slam_world.tum"
TOOL_SCHEMA = "multisensor_reprojection.v1"
EVAL_SCHEMA = "multisensor_reprojection_eval.v1"
MATCH_MODES = ("same_voxel_nearest", "predictive_occlusion_dda")
FILTER_MODES = ("verified_or_active", "verified_only")
POSE_SOURCES = ("online_pose", "ref_pose")
# 工具兼容模式简写，输出键统一映射为全称。
_MODE_ALIASES = {"same_voxel": "same_voxel_nearest", "predictive": "predictive_occlusion_dda"}
_MANIFEST_CORE_FILES = frozenset((
    STREAM_FILE_NAME, SUMMARY_FILE_NAME, AFT_TRAJECTORY_FILE_NAME, VIO_TRAJECTORY_FILE_NAME))
_ROLE_CANONICAL_NAMES = {"stream": STREAM_FILE_NAME, "summary": SUMMARY_FILE_NAME,
                         "aft": AFT_TRAJECTORY_FILE_NAME, "vio": VIO_TRAJECTORY_FILE_NAME}

def _require_int(value: object, name: str, *, minimum: int) -> int:
    """校验严格整数参数（拒绝布尔值）并检查下界。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数")
    return value

def _require_finite(value: object, name: str, *, minimum: float, strict: bool = False) -> float:
    """校验有限数值参数并检查下界；strict 为真时要求严格大于下界。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为有限数值")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须为有限数值")
    if number <= minimum if strict else number < minimum:
        raise ValueError(f"{name} 必须{'大于' if strict else '不小于'} {minimum}")
    return number

def _normalize_selection(value: str | Sequence[str] | None, allowed: tuple[str, ...],
                         aliases: dict[str, str], name: str) -> list[str] | None:
    """规整 all、逗号字符串或序列；all 返回 None 表示沿用工具默认全选。"""
    if value is None:
        return None
    if isinstance(value, str):
        raw_tokens = value.split(",")
    else:
        try:
            items = list(value)
        except TypeError as exc:
            raise ValueError(f"{name} 必须为字符串或字符串序列") from exc
        if not all(isinstance(item, str) for item in items):
            raise ValueError(f"{name} 的每个元素必须为字符串")
        raw_tokens = [token for item in items for token in item.split(",")]
    tokens = [token.strip() for token in raw_tokens if token.strip()]
    if not tokens:
        raise ValueError(f"{name} 不能为空")
    if "all" in tokens:
        if len(tokens) != 1:
            raise ValueError(f"{name} 中 all 不能与其他取值混用")
        return None
    normalized: list[str] = []
    for token in tokens:
        canonical = aliases.get(token, token)
        if canonical not in allowed:
            raise ValueError(f"未知的 {name} 取值: {token}")
        if canonical not in normalized:
            normalized.append(canonical)
    return normalized

def run_eval_multisensor_reprojection(
    bin_path: Path | str, stream_path: Path | str, *, ref_tum_path: Path | str | None = None,
    warmup: int = 5, stride: int = 1, modes: str | Sequence[str] | None = None,
    filters: str | Sequence[str] | None = None, poses: str | Sequence[str] | None = None,
    allow_constant_ref: bool = False, allow_legacy_v1: bool = False, max_surfaces: int = 0,
    retain_radius_m: float = 0.0, max_ref_gap_s: float = 0.5,
) -> dict:
    """调用 C++ eval_multisensor_reprojection 并解析单行紧凑 JSON 输出。"""
    warmup_value = _require_int(warmup, "warmup", minimum=0)
    stride_value = _require_int(stride, "stride", minimum=1)
    max_surfaces_value = _require_int(max_surfaces, "max_surfaces", minimum=0)
    retain_value = _require_finite(retain_radius_m, "retain_radius_m", minimum=0.0)
    gap_value = _require_finite(max_ref_gap_s, "max_ref_gap_s", minimum=0.0, strict=True)
    modes_value = _normalize_selection(modes, MATCH_MODES, _MODE_ALIASES, "modes")
    filters_value = _normalize_selection(filters, FILTER_MODES, {}, "filters")
    poses_value = _normalize_selection(poses, POSE_SOURCES, {}, "poses")
    binary = Path(bin_path)
    if not binary.is_file():
        raise FileNotFoundError(f"评测二进制不存在: {binary}")
    argv = [str(binary), "--stream", str(stream_path)]
    if ref_tum_path is not None:
        argv.extend(["--ref-tum", str(ref_tum_path)])
    argv.extend(["--warmup", str(warmup_value), "--stride", str(stride_value),
                 "--max-surfaces", str(max_surfaces_value),
                 "--retain-radius-m", repr(retain_value)])
    if modes_value is not None:
        argv.extend(["--modes", ",".join(modes_value)])
    if filters_value is not None:
        argv.extend(["--filters", ",".join(filters_value)])
    if poses_value is not None:
        argv.extend(["--poses", ",".join(poses_value)])
    if allow_constant_ref:
        argv.append("--allow-constant-ref")
    argv.extend(["--max-ref-gap-s", repr(gap_value)])
    if allow_legacy_v1:
        argv.append("--allow-legacy-v1")
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"eval_multisensor_reprojection 退出码 {proc.returncode}: {detail}")
    try:
        payload = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"eval_multisensor_reprojection 输出不是合法 JSON: {proc.stdout!r}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("eval_multisensor_reprojection 输出必须是 JSON 对象")
    if payload.get("schema") != TOOL_SCHEMA:
        raise RuntimeError(
            f"eval_multisensor_reprojection 输出 schema 必须为 {TOOL_SCHEMA}，"
            f"实际为 {payload.get('schema')!r}")
    return payload

def _manifest_name(raw: object) -> str:
    """提取清单条目的规范文件名，仅保留路径末段用于核心角色绑定。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("run_manifest 文件名必须为非空字符串")
    name = Path(raw.strip().replace("\\", "/")).name
    if not name:
        raise ValueError(f"run_manifest 文件名非法: {raw!r}")
    return name

def _manifest_digest(name: str, value: object) -> str:
    """从清单条目提取并校验 64 位十六进制 sha256，忽略 bytes/lines 等附加元数据。"""
    if isinstance(value, str):
        raw_digest = value
    elif isinstance(value, dict) and "sha256" in value:
        raw_digest = value["sha256"]
    else:
        raise ValueError(f"run_manifest 条目 {name} 必须为对象或 sha256 字符串")
    if not isinstance(raw_digest, str):
        raise ValueError(f"run_manifest 条目 {name} 的 sha256 必须为字符串")
    digest = raw_digest.strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"run_manifest 条目 {name} 的 sha256 不是 64 位十六进制")
    return digest

def _collect_manifest_digests(manifest: dict) -> dict[str, str]:
    """从 files 映射/列表、顶层 sha256 映射与扁平映射中收集四个核心文件摘要。"""
    entries: dict[str, str] = {}
    def record(raw_name: object, raw_value: object) -> None:
        name = _manifest_name(raw_name)
        if name not in _MANIFEST_CORE_FILES:
            return
        digest = _manifest_digest(name, raw_value)
        previous = entries.get(name)
        if previous is not None and previous != digest:
            raise ValueError(f"run_manifest 对 {name} 给出冲突的 sha256")
        entries[name] = digest
    files = manifest.get("files")
    if files is not None:
        if isinstance(files, dict):
            for raw_name, raw_value in files.items():
                record(raw_name, raw_value)
        elif isinstance(files, list):
            for index, item in enumerate(files):
                if not isinstance(item, dict):
                    raise ValueError(f"run_manifest files 第 {index} 项必须为对象")
                record(item.get("path") or item.get("name"), item)
        else:
            raise ValueError("run_manifest files 必须为映射或列表")
    if "sha256" in manifest:
        sha_map = manifest["sha256"]
        if not isinstance(sha_map, dict):
            raise ValueError("run_manifest 顶层 sha256 必须为映射")
        for raw_name, raw_value in sha_map.items():
            record(raw_name, raw_value)
    for raw_name, raw_value in manifest.items():
        if raw_name not in {"files", "sha256"}:
            record(raw_name, raw_value)
    return entries

def _verify_manifest(manifest_path: Path, role_paths: dict[str, Path | None], *,
                     allow_missing_manifest: bool) -> tuple[dict | None, dict[str, str]]:
    """核对同跑清单四个核心文件；返回清单信息与实际摘要缓存，清单缺失仅诊断模式放行。"""
    if not manifest_path.exists():
        if allow_missing_manifest:
            return None, {}
        raise FileNotFoundError(
            f"缺少同跑清单 {MANIFEST_FILE_NAME}: {manifest_path}；"
            "正式评分必须绑定同跑清单，诊断运行需显式启用 allow_missing_manifest")
    if not manifest_path.is_file():
        raise ValueError(f"run_manifest 路径不是普通文件: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"run_manifest 读取或解析失败: {manifest_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("run_manifest 顶层必须为 JSON 对象")
    entries = _collect_manifest_digests(payload)
    cached: dict[str, str] = {}
    for role in ("stream", "summary", "aft", "vio"):
        canonical = _ROLE_CANONICAL_NAMES[role]
        expected = entries.get(canonical)
        if expected is None:
            raise ValueError(f"run_manifest 缺少核心条目 {canonical}")
        actual_path = role_paths.get(role)
        if actual_path is None or not actual_path.is_file():
            raise ValueError(f"run_manifest 存在但缺少 {canonical} 对应的实际文件，无法完成绑定校验")
        actual = sha256_file(actual_path).strip().lower()
        if actual != expected:
            raise ValueError(f"run_manifest 条目 {canonical} 的 sha256 与 {actual_path} 实际内容不匹配")
        cached[role] = actual
    info = {"path": str(manifest_path), "sha256": sha256_file(manifest_path).strip().lower(),
            "verified": True}
    return info, cached

def _validate_summary(summary: dict, *, stream_path: Path) -> None:
    """校验摘要基本字段类型与文件名一致性；流健康另由六项条件判定。"""
    written = summary.get("stream_frames_written")
    if type(written) is not int or written < 1:
        raise ValueError("观测流摘要 stream_frames_written 必须为正整数")
    for key in ("summary_ok", "flush_ok", "worker_failed", "in_progress"):
        if key not in summary:
            raise ValueError(f"观测流摘要缺少 {key}")
        if type(summary[key]) is not bool:
            raise ValueError(f"观测流摘要 {key} 必须为布尔值")
    if "worker_error" in summary and not isinstance(summary["worker_error"], str):
        raise ValueError("观测流摘要 worker_error 必须为字符串")
    rejected = summary.get("frames_rejected_or_failed")
    if type(rejected) is not int or rejected < 0:
        raise ValueError("观测流摘要 frames_rejected_or_failed 必须为非负整数")
    for key in ("frames_observed", "frames_enqueued", "frames_committed", "frames_aborted",
                "frames_rejected", "frames_worker_failed", "frames_failed", "frames_unconsumed"):
        if key in summary and (type(summary[key]) is not int or summary[key] < 0):
            raise ValueError(f"观测流摘要 {key} 必须为非负整数")
    if "stream_path" in summary:
        recorded = summary["stream_path"]
        if not isinstance(recorded, str) or not recorded.strip():
            raise ValueError("观测流摘要 stream_path 必须为非空字符串")
        if Path(recorded).name != Path(stream_path).name:
            raise ValueError(
                f"观测流摘要 stream_path 文件名为 {Path(recorded).name}，"
                f"与待评测观测流 {Path(stream_path).name} 不一致")

def _validate_output_targets(input_paths: list[Path], outputs: dict[str, Path]) -> None:
    """写入前拒绝输出与输入重合、输出互为别名或输出路径为目录。"""
    input_real = {os.path.realpath(path) for path in input_paths}
    seen: dict[str, str] = {}
    for name, target in outputs.items():
        if target.exists() and not target.is_file():
            raise ValueError(f"输出 {name} 不是普通文件路径: {target}")
        real = os.path.realpath(target)
        if real in input_real:
            raise ValueError(f"输出 {name} 与输入路径重合: {target}")
        for other_name, other_real in seen.items():
            if real == other_real:
                raise ValueError(f"输出 {name} 与输出 {other_name} 互为别名")
        seen[name] = real

def _reserve_pending_path(target: Path) -> Path:
    """在目标同目录预留隐藏临时路径，供参考轨迹全部通过后再原子发布。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".pending",
                                    dir=str(target.parent))
    os.close(handle)
    Path(name).unlink()
    return Path(name)

def _write_temp_json(target: Path, payload: dict) -> Path:
    """把指标 JSON 写入同目录隐藏临时文件，返回路径供后续 os.replace 发布。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                                    dir=str(target.parent))
    os.close(handle)
    temp_path = Path(name)
    try:
        temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except BaseException:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return temp_path

def _validate_predictions(predictions: dict, *, warmup: int, expected_frames: int) -> None:
    """校验工具返回的预测树结构与帧计数，拒绝不完整或与摘要不符的成绩。"""
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("评测结果 predictions 必须为非空对象")
    expected_evaluated = max(0, expected_frames - warmup)
    for pose_source, filter_arms in predictions.items():
        if not isinstance(filter_arms, dict) or not filter_arms:
            raise ValueError(f"评测结果 {pose_source} 必须为非空对象")
        for filter_mode, mode_arms in filter_arms.items():
            if not isinstance(mode_arms, dict) or not mode_arms:
                raise ValueError(f"评测结果 {pose_source}/{filter_mode} 必须为非空对象")
            for match_mode, metrics in mode_arms.items():
                label = f"{pose_source}/{filter_mode}/{match_mode}"
                if not isinstance(metrics, dict):
                    raise ValueError(f"评测结果 {label} 必须为对象")
                evaluated = metrics.get("frames_evaluated")
                ingested = metrics.get("frames_ingested")
                if type(evaluated) is not int or evaluated < 0:
                    raise ValueError(f"评测结果 {label} 的 frames_evaluated 必须为非负整数")
                if type(ingested) is not int or ingested < 0:
                    raise ValueError(f"评测结果 {label} 的 frames_ingested 必须为非负整数")
                if ingested != expected_frames:
                    raise ValueError(f"评测结果 {label} frames_ingested={ingested} "
                                     f"与摘要 stream_frames_written={expected_frames} 不一致")
                if evaluated != expected_evaluated:
                    raise ValueError(
                        f"评测结果 {label} frames_evaluated={evaluated} 与预期 {expected_evaluated} 不一致")

def evaluate_multisensor_reprojection_run(
    run_dir: Path | str, gt_tum_path: Path | str, calib_json_path: Path | str,
    umc_build_dir: Path | str, out_metrics_path: Path | str, *, dataset: str | None = None,
    warmup: int = 5, stride: int = 1, max_diff_s: float = 0.05,
    scoring_as_of_ns: int | None = None, out_ref_tum_path: Path | str | None = None,
    stream_path: Path | str | None = None, aft_tum_path: Path | str | None = None,
    allow_constant_ref: bool = False, allow_legacy_v1: bool = False,
    allow_missing_manifest: bool = False, modes: str | Sequence[str] | None = None,
    filters: str | Sequence[str] | None = None, poses: str | Sequence[str] | None = None,
    max_surfaces: int = 0, retain_radius_m: float = 0.0,
) -> dict:
    """聚合一次回放的多传感器预测指标：校验清单与摘要、对齐参考轨迹并原子发布产物。"""
    run_path, gt_path = Path(run_dir), Path(gt_tum_path)
    calib_path, out_path = Path(calib_json_path), Path(out_metrics_path)
    warmup_value = _require_int(warmup, "warmup", minimum=0)
    stride_value = _require_int(stride, "stride", minimum=1)
    max_surfaces_value = _require_int(max_surfaces, "max_surfaces", minimum=0)
    retain_value = _require_finite(retain_radius_m, "retain_radius_m", minimum=0.0)
    modes_value = _normalize_selection(modes, MATCH_MODES, _MODE_ALIASES, "modes")
    filters_value = _normalize_selection(filters, FILTER_MODES, {}, "filters")
    poses_value = _normalize_selection(poses, POSE_SOURCES, {}, "poses")
    binary = Path(umc_build_dir) / BINARY_NAME
    if not binary.is_file():
        raise FileNotFoundError(f"未找到评测二进制: {binary}")
    resolved_stream = Path(stream_path) if stream_path is not None else run_path / STREAM_FILE_NAME
    summary_path = Path(f"{resolved_stream}.summary.json")
    aft_path = Path(aft_tum_path) if aft_tum_path is not None else run_path / AFT_TRAJECTORY_FILE_NAME
    vio_candidate = run_path / VIO_TRAJECTORY_FILE_NAME
    vio_path = vio_candidate if vio_candidate.is_file() else None
    manifest_path = run_path / MANIFEST_FILE_NAME
    for label, path in (("观测流", resolved_stream), ("观测流摘要", summary_path),
                        ("主轨迹", aft_path), ("GT 轨迹", gt_path), ("标定收据", calib_path)):
        if not path.is_file():
            raise FileNotFoundError(f"缺少{label}文件: {path}")
    ref_path = (Path(out_ref_tum_path) if out_ref_tum_path is not None
                else out_path.with_name(REFERENCE_TUM_FILE_NAME))
    inputs = [gt_path, calib_path, resolved_stream, summary_path, aft_path, binary]
    if vio_path is not None:
        inputs.append(vio_path)
    if manifest_path.is_file():
        inputs.append(manifest_path)
    _validate_output_targets(inputs, {"out_metrics": out_path, "out_ref_tum": ref_path})
    role_paths: dict[str, Path | None] = {
        "stream": resolved_stream, "summary": summary_path, "aft": aft_path, "vio": vio_path}
    manifest_info, cached = _verify_manifest(
        manifest_path, role_paths, allow_missing_manifest=allow_missing_manifest)
    role_digests: dict[str, str] = {}
    for role in ("stream", "summary", "aft", "vio"):
        path = role_paths[role]
        if path is not None:
            role_digests[role] = cached.get(role) or sha256_file(path).strip().lower()
    if not summary_path.is_file():
        raise FileNotFoundError(f"缺少观测流摘要: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"观测流摘要读取或解析失败: {summary_path}") from exc
    if not isinstance(summary, dict) or not summary:
        raise ValueError("观测流摘要必须是非空 JSON 对象")
    _validate_summary(summary, stream_path=resolved_stream)
    stream_healthy = bool(
        summary["summary_ok"] is True and summary["flush_ok"] is True
        and summary["worker_failed"] is False and summary.get("worker_error", "") == ""
        and summary["in_progress"] is False and summary["frames_rejected_or_failed"] == 0)
    expected_frames = summary["stream_frames_written"]
    _, _, gt_quats = load_tum_trajectory(gt_path)
    can_ref = gt_has_valid_orientation(gt_quats)
    ref_existed = ref_path.is_file()
    pending_ref: Path | None = None
    metrics_temp: Path | None = None
    published_ref = False
    try:
        if can_ref:
            pending_ref = _reserve_pending_path(ref_path)
            alignment = align_gt_tum_to_slam_world(
                aft_path, gt_path, calib_path, pending_ref,
                dataset=dataset, scoring_as_of_ns=scoring_as_of_ns, max_diff_s=max_diff_s)
            if not isinstance(alignment, dict):
                raise RuntimeError("参考位姿对齐结果必须为对象")
            alignment = {**alignment, "out_ref_tum": str(ref_path)}
            disabled_reason = None
            poses_for_tool = poses_value
        else:
            disabled_reason = "missing_gt_orientation"
            alignment = {"out_ref_tum": None, "ref_pose_disabled_reason": disabled_reason}
            poses_for_tool = ["online_pose"]
        tool_payload = run_eval_multisensor_reprojection(
            binary, resolved_stream, ref_tum_path=pending_ref if can_ref else None,
            warmup=warmup_value, stride=stride_value,
            modes=modes_value, filters=filters_value, poses=poses_for_tool,
            allow_constant_ref=allow_constant_ref, allow_legacy_v1=allow_legacy_v1,
            max_surfaces=max_surfaces_value, retain_radius_m=retain_value)
        config = tool_payload.get("config")
        predictions = tool_payload.get("results")
        if not isinstance(config, dict):
            raise RuntimeError("评测工具输出缺少 config 对象")
        if not isinstance(predictions, dict):
            raise RuntimeError("评测工具输出缺少 results 对象")
        _validate_predictions(predictions, warmup=warmup_value, expected_frames=expected_frames)
        inputs_sha256 = {"stream": role_digests["stream"], "summary": role_digests["summary"],
                         "aft_tum": role_digests["aft"]}
        if "vio" in role_digests:
            inputs_sha256["vio_tum"] = role_digests["vio"]
        inputs_sha256["gt_tum"] = sha256_file(gt_path).strip().lower()
        inputs_sha256["calib_json"] = sha256_file(calib_path).strip().lower()
        if manifest_info is not None:
            inputs_sha256["manifest"] = manifest_info["sha256"]
        if can_ref:
            inputs_sha256["reference_imu"] = sha256_file(pending_ref).strip().lower()
        official_scorable = bool(
            manifest_info is not None and manifest_info.get("verified") is True
            and not allow_legacy_v1 and stream_healthy and not allow_missing_manifest)
        result = {
            "schema": EVAL_SCHEMA,
            "official_scorable": official_scorable,
            "diagnostic_mode": not official_scorable,
            "run_dir": str(run_path),
            "dataset": dataset,
            "stream_path": str(resolved_stream),
            "observation_summary": summary,
            "manifest": manifest_info,
            "inputs_sha256": inputs_sha256,
            "alignment": alignment,
            "ref_pose_disabled_reason": disabled_reason,
            "config": config,
            "predictions": predictions,
        }
        metrics_temp = _write_temp_json(out_path, result)
        if pending_ref is not None:
            os.replace(pending_ref, ref_path)
            pending_ref = None
            published_ref = True
        os.replace(metrics_temp, out_path)
        metrics_temp = None
        return result
    except BaseException:
        for temp_path in (pending_ref, metrics_temp):
            if temp_path is not None:
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass
        if published_ref and not ref_existed:
            try:
                ref_path.unlink()
            except FileNotFoundError:
                pass
        raise
