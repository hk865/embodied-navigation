"""多视角表面优化离线评测：C++ 工具调用、严格校验、溯源与摘要行。"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from ...common.runtime_io import atomic_write_text, sha256_file, validate_output_targets

# 评测协议版本、四路对照模式与重访桶标签均由冻结设计约定。
SCHEMA_VERSION = "multiview-surface-refinement/v1"
MODES = ("A", "B", "C", "D")
POSE_SOURCES = ("online_pose", "ref_pose")
BUCKET_LABELS = ("1", "2", "3", "5", "10+")
BINARY_NAME = "eval_multiview_refinement"
SUMMARY_SUFFIX = ".summary.json"
AGGREGATE_BUCKET = "all"

# 模式级与桶级数值字段的允许区间；None 表示只约束下界。
_MODE_NUMERIC_RULES = (
    ("total_optimization_ms", 0.0, None),
    ("avg_optimization_ms", 0.0, None),
    ("lidar_coverage_pct", 0.0, 100.0),
    ("lidar_mae_mm", 0.0, None),
    ("lidar_rmse_mm", 0.0, None),
    ("lidar_nis_mean", 0.0, None),
    ("visual_coverage_pct", 0.0, 100.0),
    ("visual_photometric_rmse", 0.0, None),
    ("visual_pixel_rmse", 0.0, None),
    ("visual_mean_zncc", -1.0, 1.0),
    ("visual_nis_mean", 0.0, None),
    ("valid_completeness_pct", 0.0, 100.0),
    ("e_prediction_joint", 0.0, None),
    ("normal_convergence_deg", 0.0, 180.0),
)
_MODE_INT_FIELDS = (
    "frames_evaluated",
    "frames_ingested",
    "optimization_calls",
    "lidar_total_probes",
    "lidar_matched_probes",
    "visual_total_probes",
    "visual_matched_probes",
    "normal_samples",
    "surfaces_tracked",
    "visual_tracks",
)
_BUCKET_INT_FIELDS = (
    "lidar_total",
    "lidar_matched",
    "visual_total",
    "visual_matched",
    "normal_samples",
    "observation_events",
)
_BUCKET_NUMERIC_RULES = (
    ("lidar_mae_mm", 0.0, None),
    ("lidar_rmse_mm", 0.0, None),
    ("visual_photometric_rmse", 0.0, None),
    ("visual_mean_zncc", -1.0, 1.0),
    ("valid_completeness_pct", 0.0, 100.0),
    ("e_prediction_joint", 0.0, None),
    ("normal_convergence_deg", 0.0, 180.0),
)


def _reject_json_constant(token: str):
    """拒绝 Python JSON 解析器默认接受的 NaN/Infinity 常量。"""
    raise ValueError(f"评测输出含非有限 JSON 常量: {token}")


def _require_dict(value, label: str) -> dict:
    """校验 JSON 对象载体。"""
    if not isinstance(value, dict):
        raise ValueError(f"{label} 必须是 JSON 对象")
    return value


def _require_field(mapping: dict, key: str, label: str):
    """读取必填字段，缺失时抛出 ValueError 而非 KeyError。"""
    if key not in mapping:
        raise ValueError(f"{label} 缺少字段 {key}")
    return mapping[key]


def _require_int(value, label: str, *, minimum: int | None = None) -> int:
    """校验非布尔整数及其下界。"""
    if type(value) is not int:
        raise ValueError(f"{label} 必须为整数")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} 不得小于 {minimum}")
    return value


def _require_number(value, label: str, *, minimum: float | None = None,
                    maximum: float | None = None) -> float:
    """校验有限数值及其上下界，拒绝布尔值。"""
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{label} 必须为有限数值")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"{label} 不得小于 {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{label} 不得大于 {maximum}")
    return number


def _require_finite_tree(value, label: str) -> None:
    """递归拒绝任意层级的 NaN/Infinity，覆盖 synthetic 等扩展字段。"""
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite_tree(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_finite_tree(item, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} 含非有限数值")


def _expected_stream_frames(stream_path: Path) -> int | None:
    """读取同目录观测流摘要的写入帧数；摘要不存在时返回 None。"""
    summary_path = Path(f"{stream_path}{SUMMARY_SUFFIX}")
    if not summary_path.exists():
        return None
    if not summary_path.is_file():
        raise ValueError(f"观测流摘要路径不是普通文件: {summary_path}")
    try:
        payload = json.loads(
            summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"观测流摘要不是合法 JSON: {summary_path}") from exc
    summary = _require_dict(payload, "观测流摘要")
    frames = _require_field(summary, "stream_frames_written", "观测流摘要")
    return _require_int(frames, "观测流摘要.stream_frames_written", minimum=0)


def _validate_bucket(bucket, label: str) -> None:
    """校验单个重访桶的计数、匹配守恒与数值边界。"""
    _require_dict(bucket, label)
    for key in _BUCKET_INT_FIELDS:
        _require_int(_require_field(bucket, key, label), f"{label}.{key}", minimum=0)
    for key, minimum, maximum in _BUCKET_NUMERIC_RULES:
        _require_number(
            _require_field(bucket, key, label), f"{label}.{key}",
            minimum=minimum, maximum=maximum)
    if bucket["lidar_matched"] > bucket["lidar_total"]:
        raise ValueError(f"{label} lidar_matched 不得超过 lidar_total")
    if bucket["visual_matched"] > bucket["visual_total"]:
        raise ValueError(f"{label} visual_matched 不得超过 visual_total")


def _validate_mode_metrics(metrics, pose_source: str, mode: str, warmup: int,
                           expected_stream_frames: int | None) -> None:
    """校验单个位姿源下单个模式的全部指标与五个重访桶。"""
    label = f"{pose_source}.{mode}"
    _require_dict(metrics, label)
    for key, expected in (("mode", mode), ("pose_source", pose_source)):
        if _require_field(metrics, key, label) != expected:
            raise ValueError(f"{label}.{key} 必须为 {expected}")
    mode_name = _require_field(metrics, "mode_name", label)
    if not isinstance(mode_name, str) or not mode_name.strip():
        raise ValueError(f"{label}.mode_name 必须为非空字符串")
    for key in _MODE_INT_FIELDS:
        _require_int(_require_field(metrics, key, label), f"{label}.{key}", minimum=0)
    for key, minimum, maximum in _MODE_NUMERIC_RULES:
        _require_number(
            _require_field(metrics, key, label), f"{label}.{key}",
            minimum=minimum, maximum=maximum)
    if metrics["optimization_calls"] <= 0:
        raise ValueError(f"{label}.optimization_calls 必须大于 0")
    if metrics["lidar_matched_probes"] > metrics["lidar_total_probes"]:
        raise ValueError(f"{label} lidar_matched_probes 不得超过 lidar_total_probes")
    if metrics["visual_matched_probes"] > metrics["visual_total_probes"]:
        raise ValueError(f"{label} visual_matched_probes 不得超过 visual_total_probes")
    evaluated = metrics["frames_evaluated"]
    ingested = metrics["frames_ingested"]
    if evaluated + warmup != ingested:
        raise ValueError(
            f"{label} frames_evaluated({evaluated}) + warmup({warmup}) 不等于 frames_ingested({ingested})")
    if expected_stream_frames is not None and ingested != expected_stream_frames:
        raise ValueError(
            f"{label} frames_ingested({ingested}) 与摘要 stream_frames_written({expected_stream_frames}) 不一致")
    buckets = _require_dict(_require_field(metrics, "buckets", label), f"{label}.buckets")
    missing = [item for item in BUCKET_LABELS if item not in buckets]
    if missing:
        raise ValueError(f"{label}.buckets 缺少重访桶: {', '.join(missing)}")
    unknown = sorted(set(buckets) - set(BUCKET_LABELS))
    if unknown:
        raise ValueError(f"{label}.buckets 含未知重访桶: {', '.join(unknown)}")
    for bucket_label in BUCKET_LABELS:
        _validate_bucket(buckets[bucket_label], f"{label}.buckets[{bucket_label}]")


def validate_refinement_metrics(result, expected_stream_frames: int | None = None) -> None:
    """严格校验多视角表面优化评测 JSON 的协议、帧数、桶与数值边界。

    校验失败抛出 ValueError；expected_stream_frames 非空时要求每个模式的
    frames_ingested 与其一致（调用方通常传入 <stream>.summary.json 的
    stream_frames_written）。
    """
    _require_dict(result, "评测结果")
    if _require_field(result, "schema", "评测结果") != SCHEMA_VERSION:
        raise ValueError(f"评测结果 schema 必须为 {SCHEMA_VERSION}")
    warmup = _require_int(_require_field(result, "warmup", "评测结果"), "warmup", minimum=0)
    _require_int(_require_field(result, "stride", "评测结果"), "stride", minimum=1)
    _require_dict(_require_field(result, "synthetic", "评测结果"), "synthetic")
    if expected_stream_frames is not None:
        _require_int(expected_stream_frames, "expected_stream_frames", minimum=0)
    _require_finite_tree(result, "评测结果")
    results = _require_dict(_require_field(result, "results", "评测结果"), "results")
    unknown_pose = sorted(set(results) - set(POSE_SOURCES))
    if unknown_pose:
        raise ValueError(f"results 含未知位姿源: {', '.join(unknown_pose)}")
    for pose_source in POSE_SOURCES:
        if pose_source not in results:
            raise ValueError(f"results 缺少位姿源 {pose_source}")
        arms = results[pose_source]
        if arms is None:
            if pose_source == "online_pose":
                raise ValueError("results.online_pose 不得为 null")
            continue
        arms = _require_dict(arms, f"results.{pose_source}")
        missing = [mode for mode in MODES if mode not in arms]
        if missing:
            raise ValueError(f"results.{pose_source} 缺少模式: {', '.join(missing)}")
        unknown = sorted(set(arms) - set(MODES))
        if unknown:
            raise ValueError(f"results.{pose_source} 含未知模式: {', '.join(unknown)}")
        for mode in MODES:
            _validate_mode_metrics(arms[mode], pose_source, mode, warmup, expected_stream_frames)


def _coverage_pct(matched: int, total: int) -> float:
    """由匹配数与总数计算覆盖率百分比；无探针时记 0。"""
    return 100.0 * matched / total if total > 0 else 0.0


def _row_from_values(metrics: dict, pose_source: str, mode: str, bucket_label: str,
                     values: dict, *, observation_events: int) -> dict:
    """按统一列集合组装摘要行，聚合行与桶行共享同一结构。"""
    return {
        "pose_source": pose_source,
        "mode": mode,
        "mode_name": metrics["mode_name"],
        "bucket": bucket_label,
        "frames_evaluated": metrics["frames_evaluated"],
        "frames_ingested": metrics["frames_ingested"],
        "optimization_calls": metrics["optimization_calls"],
        "total_optimization_ms": metrics["total_optimization_ms"],
        "avg_optimization_ms": metrics["avg_optimization_ms"],
        "surfaces_tracked": metrics["surfaces_tracked"],
        "visual_tracks": metrics["visual_tracks"],
        "lidar_total": values["lidar_total"],
        "lidar_matched": values["lidar_matched"],
        "lidar_coverage_pct": values["lidar_coverage_pct"],
        "lidar_mae_mm": values["lidar_mae_mm"],
        "lidar_rmse_mm": values["lidar_rmse_mm"],
        "lidar_nis_mean": values["lidar_nis_mean"],
        "visual_total": values["visual_total"],
        "visual_matched": values["visual_matched"],
        "visual_coverage_pct": values["visual_coverage_pct"],
        "visual_photometric_rmse": values["visual_photometric_rmse"],
        "visual_pixel_rmse": values["visual_pixel_rmse"],
        "visual_mean_zncc": values["visual_mean_zncc"],
        "visual_nis_mean": values["visual_nis_mean"],
        "valid_completeness_pct": values["valid_completeness_pct"],
        "e_prediction_joint": values["e_prediction_joint"],
        "normal_convergence_deg": values["normal_convergence_deg"],
        "normal_samples": values["normal_samples"],
        "observation_events": observation_events,
    }


def _aggregate_row(metrics: dict, pose_source: str, mode: str) -> dict:
    """把模式级聚合指标映射为 bucket=all 的摘要行。"""
    buckets = metrics["buckets"]
    values = {
        "lidar_total": metrics["lidar_total_probes"],
        "lidar_matched": metrics["lidar_matched_probes"],
        "lidar_coverage_pct": metrics["lidar_coverage_pct"],
        "lidar_mae_mm": metrics["lidar_mae_mm"],
        "lidar_rmse_mm": metrics["lidar_rmse_mm"],
        "lidar_nis_mean": metrics["lidar_nis_mean"],
        "visual_total": metrics["visual_total_probes"],
        "visual_matched": metrics["visual_matched_probes"],
        "visual_coverage_pct": metrics["visual_coverage_pct"],
        "visual_photometric_rmse": metrics["visual_photometric_rmse"],
        "visual_pixel_rmse": metrics["visual_pixel_rmse"],
        "visual_mean_zncc": metrics["visual_mean_zncc"],
        "visual_nis_mean": metrics["visual_nis_mean"],
        "valid_completeness_pct": metrics["valid_completeness_pct"],
        "e_prediction_joint": metrics["e_prediction_joint"],
        "normal_convergence_deg": metrics["normal_convergence_deg"],
        "normal_samples": metrics["normal_samples"],
    }
    events = sum(buckets[label]["observation_events"] for label in BUCKET_LABELS)
    return _row_from_values(
        metrics, pose_source, mode, AGGREGATE_BUCKET, values, observation_events=events)


def _bucket_row(metrics: dict, pose_source: str, mode: str, label: str) -> dict:
    """把单个重访桶映射为摘要行，覆盖率由 matched/total 推导。"""
    bucket = metrics["buckets"][label]
    values = {
        "lidar_total": bucket["lidar_total"],
        "lidar_matched": bucket["lidar_matched"],
        "lidar_coverage_pct": _coverage_pct(bucket["lidar_matched"], bucket["lidar_total"]),
        "lidar_mae_mm": bucket["lidar_mae_mm"],
        "lidar_rmse_mm": bucket["lidar_rmse_mm"],
        "lidar_nis_mean": None,
        "visual_total": bucket["visual_total"],
        "visual_matched": bucket["visual_matched"],
        "visual_coverage_pct": _coverage_pct(bucket["visual_matched"], bucket["visual_total"]),
        "visual_photometric_rmse": bucket["visual_photometric_rmse"],
        "visual_pixel_rmse": None,
        "visual_mean_zncc": bucket["visual_mean_zncc"],
        "visual_nis_mean": None,
        "valid_completeness_pct": bucket["valid_completeness_pct"],
        "e_prediction_joint": bucket["e_prediction_joint"],
        "normal_convergence_deg": bucket["normal_convergence_deg"],
        "normal_samples": bucket["normal_samples"],
    }
    return _row_from_values(
        metrics, pose_source, mode, label, values,
        observation_events=bucket["observation_events"])


def summarize_refinement_rows(result: dict) -> list[dict]:
    """把已校验评测结果展开为扁平行，供报告表格与逐桶对照直接使用。

    先按 POSE_SOURCES、MODES 顺序为每位姿源模式输出一行 bucket="all" 聚合行，
    再按 BUCKET_LABELS 顺序输出 1/2/3/5/10+ 五个重访桶行；所有行共享同一列集合，
    桶行缺失的 NIS 与全像素 RMSE 列以 None 占位，桶覆盖率由 matched/total 推导。
    """
    validate_refinement_metrics(result)
    rows: list[dict] = []
    for pose_source in POSE_SOURCES:
        arms = result["results"][pose_source]
        if arms is None:
            continue
        for mode in MODES:
            metrics = arms[mode]
            rows.append(_aggregate_row(metrics, pose_source, mode))
            rows.extend(_bucket_row(metrics, pose_source, mode, label) for label in BUCKET_LABELS)
    return rows


def _resolve_binary(umc_build_dir) -> Path:
    """定位构建目录下的 eval_multiview_refinement 可执行文件。"""
    binary = Path(umc_build_dir) / BINARY_NAME
    if not binary.is_file():
        raise FileNotFoundError(f"未找到 {BINARY_NAME} 二进制: {binary}")
    return binary


def run_multiview_refinement_eval(
    stream_path,
    out_metrics_path,
    *,
    umc_build_dir,
    ref_tum_path=None,
    warmup: int = 5,
    stride: int = 1,
    timeout_s: float = 1800,
) -> dict:
    """调用 C++ 工具完成多视角表面优化评测，校验后原子写出带溯源指标 JSON。

    提供 ref_tum_path 时传 --pose-source both 并要求 results.ref_pose 为对象；
    未提供时传 --pose-source online 并要求 results.ref_pose 为 null。
    provenance 记录 stream、ref_tum、binary 的路径与 SHA-256 及实际命令数组。
    """
    stream = Path(stream_path)
    out_path = Path(out_metrics_path)
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup 必须为非负整数")
    if type(stride) is not int or stride < 1:
        raise ValueError("stride 必须为正整数")
    timeout_value = _require_number(timeout_s, "timeout_s", minimum=0.0)
    if timeout_value <= 0.0:
        raise ValueError("timeout_s 必须大于 0")
    if not stream.is_file():
        raise FileNotFoundError(f"缺少观测流文件: {stream}")
    ref_path = Path(ref_tum_path) if ref_tum_path is not None else None
    if ref_path is not None and not ref_path.is_file():
        raise FileNotFoundError(f"缺少参考轨迹文件: {ref_path}")
    binary = _resolve_binary(umc_build_dir)
    summary_path = Path(f"{stream}{SUMMARY_SUFFIX}")
    inputs = [stream, summary_path, binary]
    if ref_path is not None:
        inputs.append(ref_path)
    validate_output_targets(inputs, {"out_metrics": out_path})
    expected_frames = _expected_stream_frames(stream)
    argv = [str(binary), "--stream", str(stream)]
    if ref_path is not None:
        argv.extend(["--ref-tum", str(ref_path)])
    argv.extend([
        "--mode", "all",
        "--pose-source", "both" if ref_path is not None else "online",
        "--warmup", str(warmup),
        "--stride", str(stride),
        "--synthetic",
    ])
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, check=False, timeout=timeout_value)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{BINARY_NAME} 超时（timeout_s={timeout_s}）") from exc
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"无法执行 {BINARY_NAME}: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise ValueError(f"{BINARY_NAME} 退出码 {proc.returncode}: {detail}")
    try:
        parsed = json.loads(proc.stdout.strip(), parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise ValueError(f"{BINARY_NAME} 输出不是合法 JSON: {proc.stdout[:200]!r}") from exc
    metrics = _require_dict(parsed, f"{BINARY_NAME} 输出")
    validate_refinement_metrics(metrics, expected_stream_frames=expected_frames)
    if metrics["warmup"] != warmup or metrics["stride"] != stride:
        raise ValueError(
            f"评测结果 warmup/stride={metrics['warmup']}/{metrics['stride']} 与请求 {warmup}/{stride} 不一致")
    ref_arms = metrics["results"]["ref_pose"]
    if ref_path is not None and ref_arms is None:
        raise ValueError("提供参考轨迹时 results.ref_pose 不得为 null")
    if ref_path is None and ref_arms is not None:
        raise ValueError("未提供参考轨迹时 results.ref_pose 必须为 null")
    provenance = {
        "stream": {"path": str(stream), "sha256": sha256_file(stream)},
        "ref_tum": (
            None if ref_path is None
            else {"path": str(ref_path), "sha256": sha256_file(ref_path)}
        ),
        "binary": {"path": str(binary), "sha256": sha256_file(binary)},
        "command": list(argv),
    }
    enriched = dict(metrics)
    enriched["provenance"] = provenance
    content = json.dumps(enriched, indent=2, ensure_ascii=False, allow_nan=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_path, content)
    return enriched
