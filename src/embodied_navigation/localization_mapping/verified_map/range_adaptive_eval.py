"""距离自适应表面几何表示的三模式消融评测：C++ 评测调用、完整性校验与消融汇总。"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from ...common.runtime_io import atomic_write_json, sha256_file

RANGE_ADAPTIVE_MODES = ("fixed_grid_baseline", "intra_voxel_multi_slot", "full_range_adaptive")
RANGE_ADAPTIVE_POSE_SOURCES = ("online_pose", "ref_pose")
RANGE_ADAPTIVE_BUCKETS = ("near", "mid", "far", "all")
EVAL_SCHEMA = "range-adaptive-surfaces-eval/v1"
METRICS_SCHEMA = "range-adaptive-surfaces-metrics/v1"
SUMMARY_SUFFIX = ".summary.json"

HONEST_BOUNDARIES = (
    "因果留出只约束地图观测前缀。预热后先用历史地图评价当前帧，再入库当前帧，不代表在线闭环定位。",
    "online_pose 使用当帧 VIO 后验。ref_pose 使用外部参考位姿，Dynamic01 归档参考轨迹使用独立安装标定和全轨迹刚体对齐。",
    "激光按静态点距激光原点的距离分桶。原点来自截至当前帧的命中射线 origin_I，尚未获得时用 IMU 原点。",
    "三模式含远距联合均按 0.5 m 点面距离阈值匹配，多槽位取同格可用面中的最小绝对残差。"
    "MAE、RMSE 只统计匹配点，须同时看覆盖率。common_lidar 指标仅统计三模式均匹配的相同探针。",
    "远距联合和光束足迹余量依赖体素尺寸、光束散角与测距噪声假设，更换传感器需重新标定。",
    "抖动率为 Verified→Disputed 和 Disputed/Active→Archived 的迁移总次数除以曾验证槽位数。"
    "分子按迁移时、分母按首次验证时的槽位支持点平均距离分桶。比率可超过 100%，下降不代表迁移次数减少。",
    "视觉按历史块中心距当前相机光心的距离分桶。各模式分别筛选和限量采样历史表面关联块，样本可不同。"
    "仅对完整重投影的块统计曝光校正后的块 RMSE 均值、全像素 RMSE 和平均 ZNCC。",
)


def _reject_constant(token: str) -> Any:
    """拒绝 JSON 中的 NaN/Infinity 常量。"""
    raise ValueError(f"JSON 包含非有限常量: {token}")


def _parse_json_strict(text: str, label: str) -> Any:
    """严格解析 JSON 文本并拒绝非有限数值。"""
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{label} 不是合法有限 JSON: {exc}") from exc


def _require_int(value: Any, label: str, *, minimum: int = 0) -> int:
    """校验非负整数（拒绝布尔值）。"""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} 必须为不小于 {minimum} 的整数")
    return value


def _require_number(value: Any, label: str) -> float:
    """校验有限数值（拒绝布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} 必须为有限数值")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} 必须为有限数值")
    return number


def _check_bucket(bucket: Any, label: str) -> None:
    """校验单个距离桶的计数守恒、覆盖率与抖动率自洽。"""
    if not isinstance(bucket, dict):
        raise ValueError(f"{label} 必须为 JSON 对象")
    probes = _require_int(bucket.get("lidar_probes"), f"{label}.lidar_probes")
    matched = _require_int(bucket.get("lidar_matched"), f"{label}.lidar_matched")
    if matched > probes:
        raise ValueError(f"{label} 激光匹配数超过探针总数")
    coverage = _require_number(bucket.get("lidar_coverage_pct"), f"{label}.lidar_coverage_pct")
    expected = 100.0 * matched / probes if probes else 0.0
    if abs(coverage - expected) > 1e-4:
        raise ValueError(f"{label} 激光覆盖率与计数不一致")
    mae = _require_number(bucket.get("lidar_mae_mm"), f"{label}.lidar_mae_mm")
    rmse = _require_number(bucket.get("lidar_rmse_mm"), f"{label}.lidar_rmse_mm")
    if mae < 0.0 or rmse < 0.0:
        raise ValueError(f"{label} 点面误差不得为负")
    if matched == 0 and (mae != 0.0 or rmse != 0.0):
        raise ValueError(f"{label} 无匹配探针时误差必须为零")
    if matched > 0 and rmse + 1e-6 < mae:
        raise ValueError(f"{label} RMSE 不能小于 MAE")
    visual_probes = _require_int(bucket.get("visual_probes"), f"{label}.visual_probes")
    visual_matched = _require_int(bucket.get("visual_matched"), f"{label}.visual_matched")
    if visual_matched > visual_probes:
        raise ValueError(f"{label} 视觉匹配数超过探针总数")
    visual_coverage = _require_number(bucket.get("visual_coverage_pct"),
                                      f"{label}.visual_coverage_pct")
    expected_visual = 100.0 * visual_matched / visual_probes if visual_probes else 0.0
    if abs(visual_coverage - expected_visual) > 1e-4:
        raise ValueError(f"{label} 视觉覆盖率与计数不一致")
    for key in ("visual_patch_rmse", "visual_pixel_rmse", "visual_mean_zncc"):
        _require_number(bucket.get(key), f"{label}.{key}")
    zncc = _require_number(bucket.get("visual_mean_zncc"), f"{label}.visual_mean_zncc")
    if not -1.0 <= zncc <= 1.0:
        raise ValueError(f"{label} 平均 ZNCC 超出 [-1, 1]")
    disputes = _require_int(bucket.get("dispute_events"), f"{label}.dispute_events")
    archives = _require_int(bucket.get("archive_events"), f"{label}.archive_events")
    jitter = _require_int(bucket.get("jitter_events"), f"{label}.jitter_events")
    if jitter != disputes + archives:
        raise ValueError(f"{label} 抖动事件数与 Disputed/Archived 迁移和不一致")
    verified = _require_int(bucket.get("surfaces_ever_verified"),
                            f"{label}.surfaces_ever_verified")
    rate = _require_number(bucket.get("jitter_rate_pct"), f"{label}.jitter_rate_pct")
    expected_rate = 100.0 * jitter / verified if verified else 0.0
    if abs(rate - expected_rate) > 1e-4:
        raise ValueError(f"{label} 抖动率与事件/已验证表面计数不一致")
    _require_int(bucket.get("multi_slot_surfaces"), f"{label}.multi_slot_surfaces")
    _require_int(bucket.get("far_joint_matches"), f"{label}.far_joint_matches")


def _check_arm(arm: Any, *, mode: str, pose_source: str, warmup: int,
               expected_frames: int) -> None:
    """校验单模式评测结果：帧数守恒、分桶守恒、结构统计与计时。"""
    label = f"{pose_source}/{mode}"
    if not isinstance(arm, dict):
        raise ValueError(f"{label} 必须为 JSON 对象")
    if arm.get("mode") != mode or arm.get("pose_source") != pose_source:
        raise ValueError(f"{label} 模式或位姿分支标识不匹配")
    evaluated = _require_int(arm.get("frames_evaluated"), f"{label}.frames_evaluated")
    ingested = _require_int(arm.get("frames_ingested"), f"{label}.frames_ingested")
    if ingested != expected_frames:
        raise ValueError(f"{label} frames_ingested 与摘要流帧数不一致")
    if evaluated + warmup != expected_frames:
        raise ValueError(f"{label} frames_evaluated+warmup 与摘要流帧数不一致")
    buckets = arm.get("buckets")
    if not isinstance(buckets, dict) or set(buckets) != set(RANGE_ADAPTIVE_BUCKETS):
        raise ValueError(f"{label} 距离桶必须为 near/mid/far/all")
    for bucket_name in RANGE_ADAPTIVE_BUCKETS:
        _check_bucket(buckets[bucket_name], f"{label}.buckets.{bucket_name}")
    all_bucket = buckets["all"]
    parts = [buckets[name] for name in ("near", "mid", "far")]
    for key in ("lidar_probes", "lidar_matched", "visual_probes", "visual_matched",
                "far_joint_matches", "multi_slot_surfaces", "dispute_events",
                "archive_events", "surfaces_ever_verified"):
        if all_bucket[key] != sum(part[key] for part in parts):
            raise ValueError(f"{label}.buckets.all.{key} 与近中远分桶和不一致")
    if all_bucket["far_joint_matches"] != buckets["far"]["far_joint_matches"]:
        raise ValueError(f"{label} 远距联合匹配只能计入远距桶")
    # 全距误差须由分桶匹配数加权，均方根先平方再聚合。旧评测未输出像素数，不能用块数代替。
    metrics = [("lidar_mae_mm", "lidar_matched", False),
               ("lidar_rmse_mm", "lidar_matched", True),
               ("visual_patch_rmse", "visual_matched", False),
               ("visual_mean_zncc", "visual_matched", False)]
    if "common_lidar_matched" in all_bucket:
        for name, bucket in buckets.items():
            count = _require_int(bucket.get("common_lidar_matched"), f"{label}.{name}.common_lidar_matched")
            if count > bucket["lidar_matched"]:
                raise ValueError(f"{label}.{name} 共同匹配数超过本臂匹配数")
            for key in ("common_lidar_mae_mm", "common_lidar_rmse_mm"):
                _require_number(bucket.get(key), f"{label}.{name}.{key}")
        if all_bucket["common_lidar_matched"] != sum(part["common_lidar_matched"] for part in parts):
            raise ValueError(f"{label} 共同匹配数与近中远分桶和不一致")
        metrics.extend([("common_lidar_mae_mm", "common_lidar_matched", False),
                        ("common_lidar_rmse_mm", "common_lidar_matched", True)])
    if "visual_pixel_count" in all_bucket:
        for name, bucket in buckets.items():
            _require_int(bucket.get("visual_pixel_count"), f"{label}.buckets.{name}.visual_pixel_count")
        if all_bucket["visual_pixel_count"] != sum(part["visual_pixel_count"] for part in parts):
            raise ValueError(f"{label} 全距离像素计数与近中远分桶和不一致")
        metrics.append(("visual_pixel_rmse", "visual_pixel_count", True))
    for key, count, rms in metrics:
        total = sum(part[count] * (part[key] ** 2 if rms else part[key]) for part in parts)
        mean = total / all_bucket[count] if all_bucket[count] else 0.0
        expected = math.sqrt(mean) if rms else mean
        # 评测器输出九位有效数字，分桶与全距各有一次舍入。
        if not math.isclose(all_bucket[key], expected, rel_tol=2e-8, abs_tol=1e-8):
            raise ValueError(f"{label}.buckets.all.{key} 与近中远分桶加权结果不一致")
    structural = arm.get("structural")
    if not isinstance(structural, dict):
        raise ValueError(f"{label}.structural 必须为 JSON 对象")
    int_keys = ("split_events", "merge_events", "texture_assisted_splits",
                "far_joint_calls", "far_joint_successes", "far_joint_voxels",
                "needs_split_voxels", "needs_split_surfaces", "multi_slot_voxels",
                "multi_slot_surfaces", "multi_slot_active_surfaces", "max_slots_used",
                "candidate", "active", "verified", "disputed", "archived",
                "dispute_events", "archive_events", "surfaces_ever_verified",
                "free_rays_tested", "free_ray_passes")
    for key in int_keys:
        _require_int(structural.get(key), f"{label}.structural.{key}")
    if structural["multi_slot_active_surfaces"] > structural["multi_slot_surfaces"]:
        raise ValueError(f"{label} 多槽位活跃数超过多槽位总数")
    if structural["max_slots_used"] > 8:
        raise ValueError(f"{label} 槽位数超过 0..7 上限")
    if mode == "fixed_grid_baseline":
        if structural["multi_slot_surfaces"] != 0 or structural["max_slots_used"] > 1:
            raise ValueError(f"{label} 固定网格基线不应启用多槽位")
        if structural["split_events"] != 0 or structural["merge_events"] != 0:
            raise ValueError(f"{label} 固定网格基线不应发生分裂或合并")
    for key in ("multi_slot_surfaces", "dispute_events", "archive_events", "surfaces_ever_verified"):
        if all_bucket[key] != structural[key]:
            raise ValueError(f"{label} 全距离 {key} 与结构统计不一致")
    if all_bucket["far_joint_matches"] != structural["far_joint_successes"]:
        raise ValueError(f"{label} 全距离远距联合成功数与结构统计不一致")
    timing = arm.get("timing_ms_per_frame")
    if not isinstance(timing, dict):
        raise ValueError(f"{label}.timing_ms_per_frame 必须为 JSON 对象")
    for key in ("query", "update", "total"):
        value = _require_number(timing.get(key), f"{label}.timing_ms_per_frame.{key}")
        if value < 0.0:
            raise ValueError(f"{label} 计时不得为负")
    if abs(timing["query"] + timing["update"] - timing["total"]) > 1e-4:
        raise ValueError(f"{label} 总耗时与查询+更新不一致")


def validate_range_adaptive_eval(result: Any, *, pose_source: str, warmup: int,
                                 expected_frames: int) -> None:
    """校验 C++ 评测 JSON 的整体结构与每模式完整性。"""
    if not isinstance(result, dict):
        raise ValueError("评测结果必须为 JSON 对象")
    if result.get("schema") != EVAL_SCHEMA:
        raise ValueError("评测结果 schema 不匹配")
    if result.get("pose_source") != pose_source:
        raise ValueError("评测结果位姿分支不匹配")
    if result.get("warmup") != warmup:
        raise ValueError("评测结果 warmup 与请求不一致")
    modes = result.get("modes")
    if not isinstance(modes, dict) or set(modes) != set(RANGE_ADAPTIVE_MODES):
        raise ValueError("评测结果必须包含三种消融模式")
    for mode in RANGE_ADAPTIVE_MODES:
        _check_arm(modes[mode], mode=mode, pose_source=pose_source, warmup=warmup,
                   expected_frames=expected_frames)
        for name in RANGE_ADAPTIVE_BUCKETS:
            bucket = modes[mode]["buckets"][name]
            baseline = modes["fixed_grid_baseline"]["buckets"][name]
            if bucket["lidar_probes"] != baseline["lidar_probes"]:
                raise ValueError(f"{pose_source}/{mode} 的 {name} 激光探针数与固定网格基线不一致")
            if bucket.get("common_lidar_matched") != baseline.get("common_lidar_matched"):
                raise ValueError(f"{pose_source}/{mode} 的 {name} 共同匹配数与固定网格基线不一致")


def run_eval_range_adaptive(binary_path: Path | str, stream_path: Path | str, *,
                            pose_source: str, ref_tum_path: Path | str | None = None,
                            warmup: int = 5, stride: int = 1,
                            allow_constant_ref: bool = False,
                            allow_legacy_v1: bool = False) -> dict:
    """调用 C++ eval_range_adaptive_surfaces 并解析三模式单行 JSON。"""
    if pose_source not in RANGE_ADAPTIVE_POSE_SOURCES:
        raise ValueError(f"未知位姿分支: {pose_source}")
    if type(warmup) is not int or warmup < 0 or type(stride) is not int or stride < 1:
        raise ValueError("warmup 必须非负且 stride 必须为正整数")
    if pose_source == "ref_pose" and ref_tum_path is None:
        raise ValueError("ref_pose 分支必须提供 ref_tum_path")
    if pose_source == "online_pose" and ref_tum_path is not None:
        raise ValueError("online_pose 分支不得传入 ref_tum_path")
    binary = Path(binary_path)
    if not binary.is_file():
        raise FileNotFoundError(f"评测二进制不存在: {binary}")
    stream = Path(stream_path)
    if not stream.is_file():
        raise FileNotFoundError(f"观测流文件不存在: {stream}")
    argv = [str(binary), "--stream", str(stream)]
    if pose_source == "online_pose":
        argv.append("--online-pose")
    else:
        ref = Path(ref_tum_path)
        if not ref.is_file():
            raise FileNotFoundError(f"参考轨迹文件不存在: {ref}")
        argv.extend(["--ref-tum", str(ref)])
    argv.extend(["--warmup", str(warmup), "--stride", str(stride)])
    if allow_constant_ref:
        argv.append("--allow-constant-ref")
    if allow_legacy_v1:
        argv.append("--allow-legacy-v1")
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"eval_range_adaptive_surfaces 退出码 {proc.returncode}: {proc.stderr.strip()}")
    result = _parse_json_strict(proc.stdout.strip(), "eval_range_adaptive_surfaces 输出")
    if not isinstance(result, dict):
        raise RuntimeError("eval_range_adaptive_surfaces 输出必须是 JSON 对象")
    return result


def _bucket_delta(base: dict, arm: dict) -> dict:
    """计算单距离桶相对基线的覆盖率、点面误差、视觉与抖动变化。"""
    def reduction(base_value: float, arm_value: float) -> float:
        return (100.0 * (base_value - arm_value) / base_value) if base_value > 0.0 else 0.0

    return {
        "lidar_coverage_pp": round(arm["lidar_coverage_pct"] - base["lidar_coverage_pct"], 6),
        "lidar_mae_mm_delta": round(arm["lidar_mae_mm"] - base["lidar_mae_mm"], 6),
        "lidar_mae_reduction_pct": round(reduction(base["lidar_mae_mm"], arm["lidar_mae_mm"]), 6),
        "lidar_rmse_mm_delta": round(arm["lidar_rmse_mm"] - base["lidar_rmse_mm"], 6),
        "lidar_rmse_reduction_pct": round(
            reduction(base["lidar_rmse_mm"], arm["lidar_rmse_mm"]), 6),
        "visual_patch_rmse_delta": round(
            arm["visual_patch_rmse"] - base["visual_patch_rmse"], 6),
        "visual_mean_zncc_delta": round(
            arm["visual_mean_zncc"] - base["visual_mean_zncc"], 6),
        "jitter_rate_pct_delta": round(arm["jitter_rate_pct"] - base["jitter_rate_pct"], 6),
        "jitter_events_delta": int(arm["jitter_events"] - base["jitter_events"]),
    }


def _summarize_vs(base_arm: dict, arm: dict) -> dict:
    """构造相对指定基线臂的消融对比。"""
    base_struct = base_arm["structural"]
    struct = arm["structural"]
    base_needs_split = int(base_struct["needs_split_voxels"])
    needs_split = int(struct["needs_split_voxels"])
    elimination = (100.0 * (base_needs_split - needs_split) / base_needs_split
                   if base_needs_split > 0 else 0.0)
    base_timing = base_arm["timing_ms_per_frame"]
    timing = arm["timing_ms_per_frame"]
    return {
        "buckets": {name: _bucket_delta(base_arm["buckets"][name], arm["buckets"][name])
                    for name in RANGE_ADAPTIVE_BUCKETS},
        "needs_split_voxels": needs_split,
        "needs_split_surfaces": int(struct["needs_split_surfaces"]),
        "needs_split_elimination_pct": round(elimination, 6),
        "multi_slot_surfaces": int(struct["multi_slot_surfaces"]),
        "multi_slot_active_surfaces": int(struct["multi_slot_active_surfaces"]),
        "split_events": int(struct["split_events"]),
        "merge_events": int(struct["merge_events"]),
        "texture_assisted_splits": int(struct["texture_assisted_splits"]),
        "far_joint_successes": int(struct["far_joint_successes"]),
        "far_joint_voxels": int(struct["far_joint_voxels"]),
        "jitter_events": int(arm["buckets"]["all"]["jitter_events"]),
        "jitter_rate_pct": float(arm["buckets"]["all"]["jitter_rate_pct"]),
        "timing_ms_per_frame": {key: float(value) for key, value in timing.items()},
        "update_slowdown_x": round(float(timing["update"]) / float(base_timing["update"]), 6)
        if float(base_timing["update"]) > 0.0 else 0.0,
    }


def summarize_range_adaptive_ablation(pose_result: dict) -> dict:
    """汇总单个位姿分支的三模式消融：基线、逐级对比与 needs_split 消除率。"""
    modes = pose_result["modes"]
    baseline = modes["fixed_grid_baseline"]
    intra = modes["intra_voxel_multi_slot"]
    full = modes["full_range_adaptive"]
    return {
        "baseline": {
            "buckets": baseline["buckets"],
            "structural": baseline["structural"],
            "timing_ms_per_frame": baseline["timing_ms_per_frame"],
        },
        "comparisons": {
            "intra_voxel_multi_slot": {
                "vs_fixed_grid_baseline": _summarize_vs(baseline, intra),
            },
            "full_range_adaptive": {
                "vs_fixed_grid_baseline": _summarize_vs(baseline, full),
                "vs_intra_voxel_multi_slot": _summarize_vs(intra, full),
            },
        },
    }


def _file_identity(path: Path) -> dict:
    """记录输入文件字节数与 SHA-256。"""
    return {"path": str(path), "bytes": int(path.stat().st_size), "sha256": sha256_file(path)}


def _read_summary(path: Path) -> dict:
    """读取并校验观测流摘要的运行健康状态与帧数。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少观测流摘要: {path}")
    summary = _parse_json_strict(path.read_text(encoding="utf-8"), "观测流摘要")
    if not isinstance(summary, dict) or not summary:
        raise ValueError("观测流摘要必须是非空 JSON 对象")
    _require_int(summary.get("stream_frames_written"), "summary.stream_frames_written",
                 minimum=1)
    if summary.get("in_progress", False) is not False:
        raise ValueError("观测流摘要标记 in_progress=true，拒绝作为正式评测输入")
    if summary.get("flush_ok", True) is not True:
        raise ValueError("观测流摘要 flush_ok 不为 true")
    if summary.get("worker_failed", False) is not False:
        raise ValueError("观测流摘要 worker_failed 不为 false")
    return summary


def evaluate_range_adaptive_run(
    stream_path: Path | str,
    out_metrics_path: Path | str,
    *,
    binary_path: Path | str,
    ref_tum_path: Path | str | None = None,
    dataset: str | None = None,
    warmup: int = 5,
    stride: int = 1,
    allow_constant_ref: bool = False,
    allow_legacy_v1: bool = False,
) -> dict:
    """运行 online/ref 两路三模式消融、校验完整性并原子写出 metrics.json。"""
    stream = Path(stream_path)
    binary = Path(binary_path)
    out_path = Path(out_metrics_path)
    if not stream.is_file():
        raise FileNotFoundError(f"观测流文件不存在: {stream}")
    if not binary.is_file():
        raise FileNotFoundError(f"评测二进制不存在: {binary}")
    ref = Path(ref_tum_path) if ref_tum_path is not None else None
    if ref is not None and not ref.is_file():
        raise FileNotFoundError(f"参考轨迹文件不存在: {ref}")
    summary_path = Path(f"{stream}{SUMMARY_SUFFIX}")
    summary = _read_summary(summary_path)
    expected_frames = int(summary["stream_frames_written"])
    inputs = [stream, summary_path, binary] + ([ref] if ref is not None else [])
    for path in inputs:
        if path.resolve() == out_path.resolve():
            raise ValueError(f"输出路径不得覆盖输入文件: {path}")
    pose_results: dict[str, dict | None] = {
        "online_pose": run_eval_range_adaptive(
            binary, stream, pose_source="online_pose", warmup=warmup, stride=stride,
            allow_constant_ref=allow_constant_ref, allow_legacy_v1=allow_legacy_v1),
        "ref_pose": None,
    }
    if ref is not None:
        pose_results["ref_pose"] = run_eval_range_adaptive(
            binary, stream, pose_source="ref_pose", ref_tum_path=ref, warmup=warmup,
            stride=stride, allow_constant_ref=allow_constant_ref,
            allow_legacy_v1=allow_legacy_v1)
    for pose_source, result in pose_results.items():
        if result is None:
            continue
        validate_range_adaptive_eval(result, pose_source=pose_source, warmup=warmup,
                                     expected_frames=expected_frames)
    ablation = {pose_source: summarize_range_adaptive_ablation(result)
                for pose_source, result in pose_results.items() if result is not None}
    identities = {"stream": _file_identity(stream), "summary": _file_identity(summary_path),
                  "binary": _file_identity(binary)}
    if ref is not None:
        identities["ref_tum"] = _file_identity(ref)
    command = [
        "PYTHONPATH=src", "python3", "-B", "scripts/eval_range_adaptive_surfaces.py",
        "--stream", str(stream), "--binary", str(binary), "--out", str(out_path),
        "--warmup", str(warmup), "--stride", str(stride),
    ]
    if ref is not None:
        command.extend(["--ref-tum", str(ref)])
    if dataset is not None:
        command.extend(["--dataset", dataset])
    if allow_constant_ref:
        command.append("--allow-constant-ref")
    if allow_legacy_v1:
        command.append("--allow-legacy-v1")
    result = {
        "schema": METRICS_SCHEMA,
        "dataset": dataset,
        "inputs": identities,
        "parameters": {"warmup": warmup, "stride": stride,
                       "allow_constant_ref": allow_constant_ref,
                       "allow_legacy_v1": allow_legacy_v1,
                       "modes": list(RANGE_ADAPTIVE_MODES),
                       "pose_sources": [name for name, value in pose_results.items()
                                        if value is not None]},
        "observation_summary": {"stream_frames_written": expected_frames,
                                "frames_observed": summary.get("frames_observed"),
                                "ledger_lifecycle": summary.get("ledger_lifecycle")},
        "pose_branches": pose_results,
        "ablation": ablation,
        "honest_boundaries": list(HONEST_BOUNDARIES),
        "reproduction": {"command": " ".join(command)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, result, indent=2, ensure_ascii=False, sort_keys=True)
    return result
