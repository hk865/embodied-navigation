"""统一观测下的联合表面估计评测：C++ 基准调用与官方轨迹指标汇总。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from ...common.runtime_io import atomic_write_json, atomic_write_text, sha256_file
from ..backend.baseline_benchmark import (
    align_umeyama_se3, apply_transform, associate_trajectories,
    compute_ate_metrics, compute_rpe_distance_metrics, load_tum_trajectory,
)

SCHEMA = "joint-surface-estimation-metrics/v1"
CPP_BINARY_NAME = "eval_joint_surface_estimation"
STREAM_FILE_NAME = "observations.umcobs"
REFERENCE_TUM_FILE_NAME = "reference_imu_in_slam_world.tum"
CORRIDOR_REFERENCE_FILE_NAME = "corridor_reference.tum"
CPP_REPORT_FILE_NAME = "joint_surface_estimation_cpp_report.json"
DEFAULT_MAX_DIFF_S = 0.05
RPE_DISTANCES_M = (1.0, 5.0, 10.0)
GROUP_KEYS = ("serial", "joint", "lag_online", "lag_delayed")
SECTION_NAMES = ("corridor", "dynamic_stream", "ablation")
VISUAL_ARM_NAMES = ("weak_subspace", "gradient_magnitude", "random")
# 参考相邻帧位移不足 1 mm 时前向不可辨识，按契约将该帧参考前向置零。
_FORWARD_MIN_NORM_M = 1e-3
_MIN_UMEYAMA_MATCHES = 3

def _file_record(path: Path, **extra: object) -> dict:
    """记录文件的绝对路径、字节数与 SHA-256 摘要。"""
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, **extra}

def _sanitize_json(value):
    """递归把非有限浮点数替换为 null，保证写出严格合法 JSON。"""
    if isinstance(value, dict):
        return {str(key): _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return int(value) if isinstance(value, np.integer) else value

def _assert_finite(value, label: str) -> None:
    """递归校验指标内所有浮点数均有限，拒绝静默写出 NaN/Infinity。"""
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} 包含非有限数值: {value!r}")

def _forward_lateral_metrics(est_p: np.ndarray, ref_p: np.ndarray) -> dict:
    """计算同世界系未对齐的前向/横向误差，参考前向按相邻帧位移并做端点夹取。"""
    count = len(ref_p)
    idx = np.arange(count)
    step = (ref_p[np.minimum(idx + 1, count - 1)] - ref_p[np.maximum(idx - 1, 0)]
            if count >= 2 else np.zeros((count, 3)))
    norm = np.linalg.norm(step, axis=1)
    valid = norm > _FORWARD_MIN_NORM_M
    forward = np.divide(step, norm[:, None], out=np.zeros_like(step), where=valid[:, None])
    error = est_p - ref_p
    along = np.sum(error * forward, axis=1)
    lateral = np.linalg.norm(error - along[:, None] * forward, axis=1)
    forward_mm, lateral_mm, raw_mm = 1000.0 * along, 1000.0 * lateral, 1000.0 * np.linalg.norm(error, axis=1)
    return {
        "raw_ate_3d_rmse_mm": float(np.sqrt(np.mean(raw_mm**2))),
        "forward_error_rms_mm": float(np.sqrt(np.mean(forward_mm**2))),
        "forward_error_bias_mm": float(np.mean(forward_mm)),
        "lateral_error_rms_mm": float(np.sqrt(np.mean(lateral_mm**2))),
        "forward_valid_frames": int(np.count_nonzero(valid)), "frames": int(count),
    }

def evaluate_trajectory_metrics(est_path: Path | str, ref_path: Path | str, *,
                                reference: tuple | None = None,
                                max_diff_s: float = DEFAULT_MAX_DIFF_S) -> dict:
    """计算单条轨迹的 Umeyama 对齐 ATE/RPE 与同世界系未对齐前向/横向误差。"""
    est_file, ref_file = Path(est_path), Path(ref_path)
    if not est_file.is_file():
        raise FileNotFoundError(f"轨迹文件不存在: {est_file}")
    if est_file.stat().st_size == 0:
        raise ValueError(f"轨迹文件为空: {est_file}")
    est_t, est_p, est_q = load_tum_trajectory(est_file)
    if len(est_t) == 0:
        raise ValueError(f"轨迹文件没有有效位姿行: {est_file}")
    if reference is None:
        if not ref_file.is_file():
            raise FileNotFoundError(f"参考轨迹不存在: {ref_file}")
        reference = load_tum_trajectory(ref_file)
    ref_t, ref_p, ref_q = reference
    est_idx, ref_idx = associate_trajectories(est_t, ref_t, max_diff_s=float(max_diff_s))
    base = {"trajectory_file": est_file.name, "trajectory_path": str(est_file),
            "trajectory_sha256": sha256_file(est_file), "trajectory_bytes": est_file.stat().st_size,
            "est_frames": int(len(est_t)), "reference_frames": int(len(ref_t)),
            "matched_frames": int(len(est_idx))}
    if len(est_idx) < _MIN_UMEYAMA_MATCHES:
        return {"status": "insufficient_matches", **base, "ate_umeyama": None, "rpe_umeyama": None,
                "unaligned_same_world": None, "reason": f"时间关联匹配帧数 {len(est_idx)} 少于 3，无法计算对齐指标"}
    est_match, ref_match = est_p[est_idx], ref_p[ref_idx]
    rot, trans = align_umeyama_se3(est_match, ref_match)
    aligned_p, aligned_q = apply_transform(est_match, est_q[est_idx], 1.0, rot, trans)
    ate = compute_ate_metrics(aligned_p, ref_match, aligned_q, ref_q[ref_idx])
    rpe = compute_rpe_distance_metrics(aligned_p, aligned_q, ref_match, ref_q[ref_idx],
                                       distances_m=RPE_DISTANCES_M)
    for key, entry in rpe.items():
        if int(entry.get("pair_count", 0)) > 0:
            _assert_finite(entry, f"rpe_umeyama.{key}")
        else:
            rpe[key] = _sanitize_json(entry)
    unaligned = _forward_lateral_metrics(est_match, ref_match)
    _assert_finite(ate, "ate_umeyama")
    _assert_finite(unaligned, "unaligned_same_world")
    return {"status": "ok", **base, "ate_umeyama": ate, "rpe_umeyama": rpe,
            "unaligned_same_world": unaligned}

def _prepare_corridor_inputs(corridor_npz: Path, work_dir: Path) -> tuple[dict, dict, Path, Path]:
    """转存 STORED npz 并写出走廊参考 TUM，返回输入/产物记录与两条产物路径。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    source_record = _file_record(corridor_npz)
    try:
        with np.load(corridor_npz, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"无法读取走廊 npz: {corridor_npz}: {exc}") from exc
    if "stamps_ns" not in arrays or "poses_pq" not in arrays:
        raise ValueError("走廊 npz 必须同时包含 stamps_ns 与 poses_pq 数组")
    stamps = np.asarray(arrays["stamps_ns"])
    poses = np.asarray(arrays["poses_pq"], dtype=np.float64)
    if stamps.ndim != 1 or len(stamps) == 0 or poses.shape != (len(stamps), 7):
        raise ValueError(f"走廊 npz 须有非空一维 stamps_ns 与 (N, 7) poses_pq，实际 {stamps.shape}/{poses.shape}")
    if not (np.isfinite(stamps).all() and np.isfinite(poses).all()):
        raise ValueError("走廊 npz 的 stamps_ns 或 poses_pq 包含非有限数值")
    stored_path = work_dir / f"{corridor_npz.stem}_stored.npz"
    transcode = "reused_stored_source"
    if corridor_npz.resolve() != stored_path.resolve():
        transcode = "numpy.savez_zip_stored"
        np.savez(stored_path, **arrays)
    with zipfile.ZipFile(stored_path) as archive:
        entries = {info.filename.removesuffix(".npy"): info for info in archive.infolist()}
    if set(entries) != set(arrays) or any(i.compress_type != zipfile.ZIP_STORED for i in entries.values()):
        raise RuntimeError(f"npz 未无损转存为 ZIP_STORED: {stored_path}")
    reference_path = work_dir / CORRIDOR_REFERENCE_FILE_NAME
    rows = [f"{stamp:.9f} {pose[0]:.6f} {pose[1]:.6f} {pose[2]:.6f} "
            f"{pose[3]:.6f} {pose[4]:.6f} {pose[5]:.6f} {pose[6]:.6f}"
            for stamp, pose in zip(stamps.astype(np.float64) * 1e-9, poses)]
    atomic_write_text(reference_path, "\n".join(rows) + "\n")
    artifacts = {
        "corridor_stored_npz": _file_record(stored_path, source_path=str(corridor_npz),
            source_sha256=source_record["sha256"], transcode=transcode, compression="stored", frames=int(len(stamps))),
        "corridor_reference_tum": _file_record(reference_path, frames=int(len(stamps)), time_scale="stamps_ns*1e-9"),
    }
    return source_record, artifacts, stored_path, reference_path

def _cpp_argv(binary: Path, stored_npz: Path, stream: Path, ref_tum: Path, traj_dir: Path,
              cpp_out: Path, options: dict) -> list[str]:
    """拼装传给 C++ 评测工具的命令行参数，未设置的可选参数不传递。"""
    argv = [str(binary), "--corridor-npz", str(stored_npz), "--stream", str(stream),
            "--ref-tum", str(ref_tum), "--traj-dir", str(traj_dir), "--out", str(cpp_out)]
    for flag, key in (("--max-stream-frames", "max_stream_frames"), ("--ablation-frames", "ablation_frames"),
                      ("--mask-threshold", "mask_threshold"), ("--forward-bias-mps2", "forward_bias_mps2"),
                      ("--corridor-velocity-offset", "corridor_velocity_offset")):
        if options[key] is not None:
            argv.extend([flag, str(options[key])])
    bool_flags = (("--skip-dynamic", "skip_dynamic"), ("--skip-corridor", "skip_corridor"), ("--jacobian-only", "jacobian_only"))
    return argv + [flag for flag, key in bool_flags if options[key]]

def _run_cpp_benchmark(argv: list[str], cpp_out: Path, timeout_s: float | None) -> tuple[dict, str]:
    """运行 C++ 基准并加载报告 JSON（优先 --out 文件，兼容标准输出回退）。"""
    if cpp_out.exists():
        cpp_out.unlink()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        detail = exc.stderr.strip() if isinstance(exc.stderr, str) else ""
        raise RuntimeError(f"{CPP_BINARY_NAME} 超过超时 {timeout_s} s 未完成: {detail}") from exc
    except OSError as exc:
        raise RuntimeError(f"无法启动 {CPP_BINARY_NAME}: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{CPP_BINARY_NAME} 退出码 {proc.returncode}: {proc.stderr.strip()}")
    if cpp_out.is_file() and cpp_out.stat().st_size > 0:
        source, text = "out_file", cpp_out.read_text(encoding="utf-8")
    elif proc.stdout.strip():
        source, text = "stdout", proc.stdout.strip()
    else:
        raise RuntimeError("C++ 工具未写出 JSON 报告（--out 文件缺失且标准输出为空）")
    try:
        report = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"C++ 报告不是合法 JSON（来源 {source}）: {exc}") from exc
    if not isinstance(report, dict):
        raise RuntimeError("C++ 报告顶层必须是 JSON 对象")
    return report, source

def _evaluate_section(name: str, section: object, *, traj_dir: Path, reference_path: Path,
                      reference: tuple, max_diff_s: float) -> dict:
    """汇总一节内全部轨迹的指标与 C++ 摘要；无任何轨迹引用的节标记为 skipped。"""
    data = section if isinstance(section, dict) else {}
    lag = data.get("lag")
    groups = {"serial": (data.get("serial"), "trajectory_file"), "joint": (data.get("joint"), "trajectory_file"),
              "lag_online": (lag, "trajectory_file"), "lag_delayed": (lag, "lag_trajectory_file")}
    arms = data.get("visual_arms") if isinstance(data.get("visual_arms"), list) else []
    if any(not isinstance(arm, dict) or not isinstance(arm.get("name"), str) or not arm["name"].strip() for arm in arms):
        raise ValueError("ablation.visual_arms 存在缺少合法 name 的元素")
    def _evaluate(label: str, summary: object, file_key: str) -> dict | None:
        if not isinstance(summary, dict):
            return None
        ref = summary.get(file_key)
        if not isinstance(ref, str) or not ref.strip():
            return None
        path = traj_dir / ref
        metrics = evaluate_trajectory_metrics(path, reference_path, reference=reference, max_diff_s=max_diff_s)
        # 轨迹可能只写出前缀，仍足以做时间关联和对齐。延迟轨迹只在滑窗充满后写出。
        expected = summary.get("lag_frames_processed") if file_key == "lag_trajectory_file" else data.get("frames")
        if metrics["est_frames"] != expected:
            raise RuntimeError(
                f"{label} 的 TUM 有效帧数 {metrics['est_frames']} 与 C++ 报告帧数 {expected} 不符")
        metrics.update(trajectory_file=ref, trajectory_path=str(path), label=label)
        metrics["cpp_summary"] = _sanitize_json(summary)
        return metrics
    result: dict = {"reference_tum": str(reference_path)}
    for key, (summary, file_key) in groups.items():
        result[key] = _evaluate(f"{name}.{key}", summary, file_key)
    if name == "ablation":
        result["visual_arms"] = {arm["name"].strip(): _evaluate(
            f"ablation.visual_arms.{arm['name'].strip()}", arm, "trajectory_file") for arm in arms}
    result["status"] = "evaluated" if any(result[key] is not None for key in GROUP_KEYS) or any(
        arm is not None for arm in result.get("visual_arms", {}).values()) else "skipped"
    return result

def _iter_metric_entries(sections: dict[str, dict]):
    """按固定顺序遍历各节轨迹指标条目，产出 (标签, 指标或 None)。"""
    for name in SECTION_NAMES:
        for key in GROUP_KEYS:
            yield f"{name}.{key}", sections[name][key]
        if name == "ablation":
            for arm_name, arm in sections[name].get("visual_arms", {}).items():
                yield f"ablation.visual_arms.{arm_name}", arm

def _diagnostic_reasons(options: dict, statuses: dict[str, str], expected_labels: list[str]) -> list[str]:
    """推导非正式评分的诊断降级原因，供 official_scorable 判定与审计。"""
    reasons = [tag for key, tag in (("max_stream_frames", "max_stream_frames_limited"),
                                    ("ablation_frames", "ablation_frames_limited"),
                                    ("skip_dynamic", "dynamic_skipped"), ("skip_corridor", "corridor_skipped"),
                                    ("jacobian_only", "jacobian_only")) if options[key]]
    if any(status == "insufficient_matches" for status in statuses.values()):
        reasons.append("trajectories_insufficient_matches")
    if any(statuses.get(label) != "ok" for label in expected_labels):
        reasons.append("trajectories_incomplete")
    return reasons

def _trajectory_artifacts(sections: dict[str, dict]) -> list[dict]:
    """从各节指标中提取已写出轨迹的路径、摘要与字节数。"""
    return [{"label": label, "trajectory_file": entry["trajectory_file"], "path": entry["trajectory_path"],
             "sha256": entry["trajectory_sha256"], "bytes": entry["trajectory_bytes"], "status": entry["status"]}
            for label, entry in _iter_metric_entries(sections) if isinstance(entry, dict)]

def evaluate_joint_surface_estimation_run(
    run_dir: Path | str, corridor_npz: Path | str, umc_build_dir: Path | str, out_metrics_path: Path | str,
    *, stream_path: Path | str | None = None, ref_tum_path: Path | str | None = None,
    traj_dir: Path | str | None = None, work_dir: Path | str | None = None,
    max_stream_frames: int | None = None, ablation_frames: int | None = None,
    mask_threshold: float | None = None, forward_bias_mps2: float | None = None,
    corridor_velocity_offset: float | None = None, skip_dynamic: bool = False,
    skip_corridor: bool = False, jacobian_only: bool = False,
    timeout_s: float | None = None, max_diff_s: float = DEFAULT_MAX_DIFF_S,
) -> dict:
    """运行联合表面估计 C++ 基准，计算官方轨迹指标并原子写出 metrics JSON。"""
    run_path, corridor_file = Path(run_dir).resolve(), Path(corridor_npz).resolve()
    binary = (Path(umc_build_dir) / CPP_BINARY_NAME).resolve()
    out_path = Path(out_metrics_path).resolve()
    stream_file = Path(stream_path).resolve() if stream_path is not None else run_path / STREAM_FILE_NAME
    ref_file = Path(ref_tum_path).resolve() if ref_tum_path is not None else run_path / REFERENCE_TUM_FILE_NAME
    traj_path = Path(traj_dir).resolve() if traj_dir is not None else out_path.parent / "trajectories"
    work_path = Path(work_dir).resolve() if work_dir is not None else out_path.parent / "work"
    for label, path in (("走廊 npz", corridor_file), ("观测流", stream_file), ("参考轨迹 TUM", ref_file)):
        if not path.is_file():
            raise FileNotFoundError(f"{label}不存在: {path}")
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        raise FileNotFoundError(f"未找到可执行的 {CPP_BINARY_NAME} 二进制: {binary}")
    options = {
        "max_stream_frames": None if max_stream_frames is None else int(max_stream_frames),
        "ablation_frames": None if ablation_frames is None else int(ablation_frames),
        "mask_threshold": None if mask_threshold is None else float(mask_threshold),
        "forward_bias_mps2": None if forward_bias_mps2 is None else float(forward_bias_mps2),
        "corridor_velocity_offset": None if corridor_velocity_offset is None else float(corridor_velocity_offset),
        "skip_dynamic": bool(skip_dynamic), "skip_corridor": bool(skip_corridor), "jacobian_only": bool(jacobian_only),
    }
    for key in ("max_stream_frames", "ablation_frames"):
        if options[key] is not None and options[key] < 0:
            raise ValueError(f"{key} 不能为负: {options[key]}")
    float_args = (mask_threshold, forward_bias_mps2, corridor_velocity_offset, timeout_s, max_diff_s)
    if (any(value is not None and not math.isfinite(float(value)) for value in float_args)
            or (timeout_s is not None and float(timeout_s) <= 0) or float(max_diff_s) <= 0):
        raise ValueError("可选浮点参数必须有限，且 timeout_s 与 max_diff_s 必须为正")
    if out_path.is_dir() or out_path in {corridor_file, stream_file, ref_file, binary}:
        raise ValueError(f"输出路径非法或与输入文件冲突: {out_path}")
    reference_data = load_tum_trajectory(ref_file)
    if len(reference_data[0]) == 0:
        raise ValueError(f"参考轨迹为空或没有有效位姿行: {ref_file}")
    for directory in (out_path.parent, traj_path, work_path):
        directory.mkdir(parents=True, exist_ok=True)
    corridor_input, work_artifacts, stored_npz, corridor_ref = _prepare_corridor_inputs(corridor_file, work_path)
    corridor_reference = load_tum_trajectory(corridor_ref)
    cpp_out = work_path / CPP_REPORT_FILE_NAME
    argv = _cpp_argv(binary, stored_npz, stream_file, ref_file, traj_path, cpp_out, options)
    timeout = None if timeout_s is None else float(timeout_s)
    report, report_source = _run_cpp_benchmark(argv, cpp_out, timeout)
    report = _sanitize_json(report)
    references = {"corridor": (corridor_reference, corridor_ref),
                  "dynamic_stream": (reference_data, ref_file), "ablation": (reference_data, ref_file)}
    sections = {name: _evaluate_section(name, report.get(name), traj_dir=traj_path,
                                        reference_path=references[name][1], reference=references[name][0],
                                        max_diff_s=float(max_diff_s)) for name in SECTION_NAMES}
    # 跳过动态流会同时跳过走廊消融；跳过走廊序列同样不期望消融轨迹。
    run_ablation = not (skip_dynamic or skip_corridor)
    expected_labels = [] if jacobian_only else (
        [f"corridor.{key}" for key in GROUP_KEYS] * (not skip_corridor)
        + [f"dynamic_stream.{key}" for key in GROUP_KEYS] * (not skip_dynamic)
        + ([f"ablation.{key}" for key in GROUP_KEYS]
           + [f"ablation.visual_arms.{arm}" for arm in VISUAL_ARM_NAMES]) * run_ablation)
    statuses = {label: (entry["status"] if isinstance(entry, dict) else "skipped")
                for label, entry in _iter_metric_entries(sections)}
    missing_expected = [label for label in expected_labels if statuses.get(label, "skipped") == "skipped"]
    if missing_expected and not (skip_dynamic or skip_corridor or jacobian_only):
        raise RuntimeError(f"C++ 报告缺少期望的轨迹组: {missing_expected}")
    reasons = _diagnostic_reasons(options, statuses, expected_labels)
    jacobian = report.get("jacobian")
    if not isinstance(jacobian, dict) or jacobian.get("passed") is not True:
        reasons.append("jacobian_not_passed")
    official_scorable = not reasons
    cpp_record = {"path": str(cpp_out), "source": report_source,
                  "sha256": sha256_file(cpp_out) if cpp_out.is_file() else None,
                  "bytes": cpp_out.stat().st_size if cpp_out.is_file() else 0}
    result = {
        "schema": SCHEMA, "official_scorable": official_scorable,
        "diagnostic_mode": not official_scorable, "diagnostic_reasons": reasons,
        "inputs": {"corridor_npz": corridor_input, "stream": _file_record(stream_file),
                   "reference_tum": _file_record(ref_file), "cpp_binary": _file_record(binary)},
        "cpp_report": report, "trajectory_metrics": sections,
        "artifacts": {**work_artifacts, "cpp_report": cpp_record,
                      "trajectories": _trajectory_artifacts(sections)},
        "reproduce": {
            "entry": "embodied_navigation.localization_mapping.verified_map.joint_estimation_eval.evaluate_joint_surface_estimation_run",
            "cli": "scripts/eval_joint_surface_estimation.py",
            "cpp_binary": str(binary), "cpp_argv": argv, "cpp_report_source": report_source,
            "options": {**options, "timeout_s": timeout, "max_diff_s": float(max_diff_s)},
            "run_dir": str(run_path), "traj_dir": str(traj_path), "work_dir": str(work_path),
        },
    }
    _assert_finite(result, "metrics")
    atomic_write_json(out_path, result, indent=2, ensure_ascii=False, allow_nan=False)
    return result
