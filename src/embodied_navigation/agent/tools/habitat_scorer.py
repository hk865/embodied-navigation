"""纯 CPU 官方 Habitat 评测指标对齐器（HM3D / OVON / GOAT-Bench）与双半径对账工具。

零仿真器、零 CUDA、零 PyTorch 依赖。跨多种基准半径（0.25 m、1.0 m、1.8 m）计算
严格口径的合法视点测地线 SR、OSR 与 SPL，从闭环产物 ``habitat_eval_report.json`` +
``agent_cot_traces.jsonl`` 中对账包含/排除/崩溃/超时等分母统计，并严格区分
5 场景开发集（00800/00802/00803/00808/00810）与未见验证场景的结果。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from embodied_navigation.agent.tools.observation_views import (
    detect_ingest_parity_violation,
    record_requires_strict_ingest_parity,
    validate_ingest_parity_record,
)
from embodied_navigation.localization_mapping.rgbd_odometry import DepthCalibration
from embodied_navigation.planning.exploration.habitat import (
    compute_spl,
    is_geodesic_target_reached,
)

DEV_5_SCENES: frozenset[str] = frozenset({"00800", "00802", "00803", "00808", "00810"})
_SCENE_CODE_RE = re.compile(r"(?:^|[/\\])(\d{5})(?:-[A-Za-z0-9]+)?(?:[/\\]|$)")


@dataclass(frozen=True)
class BenchmarkScorerProfile:
    """单个 Habitat / OVON / GOAT-Bench 评分协议的配置项。"""

    name: str
    criterion: str  # 判定准则："viewpoint_geodesic" | "dual_gate"
    success_distance_m: float
    require_stop: bool = True
    description: str = ""
    source: str = "repository comparison"
    version: str = "first-stop-same-instance"

    @property
    def column(self) -> str:
        return next(name for name, criterion, radius in DEFAULT_PARITY_COLUMNS
                    if (criterion, radius) == (self.criterion, self.success_distance_m))

    @property
    def comparator(self) -> str:
        return "<" if self.criterion == "viewpoint_geodesic" else "<="


_STRETCH_CONFIG = "https://github.com/facebookresearch/habitat-challenge/blob/main/configs/habitat/task/objectnav_v2_challenge.yaml"
_OVON_MEASURE = "https://github.com/naokiyokoyama/ovon/blob/main/ovon/measurements/nav.py"
_GOAT_MEASURE = "https://github.com/Ram81/goat-bench/blob/main/goat_bench/measurements/nav.py"

DEFAULT_PARITY_PROFILES: dict[str, str] = {
    "objectnav_v2": "hm3d_objectnav_v2",
    "hm3d_ovon": "hm3d_ovon",
    "goat": "goat_bench_025m",
}

BENCHMARK_PROFILES = {
    p.name: p for p in (
        BenchmarkScorerProfile("objectnav_v2_stretch", "viewpoint_geodesic", 0.1, source=_STRETCH_CONFIG),
        BenchmarkScorerProfile("hm3d_objectnav_legacy_1m", "viewpoint_geodesic", 1.0),
        BenchmarkScorerProfile("hm3d_objectnav_v2", "viewpoint_geodesic", 0.25,
                               description="Historical repository 0.25 m comparison."),
        BenchmarkScorerProfile("hm3d_ovon", "viewpoint_geodesic", 1.0, source=_OVON_MEASURE),
        BenchmarkScorerProfile("ovon_1m", "viewpoint_geodesic", 1.0, source=_OVON_MEASURE),
        BenchmarkScorerProfile("ovon_025m", "viewpoint_geodesic", 0.25),
        BenchmarkScorerProfile("goat_bench_025m", "viewpoint_geodesic", 0.25, source=_GOAT_MEASURE),
        BenchmarkScorerProfile("goat_bench_1m", "viewpoint_geodesic", 1.0),
        BenchmarkScorerProfile("dual_gate_1m", "dual_gate", 1.0),
        BenchmarkScorerProfile("dual_gate_1p8m", "dual_gate", 1.8),
    )
}

DEFAULT_PARITY_COLUMNS: tuple[tuple[str, str, float], ...] = (
    ("vp_geo_0_1m", "viewpoint_geodesic", 0.1),
    ("vp_geo_0_25m", "viewpoint_geodesic", 0.25),
    ("vp_geo_1_0m", "viewpoint_geodesic", 1.0),
    ("vp_geo_1_8m", "viewpoint_geodesic", 1.8),
    ("dual_gate_1_0m", "dual_gate", 1.0),
    ("dual_gate_1_8m", "dual_gate", 1.8),
)


def extract_scene_code(scene_id: str) -> str:
    """从路径或文件夹名中提取标准的 5 位 HM3D 场景编码（例如 ``'00800'``）。"""
    raw = str(scene_id or "").strip()
    if not raw:
        return "unknown"
    m = _SCENE_CODE_RE.search(raw)
    if m:
        return m.group(1)
    head = Path(raw).name.split("-")[0].strip()
    return head or raw


def classify_scene_split(scene_id: str) -> str:
    """严格分离 5 场景 Dev 子集与未见验证集场景。"""
    code = extract_scene_code(scene_id)
    if code in DEV_5_SCENES:
        return "dev_5scenes"
    return "unseen" if re.fullmatch(r"[0-9]{5}", code) else "unknown"


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """返回 ``[0.0, 1.0]`` 区间内的 95% Wilson 置信区间 ``(low, high)``。"""
    n = int(total)
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(n, int(successes)))
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def is_official_viewpoint_reached(geo_to_vp_m: float, success_distance_m: float) -> bool:
    """当且仅当到最近有效物体视点的测地线距离严格小于 ``success_distance_m`` 时返回 True。"""
    return (
        math.isfinite(float(geo_to_vp_m))
        and float(geo_to_vp_m) >= 0.0
        and float(geo_to_vp_m) < float(success_distance_m)
    )


def _to_finite_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("inf")
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float("inf")
    return out if math.isfinite(out) else float("inf")


def _resolve_stop_event(
    subtask_row: Mapping[str, Any],
    trace_audit: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """返回 STOP 判定及其证据来源，区分环境显式记录、旧日志推断与无证据。"""
    if isinstance(subtask_row.get("stop_called"), bool):
        return bool(subtask_row["stop_called"]), (
            "explicit_env_stop" if subtask_row["stop_called"] else "no_stop_evidence"
        )
    if trace_audit is not None and isinstance(trace_audit.get("stop_called_accepted"), bool):
        if trace_audit["stop_called_accepted"]:
            return True, "explicit_env_stop"
    term = str(subtask_row.get("termination_reason") or "").strip().lower()
    if term in ("verified_object_proximity", "task_finished", "report_verified", "arrived"):
        return True, "legacy_inferred"
    if float(subtask_row.get("sr", 0.0) or 0.0) > 0.0:
        return True, "legacy_inferred"
    return False, "no_stop_evidence"


def _infer_stop_called(
    subtask_row: Mapping[str, Any],
    trace_audit: Mapping[str, Any] | None = None,
) -> bool:
    return _resolve_stop_event(subtask_row, trace_audit)[0]


def dual_gate_metadata(surface_distance_source: str) -> dict[str, Any]:
    """标注双门诊断的非官方属性及欧氏距离实际来源。"""
    source = str(surface_distance_source or "no_evidence")
    if source not in ("measured_surface", "center_fallback", "mixed", "no_evidence"):
        source = "no_evidence"
    return {"diagnostic_only": True, "surface_distance_source": source}


def _has_dual_gate_distance_evidence(subtask_row: Mapping[str, Any]) -> bool:
    """判断当前行是否实际产生过双门距离或同一步命中证据。"""
    end_flags = subtask_row.get("end_radius_flags")
    if isinstance(end_flags, Mapping) and isinstance(end_flags.get("dual_gate_1_8m"), bool):
        return True
    return (
        _to_finite_float(subtask_row.get("end_gt_geo_m")) < float("inf")
        and _to_finite_float(subtask_row.get("end_gt_euc_m")) < float("inf")
    )


def aggregate_dual_gate_metadata(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """仅汇总实际参与双门计算的距离来源，忽略无距离证据的崩溃行。"""
    sources = {
        str((r.get("metric_metadata") or {}).get("dual_gate_1_8m", {}).get("surface_distance_source", ""))
        for r in records
    } & {"measured_surface", "center_fallback", "mixed"}
    if not sources:
        source = "no_evidence"
    elif len(sources) == 1:
        source = next(iter(sources))
    else:
        source = "mixed"
    return dual_gate_metadata(source)


def _view_memory_coupling(cfg: Mapping[str, Any]) -> bool | str:
    """按单次运行配置判定 VLM 视角与记忆入库是否严格耦合。"""
    keys = ("strict_ingest_parity", "ingest_views", "surround_mode")
    if not any(key in cfg for key in keys):
        return "unknown"
    strict = cfg.get("strict_ingest_parity")
    if strict is not True:
        return False if strict is False else "unknown"
    if "ingest_views" not in cfg and "surround_mode" not in cfg:
        return "unknown"
    multi_view = (
        str(cfg.get("ingest_views") or "") == "surround4"
        or str(cfg.get("surround_mode") or "") in ("separate4", "mosaic2x2")
    )
    return bool(multi_view)


def _source_episode_key(row: Mapping[str, Any]) -> tuple[str, str, str] | None:
    """按场景与源 episode ID 去重，保留重复槽位为独立运行。"""
    episode_id = row.get("source_episode_id") or row.get("episode_id")
    if not episode_id:
        return None
    return (
        str(row.get("benchmark") or ""),
        str(row.get("scene_id") or row.get("scene_code") or ""),
        str(episode_id),
    )


def executor_identity(executor_kind: str) -> dict[str, Any]:
    """冻结运动与定位来源；当前开发抽样缺少官方全协议验收。"""
    pose_sources = {
        "privileged_navmesh_follower": "simulator_truth",
        "sensor_rgbd_discrete": "episode_local_rgbd_odometry",
    }
    if executor_kind not in pose_sources:
        raise ValueError(f"unknown executor_kind: {executor_kind}")
    return {
        "executor_kind": executor_kind,
        "executor_mode": executor_kind,
        "pose_source": pose_sources[executor_kind],
        "comparable_to_unprivileged_leaderboard": False,
    }


def legacy_arm_identity(record):
    """旧记录按当时唯一的特权执行器和标准前置相机补齐，用于续跑核对。"""
    normalized = dict(record)
    mode = normalized.get("executor_kind", normalized.get("executor_mode", "privileged_navmesh_follower"))
    for field, value in executor_identity(mode).items():
        normalized.setdefault(field, value)
    normalized.setdefault("sensor_calibration", json.loads(json.dumps(asdict(DepthCalibration()))))
    return normalized


def run_config_fingerprint(config: Mapping[str, Any]) -> str:
    """按原始 JSON 类型和排序后的键计算实验配置摘要。"""
    fields = {key: value for key, value in config.items() if key != "fingerprint_sha256"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def record_executor(record: Mapping[str, Any]) -> str:
    """按收据与冻结配置核对执行器身份；历史缺省记录来自特权跟随器。"""
    config = record.get("run_config") or {}
    kinds = {value for row in (record, config) for field in ("executor_kind", "executor_mode")
             if (value := row.get(field))}
    if len(kinds) > 1:
        raise ValueError("conflicting executor identities")
    kind = next(iter(kinds), "privileged_navmesh_follower")
    source = executor_identity(kind)["pose_source"]
    if any(row["pose_source"] != source for row in (record, config) if row.get("pose_source")):
        raise ValueError("conflicting pose source in executor receipt")
    return kind


def arm_executor(records: Sequence[Mapping[str, Any]]) -> str:
    """单臂成绩只接受相同权限的记录。"""
    kinds = {record_executor(record) for record in records}
    if len(kinds) > 1:
        raise ValueError("mixed executor kinds in one arm")
    return next(iter(kinds), "privileged_navmesh_follower")


def build_academic_protocol(
    parity_rows: Sequence[Mapping[str, Any]],
    *,
    run_configs: Sequence[Mapping[str, Any]] = (),
    episode_runs: Sequence[Mapping[str, Any]] = (),
    manifest_rows: Sequence[Mapping[str, Any]] = (),
    coverage_verified: bool = False,
    executor_mode: str = "privileged_navmesh_follower",
) -> dict[str, Any]:
    """构建样本范围、STOP 证据与视觉记忆耦合的学术协议声明。"""
    runs = list(episode_runs)
    if not runs:
        fallback_runs: dict[tuple[str, str], Mapping[str, Any]] = {}
        for row in parity_rows:
            run_key = (
                str(row.get("report_path") or row.get("scene_id") or ""),
                str(row.get("episode_id") or ""),
            )
            fallback_runs.setdefault(run_key, {**row, "subtasks": [row]})
        runs = list(fallback_runs.values())
    scope_rows = runs or list(manifest_rows) or list(parity_rows)
    scenes = {
        str(row.get("scene_code") or row.get("scene_id") or "")
        for row in scope_rows if row.get("scene_code") or row.get("scene_id")
    }
    episodes = {key for row in scope_rows if (key := _source_episode_key(row)) is not None}
    sources = {
        str(row.get("stop_event_source") or (
            "explicit_env_stop" if isinstance(row.get("stop_called"), bool) and row.get("stop_called")
            else "no_stop_evidence"
        ))
        for row in parity_rows
    }
    for run in runs:
        if not run.get("subtasks"):
            sources.add("no_stop_evidence")
    if not sources:
        stop_source = "no_stop_evidence"
    elif len(sources) == 1:
        stop_source = next(iter(sources))
    else:
        stop_source = "mixed"
    configs = list(run_configs)
    if not configs:
        configs = [run["run_config"] for run in runs if isinstance(run.get("run_config"), Mapping)]
    couplings = [_view_memory_coupling(cfg) for cfg in configs if isinstance(cfg, Mapping)]
    if not couplings or all(value == "unknown" for value in couplings):
        coupling: bool | str = "unknown"
    elif all(value == couplings[0] for value in couplings):
        coupling = couplings[0]
    else:
        coupling = "mixed"
    return {
        **executor_identity(executor_mode),
        "sample_scope": {
            "num_episodes": len(episodes),
            "num_runs": len(runs),
            "num_scenes": len(scenes),
            "is_full_official_split": bool(coverage_verified),
        },
        "stop_event_source": stop_source,
        "view_memory_coupled": coupling,
    }


def is_transport_error_termination(termination_reason: str) -> bool:
    """判断子任务终止原因是否属于非策略性传输/网关/请求层错误（在线与离线统一口径）。"""
    term = str(termination_reason or "").strip().lower()
    if not term:
        return False
    if (
        term.startswith("transport_error")
        or term.startswith("repeated_transport_errors")
        or term == "total_transport_error_budget_exhausted"
    ):
        return True
    if re.search(r"http_5\d\d", term) or "http_429" in term or "http_400" in term or "http_413" in term:
        return True
    return any(
        tok in term
        for tok in (
            "truncated_sse_stream",
            "corrupted_sse_stream",
            "sse_upstream_error",
            "request_deadline_exceeded",
        )
    )


def _classify_failure_bucket(
    *,
    valid_gt: bool,
    skipped_reason: str,
    termination_reason: str,
    scene_status: str,
    trace_audit: Mapping[str, Any] | None,
    force_crashed: bool = False,
) -> str:
    if not valid_gt:
        return skipped_reason or "no_reachable_gt"
    if force_crashed:
        return "crashed"
    if skipped_reason:
        return skipped_reason
    term = str(termination_reason or "").strip().lower()
    st = str(scene_status or "ok").strip().lower()
    if term in ("verified_object_proximity", "task_finished", "report_verified", "arrived"):
        return "completed"
    # 若所属 episode / scene 已崩溃且当前子任务未达成正常完成态，统一归入 crashed（含 TimeoutError）
    if st in ("error", "crashed"):
        return "crashed"
    if "timeout" in term or "timed_out" in term or "http_504" in term:
        return "timed_out"
    if any(
        k in term
        for k in (
            "error",
            "exception",
            "corrupt",
            "content_filter",
            "http_413",
            "http_4",
            "payload_too_large",
            "transport_error",
        )
    ) or is_transport_error_termination(term):
        return "crashed"
    if term == "environment_budget_exhausted":
        return "budget_exhausted"
    if term == "zero_motion_deadlock":
        return "zero_motion_deadlock"
    if term == "max_turns_reached":
        return "max_turns_reached"
    if term == "no_tool_calls_after_nudges":
        return "no_tool_calls_after_nudges"
    if trace_audit and int(trace_audit.get("gateway_error_turns", 0)) > 0 and not term:
        return "timed_out"
    return "completed"


def evaluate_subtask_parity(
    subtask_row: Mapping[str, Any],
    *,
    scene_id: str,
    subtask_index: int = 1,
    scene_status: str = "ok",
    trace_audit: Mapping[str, Any] | None = None,
    force_crashed: bool = False,
) -> dict[str, Any]:
    """计算单个子任务的官方视点测地线与双半径对账指标。"""
    scene_code = extract_scene_code(scene_id)
    split = classify_scene_split(scene_id)
    valid_gt = bool(subtask_row.get("valid_gt", True))
    skipped_reason = str(subtask_row.get("skipped_reason") or "").strip()
    term = str(subtask_row.get("termination_reason") or "").strip()
    bucket = _classify_failure_bucket(
        valid_gt=valid_gt,
        skipped_reason=skipped_reason,
        termination_reason=term,
        scene_status=scene_status,
        trace_audit=trace_audit,
        force_crashed=force_crashed,
    )

    opt_geo = _to_finite_float(subtask_row.get("optimal_geodesic_m"))
    traveled_m = max(0.0, float(subtask_row.get("traveled_m", 0.0) or 0.0))
    end_geo = _to_finite_float(subtask_row.get("end_gt_geo_m"))
    end_euc = _to_finite_float(subtask_row.get("end_gt_euc_m"))
    has_min_geo = subtask_row.get("min_gt_geo_m") is not None
    min_geo = _to_finite_float(subtask_row.get("min_gt_geo_m"))
    min_euc = _to_finite_float(subtask_row.get("min_gt_euc_m"))
    recorded_osr = float(subtask_row.get("osr", 0.0) or 0.0) > 0.0
    stop_called, stop_event_source = _resolve_stop_event(subtask_row, trace_audit)
    reached_map = subtask_row.get("reached_by_radius")
    first_stop_reached_map = subtask_row.get("first_stop_reached_by_radius")

    # 官方单次停靠口径（vp_geo_*）在首次调用 finish_task 时即终止，不允许重试。
    has_first_stop_geo = subtask_row.get("first_stop_gt_geo_m") is not None
    first_stop_rejected_or_false = (
        int(subtask_row.get("false_stops", 0) or 0) > 0
        or (trace_audit is not None and int(trace_audit.get("finish_rejected_count", 0)) > 0)
        or (
            isinstance(subtask_row.get("first_stop_sr"), (int, float))
            and float(subtask_row["first_stop_sr"]) == 0.0
            and stop_called
            and float(subtask_row.get("sr", 0.0) or 0.0) > 0.0
        )
    )
    explicit_attempt = subtask_row.get("first_stop_attempted")
    first_event = explicit_attempt if isinstance(explicit_attempt, bool) else bool(
        has_first_stop_geo or first_stop_rejected_or_false
        or subtask_row.get("first_stop_traveled_m") is not None
        or isinstance(first_stop_reached_map, Mapping) and bool(first_stop_reached_map)
        or subtask_row.get("first_stop_status") in ("reachable", "unreachable")
    )
    first_flags = subtask_row.get("first_stop_radius_flags") or {}
    end_flags = subtask_row.get("end_radius_flags") or {}
    if first_event:
        vp_stop_called = True
        vp_stop_geo = _to_finite_float(subtask_row.get("first_stop_gt_geo_m"))
        vp_traveled = max(0.0, float(subtask_row.get("first_stop_traveled_m") or 0.0))
    else:
        vp_stop_called = bool(stop_called and explicit_attempt is not False)
        vp_stop_geo = end_geo if vp_stop_called else float("inf")
        vp_traveled = traveled_m

    row_stop_radius = subtask_row.get("stop_radius_m")
    is_explicit_1p8m = (
        isinstance(row_stop_radius, (int, float))
        and not isinstance(row_stop_radius, bool)
        and abs(float(row_stop_radius) - 1.8) <= 1e-6
    )

    metrics: dict[str, dict[str, Any]] = {}
    # 运行中因传输错误（如 SSLZeroReturnError）中断且非场景崩溃/入库违规时，
    # sr/spl 必须为 0.0（未发有效 STOP），但必须真实保留轨迹历史到达状态 osr。
    preserve_transport_osr = (
        valid_gt
        and bucket == "crashed"
        and not force_crashed
        and str(scene_status or "ok").strip().lower() not in ("error", "crashed")
        and is_transport_error_termination(term)
    )
    if valid_gt and bucket not in ("crashed",):
        for col_name, criterion, radius_m in DEFAULT_PARITY_COLUMNS:
            if criterion == "viewpoint_geodesic":
                sr_known = True
                end_reached = first_flags.get(col_name, is_official_viewpoint_reached(vp_stop_geo, radius_m))
                if first_event and subtask_row.get("first_stop_status") == "unreachable":
                    end_reached = False
                if isinstance(first_stop_reached_map, Mapping) and isinstance(
                    first_stop_reached_map.get(col_name), bool
                ):
                    traj_reached = bool(first_stop_reached_map[col_name])
                    osr_exact = True
                elif (
                    not first_event
                    and isinstance(reached_map, Mapping)
                    and isinstance(reached_map.get(col_name), bool)
                ):
                    traj_reached = bool(reached_map[col_name])
                    osr_exact = True
                elif has_min_geo and not first_event:
                    traj_reached = is_official_viewpoint_reached(min_geo, radius_m)
                    osr_exact = False
                else:
                    traj_reached = end_reached if first_event else is_official_viewpoint_reached(end_geo, radius_m)
                    osr_exact = False
                success = bool(vp_stop_called and end_reached)
                path_known = not first_event or subtask_row.get("first_stop_traveled_m") is not None
                spl_val = compute_spl(success and path_known, opt_geo, vp_traveled)
            else:
                has_same_step_flag = (
                    isinstance(reached_map, Mapping)
                    and isinstance(reached_map.get(col_name), bool)
                )
                # 旧版报告仅提供各自独立的最优距离；其旧点估计只是同一实例
                # 终点命中的上界。
                matching_radius = _to_finite_float(row_stop_radius) == radius_m
                recorded_sr = subtask_row.get("sr")
                recorded_hit = matching_radius and recorded_sr == 1
                recorded_stop = matching_radius and stop_called and recorded_sr in (0, 1)
                endpoint_possible = True
                if isinstance(end_flags.get(col_name), bool):
                    end_reached = end_flags[col_name]
                elif recorded_stop:
                    end_reached = recorded_hit
                else:
                    endpoint_possible = is_geodesic_target_reached(end_geo, end_euc, radius_m)
                    # 仅对已记分的旧版记录保留原先的成功估计值；
                    # 单靠各自独立最小值本身不足以证明正命中。
                    end_reached = recorded_sr == 1 and endpoint_possible
                path_known = True
                if has_same_step_flag:
                    traj_reached = bool(reached_map[col_name])
                    osr_exact = True
                elif col_name == "dual_gate_1_8m" and is_explicit_1p8m:
                    traj_reached = recorded_osr or end_reached
                    osr_exact = False
                else:
                    traj_reached = end_reached
                    osr_exact = False
                success = bool(stop_called and end_reached)
                spl_val = compute_spl(success, opt_geo, traveled_m)

                sr_known = isinstance(end_flags.get(col_name), bool) or not stop_called or recorded_stop or not endpoint_possible

            dual = criterion == "dual_gate"
            paired = not dual or isinstance(end_flags.get(col_name), bool)
            if not dual and first_event and not has_first_stop_geo and not first_flags:
                sr_known = subtask_row.get("first_stop_status") == "unreachable"
            osr = float(traj_reached or success)
            sr = float(success)
            # 当仅存在首次 STOP 样本时，无法证明前缀未命中。
            osr_lo = osr if paired else float(recorded_hit or (matching_radius and recorded_osr))
            osr_hi = osr if osr_exact or osr else 1.0
            metrics[col_name] = {
                "same_instance_exact": paired,
                "sr_bounds": [sr, sr] if sr_known else [0.0, 1.0],
                "osr_bounds": [osr_lo, osr_hi],
                "spl_exact": path_known and sr_known,
                "sr": 1.0 if success else 0.0,
                "osr": 1.0 if (traj_reached or success) else 0.0,
                "spl": float(spl_val),
                "osr_exact": osr_exact,
            }
    elif preserve_transport_osr:
        for col_name, criterion, radius_m in DEFAULT_PARITY_COLUMNS:
            # 传输错误中断场景下全轨迹 OSR 始终优先全轨迹逐半径回执 reached_by_radius；
            # 缺全轨迹逐半径回执（稀疏旧回执）时，对所有可信时间点命中取逻辑 OR，
            # 绝不让首停未命中压过终点或全轨迹正证据。
            if criterion == "viewpoint_geodesic":
                if isinstance(reached_map, Mapping) and isinstance(
                    reached_map.get(col_name), bool
                ):
                    traj_reached = bool(reached_map[col_name])
                    osr_exact = True
                else:
                    min_hit = is_official_viewpoint_reached(min_geo, radius_m) if has_min_geo else False
                    end_hit = is_official_viewpoint_reached(end_geo, radius_m)
                    # 稀疏旧回执若仅有可信首停标量 first_stop_gt_geo_m，同样纳入全轨迹逻辑 OR
                    fs_geo_hit = (
                        is_official_viewpoint_reached(vp_stop_geo, radius_m)
                        if (has_first_stop_geo and subtask_row.get("first_stop_status") != "unreachable")
                        else False
                    )
                    fs_reached_hit = (
                        bool(first_stop_reached_map[col_name])
                        if (
                            isinstance(first_stop_reached_map, Mapping)
                            and isinstance(first_stop_reached_map.get(col_name), bool)
                        )
                        else False
                    )
                    fs_flag_hit = (
                        bool(first_flags[col_name])
                        if isinstance(first_flags.get(col_name), bool)
                        else False
                    )
                    end_flag_hit = (
                        bool(end_flags[col_name])
                        if isinstance(end_flags.get(col_name), bool)
                        else False
                    )
                    traj_reached = bool(
                        min_hit or end_hit or fs_geo_hit or fs_reached_hit or fs_flag_hit or end_flag_hit
                    )
                    osr_exact = False
                paired = True
            else:
                if isinstance(reached_map, Mapping) and isinstance(
                    reached_map.get(col_name), bool
                ):
                    traj_reached = bool(reached_map[col_name])
                    osr_exact = True
                else:
                    fs_reached_hit = (
                        bool(first_stop_reached_map[col_name])
                        if (
                            isinstance(first_stop_reached_map, Mapping)
                            and isinstance(first_stop_reached_map.get(col_name), bool)
                        )
                        else False
                    )
                    fs_flag_hit = (
                        bool(first_flags[col_name])
                        if isinstance(first_flags.get(col_name), bool)
                        else False
                    )
                    end_flag_hit = (
                        bool(end_flags[col_name])
                        if isinstance(end_flags.get(col_name), bool)
                        else False
                    )
                    explicit_1p8_hit = bool(col_name == "dual_gate_1_8m" and is_explicit_1p8m and recorded_osr)
                    traj_reached = bool(
                        fs_reached_hit or fs_flag_hit or end_flag_hit or explicit_1p8_hit
                    )
                    osr_exact = False
                paired = (
                    isinstance(end_flags.get(col_name), bool)
                    or isinstance(first_flags.get(col_name), bool)
                    or osr_exact
                )
            osr_val = 1.0 if traj_reached else 0.0
            osr_hi = osr_val if (osr_exact or traj_reached) else 1.0
            metrics[col_name] = {
                "same_instance_exact": paired,
                "sr_bounds": [0.0, 0.0],
                "osr_bounds": [osr_val, osr_hi],
                "spl_exact": True,
                "sr": 0.0,
                "osr": osr_val,
                "spl": 0.0,
                "osr_exact": osr_exact,
            }
    else:
        for col_name, _criterion, _radius_m in DEFAULT_PARITY_COLUMNS:
            metrics[col_name] = {
                "sr": 0.0,
                "osr": 0.0,
                "spl": 0.0,
                "osr_exact": False,
            }

    return {
        "scene_id": str(scene_id),
        "scene_code": scene_code,
        "split": split,
        "subtask_id": str(subtask_row.get("subtask_id") or f"goal_{subtask_index:02d}"),
        "subtask_index": int(subtask_index),
        "target_category": str(subtask_row.get("target_category") or ""),
        "valid_gt": valid_gt,
        "included": bool(valid_gt and bucket != "crashed"),
        "outcome_bucket": bucket,
        "stop_called": bool(stop_called),
        "stop_event_source": stop_event_source,
        "metric_metadata": {
            "dual_gate_1_8m": dual_gate_metadata(
                str(subtask_row.get("surface_distance_source") or "center_fallback")
                if valid_gt and bucket != "crashed" and _has_dual_gate_distance_evidence(subtask_row)
                else "no_evidence"
            ),
        },
        "first_stop_attempted": (
            explicit_attempt if isinstance(explicit_attempt, bool)
            else (True if first_event or vp_stop_called else None)
        ),
        "first_stop_status": subtask_row.get("first_stop_status"),
        "first_stop_gt_geo_m": subtask_row.get("first_stop_gt_geo_m"),
        "first_stop_gt_euc_m": subtask_row.get("first_stop_gt_euc_m"),
        "first_stop_traveled_m": subtask_row.get("first_stop_traveled_m"),
        "first_stop_radius_flags": subtask_row.get("first_stop_radius_flags"),
        "first_stop_reached_by_radius": first_stop_reached_map,
        "end_radius_flags": subtask_row.get("end_radius_flags"),
        "reached_by_radius": reached_map,
        "stop_radius_m": row_stop_radius,
        "termination_reason": term or None,
        "optimal_geodesic_m": (opt_geo if math.isfinite(opt_geo) else None),
        "traveled_m": subtask_row.get("traveled_m"),
        "end_gt_geo_m": (end_geo if math.isfinite(end_geo) else None),
        "end_gt_euc_m": (end_euc if math.isfinite(end_euc) else None),
        "min_gt_geo_m": (min_geo if math.isfinite(min_geo) else None),
        "min_gt_euc_m": (min_euc if math.isfinite(min_euc) else None),
        "false_stops": int(subtask_row.get("false_stops", 0) or 0),
        "first_stop_sr": float(subtask_row.get("first_stop_sr", 0.0) or 0.0),
        "steps_used": int(subtask_row.get("steps_used", 0) or 0),
        "primitives_used": int(subtask_row.get("primitives_used", 0) or 0),
        "metrics": metrics,
        **({"trace_audit": dict(trace_audit)} if trace_audit is not None else {}),
    }


def audit_cot_trace_file(trace_path: Path) -> dict[str, dict[str, Any]]:
    """将 ``agent_cot_traces.jsonl`` 解析为每子任务的执行与 STOP 审计摘要。"""
    if not trace_path.is_file():
        return {}
    by_subtask: dict[str, dict[str, Any]] = {}
    for raw_line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        sid = str(row.get("subtask_id") or "").strip()
        if not sid:
            continue
        acc = by_subtask.setdefault(
            sid,
            {
                "turns_count": 0,
                "finish_task_calls": 0,
                "finish_allowed_count": 0,
                "finish_rejected_count": 0,
                "stop_called_accepted": False,
                "stop_called_any": False,
                "gateway_error_turns": 0,
                "provider_fallback_turns": 0,
                "providers_used": [],
                "tool_usage_counts": {},
                "pose_points": 0,
                "reconstructed_traveled_m": 0.0,
                "_last_xyz": None,
                "step_displacement_m": 0.0,
            },
        )
        acc["turns_count"] += 1
        prov = str(row.get("provider_used") or "").strip()
        if prov and prov not in acc["providers_used"]:
            acc["providers_used"].append(prov)
        if row.get("fallback_switched_from"):
            acc["provider_fallback_turns"] += 1
        if row.get("fallback") or row.get("error_reason"):
            acc["gateway_error_turns"] += 1

        for tc in row.get("tool_calls") or ():
            if not isinstance(tc, dict):
                continue
            tname = str(tc.get("name") or "")
            if tname:
                acc["tool_usage_counts"][tname] = int(acc["tool_usage_counts"].get(tname, 0)) + 1
            if tname == "finish_task":
                acc["finish_task_calls"] += 1
                acc["stop_called_any"] = True

        for tr in row.get("tool_results") or ():
            if not isinstance(tr, dict):
                continue
            tname = str(tr.get("name") or "")
            pl = tr.get("payload")
            if not isinstance(pl, dict):
                continue
            if tname == "finish_task":
                if pl.get("allowed") is True:
                    acc["finish_allowed_count"] += 1
                    acc["stop_called_accepted"] = True
                elif pl.get("allowed") is False:
                    acc["finish_rejected_count"] += 1
            if isinstance(pl.get("traveled_m"), (int, float)):
                acc["reconstructed_traveled_m"] += float(pl["traveled_m"])
            rxyz = pl.get("robot_xyz")
            if isinstance(rxyz, (list, tuple)) and len(rxyz) >= 3:
                try:
                    cur = (float(rxyz[0]), float(rxyz[1]), float(rxyz[2]))
                except (TypeError, ValueError):
                    cur = None
                if cur is not None and all(math.isfinite(v) for v in cur):
                    acc["pose_points"] += 1
                    prev = acc["_last_xyz"]
                    if prev is not None:
                        acc["step_displacement_m"] += math.sqrt(
                            (cur[0] - prev[0]) ** 2
                            + (cur[1] - prev[1]) ** 2
                            + (cur[2] - prev[2]) ** 2
                        )
                    acc["_last_xyz"] = cur

    for acc in by_subtask.values():
        acc.pop("_last_xyz", None)
        acc["reconstructed_traveled_m"] = round(float(acc["reconstructed_traveled_m"]), 3)
        acc["step_displacement_m"] = round(float(acc["step_displacement_m"]), 3)
    return by_subtask


def _aggregate_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    included = [r for r in records if r.get("included")]
    n = len(included)
    n_crashed_valid_gt = sum(
        1 for r in records if r.get("valid_gt", True) and r.get("outcome_bucket") == "crashed"
    )
    n_denom_with_crashed = n + n_crashed_valid_gt
    dual_meta = aggregate_dual_gate_metadata(records)
    out: dict[str, Any] = {
        "metric_metadata": {"dual_gate_1_8m": dual_meta},
        "n_total": len(records),
        "n_included": n,
        "n_valid_gt_with_crashed": n_denom_with_crashed,
        "n_excluded_no_gt": sum(1 for r in records if not r.get("valid_gt", True)),
        "n_crashed": sum(1 for r in records if r.get("outcome_bucket") == "crashed"),
        "n_timed_out": sum(1 for r in records if r.get("outcome_bucket") == "timed_out"),
        "n_budget_exhausted": sum(1 for r in records if r.get("outcome_bucket") == "budget_exhausted"),
        "n_deadlock": sum(1 for r in records if r.get("outcome_bucket") == "zero_motion_deadlock"),
        "n_stop_called": sum(1 for r in included if r.get("stop_called")),
        "false_stops": sum(int(r.get("false_stops", 0)) for r in included),
        "first_stop_sr": round(sum(float(r.get("first_stop_sr", 0.0)) for r in included) / n, 4) if n else 0.0,
        "columns": {},
    }
    valid_with_crashed = [
        r for r in records
        if r.get("included") or (r.get("valid_gt", True) and r.get("outcome_bucket") == "crashed")
    ]
    for col_name, _crit, _rad in DEFAULT_PARITY_COLUMNS:
        sr_hits = sum(1 for r in included if r["metrics"][col_name]["sr"] >= 0.5)
        osr_hits = sum(1 for r in included if r["metrics"][col_name]["osr"] >= 0.5)
        osr_hits_all = sum(1 for r in valid_with_crashed if r["metrics"][col_name]["osr"] >= 0.5)
        spl_sum = sum(float(r["metrics"][col_name]["spl"]) for r in included)
        osr_exact_ok = all(bool(r["metrics"][col_name]["osr_exact"]) for r in included) if n else False
        osr_exact_all = (
            all(bool(r["metrics"][col_name]["osr_exact"]) for r in valid_with_crashed)
            if n_denom_with_crashed
            else False
        )
        ci_lo, ci_hi = wilson_ci(sr_hits, n)
        sr_ok = round(sr_hits / n, 4) if n else 0.0
        osr_ok = round(osr_hits / n, 4) if n else 0.0
        spl_ok = round(spl_sum / n, 4) if n else 0.0
        sr_all = round(sr_hits / n_denom_with_crashed, 4) if n_denom_with_crashed else 0.0
        osr_all = round(osr_hits_all / n_denom_with_crashed, 4) if n_denom_with_crashed else 0.0
        spl_all = round(spl_sum / n_denom_with_crashed, 4) if n_denom_with_crashed else 0.0
        out["columns"][col_name] = {
            **({"metric_metadata": {"dual_gate_1_8m": dual_meta}} if col_name == "dual_gate_1_8m" else {}),
            "sr": sr_ok,
            "sr_completed_ok": sr_ok,
            "sr_including_crashed": sr_all,
            "sr_hits": sr_hits,
            "sr_hits_completed_ok": sr_hits,
            "sr_hits_including_crashed": sr_hits,
            "n_included_ok": n,
            "n_valid_gt_with_crashed": n_denom_with_crashed,
            "same_instance_unverified": sum(not r["metrics"][col_name]["same_instance_exact"] for r in included),
            **{metric + "_bounds": [
                round(sum(r["metrics"][col_name][metric + "_bounds"][i] for r in included) / n, 4)
                if n else 0.0 for i in range(2)
            ] for metric in ("sr", "osr")},
            "sr_wilson_ci95": [ci_lo, ci_hi],
            "osr": osr_all,
            "osr_completed_ok": osr_ok,
            "osr_including_crashed": osr_all,
            "osr_hits": osr_hits_all,
            "osr_hits_scope": "including_crashed",
            "osr_hits_completed_ok": osr_hits,
            "osr_hits_including_crashed": osr_hits_all,
            "osr_exact": osr_exact_all,
            "osr_exact_completed_ok": osr_exact_ok,
            "osr_exact_including_crashed": osr_exact_all,
            "spl_sum": spl_sum,
            "spl": spl_ok,
            "spl_completed_ok": spl_ok,
            "spl_including_crashed": spl_all,
        }
    return out


def _aggregate_split_bundle(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sub1 = [r for r in records if int(r.get("subtask_index", 1)) == 1]
    sub2p = [r for r in records if int(r.get("subtask_index", 1)) >= 2]
    return {
        "overall": _aggregate_records(records),
        "subtask_1": _aggregate_records(sub1),
        "subtasks_2_plus": _aggregate_records(sub2p),
    }


def _discover_report_files(run_dir: Path) -> list[Path]:
    root = Path(run_dir)
    found = sorted(root.glob("**/habitat_eval_report.json"))
    return [p for p in found if p.is_file()]


def _infer_profile_name(benchmark: str, radius_m: float) -> str | None:
    """在旧产物未记录 profile 名时，按基准与半径恢复可识别的名称。"""
    bench = str(benchmark or "").strip().lower()
    preferred = {
        "objectnav_v2": {0.1: "objectnav_v2_stretch", 0.25: "hm3d_objectnav_v2", 1.0: "hm3d_objectnav_legacy_1m"},
        "hm3d_ovon": {0.25: "ovon_025m", 1.0: "hm3d_ovon"},
        "goat": {0.25: "goat_bench_025m", 1.0: "goat_bench_1m"},
    }
    for candidate_radius, name in preferred.get(bench, {}).items():
        if abs(float(radius_m) - candidate_radius) <= 1e-9:
            return name
    return None


def _profile_from_source(source: Any, *, benchmark: str = "") -> tuple[str | None, float | None] | None:
    """从新旧 profile 字段中提取实际名称与半径。"""
    if isinstance(source, str):
        name = source.strip()
        profile = BENCHMARK_PROFILES.get(name)
        return (name, profile.success_distance_m if profile else None) if name else None
    if not isinstance(source, Mapping):
        return None
    radius_raw = next((
        source[key]
        for key in ("official_success_distance_m", "success_distance_m", "radius_m")
        if source.get(key) is not None
    ), None)
    radius = _to_finite_float(radius_raw)
    radius = radius if math.isfinite(radius) else None
    dedicated_name = next((
        str(source[key]).strip()
        for key in ("official_profile_name", "parity_profile_name")
        if source.get(key)
    ), "")
    if dedicated_name:
        profile = BENCHMARK_PROFILES.get(dedicated_name)
        return dedicated_name, radius if radius is not None else (profile.success_distance_m if profile else None)
    for key in ("parity_profile", "profile_definition"):
        nested = _profile_from_source(source.get(key), benchmark=benchmark)
        if nested is not None:
            return nested
    generic_name = str(source.get("name") or "").strip()
    has_definition_fields = any(key in source for key in ("success_distance_m", "radius_m", "column", "criterion"))
    has_outer_profile_fields = any(
        key in source for key in ("official_profile_name", "parity_profile_name", "parity_profile", "profile_definition")
    )
    if generic_name in BENCHMARK_PROFILES and (has_definition_fields or not has_outer_profile_fields):
        profile = BENCHMARK_PROFILES[generic_name]
        return generic_name, radius if radius is not None else profile.success_distance_m
    if radius is not None:
        return _infer_profile_name(benchmark, radius), radius
    return None


def _resolve_replay_profile(
    manifest_info: Mapping[str, Any],
    summary_info: Mapping[str, Any],
    report_sources: Sequence[Mapping[str, Any]],
    observed_benchmarks: set[str],
) -> tuple[str | None, float | None]:
    """按显式新字段、历史 summary、episode 配置、默认值的顺序解析重放 profile。"""
    benchmark = (
        str(summary_info.get("benchmark") or "")
        or str((manifest_info.get("metadata") or {}).get("benchmark") or "")
        or (next(iter(observed_benchmarks)) if len(observed_benchmarks) == 1 else "")
    )
    candidates = [manifest_info, summary_info, *report_sources]
    for source in candidates:
        resolved = _profile_from_source(source, benchmark=benchmark)
        if resolved is not None and (resolved[0] or resolved[1] is not None):
            return resolved
    if benchmark:
        name = DEFAULT_PARITY_PROFILES.get(benchmark)
        profile = BENCHMARK_PROFILES.get(name or "")
        return name, profile.success_distance_m if profile else None
    return None, None


def replay_run_directory(
    run_dir: str | Path,
    *,
    expected_scenes: Sequence[str] = (),
) -> dict[str, Any]:
    """回放 ``run_dir`` 下全部闭环 Habitat 报告与轨迹，完成指标对齐与分母对账。"""
    root = Path(run_dir)
    manifest_path = root / "manifest.json"
    manifest_info: dict[str, Any] = {}
    corrupt_reports: dict[str, str] = {}
    report_run_configs: list[Mapping[str, Any]] = []
    report_profile_sources: list[Mapping[str, Any]] = []
    episode_runs: list[dict[str, Any]] = []
    observed_benchmarks: set[str] = set()
    if manifest_path.is_file():
        try:
            manifest_info = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest_info, dict):
                raise ValueError("expected manifest object")
        except (OSError, ValueError) as exc:
            corrupt_reports["manifest.json"] = str(exc)
            manifest_info = {}

    key_fields = ("benchmark", "scene_id", "episode_id", "subtask_id")

    def key_for(row: Mapping[str, Any]) -> tuple[str, ...]:
        return tuple(str(row.get(field, "")) for field in key_fields)

    plan_rows = manifest_info.get("planned_subtasks")
    has_plan = isinstance(plan_rows, list)
    if has_plan and not all(isinstance(row, dict) and all(k in row for k in key_fields)
                            for row in plan_rows):
        has_plan = False
    if plan_rows is not None and not has_plan:
        corrupt_reports["manifest.json"] = "invalid planned_subtasks"
    planned = {key_for(row): row for row in plan_rows} if has_plan else {}
    planned_by_report_path = {
        str(row.get("report_path") or ""): row for row in planned.values() if row.get("report_path")
    }
    report_paths = _discover_report_files(root)
    if has_plan and any(str(row.get("report_path", "")).startswith("episodes/")
                        for row in planned.values()):
        report_paths = sorted((root / "episodes").rglob("*.json"))

    observations = defaultdict(list)
    report_ep_sha_by_path: dict[str, str] = {}
    report_cfg_sha_by_path: dict[str, str] = {}
    report_arm_mismatch_by_path: set[str] = set()
    scene_meta_by_rel: dict[str, tuple[str, str, str, Any, dict[str, Any]]] = {}
    per_scene: dict[str, dict[str, Any]] = {}
    seen_scene_codes: set[str] = set()
    crashed_scenes: list[dict[str, Any]] = []
    failed_episodes = set()
    for rp in report_paths:
        relative = rp.relative_to(root).as_posix()
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
            if not isinstance(rep, dict) or not isinstance(rep.get("subtasks"), list):
                raise ValueError("expected report object with subtask list")
            scene_id = str(rep.get("scene_id") or "unknown")
            scene_code = extract_scene_code(scene_id)
            scene_status = str(rep.get("status") or "ok")
            run_cfg = rep.get("run_config")
            arm_sig = manifest_info.get("arm_signature") if isinstance(manifest_info, Mapping) else None
            if isinstance(run_cfg, Mapping) and "fingerprint_sha256" in run_cfg:
                recorded_fp = str(run_cfg.get("fingerprint_sha256") or "")
                recomputed_fp = run_config_fingerprint(run_cfg)
                if recorded_fp != recomputed_fp:
                    raise ValueError(f"run_config fingerprint_sha256 mismatch: {recorded_fp} != {recomputed_fp}")
            if isinstance(arm_sig, Mapping) and isinstance(run_cfg, Mapping):
                normalized_cfg = legacy_arm_identity(run_cfg)
                if any(
                    v is not None and json.dumps(normalized_cfg.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)
                    for k, v in arm_sig.items()
                ):
                    report_arm_mismatch_by_path.add(relative)
            parity_err = detect_ingest_parity_violation(
                rep,
                run_config=(run_cfg if isinstance(run_cfg, Mapping) else None),
                arm_signature=(arm_sig if isinstance(arm_sig, Mapping) else None),
            ) or ""
            if parity_err:
                scene_status = "crashed"
            report_ep_sha_by_path[relative] = (
                str(run_cfg.get("episode_sha256") or "") if isinstance(run_cfg, Mapping) else ""
            )
            report_cfg_sha_by_path[relative] = (
                str(run_cfg.get("fingerprint_sha256") or "") if isinstance(run_cfg, Mapping) else ""
            )
            trace_map = audit_cot_trace_file(rp.parent / "agent_cot_traces.jsonl")
            scene_recs = []
            for idx, sub in enumerate(rep["subtasks"], start=1):
                if not isinstance(sub, dict):
                    raise ValueError("expected subtask object")
                sid = str(sub.get("subtask_id") or f"goal_{idx:02d}")
                rec = evaluate_subtask_parity(
                    sub, scene_id=scene_id, subtask_index=idx,
                    scene_status=scene_status, trace_audit=trace_map.get(sid),
                    force_crashed=bool(parity_err),
                )
                rec["gt_status"] = (
                    "unknown" if "valid_gt" not in sub and rec["outcome_bucket"] == "crashed"
                    else ("valid" if rec["valid_gt"] else "invalid")
                )
                rec.update(benchmark=str(rep.get("benchmark", "")),
                           episode_id=str(rep.get("episode_id", "")), report_path=relative)
                scene_recs.append(rec)
        except (ValueError, TypeError, OSError, AttributeError, OverflowError) as exc:
            corrupt_reports[relative] = str(exc)
            continue

        if isinstance(run_cfg, Mapping):
            report_run_configs.append(run_cfg)
            report_profile_sources.append(run_cfg)
        report_profile_sources.append(rep)
        plan_row = planned_by_report_path.get(relative, {})
        episode_runs.append({
            **rep,
            "run_config": run_cfg if isinstance(run_cfg, Mapping) else {},
            "source_episode_id": (
                rep.get("source_episode_id") or plan_row.get("source_episode_id") or rep.get("episode_id")
            ),
        })
        if rep.get("benchmark"):
            observed_benchmarks.add(str(rep["benchmark"]))

        seen_scene_codes.add(scene_code)
        for rec in scene_recs:
            observations[key_for(rec)].append(rec)
        if scene_status.lower() in ("error", "crashed"):
            failed_episodes.add((str(rep.get("benchmark", "")), scene_id, str(rep.get("episode_id", ""))))
            crashed_scenes.append({
                "scene_id": scene_id, "scene_code": scene_code,
                "split": classify_scene_split(scene_id),
                "completed_subtasks": sum(1 for r in scene_recs if r.get("included")),
                "error": str(parity_err or rep.get("error") or "scene_crashed"),
            })
        scene_meta_by_rel[relative] = (
            scene_id,
            scene_code,
            scene_status,
            rep.get("eval_mode"),
            {k: rep.get(k) for k in ("sr", "osr", "spl", "false_stops")},
        )

    records = []
    reconciliation = []
    reconciled_by_rel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key in sorted(set(planned) | set(observations)):
        rows = observations.get(key, ())
        if has_plan and key not in planned:
            status = "unexpected"
        elif len(rows) > 1:
            status = "duplicate"
        elif rows:
            plan_row = planned.get(key) or {}
            plan_sha = str(plan_row.get("episode_sha256") or "")
            rep_sha = report_ep_sha_by_path.get(rows[0]["report_path"], "")
            plan_cfg_sha = str(plan_row.get("run_config_sha256") or "")
            rep_cfg_sha = report_cfg_sha_by_path.get(rows[0]["report_path"], "")
            arm_bad = rows[0]["report_path"] in report_arm_mismatch_by_path
            if (has_plan and ((plan_sha and rep_sha != plan_sha) or (plan_cfg_sha and rep_cfg_sha != plan_cfg_sha))) or arm_bad:
                status = "stale"
            else:
                status = "read"
                records.append(rows[0])
                reconciled_by_rel[rows[0]["report_path"]].append(rows[0])
        elif planned[key].get("report_path") in corrupt_reports:
            status = "corrupt"
        elif key[:3] in failed_episodes:
            status = "crashed"
        else:
            status = "missing"
        reconciliation.append({
            **dict(zip(key_fields, key)), "status": status,
            "report_paths": [r["report_path"] for r in rows] or [planned[key].get("report_path")],
        })

    for relative, (scene_id, scene_code, scene_status, eval_mode, rep_1p8) in scene_meta_by_rel.items():
        per_scene[relative] = {
            "scene_id": scene_id, "scene_code": scene_code, "split": classify_scene_split(scene_id),
            "status": scene_status, "eval_mode": eval_mode,
            "reported_1p8m": rep_1p8,
            "parity": _aggregate_records(reconciled_by_rel.get(relative, ())),
        }

    expected_codes = sorted({extract_scene_code(s) for s in expected_scenes if str(s).strip()}
                            or {extract_scene_code(key[1]) for key in planned})
    missing_scenes = [c for c in expected_codes if c not in seen_scene_codes]

    dev_records = [r for r in records if r["split"] == "dev_5scenes"]
    unseen_records = [r for r in records if r["split"] == "unseen"]

    bucket_counts: dict[str, int] = {}
    for r in records:
        b = str(r.get("outcome_bucket") or "unknown")
        bucket_counts[b] = int(bucket_counts.get(b, 0)) + 1

    summary_info: dict[str, Any] = {}
    summary_path = root / "summary.json"
    if summary_path.is_file():
        try:
            loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded_summary, dict):
                summary_info = loaded_summary
        except (OSError, ValueError):
            summary_info = {}
    profile_name, profile_distance = _resolve_replay_profile(
        manifest_info, summary_info, report_profile_sources, observed_benchmarks,
    )
    identity_rows = list(episode_runs)
    for row in (summary_info, manifest_info.get("arm_signature") or {}):
        if row.get("executor_kind") or row.get("executor_mode"):
            identity_rows.append(row)
    executor_mode = arm_executor(identity_rows)
    coverage_doc = manifest_info.get("coverage_verification") or summary_info.get("coverage_verification")
    coverage_verified = (
        manifest_info.get("official_split_coverage_verified") is True
        or summary_info.get("official_split_coverage_verified") is True
        or (
            isinstance(coverage_doc, Mapping)
            and coverage_doc.get("is_full_official_split") is True
            and coverage_doc.get("all_planned_episodes_reported") is True
        )
    )
    protocol = build_academic_protocol(
        records,
        run_configs=report_run_configs,
        episode_runs=episode_runs,
        manifest_rows=plan_rows if has_plan else (),
        coverage_verified=coverage_verified,
        executor_mode=str(executor_mode),
    )
    return {
        "run_dir_name": root.name,
        "official_profile_name": profile_name,
        "official_success_distance_m": profile_distance,
        "academic_protocol": protocol,
        "manifest": {
            "batch": manifest_info.get("batch"),
            "git_commit": manifest_info.get("git_commit"),
            "dataset": manifest_info.get("dataset"),
            "pose_protocol": manifest_info.get("pose_protocol"),
        }
        if manifest_info
        else {},
        "denominator_reconciliation": {
            "subtasks_planned": len(planned) if has_plan else None,
            "subtasks_read": len(records),
            "subtasks_valid_gt": sum(r["gt_status"] == "valid" for r in records),
            "subtasks_unknown_gt": sum(r["gt_status"] == "unknown" for r in records),
            "reports_corrupt": corrupt_reports,
            "subtask_receipts": reconciliation,
            "scenes_expected": len(expected_codes) if expected_codes else len(seen_scene_codes),
            "scenes_found": len(seen_scene_codes),
            "scenes_crashed": len(crashed_scenes),
            "scenes_missing": missing_scenes,
            "crashed_scene_details": crashed_scenes,
            "subtasks_total": len(records),
            "subtasks_included": sum(1 for r in records if r["included"]),
            "subtasks_excluded_no_gt": sum(1 for r in records if not r["valid_gt"]),
            "subtasks_crashed": sum(1 for r in records if r["outcome_bucket"] == "crashed"),
            "subtasks_timed_out": sum(1 for r in records if r["outcome_bucket"] == "timed_out"),
            "subtasks_budget_exhausted": sum(1 for r in records if r["outcome_bucket"] == "budget_exhausted"),
            "subtasks_deadlock": sum(1 for r in records if r["outcome_bucket"] == "zero_motion_deadlock"),
            "subtasks_stop_called": sum(1 for r in records if r["included"] and r["stop_called"]),
            "outcome_buckets": bucket_counts,
        },
        "splits": {
            "all": _aggregate_split_bundle(records),
            "dev_5scenes": _aggregate_split_bundle(dev_records),
            "unseen": _aggregate_split_bundle(unseen_records),
            "unknown": _aggregate_split_bundle([r for r in records if r["split"] == "unknown"]),
        },
        "per_scene": per_scene,
        "per_subtask": records,
    }


def format_reconciliation_markdown(report: Mapping[str, Any]) -> str:
    """渲染简洁的 Markdown 指标对齐与分母对账摘要。"""
    denom = report.get("denominator_reconciliation", {})
    lines = [
        f"# Habitat Official Scorer Parity & Dual-Radius Reconciliation (`{report.get('run_dir_name', '')}`)",
        "",
        "## 1. Denominator Reconciliation",
        f"- Scenes found: {denom.get('scenes_found', 0)} / expected {denom.get('scenes_expected', 0)} "
        f"(crashed={denom.get('scenes_crashed', 0)}, missing={len(denom.get('scenes_missing') or ())})",
        f"- Subtasks total={denom.get('subtasks_total', 0)} | included(valid_gt)={denom.get('subtasks_included', 0)} | "
        f"excluded(no_gt)={denom.get('subtasks_excluded_no_gt', 0)} | crashed={denom.get('subtasks_crashed', 0)} | "
        f"timed_out={denom.get('subtasks_timed_out', 0)} | budget_exhausted={denom.get('subtasks_budget_exhausted', 0)} | "
        f"stop_called={denom.get('subtasks_stop_called', 0)}",
        "",
        f"- Planned subtasks={denom.get('subtasks_planned')} | read={denom.get('subtasks_read')} | "
        f"valid GT={denom.get('subtasks_valid_gt')} | corrupt reports={len(denom.get('reports_corrupt', {}))}",
        "",
        "## 2. Split Parity (`1.0 m` / `1.8 m` & Official Viewpoint Geodesic `0.25 m / 1.0 m`)",
        "",
        "| Split | Slice | N | `vp_geo@0.1m` SR / SPL | `vp_geo@0.25m` SR / SPL | `vp_geo@1.0m` SR / SPL | `dual_gate@1.0m` SR / SPL | `dual_gate@1.8m` SR / OSR / SPL | 95% CI (`dual@1.8m`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    splits = report.get("splits", {})
    for s_key in ("all", "dev_5scenes", "unseen", "unknown"):
        bundle = splits.get(s_key, {})
        for slice_key in ("overall", "subtask_1", "subtasks_2_plus"):
            agg = bundle.get(slice_key, {})
            n_inc = int(agg.get("n_included", 0))
            if n_inc == 0 and s_key != "all":
                continue
            cols = agg.get("columns", {})
            c01 = cols.get("vp_geo_0_1m", {})
            c025 = cols.get("vp_geo_0_25m", {})
            c10v = cols.get("vp_geo_1_0m", {})
            c10d = cols.get("dual_gate_1_0m", {})
            c18d = cols.get("dual_gate_1_8m", {})
            ci = c18d.get("sr_wilson_ci95", [0.0, 0.0])
            lines.append(
                f"| `{s_key}` | `{slice_key}` | {n_inc} | "
                f"{c01.get('sr', 0.0)*100:.2f}% / {c01.get('spl', 0.0):.4f} | "
                f"{c025.get('sr', 0.0)*100:.2f}% / {c025.get('spl', 0.0):.4f} | "
                f"{c10v.get('sr', 0.0)*100:.2f}% / {c10v.get('spl', 0.0):.4f} | "
                f"{c10d.get('sr', 0.0)*100:.2f}% / {c10d.get('spl', 0.0):.4f} | "
                f"{c18d.get('sr', 0.0)*100:.2f}% / {c18d.get('osr', 0.0)*100:.2f}% / {c18d.get('spl', 0.0):.4f} | "
                f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%] |"
            )

    lines.extend(
        [
            "",
            "## 3. Per-Subtask Parity",
            "",
            "| Scene | Split | Subtask | Target | Outcome | OptGeo | Traveled | EndGeo | EndEuc | `vp@0.25m` | `vp@1.0m` | `dual@1.0m` | `dual@1.8m` |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in report.get("per_subtask") or ():
        m = r["metrics"]
        lines.append(
            f"| {r['scene_code']} | {r['split']} | {r['subtask_id']} | {r['target_category']} | "
            f"{r['outcome_bucket']} | {r['optimal_geodesic_m']} | {r['traveled_m']} | "
            f"{r['end_gt_geo_m']} | {r['end_gt_euc_m']} | "
            f"{int(m['vp_geo_0_25m']['sr'])} | {int(m['vp_geo_1_0m']['sr'])} | "
            f"{int(m['dual_gate_1_0m']['sr'])} | {int(m['dual_gate_1_8m']['sr'])} |"
        )
    return "\n".join(lines) + "\n"


def build_dual_radius_summary(subtask_reports: Sequence[Mapping[str, Any]], *, scene_id: str) -> dict[str, Any]:
    """为实时 episode 报告计算紧凑的双半径（`1.0 m` / `1.8 m`）及 `0.25 m` 汇总指标。"""
    recs = [
        evaluate_subtask_parity(
            row,
            scene_id=str(row.get("scene_id") or scene_id),
            subtask_index=int(row.get("subtask_index") or idx),
            scene_status=str(row.get("scene_status") or "ok"),
            force_crashed=bool(row.get("force_crashed", False)),
        )
        for idx, row in enumerate(subtask_reports, start=1)
        if isinstance(row, Mapping)
    ]
    return _aggregate_records(recs)


__all__ = [
    "BENCHMARK_PROFILES",
    "BenchmarkScorerProfile",
    "DEFAULT_PARITY_COLUMNS",
    "DEFAULT_PARITY_PROFILES",
    "DEV_5_SCENES",
    "audit_cot_trace_file",
    "build_academic_protocol",
    "build_dual_radius_summary",
    "classify_scene_split",
    "evaluate_subtask_parity",
    "extract_scene_code",
    "format_reconciliation_markdown",
    "is_official_viewpoint_reached",
    "replay_run_directory",
    "wilson_ci",
]

_is_transport_error_termination = is_transport_error_termination
