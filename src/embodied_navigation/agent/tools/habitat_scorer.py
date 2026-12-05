"""纯 CPU 官方 Habitat 评测指标对齐器（HM3D / OVON / GOAT-Bench）与双半径对账工具。

零仿真器、零 CUDA、零 PyTorch 依赖。跨多种基准半径（0.25 m、1.0 m、1.8 m）计算
严格口径的合法视点测地线 SR、OSR 与 SPL，从闭环产物 ``habitat_eval_report.json`` +
``agent_cot_traces.jsonl`` 中对账包含/排除/崩溃/超时等分母统计，并严格区分
5 场景开发集（00800/00802/00803/00808/00810）与未见验证场景的结果。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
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
from embodied_navigation.planning.exploration.habitat_memory_runner import (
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


def validate_parity_subtask_nested_types(row: Mapping[str, Any]) -> str | None:
    """严格校验子任务报告中供离线/在线评分与汇总消费的全部标量、整数字段与嵌套映射类型。"""
    for str_k in (
        "skipped_reason",
        "target_category",
        "termination_reason",
        "first_stop_status",
        "goal_type",
        "closest_goal_object_id",
    ):
        if str_k in row and row[str_k] is not None and not isinstance(row[str_k], str):
            return f"invalid_string_field:{str_k}"
    for num_k in (
        "official_geodesic_m",
        "official_euclidean_m",
        "optimal_geodesic_m",
        "traveled_m",
        "first_stop_traveled_m",
        "first_stop_gt_geo_m",
        "first_stop_gt_euc_m",
        "end_gt_geo_m",
        "end_gt_euc_m",
        "min_gt_geo_m",
        "min_gt_euc_m",
        "stop_radius_m",
        "sr",
        "osr",
        "spl",
        "first_stop_sr",
    ):
        if num_k in row and row[num_k] is not None:
            val = row[num_k]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return f"invalid_numeric_field:{num_k}"
            try:
                fval = float(val)
            except OverflowError:
                return f"overflow_numeric_field:{num_k}"
            if not math.isfinite(fval):
                return f"nonfinite_numeric_field:{num_k}"
            if num_k == "optimal_geodesic_m" and fval < 0.0:
                return "negative_optimal_geodesic_m"
            if num_k in ("sr", "osr", "first_stop_sr") and fval not in (0.0, 1.0):
                return f"nonbinary_metric:{num_k}"
    for int_k in ("false_stops", "steps_used", "primitives_used", "subtask_index"):
        if int_k in row and row[int_k] is not None:
            ival = row[int_k]
            if isinstance(ival, bool) or not isinstance(ival, int) or abs(ival) >= 10**12:
                return f"invalid_int_field:{int_k}"
    if "valid_gt" in row and not isinstance(row["valid_gt"], bool):
        return "invalid_bool_field:valid_gt"
    for bool_k in ("stop_called", "first_stop_attempted", "first_stop_success"):
        if bool_k in row and row[bool_k] is not None and not isinstance(row[bool_k], bool):
            return f"invalid_bool_field:{bool_k}"
    for str_k in ("skipped_reason", "goal_type", "closest_goal_object_id"):
        if str_k in row and row[str_k] is not None and not isinstance(row[str_k], str):
            return f"invalid_str_field:{str_k}"
    for fmap_k in (
        "first_stop_radius_flags",
        "end_radius_flags",
        "reached_by_radius",
        "first_stop_reached_by_radius",
    ):
        if fmap_k in row and row[fmap_k] is not None:
            fmap_val = row[fmap_k]
            if not isinstance(fmap_val, Mapping) or not all(
                isinstance(fk, str) and isinstance(fv, bool)
                for fk, fv in fmap_val.items()
            ):
                return f"invalid_bool_map_field:{fmap_k}"
    return None


_UNSET_SPEC = object()
_ALLOWED_SKIPPED_REASONS_VALID_GT: frozenset[str] = frozenset({"unreachable_from_start"})
_ALLOWED_SKIPPED_REASONS_INVALID_GT: frozenset[str] = frozenset({"missing_gt", "no_reachable_gt"})


def validate_skipped_subtask_fields(
    row: Mapping[str, Any],
    *,
    valid_gt: bool,
    require_all_keys: bool = True,
) -> str | None:
    """共用校验跳过子任务的终止原因、零步数、零行驶与未尝试首停四项必需字段，不依赖外部计划。"""
    raw_skip = row.get("skipped_reason")
    if raw_skip is not None and not isinstance(raw_skip, str):
        return "invalid_skipped_reason_type"
    skipped = str(raw_skip or "").strip()
    if skipped:
        if valid_gt:
            if skipped not in _ALLOWED_SKIPPED_REASONS_VALID_GT:
                return f"invalid_skipped_reason_for_valid_gt:{skipped}"
        else:
            if skipped not in _ALLOWED_SKIPPED_REASONS_INVALID_GT:
                return f"invalid_skipped_reason_for_invalid_gt:{skipped}"
        if row.get("stop_called") is True:
            return f"stop_called_with_skipped_reason:{skipped}"
        if "steps_used" in row and row["steps_used"] is not None:
            su = row["steps_used"]
            if isinstance(su, bool) or not isinstance(su, int) or int(su) != 0:
                return f"nonzero_steps_on_skipped:{su!r}"
        elif require_all_keys:
            return "missing_steps_on_skipped"
        if "traveled_m" in row and row["traveled_m"] is not None:
            tm = row["traveled_m"]
            try:
                if (
                    isinstance(tm, bool)
                    or not isinstance(tm, (int, float))
                    or not math.isfinite(float(tm))
                    or float(tm) != 0.0
                ):
                    return f"nonzero_travel_on_skipped:{tm!r}"
            except (TypeError, ValueError, OverflowError):
                return "invalid_travel_on_skipped"
        elif require_all_keys:
            return "missing_travel_on_skipped"
        if "first_stop_attempted" in row and row["first_stop_attempted"] is not None:
            if row["first_stop_attempted"] is not False:
                return "first_stop_attempted_on_skipped"
        elif require_all_keys:
            return "missing_first_stop_attempted_on_skipped"
        if "first_stop_status" in row and row["first_stop_status"] is not None:
            if row["first_stop_status"] != "not_attempted":
                return "invalid_first_stop_status_on_skipped"
        elif require_all_keys:
            return "missing_first_stop_status_on_skipped"
    if not valid_gt or skipped:
        for mk in ("sr", "osr", "spl", "first_stop_sr"):
            mv = row.get(mk)
            if mv is not None:
                try:
                    if isinstance(mv, bool) or float(mv) != 0.0:
                        return f"nonzero_metric_on_skipped:{mk}"
                except (TypeError, ValueError, OverflowError):
                    return f"invalid_metric_on_skipped:{mk}"
    return None


def validate_official_subtask_spec_consistency(
    row: Mapping[str, Any],
    *,
    expected_valid_gt: bool | None = None,
    expected_goal_type: Any = _UNSET_SPEC,
    expected_official_geodesic_m: Any = _UNSET_SPEC,
    expected_official_euclidean_m: Any = _UNSET_SPEC,
    expected_closest_goal_object_id: Any = _UNSET_SPEC,
    require_spec_keys: bool = True,
    allow_crashed_fallback: bool = False,
) -> str | None:
    """共用校验子任务回执与计划规格（``valid_gt``、``goal_type``、官方测地/欧氏距离及 ``skipped_reason``）一致性。"""
    if "valid_gt" not in row or not isinstance(row["valid_gt"], bool):
        return "missing_or_invalid_valid_gt"
    valid_gt_raw = row["valid_gt"]
    if expected_valid_gt is not None and valid_gt_raw is not bool(expected_valid_gt):
        return f"valid_gt_mismatch:{valid_gt_raw}!={bool(expected_valid_gt)}"

    # 仅对严格最小崩溃占位行（字段严格限于 subtask_id / valid_gt / termination_reason）豁免缺失字段，防停止证据行绕过规格校验
    is_minimal_crashed_placeholder = bool(
        allow_crashed_fallback
        and set(row.keys()).issubset({"subtask_id", "valid_gt", "termination_reason"})
    )
    eff_req = False if is_minimal_crashed_placeholder else require_spec_keys

    for opt_k, spec_num in (
        ("official_geodesic_m", expected_official_geodesic_m),
        ("official_euclidean_m", expected_official_euclidean_m),
    ):
        if spec_num is _UNSET_SPEC:
            continue
        if is_minimal_crashed_placeholder and opt_k not in row:
            continue
        if spec_num is None:
            if (eff_req and opt_k not in row) or row.get(opt_k) is not None:
                return f"spec_mismatch:{opt_k}"
        else:
            raw_val = row.get(opt_k)
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                return f"spec_mismatch:{opt_k}"
            try:
                fval = float(raw_val)
            except OverflowError:
                return f"spec_overflow:{opt_k}"
            if not math.isfinite(fval) or abs(fval - float(spec_num)) > 1e-6:
                return f"spec_mismatch:{opt_k}"

    if expected_goal_type is not _UNSET_SPEC and expected_goal_type is not None:
        if eff_req:
            if "goal_type" not in row or not isinstance(row["goal_type"], str) or row["goal_type"] != expected_goal_type:
                return "spec_mismatch:goal_type"
        elif "goal_type" in row and row["goal_type"] != expected_goal_type:
            return "spec_mismatch:goal_type"

    if expected_closest_goal_object_id is not _UNSET_SPEC:
        if expected_closest_goal_object_id is None:
            if (eff_req and "closest_goal_object_id" not in row) or row.get("closest_goal_object_id") is not None:
                return "spec_mismatch:closest_goal_object_id"
        elif eff_req:
            if "closest_goal_object_id" not in row or row["closest_goal_object_id"] != expected_closest_goal_object_id:
                return "spec_mismatch:closest_goal_object_id"
        elif "closest_goal_object_id" in row and row["closest_goal_object_id"] != expected_closest_goal_object_id:
            return "spec_mismatch:closest_goal_object_id"

    if is_minimal_crashed_placeholder:
        return None
    nested_err = validate_parity_subtask_nested_types(row)
    if nested_err is not None:
        return nested_err
    # 非最小占位跳过行（无论 ok 还是 crashed）均必须严格满足跳过四键校验
    skip_err = validate_skipped_subtask_fields(
        row,
        valid_gt=valid_gt_raw,
        require_all_keys=True,
    )
    if skip_err is not None:
        return skip_err
    skipped = str(row.get("skipped_reason") or "").strip()
    if not skipped and not valid_gt_raw:
        return "missing_skipped_reason_for_invalid_gt"
    if not skipped and not allow_crashed_fallback:
        # 官方 ok 执行行即使无外部计划也必须具备独立结果与嵌套对账列结构，防止损坏/缺列回执混入崩溃集
        if not isinstance(row.get("stop_called"), bool):
            return "missing_or_invalid_stop_called"
        gt_str = row.get("goal_type")
        if not isinstance(gt_str, str) or not gt_str.strip():
            return "missing_or_invalid_goal_type"
        parity_maps_err = validate_official_parity_maps(
            row,
            require_official_parity=True,
            require_headline_metrics=True,
        )
        if parity_maps_err is not None:
            return parity_maps_err
    elif "official_parity" in row or "headline_metrics" in row:
        parity_maps_err = validate_official_parity_maps(
            row,
            require_official_parity="official_parity" in row,
            require_headline_metrics="headline_metrics" in row,
        )
        if parity_maps_err is not None:
            return parity_maps_err
    return None


_MODERN_RUNNER_REPORT_MARKERS: tuple[str, ...] = (
    "executor_mode",
    "runtime",
    "session_id",
    "memory_backend",
    "ingest_views",
    "surround_mode",
    "observed_ingest_view_names",
    "tree_graph_diagnostics",
    "runtime_metrics",
    "vision_tools",
)


def is_modern_runner_report_mapping(rep: Mapping[str, Any]) -> bool:
    """识别现代 ``HabitatAgentRunner`` 报告，不依赖单一 ``executor_mode`` 字段，防删双字段绕过校验。"""
    return any(k in rep for k in _MODERN_RUNNER_REPORT_MARKERS)


def classify_episode_report_format(
    rep: Mapping[str, Any],
    *,
    rel_parts: tuple[str, ...] = (),
    in_official_plan: bool = False,
    has_plan: bool = False,
    has_official_plan_schema: bool = False,
) -> str:
    """统一识别单集回执格式（``persisted_receipt`` | ``runner_summary`` | ``legacy_record``）。"""
    is_official_ep_layout = (
        len(rel_parts) == 3
        and rel_parts[0] == "episodes"
        and rel_parts[2].endswith(".json")
    )
    if in_official_plan or has_official_plan_schema or (not has_plan and is_official_ep_layout):
        return "persisted_receipt"
    if "run_config" in rep:
        return "persisted_receipt"
    has_official_wrapper = "benchmark" in rep or "episode_id" in rep
    if "executor_mode" in rep and has_official_wrapper:
        return "persisted_receipt"
    if not has_official_wrapper and is_modern_runner_report_mapping(rep):
        return "runner_summary"
    return "legacy_record"


def validate_episode_record_top_level(
    rep: Mapping[str, Any],
    *,
    rep_format: str,
    require_subtasks_list_on_crashed: bool = False,
    forbid_null_optional_fields: bool = False,
    require_scene_id: bool = True,
) -> tuple[str, str, list[Mapping[str, Any]] | None]:
    """统一校验单集回执/摘要顶层结构与数值字段，保证离线回放与在线汇总同口径拦截残缺记录。"""
    is_persisted_official = rep_format == "persisted_receipt"
    is_runner_summary = rep_format == "runner_summary"
    if is_persisted_official:
        if "status" not in rep or not isinstance(rep["status"], str) or not rep["status"].strip():
            raise ValueError("missing or non-string status in official episode report")
        raw_status = rep["status"].strip()
        norm_status = raw_status.lower()
        if norm_status not in ("ok", "crashed", "error"):
            raise ValueError(f"unsupported official episode status {raw_status!r}")
        if "benchmark" not in rep or not isinstance(rep["benchmark"], str) or not rep["benchmark"].strip():
            raise ValueError("missing or non-string benchmark in official episode report")
        if "scene_code" in rep and (
            not isinstance(rep["scene_code"], str) or not rep["scene_code"].strip()
        ):
            raise ValueError("non-string scene_code in official episode report")
    else:
        if is_runner_summary and require_scene_id and (
            "scene_id" not in rep or not isinstance(rep["scene_id"], str) or not rep["scene_id"].strip()
        ):
            raise ValueError("missing or non-string scene_id in runner summary record")
        if "scene_id" in rep and (
            not isinstance(rep["scene_id"], str) or not rep["scene_id"].strip()
        ):
            raise ValueError("missing or non-string scene_id in episode record")
        if "status" in rep:
            if not isinstance(rep["status"], str) or not rep["status"].strip():
                raise ValueError(f"invalid status {rep['status']!r}")
            raw_status = rep["status"].strip()
            norm_status = raw_status.lower()
            if norm_status not in ("ok", "crashed", "error"):
                raise ValueError(f"invalid status {rep['status']!r}")
        else:
            raw_status = "ok"
            norm_status = "ok"

    raw_subs = rep.get("subtasks")
    if require_subtasks_list_on_crashed or is_persisted_official or is_runner_summary:
        if not isinstance(raw_subs, (list, tuple)):
            raise ValueError("expected report object with subtask list")
    elif "subtasks" in rep:
        if not isinstance(raw_subs, (list, tuple)):
            raise ValueError("subtasks must be a sequence of mappings")
    elif norm_status == "ok":
        raise ValueError("missing subtasks in ok episode record")

    sub_list: list[Mapping[str, Any]] | None = None
    if raw_subs is not None:
        if any(not isinstance(sub, Mapping) for sub in raw_subs):
            raise ValueError("subtasks must be a sequence of mappings")
        if (norm_status == "ok" or is_persisted_official or is_runner_summary) and len(raw_subs) == 0:
            raise ValueError("empty subtasks in episode report")
        sub_list = list(raw_subs)

    if is_persisted_official and "subtasks_count" not in rep:
        raise ValueError("missing subtasks_count in official episode report")
    if "subtasks_count" in rep:
        sc_top = rep["subtasks_count"]
        if isinstance(sc_top, bool) or not isinstance(sc_top, int) or int(sc_top) < 0:
            raise ValueError(f"invalid subtasks_count {sc_top!r}")
        if sub_list is not None and int(sc_top) != len(sub_list):
            raise ValueError(f"subtasks_count mismatch: {int(sc_top)} != {len(sub_list)}")

    if "run_config" in rep:
        run_cfg = rep["run_config"]
        if not isinstance(run_cfg, Mapping):
            raise ValueError("run_config must be a mapping")
        apv = run_cfg.get("ablation_protocol_version")
        is_current_official_cfg = (
            isinstance(apv, int) and not isinstance(apv, bool) and int(apv) >= 3
        ) or run_cfg.get("evaluator_protocol") == "profile_event_ledger"
        if is_persisted_official and is_current_official_cfg:
            if "fingerprint_sha256" not in run_cfg:
                raise ValueError("missing run_config fingerprint_sha256 in official episode report")
            if "subtasks_count" not in run_cfg:
                raise ValueError("missing run_config subtasks_count in official episode report")
            if "subtask_ids" not in run_cfg:
                raise ValueError("missing run_config subtask_ids in official episode report")
        if "fingerprint_sha256" in run_cfg:
            recorded_fp = run_cfg.get("fingerprint_sha256")
            if not isinstance(recorded_fp, str) or not recorded_fp.strip():
                raise ValueError("invalid run_config fingerprint_sha256")
            cfg_no_fp = {k: v for k, v in run_cfg.items() if k != "fingerprint_sha256"}
            recomputed_fp = hashlib.sha256(
                json.dumps(cfg_no_fp, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if recorded_fp != recomputed_fp:
                raise ValueError(f"run_config fingerprint_sha256 mismatch: {recorded_fp} != {recomputed_fp}")
        # 当前官方协议回执在 ok/crashed/error 三态下均必须核对冻结数量与有序 ID，防止崩溃回执裁剪行缩分母
        check_frozen_subtasks = (
            sub_list is not None
            and (norm_status == "ok" or (is_persisted_official and is_current_official_cfg))
        )
        if check_frozen_subtasks:
            if "subtasks_count" in run_cfg:
                rc_sc = run_cfg["subtasks_count"]
                if isinstance(rc_sc, bool) or not isinstance(rc_sc, int) or int(rc_sc) != len(sub_list):
                    raise ValueError("run_config subtasks_count mismatch")
            if "subtask_ids" in run_cfg:
                rc_sids = run_cfg["subtask_ids"]
                if not isinstance(rc_sids, (list, tuple)) or any(not isinstance(x, str) or not x for x in rc_sids):
                    raise ValueError("invalid run_config subtask_ids")
                raw_actual_sids: list[str] = []
                for sub in sub_list:
                    raw_sid = sub.get("subtask_id")
                    if not isinstance(raw_sid, str) or not raw_sid:
                        raise ValueError("missing or non-string subtask_id in subtasks")
                    raw_actual_sids.append(raw_sid)
                if raw_actual_sids != list(rc_sids):
                    raise ValueError(
                        f"subtasks do not match frozen run_config subtask_ids: {raw_actual_sids!r} != {list(rc_sids)!r}"
                    )

    if "total_traveled_m" in rep:
        ttm_raw = rep["total_traveled_m"]
        if ttm_raw is None:
            if is_persisted_official or is_runner_summary or forbid_null_optional_fields:
                raise ValueError("null total_traveled_m in episode report")
        elif isinstance(ttm_raw, bool) or not isinstance(ttm_raw, (int, float)) or not math.isfinite(float(ttm_raw)) or float(ttm_raw) < 0.0:
            raise ValueError("invalid total_traveled_m in official episode report")

    if is_persisted_official and norm_status == "ok":
        if "total_traveled_m" not in rep:
            raise ValueError("missing or invalid total_traveled_m in official episode report")
        for req_ep_k in (
            "episode_all_subtasks_sr_0_25m",
            "episode_all_subtasks_sr_1_0m",
            "episode_headline_sr",
        ):
            if req_ep_k not in rep:
                raise ValueError(f"missing {req_ep_k} in ok official episode report")

    for ep_num_k in (
        "sr",
        "first_stop_sr",
        "osr",
        "spl",
        "wall_s",
        "episode_all_subtasks_sr_0_25m",
        "episode_all_subtasks_sr_1_0m",
        "episode_headline_sr",
    ):
        if ep_num_k in rep:
            ev = rep[ep_num_k]
            if ev is None:
                raise ValueError(f"null metric field {ep_num_k}")
            if isinstance(ev, bool) or not isinstance(ev, (int, float)) or not math.isfinite(float(ev)):
                raise ValueError(f"invalid numeric field {ep_num_k}")
            if ep_num_k == "wall_s" and float(ev) < 0.0:
                raise ValueError("invalid negative wall_s")
            if ep_num_k.startswith("episode_") and float(ev) not in (0.0, 1.0):
                raise ValueError(f"invalid binary episode metric {ep_num_k}: {ev!r}")

    for int_k in ("false_stops", "total_primitives", "total_steps", "incomplete_surround_frames"):
        if int_k in rep:
            iv = rep[int_k]
            if iv is None:
                if is_persisted_official or is_runner_summary or forbid_null_optional_fields:
                    raise ValueError(f"null integer field {int_k}")
                continue
            if isinstance(iv, bool) or not isinstance(iv, int) or int(iv) < 0:
                raise ValueError(f"invalid {int_k}")

    if "vlm_region_summary_metrics" in rep:
        vm = rep["vlm_region_summary_metrics"]
        if vm is None:
            if is_persisted_official or is_runner_summary or forbid_null_optional_fields:
                raise ValueError("null vlm_region_summary_metrics")
        else:
            if not isinstance(vm, Mapping):
                raise ValueError("vlm_region_summary_metrics must be a mapping")
            for vk, vv in vm.items():
                if not isinstance(vk, str) or isinstance(vv, bool) or not isinstance(vv, int) or int(vv) < 0:
                    raise ValueError(f"invalid vlm_region_summary_metrics entry {vk!r}")
    for list_k in ("observed_ingest_view_names", "missing_ingest_view_names"):
        if list_k in rep:
            lv = rep[list_k]
            if lv is None:
                if is_persisted_official or is_runner_summary or forbid_null_optional_fields:
                    raise ValueError(f"null list field {list_k}")
            elif not isinstance(lv, (list, tuple)) or not all(isinstance(x, str) for x in lv):
                raise ValueError(f"invalid list field {list_k}")

    return norm_status, raw_status, sub_list


_BENCHMARK_DEFAULT_PROFILE_MAP: dict[str, str] = {
    "objectnav_v2": "hm3d_objectnav_v2",
    "hm3d_objectnav_v2": "hm3d_objectnav_v2",
    "hm3d_ovon": "hm3d_ovon",
    "ovon": "hm3d_ovon",
    "goat": "goat_bench_025m",
    "goat_bench": "goat_bench_025m",
}


def resolve_headline_column_for_record(
    rep: Mapping[str, Any],
    *,
    default_profile_column: str | None = None,
) -> str:
    """从回执的 ``run_config.parity_profile`` 或 ``benchmark`` 解析整集 ``episode_headline_sr`` 对应的对账列。"""
    run_cfg = rep.get("run_config")
    if isinstance(run_cfg, Mapping):
        raw_prof = run_cfg.get("parity_profile")
        prof_name = raw_prof.get("name") if isinstance(raw_prof, Mapping) else raw_prof
        if isinstance(prof_name, str) and prof_name.strip() in BENCHMARK_PROFILES:
            return BENCHMARK_PROFILES[prof_name.strip()].column
    bench_key = str(rep.get("benchmark") or "").strip().lower()
    mapped_prof = _BENCHMARK_DEFAULT_PROFILE_MAP.get(bench_key)
    if mapped_prof is not None and mapped_prof in BENCHMARK_PROFILES:
        return BENCHMARK_PROFILES[mapped_prof].column
    return default_profile_column or "vp_geo_1_0m"


def validate_persisted_episode_sr_consistency(
    rep: Mapping[str, Any],
    *,
    scene_id: str,
    headline_column: str,
) -> None:
    """按子任务重算三个整集二元 SR，并在 ``ok`` 正式回执中严格核对，防止单删或篡改整集汇总逃逸校验。"""
    raw_subs = rep.get("subtasks") or ()
    sub_metrics = [
        evaluate_subtask_parity(
            sub,
            scene_id=str(sub.get("scene_id") or scene_id),
            subtask_index=idx,
            scene_status="ok",
        )["metrics"]
        for idx, sub in enumerate(raw_subs, start=1)
        if isinstance(sub, Mapping)
    ]
    exp_025 = 1.0 if (sub_metrics and all(bool(m["vp_geo_0_25m"]["sr"]) for m in sub_metrics)) else 0.0
    exp_100 = 1.0 if (sub_metrics and all(bool(m["vp_geo_1_0m"]["sr"]) for m in sub_metrics)) else 0.0
    exp_hl = 1.0 if (sub_metrics and all(bool(m[headline_column]["sr"]) for m in sub_metrics)) else 0.0
    for key_name, expected_val in (
        ("episode_all_subtasks_sr_0_25m", exp_025),
        ("episode_all_subtasks_sr_1_0m", exp_100),
        ("episode_headline_sr", exp_hl),
    ):
        actual_val = float(rep[key_name])
        if abs(actual_val - expected_val) > 1e-9:
            raise ValueError(f"{key_name} mismatch: {actual_val} != {expected_val}")


def validate_official_parity_maps(
    row: Mapping[str, Any],
    *,
    require_official_parity: bool = True,
    require_headline_metrics: bool = True,
) -> str | None:
    """共用校验子任务 ``official_parity`` 全列及 ``headline_metrics`` 嵌套字典与有限/二值数值类型。"""
    def _finite_real(val: Any) -> bool:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        try:
            return math.isfinite(float(val))
        except OverflowError:
            return False

    parity_map = row.get("official_parity")
    if parity_map is not None or require_official_parity:
        if not isinstance(parity_map, Mapping):
            return "missing_or_invalid_official_parity"
        for col_name, _crit, _rad in DEFAULT_PARITY_COLUMNS:
            col_entry = parity_map.get(col_name)
            if not isinstance(col_entry, Mapping):
                return f"missing_or_invalid_parity_column:{col_name}"
            for metric_k in ("sr", "osr", "spl"):
                mv = col_entry.get(metric_k)
                if not _finite_real(mv):
                    return f"invalid_parity_metric:{col_name}:{metric_k}"
                if metric_k in ("sr", "osr") and float(mv) not in (0.0, 1.0):
                    return f"nonbinary_parity_metric:{col_name}:{metric_k}"

    headline_map = row.get("headline_metrics")
    if headline_map is not None or require_headline_metrics:
        if not isinstance(headline_map, Mapping):
            return "missing_or_invalid_headline_metrics"
        for metric_k in ("sr", "osr", "spl"):
            mv = headline_map.get(metric_k)
            if not _finite_real(mv):
                return f"invalid_headline_metric:{metric_k}"
            if metric_k in ("sr", "osr") and float(mv) not in (0.0, 1.0):
                return f"nonbinary_headline_metric:{metric_k}"
    return None


def _to_finite_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("inf")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return float("inf")
    return out if math.isfinite(out) else float("inf")


def _infer_stop_called(
    subtask_row: Mapping[str, Any],
    trace_audit: Mapping[str, Any] | None = None,
) -> bool:
    if isinstance(subtask_row.get("stop_called"), bool):
        return bool(subtask_row["stop_called"])
    if trace_audit is not None and isinstance(trace_audit.get("stop_called_accepted"), bool):
        if trace_audit["stop_called_accepted"]:
            return True
    term = str(subtask_row.get("termination_reason") or "").strip().lower()
    if term in ("verified_object_proximity", "task_finished", "report_verified", "arrived"):
        return True
    sr_val = _to_finite_float(subtask_row.get("sr"))
    if math.isfinite(sr_val) and sr_val > 0.0:
        return True
    return False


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
    ):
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
    nested_err = validate_parity_subtask_nested_types(subtask_row)
    if nested_err is not None:
        raise ValueError(nested_err)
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
    stop_called = _infer_stop_called(subtask_row, trace_audit)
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
    raw_first_flags = subtask_row.get("first_stop_radius_flags")
    first_flags = raw_first_flags if isinstance(raw_first_flags, Mapping) else {}
    raw_end_flags = subtask_row.get("end_radius_flags")
    end_flags = raw_end_flags if isinstance(raw_end_flags, Mapping) else {}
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
    out: dict[str, Any] = {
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
    for col_name, _crit, _rad in DEFAULT_PARITY_COLUMNS:
        sr_hits = sum(1 for r in included if r["metrics"][col_name]["sr"] >= 0.5)
        osr_hits = sum(1 for r in included if r["metrics"][col_name]["osr"] >= 0.5)
        spl_sum = sum(float(r["metrics"][col_name]["spl"]) for r in included)
        osr_exact_all = all(bool(r["metrics"][col_name]["osr_exact"]) for r in included) if n else False
        ci_lo, ci_hi = wilson_ci(sr_hits, n)
        sr_ok = round(sr_hits / n, 4) if n else 0.0
        osr_ok = round(osr_hits / n, 4) if n else 0.0
        spl_ok = round(spl_sum / n, 4) if n else 0.0
        sr_all = round(sr_hits / n_denom_with_crashed, 4) if n_denom_with_crashed else 0.0
        osr_all = round(osr_hits / n_denom_with_crashed, 4) if n_denom_with_crashed else 0.0
        spl_all = round(spl_sum / n_denom_with_crashed, 4) if n_denom_with_crashed else 0.0
        out["columns"][col_name] = {
            "sr": sr_ok,
            "sr_completed_ok": sr_ok,
            "sr_including_crashed": sr_all,
            "sr_hits": sr_hits,
            "n_included_ok": n,
            "n_valid_gt_with_crashed": n_denom_with_crashed,
            "same_instance_unverified": sum(not r["metrics"][col_name]["same_instance_exact"] for r in included),
            **{metric + "_bounds": [
                round(sum(r["metrics"][col_name][metric + "_bounds"][i] for r in included) / n, 4)
                if n else 0.0 for i in range(2)
            ] for metric in ("sr", "osr")},
            "sr_wilson_ci95": [ci_lo, ci_hi],
            "osr": osr_ok,
            "osr_completed_ok": osr_ok,
            "osr_including_crashed": osr_all,
            "osr_hits": osr_hits,
            "osr_exact": osr_exact_all,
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
    episodes_dir = root / "episodes"
    if episodes_dir.is_dir():
        # 无 manifest 计划时同样识别正式 episodes/<scene>/<ep>.json 布局，且绝不误读配套 sessions/ 摘要
        return sorted(p for p in episodes_dir.rglob("*.json") if p.is_file())
    found = sorted(root.glob("**/habitat_eval_report.json"))
    return [
        p
        for p in found
        if p.is_file() and "sessions" not in p.relative_to(root).parts
    ]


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
    planned_rel_paths = (
        {str(pr.get("report_path") or "") for pr in planned.values() if pr.get("report_path")}
        if has_plan
        else set()
    )
    has_official_plan_schema = has_plan and any(
        "expected_valid_gt" in pr or "run_config_sha256" in pr
        for pr in planned.values()
    )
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
            if not isinstance(rep, dict):
                raise ValueError("expected report object with subtask list")
            rel_parts = rp.relative_to(root).parts
            in_official_plan = has_official_plan_schema and (
                relative in planned_rel_paths or relative.startswith("episodes/")
            )
            rep_format = classify_episode_report_format(
                rep,
                rel_parts=rel_parts,
                in_official_plan=in_official_plan,
                has_plan=has_plan,
                has_official_plan_schema=has_official_plan_schema,
            )
            is_official_rep = rep_format == "persisted_receipt"
            is_raw_runner_report = (not is_official_rep) and (
                rep_format == "runner_summary" or rp.name == "habitat_eval_report.json"
            )
            # 顶层结构与数值校验必须在 parity_err 覆写状态前执行，并与 summarize_official_benchmark_records 共用同口径规则
            raw_status_lower, scene_status, _ = validate_episode_record_top_level(
                rep,
                rep_format=rep_format,
                require_subtasks_list_on_crashed=True,
            )
            scene_id = str(rep.get("scene_id") or "unknown")
            scene_code = extract_scene_code(scene_id)
            run_cfg = rep.get("run_config")
            arm_sig = manifest_info.get("arm_signature") if isinstance(manifest_info, Mapping) else None
            is_declared_crashed = raw_status_lower in ("error", "crashed")
            for idx, sub in enumerate(rep["subtasks"], start=1):
                if not isinstance(sub, dict):
                    raise ValueError("expected subtask object")
                sid = str(sub.get("subtask_id") or f"goal_{idx:02d}")
                plan_row = (
                    planned.get((str(rep.get("benchmark", "")), scene_id, str(rep.get("episode_id", "")), sid))
                    if has_plan
                    else None
                )
                if plan_row is not None and "expected_valid_gt" in plan_row:
                    spec_err = validate_official_subtask_spec_consistency(
                        sub,
                        expected_valid_gt=bool(plan_row["expected_valid_gt"]),
                        expected_goal_type=plan_row["goal_type"] if "goal_type" in plan_row else _UNSET_SPEC,
                        expected_official_geodesic_m=(
                            plan_row["official_geodesic_m"] if "official_geodesic_m" in plan_row else _UNSET_SPEC
                        ),
                        expected_official_euclidean_m=(
                            plan_row["official_euclidean_m"] if "official_euclidean_m" in plan_row else _UNSET_SPEC
                        ),
                        expected_closest_goal_object_id=(
                            plan_row["closest_goal_object_id"] if "closest_goal_object_id" in plan_row else _UNSET_SPEC
                        ),
                        require_spec_keys=True,
                        allow_crashed_fallback=is_declared_crashed,
                    )
                    if spec_err is not None:
                        raise ValueError(spec_err)
                elif is_official_rep:
                    spec_err = validate_official_subtask_spec_consistency(
                        sub,
                        require_spec_keys=False,
                        allow_crashed_fallback=is_declared_crashed,
                    )
                    if spec_err is not None:
                        raise ValueError(spec_err)
                elif is_raw_runner_report and is_modern_runner_report_mapping(rep):
                    nested_err = validate_parity_subtask_nested_types(sub)
                    if nested_err is not None:
                        raise ValueError(nested_err)
                    if "valid_gt" in sub and not isinstance(sub["valid_gt"], bool):
                        raise ValueError("missing_or_invalid_valid_gt")
                    sub_vgt = bool(sub.get("valid_gt", True))
                    if str(sub.get("skipped_reason") or "").strip() or not sub_vgt:
                        skip_err = validate_skipped_subtask_fields(
                            sub,
                            valid_gt=sub_vgt,
                            require_all_keys=True,
                        )
                        if skip_err is not None:
                            raise ValueError(skip_err)
                        if not str(sub.get("skipped_reason") or "").strip() and not sub_vgt:
                            raise ValueError("missing_skipped_reason_for_invalid_gt")
                    if "official_parity" in sub or "headline_metrics" in sub:
                        pm_err = validate_official_parity_maps(
                            sub,
                            require_official_parity="official_parity" in sub,
                            require_headline_metrics="headline_metrics" in sub,
                        )
                        if pm_err is not None:
                            raise ValueError(pm_err)
            if isinstance(arm_sig, Mapping) and isinstance(run_cfg, Mapping):
                if any(
                    v is not None and json.dumps(run_cfg.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)
                    for k, v in arm_sig.items()
                ):
                    report_arm_mismatch_by_path.add(relative)
            if is_official_rep and raw_status_lower == "ok":
                validate_persisted_episode_sr_consistency(
                    rep,
                    scene_id=scene_id,
                    headline_column=resolve_headline_column_for_record(rep),
                )
            # 先按回执自身声明状态完成全部子任务结构与规格校验，最后再由视角合规性决定评分状态
            parity_err = detect_ingest_parity_violation(
                rep,
                run_config=(run_cfg if isinstance(run_cfg, Mapping) else None),
                arm_signature=(arm_sig if isinstance(arm_sig, Mapping) else None),
                record_format=(
                    "runner_summary"
                    if is_raw_runner_report
                    else ("persisted_receipt" if is_official_rep else "auto")
                ),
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

    return {
        "run_dir_name": root.name,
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
    "DEV_5_SCENES",
    "audit_cot_trace_file",
    "build_dual_radius_summary",
    "classify_episode_report_format",
    "classify_scene_split",
    "evaluate_subtask_parity",
    "extract_scene_code",
    "format_reconciliation_markdown",
    "is_modern_runner_report_mapping",
    "is_official_viewpoint_reached",
    "replay_run_directory",
    "resolve_headline_column_for_record",
    "validate_episode_record_top_level",
    "validate_official_parity_maps",
    "validate_persisted_episode_sr_consistency",
    "validate_official_subtask_spec_consistency",
    "validate_parity_subtask_nested_types",
    "validate_skipped_subtask_fields",
    "wilson_ci",
]
