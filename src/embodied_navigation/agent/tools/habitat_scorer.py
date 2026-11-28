"""Pure-CPU Official Habitat Scorer Parity (HM3D / OVON / GOAT-Bench) & Dual-Radius Reconciliation.

Zero simulator, CUDA, or PyTorch dependencies. Computes honest legal-viewpoint
geodesic SR, OSR, and SPL across multiple benchmark radii (0.25 m, 1.0 m, 1.8 m),
reconciles inclusion/exclusion/crash/timeout denominators from closed-loop
``habitat_eval_report.json`` + ``agent_cot_traces.jsonl`` artifacts, and splits
results strictly between the 5-scene Dev set (00800/00802/00803/00808/00810) and
unseen validation scenes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from embodied_navigation.planning.exploration.habitat_memory_runner import (
    compute_spl,
    is_geodesic_target_reached,
)

DEV_5_SCENES: frozenset[str] = frozenset({"00800", "00802", "00803", "00808", "00810"})
_SCENE_CODE_RE = re.compile(r"(?:^|[/\\])(\d{5})(?:-[A-Za-z0-9]+)?(?:[/\\]|$)")


@dataclass(frozen=True)
class BenchmarkScorerProfile:
    """Configuration for one Habitat / OVON / GOAT-Bench scoring protocol."""

    name: str
    criterion: str  # "viewpoint_geodesic" | "dual_gate"
    success_distance_m: float
    require_stop: bool = True
    description: str = ""


BENCHMARK_PROFILES: dict[str, BenchmarkScorerProfile] = {
    "hm3d_objectnav_v2": BenchmarkScorerProfile(
        name="hm3d_objectnav_v2",
        criterion="viewpoint_geodesic",
        success_distance_m=0.25,
        require_stop=True,
        description="Official Habitat HM3D ObjectNav viewpoint geodesic <= 0.25 m with explicit STOP.",
    ),
    "ovon_1m": BenchmarkScorerProfile(
        name="ovon_1m",
        criterion="viewpoint_geodesic",
        success_distance_m=1.0,
        require_stop=True,
        description="HM3D-OVON / SuperNav 1.0 m viewpoint geodesic with explicit STOP.",
    ),
    "ovon_025m": BenchmarkScorerProfile(
        name="ovon_025m",
        criterion="viewpoint_geodesic",
        success_distance_m=0.25,
        require_stop=True,
        description="HM3D-OVON tight 0.25 m viewpoint geodesic with explicit STOP.",
    ),
    "goat_bench_025m": BenchmarkScorerProfile(
        name="goat_bench_025m",
        criterion="viewpoint_geodesic",
        success_distance_m=0.25,
        require_stop=True,
        description="GOAT-Bench nav.py viewpoint geodesic <= 0.25 m with explicit STOP.",
    ),
    "goat_bench_1m": BenchmarkScorerProfile(
        name="goat_bench_1m",
        criterion="viewpoint_geodesic",
        success_distance_m=1.0,
        require_stop=True,
        description="GOAT-Bench relaxed 1.0 m viewpoint geodesic with explicit STOP.",
    ),
    "dual_gate_1m": BenchmarkScorerProfile(
        name="dual_gate_1m",
        criterion="dual_gate",
        success_distance_m=1.0,
        require_stop=True,
        description="Repo dual-gate (geo <= min(1.0, 0.6*r) AND euc <= 1.0 m) with explicit STOP.",
    ),
    "dual_gate_1p8m": BenchmarkScorerProfile(
        name="dual_gate_1p8m",
        criterion="dual_gate",
        success_distance_m=1.8,
        require_stop=True,
        description="Repo dual-gate (geo <= 1.0 m AND euc <= 1.8 m) with explicit STOP.",
    ),
}

DEFAULT_PARITY_COLUMNS: tuple[tuple[str, str, float], ...] = (
    ("vp_geo_0_25m", "viewpoint_geodesic", 0.25),
    ("vp_geo_1_0m", "viewpoint_geodesic", 1.0),
    ("vp_geo_1_8m", "viewpoint_geodesic", 1.8),
    ("dual_gate_1_0m", "dual_gate", 1.0),
    ("dual_gate_1_8m", "dual_gate", 1.8),
)


def extract_scene_code(scene_id: str) -> str:
    """Extract canonical 5-digit HM3D scene code (e.g. ``'00800'``) from path or folder name."""
    raw = str(scene_id or "").strip()
    if not raw:
        return "unknown"
    m = _SCENE_CODE_RE.search(raw)
    if m:
        return m.group(1)
    head = Path(raw).name.split("-")[0].strip()
    return head or raw


def classify_scene_split(scene_id: str) -> str:
    """Strictly separate the 5-scene Dev subset from unseen validation scenes."""
    return "dev_5scenes" if extract_scene_code(scene_id) in DEV_5_SCENES else "unseen"


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval ``(low, high)`` in ``[0.0, 1.0]``."""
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
    """True iff geodesic distance to nearest valid object viewpoint is strictly < ``success_distance_m``."""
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
    if float(subtask_row.get("sr", 0.0) or 0.0) > 0.0:
        return True
    return False


def _classify_failure_bucket(
    *,
    valid_gt: bool,
    skipped_reason: str,
    termination_reason: str,
    scene_status: str,
    trace_audit: Mapping[str, Any] | None,
) -> str:
    if not valid_gt:
        return skipped_reason or "no_reachable_gt"
    term = str(termination_reason or "").strip().lower()
    st = str(scene_status or "ok").strip().lower()
    if "timeout" in term or "timed_out" in term or "http_504" in term:
        return "timed_out"
    if any(k in term for k in ("error", "exception", "corrupt", "content_filter")):
        return "crashed"
    if term in ("verified_object_proximity", "task_finished", "report_verified", "arrived"):
        return "completed"
    if term == "environment_budget_exhausted":
        return "budget_exhausted"
    if term == "zero_motion_deadlock":
        return "zero_motion_deadlock"
    if term == "max_turns_reached":
        return "max_turns_reached"
    if term == "no_tool_calls_after_nudges":
        return "no_tool_calls_after_nudges"
    if st in ("error", "crashed"):
        return "crashed"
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
) -> dict[str, Any]:
    """Compute official viewpoint-geodesic & dual-radius parity metrics for one subtask."""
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

    # Official single-stop (vp_geo_*) terminates on the FIRST finish_task call without retries.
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
    if has_first_stop_geo:
        vp_stop_called = True
        vp_stop_geo = _to_finite_float(subtask_row.get("first_stop_gt_geo_m"))
        vp_traveled = max(
            0.0,
            float(
                subtask_row.get("first_stop_traveled_m")
                if subtask_row.get("first_stop_traveled_m") is not None
                else traveled_m
            ),
        )
    else:
        vp_stop_called = bool(stop_called and not first_stop_rejected_or_false)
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
                end_reached = is_official_viewpoint_reached(vp_stop_geo, radius_m)
                if isinstance(first_stop_reached_map, Mapping) and isinstance(
                    first_stop_reached_map.get(col_name), bool
                ):
                    traj_reached = bool(first_stop_reached_map[col_name])
                    osr_exact = True
                elif (
                    not has_first_stop_geo
                    and not first_stop_rejected_or_false
                    and isinstance(reached_map, Mapping)
                    and isinstance(reached_map.get(col_name), bool)
                ):
                    traj_reached = bool(reached_map[col_name])
                    osr_exact = True
                elif has_min_geo and not has_first_stop_geo and not first_stop_rejected_or_false:
                    traj_reached = is_official_viewpoint_reached(min_geo, radius_m)
                    osr_exact = False
                else:
                    traj_reached = is_official_viewpoint_reached(end_geo, radius_m) if not first_stop_rejected_or_false else end_reached
                    osr_exact = False
                success = bool(vp_stop_called and end_reached)
                spl_val = compute_spl(success, opt_geo, vp_traveled)
            else:
                has_same_step_flag = (
                    isinstance(reached_map, Mapping)
                    and isinstance(reached_map.get(col_name), bool)
                )
                end_reached = is_geodesic_target_reached(end_geo, end_euc, radius_m)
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

            metrics[col_name] = {
                "sr": 1.0 if success else 0.0,
                "osr": 1.0 if (traj_reached or success) else 0.0,
                "spl": round(float(spl_val), 4),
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
        "termination_reason": term or None,
        "optimal_geodesic_m": (round(opt_geo, 3) if math.isfinite(opt_geo) else None),
        "traveled_m": round(traveled_m, 3),
        "end_gt_geo_m": (round(end_geo, 3) if math.isfinite(end_geo) else None),
        "end_gt_euc_m": (round(end_euc, 3) if math.isfinite(end_euc) else None),
        "min_gt_geo_m": (round(min_geo, 3) if math.isfinite(min_geo) else None),
        "min_gt_euc_m": (round(min_euc, 3) if math.isfinite(min_euc) else None),
        "false_stops": int(subtask_row.get("false_stops", 0) or 0),
        "first_stop_sr": float(subtask_row.get("first_stop_sr", 0.0) or 0.0),
        "steps_used": int(subtask_row.get("steps_used", 0) or 0),
        "primitives_used": int(subtask_row.get("primitives_used", 0) or 0),
        "metrics": metrics,
        **({"trace_audit": dict(trace_audit)} if trace_audit is not None else {}),
    }


def audit_cot_trace_file(trace_path: Path) -> dict[str, dict[str, Any]]:
    """Parse ``agent_cot_traces.jsonl`` into per-subtask execution & STOP audit summaries."""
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
    out: dict[str, Any] = {
        "n_total": len(records),
        "n_included": n,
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
        out["columns"][col_name] = {
            "sr": round(sr_hits / n, 4) if n else 0.0,
            "sr_hits": sr_hits,
            "sr_wilson_ci95": [ci_lo, ci_hi],
            "osr": round(osr_hits / n, 4) if n else 0.0,
            "osr_hits": osr_hits,
            "osr_exact": osr_exact_all,
            "spl": round(spl_sum / n, 4) if n else 0.0,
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
    if (root / "habitat_eval_report.json").is_file():
        return [root / "habitat_eval_report.json"]
    found = sorted(root.glob("**/habitat_eval_report.json"))
    return [p for p in found if p.is_file()]


def replay_run_directory(
    run_dir: str | Path,
    *,
    expected_scenes: Sequence[str] = (),
) -> dict[str, Any]:
    """Replay all closed-loop Habitat reports & traces under ``run_dir`` for parity & reconciliation."""
    root = Path(run_dir)
    report_paths = _discover_report_files(root)
    manifest_path = root / "manifest.json"
    manifest_info: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest_info = loaded
        except ValueError:
            manifest_info = {}

    records: list[dict[str, Any]] = []
    per_scene: dict[str, dict[str, Any]] = {}
    seen_scene_codes: set[str] = set()
    crashed_scenes: list[dict[str, Any]] = []

    for rp in report_paths:
        rep = json.loads(rp.read_text(encoding="utf-8"))
        scene_id = str(rep.get("scene_id") or rp.parent.name)
        scene_code = extract_scene_code(scene_id)
        seen_scene_codes.add(scene_code)
        scene_status = str(rep.get("status") or "ok")
        trace_map = audit_cot_trace_file(rp.parent / "agent_cot_traces.jsonl")

        scene_recs: list[dict[str, Any]] = []
        for idx, sub in enumerate(rep.get("subtasks") or (), start=1):
            if not isinstance(sub, dict):
                continue
            sid = str(sub.get("subtask_id") or f"goal_{idx:02d}")
            rec = evaluate_subtask_parity(
                sub,
                scene_id=scene_id,
                subtask_index=idx,
                scene_status=scene_status,
                trace_audit=trace_map.get(sid),
            )
            records.append(rec)
            scene_recs.append(rec)

        if scene_status.lower() in ("error", "crashed"):
            crashed_scenes.append(
                {
                    "scene_id": scene_id,
                    "scene_code": scene_code,
                    "split": classify_scene_split(scene_id),
                    "completed_subtasks": sum(1 for r in scene_recs if r.get("included")),
                    "error": str(
                        rep.get("error")
                        or ("scene_crashed_partial_subtasks" if scene_recs else "scene_crashed_without_subtasks")
                    ),
                }
            )
        per_scene[rp.parent.name] = {
            "scene_id": scene_id,
            "scene_code": scene_code,
            "split": classify_scene_split(scene_id),
            "status": scene_status,
            "eval_mode": rep.get("eval_mode"),
            "reported_1p8m": {
                "sr": rep.get("sr"),
                "osr": rep.get("osr"),
                "spl": rep.get("spl"),
                "false_stops": rep.get("false_stops"),
            },
            "parity": _aggregate_records(scene_recs),
        }

    expected_codes = [extract_scene_code(s) for s in expected_scenes if str(s).strip()]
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
        },
        "per_scene": per_scene,
        "per_subtask": records,
    }


def format_reconciliation_markdown(report: Mapping[str, Any]) -> str:
    """Render a concise Markdown parity & denominator reconciliation summary."""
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
        "## 2. Split Parity (`1.0 m` / `1.8 m` & Official Viewpoint Geodesic `0.25 m / 1.0 m`)",
        "",
        "| Split | Slice | N | `vp_geo@0.25m` SR / SPL | `vp_geo@1.0m` SR / SPL | `dual_gate@1.0m` SR / SPL | `dual_gate@1.8m` SR / OSR / SPL | 95% CI (`dual@1.8m`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    splits = report.get("splits", {})
    for s_key in ("all", "dev_5scenes", "unseen"):
        bundle = splits.get(s_key, {})
        for slice_key in ("overall", "subtask_1", "subtasks_2_plus"):
            agg = bundle.get(slice_key, {})
            n_inc = int(agg.get("n_included", 0))
            if n_inc == 0 and s_key != "all":
                continue
            cols = agg.get("columns", {})
            c025 = cols.get("vp_geo_0_25m", {})
            c10v = cols.get("vp_geo_1_0m", {})
            c10d = cols.get("dual_gate_1_0m", {})
            c18d = cols.get("dual_gate_1_8m", {})
            ci = c18d.get("sr_wilson_ci95", [0.0, 0.0])
            lines.append(
                f"| `{s_key}` | `{slice_key}` | {n_inc} | "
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
    """Compute compact dual-radius (`1.0 m` / `1.8 m`) & `0.25 m` summary for live episode reports."""
    recs = [
        evaluate_subtask_parity(row, scene_id=scene_id, subtask_index=idx)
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
    "classify_scene_split",
    "evaluate_subtask_parity",
    "extract_scene_code",
    "format_reconciliation_markdown",
    "is_official_viewpoint_reached",
    "replay_run_directory",
    "wilson_ci",
]
