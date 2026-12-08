"""官方 HM3D-ObjectNav v2 / HM3D-OVON / GOAT-Bench .json.gz 加载器与 5 路并行评测器。

加载官方 Habitat 评测集中的真值 ``goals_by_category`` 与合法 ``view_points``，
仅用于私有评分与初始出生点设置；真值绝不会暴露给在线 Agent、
daemon、记忆图或校验工具。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import EXECUTOR_MODE
from embodied_navigation.agent.adapters.habitat_scene_pool import SharedHabitatSceneHost
from embodied_navigation.agent.runtime import StrictIngestParityError
from embodied_navigation.agent.tools.observation_views import (
    detect_ingest_parity_violation,
    normalize_ingest_views,
    normalize_memory_backend,
    record_requires_strict_ingest_parity,
    resolve_ingest_and_surround_modes,
    validate_ingest_parity_record,
)
from embodied_navigation.agent.tools.habitat_scorer import (
    BENCHMARK_PROFILES,
    DEFAULT_PARITY_COLUMNS,
    DEFAULT_PARITY_PROFILES,
    aggregate_dual_gate_metadata,
    build_academic_protocol,
    build_dual_radius_summary,
    dual_gate_metadata,
    classify_scene_split,
    evaluate_subtask_parity,
    extract_scene_code,
    is_official_viewpoint_reached,
    wilson_ci,
)
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.perception.vision_tools import VisionToolClient
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
    hab_to_mem,
)

OFFICIAL_BENCHMARKS: tuple[str, ...] = ("objectnav_v2", "hm3d_ovon", "goat")

_DEFAULT_PARITY_PROFILE = DEFAULT_PARITY_PROFILES

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def normalize_benchmark_name(benchmark: str | None) -> str:
    """校验并归一化官方基准测试集标识符。"""
    norm = str(benchmark or "objectnav_v2").strip().lower()
    aliases = {
        "hm3d_objectnav_v2": "objectnav_v2",
        "objectnav": "objectnav_v2",
        "ovon": "hm3d_ovon",
        "goat_bench": "goat",
    }
    norm = aliases.get(norm, norm)
    if norm not in OFFICIAL_BENCHMARKS:
        raise ValueError(f"Unsupported benchmark {benchmark!r}; expected one of {OFFICIAL_BENCHMARKS}")
    return norm


def _sanitize_token(value: str, fallback: str = "item") -> str:
    raw = str(value or "").strip()
    cleaned = _SAFE_TOKEN_RE.sub("_", raw).strip("._-") or fallback
    if raw and cleaned != raw:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        return f"{cleaned}__{digest}"
    return cleaned


def _finite_vector(raw: Any, size: int) -> tuple[float, ...] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != size:
        return None
    try:
        values = tuple(float(value) for value in raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return values if all(math.isfinite(value) for value in values) else None


def _quat_xyzw_float(raw: Any) -> tuple[float, ...] | None:
    values = _finite_vector(raw, 4)
    if values is None:
        return None
    norm = math.hypot(*values)
    return tuple(value / norm for value in values) if 0 < norm < math.inf else None


@dataclass(frozen=True)
class OfficialGoalObject:
    """私有真值目标物体实例及其合法可导航视点。"""

    object_id: str
    category: str
    position_hab: tuple[float, float, float] | None
    view_points_hab: tuple[tuple[float, float, float], ...]
    lang_desc: str = ""
    image_id: str = ""
    image_goal_pos_hab: tuple[float, float, float] | None = None
    image_goal_rot_xyzw: tuple[float, float, float, float] | None = None
    image_goal_hfov_deg: float | None = None
    surface_points_mem: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class OfficialSubtaskGoal:
    """官方 episode 中的单个顺序导航子任务。"""

    subtask_index: int
    subtask_id: str
    target_category: str
    goal_type: str
    instruction: str
    goals: tuple[OfficialGoalObject, ...]
    stop_radius_m: float
    max_primitive_steps: int = 500
    official_geodesic_m: float | None = None
    official_euclidean_m: float | None = None
    closest_goal_object_id: str | None = None
    image_goal_pos_hab: tuple[float, float, float] | None = None
    image_goal_rot_xyzw: tuple[float, float, float, float] | None = None
    image_goal_hfov_deg: float | None = None

    input_error: str = ""
    category_goal_pool: tuple[OfficialGoalObject, ...] | None = None


@dataclass(frozen=True)
class OfficialEpisodeSpec:
    """跨 ObjectNav v2、HM3D-OVON 与 GOAT-Bench 统一归一化后的官方 episode 记录。"""

    benchmark: str
    episode_id: str
    scene_id: str
    scene_code: str
    scene_dataset_config: str
    start_position_hab: tuple[float, float, float] | None
    start_rotation_xyzw: tuple[float, float, float, float] | None
    subtasks: tuple[OfficialSubtaskGoal, ...]
    info: dict[str, Any] = field(default_factory=dict)
    goat_object_category_pool: bool = False


def _read_json_or_gz(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz" or path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in dataset file {path}, got {type(data).__name__}")
    return data


def _visible_json_files(directory: Path, *, recursive: bool = False) -> list[Path]:
    """列出非隐藏的 `.json.gz`（优先）或 `.json` 文件，跳过 `._*` AppleDouble 文件。"""
    glob_fn = directory.rglob if recursive else directory.glob
    gz_files = sorted(
        f for f in glob_fn("*.json.gz") if f.is_file() and not f.name.startswith(".")
    )
    if gz_files:
        return gz_files
    return sorted(
        f for f in glob_fn("*.json") if f.is_file() and not f.name.startswith(".")
    )


def _iter_dataset_json_files(dataset_path: str | Path) -> list[Path]:
    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(f"Official dataset path does not exist: {p}")
    if p.is_file():
        if p.name.startswith("."):
            raise ValueError(f"Refusing hidden/metadata file as dataset input: {p}")
        payload = _read_json_or_gz(p)
        if payload.get("episodes"):
            return [p]
        content_dir = p.parent / "content"
        if content_dir.is_dir():
            shards = _visible_json_files(content_dir, recursive=False)
            if shards:
                return shards
        return [p]

    content_dir = p / "content"
    if content_dir.is_dir():
        shards = _visible_json_files(content_dir, recursive=False)
        if shards:
            return shards

    direct = _visible_json_files(p, recursive=False)
    non_empty: list[Path] = []
    for cand in direct:
        try:
            if _read_json_or_gz(cand).get("episodes"):
                non_empty.append(cand)
        except Exception:
            continue
    if non_empty:
        return non_empty

    recursive = _visible_json_files(p, recursive=True)
    out = []
    for f in recursive:
        try:
            if _read_json_or_gz(f).get("episodes"):
                out.append(f)
        except Exception:
            continue
    return out or recursive


def _extract_view_points_hab(
    goal_dict: Mapping[str, Any],
) -> tuple[tuple[float, float, float], ...]:
    out: list[tuple[float, float, float]] = []
    raw_vps = goal_dict.get("view_points") or ()
    if isinstance(raw_vps, Sequence) and not isinstance(raw_vps, (str, bytes)):
        for vp in raw_vps:
            pos = None
            if isinstance(vp, Mapping):
                agent_state = vp.get("agent_state")
                if isinstance(agent_state, Mapping) and agent_state.get("position") is not None:
                    pos = agent_state.get("position")
                elif vp.get("position") is not None:
                    pos = vp.get("position")
            elif isinstance(vp, (list, tuple)) and len(vp) >= 3:
                pos = vp
            if pos is not None:
                vec = _finite_vector(pos, 3)
                if vec is not None:
                    out.append(vec)
    return tuple(out)


def _normalize_goal_entry(raw_goal: Mapping[str, Any], default_category: str) -> OfficialGoalObject:
    cat = str(
        raw_goal.get("object_category")
        or raw_goal.get("category")
        or default_category
    ).strip()
    pos_hab = _finite_vector(raw_goal.get("position"), 3)
    vps_hab = _extract_view_points_hab(raw_goal)
    return OfficialGoalObject(
        object_id=str(raw_goal.get("object_id", "")),
        category=cat,
        position_hab=pos_hab,
        view_points_hab=vps_hab,
        lang_desc=str(raw_goal.get("lang_desc") or raw_goal.get("description") or "").strip(),
        image_id=str(raw_goal.get("image_id") or "").strip(),
        surface_points_mem=_goal_surface_points_mem(raw_goal),
    )


def _goal_input_error(goals: Sequence[OfficialGoalObject]) -> str:
    if not goals:
        return "missing_goal_instances"
    if any(goal.position_hab is None for goal in goals):
        return "missing_or_invalid_object_position"
    if not any(goal.view_points_hab for goal in goals):
        return "no_valid_official_viewpoints"
    return ""


def _coerce_goal_collection(raw: Any) -> list[Mapping[str, Any]]:
    if isinstance(raw, list):
        return [g for g in raw if isinstance(g, Mapping)]
    if isinstance(raw, Mapping):
        if "position" in raw or "view_points" in raw:
            return [raw]
        return [v for v in raw.values() if isinstance(v, Mapping)]
    return []


def _lookup_goals_for_category(
    goals_by_category: Mapping[str, Any],
    *,
    scene_id: str,
    category: str,
) -> list[Mapping[str, Any]]:
    if not isinstance(goals_by_category, Mapping) or not category:
        return []
    scene_name = Path(scene_id).name
    scene_stem = Path(scene_id).stem
    scene_code = extract_scene_code(scene_id) or ""
    candidates = [
        f"{scene_name}_{category}",
        f"{scene_id}_{category}",
        f"{scene_stem}_{category}",
        f"{scene_code}_{category}" if scene_code else "",
        category,
    ]
    for key in candidates:
        if key and key in goals_by_category:
            found = _coerce_goal_collection(goals_by_category[key])
            if found:
                return found

    cat_low = category.strip().lower()
    for key, val in goals_by_category.items():
        k_str = str(key)
        if k_str == category or k_str.endswith(f"_{category}") or k_str.lower().endswith(f"_{cat_low}"):
            if not scene_name or scene_name in k_str or (scene_code and scene_code in k_str) or "_" not in k_str:
                found = _coerce_goal_collection(val)
                if found:
                    return found
    return []


def _build_subtask_instruction(
    *,
    target_category: str,
    goal_type: str,
    stop_radius_m: float,
    lang_desc: str = "",
) -> str:
    if goal_type in ("description", "language") and lang_desc:
        return (
            f"Find the specific '{target_category}' matching description: \"{lang_desc}\". "
            f"Verify its appearance/location contrastively, approach within {stop_radius_m:.2f} m "
            f"with direct line of sight, and call finish_task(result_type='arrived', target_label='{target_category}')."
        )
    if goal_type == "image":
        return (
            f"Find the specific '{target_category}' target instance shown in the attached "
            f"TARGET_REFERENCE_IMAGE (matching the exact object and local surroundings), "
            f"approach within {stop_radius_m:.2f} m with direct line of sight, "
            f"and call finish_task(result_type='arrived', target_label='{target_category}')."
        )
    return (
        f"Find a '{target_category}' in this indoor house, inspect contrastively if uncertain, "
        f"get within {stop_radius_m:.2f} m with direct line of sight on the same floor, "
        f"and call finish_task(result_type='arrived', target_label='{target_category}')."
    )


def _resolve_episode_id(ep: Mapping[str, Any], fallback: str = "") -> str:
    raw = ep.get("episode_id")
    if raw is not None and not isinstance(raw, bool):
        text = str(raw).strip()
        if text:
            return text
    return fallback


def _parse_single_goal_subtasks(
    ep: Mapping[str, Any],
    *,
    goals_by_category: Mapping[str, Any],
    stop_radius_m: float,
    max_primitive_steps: int,
    include_children: bool = False,
) -> tuple[OfficialSubtaskGoal, ...]:
    scene_id = str(ep.get("scene_id") or "").strip()
    cat = str(
        ep.get("object_category")
        or ep.get("goal_object_category")
        or ep.get("category")
        or ""
    ).strip()
    inline_goals = _coerce_goal_collection(ep.get("goals"))
    if not cat and inline_goals:
        cat = str(inline_goals[0].get("object_category") or inline_goals[0].get("category") or "").strip()
    raw_goals = inline_goals or _lookup_goals_for_category(
        goals_by_category, scene_id=scene_id, category=cat
    )
    norm_goals = tuple(_normalize_goal_entry(g, cat) for g in raw_goals)
    if include_children:
        children = ep.get("children_object_categories") or ()
        for child in dict.fromkeys(children):
            if child != cat:
                child_goals = _lookup_goals_for_category(goals_by_category, scene_id=scene_id, category=child)
                norm_goals += tuple(_normalize_goal_entry(goal, child) for goal in child_goals)
    info = ep.get("info") if isinstance(ep.get("info"), Mapping) else {}
    geo_opt = info.get("geodesic_distance")
    euc_opt = info.get("euclidean_distance")
    closest_id = info.get("closest_goal_object_id")
    ep_id = _resolve_episode_id(ep)
    instr = str(ep.get("instruction") or "").strip() or _build_subtask_instruction(
        target_category=cat,
        goal_type="object",
        stop_radius_m=stop_radius_m,
    )
    return (
        OfficialSubtaskGoal(
            subtask_index=1,
            subtask_id=f"ep_{ep_id}_g01",
            target_category=cat,
            goal_type="object",
            instruction=instr,
            goals=norm_goals,
            input_error=_goal_input_error(norm_goals),
            stop_radius_m=float(stop_radius_m),
            max_primitive_steps=int(max_primitive_steps),
            official_geodesic_m=(float(geo_opt) if geo_opt is not None else None),
            official_euclidean_m=(float(euc_opt) if euc_opt is not None else None),
            closest_goal_object_id=(str(closest_id) if closest_id is not None else None),
        ),
    )


def _parse_goat_subtasks(
    ep: Mapping[str, Any],
    *,
    goals_by_category: Mapping[str, Any],
    stop_radius_m: float,
    max_primitive_steps: int,
    goat_object_category_pool: bool = False,
) -> tuple[OfficialSubtaskGoal, ...]:
    scene_id = str(ep.get("scene_id") or "").strip()
    ep_id = _resolve_episode_id(ep)
    raw_tasks = ep.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return _parse_single_goal_subtasks(
            ep,
            goals_by_category=goals_by_category,
            stop_radius_m=stop_radius_m,
            max_primitive_steps=max_primitive_steps,
        )

    inline_ep_goals = _coerce_goal_collection(ep.get("goals"))
    subtasks: list[OfficialSubtaskGoal] = []
    for idx, item in enumerate(raw_tasks, start=1):
        target_cat = ""
        goal_type = "object"
        target_obj_id = ""
        lang_desc = ""
        image_id = ""
        task_goals_raw: list[Mapping[str, Any]] = []
        geo_opt = None
        custom_instr = ""

        if isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_cat_key = str(item[0]).strip()
            goal_type = str(item[1] or "object").strip().lower()
            ref = item[2] if len(item) >= 3 else None

            # 官方 GOAT 键名可能是 "scene_cat" 或纯 "cat"
            scene_prefix = f"{Path(scene_id).name}_"
            if raw_cat_key.startswith(scene_prefix):
                target_cat = raw_cat_key[len(scene_prefix):]
            else:
                target_cat = raw_cat_key

            category_pool_raw = cat_pool = _lookup_goals_for_category(
                goals_by_category, scene_id=scene_id, category=target_cat
            )
            if not cat_pool and inline_ep_goals:
                cat_pool = [
                    g
                    for g in inline_ep_goals
                    if str(g.get("object_category") or g.get("category") or "").strip().lower()
                    == target_cat.lower()
                ]
            pool_obj_ids = {str(g.get("object_id", "")).strip() for g in cat_pool}

            if isinstance(ref, Mapping):
                target_obj_id = str(ref.get("object_id", ref.get("goal_object_id", ""))).strip()
                lang_desc = str(ref.get("lang_desc") or ref.get("description") or "").strip()
                image_id = str(ref.get("image_id", "")).strip()
                if ref.get("position") is not None or ref.get("view_points") is not None:
                    task_goals_raw = [ref]
                elif isinstance(ref.get("goals"), list):
                    task_goals_raw = _coerce_goal_collection(ref.get("goals"))
                geo_opt = ref.get("geodesic_distance")
            elif isinstance(ref, str):
                ref_s = ref.strip()
                if ref_s:
                    if ref_s in pool_obj_ids or goal_type in ("object", "image") or " " not in ref_s:
                        target_obj_id = ref_s
                    else:
                        lang_desc = ref_s
            elif isinstance(ref, int) and not isinstance(ref, bool):
                target_obj_id = str(ref)
            if goal_type == "image" and len(item) >= 4:
                image_id = str(item[3]).strip()
        elif isinstance(item, Mapping):
            target_cat = str(
                item.get("object_category")
                or item.get("goal_object_category")
                or item.get("category")
                or ""
            ).strip()
            goal_type = str(item.get("goal_type") or item.get("modality") or "object").strip().lower()
            target_obj_id = str(item.get("object_id", item.get("goal_object_id", ""))).strip()
            lang_desc = str(item.get("lang_desc") or item.get("description") or "").strip()
            image_id = str(item.get("image_id", "")).strip()
            custom_instr = str(item.get("instruction") or "").strip()
            geo_opt = item.get("geodesic_distance")
            if isinstance(item.get("goals"), list):
                task_goals_raw = _coerce_goal_collection(item.get("goals"))
            elif item.get("position") is not None or item.get("view_points") is not None:
                task_goals_raw = [item]
            category_pool_raw = cat_pool = _lookup_goals_for_category(
                goals_by_category, scene_id=scene_id, category=target_cat
            )
            if not cat_pool and inline_ep_goals:
                cat_pool = [
                    g
                    for g in inline_ep_goals
                    if str(g.get("object_category") or g.get("category") or "").strip().lower()
                    == target_cat.lower()
                ]
        else:
            category_pool_raw = cat_pool = []

        if goat_object_category_pool and goal_type == "object" and category_pool_raw:
            task_goals_raw = category_pool_raw
            target_obj_id = ""
        if not task_goals_raw:
            if target_obj_id:
                task_goals_raw = [
                    g for g in cat_pool if str(g.get("object_id", "")).strip() == target_obj_id
                ]
            elif lang_desc:
                task_goals_raw = [
                    g
                    for g in cat_pool
                    if str(g.get("lang_desc") or g.get("description") or "").strip() == lang_desc
                ]
            else:
                task_goals_raw = cat_pool

        norm_goals = tuple(_normalize_goal_entry(g, target_cat) for g in task_goals_raw)
        category_pool = None
        if goal_type == "object" and category_pool_raw:
            category_pool = norm_goals if task_goals_raw is category_pool_raw else tuple(
                _normalize_goal_entry(g, target_cat) for g in category_pool_raw
            )
        if not lang_desc:
            lang_desc = next((g.lang_desc for g in norm_goals if g.lang_desc), "")

        ig_pos: tuple[float, float, float] | None = None
        ig_rot: tuple[float, float, float, float] | None = None
        ig_hfov: float | None = None
        input_error = _goal_input_error(norm_goals)
        if goat_object_category_pool and goal_type == "object" and category_pool is None:
            input_error = "missing_full_object_category_pool"
        if goal_type == "image":
            image_goals = task_goals_raw[0].get("image_goals") if len(task_goals_raw) == 1 else None
            try:
                image_index = int(image_id) if image_id else 0
            except ValueError:
                image_index = -1
            if not isinstance(image_goals, list) or not 0 <= image_index < len(image_goals):
                input_error = input_error or "missing_or_invalid_image_index"
            else:
                chosen = image_goals[image_index]
                if isinstance(chosen, Mapping):
                    ig_pos = _finite_vector(chosen.get("position"), 3)
                    ig_rot = _quat_xyzw_float(chosen.get("rotation"))
                    try:
                        ig_hfov = float(chosen["hfov"])
                    except (KeyError, TypeError, ValueError, OverflowError):
                        ig_hfov = None
                if ig_pos is None or ig_rot is None or ig_hfov is None or not 0 < ig_hfov < 180:
                    input_error = input_error or "invalid_reference_camera"
        elif goal_type in ("description", "language") and (len(norm_goals) != 1 or not lang_desc):
            input_error = input_error or "missing_or_ambiguous_description"

        instr = custom_instr or _build_subtask_instruction(
            target_category=target_cat,
            goal_type=goal_type,
            stop_radius_m=stop_radius_m,
            lang_desc=lang_desc,
        )
        subtasks.append(
            OfficialSubtaskGoal(
                subtask_index=idx,
                subtask_id=f"ep_{ep_id}_g{idx:02d}",
                target_category=target_cat,
                goal_type=goal_type,
                instruction=instr,
                goals=norm_goals,
                input_error=input_error,
                category_goal_pool=category_pool,
                stop_radius_m=float(stop_radius_m),
                max_primitive_steps=int(max_primitive_steps),
                official_geodesic_m=(float(geo_opt) if geo_opt is not None else None),
                closest_goal_object_id=(target_obj_id or None),
                image_goal_pos_hab=ig_pos,
                image_goal_rot_xyzw=ig_rot,
                image_goal_hfov_deg=ig_hfov,
            )
        )
    return tuple(subtasks)


def load_official_episodes(
    dataset_path: str | Path,
    *,
    benchmark: str = "objectnav_v2",
    stop_radius_m: float = 1.0,
    max_primitive_steps: int = 500,
    scenes: Sequence[str] | None = None,
    max_episodes: int | None = None,
    episodes_per_scene: int | None = None,
    goat_object_category_pool: bool = False,
) -> list[OfficialEpisodeSpec]:
    """从 `.json.gz` 加载并归一化官方 ObjectNav v2 / HM3D-OVON / GOAT episodes。"""
    bench = normalize_benchmark_name(benchmark)
    files = _iter_dataset_json_files(dataset_path)
    scene_filters = {str(s).strip().lower() for s in (scenes or ()) if str(s).strip()}
    per_scene_counts: dict[str, int] = {}
    episodes_out: list[OfficialEpisodeSpec] = []

    for fpath in files:
        payload = _read_json_or_gz(fpath)
        goals_by_category = payload.get("goals_by_category") or payload.get("goals") or {}
        if not isinstance(goals_by_category, Mapping):
            goals_by_category = {}
        raw_eps = payload.get("episodes") or ()
        if not isinstance(raw_eps, list):
            continue

        for source_index, raw_ep in enumerate(raw_eps):
            if not isinstance(raw_ep, Mapping):
                continue
            scene_id = str(raw_ep.get("scene_id") or "").strip()
            scene_code = extract_scene_code(scene_id) or Path(scene_id).stem
            if scene_filters:
                candidates = {
                    scene_id.lower(),
                    scene_code.lower(),
                    Path(scene_id).parent.name.lower(),
                    Path(scene_id).name.lower(),
                    Path(scene_id).stem.lower(),
                    (scene_code.split("-")[-1].lower() if "-" in scene_code else ""),
                }
                if not (candidates & scene_filters) and not any(
                    extract_scene_code(sf).lower() == scene_code.lower()
                    for sf in scene_filters
                    if extract_scene_code(sf) != sf
                ):
                    continue

            scene_key = scene_code or scene_id
            if episodes_per_scene is not None and episodes_per_scene > 0:
                if per_scene_counts.get(scene_key, 0) >= int(episodes_per_scene):
                    continue

            ep_id = _resolve_episode_id(raw_ep, fallback=f"{fpath.name}_{source_index}")
            raw_ep = {**raw_ep, "episode_id": ep_id}
            if bench == "goat":
                subtasks = _parse_goat_subtasks(
                    raw_ep,
                    goat_object_category_pool=goat_object_category_pool,
                    goals_by_category=goals_by_category,
                    stop_radius_m=float(stop_radius_m),
                    max_primitive_steps=int(max_primitive_steps),
                )
            else:
                subtasks = _parse_single_goal_subtasks(
                    raw_ep,
                    include_children=bench == "hm3d_ovon",
                    goals_by_category=goals_by_category,
                    stop_radius_m=float(stop_radius_m),
                    max_primitive_steps=int(max_primitive_steps),
                )

            info_dict = dict(raw_ep.get("info") or {}) if isinstance(raw_ep.get("info"), Mapping) else {}
            spec = OfficialEpisodeSpec(
                benchmark=bench,
                episode_id=ep_id,
                scene_id=scene_id,
                scene_code=scene_code,
                scene_dataset_config=str(raw_ep.get("scene_dataset_config") or "").strip(),
                start_position_hab=_finite_vector(raw_ep.get("start_position"), 3),
                start_rotation_xyzw=_quat_xyzw_float(raw_ep.get("start_rotation")),
                subtasks=subtasks,
                info=info_dict,
                goat_object_category_pool=goat_object_category_pool,
            )
            episodes_out.append(spec)
            per_scene_counts[scene_key] = per_scene_counts.get(scene_key, 0) + 1
            if max_episodes is not None and max_episodes > 0 and len(episodes_out) >= int(max_episodes):
                return episodes_out
    return episodes_out


def resolve_scene_path(
    scene_id: str,
    *,
    scene_dataset_config: str | Path,
    scene_root: str | Path | None = None,
) -> str:
    """基于可配置的场景根目录解析数据集相对路径 ``scene_id``。"""
    raw_p = Path(scene_id)
    if raw_p.is_file():
        return str(raw_p)

    cfg_path = Path(scene_dataset_config)
    roots: list[Path] = []
    if scene_root is not None and str(scene_root).strip():
        roots.append(Path(scene_root))
    roots.extend([cfg_path.parent, cfg_path.parent.parent])

    rel_variants: list[Path] = [raw_p]
    parts = raw_p.parts
    for i in range(1, len(parts)):
        rel_variants.append(Path(*parts[i:]))

    for root in roots:
        if not root.exists():
            continue
        for rel in rel_variants:
            cand = root / rel
            if cand.is_file():
                return str(cand)

    scene_code = extract_scene_code(scene_id)
    target_name = raw_p.name
    for root in roots:
        if not root.exists():
            continue
        if scene_code and target_name:
            matches = sorted(root.rglob(f"*{scene_code}*/{target_name}"))
            if matches:
                return str(matches[0])
    return str(scene_id)


def _goal_surface_points_mem(raw: Mapping[str, Any]) -> tuple[tuple[float, float, float], ...]:
    def xyz(value: Any) -> tuple[float, float, float] | None:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            return None
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
            return None
        return float(value[0]), float(value[1]), float(value[2])

    def to_mem(point: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = hab_to_mem(point)
        return float(x), float(y), float(z)

    samples = raw.get("surface_points")
    if isinstance(samples, (list, tuple)):
        points = tuple(to_mem(p) for entry in samples if (p := xyz(entry)) is not None)
        if points:
            return points
    for key in ("aabb", "object_bbox", "bounding_box", "bbox"):
        box = raw.get(key)
        if isinstance(box, Mapping):
            if any(k in box for k in ("rotation", "orientation", "axes")):
                continue
            lo, hi = xyz(box.get("min")), xyz(box.get("max"))
            if lo is None or hi is None:
                center = xyz(box.get("center"))
                size = xyz(box.get("sizes", box.get("size", box.get("dimensions"))))
                if center is None or size is None:
                    continue
                lo = tuple(c - s / 2 for c, s in zip(center, size))
                hi = tuple(c + s / 2 for c, s in zip(center, size))
        elif isinstance(box, (list, tuple)) and len(box) == 2:
            lo, hi = xyz(box[0]), xyz(box[1])
        else:
            continue
        if lo is None or hi is None or any(a > b for a, b in zip(lo, hi)):
            continue
        x, y, z = ((a + b) / 2 for a, b in zip(lo, hi))
        faces = ((lo[0], y, z), (hi[0], y, z), (x, lo[1], z),
                 (x, hi[1], z), (x, y, lo[2]), (x, y, hi[2]))
        corners = ((a, b, c) for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2]))
        return tuple(dict.fromkeys(to_mem(p) for p in (*faces, *corners)))
    return ()


def official_subtask_to_private_gt(
    subtasks: Sequence[OfficialSubtaskGoal],
) -> dict[str, list[HabitatObjectGT]]:
    """构建按 ``subtask_id`` 与类别索引的私有 ``HabitatObjectGT`` 映射。"""
    out: dict[str, list[HabitatObjectGT]] = {}
    for st in subtasks:
        objs: list[HabitatObjectGT] = []
        for g in st.goals:
            if g.position_hab is None or not g.view_points_hab:
                continue
            c_mem = hab_to_mem(g.position_hab)
            objs.append(
                HabitatObjectGT(
                    object_id=g.object_id,
                    category=g.category or st.target_category,
                    center_hab=g.position_hab,
                    center_mem=c_mem,
                    viewpoints_hab=g.view_points_hab,
                    surface_points_mem=g.surface_points_mem,
                )
            )
        out[st.subtask_id] = objs
        cat_key = st.target_category.strip().lower()
        if cat_key and cat_key not in out:
            out[cat_key] = objs
    return out


def evaluate_official_viewpoints_geodesic(
    sim: Any,
    robot_hab: Sequence[float],
    goals: Sequence[OfficialGoalObject],
    *,
    radius_m: float = 0.25,
) -> dict[str, Any]:
    """计算到官方合法 ``view_points`` 的精确最短 NavMesh 测地线距离。"""
    import habitat_sim

    best_geo = float("inf")
    best_goal_id: str | None = None
    best_vp: tuple[float, float, float] | None = None
    start = [float(robot_hab[0]), float(robot_hab[1]), float(robot_hab[2])]

    for g in goals:
        for vp in g.view_points_hab:
            sp = habitat_sim.ShortestPath()
            sp.requested_start = start
            sp.requested_end = [float(vp[0]), float(vp[1]), float(vp[2])]
            if sim.pathfinder.find_path(sp):
                d = float(sp.geodesic_distance)
                if math.isfinite(d) and d < best_geo:
                    best_geo = d
                    best_goal_id = g.object_id
                    best_vp = vp

    reached = is_official_viewpoint_reached(best_geo, float(radius_m))
    return {
        "best_geodesic_m": (best_geo if math.isfinite(best_geo) else None),
        "reached": bool(reached),
        "radius_m": float(radius_m),
        "closest_goal_object_id": best_goal_id,
        "closest_viewpoint_hab": (list(best_vp) if best_vp is not None else None),
    }


def _episode_artifact_path(output_root: Path, ep: OfficialEpisodeSpec) -> Path:
    scene_dir = _sanitize_token(ep.scene_code or Path(ep.scene_id).stem, "scene")
    ep_name = _sanitize_token(ep.episode_id, "episode")
    return output_root / "episodes" / scene_dir / f"{ep_name}.json"


def _episode_sha256(ep: OfficialEpisodeSpec) -> str:
    """计算单个归一化 ``OfficialEpisodeSpec`` 的确定性 SHA-256 内容指纹。"""
    payload = asdict(ep)
    for st in payload.get("subtasks") or ():
        if not isinstance(st, dict):
            continue
        for key in ("goals", "category_goal_pool"):
            for goal in st.get(key) or ():
                if isinstance(goal, dict) and not goal.get("surface_points_mem"):
                    goal.pop("surface_points_mem", None)
    ep_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(ep_bytes).hexdigest()


def sample_stratified_episodes(
    episodes: Sequence[OfficialEpisodeSpec],
    *,
    max_episodes: int | None = None,
    episodes_per_scene: int | None = None,
    seed: int = 42,
) -> list[OfficialEpisodeSpec]:
    """按场景编码（并在 GOAT 场景内兼顾目标模态）进行确定性分层轮询采样。"""
    if not episodes:
        return []
    rng = random.Random(int(seed))
    by_scene: dict[str, list[OfficialEpisodeSpec]] = {}
    for ep in episodes:
        skey = str(ep.scene_code or Path(ep.scene_id).stem or ep.scene_id)
        by_scene.setdefault(skey, []).append(ep)

    scene_queues: list[list[OfficialEpisodeSpec]] = []
    for skey in sorted(by_scene):
        bucket = list(by_scene[skey])
        rng.shuffle(bucket)
        # 在同场景内按首个子任务模态交错排序，保证 GOAT 模态覆盖均衡
        mod_buckets: dict[str, list[OfficialEpisodeSpec]] = {}
        for ep in bucket:
            gtype = ep.subtasks[0].goal_type if ep.subtasks else "object"
            mod_buckets.setdefault(gtype, []).append(ep)
        interleaved: list[OfficialEpisodeSpec] = []
        mod_keys = sorted(mod_buckets)
        while any(mod_buckets[m] for m in mod_keys):
            for m in mod_keys:
                if mod_buckets[m]:
                    interleaved.append(mod_buckets[m].pop(0))
        if episodes_per_scene is not None and int(episodes_per_scene) > 0:
            interleaved = interleaved[: int(episodes_per_scene)]
        if interleaved:
            scene_queues.append(interleaved)

    selected: list[OfficialEpisodeSpec] = []
    limit = int(max_episodes) if (max_episodes is not None and int(max_episodes) > 0) else None
    while any(scene_queues):
        for q in scene_queues:
            if not q:
                continue
            selected.append(q.pop(0))
            if limit is not None and len(selected) >= limit:
                return selected
    return selected


def export_episodes_manifest(
    episodes: Sequence[OfficialEpisodeSpec],
    out_path: str | Path,
    *,
    seed: int = 42,
    metadata: Mapping[str, Any] | None = None,
    parity_profile: str | None = None,
) -> Path:
    """将固定 episode 子集清单以原子方式冻结导出到 JSON，供 2×2 消融四臂复用。"""
    target = Path(out_path)
    benchmarks = {ep.benchmark for ep in episodes}
    if not benchmarks and metadata and metadata.get("benchmark"):
        benchmarks = {normalize_benchmark_name(str(metadata["benchmark"]))}
    default_profile = (
        parity_profile or (_DEFAULT_PARITY_PROFILE.get(next(iter(benchmarks))) if len(benchmarks) == 1 else None)
    )
    profile = BENCHMARK_PROFILES.get(default_profile or "")
    seen_occ: dict[tuple[str, str], int] = {}
    rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(episodes):
        key = (str(ep.scene_code or ep.scene_id), str(ep.episode_id))
        occ = seen_occ.get(key, 0) + 1
        seen_occ[key] = occ
        rows.append(
            {
                "slot_index": idx,
                "benchmark": ep.benchmark,
                "scene_id": ep.scene_id,
                "scene_code": ep.scene_code,
                "episode_id": ep.episode_id,
                "occurrence_index": occ,
                "episode_sha256": _episode_sha256(ep),
                "subtasks_count": len(ep.subtasks),
                "goal_types": [st.goal_type for st in ep.subtasks],
            }
        )
    payload: dict[str, Any] = {
        "schema": "embodied_navigation.episodes_manifest.v1",
        "seed": int(seed),
        "count": len(rows),
        "official_profile_name": profile.name if profile else default_profile,
        "official_success_distance_m": profile.success_distance_m if profile else None,
        "episodes": rows,
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    atomic_write_json(target, payload)
    return target


def select_episodes_from_manifest(
    episodes: Sequence[OfficialEpisodeSpec],
    manifest_path: str | Path,
    *,
    require_sha256: bool = True,
) -> list[OfficialEpisodeSpec]:
    """严格按冻结的 ``episodes_manifest.json`` 顺序与内容指纹筛选同构 episode 子集。"""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"episodes_manifest does not exist: {mpath}")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("episodes"), list):
        raise ValueError(f"Invalid episodes_manifest format: {mpath}")

    pool = list(episodes)
    used_indices: set[int] = set()
    by_sha: dict[tuple[str, str, str, str], list[int]] = {}
    by_code_sha: dict[tuple[str, str, str, str], list[int]] = {}
    by_id: dict[tuple[str, str, str], list[int]] = {}
    by_code_id: dict[tuple[str, str, str], list[int]] = {}
    for idx, ep in enumerate(pool):
        sha = _episode_sha256(ep)
        by_sha.setdefault((ep.benchmark, ep.scene_id, ep.episode_id, sha), []).append(idx)
        by_code_sha.setdefault((ep.benchmark, ep.scene_code, ep.episode_id, sha), []).append(idx)
        by_id.setdefault((ep.benchmark, ep.scene_id, ep.episode_id), []).append(idx)
        by_code_id.setdefault((ep.benchmark, ep.scene_code, ep.episode_id), []).append(idx)

    def _pop_unused(indices: Sequence[int] | None) -> int | None:
        if not indices:
            return None
        for idx in indices:
            if idx not in used_indices:
                used_indices.add(idx)
                return idx
        return None

    selected: list[OfficialEpisodeSpec] = []
    for row in data["episodes"]:
        if not isinstance(row, Mapping):
            raise ValueError(f"Invalid manifest entry in {mpath}: {row!r}")
        bench = normalize_benchmark_name(str(row.get("benchmark") or "objectnav_v2"))
        scene_id = str(row.get("scene_id") or "")
        scene_code = str(row.get("scene_code") or extract_scene_code(scene_id) or "")
        ep_id = str(row.get("episode_id") or "")
        sha = str(row.get("episode_sha256") or "").strip()
        if require_sha256 and not sha:
            raise ValueError(
                f"Manifest entry missing required episode_sha256: "
                f"benchmark={bench} scene_code={scene_code} episode_id={ep_id}"
            )
        matched_idx: int | None = None
        if sha:
            matched_idx = _pop_unused(by_sha.get((bench, scene_id, ep_id, sha)))
            if matched_idx is None:
                matched_idx = _pop_unused(by_code_sha.get((bench, scene_code, ep_id, sha)))
        if matched_idx is None and not sha:
            matched_idx = _pop_unused(by_id.get((bench, scene_id, ep_id)))
            if matched_idx is None:
                matched_idx = _pop_unused(by_code_id.get((bench, scene_code, ep_id)))
        if matched_idx is None:
            raise ValueError(
                f"Manifest episode missing or fingerprint mismatch: "
                f"benchmark={bench} scene_code={scene_code} episode_id={ep_id}"
            )
        selected.append(pool[matched_idx])
    return selected


def _build_episode_subtask_specs(
    ep: OfficialEpisodeSpec, *, max_steps: int | None = 120
) -> list[HabitatSubtaskSpec]:
    """将官方 episode 子任务转换为执行器所需的有限步预算任务规格。"""
    step_limit = max(1, int(max_steps)) if max_steps is not None else None
    return [
        HabitatSubtaskSpec(
            subtask_id=st.subtask_id,
            target_category=st.target_category,
            instruction=st.instruction,
            stop_radius_m=st.stop_radius_m,
            max_primitive_steps=st.max_primitive_steps,
            max_steps=step_limit,
        )
        for st in ep.subtasks
    ]


def _extract_parity_rows(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """从全部 episode 记录（含 ``ok`` 与 ``crashed``）抽取带 ``scene_status`` 的统一子任务行，供在线与离线共用聚合器消费。"""
    rows: list[dict[str, Any]] = []
    for rec in records:
        rec_status = str(rec.get("status") or "ok")
        rec_err = str(rec.get("error") or "")
        run_cfg = rec.get("run_config")
        parity_err = detect_ingest_parity_violation(
            rec,
            run_config=(run_cfg if isinstance(run_cfg, Mapping) else None),
        )
        parity_bad = parity_err is not None
        if parity_bad:
            rec_status = "crashed"
        scene_id = str(rec.get("scene_id") or "")
        ep_id = str(rec.get("episode_id") or "")
        subs = [sub for sub in (rec.get("subtasks") or ()) if isinstance(sub, Mapping)]
        if subs:
            for idx, sub in enumerate(subs, start=1):
                rows.append({
                    **sub,
                    "scene_id": scene_id,
                    "scene_status": rec_status,
                    "force_crashed": parity_bad,
                    "episode_id": ep_id,
                    "subtask_id": str(sub.get("subtask_id") or f"sub_{idx}"),
                    "subtask_index": idx,
                })
        elif rec_status.lower() in ("error", "crashed"):
            n_sub = max(1, int(rec.get("subtasks_count", 1) or 1))
            err = str(rec.get("error") or "crashed")
            for idx in range(1, n_sub + 1):
                rows.append({
                    "scene_id": scene_id,
                    "scene_status": rec_status,
                    "force_crashed": parity_bad,
                    "episode_id": ep_id,
                    "subtask_id": f"sub_{idx}",
                    "subtask_index": idx,
                    "valid_gt": True,
                    "termination_reason": err,
                })
    return rows


def _is_transport_error_reason(reason: str) -> bool:
    t = str(reason or "").strip().lower()
    if not t:
        return False
    return (
        t.startswith("transport_error")
        or t.startswith("repeated_transport_errors")
        or "http_400" in t
        or "http_413" in t
    )


def _format_shared_dual_column(
    dual_summary: Mapping[str, Any],
    column: str,
    *,
    invalid_gt_crashed_receipts: int = 0,
    n_transport_errors: int = 0,
) -> dict[str, Any]:
    """将共享 ``habitat_scorer._aggregate_records`` 列输出格式化为在线 summary 口径，保持分母与指标 1:1 一致。"""
    col_stats = (dual_summary.get("columns") or {}).get(column) or {}
    n_inc = int(dual_summary.get("n_included", 0) or 0)
    n_valid_gt_with_crashed = int(col_stats.get("n_valid_gt_with_crashed", 0) or 0)
    n_crashed_valid_gt = max(0, n_valid_gt_with_crashed - n_inc)
    n_denom = n_valid_gt_with_crashed + int(invalid_gt_crashed_receipts)
    if n_denom <= 0:
        return {}
    hits = int(col_stats.get("sr_hits", 0) or 0)
    osr_hits = int(col_stats.get("osr_hits", 0) or 0)
    sr_ok = float(col_stats.get("sr_completed_ok", 0.0) or 0.0)
    sr_all = float(col_stats.get("sr_including_crashed", 0.0) or 0.0)
    osr_ok = float(col_stats.get("osr_completed_ok", 0.0) or 0.0)
    osr_all = float(col_stats.get("osr_including_crashed", 0.0) or 0.0)
    spl_ok = float(col_stats.get("spl_completed_ok", 0.0) or 0.0)
    spl_all = float(col_stats.get("spl_including_crashed", 0.0) or 0.0)
    lo, hi = wilson_ci(hits, n_valid_gt_with_crashed) if n_valid_gt_with_crashed > 0 else (0.0, 0.0)
    non_transport_denom = max(0, n_valid_gt_with_crashed - int(n_transport_errors))
    non_transport_sr = round(hits / non_transport_denom, 4) if non_transport_denom > 0 else 0.0
    return {
        **({"metric_metadata": {"dual_gate_1_8m": dual_gate_metadata(
            str(((dual_summary.get("metric_metadata") or {}).get("dual_gate_1_8m") or {}).get("surface_distance_source", ""))
        )}} if column == "dual_gate_1_8m" else {}),
        "sr": sr_all,
        "sr_including_crashed": sr_all,
        "sr_completed_ok": sr_ok,
        "completed_ok_sr": sr_ok,
        "non_transport_error_sr": non_transport_sr,
        "sr_hits": hits,
        "n_included_ok": n_inc,
        "n_crashed_subtasks": n_crashed_valid_gt + int(invalid_gt_crashed_receipts),
        "n_transport_errors": int(n_transport_errors),
        "n_denominator": n_denom,
        "n_valid_gt_with_crashed": n_valid_gt_with_crashed,
        "sr_wilson_ci95": [lo, hi],
        "osr": osr_all,
        "osr_including_crashed": osr_all,
        "osr_completed_ok": osr_ok,
        "osr_hits": osr_hits,
        "osr_exact": bool(col_stats.get("osr_exact", False)),
        "spl": spl_all,
        "spl_including_crashed": spl_all,
        "spl_completed_ok": spl_ok,
    }


def _count_invalid_gt_crashed_receipts(records: Sequence[Mapping[str, Any]]) -> int:
    """统计崩溃 episode 回执中无有效真值的子任务数，仅用于保留 ``n_denominator`` 回执口径。"""
    total = 0
    for rec in records:
        if str(rec.get("status") or "").lower() not in ("error", "crashed"):
            continue
        for sub in rec.get("subtasks") or ():
            if isinstance(sub, Mapping) and not bool(sub.get("valid_gt", True)):
                total += 1
    return total


def summarize_official_benchmark_records(
    records: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    total_target_episodes: int,
    parity_profile: str | None = None,
) -> dict[str, Any]:
    """汇总官方基准评测记录，与离线 ``habitat_scorer`` 共用逐子任务分类与聚合逻辑实现 1:1 对账。"""
    bench = normalize_benchmark_name(benchmark)
    profile = BENCHMARK_PROFILES[parity_profile or _DEFAULT_PARITY_PROFILE[bench]]
    parity_rows = _extract_parity_rows(records)
    run_configs = [r["run_config"] for r in records if isinstance(r.get("run_config"), Mapping)]
    completed_ok = sum(1 for r in records if r.get("status") == "ok")
    crashed = sum(1 for r in records if r.get("status") == "crashed")
    n_transport_errors = sum(
        1
        for r in parity_rows
        if r.get("valid_gt", True) and _is_transport_error_reason(str(r.get("termination_reason") or ""))
    )

    overall_dual = (
        build_dual_radius_summary(
            parity_rows,
            scene_id=str(parity_rows[0].get("scene_id") or bench),
        )
        if parity_rows
        else {}
    )
    invalid_crashed_all = _count_invalid_gt_crashed_receipts(records)

    by_split: dict[str, Any] = {}
    for split_name in ("dev_5scenes", "unseen", "unknown"):
        split_recs = [
            rec
            for rec in records
            if classify_scene_split(str(rec.get("scene_id") or "")) == split_name
        ]
        split_rows = [
            row
            for row in parity_rows
            if classify_scene_split(str(row.get("scene_id") or "")) == split_name
        ]
        split_invalid_crashed = _count_invalid_gt_crashed_receipts(split_recs)
        split_transport_errs = sum(
            1
            for r in split_rows
            if r.get("valid_gt", True) and _is_transport_error_reason(str(r.get("termination_reason") or ""))
        )
        if split_rows:
            split_dual = build_dual_radius_summary(
                split_rows,
                scene_id=str(split_rows[0].get("scene_id") or split_name),
            )
            s_crashed_valid_gt = max(
                0,
                int(((split_dual.get("columns") or {}).get(profile.column) or {}).get("n_valid_gt_with_crashed", 0) or 0)
                - int(split_dual.get("n_included", 0) or 0),
            )
            split_dual["n_crashed_subtasks"] = s_crashed_valid_gt + split_invalid_crashed
            split_dual["n_transport_errors"] = split_transport_errs
            for column, _, _ in DEFAULT_PARITY_COLUMNS:
                split_dual[column] = _format_shared_dual_column(
                    split_dual,
                    column,
                    invalid_gt_crashed_receipts=split_invalid_crashed,
                    n_transport_errors=split_transport_errs,
                )
            split_dual["headline_metrics"] = split_dual[profile.column]
            by_split[split_name] = split_dual

    columns = {
        column: _format_shared_dual_column(
            overall_dual,
            column,
            invalid_gt_crashed_receipts=invalid_crashed_all,
            n_transport_errors=n_transport_errors,
        )
        for column, _, _ in DEFAULT_PARITY_COLUMNS
    }
    headline = columns[profile.column]

    # Episode 级全子任务成功判定；崩溃的 episode 在分母中记为失败（0.0）
    ep_ok_records = [r for r in records if r.get("status") == "ok"]
    ep_sr_vals = [float(r.get("episode_all_subtasks_sr_1_0m", 0.0)) for r in ep_ok_records]
    ep_sr_025_vals = [float(r.get("episode_all_subtasks_sr_0_25m", 0.0)) for r in ep_ok_records]
    n_ep_ok = len(ep_ok_records)
    n_ep_recorded = len(records)

    info_geo_diffs: list[float] = []
    for r in ep_ok_records:
        for sub in r.get("subtasks") or ():
            if (
                isinstance(sub, Mapping)
                and sub.get("official_geodesic_m") is not None
                and sub.get("optimal_geodesic_m") is not None
            ):
                info_geo_diffs.append(
                    abs(float(sub["official_geodesic_m"]) - float(sub["optimal_geodesic_m"]))
                )

    reg_summary_agg = {"calls": 0, "skipped_budget": 0, "prompt_tokens": 0, "completion_tokens": 0}
    observed_views_agg: set[str] = set()
    missing_views_agg: set[str] = set()
    incomplete_frames_agg = 0
    for r in records:
        vm = r.get("vlm_region_summary_metrics")
        if isinstance(vm, Mapping):
            for k in reg_summary_agg:
                reg_summary_agg[k] += int(vm.get(k, 0) or 0)
        for vn in r.get("observed_ingest_view_names") or ():
            observed_views_agg.add(str(vn))
        for vn in r.get("missing_ingest_view_names") or ():
            missing_views_agg.add(str(vn))
        incomplete_frames_agg += int(r.get("incomplete_surround_frames", 0) or 0)

    return {
        "benchmark": bench,
        "executor_mode": EXECUTOR_MODE,
        "parity_profile": profile.name,
        "official_profile_name": profile.name,
        "official_success_distance_m": profile.success_distance_m,
        "profile_definition": {**asdict(profile), "comparator": profile.comparator},
        "academic_protocol": build_academic_protocol(
            parity_rows, run_configs=run_configs, episode_runs=records, executor_mode=EXECUTOR_MODE,
        ),
        "vlm_region_summary_metrics": reg_summary_agg,
        "observed_ingest_view_names": sorted(observed_views_agg),
        "missing_ingest_view_names": sorted(missing_views_agg),
        "incomplete_surround_frames": int(incomplete_frames_agg),
        "headline_column": profile.column,
        "episodes_total_requested": int(total_target_episodes),
        "episodes_recorded": n_ep_recorded,
        "subtasks_recorded": sum(int(record.get("subtasks_count", len(record.get("subtasks") or []))) for record in records),
        "subtasks_valid_gt": sum(sub.get("valid_gt") is True for record in records for sub in record.get("subtasks") or ()),
        "episodes_completed_ok": int(completed_ok),
        "episodes_crashed": int(crashed),
        "n_transport_errors": int(n_transport_errors),
        "non_transport_error_sr": headline.get("non_transport_error_sr", 0.0),
        "headline_metrics": headline,
        **columns,
        "episode_all_subtasks_sr_0_25m": (
            round(sum(ep_sr_025_vals) / n_ep_recorded, 4) if n_ep_recorded else 0.0
        ),
        "episode_all_subtasks_sr_1_0m": (
            round(sum(ep_sr_vals) / n_ep_recorded, 4) if n_ep_recorded else 0.0
        ),
        "completed_ok_episode_sr_0_25m": (
            round(sum(ep_sr_025_vals) / n_ep_ok, 4) if n_ep_ok else 0.0
        ),
        "completed_ok_episode_sr_1_0m": (
            round(sum(ep_sr_vals) / n_ep_ok, 4) if n_ep_ok else 0.0
        ),
        "episode_sr_1_0m_wilson95": list(
            wilson_ci(int(round(sum(ep_sr_vals))), n_ep_recorded)
        )
        if n_ep_recorded
        else [0.0, 0.0],
        "official_info_geodesic_max_abs_diff_m": (
            round(max(info_geo_diffs), 4) if info_geo_diffs else None
        ),
        "dual_radius_summary": overall_dual,
        "split_breakdown": by_split,
    }


def _enrich_episode_record(
    ep: OfficialEpisodeSpec,
    rep: Mapping[str, Any],
    *,
    resolved_scene: str,
    run_config: Mapping[str, Any],
    effective_episode_id: str | None = None,
    occurrence_index: int = 1,
) -> dict[str, Any]:
    out_ep_id = effective_episode_id or ep.episode_id
    dup_meta: dict[str, Any] = (
        {"source_episode_id": ep.episode_id, "occurrence_index": int(occurrence_index)}
        if (int(occurrence_index) > 1 or out_ep_id != ep.episode_id)
        else {}
    )
    raw_subs = [dict(s) for s in (rep.get("subtasks") or ()) if isinstance(s, Mapping)]
    by_id: dict[str, dict[str, Any]] = {
        str(s.get("subtask_id") or ""): s for s in raw_subs if s.get("subtask_id")
    }
    enriched_subs: list[dict[str, Any]] = []
    episode_parity_records: list[dict[str, Any]] = []
    profile_key = run_config.get("parity_profile", {}).get("name") or _DEFAULT_PARITY_PROFILE[ep.benchmark]
    headline_column = BENCHMARK_PROFILES[profile_key].column
    sr_025_flags: list[bool] = []
    sr_100_flags: list[bool] = []
    aligned = len(raw_subs) == len(ep.subtasks)

    for idx, st in enumerate(ep.subtasks):
        if st.subtask_id in by_id:
            sub_d = dict(by_id[st.subtask_id])
        elif idx < len(raw_subs) and not raw_subs[idx].get("subtask_id"):
            sub_d = dict(raw_subs[idx])
            sub_d["subtask_id"] = st.subtask_id
        else:
            aligned = False
            break
        sub_d["goal_type"] = st.goal_type
        sub_d["official_geodesic_m"] = st.official_geodesic_m
        sub_d["official_euclidean_m"] = st.official_euclidean_m
        sub_d["closest_goal_object_id"] = st.closest_goal_object_id
        parity_record = evaluate_subtask_parity(sub_d, scene_id=ep.scene_id, subtask_index=idx + 1)
        episode_parity_records.append(parity_record)
        metrics = parity_record["metrics"]
        sub_d["official_parity"] = metrics
        sub_d["headline_metrics"] = metrics[headline_column]
        sr_025_flags.append(bool(metrics["vp_geo_0_25m"]["sr"]))
        sr_100_flags.append(bool(metrics["vp_geo_1_0m"]["sr"]))
        enriched_subs.append(sub_d)

    episode_run = {
        **rep,
        "scene_id": ep.scene_id,
        "scene_code": ep.scene_code,
        "episode_id": out_ep_id,
        "subtasks": enriched_subs,
        "run_config": run_config,
    }
    episode_protocol = build_academic_protocol(
        episode_parity_records,
        run_configs=[run_config], episode_runs=[episode_run], executor_mode=EXECUTOR_MODE,
    )

    # 严格先行使用原始未清洗字段做整集一致性校验（共用 detect_ingest_parity_violation，与续跑/离线口径 1:1）
    raw_obs_views = rep.get("observed_ingest_view_names")
    raw_miss_views = rep.get("missing_ingest_view_names")
    raw_inc_frames = rep.get("incomplete_surround_frames")
    parity_violation_err = detect_ingest_parity_violation(rep, run_config=run_config)
    ok_parity = parity_violation_err is None
    parity_reason = (
        parity_violation_err.split(":", 1)[1]
        if (parity_violation_err and ":" in parity_violation_err)
        else (parity_violation_err or "ok")
    )

    safe_obs_views = (
        sorted(str(v) for v in raw_obs_views)
        if isinstance(raw_obs_views, (list, tuple))
        else []
    )
    safe_miss_views = (
        sorted(str(v) for v in raw_miss_views)
        if isinstance(raw_miss_views, (list, tuple))
        else []
    )
    safe_inc_frames = (
        int(raw_inc_frames)
        if (isinstance(raw_inc_frames, int) and not isinstance(raw_inc_frames, bool))
        else 0
    )

    if not aligned:
        err_msg = (
            f"ingest_parity_violation:{parity_reason}"
            if not ok_parity
            else f"incomplete_subtasks_mismatch: expected {len(ep.subtasks)}, got {len(raw_subs)}"
        )
        fallback_subs = [
            {
                "subtask_id": st.subtask_id,
                "scene_id": ep.scene_id,
                "scene_code": ep.scene_code,
                "episode_id": out_ep_id,
                "valid_gt": not bool(_goal_input_error(st.goals)),
                "termination_reason": err_msg,
            }
            for st in ep.subtasks
        ]
        return {
            "status": "crashed",
            "executor_mode": EXECUTOR_MODE,
            "benchmark": ep.benchmark,
            "official_profile_name": profile_key,
            "official_success_distance_m": BENCHMARK_PROFILES[profile_key].success_distance_m,
            "academic_protocol": build_academic_protocol(
                fallback_subs,
                run_configs=[run_config],
                episode_runs=[{
                    "scene_id": ep.scene_id, "scene_code": ep.scene_code,
                    "episode_id": out_ep_id, "subtasks": fallback_subs, "run_config": run_config,
                }],
                executor_mode=EXECUTOR_MODE,
            ),
            "episode_id": out_ep_id,
            **dup_meta,
            "scene_id": ep.scene_id,
            "scene_code": ep.scene_code,
            "scene_split": classify_scene_split(ep.scene_id),
            "resolved_scene_path": resolved_scene,
            "run_config": dict(run_config),
            "subtasks_count": len(ep.subtasks),
            "episode_all_subtasks_sr_0_25m": 0.0,
            "episode_all_subtasks_sr_1_0m": 0.0,
            "observed_ingest_view_names": safe_obs_views,
            "missing_ingest_view_names": safe_miss_views,
            "incomplete_surround_frames": safe_inc_frames,
            "error": err_msg,
            "subtasks": fallback_subs,
        }

    dual_summary = dict(rep.get("dual_radius_summary") or {})
    dual_metadata = dict(dual_summary.get("metric_metadata") or {})
    dual_metadata.setdefault(
        "dual_gate_1_8m",
        aggregate_dual_gate_metadata(episode_parity_records),
    )
    dual_summary["metric_metadata"] = dual_metadata
    out_rec = {
        "status": "ok",
        "executor_mode": EXECUTOR_MODE,
        "benchmark": ep.benchmark,
        "official_profile_name": profile_key,
        "official_success_distance_m": BENCHMARK_PROFILES[profile_key].success_distance_m,
        "academic_protocol": episode_protocol,
        "episode_id": out_ep_id,
        **dup_meta,
        "scene_id": ep.scene_id,
        "scene_code": ep.scene_code,
        "scene_split": classify_scene_split(ep.scene_id),
        "resolved_scene_path": resolved_scene,
        "run_config": dict(run_config),
        "start_position_hab": list(ep.start_position_hab),
        "start_rotation_xyzw": list(ep.start_rotation_xyzw),
        "episode_all_subtasks_sr_0_25m": (1.0 if (sr_025_flags and all(sr_025_flags)) else 0.0),
        "episode_all_subtasks_sr_1_0m": (1.0 if (sr_100_flags and all(sr_100_flags)) else 0.0),
        "episode_headline_sr": float(bool(enriched_subs) and all(sub["headline_metrics"]["sr"] for sub in enriched_subs)),
        "subtasks_count": len(enriched_subs),
        "observed_ingest_view_names": safe_obs_views,
        "missing_ingest_view_names": safe_miss_views,
        "incomplete_surround_frames": safe_inc_frames,
        "sr": rep.get("sr", 0.0),
        "first_stop_sr": rep.get("first_stop_sr", 0.0),
        "osr": rep.get("osr", 0.0),
        "spl": rep.get("spl", 0.0),
        "false_stops": rep.get("false_stops", 0),
        "total_traveled_m": rep.get("total_traveled_m", 0.0),
        "total_primitives": rep.get("total_primitives", 0),
        "wall_s": rep.get("wall_s", 0.0),
        "vlm_region_summary_metrics": dict(rep.get("vlm_region_summary_metrics") or {}),
        "dual_radius_summary": dual_summary,
        "subtasks": enriched_subs,
    }
    if not ok_parity:
        violation_err = f"ingest_parity_violation:{parity_reason}"
        out_rec["status"] = "crashed"
        out_rec["error"] = violation_err
        out_rec["sr"] = 0.0
        out_rec["first_stop_sr"] = 0.0
        out_rec["osr"] = 0.0
        out_rec["spl"] = 0.0
        out_rec["episode_all_subtasks_sr_0_25m"] = 0.0
        out_rec["episode_all_subtasks_sr_1_0m"] = 0.0
        out_rec["episode_headline_sr"] = 0.0
        for idx, sub in enumerate(enriched_subs, start=1):
            sub["termination_reason"] = violation_err
            sub["sr"] = 0.0
            sub["first_stop_sr"] = 0.0
            sub["osr"] = 0.0
            sub["spl"] = 0.0
            crashed_parity = evaluate_subtask_parity(
                sub, scene_id=ep.scene_id, subtask_index=idx,
                scene_status="crashed", force_crashed=True,
            )["metrics"]
            sub["official_parity"] = crashed_parity
            sub["headline_metrics"] = crashed_parity[headline_column]
        out_rec["dual_radius_summary"] = build_dual_radius_summary(
            [
                {**sub, "scene_id": ep.scene_id, "scene_status": "crashed", "force_crashed": True}
                for sub in enriched_subs
            ],
            scene_id=ep.scene_id,
        )
    return out_rec


@contextmanager
def _arm_directory_lock(out_root: Path):
    """持有目录级 ``fcntl.flock`` 非阻塞排他锁，阻止同臂或异臂多进程并发写入同一输出目录。"""
    lock_path = out_root / ".arm_run.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                f"Refusing concurrent overwrite in {out_root}: directory is locked by another active run"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def _expand_goat_object_category_pool(
    episodes: Sequence[OfficialEpisodeSpec],
    *,
    enabled: bool,
) -> list[OfficialEpisodeSpec]:
    """仅扩展 object 子任务类别池，图像与语言子任务保持实例绑定。"""
    if not enabled:
        return list(episodes)
    expanded: list[OfficialEpisodeSpec] = []
    for ep in episodes:
        subtasks: list[OfficialSubtaskGoal] = []
        for st in ep.subtasks:
            if st.goal_type == "object" and st.category_goal_pool is not None:
                pool = st.category_goal_pool
                st = replace(st, goals=pool, input_error=_goal_input_error(pool), closest_goal_object_id=None)
            elif st.goal_type == "object":
                st = replace(st, input_error="missing_full_object_category_pool")
            subtasks.append(st)
        expanded.append(replace(ep, subtasks=tuple(subtasks), goat_object_category_pool=True))
    return expanded


def run_official_benchmark(
    episodes: Sequence[OfficialEpisodeSpec],
    *,
    scene_dataset_config: str | Path,
    output_dir: str | Path,
    chat_client: Any,
    benchmark: str = "objectnav_v2",
    scene_root: str | Path | None = None,
    vision_client: Any = None,
    vision_endpoint: str = "",
    vision_enhance_overlay: bool = True,
    vision_score_threshold: float = 0.25,
    vision_fuse_threshold: float = 0.35,
    max_workers: int = 5,
    stop_radius_m: float = 1.0,
    memory_carryover: bool = True,
    goat_object_category_pool: bool = False,
    stop_advances_subtask: bool = False,
    pre_stop_sensor_gate: bool = False,
    max_pre_stop_rejects: int = 2,
    reset_occupancy_per_subtask: bool = False,
    parity_profile: str | None = None,
    max_context_tokens: int = 1_000_000,
    soft_compaction_tokens: int = 350_000,
    max_active_images: int | None = 50,
    max_payload_bytes: int | None = 14 * 1024 * 1024,
    image_offload_batch: int = 20,
    image_compress_max_bytes: int | None = 200_000,
    image_jpeg_quality: int = 85,
    enable_vlm_region_summary: bool = True,
    memory_backend: str = "legacy",
    ingest_views: str = "front",
    surround_mode: str | None = None,
    strict_ingest_parity: bool = True,
    max_subtask_turns: int | None = 120,
    map_feed_mode: str = "global_only",
    enable_pixel_goal: bool = True,
    approach_profile: str = "standard",
    turn_angle_deg: float = 30.0,
    gpu_device_id: int = 0,
    seed: int = 42,
    resume: bool = True,
    episodes_manifest: str | Path | None = None,
    vision_timeout_s: float = 30.0,
    session_scratch_root: str | Path | None = None,
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None,
    runner_factory_override: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """按场景分组以多路并发运行官方 episodes，支持严格消融校验、防跨臂覆写与断点续跑。"""
    (
        episodes,
        bench,
        mem_backend,
        ing_views,
        resolved_surround_mode,
        eff_max_turns,
        parity_profile,
        out_root,
    ) = _validate_and_normalize_official_arm_args(
        episodes=episodes,
        output_dir=output_dir,
        benchmark=benchmark,
        memory_backend=memory_backend,
        ingest_views=ingest_views,
        surround_mode=surround_mode,
        strict_ingest_parity=strict_ingest_parity,
        max_subtask_turns=max_subtask_turns,
        goat_object_category_pool=goat_object_category_pool,
        parity_profile=parity_profile,
        episodes_manifest=episodes_manifest,
    )
    with _arm_directory_lock(out_root):
        return _run_official_benchmark_locked(
            episodes=episodes,
            scene_dataset_config=scene_dataset_config,
            out_root=out_root,
            chat_client=chat_client,
            bench=bench,
            scene_root=scene_root,
            vision_client=vision_client,
            vision_endpoint=vision_endpoint,
            vision_enhance_overlay=vision_enhance_overlay,
            vision_score_threshold=vision_score_threshold,
            vision_fuse_threshold=vision_fuse_threshold,
            max_workers=max_workers,
            stop_radius_m=stop_radius_m,
            memory_carryover=memory_carryover,
            goat_object_category_pool=goat_object_category_pool,
            stop_advances_subtask=stop_advances_subtask,
            pre_stop_sensor_gate=pre_stop_sensor_gate,
            max_pre_stop_rejects=max_pre_stop_rejects,
            reset_occupancy_per_subtask=reset_occupancy_per_subtask,
            parity_profile=parity_profile,
            max_context_tokens=max_context_tokens,
            soft_compaction_tokens=soft_compaction_tokens,
            max_active_images=max_active_images,
            max_payload_bytes=max_payload_bytes,
            image_offload_batch=image_offload_batch,
            image_compress_max_bytes=image_compress_max_bytes,
            image_jpeg_quality=image_jpeg_quality,
            enable_vlm_region_summary=enable_vlm_region_summary,
            mem_backend=mem_backend,
            ing_views=ing_views,
            resolved_surround_mode=resolved_surround_mode,
            strict_ingest_parity=strict_ingest_parity,
            eff_max_turns=eff_max_turns,
            map_feed_mode=map_feed_mode,
            enable_pixel_goal=enable_pixel_goal,
            approach_profile=approach_profile,
            turn_angle_deg=turn_angle_deg,
            gpu_device_id=gpu_device_id,
            seed=seed,
            resume=resume,
            episodes_manifest=episodes_manifest,
            vision_timeout_s=vision_timeout_s,
            session_scratch_root=session_scratch_root,
            sim_factory_override=sim_factory_override,
            runner_factory_override=runner_factory_override,
        )


def _validate_and_normalize_official_arm_args(
    *,
    episodes: Sequence[OfficialEpisodeSpec],
    output_dir: str | Path,
    benchmark: str,
    memory_backend: str,
    ingest_views: str,
    surround_mode: str | None,
    strict_ingest_parity: bool,
    max_subtask_turns: int | None,
    goat_object_category_pool: bool,
    parity_profile: str | None,
    episodes_manifest: str | Path | None,
) -> tuple[Sequence[OfficialEpisodeSpec], str, str, str, str, int, str | None, Path]:
    """统一校验单臂与多臂共享场景池的官方评测参数、冻结清单与输出目录。"""
    mem_backend = normalize_memory_backend(memory_backend)
    if not strict_ingest_parity:
        raise ValueError("strict_ingest_parity cannot be disabled in official benchmark ablation")
    ing_views, resolved_surround_mode = resolve_ingest_and_surround_modes(
        ingest_views, surround_mode, strict_match=True
    )
    if max_subtask_turns is None or int(max_subtask_turns) <= 0:
        raise ValueError("max_subtask_turns must be a positive integer in official benchmark")
    eff_max_turns = int(max_subtask_turns)
    bench = normalize_benchmark_name(benchmark)
    for idx, ep_item in enumerate(episodes):
        ep_bench = normalize_benchmark_name(ep_item.benchmark)
        if ep_bench != bench:
            raise ValueError(
                f"Episode at index {idx} has benchmark {ep_item.benchmark!r} != target benchmark {bench!r}"
            )

    if episodes_manifest is not None and str(episodes_manifest).strip():
        mpath = Path(episodes_manifest)
        if not mpath.is_file():
            raise FileNotFoundError(f"episodes_manifest does not exist: {mpath}")
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mrows = mdata.get("episodes") if isinstance(mdata, Mapping) else None
        if not isinstance(mrows, list):
            raise ValueError(f"Invalid episodes_manifest format: {mpath}")
        for key in ("official_profile_name", "parity_profile_name", "parity_profile"):
            if key not in mdata:
                continue
            frozen_name = mdata[key]
            if key == "parity_profile":
                if not isinstance(frozen_name, Mapping):
                    raise ValueError(f"Invalid frozen parity profile in {mpath}: expected an object at {key}")
                frozen_name = frozen_name.get("name")
            if not isinstance(frozen_name, str) or not frozen_name.strip():
                raise ValueError(f"Invalid frozen parity profile in {mpath}: {key} has no valid name")
            frozen_name = frozen_name.strip()
            if parity_profile is not None and parity_profile != frozen_name:
                raise ValueError(
                    f"Parity profile {parity_profile!r} conflicts with frozen profile {frozen_name!r} in {mpath}"
                )
            parity_profile = frozen_name
        if len(episodes) != len(mrows):
            raise ValueError(
                f"episodes length ({len(episodes)}) does not match episodes_manifest ({len(mrows)})"
            )
        for idx, (ep_item, mrow) in enumerate(zip(episodes, mrows)):
            if not isinstance(mrow, Mapping):
                raise ValueError(f"Invalid episodes_manifest entry at index {idx}: {mrow!r}")
            row_bench = normalize_benchmark_name(str(mrow.get("benchmark") or bench))
            row_ep = str(mrow.get("episode_id") or "")
            row_scene = str(mrow.get("scene_id") or "")
            row_code = str(mrow.get("scene_code") or "")
            row_sha = str(mrow.get("episode_sha256") or "")
            if (
                not row_sha
                or row_bench != ep_item.benchmark
                or row_ep != ep_item.episode_id
                or (row_scene and row_scene != ep_item.scene_id)
                or (row_code and row_code != ep_item.scene_code)
                or row_sha != _episode_sha256(ep_item)
            ):
                raise ValueError(
                    f"Episode at slot {idx} does not match episodes_manifest fingerprint: "
                    f"got ({ep_item.benchmark}, {ep_item.scene_id}, {ep_item.episode_id})"
                )

    if goat_object_category_pool and bench == "goat":
        episodes = _expand_goat_object_category_pool(episodes, enabled=True)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    return (
        episodes,
        bench,
        mem_backend,
        ing_views,
        resolved_surround_mode,
        eff_max_turns,
        parity_profile,
        out_root,
    )


@dataclass
class _PreparedOfficialArm:
    """已完成目录认领、断点恢复与待跑任务分组的实验臂运行时上下文。"""

    arm_id: str
    out_root: Path
    scene_dataset_config: Path
    resolved_surround_mode: str
    ing_views: str
    turn_angle_deg: float
    gpu_device_id: int
    summary_lock: threading.Lock
    records_by_key: dict[tuple[str, str, str, int], dict[str, Any]]
    grouped_pending: dict[
        str, list[tuple[tuple[str, str, str, int], OfficialEpisodeSpec, str, int, Path, dict[str, Any]]]
    ]
    make_sim_factory: Callable[[str], Callable[[], Any]]
    run_episode_on_host: Callable[
        [SharedHabitatSceneHost, str, tuple[str, str, str, int], OfficialEpisodeSpec, str, int, Path, Mapping[str, Any]],
        tuple[tuple[str, str, str, int], dict[str, Any], Path],
    ]
    record_failure: Callable[..., None]
    flush_summary_locked: Callable[[], dict[str, Any]]


def _copy_scratch_traces_and_cleanup(scratch_dir: Path, persist_dir: Path) -> None:
    """将 `/dev/shm` 临时会话目录中的轻量轨迹 JSONL 原子保留到结果盘，全部成功后再清理重型帧缓存。"""
    all_copied = True
    try:
        if scratch_dir.is_dir():
            for trace_file in scratch_dir.glob("*.jsonl"):
                if trace_file.is_file():
                    persist_dir.mkdir(parents=True, exist_ok=True)
                    dst = persist_dir / trace_file.name
                    tmp_dst = persist_dir / f".{trace_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                    try:
                        shutil.copy2(trace_file, tmp_dst)
                        os.replace(tmp_dst, dst)
                    except OSError:
                        all_copied = False
                        try:
                            if tmp_dst.exists():
                                tmp_dst.unlink()
                        except OSError:
                            pass
                        break
    except OSError:
        all_copied = False
    if all_copied:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _prepare_official_benchmark_arm_locked(
    *,
    arm_id: str,
    episodes: Sequence[OfficialEpisodeSpec],
    scene_dataset_config: str | Path,
    out_root: Path,
    chat_client: Any,
    bench: str,
    scene_root: str | Path | None,
    vision_client: Any,
    vision_endpoint: str,
    vision_enhance_overlay: bool,
    vision_score_threshold: float,
    vision_fuse_threshold: float,
    max_workers: int,
    stop_radius_m: float,
    memory_carryover: bool,
    goat_object_category_pool: bool,
    stop_advances_subtask: bool,
    pre_stop_sensor_gate: bool,
    max_pre_stop_rejects: int,
    reset_occupancy_per_subtask: bool,
    parity_profile: str | None,
    max_context_tokens: int,
    soft_compaction_tokens: int,
    max_active_images: int | None,
    max_payload_bytes: int | None,
    image_offload_batch: int,
    image_compress_max_bytes: int | None,
    image_jpeg_quality: int,
    enable_vlm_region_summary: bool,
    mem_backend: str,
    ing_views: str,
    resolved_surround_mode: str,
    strict_ingest_parity: bool,
    eff_max_turns: int,
    map_feed_mode: str,
    enable_pixel_goal: bool,
    approach_profile: str,
    turn_angle_deg: float,
    gpu_device_id: int,
    seed: int,
    resume: bool,
    episodes_manifest: str | Path | None,
    vision_timeout_s: float = 30.0,
    session_scratch_root: str | Path | None = None,
    session_id_prefix: str = "",
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None,
    runner_factory_override: Callable[..., Any] | None = None,
) -> _PreparedOfficialArm:
    """在目录级排他锁保护下完成单臂签名认领、断点恢复与场景待跑分组。"""
    from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner

    eff_vision_timeout = float(vision_timeout_s)
    if not math.isfinite(eff_vision_timeout) or eff_vision_timeout <= 0.0:
        raise ValueError(f"vision_timeout_s must be finite and positive, got {vision_timeout_s!r}")
    scratch_root_path = Path(session_scratch_root) if session_scratch_root is not None and str(session_scratch_root).strip() else None

    arm_signature = {
        "benchmark": bench,
        "memory_backend": mem_backend,
        "ingest_views": ing_views,
        "surround_mode": resolved_surround_mode,
    }
    # 先写入临时文件并 fsync 再通过 os.link 原子认领实验臂身份锁，消除空文件竞态读取窗口
    claim_path = out_root / ".arm_claim.json"
    claim_payload = json.dumps({"arm_signature": arm_signature}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tmp_claim_path = out_root / f".arm_claim.{os.getpid()}.{threading.get_ident()}.tmp"
    created_claim = False
    tmp_fd = os.open(tmp_claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        try:
            os.write(tmp_fd, claim_payload)
            os.fsync(tmp_fd)
        finally:
            os.close(tmp_fd)
        try:
            os.link(tmp_claim_path, claim_path)
            created_claim = True
        except FileExistsError:
            try:
                existing_claim = json.loads(claim_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Corrupted arm claim in {out_root}: {claim_path}") from exc
            if not isinstance(existing_claim, Mapping) or not isinstance(existing_claim.get("arm_signature"), Mapping):
                raise ValueError(f"Malformed arm claim in {out_root}: {claim_path}")
            if dict(existing_claim["arm_signature"]) != arm_signature:
                raise ValueError(
                    f"Refusing cross-arm overwrite in {out_root}: "
                    f"existing={dict(existing_claim['arm_signature'])} current={arm_signature}"
                )
    finally:
        tmp_claim_path.unlink(missing_ok=True)

    try:
        for check_name in ("summary.json", "manifest.json"):
            check_path = out_root / check_name
            if not check_path.is_file():
                continue
            try:
                existing_doc = json.loads(check_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Corrupted {check_name} in {out_root}; refusing overwrite") from exc
            if not isinstance(existing_doc, Mapping):
                raise ValueError(f"Invalid {check_name} structure in {out_root}; refusing overwrite")
            existing_arm = existing_doc.get("arm_signature")
            if isinstance(existing_arm, Mapping):
                if any(
                    existing_arm.get(k) is not None and existing_arm.get(k) != v
                    for k, v in arm_signature.items()
                ):
                    raise ValueError(
                        f"Refusing cross-arm overwrite in {out_root}: "
                        f"existing={dict(existing_arm)} current={arm_signature}"
                    )
            elif check_name == "summary.json":
                prev_fields = {
                    k: existing_doc.get(k)
                    for k in ("benchmark", "memory_backend", "ingest_views", "surround_mode")
                    if existing_doc.get(k) is not None
                }
                if any(prev_fields.get(k) != arm_signature[k] for k in prev_fields):
                    raise ValueError(
                        f"Refusing cross-arm overwrite in {out_root}: "
                        f"existing={prev_fields} current={arm_signature}"
                    )
    except Exception:
        if created_claim:
            claim_path.unlink(missing_ok=True)
        raise
    profile = BENCHMARK_PROFILES[parity_profile or _DEFAULT_PARITY_PROFILE[bench]]
    if not episodes:
        atomic_write_json(
            out_root / "manifest.json",
            {
                "arm_signature": arm_signature,
                "planned_subtasks": [],
                "official_profile_name": profile.name,
                "official_success_distance_m": profile.success_distance_m,
            },
        )
        empty = summarize_official_benchmark_records(
            [], benchmark=bench, total_target_episodes=0, parity_profile=profile.name,
        )
        empty["arm_signature"] = arm_signature
        empty["memory_backend"] = mem_backend
        empty["ingest_views"] = ing_views
        empty["surround_mode"] = resolved_surround_mode
        empty["academic_protocol"] = build_academic_protocol(
            [],
            run_configs=[{
                "strict_ingest_parity": strict_ingest_parity,
                "ingest_views": ing_views,
                "surround_mode": resolved_surround_mode,
            }],
            executor_mode=EXECUTOR_MODE,
        )
        empty["max_subtask_turns"] = eff_max_turns
        atomic_write_json(out_root / "summary.json", empty)
        return empty

    workers_req = max(1, int(max_workers))
    if workers_req > 1 and not hasattr(chat_client, "clone_for_session"):
        raise TypeError(
            "run_official_benchmark with max_workers > 1 requires chat_client.clone_for_session()"
        )

    resolved_vision_endpoint = str(vision_endpoint or "").strip()
    if not resolved_vision_endpoint and vision_client is not None:
        resolved_vision_endpoint = str(getattr(vision_client, "endpoint", "") or "").strip()

    # 避免将凭据和瞬态连接状态写入运行收据。
    client_config = getattr(chat_client, "config", None)
    configs = ([client_config] if client_config else []) + list(getattr(chat_client, "fallback_configs", ()))
    chat_settings = [
        cfg.to_safe_dict() if hasattr(cfg, "to_safe_dict") else
        {key: getattr(cfg, key, None) for key in ("model", "provider", "temperature", "max_tokens")}
        for cfg in configs
    ]
    scene_cfg_path = Path(scene_dataset_config)
    config_digest = hashlib.sha256(scene_cfg_path.read_bytes()).hexdigest() if scene_cfg_path.is_file() else None
    privileges = {
        "localization": "simulator_exact_pose",
        "step_goal": "full_navmesh_shortest_path_follower",
        "traverse_stairs": "full_navmesh_landing_search",
        "dual_gate_euclidean_reference": "object_center",
    }

    def _expected_run_config(ep: OfficialEpisodeSpec, eff_ep_id: str, ep_sha: str) -> dict[str, Any]:
        seed_material = json.dumps([int(seed), bench, ep.scene_id, eff_ep_id]).encode()
        effective_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:4], "big")
        return {
            "benchmark": bench,
            "ablation_protocol_version": 3,
            "executor_mode": EXECUTOR_MODE,
            "evaluator_protocol": "profile_event_ledger",
            "parity_profile": {**asdict(profile), "column": profile.column, "comparator": profile.comparator},
            "episode_sha256": ep_sha,
            "scene_dataset_config": str(scene_cfg_path.resolve()),
            "scene_config_sha256": config_digest,
            "scene_root": str(Path(scene_root).resolve()) if scene_root else None,
            "episode_seed": effective_seed,
            "seed": seed,
            "chat_client": type(chat_client).__qualname__,
            "chat_configs": chat_settings,
            "model": getattr(chat_client, "model", None),
            "circuit_open_s": getattr(chat_client, "circuit_open_s", None),
            "vision_endpoint_sha256": hashlib.sha256(resolved_vision_endpoint.encode()).hexdigest(),
            "vision_client": type(vision_client).__qualname__ if vision_client else None,
            "vision_enhance_overlay": vision_enhance_overlay,
            "vision_score_threshold": vision_score_threshold,
            "vision_fuse_threshold": vision_fuse_threshold,
            "max_context_tokens": max_context_tokens,
            "soft_compaction_tokens": soft_compaction_tokens,
            "max_active_images": max_active_images,
            "max_payload_bytes": max_payload_bytes,
            "image_offload_batch": image_offload_batch,
            "image_compress_max_bytes": image_compress_max_bytes,
            "image_jpeg_quality": image_jpeg_quality,
            "enable_vlm_region_summary": enable_vlm_region_summary,
            "executor_privileges": privileges,
            "approach_profile": approach_profile,
            "stop_radius_m": stop_radius_m,
            "memory_carryover": memory_carryover,
            "goat_object_category_pool": ep.goat_object_category_pool,
            "stop_advances_subtask": stop_advances_subtask,
            "pre_stop_sensor_gate": bool(pre_stop_sensor_gate),
            "max_pre_stop_rejects": max(0, int(max_pre_stop_rejects)),
            "reset_occupancy_per_subtask": reset_occupancy_per_subtask,
            "memory_backend": mem_backend,
            "ingest_views": ing_views,
            "surround_mode": resolved_surround_mode,
            "strict_ingest_parity": bool(strict_ingest_parity),
            "strict_ablation_telemetry": bool(runner_factory_override is None or ing_views == "surround4"),
            "max_subtask_turns": eff_max_turns,
            "map_feed_mode": map_feed_mode,
            "enable_pixel_goal": enable_pixel_goal,
            "turn_angle_deg": turn_angle_deg,
            "gpu_device_id": gpu_device_id,
            "subtasks_count": len(ep.subtasks),
            "subtask_ids": [st.subtask_id for st in ep.subtasks],
        }

    # 为同 scene_id 或同 (scene_code, episode_id) 生成确定性去重后缀，彻底防止磁盘互相覆盖
    seen_ep_keys: set[tuple[str, str]] = set()
    seen_scene_code_keys: set[tuple[str, str]] = set()
    seen_art_paths: set[Path] = set()
    ep_slots: list[tuple[OfficialEpisodeSpec, str, Path, int, dict[str, Any]]] = []
    for ep in episodes:
        base_art = _episode_artifact_path(out_root, ep)
        occ = 1
        eff_ep_id = ep.episode_id
        art_path = base_art
        sc_key = ep.scene_code or Path(ep.scene_id).stem
        while (
            (ep.scene_id, eff_ep_id) in seen_ep_keys
            or (sc_key, eff_ep_id) in seen_scene_code_keys
            or art_path in seen_art_paths
        ):
            occ += 1
            eff_ep_id = f"{ep.episode_id}__dup{occ}"
            art_path = base_art.with_name(f"{base_art.stem}__dup{occ}{base_art.suffix}")
        seen_ep_keys.add((ep.scene_id, eff_ep_id))
        seen_scene_code_keys.add((sc_key, eff_ep_id))
        seen_art_paths.add(art_path)
        ep_sha = _episode_sha256(ep)
        slot_cfg = _expected_run_config(ep, eff_ep_id, ep_sha)
        cfg_bytes = json.dumps(slot_cfg, sort_keys=True, separators=(",", ":")).encode()
        slot_cfg["fingerprint_sha256"] = hashlib.sha256(cfg_bytes).hexdigest()
        ep_slots.append((ep, eff_ep_id, art_path, occ, slot_cfg))

    manifest = [
        {
            "slot_index": slot_idx,
            "benchmark": bench,
            "scene_id": ep.scene_id,
            "scene_code": ep.scene_code,
            "episode_id": eff_ep_id,
            "subtask_id": st.subtask_id,
            "report_path": str(art_path.relative_to(out_root)),
            "episode_sha256": slot_cfg["episode_sha256"],
            "run_config_sha256": slot_cfg["fingerprint_sha256"],
            "official_profile_name": profile.name,
            "official_success_distance_m": profile.success_distance_m,
            **({"source_episode_id": ep.episode_id, "occurrence_index": occ} if occ > 1 else {}),
        }
        for slot_idx, (ep, eff_ep_id, art_path, occ, slot_cfg) in enumerate(ep_slots)
        for st in ep.subtasks
    ]
    atomic_write_json(
        out_root / "manifest.json",
        {
            "arm_signature": arm_signature,
            "planned_subtasks": manifest,
            "official_profile_name": profile.name,
            "official_success_distance_m": profile.success_distance_m,
        },
    )

    records_by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    grouped_pending: dict[
        str, list[tuple[tuple[str, str, str, int], OfficialEpisodeSpec, str, int, Path, dict[str, Any]]]
    ] = {}
    summary_lock = threading.Lock()

    def _ep_key(ep_obj: OfficialEpisodeSpec, eff_ep_id: str, occ_idx: int) -> tuple[str, str, str, int]:
        return (ep_obj.scene_id, ep_obj.scene_code, eff_ep_id, occ_idx)

    ordered_keys = [_ep_key(ep, eff_ep_id, occ) for ep, eff_ep_id, _, occ, _ in ep_slots]

    def _resume_matches(
        existing: Mapping[str, Any], ep: OfficialEpisodeSpec, exp_cfg: Mapping[str, Any], eff_ep_id: str
    ) -> bool:
        if existing.get("status") != "ok":
            return False
        if existing.get("scene_id") != ep.scene_id or str(existing.get("episode_id")) != str(eff_ep_id):
            return False
        rc = existing.get("run_config")
        if not isinstance(rc, Mapping):
            return False
        # 用规范 JSON 序列化对比，防止 Python 中 True == 1 放过配置类型篡改
        if json.dumps(dict(rc), sort_keys=True, separators=(",", ":")) != json.dumps(
            dict(exp_cfg), sort_keys=True, separators=(",", ":")
        ):
            return False
        # 严格校验回执实际 subtasks 数量、唯一性与 ID 集合，防止缺失或重复子任务缩减分母后被续跑复用
        existing_subtasks = existing.get("subtasks")
        if not isinstance(existing_subtasks, list) or len(existing_subtasks) != len(ep.subtasks):
            return False
        if not all(isinstance(row, Mapping) for row in existing_subtasks):
            return False
        actual_sub_ids = [str(row.get("subtask_id") or "").strip() for row in existing_subtasks]
        expected_sub_ids = [str(st.subtask_id).strip() for st in ep.subtasks]
        if (
            not all(actual_sub_ids)
            or len(set(actual_sub_ids)) != len(actual_sub_ids)
            or set(actual_sub_ids) != set(expected_sub_ids)
        ):
            return False
        if detect_ingest_parity_violation(existing, run_config=exp_cfg) is not None:
            return False
        return True

    def _record_failure(
        ep: OfficialEpisodeSpec,
        eff_ep_id: str,
        occ: int,
        art_path: Path,
        run_config: Mapping[str, Any],
        reason: str,
        resolved_scene: str = "",
        subtask_errors: Mapping[str, str] | None = None,
        observed_views: Sequence[str] = (),
        missing_views: Sequence[str] = (),
        incomplete_frames: int = 0,
    ) -> None:
        dup_meta: dict[str, Any] = (
            {"source_episode_id": ep.episode_id, "occurrence_index": occ}
            if (occ > 1 or eff_ep_id != ep.episode_id)
            else {}
        )
        failure_subtasks = [
            {
                "subtask_id": st.subtask_id,
                "scene_id": ep.scene_id,
                "scene_code": ep.scene_code,
                "episode_id": eff_ep_id,
                "valid_gt": not bool(_goal_input_error(st.goals)),
                "termination_reason": (subtask_errors or {}).get(st.subtask_id, reason),
            }
            for st in ep.subtasks
        ]
        record = {
            "status": "crashed", "executor_mode": EXECUTOR_MODE, "error": reason, "benchmark": ep.benchmark,
            "official_profile_name": run_config["parity_profile"]["name"],
            "official_success_distance_m": run_config["parity_profile"]["success_distance_m"],
            "academic_protocol": build_academic_protocol(
                failure_subtasks,
                run_configs=[run_config],
                episode_runs=[{
                    "scene_id": ep.scene_id, "scene_code": ep.scene_code,
                    "episode_id": eff_ep_id, "subtasks": failure_subtasks, "run_config": run_config,
                }],
                executor_mode=EXECUTOR_MODE,
            ),
            "episode_id": eff_ep_id, **dup_meta, "scene_id": ep.scene_id, "scene_code": ep.scene_code,
            "scene_split": classify_scene_split(ep.scene_id), "resolved_scene_path": resolved_scene,
            "run_config": run_config, "subtasks_count": len(ep.subtasks),
            "episode_all_subtasks_sr_0_25m": 0.0, "episode_all_subtasks_sr_1_0m": 0.0,
            "observed_ingest_view_names": sorted(str(v) for v in observed_views),
            "missing_ingest_view_names": sorted(str(v) for v in missing_views),
            "incomplete_surround_frames": int(incomplete_frames),
            "subtasks": failure_subtasks,
        }
        art_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(art_path, record)
        records_by_key[_ep_key(ep, eff_ep_id, occ)] = record

    for ep, eff_ep_id, art_path, occ, exp_cfg in ep_slots:
        key = _ep_key(ep, eff_ep_id, occ)
        if resume and art_path.is_file():
            try:
                existing = json.loads(art_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and _resume_matches(existing, ep, exp_cfg, eff_ep_id):
                    records_by_key[key] = existing
                    continue
            except (OSError, ValueError):
                pass
        errors = {st.subtask_id: st.input_error for st in ep.subtasks if st.input_error}
        invalid_start = ep.start_position_hab is None or ep.start_rotation_xyzw is None
        if invalid_start or errors:
            reason = "invalid_episode_start" if invalid_start else "invalid_subtask_input"
            _record_failure(ep, eff_ep_id, occ, art_path, exp_cfg, reason, subtask_errors=errors)
            continue
        try:
            resolved_scene = resolve_scene_path(
                ep.scene_id, scene_dataset_config=scene_dataset_config, scene_root=scene_root,
            )
        except OSError as exc:
            _record_failure(ep, eff_ep_id, occ, art_path, exp_cfg, f"scene_resolution_failed: {exc}")
            continue
        grouped_pending.setdefault(resolved_scene, []).append((key, ep, eff_ep_id, occ, art_path, exp_cfg))

    def _flush_summary_locked() -> dict[str, Any]:
        ordered = [records_by_key[k] for k in ordered_keys if k in records_by_key]
        summary = summarize_official_benchmark_records(
            ordered,
            benchmark=bench,
            total_target_episodes=len(episodes),
            parity_profile=profile.name,
        )
        summary["subtasks_planned"] = len(manifest)
        summary["executor_privileges"] = privileges
        summary["stop_advances_subtask"] = stop_advances_subtask
        summary["pre_stop_sensor_gate"] = bool(pre_stop_sensor_gate)
        summary["max_pre_stop_rejects"] = max(0, int(max_pre_stop_rejects))
        summary["reset_occupancy_per_subtask"] = reset_occupancy_per_subtask
        summary["arm_signature"] = arm_signature
        summary["memory_backend"] = mem_backend
        summary["ingest_views"] = ing_views
        summary["surround_mode"] = resolved_surround_mode
        summary["strict_ingest_parity"] = bool(strict_ingest_parity)
        summary["max_subtask_turns"] = eff_max_turns
        summary["episodes_manifest"] = (str(episodes_manifest) if episodes_manifest else None)
        summary["goat_object_category_pool"] = all(ep.goat_object_category_pool for ep in episodes) if episodes else False
        summary["turn_angle_deg"] = round(float(turn_angle_deg), 3)
        atomic_write_json(out_root / "summary.json", summary)
        return summary

    with summary_lock:
        _flush_summary_locked()

    scene_cfg_str = str(scene_dataset_config)

    def _make_runner_for_scene(
        resolved_scene: str,
        *,
        sess_client: Any,
        sess_dir: Path,
        worker_vision: Any,
        ep_seed: int,
    ) -> Any:
        kwargs = {
            "scene_dataset_config": scene_cfg_str,
            "scene_id": resolved_scene,
            "chat_client": sess_client,
            "output_dir": sess_dir,
            "stop_radius_m": float(stop_radius_m),
            "memory_carryover": bool(memory_carryover),
            "stop_advances_subtask": stop_advances_subtask,
            "pre_stop_sensor_gate": bool(pre_stop_sensor_gate),
            "max_pre_stop_rejects": max(0, int(max_pre_stop_rejects)),
            "reset_occupancy_per_subtask": reset_occupancy_per_subtask,
            "vision_client": worker_vision,
            "vision_enhance_overlay": bool(vision_enhance_overlay),
            "vision_score_threshold": float(vision_score_threshold),
            "vision_fuse_threshold": float(vision_fuse_threshold),
            "max_context_tokens": int(max_context_tokens),
            "soft_compaction_tokens": int(soft_compaction_tokens),
            "max_active_images": max_active_images,
            "max_payload_bytes": max_payload_bytes,
            "image_offload_batch": int(image_offload_batch),
            "image_compress_max_bytes": image_compress_max_bytes,
            "image_jpeg_quality": int(image_jpeg_quality),
            "enable_vlm_region_summary": bool(enable_vlm_region_summary),
            "memory_backend": mem_backend,
            "ingest_views": ing_views,
            "surround_mode": resolved_surround_mode,
            "strict_ingest_parity": bool(strict_ingest_parity),
            "map_feed_mode": str(map_feed_mode),
            "enable_pixel_goal": bool(enable_pixel_goal),
            "approach_profile": str(approach_profile),
            "turn_angle_deg": float(turn_angle_deg),
            "gpu_device_id": int(gpu_device_id),
            "seed": int(ep_seed),
        }
        if runner_factory_override is not None:
            return runner_factory_override(**kwargs)
        return HabitatAgentRunner(**kwargs)

    def _make_sim_factory(resolved_scene: str) -> Callable[[], Any]:
        if sim_factory_override is not None:
            return sim_factory_override(resolved_scene)
        probe_runner = _make_runner_for_scene(
            resolved_scene,
            sess_client=chat_client,
            sess_dir=out_root / "sessions" / "_probe",
            worker_vision=None,
            ep_seed=int(seed),
        )
        return probe_runner._create_sim

    def _run_episode_on_host(
        host: SharedHabitatSceneHost,
        resolved_scene: str,
        key: tuple[str, str, str, int],
        ep: OfficialEpisodeSpec,
        eff_ep_id: str,
        occ: int,
        art_path: Path,
        exp_cfg: Mapping[str, Any],
    ) -> tuple[tuple[str, str, str, int], dict[str, Any], Path]:
        t0 = time.perf_counter()
        # 对完整相对报告路径追加短哈希后缀，彻底避免跨目录同分隔符的会话目录与 session_id 碰撞
        rel_art = art_path.relative_to(out_root).as_posix()
        rel_tag = hashlib.sha256(rel_art.encode("utf-8")).hexdigest()[:8]
        safe_scene = art_path.parent.name
        safe_ep = art_path.stem
        sess_key = f"{safe_scene}__{safe_ep}__{rel_tag}"
        host_session_id = f"{session_id_prefix}__{sess_key}" if session_id_prefix else sess_key
        persist_sess_dir = out_root / "sessions" / sess_key
        use_scratch = scratch_root_path is not None
        if use_scratch:
            arm_tag = session_id_prefix or hashlib.sha256(str(out_root.resolve()).encode("utf-8")).hexdigest()[:8]
            scratch_root_path.mkdir(parents=True, exist_ok=True)
            sess_dir = Path(
                tempfile.mkdtemp(
                    prefix=f"p{os.getpid()}_{arm_tag}_{sess_key}_",
                    dir=str(scratch_root_path),
                )
            )
        else:
            sess_dir = persist_sess_dir
            sess_dir.mkdir(parents=True, exist_ok=True)
        try:
            sess_client = (
                chat_client.clone_for_session()
                if hasattr(chat_client, "clone_for_session")
                else chat_client
            )
            worker_vision = (
                VisionToolClient(resolved_vision_endpoint, timeout_s=eff_vision_timeout)
                if resolved_vision_endpoint
                else vision_client
            )
            ep_seed = exp_cfg["episode_seed"]
            runner = _make_runner_for_scene(
                resolved_scene,
                sess_client=sess_client,
                sess_dir=sess_dir,
                worker_vision=worker_vision,
                ep_seed=ep_seed,
            )
            subtasks = _build_episode_subtask_specs(ep, max_steps=eff_max_turns)
            priv_gt = official_subtask_to_private_gt(ep.subtasks)
            private_ref_poses = {
                st.subtask_id: (
                    st.image_goal_pos_hab,
                    st.image_goal_rot_xyzw,
                    st.image_goal_hfov_deg,
                )
                for st in ep.subtasks
                if st.goal_type == "image"
                and st.image_goal_pos_hab is not None
                and st.image_goal_rot_xyzw is not None
            }
            rep = runner.run_sequential_episode(
                subtasks,
                start_hab=ep.start_position_hab,
                start_rot_xyzw=ep.start_rotation_xyzw,
                private_gt_override=priv_gt,
                **(
                    {"private_ref_poses_by_subtask_id": private_ref_poses}
                    if private_ref_poses
                    else {}
                ),
                shared_scene_host=host,
                session_id=host_session_id,
                eval_mode_label=f"official_{bench}",
            )
            record = _enrich_episode_record(
                ep,
                rep,
                resolved_scene=resolved_scene,
                run_config=exp_cfg,
                effective_episode_id=eff_ep_id,
                occurrence_index=occ,
            )
            record["wall_s"] = round(float(record.get("wall_s") or (time.perf_counter() - t0)), 3)
            return key, record, art_path
        finally:
            if use_scratch:
                _copy_scratch_traces_and_cleanup(sess_dir, persist_sess_dir)

    return _PreparedOfficialArm(
        arm_id=arm_id,
        out_root=out_root,
        scene_dataset_config=Path(scene_dataset_config).resolve(),
        resolved_surround_mode=resolved_surround_mode,
        ing_views=ing_views,
        turn_angle_deg=float(turn_angle_deg),
        gpu_device_id=int(gpu_device_id),
        summary_lock=summary_lock,
        records_by_key=records_by_key,
        grouped_pending=grouped_pending,
        make_sim_factory=_make_sim_factory,
        run_episode_on_host=_run_episode_on_host,
        record_failure=_record_failure,
        flush_summary_locked=_flush_summary_locked,
    )


def _run_official_benchmark_locked(
    *,
    episodes: Sequence[OfficialEpisodeSpec],
    scene_dataset_config: str | Path,
    out_root: Path,
    chat_client: Any,
    bench: str,
    scene_root: str | Path | None,
    vision_client: Any,
    vision_endpoint: str,
    vision_enhance_overlay: bool,
    vision_score_threshold: float,
    vision_fuse_threshold: float,
    max_workers: int,
    stop_radius_m: float,
    memory_carryover: bool,
    goat_object_category_pool: bool,
    stop_advances_subtask: bool,
    pre_stop_sensor_gate: bool,
    max_pre_stop_rejects: int,
    reset_occupancy_per_subtask: bool,
    parity_profile: str | None,
    max_context_tokens: int,
    soft_compaction_tokens: int,
    max_active_images: int | None,
    max_payload_bytes: int | None,
    image_offload_batch: int,
    image_compress_max_bytes: int | None,
    image_jpeg_quality: int,
    enable_vlm_region_summary: bool,
    mem_backend: str,
    ing_views: str,
    resolved_surround_mode: str,
    strict_ingest_parity: bool,
    eff_max_turns: int,
    map_feed_mode: str,
    enable_pixel_goal: bool,
    approach_profile: str,
    turn_angle_deg: float,
    gpu_device_id: int,
    seed: int,
    resume: bool,
    episodes_manifest: str | Path | None,
    vision_timeout_s: float = 30.0,
    session_scratch_root: str | Path | None = None,
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None,
    runner_factory_override: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """在目录级排他锁保护下执行单臂签名认领、并发场景评测与汇总写入。"""
    workers_req = max(1, int(max_workers))
    arm = _prepare_official_benchmark_arm_locked(
        arm_id=out_root.name or "arm",
        episodes=episodes,
        scene_dataset_config=scene_dataset_config,
        out_root=out_root,
        chat_client=chat_client,
        bench=bench,
        scene_root=scene_root,
        vision_client=vision_client,
        vision_endpoint=vision_endpoint,
        vision_enhance_overlay=vision_enhance_overlay,
        vision_score_threshold=vision_score_threshold,
        vision_fuse_threshold=vision_fuse_threshold,
        max_workers=workers_req,
        stop_radius_m=stop_radius_m,
        memory_carryover=memory_carryover,
        goat_object_category_pool=goat_object_category_pool,
        stop_advances_subtask=stop_advances_subtask,
        pre_stop_sensor_gate=pre_stop_sensor_gate,
        max_pre_stop_rejects=max_pre_stop_rejects,
        reset_occupancy_per_subtask=reset_occupancy_per_subtask,
        parity_profile=parity_profile,
        max_context_tokens=max_context_tokens,
        soft_compaction_tokens=soft_compaction_tokens,
        max_active_images=max_active_images,
        max_payload_bytes=max_payload_bytes,
        image_offload_batch=image_offload_batch,
        image_compress_max_bytes=image_compress_max_bytes,
        image_jpeg_quality=image_jpeg_quality,
        enable_vlm_region_summary=enable_vlm_region_summary,
        mem_backend=mem_backend,
        ing_views=ing_views,
        resolved_surround_mode=resolved_surround_mode,
        strict_ingest_parity=strict_ingest_parity,
        eff_max_turns=eff_max_turns,
        map_feed_mode=map_feed_mode,
        enable_pixel_goal=enable_pixel_goal,
        approach_profile=approach_profile,
        turn_angle_deg=turn_angle_deg,
        gpu_device_id=gpu_device_id,
        seed=seed,
        resume=resume,
        episodes_manifest=episodes_manifest,
        vision_timeout_s=vision_timeout_s,
        session_scratch_root=session_scratch_root,
        session_id_prefix="",
        sim_factory_override=sim_factory_override,
        runner_factory_override=runner_factory_override,
    )

    for resolved_scene, scene_items in arm.grouped_pending.items():
        try:
            sim_factory = arm.make_sim_factory(resolved_scene)
            host = SharedHabitatSceneHost(
                sim_factory=sim_factory,
                target_categories=(),
                precompute_gt=False,
            )
        except Exception as exc:
            with arm.summary_lock:
                for key, ep, eff_ep_id, occ, art_path, exp_cfg in scene_items:
                    arm.record_failure(
                        ep, eff_ep_id, occ, art_path, exp_cfg,
                        f"scene_initialization_failed: {exc}", resolved_scene,
                    )
                arm.flush_summary_locked()
            continue

        with host:
            workers = max(1, min(workers_req, len(scene_items)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_to_meta = {
                    pool.submit(
                        arm.run_episode_on_host,
                        host,
                        resolved_scene,
                        key,
                        ep,
                        eff_ep_id,
                        occ,
                        art_path,
                        exp_cfg,
                    ): (key, ep, eff_ep_id, occ, art_path, exp_cfg)
                    for key, ep, eff_ep_id, occ, art_path, exp_cfg in scene_items
                }
                for fut in as_completed(fut_to_meta):
                    key, ep, eff_ep_id, occ, art_path, exp_cfg = fut_to_meta[fut]
                    try:
                        out_key, record, out_art = fut.result()
                    except Exception as exc:
                        ov = exc.observed_views if isinstance(exc, StrictIngestParityError) else ()
                        mv = exc.missing_views if isinstance(exc, StrictIngestParityError) else ()
                        inc = exc.incomplete_frames if isinstance(exc, StrictIngestParityError) else 0
                        with arm.summary_lock:
                            arm.record_failure(
                                ep, eff_ep_id, occ, art_path, exp_cfg,
                                f"{type(exc).__name__}: {exc}", resolved_scene,
                                observed_views=ov,
                                missing_views=mv,
                                incomplete_frames=inc,
                            )
                            arm.flush_summary_locked()
                        continue
                    with arm.summary_lock:
                        out_art.parent.mkdir(parents=True, exist_ok=True)
                        atomic_write_json(out_art, record)
                        arm.records_by_key[out_key] = record
                        arm.flush_summary_locked()

    with arm.summary_lock:
        return arm.flush_summary_locked()


__all__ = [
    "OFFICIAL_BENCHMARKS",
    "OfficialEpisodeSpec",
    "OfficialGoalObject",
    "OfficialSubtaskGoal",
    "evaluate_official_viewpoints_geodesic",
    "export_episodes_manifest",
    "load_official_episodes",
    "normalize_benchmark_name",
    "official_subtask_to_private_gt",
    "resolve_scene_path",
    "run_official_benchmark",
    "sample_stratified_episodes",
    "select_episodes_from_manifest",
    "summarize_official_benchmark_records",
]
