"""官方基准（OVON / GOAT / SG3D）数据集规范、加载采样与几何评估数据结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence
from embodied_navigation.agent.tools.habitat_scorer import (
    BENCHMARK_PROFILES,
    DEFAULT_PARITY_PROFILES,
    extract_scene_code,
    is_official_viewpoint_reached,
)
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.planning.exploration.habitat import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
    hab_to_mem,
)


OFFICIAL_BENCHMARKS: tuple[str, ...] = ("objectnav_v2", "hm3d_ovon", "goat")


_DEFAULT_PARITY_PROFILE = DEFAULT_PARITY_PROFILES


_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


_STOP_GATE_MODES = ("advisory", "strict", "soft_confirm")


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


def normalize_stop_gate_mode(mode: str = "advisory") -> str:
    """兼容历史计划中的停止模式，统一采用纯提醒策略。"""
    if not isinstance(mode, str) or mode not in _STOP_GATE_MODES:
        raise ValueError(f"Unsupported stop_gate_mode {mode!r}; expected one of {_STOP_GATE_MODES}")
    return "advisory"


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


def goal_input_error(goals: Sequence[OfficialGoalObject]) -> str:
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
            input_error=goal_input_error(norm_goals),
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
        input_error = goal_input_error(norm_goals)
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


def episode_artifact_path(output_root: Path, ep: OfficialEpisodeSpec) -> Path:
    scene_dir = _sanitize_token(ep.scene_code or Path(ep.scene_id).stem, "scene")
    ep_name = _sanitize_token(ep.episode_id, "episode")
    return output_root / "episodes" / scene_dir / f"{ep_name}.json"


def episode_sha256(ep: OfficialEpisodeSpec) -> str:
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
                "episode_sha256": episode_sha256(ep),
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
        sha = episode_sha256(ep)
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


def build_episode_subtask_specs(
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


_build_episode_subtask_specs = build_episode_subtask_specs

_goal_input_error = goal_input_error

_episode_sha256 = episode_sha256

_episode_artifact_path = episode_artifact_path
