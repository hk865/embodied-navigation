"""Official HM3D-ObjectNav v2 / HM3D-OVON / GOAT-Bench .json.gz loader and 5-way parallel evaluator.

Loads official Habitat episode datasets with ground-truth ``goals_by_category`` and legal
``view_points`` ONLY for private scoring and spawn initialization. Ground truth is never
exposed to the online Agent, daemon, memory graph, or verifier tools.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from embodied_navigation.agent.adapters.habitat_scene_pool import SharedHabitatSceneHost
from embodied_navigation.agent.tools.habitat_scorer import (
    build_dual_radius_summary,
    classify_scene_split,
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

_DEFAULT_PARITY_PROFILE: dict[str, str] = {
    "objectnav_v2": "hm3d_objectnav_v2",
    "hm3d_ovon": "hm3d_ovon",
    "goat": "goat_bench_025m",
}

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def normalize_benchmark_name(benchmark: str | None) -> str:
    """Validate and normalize official benchmark identifier."""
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


def _vec3_float(raw: Any, fallback: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        vals = (float(raw[0]), float(raw[1]), float(raw[2]))
        if all(math.isfinite(v) for v in vals):
            return vals
    return fallback


def _quat_xyzw_float(
    raw: Any,
    fallback: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> tuple[float, float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        vals = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
        if all(math.isfinite(v) for v in vals) and sum(v * v for v in vals) > 1e-12:
            return vals
    return fallback


@dataclass(frozen=True)
class OfficialGoalObject:
    """Private ground-truth object instance and legal navigable viewpoints."""

    object_id: str
    category: str
    position_hab: tuple[float, float, float]
    view_points_hab: tuple[tuple[float, float, float], ...]
    lang_desc: str = ""
    image_id: str = ""
    image_goal_pos_hab: tuple[float, float, float] | None = None
    image_goal_rot_xyzw: tuple[float, float, float, float] | None = None
    image_goal_hfov_deg: float | None = None


@dataclass(frozen=True)
class OfficialSubtaskGoal:
    """One sequential navigation subtask within an official episode."""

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


@dataclass(frozen=True)
class OfficialEpisodeSpec:
    """Normalized official episode record across ObjectNav v2, HM3D-OVON, and GOAT-Bench."""

    benchmark: str
    episode_id: str
    scene_id: str
    scene_code: str
    scene_dataset_config: str
    start_position_hab: tuple[float, float, float]
    start_rotation_xyzw: tuple[float, float, float, float]
    subtasks: tuple[OfficialSubtaskGoal, ...]
    info: dict[str, Any] = field(default_factory=dict)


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
    """List non-hidden `.json.gz` (preferred) or `.json` files, skipping `._*` AppleDouble."""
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
    fallback_pos_hab: tuple[float, float, float],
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
                vec = _vec3_float(pos)
                if len(vec) == 3:
                    out.append(vec)
    return tuple(out) if out else (fallback_pos_hab,)


def _normalize_goal_entry(raw_goal: Mapping[str, Any], default_category: str) -> OfficialGoalObject:
    cat = str(
        raw_goal.get("object_category")
        or raw_goal.get("category")
        or default_category
    ).strip()
    pos_hab = _vec3_float(raw_goal.get("position"))
    vps_hab = _extract_view_points_hab(raw_goal, pos_hab)
    return OfficialGoalObject(
        object_id=str(raw_goal.get("object_id", "")),
        category=cat,
        position_hab=pos_hab,
        view_points_hab=vps_hab,
        lang_desc=str(raw_goal.get("lang_desc") or raw_goal.get("description") or "").strip(),
        image_id=str(raw_goal.get("image_id") or "").strip(),
    )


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
    if goal_type == "description" and lang_desc:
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

            # Official GOAT keys can be "scene_cat" or plain "cat"
            scene_prefix = f"{Path(scene_id).name}_"
            if raw_cat_key.startswith(scene_prefix):
                target_cat = raw_cat_key[len(scene_prefix):]
            else:
                target_cat = raw_cat_key

            cat_pool = _lookup_goals_for_category(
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
                target_obj_id = str(ref.get("object_id") or ref.get("goal_object_id") or "").strip()
                lang_desc = str(ref.get("lang_desc") or ref.get("description") or "").strip()
                image_id = str(ref.get("image_id") or "").strip()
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
                    if goal_type == "image" and len(item) >= 4 and item[3] is not None:
                        image_id = str(item[3]).strip()
            elif isinstance(ref, int) and not isinstance(ref, bool):
                target_obj_id = str(ref)
        elif isinstance(item, Mapping):
            target_cat = str(
                item.get("object_category")
                or item.get("goal_object_category")
                or item.get("category")
                or ""
            ).strip()
            goal_type = str(item.get("goal_type") or item.get("modality") or "object").strip().lower()
            target_obj_id = str(item.get("object_id") or item.get("goal_object_id") or "").strip()
            lang_desc = str(item.get("lang_desc") or item.get("description") or "").strip()
            image_id = str(item.get("image_id") or "").strip()
            custom_instr = str(item.get("instruction") or "").strip()
            geo_opt = item.get("geodesic_distance")
            if isinstance(item.get("goals"), list):
                task_goals_raw = _coerce_goal_collection(item.get("goals"))
            elif item.get("position") is not None or item.get("view_points") is not None:
                task_goals_raw = [item]
            cat_pool = _lookup_goals_for_category(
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
            cat_pool = []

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
        if not lang_desc:
            lang_desc = next((g.lang_desc for g in norm_goals if g.lang_desc), "")

        ig_pos: tuple[float, float, float] | None = None
        ig_rot: tuple[float, float, float, float] | None = None
        ig_hfov: float | None = None
        if goal_type == "image" and task_goals_raw:
            ig_idx: int | None = None
            if image_id:
                try:
                    ig_idx = int(image_id)
                except (TypeError, ValueError):
                    ig_idx = None
            for raw_g in task_goals_raw:
                ig_list = raw_g.get("image_goals")
                if isinstance(ig_list, list) and ig_list:
                    chosen = (
                        ig_list[ig_idx]
                        if (ig_idx is not None and 0 <= ig_idx < len(ig_list))
                        else ig_list[0]
                    )
                    if isinstance(chosen, Mapping):
                        if chosen.get("position") is not None:
                            ig_pos = _vec3_float(chosen.get("position"))
                        if chosen.get("rotation") is not None:
                            ig_rot = _quat_xyzw_float(chosen.get("rotation"))
                        if chosen.get("hfov") is not None:
                            try:
                                ig_hfov = float(chosen["hfov"])
                            except (TypeError, ValueError):
                                ig_hfov = None
                        break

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
) -> list[OfficialEpisodeSpec]:
    """Load and normalize official ObjectNav v2 / HM3D-OVON / GOAT episodes from `.json.gz`."""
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

        for raw_ep in raw_eps:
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

            if bench == "goat":
                subtasks = _parse_goat_subtasks(
                    raw_ep,
                    goals_by_category=goals_by_category,
                    stop_radius_m=float(stop_radius_m),
                    max_primitive_steps=int(max_primitive_steps),
                )
            else:
                subtasks = _parse_single_goal_subtasks(
                    raw_ep,
                    goals_by_category=goals_by_category,
                    stop_radius_m=float(stop_radius_m),
                    max_primitive_steps=int(max_primitive_steps),
                )

            ep_id = _resolve_episode_id(raw_ep, fallback=f"{scene_key}_{len(episodes_out)}")
            info_dict = dict(raw_ep.get("info") or {}) if isinstance(raw_ep.get("info"), Mapping) else {}
            spec = OfficialEpisodeSpec(
                benchmark=bench,
                episode_id=ep_id,
                scene_id=scene_id,
                scene_code=scene_code,
                scene_dataset_config=str(raw_ep.get("scene_dataset_config") or "").strip(),
                start_position_hab=_vec3_float(raw_ep.get("start_position")),
                start_rotation_xyzw=_quat_xyzw_float(raw_ep.get("start_rotation")),
                subtasks=subtasks,
                info=info_dict,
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
    """Resolve dataset relative ``scene_id`` against configurable scene roots."""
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


def official_subtask_to_private_gt(
    subtasks: Sequence[OfficialSubtaskGoal],
) -> dict[str, list[HabitatObjectGT]]:
    """Build private ``HabitatObjectGT`` map keyed by ``subtask_id`` and category."""
    out: dict[str, list[HabitatObjectGT]] = {}
    for st in subtasks:
        objs: list[HabitatObjectGT] = []
        for g in st.goals:
            c_mem = hab_to_mem(g.position_hab)
            objs.append(
                HabitatObjectGT(
                    object_id=g.object_id,
                    category=g.category or st.target_category,
                    center_hab=g.position_hab,
                    center_mem=c_mem,
                    viewpoints_hab=g.view_points_hab,
                    surface_points_mem=(c_mem,),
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
    """Compute exact shortest NavMesh geodesic distance to official legal ``view_points``."""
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
        "best_geodesic_m": (round(best_geo, 6) if math.isfinite(best_geo) else None),
        "reached": bool(reached),
        "radius_m": float(radius_m),
        "closest_goal_object_id": best_goal_id,
        "closest_viewpoint_hab": (list(best_vp) if best_vp is not None else None),
    }


def _episode_artifact_path(output_root: Path, ep: OfficialEpisodeSpec) -> Path:
    scene_dir = _sanitize_token(ep.scene_code or Path(ep.scene_id).stem, "scene")
    ep_name = _sanitize_token(ep.episode_id, "episode")
    return output_root / "episodes" / scene_dir / f"{ep_name}.json"


def _build_episode_subtask_specs(ep: OfficialEpisodeSpec) -> list[HabitatSubtaskSpec]:
    return [
        HabitatSubtaskSpec(
            subtask_id=st.subtask_id,
            target_category=st.target_category,
            instruction=st.instruction,
            stop_radius_m=st.stop_radius_m,
            max_primitive_steps=st.max_primitive_steps,
        )
        for st in ep.subtasks
    ]


def _extract_parity_rows(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("status") != "ok":
            continue
        scene_id = str(rec.get("scene_id") or "")
        for idx, sub in enumerate(rec.get("subtasks") or (), start=1):
            if not isinstance(sub, Mapping):
                continue
            rows.append(
                {
                    "scene_id": scene_id,
                    "episode_id": str(rec.get("episode_id") or ""),
                    "subtask_id": str(sub.get("subtask_id") or f"sub_{idx}"),
                    "target_category": str(sub.get("target_category") or ""),
                    "valid_gt": bool(sub.get("valid_gt", True)),
                    "stop_called": bool(sub.get("stop_called", False)),
                    "optimal_geodesic_m": sub.get("optimal_geodesic_m"),
                    "traveled_m": sub.get("traveled_m", 0.0),
                    "end_gt_geo_m": sub.get("end_gt_geo_m"),
                    "end_gt_euc_m": sub.get("end_gt_euc_m"),
                    "min_gt_geo_m": sub.get("min_gt_geo_m"),
                    "min_gt_euc_m": sub.get("min_gt_euc_m"),
                    "first_stop_sr": sub.get("first_stop_sr", 0.0),
                    "false_stops": sub.get("false_stops", 0),
                    "steps_used": sub.get("steps_used", 0),
                    "primitives_used": sub.get("primitives_used", 0),
                    "first_stop_gt_geo_m": sub.get("first_stop_gt_geo_m"),
                    "first_stop_gt_euc_m": sub.get("first_stop_gt_euc_m"),
                    "first_stop_traveled_m": sub.get("first_stop_traveled_m"),
                    "reached_by_radius": sub.get("reached_by_radius") or {},
                    "first_stop_reached_by_radius": sub.get("first_stop_reached_by_radius") or {},
                    "termination_reason": str(sub.get("termination_reason") or ""),
                }
            )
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


def _merge_crashed_into_column(
    col_stats: Mapping[str, Any],
    *,
    n_included: int,
    crashed_subtasks: int,
    n_transport_errors: int = 0,
) -> dict[str, Any]:
    """Fold crashed & transport_error subtasks as failures (0 hits, 0 SPL) into denominator."""
    hits = int(col_stats.get("sr_hits", 0) or 0)
    osr_hits = int(col_stats.get("osr_hits", 0) or 0)
    completed_spl = float(col_stats.get("spl", 0.0) or 0.0) * float(n_included)
    denom = int(n_included) + int(crashed_subtasks)
    if denom <= 0:
        return {}
    lo, hi = wilson_ci(hits, denom)
    non_transport_denom = max(0, denom - int(n_transport_errors))
    non_transport_sr = round(hits / non_transport_denom, 4) if non_transport_denom > 0 else 0.0
    return {
        "sr": round(hits / denom, 4),
        "completed_ok_sr": round(float(col_stats.get("sr", 0.0) or 0.0), 4),
        "non_transport_error_sr": non_transport_sr,
        "sr_hits": hits,
        "n_included_ok": int(n_included),
        "n_crashed_subtasks": int(crashed_subtasks),
        "n_transport_errors": int(n_transport_errors),
        "n_denominator": denom,
        "sr_wilson_ci95": [lo, hi],
        "osr": round(osr_hits / denom, 4),
        "osr_hits": osr_hits,
        "osr_exact": bool(col_stats.get("osr_exact", False)),
        "spl": round(completed_spl / denom, 4),
    }


def summarize_official_benchmark_records(
    records: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    total_target_episodes: int,
) -> dict[str, Any]:
    """Aggregate official benchmark records with parity metrics and split breakdown."""
    bench = normalize_benchmark_name(benchmark)
    parity_rows = _extract_parity_rows(records)
    completed_ok = sum(1 for r in records if r.get("status") == "ok")
    crashed = sum(1 for r in records if r.get("status") == "crashed")
    crashed_episode_subtasks = sum(
        max(1, int(r.get("subtasks_count", 1) or 1))
        for r in records
        if r.get("status") == "crashed"
    )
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
    # Note: habitat_scorer places valid-GT subtasks ending in transport_error/http_* inside n_crashed!
    # Adding both crashed episode subtasks AND dual.n_crashed ensures every transport_error subtask
    # stays strictly in the denominator as a failure rather than getting silently dropped.
    crashed_subtasks_total = crashed_episode_subtasks + int(overall_dual.get("n_crashed", 0) or 0)

    by_split: dict[str, Any] = {}
    for split_name in ("dev_5scenes", "unseen"):
        split_rows = [
            row
            for row in parity_rows
            if classify_scene_split(str(row.get("scene_id") or "")) == split_name
        ]
        split_crashed_ep_subs = sum(
            max(1, int(r.get("subtasks_count", 1) or 1))
            for r in records
            if r.get("status") == "crashed"
            and classify_scene_split(str(r.get("scene_id") or "")) == split_name
        )
        split_transport_errs = sum(
            1
            for r in split_rows
            if r.get("valid_gt", True) and _is_transport_error_reason(str(r.get("termination_reason") or ""))
        )
        if split_rows or split_crashed_ep_subs > 0:
            split_dual = (
                build_dual_radius_summary(
                    split_rows,
                    scene_id=str(split_rows[0].get("scene_id") or split_name),
                )
                if split_rows
                else {"n_total": 0, "n_included": 0, "n_crashed": 0, "columns": {}}
            )
            s_inc = int(split_dual.get("n_included", 0) or 0)
            s_crashed_total = split_crashed_ep_subs + int(split_dual.get("n_crashed", 0) or 0)
            s_cols = split_dual.get("columns", {})
            split_dual["n_crashed_subtasks"] = s_crashed_total
            split_dual["n_transport_errors"] = split_transport_errs
            split_dual["vp_geo_0_25m"] = _merge_crashed_into_column(
                s_cols.get("vp_geo_0_25m", {}),
                n_included=s_inc,
                crashed_subtasks=s_crashed_total,
                n_transport_errors=split_transport_errs,
            )
            split_dual["vp_geo_1_0m"] = _merge_crashed_into_column(
                s_cols.get("vp_geo_1_0m", {}),
                n_included=s_inc,
                crashed_subtasks=s_crashed_total,
                n_transport_errors=split_transport_errs,
            )
            by_split[split_name] = split_dual

    profile_key = _DEFAULT_PARITY_PROFILE[bench]
    headline_col = "vp_geo_0_25m" if bench == "goat" else "vp_geo_1_0m"
    cols = overall_dual.get("columns", {}) if isinstance(overall_dual, Mapping) else {}
    n_inc_total = int(overall_dual.get("n_included", 0) or 0)
    vp_025 = _merge_crashed_into_column(
        cols.get("vp_geo_0_25m", {}),
        n_included=n_inc_total,
        crashed_subtasks=crashed_subtasks_total,
        n_transport_errors=n_transport_errors,
    )
    vp_100 = _merge_crashed_into_column(
        cols.get("vp_geo_1_0m", {}),
        n_included=n_inc_total,
        crashed_subtasks=crashed_subtasks_total,
        n_transport_errors=n_transport_errors,
    )
    headline = vp_025 if headline_col == "vp_geo_0_25m" else vp_100

    # Episode-level all-subtask success; crashed episodes count as failure (0.0) in denominator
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

    return {
        "benchmark": bench,
        "parity_profile": profile_key,
        "episodes_total_requested": int(total_target_episodes),
        "episodes_recorded": n_ep_recorded,
        "episodes_completed_ok": int(completed_ok),
        "episodes_crashed": int(crashed),
        "n_transport_errors": int(n_transport_errors),
        "non_transport_error_sr": headline.get("non_transport_error_sr", 0.0),
        "headline_metrics": headline,
        "vp_geo_0_25m": vp_025,
        "vp_geo_1_0m": vp_100,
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
) -> dict[str, Any]:
    raw_subs = [dict(s) for s in (rep.get("subtasks") or ()) if isinstance(s, Mapping)]
    by_id: dict[str, dict[str, Any]] = {
        str(s.get("subtask_id") or ""): s for s in raw_subs if s.get("subtask_id")
    }
    enriched_subs: list[dict[str, Any]] = []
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
        par = sub_d.get("official_parity") if isinstance(sub_d.get("official_parity"), Mapping) else {}
        vp025_sr = float((par.get("vp_geo_0_25m") or par.get("goat_bench_025m") or {}).get("sr", 0.0))
        vp100_sr = float((par.get("vp_geo_1_0m") or par.get("hm3d_objectnav_v2") or {}).get("sr", 0.0))
        sr_025_flags.append(vp025_sr >= 0.5)
        sr_100_flags.append(vp100_sr >= 0.5)
        enriched_subs.append(sub_d)

    if not aligned:
        return {
            "status": "crashed",
            "benchmark": ep.benchmark,
            "episode_id": ep.episode_id,
            "scene_id": ep.scene_id,
            "scene_code": ep.scene_code,
            "scene_split": classify_scene_split(ep.scene_id),
            "resolved_scene_path": resolved_scene,
            "run_config": dict(run_config),
            "subtasks_count": len(ep.subtasks),
            "episode_all_subtasks_sr_0_25m": 0.0,
            "episode_all_subtasks_sr_1_0m": 0.0,
            "error": (
                f"incomplete_subtasks_mismatch: expected {len(ep.subtasks)}, got {len(raw_subs)}"
            ),
            "subtasks": enriched_subs,
        }

    return {
        "status": "ok",
        "benchmark": ep.benchmark,
        "episode_id": ep.episode_id,
        "scene_id": ep.scene_id,
        "scene_code": ep.scene_code,
        "scene_split": classify_scene_split(ep.scene_id),
        "resolved_scene_path": resolved_scene,
        "run_config": dict(run_config),
        "start_position_hab": list(ep.start_position_hab),
        "start_rotation_xyzw": list(ep.start_rotation_xyzw),
        "episode_all_subtasks_sr_0_25m": (1.0 if (sr_025_flags and all(sr_025_flags)) else 0.0),
        "episode_all_subtasks_sr_1_0m": (1.0 if (sr_100_flags and all(sr_100_flags)) else 0.0),
        "subtasks_count": len(enriched_subs),
        "sr": rep.get("sr", 0.0),
        "first_stop_sr": rep.get("first_stop_sr", 0.0),
        "osr": rep.get("osr", 0.0),
        "spl": rep.get("spl", 0.0),
        "false_stops": rep.get("false_stops", 0),
        "total_traveled_m": rep.get("total_traveled_m", 0.0),
        "total_primitives": rep.get("total_primitives", 0),
        "wall_s": rep.get("wall_s", 0.0),
        "dual_radius_summary": rep.get("dual_radius_summary") or {},
        "subtasks": enriched_subs,
    }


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
    max_context_tokens: int = 1_000_000,
    soft_compaction_tokens: int = 350_000,
    max_active_images: int | None = 50,
    max_payload_bytes: int | None = 14 * 1024 * 1024,
    image_offload_batch: int = 20,
    image_compress_max_bytes: int | None = 200_000,
    image_jpeg_quality: int = 85,
    enable_vlm_region_summary: bool = True,
    surround_mode: str = "none",
    map_feed_mode: str = "global_only",
    enable_pixel_goal: bool = True,
    approach_profile: str = "standard",
    turn_angle_deg: float = 30.0,
    gpu_device_id: int = 0,
    seed: int = 42,
    resume: bool = True,
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None,
    runner_factory_override: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run official episodes grouped by scene with 5-way concurrency, atomic saves, and resume."""
    from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner

    bench = normalize_benchmark_name(benchmark)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if not episodes:
        empty = summarize_official_benchmark_records([], benchmark=bench, total_target_episodes=0)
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

    records_by_key: dict[str, dict[str, Any]] = {}
    grouped_pending: dict[str, list[tuple[str, OfficialEpisodeSpec, Path, dict[str, Any]]]] = {}
    summary_lock = threading.Lock()

    def _ep_key(ep: OfficialEpisodeSpec) -> str:
        return f"{ep.scene_id}::{ep.episode_id}"

    def _expected_run_config(ep: OfficialEpisodeSpec) -> dict[str, Any]:
        return {
            "benchmark": bench,
            "approach_profile": str(approach_profile),
            "stop_radius_m": round(float(stop_radius_m), 4),
            "memory_carryover": bool(memory_carryover),
            "surround_mode": str(surround_mode),
            "map_feed_mode": str(map_feed_mode),
            "enable_pixel_goal": bool(enable_pixel_goal),
            "turn_angle_deg": round(float(turn_angle_deg), 3),
            "subtasks_count": len(ep.subtasks),
            "subtask_ids": [st.subtask_id for st in ep.subtasks],
        }

    def _resume_matches(existing: Mapping[str, Any], ep: OfficialEpisodeSpec, exp_cfg: Mapping[str, Any]) -> bool:
        if existing.get("status") != "ok":
            return False
        if existing.get("scene_id") != ep.scene_id or str(existing.get("episode_id")) != str(ep.episode_id):
            return False
        rc = existing.get("run_config")
        if not isinstance(rc, Mapping):
            return False
        return all(rc.get(k) == v for k, v in exp_cfg.items())

    for ep in episodes:
        art_path = _episode_artifact_path(out_root, ep)
        key = _ep_key(ep)
        exp_cfg = _expected_run_config(ep)
        if resume and art_path.is_file():
            try:
                existing = json.loads(art_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and _resume_matches(existing, ep, exp_cfg):
                    records_by_key[key] = existing
                    continue
            except Exception:
                pass
        resolved_scene = resolve_scene_path(
            ep.scene_id,
            scene_dataset_config=scene_dataset_config,
            scene_root=scene_root,
        )
        grouped_pending.setdefault(resolved_scene, []).append((key, ep, art_path, exp_cfg))

    def _flush_summary_locked() -> dict[str, Any]:
        ordered = [records_by_key[_ep_key(ep)] for ep in episodes if _ep_key(ep) in records_by_key]
        summary = summarize_official_benchmark_records(
            ordered,
            benchmark=bench,
            total_target_episodes=len(episodes),
        )
        summary["turn_angle_deg"] = round(float(turn_angle_deg), 3)
        atomic_write_json(out_root / "summary.json", summary)
        return summary

    with summary_lock:
        _flush_summary_locked()

    for resolved_scene, scene_items in grouped_pending.items():
        scene_cfg = str(scene_dataset_config)

        def _make_runner(
            *,
            sess_client: Any,
            sess_dir: Path,
            worker_vision: Any,
            ep_seed: int,
        ) -> Any:
            kwargs = {
                "scene_dataset_config": scene_cfg,
                "scene_id": resolved_scene,
                "chat_client": sess_client,
                "output_dir": sess_dir,
                "stop_radius_m": float(stop_radius_m),
                "memory_carryover": bool(memory_carryover),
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
                "surround_mode": str(surround_mode),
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

        if sim_factory_override is not None:
            sim_factory = sim_factory_override(resolved_scene)
        else:
            probe_runner = _make_runner(
                sess_client=chat_client,
                sess_dir=out_root / "sessions" / "_probe",
                worker_vision=None,
                ep_seed=int(seed),
            )
            sim_factory = probe_runner._create_sim

        with SharedHabitatSceneHost(
            sim_factory=sim_factory,
            target_categories=(),
            precompute_gt=False,
        ) as host:

            def _run_episode(
                idx_in_scene: int,
                key: str,
                ep: OfficialEpisodeSpec,
                art_path: Path,
                exp_cfg: Mapping[str, Any],
            ) -> tuple[str, dict[str, Any], Path]:
                t0 = time.perf_counter()
                safe_scene = _sanitize_token(ep.scene_code or Path(ep.scene_id).stem, "scene")
                safe_ep = _sanitize_token(ep.episode_id, f"ep_{idx_in_scene}")
                sess_dir = out_root / "sessions" / f"{safe_scene}__{safe_ep}"
                sess_dir.mkdir(parents=True, exist_ok=True)
                sess_client = (
                    chat_client.clone_for_session()
                    if hasattr(chat_client, "clone_for_session")
                    else chat_client
                )
                worker_vision = (
                    VisionToolClient(resolved_vision_endpoint, timeout_s=10.0)
                    if resolved_vision_endpoint
                    else vision_client
                )
                ep_seed = int(seed) + idx_in_scene * 31
                runner = _make_runner(
                    sess_client=sess_client,
                    sess_dir=sess_dir,
                    worker_vision=worker_vision,
                    ep_seed=ep_seed,
                )
                subtasks = _build_episode_subtask_specs(ep)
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
                    session_id=f"{safe_scene}_{safe_ep}",
                    eval_mode_label=f"official_{bench}",
                )
                record = _enrich_episode_record(
                    ep,
                    rep,
                    resolved_scene=resolved_scene,
                    run_config=exp_cfg,
                )
                record["wall_s"] = round(float(record.get("wall_s") or (time.perf_counter() - t0)), 3)
                return key, record, art_path

            workers = max(1, min(workers_req, len(scene_items)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_to_meta = {
                    pool.submit(_run_episode, idx, key, ep, art_path, exp_cfg): (key, ep, art_path, exp_cfg)
                    for idx, (key, ep, art_path, exp_cfg) in enumerate(scene_items, start=1)
                }
                for fut in as_completed(fut_to_meta):
                    key, ep, art_path, exp_cfg = fut_to_meta[fut]
                    try:
                        out_key, record, out_art = fut.result()
                    except BaseException as exc:
                        out_key = key
                        out_art = art_path
                        record = {
                            "status": "crashed",
                            "benchmark": ep.benchmark,
                            "episode_id": ep.episode_id,
                            "scene_id": ep.scene_id,
                            "scene_code": ep.scene_code,
                            "scene_split": classify_scene_split(ep.scene_id),
                            "resolved_scene_path": resolved_scene,
                            "run_config": dict(exp_cfg),
                            "subtasks_count": len(ep.subtasks),
                            "episode_all_subtasks_sr_0_25m": 0.0,
                            "episode_all_subtasks_sr_1_0m": 0.0,
                            "error": f"{type(exc).__name__}: {exc}",
                            "subtasks": [],
                        }
                    with summary_lock:
                        out_art.parent.mkdir(parents=True, exist_ok=True)
                        atomic_write_json(out_art, record)
                        records_by_key[out_key] = record
                        _flush_summary_locked()

    with summary_lock:
        return _flush_summary_locked()


__all__ = [
    "OFFICIAL_BENCHMARKS",
    "OfficialEpisodeSpec",
    "OfficialGoalObject",
    "OfficialSubtaskGoal",
    "evaluate_official_viewpoints_geodesic",
    "load_official_episodes",
    "normalize_benchmark_name",
    "official_subtask_to_private_gt",
    "resolve_scene_path",
    "run_official_benchmark",
    "summarize_official_benchmark_records",
]
