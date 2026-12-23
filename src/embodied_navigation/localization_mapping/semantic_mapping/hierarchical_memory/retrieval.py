"""L0-L3 retrieval, narrative summary, and pre-STOP verification mixin."""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    ObjectNode,
    RoomNode,
)

from .types import (
    SUPPORT_SURFACE_KEYWORDS,
    StopVerificationResult,
    _cosine_similarity,
    _finite_xyz,
    _label_match_score,
    _label_strict_match,
    _normalize_embedding,
    _tokenize,
    _tokenize_list,
    _xy_dist,
    normalize_producer,
)

# 墙面/悬空高处目标同层垂直硬上限（米），独立封顶，不被更大的 same_floor_dz_m 放宽。
ELEVATED_SAME_FLOOR_DZ_M = 2.0

# 平铺地面目标触发脚下出画豁免的真实足印相交容差（米，对应机器人底盘半径）。
FLOOR_FOOTPRINT_INTERSECTION_TOL_M = 0.15

# 名词短语前置介词集合，用于在提取中心名词时截断修饰从句（如 mirror with silver frame -> mirror）。
_NOUN_PHRASE_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "with",
        "of",
        "on",
        "in",
        "at",
        "for",
        "by",
        "near",
        "next",
        "above",
        "below",
        "under",
        "beside",
        "from",
    }
)

# 形态学单复数确定性归一映射（避免 -ves/-ies/-os 误切 stoves/gloves/photos/movies 等词根）。
_IRREGULAR_SINGULARS: dict[str, str] = {
    "shelves": "shelf",
    "bookshelves": "bookshelf",
    "knives": "knife",
    "leaves": "leaf",
    "scarves": "scarf",
    "loaves": "loaf",
    "halves": "half",
    "mirrors": "mirror",
    "pictures": "picture",
    "paintings": "painting",
    "windows": "window",
    "clocks": "clock",
    "handrails": "handrail",
    "railings": "railing",
    "carpets": "carpet",
    "rugs": "rug",
    "mats": "mat",
    "vases": "vase",
    "flowerpots": "flowerpot",
    "plants": "plant",
    "microwaves": "microwave",
    "toasters": "toaster",
    "appliances": "appliance",
    "islands": "island",
    "cabinets": "cabinet",
    "chairs": "chair",
    "tables": "table",
    "sofas": "sofa",
    "couches": "couch",
    "beds": "bed",
    "pillows": "pillow",
    "cushions": "cushion",
    "lamps": "lamp",
    "curtains": "curtain",
    "monitors": "monitor",
    "televisions": "television",
    "tvs": "tv",
    "refrigerators": "refrigerator",
    "fridges": "fridge",
    "toilets": "toilet",
    "sinks": "sink",
    "towels": "towel",
    "counters": "counter",
    "dressers": "dresser",
    "nightstands": "nightstand",
    "benches": "bench",
    "stools": "stool",
    "screens": "screen",
    "doors": "door",
    "boxes": "box",
    "dishes": "dish",
    "brushes": "brush",
    "watches": "watch",
    "pouches": "pouch",
    "glasses": "glass",
    "mattresses": "mattress",
    "dresses": "dress",
    "stoves": "stove",
    "gloves": "glove",
    "photos": "photo",
    "videos": "video",
    "radios": "radio",
    "pianos": "piano",
    "studios": "studio",
    "stereos": "stereo",
    "patios": "patio",
    "movies": "movie",
    "cookies": "cookie",
    "hoodies": "hoodie",
    "beanies": "beanie",
    "brownies": "brownie",
    "trophies": "trophy",
    "vanities": "vanity",
    "balconies": "balcony",
    "pantries": "pantry",
}

# 保持原形不剥离词尾 s 的高频词集合，确保形态学归一幂等。
_UNINFLECTED_S_TOKENS: frozenset[str] = frozenset(
    {
        "glass",
        "grass",
        "brass",
        "mattress",
        "dress",
        "press",
        "chess",
        "cross",
        "moss",
        "loss",
        "boss",
        "pass",
        "bus",
        "gas",
        "plus",
        "canvas",
        "cactus",
        "status",
        "focus",
        "locus",
        "lens",
        "stairs",
        "clothes",
        "blinds",
        "scissors",
        "jeans",
        "pants",
        "shorts",
        "goggles",
        "tongs",
        "pliers",
        "headphones",
        "earphones",
        "upstairs",
        "downstairs",
        "outdoors",
        "indoors",
        "news",
        "series",
        "species",
    }
)

# 墙面/高处悬空目标词表（按完整词序列与中心名词判定，不以子串匹配防误命中）。
ELEVATED_WALL_TARGET_PHRASES: tuple[tuple[str, ...], ...] = (
    ("wall", "clock"),
    ("wall", "lamp"),
    ("wall", "cabinet"),
    ("hanging", "clothes"),
    ("flower", "vase"),
    ("potted", "plant"),
    ("water", "heater"),
)
ELEVATED_WALL_TARGET_TOKENS: frozenset[str] = frozenset(
    {
        "mirror",
        "picture",
        "painting",
        "tv",
        "television",
        "monitor",
        "screen",
        "window",
        "clock",
        "shelf",
        "bookshelf",
        "microwave",
        "handrail",
        "railing",
        "curtain",
        "blinds",
        "poster",
        "artwork",
        "photo",
        "frame",
        "sconce",
        "whiteboard",
        "blackboard",
        "thermostat",
        "vent",
        "showerhead",
        "towel",
        "calendar",
        "sign",
        "refrigerator",
        "fridge",
        "boiler",
        "vase",
        "flowerpot",
        "plant",
        "lamp",
    }
)

# 平铺地面目标词表（仅完整词序列与中心名词命中，floor mattress 绝不误命中 floor mat）。
FLAT_FLOOR_TARGET_PHRASES: tuple[tuple[str, ...], ...] = (
    ("floor", "mat"),
    ("door", "mat"),
    ("bath", "mat"),
    ("welcome", "mat"),
    ("area", "rug"),
    ("floor", "rug"),
)
FLAT_FLOOR_TARGET_TOKENS: frozenset[str] = frozenset(
    {
        "carpet",
        "rug",
        "mat",
        "doormat",
        "bathmat",
        "runner",
    }
)


def normalize_morphology_token(token: str) -> str:
    """对英文词元执行确定性、幂等的单复数形态学归一。"""
    tok = str(token or "").strip().lower()
    if not tok:
        return ""
    if tok in _IRREGULAR_SINGULARS:
        return _IRREGULAR_SINGULARS[tok]
    if tok in _UNINFLECTED_S_TOKENS or len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        if tok.endswith(("vies", "kies", "dies", "nies")):
            return tok[:-1]
        return tok[:-3] + "y"
    if tok.endswith(("ches", "shes", "xes", "zes", "sses")) and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def normalize_label_tokens(label: str | None) -> list[str]:
    """切分标签并对每个词元应用单复数形态学归一。"""
    return [normalize_morphology_token(tok) for tok in _tokenize_list(label) if tok]


def _head_phrase_tokens(tokens: Sequence[str]) -> list[str]:
    """截取名词短语主干（遇前置介词截断），使中心名词位于主干末尾。"""
    head: list[str] = []
    for tok in tokens:
        if tok in _NOUN_PHRASE_PREPOSITIONS and head:
            break
        head.append(tok)
    return head


def _ends_with_token_phrase(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    """检查名词主干是否以完整目标短语结尾，拒绝 floor mat rack 等修饰复合词误命中 floor mat。"""
    n = len(phrase)
    if n == 0 or n > len(tokens):
        return False
    return tuple(tokens[-n:]) == tuple(phrase)


def label_morphology_match(
    target_label: str | None,
    candidate_label: str,
    allowed_aliases: Sequence[str] = (),
) -> bool:
    """带单复数归一与中心名词校验的严格整词匹配，拒绝 table 匹配 table lamp、mirror 匹配 mirror frame。"""
    if not target_label:
        return False
    c_list = normalize_label_tokens(candidate_label)
    if not c_list:
        return False
    c_set = set(c_list)
    c_head = _head_phrase_tokens(c_list)
    if not c_head:
        return False
    for ref in (target_label, *allowed_aliases):
        r_list = normalize_label_tokens(ref)
        if not r_list:
            continue
        if r_list == c_list:
            return True
        r_head = _head_phrase_tokens(r_list)
        if not r_head:
            continue
        # 目标全部实词须在候选中完整出现，且目标中心名词与候选主干中心名词一致。
        if set(r_list).issubset(c_set) and c_head[-1] == r_head[-1]:
            return True
    return False


# 易混淆类别映射（键与值均为单数归一词形），作为帧内标签校验、工具回执与停前门控的唯一真源。
CONFUSABLE_FOR_TARGET: dict[str, frozenset[str]] = {
    "table": frozenset(
        {
            "nightstand",
            "bedside table",
            "dresser",
            "chest of drawers",
            "cabinet",
            "vanity",
            "counter",
            "kitchen counter",
            "shelf",
            "bookshelf",
            "console",
            "stair railing",
            "railing",
        }
    ),
    "chair": frozenset({"bed", "couch", "sofa", "table", "cabinet", "toilet"}),
    "couch": frozenset({"bed", "chair", "table", "ottoman", "bench"}),
    "bed": frozenset({"couch", "sofa", "table", "dresser"}),
    "mirror": frozenset(
        {"window", "window with daylight", "glass", "door", "picture", "painting", "tv", "screen"}
    ),
    "window": frozenset({"mirror", "picture", "painting", "tv", "screen", "door"}),
    "flower vase": frozenset(
        {
            "decorative vase",
            "vase",
            "bowl",
            "jar",
            "bottle",
            "pitcher",
            "pot",
            "flowerpot",
            "potted plant",
            "candle",
            "trophy",
            "urn",
        }
    ),
    "vase": frozenset({"bowl", "jar", "bottle", "pitcher", "pot", "flowerpot", "candle"}),
    "flowerpot": frozenset({"potted plant", "plant", "vase", "flower vase", "bowl", "bucket", "bin", "basket"}),
    "potted plant": frozenset({"flowerpot", "flower vase", "vase", "bush", "tree"}),
    "microwave": frozenset(
        {"toaster", "toaster oven", "small appliance", "appliance", "oven", "coffee maker", "printer", "speaker", "box"}
    ),
    "toaster": frozenset({"microwave", "small appliance", "coffee maker", "box"}),
    "island": frozenset(
        {"cabinet", "kitchen cabinet", "counter", "kitchen counter", "table", "dining table", "desk", "bar"}
    ),
    "kitchen island": frozenset(
        {"cabinet", "kitchen cabinet", "counter", "kitchen counter", "table", "dining table", "desk"}
    ),
    "cabinet": frozenset(
        {"island", "kitchen island", "dresser", "refrigerator", "fridge", "oven", "dishwasher", "wardrobe", "closet"}
    ),
    "refrigerator": frozenset(
        {"chest freezer", "freezer", "cabinet", "pantry", "closet", "wardrobe", "door", "dishwasher"}
    ),
    "carpet": frozenset({"rug", "mat", "floor mat", "doormat", "bath mat", "towel", "blanket", "tile", "floor"}),
    "rug": frozenset({"carpet", "mat", "floor mat", "doormat", "bath mat", "towel", "blanket"}),
}

# 高混淆近义标签分组：复合目标继承基类分组时自动排除自身及基类中心词（如 wall mirror 不把 mirror 视为混淆）。
COMPETING_LABEL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("carpet", "rug", "mat", "floor mat"),
    ("flower vase", "decorative vase", "vase", "bowl"),
    ("flowerpot", "potted plant"),
    ("microwave", "toaster", "small appliance"),
    ("island", "kitchen island", "cabinet", "kitchen cabinet"),
    ("mirror", "window"),
    ("refrigerator", "chest freezer", "freezer"),
    ("pillow", "cushion"),
    ("boiler", "water heater"),
    ("sofa", "couch"),
    ("tv", "monitor", "television"),
)


def confusable_sets_for_target(
    target_label: str | None,
) -> tuple[str, frozenset[str], frozenset[str]]:
    """返回目标规范键、继承基类后的混淆词表与竞争近义集合；继承基类时显式排除目标自身与基类中心词。"""
    toks = normalize_label_tokens(target_label)
    target_norm = " ".join(toks) if toks else str(target_label or "").strip().casefold()
    head = _head_phrase_tokens(toks)
    head_noun = head[-1] if head else target_norm
    target_key = "couch" if target_norm == "sofa" else target_norm
    head_key = "couch" if head_noun == "sofa" else head_noun

    merged_conf: set[str] = set()
    if target_key in CONFUSABLE_FOR_TARGET:
        merged_conf.update(CONFUSABLE_FOR_TARGET[target_key])
    if head_key != target_key and head_key in CONFUSABLE_FOR_TARGET:
        # 复合类别从基类继承混淆集合时，排除目标自身与基类中心词（保留细分类别自有显式规则）。
        inherited = CONFUSABLE_FOR_TARGET[head_key]
        if target_key not in CONFUSABLE_FOR_TARGET:
            merged_conf.update(lbl for lbl in inherited if lbl not in (target_norm, head_noun))
        else:
            merged_conf.update(lbl for lbl in inherited if lbl != target_norm)
    merged_conf.discard(target_norm)

    competing: set[str] = set()
    for group in COMPETING_LABEL_GROUPS:
        direct_hit = target_norm in group
        inherited_hit = (not direct_hit) and (head_noun in group)
        if not direct_hit and not inherited_hit:
            continue
        for lbl in group:
            if lbl == target_norm:
                continue
            if inherited_hit and lbl == head_noun:
                # 继承基类竞争组时排除基类自身，防止 wall mirror 被同实例高分 mirror 误判混淆。
                continue
            if target_label and label_morphology_match(target_label, lbl):
                continue
            competing.add(lbl)
    return target_norm, frozenset(merged_conf), frozenset(competing)


def is_confusable_label(
    target_label: str | None,
    candidate_label: str | None,
    *,
    target_norm: str | None = None,
    conf_set: frozenset[str] | None = None,
    competing_labels: Iterable[str] | None = None,
) -> bool:
    """判断候选标签是否属于目标类别的高混淆错物或竞争类别。"""
    if target_norm is None or conf_set is None or competing_labels is None:
        target_norm, conf_set, competing_labels = confusable_sets_for_target(target_label)
    lbl_toks = normalize_label_tokens(candidate_label)
    lbl_norm = " ".join(lbl_toks)
    if not lbl_norm or lbl_norm == target_norm:
        return False
    comp_set = competing_labels if isinstance(competing_labels, (set, frozenset)) else set(competing_labels)
    if lbl_norm in comp_set:
        return True
    lbl_set = set(lbl_toks)
    for cf in conf_set:
        cf_toks = normalize_label_tokens(cf)
        if cf_toks and set(cf_toks).issubset(lbl_set):
            return True
    return False


def is_frame_label_consistent_with_target(
    target_label: str | None,
    frame_label: str | None,
    allowed_aliases: Sequence[str] = (),
) -> bool:
    """统一帧内标签与混淆反证判据：工具回执、显式 ID STOP 与类别级 STOP 全部共用此函数。"""
    if not target_label or not frame_label or not str(frame_label).strip():
        return False
    if not label_morphology_match(target_label, str(frame_label), allowed_aliases):
        return False
    return not is_confusable_label(target_label, str(frame_label))


def classify_target_morphology(label: str | None) -> str:
    """按目标主干结尾短语与中心名词划分测距形态：``flat_floor``、``elevated_wall`` 或 ``standard``。"""
    toks = normalize_label_tokens(label)
    if not toks:
        return "standard"
    head = _head_phrase_tokens(toks)
    head_noun = head[-1] if head else toks[-1]
    if any(_ends_with_token_phrase(head, phrase) for phrase in FLAT_FLOOR_TARGET_PHRASES) or (
        head_noun in FLAT_FLOOR_TARGET_TOKENS
    ):
        return "flat_floor"
    if any(_ends_with_token_phrase(head, phrase) for phrase in ELEVATED_WALL_TARGET_PHRASES) or (
        head_noun in ELEVATED_WALL_TARGET_TOKENS
    ):
        return "elevated_wall"
    return "standard"


def compute_stop_distances(
    robot_xyz: Sequence[float],
    target_xyz: Sequence[float],
    *,
    extent_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    morphology: str = "standard",
    anchor_pose_wb: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """按目标形态与世界朝向计算停前测距（返回未舍入原始值供硬阈值比较与舍入展示值）。"""
    dx = float(target_xyz[0]) - float(robot_xyz[0])
    dy = float(target_xyz[1]) - float(robot_xyz[1])
    dz = float(target_xyz[2]) - float(robot_xyz[2])
    dist_2d = float(math.hypot(dx, dy))
    dist_3d = float(math.hypot(dist_2d, dz))
    ex = (
        max(0.0, float(extent_xyz[0]))
        if len(extent_xyz) >= 1 and math.isfinite(float(extent_xyz[0]))
        else 0.0
    )
    ey = (
        max(0.0, float(extent_xyz[1]))
        if len(extent_xyz) >= 2 and math.isfinite(float(extent_xyz[1]))
        else 0.0
    )
    # 若提供锚点世界位姿，将位移向量投回物体局部水平坐标系后再扣减半跨度，正确处理旋转地毯/宽墙物。
    local_dx, local_dy = dx, dy
    if anchor_pose_wb is not None:
        try:
            pose_arr = np.asarray(anchor_pose_wb, dtype=np.float64)
            if pose_arr.ndim == 2 and pose_arr.shape[0] >= 3 and pose_arr.shape[1] >= 3:
                rx = float(pose_arr[0, 0])
                ry = float(pose_arr[1, 0])
                norm_xy = math.hypot(rx, ry)
                if math.isfinite(norm_xy) and norm_xy > 1e-6:
                    cos_y = rx / norm_xy
                    sin_y = ry / norm_xy
                    local_dx = cos_y * dx + sin_y * dy
                    local_dy = -sin_y * dx + cos_y * dy
        except (TypeError, ValueError):
            pass

    dx_edge = max(0.0, abs(local_dx) - 0.5 * ex)
    dy_edge = max(0.0, abs(local_dy) - 0.5 * ey)
    footprint_2d = float(math.hypot(dx_edge, dy_edge))
    if morphology == "flat_floor":
        effective_m = footprint_2d
        metric_used = "footprint_2d_floor"
    elif morphology == "elevated_wall":
        # 墙面/宽幅高处目标同样采用朝向变换后的 2D 水平近表面距（无跨度时退化为 2D 水平中心距）。
        effective_m = footprint_2d
        metric_used = "horizontal_2d_elevated"
    else:
        effective_m = dist_3d
        metric_used = "anchor_3d"
    return {
        "effective_raw_m": effective_m,
        "footprint_2d_raw_m": footprint_2d,
        "horizontal_2d_raw_m": dist_2d,
        "anchor_3d_raw_m": dist_3d,
        "vertical_delta_raw_m": abs(dz),
        "effective_m": round(effective_m, 3),
        "metric_used": metric_used,
        "base_to_horizontal_2d_m": round(dist_2d, 3),
        "base_to_footprint_2d_m": round(footprint_2d, 3),
        "base_to_anchor_3d_m": round(dist_3d, 3),
        "vertical_delta_m": round(abs(dz), 3),
        "morphology": morphology,
    }


def compute_memory_stop_distances(
    memory: Any,
    robot_xyz: Sequence[float],
    *,
    object_id: str | None,
    keyframe_id: str | None = None,
    target_label: str | None = None,
    excluded_producers: Sequence[str] = ("opencode_vlm", "opencode_vlm_unverified", "agent_relabeled", "unknown"),
) -> dict[str, Any] | None:
    """无状态计算指定记忆对象相对当前机器人基座的多口径距离拆解，仅采信来源与标签校验通过的当前帧观测。"""
    if not object_id or memory is None:
        return None
    graph = getattr(memory, "graph", None)
    objects = getattr(graph, "objects", None)
    if not isinstance(objects, dict) or object_id not in objects:
        return None
    obj = objects[object_id]
    eval_xyz = np.asarray(obj.world_center_xyz, dtype=np.float64)
    obj_meta_map = getattr(memory, "_object_meta", None)
    meta = obj_meta_map.get(object_id) if isinstance(obj_meta_map, dict) else None
    excluded_set = {normalize_producer(p) for p in excluded_producers}
    if (
        keyframe_id is not None
        and meta is not None
        and isinstance(getattr(meta, "keyframe_verified_obs", None), dict)
        and keyframe_id in meta.keyframe_verified_obs
    ):
        kf_item = meta.keyframe_verified_obs[keyframe_id]
        if len(kf_item) >= 2:
            kf_lbl = str(kf_item[0] or "")
            kf_prod = normalize_producer(kf_item[2]) if len(kf_item) >= 3 else "unknown"
            ref_lbl = target_label if target_label is not None else obj.label
            lbl_ok = is_frame_label_consistent_with_target(ref_lbl, kf_lbl)
            if lbl_ok and (kf_prod not in excluded_set):
                eval_xyz = np.asarray(kf_item[1], dtype=np.float64)
    kf_poses = getattr(graph, "keyframe_poses", None)
    anchor_pose = (
        kf_poses.get(obj.anchor_keyframe_id)
        if isinstance(kf_poses, dict) and obj.anchor_keyframe_id
        else None
    )
    morphology = classify_target_morphology(target_label or obj.label)
    return compute_stop_distances(
        robot_xyz,
        eval_xyz,
        extent_xyz=getattr(obj, "local_extent_xyz", (0.0, 0.0, 0.0)),
        morphology=morphology,
        anchor_pose_wb=anchor_pose,
    )


def viewpoint_standoff_m(profile: str | None, horizontal_dist_m: float) -> float | None:
    """精停 profile 的自动退让量：近距收至 0.15 m，远距按 profile 收敛；standard 返回 None。"""
    p = str(profile or "standard").strip().lower()
    if p == "stretch_viewpoint":
        return 0.15 if horizontal_dist_m <= 1.50 else 0.25
    if p == "strict_viewpoint":
        return 0.15 if horizontal_dist_m <= 1.25 else 0.40
    return None


def original_standoff_projection(center_xyz: Sequence[float], robot_xyz: Sequence[float],
                                 standoff_m: float) -> tuple[float, float]:
    """旧版解析退让：沿物体中心→机器人方向后退 standoff_m，过近时保持原地不动。"""
    dx = float(robot_xyz[0]) - float(center_xyz[0])
    dy = float(robot_xyz[1]) - float(center_xyz[1])
    xy_norm = math.hypot(dx, dy)
    if xy_norm <= max(0.25, float(standoff_m)):
        return float(robot_xyz[0]), float(robot_xyz[1])
    return (float(center_xyz[0]) + dx / xy_norm * float(standoff_m),
            float(center_xyz[1]) + dy / xy_norm * float(standoff_m))


def project_object_xy(
    center_xyz: Sequence[float],
    robot_xyz: Sequence[float],
    *,
    standoff_m: float,
    approach_xy: Callable[[Sequence[float], Sequence[float]], tuple[float, float] | None]
    | None = None,
) -> tuple[tuple[float, float], float] | None:
    """把物体中心投影为 M* 站位，返回 (goal_xy, 距机器人三维距离)。

    精停回调能在实测栅格上给出最近可通行足印时优先采用；跨楼层目标沿用解析退让，
    回调失败则返回 None 由调用方丢弃该候选。
    """
    pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"), dtype=np.float64)
    center = np.asarray(center_xyz, dtype=np.float64).reshape(3)
    dist_m = float(np.linalg.norm(center - pos))
    if approach_xy is None or abs(float(center[2]) - float(pos[2])) > 1.0:
        return original_standoff_projection(center, pos, standoff_m), dist_m
    xy = approach_xy(center, pos)
    return None if xy is None else ((float(xy[0]), float(xy[1])), dist_m)


class _HierarchicalRetrievalMixin:
    """L0-L3 retrieval pyramid, goal candidates, narrative summary, and STOP gate."""

    # ------------------------------------------------------------------
    # L0 - L3 Four-Layer Submap Retrieval Pyramid
    # ------------------------------------------------------------------

    def _is_object_in_quarantine(self, obj: ObjectNode) -> bool:
        """检查静态对象是否落入当前活跃动态隔离区。"""
        quarantine_fn = getattr(self, "is_point_in_dynamic_quarantine", None)
        if not callable(quarantine_fn):
            return False
        return bool(quarantine_fn(obj.world_center_xyz))

    def _objects_in_room(self, room_id: str) -> list[ObjectNode]:
        return [obj for obj in self.graph.objects.values() if obj.room_id == room_id]

    def _floor_for_object(self, obj: ObjectNode) -> str | None:
        if obj.room_id and obj.room_id in self.graph.rooms:
            return self.graph.rooms[obj.room_id].floor_id
        for floor in self.graph.floors.values():
            if obj.anchor_keyframe_id in floor.keyframe_ids:
                return floor.floor_id
        return None

    def l0_global_topology(self, *, max_rooms: int = 24) -> dict[str, Any]:
        """L0 (<1 KB target): compact floor, room-id, stair, and doorway topology."""
        rooms_per_floor: dict[str, int] = {}
        for r in self.graph.rooms.values():
            rooms_per_floor[r.floor_id] = rooms_per_floor.get(r.floor_id, 0) + 1
        objs_per_room: dict[str, int] = {}
        for obj in self.graph.objects.values():
            if obj.room_id:
                objs_per_room[obj.room_id] = objs_per_room.get(obj.room_id, 0) + 1

        floors = [
            {
                "id": f.floor_id,
                "z": round(float(f.z_mean_m), 2),
                "rooms": rooms_per_floor.get(f.floor_id, 0),
            }
            for f in self.graph.floors.values()
        ]
        rooms = []
        for r in list(self.graph.rooms.values())[:max_rooms]:
            entry: dict[str, Any] = {
                "id": r.room_id,
                "f": r.floor_id,
                "c": [round(float(v), 1) for v in r.centroid_xyz[:2]],
                "o": objs_per_room.get(r.room_id, 0),
            }
            if r.alias and r.alias != r.room_id:
                entry["a"] = r.alias
            rooms.append(entry)
        doors = [[d.room_a, d.room_b] for d in self.graph.doorways]
        stairs = [[s.from_floor, s.to_floor] for s in self.graph.stairs]
        active_failures = sum(1 for r in self._attempts if r.is_geographic_failure and not r.stale)
        return {
            "rev": self.map_revision,
            "floors": floors,
            "rooms": rooms,
            "doors": doors,
            "stairs": stairs,
            "fail_cnt": active_failures,
        }

    def l1_submap_summaries(
        self,
        *,
        query: str | None = None,
        floor_id: str | None = None,
        near_xyz: Sequence[float] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """L1: ranked compact room/submap summaries for coarse retrieval."""
        q_tokens = _tokenize(query)
        ref_xyz = None if near_xyz is None else _finite_xyz(near_xyz, "near_xyz")

        scored: list[tuple[float, dict[str, Any]]] = []
        for room in self.graph.rooms.values():
            if floor_id is not None and room.floor_id != floor_id:
                continue
            label_counts: dict[str, int] = {}
            room_tokens = _tokenize(room.alias) | _tokenize(room.room_id)
            for obj in self._objects_in_room(room.room_id):
                meta = self._object_meta.get(obj.object_id)
                if meta is not None and meta.stale:
                    continue
                if self._is_object_in_quarantine(obj):
                    continue
                label_counts[obj.label] = label_counts.get(obj.label, 0) + 1
                room_tokens |= _tokenize(obj.label)

            fail_cnt = sum(
                1
                for rec in self._attempts
                if rec.is_geographic_failure and not rec.stale and rec.room_id == room.room_id
            )
            score = 0.0
            if q_tokens:
                overlap = len(q_tokens & room_tokens)
                score += 10.0 * overlap
                joined = " ".join([room.alias or "", room.room_id, *label_counts.keys()]).lower()
                for tok in q_tokens:
                    if tok in joined:
                        score += 3.0
            dist_m = None
            if ref_xyz is not None:
                dist_m = float(np.linalg.norm(np.asarray(room.centroid_xyz) - np.asarray(ref_xyz)))
                score += 1.0 / (1.0 + dist_m)
            score += 0.1 * len(label_counts)

            summary = {
                "room_id": room.room_id,
                "floor_id": room.floor_id,
                "alias": room.alias,
                "center_xyz": [round(float(v), 2) for v in room.centroid_xyz],
                "objects": label_counts,
                "keyframes": len(room.anchor_keyframe_ids),
                "visits": self._room_visits.get(room.room_id, 0),
                "active_failures": fail_cnt,
                "map_revision": self.map_revision,
            }
            if dist_m is not None:
                summary["distance_m"] = round(dist_m, 2)
            scored.append((score, summary))

        scored.sort(key=lambda item: (-item[0], item[1]["room_id"]))
        return [item[1] for item in scored[: max(1, int(top_k))]]

    def l2_submap_entities(
        self,
        *,
        room_id: str | None = None,
        label: str | None = None,
        near_xyz: Sequence[float] | None = None,
        radius_m: float | None = None,
        include_stale: bool = False,
    ) -> dict[str, Any]:
        """L2: exact keyframe-anchored objects and failure-ledger entries."""
        q_tokens = _tokenize(label)
        ref_xyz = None if near_xyz is None else _finite_xyz(near_xyz, "near_xyz")
        objects_out: list[dict[str, Any]] = []

        for obj in self.graph.objects.values():
            if room_id is not None and obj.room_id != room_id:
                continue
            if self._is_object_in_quarantine(obj):
                continue
            meta = self._object_meta.get(obj.object_id)
            is_stale = bool(meta.stale) if meta is not None else False
            if is_stale and not include_stale:
                continue
            if label is not None and not include_stale and self._is_object_refuted_for_query(obj, meta, label):
                continue
            match_score = 1.0
            if label is not None:
                desc_score = 0.0
                if meta is not None:
                    rich_text = " ".join(
                        p
                        for p in (meta.description, " ".join(meta.attributes), meta.spatial_context, meta.ocr_text)
                        if p
                    )
                    if rich_text:
                        desc_score = 0.75 * _label_match_score(label, rich_text)
                match_score = max(
                    _label_match_score(label, obj.label),
                    desc_score,
                    100.0 if str(label).strip().lower() == obj.object_id.lower() else 0.0,
                )
                if match_score <= 0.0:
                    continue
            dist_m = None
            if ref_xyz is not None:
                dist_m = float(
                    np.linalg.norm(np.asarray(obj.world_center_xyz) - np.asarray(ref_xyz))
                )
                if radius_m is not None and dist_m > float(radius_m):
                    continue
            row = {
                "object_id": obj.object_id,
                "label": obj.label,
                "room_id": obj.room_id,
                "floor_id": self._floor_for_object(obj),
                "keyframe_id": obj.anchor_keyframe_id,
                "world_xyz": [round(float(v), 3) for v in obj.world_center_xyz],
                "extent_xyz_m": [round(float(v), 3) for v in obj.local_extent_xyz],
                "confidence": round(float(obj.confidence), 3),
                "observation_count": (meta.observation_count if meta is not None else 1),
                "match_score": round(match_score, 2),
                "map_revision": (meta.map_revision if meta is not None else self.map_revision),
                "stale": is_stale,
            }
            if meta is not None:
                if meta.description:
                    row["description"] = meta.description
                if meta.attributes:
                    row["attributes"] = list(meta.attributes)
                if meta.spatial_context:
                    row["spatial_context"] = meta.spatial_context
                if meta.anchor_kind != "object":
                    row["anchor_kind"] = meta.anchor_kind
                if meta.ocr_text:
                    row["ocr_text"] = meta.ocr_text
                if meta.best_crop_path is not None:
                    row["best_crop_path"] = meta.best_crop_path
                if float(meta.best_crop_score) > 0.0:
                    row["best_crop_score"] = round(float(meta.best_crop_score), 4)
            if dist_m is not None:
                row["distance_m"] = round(dist_m, 3)
            objects_out.append(row)
        objects_out.sort(
            key=lambda r: (
                -float(r["match_score"]),
                -int(r.get("observation_count", 1)),
                float(r.get("distance_m", 0.0)),
            )
        )

        failures_out: list[dict[str, Any]] = []
        for rec in self._attempts:
            if not rec.is_geographic_failure:
                continue
            if rec.stale and not include_stale:
                continue
            if room_id is not None and rec.room_id != room_id:
                continue
            if ref_xyz is not None and radius_m is not None:
                if _xy_dist(rec.goal_xyz, ref_xyz) > float(radius_m):
                    continue
            failures_out.append(rec.to_dict())

        return {
            "map_revision": self.map_revision,
            "objects": objects_out,
            "failures": failures_out,
        }

    def l3_on_demand_keyframes(
        self,
        *,
        object_id: str | None = None,
        room_id: str | None = None,
        near_xyz: Sequence[float] | None = None,
        max_images: int = 3,
    ) -> list[dict[str, Any]]:
        """L3: return at most max_images relevant keyframe RGB paths on demand."""
        limit = max(1, int(max_images))
        candidate_kfs: list[str] = []

        if object_id is not None and object_id in self.graph.objects:
            obj = self.graph.objects[object_id]
            candidate_kfs.append(obj.anchor_keyframe_id)
            if obj.room_id and obj.room_id in self.graph.rooms:
                candidate_kfs.extend(self.graph.rooms[obj.room_id].anchor_keyframe_ids)
        elif room_id is not None and room_id in self.graph.rooms:
            room: RoomNode = self.graph.rooms[room_id]
            candidate_kfs.extend(room.anchor_keyframe_ids)
        else:
            candidate_kfs.extend(self.graph.keyframe_poses.keys())

        ref_xyz = None if near_xyz is None else _finite_xyz(near_xyz, "near_xyz")
        seen_paths: set[str] = set()
        rows: list[tuple[float, dict[str, Any]]] = []

        for kf_id in candidate_kfs:
            rgb_path = self.graph.keyframe_rgb_paths.get(kf_id)
            if not rgb_path or rgb_path in seen_paths:
                continue
            seen_paths.add(rgb_path)
            pose = self.graph.keyframe_poses.get(kf_id)
            pos = pose[:3, 3] if pose is not None else np.zeros(3, dtype=np.float64)
            dist = 0.0 if ref_xyz is None else float(np.linalg.norm(pos - np.asarray(ref_xyz)))
            rows.append(
                (
                    dist,
                    {
                        "keyframe_id": kf_id,
                        "rgb_path": rgb_path,
                        "pose_xyz": [round(float(v), 3) for v in pos],
                        "map_revision": self.map_revision,
                    },
                )
            )

        if ref_xyz is not None:
            rows.sort(key=lambda item: item[0])
        return [item[1] for item in rows[:limit]]

    def coarse_to_fine_search(
        self,
        query: str,
        *,
        robot_xyz: Sequence[float] | None = None,
        query_embedding: Sequence[float] | None = None,
        top_k_objects: int = 4,
        top_k_keyframes: int = 3,
        max_l3_images: int = 2,
        spatial_nms_m: float = 0.8,
        expected_max_extent_m: float | None = None,
        temperature: float = 15.0,
        confidence_margin_threshold: float = 0.22,
        confidence_min_score: float = 65.0,
        include_stale: bool = False,
        prioritize_signage: bool = False,
        anchor_kinds: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Scene-Q style confidence-aware coarse-to-fine retrieval across L1/L2/L3.

        Stage 1 (Coarse): Scores 3D objects using label + rich description/attributes/
        spatial context + multi-view consistency + optional continuous embedding + optional
        3D extent filter, with spatial NMS to preserve distinct 3D hypotheses. Also ranks
        keyframes using rich scene descriptions, visible supporting surfaces (for unsegmented
        small objects like phones/vases), and optional visual embeddings.

        Stage 2 (Confidence Gate): Computes temperature-scaled softmax margin over top
        object candidates. Sets ``needs_l3_verification=True`` when matches are absent,
        low-confidence, or ambiguous across multiple competing 3D instances, returning
        deduplicated ``l3_verify_rgb_paths`` for selective VLM/task-conditioned reranking.
        """
        q_str = str(query or "").strip()
        q_tokens = _tokenize(q_str)
        q_emb = _normalize_embedding(query_embedding)
        ref_xyz = None if robot_xyz is None else _finite_xyz(robot_xyz, "robot_xyz")
        k_obj = max(1, int(top_k_objects))
        k_kf = max(1, int(top_k_keyframes))
        temp = max(1e-3, float(temperature))

        # --- Stage 1A: Score 3D object instances ---
        allowed_kinds_set = {str(k) for k in anchor_kinds} if anchor_kinds is not None else None
        raw_obj_hits: list[tuple[float, dict[str, Any]]] = []
        for obj in self.graph.objects.values():
            if self._is_object_in_quarantine(obj):
                continue
            meta = self._object_meta.get(obj.object_id)
            eff_kind = meta.anchor_kind if meta is not None else "object"
            if allowed_kinds_set is not None and eff_kind not in allowed_kinds_set:
                continue
            is_stale = bool(meta.stale) if meta is not None else False
            if is_stale and not include_stale:
                continue
            if not include_stale and self._is_object_refuted_for_query(obj, meta, q_str):
                continue

            lbl_score = _label_match_score(q_str, obj.label) if q_str else 1.0
            if q_str and _label_strict_match(q_str, obj.label):
                # Avoid penalizing richer multi-word labels (e.g. 'glass vase' vs 'vase')
                # by a 45-point cliff that would mask competing 3D instances.
                q_n = max(1, len(q_tokens))
                c_n = max(q_n, len(_tokenize_list(obj.label)))
                lbl_score = max(lbl_score, 85.0 + 15.0 * (q_n / float(c_n)))
            desc_score = 0.0
            ctx_score = 0.0
            ocr_score = 0.0
            emb_bonus = 0.0
            obs_cnt = 1
            if meta is not None:
                obs_cnt = max(1, int(meta.observation_count))
                desc_text = " ".join(p for p in (meta.description, " ".join(meta.attributes)) if p)
                if q_str and desc_text:
                    desc_score = 0.85 * _label_match_score(q_str, desc_text)
                if q_str and meta.spatial_context:
                    ctx_score = 0.55 * _label_match_score(q_str, meta.spatial_context)
                if q_str and meta.ocr_text:
                    # 对路标/导览图 OCR 文字结合整词与长词元子串匹配，兼容中英文连续牌面。
                    ocr_tok_score = 0.95 * _label_match_score(q_str, meta.ocr_text)
                    q_toks_list = _tokenize_list(q_str)
                    ocr_compact = "".join(_tokenize_list(meta.ocr_text))
                    sub_hits = (
                        sum(
                            1
                            for tok in q_toks_list
                            if (len(tok) >= 2 and tok in ocr_compact) or tok in meta.ocr_text.casefold()
                        )
                        if q_toks_list
                        else 0
                    )
                    ocr_sub_score = (70.0 * (sub_hits / len(q_toks_list))) if sub_hits > 0 else 0.0
                    ocr_score = max(ocr_tok_score, ocr_sub_score)
                cos = _cosine_similarity(q_emb, meta.embedding)
                if cos is not None and cos > 0.0:
                    emb_bonus = 60.0 * cos

            base_sem = (
                max(lbl_score, desc_score, ctx_score, ocr_score)
                + 0.15 * min(lbl_score, max(desc_score, ocr_score))
                + emb_bonus
            )
            if base_sem <= 0.0:
                continue

            signage_bonus = 0.0
            if prioritize_signage:
                if eff_kind == "directory":
                    signage_bonus = 20.0
                elif eff_kind == "signage":
                    signage_bonus = 15.0

            # Multi-view fusion bonus (rewards instances confirmed across multiple frames)
            mv_bonus = 8.0 * min(1.0, math.log1p(obs_cnt - 1) / math.log1p(3))
            # Optional 3D extent filter (penalize oversized mismatches, e.g. 2m couch for 'vase')
            extent_penalty = 0.0
            max_ext = float(max(obj.local_extent_xyz)) if obj.local_extent_xyz else 0.0
            if expected_max_extent_m is not None and max_ext > float(expected_max_extent_m) * 1.5:
                extent_penalty = 25.0

            dist_m = None
            prox_bonus = 0.0
            if ref_xyz is not None:
                dist_m = float(
                    np.linalg.norm(np.asarray(obj.world_center_xyz) - np.asarray(ref_xyz))
                )
                prox_bonus = 2.0 / (1.0 + 0.25 * dist_m)

            total_score = max(0.0, base_sem + mv_bonus + prox_bonus + signage_bonus - extent_penalty)
            kf_best = (
                meta.last_observed_keyframe_id
                if (meta is not None and meta.last_observed_keyframe_id)
                else obj.anchor_keyframe_id
            )
            rgb_path = self.graph.keyframe_rgb_paths.get(kf_best) or self.graph.keyframe_rgb_paths.get(
                obj.anchor_keyframe_id
            )
            row: dict[str, Any] = {
                "object_id": obj.object_id,
                "label": obj.label,
                "room_id": obj.room_id,
                "floor_id": self._floor_for_object(obj),
                "keyframe_id": kf_best,
                "rgb_path": rgb_path,
                "world_xyz": [round(float(v), 3) for v in obj.world_center_xyz],
                "extent_xyz_m": [round(float(v), 3) for v in obj.local_extent_xyz],
                "observation_count": obs_cnt,
                "confidence": round(float(obj.confidence), 3),
                "coarse_score": round(total_score, 2),
                "label_score": round(lbl_score, 2),
            }
            if meta is not None:
                if meta.description:
                    row["description"] = meta.description
                if meta.attributes:
                    row["attributes"] = list(meta.attributes)
                if meta.spatial_context:
                    row["spatial_context"] = meta.spatial_context
                if meta.anchor_kind != "object":
                    row["anchor_kind"] = meta.anchor_kind
                if meta.ocr_text:
                    row["ocr_text"] = meta.ocr_text
                if meta.best_crop_path is not None:
                    row["best_crop_path"] = meta.best_crop_path
                if float(meta.best_crop_score) > 0.0:
                    row["best_crop_score"] = round(float(meta.best_crop_score), 4)
            if dist_m is not None:
                row["distance_m"] = round(dist_m, 2)
            raw_obj_hits.append((total_score, row))

        raw_obj_hits.sort(key=lambda item: (-item[0], float(item[1].get("distance_m", 0.0))))
        # Spatial NMS over all distinct 3D hypotheses BEFORE top-K display truncation
        nms_objects: list[dict[str, Any]] = []
        for _score, cand in raw_obj_hits:
            c_xyz = cand["world_xyz"]
            if any(
                abs(c_xyz[2] - prev["world_xyz"][2]) <= 0.8
                and _xy_dist(c_xyz, prev["world_xyz"]) < float(spatial_nms_m)
                for prev in nms_objects
            ):
                continue
            nms_objects.append(cand)
        top_objects = nms_objects[:k_obj]

        # --- Stage 1B: Score Keyframes (rich descriptions + surface/container priors) ---
        kf_scores: list[tuple[float, dict[str, Any]]] = []
        for kf_id, pose in self.graph.keyframe_poses.items():
            rgb_path = self.graph.keyframe_rgb_paths.get(kf_id)
            if not rgb_path:
                continue
            kmeta = self._keyframe_meta.get(kf_id)
            score = 0.0
            reasons: list[str] = []

            if kmeta is not None:
                if q_str and kmeta.scene_description:
                    s_desc = _label_match_score(q_str, kmeta.scene_description)
                    if s_desc > 0.0:
                        score += s_desc
                        reasons.append("scene_description")
                if q_str and kmeta.room_type:
                    s_room = 0.6 * _label_match_score(q_str, kmeta.room_type)
                    if s_room > 0.0:
                        score += s_room
                        reasons.append("room_type")
                if q_str and kmeta.surfaces:
                    surf_joined = " ".join(kmeta.surfaces)
                    s_surf = 0.8 * _label_match_score(q_str, surf_joined)
                    if s_surf > 0.0:
                        score += s_surf
                        reasons.append("surface_match")
                    else:
                        surf_toks = _tokenize(surf_joined)
                        if surf_toks & SUPPORT_SURFACE_KEYWORDS:
                            # Container/support surface prior for unsegmented small objects
                            score += 6.0 + min(4.0, 1.0 * len(kmeta.surfaces))
                            reasons.append("support_surface_prior")
                cos_kf = _cosine_similarity(q_emb, kmeta.embedding)
                if cos_kf is not None and cos_kf > 0.0:
                    score += 60.0 * cos_kf
                    reasons.append("visual_embedding")

            # Also reward keyframes hosting matched L2 objects or known supporting furniture
            kf_objs = [
                o
                for o in self.graph.objects.values()
                if o.anchor_keyframe_id == kf_id
                or (
                    self._object_meta.get(o.object_id) is not None
                    and self._object_meta[o.object_id].last_observed_keyframe_id == kf_id
                )
            ]
            for o in kf_objs:
                ometa = self._object_meta.get(o.object_id)
                if ometa is not None and ometa.stale and not include_stale:
                    continue
                if q_str and _label_match_score(q_str, o.label) > 0.0:
                    score += 25.0
                    if "linked_object" not in reasons:
                        reasons.append("linked_object")
                elif _tokenize(o.label) & SUPPORT_SURFACE_KEYWORDS:
                    score += 4.0
                    if "object_surface_prior" not in reasons:
                        reasons.append("object_surface_prior")

            if score <= 0.0:
                continue
            pos = pose[:3, 3]
            dist_kf = None
            if ref_xyz is not None:
                dist_kf = float(np.linalg.norm(pos - np.asarray(ref_xyz)))
                score += 1.5 / (1.0 + 0.25 * dist_kf)
            kf_entry: dict[str, Any] = {
                "keyframe_id": kf_id,
                "rgb_path": rgb_path,
                "pose_xyz": [round(float(v), 3) for v in pos],
                "coarse_score": round(score, 2),
                "match_reasons": reasons,
            }
            if kmeta is not None:
                if kmeta.room_type:
                    kf_entry["room_type"] = kmeta.room_type
                if kmeta.scene_description:
                    kf_entry["scene_description"] = kmeta.scene_description
                if kmeta.surfaces:
                    kf_entry["surfaces"] = list(kmeta.surfaces)
            if dist_kf is not None:
                kf_entry["distance_m"] = round(dist_kf, 2)
            kf_scores.append((score, kf_entry))

        kf_scores.sort(key=lambda item: (-item[0], float(item[1].get("distance_m", 0.0))))
        top_keyframes: list[dict[str, Any]] = []
        seen_kf_rgb: set[str] = set()
        for _sc, entry in kf_scores:
            if entry["rgb_path"] in seen_kf_rgb:
                continue
            seen_kf_rgb.add(entry["rgb_path"])
            top_keyframes.append(entry)
            if len(top_keyframes) >= k_kf:
                break

        # --- Stage 2: Scene-Q Temperature-Scaled Confidence Gate ---
        # Compute softmax & margin over ALL spatially-NMS'd competitors BEFORE top_k truncation.
        unverified_producers = {"opencode_vlm", "opencode_vlm_unverified"}
        if nms_objects:
            logits = np.array([float(o["coarse_score"]) / temp for o in nms_objects], dtype=np.float64)
            logits -= float(np.max(logits))
            probs = np.exp(logits)
            probs /= float(np.sum(probs))
            for obj_row, p in zip(top_objects, probs[: len(top_objects)]):
                obj_row["prob"] = round(float(p), 3)
            top1_prob = float(probs[0])
            margin = float(probs[0] - probs[1]) if len(nms_objects) >= 2 else top1_prob
            top1_obj = nms_objects[0]
            top1_score = float(top1_obj["coarse_score"])
            top1_obs = int(top1_obj.get("observation_count", 1))
            top1_conf = float(top1_obj.get("confidence", 0.0))
            top1_meta = self._object_meta.get(str(top1_obj["object_id"]))
            top1_prod = top1_meta.producer if top1_meta is not None else ""
            top1_unverified = top1_prod in unverified_producers
            needs_l3 = (
                top1_unverified
                or top1_conf < 0.65
                or top1_score < float(confidence_min_score)
                or (len(nms_objects) >= 2 and margin < float(confidence_margin_threshold))
                or (top1_obs <= 1 and float(top1_obj.get("label_score", 0.0)) < 100.0)
            )
        else:
            top1_prob = 0.0
            margin = 0.0
            needs_l3 = bool(top_keyframes)

        # Deduplicated Top-K L3 RGB paths for selective VLM / task-conditioned verification
        l3_paths: list[str] = []
        if needs_l3:
            for o in nms_objects:
                rp = o.get("rgb_path")
                if isinstance(rp, str) and rp and rp not in l3_paths:
                    l3_paths.append(rp)
                if len(l3_paths) >= max(1, int(max_l3_images)):
                    break
            if len(l3_paths) < max(1, int(max_l3_images)):
                for kf in top_keyframes:
                    rp = kf.get("rgb_path")
                    if isinstance(rp, str) and rp and rp not in l3_paths:
                        l3_paths.append(rp)
                    if len(l3_paths) >= max(1, int(max_l3_images)):
                        break

        return {
            "query": q_str,
            "map_revision": self.map_revision,
            "top_objects": top_objects,
            "top_keyframes": top_keyframes,
            "top1_prob": round(top1_prob, 3),
            "confidence_margin": round(margin, 3),
            "needs_l3_verification": bool(needs_l3),
            "l3_verify_rgb_paths": l3_paths,
            "zone_coverage": self.zone_coverage_summary(robot_xyz),
        }

    def _support_z_for_object(self, obj: ObjectNode) -> float:
        """Return navigable floor/support Z for an object (anchor KF or room centroid)."""
        kf_pose = self.graph.keyframe_poses.get(obj.anchor_keyframe_id)
        if kf_pose is not None and np.all(np.isfinite(kf_pose[:3, 3])):
            return float(kf_pose[2, 3])
        if obj.room_id and obj.room_id in self.graph.rooms:
            return float(self.graph.rooms[obj.room_id].centroid_xyz[2])
        return float(obj.world_center_xyz[2])

    support_z_for_object = _support_z_for_object

    def _floor_for_robot(self, robot_xyz: Sequence[float]) -> str | None:
        pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"), dtype=np.float64)
        if self.graph.rooms:
            best_room = min(
                self.graph.rooms.values(),
                key=lambda r: (
                    abs(float(r.centroid_xyz[2]) - float(pos[2])) > self.same_floor_dz_m,
                    float(np.linalg.norm(np.asarray(r.centroid_xyz) - pos)),
                ),
            )
            if abs(float(best_room.centroid_xyz[2]) - float(pos[2])) <= self.same_floor_dz_m:
                return best_room.floor_id
        if self.graph.floors:
            best_floor = min(
                self.graph.floors.values(),
                key=lambda f: abs(float(f.z_mean_m) - float(pos[2])),
            )
            if abs(float(best_floor.z_mean_m) - float(pos[2])) <= self.same_floor_dz_m:
                return best_floor.floor_id
        return None

    def narrative_summary(
        self,
        *,
        robot_xyz: Sequence[float] | None = None,
        target_label: str | None = None,
        memory_candidates: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Return ONE concise prose paragraph summarizing global spatial memory."""
        n_floors = len(self.graph.floors)
        n_rooms = len(self.graph.rooms)
        n_stairs = len(self.graph.stairs)
        n_doors = len(self.graph.doorways)
        active_objs = [
            obj
            for obj in self.graph.objects.values()
            if not (
                self._object_meta.get(obj.object_id) is not None
                and self._object_meta[obj.object_id].stale
            )
            and not self._is_object_in_quarantine(obj)
        ]
        active_fails = sum(1 for r in self._attempts if r.is_geographic_failure and not r.stale)

        parts: list[str] = [
            f"当前空间记忆版本 rev={self.map_revision}，已构建 {n_floors} 个楼层、"
            f"{n_rooms} 个房间/区域、{n_doors} 个门洞与 {n_stairs} 条楼梯连接，"
            f"共记录 {len(active_objs)} 个有效语义地标。"
        ]

        if robot_xyz is not None and self.graph.rooms:
            pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"))
            nearest_room = min(
                self.graph.rooms.values(),
                key=lambda r: float(np.linalg.norm(np.asarray(r.centroid_xyz) - pos)),
            )
            r_dist = float(np.linalg.norm(np.asarray(nearest_room.centroid_xyz) - pos))
            alias_str = (
                f"（{nearest_room.alias}）"
                if nearest_room.alias and nearest_room.alias != nearest_room.room_id
                else ""
            )
            parts.append(
                f"机器人当前最接近 {nearest_room.floor_id}/{nearest_room.room_id}{alias_str}"
                f"（距中心约 {r_dist:.1f} m）。"
            )

        if target_label:
            if memory_candidates is not None:
                cands = list(memory_candidates)
            elif robot_xyz is not None:
                cands = self.memory_goal_candidates(robot_xyz, target_label=target_label)
            else:
                cands = []
            if cands:
                brief = "；".join(
                    f"{c.get('id', 'M?')}: {c['label']}({c['object_id']}@{c.get('room_id') or 'open'}, "
                    f"[{c['object_xyz'][0]:.1f},{c['object_xyz'][1]:.1f},{c['object_xyz'][2]:.1f}])"
                    for c in cands[:3]
                )
                parts.append(
                    f"全局记忆中已命中与目标“{target_label}”相关的地标：{brief}。"
                )
            else:
                matched = self.l2_submap_entities(label=target_label, include_stale=False)["objects"]
                if matched:
                    brief = "；".join(
                        f"{o['label']}({o['object_id']}@{o['room_id'] or 'open'}, "
                        f"[{o['world_xyz'][0]:.1f},{o['world_xyz'][1]:.1f},{o['world_xyz'][2]:.1f}])"
                        for o in matched[:3]
                    )
                    parts.append(
                        f"全局记忆中已命中与目标“{target_label}”相关的地标：{brief}。"
                    )
                else:
                    parts.append(f"全局记忆中暂未记录与目标“{target_label}”匹配的地标，需继续探索。")
        elif active_objs:
            top_labels = sorted({o.label for o in active_objs})[:5]
            parts.append(f"代表性已记住地标包括：{', '.join(top_labels)}。")

        if active_fails > 0:
            parts.append(f"当前存在 {active_fails} 处活跃失败黑名单区域（已自动过滤高危候选）。")
        parts.append("如需查询特定房间完整物体列表、精确坐标或历史关键帧原图，请调用 query_memory 工具回想。")
        return "".join(parts)

    def memory_goal_candidates(
        self,
        robot_xyz: Sequence[float],
        *,
        target_label: str | None = None,
        standoff_m: float = 1.0,
        max_candidates: int = 3,
        approach_xy: Callable[[Sequence[float], Sequence[float]], tuple[float, float] | None]
        | None = None,
    ) -> list[dict[str, Any]]:
        """Project globally remembered target objects into safe standoff M1..M* goto candidates.

        ``approach_xy`` 为精停 profile 的实测站位投影回调；缺省时完全沿用解析退让旧行为。
        """
        pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"), dtype=np.float64)
        matches = self.l2_submap_entities(label=target_label, include_stale=False)["objects"]
        if not matches:
            return []

        ranked: list[tuple[float, float, float, dict[str, Any]]] = []
        for obj in matches:
            node = self.graph.objects.get(obj["object_id"])
            goal_z = (self._support_z_for_object(node) if node is not None
                      else float(obj["world_xyz"][2]))
            projection = project_object_xy(
                obj["world_xyz"], pos, standoff_m=standoff_m, approach_xy=approach_xy
            )
            if projection is None:
                continue
            (goal_x, goal_y), dist_to_obj = projection
            ranked.append(
                (
                    -float(obj.get("match_score", 1.0)),
                    -int(obj.get("observation_count", 1)),
                    dist_to_obj,
                    {
                        "kind": "memory_target",
                        "object_id": obj["object_id"],
                        "label": obj["label"],
                        "description": str(obj.get("description", ""))[:80],
                        "spatial_context": str(obj.get("spatial_context", ""))[:60],
                        "observation_count": int(obj.get("observation_count", 1)),
                        "room_id": obj["room_id"],
                        "keyframe_id": obj.get("keyframe_id"),
                        "xy": [round(goal_x, 2), round(goal_y, 2)],
                        "z": round(goal_z, 3),
                        "object_xyz": obj["world_xyz"],
                        "dist_m": round(dist_to_obj, 2),
                        "clearance_m": None,
                        "clearance_known": False,
                        "turn_safe": None,
                    },
                )
            )

        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        out: list[dict[str, Any]] = []
        for idx, (_, _, _, cand) in enumerate(ranked[: max(1, int(max_candidates))], start=1):
            cand["id"] = f"M{idx}"
            out.append(cand)
        return out

    # ------------------------------------------------------------------
    # Pre-STOP Geometric & Evidence Verification
    # ------------------------------------------------------------------

    def verify_stop_claim(
        self,
        robot_xyz: Sequence[float],
        *,
        target_label: str | None = None,
        target_object_id: str | None = None,
        target_room_id: str | None = None,
        stop_radius_m: float | None = None,
        require_fresh: bool = True,
        require_current_keyframe_id: str | None = None,
        allowed_aliases: Sequence[str] = (),
        excluded_producers: Iterable[str] = (),
        label_filter: Callable[[str], bool] | None = None,
    ) -> StopVerificationResult:
        """按目标形态校验停靠声明的几何接近度、同层关系与新鲜观测证据。"""
        ver, _ = self.verify_stop_claim_with_snapshot(
            robot_xyz,
            target_label=target_label,
            target_object_id=target_object_id,
            target_room_id=target_room_id,
            stop_radius_m=stop_radius_m,
            require_fresh=require_fresh,
            require_current_keyframe_id=require_current_keyframe_id,
            allowed_aliases=allowed_aliases,
            excluded_producers=excluded_producers,
            label_filter=label_filter,
        )
        return ver

    def verify_stop_claim_with_snapshot(
        self,
        robot_xyz: Sequence[float],
        *,
        target_label: str | None = None,
        target_object_id: str | None = None,
        target_room_id: str | None = None,
        stop_radius_m: float | None = None,
        require_fresh: bool = True,
        require_current_keyframe_id: str | None = None,
        allowed_aliases: Sequence[str] = (),
        excluded_producers: Iterable[str] = (),
        label_filter: Callable[[str], bool] | None = None,
        readonly: bool = False,
    ) -> tuple[StopVerificationResult, dict[str, Any]]:
        """在锁保护与修订一致性复核重试下执行停靠校验，返回同一快照的距离拆解、来源与版本号。"""
        pos = _finite_xyz(robot_xyz, "robot_xyz")
        max_dist = self.default_stop_radius_m if stop_radius_m is None else float(stop_radius_m)
        # 无论调用方是否传入 excluded_producers，默认强制拒绝未知来源 ("unknown") 的历史/缺失三元组
        excluded_set = {normalize_producer(p) for p in excluded_producers if p is not None and str(p).strip()} | {"unknown"}

        store_lock = getattr(self, "_lock", None)
        lock_ctx = store_lock if (store_lock is not None and hasattr(store_lock, "__enter__")) else nullcontext()
        max_attempts = 4
        with lock_ctx:
            for _attempt in range(max_attempts):
                rev_before = int(self.map_revision)
                ver, snap, inc_premature, inc_stale = self._verify_stop_claim_snapshot_once(
                    pos=pos,
                    snap_rev=rev_before,
                    target_label=target_label,
                    target_object_id=target_object_id,
                    target_room_id=target_room_id,
                    max_dist=max_dist,
                    require_fresh=require_fresh,
                    require_current_keyframe_id=require_current_keyframe_id,
                    allowed_aliases=allowed_aliases,
                    excluded_set=excluded_set,
                    label_filter=label_filter,
                )
                rev_after = int(self.map_revision)
                if rev_after == rev_before:
                    if not readonly:
                        if inc_stale:
                            self._stale_belief_rejects += 1
                        if inc_premature:
                            self._premature_stop_rejects += 1
                    return ver, snap

            # 连续多次读取均遭遇中途修订推进时安全拒停，绝不输出撕裂快照。
            latest_rev = int(self.map_revision)
            if not readonly:
                self._premature_stop_rejects += 1
            return StopVerificationResult(
                allowed=False,
                reason="snapshot_revision_conflict",
            ), {
                "map_revision": latest_rev,
                "matched_object_id": None,
                "distances": None,
                "range_source": None,
                "in_current_keyframe": False,
                "floor_overlap_ok": False,
            }

    def _verify_stop_claim_snapshot_once(
        self,
        *,
        pos: tuple[float, float, float],
        snap_rev: int,
        target_label: str | None,
        target_object_id: str | None,
        target_room_id: str | None,
        max_dist: float,
        require_fresh: bool,
        require_current_keyframe_id: str | None,
        allowed_aliases: Sequence[str],
        excluded_set: set[str],
        label_filter: Callable[[str], bool] | None,
    ) -> tuple[StopVerificationResult, dict[str, Any], bool, bool]:
        """无副作用执行单次停靠快照判定，返回 (结果, 快照字典, 记早停拒停, 记过期拒停)。"""
        empty_snap: dict[str, Any] = {
            "map_revision": snap_rev,
            "matched_object_id": None,
            "distances": None,
            "range_source": None,
            "in_current_keyframe": False,
            "floor_overlap_ok": False,
        }
        robot_floor = self._floor_for_robot(pos)

        def _label_allowed(cand_lbl: str, *, reference_label: str | None = None) -> bool:
            ref = target_label if target_label is not None else reference_label
            if ref is None:
                return True
            if not is_frame_label_consistent_with_target(ref, cand_lbl, allowed_aliases):
                return False
            return True if label_filter is None else bool(label_filter(cand_lbl))

        object_requested = (target_object_id is not None) or (target_label is not None)
        if object_requested:
            raw_matches: list[ObjectNode] = []
            confusable_filtered: list[ObjectNode] = []
            if target_object_id is not None:
                obj = self.graph.objects.get(target_object_id)
                if obj is not None:
                    meta = self._object_meta.get(obj.object_id)
                    if not self._is_object_refuted_for_query(obj, meta, target_label):
                        if target_label is None:
                            raw_matches.append(obj)
                        elif label_morphology_match(target_label, obj.label, allowed_aliases):
                            if _label_allowed(obj.label):
                                raw_matches.append(obj)
                            else:
                                confusable_filtered.append(obj)
            elif target_label is not None:
                for obj in list(self.graph.objects.values()):
                    if target_room_id is not None and obj.room_id != target_room_id:
                        continue
                    meta = self._object_meta.get(obj.object_id)
                    if self._is_object_refuted_for_query(obj, meta, target_label):
                        continue
                    if label_morphology_match(target_label, obj.label, allowed_aliases):
                        # 类别级候选排序前先过滤混淆复合词节点（如 bedside table 冒充 table），
                        # 使合法真餐桌不会被更近的床头柜抢占而误杀。
                        if not _label_allowed(obj.label):
                            confusable_filtered.append(obj)
                            continue
                        raw_matches.append(obj)

            if not raw_matches:
                if confusable_filtered:
                    nearest_conf = min(
                        confusable_filtered,
                        key=lambda o: float(
                            compute_stop_distances(
                                pos,
                                o.world_center_xyz,
                                extent_xyz=o.local_extent_xyz,
                                morphology=classify_target_morphology(target_label or o.label),
                                anchor_pose_wb=self.graph.keyframe_poses.get(o.anchor_keyframe_id),
                            )["effective_raw_m"]
                        ),
                    )
                    conf_dists = compute_stop_distances(
                        pos,
                        nearest_conf.world_center_xyz,
                        extent_xyz=nearest_conf.local_extent_xyz,
                        morphology=classify_target_morphology(target_label or nearest_conf.label),
                        anchor_pose_wb=self.graph.keyframe_poses.get(nearest_conf.anchor_keyframe_id),
                    )
                    ver_conf = StopVerificationResult(
                        allowed=False,
                        reason="confusable_class_override",
                        matched_object_id=nearest_conf.object_id,
                        matched_room_id=nearest_conf.room_id,
                        distance_m=float(conf_dists["effective_raw_m"]),
                        same_floor=True,
                        evidence_stale=False,
                        range_source="memory_anchor",
                    )
                    return ver_conf, {
                        "map_revision": snap_rev,
                        "matched_object_id": nearest_conf.object_id,
                        "confusable_label": str(nearest_conf.label).strip().lower(),
                        "distances": conf_dists,
                        "range_source": "memory_anchor",
                        "in_current_keyframe": False,
                        "floor_overlap_ok": False,
                    }, True, False
                return StopVerificationResult(
                    allowed=False,
                    reason="no_matching_target_in_memory",
                ), empty_snap, True, False

            verified_matches: list[ObjectNode] = []
            for obj in raw_matches:
                meta = self._object_meta.get(obj.object_id)
                if (
                    require_current_keyframe_id is not None
                    and meta is not None
                    and require_current_keyframe_id in meta.keyframe_verified_obs
                ):
                    kf_item = meta.keyframe_verified_obs[require_current_keyframe_id]
                    kf_prod = (
                        normalize_producer(kf_item[2])
                        if len(kf_item) >= 3
                        else "unknown"
                    )
                    if kf_prod in excluded_set:
                        continue
                else:
                    prod = normalize_producer(meta.producer if meta is not None else obj.producer)
                    obj_prod = normalize_producer(obj.producer)
                    if prod in excluded_set or obj_prod in excluded_set:
                        continue
                verified_matches.append(obj)

            if not verified_matches:
                return StopVerificationResult(
                    allowed=False,
                    reason="unverified_self_reported_evidence",
                ), empty_snap, True, False

            fresh_matches: list[ObjectNode] = []
            stale_matches: list[ObjectNode] = []
            for obj in verified_matches:
                meta = self._object_meta.get(obj.object_id)
                if meta is not None and meta.stale:
                    stale_matches.append(obj)
                else:
                    fresh_matches.append(obj)

            # 仅对 elevated_wall 与 flat_floor 应用 2.0m 垂直封顶，普通 standard 目标保留自定义 same_floor_dz_m。
            capped_morph_dz = min(float(self.same_floor_dz_m), ELEVATED_SAME_FLOOR_DZ_M)

            if require_fresh and not fresh_matches:
                nearest_stale = min(
                    stale_matches,
                    key=lambda o: float(
                        compute_stop_distances(
                            pos,
                            o.world_center_xyz,
                            extent_xyz=o.local_extent_xyz,
                            morphology=classify_target_morphology(target_label or o.label),
                            anchor_pose_wb=self.graph.keyframe_poses.get(o.anchor_keyframe_id),
                        )["effective_raw_m"]
                    ),
                )
                stale_morph = classify_target_morphology(target_label or nearest_stale.label)
                stale_dists = compute_stop_distances(
                    pos,
                    nearest_stale.world_center_xyz,
                    extent_xyz=nearest_stale.local_extent_xyz,
                    morphology=stale_morph,
                    anchor_pose_wb=self.graph.keyframe_poses.get(nearest_stale.anchor_keyframe_id),
                )
                dist = float(stale_dists["effective_raw_m"])
                obj_floor = self._floor_for_object(nearest_stale)
                support_z = self._support_z_for_object(nearest_stale)
                stale_dz_tol = (
                    capped_morph_dz if stale_morph in ("elevated_wall", "flat_floor") else float(self.same_floor_dz_m)
                )
                same_floor = (
                    (robot_floor == obj_floor)
                    if (robot_floor is not None and obj_floor is not None)
                    else (abs(support_z - pos[2]) <= stale_dz_tol)
                )
                meta = self._object_meta.get(nearest_stale.object_id)
                r_src = meta.range_source if meta is not None else "memory_anchor"
                return StopVerificationResult(
                    allowed=False,
                    reason="target_evidence_stale",
                    matched_object_id=nearest_stale.object_id,
                    matched_room_id=nearest_stale.room_id,
                    distance_m=dist,
                    same_floor=same_floor,
                    evidence_stale=True,
                    range_source=r_src,
                    evidence_frame=(meta.evidence_frame if meta is not None else None),
                    evidence_stamp_s=(meta.evidence_stamp_s if meta is not None else None),
                ), {
                    "map_revision": snap_rev,
                    "matched_object_id": nearest_stale.object_id,
                    "distances": stale_dists,
                    "range_source": r_src,
                    "in_current_keyframe": False,
                    "floor_overlap_ok": False,
                }, True, True

            pool = fresh_matches if require_fresh else verified_matches
            evaluated: list[
                tuple[bool, bool, float, ObjectNode, bool, bool, dict[str, Any], bool, str, str | None]
            ] = []
            for obj in pool:
                meta = self._object_meta.get(obj.object_id)
                is_stale = bool(meta.stale) if meta is not None else False
                # 将本帧传感器观测明确区分为三态：missing（确实无观测）/ consistent（标签一致）/ contradicted（可信观测明确矛盾）。
                cur_kf_state = "consistent"
                cur_kf_contradict_lbl: str | None = None
                eval_xyz = np.asarray(obj.world_center_xyz, dtype=np.float64)
                if require_current_keyframe_id is not None:
                    if meta is not None and require_current_keyframe_id in meta.keyframe_verified_obs:
                        kf_item = meta.keyframe_verified_obs[require_current_keyframe_id]
                        cur_label = str(kf_item[0] or "")
                        cur_world_xyz = kf_item[1]
                        cur_producer = (
                            normalize_producer(kf_item[2])
                            if len(kf_item) >= 3
                            else "unknown"
                        )
                        lbl_ok = _label_allowed(cur_label, reference_label=obj.label)
                        if cur_producer not in excluded_set:
                            if lbl_ok:
                                cur_kf_state = "consistent"
                                eval_xyz = np.asarray(cur_world_xyz, dtype=np.float64)
                            else:
                                cur_kf_state = "contradicted"
                                cur_kf_contradict_lbl = cur_label.strip().lower() or None
                        else:
                            cur_kf_state = "missing"
                    else:
                        cur_kf_state = "missing"
                in_cur_kf = cur_kf_state == "consistent"
                morphology = classify_target_morphology(target_label or obj.label)
                anchor_pose = self.graph.keyframe_poses.get(obj.anchor_keyframe_id)
                dist_info = compute_stop_distances(
                    pos,
                    eval_xyz,
                    extent_xyz=obj.local_extent_xyz,
                    morphology=morphology,
                    anchor_pose_wb=anchor_pose,
                )
                dist_raw = float(dist_info["effective_raw_m"])
                footprint_raw = float(dist_info["footprint_2d_raw_m"])
                dz_raw = float(dist_info["vertical_delta_raw_m"])
                obj_floor = self._floor_for_object(obj)
                support_z = self._support_z_for_object(obj)
                has_support_anchor = (obj.anchor_keyframe_id in self.graph.keyframe_poses) or bool(
                    obj.room_id and obj.room_id in self.graph.rooms
                )
                support_dz_tol = (
                    capped_morph_dz if morphology in ("elevated_wall", "flat_floor") else float(self.same_floor_dz_m)
                )
                if robot_floor is not None and obj_floor is not None:
                    same_floor = robot_floor == obj_floor
                elif has_support_anchor:
                    same_floor = abs(support_z - pos[2]) <= support_dz_tol
                elif morphology == "elevated_wall":
                    same_floor = dz_raw <= ELEVATED_SAME_FLOOR_DZ_M
                else:
                    same_floor = abs(support_z - pos[2]) <= support_dz_tol
                if morphology == "elevated_wall" and dz_raw > ELEVATED_SAME_FLOOR_DZ_M:
                    same_floor = False
                # 平铺地面目标的脚下出画足印豁免仅限 cur_kf_state=="missing"，本帧存在明确标签矛盾（如 carpet 被标为 rug）绝不放行。
                floor_overlap_ok = bool(
                    require_current_keyframe_id is not None
                    and cur_kf_state == "missing"
                    and morphology == "flat_floor"
                    and same_floor
                    and dz_raw <= capped_morph_dz
                    and footprint_raw <= min(FLOOR_FOOTPRINT_INTERSECTION_TOL_M, max_dist)
                )
                effective_cur_kf = bool(in_cur_kf or floor_overlap_ok)
                evaluated.append(
                    (
                        same_floor,
                        effective_cur_kf,
                        dist_raw,
                        obj,
                        is_stale,
                        floor_overlap_ok,
                        dist_info,
                        in_cur_kf,
                        cur_kf_state,
                        cur_kf_contradict_lbl,
                    )
                )

            evaluated.sort(key=lambda item: (not item[0], not item[1], item[2]))
            (
                same_floor,
                effective_cur_kf,
                best_dist,
                best_obj,
                is_stale,
                floor_overlap_ok,
                best_dists,
                raw_in_cur_kf,
                best_kf_state,
                best_contradict_lbl,
            ) = evaluated[0]
            meta = self._object_meta.get(best_obj.object_id)
            r_src = (
                "floor_footprint_overlap"
                if floor_overlap_ok
                else (meta.range_source if meta is not None else "memory_anchor")
            )
            ev_frame = meta.evidence_frame if meta is not None else None
            ev_stamp = meta.evidence_stamp_s if meta is not None else None
            snap_out: dict[str, Any] = {
                "map_revision": snap_rev,
                "matched_object_id": best_obj.object_id,
                "distances": best_dists,
                "range_source": r_src,
                "in_current_keyframe": raw_in_cur_kf,
                "current_keyframe_obs_state": best_kf_state,
                "floor_overlap_ok": floor_overlap_ok,
            }
            if best_contradict_lbl is not None:
                snap_out["confusable_label"] = best_contradict_lbl

            if not same_floor:
                return StopVerificationResult(
                    allowed=False,
                    reason="different_floor_z_mismatch",
                    matched_object_id=best_obj.object_id,
                    matched_room_id=best_obj.room_id,
                    distance_m=best_dist,
                    same_floor=False,
                    evidence_stale=is_stale,
                    range_source=r_src,
                    evidence_frame=ev_frame,
                    evidence_stamp_s=ev_stamp,
                ), snap_out, True, False
            if require_current_keyframe_id is not None and not effective_cur_kf:
                return StopVerificationResult(
                    allowed=False,
                    reason="requires_current_frame_visual_confirmation",
                    matched_object_id=best_obj.object_id,
                    matched_room_id=best_obj.room_id,
                    distance_m=best_dist,
                    same_floor=True,
                    evidence_stale=is_stale,
                    range_source=r_src,
                    evidence_frame=ev_frame,
                    evidence_stamp_s=ev_stamp,
                ), snap_out, True, False
            if best_dist > max_dist:
                return StopVerificationResult(
                    allowed=False,
                    reason="target_beyond_stop_radius",
                    matched_object_id=best_obj.object_id,
                    matched_room_id=best_obj.room_id,
                    distance_m=best_dist,
                    same_floor=True,
                    evidence_stale=is_stale,
                    range_source=r_src,
                    evidence_frame=ev_frame,
                    evidence_stamp_s=ev_stamp,
                ), snap_out, True, False
            return StopVerificationResult(
                allowed=True,
                reason="verified_object_proximity",
                matched_object_id=best_obj.object_id,
                matched_room_id=best_obj.room_id,
                distance_m=best_dist,
                same_floor=True,
                evidence_stale=is_stale,
                range_source=r_src,
                evidence_frame=ev_frame,
                evidence_stamp_s=ev_stamp,
            ), snap_out, False, False

        if target_room_id is not None and target_room_id in self.graph.rooms:
            room = self.graph.rooms[target_room_id]
            dist = float(np.linalg.norm(np.asarray(room.centroid_xyz) - np.asarray(pos)))
            same_floor = abs(float(room.centroid_xyz[2]) - pos[2]) <= self.same_floor_dz_m
            room_half_diag = 0.5 * float(
                np.linalg.norm(
                    np.asarray(room.bounds_max_xyz[:2]) - np.asarray(room.bounds_min_xyz[:2])
                )
            )
            room_snap = {**empty_snap, "range_source": "room_occupancy"}
            if same_floor and dist <= max(max_dist, room_half_diag):
                return StopVerificationResult(
                    allowed=True,
                    reason="verified_room_occupancy",
                    matched_room_id=room.room_id,
                    distance_m=dist,
                    same_floor=True,
                    evidence_stale=False,
                    range_source="room_occupancy",
                ), room_snap, False, False
            return StopVerificationResult(
                allowed=False,
                reason=("different_floor_z_mismatch" if not same_floor else "outside_target_room"),
                matched_room_id=room.room_id,
                distance_m=dist,
                same_floor=same_floor,
                evidence_stale=False,
                range_source="room_occupancy",
            ), room_snap, True, False

        return StopVerificationResult(
            allowed=False,
            reason="no_matching_target_in_memory",
        ), empty_snap, True, False
