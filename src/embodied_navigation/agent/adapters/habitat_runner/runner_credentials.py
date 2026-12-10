"""核验凭据签发与撤销、检测-对象唯一归属、多模态匹配及同帧显式反证判定。"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
from embodied_navigation.agent.contracts.tools import capabilities_for
from embodied_navigation.agent.tools.embodied_tools.navigation import resolve_target_reference
from embodied_navigation.agent.tools.stop_pipeline.types import StopClaim, optional_score
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    classify_target_morphology,
    confusable_sets_for_target,
    is_confusable_label,
    label_morphology_match,
    normalize_label_tokens,
)


_FAILED_TOOL_STATUSES: frozenset[str] = frozenset(
    {
        "error",
        "failed",
        "blocked",
        "blocked_by_blacklist",
        "out_of_map",
        "invalid",
        "refute_blocked_unverified",
        "rejected",
    }
)


_OWNERSHIP_AMBIGUITY_MARGIN_M = 0.25


_MODAL_SIMILARITY_MIN = 0.55


_BASIC_COLOR_WORDS: frozenset[str] = frozenset(
    {
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "brown",
        "gray",
        "grey",
        "orange",
        "purple",
        "pink",
        "beige",
        "tan",
        "gold",
        "silver",
        "navy",
        "teal",
        "cyan",
        "maroon",
    }
)


_DESC_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "near",
        "next",
        "beside",
        "this",
        "that",
        "these",
        "those",
        "is",
        "are",
        "be",
        "and",
        "or",
        "find",
        "go",
        "stop",
        "approach",
        "locate",
        "target",
        "object",
        "instance",
        "exact",
        "within",
        "meter",
        "meters",
        "m",
    }
)


_ATTR_SYNONYM_MAP: dict[str, str] = {
    "grey": "gray",
    "wood": "wooden",
    "timber": "wooden",
    "oak": "wooden",
    "walnut": "wooden",
    "metallic": "metal",
    "steel": "metal",
    "iron": "metal",
    "aluminum": "metal",
    "aluminium": "metal",
    "brass": "metal",
    "chrome": "metal",
    "cloth": "fabric",
    "upholstered": "fabric",
    "velvet": "fabric",
    "linen": "fabric",
    "cotton": "fabric",
    "suede": "fabric",
    "faux": "leather",
    "marble": "stone",
    "granite": "stone",
    "porcelain": "ceramic",
    "rattan": "wicker",
    "circular": "round",
    "rect": "rectangular",
    "tiny": "small",
    "mini": "small",
    "compact": "small",
    "big": "large",
    "huge": "large",
    "oversized": "large",
    "high": "tall",
    "low": "short",
    "thin": "narrow",
    "antique": "vintage",
}


_MUTUALLY_EXCLUSIVE_ATTR_GROUPS: tuple[frozenset[str], ...] = (
    # 颜色互斥群
    frozenset(
        {
            "red",
            "blue",
            "green",
            "yellow",
            "black",
            "white",
            "brown",
            "gray",
            "orange",
            "purple",
            "pink",
            "beige",
            "tan",
            "gold",
            "silver",
            "navy",
            "teal",
            "cyan",
            "maroon",
        }
    ),
    # 材质互斥群（如 wooden vs metal/plastic/glass/fabric/leather）
    frozenset(
        {
            "wooden",
            "metal",
            "plastic",
            "glass",
            "fabric",
            "leather",
            "wicker",
            "stone",
            "ceramic",
            "bamboo",
            "concrete",
            "brick",
            "cardboard",
            "paper",
        }
    ),
    # 图案互斥群
    frozenset({"striped", "plaid", "checkered", "floral", "spotted", "polka", "solid", "plain"}),
    # 形状互斥群
    frozenset({"round", "oval", "square", "rectangular", "triangular", "hexagonal", "curved"}),
    # 尺寸/高矮/宽窄/开合/风格极性互斥群
    frozenset({"small", "large"}),
    frozenset({"tall", "short"}),
    frozenset({"wide", "narrow"}),
    frozenset({"long", "short"}),
    frozenset({"open", "closed"}),
    frozenset({"modern", "vintage"}),
    frozenset({"folding", "fixed"}),
    frozenset({"swivel", "stationary"}),
)


_ALL_DISCRIMINATING_ATTRS: frozenset[str] = frozenset().union(*_MUTUALLY_EXCLUSIVE_ATTR_GROUPS)


_NEIGHBOR_SPATIAL_CLAUSE_RE = re.compile(
    r"\b(?:next\s+to|beside|near|nearby|behind|in\s+front\s+of|on\s+top\s+of|"
    r"underneath|under|beneath|below|above|over|against|alongside|between|"
    r"across\s+from|by\s+(?:a|an|the))\b.*$",
    flags=re.IGNORECASE,
)


def resolve_finish_claimed_oid(
    daemon: Any, target_label: str, args_map: Mapping[str, Any]
) -> tuple[str | None, str | None]:
    """用规范声明的引用核对已签发凭据，保持相同实例的不同别名等价。"""
    claim = StopClaim.from_arguments(args_map)
    if not claim.references:
        return None, None
    candidates = daemon.current_candidates(target_label)
    resolved = set()
    for key, raw in claim.references:
        info = resolve_target_reference(
            daemon,
            object_id=raw if key != "target_id" else None,
            target_id=raw if key == "target_id" else None,
            candidates=candidates,
            target_label=target_label,
        )
        resolved.add(str(info.get("resolved_object_id") or raw).strip())
    if len(resolved) > 1:
        return None, "conflicting_target_references"
    return resolved.pop(), None


def _confusables_for_target_with_base(target_category: str) -> frozenset[str]:
    """统一委托 retrieval.confusable_sets_for_target，同时覆盖 CONFUSABLE_FOR_TARGET 与 COMPETING_LABEL_GROUPS。"""
    _target_norm, conf_set, competing_labels = confusable_sets_for_target(target_category)
    return frozenset(conf_set | competing_labels)


def _is_confusable_label_for_target(label: str, target_category: str) -> bool:
    """统一委托 retrieval.is_confusable_label 判定高混淆与同组竞争标签（如 pillow vs cushion）。"""
    lbl = str(label or "").strip()
    if not lbl:
        return False
    return bool(is_confusable_label(target_category, lbl))


def _det_has_competing_candidate_score(det: Any, target_category: str) -> bool:
    """检查单条检测自身的 candidate_scores 是否存在与目标竞争的高置信度混淆标签（对齐正式停门 -0.08 判据）。"""
    cand_scores = getattr(det, "candidate_scores", None)
    if cand_scores is None and isinstance(det, Mapping):
        cand_scores = det.get("candidate_scores")
    if not isinstance(cand_scores, Mapping) or not cand_scores:
        return False
    det_score = optional_score(det.get("score") if isinstance(det, Mapping) else getattr(det, "score", None))
    for clbl, csc in cand_scores.items():
        if not _is_confusable_label_for_target(str(clbl), target_category):
            continue
        try:
            score_val = float(csc)
        except (TypeError, ValueError):
            continue
        if det_score is None or score_val >= det_score - 0.08:
            return True
    return False


def has_competing_confusor_detection(
    detections: Sequence[Any],
    target_category: str,
    best_target_score: float,
) -> bool:
    """判定当前帧是否存在足以构成反证的高置信度混淆类别检测或单检测内部竞争分，用于 finish_latch 武装与解除。"""
    confusables = _confusables_for_target_with_base(target_category)
    if not confusables:
        return False
    for det in detections or ():
        if bool(getattr(det, "abstain", False)):
            continue
        lbl = str(getattr(det, "label", "") or "").strip()
        if not lbl:
            continue
        if label_morphology_match(target_category, lbl) and not _is_confusable_label_for_target(
            lbl, target_category
        ):
            if _det_has_competing_candidate_score(det, target_category):
                return True
            continue
        sc = optional_score(getattr(det, "score", None))
        if sc is None or sc < max(0.35, float(best_target_score) - 0.10):
            continue
        if _is_confusable_label_for_target(lbl, target_category):
            return True
    return False


def matching_target_detections(
    detections: Sequence[Any],
    target_category: str,
    *,
    min_score: float = 0.25,
) -> list[Any]:
    """筛出当前帧中非 abstain、非混淆、达置信度且形态学匹配当前目标类别的检测列表。"""
    matched: list[Any] = []
    for det in detections or ():
        if bool(getattr(det, "abstain", False)):
            continue
        score = optional_score(getattr(det, "score", None))
        if score is None or score < float(min_score):
            continue
        lbl = str(getattr(det, "label", "") or "").strip()
        if (
            lbl
            and label_morphology_match(target_category, lbl)
            and not _is_confusable_label_for_target(lbl, target_category)
            and not _det_has_competing_candidate_score(det, target_category)
        ):
            matched.append(det)
    return matched


def _pixel_hits_detection(
    det: Any,
    u: float,
    v: float,
    *,
    require_mask: bool = True,
) -> bool:
    """判定点击像素 (u, v) 是否真正落入该目标检测的有效二维掩码内；要求掩码时绝不回退整框背景像素。"""
    mask = getattr(det, "mask", None)
    if mask is not None and hasattr(mask, "shape") and len(mask.shape) >= 2:
        h, w = int(mask.shape[0]), int(mask.shape[1])
        if h <= 0 or w <= 0:
            return False
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.ndim > 2:
            mask_arr = np.any(mask_arr, axis=-1)
        if not bool(np.any(mask_arr)):
            return False
        ix = int(round(u))
        iy = int(round(v))
        if 0 <= iy < h and 0 <= ix < w:
            return bool(mask_arr[iy, ix])
        return False
    if require_mask:
        return False
    box = getattr(det, "box_xyxy", None)
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        x1, y1, x2, y2 = [float(val) for val in box[:4]]
        return x1 <= u <= x2 and y1 <= v <= y2
    return False


def _safe_xyz_tuple(raw: Any) -> tuple[float, float, float] | None:
    """将三维坐标安全转换为有限浮点三元组，非法输入返回 None。"""
    if raw is None:
        return None
    try:
        arr = [float(raw[0]), float(raw[1]), float(raw[2])]
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in arr):
        return None
    return (arr[0], arr[1], arr[2])


def is_object_belief_active_for_target(
    daemon: Any,
    object_id: str | None,
    target_category: str,
) -> bool:
    """校验对象在当前记忆图中存在、未被标记 stale/refuted，且当前标签与目标一致且非混淆类。"""
    oid = str(object_id or "").strip()
    if not oid or daemon is None:
        return False
    memory = getattr(daemon, "memory", None)
    objects_map = getattr(getattr(memory, "graph", None), "objects", None)
    if not isinstance(objects_map, dict) or oid not in objects_map:
        return False
    node = objects_map[oid]
    meta_map = getattr(memory, "_object_meta", None)
    meta = meta_map.get(oid) if isinstance(meta_map, dict) else None
    if meta is not None:
        if bool(getattr(meta, "stale", False)):
            return False
        if str(getattr(meta, "epistemic_status", "") or "").strip().lower() == "refuted":
            return False
        refuted_fn = getattr(memory, "_is_object_refuted_for_query", None)
        if callable(refuted_fn) and bool(refuted_fn(node, meta, target_category)):
            return False
    lbl = str(getattr(node, "label", "") or "").strip()
    if not lbl or not label_morphology_match(target_category, lbl):
        return False
    if _is_confusable_label_for_target(lbl, target_category):
        return False
    return True


def _detection_world_xyz(
    daemon: Any,
    det: Any,
    kf_id: str | None,
) -> tuple[float, float, float] | None:
    """使用关键帧位姿（或当前帧位姿）将检测局部坐标 local_xyz 变换到世界系；无有效检测坐标时返回 None。"""
    local = _safe_xyz_tuple(
        det.get("local_xyz") if isinstance(det, Mapping) else getattr(det, "local_xyz", None)
    )
    if local is None:
        return None
    memory = getattr(daemon, "memory", None) if daemon is not None else None
    kf_poses = getattr(getattr(memory, "graph", None), "keyframe_poses", None)
    kf_pose = kf_poses.get(kf_id) if (isinstance(kf_poses, dict) and kf_id) else None
    if kf_pose is not None:
        try:
            pose_arr = np.asarray(kf_pose, dtype=np.float64)
            if pose_arr.shape == (4, 4) and bool(np.all(np.isfinite(pose_arr))):
                w_pt = pose_arr[:3, :3] @ np.asarray(local, dtype=np.float64) + pose_arr[:3, 3]
                return (float(w_pt[0]), float(w_pt[1]), float(w_pt[2]))
        except (TypeError, ValueError):
            pass
    if daemon is not None and callable(getattr(daemon, "agent_pose", None)):
        try:
            r_mem, yaw_rad, _ = daemon.agent_pose()
            rob = _safe_xyz_tuple(r_mem)
            if rob is not None and math.isfinite(float(yaw_rad)):
                cos_y = math.cos(float(yaw_rad))
                sin_y = math.sin(float(yaw_rad))
                return (
                    rob[0] + cos_y * local[0] - sin_y * local[1],
                    rob[1] + sin_y * local[0] + cos_y * local[1],
                    rob[2] + local[2],
                )
        except Exception:
            return None
    return None


def _object_anchor_world_xyz(daemon: Any, oid: str, kf_id: str | None) -> tuple[float, float, float] | None:
    """读取对象在当前关键帧（优先）或全局记忆中的世界坐标。"""
    memory = getattr(daemon, "memory", None) if daemon is not None else None
    objects_map = getattr(getattr(memory, "graph", None), "objects", None)
    if not isinstance(objects_map, dict) or oid not in objects_map:
        return None
    node = objects_map[oid]
    meta_map = getattr(memory, "_object_meta", None)
    meta = meta_map.get(oid) if isinstance(meta_map, dict) else None
    if (
        kf_id
        and meta is not None
        and isinstance(getattr(meta, "keyframe_verified_obs", None), dict)
        and kf_id in meta.keyframe_verified_obs
    ):
        item = meta.keyframe_verified_obs[kf_id]
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            xyz = _safe_xyz_tuple(item[1])
            if xyz is not None:
                return xyz
    return _safe_xyz_tuple(getattr(node, "world_center_xyz", None))


def _resolve_unique_object_by_world_xyz(
    daemon: Any,
    target_category: str,
    *,
    kf_id: str | None,
    query_xyz: tuple[float, float, float],
) -> str | None:
    """按检测/像素三维世界坐标在全部同类记忆对象（含 stale/refuted 竞争者）中寻找唯一归属对象，绝不回退机器人位置。"""
    memory = getattr(daemon, "memory", None) if daemon is not None else None
    objects_map = getattr(getattr(memory, "graph", None), "objects", None)
    if not isinstance(objects_map, dict) or not objects_map:
        return None
    hits: list[tuple[float, str]] = []
    for oid, node in objects_map.items():
        lbl = str(getattr(node, "label", "") or "").strip()
        if not lbl or not label_morphology_match(target_category, lbl):
            continue
        if _is_confusable_label_for_target(lbl, target_category):
            continue
        anchor_xyz = _object_anchor_world_xyz(daemon, oid, kf_id)
        if anchor_xyz is None:
            continue
        ext = _safe_xyz_tuple(getattr(node, "local_extent_xyz", (0.0, 0.0, 0.0))) or (0.0, 0.0, 0.0)
        tol_xy = max(0.75, 0.5 * max(abs(ext[0]), abs(ext[1])) + 0.35)
        tol_z = max(0.65, 0.5 * abs(ext[2]) + 0.35)
        xy_d = math.hypot(query_xyz[0] - anchor_xyz[0], query_xyz[1] - anchor_xyz[1])
        z_d = abs(query_xyz[2] - anchor_xyz[2])
        if xy_d <= tol_xy and z_d <= tol_z:
            hits.append((math.dist(query_xyz, anchor_xyz), str(oid)))
    if not hits:
        return None
    hits.sort(key=lambda item: item[0])
    if len(hits) >= 2 and (hits[1][0] - hits[0][0]) <= _OWNERSHIP_AMBIGUITY_MARGIN_M:
        return None
    best_oid = hits[0][1]
    if not is_object_belief_active_for_target(daemon, best_oid, target_category):
        return None
    return best_oid


def resolve_unique_detection_object_id(
    daemon: Any,
    target_category: str,
    *,
    kf_id: str | None,
    det: Any = None,
    world_xyz: Sequence[float] | None = None,
    explicit_object_id: str | None = None,
) -> str | None:
    """按显式归属、因果账本本帧入库边及检测/像素三维坐标做联合唯一归属；提供 world_xyz 时必复核其一致性。"""
    if daemon is None:
        return None

    arg_wxyz = _safe_xyz_tuple(world_xyz)
    oid_from_arg: str | None = None
    if arg_wxyz is not None:
        oid_from_arg = _resolve_unique_object_by_world_xyz(
            daemon, target_category, kf_id=kf_id, query_xyz=arg_wxyz
        )
        # 显式传入像素三维点却无法唯一归属任何有效同类对象时直接拒签，绝不跳过像素深度复核
        if oid_from_arg is None:
            return None

    # 1) 显式 object_id 优先且严格校验：非法/已反证/与像素三维归属冲突时一律拒绝
    cand_explicit = str(explicit_object_id or "").strip()
    if not cand_explicit and det is not None:
        raw_det_oid = (
            det.get("object_id") or det.get("matched_object_id")
            if isinstance(det, Mapping)
            else (getattr(det, "object_id", None) or getattr(det, "matched_object_id", None))
        )
        cand_explicit = str(raw_det_oid or "").strip()
    if cand_explicit:
        if not is_object_belief_active_for_target(daemon, cand_explicit, target_category):
            return None
        if oid_from_arg is not None and cand_explicit != oid_from_arg:
            return None
        return cand_explicit

    # 2) 本帧因果账本精确入库/重关联匹配：按 (observation_id == kf_id, local_center_xyz) 反查唯一 instance_id
    det_local = (
        _safe_xyz_tuple(det.get("local_xyz") if isinstance(det, Mapping) else getattr(det, "local_xyz", None))
        if det is not None
        else None
    )
    ledger = getattr(daemon, "causal_ledger", None)
    if det_local is not None and kf_id and ledger is not None:
        links = getattr(ledger, "_instance_links", None)
        if isinstance(links, dict):
            matched_inst_ids: set[str] = set()
            for lnk in links.values():
                if str(getattr(lnk, "observation_id", "") or "") != str(kf_id):
                    continue
                if getattr(lnk, "existence_status", None) == "identity_swapped":
                    continue
                lnk_lbl = str(getattr(lnk, "label", "") or "").strip()
                if not lnk_lbl or not label_morphology_match(target_category, lnk_lbl):
                    continue
                lnk_local = _safe_xyz_tuple(getattr(lnk, "local_center_xyz", None))
                if lnk_local is not None and math.dist(det_local, lnk_local) <= 0.15:
                    inst_id = str(getattr(lnk, "instance_id", "") or "").strip()
                    if inst_id:
                        matched_inst_ids.add(inst_id)
            if len(matched_inst_ids) == 1:
                only_oid = next(iter(matched_inst_ids))
                if not is_object_belief_active_for_target(daemon, only_oid, target_category):
                    return None
                # 即使存在入库边，若同时给定了像素 3D 坐标且属于另一实例，绝不提前放行错实例
                if oid_from_arg is not None and only_oid != oid_from_arg:
                    return None
                return only_oid
            if len(matched_inst_ids) > 1:
                return None

    # 3) 基于检测/像素三维世界坐标唯一空间归属（严禁使用机器人位置补选近邻对象）
    det_wxyz = _detection_world_xyz(daemon, det, kf_id) if det is not None else None
    oid_from_det = (
        _resolve_unique_object_by_world_xyz(daemon, target_category, kf_id=kf_id, query_xyz=det_wxyz)
        if det_wxyz is not None
        else None
    )
    if det_wxyz is not None and arg_wxyz is not None:
        if oid_from_det is None or oid_from_arg is None or oid_from_det != oid_from_arg:
            return None
        return oid_from_det
    if det_wxyz is not None:
        return oid_from_det
    if arg_wxyz is not None:
        return oid_from_arg
    return None


def _cosine_sim(vec_a: Sequence[float] | None, vec_b: Sequence[float] | None) -> float | None:
    """计算两个有限实数向量的余弦相似度；维度不匹配或零向量返回 None。"""
    if vec_a is None or vec_b is None:
        return None
    try:
        a = np.asarray(vec_a, dtype=np.float64).ravel()
        b = np.asarray(vec_b, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if a.size == 0 or a.size != b.size:
        return None
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return float(np.dot(a, b) / (na * nb))


def load_rgb_array(img_path: Path | str | None) -> np.ndarray | None:
    """安全加载 RGB 图像为 HxWx3 uint8 数组，文件缺失或解码失败返回 None。"""
    if img_path is None:
        return None
    try:
        p = Path(img_path)
        if not p.is_file():
            return None
        from PIL import Image

        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] > 0 and arr.shape[1] > 0:
            return arr
    except Exception:
        return None
    return None


def resolve_localized_reference_crop(
    ref_rgb: np.ndarray,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> tuple[np.ndarray, np.ndarray] | None:
    """严格唯一定位参考图中的目标前景区域；多实例同类歧义或无明确前景来源时一律保守返回 None。"""
    rh, rw = int(ref_rgb.shape[0]), int(ref_rgb.shape[1])
    if rh <= 0 or rw <= 0:
        return None
    # 1) 优先使用显式参考目标前景掩码
    if reference_image_mask is not None:
        rm = np.asarray(reference_image_mask, dtype=bool)
        if rm.ndim > 2:
            rm = np.any(rm, axis=-1)
        if rm.shape[:2] == (rh, rw) and bool(np.any(rm)):
            return ref_rgb[rm].astype(np.float64), rm
        return None

    # 2) 无显式掩码时，仅当视觉分割在参考图中唯一命中 1 个目标类别前景掩码时才采信（多实例同类歧义一律返回 None）
    vclient = getattr(daemon, "vision_client", None) if daemon is not None else None
    if (
        vclient is not None
        and target_category
        and callable(getattr(vclient, "segment_text", None))
    ):
        try:
            ref_dets = vclient.segment_text(
                ref_rgb,
                [target_category],
                score_threshold=0.25,
                max_detections=8,
                include_masks=True,
            )
            plausible_count = 0
            valid_masks: list[np.ndarray] = []
            for rd in ref_dets or ():
                rlbl = str(getattr(rd, "label", "") or "").strip()
                if not rlbl or not label_morphology_match(target_category, rlbl):
                    continue
                if _is_confusable_label_for_target(rlbl, target_category):
                    continue
                if bool(getattr(rd, "abstain", False)):
                    continue
                rsc = optional_score(getattr(rd, "score", None))
                rbox = getattr(rd, "box_xyxy", None)
                has_valid_box = (
                    isinstance(rbox, (list, tuple))
                    and len(rbox) >= 4
                    and float(rbox[2]) > float(rbox[0])
                    and float(rbox[3]) > float(rbox[1])
                )
                rmask = getattr(rd, "mask", None)
                has_valid_mask = False
                rm_arr: np.ndarray | None = None
                if rmask is not None:
                    rm_arr = np.asarray(rmask, dtype=bool)
                    if rm_arr.ndim > 2:
                        rm_arr = np.any(rm_arr, axis=-1)
                    has_valid_mask = bool(rm_arr.shape[:2] == (rh, rw) and bool(np.any(rm_arr)))
                # 先统计全部有依据的同类候选实例（含仅有有效框而缺掩码的候选），避免因另一实例缺掩码而丢失歧义
                if has_valid_mask or has_valid_box or (rsc is not None and rsc >= 0.25):
                    plausible_count += 1
                if has_valid_mask and rm_arr is not None:
                    valid_masks.append(rm_arr)
            if plausible_count == 1 and len(valid_masks) == 1:
                return ref_rgb[valid_masks[0]].astype(np.float64), valid_masks[0]
        except Exception:
            pass

    # 无显式参考前景掩码且无法唯一分割定位参考目标时，严禁拿整图或最高分干扰实例冒充目标前景，保守返回 None
    return None


def _extract_reference_foreground_pixels(
    ref_rgb: np.ndarray,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> np.ndarray | None:
    """提取参考图中唯一精确定位的目标前景像素；归属不明或背景主导时返回 None 暂缓签发。"""
    loc = resolve_localized_reference_crop(
        ref_rgb,
        reference_image_mask=reference_image_mask,
        daemon=daemon,
        target_category=target_category,
    )
    return loc[0] if loc is not None else None


def save_localized_reference_crop(
    ref_rgb: np.ndarray,
    fg_mask: np.ndarray,
    ref_path: Path | str,
) -> Path | None:
    """按唯一前景掩码裁切并屏蔽背景后落盘，确保参考图嵌入仅编码目标自身而非整图干扰实例。"""
    ys, xs = np.where(fg_mask)
    if ys.size == 0 or xs.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = ref_rgb[y0:y1, x0:x1].copy()
    sub_mask = fg_mask[y0:y1, x0:x1]
    crop[~sub_mask] = 0
    src_p = Path(ref_path)
    crop_p = src_p.with_name(f"{src_p.stem}_localized_crop.png")
    try:
        from PIL import Image

        Image.fromarray(crop.astype(np.uint8), mode="RGB").save(crop_p)
        return crop_p
    except Exception:
        return None


def _masked_rgb_matches_reference(
    ref_path: Path | str | None,
    cur_rgb_path: Path | str | None,
    mask: Any,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> bool | None:
    """基于参考图目标前景与当前帧目标掩码前景的颜色色度与亮度对比，判定参考图实例匹配（无法分离前景返回 None）。"""
    if mask is None or ref_path is None or cur_rgb_path is None:
        return None
    ref_rgb = load_rgb_array(ref_path)
    cur_rgb = load_rgb_array(cur_rgb_path)
    if ref_rgb is None or cur_rgb is None:
        return None
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim > 2:
        mask_arr = np.any(mask_arr, axis=-1)
    if mask_arr.shape[:2] != cur_rgb.shape[:2] or not bool(np.any(mask_arr)):
        return None
    det_px = cur_rgb[mask_arr].astype(np.float64)
    ref_px = _extract_reference_foreground_pixels(
        ref_rgb,
        reference_image_mask=reference_image_mask,
        daemon=daemon,
        target_category=target_category,
    )
    if det_px.size == 0 or ref_px is None or ref_px.size == 0:
        return None

    ref_mean = ref_px.mean(axis=0)
    det_mean = det_px.mean(axis=0)
    rgb_cos = _cosine_sim(ref_mean, det_mean)
    if rgb_cos is None:
        return None
    ref_sum = float(np.sum(ref_mean)) + 1e-6
    det_sum = float(np.sum(det_mean)) + 1e-6
    chroma_l1 = float(np.sum(np.abs((ref_mean / ref_sum) - (det_mean / det_sum))))
    lum_diff = abs(float(np.mean(ref_mean)) - float(np.mean(det_mean))) / 255.0
    return bool(rgb_cos >= 0.88 and chroma_l1 <= 0.30 and lum_diff <= 0.35)


def _strip_neighbor_spatial_clauses(text: str) -> str:
    """剥离自然句中指向邻物的空间介词从句（如 'next to a wooden table'），防止邻物属性污染目标自身材质与颜色。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    return _NEIGHBOR_SPATIAL_CLAUSE_RE.sub("", cleaned).strip(" ,.;:")


def _canonicalize_attr_tokens(tokens: Sequence[str]) -> list[str]:
    """将颜色、材质、形状与尺寸等属性词归一化为规范词根，便于做显式互斥反证校验。"""
    return [_ATTR_SYNONYM_MAP.get(t, t) for t in tokens]


def _masked_rgb_matches_color(
    cur_rgb_path: Path | str | None,
    mask: Any,
    color_word: str,
) -> bool | None:
    """按掩码前景像素均值校验基础颜色词（如 red/blue/green/black/white），无法判定返回 None。"""
    if mask is None or cur_rgb_path is None:
        return None
    cur_rgb = load_rgb_array(cur_rgb_path)
    if cur_rgb is None:
        return None
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim > 2:
        mask_arr = np.any(mask_arr, axis=-1)
    if mask_arr.shape[:2] != cur_rgb.shape[:2] or not bool(np.any(mask_arr)):
        return None
    px = cur_rgb[mask_arr].astype(np.float64)
    if px.size == 0:
        return None
    r, g, b = [float(v) for v in px.mean(axis=0)]
    cw = color_word.strip().lower()
    if cw == "red":
        return bool(r >= 110.0 and r > g + 35.0 and r > b + 35.0)
    if cw == "blue":
        return bool(b >= 110.0 and b > r + 35.0 and b > g + 35.0)
    if cw == "green":
        return bool(g >= 100.0 and g > r + 30.0 and g > b + 30.0)
    if cw == "yellow":
        return bool(r >= 130.0 and g >= 130.0 and b <= min(r, g) - 45.0)
    if cw == "white":
        return bool(min(r, g, b) >= 185.0 and (max(r, g, b) - min(r, g, b)) <= 35.0)
    if cw == "black":
        return bool(max(r, g, b) <= 65.0)
    if cw in ("gray", "grey"):
        return bool(65.0 < (r + g + b) / 3.0 < 195.0 and (max(r, g, b) - min(r, g, b)) <= 28.0)
    return None


def _get_instance_embedding(daemon: Any, verified_object_id: str, det: Any = None) -> Sequence[float] | None:
    """优先提取当前检测裁切向量，其次提取绑定对象元数据或因果账本中的外观特征向量。"""
    det_emb = getattr(det, "embedding", None) if det is not None else None
    if det_emb is not None:
        return det_emb
    if daemon is None:
        return None
    memory = getattr(daemon, "memory", None)
    meta_map = getattr(memory, "_object_meta", None) if memory is not None else None
    meta = meta_map.get(verified_object_id) if isinstance(meta_map, dict) else None
    if meta is not None and getattr(meta, "embedding", None) is not None:
        return meta.embedding
    return None


def _verify_instance_modality_match(
    *,
    goal_modality: str,
    daemon: Any,
    target_category: str,
    verified_object_id: str,
    det: Any = None,
    matched_item: Mapping[str, Any] | None = None,
    payload: Mapping[str, Any] | None = None,
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_mask: Any = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    min_det_score: float = 0.25,
) -> bool:
    """针对 image 与 description 模态消费绑定该实例的参考图/属性匹配证据；显式属性矛盾或缺乏正向匹配一律闭门拒签。"""
    modality_norm = str(goal_modality or "object").strip().lower()
    if modality_norm not in ("image", "description"):
        return True

    # 1) 显式模态回执校验：负向标志一律否决；正向肯定必须严格匹配当前目标模态、帧、对象 ID 与检测 ID 归属
    cur_kf_for_modal = str(getattr(daemon, "current_kf_id", "") or "").strip() if daemon is not None else ""
    cur_det_id_for_modal = str(getattr(det, "det_id", "") or "").strip() if det is not None else ""
    modal_bool_keys = (
        ("modality_matched", "reference_image_matched")
        if modality_norm == "image"
        else ("modality_matched", "description_matched")
    )
    modal_score_keys = (
        ("reference_image_score",)
        if modality_norm == "image"
        else ("description_match_score",)
    )
    payload_dets_len = (
        len(payload.get("detections"))
        if isinstance(payload, Mapping) and isinstance(payload.get("detections"), Sequence)
        else 0
    )

    def _explicit_receipt_bound_to_instance(src: Mapping[str, Any], *, is_whole_payload: bool) -> bool:
        """检查显式模态肯定来源是否严格绑定到当前目标模态、当前帧、目标对象与检测 ID，杜绝跨实例或跨模态套用。"""
        src_mod = str(src.get("goal_modality") or src.get("modality") or "").strip().lower()
        if src_mod and src_mod != modality_norm:
            return False
        src_kf = str(src.get("keyframe_id") or src.get("source_keyframe_id") or "").strip()
        if cur_kf_for_modal and src_kf and src_kf != cur_kf_for_modal:
            return False
        if modality_norm == "image" and reference_image_path is not None:
            src_ref = str(src.get("reference_image_path") or "").strip()
            if src_ref and Path(src_ref).name != Path(reference_image_path).name:
                return False
        src_oid = str(
            src.get("matched_object_id") or src.get("object_id") or ""
        ).strip()
        src_did = str(
            src.get("matched_det_id") or src.get("det_id") or src.get("id") or ""
        ).strip()
        if src_oid and src_oid != str(verified_object_id):
            return False
        if cur_det_id_for_modal and src_did and src_did != cur_det_id_for_modal:
            return False
        if is_whole_payload:
            # 整份回执级肯定标志必须显式绑定到本帧对象 ID 与检测 ID，多检测回执或无归属肯定一律拒签
            if not src_oid or src_oid != str(verified_object_id):
                return False
            if cur_det_id_for_modal and src_did != cur_det_id_for_modal:
                return False
            if cur_kf_for_modal and src_kf != cur_kf_for_modal:
                return False
            if payload_dets_len > 1 and not src_did:
                return False
            return True
        # 检测条目级肯定标志至少需显式匹配本对象 ID 或本检测 ID
        return bool(
            (src_oid and src_oid == str(verified_object_id))
            or (cur_det_id_for_modal and src_did == cur_det_id_for_modal)
        )

    explicit_pos = False
    for src, is_whole in ((matched_item, False), (payload, True)):
        if not isinstance(src, Mapping):
            continue
        for neg_key in modal_bool_keys:
            if src.get(neg_key) is False:
                return False
            if src.get(neg_key) is True and _explicit_receipt_bound_to_instance(src, is_whole_payload=is_whole):
                explicit_pos = True
        for sc_key in modal_score_keys:
            raw_sc = src.get(sc_key)
            if isinstance(raw_sc, (int, float)) and not isinstance(raw_sc, bool):
                if float(raw_sc) < _MODAL_SIMILARITY_MIN:
                    return False
                if _explicit_receipt_bound_to_instance(src, is_whole_payload=is_whole):
                    explicit_pos = True

    if modality_norm == "image":
        # 图像正证据必须来自唯一精确定位的参考目标（显式掩码/唯一分割裁切）或显式实例匹配回执，严禁拿整图或多实例歧义图放行
        ref_rgb_loaded = load_rgb_array(reference_image_path) if reference_image_path is not None else None
        ref_loc = (
            resolve_localized_reference_crop(
                ref_rgb_loaded,
                reference_image_mask=reference_image_mask,
                daemon=daemon,
                target_category=target_category,
            )
            if ref_rgb_loaded is not None
            else None
        )
        # 仅在目标已唯一定位（或未传参考图路径、仅传入已预定位嵌入）时允许使用嵌入相似度
        allow_emb = bool(reference_image_path is None or ref_loc is not None)
        if allow_emb:
            ref_emb = reference_image_embedding
            if (
                ref_emb is None
                and reference_image_path is not None
                and ref_loc is not None
                and ref_rgb_loaded is not None
                and daemon is not None
                and getattr(daemon, "vision_client", None) is not None
                and callable(getattr(daemon.vision_client, "embed_image", None))
            ):
                crop_p = save_localized_reference_crop(ref_rgb_loaded, ref_loc[1], reference_image_path)
                if crop_p is not None:
                    try:
                        ref_emb = daemon.vision_client.embed_image(crop_p)
                    except Exception:
                        ref_emb = None
            inst_emb = _get_instance_embedding(daemon, verified_object_id, det=det)
            cos_img = _cosine_sim(ref_emb, inst_emb)
            if cos_img is not None:
                return bool(cos_img >= _MODAL_SIMILARITY_MIN)

        # 其次仅在能唯一分离参考图前景目标时执行前景对比；多实例歧义或背景主导返回 None -> 保守暂缓签发
        if ref_loc is not None and det is not None:
            cur_rgb_path = getattr(daemon, "current_raw_rgb_path", None) if daemon is not None else None
            det_mask = getattr(det, "mask", None)
            rgb_match = _masked_rgb_matches_reference(
                reference_image_path,
                cur_rgb_path,
                det_mask,
                reference_image_mask=ref_loc[1],
                daemon=daemon,
                target_category=target_category,
            )
            if rgb_match is not None:
                return bool(rgb_match)

        return bool(explicit_pos)

    # description 模态：分离结构化目标自身属性与剥离邻物从句后的自由描述，先以结构化自身属性一票否决互斥冲突
    desc_text = str(target_description or "").strip()
    cat_toks = set(_canonicalize_attr_tokens(normalize_label_tokens(target_category)))
    raw_desc_toks = normalize_label_tokens(desc_text)
    desc_toks = [
        ct
        for ct in _canonicalize_attr_tokens(raw_desc_toks)
        if ct not in cat_toks and ct not in _DESC_STOP_WORDS
    ]
    if not desc_toks:
        return True
    desc_token_set = set(desc_toks)
    req_colors = desc_token_set & _MUTUALLY_EXCLUSIVE_ATTR_GROUPS[0]
    req_discrim = desc_token_set & _ALL_DISCRIMINATING_ATTRS

    # 严格分层收集属性来源：① 权威对象自身属性（meta.attributes/last_verified_label/主标签），② 候选标签，③ 剥离邻物从句后的自由描述
    auth_text_parts: list[str] = []
    cand_label_parts: list[str] = []
    free_desc_parts: list[str] = []
    if det is not None:
        det_lbl = str(getattr(det, "label", "") or "").strip()
        if det_lbl:
            auth_text_parts.append(det_lbl)
        det_score = optional_score(getattr(det, "score", None))
        cand_scores = getattr(det, "candidate_scores", None)
        if det_score is not None and isinstance(cand_scores, Mapping):
            for clbl, csc in cand_scores.items():
                try:
                    sc_f = float(csc)
                except (TypeError, ValueError):
                    continue
                if sc_f >= max(float(min_det_score), det_score - 0.10):
                    cand_label_parts.append(str(clbl))
    if isinstance(matched_item, Mapping):
        v_lbl = str(matched_item.get("label") or "").strip()
        if v_lbl:
            auth_text_parts.append(v_lbl)
        v_desc = _strip_neighbor_spatial_clauses(str(matched_item.get("description") or ""))
        if v_desc:
            free_desc_parts.append(v_desc)
        attrs = matched_item.get("attributes")
        if isinstance(attrs, (list, tuple)):
            auth_text_parts.extend(str(a) for a in attrs if a)
    if daemon is not None:
        memory = getattr(daemon, "memory", None)
        objs = getattr(getattr(memory, "graph", None), "objects", None)
        node = objs.get(verified_object_id) if isinstance(objs, dict) else None
        if node is not None:
            auth_text_parts.append(str(getattr(node, "label", "") or ""))
        meta_map = getattr(memory, "_object_meta", None) if memory is not None else None
        meta = meta_map.get(verified_object_id) if isinstance(meta_map, dict) else None
        if meta is not None:
            # 对象自身已核验属性（attributes / last_verified_label）独占最高权威；spatial_context 绝不混入
            lv_lbl = str(getattr(meta, "last_verified_label", "") or "").strip()
            if lv_lbl:
                auth_text_parts.append(lv_lbl)
            for a in getattr(meta, "attributes", ()) or ():
                if a:
                    auth_text_parts.append(str(a))
            raw_m_desc = _strip_neighbor_spatial_clauses(str(getattr(meta, "description", "") or ""))
            if raw_m_desc:
                free_desc_parts.append(raw_m_desc)

    auth_tokens = set(_canonicalize_attr_tokens(normalize_label_tokens(" ".join(auth_text_parts))))
    cand_tokens = set(_canonicalize_attr_tokens(normalize_label_tokens(" ".join(cand_label_parts))))
    free_tokens = set(_canonicalize_attr_tokens(normalize_label_tokens(" ".join(free_desc_parts))))

    # 第一级一票否决：先单独用对象自身已核验属性判定互斥冲突（如 attributes=('red','metal') 必否决 wooden，绝不被候选标签覆盖）
    for grp in _MUTUALLY_EXCLUSIVE_ATTR_GROUPS:
        req_g = desc_token_set & grp
        if not req_g:
            continue
        auth_g = auth_tokens & grp
        if auth_g and not req_g.issubset(auth_g):
            return False

    # 仅在对象自身属性缺失的维度上，才允许候选标签或剥离邻物后的自由描述做补充
    inst_tokens: set[str] = set(auth_tokens)
    for supp_tok in cand_tokens | free_tokens:
        blocked_by_auth_group = False
        for grp in _MUTUALLY_EXCLUSIVE_ATTR_GROUPS:
            if supp_tok in grp and bool(auth_tokens & grp):
                blocked_by_auth_group = True
                break
        if not blocked_by_auth_group:
            inst_tokens.add(supp_tok)
    inst_colors = inst_tokens & _MUTUALLY_EXCLUSIVE_ATTR_GROUPS[0]

    # 第二级互斥反证校验（覆盖自身属性缺失时，候选/自由描述内部给出的显式冲突）
    for grp in _MUTUALLY_EXCLUSIVE_ATTR_GROUPS:
        req_g = desc_token_set & grp
        if not req_g:
            continue
        inst_g = inst_tokens & grp
        if inst_g and not req_g.issubset(inst_g):
            return False

    # 正向属性文本匹配：全部区分属性词必须同时满足，杜绝仅命中部分属性（如 red wooden 误放 red metal/red）
    matched_desc_toks = [t for t in desc_toks if t in inst_tokens]
    all_discrim_matched = req_discrim.issubset(inst_tokens)
    required_count = len(desc_toks) if len(desc_toks) <= 2 else max(2, math.ceil(len(desc_toks) * 0.75))
    if all_discrim_matched and len(matched_desc_toks) >= required_count:
        return True

    # 文本-图像嵌入匹配（仅在无显式属性矛盾时启用）
    desc_emb = target_description_embedding
    if (
        desc_emb is None
        and desc_text
        and daemon is not None
        and getattr(daemon, "vision_client", None) is not None
        and callable(getattr(daemon.vision_client, "embed_text", None))
    ):
        try:
            desc_emb = daemon.vision_client.embed_text(desc_text)
        except Exception:
            desc_emb = None
    inst_emb = _get_instance_embedding(daemon, verified_object_id, det=det)
    cos_desc = _cosine_sim(desc_emb, inst_emb)
    if cos_desc is not None:
        return bool(cos_desc >= _MODAL_SIMILARITY_MIN)

    # 颜色词掩码前景校验（仅当全部非颜色区分属性均已满足、且实例文本不含颜色标注时启用）
    non_color_discrim = req_discrim - req_colors
    if req_colors and not inst_colors and non_color_discrim.issubset(inst_tokens) and det is not None:
        cur_rgb_path = getattr(daemon, "current_raw_rgb_path", None) if daemon is not None else None
        color_checks = [
            _masked_rgb_matches_color(cur_rgb_path, getattr(det, "mask", None), cw)
            for cw in req_colors
        ]
        if all(chk is not None for chk in color_checks):
            return all(bool(chk) for chk in color_checks)

    return bool(explicit_pos)


def _lookup_current_detection_by_id(
    current_detections: Sequence[Any],
    det_id: str,
) -> Any | None:
    """在当前帧真实 GroundedDetection 列表中按 det_id 精确查找检测对象。"""
    wanted = str(det_id or "").strip()
    if not wanted:
        return None
    for det in current_detections or ():
        if str(getattr(det, "det_id", "") or "").strip() == wanted:
            return det
    return None


def _clear_daemon_disambiguation(daemon: Any) -> None:
    """统一清空 daemon 上临时发布的消歧状态，防止错帧/失败/无绑定回执残留给正式停门误读。"""
    if daemon is None:
        return
    try:
        daemon.latest_disambiguated_ok = False
        daemon.latest_disambiguated_kf = None
        daemon.latest_disambiguated_target = None
        daemon.latest_disambiguated_object_id = None
        daemon.latest_disambiguated_det_id = None
    except Exception:
        pass


def _extract_disambiguation_binding(
    payload: Mapping[str, Any],
    call_arguments: Mapping[str, Any] | None,
    daemon: Any,
    *,
    cur_kf_id: str | None = None,
    target_category: str = "",
) -> tuple[bool, str | None, str | None]:
    """解析本次 inspect_vision 实际执行模式与完整非空三元组绑定 (kf==cur_kf, bound_oid, bound_det_id)；缺任一项一律关闭低分豁免。"""
    if not cur_kf_id:
        return False, None, None
    if payload.get("disambiguated") is False:
        return False, None, None
    payload_mode = str(payload.get("mode") or "").strip().lower()
    if payload_mode:
        if payload_mode != "disambiguate":
            return False, None, None
    else:
        # 仅兼容未显式回填 payload['mode'] 的轻量化单测桩：调用参数必须显式传入 mode='disambiguate'
        arg_mode = str((call_arguments or {}).get("mode") or "").strip().lower()
        if arg_mode != "disambiguate":
            return False, None, None

    # 核对回执关键帧：若回执带关键帧必须精确等于当前帧；且至少有一个肯定来源显式确认当前帧
    payload_kf = str(payload.get("keyframe_id") or payload.get("source_keyframe_id") or "").strip()
    if payload_kf and payload_kf != str(cur_kf_id):
        return False, None, None

    p_affirm = payload.get("disambiguated") is True
    p_kf_ok = bool(payload_kf and payload_kf == str(cur_kf_id))
    p_oid = str(payload.get("disambiguated_object_id") or "").strip() or None
    p_did = str(
        payload.get("disambiguated_det_id") or payload.get("disambiguated_detection_id") or ""
    ).strip() or None

    d_ok = False
    d_oid: str | None = None
    d_did: str | None = None
    if daemon is not None and bool(getattr(daemon, "latest_disambiguated_ok", False)):
        d_kf = str(getattr(daemon, "latest_disambiguated_kf", "") or "").strip()
        d_tgt = str(getattr(daemon, "latest_disambiguated_target", "") or "").strip()
        if (
            d_kf == str(cur_kf_id)
            and (not target_category or (bool(d_tgt) and label_morphology_match(target_category, d_tgt)))
        ):
            d_ok = True
            d_oid = str(getattr(daemon, "latest_disambiguated_object_id", "") or "").strip() or None
            d_did = str(getattr(daemon, "latest_disambiguated_det_id", "") or "").strip() or None

    # 肯定结论必须带显式当前帧确认（回执自带匹配关键帧或处理器绑定当前帧）
    has_confirmed_affirm = bool((p_affirm and p_kf_ok) or d_ok)
    if not has_confirmed_affirm:
        return False, None, None
    # 若回执与处理器均给出绑定对象/检测且相互冲突，直接拒绝低分豁免
    if p_oid is not None and d_oid is not None and p_oid != d_oid:
        return False, None, None
    if p_did is not None and d_did is not None and p_did != d_did:
        return False, None, None
    bound_oid = p_oid or d_oid
    bound_det_id = p_did or d_did
    # 严禁将缺失的对象 ID 或检测 ID 当作通配符：必须三元组齐全才允许发布低分消歧豁免
    if not bound_oid or not bound_det_id:
        return False, None, None
    return True, bound_oid, bound_det_id


def _is_executed_disambiguation_receipt(
    payload: Mapping[str, Any],
    call_arguments: Mapping[str, Any] | None,
    daemon: Any,
    *,
    cur_kf_id: str | None = None,
    target_category: str = "",
) -> bool:
    """兼容入口：判断是否具备本次调用严格绑定的完整肯定消歧三元组。"""
    is_disambig, _, _ = _extract_disambiguation_binding(
        payload,
        call_arguments,
        daemon,
        cur_kf_id=cur_kf_id,
        target_category=target_category,
    )
    return is_disambig


def evaluate_inspect_vision_receipt(
    *,
    daemon: Any,
    tool_res: Any,
    target_category: str,
    cur_kf_id: str | None,
    current_detections: Sequence[Any],
    min_det_score: float,
    call_arguments: Mapping[str, Any] | None = None,
    goal_modality: str = "object",
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    excluded_object_ids: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """单次 inspect_vision 统一评估器：先读后清处理器临时状态，以本帧真实检测分数/标签与完整三元组执行签发。"""
    payload = getattr(tool_res, "payload", None)
    # 先采集本次处理器输出，再立即清除其临时写入 daemon 的状态，确保任意提前返回都不残留未核验消歧标志
    if (
        not bool(getattr(tool_res, "is_error", False))
        and cur_kf_id
        and isinstance(payload, Mapping)
        and payload.get("ok") is not False
        and not payload.get("error")
    ):
        is_disambig, disambig_bound_oid, disambig_bound_det_id = _extract_disambiguation_binding(
            payload,
            call_arguments,
            daemon,
            cur_kf_id=cur_kf_id,
            target_category=target_category,
        )
    else:
        is_disambig, disambig_bound_oid, disambig_bound_det_id = False, None, None
    _clear_daemon_disambiguation(daemon)

    if bool(getattr(tool_res, "is_error", False)) or not cur_kf_id:
        return None
    if not isinstance(payload, Mapping) or payload.get("ok") is False or payload.get("error"):
        return None
    payload_kf = str(payload.get("keyframe_id") or payload.get("source_keyframe_id") or "").strip()
    if payload_kf and payload_kf != str(cur_kf_id):
        return None
    payload_dets = payload.get("detections")
    if not isinstance(payload_dets, Sequence):
        return None

    live_dets = (
        current_detections
        if current_detections
        else (getattr(daemon, "current_detections", ()) if daemon is not None else ())
    )
    low_disambig_min = min(float(min_det_score), 0.15)
    modality_norm = str(goal_modality or "object").strip().lower()
    candidates: list[tuple[int, float, Mapping[str, Any], Any, str, bool]] = []
    for item in payload_dets:
        if not isinstance(item, Mapping):
            continue
        if bool(item.get("abstain", False)):
            continue
        det_id = str(item.get("id") or item.get("det_id") or "").strip()
        if not det_id:
            continue
        # 严格先反查本帧真实检测 det_obj，以真实检测的标签、分数与弃权/竞争状态作为唯一签发准入依据
        det_obj = _lookup_current_detection_by_id(live_dets, det_id)
        if det_obj is None:
            continue
        if (
            bool(getattr(det_obj, "abstain", False))
            or _det_has_competing_candidate_score(det_obj, target_category)
            or _det_has_competing_candidate_score(item, target_category)
        ):
            continue
        live_lbl = str(getattr(det_obj, "label", "") or "").strip()
        item_lbl = str(item.get("label") or "").strip()
        if (
            not live_lbl
            or not label_morphology_match(target_category, live_lbl)
            or _is_confusable_label_for_target(live_lbl, target_category)
        ):
            continue
        if item_lbl and (
            not label_morphology_match(target_category, item_lbl)
            or _is_confusable_label_for_target(item_lbl, target_category)
            or not label_morphology_match(live_lbl, item_lbl)
        ):
            continue
        live_sc = optional_score(getattr(det_obj, "score", None))
        if live_sc is None:
            continue
        raw_item_sc = item.get("score")
        item_sc = float(raw_item_sc) if isinstance(raw_item_sc, (int, float)) and not isinstance(raw_item_sc, bool) else live_sc
        # 严禁回执虚报高分替代真实低分检测：回执分数与实测分数显著冲突时直接拒签，且阈值严格按真实分数判定
        if item_sc > live_sc + 0.15:
            continue
        eff_sc = min(live_sc, item_sc)
        det_disambig_eligible = bool(
            is_disambig
            and disambig_bound_det_id is not None
            and disambig_bound_oid is not None
            and item.get("disambiguated") is not False
            and det_id == disambig_bound_det_id
        )
        if eff_sc < float(min_det_score) and not (det_disambig_eligible and eff_sc >= low_disambig_min):
            continue
        pref_rank = 1 if det_disambig_eligible else 0
        candidates.append((pref_rank, eff_sc, item, det_obj, det_id, det_disambig_eligible))
    candidates.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)

    for _pref, eff_sc, matched_item, det_obj, det_id, det_disambig_eligible in candidates:
        verified_oid = resolve_unique_detection_object_id(
            daemon,
            target_category,
            kf_id=cur_kf_id,
            det=det_obj,
            world_xyz=matched_item.get("world_xyz"),
            explicit_object_id=matched_item.get("object_id"),
        )
        if not verified_oid or str(verified_oid) in excluded_object_ids:
            continue
        # 低分消歧豁免严格校验完整非空三元组匹配：(cur_kf_id, verified_oid, det_id) == (kf, bound_oid, bound_det_id)
        item_disambig_ok = bool(
            det_disambig_eligible
            and disambig_bound_oid is not None
            and str(verified_oid) == disambig_bound_oid
        )
        if eff_sc < float(min_det_score) and not item_disambig_ok:
            continue
        eff_min_cand = low_disambig_min if item_disambig_ok else float(min_det_score)
        # 每次签发前都检查本回执是否存在针对拟签对象的明确反证（无论旧凭据是否已空），保证重复投递幂等拦截
        if detect_explicit_visual_contradiction_for_object(
            tool_name="inspect_vision",
            tool_res=tool_res,
            daemon=daemon,
            target_category=target_category,
            bound_object_id=str(verified_oid),
            bound_det_id=det_id,
            cur_kf_id=cur_kf_id,
            current_detections=live_dets,
            goal_modality=modality_norm,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=eff_min_cand,
        ):
            continue
        if not _verify_instance_modality_match(
            goal_modality=modality_norm,
            daemon=daemon,
            target_category=target_category,
            verified_object_id=verified_oid,
            det=det_obj,
            matched_item=matched_item,
            payload=payload,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=eff_min_cand,
        ):
            continue
        if item_disambig_ok and daemon is not None:
            daemon.latest_disambiguated_ok = True
            daemon.latest_disambiguated_kf = str(cur_kf_id)
            daemon.latest_disambiguated_target = str(target_category)
            daemon.latest_disambiguated_object_id = str(verified_oid)
            daemon.latest_disambiguated_det_id = det_id
        return {
            "source_tool": "inspect_vision",
            "view": "front",
            "keyframe_id": str(cur_kf_id),
            "verified_object_id": str(verified_oid),
            "verified_detection_id": det_id,
            "goal_modality": modality_norm,
            "modality_matched": True,
            "disambiguated": bool(item_disambig_ok),
        }

    return None


def publish_disambiguation_credential(
    *,
    daemon: Any,
    tool_res: Any,
    target_category: str,
    cur_kf_id: str | None,
    current_detections: Sequence[Any],
    min_det_score: float,
    call_arguments: Mapping[str, Any] | None = None,
    goal_modality: str = "object",
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    excluded_object_ids: frozenset[str] = frozenset(),
) -> tuple[str, str] | None:
    """兼容包装入口：委托单次统一评估器 evaluate_inspect_vision_receipt 仅在肯定消歧时返回 (oid, det_id)。"""
    res = evaluate_inspect_vision_receipt(
        daemon=daemon,
        tool_res=tool_res,
        target_category=target_category,
        cur_kf_id=cur_kf_id,
        current_detections=current_detections,
        min_det_score=min_det_score,
        call_arguments=call_arguments,
        goal_modality=goal_modality,
        target_description=target_description,
        reference_image_path=reference_image_path,
        reference_image_embedding=reference_image_embedding,
        target_description_embedding=target_description_embedding,
        excluded_object_ids=excluded_object_ids,
    )
    if res is not None and bool(res.get("disambiguated", False)):
        return (str(res["verified_object_id"]), str(res["verified_detection_id"]))
    return None


def detect_explicit_visual_contradiction_for_object(
    *,
    tool_name: str,
    capabilities: frozenset[str] | None = None,
    tool_res: Any,
    daemon: Any,
    target_category: str,
    bound_object_id: str,
    bound_det_id: str | None,
    cur_kf_id: str | None,
    current_detections: Sequence[Any],
    goal_modality: str = "object",
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    min_det_score: float = 0.25,
) -> bool:
    """区分普通未命中与针对已签发对象 A 的同帧明确视觉反证（强竞争分/abstain/重叠混淆/模态失配），命中则立即撤销旧凭据。"""
    if capabilities is None:
        capabilities = capabilities_for(tool_name)
    if not bound_object_id or daemon is None or bool(getattr(tool_res, "is_error", False)):
        return False
    payload = getattr(tool_res, "payload", None)
    if not isinstance(payload, Mapping):
        return False

    anchor_xyz = _object_anchor_world_xyz(daemon, bound_object_id, cur_kf_id)
    memory = getattr(daemon, "memory", None)
    objs = getattr(getattr(memory, "graph", None), "objects", None)
    node = objs.get(bound_object_id) if isinstance(objs, dict) else None
    ext = (
        _safe_xyz_tuple(getattr(node, "local_extent_xyz", (0.0, 0.0, 0.0)))
        if node is not None
        else (0.0, 0.0, 0.0)
    ) or (0.0, 0.0, 0.0)
    tol_xy = max(0.75, 0.5 * max(abs(ext[0]), abs(ext[1])) + 0.35)
    tol_z = max(0.65, 0.5 * abs(ext[2]) + 0.35)

    def _det_targets_bound_object(det_like: Any, det_id_str: str = "") -> bool:
        raw_oid = (
            det_like.get("object_id") or det_like.get("matched_object_id")
            if isinstance(det_like, Mapping)
            else (getattr(det_like, "object_id", None) or getattr(det_like, "matched_object_id", None))
        )
        if isinstance(raw_oid, str) and raw_oid.strip():
            return raw_oid.strip() == bound_object_id
        if bound_det_id and det_id_str and det_id_str == bound_det_id:
            return True
        if anchor_xyz is not None:
            d_wxyz = _detection_world_xyz(daemon, det_like, cur_kf_id)
            if d_wxyz is None and isinstance(det_like, Mapping):
                d_wxyz = _safe_xyz_tuple(det_like.get("world_xyz"))
            if d_wxyz is not None:
                return (
                    math.hypot(d_wxyz[0] - anchor_xyz[0], d_wxyz[1] - anchor_xyz[1]) <= tol_xy
                    and abs(d_wxyz[2] - anchor_xyz[2]) <= tol_z
                )
        return False

    if "inspect" in capabilities:
        payload_dets = payload.get("detections")
        if not isinstance(payload_dets, Sequence):
            return False
        for item in payload_dets:
            if not isinstance(item, Mapping):
                continue
            did = str(item.get("id") or item.get("det_id") or "").strip()
            det_obj = _lookup_current_detection_by_id(current_detections, did) if did else None
            probe = det_obj if det_obj is not None else item
            if not _det_targets_bound_object(probe, did):
                continue
            lbl = str(item.get("label") or (getattr(det_obj, "label", "") if det_obj is not None else "")).strip()
            sc = optional_score(item.get("score", getattr(det_obj, "score", None)))
            if bool(item.get("abstain", False)) or (det_obj is not None and bool(getattr(det_obj, "abstain", False))):
                return True
            if _det_has_competing_candidate_score(item, target_category) or (
                det_obj is not None and _det_has_competing_candidate_score(det_obj, target_category)
            ):
                return True
            if lbl and _is_confusable_label_for_target(lbl, target_category) and sc is not None and sc >= 0.35:
                return True
            if (
                str(goal_modality or "object").strip().lower() in ("image", "description")
                and lbl
                and label_morphology_match(target_category, lbl)
                and not _verify_instance_modality_match(
                    goal_modality=goal_modality,
                    daemon=daemon,
                    target_category=target_category,
                    verified_object_id=bound_object_id,
                    det=det_obj,
                    matched_item=item,
                    payload=payload,
                    target_description=target_description,
                    reference_image_path=reference_image_path,
                    reference_image_embedding=reference_image_embedding,
                    target_description_embedding=target_description_embedding,
                    min_det_score=min_det_score,
                )
            ):
                return True
        return False

    if "pixel" in capabilities:
        resolved_px = payload.get("resolved_pixel_xy") or payload.get("pixel_xy")
        if not isinstance(resolved_px, (list, tuple)) or len(resolved_px) < 2:
            return False
        u, v = float(resolved_px[0]), float(resolved_px[1])
        for det in current_detections or ():
            if not _pixel_hits_detection(det, u, v, require_mask=True):
                continue
            did = str(getattr(det, "det_id", "") or "").strip()
            if not _det_targets_bound_object(det, did):
                continue
            lbl = str(getattr(det, "label", "") or "").strip()
            if bool(getattr(det, "abstain", False)) or _det_has_competing_candidate_score(det, target_category):
                return True
            if lbl and _is_confusable_label_for_target(lbl, target_category):
                return True
            if (
                str(goal_modality or "object").strip().lower() in ("image", "description")
                and lbl
                and label_morphology_match(target_category, lbl)
                and not _verify_instance_modality_match(
                    goal_modality=goal_modality,
                    daemon=daemon,
                    target_category=target_category,
                    verified_object_id=bound_object_id,
                    det=det,
                    payload=payload,
                    target_description=target_description,
                    reference_image_path=reference_image_path,
                    reference_image_embedding=reference_image_embedding,
                    target_description_embedding=target_description_embedding,
                    min_det_score=min_det_score,
                )
            ):
                return True
        return False

    if "landmark" in capabilities:
        obs_oid = str(payload.get("object_id") or "").strip()
        obs_det_id = str(payload.get("det_id") or payload.get("detection_id") or "").strip()
        obs_lbl = str(payload.get("label") or "").strip()
        det_obj = _lookup_current_detection_by_id(current_detections, obs_det_id) if obs_det_id else None
        targets_bound = bool(
            (obs_oid and obs_oid == bound_object_id)
            or (bound_det_id and obs_det_id and obs_det_id == bound_det_id)
            or (det_obj is not None and _det_targets_bound_object(det_obj, obs_det_id))
        )
        if not targets_bound:
            return False
        if payload.get("grounded") is False and str(payload.get("reason") or "").strip() == "refuted_label_suppressed":
            return True
        if obs_lbl and _is_confusable_label_for_target(obs_lbl, target_category):
            return True
        if det_obj is not None and (
            bool(getattr(det_obj, "abstain", False))
            or _det_has_competing_candidate_score(det_obj, target_category)
            or _is_confusable_label_for_target(str(getattr(det_obj, "label", "") or ""), target_category)
        ):
            return True
        if (
            str(goal_modality or "object").strip().lower() in ("image", "description")
            and obs_lbl
            and label_morphology_match(target_category, obs_lbl)
            and not _verify_instance_modality_match(
                goal_modality=goal_modality,
                daemon=daemon,
                target_category=target_category,
                verified_object_id=bound_object_id,
                det=det_obj,
                payload=payload,
                target_description=target_description,
                reference_image_path=reference_image_path,
                reference_image_embedding=reference_image_embedding,
                target_description_embedding=target_description_embedding,
                min_det_score=min_det_score,
            )
        ):
            return True
        return False

    return False


def evaluate_subtask_verification_tool(
    *,
    tool_name: str,
    capabilities: frozenset[str] | None = None,
    tool_res: Any,
    target_category: str,
    prev_prims: int,
    cur_prims: int,
    prev_kf_id: str | None,
    cur_kf_id: str | None,
    subtask_observed_kf_ids: set[str],
    current_detections: Sequence[Any] = (),
    min_det_score: float = 0.25,
    vision_enabled: bool = True,
    daemon: Any = None,
    goal_modality: str = "object",
    call_arguments: Mapping[str, Any] | None = None,
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    excluded_object_ids: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """判定工具回执是否满足当前子任务独立核验凭据签发条件；严格绑定有限三维点、全前景遮挡仲裁与真实模态。"""
    if capabilities is None:
        capabilities = capabilities_for(tool_name)
    del vision_enabled
    if bool(getattr(tool_res, "is_error", False)):
        return None
    payload = getattr(tool_res, "payload", None)
    if not isinstance(payload, Mapping):
        return None
    if payload.get("ok") is False or payload.get("valid") is False:
        return None
    if payload.get("error"):
        return None
    status_norm = str(payload.get("status") or "").strip().lower()
    if status_norm in _FAILED_TOOL_STATUSES:
        return None
    if not cur_kf_id or str(cur_kf_id) not in subtask_observed_kf_ids:
        return None

    target_dets = matching_target_detections(
        current_detections, target_category, min_score=min_det_score
    )
    is_floor_target = classify_target_morphology(target_category) == "flat_floor"
    modality_norm = str(goal_modality or "object").strip().lower()

    if "pixel" in capabilities:
        if payload.get("valid") is not True:
            return None
        if payload.get("within_observed_map") is False:
            return None
        # 严格要求 source_keyframe_id 存在且等于当前最新关键帧，拒绝缺帧或旧帧像素
        src_kf = payload.get("source_keyframe_id")
        if src_kf is None or str(src_kf) != str(cur_kf_id):
            return None
        # 掩码仅属于前视相机，必须核对 resolved_view == 'front'，防止后/侧视图墙面像素误命中前视掩码
        resolved_view = str(payload.get("resolved_view") or payload.get("view") or "").strip().lower()
        if resolved_view != "front":
            return None
        surf_class = str(payload.get("surface_class") or "").strip().lower()
        surf_warn = str(payload.get("surface_warning") or "").strip()
        if surf_class in ("ceiling", "far_wall_or_background", "distant_wall"):
            return None
        if surf_class == "floor" and not is_floor_target:
            return None
        if surf_warn and surf_class != "near_vertical_wall" and not (is_floor_target and surf_class == "floor"):
            return None

        resolved_px = payload.get("resolved_pixel_xy") or payload.get("pixel_xy")
        if not isinstance(resolved_px, (list, tuple)) or len(resolved_px) < 2:
            return None
        # 像素入口先验有限 3D 点：缺失或含 NaN/inf 直接拒签，绝不落回入库边单独签发
        pixel_wxyz = _safe_xyz_tuple(payload.get("world_xyz"))
        if pixel_wxyz is None:
            return None
        u, v = float(resolved_px[0]), float(resolved_px[1])

        # 先在同帧前视全部检测（不先按目标类过滤）中收集全部掩码命中，执行前景遮挡仲裁
        all_mask_hits = [
            d for d in (current_detections or ()) if _pixel_hits_detection(d, u, v, require_mask=True)
        ]
        if not all_mask_hits:
            return None
        target_det_ids_obj = {id(d) for d in target_dets}
        target_mask_hits = [d for d in all_mask_hits if id(d) in target_det_ids_obj]
        if not target_mask_hits:
            return None

        def _hit_px_dist(det_obj: Any) -> float:
            dw = _detection_world_xyz(daemon, det_obj, cur_kf_id)
            return math.dist(dw, pixel_wxyz) if dw is not None else float("inf")

        def _hit_surf(det_obj: Any) -> float:
            raw_s = getattr(det_obj, "surface_distance_m", float("inf"))
            try:
                val = float(raw_s)
                return val if math.isfinite(val) else float("inf")
            except (TypeError, ValueError):
                return float("inf")

        best_target_px_dist = min(_hit_px_dist(d) for d in target_mask_hits)
        best_target_surf = min(_hit_surf(d) for d in target_mask_hits)
        for cand_occ in all_mask_hits:
            if id(cand_occ) in target_det_ids_obj:
                continue
            occ_px_d = _hit_px_dist(cand_occ)
            occ_surf = _hit_surf(cand_occ)
            # 先在全部命中表面中确立唯一前景所有者：非目标检测更近或与目标差距落入测量容差时均判归属不确定拒签
            if math.isfinite(occ_px_d):
                if occ_px_d <= best_target_px_dist + 0.05:
                    return None
                if (
                    math.isfinite(occ_surf)
                    and math.isfinite(best_target_surf)
                    and occ_surf <= best_target_surf + 0.15
                    and occ_px_d <= max(0.65, best_target_px_dist + 0.25)
                ):
                    return None
            else:
                if not math.isfinite(occ_surf) or not math.isfinite(best_target_surf):
                    return None
                if occ_surf <= best_target_surf + 0.15:
                    return None

        consistent_hits: list[tuple[Any, str, str]] = []
        for cand_det in target_mask_hits:
            cand_det_id = str(getattr(cand_det, "det_id", "") or "").strip()
            if not cand_det_id:
                continue
            cand_oid = resolve_unique_detection_object_id(
                daemon,
                target_category,
                kf_id=cur_kf_id,
                det=cand_det,
                world_xyz=pixel_wxyz,
            )
            if cand_oid and str(cand_oid) not in excluded_object_ids:
                consistent_hits.append((cand_det, str(cand_oid), cand_det_id))
        distinct_oids = {oid for _, oid, _ in consistent_hits}
        if len(distinct_oids) != 1:
            return None
        hit_det, verified_oid, det_id = max(
            consistent_hits,
            key=lambda item: float(item[0].score),
        )
        # 复核全局记忆中是否存在更近或直接重合的非目标对象解释该像素三维点（防前景遮挡物落入容差误签给目标）
        memory = getattr(daemon, "memory", None)
        all_objs = getattr(getattr(memory, "graph", None), "objects", None)
        target_anchor = _object_anchor_world_xyz(daemon, verified_oid, cur_kf_id)
        if isinstance(all_objs, dict) and target_anchor is not None:
            d_target_px = math.dist(pixel_wxyz, target_anchor)
            for other_oid, other_node in all_objs.items():
                if other_oid == verified_oid:
                    continue
                other_lbl = str(getattr(other_node, "label", "") or "").strip()
                if other_lbl and label_morphology_match(target_category, other_lbl) and not _is_confusable_label_for_target(
                    other_lbl, target_category
                ):
                    continue
                o_anchor = _object_anchor_world_xyz(daemon, other_oid, cur_kf_id)
                if o_anchor is None:
                    continue
                d_other_px = math.dist(pixel_wxyz, o_anchor)
                if (d_other_px < d_target_px - 0.10 and d_other_px <= 0.45) or (
                    d_other_px <= 0.05 and d_other_px <= d_target_px + 0.05
                ):
                    return None
        if detect_explicit_visual_contradiction_for_object(
            tool_name=tool_name,
            tool_res=tool_res,
            daemon=daemon,
            target_category=target_category,
            bound_object_id=str(verified_oid),
            bound_det_id=det_id,
            cur_kf_id=cur_kf_id,
            current_detections=current_detections,
            goal_modality=modality_norm,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=min_det_score,
        ):
            return None
        if not _verify_instance_modality_match(
            goal_modality=modality_norm,
            daemon=daemon,
            target_category=target_category,
            verified_object_id=verified_oid,
            det=hit_det,
            payload=payload,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=min_det_score,
        ):
            return None
        return {
            "source_tool": tool_name,
            "view": resolved_view,
            "keyframe_id": str(cur_kf_id),
            "verified_object_id": str(verified_oid),
            "verified_detection_id": det_id,
            "goal_modality": modality_norm,
            "modality_matched": True,
        }

    if "inspect" in capabilities:
        return evaluate_inspect_vision_receipt(
            daemon=daemon,
            tool_res=tool_res,
            target_category=target_category,
            cur_kf_id=cur_kf_id,
            current_detections=current_detections,
            min_det_score=min_det_score,
            call_arguments=call_arguments,
            goal_modality=modality_norm,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            excluded_object_ids=excluded_object_ids,
        )

    if "landmark" in capabilities:
        if payload.get("grounded") is False:
            return None
        obs_kf = payload.get("keyframe_id")
        if obs_kf is not None and str(obs_kf) != str(cur_kf_id):
            return None
        obs_lbl = str(payload.get("label") or "").strip()
        if (
            not obs_lbl
            or not label_morphology_match(target_category, obs_lbl)
            or _is_confusable_label_for_target(obs_lbl, target_category)
        ):
            return None
        explicit_oid = str(payload.get("object_id") or "").strip()
        if (
            not explicit_oid
            or explicit_oid in excluded_object_ids
            or not is_object_belief_active_for_target(daemon, explicit_oid, target_category)
        ):
            return None
        # observe_landmark 必须绑定本帧真实存在且唯一归属 explicit_oid 的检测（绝不接受错配 det_B 或用账本 link_id 冒充 det_id）
        matched_det: Any | None = None
        det_id = str(payload.get("det_id") or payload.get("detection_id") or "").strip()
        if det_id:
            cand_det = _lookup_current_detection_by_id(current_detections, det_id)
            if cand_det is None or bool(getattr(cand_det, "abstain", False)):
                return None
            cand_lbl = str(getattr(cand_det, "label", "") or "").strip()
            if (
                not cand_lbl
                or not label_morphology_match(target_category, cand_lbl)
                or _is_confusable_label_for_target(cand_lbl, target_category)
                or _det_has_competing_candidate_score(cand_det, target_category)
            ):
                return None
            cand_oid = resolve_unique_detection_object_id(
                daemon, target_category, kf_id=cur_kf_id, det=cand_det
            )
            if cand_oid != explicit_oid:
                return None
            matched_det = cand_det
        else:
            for d in sorted(target_dets, key=lambda x: float(x.score), reverse=True):
                d_oid = resolve_unique_detection_object_id(
                    daemon, target_category, kf_id=cur_kf_id, det=d
                )
                d_id = str(getattr(d, "det_id", "") or "").strip()
                if d_oid == explicit_oid and d_id:
                    matched_det = d
                    det_id = d_id
                    break
        if matched_det is None or not det_id:
            return None
        if not _verify_instance_modality_match(
            goal_modality=modality_norm,
            daemon=daemon,
            target_category=target_category,
            verified_object_id=explicit_oid,
            det=matched_det,
            payload=payload,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=min_det_score,
        ):
            return None
        return {
            "source_tool": tool_name,
            "view": "front",
            "keyframe_id": str(cur_kf_id),
            "verified_object_id": str(explicit_oid),
            "verified_detection_id": det_id,
            "goal_modality": modality_norm,
            "modality_matched": True,
        }

    if "motion" in capabilities:
        # 单纯原地转向、无目标正检的纯平移均不可签发凭据；description/image 须经视觉/像素核验
        motion_type = str(payload.get("motion_type") or "").strip().lower()
        traveled_raw = payload.get("traveled_m")
        traveled = float(traveled_raw) if isinstance(traveled_raw, (int, float)) else 0.0
        moved_to_new_frame = bool(
            motion_type != "turn_in_place"
            and "scan" not in capabilities
            and traveled > 0.0
            and cur_prims > prev_prims
            and cur_kf_id != prev_kf_id
        )
        if not moved_to_new_frame:
            return None
        if modality_norm in ("description", "image"):
            return None
        if not target_dets:
            return None
        # 严格按本次检测的唯一归属签发 (det_id, object_id)，绝不按机器人位置补选近邻对象 A
        sorted_dets = sorted(
            target_dets,
            key=lambda d: float(d.score),
            reverse=True,
        )
        for cand_det in sorted_dets:
            det_id = str(getattr(cand_det, "det_id", "") or "").strip()
            if not det_id:
                continue
            verified_oid = resolve_unique_detection_object_id(
                daemon,
                target_category,
                kf_id=cur_kf_id,
                det=cand_det,
            )
            if verified_oid:
                return {
                    "source_tool": tool_name,
                    "view": "front",
                    "keyframe_id": str(cur_kf_id),
                    "verified_object_id": str(verified_oid),
                    "verified_detection_id": det_id,
                    "goal_modality": modality_norm,
                    "modality_matched": True,
                }
        return None

    return None
