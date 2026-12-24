"""Wave 2A 动态 Track 快照的鸭子类型消费、轻量语义标注与静态记忆隔离桥接。

本模块对 ``midterm_map`` 保持零导入耦合，仅通过属性读取消费 ``ShadowTrackSnapshot``
与 ``ShadowStepOutput`` 结构，输出冻结契约 ``DynamicTrackTagRecord`` 并同步隔离区。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import math
from typing import Any

import numpy as np

from .anchor_contracts import DynamicTrackTagRecord

DEFAULT_DYNAMIC_CLASS_PROMPTS: tuple[str, ...] = (
    "person",
    "cart",
    "vehicle",
    "moving door",
)

_NON_QUARANTINE_LIFECYCLES = frozenset(
    {
        "expired",
        "retired",
        "deleted",
        "removed",
        "static_confirmed",
    }
)


def _read_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    """兼容对象属性与字典键读取字段。"""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_vec3(values: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    """将输入向量规整为有限三元浮点元组。"""
    if values is None:
        return default
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        return default
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _to_voxel_keys(raw_keys: Any) -> tuple[tuple[int, int, int], ...]:
    """将体素键集合规整为不可变三元整数元组序列。"""
    if not raw_keys:
        return ()
    out: list[tuple[int, int, int]] = []
    for key in raw_keys:
        if len(key) != 3:
            continue
        out.append((int(key[0]), int(key[1]), int(key[2])))
    return tuple(out)


def _l2_normalize_vec(vec: Sequence[float] | np.ndarray | None) -> np.ndarray | None:
    """对输入特征向量执行 L2 归一化，异常或零向量返回 None。"""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return arr / norm


def _normalize_lifecycle(raw: Any) -> str:
    """将枚举或字符串生命周期规整为小写字符串。"""
    if raw is None:
        return "unknown"
    val = getattr(raw, "value", raw)
    text = str(val).strip()
    return text or "unknown"


def extract_shadow_tracks(step_output_or_tracks: Any) -> tuple[int, tuple[Any, ...]]:
    """从 Wave 2A ``ShadowStepOutput`` 或轨迹序列中鸭子类型提取时间戳与轨迹列表。"""
    if step_output_or_tracks is None:
        return 0, ()
    if isinstance(step_output_or_tracks, Mapping):
        stamp_ns = int(step_output_or_tracks.get("stamp_ns", 0) or 0)
        tracks = (
            step_output_or_tracks.get("active_snapshots")
            or step_output_or_tracks.get("tracks")
            or step_output_or_tracks.get("snapshots")
            or step_output_or_tracks.get("active_tracks")
            or ()
        )
        return stamp_ns, tuple(tracks)
    for attr in ("active_snapshots", "tracks", "snapshots", "active_tracks"):
        if hasattr(step_output_or_tracks, attr):
            stamp_ns = int(getattr(step_output_or_tracks, "stamp_ns", 0) or 0)
            tracks = getattr(step_output_or_tracks, attr) or ()
            return stamp_ns, tuple(tracks)
    if isinstance(step_output_or_tracks, Iterable) and not isinstance(
        step_output_or_tracks, (str, bytes)
    ):
        tracks_tuple = tuple(step_output_or_tracks)
        stamp_ns = 0
        if tracks_tuple:
            stamp_ns = int(_read_attr_or_key(tracks_tuple[0], "stamp_ns", 0) or 0)
        return stamp_ns, tracks_tuple
    return 0, (step_output_or_tracks,)


class DynamicTrackTagger:
    """基于注入视觉/文本编码器的 Wave 2A 动态轨迹轻量标注与隔离桥接器。"""

    def __init__(
        self,
        *,
        embed_image: Callable[[Any], Sequence[float] | np.ndarray | None] | None = None,
        embed_text: Callable[[str], Sequence[float] | np.ndarray | None] | None = None,
        candidate_prompts: Sequence[str] = DEFAULT_DYNAMIC_CLASS_PROMPTS,
        min_confidence: float = 0.20,
        default_label: str = "dynamic_unknown",
        min_moving_speed_mps: float = 0.15,
    ) -> None:
        self.embed_image = embed_image
        self.embed_text = embed_text
        self.candidate_prompts = tuple(
            str(p).strip() for p in candidate_prompts if str(p).strip()
        ) or DEFAULT_DYNAMIC_CLASS_PROMPTS
        self.min_confidence = float(min_confidence)
        self.default_label = str(default_label).strip() or "dynamic_unknown"
        self.min_moving_speed_mps = float(min_moving_speed_mps)
        self._prompt_embeddings: dict[str, np.ndarray] = {}
        self._prompts_initialized = False

    def _ensure_prompt_embeddings(self) -> dict[str, np.ndarray]:
        """按需缓存候选动态类别的文本嵌入向量。"""
        if not self._prompts_initialized and self.embed_text is not None:
            for label in self.candidate_prompts:
                vec = _l2_normalize_vec(self.embed_text(label))
                if vec is not None:
                    self._prompt_embeddings[label] = vec
            self._prompts_initialized = True
        return self._prompt_embeddings

    def classify_crop(
        self,
        *,
        image_crop: Any = None,
        image_embedding: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[str, float]:
        """使用 SigLIP 风格余弦相似度对动态轨迹裁剪图打标签；无视觉能力时退回默认标签。"""
        img_vec = _l2_normalize_vec(image_embedding)
        if img_vec is None and image_crop is not None and self.embed_image is not None:
            img_vec = _l2_normalize_vec(self.embed_image(image_crop))
        if img_vec is None:
            return self.default_label, 0.0

        prompt_vecs = self._ensure_prompt_embeddings()
        if not prompt_vecs:
            return self.default_label, 0.0

        best_label = self.default_label
        best_cos = -1.0
        for label, pvec in prompt_vecs.items():
            if pvec.shape != img_vec.shape:
                continue
            cos = float(np.dot(img_vec, pvec))
            if cos > best_cos:
                best_cos = cos
                best_label = label

        if not math.isfinite(best_cos) or best_cos < self.min_confidence:
            return self.default_label, float(max(0.0, min(1.0, best_cos))) if math.isfinite(best_cos) else 0.0
        return best_label, float(max(0.0, min(1.0, best_cos)))

    def tag_snapshot(
        self,
        snapshot: Any,
        *,
        image_crop: Any = None,
        image_embedding: Sequence[float] | np.ndarray | None = None,
        fallback_stamp_ns: int = 0,
    ) -> DynamicTrackTagRecord:
        """将单个 ``ShadowTrackSnapshot`` 鸭子类型转换为 ``DynamicTrackTagRecord``。"""
        track_id = int(_read_attr_or_key(snapshot, "track_id"))
        raw_stamp = _read_attr_or_key(snapshot, "stamp_ns", None)
        stamp_ns = int(fallback_stamp_ns if raw_stamp is None else raw_stamp)
        lifecycle = _normalize_lifecycle(_read_attr_or_key(snapshot, "lifecycle", "unknown"))
        center_raw = _read_attr_or_key(snapshot, "center", None)
        if center_raw is None:
            center_raw = _read_attr_or_key(snapshot, "center_xyz", None)
        center_xyz = _to_vec3(center_raw)

        vel_raw = _read_attr_or_key(snapshot, "velocity", None)
        if vel_raw is None:
            vel_raw = _read_attr_or_key(snapshot, "velocity_xyz", None)
        velocity_xyz = _to_vec3(vel_raw)

        ext_raw = _read_attr_or_key(snapshot, "extent_xyz", None)
        if ext_raw is None:
            ext_raw = _read_attr_or_key(snapshot, "extent", None)
        extent_xyz = _to_vec3(ext_raw, default=(0.5, 0.5, 1.0))

        voxel_keys = _to_voxel_keys(_read_attr_or_key(snapshot, "occupied_voxel_keys", ()))
        # 兼容读取 Wave 2A 点云索引字段（支持 numpy 数组与普通序列），保持鸭子类型契约对齐。
        _point_indices = _read_attr_or_key(snapshot, "point_indices", ())
        _has_points = len(_point_indices) > 0 if _point_indices is not None else False

        speed = math.sqrt(sum(v * v for v in velocity_xyz))
        quarantine = (
            lifecycle.lower() not in _NON_QUARANTINE_LIFECYCLES
            or speed >= self.min_moving_speed_mps
        )
        if not _has_points and not voxel_keys and lifecycle.lower() in _NON_QUARANTINE_LIFECYCLES:
            quarantine = False

        semantic_label, confidence = self.classify_crop(
            image_crop=image_crop,
            image_embedding=image_embedding,
        )
        return DynamicTrackTagRecord(
            track_id=track_id,
            stamp_ns=stamp_ns,
            lifecycle=lifecycle,
            center_xyz=center_xyz,
            velocity_xyz=velocity_xyz,
            extent_xyz=extent_xyz,
            occupied_voxel_keys=voxel_keys,
            semantic_label=semantic_label,
            label_confidence=confidence,
            quarantine_from_static_memory=quarantine,
        )

    def tag_step_output(
        self,
        step_output_or_tracks: Any,
        *,
        crops_by_track_id: Mapping[int, Any] | None = None,
        embeddings_by_track_id: Mapping[int, Sequence[float] | np.ndarray] | None = None,
        crop_extractor: Callable[[Any], Any] | None = None,
        default_stamp_ns: int = 0,
    ) -> tuple[DynamicTrackTagRecord, ...]:
        """批量消费 Wave 2A ``ShadowStepOutput`` 或快照序列并输出语义隔离记录。"""
        step_stamp_ns, tracks = extract_shadow_tracks(step_output_or_tracks)
        fallback_ns = step_stamp_ns if step_stamp_ns > 0 else int(default_stamp_ns)
        out: list[DynamicTrackTagRecord] = []
        for snap in tracks:
            tid = int(_read_attr_or_key(snap, "track_id"))
            crop = crops_by_track_id.get(tid) if crops_by_track_id is not None else None
            if crop is None and crop_extractor is not None:
                crop = crop_extractor(snap)
            emb = embeddings_by_track_id.get(tid) if embeddings_by_track_id is not None else None
            out.append(
                self.tag_snapshot(
                    snap,
                    image_crop=crop,
                    image_embedding=emb,
                    fallback_stamp_ns=fallback_ns,
                )
            )
        return tuple(out)


def sync_quarantine_to_memory(
    records: Sequence[DynamicTrackTagRecord],
    *,
    store: Any = None,
    bridge: Any = None,
    retriever: Any = None,
    anchor_index: Any = None,
    voxel_size_m: float | None = None,
    now_ns: int | None = None,
    max_age_ns: int | None = None,
) -> dict[str, int]:
    """将动态轨迹隔离区同步到层次记忆库、四维记忆桥接器、检索器与轻量锚点索引。"""
    registered = 0
    expired_cleared = 0
    targets_updated = 0
    for target in (store, bridge, retriever, anchor_index):
        if target is None:
            continue
        updated_here = False
        reg_fn = getattr(target, "register_dynamic_quarantine", None)
        if callable(reg_fn):
            registered += int(reg_fn(records, voxel_size_m=voxel_size_m) or 0)
            updated_here = True
        if max_age_ns is not None:
            clr_fn = getattr(target, "clear_expired_quarantine", None)
            if callable(clr_fn):
                expired_cleared += int(
                    clr_fn(now_ns=now_ns, max_age_ns=int(max_age_ns)) or 0
                )
                updated_here = True
        if updated_here:
            targets_updated += 1
    return {
        "registered": registered,
        "expired_cleared": expired_cleared,
        "targets_updated": targets_updated,
    }


def project_track_bbox_xyxy(
    center_xyz: Sequence[float] | np.ndarray,
    extent_xyz: Sequence[float] | np.ndarray,
    camera_pose_4x4: np.ndarray | Sequence[Sequence[float]],
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    min_depth_m: float = 0.1,
) -> tuple[int, int, int, int] | None:
    """将世界系轨迹 AABB 的 8 个角点投影至相机像素系，返回裁剪后的整数 `(x1, y1, x2, y2)`。"""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0 or fx <= 0.0 or fy <= 0.0:
        return None
    c = np.asarray(center_xyz, dtype=np.float64).reshape(-1)
    ext = np.asarray(extent_xyz, dtype=np.float64).reshape(-1)
    t_wc = np.asarray(camera_pose_4x4, dtype=np.float64)
    if c.shape != (3,) or ext.shape != (3,) or t_wc.shape != (4, 4):
        return None
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(ext)) and np.all(np.isfinite(t_wc))):
        return None
    half = np.maximum(ext * 0.5, 1e-3)
    signs = np.array(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    corners_w = c[None, :] + signs * half[None, :]
    r_wc = t_wc[:3, :3]
    p_wc = t_wc[:3, 3]
    corners_c = (corners_w - p_wc[None, :]) @ r_wc
    valid_mask = corners_c[:, 2] >= float(min_depth_m)
    if not np.any(valid_mask):
        return None
    pts = corners_c[valid_mask]
    u = float(fx) * (pts[:, 0] / pts[:, 2]) + float(cx)
    v = float(fy) * (pts[:, 1] / pts[:, 2]) + float(cy)
    x1 = max(0, min(w, int(math.floor(float(np.min(u))))))
    y1 = max(0, min(h, int(math.floor(float(np.min(v))))))
    x2 = max(0, min(w, int(math.ceil(float(np.max(u))))))
    y2 = max(0, min(h, int(math.ceil(float(np.max(v))))))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def crop_track_roi(
    image: Any,
    bbox_xyxy: tuple[int, int, int, int] | None,
    *,
    padding_ratio: float = 0.15,
    min_size_px: int = 16,
) -> Any:
    """按比例外扩边界框并裁剪 ROI，兼容 PIL `Image` 与 `H×W×C` `np.ndarray`。"""
    if image is None or bbox_xyxy is None:
        return None
    x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    pad_ratio = max(0.0, float(padding_ratio))
    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))

    if isinstance(image, np.ndarray):
        if image.ndim < 2:
            return None
        img_h, img_w = int(image.shape[0]), int(image.shape[1])
        cx1 = max(0, min(img_w, x1 - pad_x))
        cy1 = max(0, min(img_h, y1 - pad_y))
        cx2 = max(0, min(img_w, x2 + pad_x))
        cy2 = max(0, min(img_h, y2 + pad_y))
        if (cx2 - cx1) < int(min_size_px) or (cy2 - cy1) < int(min_size_px):
            return None
        return image[cy1:cy2, cx1:cx2]

    size = getattr(image, "size", None)
    crop_fn = getattr(image, "crop", None)
    if size is None or not callable(crop_fn) or len(size) != 2:
        return None
    img_w, img_h = int(size[0]), int(size[1])
    cx1 = max(0, min(img_w, x1 - pad_x))
    cy1 = max(0, min(img_h, y1 - pad_y))
    cx2 = max(0, min(img_w, x2 + pad_x))
    cy2 = max(0, min(img_h, y2 + pad_y))
    if (cx2 - cx1) < int(min_size_px) or (cy2 - cy1) < int(min_size_px):
        return None
    return crop_fn((cx1, cy1, cx2, cy2))


def make_projected_crop_extractor(
    image: Any,
    camera_pose_4x4: np.ndarray | Sequence[Sequence[float]],
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    padding_ratio: float = 0.15,
    min_size_px: int = 16,
) -> Callable[[Any], Any]:
    """构造可直接传入 `DynamicTrackTagger.tag_step_output(..., crop_extractor=...)` 的紧裁剪回调。"""
    if isinstance(image, np.ndarray):
        img_h, img_w = (int(image.shape[0]), int(image.shape[1])) if image.ndim >= 2 else (0, 0)
    else:
        size = getattr(image, "size", None)
        img_w, img_h = (int(size[0]), int(size[1])) if (size is not None and len(size) == 2) else (0, 0)

    def _extract(snapshot: Any) -> Any:
        center_raw = _read_attr_or_key(snapshot, "center", None)
        if center_raw is None:
            center_raw = _read_attr_or_key(snapshot, "center_xyz", None)
        ext_raw = _read_attr_or_key(snapshot, "extent_xyz", None)
        if ext_raw is None:
            ext_raw = _read_attr_or_key(snapshot, "extent", None)
        center_xyz = _to_vec3(center_raw)
        extent_xyz = _to_vec3(ext_raw, default=(0.5, 0.5, 1.0))
        box = project_track_bbox_xyxy(
            center_xyz,
            extent_xyz,
            camera_pose_4x4,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=img_w,
            height=img_h,
        )
        return crop_track_roi(
            image,
            box,
            padding_ratio=padding_ratio,
            min_size_px=min_size_px,
        )

    return _extract


__all__ = [
    "DEFAULT_DYNAMIC_CLASS_PROMPTS",
    "DynamicTrackTagger",
    "crop_track_roi",
    "extract_shadow_tracks",
    "make_projected_crop_extractor",
    "project_track_bbox_xyxy",
    "sync_quarantine_to_memory",
]
