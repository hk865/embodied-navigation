"""轻量语义锚点索引（物体/路标/导览图）、最佳视角裁剪保留与可插拔 OCR 后端。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import inspect
import math
from typing import Any

import numpy as np

from .anchor_contracts import (
    DynamicTrackTagRecord,
    MemoryAnchorRecord,
    OcrBackend,
    OcrDetection,
    VALID_ANCHOR_KINDS,
)
from .hierarchical_memory.types import label_match_score, tokenize_list


def _normalize_vec(vec: Sequence[float] | np.ndarray | None) -> tuple[float, ...] | None:
    """将输入向量 L2 归一化为不可变浮点元组。"""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return tuple(float(v) for v in (arr / norm))


def _cosine_sim(a: Sequence[float] | None, b: Sequence[float] | None) -> float | None:
    """计算两条特征向量的余弦相似度。"""
    if a is None or b is None or len(a) != len(b) or len(a) == 0:
        return None
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return float(np.dot(va, vb) / (na * nb))


def _ocr_text_match_score(query: str, ocr_text: str) -> float:
    """结合整词匹配与长词元子串匹配计算 OCR 文本相关性分数（归一化至 0..1）。"""
    q = str(query or "").strip()
    txt = str(ocr_text or "").strip()
    if not q or not txt:
        return 0.0
    exact_score = label_match_score(q, txt) / 100.0
    q_toks = tokenize_list(q)
    if not q_toks:
        return exact_score
    txt_compact = "".join(tokenize_list(txt))
    matched_sub = sum(
        1 for tok in q_toks if (len(tok) >= 2 and tok in txt_compact) or tok in txt.casefold()
    )
    sub_score = 0.70 * (matched_sub / len(q_toks)) if matched_sub > 0 else 0.0
    return max(exact_score, sub_score)


def _normalize_ocr_output(
    raw: OcrDetection | Mapping[str, Any] | str | None,
    box_xyxy: Sequence[int] | None = None,
) -> OcrDetection:
    """将多种回调返回值统一规整为 ``OcrDetection``。"""
    norm_box = (
        (int(box_xyxy[0]), int(box_xyxy[1]), int(box_xyxy[2]), int(box_xyxy[3]))
        if box_xyxy is not None
        else None
    )
    if raw is None:
        return OcrDetection(text="", confidence=0.0, box_xyxy=norm_box)
    if isinstance(raw, OcrDetection):
        return raw
    if isinstance(raw, Mapping):
        raw_box = raw.get("box_xyxy", norm_box)
        return OcrDetection(
            text=str(raw.get("text", "")),
            confidence=float(raw.get("confidence", 1.0)),
            box_xyxy=raw_box,
            lines=tuple(str(line) for line in raw.get("lines", ())),
        )
    return OcrDetection(text=str(raw), confidence=1.0, box_xyxy=norm_box)


class CallableOcrBackend:
    """基于外部可调用函数的可插拔 OCR 后端适配器。"""

    def __init__(
        self,
        fn: Callable[..., OcrDetection | Mapping[str, Any] | str | None],
    ) -> None:
        if not callable(fn):
            raise TypeError("fn 必须是可调用对象")
        self._fn = fn
        try:
            sig = inspect.signature(fn)
            self._accepts_box_kw = "box_xyxy" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            self._accepts_box_kw = True

    def read_text(
        self,
        image: Any,
        *,
        box_xyxy: Sequence[int] | None = None,
    ) -> OcrDetection:
        """调用外部 OCR 函数识别整图或指定裁剪框内文字。"""
        if self._accepts_box_kw:
            raw = self._fn(image, box_xyxy=box_xyxy)
        elif box_xyxy is not None:
            raw = self._fn(image, box_xyxy)
        else:
            raw = self._fn(image)
        return _normalize_ocr_output(raw, box_xyxy=box_xyxy)


class MockOcrBackend:
    """面向 CPU 单元测试与离线评测的确定性模拟 OCR 后端。"""

    def __init__(
        self,
        responses: Mapping[Any, OcrDetection | Mapping[str, Any] | str] | None = None,
        *,
        default_text: str = "",
        default_confidence: float = 0.95,
    ) -> None:
        self._responses: dict[Any, OcrDetection | Mapping[str, Any] | str] = dict(
            responses or {}
        )
        self.default_text = str(default_text)
        self.default_confidence = float(default_confidence)
        self.call_count = 0

    def read_text(
        self,
        image: Any,
        *,
        box_xyxy: Sequence[int] | None = None,
    ) -> OcrDetection:
        """按裁剪框或图像标识确定性返回预设 OCR 识别结果。"""
        self.call_count += 1
        norm_box = (
            (int(box_xyxy[0]), int(box_xyxy[1]), int(box_xyxy[2]), int(box_xyxy[3]))
            if box_xyxy is not None
            else None
        )
        candidates: list[Any] = []
        try:
            hash(image)
            img_hashable = True
        except TypeError:
            img_hashable = False

        if norm_box is not None:
            if img_hashable:
                candidates.append((image, norm_box))
            candidates.append(norm_box)
        if img_hashable:
            candidates.append(image)

        for key in candidates:
            if key in self._responses:
                return _normalize_ocr_output(self._responses[key], box_xyxy=norm_box)

        if isinstance(image, Mapping) and "ocr_text" in image:
            return OcrDetection(
                text=str(image["ocr_text"]),
                confidence=float(image.get("ocr_confidence", self.default_confidence)),
                box_xyxy=norm_box,
            )
        if hasattr(image, "ocr_text"):
            return OcrDetection(
                text=str(getattr(image, "ocr_text")),
                confidence=float(getattr(image, "ocr_confidence", self.default_confidence)),
                box_xyxy=norm_box,
            )
        if self.default_text:
            return OcrDetection(
                text=self.default_text,
                confidence=self.default_confidence,
                box_xyxy=norm_box,
            )
        return OcrDetection(text="", confidence=0.0, box_xyxy=norm_box)


@dataclass(frozen=True)
class AnchorQueryHit:
    """轻量锚点检索命中条目及分项评分。"""

    anchor: MemoryAnchorRecord
    score: float
    label_score: float = 0.0
    ocr_score: float = 0.0
    visual_score: float = 0.0
    kind_boost: float = 0.0
    match_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """导出为包含锚点字段与分项得分的字典。"""
        out = self.anchor.to_dict()
        out.update(
            {
                "score": round(float(self.score), 4),
                "label_score": round(float(self.label_score), 4),
                "ocr_score": round(float(self.ocr_score), 4),
                "visual_score": round(float(self.visual_score), 4),
                "kind_boost": round(float(self.kind_boost), 4),
                "match_reasons": list(self.match_reasons),
            }
        )
        return out


class AnchorIndex:
    """管理物体、路标与导览图轻锚点的索引，支持最佳视角保留、OCR 匹配与动态隔离。"""

    def __init__(self) -> None:
        self._anchors: dict[str, MemoryAnchorRecord] = {}
        self._quarantines: dict[int, tuple[DynamicTrackTagRecord, float | None]] = {}

    @property
    def size(self) -> int:
        return len(self._anchors)

    def get_anchor(self, anchor_id: str) -> MemoryAnchorRecord | None:
        """按 ``anchor_id`` 读取当前锚点记录。"""
        return self._anchors.get(str(anchor_id))

    def list_anchors(self, *, include_quarantined: bool = False) -> tuple[MemoryAnchorRecord, ...]:
        """列出索引中的全部（或非隔离）锚点记录。"""
        items = list(self._anchors.values())
        if not include_quarantined:
            items = [
                rec
                for rec in items
                if not rec.quarantined_dynamic
                and not self.is_point_in_dynamic_quarantine(rec.world_center_xyz)
            ]
        return tuple(items)

    def register_dynamic_quarantine(
        self,
        records: Sequence[DynamicTrackTagRecord],
        *,
        voxel_size_m: float | None = None,
    ) -> int:
        """登记动态隔离区并将落入区内的锚点自动标记为 ``quarantined_dynamic=True``。"""
        active_count = 0
        for rec in records:
            if rec.quarantine_from_static_memory:
                self._quarantines[int(rec.track_id)] = (rec, voxel_size_m)
                active_count += 1
            else:
                self._quarantines.pop(int(rec.track_id), None)
        if self._quarantines:
            for aid, anchor in list(self._anchors.items()):
                if not anchor.quarantined_dynamic and self.is_point_in_dynamic_quarantine(
                    anchor.world_center_xyz
                ):
                    self._anchors[aid] = replace(anchor, quarantined_dynamic=True)
        return active_count

    def clear_expired_quarantine(
        self,
        *,
        now_ns: int | None = None,
        max_age_ns: int = 2_000_000_000,
        track_ids: Sequence[int] | None = None,
    ) -> int:
        """清理超龄、已退出或指定 ``track_id`` 的动态隔离区记录。"""
        if track_ids is not None:
            removed = 0
            for tid in track_ids:
                if self._quarantines.pop(int(tid), None) is not None:
                    removed += 1
            return removed
        if not self._quarantines:
            return 0
        ref_ns = (
            int(now_ns)
            if now_ns is not None
            else max(rec.stamp_ns for rec, _ in self._quarantines.values())
        )
        expired_ids = [
            tid
            for tid, (rec, _) in self._quarantines.items()
            if (ref_ns - int(rec.stamp_ns)) > int(max_age_ns)
            or rec.lifecycle.lower() in ("expired", "retired", "deleted", "removed")
        ]
        for tid in expired_ids:
            self._quarantines.pop(tid, None)
        return len(expired_ids)

    def is_point_in_dynamic_quarantine(
        self,
        world_xyz: Sequence[float],
        *,
        stamp_ns: int | None = None,
        max_age_ns: int | None = None,
        padding_m: float = 0.25,
        voxel_size_m: float | None = None,
    ) -> bool:
        """判定世界坐标是否处于任一活跃动态隔离区包围盒或体素键内。"""
        if not self._quarantines:
            return False
        px, py, pz = float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2])
        pad = max(0.0, float(padding_m))
        for rec, rec_voxel_m in self._quarantines.values():
            if not rec.quarantine_from_static_memory:
                continue
            if (
                stamp_ns is not None
                and max_age_ns is not None
                and (int(stamp_ns) - int(rec.stamp_ns)) > int(max_age_ns)
            ):
                continue
            cx, cy, cz = rec.center_xyz
            ex, ey, ez = rec.extent_xyz
            if (
                abs(px - cx) <= 0.5 * max(0.0, ex) + pad
                and abs(py - cy) <= 0.5 * max(0.0, ey) + pad
                and abs(pz - cz) <= 0.5 * max(0.0, ez) + pad
            ):
                return True
            eff_vox = voxel_size_m if voxel_size_m is not None else rec_voxel_m
            if eff_vox is not None and eff_vox > 0.0 and rec.occupied_voxel_keys:
                key = (
                    int(math.floor(px / eff_vox)),
                    int(math.floor(py / eff_vox)),
                    int(math.floor(pz / eff_vox)),
                )
                if key in rec.occupied_voxel_keys:
                    return True
        return False

    def mark_quarantined(self, anchor_id: str, quarantined: bool = True) -> bool:
        """显式设置已有锚点的动态隔离标记。"""
        rec = self._anchors.get(str(anchor_id))
        if rec is None:
            return False
        self._anchors[str(anchor_id)] = replace(rec, quarantined_dynamic=bool(quarantined))
        return True

    def upsert_anchor(
        self,
        record: MemoryAnchorRecord,
        *,
        allow_crop_replace_on_tie: bool = False,
    ) -> tuple[MemoryAnchorRecord, str]:
        """写入或按最佳视角得分融合轻量锚点，绝不盲目平均视觉向量。"""
        norm_emb = _normalize_vec(record.embedding)
        in_quarantine = record.quarantined_dynamic or self.is_point_in_dynamic_quarantine(
            record.world_center_xyz
        )
        incoming = replace(record, embedding=norm_emb, quarantined_dynamic=in_quarantine)

        prev = self._anchors.get(incoming.anchor_id)
        if prev is None:
            self._anchors[incoming.anchor_id] = incoming
            return incoming, ("quarantined_dynamic" if in_quarantine else "created")

        improved = (
            incoming.best_crop_score > prev.best_crop_score
            or (allow_crop_replace_on_tie and incoming.best_crop_score == prev.best_crop_score)
        )
        if improved:
            best_kf = incoming.best_keyframe_id or prev.best_keyframe_id
            best_box = (
                incoming.best_crop_box_xyxy
                if incoming.best_crop_box_xyxy is not None
                else prev.best_crop_box_xyxy
            )
            best_path = (
                incoming.best_crop_path
                if incoming.best_crop_path is not None
                else prev.best_crop_path
            )
            best_score = incoming.best_crop_score
            best_emb = incoming.embedding if incoming.embedding is not None else prev.embedding
        else:
            best_kf = prev.best_keyframe_id
            best_box = prev.best_crop_box_xyxy
            best_path = prev.best_crop_path
            best_score = prev.best_crop_score
            best_emb = prev.embedding if prev.embedding is not None else incoming.embedding

        if incoming.ocr_text and (
            not prev.ocr_text
            or incoming.best_crop_score >= prev.best_crop_score
            or len(incoming.ocr_text) > len(prev.ocr_text)
        ):
            merged_ocr = incoming.ocr_text
        else:
            merged_ocr = prev.ocr_text

        merged = MemoryAnchorRecord(
            anchor_id=incoming.anchor_id,
            anchor_kind=incoming.anchor_kind,
            room_id=incoming.room_id or prev.room_id,
            floor_id=incoming.floor_id or prev.floor_id,
            label=incoming.label or prev.label,
            world_center_xyz=incoming.world_center_xyz,
            world_extent_xyz=incoming.world_extent_xyz,
            best_keyframe_id=best_kf,
            best_crop_box_xyxy=best_box,
            best_crop_path=best_path,
            best_crop_score=best_score,
            embedding=best_emb,
            ocr_text=merged_ocr,
            source_observation_id=incoming.source_observation_id or prev.source_observation_id,
            quarantined_dynamic=bool(prev.quarantined_dynamic or incoming.quarantined_dynamic),
        )
        self._anchors[incoming.anchor_id] = merged
        status = (
            "quarantined_dynamic"
            if merged.quarantined_dynamic
            else ("updated_best_view" if improved else "merged_metadata")
        )
        return merged, status

    def attach_ocr(
        self,
        anchor_id: str,
        ocr_backend: OcrBackend,
        image: Any,
        *,
        box_xyxy: Sequence[int] | None = None,
        min_confidence: float = 0.0,
    ) -> OcrDetection | None:
        """运行 OCR 后端并将识别文字挂接回已有语义锚点。"""
        rec = self._anchors.get(str(anchor_id))
        if rec is None:
            return None
        det = ocr_backend.read_text(image, box_xyxy=box_xyxy or rec.best_crop_box_xyxy)
        if det.text.strip() and det.confidence >= float(min_confidence):
            self._anchors[str(anchor_id)] = replace(rec, ocr_text=det.text.strip())
        return det

    def query_anchors(
        self,
        *,
        anchor_kind: str | Sequence[str] | None = None,
        room_id: str | None = None,
        floor_id: str | None = None,
        text_query: str | None = None,
        query_embedding: Sequence[float] | np.ndarray | None = None,
        top_k: int = 10,
        signage_boost: float = 0.25,
        directory_boost: float = 0.35,
        include_quarantined: bool = False,
    ) -> list[AnchorQueryHit]:
        """按锚点类型、房间/楼层、OCR 文本及 SigLIP 向量执行结构化检索，自动排除动态隔离项。"""
        if int(top_k) <= 0:
            return []

        allowed_kinds: set[str] | None = None
        if anchor_kind is not None:
            if isinstance(anchor_kind, str):
                allowed_kinds = {anchor_kind}
            else:
                allowed_kinds = {str(k) for k in anchor_kind}
            invalid = allowed_kinds - set(VALID_ANCHOR_KINDS)
            if invalid:
                raise ValueError(f"非法 anchor_kind 过滤值: {sorted(invalid)}")

        q_text = str(text_query or "").strip()
        q_emb = _normalize_vec(query_embedding)
        has_semantic_query = bool(q_text) or (q_emb is not None)

        hits: list[AnchorQueryHit] = []
        for rec in self._anchors.values():
            if not include_quarantined and (
                rec.quarantined_dynamic
                or self.is_point_in_dynamic_quarantine(rec.world_center_xyz)
            ):
                continue
            if allowed_kinds is not None and rec.anchor_kind not in allowed_kinds:
                continue
            if room_id is not None and rec.room_id != room_id:
                continue
            if floor_id is not None and rec.floor_id != floor_id:
                continue

            reasons: list[str] = []
            lbl_score = 0.0
            ocr_score = 0.0
            vis_score = 0.0
            if q_text:
                lbl_score = label_match_score(q_text, rec.label) / 100.0
                if lbl_score > 0.0:
                    reasons.append("label")
                ocr_score = _ocr_text_match_score(q_text, rec.ocr_text)
                if ocr_score > 0.0:
                    reasons.append("ocr_text")
            if q_emb is not None and rec.embedding is not None:
                cos = _cosine_sim(q_emb, rec.embedding)
                if cos is not None and cos > 0.0:
                    vis_score = float(cos)
                    reasons.append("siglip_cosine")

            sem_score = max(lbl_score, ocr_score, vis_score)
            if has_semantic_query and sem_score <= 0.0:
                continue

            k_boost = 0.0
            if rec.anchor_kind == "directory":
                k_boost = float(directory_boost)
                reasons.append("directory_boost")
            elif rec.anchor_kind == "signage":
                k_boost = float(signage_boost)
                reasons.append("signage_boost")

            if has_semantic_query:
                total = (
                    max(lbl_score, ocr_score)
                    + 0.20 * min(lbl_score, ocr_score)
                    + 0.85 * vis_score
                    + k_boost
                    + 0.05 * max(0.0, min(1.0, rec.best_crop_score))
                )
            else:
                total = 1.0 + k_boost + 0.1 * max(0.0, min(1.0, rec.best_crop_score))

            hits.append(
                AnchorQueryHit(
                    anchor=rec,
                    score=float(total),
                    label_score=float(lbl_score),
                    ocr_score=float(ocr_score),
                    visual_score=float(vis_score),
                    kind_boost=float(k_boost),
                    match_reasons=tuple(reasons),
                )
            )

        hits.sort(
            key=lambda h: (
                -h.score,
                -h.anchor.best_crop_score,
                h.anchor.anchor_id,
            )
        )
        return hits[: int(top_k)]

    def to_dict(self) -> dict[str, Any]:
        """导出全部锚点记录为可 JSON 序列化的字典。"""
        return {
            "anchors": [rec.to_dict() for rec in self._anchors.values()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnchorIndex:
        """从序列化字典恢复轻量语义锚点索引。"""
        idx = cls()
        for row in data.get("anchors", ()):
            idx.upsert_anchor(MemoryAnchorRecord.from_dict(row))
        return idx


__all__ = [
    "AnchorIndex",
    "AnchorQueryHit",
    "CallableOcrBackend",
    "MockOcrBackend",
]
