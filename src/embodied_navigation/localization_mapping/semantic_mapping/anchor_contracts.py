"""轻量语义锚点、OCR 后端协议与 2A 动态轨迹语义隔离共享契约。

本模块位于 `semantic_mapping` 层，禁止导入 `agent` 层以保持运行时零导入环。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

VALID_ANCHOR_KINDS: tuple[str, ...] = ("object", "signage", "directory")


def _to_vec3(values: Sequence[float]) -> tuple[float, float, float]:
    """将三维坐标或尺寸序列规范化为三元浮点元组。"""
    if len(values) != 3:
        raise ValueError(f"三维向量长度必须为 3，实际为 {len(values)}")
    return (float(values[0]), float(values[1]), float(values[2]))


def _to_box4(values: Sequence[int] | None) -> tuple[int, int, int, int] | None:
    """将可选二维像素包围框规范化为四元整数元组。"""
    if values is None:
        return None
    if len(values) != 4:
        raise ValueError(f"包围框长度必须为 4，实际为 {len(values)}")
    return (int(values[0]), int(values[1]), int(values[2]), int(values[3]))


def _to_voxel_keys(
    values: Sequence[Sequence[int]],
) -> tuple[tuple[int, int, int], ...]:
    """将占据体素索引序列规范化为不可变三元整数元组序列。"""
    out: list[tuple[int, int, int]] = []
    for item in values:
        if len(item) != 3:
            raise ValueError(f"体素键长度必须为 3，实际为 {len(item)}")
        out.append((int(item[0]), int(item[1]), int(item[2])))
    return tuple(out)


@dataclass(frozen=True)
class OcrDetection:
    """单次 OCR 文字识别输出。"""

    text: str
    confidence: float = 1.0
    box_xyxy: tuple[int, int, int, int] | None = None
    lines: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", str(self.text))
        object.__setattr__(self, "confidence", float(self.confidence))
        if self.box_xyxy is not None:
            object.__setattr__(self, "box_xyxy", _to_box4(self.box_xyxy))
        if not self.lines and self.text:
            parsed = tuple(line.strip() for line in self.text.splitlines() if line.strip())
            object.__setattr__(self, "lines", parsed)
        else:
            object.__setattr__(self, "lines", tuple(str(line) for line in self.lines))

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。"""
        return {
            "text": self.text,
            "confidence": self.confidence,
            "box_xyxy": list(self.box_xyxy) if self.box_xyxy is not None else None,
            "lines": list(self.lines),
        }


@runtime_checkable
class OcrBackend(Protocol):
    """可插拔 OCR 识别后端协议（兼容真实本地引擎与测试 Mock）。"""

    def read_text(
        self,
        image: Any,
        *,
        box_xyxy: Sequence[int] | None = None,
    ) -> OcrDetection:
        """识别整张图像或指定裁剪框内的文字。"""
        ...


@dataclass(frozen=True)
class MemoryAnchorRecord:
    """轻量 3D 静态物体、路标与大厅导览图锚点记录。"""

    anchor_id: str
    anchor_kind: str
    room_id: str
    floor_id: str
    label: str
    world_center_xyz: tuple[float, float, float]
    world_extent_xyz: tuple[float, float, float]
    best_keyframe_id: str
    best_crop_box_xyxy: tuple[int, int, int, int] | None = None
    best_crop_path: str | None = None
    best_crop_score: float = 0.0
    embedding: tuple[float, ...] | None = None
    ocr_text: str = ""
    source_observation_id: str = ""
    quarantined_dynamic: bool = False

    def __post_init__(self) -> None:
        if self.anchor_kind not in VALID_ANCHOR_KINDS:
            raise ValueError(
                f"anchor_kind 必须属于 {VALID_ANCHOR_KINDS}，实际为 {self.anchor_kind!r}"
            )
        object.__setattr__(self, "world_center_xyz", _to_vec3(self.world_center_xyz))
        object.__setattr__(self, "world_extent_xyz", _to_vec3(self.world_extent_xyz))
        if self.best_crop_box_xyxy is not None:
            object.__setattr__(self, "best_crop_box_xyxy", _to_box4(self.best_crop_box_xyxy))
        if self.embedding is not None:
            object.__setattr__(self, "embedding", tuple(float(v) for v in self.embedding))
        object.__setattr__(self, "best_crop_score", float(self.best_crop_score))
        object.__setattr__(self, "ocr_text", str(self.ocr_text))
        object.__setattr__(self, "source_observation_id", str(self.source_observation_id))
        object.__setattr__(self, "quarantined_dynamic", bool(self.quarantined_dynamic))

    def to_dict(self) -> dict[str, Any]:
        """导出为可持久化/JSON 序列化的字典。"""
        return {
            "anchor_id": self.anchor_id,
            "anchor_kind": self.anchor_kind,
            "room_id": self.room_id,
            "floor_id": self.floor_id,
            "label": self.label,
            "world_center_xyz": list(self.world_center_xyz),
            "world_extent_xyz": list(self.world_extent_xyz),
            "best_keyframe_id": self.best_keyframe_id,
            "best_crop_box_xyxy": (
                list(self.best_crop_box_xyxy) if self.best_crop_box_xyxy is not None else None
            ),
            "best_crop_path": self.best_crop_path,
            "best_crop_score": self.best_crop_score,
            "embedding": list(self.embedding) if self.embedding is not None else None,
            "ocr_text": self.ocr_text,
            "source_observation_id": self.source_observation_id,
            "quarantined_dynamic": self.quarantined_dynamic,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MemoryAnchorRecord:
        """从字典反序列化轻量锚点记录。"""
        emb = data.get("embedding")
        crop_box = data.get("best_crop_box_xyxy")
        return cls(
            anchor_id=str(data["anchor_id"]),
            anchor_kind=str(data["anchor_kind"]),
            room_id=str(data.get("room_id", "")),
            floor_id=str(data.get("floor_id", "")),
            label=str(data.get("label", "")),
            world_center_xyz=_to_vec3(data["world_center_xyz"]),
            world_extent_xyz=_to_vec3(data["world_extent_xyz"]),
            best_keyframe_id=str(data.get("best_keyframe_id", "")),
            best_crop_box_xyxy=_to_box4(crop_box) if crop_box is not None else None,
            best_crop_path=(
                str(data["best_crop_path"]) if data.get("best_crop_path") is not None else None
            ),
            best_crop_score=float(data.get("best_crop_score", 0.0)),
            embedding=tuple(float(v) for v in emb) if emb is not None else None,
            ocr_text=str(data.get("ocr_text", "")),
            source_observation_id=str(data.get("source_observation_id", "")),
            quarantined_dynamic=bool(data.get("quarantined_dynamic", False)),
        )


@dataclass(frozen=True)
class DynamicTrackTagRecord:
    """消费 Wave 2A 旁路 Track 快照后的语义标签与动态隔离记录。"""

    track_id: int
    stamp_ns: int
    lifecycle: str
    center_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    occupied_voxel_keys: tuple[tuple[int, int, int], ...] = ()
    semantic_label: str = "dynamic_unknown"
    label_confidence: float = 0.0
    quarantine_from_static_memory: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", int(self.track_id))
        object.__setattr__(self, "stamp_ns", int(self.stamp_ns))
        object.__setattr__(self, "lifecycle", str(self.lifecycle))
        object.__setattr__(self, "center_xyz", _to_vec3(self.center_xyz))
        object.__setattr__(self, "velocity_xyz", _to_vec3(self.velocity_xyz))
        object.__setattr__(self, "extent_xyz", _to_vec3(self.extent_xyz))
        object.__setattr__(self, "occupied_voxel_keys", _to_voxel_keys(self.occupied_voxel_keys))
        object.__setattr__(self, "semantic_label", str(self.semantic_label))
        object.__setattr__(self, "label_confidence", float(self.label_confidence))
        object.__setattr__(
            self,
            "quarantine_from_static_memory",
            bool(self.quarantine_from_static_memory),
        )

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。"""
        return {
            "track_id": self.track_id,
            "stamp_ns": self.stamp_ns,
            "lifecycle": self.lifecycle,
            "center_xyz": list(self.center_xyz),
            "velocity_xyz": list(self.velocity_xyz),
            "extent_xyz": list(self.extent_xyz),
            "occupied_voxel_keys": [list(k) for k in self.occupied_voxel_keys],
            "semantic_label": self.semantic_label,
            "label_confidence": self.label_confidence,
            "quarantine_from_static_memory": self.quarantine_from_static_memory,
        }


__all__ = [
    "DynamicTrackTagRecord",
    "MemoryAnchorRecord",
    "OcrBackend",
    "OcrDetection",
    "VALID_ANCHOR_KINDS",
]
