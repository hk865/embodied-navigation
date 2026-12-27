"""将 Wave 3 统一只读快照 ``MidtermSnapshot`` 单向桥接至上层记忆隔离、快探针与快选上下文。

本模块仅位于 ``agent/adapters/``，单向依赖 ``localization_mapping``，严禁反向导入。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from embodied_navigation.agent.contracts.fast_harness import (
    DynamicTrackTagRecord,
    FastProbeSignal,
)
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.localization_mapping.midterm_map.readout import MidtermSnapshot
from embodied_navigation.localization_mapping.semantic_mapping.dynamic_tag_bridge import (
    DynamicTrackTagger,
    make_projected_crop_extractor,
    sync_quarantine_to_memory,
)
from embodied_navigation.localization_mapping.surface_trust import SurfaceTrust


@dataclass(frozen=True)
class MidtermBridgeStepResult:
    """单帧 ``MidtermSnapshot`` 消费后的上层只读摘要与探针输出。"""

    stamp_ns: int
    track_records: tuple[DynamicTrackTagRecord, ...]
    quarantine_sync: dict[str, int]
    surface_trust_counts: dict[str, int]
    optical_flags: tuple[str, ...]
    degeneracy_flags: tuple[str, ...]
    observability_summary: dict[str, Any]
    pose_revision: int | None
    revision_stamp_ns: int | None
    probe_signal: FastProbeSignal | None = None

    def to_submap_summary(self) -> dict[str, Any]:
        """导出可直接喂给 ``ThreeSegmentContextBuilder.build_bundle(submap_summary=...)`` 的字典。"""
        return {
            "stamp_ns": self.stamp_ns,
            "pose_revision": self.pose_revision,
            "revision_stamp_ns": self.revision_stamp_ns,
            "dynamic_track_count": len(self.track_records),
            "surface_trust_counts": dict(self.surface_trust_counts),
            "optical_flags": list(self.optical_flags),
            "degeneracy_flags": list(self.degeneracy_flags),
            "observability": dict(self.observability_summary),
        }

    def to_stable_submap_summary(self) -> dict[str, Any]:
        """导出不含逐帧递增时间戳的稳定 Prefix B 摘要，保住 3 Hz KV-Cache 前缀命中率。"""
        stable_obs = {
            k: v for k, v in self.observability_summary.items() if k != "stamp_ns"
        }
        return {
            "pose_revision": self.pose_revision,
            "revision_stamp_ns": self.revision_stamp_ns,
            "dynamic_track_count": len(self.track_records),
            "surface_trust_counts": dict(self.surface_trust_counts),
            "optical_flags": list(self.optical_flags),
            "degeneracy_flags": list(self.degeneracy_flags),
            "observability": stable_obs,
        }


def _summarize_surface_trust(
    surface_trust: Mapping[int, SurfaceTrust],
) -> tuple[dict[str, int], tuple[str, ...]]:
    """统计四态光学信任计数并生成透射玻璃/镜面风险标志。"""
    counts = {
        SurfaceTrust.SOLID.value: 0,
        SurfaceTrust.TRANSMISSIVE_GLASS.value: 0,
        SurfaceTrust.SPECULAR_MIRROR.value: 0,
        SurfaceTrust.UNKNOWN.value: 0,
    }
    for trust in surface_trust.values():
        key = trust.value if isinstance(trust, SurfaceTrust) else str(trust)
        counts[key] = counts.get(key, 0) + 1
    flags: list[str] = []
    if counts.get(SurfaceTrust.TRANSMISSIVE_GLASS.value, 0) > 0:
        flags.append("OPTICAL_GLASS_PRESENT")
    if counts.get(SurfaceTrust.SPECULAR_MIRROR.value, 0) > 0:
        flags.append("OPTICAL_MIRROR_PRESENT")
    return counts, tuple(flags)


def _summarize_observability(
    status: Any,
    *,
    warning_min_eigenvalue: float,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """依据 Wave 3 ``DegeneracyStatus`` 构造结构化摘要与退化警示标志。"""
    if status is None:
        return {}, ()
    min_eig = float(status.min_eigenvalue)
    is_deg = bool(status.is_degenerate)
    weak_dir = tuple(float(v) for v in status.weak_direction_odom)
    fine_voxel_count = len(status.fine_voxel_keys)
    flags: list[str] = []
    if is_deg:
        flags.append("DEGENERACY_ACTIVE")
    elif min_eig < float(warning_min_eigenvalue):
        flags.append("DEGENERACY_WARNING")
    summary: dict[str, Any] = {
        "stamp_ns": int(status.stamp_ns),
        "is_degenerate": is_deg,
        "min_eigenvalue": round(min_eig, 6),
        "weak_direction_odom": [round(v, 4) for v in weak_dir],
        "fine_voxel_count": fine_voxel_count,
        "fine_voxel_size_m": status.fine_voxel_size_m,
    }
    return summary, tuple(flags)


class MidtermHarnessBridge:
    """将 ``read_midterm_snapshot`` 产出的只读事实统一接入语义隔离、快探针与快选器。"""

    def __init__(
        self,
        *,
        tagger: DynamicTrackTagger | None = None,
        store: Any = None,
        bridge: Any = None,
        retriever: Any = None,
        anchor_index: Any = None,
        fast_probe: LocalFastProbe | None = None,
        quarantine_voxel_size_m: float | None = None,
        quarantine_max_age_ns: int | None = None,
        degeneracy_warning_eigenvalue: float = 0.05,
        crop_padding_ratio: float = 0.15,
        crop_min_size_px: int = 16,
    ) -> None:
        self.tagger = tagger if tagger is not None else DynamicTrackTagger()
        self.store = store
        self.bridge = bridge
        self.retriever = retriever
        self.anchor_index = anchor_index
        self.fast_probe = fast_probe
        self.quarantine_voxel_size_m = quarantine_voxel_size_m
        self.quarantine_max_age_ns = quarantine_max_age_ns
        self.degeneracy_warning_eigenvalue = float(degeneracy_warning_eigenvalue)
        self.crop_padding_ratio = float(crop_padding_ratio)
        self.crop_min_size_px = int(crop_min_size_px)

    def consume(
        self,
        snapshot: MidtermSnapshot,
        *,
        image: Any = None,
        camera_pose_4x4: Any = None,
        intrinsics: Mapping[str, float] | None = None,
        robot_xyz: Sequence[float] | None = None,
        robot_yaw_rad: float | None = None,
        robot_velocity_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        action_epoch: int = 0,
        state_epoch: int = 0,
        visual_change_score: float = 0.0,
        min_static_clearance_m: float | None = None,
        sector8_clearance_m: Mapping[str, float | None] | None = None,
        action_feasibility: Mapping[str, Mapping[str, Any]] | None = None,
        motion_active: bool = True,
    ) -> MidtermBridgeStepResult:
        """单步消费 ``MidtermSnapshot``，输出语义轨迹、隔离回执、光学/退化标志与探针信号。"""
        crop_extractor = None
        if image is not None and camera_pose_4x4 is not None and intrinsics is not None:
            crop_extractor = make_projected_crop_extractor(
                image,
                camera_pose_4x4,
                fx=float(intrinsics["fx"]),
                fy=float(intrinsics["fy"]),
                cx=float(intrinsics["cx"]),
                cy=float(intrinsics["cy"]),
                padding_ratio=self.crop_padding_ratio,
                min_size_px=self.crop_min_size_px,
            )

        track_records = self.tagger.tag_step_output(
            snapshot.tracking,
            crop_extractor=crop_extractor,
            default_stamp_ns=snapshot.stamp_ns,
        )
        quarantine_sync = sync_quarantine_to_memory(
            track_records,
            store=self.store,
            bridge=self.bridge,
            retriever=self.retriever,
            anchor_index=self.anchor_index,
            voxel_size_m=self.quarantine_voxel_size_m,
            now_ns=snapshot.stamp_ns,
            max_age_ns=self.quarantine_max_age_ns,
        )
        trust_counts, optical_flags = _summarize_surface_trust(snapshot.surface_trust)
        obs_summary, deg_flags = _summarize_observability(
            snapshot.observability,
            warning_min_eigenvalue=self.degeneracy_warning_eigenvalue,
        )

        probe_signal: FastProbeSignal | None = None
        if self.fast_probe is not None and robot_xyz is not None:
            probe_signal = self.fast_probe.probe(
                stamp_ns=snapshot.stamp_ns,
                action_epoch=action_epoch,
                state_epoch=state_epoch,
                robot_xyz=robot_xyz,
                robot_yaw_rad=robot_yaw_rad,
                robot_velocity_xyz=robot_velocity_xyz,
                tracks=track_records,
                min_clearance_m=min_static_clearance_m,
                sector8_clearance_m=sector8_clearance_m,
                action_feasibility=action_feasibility,
                motion_active=motion_active,
                visual_delta_score=visual_change_score if visual_change_score > 0.0 else None,
            )

        return MidtermBridgeStepResult(
            stamp_ns=snapshot.stamp_ns,
            track_records=track_records,
            quarantine_sync=quarantine_sync,
            surface_trust_counts=trust_counts,
            optical_flags=optical_flags,
            degeneracy_flags=deg_flags,
            observability_summary=obs_summary,
            pose_revision=snapshot.pose_revision,
            revision_stamp_ns=snapshot.revision_stamp_ns,
            probe_signal=probe_signal,
        )


__all__ = [
    "MidtermBridgeStepResult",
    "MidtermHarnessBridge",
]
