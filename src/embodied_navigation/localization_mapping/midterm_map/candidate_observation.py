"""按需查询关联前的可见候选，或已分配实例号的可见运动证据。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from .dynamic_occupancy import DynamicSegmentationResult
from .shadow_tracker import ShadowMidtermTracker, ShadowStepOutput, prepare_shadow_candidates
from .spherical_occupancy import SphericalCandidateEvidence, SphericalOccupancyEngine
from .types import RawRayFrame
from .visual_motion import MotionEvidence, VisualMotionProbe
from .visual_projection import visible_returns


@dataclass(frozen=True)
class CandidateObservation:
    """按本帧输入行号交付关联前的证据和关联后的实例号，未分配实例的候选仍保留。"""

    decision: DynamicSegmentationResult
    evidence: SphericalCandidateEvidence
    early: np.ndarray
    continuation: np.ndarray
    visible: np.ndarray
    visual: MotionEvidence
    tracking: ShadowStepOutput


def instance_flow_mask(
    candidate_track_ids: np.ndarray, visible: np.ndarray, track_ids: Collection[int],
) -> np.ndarray:
    """按本帧实例号和整帧遮挡关系裁剪光流，只识别正实例号，不得串入其他实例。"""
    ids = np.asarray(candidate_track_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or visible.shape != ids.shape or visible.dtype != bool:
        raise ValueError("候选实例号和可见掩码必须对应同一帧点序")
    mask = visible & (ids > 0) & np.isin(ids, tuple(track_ids))
    mask.setflags(write=False)
    return mask


def observe_candidate_frame(
    frame: RawRayFrame, engine: SphericalOccupancyEngine, tracker: ShadowMidtermTracker,
    probe: VisualMotionProbe, *, image_stamp_ns: int, gray: np.ndarray,
    T_cam_odom: np.ndarray, valid: np.ndarray, track_ids: Collection[int] | None = None,
) -> CandidateObservation:
    """消费已配对的首发帧。消息原戳用于找图，校正后的曝光时间用于光流间隔。

    valid 是传感器的量程有效掩码。遮挡仍由整帧有效回波决定，轨迹状态只推进一次。
    默认在关联前保留所有续跟候选。指定实例号时先进行本帧关联再裁剪，
    空集合只推进图像历史。两条路径均不将视觉结果回写激光分类或轨迹确认。
    """
    if frame.ray_source != "deskewed" or frame.exposure_stamp_ns is None:
        raise ValueError("视觉候选需要已对齐到曝光时刻的逐束射线")
    if frame.image_stamp_ns is None or image_stamp_ns != frame.image_stamp_ns:
        raise ValueError("图像原戳与射线帧配对不一致")
    n = len(frame.points_lidar)
    if valid.shape != (n,) or valid.dtype != bool:
        raise ValueError("有效回波掩码必须对应本帧点序")
    if T_cam_odom.shape != (4, 4) or not np.isfinite(T_cam_odom).all():
        raise ValueError("相机位姿必须为有限的四阶齐次矩阵")
    probe.validate_image(frame.stamp_ns, gray)
    decision, evidence = engine.process_frame_with_evidence(frame)
    clusters, extra = prepare_shadow_candidates(evidence, tracker)
    early, continuation = np.zeros(n, bool), np.zeros(n, bool)
    for group, mask in ((clusters, early), (extra, continuation)):
        for cluster in group:
            mask[cluster.point_indices] = True
    xyz = evidence.points_submap
    visible = visible_returns(xyz, valid, probe.camera, T_cam_odom, gray.shape)

    def associate() -> ShadowStepOutput:
        """合并早期候选簇和续跟簇，用本帧激光原点更新旁路轨迹。"""
        return tracker.update(clusters + extra, frame.stamp_ns, n,
                              sensor_origin=(frame.T_odom_body @ frame.T_body_lidar)[:3, 3])

    query = early | continuation
    if track_ids is not None:
        state = associate()
        query &= instance_flow_mask(state.candidate_track_ids, visible, track_ids)
    flow = probe.observe(frame.stamp_ns, gray, T_cam_odom, xyz[visible], query_mask=query[visible])

    def restore(values: np.ndarray, fill: bool | float = False) -> np.ndarray:
        """从投影子集还原至本帧点序，视野外和遮挡点保持未知。"""
        result = np.full(n, fill, dtype=values.dtype)
        result[visible] = values
        result.setflags(write=False)
        return result

    visual = MotionEvidence(restore(flow.checked), restore(flow.motion), restore(flow.raw_motion),
                            restore(flow.residual_px, np.nan))
    for mask in (early, continuation, visible):
        mask.setflags(write=False)
    if track_ids is None:
        state = associate()
    return CandidateObservation(decision, evidence, early, continuation, visible, visual, state)
