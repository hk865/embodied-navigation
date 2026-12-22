"""在激光候选准备与轨迹关联之间，仅对可见候选回查运动证据。"""

from __future__ import annotations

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


def observe_candidate_frame(
    frame: RawRayFrame, engine: SphericalOccupancyEngine, tracker: ShadowMidtermTracker,
    probe: VisualMotionProbe, *, image_stamp_ns: int, gray: np.ndarray,
    T_cam_odom: np.ndarray, valid: np.ndarray,
) -> CandidateObservation:
    """消费已配对的首发帧。消息原戳用于找图，校正后的曝光时间用于光流间隔。

    valid 是传感器的量程有效掩码。遮挡仍由整帧有效回波决定，轨迹状态只推进一次。
    本入口保留视觉观测以供独立评分，不改变激光分类或轨迹确认。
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
    flow = probe.observe(
        frame.stamp_ns, gray, T_cam_odom, xyz[visible], query_mask=(early | continuation)[visible],
    )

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
    state = tracker.update(clusters + extra, frame.stamp_ns, n,
                           sensor_origin=(frame.T_odom_body @ frame.T_body_lidar)[:3, 3])
    return CandidateObservation(decision, evidence, early, continuation, visible, visual, state)
