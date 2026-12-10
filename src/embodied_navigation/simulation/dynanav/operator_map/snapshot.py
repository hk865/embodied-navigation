"""根据单帧实测证据构建占据图快照。"""

from ._common import (
    DEFAULT_FLOOR_QUANTILE, DEFAULT_FREE_MODE, DEFAULT_MAP_FRAME, DEFAULT_MAX_HEIGHT_M,
    DEFAULT_MAX_RANGE_M, DEFAULT_MAX_SENSOR_RANGE_M, DEFAULT_MIN_POINTS, DEFAULT_RESOLUTION_M,
    frame_name,
)
from .accumulator import OccupancyAccumulator
from .poses import as_extrinsic
from .snapshot_view import OccupancySnapshotView as _OccupancySnapshotMixin


def build_map_snapshot(
    points,
    *,
    frame,
    extrinsic,
    cloud_stamp_s,
    pose=None,
    pose_stamp_s=None,
    sim_age_s=None,
    wall_age_s=None,
    resolution_m=DEFAULT_RESOLUTION_M,
    level_tracker=None,
    min_points=DEFAULT_MIN_POINTS,
    max_range_m=DEFAULT_MAX_RANGE_M,
    max_sensor_range_m=DEFAULT_MAX_SENSOR_RANGE_M,
    floor_quantile=DEFAULT_FLOOR_QUANTILE,
    max_height_m=DEFAULT_MAX_HEIGHT_M,
    free_mode=DEFAULT_FREE_MODE,
    pose_source="lio_estimate",
    cloud_source="depth",
    pose_pairer=None,
    stand_proof_z_m=None,
    map_frame=DEFAULT_MAP_FRAME,
    frontier_limit=None,
    snapshot_is_accumulated_map=None,
    note=None,
):
    """校验外参、配对实测位姿后生成单帧占据和前沿快照，保留所有准入理由。"""
    sensor_to_base = as_extrinsic(extrinsic)
    accumulator = OccupancyAccumulator(
        extrinsic=sensor_to_base,
        resolution_m=resolution_m,
        level_tracker=level_tracker,
        min_points=min_points,
        max_range_m=max_range_m,
        max_sensor_range_m=max_sensor_range_m,
        floor_quantile=floor_quantile,
        max_height_m=max_height_m,
        free_mode=free_mode,
        map_frame=map_frame,
    )
    accumulator.add_frame(
        points,
        frame=frame,
        cloud_stamp_s=cloud_stamp_s,
        pose=pose,
        pose_stamp_s=pose_stamp_s,
        sim_age_s=sim_age_s,
        wall_age_s=wall_age_s,
        pose_source=pose_source,
        cloud_source=cloud_source,
        pose_pairer=pose_pairer,
        stand_proof_z_m=stand_proof_z_m,
        note=note,
    )
    snapshot = accumulator.snapshot(frontier_limit=frontier_limit, note=note)
    snapshot["declared_cloud_frame"] = frame_name(frame)
    if snapshot_is_accumulated_map is not None:
        snapshot["snapshot_is_accumulated_map"] = bool(snapshot_is_accumulated_map)
    return snapshot
