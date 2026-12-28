"""离线核查街道高度图与实测单帧的高差。只输出比较统计，不产生地图或通行结论。"""

from pathlib import Path
import math

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.localization_mapping.backend.floor_plane import detect_floor_plane
from embodied_navigation.simulation.dynanav.operator_map import DEFAULT_MAX_HEIGHT_M, MIN_OBSTACLE_CLEARANCE_M
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import (
    rotation_from_quaternion_xyzw, verify_same_stage_pair,
)


def _cells(indices, mask):
    return set(map(tuple, indices[mask]))


def _compare(points, pose, rotation, anchor, resolution, grid, codes):
    """用同一个三米圆内的格心取样。同一格内既有低面又有高点时不得归入纯低面。"""
    radius = 3.

    def nearby(indices):
        offset = (indices + .5) * resolution - pose[:2]
        return np.hypot(*offset.T) <= radius

    limits = np.floor((pose[:2] + np.array([[-radius], [radius]])) / resolution).astype(int)
    axes = [np.arange(lo, hi + 1) for lo, hi in limits.T]
    region = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    domain = int(nearby(region).sum())
    local = nearby(grid)
    occupied = _cells(grid, local & (codes == 1))
    observed = _cells(grid, local)
    cells = np.floor(points[:, :2] / resolution).astype(np.int64)
    region_mask = nearby(cells)
    supported = _cells(cells, region_mask)
    result = dict(radius_m=radius, chart_observed=len(observed), chart_occupied=len(occupied),
                  chart_unknown=domain - len(observed), observed_on_both=None, local_plane=None,
                  chart_occupied_without_current_return=len(occupied - supported))
    origin = points - pose
    # IMU 配对位置为局部原点。仅在拟平面时逆转到 IMU 轴，不猜机身外参，不对地图点二次施加位姿。
    fit = detect_floor_plane(origin @ rotation, rotation, max_radius_m=radius)
    if fit is None:
        return result
    normal = rotation @ fit.normal_body
    residual = origin @ normal + fit.height_below_body_m
    shift = pose[2] - fit.height_below_body_m / normal[2] - anchor
    result['local_plane'] = dict(center_above_anchor_m=float(shift), inliers=fit.point_count,
                                 tilt_deg=math.degrees(math.atan2(math.hypot(*normal[:2]), normal[2])),
                                 residual_mad_m=fit.residual_mad_m)

    def raised(height):
        return _cells(cells, region_mask & (height >= MIN_OBSTACLE_CLEARANCE_M)
                      & (height <= DEFAULT_MAX_HEIGHT_M))

    # 复用原有垂直高度门槛。求交前单独保留三类证据及缺测，不把未达门槛解释成可通行。
    fixed = raised(points[:, 2] - anchor)
    relative = raised(residual / normal[2])
    # 与平面检测器最终内点条件相同，包含任何离面回波的格都不算纯低面。
    low_only = supported - _cells(cells, region_mask & (np.abs(residual) > .025))
    matched = supported & observed
    result['observed_on_both'] = dict(
        count=len(matched), chart_occupied=len(matched & occupied),
        fixed_raised=len(matched & fixed), relative_raised=len(matched & relative),
        fixed_only=len(matched & (fixed - relative)), relative_only=len(matched & (relative - fixed)),
        chart_occupied_only_low=len(occupied & low_only),
        chart_occupied_fixed_raised_only_low=len(occupied & fixed & low_only),
        chart_occupied_relative_raised=len(occupied & relative))
    return result


def audit_height(snapshot):
    """核对单层街道的原始快照。图与单帧可能异戳，各自保留时标，不从文件内容跳转路径。"""
    folder = Path(snapshot)
    charts = sorted(folder.glob("height_chart_*.json"))
    if len(charts) != 1:
        raise ValueError("需要恰好一张高度图，不能猜测活动楼层")
    chart = load_json(charts[0])
    path = charts[0].with_suffix('.npz')
    source = folder / 'latest_paired_cloud.npz'
    if sha256_file(path) != chart['npz_sha256']:
        raise ValueError("栅格摘要与快照不一致")
    pair = chart['source_contract']['last_pair']
    if (chart['source_contract']['free_space_policy']['effective'] != 'floor'
            or pair['reference_stamp_ns'] != pair['cloud_stamp_ns']):
        raise ValueError("需要地面回波模式且高度图须标出真实源帧")
    frame = chart['odometry_map_frame']
    verify_same_stage_pair(cloud_frame=pair['map_frame'], pose_frame=pair['map_frame'],
                           child_frame=pair['child_frame'], cloud_stamp_ns=pair['cloud_stamp_ns'],
                           pose_stamp_ns=pair['pose_stamp_ns'], expected_map_frame=frame,
                           expected_child_frame='go2_imu', stage=pair['stage'])
    with np.load(source, allow_pickle=False) as data:
        if (data['exact_integer_stamp_pair'].item() is not True or str(data['cloud_stage']) != 'LIO'
                or str(data['cloud_map_frame']) != frame or str(data['pose_map_frame']) != frame
                or str(data['pose_child_frame']) != pair['child_frame']):
            raise ValueError("单帧必须提供同阶段同戳配对的雷惯测量")
        stamp = data['source_stamp_ns'].item()
        if type(stamp) is not int or stamp <= 0:
            raise ValueError("单帧须带正整数纳秒原戳")
        points = np.asarray(data['xyz'], dtype=float)
        pose = data['lio_pose_xyz'].reshape(3)
        rotation = rotation_from_quaternion_xyzw(data['lio_pose_xyzw'])
    resolution, anchor = float(chart['resolution_m']), float(chart['classification_floor_z_m'])
    if (not math.isfinite(anchor) or not math.isfinite(resolution) or resolution <= 0
            or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or not np.isfinite(pose).all()):
        raise ValueError("缺少有效单帧点、位姿、栅格分辨率或高度锚")
    with np.load(path, allow_pickle=False) as data:
        grid = np.column_stack((data['ix'], data['iy']))
        codes = data['code']
    if codes.shape != (len(grid),) or not np.isin(codes, (0, 1)).all():
        raise ValueError("只接收按已观测格导出的原始栅格")
    stats = _compare(points, pose, rotation, anchor, resolution, grid, codes)
    chart_stamp = pair['cloud_stamp_ns']
    return dict(snapshot=folder.name, chart_stamp_ns=chart_stamp, cloud_stamp_ns=stamp,
                chart_minus_cloud_s=(chart_stamp - stamp) / 1e9, resolution_m=resolution,
                chart_metadata_sha256=sha256_file(charts[0]), grid_sha256=chart['npz_sha256'],
                cloud_sha256=sha256_file(source), height_band_m=[MIN_OBSTACLE_CLEARANCE_M, DEFAULT_MAX_HEIGHT_M],
                **stats)
