"""仅在封包后，用同戳物理读回核对曝光、扫描首末坐标帧和安装矩阵。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ...dynanav.capture.lidar import COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS, COMPLETE_SCAN_PERIOD_NS
from ..rtx_audit import source_rows
from .anatomy import quantiles


def _residual(robot, translation, rotation, actual, orientation):
    """位姿按传感器自报时刻选取，不做对齐或延迟拟合。"""
    rigid = Rotation.from_quat(robot[:, 3:])
    position = robot[:, :3] + rigid.apply(translation)
    expected = rigid * Rotation.from_matrix(rotation)
    offsets = np.linalg.norm(position - actual, axis=1)
    errors = np.degrees((expected.inv() * orientation).magnitude())
    if not np.isfinite(offsets).all() or not np.isfinite(errors).all():
        raise ValueError("安装位姿或物理记录出现非有限值")
    return dict(position_m=dict(quantiles(offsets), rmse=float(np.linalg.norm(offsets)/np.sqrt(len(offsets)))),
                angle_deg=dict(quantiles(errors), rmse=float(np.linalg.norm(errors)/np.sqrt(len(errors)))))


def audit_mount(ticks_ns, robot, installation, views, scans):
    """相机读取原始事件时戳。OS1 按生产认证约定的两个坐标帧核验，不能把坐标帧当作首束。"""
    if len(robot) != len(ticks_ns) or not np.all(np.diff(ticks_ns) == 5_000_000):
        raise ValueError("不能将不连续物理轨迹用作传感器安装参考")

    def exact(stamps):
        # 原生相机的整拍参考时间转换到整数纳秒时最多有一纳秒的截断。
        stamps = np.asarray(stamps, dtype=np.int64)
        idx = np.searchsorted(ticks_ns, stamps - 1)
        if (not len(idx) or np.any(idx >= len(ticks_ns)) or not np.all(np.diff(idx) > 0)
                or np.max(np.abs(ticks_ns[idx] - stamps)) > 1):
            raise ValueError("传感器时戳缺失、倒序或未落入原生物理栅格")
        return robot[idx]

    # 视图以行向量存储。光学坐标系右、下、前，USD 摄影机右、上、后。
    if not views or not scans:
        raise ValueError("安装复核需要原生曝光与扫描记录")
    matrices = np.linalg.inv(np.stack(list(views.values())))
    optics = matrices[:, :3, :3].transpose(0, 2, 1) @ np.diag([1., -1., -1.])
    camera = _residual(exact(list(views)), installation["camera_translation_in_base"],
                       np.asarray(installation["camera_optical_R_from_IMU"]).T, matrices[:, 3, :3],
                       Rotation.from_matrix(optics))
    lidar = installation["lidar"]
    out = dict(camera=camera)
    for tag, phase in (("start", COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS), ("end", COMPLETE_SCAN_PERIOD_NS)):
        poses = [row["native_world_pose_scoring_only"][tag] for row in scans]
        stamps = [p["timestamp_ns"] for p in poses]
        if stamps != [row["stamp_ns"] + phase for row in scans]:
            raise ValueError("扫描坐标帧与认证相位不符")
        out["lidar_" + tag] = _residual(
            exact(stamps), lidar["lidar_translation_in_base"], lidar["lidar_R_in_base"],
            np.array([p["position"] for p in poses]), Rotation.from_quat([p["quaternion_xyzw"] for p in poses]))
    return out


def verify_mount(archive, ticks_ns, native, views, lidar_path, scan):
    with np.load(archive, allow_pickle=False) as samples:
        if not np.array_equal(np.rint(samples["times"] * 1.e9).astype(np.int64), ticks_ns):
            raise ValueError("安装复核的物理档案时刻与物理步不符")
        scans = list(source_rows(lidar_path))
        expected = np.arange(scan["received"]) * COMPLETE_SCAN_PERIOD_NS + scan["first_ns"]
        if not np.array_equal(expected, [s["stamp_ns"] for s in scans]):
            raise ValueError("扫描位姿收据数量或起点与采集不符")
        return audit_mount(ticks_ns, samples["robot"], native["sensor_installation"], views, scans)
