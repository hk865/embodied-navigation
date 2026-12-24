"""将原生快照、实收 ROS 里程计和 MapStore 关联到相同的 IMU 时刻。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from embodied_navigation.localization_mapping.midterm_map import MidtermSpatialMap
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import CameraCalibration
from observations import optical_axes


STAGES = ("lio", "post", "online", "final")


def measured_poses(sensors, name, stamps):
    """核实采样时间一致后读取对应的实测位姿前缀。"""
    with np.load(sensors / (name+".npz")) as records:
        if not np.array_equal(records["stamp_ns"][:len(stamps)], stamps):
            raise ValueError(f"{name} 与原生快照时刻不一致")
        return records["poses"][:len(stamps)]


def sample_poses(stamps, poses, query):
    """对平移线性插值、旋转球面插值。超出最后一个关键帧时只延续最后一次修正。"""
    x = (stamps-stamps[0])*1.e-9
    y = (np.clip(query, stamps[0], stamps[-1])-stamps[0])*1.e-9
    return Se3Trajectory(list(zip(x, poses))).poses_at(y)


def propagate(stamps, post, indices, revised):
    """插值后端给里程计的左乘修正，保留关键帧之间的原生运动。"""
    corrections = revised @ np.linalg.inv(post[indices])
    return sample_poses(stamps[indices], corrections, stamps) @ post


def distributed(poses, available, count):
    """按测得的平移与转向配置帧预算，避免长时间等待占据大部分训练集。"""
    if not 0 < count <= len(available):
        raise ValueError("取帧预算必须为正且不超过可选观测")
    xyz = gaussian_filter1d(poses[:, :3, 3], 2., axis=0)
    dy = np.diff(gaussian_filter1d(np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0])), 2.))
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1) + np.abs(dy)*.75
    weight = np.cumsum(np.r_[0., steps+.001])
    targets = np.linspace(0., weight[-1], count)
    # 一次长步可能跨越多个采样标记，逐次取距已有样本最远的候选补齐。
    chosen = np.unique(np.minimum(np.searchsorted(weight[available], targets), len(available)-1))
    while len(chosen) < count:
        distance = np.min(np.abs(weight[available, None]-weight[available[chosen]]), axis=1)
        chosen = np.append(chosen, np.argmax(distance))
    return available[np.sort(chosen)]


def sweep_origin(frame, imu, lever):
    """仅补发布端静态平移过的光心杠杆臂。端点和原生起点的运动补偿均不再执行。"""
    ticks, omega = imu
    query = frame.stamp_ns + frame.point_time_offsets_ns
    start = np.searchsorted(ticks, query.min(), side="right")-1
    stop = np.searchsorted(ticks, frame.stamp_ns)
    if start < 0 or stop >= len(ticks):
        raise ValueError("逐束杆臂缺少覆盖的原生角速度")
    times = np.r_[ticks[start:stop], np.int64(frame.stamp_ns)]
    # 雷达输入云先在发布端平移到 IMU 原点，前端传播记录的起点是移动的 IMU。
    # 随真实机身转动的杠杆臂在各 IMU 采样处计算，再在短区间内插值。
    rates = .5*(omega[start:stop]+omega[start+1:stop+1])
    increments = Rotation.from_rotvec(rates*(np.diff(times)*1.e-9)[:, None]).as_matrix()
    rotations = np.empty((len(times), 3, 3))
    rotations[-1] = np.eye(3)
    for i in range(len(times)-2, -1, -1):
        rotations[i] = rotations[i+1] @ increments[i].T
    offset = rotations @ lever
    return frame.ray_origins_lidar + np.column_stack([np.interp(query, times, a) for a in offset.T])


def camera_frame(calibration):
    """根据标定构造相机与机体间的刚体变换。"""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = calibration.R_cam_body, calibration.t_cam_body
    return T


def write_beams(path, body_to_camera, points, origins, source="deskewed", **metadata):
    """先变换到实际光心，再按原实验存储约定编码成前左上。"""
    optical_to_flu = optical_axes(np.eye(3))

    def encode(x):
        return (transform_points(body_to_camera, x) @ optical_to_flu.T).astype(np.float32)

    if source is not None:
        metadata["ray_source"] = source
    np.savez(path, xyz=encode(points), origins=encode(origins), **metadata)


def key(i):
    """把帧序号编码成固定宽度的归档键。"""
    return f"{i:05d}"


def table(indices, poses):
    """将选定帧的位姿转换为按归档键索引的表。"""
    return {key(i): poses[i].tolist() for i in indices}


def archive_inputs(archive):
    """对照臂才打开额外归档。截断的归档不能被当成连续的原生轨迹。"""
    receipt = load_json(archive / "bridge_status.json")
    if not receipt["owner_stopped"] or not receipt["written"] or receipt["written"] != receipt["candidates"]:
        raise ValueError("前端尚未排空或快照有缺口")
    paths = [archive / f"kf_{receipt['epoch']}_{i+1}" for i in range(receipt["written"])]
    rows = [load_json(p / "metadata.json") for p in paths]
    stamps = np.array([r["stamp_ns"] for r in rows], dtype=np.int64)
    if any(r["exposure_stamp_ns"] != r["stamp_ns"] or r["image_stamp_ns"] != r["stamp_ns"] for r in rows):
        raise ValueError("缺少原生曝光关联")
    np.testing.assert_allclose([r["T_body_lidar"] for r in rows], np.tile(np.eye(4), (len(rows), 1, 1)))
    return paths, rows, stamps


def recorded_stamps(sensors):
    """本次实验的同频图像与原生视觉更新共用消息时刻，不用最近邻填补断档。"""
    with np.load(sensors / "post_vio_odometry.npz") as records:
        return records["stamp_ns"]


def write_archive_rays(paths, rows, sensors, out, train, idx, test, T_cb, lever):
    """按原生快照索引导出光束和相机外参，并汇总源束覆盖。"""
    with np.load(sensors / "imu.npz") as raw:
        imu = raw["stamp_ns"], raw["samples"][:, :3]
    for i in np.unique(np.r_[train, idx, test]):
        frame = MidtermSpatialMap().ingest_snapshot_bridge_dir(paths[i])
        if frame.ray_source != "deskewed":
            raise ValueError("缺少去畸变原始射线")
        name = "test" if i in test else "trajectory" if i in train else "keyframes"
        path = out / name / "laser" / (key(i)+".npz")
        write_beams(path, T_cb, frame.points_lidar, sweep_origin(frame, imu, lever))
        if name == "trajectory" and i in idx:
            (out / "keyframes" / "laser" / path.name).symlink_to(path.resolve())
    return dict(livo=sum(r["final_stage"] == "livo" for r in rows),
                rays=sum(r["ray_count"] for r in rows), source=sum(r["ray_source_count"] for r in rows),
                keyframe_rays=sum(rows[i]["ray_count"] for i in idx),
                sample_rays=sum(rows[i]["ray_count"] for i in train))


def select_views(post, idx, budget, test_count):
    """由原生位姿与后端关键帧编号选择固定训练和留出时刻。"""
    all_indices = np.arange(len(post))
    if budget + test_count > len(post) or test_count > len(post)-len(idx):
        raise ValueError("本段有效观测不足以划分训练和留出集")
    test = distributed(post, np.setdiff1d(all_indices, idx), test_count)
    train = distributed(post, np.setdiff1d(all_indices, test), budget)
    return train, test


def survey(mission, sensors, out, region, budget, test_count, archive=None):
    """先构建录包和最终地图共有的数据。指定归档时额外构建原生去畸变对照。"""
    if archive is not None:
        paths, rows, stamps = archive_inputs(archive)
        images = np.array([r["image_stamp_ns"] for r in rows], np.int64)
    else:
        stamps = images = recorded_stamps(sensors)
    stages = dict(post=measured_poses(sensors, "post_vio_odometry", stamps))
    if archive is not None:
        stages["lio"] = measured_poses(sensors, "aft_mapped_to_init", stamps)
        stages["online"] = measured_poses(sensors, "corrected_odometry", stamps)
        for name, field in [("lio", "T_odom_body_lio"), ("post", "T_odom_body")]:
            np.testing.assert_allclose(stages[name], [r[field] for r in rows], atol=1.e-9, rtol=0.)
    # 显式归档上限可能早于停车。后续里程计与地图帧不属于此次建模区间。
    saved = [row for row in MapStore.iter_keyframes_from_dir(mission / "map") if row[0].stamp_ns <= stamps[-1]]
    if not saved:
        raise ValueError("录包对应的时间段没有后端关键帧")
    times = np.array([kf.stamp_ns for kf, _, _ in saved])
    idx = np.searchsorted(stamps, times)
    if np.any(idx == len(stamps)) or not np.array_equal(stamps[idx], times):
        raise ValueError("地图关键帧和实收里程计时间戳不一致")
    np.testing.assert_allclose(stages["post"][idx], [kf.T_odom_body for kf, _, _ in saved], atol=1.e-9, rtol=0.)
    stages["final"] = propagate(stamps, stages["post"], idx, np.stack([t for _, t, _ in saved]))
    calib = CameraCalibration.from_preflight_json(mission / "observer" / "preflight.json")
    if calib.fx != calib.fy or calib.cx*2 != calib.width or calib.cy*2 != calib.height:
        raise ValueError("当前重建器要求等焦距、中心主点")
    K = [calib.width, calib.height, calib.fx]
    expected = [*K, 0., calib.cx, 0., calib.fy, calib.cy, 0., 0., 1.]
    np.testing.assert_allclose(load_json(sensors / "recording.json")["intrinsics"], [expected], atol=1.e-6, rtol=0.)
    T_cb = camera_frame(calib)
    # 当前固定安装中雷达、IMU、base 三轴同向，雷达消息已经使用 IMU 坐标。
    mount = load_json(sensors / "mount.json")
    np.testing.assert_allclose(T_cb[:3, :3], mount["camera_optical_R_from_IMU"], atol=1.e-9)
    np.testing.assert_allclose(T_cb[:3, 3], mount["camera_optical_translation_from_IMU"], atol=1.e-9)
    lever = np.asarray(mount["lidar_translation_in_IMU"])
    train, test = select_views(stages["post"], idx, budget, test_count)
    out.mkdir(parents=True)
    np.savez(out / "stream.npz", stamp_ns=stamps, image_ns=images, kf=idx, train=train, test=test,
             T_cb=T_cb, lever=lever, **stages)
    split = {"trajectory": train, "keyframes": idx, "saved": idx, "test": test}
    epochs = stages["post"] @ inverse_transform(T_cb)
    for name, selected in split.items():
        dest = out / name
        dest.mkdir()
        (dest/"rgb").mkdir()
        if name == "saved" or archive is not None:
            (dest/"laser").mkdir()
        atomic_write_json(dest/"training.json", dict(anchor=epochs[selected[0]].tolist(), calibration=K,
                                                     keys=[key(i) for i in selected], region=region))
        for stage, body in stages.items():
            atomic_write_json(dest/(stage+".json"), table(selected, body @ inverse_transform(T_cb)))
        for i in selected:
            source = sensors / "rgb" / f"{images[i]}.png"
            if not source.is_file():
                raise ValueError(f"缺少同帧 RGB {source}")
            (dest/"rgb"/(key(i)+".png")).symlink_to(source.resolve())
    for i, (kf, _, _) in zip(idx, saved):
        positions = np.broadcast_to(lever, kf.points_lidar.shape)
        write_beams(out/"saved"/"laser"/(key(i)+".npz"), T_cb, kf.points_lidar, positions, "snapshot_centroids")
    result = dict(frames=len(stamps), points_saved=sum(len(kf.points_lidar) for kf, _, _ in saved),
                  keyframes=len(idx), samples=len(train), holdout=len(test),
                  time_after_last_keyframe_s=float((stamps[-1]-times[-1])*1.e-9))
    if archive is not None:
        result.update(write_archive_rays(paths, rows, sensors, out, train, idx, test, T_cb, lever))
    atomic_write_json(out / "association.json", result, indent=2)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mission", type=Path)
    p.add_argument("sensors", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--region", type=float, nargs=6, required=True)
    p.add_argument("--samples", type=int, default=299)
    p.add_argument("--test-count", type=int, default=90)
    p.add_argument("--archive", type=Path, help="另建原生快照对照，传入前端逐束归档目录")
    args = p.parse_args()
    survey(args.mission, args.sensors, args.out, [args.region[:3], args.region[3:]], args.samples, args.test_count, args.archive)
