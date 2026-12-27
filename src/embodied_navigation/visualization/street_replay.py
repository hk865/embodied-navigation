"""只读传感器录包，输出指定帧的前视双联图和占据切片。"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from embodied_navigation.agent.adapters.street import StreetView, lio_measurement, street_measurement
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.project import data_root
from embodied_navigation.simulation.street.launch import check_volume, freeze
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import message_stamp_ns
from embodied_navigation.simulation.street.recording import read_whitelist, sensor_frames
from embodied_navigation.simulation.street.rtx_audit import RGB


LIO_CLOUD = "/dynanav/rtx_livo/cloud_registered_full"
LIO_ODOMETRY = "/dynanav/rtx_livo/aft_mapped_to_init"


def exact_lio_frames(messages):
    """原生包索引为接收墙钟。允许不同话题交错，逐话题递增，且按消息头纳秒严格交集。"""
    previous = {name: -1 for name in (RGB, LIO_CLOUD, LIO_ODOMETRY)}
    pending = {}
    for name, msg, _ in messages:
        stamp = message_stamp_ns(msg)
        if name not in previous or stamp <= previous[name]:
            raise ValueError("非许可话题、重复或逆序的消息")
        previous[name] = stamp
        group = pending.setdefault(stamp, {})
        group[name] = msg
        first = min(pending)
        if any(t > first and topic not in pending[first] for topic, t in previous.items()):
            raise ValueError(f"三路观测缺帧 {first}")
        if len(pending) > 32:
            raise ValueError("相机或里程计中断，配对积压超过三秒")
        if group.keys() == previous.keys():
            yield stamp, pending.pop(stamp)
    if pending:
        raise ValueError("录制结束时有未配齐的观测")


def native_frames(bag):
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, PointCloud2

    topics = {RGB: Image, LIO_CLOUD: PointCloud2, LIO_ODOMETRY: Odometry}
    yield from exact_lio_frames(read_whitelist(bag, topics))


def export_views(bag: Path, indices: list[int], imu_mount=None):
    """离线产物仅基于选中帧的三路同步观测。不读取真值、剧本或站点表。"""
    from PIL import Image

    target = set(indices)
    if not target or min(target) < 0:
        raise ValueError("请指定从零起算的非负帧号")
    root = data_root()
    if imu_mount is not None and (len(imu_mount) != 3 or not np.isfinite(imu_mount).all()):
        raise ValueError("需要三维有限惯导安装偏移")
    check_volume(root, 32 * 1024**2 + len(target) * 1024**2)
    folder = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime("bev-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    record = freeze(folder)
    record.update(status="incomplete", source_bag=str(bag), ground_truth=None, imu_mount_xyz_m=imu_mount,
                  sensors="前视图、激光、惯导" if imu_mount is None else "前视图、去畸变点云、同阶段里程计",
                  frames="前左上，车前为图上方，格值 -1 未知、0 地面回波、1 障碍回波",
                  clock="原始观测时戳，纳秒", views=[], report="experiments/street-game-simulation/REPORT.md")
    atomic_write_json(folder / "manifest.json", record, ensure_ascii=False, indent=2)
    try:
        source = sensor_frames(bag) if imu_mount is None else native_frames(bag)
        for index, (stamp, frame) in enumerate(source):
            if index not in target:
                continue
            if imu_mount is None:
                measurement = street_measurement(frame["/street/rgb"], frame["/street/lidar"], frame["/street/imu"])
            else:
                measurement = lio_measurement(frame[RGB], frame[LIO_CLOUD], frame[LIO_ODOMETRY], imu_mount)
            view = StreetView(lambda: measurement).read_observation()
            grid = view["local_occupancy"]
            picture = folder / f"{index:05d}.png"
            Image.fromarray(view["front_bev_rgb"]).save(picture)
            slice_file = picture.with_suffix(".npy")
            np.save(slice_file, grid, allow_pickle=False)
            record["views"].append(dict(index=index, stamp_ns=stamp, resolution_m=view["resolution_m"],
                                        picture=picture.name, sha256=sha256_file(picture),
                                        grid=slice_file.name, grid_sha256=sha256_file(slice_file),
                                        cells=np.bincount((grid + 1).ravel(), minlength=3).tolist()))
            print(f"已写入双联图和局部切片 {index}，源时戳 {stamp}", flush=True)
            target.remove(index)
            if not target and imu_mount is None:
                break
        if target:
            raise ValueError(f"指定帧超出录包范围 {sorted(target)}")
        record["status"] = "rendered"
        record["groups_checked"] = index + 1
    finally:
        atomic_write_json(folder / "manifest.json", record, ensure_ascii=False, indent=2)
    return folder
