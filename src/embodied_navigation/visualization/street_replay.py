"""只读传感器录包，输出指定帧的前视双联图和占据切片。"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from embodied_navigation.agent.adapters.street import StreetView, street_measurement
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.project import data_root
from embodied_navigation.simulation.street.launch import check_volume, freeze
from embodied_navigation.simulation.street.recording import sensor_frames


def export_views(bag: Path, indices: list[int]):
    """离线产物仅基于选中帧的三路同步观测。不读取真值、剧本或站点表。"""
    from PIL import Image

    target = set(indices)
    if not target or min(target) < 0:
        raise ValueError("请指定从零起算的非负帧号")
    root = data_root()
    check_volume(root, 32 * 1024**2 + len(target) * 1024**2)
    folder = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime("bev-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    record = freeze(folder)
    record.update(status="incomplete", source_bag=str(bag), ground_truth=None, sensors="前视图、激光、惯导",
                  frames="前左上，车前为图上方，格值 -1 未知、0 地面回波、1 障碍回波",
                  clock="原始观测时戳，纳秒", views=[], report="experiments/street-game-simulation/REPORT.md")
    atomic_write_json(folder / "manifest.json", record, ensure_ascii=False, indent=2)
    try:
        for index, (stamp, frame) in enumerate(sensor_frames(bag)):
            if index not in target:
                continue
            measurement = street_measurement(frame["/street/rgb"], frame["/street/lidar"], frame["/street/imu"])
            view = StreetView(lambda: measurement).read_observation()
            grid = view["local_occupancy"]
            picture = folder / f"{index:05d}.png"
            Image.fromarray(view["front_bev_rgb"]).save(picture)
            np.save(picture.with_suffix(".npy"), grid, allow_pickle=False)
            record["views"].append(dict(index=index, stamp_ns=stamp, resolution_m=view["resolution_m"],
                                        picture=picture.name, sha256=sha256_file(picture),
                                        cells=np.bincount((grid + 1).ravel(), minlength=3).tolist()))
            print(f"已写入双联图和局部切片 {index}，源时戳 {stamp}", flush=True)
            target.remove(index)
            if not target:
                break
        if target:
            raise ValueError(f"指定帧超出录包范围 {sorted(target)}")
        record["status"] = "rendered"
    finally:
        atomic_write_json(folder / "manifest.json", record, ensure_ascii=False, indent=2)
    return folder
