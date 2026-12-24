"""先冻结实测点、前端位姿、可见域和纯激光预测，整个阶段不读取评分文件。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap, SphericalOccupancyConfig, SphericalOccupancyEngine, sensor_profile_preset,
)
from embodied_navigation.localization_mapping.midterm_map.visual_projection import visible_returns

from paired_input import iter_paired


ZONES = ("corridor", "lobby", "room", "stairs")
NAMES = tuple(f"{zone}-{case}" for zone in ZONES for case in ("static", "walk"))


def checked_file(path: Path, expected: str) -> Path:
    """拒绝改变过的基准、位姿、掩码和图像，避免混入不同回放。"""
    if sha256_file(path) != expected:
        raise ValueError(f"文件与冻结记录不一致 {path}")
    return path


def stats_ms(samples) -> dict:
    """把单次处理耗时汇总为毫秒统计。"""
    return dict(mean=float(np.mean(samples)), p95=float(np.percentile(samples, 95)), max=float(max(samples)))


def read_gray(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """解码实际相机图像，禁止把缺帧当成无运动。"""
    import cv2

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != shape:
        raise ValueError(f"相机图像缺失、损坏或分辨率与标定不符 {path}")
    return gray


def _freeze_sequence(source: Path, target: Path, name: str) -> dict:
    root = source / "input" / name
    pose = source / "results" / name / "ref" / "aft_mapped_to_init.tum"
    inputs = {str(p.relative_to(source)): sha256_file(p) for p in (
        root / "calib.json", root / "cloud.bin", root / "images.csv", pose,
    )}
    calibration = load_json(root / "calib.json")
    camera = PinholeCamera(*(calibration[k] for k in ("fx", "fy", "cx", "cy")))
    shape = (calibration["height"], calibration["width"])
    config = SphericalOccupancyConfig(
        profile=sensor_profile_preset("os1_32"), enable_cluster_voting=True, auto_calibrate_sensor=True,
    )
    settings = asdict(config)
    store = MidtermSpatialMap(voxel_size=0.5)
    store.register_submap("s0")
    engine = SphericalOccupancyEngine(store, config)
    frames, times = [], []
    columns = {k: [] for k in ("valid", "visible", "lidar", "visible_xyz_odom")}
    for sample in iter_paired(source, name):
        frame = sample.frame
        t0 = perf_counter()
        decision = engine.process_frame(frame)
        times.append((perf_counter() - t0) * 1000)
        # 相机配对与可见域只用于评估，不传入激光分类器。
        xyz = transform_points(frame.T_odom_body @ frame.T_body_lidar, frame.points_lidar)
        visible = visible_returns(xyz, sample.valid, camera, sample.T_cam_odom, shape)
        read_gray(sample.image_path, shape)
        frames.append(dict(
            sample.meta, T_cam_odom=sample.T_cam_odom.tolist(), image_sha256=sha256_file(sample.image_path),
            visible_count=int(visible.sum()),
        ))
        columns["visible_xyz_odom"].append(xyz[visible])
        columns["valid"].append(sample.valid)
        columns["visible"].append(visible)
        columns["lidar"].append(decision.dynamic_mask)
    masks_path = target / f"{name}.npz"
    np.savez(masks_path, **{k: np.concatenate(parts) for k, parts in columns.items()})
    rec = dict(
        name=name, inputs=inputs, calibration=calibration, camera=asdict(camera), shape=shape,
        requested=settings, effective=asdict(engine.config), frames=frames,
        lidar_ms=stats_ms(times), masks_sha256=sha256_file(masks_path),
    )
    index = target / f"{name}.json"
    atomic_write_json(index, rec, allow_nan=False, indent=2)
    return dict(index_sha256=sha256_file(index), frames=len(frames), lidar_ms=rec["lidar_ms"])


def freeze(source: Path, target: Path) -> None:
    """独占新目录，只有八段齐全才发布清单。"""
    target.mkdir(parents=True, exist_ok=False)
    sequences = {}
    for name in NAMES:
        sequences[name] = _freeze_sequence(source, target, name)
        print(name, sequences[name]["frames"], flush=True)
    atomic_write_json(target / "manifest.json", dict(sequences=sequences), indent=2)


def load_sequence(base: Path, name: str) -> tuple[dict, Path]:
    """验证清单和点序相关文件，调用者按需加载所需列。"""
    rows = load_json(base / "manifest.json")["sequences"]
    if set(rows) != set(NAMES):
        raise ValueError("八段基准不完整")
    rec = load_json(checked_file(base / f"{name}.json", rows[name]["index_sha256"]))
    return rec, checked_file(base / f"{name}.npz", rec["masks_sha256"])


def frame_slices(frames):
    """按完整入选扫的拼接序列及其可见子集分别切片。"""
    cursor = shown = 0
    for meta in frames:
        raw = slice(cursor, cursor + meta["count"])
        probes = slice(shown, shown + meta["visible_count"])
        yield meta, raw, probes
        cursor, shown = raw.stop, probes.stop
