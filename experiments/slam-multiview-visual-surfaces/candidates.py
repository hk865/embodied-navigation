"""从原始扫描重放多时间窗候选，在分配轨迹号前只查询可见候选。"""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap, ShadowMidtermTracker, ShadowTrackConfig,
    SphericalOccupancyConfig, SphericalOccupancyEngine, observe_candidate_frame, sensor_profile_preset,
)
from embodied_navigation.localization_mapping.midterm_map.visual_motion import VisualMotionProbe
from baseline import NAMES, checked_file, frame_slices, load_sequence, read_gray, stats_ms
from paired_input import iter_paired


def _sequence(source: Path, base: Path, target: Path, name: str) -> dict:
    rec, masks = load_sequence(base, name)
    for path, digest in rec["inputs"].items():
        checked_file(source / path, digest)
    with np.load(masks, allow_pickle=False) as frozen:
        visible, valid = frozen["visible"], frozen["valid"]
    store = MidtermSpatialMap(voxel_size=0.5)
    store.register_submap("s0")
    config = SphericalOccupancyConfig(
        profile=sensor_profile_preset("os1_32"), enable_cluster_voting=True,
        auto_calibrate_sensor=True, max_keyframes=10, kf_retention_policy="multiscale",
    )
    settings = asdict(config)
    engine = SphericalOccupancyEngine(store, config)
    tracker = ShadowMidtermTracker(ShadowTrackConfig(enable_moving_continuation=True))
    probe = VisualMotionProbe(PinholeCamera(**rec["camera"]))
    times = []
    columns = {}
    for sample, (meta, raw, _) in zip(iter_paired(source, name), frame_slices(rec["frames"]), strict=True):
        if (any(meta[k] != v for k, v in sample.meta.items())
                or not np.array_equal(sample.T_cam_odom, meta["T_cam_odom"])
                or not np.array_equal(sample.valid, valid[raw])):
            raise ValueError(f"{name} 时间轴、投影或有效点序与冻结输入不符")
        gray = read_gray(checked_file(sample.image_path, meta["image_sha256"]), tuple(rec["shape"]))
        start = perf_counter()
        result = observe_candidate_frame(
            sample.frame, engine, tracker, probe, image_stamp_ns=meta["image_ns"],
            gray=gray, T_cam_odom=sample.T_cam_odom, valid=sample.valid,
        )
        times.append((perf_counter() - start) * 1000)
        if not np.array_equal(visible[raw], result.visible):
            raise ValueError(f"{name} 可见域与冻结分母不符")
        for key, value in dict(
            dynamic_mask=result.decision.dynamic_mask, early=result.early, continuation=result.continuation,
            point_track_ids=result.tracking.point_track_ids, candidate_track_ids=result.tracking.candidate_track_ids,
            checked=result.visual.checked, motion=result.visual.motion, residual_px=result.visual.residual_px,
        ).items():
            columns.setdefault(key, []).append(value)
    path = target / f"{name}.npz"
    np.savez_compressed(path, **{key: np.concatenate(values) for key, values in columns.items()})
    return dict(masks_sha256=sha256_file(path), frames=len(times), total_ms=stats_ms(times),
                lidar=settings, effective=asdict(engine.config), tracker=asdict(tracker.config),
                flow=asdict(probe.config))


def run_candidates(source: Path, base: Path, target: Path) -> None:
    """与首轮基准共用输入和可见域，单独冻结多时间窗激光结果，不读取标签。"""
    target.mkdir(parents=True, exist_ok=False)
    digest = sha256_file(base / "manifest.json")
    sequences = {}
    for name in NAMES:
        sequences[name] = _sequence(source, base, target, name)
        print(name, sequences[name]["total_ms"], flush=True)
    checked_file(base / "manifest.json", digest)
    atomic_write_json(target / "manifest.json", dict(
        variant="pre_association", base_sha256=digest, sequences=sequences, opencv=cv2.__version__, threads=cv2.getNumThreads(),
    ), indent=2, allow_nan=False)
