"""只在采集和回放封存后对位姿评分。真值、对齐矩阵和轨迹均不进入感知或运动接口。"""

from datetime import datetime, timezone
from pathlib import Path
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.common.time import float32_sensor_time_tolerance
from embodied_navigation.localization_mapping.backend import evaluation
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from embodied_navigation.project import data_root
from .launch import check_volume, freeze
from .livo_review import estimate_groups
from .rtx_audit import IMU, LIO_ODOMETRY, POST_VIO


def score_group(private, truth, stamp_ns, trajectories, mount):
    """同一批时间点只用首条轨迹前五秒求一次刚体对齐，保留其他轨迹原有偏差。"""
    ticks = np.asarray(stamp_ns, dtype=np.int64)
    if not len(ticks) or np.any(np.diff(ticks) <= 0):
        raise ValueError("轨迹为空、重复或逆序")
    seconds = ticks.astype(float) / 1e9
    # 禁止借用评测器边缘容差把覆盖外的位姿夹到真值的端点。
    if seconds[0] < truth.stamps_s[0] or seconds[-1] > truth.stamps_s[-1]:
        raise ValueError("轨迹超出真值覆盖范围")
    reference = truth.interpolate(seconds)
    conversion, _ = evaluation._build_imu_to_base_transform(mount)
    private.mkdir(mode=0o700)
    evaluation.write_tum_trajectory(private / "truth.tum", seconds, reference)
    origin = None
    scores = {}
    for name, poses in trajectories.items():
        raw = np.asarray(poses, dtype=float)
        if raw.shape != reference.shape or not np.isfinite(raw).all():
            raise ValueError("估计位姿数量、维度或数值不符")
        base = evaluation.apply_right_transform(raw, conversion)
        if origin is None:
            origin = evaluation.compute_initial_se3_alignment(base, reference, seconds, init_window_s=5.0)
        aligned = evaluation.apply_left_transform(origin, base)
        scores[name], series = evaluation.compute_trajectory_metrics(aligned, reference, seconds)
        evaluation.write_tum_trajectory(private / (name + ".tum"), seconds, aligned)
        np.savez_compressed(private / (name + ".npz"), stamp_ns=ticks, raw_imu=raw, aligned_base=aligned, **series)
    return dict(first_ns=int(ticks[0]), last_ns=int(ticks[-1]), initial_reference=next(iter(trajectories)),
                aligned_samples=int(np.count_nonzero(seconds - seconds[0] <= 5)), left_se3=origin.tolist(),
                metrics=scores)


def synced_truth(stream, imu):
    """记录数量相同仍可能整段错位，另验物理网格和起止边界。"""
    truth = evaluation.load_truth_stream(stream)
    tolerance = float32_sensor_time_tolerance(float(truth.stamps_s[-1]))
    if (len(truth.stamps_s) != imu["received"] or not np.isfinite(truth.positions).all()
            or max(abs(truth.stamps_s[0] - imu["first_ns"] / 1e9),
                   abs(truth.stamps_s[-1] - imu["last_ns"] / 1e9)) > tolerance
            or not np.allclose(np.diff(truth.stamps_s), 0.005, rtol=0, atol=1e-9)):
        raise ValueError("真值必须覆盖原生惯导的每个物理步")
    return truth


def _replay_poses(replay, comparison):
    from embodied_navigation.localization_mapping.backend.node import pose_matrix

    files = {"estimates/" + p.name: sha256_file(p) for p in (replay / "estimates").glob("*.mcap")}
    if not files or files != {k: v for k, v in comparison["files"].items() if k.startswith("estimates/")}:
        raise ValueError("前端输出包已改变")
    ticks, lio, post = [], [], []
    for stamp, group in estimate_groups(replay):
        ticks.append(stamp)
        lio.append(pose_matrix(group[LIO_ODOMETRY].pose.pose))
        post.append(pose_matrix(group[POST_VIO].pose.pose))
    if (not ticks or len(ticks) != comparison["paired"] or ticks[0] != comparison["first_ns"]
            or ticks[-1] != comparison["last_ns"]):
        raise ValueError("复播估计与配对收据不一致")
    return ticks, dict(lio=lio, post_vio=post)


def verified_replay_source(replay, runs):
    ref = load_json(replay / "manifest.json")
    if ref["status"] != "replayed" or not ref.get("fast_livo_complete_scan"):
        raise ValueError("须先封存通过完整扫描核验的回放")
    source = (runs / ref["source_bag"]).resolve().parent
    if source.parent != runs or ref["source_bag"] != source.name + "/sensors":
        raise ValueError("只允许本实验的原生包")
    original = load_json(source / "manifest.json")
    audit = load_json(source / "audit.json")
    if (original["status"] != "recorded" or original["commit"] != ref["source_commit"]
            or not audit["complete"] or audit["files"] != ref["files"]):
        raise ValueError("原生采集与回放未绑定同一输入")
    return source, ref, audit


def score(replay: Path):
    """只读回放与对应原始场次。原生地图只比较同批关键帧的原始里程计和封存终图。"""
    root = data_root()
    runs = (root / "runs/street-game-simulation").resolve()
    replay = replay.resolve()
    replay.relative_to(runs)
    source, ref, audit = verified_replay_source(replay, runs)
    native = source / "native"
    stream = native / "capture/truth_scoring_stream.jsonl"
    mount = evaluation.load_imu_in_base_from_preflight(native / "observer/preflight.json")
    calibration = replay / "config/camera.json"
    if not np.array_equal(mount, load_json(calibration)["sensor_installation"]["imu_translation_in_base"]):
        raise ValueError("原始场次与复播的惯导安装偏移不一致")
    check_volume(root, 64 * 1024**2)
    folder = runs / datetime.now(timezone.utc).strftime("score-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(mode=0o700)
    private = folder / "private"
    private.mkdir(mode=0o700)
    print(folder, flush=True)
    meta = freeze(folder)
    meta.update(status="incomplete", source_bag=ref["source_bag"], source_commit=ref["source_commit"],
                fast_livo_complete_scan=True, source_go2_physics=True, same_runtime=ref["same_runtime"],
                replay=replay.name, replay_commit=ref["commit"], replay_manifest_sha256=sha256_file(replay / "manifest.json"),
                sensors=None, ground_truth=str(stream.relative_to(runs)), truth_sha256=sha256_file(stream),
                calibration=str(calibration.relative_to(runs)), imu_translation_in_base=mount.tolist(),
                clock="仿真纳秒，真值按物理步线性插值位置、球面插值姿态，前五秒仅作刚体对齐",
                frames="原始位姿在惯导原点，评分位姿为场地坐标系下的基座，米制，无尺度拟合",
                report="experiments/street-game-simulation/REPORT.md", scores="private/scores.json")
    manifest = folder / "manifest.json"
    atomic_write_json(manifest, meta, ensure_ascii=False)
    try:
        truth = synced_truth(stream, audit["stamps"][IMU])
        ticks, poses = _replay_poses(replay, ref["comparison"])
        result = dict(replay=score_group(private / "replay", truth, ticks, poses, mount))
        stamps, raw, final = [], [], []
        for kf, corrected, _ in MapStore.iter_keyframes_from_dir(native / "map"):
            stamps.append(kf.stamp_ns)
            raw.append(kf.T_odom_body)
            final.append(corrected)
        if len(stamps) != load_json(native / "backend_status.json")["keyframes"] or not set(stamps) <= set(ticks):
            raise ValueError("关键帧数目或观测时刻与原生记录不符")
        result["recording"] = score_group(private / "recording", truth, stamps,
                                          dict(input_odom=raw, final_map=final), mount)
        atomic_write_json(private / "scores.json", result, allow_nan=False, indent=2)
        meta.update(status="scored", truth_steps=len(truth.stamps_s), paired=len(ticks), keyframes=len(stamps),
                    map_sha256=sha256_file(native / "map/map.json"),
                    files={str(p.relative_to(private)): sha256_file(p) for p in private.rglob("*") if p.is_file()})
    except BaseException:
        meta.update(error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(manifest, meta, ensure_ascii=False, indent=2)
    return folder
