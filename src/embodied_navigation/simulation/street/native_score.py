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
from .livo_review import check_pose, estimate_groups, pose_status, verified_output
from .rtx_audit import IMU, LIO_ODOMETRY, POST_VIO, POST_STATUS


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


def _read_estimates(folder, *, online=False):
    from embodied_navigation.localization_mapping.backend.node import pose_matrix

    ticks, lio, post, updates = [], [], [], []
    for stamp, group in estimate_groups(folder, online=online):
        ticks.append(stamp)
        for name in (LIO_ODOMETRY, POST_VIO):
            check_pose(group[name])
        lio.append(pose_matrix(group[LIO_ODOMETRY].pose.pose))
        post.append(pose_matrix(group[POST_VIO].pose.pose))
        updates.append(pose_status(group[POST_STATUS])["visual_update_applied"])
    return ticks, dict(lio=lio, post_vio=post), updates


def _replay_poses(replay, comparison):
    verified_output(replay, "estimates", comparison)
    ticks, poses, updates = _read_estimates(replay)
    if (not ticks or len(ticks) != comparison["paired"] or ticks[0] != comparison["first_ns"]
            or ticks[-1] != comparison["last_ns"]):
        raise ValueError("复播估计与配对收据不一致")
    return ticks, poses, updates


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


def matching_indices(stamps, ticks):
    """完整在线关键帧必须逐一精确落在复播序列上。不能求交集后把未匹配项丢掉。"""
    for values in (stamps, ticks):
        a = np.asarray(values)
        if a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or np.any(a[1:] <= a[:-1]):
            raise ValueError("同戳评分要求非空、严格递增的整数纳秒序列")
    source = np.asarray(stamps, dtype=np.int64)
    candidates = np.asarray(ticks, dtype=np.int64)
    indices = np.searchsorted(candidates, source)
    if indices[-1] >= len(candidates) or not np.array_equal(candidates[indices], source):
        raise ValueError("存在未严格命中复播原始时戳的在线关键帧")
    return indices


def stage_evidence(native, replay, indices, raw, post):
    """配置与落盘坐标双重核查，避免把在线视觉更新后的关键帧同纯雷达惯导阶段比较。"""
    files = dict(online_camera=native / "capture/experiment.json",
                 online_manifest=native / "observer/preflight.json",
                 replay_manifest=replay / "observer/preflight.json",
                 online_log=native / "observer/fastlivo_debug/mat_out.txt",
                 replay_log=replay / "observer/fastlivo_debug/mat_out.txt")
    missing = [k for k, f in files.items() if not f.is_file()]
    if missing:
        return dict(verified=False, reason="缺少后视觉阶段核验材料", missing=missing)
    hashes = {key: sha256_file(path) for key, path in files.items()}
    if load_json(files["online_camera"]).get("odometry_topic") != POST_VIO:
        return dict(verified=False, reason="在线采集未绑定后视觉里程计", files=hashes)
    details = {}
    for label, sample, poses in (("online", indices, raw), ("replay", slice(None), post)):
        config = load_json(files[label+"_manifest"])
        contract = config.get("post_vio_output_contract") or {}
        if (config.get("post_vio_odometry_enabled") is not True
                or contract.get("pose_source") != "livo_post_vio" or contract.get("state_stage") != "post_vio"):
            return dict(verified=False, reason="后视觉输出契约缺失或不符", stage=label, files=hashes)
        # 前端日志每个处理时刻有两行，第二行是后视觉。有限精度日志仅交叉验证阶段，
        # 绝不用于匹配估计时间或替代完整精度的位姿矩阵。
        log = np.loadtxt(files[label+"_log"], ndmin=2)
        if (len(log) != 2*len(post) or log.shape[1] < 7
                or not np.array_equal(log[::2, 0], log[1::2, 0])):
            return dict(verified=False, reason="双阶段坐标日志覆盖不完整", stage=label, files=hashes)
        xyz = np.char.mod("%.6g", np.asarray(poses)[:, :3, 3]).astype(float)
        matched = [int(np.all(log[k::2, 4:7][sample] == xyz, axis=1).sum()) for k in (0, 1)]
        details[label] = dict(samples=len(xyz), lio_matches=matched[0], post_vio_matches=matched[1])
        if matched[1] != len(xyz):
            return dict(verified=False, reason="不能通过后视觉平移坐标交叉核验", stage=label,
                        files=hashes, checks=details)
    return dict(verified=True, topic=POST_VIO, files=hashes, checks=details)


def matched_score(private, truth, stamps, raw, final, ticks, poses, mount, *, native, replay):
    """四轨共用原生输入关键帧前五秒的一次刚体对齐。直接位姿差另按相同基座计算。"""
    indices = matching_indices(stamps, ticks)
    evidence = stage_evidence(native, replay, indices, raw, poses["post_vio"])
    if not evidence["verified"]:
        return dict(comparable=False, reason=evidence["reason"], evidence=evidence)
    post = np.asarray(poses["post_vio"])[indices]
    trajectories = dict(input_odom=raw, replay_post_vio=post, replay_lio=np.asarray(poses["lio"])[indices],
                        final_map=final)
    result = score_group(private, truth, stamps, trajectories, mount)
    difference = direct_difference(private, stamps, raw, post, mount, indices)
    metrics = result["metrics"]
    baseline = metrics["input_odom"]["ate_3d_m"]["rmse"]
    candidate = metrics["replay_post_vio"]["ate_3d_m"]["rmse"]
    result.update(comparable=True, matched=len(indices), replay_total=len(ticks),
                  replay_only=len(ticks)-len(indices), evidence=evidence,
                  post_vio_minus_input_ate_rmse_m=candidate-baseline, pairwise_base=difference,
                  definition="全体在线关键帧与复播逐纳秒同戳。后视觉与原生输入的差值为复播减在线，仅比较该组。"
                             "两轨直接位姿差不作二次拟合。复播其余采样仍在全量组单独计分。")
    return result


def direct_difference(private, stamps, raw, post, mount, indices, *, name="pairwise"):
    """完全相同的安装变换与纳秒时刻。直接位姿差不拟合原点。"""
    seconds = np.asarray(stamps, dtype=np.int64) / 1e9
    conversion, _ = evaluation._build_imu_to_base_transform(mount)
    online_base = evaluation.apply_right_transform(np.asarray(raw), conversion)
    replay_base = evaluation.apply_right_transform(post, conversion)
    difference, series = evaluation.compute_trajectory_metrics(replay_base, online_base, seconds)
    np.savez_compressed(private / (name + ".npz"), stamp_ns=np.asarray(stamps, dtype=np.int64),
                        replay_index=indices, **series)
    return dict(translation_m=difference["ate_3d_m"], rotation_deg=difference["aoe_deg"])


def dense_score(private, truth, original, repeated, mount):
    """全频双阶段分别比对，拒绝跳帧。四条轨迹共享在线后视觉起点，更新掩码不同也明列。"""
    stamps, online, first_updates = original
    ticks, replay, second_updates = repeated
    indices = matching_indices(stamps, ticks)
    if len(indices) != len(ticks):
        raise ValueError("在线观测缺少复播时刻，不能对交集评分")
    trajectories = {source + "_" + stage: data[stage] for stage in ("post_vio", "lio")
                    for source, data in (("online", online), ("replay", replay))}
    result = score_group(private, truth, ticks, trajectories, mount)
    changes = np.flatnonzero(np.asarray(first_updates) != np.asarray(second_updates))
    result.update(matched=len(ticks), changed_updates_ns=np.asarray(ticks)[changes].tolist(),
                  online_updates=sum(first_updates), replay_updates=sum(second_updates), stages={})
    for stage in ("post_vio", "lio"):
        direct = direct_difference(private, ticks, online[stage], replay[stage], mount, indices, name=stage+"_delta")
        before, after = (result["metrics"][prefix + stage] for prefix in ("online_", "replay_"))
        result["stages"][stage] = dict(pairwise_base=direct,
                                      ate_delta_m=after["ate_3d_m"]["rmse"] - before["ate_3d_m"]["rmse"],
                                      aoe_delta_deg=after["aoe_deg"]["rmse"] - before["aoe_deg"]["rmse"])
    return result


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
        repeated = _replay_poses(replay, ref["comparison"])
        ticks, poses, _ = repeated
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
        result["matched"] = matched_score(private / "matched", truth, stamps, raw, final, ticks, poses, mount,
                                          native=native, replay=replay)
        meta["matched_comparable"] = result["matched"]["comparable"]
        online = load_json(source / "manifest.json").get("online_estimates")
        if online is not None:
            if online["exit"] != 0:
                raise ValueError("在线双阶段录包进程未成功退出")
            verified_output(source / "private", "online", online)
            meta["online_estimates"] = online
            original = _read_estimates(source / "private", online=True)
            result["dense"] = dense_score(private / "dense", truth, original, repeated, mount)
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
