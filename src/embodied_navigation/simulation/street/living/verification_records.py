"""独立核对可见帧、人审片、前端日志与计分误差，避免多份收据同时沿用一处过期统计。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from ..livo_integrity import verified_camera_ticks
from ..recording import matched_rows
from ..rtx_audit import DEPTH, IMU, LIDAR, RGB, SCAN, source_rows

STAGES = ("lio", "post_vio")
TABLES = tuple(t for stage in STAGES for t in ("online_" + stage, "replay_" + stage, stage + "_delta"))


def verify_film(run, score, video, film):
    """逐帧对照传感器原始整数头。物理时刻只允许已有的纳秒量化，不找最近帧。"""
    shots = load_json(video / "shots.json")
    count = film["count"]
    if (shots["source_sha256"] != film["inputs"]["private/frames.npz"] or len(shots["frames"]) != count
            or load_json(video / "renderer.json")["frames"] != count
            or film["decoded"]["avg_frame_rate"] != "10/1" or film["decoded"]["codec_name"] != "h264"):
        raise ValueError("人审片画面数、物理轨迹或编码不符")
    with np.load(score / "sightings.npz", allow_pickle=False) as samples:
        stamps = samples["stamp_ns"]
        ticks = np.rint(samples["times"] * 1.e9).astype(np.int64)
    actual = verified_camera_ticks(run / "native")
    scans = [row["stamp_ns"] for row in source_rows(run / "native/capture/rtx_lidar_frames.jsonl")]
    if not np.array_equal(stamps, actual) or len(scans) != count:
        raise ValueError("评分或人审画面的原始头与采集记录不符")
    verify_shots(film, shots["frames"], source_rows(video / "frames.jsonl"), stamps, ticks, scans)
    return stamps


def verify_shots(film, shots, rows, stamps, ticks, scans):
    offsets = []
    for n, (row, shot, scan) in enumerate(matched_rows(rows, shots, scans)):
        i, headers, tick = row["index"], row["source_ns"], row["physics_ns"]
        if (row["video_index"] != n or not 0 <= i < len(stamps) or i != shot["index"]
                or tick != film["first_ns"] + n * 100_000_000 or tick != ticks[i] or tick != shot["physics_ns"]
                or headers != {RGB: stamps[i], DEPTH: stamps[i], LIDAR: scan}
                or abs(scan - tick) > 1 or abs(headers[RGB] - tick) > 1):
            raise ValueError(f"第 {n} 帧实拍、旁观或物理时刻不一致")
        offsets.append(abs(headers[RGB] - scan))
    if (not offsets or len(offsets) != film["count"] or film["last_ns"] != shots[-1]["physics_ns"]
            or max(offsets) != film["max_header_delta_ns"]
            or sum(bool(dt) for dt in offsets) != film["quantized_headers"]):
        raise ValueError("人审片范围或原始头差统计不一致")


def check_series(table, values, keys, ticks):
    """按原误差列重算位置和角度，直差表额外核对索引。"""
    if (not np.array_equal(table["stamp_ns"], ticks) or
            ("replay_index" in table and not np.array_equal(table["replay_index"], np.arange(len(ticks))))):
        raise ValueError("误差序列存在移位、漏帧或错序")
    for name, key in zip(("err_3d_m", "aoe_deg"), keys):
        x = np.asarray(table[name], dtype=np.float64)
        if (x.shape != ticks.shape or not np.isfinite(x).all() or (x < 0).any()
                or float(np.sqrt(np.mean(x * x))) != values[key]["rmse"]):
            raise ValueError("误差序列与位置或角度摘要不同")


def verify_tables(private, scores, comp, record, ticks):
    """线上和离线各两个阶段，另两份同戳直差均须全长。"""
    dense = scores.get("dense")
    if (dense is None) != (record.get("online_estimates") is None):
        raise ValueError("全帧旁录与误差表缺一")
    if dense is None:
        return
    changes = dense["changed_updates_ns"]
    if (dense["initial_reference"] != "online_post_vio" or changes != sorted(set(changes))
            or not set(changes) <= set(ticks) or dense["replay_updates"] != comp["visual_updates"]
            or any(dense[k] != comp[k] for k in ("first_ns", "last_ns"))
            or any(m["samples"] != len(ticks) for m in dense["metrics"].values())):
        raise ValueError("在线与复播未按统一参考或完整观测比较")
    for source in ("online", "replay"):
        proof = dense[source + "_proof"]
        if (any(proof[k] != comp[k] for k in ("first_ns", "last_ns", "paired"))
                or proof["visual_updates"] != dense[source + "_updates"]
                or proof["log_sha256"] != record["input_evidence"]["files"][source]["fastlivo_debug/mat_out.txt"]):
            raise ValueError("估计证据与前端原日志不符")
    proof = dense["online_proof"]
    if (proof != record["online_estimates"].get("proof", proof)
            or any(proof[k] != record[k] for k in ("map_sha256", "keyframes"))):
        raise ValueError("在线旁录与地图或封存记录不符")
    for name in TABLES:
        with np.load(private / "dense" / (name + ".npz"), allow_pickle=False) as table:
            if name.endswith("_delta"):
                if "replay_index" not in table:
                    raise ValueError("直差缺少复播时戳索引")
                group = dense["stages"][name[:-6]]["pairwise_base"]
                check_series(table, group, ("translation_m", "rotation_deg"), ticks)
            else:
                check_series(table, dense["metrics"][name], ("ate_3d_m", "aoe_deg"), ticks)


def verify_coverage(native, replay, record, ref, audit, scores, digest, stamps):
    """从第一条在线估计切入，要求启动期与后续全帧合起来正好覆盖该场相机。"""
    comp = ref["comparison"]
    paired = comp["paired"]
    counts = audit["stamps"]
    ticks = stamps[comp["camera_before_estimates"]:]
    if (paired <= 0 or paired != record["paired"] or comp["sync_samples"] != counts[SCAN]["received"]
            or paired + comp["camera_before_estimates"] != counts[RGB]["received"]
            or paired != comp["visual_updates"] + comp["without_visual_update"]
            or len(ticks) != paired or ticks[0] != comp["first_ns"] or ticks[-1] != comp["last_ns"]
            or record["truth_steps"] != counts[IMU]["received"]
            or any(row["samples"] != paired for row in scores["replay"]["metrics"].values())):
        raise ValueError("同步、物理步或前端估计未完整覆盖原始输入")
    camera = replay / "config/camera.json"
    mount = load_json(camera)["sensor_installation"]
    fields = load_json(native / "observer/launch.json")["camera_calibration"]["selected_fields"]
    if (record["calibration"] != replay.name + "/config/camera.json" or camera.resolve() != camera
            or record["imu_translation_in_base"] != mount["imu_translation_in_base"]
            or any(mount[k] != value for k, value in fields.items())
            or digest(native / "map/map.json") != record["map_sha256"]
            or record["replay_commit"] != ref["commit"] or record["same_runtime"] != ref["same_runtime"]):
        raise ValueError("标定、地图或复播来源已变化")
    return ticks
