"""核对同输入的相机和惯导时间轴、修订和留出热换。首发与末次局部修订分开评分。"""

import argparse
from pathlib import Path
import re
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.localization_mapping.backend.evaluation import TruthTrajectory
from embodied_navigation.localization_mapping.continuous_surface.continuity import MotionContinuity
from embodied_navigation.localization_mapping.midterm_map.stream_metrics import (
    MAX_AGE_NS, TRACKING, check_stream, poses, stats,
)
from m3dgr_metrics import Reference
from matrix import NO_BA, prefix, save


def frozen_frames(time, events):
    """将每个关键帧的冻结决定展开到它审查的整段，尾部也不能越过新发生的退化。"""
    indices = np.arange(len(time))
    keys = (indices + 4) // 5
    frozen = events["blocked"][np.minimum(keys, len(events)-1)].astype(bool)
    tail = keys >= len(events)
    if time["activated"][tail].any():
        frozen[tail] = True
    return frozen


def final_poses(t, online, updates, frozen=None):
    """每个关键帧取最后一次优化结果，向非关键帧插值其相对首发的左修正量。"""
    keys, last = np.unique(updates[::-1, 1].astype(np.int64), return_index=True)
    np.testing.assert_array_equal(keys, t[::5])
    revised = poses(updates[::-1][last, 2:].astype(float))
    delta = revised @ np.linalg.inv(online[::5])
    clock = (t - t[0]) * 1e-9
    corrections = TruthTrajectory(clock[::5], delta[:, :3, 3], Rotation.from_matrix(delta[:, :3, :3]))
    final = corrections.interpolate(np.minimum(clock, clock[::5][-1])) @ online
    np.testing.assert_allclose(final[::5], revised, atol=1e-9, rtol=0)
    # 即便前一关键帧被后续复访，插值也不能把左修订传播到冻结区间。
    if frozen is not None:
        # 先审查原生修订，避免随后屏蔽插值时掩盖历史关键帧被错误回写。
        held = frozen[::5]
        np.testing.assert_allclose(revised[held], online[::5][held], atol=1e-8, rtol=0)
        final[frozen] = online[frozen]
    return final


def sensor_times(source, meta):
    """从锁定的输入流重新取得原始头戳，不能把各臂同时丢掉的帧当作完整。"""
    path = source / "input.bin"
    if sha256_file(path) != meta["input_sha256"]:
        raise ValueError("测量流与回放收据不符")
    parsed = {kind: [] for kind in meta["counts"]}
    with path.open("rb") as stream:
        while header := stream.read(13):
            kind, stamp, size = struct.unpack("<cQI", header)
            parsed[kind.decode()].append(stamp)
            stream.seek(size, 1)
        assert stream.tell() == path.stat().st_size
    assert {k: len(v) for k, v in parsed.items()} == meta["counts"]
    return {k: np.asarray(v, dtype=np.int64) for k, v in parsed.items()}


def verify_publication(case, events, time, correction, online, final, swapped):
    """从逐帧状态重算每个关键帧的许可，验证换根与坐标修订版本彼此独立。"""
    guarded = np.array([time["activated"][max(0, j-4):j+1].any() for j in range(0, len(time), 5)])
    np.testing.assert_array_equal(events["guarded"], guarded)
    low_rank = (events["minimum"] < 400.) | (events["ratio"] < .008)
    blocked = guarded | low_rank | (events["weak"] != 0) | (events["ba_accepted"] == 0)
    np.testing.assert_array_equal(events["blocked"], blocked)
    np.testing.assert_array_equal(events["geometry_revision"], np.cumsum(events["ba_accepted"]))
    np.testing.assert_array_equal(events["applied_revision"][swapped], events["geometry_revision"][swapped])
    assert not np.any(swapped & blocked)
    pure = case in ("geometry", "combined_fixed")
    np.testing.assert_array_equal(events["retained"], (~blocked) & (not pure))
    if pure:
        np.testing.assert_array_equal(correction, np.broadcast_to(np.eye(4), correction.shape))
        np.testing.assert_allclose(final, online, atol=1e-9, rtol=0)
    # 每次未修订的时刻必须精确沿用上一版。弱帧的历史输出同样不可回写。
    frozen = np.ones(len(time), bool)
    frozen[::5] = events["retained"] == 0
    prior = np.concatenate([np.eye(4)[None], correction[:-1]])
    np.testing.assert_array_equal(correction[frozen], prior[frozen])
    hold = frozen_frames(time, events)
    np.testing.assert_array_equal(final[hold], online[hold])
    return dict(guard_intervals=int(guarded.sum()), blocked=int(blocked.sum()),
                geometry_revisions=int(events["ba_accepted"].sum()),
                low_rank=int((low_rank & (events["ba_accepted"] != 0)).sum()))


def read_case(path, case, sensors, reference):
    """核验产物摘要和同戳配对，基线不执行 BA，最终位姿等于首发。"""
    receipt = load_json(path / "receipt.json")
    assert receipt["returncode"] == 0 and receipt["config_sha256"] == sha256_file(path / "config.yaml")
    for name, expected in receipt["files"].items():
        if sha256_file(path / name) != expected:
            raise ValueError(f"回放后产物已变更 {path / name}")
    match = re.search(r"回放完成 (\d+) (\d+) (\d+) (\d+) (\d+)", (path / "run.log").read_text())
    imu, scans, images, frames, keys = map(int, match.groups())
    assert {k: len(v) for k, v in sensors.items()} == dict(I=imu, O=scans, C=images)
    rows = np.loadtxt(path / "online.txt", dtype=str)
    t = rows[:, 0].astype(np.int64)
    assert len(t) == frames
    first_camera = int(np.searchsorted(sensors["C"], t[0]))
    np.testing.assert_array_equal(t, sensors["C"][first_camera:first_camera+frames])
    data = rows[:, 1:].astype(float)
    online, correction, live = [poses(data[:, i:i+7]) for i in (0, 7, 14)]
    np.testing.assert_allclose(online, correction @ live, atol=1e-8, rtol=0)
    time = np.genfromtxt(path / "frames.txt", names=True, dtype=None, encoding="utf-8")
    np.testing.assert_array_equal(time["stamp"], t)
    metrics = {name: int(time[name].sum()) for name in ("mask", "degenerate", "damped", "visual", "wheel")}
    metrics.update(frame_ms=stats(time["ms"]), mean_ms=float(time["ms"].mean()),
                   images=frames, visual_updates=int(data[:, -1].sum()), startup_images=first_camera,
                   tail_images=images-first_camera-frames,
                   revisions=receipt["revisions"], swaps=0, swap_us=None, first_swap=None)
    final, events = online, None
    if case not in NO_BA:
        events = np.genfromtxt(path / "events.txt", names=True, dtype=None, encoding="utf-8")
        updates = np.loadtxt(path / "revisions.txt", dtype=str)
        dates = updates[:, :2].astype(np.int64)
        assert np.all(dates[:, 1] <= dates[:, 0]) and len(np.unique(dates, axis=0)) == len(dates)
        issue, count = np.unique(dates[:, 0], return_counts=True)
        np.testing.assert_array_equal(issue, t[::5])
        np.testing.assert_array_equal(count, np.minimum(np.arange(1, keys+1), 10))
        np.testing.assert_array_equal(events["count"], count)
        np.testing.assert_array_equal(events["stamp"], issue)
        first = dates[:, 0] == dates[:, 1]
        np.testing.assert_allclose(poses(updates[first, 2:].astype(float)), online[::5], atol=1e-8, rtol=0)
        frozen = frozen_frames(time, events) if "blocked" in events.dtype.names else None
        final = final_poses(t, online, updates, frozen)
        swapped = events["swap_ns"] > 0
        assert not events["reanchored"].any() and events["resident"].max() <= 37
        assert np.all((events["voxels"] > 0) == swapped) and events["voxels"].max() <= 128
        assert np.all(events["permit"][swapped]) and np.all((np.flatnonzero(swapped)+1) % 4 == 0)
        if "geometry_revision" in events.dtype.names:
            metrics.update(verify_publication(case, events, time, correction, online, final, swapped))
        else:
            np.testing.assert_array_equal(events["applied_revision"][swapped], events["pose_revision"][swapped])
        assert receipt["revisions"] == events["retained"].sum()
        metrics.update(swaps=int(swapped.sum()), roots=int(events["voxels"].sum()),
                       max_roots=int(events["voxels"].max()), invalidated=int(events["invalidated"].sum()),
                       first_swap=int(np.flatnonzero(swapped)[0]*5) if swapped.any() else None,
                       swap_us=stats(events["swap_ns"][swapped]/1000), key_ms=stats(events["total_ms"]),
                       attempts=int(np.count_nonzero(events["prepare_ms"])),
                       prepare_ms=stats(events["prepare_ms"][events["prepare_ms"] > 0]),
                       retire_ms=stats(events["retire_ms"][events["prepare_ms"] > 0]),
                       points=int(events["dynamic_points"].sum()), surfaces=int(events["dynamic_surface_points"].sum()))
    else:
        assert keys == receipt["revisions"] == 0
    stamps, smooth, _, stream = check_stream(path, t, live, correction, events)
    if case == "combined":
        # 用连续面模块本身独立重放，检查惯性系、旋转乘法顺序与断流重启的约定。
        data_imu = np.loadtxt(path / "tracking.txt", dtype=TRACKING)["data"]
        continuity = MotionContinuity()
        expected = np.empty_like(smooth)
        for i, target in enumerate(poses(data_imu[:, 7:14])):
            if i and stamps[i] - stamps[i-1] > MAX_AGE_NS:
                continuity = MotionContinuity()
            expected[i] = continuity.step(int(stamps[i]), data_imu[i, 24:], target, data_imu[i, 21:24])
        np.testing.assert_allclose(expected, smooth, atol=1e-8, rtol=0)
        stream["continuity_max_abs"] = float(np.max(np.abs(expected - smooth)))
    np.testing.assert_array_equal(stamps, sensors["I"][-len(stamps):])
    metrics.update(stream=stream, startup_imu=imu-len(stamps))

    def score(trajectory):
        """按同一组相机时间戳提取位姿，并用当前序列的参考轨迹评分。"""
        return reference.score(t, trajectory[:, :3, 3], trajectory[:, :3, :3])

    return live, dict(online=score(online), final=score(final), raw=score(live), runtime=metrics)


def evaluate(root, paired=None):
    """计算单序列四格，复跑另存，不覆盖首轮。"""
    meta = load_json(root / "manifest.json")
    if not __debug__ or meta["state"] != "complete":
        raise ValueError("需要完整矩阵和启用断言的解释器")
    source = Path(meta["source"])
    reference = Reference(source)
    sensors = sensor_times(source, meta["inputs"])
    result = {}
    repeat = load_json(paired / "matched.json") if paired else {}
    cases = meta.get("cases") or (("guard_only",) if (root / "guard_only").is_dir()
                                  else ("native", "feedback", "dynamic", "combined"))
    streams, paths = {}, {}
    for case in cases:
        path = paired / str(repeat["attempt"]) if repeat.get("case") == case else root / case
        if path != root / case:
            assert Path(repeat["original"]) == root.resolve()
            assert sha256_file(path/"config.yaml") == sha256_file(root/case/"config.yaml")
        live, record = read_case(path, case, sensors, reference)
        if meta.get("expected_prefix"):
            assert [list(row) for row in prefix(path, meta["prefix_length"])] == meta["expected_prefix"]
            if path == root / case:
                assert sha256_file(path / "receipt.json") == meta["attempts"][case][-1]["receipt_sha256"]
        paths[case] = path
        streams[case] = live
        result[case] = record
        print(root.name, case, *(record[k]["ate_m"] for k in ("online", "final")),
              record["online"].get("endpoint_translation_diff_m"), record["runtime"]["swaps"], flush=True)
    # 各组均已对齐同一传感器流，仍须核对启动和结束位置，防止错开一帧。
    assert len({(x["runtime"]["startup_images"], x["runtime"]["images"]) for x in result.values()}) == 1
    # 两种发布模式不能影响局部几何与原生状态，整段而非仅首帧核验。
    for a, b in (("geometry", "regularized"), ("combined_fixed", "combined")):
        if a in streams and b in streams:
            np.testing.assert_array_equal(streams[a], streams[b])
            arms = [np.genfromtxt(paths[case] / "events.txt", names=True) for case in (a, b)]
            for name in ("stamp", "count", "anchor", "support", "voxels", "invalidated", "preserved",
                         "geometry_revision", "blocked", "minimum", "ratio"):
                np.testing.assert_array_equal(arms[0][name], arms[1][name])
            for key in ("swaps", "roots", "invalidated", "geometry_revisions"):
                assert result[a]["runtime"][key] == result[b]["runtime"][key]
    if "native" in streams:
        for case, live in streams.items():
            error = np.linalg.norm(live[:, :3, 3] - streams["native"][:, :3, 3], axis=1)
            runtime = result[case]["runtime"]
            runtime["prefix_error_m"] = float(error[:meta.get("prefix_length") or 16].max())
            runtime["first_raw_difference"] = next(iter(np.flatnonzero(error > 0).tolist()), None)
            if case in ("feedback", "dynamic", "geometry", "regularized"):
                swap = runtime["first_swap"]
                runtime["before_swap_m"] = float(error[:swap+1 if swap is not None else None].max())
    ref = source / ("truth.tum" if reference.rtk else "aruco.txt")
    save((paired or root) / "scores.json", dict(reference=sha256_file(ref), cases=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paired", type=Path)
    options = parser.parse_args()
    evaluate(options.root, options.paired)
