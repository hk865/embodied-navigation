"""按同一次回放的文件身份核对干预前原生状态、局部增量、运行时修订与高频发布。"""

from hashlib import sha256
import struct

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from stream_metrics import check_stream, poses, stats


def sensor_times(directory, metadata):
    """从完整输入逐条提取相机和惯导戳，区分首尾未覆盖与内部缺帧。"""
    source = directory / "input.bin"
    if sha256_file(source) != metadata["input_sha256"]:
        raise ValueError("冻结流摘要发生变化")
    times = {b"C": [], b"I": []}
    header = struct.Struct("<cQI")
    with source.open("rb") as stream:
        while packet := stream.read(header.size):
            kind, stamp, size = header.unpack(packet)
            if kind in times:
                times[kind].append(stamp)
            stream.seek(size, 1)
    for tag, values in times.items():
        if len(values) != metadata["counts"][tag.decode()]:
            raise ValueError("冻结流计数与收据不符")
    return {k.decode(): np.array(v, dtype=np.int64) for k, v in times.items()}


def omissions(sensor, issued):
    """输出必须来自当前传感器源戳，按源序号核算中间缺失。"""
    indices = np.searchsorted(sensor, issued)
    np.testing.assert_array_equal(sensor[indices], issued)
    return dict(before=int(indices[0]), inside=int(indices[-1]-indices[0]+1-len(indices)),
                after=int(len(sensor)-indices[-1]-1))


def check_revisions(path, event, correction, online, arm):
    """逐条核验记忆账本与运行时确认的版本和实际位姿，空增量只消费版本。"""
    accepted = event["retained"].astype(bool)
    version = event["pose_revision"]
    np.testing.assert_array_equal(version, np.cumsum(accepted))
    committed = event["applied_revision"] > 0
    swapped = event["swap_ns"] > 0
    empty = event["empty"].astype(bool)
    np.testing.assert_array_equal(committed, (event["permit"] > 0) & ((np.arange(len(event))+1) % 4 == 0))
    np.testing.assert_array_equal(committed, swapped | empty)
    np.testing.assert_array_equal(swapped, event["voxels"] > 0)
    np.testing.assert_array_equal(version[committed], event["applied_revision"][committed])
    assert not np.any(swapped & empty) and not np.any(committed & ~accepted)
    assert not np.any(event["reanchored"]) and np.all(event["voxels"] <= 128)
    assert not np.any(event["invalidated"][~swapped])
    assert np.all(event["visual"] <= event["invalidated"])
    if arm == "1":
        assert not np.any(committed)
    if arm == "3":
        for i in np.flatnonzero(committed):
            previous = event[i-2:i+1]
            assert len(previous) == 3 and not np.any(previous["weak"])
            assert np.all(previous["retained"]) and np.all(previous["support"] >= 200)
            assert np.all((previous["drift"] > .035) & (previous["drift"] <= .25))
        assert np.all(np.diff(event["stamp"][swapped]) >= 10_000_000_000)
    rows = np.loadtxt(path / "agent_revisions.txt", skiprows=1, dtype=str, ndmin=2)
    assert rows.shape == (int(accepted.sum()), 21)
    integers = rows[:, :7].astype(np.int64)
    for j in (0, 2, 3, 4, 5):
        np.testing.assert_array_equal(integers[:, j], version[accepted])
    np.testing.assert_array_equal(integers[:, 1], event["stamp"][accepted])
    for j, trajectory in ((7, correction), (14, online)):
        np.testing.assert_allclose(poses(rows[:, j:j+7].astype(float)), trajectory[::5][accepted], atol=1e-8, rtol=0)
    return dict(revisions=len(rows), runtime_ms=stats(integers[:, 6]*1e-6),
                invalidated=int(event["invalidated"].sum()), preserved=int(event["preserved"].sum()),
                replaced=int(event["voxels"].sum()), empty=int(empty.sum()),
                roots_peak=int(event["lidar_roots"].max()), visual_peak=int(event["visual_buckets"].max()))


def check_publication(path, t, online, live, metrics, sensor, reference, arm):
    """复核一次回放的两路发布，严禁从另一轮引用原生轨迹或校正。"""
    record = load_json(path / "receipt.json")
    event = np.genfromtxt(path / "events.txt", names=True, dtype=None, encoding="utf-8")
    raw = np.loadtxt(path / "online.txt", dtype=str)
    correction = poses(raw[:, 8:15].astype(float))
    info = check_revisions(path, event, correction, online, arm)
    assert record["revisions"] == info["revisions"]
    metrics.update(info, camera_omissions=omissions(sensor["C"], t),
                   visual_missed=metrics["frames"] - metrics["visual_updates"],
                   visual_missed_after_first=int(np.sum(raw[1:, -1] == "0")))
    stamps, smooth, propagated, stream = check_stream(path, t, live, correction, event)
    stream["imu_omissions"] = omissions(sensor["I"], stamps)
    metrics.update(stream=stream)
    return {key: reference.score(stamps, poses_[:, :3, 3], poses_[:, :3, :3])
            for key, poses_ in (("tracking", smooth), ("propagated", propagated))}


def pair_identity(path, live, input_sha):
    """由同一收据内的位姿与冻结流派生唯一的对照身份，阻止拼接不同轮的基线。"""
    trace = load_json(path / "receipt.json")["files"]["online.txt"]
    native = sha256(np.ascontiguousarray(live, dtype="<f8").tobytes()).hexdigest()
    return dict(input_sha256=input_sha, trace_sha256=trace, native_sha256=native)


def paired_change(native, online):
    """只对同一轨迹、同一时钟的原生与外置指标求带符号差值。"""
    if native["identity"] != online["identity"]:
        raise ValueError("拒绝跨回放比较原生与外置指标")
    field = "ate_m" if native["ate_m"] is not None else "endpoint_translation_diff_m"
    return dict(metric=field, native=native[field], online=online[field],
                difference=online[field] - native[field], identity=online["identity"])
