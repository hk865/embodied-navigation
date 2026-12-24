"""独立检查录包到达顺序、规划坐标、轨迹和新增观测格。仅在该代次退出后运行。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from physical_audit import rows
from rebuild import recording_receipt
from score_drive import summary


def read_clocks(mission, target):
    """读取本趟消息的源时刻和到达时刻并核对目标记录。"""
    from live_surface import CAMERA, COMPLETE_SCAN_TOPIC, IMU, POST
    from read_recording import arrivals, message_stamp_ns

    topics = {IMU: "imu", CAMERA: "camera", COMPLETE_SCAN_TOPIC: "laser", POST: "post"}
    clocks = {k: [] for k in topics.values()}
    inputs = mission.parent/(mission.name+"-input")
    for topic, message, wall in arrivals(inputs/"bag", tuple(topics)):
        stamp = message.source_end_ns if topic == COMPLETE_SCAN_TOPIC else message_stamp_ns(message)
        clocks[topics[topic]].append((stamp, wall))
    target.parent.mkdir(exist_ok=True, parents=True)
    np.savez(target, **{k: np.asarray(v, dtype=np.int64) for k, v in clocks.items()})


def relative_age(times, stream):
    """以录包端在消息到达前最近一次收到的 IMU 源时刻为参考。负值表示 IMU 落后。"""
    index = np.searchsorted(times[:, 1], stream[:, 1], side="right")-1
    valid = index >= 0
    lag = times[index[valid], 0]-stream[valid, 0]
    return dict(relative_ms=summary(lag*1.e-6), over_800ms=int((lag > 800_000_000).sum()),
                early=int((lag < 0).sum()), before_start=int((~valid).sum()))


def packet_timing(clock):
    """按接收顺序汇总数据包的时延与间隔。"""
    with np.load(clock) as file:
        # 收包文件以写入顺序保存。相同记录时刻取最后一条到达的 IMU。
        imu = file["imu"]
        imu = imu[np.argsort(imu[:, 1], kind="stable")]
        return {k: relative_age(imu, file[k]) for k in ("camera", "laser", "post")}


def planner_alignment(mission, out, control):
    """只核对规划器实收配对，显式区分可核验的变换与逐扫使用证据。"""
    box = mission/"capture"/"interactive"
    settings = load_json(box/"planner_worker_parameters.json")
    pairs = box/"planner_alignment.jsonl"
    if not settings.get("alignment_topic"):
        return dict(source=settings["vio_topic"], external=False)
    links = list(rows(pairs))
    stamps = np.asarray([r["stamp_ns"] for r in links])
    with np.load(out/"survey"/"stream.npz") as data:
        indices = np.searchsorted(data["stamp_ns"], stamps)
        np.testing.assert_array_equal(data["stamp_ns"][indices], stamps)
        pose = data["post"][indices]
        target = pose if control == "inertial" else data["anchor"][indices]
        np.testing.assert_allclose(np.asarray([r["transform"] for r in links]) @ pose, target,
                                   rtol=0., atol=1.e-9)
        stats = dict(source=settings["vio_topic"], external=True, pairs=len(links), total=len(data["post"]),
                     frames=sorted({(r["source"], r["target"], r["child"]) for r in links}))
    log = box/"planner_scan_alignment.jsonl"
    if log.exists():
        clocks = np.array([(r["stamp_ns"], r["anchor_ns"]) for r in rows(log)])
        age = clocks[:, 0]-clocks[:, 1]
        if np.any(age < 0) or not np.isin(clocks[:, 1], stamps).all():
            raise ValueError("激光变换使用了未核验或未来的配对")
        stats.update(scan_age_ms=summary(age*1.e-6), scan_log_sha256=sha256_file(log))
    return stats


def observed_cells(folder):
    """只计实测高度图中有分类的格，不把回波空白当作已知地面。"""
    path = folder/"height_chart_000"
    info = load_json(path.with_suffix(".json"))
    with np.load(path.with_suffix(".npz")) as data:
        valid = np.isin(data["code"], (0, 1))
        cells = set(zip(data["ix"][valid], data["iy"][valid]))
    frame = (info["level_index"], info["odometry_map_frame"], info["resolution_m"])
    return frame, cells


def measured_area(inputs):
    """首末观测仅比较同一张高度图，不把其他高度或重复观察计入增量。"""
    records = []
    for path in (inputs/"evidence").glob("*/raw_native_observation.json"):
        pose = load_json(path)
        if (path.parent/"height_chart_000.npz").is_file():
            records.append((pose["current_sim_s"], path.parent, np.array(pose["pose"]["position_xyz_m"])))
    records.sort(key=lambda r: r[0])
    t0, start, a = records[0]
    t1, end, b = records[-1]
    frame, before = observed_cells(start)
    other, after = observed_cells(end)
    if frame != other:
        raise ValueError("不能合并不同高度图和分辨率")
    unit = frame[2]**2
    return dict(initial=start.name, last=end.name, start_s=t0, end_s=t1, observed_m2=len(after)*unit,
                first_m2=len(before)*unit, new_m2=len(after-before)*unit, not_retained_m2=len(before-after)*unit,
                estimated_displacement_m=float(np.linalg.norm((b-a)[:2])), grid=frame)


def verify(mission, out, clock):
    """核验消息顺序、规划换系、轨迹及新增观测格。"""
    if not clock.exists():
        read_clocks(mission, clock)
    nav = load_json(out/"navigation.json")
    inputs = mission.parent/(mission.name+"-input")
    info = dict(mission=mission.name, control=nav["control"], exit=nav["exit"],
                recordings=recording_receipt(mission, out/"sensors"), timing=packet_timing(clock),
                cloud=planner_alignment(mission, out, nav["control"]), area=measured_area(inputs))
    atomic_write_json(out/"checks.json", info, indent=2)
    print(mission.name, "新增观测面积", round(info["area"]["new_m2"], 2),
          "延迟超过八扫的相机样本", info["timing"]["camera"]["over_800ms"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mission", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("clock", type=Path)
    verify(**vars(cli.parse_args()))
