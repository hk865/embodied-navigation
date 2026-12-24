"""只用当前录包和已保存的 FAST-LIVO2 地图生成成对重建输入。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from read_recording import extract, installation, messages, message_stamp_ns, pose_input
from render_clock import build, wire_ticks
from robot_stream import select_views, survey

POST = "/dynanav/rtx_livo/post_vio_odometry"


def selected(mission, bag, train_count, test_count):
    """首遍只取里程计和关键帧登记。选帧对任何控制方案均按原生轨迹。"""
    raw = [(message_stamp_ns(msg), pose_input(msg)) for _, msg in messages(bag, (POST,))]
    clocks, poses = map(np.asarray, zip(*raw))
    times = [kf.stamp_ns for kf, _, _ in MapStore.iter_keyframes_from_dir(mission/"map")
             if kf.stamp_ns <= clocks[-1]]
    idx = np.searchsorted(clocks, times)
    np.testing.assert_array_equal(clocks[idx], times)
    train, test = select_views(poses, idx, train_count, test_count)
    ticks = wire_ticks(clocks)
    return set(clocks[np.r_[train, test, idx]]), set(ticks[np.r_[train, test]])

def materialize(mission, out, count, test):
    """从本趟记录提取成对重建的建图与留出输入。"""
    inputs = mission.parent/(mission.name+"-input")
    sensors = out/"sensors"
    bag = inputs/"bag"
    images, ends = selected(mission, bag, count, test)
    extract(bag, sensors, image_stamps=images, scan_ends=ends)
    installation(mission/"capture"/"result.json", sensors)
    profile = load_json(mission/"configuration"/"surface.json")
    if profile["mount"] != load_json(sensors/"mount.json"):
        raise ValueError("实收固定安装参数与定位输入不一致")
    atomic_write_json(out/"selection.json", dict(count=count, test=test, images=len(images), scans=len(ends)))


def associate(mission, out, region):
    """在指定区域内关联实收观测与最终地图。"""
    sensors = out/"sensors"
    dest = out/"survey"
    selected_views = load_json(out/"selection.json")
    survey(mission, sensors, dest, region, selected_views["count"], selected_views["test"])
    series = dict(np.load(dest/"stream.npz"))
    stamps = series["stamp_ns"]
    with np.load(sensors/"anchor.npz") as recorded, np.load(mission/"surface"/"feedback.npz") as states:
        trace = states["trace"]
        np.testing.assert_array_equal(trace["stamp"], stamps)
        np.testing.assert_array_equal(recorded["stamp_ns"], stamps)
        np.testing.assert_allclose(states["poses"], recorded["poses"], atol=1.e-9, rtol=0.)
        if np.any(trace["available"] > trace["trigger"]):
            raise ValueError("出现未来输入")
        series["anchor"] = recorded["poses"]
    np.savez(dest/"stream.npz", **series)


def sources(mission, out):
    """相同束索引在三组位姿上各做一次时间补偿。不向重建代码传递评分文件。"""
    stages = ("post", "anchor", "final")
    for stage in stages:
        build(out/"sensors", out/"survey", out/"measured"/stage, stage, "trajectory", "render", "imu")
    receipts = [load_json(out/"measured"/stage/"clock.json") for stage in stages]
    if not all(v["frames"] == receipts[0]["frames"] for v in receipts):
        raise ValueError("不同轨迹没有使用相同的建模射线")
    atomic_write_json(out/"measured"/"common.json", dict(stages=stages, beams=receipts[0]["rays"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mission", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("step", choices=("record", "associate", "sources"))
    cli.add_argument("--count", type=int, default=300)
    cli.add_argument("--test", type=int, default=60)
    cli.add_argument("--region", type=float, nargs=6, required=True)
    args = cli.parse_args()
    if args.step == "record":
        materialize(args.mission, args.out, args.count, args.test)
    elif args.step == "associate":
        associate(args.mission, args.out, np.asarray(args.region).reshape(2, 3).tolist())
    else:
        sources(args.mission, args.out)
