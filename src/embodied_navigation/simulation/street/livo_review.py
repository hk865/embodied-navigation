"""离线核对前端实际配对、视觉更新与同一时戳的三路观测。"""

from contextlib import closing
import json
import re

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from .recording import ros_message_type, exact_groups, read_whitelist
from .view_index import VIEW_INDEX, checked_payloads, verified_index, write_index
from .rtx_audit import RGB, LIO_CLOUD, LIO_ODOMETRY, POST_VIO, POST_STATUS, SCAN, message_stamp_ns


def sync_details(log):
    """记录前端实际采纳的图像时刻和每次同步用掉的惯导条数，不比较接收墙钟的先后。"""
    rows = []
    pattern = re.compile(r"\[DEMO_SYNC\] camera=(\S+).*?imu_count=(\d+) complete=(\d+)")
    with log.open(errors="replace") as stream:
        for line in stream:
            match = pattern.search(line)
            if match:
                stamp, count, complete = match.groups()
                last = re.search(r"\bimu_last_used=(\S+)", line)
                used_ns = round(float(last[1]) * 1e9) if last else None
                rows.append((round(float(stamp) * 1e9), int(count), int(complete), used_ns))
    return rows


def sync_samples(log):
    """保留旧版三列同步诊断，缺少末条惯导时刻时不作为同源证据。"""
    return [row[:3] for row in sync_details(log)]


def pose_status(msg):
    """后视觉状态为独立文本消息，禁止把单纯发布位姿计为视觉更新。"""
    state = json.loads(msg.data)
    if (state["state_stage"] != "post_vio" or state["pose_source"] != "livo_post_vio"
            or type(state["image_stamp_ns"]) is not int or type(state["visual_update_applied"]) is not bool):
        raise ValueError("后视觉状态缺失原始图像时刻、阶段或视觉更新标记")
    return state


def _stamp(name, msg):
    return pose_status(msg)["image_stamp_ns"] if name == POST_STATUS else message_stamp_ns(msg)


def recorded_images(bag):
    """MCAP 中只解码前视图，不向视图侧转发其他传感器。"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions())
    try:
        reader.set_filter(rosbag2_py.StorageFilter(topics=[RGB]))
        while reader.has_next():
            _, data, _ = reader.read_next()
            yield message_stamp_ns(deserialize_message(data, Image)), data
    finally:
        reader.close()


def paired_observations(images, estimates, sync_ticks, count):
    """按原采集同步序列验收完整尾段，禁止取交集隐去开头以外的丢帧。"""
    estimates = iter(estimates)
    if not 0 < count <= len(sync_ticks):
        raise ValueError("缺少原生前端的有效输出")
    rgb_ticks = []
    for stamp, rgb in images:
        rgb_ticks.append(stamp)
        if len(rgb_ticks) <= len(sync_ticks) + 1 - count:
            continue
        expected, group = next(estimates, (None, None))
        if expected != stamp:
            raise ValueError("前视图、去畸变点与前端位姿无法同戳匹配")
        yield stamp, rgb, group
    if rgb_ticks[1:] != sync_ticks or next(estimates, None) is not None:
        raise ValueError("前端同步与源相机覆盖范围不符")


def bag_index(path):
    """按实际读取索引核验封存分片。避免盘上文件齐全而回放时漏读或错读其他分片。"""
    import yaml

    index = path / "metadata.yaml"
    if not index.is_file() or index.resolve() != index:
        raise ValueError("录包元数据缺失或重定向")
    info = yaml.safe_load(index.read_text())["rosbag2_bagfile_information"]
    names = info["relative_file_paths"]
    parts = list(path.glob("*.mcap"))
    if (not names or sorted(names) != sorted(p.name for p in parts)
            or any(not p.is_file() or p.resolve() != p for p in parts)
            or info["storage_identifier"] != "mcap"
            or "files" in info and [f["path"] for f in info["files"]] != names):
        raise ValueError("录包索引与实际 MCAP 分片不一致")
    return sha256_file(index)


def verified_output(folder, name, comparison):
    """核对复播收据内某一路输出，拒收漏分片、追加分片或同名异包。"""
    if name == "view-input":
        selected = comparison.get("view_input", "view-input/")
        if selected == VIEW_INDEX:
            log = folder / "observer/runner.log"
            if not log.is_file() or log.resolve() != log:
                raise ValueError("视图索引缺少原同步记录")
            events = sync_samples(log)
            if any(ok != 1 for _, _, ok in events) or sum(n for _, n, _ in events) != comparison["imu_count"]:
                raise ValueError("完整扫描或同步惯导计数不符")
            return verified_index(folder, comparison, [t for t, _, _ in events])
        if selected != "view-input/" or (folder / VIEW_INDEX).exists():
            raise ValueError("视图来源声明不符或混入其他索引")
    directory = folder / name
    expected = comparison.get("metadata_sha256", {}).get(name)
    if expected is not None or (directory / "metadata.yaml").exists():
        actual = bag_index(directory)
        if expected is not None and actual != expected:
            raise ValueError(f"录包索引与封存摘要不符 {name}")
    files = {name + "/" + p.name: sha256_file(p) for p in directory.glob("*.mcap")}
    if not files or files != {k: v for k, v in comparison["files"].items() if k.startswith(name + "/")}:
        raise ValueError(f"复播输出与封存收据不符 {name}")
    return folder / name


def estimate_groups(folder, *, online=False, with_cdr=False):
    """同一读法核查复播输出与后续离线评分的位姿、点云和状态。"""
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String

    names = {LIO_CLOUD: PointCloud2, LIO_ODOMETRY: Odometry, POST_VIO: Odometry, POST_STATUS: String}
    if online:
        del names[LIO_CLOUD]
    messages = read_whitelist(folder / ("online" if online else "estimates"), names, with_cdr=with_cdr)
    stamp = (lambda name, pair: _stamp(name, pair[0])) if with_cdr else _stamp
    return exact_groups(messages, names, stamp)


def check_pose(odom):
    """在线和复播要求相同坐标系、有限平移和单位旋转。"""
    pos, quat = odom.pose.pose.position, odom.pose.pose.orientation
    vector = [pos.x, pos.y, pos.z, quat.x, quat.y, quat.z, quat.w]
    if (odom.header.frame_id != "dynanav_lio_map" or odom.child_frame_id != "go2_imu"
            or not np.isfinite(vector).all() or abs(np.linalg.norm(vector[3:]) - 1) > 1e-5):
        raise ValueError("里程计位姿或坐标系不符")


def read_estimates(folder, *, online=False):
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


def _view_pairs(source, folder, ticks, count, *, with_cdr):
    """两种落盘方式与按需重读共用完整尾段、四路估计和逐帧检查。"""
    groups = estimate_groups(folder, with_cdr=with_cdr)
    with closing(groups), closing(recorded_images(source / "sensors")) as images:
        for stamp, rgb, group in paired_observations(images, groups, ticks, count):
            wire = {RGB: rgb}
            if with_cdr:
                wire.update({name: group[name][1] for name in (LIO_CLOUD, LIO_ODOMETRY)})
                group = {name: message for name, (message, _) in group.items()}
            if group[LIO_CLOUD].header.frame_id != "dynanav_lio_map" or not group[LIO_CLOUD].data:
                raise ValueError("估计云为空或坐标系错误")
            for name in (LIO_ODOMETRY, POST_VIO):
                check_pose(group[name])
            yield stamp, wire, group, pose_status(group[POST_STATUS])["visual_update_applied"]


def indexed_frames(source, folder, index, count):
    """按已验私卷从两包重读原始三路 CDR。每帧核对后只向离线人审返回三路解码值。"""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image

    ticks = [t for t, _, _ in sync_samples(folder / "observer/runner.log")]
    samples = _view_pairs(source, folder, ticks, count, with_cdr=True)
    with closing(samples):
        for stamp, wire, group in checked_payloads(index, samples):
            yield stamp, {RGB: deserialize_message(wire[RGB], Image), LIO_CLOUD: group[LIO_CLOUD],
                          LIO_ODOMETRY: group[LIO_ODOMETRY]}


def _make_views(source, folder, ticks, count, *, indexed_views=False):
    if indexed_views:
        return write_index(folder, _view_pairs(source, folder, ticks, count, with_cdr=True))

    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image, PointCloud2

    target = folder / "paired"
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(target), storage_id="mcap",
                                        storage_config_uri=str(folder / "config/recording.yaml")),
                rosbag2_py.ConverterOptions())
    applied = 0
    try:
        for i, (name, cls) in enumerate(((RGB, Image), (LIO_CLOUD, PointCloud2), (LIO_ODOMETRY, Odometry))):
            writer.create_topic(rosbag2_py.TopicMetadata(id=i, name=name, type=ros_message_type(cls),
                                                         serialization_format="cdr"))
        for stamp, wire, group, updated in _view_pairs(source, folder, ticks, count, with_cdr=False):
            applied += updated
            writer.write(RGB, wire[RGB], stamp)
            for name in (LIO_CLOUD, LIO_ODOMETRY):
                writer.write(name, serialize_message(group[name]), stamp)
    finally:
        writer.close()
    target.rename(folder / "view-input")
    return applied


def drained(summary):
    """正常终止与无丢弃需要分别举证，排队峰值不影响可比性。"""
    return (summary.get("normal_completed") is True and not summary["failure"]
            and summary["accepted"] == summary["committed"] > 0
            and summary.get("rejected_capacity") == summary.get("pending") == 0
            and not summary.get("canceled") and not summary.get("inflight"))


def review(source, folder, audit, *, indexed_views=False):
    """核对同输入的原生同步与估计日志。调试日志使用有限精度，差值仅作回归诊断。"""
    online, replay = source / "native/observer", folder / "observer"
    events = sync_samples(replay / "runner.log")
    ticks = [t for t, _, _ in events]
    if (events != sync_samples(online / "runner.log") or len(events) != audit["stamps"][SCAN]["received"]
            or any(complete != 1 for _, _, complete in events)):
        raise ValueError("回放与在线的同步时刻、惯导计数或认证扫描不一致")
    original, current = [d / "fastlivo_debug" for d in (online, replay)]
    old, new = [np.loadtxt(d / "mat_out.txt", ndmin=2) for d in (original, current)]
    if (new.shape != old.shape or len(old) % 2 or not np.isfinite(new).all() or not np.isfinite(old).all()
            or not np.array_equal(old[:, 0], new[:, 0]) or not np.array_equal(new[::2, 0], new[1::2, 0])):
        raise ValueError("在线和回放的双阶段估计日志覆盖不一致")
    if not all(drained(load_json(path / "pipeline_v19_summary.json")) for path in (original, current)):
        raise ValueError("在线或回放前端没有完整排空")
    count = len(new) // 2
    applied = _make_views(source, folder, ticks, count, indexed_views=indexed_views)
    bags = ("estimates",) if indexed_views else ("estimates", "view-input")
    files = {p.relative_to(folder).as_posix(): sha256_file(p) for name in bags
             for p in (folder / name).glob("*.mcap")}
    metadata = {name: bag_index(folder / name) for name in bags}
    if indexed_views:
        files[VIEW_INDEX] = sha256_file(folder / VIEW_INDEX)
    return dict(metadata_sha256=metadata, sync_samples=len(events), sync_and_imu_counts_match=True,
                imu_count=sum(row[1] for row in events),
                imu_log_equal=sha256_file(original / "imu.txt") == sha256_file(current / "imu.txt"),
                log_abs_max_by_column=np.max(np.abs(new - old), axis=0).tolist(), files=files,
                view_input=VIEW_INDEX if indexed_views else "view-input/", first_ns=ticks[-count], last_ns=ticks[-1],
                camera_before_estimates=audit["stamps"][RGB]["received"] - count, paired=count,
                visual_updates=applied, without_visual_update=count - applied)
