"""封存后的原生门店事件核验。仅在评分进程对齐 PhysX、相机渲染矩阵和同帧深度。"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from .curation import begin_review, finish_review
from .launch import check_volume
from .native_skin import build_surface
from .rtx_audit import DEPTH, INFO, audit_native_bag, message_stamp_ns, source_rows
from .storefront_review import events, observed_surface


def measured_tracks(rows, episode):
    """只从原生物理步取样。重复渲染、跨步漏记、缺失刚体都会使阈值首达时刻失去依据。"""
    keys = ({"Visitor": "/BodyShapes/Visitor/Hip", "head": "/BodyShapes/Visitor/Head"}
            if episode == "fall" else {"Parcel": "/Parcel"})
    target = keys["head" if episode == "fall" else "Parcel"]
    times, orientations = [], []
    tracks = {name: [] for name in keys}
    for row in rows:
        times.append(round(row["sim_time_s"] * 1e9))
        for name, path in keys.items():
            tracks[name].append(row["bodies"][path]["xyz_m"])
        orientations.append(row["bodies"][target]["xyzw"])
    times = np.asarray(times, dtype=np.int64)
    if len(times) < 2 or not (np.diff(times) == 5_000_000).all():
        raise ValueError("门店评分需要无间断的 200 Hz 已完成物理步")
    result = {name: np.asarray(xyz, dtype=float) for name, xyz in tracks.items()}
    if not all(pos.shape == (len(times), 3) and np.isfinite(pos).all() for pos in result.values()):
        raise ValueError("刚体轨迹须为有限三维位置")
    if not np.isfinite(orientations).all():
        raise ValueError("刚体姿态包含无效数值")
    return times, result, Rotation.from_quat(orientations).as_matrix()


def image_index(stamp, times):
    """兼容实际相机时间换算出现的一纳秒差值，拒绝用最近一帧填缺。"""
    idx = round((stamp - int(times[0])) / 5_000_000)
    if not 0 <= idx < len(times) or abs(int(times[idx]) - stamp) > 1:
        raise ValueError("相机时戳不落在本次物理步上")
    return idx


def native_depth_pairs(path):
    """相机内参和深度按原始整数头时戳汇合，无外部姿态、真值消息或插帧。"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, CameraInfo

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[DEPTH, INFO]))
    depths, cameras = {}, {}
    while reader.has_next():
        name, data, _ = reader.read_next()
        msg = deserialize_message(data, CameraInfo if name == INFO else Image)
        stamp = message_stamp_ns(msg)
        if name == INFO:
            if msg.header.frame_id != "go2_camera_optical" or (msg.height, msg.width) != (512, 512):
                raise ValueError("内参不属于门店相机")
            k = msg.k
            cameras[stamp] = PinholeCamera(k[0], k[4], k[2], k[5])
        else:
            depths[stamp] = np.frombuffer(msg.data, dtype="<f4").reshape(msg.height, msg.width)
        if stamp in cameras and stamp in depths:
            yield stamp, cameras.pop(stamp), depths.pop(stamp)
    if depths or cameras:
        raise ValueError("深度与内参不同步")


def camera_views(capture):
    views = {}
    for row in source_rows(capture / "camera_render_pose.jsonl"):
        evidence = row["native_rgb_time_evidence"]
        stamp = round(row["rgb_source_s"] * 1e9)
        binding = evidence["binding_before"]
        sources = binding["render_results"]
        ref, scale = binding["reference_time"]
        if (stamp in views or ref * 1_000_000_000 != stamp * scale or binding != evidence["binding_after"]
                or len(set(sources.values())) != 1 or not any("LdrColor" in name for name in sources) or
                not any("DistanceToImagePlane" in name for name in sources)):
            raise ValueError("渲染绑定不包含同一事件的彩深证据")
        views[stamp] = np.asarray(row["renderer_view_matrix"])
    return views


def review_depth(run, private, times, tracks, rotation, surface):
    """画面与物理按同戳取样，绝不根据拟合质量向前或向后选择帧。"""
    positions = tracks["head" if "head" in tracks else "Parcel"]
    views = camera_views(run / "native/capture")
    matches = np.zeros(len(times), dtype=np.int32)
    images = {}
    for stamp, camera, depth in native_depth_pairs(run / "sensors"):
        idx = image_index(stamp, times)
        points = surface @ rotation[idx].T + positions[idx]
        n = observed_surface(points, views[stamp], camera, depth)
        matches[idx] = n
        images[idx] = dict(source_stamp_ns=stamp, physics_index=idx, depth_pixels=n)
    if not images or {v["source_stamp_ns"] for v in images.values()} != views.keys():
        raise ValueError("相机矩阵与深度覆盖不一致")
    atomic_write_json(private / "sightings.json", list(images.values()), indent=2)
    return matches, images


def export_native_events(run: Path, isaac_root: Path):
    """复核同场七路包、物理日志和动作来源，三类片段均由实测轨迹决定事件是否成立。"""
    root = data_root()
    check_volume(root, 32 * 1024**2)
    run = run.resolve()
    runs = root / "runs/street-game-simulation"
    run.relative_to(runs)
    meta = load_json(run / "manifest.json")
    actors = meta.get("actors")
    if meta["status"] != "recorded" or not actors or meta.get("depth_published") is not True:
        raise ValueError("仅接受已封存且同机位录有深度的原生门店采集")
    capture = run / "native/capture"
    take = (root / actors["take"]).resolve()
    take.relative_to(runs)
    cast = take / "private/cast.usdc"
    bodies = capture / "scene_bodies.jsonl"
    if (not bodies.is_file() or sha256_file(cast) != actors["cast_sha256"]
            or sha256_file(run / "actors.usda") != meta["scene_sha256"]):
        raise ValueError("缺失原生物理步，或场景层与实采收据不一致")
    geometry = actors.get("geometry") or {}
    if "cache" in geometry and sha256_file(run / "private/skin.usdc") != geometry["cache"]["sha256"]:
        raise ValueError("原生蒙皮缓存已变更")
    if "motion_sha256" in geometry and sha256_file(run / "private/motion.usdc") != geometry["motion_sha256"]:
        raise ValueError("原生骨骼曲线已变更")
    times, tracks, rotations = measured_tracks(source_rows(bodies), actors["episode"])
    reference = [round(row["time"] * 1e9) for row in source_rows(capture / "truth_scoring_stream.jsonl")]
    if not np.array_equal(times, reference):
        raise ValueError("物体与机器人记录的物理步不一致")
    audit = audit_native_bag(run / "sensors", capture)
    if (not audit["complete"] or DEPTH not in audit["stamps"]
            or audit["files"] != load_json(run / "audit.json")["files"]):
        raise ValueError("原生七路输入不完整或封存后有变化")
    spec = load_json(take / "config/storefront.json")["fall" if "Visitor" in tracks else "parcel"]
    private, receipt = begin_review(
        run, meta, source_bag=run.name + "/sensors", files=audit["files"], bodies_sha256=sha256_file(bodies),
        source_take=take.name, actor=actors, calibration=run.name + "/native/capture/result.json#sensor_installation",
        views_sha256=sha256_file(capture / "camera_render_pose.jsonl"), frames="原生场地米制右手系，竖直轴向上",
        clock="以原生仿真零点为零。刚体 200 Hz，深度图以消息头纳秒计。帧号指物理步。",
        report="experiments/street-game-simulation/PEOPLE.md",
        reproduce=["python3", "scripts/export_street_events.py", str(run), "--isaac-root", str(isaac_root)])
    receipt["surface"] = build_surface(isaac_root, cast, private)
    surface = np.load(private / "surface.npy", allow_pickle=False)
    matches, images = review_depth(run, private, times, tracks, rotations, surface)
    np.savez_compressed(private / "tracks.npz", **tracks, stamp_ns=times, rotations=rotations, matching_pixels=matches)
    receipt.update(physics_steps=len(times), depth_frames=len(images), tracks_sha256=sha256_file(private / "tracks.npz"),
                   definition="每像素去重，已测刚体表面与同戳轴向深度差不超过两厘米，至少二十五个像素",
                   sightings_sha256=sha256_file(private / "sightings.json"))
    return finish_review(private, receipt, events(times, spec, tracks, matches, native_images=images))
