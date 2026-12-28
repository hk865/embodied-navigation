"""从封存的原生采集生成私有人审视频。保留每条原始消息头和旁观相机的物理样本索引。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from embodied_navigation.simulation.dynanav.waypoint_client import cloud_to_xyz
from embodied_navigation.simulation.street.launch import check_volume, git
from embodied_navigation.simulation.street.living.evidence import verify_seal
from embodied_navigation.simulation.street.native_curation import image_index
from embodied_navigation.simulation.street.recording import exact_groups
from embodied_navigation.simulation.street.rtx_audit import DEPTH, LIDAR, RGB, message_stamp_ns, source_rows
from .living_panel import ReviewPanel, SIZE
from .living_shots import cameras, IMAGE_SIZE


def _native_messages(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, PointCloud2

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[RGB, DEPTH, LIDAR]))
    try:
        while reader.has_next():
            name, data, ns = reader.read_next()
            yield name, deserialize_message(data, PointCloud2 if name == LIDAR else Image), ns
    finally:
        reader.close()


def common_indices(times, audit, start, end):
    """末圈尚未积累完整的雷达没有同帧画面。区间取三路原始消息和私有姿态的交集。"""
    intervals = [audit["stamps"][key] for key in (RGB, DEPTH, LIDAR)]
    begin = max(p["first_ns"] for p in intervals)
    last = min(p["last_ns"] for p in intervals)
    ticks = np.rint(times * 1e9).astype("i8")
    if np.any(np.diff(ticks) != 100_000_000):
        raise ValueError("旁观相机需要连续的十赫兹物理帧")
    selected = (ticks >= begin-1) & (ticks <= last+1) & (ticks >= round(start*1e9))
    if end is not None:
        selected &= ticks < round(end*1e9)
    if not selected.any():
        raise ValueError("所选时段没有共同物理样本")
    return np.flatnonzero(selected)


def same_steps(messages, steps, first, last):
    """遵循现有相机时钟的一纳秒换算容差，三路必须落在同一原生物理步。"""
    def step(_, msg):
        return int(steps[image_index(message_stamp_ns(msg), steps)])

    def bounded():
        ended = set()
        for topic, msg, received in messages:
            sec = message_stamp_ns(msg)
            if first-1 <= sec <= last+1:
                yield topic, msg, received
                if sec >= last-1:
                    ended.add(topic)
                    if len(ended) == 3:
                        break

    for tick, frame in exact_groups(bounded(), (RGB, DEPTH, LIDAR), step):
        if message_stamp_ns(frame[RGB]) != message_stamp_ns(frame[DEPTH]):
            raise ValueError("原始彩色与深度消息头不一致")
        yield tick, frame


def _decode(frame):
    rgb, depth, lidar = frame[RGB], frame[DEPTH], frame[LIDAR]
    if (rgb.encoding != "rgb8" or rgb.step != 3*rgb.width or depth.encoding != "32FC1" or
            depth.is_bigendian or depth.step != 4*depth.width or lidar.is_bigendian or
            rgb.header.frame_id != "go2_camera_optical" or depth.header.frame_id != rgb.header.frame_id or
            lidar.header.frame_id != "go2_imu" or (rgb.height, rgb.width) != (depth.height, depth.width)):
        raise ValueError("预览输入不符合本次传感器格式")
    color = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
    meters = np.frombuffer(depth.data, "<f4").reshape(depth.height, depth.width)
    return color, meters, cloud_to_xyz(lidar)


def _verified(run, score):
    source = load_json(run / "manifest.json")
    verify_seal(run, source)
    audit = load_json(run / "audit.json")
    private = run / "private"
    plan = load_json(private / "plan.json")
    director = load_json(private / "director.json")
    if (source["status"] != "recorded" or not audit["complete"] or len(audit["stamps"]) != 7
            or not all(x["exact"] for x in audit["stamps"].values())):
        raise ValueError("需要已经封存并逐话题验证的原生七路采集")
    if ({p.name: sha256_file(p) for p in (run / "sensors").glob("*.mcap")} !=
            {name: x["sha256"] for name, x in audit["files"].items()}):
        raise ValueError("传感器录包在验收后有变更")
    if (sha256_file(private / "facts.json") != director["geometry_sha256"] or
            sha256_file(run / "district.usda") != source["scene_sha256"] or
            sha256_file(data_root() / plan["source"]) != plan["source_sha256"] or
            any(sha256_file(run / "config" / k) != v for k, v in plan["inputs"].items())):
        raise ValueError("场地或冻结配置已变更")
    assets = data_root() / "runtime_assets/street/furniture"
    for name, (_, digest) in load_json(run / "config/furniture.json").items():
        if sha256_file(assets / name) != digest:
            raise ValueError(f"复播街具已变更 {name}")
    sources = [private / f for f in ("plan.json", "director.json", "facts.json", "episode.json",
                                     "events.jsonl", "frames.npz", "motion_samples.npz")]
    sources.extend(score / name for name in ("sightings.npz", "events.jsonl", "scorecard.json"))
    refs = {str(path.relative_to(run)): sha256_file(path) for path in sources}
    review = load_json(score / "manifest.json")
    if (review["status"] != "reviewed" or review["files"] != audit["files"]
            or any(review["inputs" if p.parent == private else "outputs"][p.name] != refs[str(p.relative_to(run))]
                   for p in sources)):
        raise ValueError("评分记录和本次采集的来源不一致")
    refs[str((score / "manifest.json").relative_to(run))] = sha256_file(score / "manifest.json")
    return source, audit, director, plan, refs


@contextmanager
def _stage_stream(run, out, kit):
    """只传本次子进程的三通道像素和源时刻，避免在数据卷积累中间图片。"""
    bundle, = kit.glob("extscache/isaacsim.replicator.agent.core-*/pip_prebundle")
    env = dict(os.environ, ISAAC_SIM_ROOT=str(kit), PYTHONPATH=os.pathsep.join(["src", str(bundle)]))
    entry = "from embodied_navigation.visualization.living_scene import render_kit; render_kit()"
    read_fd, write_fd = os.pipe()
    cmd = [str(kit / "python.sh"), "-Bu", "-c", entry, str(run), str(out), str(write_fd)]
    with os.fdopen(read_fd, "rb") as stream, (out / "kit.log").open("wb") as log:
        try:
            proc = subprocess.Popen(cmd, env=env, cwd=project_root(), stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=(write_fd,), start_new_session=True)
        finally:
            os.close(write_fd)
        try:
            yield stream
            if proc.wait() != 0:
                raise RuntimeError("旁观相机渲染异常退出，请检查 kit.log")
        finally:
            if proc.poll() is None:
                stream.close()
                try:
                    proc.wait(timeout=15.)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait()


@contextmanager
def _encoder(out):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", "10", "-i", "pipe:0", "-an", "-c:v",
           "libx264", "-preset", "fast", "-threads", "4", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out / "review.mp4")]
    with (out / "encoder.log").open("wb") as log:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as encoder:
            yield encoder.stdin
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("视频编码失败，请检查 encoder.log")


def spectator_image(stream, index, tick):
    header = stream.read(16)
    if len(header) != 16 or struct.unpack("<qq", header) != (index, tick):
        raise ValueError("旁观镜头中断或帧号不匹配，请检查 kit.log")
    w, h = IMAGE_SIZE
    return np.frombuffer(stream.read(w*h*3), np.uint8).reshape(h, w, 3)


def _frame_table(frames, plan, director, facts, events, indices):
    eye, target, selected, sides = cameras(frames, director, facts, events, plan["stage"] == "hospital")
    return [dict(index=int(i), physics_ns=round(frames["times"][i]*1e9),
                 eye_m=eye[i].tolist(), target_m=target[i].tolist(),
                 event=int(selected[i]), angle=int(sides[i])) for i in indices]


def _encode(run, out, kit, table, panel, steps, sight):
    from contextlib import ExitStack

    first, last = table[0]["physics_ns"], table[-1]["physics_ns"]
    samples = same_steps(_native_messages(run / "sensors"), steps, first, last)
    max_offset, mismatches = 0, 0
    event_ids = [j for j, shot in enumerate(table) if shot["event"] >= 0]
    poster = event_ids[len(event_ids)//2] if event_ids else len(table)//2
    with ExitStack() as stack:
        stack.callback(samples.close)
        stream = stack.enter_context(_stage_stream(run, out, kit))
        sink = stack.enter_context(_encoder(out))
        journal = stack.enter_context((out / "frames.jsonl").open("w", encoding="utf-8"))
        for n, shot in enumerate(table):
            i, stamp = shot["index"], shot["physics_ns"]
            third = spectator_image(stream, i, stamp)
            tick, frame = next(samples)
            stamps = {key: message_stamp_ns(msg) for key, msg in frame.items()}
            if tick != stamp or sight["stamp_ns"][i] != stamps[RGB]:
                raise ValueError(f"旁观、传感器、评分时间不一致，物理帧 {i}")
            delta = abs(stamps[RGB] - stamps[LIDAR])
            max_offset = max(max_offset, delta)
            mismatches += int(delta != 0)
            color, depth, points = _decode(frame)
            image = panel.compose(shot, third, color, depth, points)
            sink.write(image.tobytes())
            if n == poster:
                image.save(out / "poster.png")
            row = dict(video_index=n, index=i, physics_ns=stamp, source_ns=stamps, points=len(points))
            journal.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not n % 100:
                journal.flush()
                print(f"同帧合成 {n+1}/{len(table)}", flush=True)
        if next(samples, None) is not None:
            raise ValueError("存在未配对的传感器帧")
    return dict(quantized_headers=mismatches, max_header_delta_ns=max_offset, poster_index=poster)


def _inspect(video, expected):
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                     "-show_entries", "stream=codec_name,width,height,nb_read_frames,avg_frame_rate",
                                     "-of", "json", str(video)], text=True)
    track, = json.loads(probe)["streams"]
    if (track["codec_name"] != "h264" or int(track["nb_read_frames"]) != expected or
            (track["width"], track["height"]) != SIZE or track["avg_frame_rate"] != "10/1"):
        raise ValueError("视频完整解码未通过")
    return track


def render_video(run: Path, kit: Path, start=0., end=None, score=None):
    root = data_root()
    check_volume(root, 512*1024**2)
    run = run.resolve()
    run.relative_to(root / "runs/street-game-simulation")
    private = run / "private"
    score = (score or private / "score").resolve()
    score.relative_to(private)
    source, audit, director, plan, refs = _verified(run, score)
    layout = load_json(run / "config" / plan["layout"])
    facts, events = load_json(private / "facts.json"), list(source_rows(score / "events.jsonl"))
    with np.load(private / "frames.npz", allow_pickle=False) as stored:
        frames = {key: stored[key] for key in ("robot", "times", "bodies", "root", "labels", "props")}
    with np.load(score / "sightings.npz", allow_pickle=False) as stored:
        sight = {key: stored[key] for key in ("times", "stamp_ns", "clearance_m", "ttc_s")}
    with np.load(private / "motion_samples.npz", allow_pickle=False) as stored:
        steps = np.rint(stored["times"]*1e9).astype("i8")
    if not np.array_equal(frames["times"], sight["times"]) or not (np.diff(steps) == 5_000_000).all():
        raise ValueError("私有评分与物理步不一致")
    indices = common_indices(frames["times"], audit, start, end)
    table = _frame_table(frames, plan, director, facts, events, indices)
    summary = load_json(score / "scorecard.json")
    startles = [e["sim_time_s"] for e in source_rows(private / "events.jsonl")
                if e["kind"] == "social_startle_penalty"]
    if len(startles) != summary["startle_count"]:
        raise ValueError("原始惊扰记录与评分总数不符")
    panel = ReviewPanel(frames, layout, facts, plan, events, sight, summary, startles)
    out = private / datetime.now(timezone.utc).strftime("video-%Y%m%dT%H%M%S.%fZ")
    out.mkdir(mode=0o700)
    print(out, flush=True)
    manifest = out / "manifest.json"
    repo = project_root()
    code = [repo / "scripts/render_living_video.py", *Path(__file__).resolve().parent.glob("living_*.py")]
    record = dict(status="incomplete", branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                  changes=git("status", "--porcelain", "-uall"), source_commit=source["commit"],
                  code_sha256={str(path.relative_to(repo)): sha256_file(path) for path in sorted(code)},
                  source=run.name, source_bag=source["sensors"], files=audit["files"], inputs=refs, backup=None,
                  config=source["config"], calibration=source["calibration"], ground_truth="private/",
                  frames="右手米制世界，竖直轴向上。机身、道具、居民均来自物理步记录。旁观镜头仅限离线人审。",
                  clock="按同一物理步对齐。彩深头相同，允许已有纳秒换算的一纳秒差值。雷达头为该转起点。",
                  first_ns=table[0]["physics_ns"], last_ns=table[-1]["physics_ns"], count=len(table),
                  phase=summary["phase"], frame_receipts="frames.jsonl", reproduce=[sys.executable, *sys.argv],
                  report="experiments/street-game-simulation/LIVING.md")
    atomic_write_json(manifest, record, ensure_ascii=False)
    try:
        atomic_write_json(out / "shots.json", dict(frames=table, source_sha256=refs["private/frames.npz"]))
        record.update(_encode(run, out, kit.resolve(), table, panel, steps, sight))
        renderer = load_json(out / "renderer.json")
        if renderer["frames"] != len(table):
            raise ValueError("旁观机位覆盖不足")
        track = _inspect(out / "review.mp4", len(table))
        record.update(status="rendered", video="review.mp4", decoded=track,
                      frames_with_head_depth=renderer["frames_with_head_depth"],
                      outputs={name: sha256_file(out / name) for name in
                               ("review.mp4", "poster.png", "frames.jsonl", "shots.json", "renderer.json")})
    except BaseException:
        record["error"] = traceback.format_exc()
        raise
    finally:
        atomic_write_json(manifest, record, ensure_ascii=False, allow_nan=False, indent=2)
    return out
