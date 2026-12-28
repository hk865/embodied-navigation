"""离线人审页面。只读已封存的输入和评分，输出不装入观测目录。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.perception.street import lio_measurement
from embodied_navigation.project import data_root
from embodied_navigation.simulation.street.launch import check_volume, freeze
from embodied_navigation.simulation.street.livo_review import (
    estimate_groups, indexed_frames, pose_status, verified_output,
)
from embodied_navigation.simulation.street.native_curation import native_depth_pairs, image_index
from embodied_navigation.simulation.street.native_score import verified_replay_source
from embodied_navigation.simulation.street.rtx_audit import RGB, LIO_CLOUD, LIO_ODOMETRY, POST_STATUS, source_rows
from .street_bev import observation_packet
from .street_replay import native_frames


def _checked(root, file, digest):
    path = root / file
    if sha256_file(path) != digest:
        raise ValueError(f"文件与原收据不一致 {file}")
    return path


def _find(root, folder, status):
    folder = folder.resolve()
    if folder.parent != root:
        raise ValueError("请使用本实验的数据卷运行目录")
    receipt = load_json(folder / "manifest.json")
    if receipt["status"] != status:
        raise ValueError(f"只能查看已封存的 {status} 结果")
    return folder, receipt


def _timeline(private, meta):
    """保留精确纳秒索引。基座真值的文本导出只有微秒精度，只用于显示位置。"""
    files = meta["files"]

    def path(name):
        return _checked(private, "replay/" + name, files["replay/" + name])

    truth = np.loadtxt(path("truth.tum"), ndmin=2)
    with np.load(path("lio.npz")) as lio, np.load(path("post_vio.npz")) as post:
        ticks = post["stamp_ns"]
        if (len(ticks) != meta["paired"] or not np.array_equal(ticks, lio["stamp_ns"])
                or len(ticks) != len(truth) or not np.allclose(ticks * 1e-9, truth[:, 0], atol=5.01e-7, rtol=0)):
            raise ValueError("两阶段轨迹和真值覆盖不符")
        base_xy = post["aligned_base"][:, :2, 3]
        rows = [[int(t), *np.round(truth[i, 1:3], 6), *np.round(base_xy[i], 6),
                 round(float(lio["err_3d_m"][i]) * 1000, 3), round(float(post["err_3d_m"][i]) * 1000, 3)]
                for i, t in enumerate(ticks)]
    return rows


def _actor(event_record, replay, rows):
    root, audit = event_record
    if (audit["files"] != replay["files"] or audit["source_commit"] != replay["source_commit"]
            or audit["source_bag"] != replay["source_bag"]):
        raise ValueError("事件与评分未绑定同一原始场次")
    timeline = _checked(root, "private/events.jsonl", audit["events_sha256"])
    tracks = _checked(root, "private/tracks.npz", audit["tracks_sha256"])
    with np.load(tracks) as data:
        body = "Visitor" if "Visitor" in data else "Parcel"
        stamps = data["stamp_ns"]
        xyz = data[body]
        for row in rows:
            at = image_index(row[0], stamps)
            row.extend(np.round(xyz[at], 5))
    markers = [dict(kind=r["kind"], at=r["physical_effect_s"], seen=r["first_visible_s"])
               for r in source_rows(timeline)]
    return dict(episode=audit["actor"]["episode"], markers=markers, body=body)


def visual_updates(rows, states, expected):
    """位姿可用不保证视觉更新已应用。状态缺失不得填成未更新。"""
    applied = []
    for state in states:
        i = len(applied)
        if i >= len(rows) or rows[i][0] != state["image_stamp_ns"]:
            raise ValueError("视觉状态与逐帧轨迹不同步")
        applied.append(state["visual_update_applied"])
    if len(applied) != len(rows) or sum(applied) != expected:
        raise ValueError("视觉更新覆盖与封存收据不一致")
    return applied


def _images(out, source, replay, ref, rows, mount):
    """画面沿用实测双联图，真值和估计轨迹只在网页上的另一块画布显示。"""
    import cv2

    views = verified_output(replay, "view-input", ref["comparison"])
    frames = (indexed_frames(source, replay, views, ref["comparison"]["paired"]) if views.is_file()
              else native_frames(views))
    count = 0
    for i, (tick, group) in enumerate(frames):
        if i >= len(rows) or rows[i][0] != tick:
            raise ValueError("复播画面与各阶段轨迹不同步")
        measure = lio_measurement(group[RGB], group[LIO_CLOUD], group[LIO_ODOMETRY], mount)
        frame = observation_packet(measure)["front_bev_rgb"]
        if not cv2.imwrite(str(out / f"{i}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            raise OSError("无法写入复查画面")
        count += 1
    if count != len(rows):
        raise ValueError("复播尾部缺少观测")


def _depth(out, source, ref, rows):
    import cv2
    from .street_monitor import depth_colors

    bag = source / "sensors"
    if {p.name: sha256_file(p) for p in bag.glob("*.mcap")} != {k: v["sha256"] for k, v in ref["files"].items()}:
        raise ValueError("彩深来源已经更改")
    todo = {row[0]: i for i, row in enumerate(rows)}
    for stamp, _, meters in native_depth_pairs(bag):
        if stamp < rows[0][0]:
            continue
        idx = todo.pop(stamp)
        colors = depth_colors(meters, ~np.isfinite(meters))
        if not cv2.imwrite(str(out / f"d{idx}.png"), colors):
            raise OSError("无法写入深度画面")
    if todo:
        raise ValueError("没有与轨迹同戳的原生深度")


def _scene(base, out, scores, events):
    folder, meta = scores
    replay, _ = _find(base, base / meta["replay"], "replayed")
    _checked(replay, "manifest.json", meta["replay_manifest_sha256"])
    source, ref, _ = verified_replay_source(replay, base)
    if meta["source_bag"] != ref["source_bag"]:
        raise ValueError("观测包和评分来自不同场次")
    native = load_json(source / "manifest.json")
    rows = _timeline(folder / "private", meta)
    episode = (native.get("actors") or {}).get("episode", native.get("stage", "hospital"))
    scene = dict(source=source.name, rows=rows, episode=episode,
                 depth=native["depth_published"], markers=[], body=None)
    out.mkdir()
    if meta["source_bag"] in events:
        scene.update(_actor(events[meta["source_bag"]], ref, rows))
    verified_output(replay, "estimates", ref["comparison"])
    states = (pose_status(group[POST_STATUS]) for _, group in estimate_groups(replay))
    scene["updates"] = visual_updates(rows, states, ref["comparison"]["visual_updates"])
    _images(out, source, replay, ref, rows, meta["imu_translation_in_base"])
    if scene["depth"]:
        _depth(out, source, ref, rows)
    return scene


def build(scores, events):
    """不启动服务器、不导出文件系统链接，所有素材均在新建的私有子目录。"""
    root = data_root()
    runs = (root / "runs/street-game-simulation").resolve()
    inputs = [_find(runs, d, "scored") for d in scores]
    sources = [m["source_bag"] for _, m in inputs]
    markers = {}
    for d in events:
        folder, ref = _find(runs, d, "reviewed")
        bag = ref["source_bag"]
        if bag not in sources or bag in markers:
            raise ValueError("事件与评分场次不符或重复指定")
        markers[bag] = folder, ref
    count = sum(m["paired"] for _, m in inputs)
    check_volume(root, (64 + count * 2) * 1024**2)
    path = runs / datetime.now(timezone.utc).strftime("review-%Y%m%dT%H%M%S.%fZ")
    private = path / "private"
    path.mkdir(mode=0o700)
    private.mkdir(mode=0o700)
    print(path, flush=True)
    record = freeze(path)
    template = Path(__file__).with_suffix(".html")
    record.update(status="incomplete", source_bag=sources, scores=[s.name for s, _ in inputs],
                  calibration=[m["imu_translation_in_base"] for _, m in inputs],
                  events=[s.name for s, _ in markers.values()], sensors="复播前视与局部切片，门店另有同戳深度",
                  frames="估计和基座使用评分初段对齐后的场地坐标，实体仅来自该场的离线刚体审查",
                  clock="原始消息仿真纳秒", ground_truth=[m["ground_truth"] for _, m in inputs],
                  template_sha256=sha256_file(template), fast_livo_complete_scan=True,
                  report="experiments/street-game-simulation/REPORT.md")
    manifest = path / "manifest.json"
    atomic_write_json(manifest, record, ensure_ascii=False)
    try:
        panels = [_scene(runs, private / str(i), entry, markers) for i, entry in enumerate(inputs)]
        data = json.dumps(panels, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        page = private / "index.html"
        page.write_text(template.read_text(encoding="utf-8").replace("<!--实测数据-->", data), encoding="utf-8")
        pictures = {p.relative_to(private).as_posix(): sha256_file(p) for p in private.glob("*/*.png")}
        atomic_write_json(private / "pictures.json", pictures)
        record.update(status="ready", frames_rendered=count, index="private/index.html",
                      visual_updates=sum(sum(p["updates"]) for p in panels),
                      index_sha256=sha256_file(page), pictures_sha256=sha256_file(private / "pictures.json"))
    except BaseException:
        record.update(error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(manifest, record, ensure_ascii=False, indent=2)
    return path
