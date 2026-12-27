"""从私有物理轨迹生成离线四维事件。这里的空间锚点和时间不进入传感器或智能体。"""

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from .launch import check_volume, git


def outdoor_event(stamps, i, *, ident, kind, anchor, xyz, evidence, moving="unknown",
                  trust="solid", severity="warning", origin_ns=None, **detail):
    """输入统一为场地右手米制三维坐标。默认以首帧为零，原生运行使用仿真零点。"""
    x, y, z = map(float, xyz)
    stamp = int(stamps[i])
    t = (stamp - (int(stamps[0]) if origin_ns is None else origin_ns)) / 1e9
    return dict(event_id=ident, kind=kind, movability=moving, optical_trust=trust, ghost_kind=None,
                xyz_m=[x, y, z], anchor=anchor, floor_id=0, room_id="outdoor",
                sim_time_s=t, physical_effect_s=t, first_visible_s=None, first_reported_s=None,
                frame_index=int(i), source_stamp_ns=stamp, severity=severity, evidence_ref=evidence,
                visibility="global" if kind == "rain" else "unverified", visible_evidence_ref=None, **detail)


def _row(tracks, i, *, location, **detail):
    x, y, z = location
    return outdoor_event(tracks["stamp_ns"], i, xyz=(x, -y, z), **detail)


def _contacts(tracks, bindings, callbacks):
    """同对物体一秒内相继报告的接触归为一个片段，保留次数与首条原始索引。"""
    index = {int(frame): i for i, frame in enumerate(tracks["frame"])}
    cars = {car["id"]: k for k, car in enumerate(bindings["cars"])}
    recent = {}
    rows = []
    for j, event in sorted(enumerate(callbacks), key=lambda item: item[1]["frame"]):
        if event["frame"] not in index:
            # 物理沉降期的回调不属于传感器时间窗。
            continue
        i = index[event["frame"]]
        pair = tuple(sorted([event["vehicle"], event["other_id"]]))
        stamp = int(tracks["stamp_ns"][i])
        if pair in recent and stamp - recent[pair][0] <= 1_000_001_000:
            row = recent[pair][1]
            row["callbacks"] += 1
        else:
            car = cars[event["vehicle"]]
            cone = event["other"] == "static.prop.trafficcone01"
            walker = event["other"].startswith("walker.pedestrian.")
            if cone:
                location = tracks["cone"][i, :3]
                kind = "cone_contact"
            else:
                location = tracks["vehicles"][i, car, :3]
                kind = "vehicle_pedestrian_contact" if walker else "vehicle_contact"
            row = _row(tracks, i, ident=f"contact_{j}", kind=kind, location=location,
                       anchor="cone_origin" if cone else "vehicle_origin",
                       evidence=f"private/contacts.json#/{j}", callbacks=1,
                       moving="unknown" if cone else "dynamic_agent",
                       severity="critical" if walker else "warning")
            rows.append(row)
        recent[pair] = stamp, row
    return rows


def physical_events(tracks, bindings, callbacks, manifest, scenario):
    """只采信记录中的状态转移。不会因计划发出、短片结束或角色控制器离线虚构事件。"""
    rows = _contacts(tracks, bindings, callbacks)
    car = tracks["vehicles"][:, 0, :3]
    delta = np.linalg.norm(car[:, :2] - car[0, :2], axis=1)
    departure = manifest["departure_s"]
    elapsed = (tracks["stamp_ns"] - tracks["stamp_ns"][0]) / 1e9
    if departure is not None:
        moving = np.flatnonzero(delta >= 0.25)
        if moving.size:
            i = int(moving[0])
            if elapsed[i] < departure:
                raise ValueError("车辆在发令之前已移动，不能归因为本次起步")
            rows.append(_row(tracks, i, ident="departure", kind="vehicle_pullout", anchor="vehicle_origin",
                             location=car[i], moving="dynamic_agent", command_s=departure,
                             evidence=f"private/tracks.npz#vehicles[{i},0]"))
    case = tracks["suitcase"][:, :3]
    present = np.isfinite(case).all(axis=1)
    gone = np.flatnonzero(present[:-1] & ~present[1:]) + 1
    if manifest["removal_s"] is not None:
        if manifest["keep_case"] or len(gone) != 1 or present[gone[0]:].any():
            raise ValueError("移除回执与行李轨迹不符")
        i = int(gone[0])
        rows.append(_row(tracks, i, ident="absence", kind="remove_out_of_view", anchor="last_object_origin",
                         location=case[i-1], command_s=manifest["removal_s"],
                         evidence=f"private/tracks.npz#suitcase[{i-1}:{i+1}]"))
    elif not present.all():
        raise ValueError("行李轨迹中断但缺少移除回执")
    rain = np.flatnonzero(tracks["precipitation"] > 0)
    if rain.size:
        i = int(rain[0])
        command = next(job["after_s"] for job in scenario["events"] if job["kind"] == "rain")
        rows.append(_row(tracks, i, ident="showers", kind="rain", location=tracks["rig"][i, :3],
                         anchor="rig_at_first_rain", severity="info", trust="unknown", command_s=command,
                         evidence=f"private/tracks.npz#precipitation[{i}]"))
    return sorted(rows, key=lambda row: (row["source_stamp_ns"], row["event_id"]))


def validate_event(row, validator):
    """拒绝非有限三维位置、错置物理时钟以及越过因果关系的可见性标注。"""
    validator.validate(row)
    # JSON Schema 的数值类型本身不能阻止 Python 产生非有限浮点。
    json.dumps(row, allow_nan=False)
    if row["physical_effect_s"] != row["sim_time_s"]:
        raise ValueError("真值时钟应为物理生效时刻")
    if row["first_visible_s"] is not None and row["first_visible_s"] < row["physical_effect_s"]:
        raise ValueError("事件不能在生效前可见")


def begin_review(run, origin, **details):
    """只在新的私有目录生成派生证据。输入场次保持只读。"""
    schema = project_root() / "configs/simulation/street/curation.schema.json"
    folder = data_root() / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime("curation-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True, mode=0o700)
    print(folder, flush=True)
    meta = dict(status="incomplete", branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                changes=git("status", "--porcelain", "-uall"), backup=None,
                source_commit=origin["commit"],
                config=run.name + "/config/", schema_sha256=sha256_file(schema),
                ground_truth="private/events.jsonl",
                report="experiments/street-game-simulation/REPORT.md",
                reproduce=["python3", "scripts/export_street_events.py", str(run)])
    meta.update(details)
    out = folder / "private"
    out.mkdir(mode=0o700)
    atomic_write_json(folder / "manifest.json", meta, ensure_ascii=False)
    return out, meta


def finish_review(out, meta, rows):
    """逐条执行统一的三维位置、类别与时序检查，再封存评分端事件表。"""
    from jsonschema import Draft202012Validator

    folder = out.parent
    schema = project_root() / "configs/simulation/street/curation.schema.json"
    validator = Draft202012Validator(load_json(schema))
    for row in rows:
        validate_event(row, validator)
    target = out / "events.jsonl"
    with target.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    meta.update(status="reviewed", rows=len(rows), events_sha256=sha256_file(target),
                confirmed_visible=sum(row["first_visible_s"] is not None for row in rows))
    atomic_write_json(folder / "manifest.json", meta, ensure_ascii=False, indent=2)
    return rows


def export_private_events(run: Path):
    """在新建私有目录中单独导出，原录包、剧本和已保存的真值保持不变。"""
    from .visibility import review_visibility

    root = data_root()
    check_volume(root, 16 * 1024**2)
    origin = load_json(run / "manifest.json")
    if origin["status"] != "recorded" or origin["mode"] != "scripted_camera":
        raise ValueError("仅接受已完成逐帧回读的社区采集")
    private = run / "private"
    config = load_json(run / "config/community.json")
    source = private / "tracks.npz"
    with np.load(source, allow_pickle=False) as arrays:
        tracks = {k: arrays[k] for k in ("stamp_ns", "frame", "rig", "vehicles", "cone", "suitcase", "precipitation")}
    bindings = load_json(private / "bindings.json")
    rows = physical_events(tracks, bindings, load_json(private / "contacts.json"), origin, config)
    out, meta = begin_review(run, origin, source_bag=run.name + "/bag", bag_sha256=origin["bag_sha256"],
                             frames="场地米制右手系，原始横坐标、反号纵坐标、高度",
                             clock="以采集首帧为零。原始源时间为纳秒。文件引用相对输入采集目录。",
                             tracks_sha256=sha256_file(source))
    checks = review_visibility(run / "bag", tracks, rows, bindings)
    atomic_write_json(out / "sightings.json", checks, indent=2, allow_nan=False)
    return finish_review(out, meta, rows)
