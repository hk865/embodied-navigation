"""四公顷巡逻标定。六路传感器与人类复盘材料在写入前分流。"""

from datetime import datetime, timezone
from importlib import import_module
import signal
import sys
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from .capture import synchronized_world, xyz
from .launch import check_volume, dedicated_server, freeze, interrupt, validate_scenario
from .patrol_metrics import summarize_patrol
from .patrol_route import patrol_frames
from .patrol_scene import PatrolScene
from .recording import SensorBag, audit_bag, decode_bgra


def compile_patrol(config, profile, seconds):
    """拒绝未绑定的剧本类型，避免配置声称发生的事和实际脚本不同。"""
    cfg = load_json(config / "community.json")
    if cfg["stage"] != "community":
        raise ValueError("巡逻采集只接受社区剧本")
    jobs = [(ev["id"], ev["kind"]) for ev in cfg["events"]]
    if (cfg["scene"] != "Town10HD_Opt" or cfg["sidewalk"] != "sidewalk.json" or
            jobs != [("departure", "vehicle_pullout"), ("impact", "cone_contact"),
                     ("absence", "remove_out_of_view"), ("showers", "rain")] or
            cfg["events"][1]["cause"] != "departure"):
        raise ValueError("地图、路线或事件与本次绑定不符")
    if profile not in cfg["profiles"]:
        raise ValueError("未知人流配置，可用值为 " + ", ".join(cfg["profiles"]))
    crowd = cfg["profiles"][profile]
    if (set(cfg["corridors"]) != {"north", "south"} or
            not 0 < crowd["north"] + crowd["south"] <= crowd["people"]):
        raise ValueError("两条商业街人数配额超过本区总数或街段不符")
    if not 10 <= cfg["fps"] <= 100 or cfg["vehicles"] < 1 or cfg["cruise_mps"] <= 0:
        raise ValueError("请核查仿真步长、车辆数与巡航速度")
    lo, hi = np.reshape(cfg["bounds_m"], (2, 2))
    if np.any(hi <= lo) or np.prod(hi - lo) != 40000:
        raise ValueError("巡逻采样区必须覆盖四公顷")
    for rect in cfg["corridors"].values():
        a, b = np.reshape(rect, (2, 2))
        if np.any(a < lo) or np.any(b > hi) or np.any(b <= a):
            raise ValueError("商业街计数区必须在采样区内且面积为正")
    route = list(patrol_frames(cfg, load_json(config / cfg["sidewalk"])))
    departure, _, absence, rain = cfg["events"]
    if not (0 <= departure["after_s"] < absence["after_s"] < rain["after_s"] and
            rain["after_s"] + rain["duration_s"] < len(route) / cfg["fps"]):
        raise ValueError("事件顺序或降雨结束时刻超出整圈时间窗")
    stop = len(route) if seconds is None else min(len(route), seconds * cfg["fps"])
    if stop < 2:
        raise ValueError("采集时间不足两个采样点")
    return cfg, route, stop


def _pose(actor):
    tr = actor.get_transform()
    return (*xyz(tr.location), tr.rotation.roll, tr.rotation.pitch, tr.rotation.yaw)


def _binding(actor):
    """存下包围盒相对角色的位姿，仅用于录制结束后的三维可见性核算。"""
    box = actor.bounding_box
    return dict(id=actor.id, type=actor.type_id, half_size=xyz(box.extent), offset=xyz(box.location),
                rpy_deg=[box.rotation.roll, box.rotation.pitch, box.rotation.yaw])


def _collect(scene, directory, route, stop):
    import cv2

    cfg = scene.cfg
    fps = cfg["fps"]
    private = directory / "private"
    private.mkdir(mode=0o700)
    paths = dict(
        people=np.empty((stop, len(scene.population.people), 2), np.float32),
        people_z=np.empty((stop, len(scene.population.people)), np.float32),
        vehicles=np.empty((stop, len(scene.traffic) + 1, 6), np.float32),
        rig=np.empty((stop, 6)), cone=np.empty((stop, 6)), suitcase=np.full((stop, 6), np.nan),
        stamp_ns=np.empty(stop, dtype=np.int64), frame=np.empty(stop, dtype=np.int64),
        points=np.empty(stop, dtype=np.int32), precipitation=np.empty(stop, np.float32),
    )
    cars = [scene.actors["car"], *scene.traffic]
    actors = dict(people=[dict(id=r.body.id, type=r.body.type_id) for r in scene.population.people],
                  cars=[_binding(a) for a in cars],
                  props={k: _binding(scene.actors[k]) for k in ("case", "cone")},
                  sensors={k: a.attributes for k, a in scene.actors.items() if k in scene.streams},
                  map=scene.world.get_map().name,
                  columns=["x", "y", "z", "roll", "pitch", "yaw"], people_columns=["x", "y"])
    atomic_write_json(private / "bindings.json", actors, indent=2)
    stops = []
    with SensorBag(directory / "bag", directory / "config/recording.yaml") as bag:
        for i, view in enumerate(route[:stop]):
            scene.act_frame(i / fps, view, route[min(i + 2 * fps, len(route) - 1)])
            imgs = scene.tick()
            info = bag.write(imgs["rig"], imgs["depth"], imgs["lidar"], imgs["imu"])
            paths["stamp_ns"][i] = info["stamp_ns"]
            paths["points"][i] = info["points"]
            paths["frame"][i] = imgs["rig"].frame
            paths["rig"][i] = _pose(scene.actors["rig"])
            people = scene.population.positions()
            paths["people"][i] = people[:, :2]
            paths["people_z"][i] = people[:, 2]
            paths["vehicles"][i] = [_pose(a) for a in cars]
            paths["cone"][i] = _pose(scene.actors["cone"])
            if "case" in scene.actors:
                paths["suitcase"][i] = _pose(scene.actors["case"])
            if i % fps == 0:
                rain = scene.world.get_weather().precipitation
            paths["precipitation"][i] = rain
            if view.watching and (i == 0 or not route[i-1].watching):
                name = f"{i:05d}-{view.station}.png"
                if not cv2.imwrite(str(private / name), decode_bgra(imgs["rig"])[:, :, :3]):
                    raise OSError("驻足帧写入失败")
                stops.append(dict(id=view.station, index=i, stamp_ns=info["stamp_ns"], picture=name))
                atomic_write_json(private / "stops.json", stops, indent=2)
            if i % (30 * fps) == 0:
                print(f"已采集 {i+1}/{stop} 帧，里程 {view.meters:.1f} 米", flush=True)
    np.savez_compressed(private / "tracks.npz", **paths)
    return paths, stops


def _verify(cfg, route, paths, stops, contacts):
    stamps = paths["stamp_ns"]
    rig = paths["rig"]
    if not np.allclose(np.diff(stamps), 1e9 / cfg["fps"], rtol=0, atol=1000):
        raise ValueError("仿真时间步长不连续")
    expected = np.array([(view.x, view.y) for view in route[:len(rig)]])
    error = np.linalg.norm(rig[:, :2] - expected, axis=1)
    if error.max() > 0.001 or paths["points"].min() == 0:
        raise ValueError("机位偏离预定采样点或点云为空")
    scores = summarize_patrol(cfg, paths["people"], rig, (stamps - stamps[0]) / 1e9)
    cars = paths["vehicles"][:, :, :2]
    impacts = [item for item in contacts if item["other"] == "static.prop.trafficcone01"]
    scores.update(
        stations=len({s["id"] for s in stops}), max_rig_error_m=float(error.max()),
        car_lengths_m=np.linalg.norm(np.diff(cars, axis=0), axis=2).sum(axis=0).tolist(),
        min_car_center_m=float(np.min(np.linalg.norm(cars - rig[:, None, :2], axis=2))),
        peak_rain=float(paths["precipitation"].max()),
        cone_shift_m=float(np.linalg.norm(paths["cone"][-1, :2] - paths["cone"][0, :2])),
        cone_contact_callbacks=len(impacts),
        first_cone_contact_s=impacts[0]["timestamp"] - int(stamps[0]) / 1e9 if impacts else None,
        lidar_min=int(paths["points"].min()), lidar_max=int(paths["points"].max()),
        lidar_total=int(paths["points"].sum()),
    )
    return scores


def run_patrol(port, profile, seconds, keep_case):
    """启动独占的 CARLA 与交通管理器。回读通过只表示数据完整，不给导航打通过分。"""
    signal.signal(signal.SIGTERM, interrupt)
    base = data_root()
    assets = base / "runtime_assets/street"
    sys.path.insert(0, str(assets / "client"))
    check_volume(base)
    directory = base / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime("patrol-%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True)
    print(directory, flush=True)
    receipt = freeze(directory)
    manifest = directory / "manifest.json"
    receipt.update(profile=profile, keep_case=keep_case, ground_truth="private/tracks.npz",
                   report="experiments/street-game-simulation/REPORT.md", mode="scripted_camera")
    atomic_write_json(manifest, receipt)
    try:
        config = directory / "config"
        validate_scenario(config, load_json(config / "community.json"))
        cfg, route, stop = compile_patrol(config, profile, seconds)
        receipt.update(full_route=stop == len(route), planned_frames=len(route), requested_frames=stop,
                       imu_hz=cfg["fps"], lidar_kind="carla_ray_cast_xyzi", native_os1=False,
                       closed_loop=False, point_time=False, ring=False)
        width, height = cfg["image_size"]
        check_volume(base, 2 * 1024**3 + stop * (width * height * 7 + cfg["lidar_points_per_turn"] * 16 + 8192))
        for name in ("carla", "rclpy.serialization", "rosbag2_py", "sensor_msgs.msg", "rosgraph_msgs.msg", "cv2"):
            import_module(name)
        with dedicated_server(assets / "carla", port, directory / "server.log") as client:
            import carla
            receipt.update(server=client.get_server_version())
            world = synchronized_world(client, cfg["scene"], cfg["fps"])
            scene = PatrolScene(carla, client, world, cfg, profile, keep_case=keep_case)
            try:
                scene.setup(route[0], port + 3)
                paths, stops = _collect(scene, directory, route, stop)
            finally:
                scene.close()
                private = directory / "private"
                private.mkdir(mode=0o700, exist_ok=True)
                atomic_write_json(private / "departures.json", scene.population.lost, indent=2)
                atomic_write_json(private / "inactive.json", scene.population.inactive, indent=2)
                atomic_write_json(private / "contacts.json", scene.contacts, indent=2)
            inactive = scene.population.inactive.keys() | scene.population.lost.keys()
            receipt.update(departure_s=scene.departure, removal_s=scene.removal,
                           active_at_end=len(scene.population.people) - len(inactive))
        receipt["metrics"] = _verify(cfg, route, paths, stops, scene.contacts)
        receipt["status"] = "auditing"
        atomic_write_json(manifest, receipt, indent=2, allow_nan=False)
        receipt["counts"] = audit_bag(directory / "bag", stop)
        mcap = next((directory / "bag").glob("*.mcap"))
        receipt.update(bytes=mcap.stat().st_size, bag_sha256=sha256_file(mcap), status="recorded")
        print(receipt["metrics"], flush=True)
    except BaseException:
        receipt.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(manifest, receipt, ensure_ascii=False, indent=2, allow_nan=False)
