"""同步采集、私有真值记录和离线验收。"""

from contextlib import ExitStack
import json
from math import cos, dist, radians, sin

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from .recording import SensorBag, audit_bag, decode_bgra
from .scene import StreetScene, WALKERS


def xyz(p):
    return p.x, p.y, p.z


def observe_private(scene, elapsed):
    """骨骼使用相对人物原点的变换，避免将整个人物平移计为迈步。"""
    positions = {role: xyz(scene.actors[role].get_location()) for role in ("rig", *WALKERS, "car")}
    feet = {}
    for key in WALKERS:
        bones = scene.actors[key].get_bones().bone_transforms
        feet[key] = {bone.name: xyz(bone.component.location) for bone in bones if "foot" in bone.name.lower()}
    rotation = scene.actors["rig"].get_transform().rotation
    gap = scene.local(scene.actors["opposing"])[0] - scene.local(scene.actors["forward"])[0]
    return dict(t=elapsed, actors=positions, rig_rpy_deg=(rotation.roll, rotation.pitch, rotation.yaw),
                feet=feet, gap_m=gap)


def check_motion(rows, cfg):
    """验证步道方向进度与错身净距，避免单人踏步或相互穿过被计作让行。"""
    yaw = radians(cfg["road_pose_xyzyaw"][3])
    forward = np.array([cos(yaw), sin(yaw)])
    right = np.array([-sin(yaw), cos(yaw)])
    tracks = {role: np.array([r["actors"][role][:2] for r in rows]) for role in rows[0]["actors"]}
    delta = {key: xy[-1] - xy[0] for key, xy in tracks.items()}
    t = np.array([r["t"] for r in rows])
    expected = cfg["rig_speed_mps"] * np.where(t < 1, t * t / 2, t - 0.5)
    error = np.linalg.norm(tracks["rig"] - tracks["rig"][0] - expected[:, None] * forward, axis=1)
    if error.max() > 0.001:
        raise ValueError(f"传感器架偏离预定路线 {error.max():.6f} 米，检查控制与时钟次序")
    if min(delta["forward"] @ forward, -delta["opposing"] @ forward) < 1:
        raise ValueError("行人未沿预定方向行走")
    idx = min(range(len(rows)), key=lambda i: abs(rows[i]["gap_m"]))
    lateral = (tracks["forward"][idx] - tracks["opposing"][idx]) @ right
    if lateral < 0.8:
        raise ValueError(f"错身时未拉开间距 {lateral}")
    return dict(passing_lateral_m=float(lateral), car_lateral_m=float(delta["car"] @ right),
                rig_max_xy_error_m=float(error.max()))


def summarize(rows, departure):
    """把发令与物理响应分开，拒收未交会、未迈步或车辆不动的片段。"""
    poses = [r["actors"] for r in rows]
    travel = {name: dist(poses[0][name][:2], poses[-1][name][:2]) for name in poses[0]}
    car_deltas = [dist(p["car"][:2], poses[0]["car"][:2]) for p in poses]
    prior = max(delta for r, delta in zip(rows, car_deltas) if r["t"] < departure)
    moved = next((r["t"] for r, d in zip(rows, car_deltas) if r["t"] >= departure and d >= 0.25), None)
    excursions = {}
    for role in WALKERS:
        samples = [r["feet"][role] for r in rows]
        if len(samples[0]) < 2:
            raise ValueError(f"未读到 {role} 的双脚骨骼")
        # 使用各足相对首帧的最大位移，取较小值验证双脚都有活动。
        excursions[role] = min(max(dist(s[key], start) for s in samples) for key, start in samples[0].items())
    if min(excursions.values()) < 0.08 or not rows[0]["gap_m"] > 0 > rows[-1]["gap_m"]:
        raise ValueError(f"未验证交会与双脚摆动 {excursions}，末帧纵向间距 {rows[-1]['gap_m']}")
    if prior >= 0.25 or moved is None or travel["car"] < 1:
        raise ValueError(f"临停或起步不符合预期 {prior} / {moved} / {travel}")
    if min(r["points"] for r in rows) == 0 or min(r["rgb_std"] for r in rows) == 0:
        raise ValueError("存在空点云或纯色图像")
    command = next(r for r in rows if r["commanded"])
    return dict(
        frames=len(rows), first_stamp_ns=rows[0]["stamp_ns"], last_stamp_ns=rows[-1]["stamp_ns"],
        points=sum(r["points"] for r in rows), rig_and_actor_displacement_xy_m=travel,
        foot_excursion_min_m=excursions, min_pedestrian_centers_m=min(
            dist(p["forward"][:2], p["opposing"][:2]) for p in poses),
        car_pre_m=prior, car_planned_s=departure, car_command_s=command["t"],
        car_command_stamp_ns=command["stamp_ns"], car_first_25cm_s=moved,
        **{key + "_range": [min(r[key] for r in rows), max(r[key] for r in rows)]
           for key in ("points", "depth_median_m", "accel_z", "rgb_std")},
    )


def record(scene, directory, preview):
    import cv2
    from embodied_navigation.visualization.street_monitor import StreetMonitor

    cfg = scene.cfg
    fps = cfg["fps"]
    departure = scene.case["events"]["departure"]["at_s"]
    private = directory / "private"
    private.mkdir()
    rows = []
    with ExitStack() as stack:
        panel = StreetMonitor(preview)
        stack.callback(panel.close)
        stream = stack.enter_context((private / "actors.jsonl").open("w"))
        bag = stack.enter_context(SensorBag(directory / "bag"))
        video = cv2.VideoWriter(str(private / "monitor.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))
        stack.callback(video.release)
        if not video.isOpened():
            raise RuntimeError("无法创建监视面板录像")
        for i in range(cfg["frames"]):
            elapsed = i / fps
            commanded = scene.act(elapsed)
            p = scene.tick()
            rgb = p["rig"]
            stats = bag.write(rgb, p["depth"], p["lidar"], p["imu"])
            accel = p["imu"].accelerometer
            row = dict(frame=rgb.frame, commanded=commanded, accel_xy=float(np.hypot(accel.x, accel.y)),
                       **stats, **observe_private(scene, elapsed))
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            frame = panel.update(rgb, p["overhead"], p["depth"], p["lidar"], row["actors"], elapsed, departure)
            video.write(frame)
            if i % fps == 0 or i == cfg["frames"] - 1:
                print(f"第 {i + 1} 帧，点数 {stats['points']}，相向间距 {row['gap_m']:.2f} 米", flush=True)
                for name, pixels in (("monitor", frame), ("rgb", decode_bgra(rgb)[:, :, :3])):
                    if not cv2.imwrite(str(private / f"{name}-{i:03d}.png"), pixels):
                        raise OSError("截图写入失败")
    movie = cv2.VideoCapture(str(private / "monitor.mp4"))
    try:
        decoded = 0
        while movie.grab():
            decoded += 1
        if decoded != len(rows):
            raise RuntimeError(f"面板录像仅能回读 {decoded}/{len(rows)} 帧")
    finally:
        movie.release()
    return rows


def synchronized_world(client, name, fps):
    # 重新载入世界之前启用同步，整集只允许本客户端推进时钟。
    old = client.get_world()
    settings = old.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1 / fps
    old.apply_settings(settings)
    return client.load_world(name, reset_settings=False)


def capture(client, case, cfg, directory, preview):
    world = synchronized_world(client, case["scene"]["map"], cfg["fps"])
    scene = StreetScene(client, world, case, cfg)
    try:
        scene.setup()
        for _ in range(cfg["settle_frames"]):
            scene.tick()
        actual = {
            "map": world.get_map().name, "seed": case["seed"], "weather": str(world.get_weather()),
            "step_s": world.get_settings().fixed_delta_seconds,
            "actors": {key: {"blueprint": a.type_id, "attributes": a.attributes} for key, a in scene.actors.items()},
        }
        atomic_write_json(directory / "bindings.json", actual, indent=2)
        rows = record(scene, directory, preview)
    finally:
        scene.close()
    counts = audit_bag(directory / "bag", cfg["frames"])
    metrics = summarize(rows, case["events"]["departure"]["at_s"])
    metrics.update(check_motion(rows, cfg))
    metrics["max_accel_xy_mps2"] = max(r["accel_xy"] for r in rows)
    metric_dt = np.diff([r["stamp_ns"] for r in rows])
    if not np.allclose(metric_dt, 1e9 / cfg["fps"], rtol=0, atol=1000):
        raise ValueError("录包与预定仿真步长不一致")
    return dict(bindings="bindings.json", messages=counts, metrics=metrics, monitor="private/monitor.mp4")
