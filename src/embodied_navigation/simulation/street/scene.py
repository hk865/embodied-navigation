"""街角局部坐标、双人迎面让行和路边车辆起步。仅场景进程拥有世界句柄。"""

from math import cos, hypot, radians, sin
import queue
import random

WALKERS = ("forward", "opposing")


def validate_sample(case, cfg):
    """拒绝尚无执行器的目标剧本，避免把缺事件的采集误记成跑完任务。"""
    scene = case["scene"]
    groups = case["pedestrians"]
    if not (
        case["stage"] == "sample" and (scene["engine"], scene["release"], scene["map"])
        == ("carla", "0.9.16", "Town10HD_Opt")
        and "traffic" not in scene and set(scene["assets"]) == {"parked_car", "curb", "sidewalk"}
        and scene["assets"]["parked_car"]["binding"].startswith("vehicle.")
        and all(scene["assets"][name]["binding"] == "map" for name in ("curb", "sidewalk"))
        and all(step["anchor"] == "sidewalk" for g in groups.values() for step in g["route"])
        and set(groups) == set(WALKERS)
        and all(g["count"] == 1 and g["controller"] == "walker_control" for g in groups.values())
        and [[step["action"] for step in groups[k]["route"]] for k in WALKERS] == [["walk"], ["walk", "yield"]]
        and set(case["events"]) == {"departure"} and case["events"]["departure"]["kind"] == "vehicle_pullout"
        and case["events"]["departure"]["target"] == "parked_car"
        and set(case["tasks"]) == {"capture"} and case["tasks"]["capture"]["events"] == ["departure"]
        and case["tasks"]["capture"]["kind"] == "sensor_check"
        and set(case["tasks"]["capture"]["metrics"]) == {"sensor_coverage", "event_displacement_m"}
        and scene["conditions"] == [{"at_s": 0, "sky": "default", "light": "default"}]
    ):
        raise ValueError("当前采集器仅实现双人交会和临停车起步样板")
    if not 0 < case["events"]["departure"]["at_s"] < (cfg["frames"] - 1) / cfg["fps"]:
        raise ValueError("需要同时覆盖车辆起步前和起步后")


def passing_speed(gap, lateral, speed, direction):
    """场景端以两人纵向间距触发靠右让行，交会后逐渐并回步道中心。"""
    # 横向目标分别在两人的右侧，反向行人略减速让路。
    avoid = max(0.0, min(1.0, (5.5 - gap) / 3, (gap + 4) / 3))
    side = max(-0.45, min(0.45, (direction * (0.12 + 0.55 * avoid) - lateral) * 2))
    forward = direction * speed * (1.0 - (0.17 * avoid if direction < 0 else 0.0))
    return forward, side


class StreetScene:
    def __init__(self, client, world, case, cfg):
        import carla
        self.api = carla
        self.client = client
        self.world = world
        self.library = world.get_blueprint_library()
        self.case = case
        self.cfg = cfg
        self.actors = {}
        self.streams = {}
        self.x, self.y, self.z, self.yaw = cfg["road_pose_xyzyaw"]
        self.c = cos(radians(self.yaw))
        self.s = sin(radians(self.yaw))
        self.sidewalk = cfg["sidewalk_offset_m"]

    def pose(self, forward, right, z, yaw=0, pitch=0):
        p = self.api.Location(self.x + forward * self.c - right * self.s,
                              self.y + forward * self.s + right * self.c, self.z + z)
        return self.api.Transform(p, self.api.Rotation(yaw=self.yaw + yaw, pitch=pitch))

    def local(self, actor):
        p = actor.get_location()
        dx, dy = p.x - self.x, p.y - self.y
        return dx * self.c + dy * self.s, -dx * self.s + dy * self.c - self.sidewalk

    def spawn(self, role, blueprint, pose, parent=None, **params):
        bp = self.library.find(blueprint)
        for key, value in params.items():
            bp.set_attribute(key, str(value))
        actor = self.world.spawn_actor(bp, pose, attach_to=parent)
        self.actors[role] = actor
        if blueprint.startswith("sensor."):
            self.streams[role] = queue.Queue()
            actor.listen(self.streams[role].put)
        return actor

    def rig_pose(self, t):
        # 一秒匀加速后沿人行道直线移动。无真值反馈或姿态注入。
        distance = self.cfg["rig_speed_mps"] * (t * t / 2 if t < 1 else t - 0.5)
        return self.pose(distance, self.sidewalk, self.cfg["rig_height_m"], self.cfg["view_yaw_deg"])

    def setup(self):
        cfg = self.cfg
        self.world.set_pedestrians_seed(self.case["seed"])
        rng = random.Random(self.case["seed"])
        blueprints = list(cfg["walker_blueprints"])
        rng.shuffle(blueprints)
        for i, key in enumerate(WALKERS):
            start = self.pose(cfg["walker_start_m"][i], self.sidewalk + (0.12 if i == 0 else -0.12),
                              1.4, yaw=i * 180)
            self.spawn(key, blueprints[i], start, is_invincible="false")
        car = self.case["scene"]["assets"]["parked_car"]["binding"]
        self.spawn("car", car, self.pose(cfg["vehicle_start_m"], cfg["shoulder_offset_m"], 0.35))
        self.actors["car"].apply_control(self.api.VehicleControl(brake=1.0))
        camera = self.attach_sensors(self.rig_pose(0))
        self.spawn("overhead", "sensor.camera.rgb", self.pose(8, 1, 18, pitch=-90, yaw=90), **camera)
        self.world.get_spectator().set_transform(self.rig_pose(0))

    def attach_sensors(self, transform, **camera_settings):
        """街角和整区巡逻共用同轴彩深、射线雷达与惯导安装。"""
        cfg = self.cfg
        camera = dict(image_size_x=cfg["image_size"][0], image_size_y=cfg["image_size"][1],
                      fov=cfg["horizontal_fov_deg"], lens_k=0, lens_kcube=0)
        rig = self.spawn("rig", "sensor.camera.rgb", transform, **camera, **camera_settings)
        identity = self.api.Transform()
        self.spawn("depth", "sensor.camera.depth", identity, rig, **camera)
        self.spawn("lidar", "sensor.lidar.ray_cast", identity, rig,
                   range=cfg["lidar_range_m"], channels=cfg["lidar_channels"], noise_seed=self.case["seed"],
                   rotation_frequency=cfg["fps"], points_per_second=cfg["lidar_points_per_turn"] * cfg["fps"])
        self.spawn("imu", "sensor.other.imu", identity, rig, noise_seed=self.case["seed"])
        return camera

    def act(self, t):
        # 独立异步控制可能迟于本帧时钟，导致平台停一帧再跳两步。先等待本批确认再推进。
        command = self.api.command
        batch = [command.ApplyTransform(self.actors["rig"], self.rig_pose(t))]
        positions = [self.local(self.actors[key]) for key in WALKERS]
        gap = positions[1][0] - positions[0][0]
        for key, (_, lateral), sign in zip(WALKERS, positions, (1, -1)):
            cruise = self.case["pedestrians"][key]["speed_mps"]
            vx, vy = passing_speed(gap, lateral, cruise, sign)
            v = hypot(vx, vy)
            direction = self.api.Vector3D((self.c * vx - self.s * vy) / v, (self.s * vx + self.c * vy) / v, 0)
            control = self.api.WalkerControl(direction, v * min(1, t / 0.4))
            batch.append(command.ApplyWalkerControl(self.actors[key], control))
        since = t - self.case["events"]["departure"]["at_s"]
        if since >= 0:
            steer = -0.30 if since < 1.9 else 0.18 if since < 2.7 else 0.0
            control = self.api.VehicleControl(throttle=0.38, steer=steer)
            batch.append(command.ApplyVehicleControl(self.actors["car"], control))
        for reply in self.client.apply_batch_sync(batch, False):
            if reply.error:
                raise RuntimeError(reply.error)
        return since >= 0

    def tick(self):
        frame = self.world.tick(15)
        packets = {}
        for key, stream in self.streams.items():
            try:
                packet = stream.get(timeout=12)
            except queue.Empty as exc:
                raise TimeoutError(f"传感器 {key} 缺帧 {frame}") from exc
            if packet.frame != frame:
                raise RuntimeError(f"传感器 {key} 期望帧 {frame}，收到 {packet.frame}")
            packets[key] = packet
        return packets

    def close(self):
        for key, actor in reversed(self.actors.items()):
            if key in self.streams:
                actor.stop()
            actor.destroy()
