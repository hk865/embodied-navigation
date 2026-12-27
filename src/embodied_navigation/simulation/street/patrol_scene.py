"""社区巡逻片场。脚本角色、碰撞对象与事件时间只进私有日志。"""

import math
import random
import socket

from .population import PedestrianPopulation
from .scene import StreetScene


class PatrolScene(StreetScene):
    def __init__(self, api, client, world, cfg, profile, *, keep_case=False):
        self.api = api
        self.client = client
        self.cfg = cfg
        self.case = {"seed": cfg["seed"]}
        self.library = world.get_blueprint_library()
        self.world = world
        self.actors = {}
        self.streams = {}
        self.events = {row["id"]: row for row in cfg["events"]}
        self.population = PedestrianPopulation(self, profile)
        self.contacts = []
        self.departure = None
        self.removal = None
        self.keep_case = keep_case
        self.detectors = []
        self.traffic = []
        self.manager = None

    def rig(self, frame):
        return self.api.Transform(self.api.Location(frame.x, frame.y, self.cfg["rig_height_m"]),
                                  self.api.Rotation(yaw=frame.yaw, pitch=frame.pitch))

    def start_traffic(self, port):
        """仅在独占端口上创建交通管理器，所有背景车遵守场景信号。"""
        with socket.socket() as probe:
            probe.bind(("", port))
        manager = self.manager = self.client.get_trafficmanager(port)
        manager.set_synchronous_mode(True)
        manager.set_random_device_seed(self.cfg["seed"])
        manager.set_global_distance_to_leading_vehicle(3)
        manager.global_percentage_speed_difference(30)
        choices = ["vehicle.audi.a2", "vehicle.nissan.patrol", "vehicle.mini.cooper_s",
                   "vehicle.mercedes.coupe", "vehicle.tesla.model3", "vehicle.volkswagen.t2"]
        options = self.world.get_map().get_spawn_points()
        rng = random.Random(self.cfg["seed"])
        rng.shuffle(options)
        for tr in options:
            if tr.location.distance(self.actors["car"].get_location()) < 40:
                continue
            car = self.world.try_spawn_actor(self.library.find(rng.choice(choices)), tr)
            if car is not None:
                self.traffic.append(car)
                car.set_autopilot(True, port)
            if len(self.traffic) == self.cfg["vehicles"]:
                return
        raise RuntimeError("背景车出生位不足")

    def setup(self, first, port):
        api = self.api
        self.world.set_pedestrians_seed(self.cfg["seed"])
        pose = self.rig(first)
        self.world.get_spectator().set_transform(pose)
        self.spawn("case", "static.prop.travelcase", api.Transform(api.Location(-74, 4.55, 1.43),
                                                                   api.Rotation(yaw=158)))
        self.spawn("cone", "static.prop.trafficcone01", api.Transform(api.Location(-83.5, 10.25, 0.22)))
        for k in ("case", "cone"):
            self.actors[k].set_simulate_physics(True)
        car = self.spawn("car", "vehicle.tesla.model3", api.Transform(api.Location(-77, 10.25, 0.35),
                                                                      api.Rotation(yaw=180)))
        car.apply_control(api.VehicleControl(brake=1))
        self.start_traffic(port)
        for vehicle in [car, *self.traffic]:
            sensor = self.world.spawn_actor(self.library.find("sensor.other.collision"),
                                            api.Transform(), attach_to=vehicle)
            self.detectors.append(sensor)
            sensor.listen(self._contact)
        self.population.setup()
        self.attach_sensors(pose, motion_blur_intensity=0)
        count = self.cfg["settle_frames"]
        for i in range(count):
            if i % 4 == 0:
                self.population.make_room((i - count) / self.cfg["fps"], first, first)
            self.tick()

    def _contact(self, event):
        impulse = event.normal_impulse
        self.contacts.append(dict(frame=event.frame, timestamp=event.timestamp, vehicle=event.actor.id,
                                  other=event.other_actor.type_id, other_id=event.other_actor.id,
                                  impulse=math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)))

    def act_frame(self, t, frame, ahead):
        """执行事件并等待引擎确认，再由上层统一推进时钟。"""
        api = self.api
        cmd = api.command
        pose = self.rig(frame)
        batch = [cmd.ApplyTransform(self.actors["rig"], pose)]
        elapsed = t - self.events["departure"]["after_s"]
        if elapsed >= 0:
            if self.departure is None:
                self.departure = t
            drive = api.VehicleControl(throttle=0.38) if elapsed < 2.65 else api.VehicleControl(brake=1)
            batch.append(cmd.ApplyVehicleControl(self.actors["car"], drive))
        if not self.keep_case and self.removal is None and t >= self.events["absence"]["after_s"]:
            # 本场景只测两次观测间的状态变化，不合成取走动作与行为人。
            if pose.location.distance(self.actors["case"].get_location()) < 30:
                raise ValueError("行李移除时巡逻机位仍在近场")
            batch.append(cmd.DestroyActor(self.actors.pop("case")))
            self.removal = t
        if round(t * self.cfg["fps"]) % 4 == 0:
            self.population.make_room(t, frame, ahead)
        if round(t * self.cfg["fps"]) % self.cfg["fps"] == 0:
            self.population.update(t)
            self.world.get_spectator().set_transform(pose)
            shower = self.events["showers"]
            since = t - shower["after_s"]
            if 0 <= since <= shower["duration_s"]:
                k = min(1.0, since / 20, (shower["duration_s"] - since) / 20)
                self.world.set_weather(api.WeatherParameters(
                    cloudiness=20 + 70 * k, sun_azimuth_angle=300, sun_altitude_angle=45 - 20 * k,
                    precipitation=65 * k, precipitation_deposits=45 * k, wind_intensity=10 + 25 * k,
                    wetness=80 * k, fog_density=2 + 8 * k))
        for response in self.client.apply_batch_sync(batch, False):
            if response.error:
                raise RuntimeError(response.error)

    def close(self):
        for sensor in self.detectors:
            if sensor.is_alive:
                sensor.stop()
                sensor.destroy()
        self.population.close()
        if self.manager:
            # 先取消登记并停掉交通线程，防止后台仍读取已被销毁的车辆。
            for car in self.traffic:
                if car.is_alive:
                    car.set_autopilot(False, self.manager.get_port())
            self.manager.shut_down()
            for car in self.traffic:
                if car.is_alive:
                    car.destroy()
        super().close()
