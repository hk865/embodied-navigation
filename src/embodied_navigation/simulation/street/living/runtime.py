"""原生仿真会话内的私有人群驱动和收据。接口没有发布者，也不接触导航邮箱。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np

from embodied_navigation.common.geometry.rigid import wrap_angle
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root

from .close_steps import observation
from .district import assemble, geometry
from .embodiment import Embodiment, commit_skins
from .evidence import ledger_receipt
from .kinematics import blend
from .motion import Drive, MotionBank, MotionGraph
from .perception import Robot, Visibility
from .retreat import confined_space
from .sync import SyncAudit, milliseconds
from .world import LivingWorld


def _robot(position, wxyz, velocity):
    w, x, y, z = map(float, wxyz)
    yaw = math.atan2(2 * (w*z + x*y), 1. - 2 * (y*y + z*z))
    return Robot(np.asarray(position, float).copy(), np.asarray(velocity, float).copy(), yaw)


def _drive(a, b, fraction, remaining):
    x, y, z = a.position
    u, v, w = b.position
    xyz = x + (u - x) * fraction, y + (v - y) * fraction, z + (w - z) * fraction
    elapsed = max(0., b.elapsed - remaining)
    duration = b.duration
    if a.action == b.action == "chair":
        # 受阻时入座相位可冻结，起身期限也会顺延。按实际经过的动作时间推进，避免子步回跳。
        elapsed = a.elapsed + (b.elapsed - a.elapsed) * fraction
        if b.duration > a.duration:
            duration = a.duration + (b.duration - a.duration) * fraction
    return Drive(xyz, a.yaw + wrap_angle(b.yaw - a.yaw) * fraction, b.speed,
                 a.distance + (b.distance - a.distance) * fraction,
                 b.action, elapsed, duration,
                 a.look + (b.look - a.look) * fraction, a.pitch + (b.pitch - a.pitch) * fraction,
                 b.overlay, b.turn_rate, b.device, b.bench_step)


def interpolate(a, b, steps):
    """批量生成相邻骨架之间每个五毫秒物理步所需的运动学目标。"""
    samples = np.arange(1, steps + 1, dtype=np.float32)[:, None, None] / steps
    out = np.empty((steps, len(a), 7), dtype=np.float32)
    out[..., :3] = a[:, :3] + (b[:, :3] - a[:, :3]) * samples
    out[..., 3:] = blend(a[:, 3:], b[:, 3:], samples)
    return out


def decide_drives(world, graph, now, robot, prior, frame, vis):
    """原生会话与离线复算共用同一感知边界和动作入口。仿真坐标只进入居民感官。"""
    matrices, rig = frame.matrices, graph.rig
    vis.update(matrices[:, rig.part_ids])
    velocities = [p.velocity for p in world.people]
    drive = world.decide(now, robot, matrices[:, rig.head, :3, 3], frame.gaze,
                         matrices[:, rig.hip, :3, 3], vis.clear, vis.adjacent, trace=vis.trace,
                         lifted_bags=world.activities.lifted_bags(frame.palms, graph.bank))
    graph.personal = observation(prior, world.observed, velocities)
    graph.observation_s = now
    for i, (before, after) in enumerate(zip(prior, drive)):
        if before.action != after.action and after.action in ("left", "right", "back"):
            neighbors = (prior[j].position[:2] for j in world.observed[i].neighbors)
            confined = confined_space(world.net, before.position[:2], graph.retreat_reach(i), neighbors)
            graph.plan_foot(i, before, velocities[i], after, world.intents[i], world.observed[i],
                            world.dt, world.cfg["reflex"]["speed_mps"], confined=confined)
    return drive


def _surface(stage, path, *, sparse=False):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    root = stage.GetPrimAtPath(path)
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    points = []
    for mesh in Usd.PrimRange(root):
        if mesh.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(mesh).ComputeVisibility() != "invisible":
            local = np.array(cache.GetLocalToWorldTransform(mesh) * inverse)
            obj = UsdGeom.Mesh(mesh)
            xyz = np.asarray(obj.GetPointsAttr().Get()) @ local[:3, :3] + local[3, :3]
            points.append(xyz)
            if sparse:
                # 原医用箱正面内部只有少量顶点。按米制真实三角面每平方厘米补一个点，
                # 不向轮廓外填充，不更改深度容差，也不跨相机帧合并证据。
                from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_eval import (
                    sample_mesh_surface_uniform,
                )

                if set(obj.GetFaceVertexCountsAttr().Get()) != {3}:
                    raise ValueError("稀疏道具需要原始三角面")
                indices = np.asarray(obj.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                a, b, c = np.moveaxis(xyz[indices], 1, 0)
                area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
                points.append(sample_mesh_surface_uniform(xyz, indices, int(np.ceil(area / .01**2))))
    return np.vstack(points).astype(np.float32)


class Crowd:
    """先在匿名层挂接角色，再由本次仿真实例独占张量视图，关闭后不保留全局注册。"""

    def __init__(self, scene):
        self.folder = Path(scene).parent
        self.private = self.folder / "private"
        self.plan = load_json(self.private / "plan.json")
        atomic_write_json(self.private / "renderer.json", dict(process_id=os.getpid()))
        config = self.folder / "config"
        for k, digest in self.plan["inputs"].items():
            if sha256_file(config / k) != digest:
                raise ValueError(f"人群冻结配置已改变 {k}")
        self.assets = data_root() / "runtime_assets/street"
        self.spec = load_json(config / "living.json")
        self.layout = load_json(config / self.plan["layout"])
        self.motion = load_json(config / "living_motion.json")
        self.sign = load_json(config / "storefront.json")["sign"]
        self.city = self.plan["stage"] == "urbanverse"
        self.stride = 200 // self.spec["decision_hz"]
        self.lead = self.spec["skin_queue_steps"]
        self.steps = []
        self.frames = []
        self.loop_cost = []
        self.send_cost = []
        self.read_cost = []
        self.clips = []
        self.started = False

    def populate(self, stage):
        if stage.GetRootLayer().customLayerData.get("animationClock") != "living":
            raise ValueError("该舞台未声明在线人物时钟")
        # 匿名层独立采用每秒二十四个时间码。直接把层当编辑目标时不会反向补偿时间缩放。
        stage.GetSessionLayer().timeCodesPerSecond = stage.GetTimeCodesPerSecond()
        self.facts = assemble(stage, self.assets, self.private, self.layout, self.sign, self.city)

    def finish(self, stage):
        self.stage = stage
        obstacles, sight = geometry(stage, self.layout, self.facts, self.city)
        self.world = LivingWorld(self.spec, self.layout, self.motion, self.plan["episode"],
                                 self.plan["population"], self.plan["seed"], obstacles)
        self.facts["walkways"] = self.world.net.measure_connectivity()
        atomic_write_json(self.private / "facts.json", self.facts, ensure_ascii=False)
        people = self.world.people
        models = [p.model for p in people]
        bank = MotionBank(data_root() / self.plan["bank"], models)
        self.world.activities.reach = bank.reach
        self.graph = MotionGraph(bank, models, [p.phase for p in people], self.spec["blend_s"])
        self.rig = bank.rig
        self.drive = self.world.drives()
        self.frame = self.graph.evaluate(0., self.drive)
        self.cast = Embodiment(stage, self.assets, self.world, bank, self.frame)
        self.vis = Visibility(sight, self.cast.centers, self.cast.half)
        self.target = self.cast.initial
        self.people_count = len(people)
        props = [dict(name=k, kind=item.kind, owner=item.owner) for k, item in self.world.items.items()]
        props += [dict(name=f"phone_{i:02d}", kind="phone", owner=i) for i in self.cast.devices]
        props += [dict(name=f"bottle_{i:02d}", kind="bottle", owner=i) for i in self.cast.bottles]
        surfaces = {}
        for i, prop in enumerate(props):
            prop["size_xyz_m"] = self.cast.extents[i]
            surfaces[str(i)] = _surface(stage, self.cast.paths[self.cast.nhulls+i],
                                        sparse=prop["kind"] in ("box", "bottle"))
            prop["surface_samples"] = len(surfaces[str(i)])
        np.savez(self.private / "prop_surfaces.npz", **surfaces)
        self.audit = SyncAudit(self.people_count, len(self.rig.parts), props)
        director = dict(actors=[p.appearance(self.motion["models"]) for p in people], parts=self.rig.parts,
                        props=props, body_paths=self.cast.paths, signs=self.facts["signs"],
                        geometry_sha256=sha256_file(self.private / "facts.json"), fk_max_errors=bank.errors)
        atomic_write_json(self.private / "director.json", director, ensure_ascii=False, indent=2)
        self.contact_file = (self.private / "contacts.jsonl").open("w", encoding="utf-8")
        self.event_file = (self.private / "events.jsonl").open("w", encoding="utf-8")
        self.log_position = 0
        self.contact_rows = 0

    def attach(self, art, root, seconds):
        self.cast.attach()
        self.links = self.cast.sim.create_articulation_view(root)
        self.link_paths = np.asarray(self.links.link_paths[0], str)
        pos, quat = art.get_world_poses()
        self.robot = _robot(pos.numpy()[0], quat.numpy()[0], art.get_velocities()[0].numpy()[0])
        self.now = seconds
        self.start_s = seconds
        # 启动后的第一个不完整决策周期保持出生姿态。
        self.commands = np.repeat(self.target[None], self.stride, axis=0)
        self.index = 0
        self.exposure = self.frame, self.drive
        self.exposed_clips = [key[0] for key in self.graph.tags]
        self.start_wall = time.perf_counter()
        self.started = True

    def on_contact(self, paths, actors, header, data, seconds):
        if self.started:
            points = data[header.contact_data_offset:header.contact_data_offset + header.num_contact_data]
            row = dict(sim_time_s=seconds, paths=paths, actors=actors, contacts=len(points),
                       max_impulse=max(float(np.linalg.norm(p.impulse)) for p in points))
            self.contact_file.write(json.dumps(row, separators=(",", ":")) + "\n")
            self.contact_rows += 1

    def _flush(self):
        if len(self.world.log) > self.log_position:
            for row in self.world.log[self.log_position:]:
                self.event_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            self.log_position = len(self.world.log)
            self.event_file.flush()

    def _plan(self):
        start = time.perf_counter()
        drive = decide_drives(self.world, self.graph, self.now, self.robot, self.drive, self.frame, self.vis)
        self._flush()
        # 根据实测队列选择决策时刻。锁存下一周期的末姿态，存档时仍取同一物理步的真实姿态。
        queue = []
        exposure = self.stride - self.lead
        last = 0
        for end in sorted({exposure, *range(5, self.stride + 1, 5)}):
            fraction = end / self.stride
            sub = [_drive(a, b, fraction, (self.stride-end)/200.) for a, b in zip(self.drive, drive)]
            self.frame = self.graph.evaluate(self.now + end / 200., sub)
            if end == exposure:
                self.exposure = self.frame, sub
                self.exposed_clips = [key[0] for key in self.graph.tags]
            targets = self.cast.transforms(self.frame, sub, self.now + end / 200.)
            queue.append(interpolate(self.target, targets, end - last))
            last = end
            self.target = targets
        self.commands = np.concatenate(queue)
        self.drive = drive
        # 原生渲染前一步锁存动画时间，关节样本由刚完成的感知决策计算。
        sample = round(self.now * 200) + exposure - 1
        from pxr import Usd

        # 出生姿态位于匿名会话层。写回较弱的根层会被出生姿态完全盖住。
        # 原生父变换本帧生效，蒙皮形变晚一轮。两者取自同一决策区间，分别锁存。
        roots = self.exposure[0].t[:, 0]
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            commit_skins(self.cast.skins, self.frame, time_code=sample, displacement=roots)
        self.audit.resolve(self.cast.skins, self.frame, roots, sample)
        self.loop_cost.append(time.perf_counter() - start)

    def before(self, i):
        if round(self.now * 200) % self.stride == self.lead:
            self._plan()
            self.index = 0
        start = time.perf_counter()
        self.pending = self.commands[self.index]
        self.index += 1
        self.cast.send(self.pending)
        self.send_cost.append(time.perf_counter() - start)

    def after(self, i, measurement):
        start = time.perf_counter()
        self.now = float(measurement.actual_time)
        pos, quat = measurement.pos, measurement.quat
        values = self.cast.measured()
        if self.cast.released:
            self.world.time = self.now
            self.world.activities.landed(values[self.cast.box_index, :3], self.now)
        n = self.cast.nhulls
        bodies = values[:n].reshape(self.people_count, -1, 7)
        props = values[n:]
        self.audit.compare(self.pending, values, self.cast.box_index if self.cast.released else None)
        robot_pose = np.array([*pos, *quat[1:], quat[0]], np.float32)
        self.steps.append((self.now, bodies, props, robot_pose))
        completed = round(self.now * 200)
        if completed % self.stride == self.lead:
            self.robot = _robot(pos, quat, measurement.v.numpy()[0])
        if completed % 20 == 0:
            labels = [p.label for p in self.world.people]
            links = self.links.get_link_transforms()[0].copy()
            frame, drives = self.exposure
            self.clips.append(self.exposed_clips)
            self.frames.append((*self.steps[-1], [d.position for d in drives], labels,
                                frame.t, frame.q.astype(np.float32), links))
        self.read_cost.append(time.perf_counter() - start)

    def freeze(self):
        """停止物理计时和事件追加。让传感器先排空，避免大场次堆叠数组阻塞末次曝光。"""
        self.started = False
        self.wall = time.perf_counter() - self.start_wall
        self._flush()
        self.contact_file.close()
        self.event_file.close()
        self.ledgers = ledger_receipt(self.private, (self.contact_rows, self.log_position))

    def close(self):
        start = time.perf_counter()
        fields = ("times", "bodies", "props", "robot")
        np.savez(self.private / "motion_samples.npz", **dict(zip(fields, zip(*self.steps))))
        keys = fields + ("root", "labels", "joints_t", "joints_q", "links")
        np.savez(self.private / "frames.npz", **dict(zip(keys, zip(*self.frames))), link_paths=self.link_paths,
                 clips=self.clips)
        sync = self.audit.result()
        atomic_write_json(self.private / "sync.json", sync, ensure_ascii=False, indent=2, allow_nan=False)
        wall = self.wall
        costs = dict(plan=milliseconds(self.loop_cost), before_without_plan=milliseconds(self.send_cost),
                     after=milliseconds(self.read_cost))
        sense = self.world.senses
        result = dict(start_s=self.start_s, end_s=self.now, wall_s=wall, physical_steps=len(self.steps),
                      decision_steps=len(self.loop_cost), frames=len(self.frames), population=self.people_count,
                      decision_hz=self.spec["decision_hz"], skin_queue_steps=self.lead, physics_hz=200,
                      process_id=os.getpid(), ledgers=self.ledgers, costs_ms=costs, close_io_s=time.perf_counter() - start,
                      max_target_error_m=sync["max_target_error_m"],
                      max_quat_one_minus_abs_dot=sync["max_quat_one_minus_abs_dot"],
                      motion_ms_p50_p95=[costs["plan"]["p50"], costs["plan"]["p95"]],
                      rtf=(self.now-self.start_s)/wall, skin_frames_per_wall_s=len(self.frames)/wall,
                      in_cone=sense.cone_ticks.tolist(), occluded=sense.blocks.tolist(),
                      acquisitions=sense.acquisitions.tolist(), near=sense.near_ticks.tolist(),
                      local_footing=sense.footing_ticks.tolist(),
                      gates=sorted(self.world.activities.gates), actions=self.world.counters,
                      reroutes=self.world.reroutes, travel_m=self.world.activities.travel)
        atomic_write_json(self.private / "episode.json", result, ensure_ascii=False, indent=2, allow_nan=False)
