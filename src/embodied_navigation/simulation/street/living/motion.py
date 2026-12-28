"""在线动作图。仅加载重定向片段，不读角色未来路线或事先烘焙的世界时间轴。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import load_json, sha256_file
from .bench_step import plant
from .footing import can_adjust, plan_foot
from .close_steps import contract, shoe_vertices
from .handset import HandsetGrip, reading_pose, viewing_angle
from .kinematics import Rig, blend, heading, rotate_xy, spin, transform_array
from .laces import lace_clip
from .retreat import GuardedRetreat
from .seating import chair_clip, seat_height


@dataclass(frozen=True)
class Drive:
    position: tuple
    yaw: float
    speed: float = 0.
    distance: float = 0.
    action: str = "move"
    elapsed: float = 0.
    duration: float = 0.
    look: float = 0.
    pitch: float = 0.
    overlay: str = ""
    turn_rate: float = 0.
    device: bool = False
    bench_step: bool = False


@dataclass
class Frame:
    t: np.ndarray
    q: np.ndarray
    matrices: np.ndarray
    hulls: np.ndarray
    palms: np.ndarray
    gaze: np.ndarray


# 循环段裁在真实脚峰之间。非循环段第三列是源角色朝向，单位为度。
GAITS = {"walk": (0, 80), "slow": (32, 121), "brisk": (51, 126), "run": (56, 102), "carry": (37, 105)}
# 各片段包含两个完整跨步周期。以下是在裁剪片段内量出的首次左足前伸峰值帧。
LEFT_PEAK = {"walk": 27, "slow": 11, "brisk": 38, "run": 8, "carry": 8}
CLIPS = {
    "idle": (0, 131, -87), "wave": (0, 95, -90), "watch": (0, 560, -90), "look": (0, 120, -90),
    "tired": (0, 345, -90), "lift": (270, 510, -161), "grip": (42, 120, 1),
    "bend": (13, 77, -123), "chair": (81, 355, 90), "kneel": (113, 423, 90),
    "fall": (55, 245, -90), "left": (76, 110, -90), "right": (74, 108, -90),
    "back": (96, 129, -96), "turn_left": (276, 320, 108), "turn_right": (195, 240, -163),
    "phone": (36, 49, -43),
    "portrait": (112, 134, -43), "retrieve": (650, 725, -43),
    "lean": (0, 66, -90), "point": (0, 99, -93), "signal": (0, 95, 94),
}
RETRIEVE_FRAME = 41
RETRIEVE_S = 1.35


def _track(source, tag):
    name = {"chair": "sit", "turn_left": "turn", "turn_right": "turn"}.get(tag, tag)
    gait = tag in GAITS
    start, end = GAITS[tag] if gait else CLIPS[tag][:2]
    t = source["t_" + name][start:end + 1].copy()
    q = source["q_" + name][start:end + 1].copy()
    xy = t[:, 0, :2]
    delta = xy[-1] - xy[0]
    distance = float(np.linalg.norm(delta))
    angle = -heading(delta) if gait else np.deg2rad(-CLIPS[tag][2])
    if tag.startswith("turn_"):
        # 行进方向由外部转向给出。保留脚步、身体扭转和摇摆，去掉片段固有的第二次转向。
        angle = -(np.unwrap(2 * np.arctan2(q[:, 0, 2], q[:, 0, 3])) - np.pi / 2)
    q[:, 0] = spin(q[:, 0], angle)
    xy -= xy[0].copy()
    if gait:
        xy -= np.linspace([0., 0.], delta, len(t))
    if tag in ("fall", "left", "right", "back", "kneel"):
        # 失衡与侧闪的根轨迹由场景内的局部避碰器落实。
        xy[:] = 0.
    xy[:] = rotate_xy(xy, angle)
    if tag == "chair":
        t, q = chair_clip(t, q)
    if gait:
        # 动捕裁出的相邻周期仍有小幅相位差。只校正末端，不压平整步。
        w = np.linspace(0., 1., 5, dtype=np.float32)[:, None, None]
        t[-5:] += w * (t[:1] - t[-1:])
        q[-5:] = blend(q[-5:], np.broadcast_to(q[0], q[-5:].shape), w)
    return t.astype(np.float32), q.astype(np.float32), distance


class MotionBank:
    def __init__(self, directory: Path, models, *, geometry_only=False):
        receipt = load_json(directory / "manifest.json")
        if receipt["status"] != "verified" or receipt["kit_exit"] != 0:
            raise ValueError("动作表未完成核验")
        self.models = list(dict.fromkeys(models))
        self.errors = {}
        translations, rotations = [], []
        self.ranges = {}
        self.surfaces = {}
        self.geometry = {}
        self.skeletons = {}
        for i, name in enumerate(self.models):
            path = directory / "private" / (name + ".npz")
            if sha256_file(path) != receipt["models"][name]:
                raise ValueError("角色动作表已变化")
            with np.load(path, allow_pickle=False) as source:
                if i == 0:
                    self.rig = Rig(source)
                self.errors[name] = self.rig.validate(source)
                self.skeletons[name] = str(source["skeleton"])
                self.surfaces[name] = {p: source["surface_" + p] for p in self.rig.parts}
                self.geometry[name] = {p: (source["vertices_" + p], source["faces_" + p])
                                       for p in self.rig.parts}
                if geometry_only:
                    # 旧场复播用封存关节，不依赖后来新增的动作片段。
                    continue
                part_t, part_q, start = [], [], 0
                for tag in (*GAITS, *CLIPS):
                    t, q, stride = _track(source, tag)
                    if tag == "chair":
                        seat_height(self.rig, t, q, self.geometry[name]["Hip"][0])
                    if tag == "idle":
                        idle_t, idle_q = t, q
                    if tag in ("phone", "portrait"):
                        viewing_angle(self.rig, q, tag)
                    if tag == "look":
                        # 张望片段只给头颈有效运动，其他关节为展开的绑定姿态。
                        # 保留待机的躯干、双臂和双足，将张望的局部旋转叠到头颈子树。
                        ids = np.arange(len(t)) % len(idle_t)
                        rest_t, rest_q = idle_t[ids], idle_q[ids]
                        neck = [i for i, path_ in enumerate(self.rig.joints) if "/NeckTwist01" in path_]
                        rest_q[:, neck] = q[:, neck]
                        t, q = rest_t, rest_q
                    part_t.append(t)
                    part_q.append(q)
                    self.ranges[name, tag] = (start, len(t) - 1, stride)
                    start += len(t)
                    if tag == "bend":
                        shoe_t, shoe_q = lace_clip(self.rig, t, q)
                        self.ranges[name, "laces"] = (start, len(shoe_t) - 1, 0.)
                        part_t.append(shoe_t)
                        part_q.append(shoe_q)
                        start += len(shoe_t)
                translations.append(np.concatenate(part_t))
                rotations.append(np.concatenate(part_q))
        if geometry_only:
            return
        self.t = np.stack(translations)
        self.q = np.stack(rotations)
        index = self.ranges[self.models[0], "phone"][0] + 4
        self.handset = HandsetGrip(self.rig, self.t[:, index], self.q[:, index])
        for i, name in enumerate(self.models):
            start, length, _ = self.ranges[name, "walk"]
            samples = slice(start, start + length, 4)
            walk = self.rig.world(self.t[i, samples], self.q[i, samples])
            start, length, _ = self.ranges[name, "phone"]
            keys = slice(start, start + length + 1)
            reading_pose(self.rig, walk, self.t[i, keys], self.q[i, keys], self.handset.offset[i])
        # 双手触物帧按具体骨架求工作距离，衣着和身高变化时不共用一套腕部外参。
        contact = self.ranges[self.models[0], "grip"]
        mid = contact[0] + contact[1] // 2
        pose = self.rig.world(self.t[:, mid], self.q[:, mid])
        palms = pose[:, :, :3, 3][:, self.rig.hands].mean(axis=1)
        self.reach = dict(zip(self.models, palms[:, :2]))
        self.grip_height = dict(zip(self.models, palms[:, 2]))
        hand_at_floor = self.ranges[self.models[0], "retrieve"][0] + RETRIEVE_FRAME
        pose = self.rig.world(self.t[:, hand_at_floor], self.q[:, hand_at_floor])
        self.bottle_reach = dict(zip(self.models, pose[:, self.rig.hands[0], :3, 3]))

    def sample(self, model_indices, frames):
        i = np.floor(frames).astype(int)
        j = np.minimum(i + 1, self.t.shape[1] - 1)
        w = (frames - i).astype(np.float32)[:, None, None]
        t0 = self.t[model_indices, i]
        return t0 + w * (self.t[model_indices, j] - t0), blend(
            self.q[model_indices, i], self.q[model_indices, j], w)


def _hold(t, total, first, last, end, previous=None):
    """留出下蹲和起身的原始时长，按状态机本轮等待时长缩放中间段。"""
    a, b = first / 30, max(first / 30 + 0.05, total - (end - last) / 30)
    if previous is not None:
        then, frame = previous
        if first <= frame < last and then <= t < b:
            # 施救会缩短倒地期限。只改变剩下的微动速度，保留刚刚实采的躯干和四肢姿态。
            return frame + (last - frame) * ((t - then) / (b - then))
    return float(np.interp(t, (0, a, b, b + (end - last) / 30), (0, first, last, end)))


def choose_clip(d, old=None):
    if d.action != "move":
        return d.action
    if d.speed < 0.085:
        if abs(d.turn_rate) > 0.52:
            return "turn_left" if d.turn_rate > 0 else "turn_right"
        return "idle"
    # 在相邻步态间留出滞回，防止速度在分界线两侧抖动时不断从混合起点重启。
    if old == "slow" and d.speed < .94:
        return old
    if old == "walk" and .76 <= d.speed < 1.39:
        return old
    if old == "brisk" and 1.19 <= d.speed < 1.95:
        return old
    if old == "run" and d.speed >= 1.73:
        return old
    if d.speed < 0.85:
        return "slow"
    if d.speed < 1.29:
        return "walk"
    return "brisk" if d.speed < 1.84 else "run"


def transfer_phase(old, new, distance, phase, old_range, new_range):
    """以同一个左脚触地周期换算偏移，不能用两套步长分别对累计里程取模。"""
    _, n, stride = old_range
    _, m, next_stride = new_range
    cycle = distance / stride + phase - LEFT_PEAK[old] / n
    return (cycle + LEFT_PEAK[new] / m - distance / next_stride) % 1.


def key_frame(tag, d, offset, length, stride, phase, *, previous=None):
    t = d.elapsed
    if tag in GAITS:
        return offset + (d.distance / stride + phase) % 1 * length
    if tag in ("bend", "kneel", "chair", "laces"):
        held = {"bend": (26, 35), "kneel": (39, 246), "chair": (41, 196), "laces": (26, 116)}[tag]
        frame = _hold(t, d.duration, *held, length)
    elif tag == "grip":
        frame = length * min(1., t / d.duration)
    elif tag == "retrieve":
        frame = np.interp(t, (0., RETRIEVE_S, d.duration), (0, RETRIEVE_FRAME, length))
    elif tag == "fall":
        frame = _hold(t, d.duration, 44, 72, length, previous)
    elif tag in ("left", "right", "back"):
        frame = length * min(1., t / max(d.duration, .5))
    elif tag in ("idle", "lift", "tired", "phone", "portrait", "lean", "watch", "look"):
        rate = 6 if tag in ("phone", "portrait") else 30
        frame = length - abs((t * rate + phase * length) % (2 * length) - length)
    elif tag.startswith("turn_"):
        frame = (t * 30) % length
    else:
        frame = t * 30 % length
    return offset + min(length, max(0., frame))


class MotionGraph:
    """多人共享动作表。切换时冻结上次已混合的局部姿态，允许反射层在过渡中打断。"""

    def __init__(self, bank, models, phases, transition_s=0.22):
        self.bank = bank
        self.models = models
        self.ids = np.array([bank.models.index(name) for name in models])
        self.phases = phases
        self.gait_phase = list(phases)
        self.crossfade = {}
        self.fall_frames = {}
        self.planted = {}
        self.retreats = {}
        self.tags = [(None, False, "")] * len(models)
        self.start = np.zeros(len(models))
        self.elapsed = [0.] * len(models)
        self.chair_duration = [0.] * len(models)
        self.duration = transition_s
        self.previous = None
        self.personal = None
        self.foot_support = {}
        self.limb_offset = np.zeros((len(models), 4, 2))
        self.soles = None
        self.tick_s = 0.
        self.observation_s = 0.
        self.rig = bank.rig

    def retreat_reach(self, i):
        """用本人骨架从髋部到踝部的实际长度判断近障是否限制手脚外摆。"""
        leg = [self.rig.names.index(f"L_{name}") for name in ("Calf", "Foot")]
        return float(np.linalg.norm(self.previous[0][i, leg], axis=-1).sum())

    def plan_foot(self, i, before, velocity, after, intent, seen, dt, approaching_mps, *, confined=False):
        if confined and can_adjust(after, seen):
            self.retreats[i] = after.action, GuardedRetreat(self.bank, self.models[i], before, self.previous[1][i])
            return
        step = plan_foot(self.bank, self.models[i], before, velocity, after, intent, seen,
                         dt, self.duration, approaching_mps)
        if step is not None:
            self.planted[i] = after.action, step

    def _arm(self, tag):
        arm = self.rig.arms["L"]
        return arm if tag in ("phone", "portrait") else arm + self.rig.arms["R"]

    def evaluate(self, seconds, drives):
        frames, keys, overlays, samples = [], [], [], []
        for i, (model, d) in enumerate(zip(self.models, drives)):
            old = self.tags[i][0]
            tag = choose_clip(d, old)
            if tag == "carry" and d.speed < .085:
                tag = "lift"
            reverse = tag == "place"
            if reverse:
                tag = "grip"
            info = self.bank.ranges[model, tag]
            if tag != old:
                self.crossfade.pop(i, None)
                if tag in GAITS and old in GAITS:
                    previous = self.bank.ranges[model, old]
                    residual = None
                    if seconds - self.start[i] < self.duration:
                        # 上次变速还未混合完，保留上一姿态相对源片的偏差，不能瞬间跳回干净源片。
                        shift = self.previous[0][i] - self.samples[0][i]
                        spin_delta = (Rotation.from_quat(self.previous[1][i])
                                      * Rotation.from_quat(self.samples[1][i]).inv())
                        residual = shift, spin_delta
                    self.crossfade[i] = old, previous, self.gait_phase[i], residual
                    self.gait_phase[i] = transfer_phase(old, tag, d.distance, self.gait_phase[i], previous, info)
            phase = self.gait_phase[i] if tag in GAITS else self.phases[i]
            if tag == "fall":
                frame = key_frame(tag, d, *info, phase, previous=self.fall_frames.get(i))
                self.fall_frames[i] = d.elapsed, frame - info[0]
            else:
                frame = key_frame(tag, d, *info, phase)
                if old == "fall":
                    self.fall_frames.pop(i)
            frames.append(2 * info[0] + info[1] - frame if reverse else frame)
            keys.append((tag, reverse, d.overlay))
            if d.overlay:
                overlays.append(i)
                samples.append(key_frame(d.overlay, d, *self.bank.ranges[model, d.overlay], self.phases[i]))
        t, q = self.bank.sample(self.ids, np.array(frames))
        for i, (action, retreat) in list(self.retreats.items()):
            if drives[i].action != action or drives[i].overlay:
                del self.retreats[i]
            else:
                retreat.apply(self.bank, t[i], q[i], drives[i])
        if overlays:
            # 手部特写也按相同的浮点帧插值，避免握持道具每隔几步跳动一次。
            ot, oq = self.bank.sample(self.ids[overlays], np.asarray(samples))
            for j, i in enumerate(overlays):
                arm = self._arm(drives[i].overlay)
                q[i, arm], t[i, arm] = oq[j, arm], ot[j, arm]
            # 蹲姿拍摄时躯干已经向前屈曲，肩带转回拍摄朝向，避免把相机对准地面。
            crouch = [j for j, i in enumerate(overlays) if drives[i].overlay == "portrait" and drives[i].action == "bend"]
            if crouch:
                rows = [overlays[j] for j in crouch]
                joint = self.rig.arms["L"][0]
                local = self.rig.parent_orientation(q[rows], joint)
                target = self.rig.parent_orientation(oq[crouch], joint) * Rotation.from_quat(oq[crouch, joint])
                q[rows, joint] = (local.inv() * Rotation.from_euler("y", .31) * target).as_quat()
        devices = [i for i, d in enumerate(drives) if d.device]
        if devices:
            grip = self.bank.handset
            q[np.ix_(devices, grip.indices)] = grip.fingers[self.ids[devices]]
        if self.previous is None:
            self.origins = t.copy(), q.copy()
            self.samples = self.origins
            self.start.fill(seconds - self.duration)
        else:
            for i, (key, old) in enumerate(zip(keys, self.tags)):
                # 同一片段可被两段日程接力复用，动作时钟归零时也要从上一姿态混合。
                # 跨步由里程驱动。反放、循环及停帧均不按采样帧序号判断。
                restarted = key[0] not in GAITS and drives[i].elapsed + 1.e-8 < self.elapsed[i]
                # 长休中突然决定离开时，坐姿微动的采样相位会前跳。和其他状态切换一样连续混合。
                if key[0] == "chair" and old[0] == "chair":
                    restarted |= drives[i].duration + 1.e-8 < self.chair_duration[i]
                # 原地转身动捕首尾脚位不同，反复转身接缝按本人的混合时长衔接。
                if key[0].startswith("turn_"):
                    n = self.bank.ranges[self.models[i], key[0]][1]
                    restarted |= int(30 * drives[i].elapsed / n) != int(30 * self.elapsed[i] / n)
                if key != old or restarted:
                    self.start[i] = seconds
                    self.origins[0][i] = self.previous[0][i]
                    self.origins[1][i] = self.previous[1][i]
                    if drives[i].action not in ("move", "chair") and i in self.foot_support:
                        # 拾物或受惊抢占时从刚刚落地的腿姿开始过渡，停止原来的足底约束。
                        support = self.foot_support.pop(i)
                        self.origins[1][i, support.links] = support.pose
            x = np.minimum(1., (seconds - self.start) / self.duration).astype(np.float32)[:, None, None]
            self.samples = t, q
            if self.crossfade:
                # 两个步态同时按当前里程推进。把旧步态冻在原地会让支撑足跟着机体向前滑。
                old_frames = {}
                for i, (tag, info, phase, _) in list(self.crossfade.items()):
                    if x[i, 0, 0] >= 1.:
                        del self.crossfade[i]
                    else:
                        old_frames[i] = key_frame(tag, drives[i], *info, phase)
                if old_frames:
                    rows = list(old_frames)
                    a, b = self.bank.sample(self.ids[rows], np.array(list(old_frames.values())))
                    for j, i in enumerate(rows):
                        residual = self.crossfade[i][3]
                        if residual is not None:
                            shift, spin_delta = residual
                            a[j] += shift
                            b[j] = (spin_delta * Rotation.from_quat(b[j])).as_quat()
                        if drives[i].overlay and drives[i].overlay == self.tags[i][2]:
                            arm = self._arm(drives[i].overlay)
                            a[j, arm], b[j, arm] = t[i, arm], q[i, arm]
                    self.origins[0][rows], self.origins[1][rows] = a, b
            w = x * x * (3. - 2. * x)
            t = self.origins[0] * (1 - w) + t * w
            q = blend(self.origins[1], q, w)
        for i, (action, step) in list(self.planted.items()):
            if drives[i].action != action:
                del self.planted[i]
            elif seconds - self.start[i] + 1.e-9 >= self.duration:
                step.apply(self.rig, t[i], q[i], drives[i], self.duration)
        self.tags = keys
        self.elapsed = [d.elapsed for d in drives]
        self.chair_duration = [d.duration for d in drives]
        self.previous = t.copy(), q.copy()
        yaw = np.array([d.yaw for d in drives])
        base = np.asarray([d.position for d in drives])
        t[:, 0, :2] = rotate_xy(t[:, 0, :2], yaw)
        t[:, 0] += base
        q[:, 0] = spin(q[:, 0], yaw)
        self.rig.direct_gaze(t, q, np.array([d.look for d in drives]), np.array([d.pitch for d in drives]))
        world = self.rig.world(t, q)
        planting = bool(self.foot_support) or any(d.bench_step for d in drives)
        if (self.personal is not None or planting) and self.soles is None:
            self.soles = shoe_vertices(self.bank, self.models)
        contract(self.rig, t, q, world, drives, self.personal, seconds-self.observation_s,
                 self.limb_offset, seconds-self.tick_s, self.soles)
        if planting:
            plant(self.foot_support, self.rig, t, q, world, drives, self.soles, seconds-self.tick_s, self.limb_offset)
        self.tick_s = seconds
        hands = world[:, :, :3, 3][:, self.rig.hands]
        gaze = world[:, self.rig.head, :3, 2]
        return Frame(t, q, world, transform_array(world[:, self.rig.part_ids]), hands, gaze)
