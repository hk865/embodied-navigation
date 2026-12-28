"""受惊侧闪的落脚保护。只允许触发本次反射的本人观测，后续只用本人动捕姿态。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.planning.exploration.visual_map_overlay import GO2_LENGTH_M, GO2_WIDTH_M
from .kinematics import rotate_xy, spin
from .laces import elbow_point, swing
from .steering import EVASIVE_ACCELERATION, RESPONSE_S, clamp_speed, normalize


PARTS = ("L_Hand", "R_Hand", "L_Foot", "R_Foot", "L_Calf", "R_Calf")


def _approach(position, velocity, goal, pace, dt, times):
    """以本人已选退避目标和限加速度估算短时位置，不读取未来的根轨迹或其他行人。"""
    path = [np.asarray(position[:2])]
    while (len(path) - 1) * dt < times[-1]:
        desired = clamp_speed((goal - path[-1]) / RESPONSE_S, pace)
        velocity = velocity + clamp_speed(desired - velocity, EVASIVE_ACCELERATION * dt)
        path.append(path[-1] + velocity * dt)
    return np.column_stack([np.interp(times, np.arange(len(path))*dt, values) for values in np.array(path).T])


def _risk(bank, model, matrices, dog, times):
    """六个远端凸包在已见机体坐标系的分离间隙下界。手更危险时不以收脚替代整身闪避。"""
    center = dog.xyz + times[:, None] * np.r_[dog.velocity[:2], 0.]
    axis = Rotation.from_euler("z", dog.yaw).as_matrix()
    limits = np.array([GO2_LENGTH_M/2, GO2_WIDTH_M/2, .32])
    gaps = []
    for part in PARTS:
        pose = matrices[:, bank.rig.names.index(part)]
        points = bank.geometry[model][part][0]
        cloud = points @ pose[:, :3, :3].swapaxes(1, 2) + (pose[:, :3, 3]-center)[:, None, :]
        local = cloud @ axis
        gap = np.maximum(local.min(1), -local.max(1)) - limits
        gaps.append(np.linalg.norm(np.maximum(0., gap), axis=1) + np.minimum(0., gap.max(1)))
    nearest = np.min(gaps, axis=1)
    k = int(np.argmin(nearest))
    return PARTS[k], float(nearest[k])


def _ease(x):
    w = min(1., max(0., x))
    return w*w*(3.-2.*w)


@dataclass
class PlantedFoot:
    joints: tuple
    direction: np.ndarray
    start_s: float | None = None
    anchor: float = 0.
    peak_m: float = 0.

    def apply(self, rig, t, q, drive, blend_s):
        """仅抵消落脚后滑向来者的位移。腿长、踝姿、脚底高度与上半身动作保持不变。"""
        world = rig.world(t[None], q[None])
        h, k, f = self.joints
        hip, knee, foot = (world[:, j, :3, 3] for j in self.joints)
        axis = rotate_xy(self.direction, -drive.yaw)
        current = float(foot[0, :2] @ axis + drive.position[:2] @ self.direction)
        if self.start_s is None:
            self.start_s = drive.elapsed
            self.anchor = current
            return
        reach = np.linalg.norm(knee-hip) + np.linalg.norm(foot-knee)
        self.peak_m = min(.25*reach, max(self.peak_m, self.anchor-current))
        # 在混合结束后平滑进入。后半步解除约束，落脚不跨过本侧髋关节的投影。
        weight = _ease((drive.elapsed-self.start_s) / (.5*blend_s)) * _ease((drive.duration-drive.elapsed)/.36)
        width = min(self.peak_m*weight, float((hip[0, :2]-foot[0, :2]) @ axis))
        if width <= 1.e-6:
            return
        target = foot.copy()
        target[0, :2] += width * axis
        # 膝弯方向随髋踝轴平行输运，避免伸直附近膝盖发生不自然的左右摆动。
        pole = swing(foot-hip, target-hip).apply(knee-hip)
        bend, end = elbow_point(hip, knee, foot, target, pole)
        if np.linalg.norm(end-target) > 1.e-5:
            return
        parent, thigh, calf, ankle = Rotation.from_matrix(world[0, [rig.parents[h], h, k, f], :3, :3])
        a = swing(knee-hip, bend-hip) * thigh
        b = swing(foot-knee, end-bend) * calf
        q[h], q[k], q[f] = (parent.inv()*a).as_quat()[0], (a.inv()*b).as_quat()[0], (b.inv()*ankle).as_quat()[0]


def can_adjust(drive, seen):
    """同一次受惊感知才允许改变动作，持物时必须保留原动作覆盖。"""
    return (seen.startled and seen.dog is not None and seen.channel in ("central", "peripheral", "pressure")
            and not drive.overlay)


def plan_foot(bank, model, previous, velocity, drive, intent, seen, dt, blend_s, approaching_mps):
    """只在第一次受惊时规划。仅听见声音、脚边障碍和后续失联都不能产生新的目标。"""
    if not can_adjust(drive, seen):
        return None
    dog = seen.dog
    radial = normalize(np.asarray(previous.position[:2])-dog.xyz[:2])
    approach = dog.velocity[:2]
    if float(approach @ radial) <= approaching_mps:
        # 本人也可能快步撞向站定的机器狗。相对速度只取触发本次惊扰的同一次感知。
        approach = approach - velocity
        if not math.isfinite(seen.ttc) or float(approach @ radial) <= 0.:
            return None
    # 只预测混合后到一个速度响应周期之间的间隙，采样步长与运动学目标一致。
    times = .025 * np.arange(math.ceil(blend_s/.025), math.floor(RESPONSE_S/.025)+1)
    origin, n, _ = bank.ranges[model, drive.action]
    indices = np.full(len(times), bank.models.index(model))
    t, q = bank.sample(indices, origin + n*times/drive.duration)
    t[:, 0, :2] += _approach(previous.position, velocity, intent.goal, intent.pace, dt, times)
    t[:, 0, 2] += previous.position[2]
    q[:, 0] = spin(q[:, 0], previous.yaw)
    part, gap = _risk(bank, model, bank.rig.world(t, q), dog, times)
    if part.endswith("Hand") or gap >= GO2_WIDTH_M/4:
        return None
    chain = tuple(bank.rig.names.index(part[0]+"_"+name) for name in ("Thigh", "Calf", "Foot"))
    return PlantedFoot(chain, normalize(approach))
