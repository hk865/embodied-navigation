"""只读核对每人的会话层骨架、十六段刚体与每个仍受运动学约束的道具。"""

import numpy as np


def milliseconds(samples):
    elapsed = np.asarray(samples) * 1.e3
    return dict(samples=len(elapsed), p50=float(np.median(elapsed)), p95=float(np.percentile(elapsed, 95)),
                sum=float(np.sum(elapsed)))


class SyncAudit:
    """按对象存储累计最大值，区分提交成功、物理跟随和渲染后表面核验。"""

    def __init__(self, count, segments, props):
        self.rows = count * segments
        self.actor_count = count
        self.prop_names = [prop["name"] for prop in props]
        self.skin_ticks = 0
        self.skin = np.zeros((count, 2), float)
        self.kinematic_ticks = np.zeros(self.rows + len(props), np.int64)
        self.position = np.zeros_like(self.kinematic_ticks, float)
        self.rotation = np.zeros_like(self.kinematic_ticks, float)

    def resolve(self, attrs, frame, roots, tick):
        """逐项回读组合结果。局部旋转只验实际写入的向量在前编码，不能替代相机证据。"""
        local = np.empty_like(frame.t, np.float32)
        rotations = np.empty_like(frame.q, np.float32)
        for i, (pos, rot, base) in enumerate(attrs):
            local[i] = np.asarray(pos.Get(tick))
            local[i, 0] += np.asarray(base.Get(tick))
            rotations[i] = np.asarray(rot.Get(tick))
        delta = local - frame.t
        delta[:, 0] = local[:, 0] - roots
        shift = np.max(np.abs(delta), axis=(1, 2))
        spin = np.max(np.abs(rotations - frame.q.astype(np.float32)), axis=(1, 2))
        residual = np.column_stack([shift, spin])
        if not np.all(np.isfinite(residual) & (residual <= 1.e-5)):
            raise RuntimeError(f"合成舞台上的关节属性与提交帧不符，时间码 {tick}")
        self.skin_ticks += 1
        np.maximum(self.skin, residual, out=self.skin)

    def compare(self, target, measured, released):
        """释放后箱子完全由物理引擎接管。释放瞬间起不再以旧掌心目标评价箱子。"""
        delta = np.linalg.norm(target[:, :3] - measured[:, :3], axis=-1)
        angle = np.maximum(0., 1. - np.abs(np.sum(target[:, 3:] * measured[:, 3:], axis=1)))
        self.kinematic_ticks += 1
        if released is not None:
            self.kinematic_ticks[released] -= 1
            delta[released] = angle[released] = 0.
        np.maximum(self.position, delta, out=self.position)
        np.maximum(self.rotation, angle, out=self.rotation)

    def result(self):
        n = self.rows
        shift = self.position[:n].reshape(self.actor_count, -1).max(axis=1)
        angle = self.rotation[:n].reshape(self.actor_count, -1).max(axis=1)
        people = [dict(index=i, max_skin_axis_m=float(x), max_skin_quaternion_component=float(q),
                       max_target_error_m=float(shift[i]), max_quat_one_minus_abs_dot=float(angle[i]))
                  for i, (x, q) in enumerate(self.skin)]
        props = []
        for j, name in enumerate(self.prop_names, n):
            measured = int(self.kinematic_ticks[j])
            props.append(dict(name=name, kinematic_steps=measured,
                              max_target_error_m=float(self.position[j]) if measured else None,
                              max_quat_one_minus_abs_dot=float(self.rotation[j]) if measured else None))
        return dict(skin_commits=self.skin_ticks, physics_steps=int(self.kinematic_ticks[0]),
                    actors=people, props=props, max_target_error_m=float(shift.max()),
                    max_quat_one_minus_abs_dot=float(angle.max()),
                    scope="会话层每次提交的局部关节、父平移及物理步目标。光学和逐束回波另由封包后实测。")
