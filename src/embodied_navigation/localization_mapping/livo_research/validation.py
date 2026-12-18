"""按传感器实际时刻计算相对运动和成对的时间分块误差。"""
import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.trajectory_metrics import relative_pose_errors
from .effects import nearest
from .metrics import poses


def relative(tr, gt, mount, intervals=(1., 5.)):
    """固定传感器装配姿态。仅比较两端都有真实支撑的机体系相对运动。"""
    t = gt[:, 0]
    good, p, r = poses(tr, t, True)
    r = r @ mount
    rotation = Rotation.from_quat(gt[:, 4:]).as_matrix()
    for gap in intervals:
        j = nearest(t, t+gap)
        start = np.flatnonzero(good & good[j] & (np.abs(t[j]-t-gap) < .05))
        if not len(start):
            continue
        dr, dt = relative_pose_errors(r, p, rotation, gt[:, 1:4], start, j[start])
        angle = np.degrees(Rotation.from_matrix(dr).magnitude())
        distance = 1000*np.linalg.norm(dt, axis=1)
        yield dict(interval=gap, pairs=len(angle), rms_degrees=np.sqrt(np.mean(angle**2)),
                   p95_degrees=np.percentile(angle, 95), rms_mm=np.sqrt(np.mean(distance**2)),
                   p95_mm=np.percentile(distance, 95))


def load_view(file):
    with np.load(file) as f:
        return dict(frames=f["frames"][:, :3], offsets=f["offsets"], ids=f["ids"],
                    truth=f["truth"], error=np.abs(f["pred"]-f["truth"]))


def paired_blocks(before, after, durations=(5, 10, 20)):
    """缺失射线计入总分母，误差差值只取成对有效射线。最后一块保留真实长度。"""
    if any(not np.array_equal(before[k], after[k]) for k in ("frames", "offsets", "ids", "truth")):
        raise ValueError("different target rays")
    clock = before["frames"][:, 0]
    a, b = before["error"], after["error"]
    for seconds in durations:
        groups = np.floor((clock-clock[0])/seconds).astype(int)
        for group in np.unique(groups):
            rows = np.flatnonzero(groups == group)
            lo, hi = before["offsets"][[rows[0], rows[-1]+1]]
            u, v = a[lo:hi], b[lo:hi]
            if not len(u):
                continue
            x, y = np.isfinite(u), np.isfinite(v)
            both = x & y
            hit, here = u <= .1, v <= .1
            yield dict(seconds=seconds, block=int(group), frames=len(rows), rays=len(u),
                       start=clock[rows[0]], end=clock[rows[-1]], joint=int(both.sum()),
                       only_base=int((hit & ~here).sum()), only_arm=int((here & ~hit).sum()),
                       base_coverage=x.mean(), arm_coverage=y.mean(), base_hit=hit.mean(),
                       arm_hit=here.mean(), cover_pp=100*(y.mean()-x.mean()),
                       hit_pp=100*(here.mean()-hit.mean()),
                       paired_mae_delta_mm=(1000*np.mean(v[both]-u[both]) if both.any() else None))


def paired_changes(before, after):
    """相同测距逐束对齐。分开纠正已有错误、补上缺失和失去旧支持。"""
    blocks = list(paired_blocks(before, after, (10,)))
    a, b = before["error"], after["error"]
    x, y = np.isfinite(a), np.isfinite(b)
    hit, here = a <= .1, b <= .1
    joint = x & y
    changes = dict(
        rays=len(a), common=int(joint.sum()), blocks=len(blocks),
        gained=int((~hit & here).sum()), lost=int((hit & ~here).sum()),
        fixed=int((x & ~hit & here).sum()), filled=int((~x & here).sum()),
        erased=int((hit & ~y).sum()), displaced=int((hit & y & ~here).sum()),
        removed=int((x & ~y).sum()), added=int((~x & y).sum()),
        positive=sum(z["hit_pp"] > 0 for z in blocks),
        negative=sum(z["hit_pp"] < 0 for z in blocks),
        below=sum(z["cover_pp"] < -.5 for z in blocks),
        cover_pp=100*(y.mean()-x.mean()), hit_pp=100*(here.mean()-hit.mean()),
        below_limit=200*(int(x.sum())-int(y.sum())) > len(a))
    if joint.any():
        changes["before_mm"] = 1000*np.median(a[joint])
        changes["after_mm"] = 1000*np.median(b[joint])
    return changes
