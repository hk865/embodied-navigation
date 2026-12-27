"""街区私有轨迹的离线评估。评分结果不可作为导航观测。"""

import numpy as np

from .patrol_route import in_bounds


def closest_approach(rel_xy, velocity, radius):
    """假设两圆匀速，求第一次相切的非负秒数，初始重叠记零。"""
    p = np.asarray(rel_xy, dtype=float)
    v = np.asarray(velocity, dtype=float)
    a = np.sum(v * v, axis=-1)
    b = np.sum(p * v, axis=-1)
    c = np.sum(p * p, axis=-1) - radius**2
    discriminant = b * b - a * c
    approaching = (a > 0) & (b < 0) & (discriminant >= 0)
    t = np.full_like(a, np.inf)
    # 使用共轭形式，避免接触前极小的距离差相消。
    np.divide(c, -b + np.sqrt(np.maximum(discriminant, 0)), where=approaching, out=t)
    return np.where(c <= 0, 0.0, t)


def footfall(people, rect):
    """街段横断面双向计数。每次过线只计一次，另报采样窗和人行带人数。"""
    x0, y0, x1, y1 = rect
    count = in_bounds(people, rect).sum(axis=1)
    side = people[:, :, 0] < (x0 + x1) / 2
    inside = np.isfinite(people[:-1, :, 0]) & (people[1:, :, 1] >= y0) & (people[1:, :, 1] < y1)
    crossings = np.count_nonzero(inside & (side[1:] != side[:-1]))
    return dict(mean_people=float(count.mean()), min_people=int(count.min()), max_people=int(count.max()),
                crossings=int(crossings), nominal_density_per_m2=float(count.mean() / ((x1-x0)*(y1-y0))))


def summarize_patrol(cfg, people, rig, times):
    """碰撞代理只计分离到进入，不替代足端接触或实体碰撞传感器。"""
    separation = cfg["review"]["min_separation_m"]
    relative = people - rig[:, None, :2]
    distance = np.linalg.norm(relative, axis=2)
    inside = distance <= separation
    dt = np.diff(times)[:, None, None]
    ttc = closest_approach(relative[1:], np.diff(relative, axis=0) / dt, separation).min(axis=1)
    finite = ttc[np.isfinite(ttc)]
    streets = {zone: footfall(people, rect) for zone, rect in cfg["corridors"].items()}
    crossings = sum(v["crossings"] for v in streets.values())
    seconds = float(times[-1] - times[0])
    walked = np.nansum(np.linalg.norm(np.diff(people, axis=0), axis=2), axis=0)
    return dict(
        seconds=seconds, frames=len(times), actors=people.shape[1], corridors=streets,
        actors_remaining=int(np.isfinite(people[-1, :, 0]).sum()),
        people_in_bounds_mean=float(in_bounds(people, cfg["bounds_m"]).sum(axis=1).mean()),
        screenline_crossings_per_h=crossings * 3600 / seconds, moving_over_2m=int((walked > 2).sum()),
        distance_walked_median_m=float(np.median(walked)), min_center_m=float(np.nanmin(distance)),
        proxy_entries=int(np.sum(inside[0]) + np.sum(inside[1:] & ~inside[:-1])),
        seconds_in_proximity=float(np.sum(inside[1:].any(axis=1) * np.diff(times))),
        ttc_nearest_s=dict(under_1_fraction=float((ttc < 1).mean()), infinite_fraction=float(np.isinf(ttc).mean()),
                           finite_p05=float(np.percentile(finite, 5)) if len(finite) else None,
                           edges=[0, 1, 2, 5, 10], counts=np.histogram(finite, [0, 1, 2, 5, 10, np.inf])[0].tolist()),
        path_length_m=float(np.linalg.norm(np.diff(rig[:, :2], axis=0), axis=1).sum()),
        closure_m=float(np.linalg.norm(rig[0, :2] - rig[-1, :2])),
    )
