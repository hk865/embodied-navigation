"""实测凸包运动与原始深度、逐束雷达的离线几何核验。偏移对照不参与计分。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.simulation.dynanav.capture.lidar import OUSTER_DTYPE
from ..native_curation import camera_views, image_index, native_depth_pairs
from ..rtx_audit import LIDAR, message_stamp_ns, source_rows
from ..storefront_review import observed_surface, surface_matches


OFFSETS = np.arange(-30, 31, dtype=int)
MIN_PIXELS = 25
SURFACE_KEYS = ("actor_pixels", "head_pixels", "prop_pixels", "sign_pixels")


def resolve_surface_support(matches, pixel_count):
    """同一深度像素只能证明一个实体。前后表面都落在深度容差内时只留最近者，同深异物均弃用。"""
    nearest = np.full(pixel_count, np.inf)
    for pixels, z in matches.values():
        np.minimum.at(nearest, pixels, z)
    # 同一头部也在全身点集中。两个投影仅有浮点舍入差异，不应当作两个实体互相遮挡。
    owners = np.zeros(pixel_count, np.int32)
    ids, candidates, raw = {}, {}, {}
    for key, (pixels, z) in matches.items():
        region, index = key
        identity = ("actor_pixels" if region == "head_pixels" else region, index)
        entity = ids.setdefault(identity, len(ids) + 1)
        front = z <= nearest[pixels] + 1.e-6
        unique = np.unique(pixels[front])
        raw[key] = len(unique) if front.all() else len(np.unique(pixels))
        previous = owners[unique]
        owners[unique] = np.where((previous == 0) | (previous == entity), entity, -1)
        candidates[key] = entity, unique
    accepted = {key: int(np.count_nonzero(owners[pixels] == entity))
                for key, (entity, pixels) in candidates.items()}
    return raw, accepted


@dataclass(frozen=True)
class SkinSurface:
    parts: list
    head: np.ndarray


def read_geometry(bank, director):
    """只认编译时校验过的蒙皮局部顶点。十六段分别跟随相应的实测刚体。"""
    manifest = load_json(bank / "manifest.json")
    geometry, surfaces = {}, {}
    for model in dict.fromkeys(p["model"] for p in director["actors"]):
        path = bank / "private" / (model + ".npz")
        if sha256_file(path) != manifest["models"][model]:
            raise ValueError("角色表面与冻结的重定向表不符")
        with np.load(path, allow_pickle=False) as table:
            geometry[model] = {part: table["vertices_" + part] for part in director["parts"]}
            layers = [table["surface_" + part] for part in director["parts"]]
            head = layers[director["parts"].index("Head")]
            surfaces[model] = SkinSurface(layers, head[np.linalg.norm(head, axis=1) <= .26])
    return geometry, surfaces


def rigid(vertices, pose):
    return vertices @ Rotation.from_quat(pose[3:]).as_matrix().T + pose[:3]


def _character(layers, poses):
    # 按肢段批量变换，避免在每个顶点上复制一份旋转矩阵。
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    return np.concatenate([points @ mat.T + pose[:3] for points, mat, pose in zip(layers.parts, rotations, poses)])


def cleared_pixels(points, view, camera, depth):
    """原位置射线须穿过此前的包体到达更远的实测表面。无穷、无回波和遮挡均不能证明清空。"""
    xyz = (points @ view[:3, :3] + view[3, :3]) * [1, -1, -1]
    xyz = xyz[xyz[:, 2] > .05]
    u, v = np.rint(camera.project(xyz)).astype(int).T
    h, w = depth.shape
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    index, inverse = np.unique(v[ok]*w + u[ok], return_inverse=True)
    back = np.zeros(len(index))
    np.maximum.at(back, inverse, xyz[ok, 2])
    z = depth.ravel()[index]
    return int(np.count_nonzero(np.isfinite(z) & (z > back + .08)))


def sign_surfaces(director):
    for spec in director["signs"]:
        w, h = spec["size_m"]
        x, z = np.meshgrid(np.linspace(-w/2, w/2, 301), np.linspace(-h/2, h/2, 26))
        yield np.column_stack((x.ravel(), np.zeros(x.size), z.ravel())) + spec["xyz_m"]


def _sweep(counts, samples, subject_count):
    peak = int(np.max(counts))
    return dict(windows=samples, subjects=subject_count, offsets_ms=(OFFSETS * 5).tolist(),
                support=counts.tolist(), zero_offset=int(counts[len(OFFSETS)//2]), peak=peak,
                peak_offsets_ms=(OFFSETS[counts == peak] * 5).tolist() if peak else [],
                zero_over_peak=float(counts[len(OFFSETS)//2]/peak) if peak else None)


def _motion_samples(heads, robot, i, min_distance):
    """以位置、速度选取动态对照，绝不按零偏移命中率挑选人物。"""
    if i < -OFFSETS[0] or i + OFFSETS[-1] >= len(heads):
        return []
    d = np.linalg.norm(heads[i, :, :2] - robot[i, None, :2], axis=-1)
    shift = np.linalg.norm(heads[i+10, :, :3]-heads[i-10, :, :3], axis=-1)
    valid = np.flatnonzero((d >= min_distance) & (d < 10.) & (shift > .045))
    return valid[np.argsort(d[valid])]


def _in_view(center, radius, view, cam, shape):
    """球形宽筛只节省画外人的变换开销，最终命中仍逐顶点复核。"""
    x, y, z = (center @ view[:3, :3] + view[3, :3]) * [1., -1., -1.]
    return (z+radius > .05 and abs(x)-radius <= (z+radius)*max(shape[1]-cam.cx, cam.cx)/cam.fx
            and abs(y)-radius <= (z+radius)*max(shape[0]-cam.cy, cam.cy)/cam.fy)


def review_depth(run, frames, motion, director, surfaces):
    """按 RGB 与深度的共同源时戳作证。未见与采集末尾无对应曝光分别记账。"""
    views = camera_views(run / "native/capture")
    steps = np.rint(motion["times"]*1e9).astype("i8")
    indices = {int(round(t*1e9)): j for j, t in enumerate(frames["times"])}
    models = [actor["model"] for actor in director["actors"]]
    hip, head = [director["parts"].index(name) for name in ("Hip", "Head")]
    heads = motion["bodies"][:, :, head]
    targets = list(sign_surfaces(director))
    prop_specs = director["props"]
    with np.load(run / "private/prop_surfaces.npz", allow_pickle=False) as data:
        objects = [data[str(i)] for i in range(len(prop_specs))]
    reference = {i: rigid(objects[i], motion["props"][0, i]) for i, p in enumerate(prop_specs)
                 if p["kind"] == "bag" and director["actors"][p["owner"]]["task"] == "owner"}
    n = len(indices)
    out = {name: np.zeros((n, size), np.int32) for name, size in
           (("actor_pixels", len(models)), ("head_pixels", len(models)), ("sign_pixels", len(targets)),
            ("prop_pixels", len(objects)), ("clear_pixels", len(objects)))}
    out.update(times=frames["times"], stamp_ns=np.full(n, -1, np.int64))
    out.update({"raw_" + key: np.zeros_like(out[key]) for key in SURFACE_KEYS})
    sweep = np.zeros_like(OFFSETS)
    subjects, windows = set(), 0
    out["initial_head_pixels"] = np.zeros_like(out["head_pixels"])
    initial = [rigid(surfaces[name].head, heads[0, j]) for j, name in enumerate(models)]
    for seq, (stamp, camera, depth) in enumerate(native_depth_pairs(run / "sensors")):
        i = image_index(stamp, steps)
        t = indices[int(steps[i])]
        view = views[stamp]
        if out["stamp_ns"][t] != -1:
            raise ValueError("多次曝光映射到同一物理时刻")
        out["stamp_ns"][t] = stamp
        matches = {}
        for j, poses in enumerate(motion["bodies"][i]):
            if _in_view(heads[0, j, :3], .29, view, camera, depth.shape):
                out["initial_head_pixels"][t, j] = observed_surface(initial[j], view, camera, depth)
            if not _in_view(poses[hip, :3], 1.8, view, camera, depth.shape):
                continue
            layers = surfaces[models[j]]
            matches["actor_pixels", j] = surface_matches(_character(layers, poses), view, camera, depth)
            matches["head_pixels", j] = surface_matches(rigid(layers.head, poses[head]), view, camera, depth)
        for j, points in enumerate(objects):
            world = rigid(points, motion["props"][i, j])
            matches["prop_pixels", j] = surface_matches(world, view, camera, depth)
            if j in reference:
                out["clear_pixels"][t, j] = cleared_pixels(reference[j], view, camera, depth)
        camera_y = -float(view[3, :3] @ view[1, :3])
        for j, points in enumerate(targets):
            sign = director["signs"][j]
            if (camera_y - sign["xyz_m"][1]) * sign.get("normal_y", 1) > 0:
                matches["sign_pixels", j] = surface_matches(points, view, camera, depth)
        raw, accepted = resolve_surface_support(matches, depth.size)
        for key, count in accepted.items():
            region, j = key
            out["raw_" + region][t, j] = raw[key]
            out[region][t, j] = count
        # 均匀抽取最多约一百六十帧。所有偏移用同一组曝光与人体，不挪动任何消息。
        if seq % max(1, (len(views)+159)//160):
            continue
        for j in _motion_samples(heads, motion["robot"], i, 1.):
            if _in_view(heads[i, j, :3], .2, view, camera, depth.shape):
                surface = surfaces[models[j]].head
                sweep += [observed_surface(rigid(surface, heads[i+off, j]), view, camera, depth) for off in OFFSETS]
                subjects.add(int(j))
                windows += 1
                break
    if set(int(s) for s in out["stamp_ns"] if s >= 0) != views.keys() or not views:
        raise ValueError("深度、相机姿态与封存曝光不一一对应")
    report = _sweep(sweep, windows, len(subjects))
    report["surface_evidence"] = surface_evidence(out)
    return out, report


def surface_evidence(sight):
    """旧版仅累计每个对象的命中数，不能反推出其与其它物体重合的像素。"""
    if not all("raw_" + k in sight for k in SURFACE_KEYS):
        return dict(status="not_recorded", counts=None)
    counts = {}
    for name in SURFACE_KEYS:
        raw, accepted = sight["raw_" + name], sight[name]
        counts[name] = dict(raw=int(raw.sum()), accepted=int(accepted.sum()),
                            excluded=int((raw-accepted).sum()),
                            no_longer_supported=int(np.count_nonzero((raw >= MIN_PIXELS) & (accepted < MIN_PIXELS))))
    return dict(status="checked", counts=counts,
                definition="同帧实测深度容差两厘米，已采样的人、道具及招牌按像素只认最近实体，"
                           "一微米内异物同深不计。头部包含在人体内，不能相加。未建模表面无法判定实例归属。")


def freeze_probe(heads, initial, sight):
    """把远离首物理步的动态目标与原位对照。两套投影始终读取同一幅深度。"""
    moved = np.linalg.norm(heads[..., :3] - initial[None, :, :3], axis=-1) >= .8
    valid = moved & (sight["stamp_ns"][:, None] >= 0)
    before = sight["initial_head_pixels"][valid]
    # 冻结检测是原位与实时位置的单目标对照，二者应共用排歧前的几何口径。
    now = sight.get("raw_head_pixels", sight["head_pixels"])[valid]
    fixed, live = (before >= MIN_PIXELS).sum(), (now >= MIN_PIXELS).sum()
    return dict(moving_actor_exposures=int(valid.sum()), static_first_step_head_pixels=int(before.sum()),
                same_tick_head_pixels=int(now.sum()), static_support_ge25=int(fixed), same_tick_support_ge25=int(live),
                # 大量首帧命中且实时投影全无命中是已观察到的渲染停滞故障模式。
                evidence="frozen" if fixed >= 10 and not live else "moving" if live > fixed else "inconclusive")


def clouds(path):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[LIDAR]))
    while reader.has_next():
        _, data, _ = reader.read_next()
        msg = deserialize_message(data, PointCloud2)
        if msg.point_step != OUSTER_DTYPE.itemsize or msg.header.frame_id != "go2_imu" or msg.is_bigendian:
            raise ValueError("雷达外参坐标系或字节格式不匹配")
        yield message_stamp_ns(msg), np.frombuffer(msg.data, dtype=OUSTER_DTYPE)


def ray_positions(stamp, cloud, t0, robot, rotations, mount):
    """使用每束在扫描内的原始开火时间，取最近五毫秒实测本体姿态。"""
    ns = stamp + cloud["t"].astype("i8")
    tick = np.rint((ns - t0)/5_000_000).astype(int)
    if np.any(tick < 0) or np.any(tick >= len(robot)):
        raise ValueError("束时在实际姿态记录窗之外")
    p = np.stack([cloud[k] for k in ("x", "y", "z")], axis=1) + mount
    xyz = np.einsum("nij,nj->ni", rotations[tick], p) + robot[tick, :3]
    return tick, xyz


def render_candidates(capture, samples):
    """按原生完整扫描证书找到本次采集的渲染物理步。每二十步渲染，不取主机读取时间。"""
    # 原生 capture/physics.py 按 (i+1)%20 渲染，回调可能合并两次曝光，不能用回调时刻替代。
    clocks = np.rint(samples[19::20]*1e9).astype("i8")
    candidates = {}
    for row in source_rows(capture / "rtx_lidar_frames.jsonl"):
        end = row["complete_scan_certificate"]["source_end_ns"]
        i = int(np.searchsorted(clocks, end))
        if i < len(clocks):
            candidates[row["stamp_ns"]] = (int(clocks[i]), row["acquisition_physics_ns"])
    return candidates


def _bin_summary(by_time, rays):
    rows = []
    for i, (counts, n) in enumerate(zip(by_time, rays)):
        peak = int(counts.max())
        rows.append(dict(start_ms=i*10, end_ms=(i+1)*10, roi_rays=int(n), peak=peak,
                         zero_offset=int(counts[len(OFFSETS)//2]),
                         peak_offsets_ms=(OFFSETS[counts == peak]*5).tolist() if peak else []))
    return rows


def _scan_support(xyz, poses, indices, tree):
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    for off in OFFSETS:
        current = indices + off
        local = np.einsum("ni,nij->nj", xyz-poses[current, :3], rotations[current])
        yield tree.query(local, distance_upper_bound=.02)[0] < .02


def review_lidar(run, motion, director, surfaces):
    """仅对照运动头部。每个窗口固定一个人、一组回波和一个空间范围，避免同一束多计。"""
    info = load_json(run / "native/capture/result.json")["sensor_installation"]
    mount = np.asarray(info["imu_translation_in_base"])
    models = [a["model"] for a in director["actors"]]
    trees = {name: cKDTree(layers.head) for name, layers in surfaces.items()}
    robot = motion["robot"]
    t0 = round(motion["times"][0]*1e9)
    rotations = Rotation.from_quat(robot[:, 3:]).as_matrix()
    heads = motion["bodies"][:, :, director["parts"].index("Head")]
    counts = np.zeros_like(OFFSETS)
    windows, subjects, rays = 0, set(), 0
    renders = render_candidates(run / "native/capture", motion["times"])
    by_time = np.zeros((10, len(OFFSETS)), np.int64)
    bins = np.zeros(10, np.int64)
    render_counts, render_baseline = np.zeros_like(counts), np.zeros_like(counts)
    render_lags, callback_lags, render_subjects = [], [], set()
    stride = max(1, (len(motion["times"])+3199)//3200)
    for seq, (stamp, cloud) in enumerate(clouds(run / "sensors")):
        if seq % stride:
            continue
        tick, xyz = ray_positions(stamp, cloud, t0, robot, rotations, mount)
        lo, hi = tick.min()+OFFSETS[0], tick.max()+OFFSETS[-1]
        if lo < 0 or hi >= len(robot):
            continue
        candidates = _motion_samples(heads, robot, (lo+hi)//2, 3.2)
        if not len(candidates):
            continue
        j = candidates[0]
        poses = heads[lo:hi+1, j]
        valid = np.all((xyz >= poses[:, :3].min(0)-.28) & (xyz <= poses[:, :3].max(0)+.28), axis=1)
        xyz, tick = xyz[valid], tick[valid] - lo
        firing = (cloud["t"][valid] // 10_000_000).astype(int)
        bins += np.bincount(firing, minlength=10)
        tree = trees[models[j]]
        totals = np.zeros_like(counts)
        for k, match in enumerate(_scan_support(xyz, poses, tick, tree)):
            by_time[:, k] += np.bincount(firing[match], minlength=10)
            totals[k] = np.count_nonzero(match)
        counts += totals
        # 只改变假设的人物表面时间，不更换回波、机器人姿态或目标。候选边缘不够时不补帧。
        if stamp in renders:
            rendered, acquired = renders[stamp]
            frame = round((rendered-t0)/5_000_000)
            a, b = frame+OFFSETS[0], frame+OFFSETS[-1]
            if a >= 0 and b < len(robot):
                fixed = np.full_like(tick, frame-a)
                render_counts += [np.count_nonzero(m) for m in _scan_support(xyz, heads[a:b+1, j], fixed, tree)]
                render_baseline += totals
                render_lags.append(int(rendered-stamp))
                callback_lags.append(int(acquired-stamp))
                render_subjects.add(int(j))
        windows += 1
        subjects.add(int(j))
        rays += len(xyz)
    render = _sweep(render_counts, len(render_lags), len(render_subjects))
    render.update(source_start_delta_ns=sorted(set(render_lags)), callback_delta_ns=sorted(set(callback_lags)),
                  unavailable_windows=windows-len(render_lags),
                  description="末束所在渲染周期的实际物理步作为整帧人体姿态候选，保持逐束自车变换。只作诊断。",
                  matched_ray_time=_sweep(render_baseline, len(render_lags), len(render_subjects)))
    return dict(_sweep(counts, windows, len(subjects)), roi_rays=rays,
                by_firing_time=_bin_summary(by_time, bins), render_step_candidate=render)
