"""离线静态背景代理上的纹理区分性与局部信息方向诊断。"""

from __future__ import annotations

import numpy as np

from .archive import Sequence, record
from .pairs import appearance
from .scoring import categories, frozen, future, median, unroll
from .support import Visibility, directions, inside, plane_grid, sample


def perturbation_jacobian(points, derivatives, origin):
    """按世界系相对原点左扰动写标量残差雅可比，旋转尺度沿用 4 米。"""
    return np.concatenate((np.cross(points - origin, derivatives) / 4., derivatives), axis=-1)


def image_derivative(camera, optical, rotation, gradient):
    """计算光度残差对世界点微扰的导数。"""
    z = optical[..., 2:]
    xy = gradient * [camera.fx, camera.fy] / z
    depth = -np.sum(xy * optical[..., :2], axis=-1, keepdims=True) / z
    return np.concatenate([xy, depth], axis=-1) @ rotation


def marginal_information(jac, gray, mask):
    """投影掉常数亮度和对比度两列，防止单调亮度变化夸大几何约束。"""
    m = mask[:, :, None]
    total = np.maximum(1, m.sum(axis=1, keepdims=True))
    centered = (gray[:, :, None] - (gray[:, :, None] * m).sum(axis=1, keepdims=True) / total) * m
    centered_jac = (jac - (jac * m).sum(axis=1, keepdims=True) / total) * m
    norm = np.maximum(1e-12, (centered**2).sum(axis=1, keepdims=True))
    residual = centered_jac - centered * (centered_jac * centered).sum(axis=1, keepdims=True) / norm
    return (residual.swapaxes(1, 2) @ residual) / total


def gradient_at(image, uv):
    """取图像中心差分，边缘不填补。"""
    values = []
    ok = np.ones(uv.shape[:-1], bool)
    for shift in ([1., 0.], [0., 1.]):
        plus, ip = sample(image, uv + shift)
        minus, im = sample(image, uv - shift)
        values.append(.5 * (plus - minus))
        ok &= ip & im
    return np.stack(values, axis=-1), ok


def quality(gradient, valid):
    g = gradient * valid[..., None]
    w = np.linalg.eigvalsh(g.swapaxes(1, 2) @ g)
    return w[:, 0] / np.maximum(w[:, 1], 1e-12)


def image_groups(indices):
    order = np.argsort(indices, kind="stable")
    groups, boundaries = np.unique(indices[order], return_index=True)
    for key, group in zip(groups, np.split(order, boundaries[1:])):
        yield key, group


def patches(seq, pairs, planes):
    """用原索引重建投影和梯度，先复核与冻结文件一致，再添加四向对照。"""
    total = len(planes)
    refs = np.empty((total, 81))
    valid = np.zeros((total, 81), bool)
    features = np.zeros((total, 2))
    common, delta, shift = np.zeros(total, bool), np.full(total, np.nan), np.zeros((total, 4), bool)
    info = np.zeros((total, 6, 6))
    for side in ("ref", "cur"):
        for idx, ids in image_groups(pairs[side]):
            obs = seq.observe(idx, seq.times[idx])
            p = planes[ids]
            grid = plane_grid(p)
            optical = obs.optical(grid)
            uv = obs.camera.project(optical)
            gray, ok = sample(obs.image, uv)
            ok &= inside(grid, p[:, None, :]) & (optical[..., 2] > .05)
            grad, g_ok = gradient_at(obs.image, uv)
            if side == "ref":
                refs[ids], valid[ids] = gray, ok
                features[ids, 0] = quality(grad, ok & g_ok)
                continue
            both = valid[ids] & ok
            raw = appearance(refs[ids], gray, both)
            if not np.allclose(raw["zncc"], pairs["zncc"][ids], equal_nan=True, atol=1e-8):
                raise ValueError("重建光度与冻结值不同")
            features[ids, 1] = quality(grad, ok & g_ok)
            common[ids] = raw["usable"]
            best = np.full(len(ids), -np.inf)
            for j, offset in enumerate(([12., 0.], [-12., 0.], [0., -12.], [0., 12.])):
                vals, valid_shift = sample(obs.image, uv + offset)
                wrong = appearance(refs[ids], vals, both & valid_shift)
                common[ids] &= wrong["usable"]
                shift[ids, j] = wrong["repeat"]
                best = np.maximum(best, wrong["zncc"])
            delta[ids] = raw["zncc"] - best
            derivatives = image_derivative(obs.camera, optical, obs.world_to_camera, grad)
            jac = perturbation_jacobian(grid, derivatives, seq.trace[idx, 1:4])
            info[ids] = marginal_information(jac, gray, both & g_ok)
    # 四个错位均有至少 60 点后才比较 ZNCC 优势，另列四向均通过光度质量的子集。
    unique = common & pairs["repeat"] & (delta >= .10) & (features.min(axis=1) >= .05)
    return dict(common=common, delta=delta, quality=features, shifts=shift, unique=unique, information=info)


def assistance(laser, visual):
    """等迹归一化后比较弱方向投影与真正最小特征值的变化。"""
    l = laser / np.trace(laser)
    v = visual / np.trace(visual)
    eig, vec = np.linalg.eigh(l)
    return [eig[0], vec[:, 0] @ v @ vec[:, 0],
            np.linalg.eigvalsh(.9 * l + .1 * v)[0] - eig[0],
            np.linalg.eigvalsh(.99 * l + .01 * v)[0] - eig[0]]


def directions_by_view(seq, data, pairs, history, features, mask):
    """按快照和图像分组，限制激光锚点只能使用该图像时刻已到的回波。"""
    planes = unroll(data)
    points = planes[:, :3]
    normals = directions(planes[:, 3:6])
    times, votes = history["times"], history["votes"]
    group = data["frame"][pairs["index"]] * len(seq.times) + pairs["cur"]
    selected = np.flatnonzero(mask)
    rows = []
    for code, offsets in image_groups(group[selected]):
        frame, target = divmod(code, len(seq.times))
        ids = selected[offsets]
        rows_in_frame = np.flatnonzero((data["frame"] == frame) & ~data["g"])
        if not len(rows_in_frame):
            continue
        slot = np.nanargmin(np.abs(times[rows_in_frame[0]] - seq.times[target]))
        current = votes[rows_in_frame, :slot+1] == 1
        anchors = rows_in_frame[current[:, -1] & (current.sum(axis=1) >= 3)]
        visual = features["information"][ids].sum(axis=0)
        if len(anchors) < 20 or np.trace(visual) < 1e-8:
            continue
        j = perturbation_jacobian(points[anchors], normals[anchors], seq.trace[target, 1:4])
        rows.append([frame, target, len(anchors), len(ids), seq.strength[target],
                     *assistance(j.T @ j, visual)])
    return np.array(rows).reshape(-1, 9)


def directional_summary(rows):
    return dict(groups=len(rows), times=len(np.unique(rows[:, 1])), frames=len(np.unique(rows[:, 0])),
                laser_min=median(rows[:, 5]), visual_on_weak=median(rows[:, 6]),
                more_in_weak=int(sum(rows[:, 6] > rows[:, 5])),
                improved=int(sum(rows[:, 7] > 0)), improved_light=int(sum(rows[:, 8] > 0)),
                delta=median(rows[:, 7]), light_delta=median(rows[:, 8]))


def analyze(folder, images, geometry, path):
    seq = Sequence(folder, images / folder.parent.name)
    data, pairs, meta = frozen(path)
    name = folder.parent.name
    v = future(geometry / "scores" / (name + ".npz"), data)
    with np.load(geometry / "history" / (name + ".npz")) as source:
        history = dict(source)
    idx = pairs["index"]
    near, far = categories(v[:, :12]), categories(v[:, 12:])
    proxy = (~data["g"][idx] & pairs["seen"] & ~pairs["past"] & data["stable_window"][idx] &
             (pairs["camera"] == Visibility.HIT) & (pairs["laser"] == 1))
    wide = proxy & near["hit"][idx] & ~np.any(v[idx] == 2, axis=1)
    strict = wide & far["hit"][idx]
    flags = dict(strict=strict, wide=wide, causal_hits=proxy,
                 g=data["g"][idx] & ~pairs["past"], protected=data["g"][idx] & data["defer"][idx])
    features = patches(seq, pairs, unroll(data)[idx])
    results, matrices = {}, {}
    for key, keep in flags.items():
        valid = keep & pairs["usable"]
        repeat = keep & pairs["repeat"]
        common = keep & features["common"]
        result = dict(
            pairs=int(keep.sum()), usable=int(valid.sum()), repeat=int(repeat.sum()),
            usable_rows=len(np.unique(idx[valid])), repeat_rows=len(np.unique(idx[repeat])),
            repeat_frames=len(np.unique(data["frame"][idx[repeat]])),
            shift_repeat=int((keep & pairs["shift_repeat"]).sum()),
            translate_repeat=int((keep & pairs["translate_repeat"]).sum()),
            overlap_shift_repeat=int((repeat & pairs["shift_repeat"]).sum()),
            common=int(common.sum()), common_repeat=int((common & repeat).sum()),
            common_shift=np.sum(features["shifts"][common], axis=0).tolist(),
            gap=median(features["delta"][common & repeat]),
            edge=int(np.sum(repeat & (features["quality"].min(axis=1) < .05))),
            unique=int((keep & features["unique"]).sum()),
            unique_rows=len(np.unique(idx[keep & features["unique"]])),
        )
        if key in ("strict", "wide", "causal_hits"):
            for sub, selected in (("matched", repeat), ("unique_match", keep & features["unique"])):
                matrix = directions_by_view(seq, data, pairs, history, features, selected)
                matrices[key + "_" + sub] = matrix
                result[sub] = directional_summary(matrix)
                result[sub + "_weak"] = directional_summary(matrix[matrix[:, 4] <= meta["weak_threshold"]])
        results[key] = result
    np.savez_compressed(path / "background.npz", **features, **flags, **matrices)
    record(path / "background.json", results)
    return results
