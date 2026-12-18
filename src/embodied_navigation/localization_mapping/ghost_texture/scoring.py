"""从独立冻结结果读入未来回波、留出深度，计算对照，不向判定端反写。"""

from __future__ import annotations

import json

import numpy as np

from .archive import digest, nearest, record
from .support import Visibility


def frozen(path):
    receipt = json.loads((path / "frozen.json").read_text())
    for key, sha in receipt["files"].items():
        if digest(path / key) != sha:
            raise ValueError(f"冻结文件改变 {key}")
    with np.load(path / "decisions.npz") as raw:
        data = dict(raw)
    with np.load(path / "pairs.npz") as raw:
        pairs = dict(raw)
    return data, pairs, receipt


def future(path, data):
    with np.load(path) as raw:
        if not all(np.array_equal(raw[k], data[k]) for k in ("frame", "row")):
            raise ValueError("评分和判断的面元标识不一致")
        delay = raw["times"] - data["stamp"][:, None]
        if (np.any(delay <= 0) or np.any(delay[:, :12] > 3. + 1e-6)
                or np.any(delay[:, 12:] <= 3.) or np.any(delay > 6. + 1e-6)):
            raise ValueError("未来评分跨越窗口")
        return raw["votes"]


def categories(votes):
    """未来区间按互斥的六类呈现，未观测和混合都保留在总分母。"""
    h, f = (votes == 1).sum(axis=1), (votes == 2).sum(axis=1)
    hidden = np.any(votes == 3, axis=1)
    return dict(hit=(h >= 3) & (f == 0), free=(f >= 3) & (h == 0),
                mixed=(h > 0) & (f > 0),
                sparse=((h + f) > 0) & ((h + f) < 3) & ((h * f) == 0),
                hidden=(h + f == 0) & hidden, unknown=(h + f == 0) & ~hidden)


def groups(data):
    g = data["g"]
    return dict(
        all=np.ones(len(g), bool), g=g, h=data["h"], enhanced=data["enhanced"],
        strict=data["strict"], long=data["long_h"], long_enhanced=data["long_enhanced"],
        g_defer=g & data["defer"], g_shift=g & data["shift_defer"],
        g_seen=g & data["seen_defer"], g_translate=g & data["translate_defer"],
        g_history=g & data["reappeared"], g_ncc=g & data["ncc_defer"],
        g_conflict=g & data["conflict"], g_strong=g & data["strengthen"],
        extra=~g & data["enhanced"], extra_seen=~g & data["seen_strengthen"],
        extra_long=~g & data["long_enhanced"], extra_shift=~g & data["shift_strengthen"],
        extra_translate=~g & data["translate_strengthen"], extra_depth=~g & data["geometry_only"],
        extra_depth_only=~g & data["geometry_only"] & ~data["strengthen"],
        extra_common_shift=~g & data["strengthen"] & data["shift_strengthen"],
        extra_unique=~g & data["strengthen"] & ~data["shift_strengthen"],
        after_free=data["after_free_usable"], reappeared=data["reappeared"],
        weak=data["weak"], weak_g=g & data["weak"], weak_non_g=~g & data["weak"],
        stable_g=g & data["stable_window"], stable=data["stable_window"],
        crossing=data["stable_pose"] & ~data["stable_window"], unstable=~data["stable_pose"],
    )


def count(mask, catalog):
    return {k: int(np.count_nonzero(mask & v)) for k, v in catalog.items()}


def summarize(data, votes):
    near, far = categories(votes[:, :12]), categories(votes[:, 12:])
    flags = {k: v for k, v in data.items() if v.dtype == bool}
    out = {}
    for key, use in groups(data).items():
        ids = np.flatnonzero(use)
        unique = ids[np.unique(data["version"][use], return_index=True)[1]]
        first = np.zeros(len(use), bool)
        first[unique] = True
        states = np.bincount(data["state"][use].ravel(), minlength=len(Visibility))
        out[key] = dict(
            n=len(ids), frames=len(np.unique(data["frame"][use])), versions=len(unique),
            leaves=len(np.unique(data["leaf"][use])), has_hit=int(sum(data["hit_count"][use] > 0)),
            area_m2=float(data["area"][use].sum()) if "area" in data else None,
            volume_m3=float(data["volume"][use].sum()) if "volume" in data else None,
            flags=count(use, flags), both_hit=int(np.sum(use & near["hit"] & far["hit"])),
            both_free=int(np.sum(use & near["free"] & far["free"])),
            near=count(use, near), far=count(use, far), unique_near=count(first, near),
            unique_far=count(first, far), states={v.name: int(states[v]) for v in Visibility},
        )
    return out


def median(x):
    return float(np.median(x)) if len(x) else None


def pair_scores(data, pairs):
    idx = pairs["index"]
    report = {}
    for label, keep in (("short", ~pairs["past"]), ("long_only", pairs["past"]),
                        ("g", ~pairs["past"] & data["g"][idx]),
                        ("seen", ~pairs["past"] & pairs["seen"]),
                        ("weak", ~pairs["past"] & data["weak"][idx]),
                        ("stable", ~pairs["past"] & data["stable_window"][idx])):
        report[label] = {}
        common = keep & pairs["usable"] & pairs["shift_usable"] & pairs["translate_usable"]
        for model in ("", "shift_", "translate_"):
            valid = keep & pairs[model + "usable"]
            passed = pairs[model + "repeat"]
            report[label][model or "plane"] = dict(
                n=int(keep.sum()), usable=int(valid.sum()), repeat=int((passed & valid).sum()),
                common=int(common.sum()), common_repeat=int((passed & common).sum()),
                common_zncc=median(pairs[model + "zncc"][common]),
                zncc=median(pairs[model + "zncc"][valid]),
                angle_deg=median(pairs["angle"][valid]),
                raw_mae=median(pairs["mae"][valid]) if not model else None,
                centered=median(pairs["centered"][valid]) if not model else None,
            )
    return report


def unroll(data):
    return data["version"].view("<f4").reshape(-1, 12)


def held_depth(observations, pixels, image_index):
    """在已投影的深度图中取 3×3 中值，至少五个有效量程样本。"""
    u, v = np.rint(np.nan_to_num(pixels)).astype(np.int64).T
    ok = (u >= 1) & (u < observations.shape[2]-1) & (v >= 1) & (v < observations.shape[1]-1)
    dv, du = np.mgrid[-1:2, -1:2]
    z = observations[image_index[ok, None], v[ok, None]+dv.ravel(), u[ok, None]+du.ravel()] * .001
    z[(z < .4) | (z > 6.)] = np.nan
    valid = np.isfinite(z).sum(axis=1) >= 5
    result = np.full(len(pixels), np.nan)
    result[np.flatnonzero(ok)[valid]] = np.nanmedian(z[valid], axis=1)
    return result


def depth_scores(folder, source, data, pairs, history, output):
    from livo_research.metrics import camera_poses
    from embodied_navigation.common.geometry.camera import PinholeCamera

    trace = np.loadtxt(folder / "post_vio_odometry.tum")
    with np.load(source) as raw:
        time, images = raw["time"], raw["depth"]
    f, center, poses = camera_poses(folder, {"image": trace}, time)
    good, origins, orientations = poses["image"]
    camera = PinholeCamera(*f, *center)
    r = np.linalg.inv(orientations)
    xyz = unroll(data)[:, :3]
    hit = (data["state"] == Visibility.HIT) & (history["votes"] == 1)
    rows, slots = np.nonzero(hit)
    sets = {"geometry_hit": (rows, history["times"][rows, slots], None, None)}
    for key, mask, side in (
        ("reference", ~pairs["past"], "ref"), ("repeat", ~pairs["past"] & pairs["repeat"], "ref"),
        ("foreground", ~pairs["past"] & data["g"][pairs["index"]], "ref"),
        ("protected", ~pairs["past"] & data["g"][pairs["index"]] & data["defer"][pairs["index"]], "ref"),
        ("visible_hit", ~pairs["past"] & (pairs["camera"] == Visibility.HIT), "cur"),
        ("visible_far", ~pairs["past"] & (pairs["camera"] == Visibility.THROUGH), "cur"),
    ):
        indices = np.flatnonzero(mask)
        unique = np.unique(np.stack([pairs["index"][mask], pairs[side][mask]], axis=1),
                           axis=0, return_index=True)[1]
        sel = indices[unique]
        sets[key] = (pairs["index"][sel], pairs[side+"_stamp"][sel],
                     pairs[side+"_uv"][sel], pairs[side+"_depth"][sel])
    scores, arrays = {}, {}
    for key, (ids, stamps, fixed_uv, fixed_z) in sets.items():
        i = nearest(time, stamps)
        dt = np.abs(time[i] - stamps)
        cam = np.einsum("nij,nj->ni", r[i], xyz[ids] - origins[i])
        uv = camera.project(cam)
        predicted = cam[:, 2]
        measured = held_depth(images, uv, i)
        err = measured - predicted
        arrays.update({key + "_index": ids, key + "_dt": dt, key + "_err": err,
                       key + "_expected": predicted, key + "_stamp": stamps})
        models = {"actual": (predicted, measured), "left": (predicted, held_depth(images, uv-[12, 0], i)),
                  "right": (predicted, held_depth(images, uv+[12, 0], i))}
        if fixed_uv is not None:
            models["fixed"] = (fixed_z, held_depth(images, fixed_uv, i))
        scores[key] = {}
        for limit in (.05, .01):
            aligned = (dt <= limit) & good[i]
            for label, (z, truth) in models.items():
                ok = aligned & (z >= .4) & (z <= 6.) & np.isfinite(truth)
                delta = truth[ok] - z[ok]
                scores[key][f"{label}_{round(limit * 1000)}ms"] = dict(
                    total=len(ids), aligned=int(aligned.sum()), valid=int(ok.sum()),
                    rows=len(np.unique(ids[ok])), support=int((np.abs(delta) <= .10).sum()),
                    behind=int((delta >= .30).sum()), closer=int((delta < -.12).sum()),
                    median_abs_m=median(np.abs(delta)), median_m=median(delta))
    np.savez_compressed(output / "depth_checks.npz", **arrays)
    return scores


def score(folder, geometry, output, depth=None, cross=None):
    name = folder.parent.name
    data, pairs, receipt = frozen(output / name)
    path = geometry / "scores" / (name + ".npz")
    votes = future(path, data)
    report = dict(decisions_sha=receipt["files"], scores_sha=digest(path),
                  groups=summarize(data, votes), pairs=pair_scores(data, pairs))
    old = geometry / "long_history" / (name + ".npz")
    if old.exists():
        with np.load(old) as raw:
            if not all(np.array_equal(raw[k], data[k]) for k in ("frame", "row")):
                raise ValueError("长历史复核未按相同面元索引对齐")
            known = pairs["ref_stamp"] >= raw["version_start"][pairs["index"]]
        use = ~pairs["past"] & pairs["usable"] & data["g"][pairs["index"]]
        report["versions"] = dict(sha=digest(old), total=len(known), mismatch=int((known != pairs["seen"]).sum()),
                                  g_usable=int(use.sum()), g_confirmed=int((known & use).sum()))
    if cross is not None:
        _, _, other = frozen(cross / name)
        report["cpu_compare"] = dict(first=receipt["cpu"], second=other["cpu"],
                                     identical=receipt["files"] == other["files"])
    if depth is not None:
        held = depth / (name + ".npz")
        with np.load(geometry / "history" / (name + ".npz")) as hist:
            report["depth"] = depth_scores(folder, held, data, pairs, hist, output / name)
        report["depth_sha"] = digest(held)
    record(output / name / "scores.json", report)
    return report
