"""多视角可见性、光度对照和严格遵循时间顺序的面元复核。"""

from __future__ import annotations

import numpy as np

from .support import Visibility, contrast, directions, dot, sample


def appearance(a, b, valid):
    """只在共同有效像素上比较局部纹理，低对比度不投票。"""
    mu_a, sigma_a, da = contrast(a, valid)
    mu_b, sigma_b, db = contrast(b, valid)
    total = valid.sum(axis=1)
    count = np.maximum(1, total)
    energy = sigma_a * sigma_b * count
    zncc = np.divide(dot(da, db), energy, out=np.full(len(a), np.nan), where=energy > 0)
    mae = (np.abs(b - a) * valid).sum(axis=1) / count
    centered = np.abs(db - da).sum(axis=1) / count
    textured = (total >= 60) & (sigma_a >= 8) & (sigma_b >= 8)
    usable = (textured & (np.abs(mu_a - mu_b) <= 45) &
              (sigma_b >= .5 * sigma_a) & (sigma_b <= 2 * sigma_a))
    return dict(pixels=total, zncc=zncc, mae=mae, centered=centered,
                ref_sigma=sigma_a, cur_sigma=sigma_b, brightness=np.abs(mu_a - mu_b),
                textured=textured, usable=usable, ncc_only=textured & (zncc >= .85),
                repeat=usable & (zncc >= .85) & (centered <= 12),
                mismatch=usable & (zncc <= .25) & (centered >= 16))


def compare(a, b, ids, ref, cur, cosine, towards):
    """一次重投影与两种几何偏置对照，使用同一个三维参考和同一比较帧。"""
    r, q = a.row[ids], b.row[ids]
    valid = a.valid[r] & b.valid[q]
    results = appearance(a.value[r], b.value[q], valid)
    for label, uv in (("shift", b.uv[q] + [12., 0.]),
                      ("translate", a.uv[r] - a.uv[r, 40:41] + b.uv[q, 40:41])):
        values, in_image = sample(b.obs.image, uv)
        other = appearance(a.value[r], values, valid & in_image)
        for key in ("usable", "repeat", "zncc", "mismatch"):
            results[f"{label}_{key}"] = other[key]
    far = (b.vote[ids] == 2) & (b.state[ids] == Visibility.THROUGH)
    return dict(index=ids, ref=np.full(len(ids), ref, np.int32),
                cur=np.full(len(ids), cur, np.int32),
                ref_stamp=np.full(len(ids), a.obs.stamp), cur_stamp=np.full(len(ids), b.obs.stamp),
                seen=a.version_seen[ids], past=np.full(len(ids), a.past),
                ref_uv=a.uv[r, 40], cur_uv=b.uv[q, 40],
                angle=np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))),
                direction=towards, laser=b.vote[ids], camera=b.state[ids], far=far, **results)


def aggregate(parts):
    if not parts:
        return {}
    return {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}


def pair_views(planes, views, cutoff):
    """按时间寻找最近的合格几何参考，无效对不回退挑选光度更像的旧帧。"""
    parts = []
    same_side, parallax, earlier = (np.zeros(len(planes), bool) for _ in range(3))
    for j, (cur, b) in enumerate(views):
        if b.obs.stamp <= cutoff - 3.:
            continue
        pending = (b.row >= 0) & (b.vote != 3)
        for ref, a in reversed(views[:j]):
            if b.obs.stamp - a.obs.stamp < .4 or not pending.any():
                continue
            ids = np.flatnonzero(pending & a.reference)
            if not len(ids):
                continue
            earlier[ids] = True
            c, n = planes[ids, :3], planes[ids, 3:6]
            va, vb = directions(c - a.obs.origin), directions(c - b.obs.origin)
            cosine = dot(va, vb)
            side = dot(va, n) * dot(vb, n) > 0.
            same_side[ids[side]] = True
            keep = side & (cosine <= np.cos(np.deg2rad(1.))) & (cosine >= np.cos(np.deg2rad(55.)))
            parallax[ids[keep]] = True
            if not keep.any():
                continue
            keep &= (a.valid[a.row[ids]] & b.valid[b.row[ids]]).sum(axis=1) >= 60
            if keep.any():
                parts.append(compare(a, b, ids[keep], ref, cur, cosine[keep], vb[keep]))
                pending[ids[keep]] = False
    return aggregate(parts), dict(earlier=earlier, same_side=same_side, parallax=parallax)


def presence(n, pairs, mask):
    out = np.zeros(n, bool)
    out[pairs["index"][mask]] = True
    return out


def distinct_views(n, pairs, mask):
    """同一帧不重复计票，还须有时间与视角两方面的分离。"""
    active = np.flatnonzero(mask)
    ordered = active[np.argsort(pairs["index"][active])]
    indices, begin, size = np.unique(pairs["index"][ordered], return_index=True, return_counts=True)
    out = np.zeros(n, bool)
    for row, start, count in zip(indices[size > 1], begin[size > 1], size[size > 1]):
        group = ordered[start:start+count]
        t, v = pairs["cur_stamp"][group], pairs["direction"][group]
        out[row] = np.any(((t - t[:, None]) >= .4) & ((v @ v.T) <= np.cos(np.deg2rad(1.))))
    return out


def decisions(g, free_count, times, votes, pairs, long_history=False):
    """所有主决策只依赖当时可得的历史观测。"""
    n = len(g)
    result = {k: np.zeros(n, bool) for k in (
        "pair", "texture", "usable", "seen_usable", "reappeared", "defer", "defer_twice",
        "conflict", "strengthen", "geometry_only", "ncc_defer", "shift_defer", "translate_defer",
        "shift_usable", "translate_usable", "shift_strengthen", "translate_strengthen",
        "seen_defer", "seen_strengthen", "after_free", "after_free_usable", "after_free_far",
    )}
    if pairs:
        idx, t = pairs["index"], pairs["cur_stamp"]
        last_hit = np.max(np.where(votes == 1, times, -np.inf), axis=1)
        free = (votes == 2) & (times > last_hit[:, None]) & (np.arange(votes.shape[1]) >= 12)
        first_free = np.min(np.where(free, times, np.inf), axis=1)
        valid = ~pairs["past"] | long_history
        after = t >= first_free[idx] - 1e-6

        def rows(mask):
            return presence(n, pairs, mask & valid)

        def latest(mask):
            out = np.full(n, -np.inf)
            sel = mask & valid
            np.maximum.at(out, idx[sel], t[sel])
            return out[idx]

        def rules(repeat, mismatch):
            conflict = mismatch & valid & after & pairs["far"]
            reappeared = repeat & valid & (t > latest(conflict))
            protect = reappeared & after
            confirm = conflict & (t > latest(repeat))
            strengthen = distinct_views(n, pairs, confirm) & (free_count >= 2)
            return rows(reappeared), protect, conflict, strengthen

        old, protect, conflict, add = rules(pairs["repeat"], pairs["mismatch"])
        result.update(pair=rows(valid), texture=rows(pairs["textured"]), usable=rows(pairs["usable"]),
                      seen_usable=rows(pairs["usable"] & pairs["seen"]), reappeared=old,
                      defer=rows(protect), defer_twice=distinct_views(n, pairs, protect),
                      conflict=rows(conflict), strengthen=add, after_free=rows(after),
                      after_free_usable=rows(after & pairs["usable"]),
                      after_free_far=rows(after & pairs["far"]),
                      geometry_only=distinct_views(n, pairs, valid & after & pairs["far"]) & (free_count >= 2),
                      ncc_defer=rows(after & pairs["ncc_only"] & (t > latest(conflict))))
        for label in ("shift", "translate", "seen"):
            if label == "seen":
                repeat = pairs["repeat"] & pairs["seen"]
                mismatch = pairs["mismatch"] & pairs["seen"]
            else:
                repeat, mismatch = pairs[f"{label}_repeat"], pairs[f"{label}_mismatch"]
                result[f"{label}_usable"] = rows(pairs[f"{label}_usable"])
            _, protected, _, expanded = rules(repeat, mismatch)
            result[f"{label}_defer"] = rows(protected)
            result[f"{label}_strengthen"] = expanded
    result.update(h=g & ~result["defer"], strict=g & ~result["defer_twice"],
                  enhanced=(g | result["strengthen"]) & ~result["defer"])
    return result
