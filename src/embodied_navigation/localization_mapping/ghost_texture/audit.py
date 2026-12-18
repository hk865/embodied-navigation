"""交付前按源摘要、面元时钟、成对证据、同射线掩码及跨核结果复核。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.localization_mapping.backend.baseline_benchmark import write_flat_csv

from .archive import SEQUENCES, digest, record
from .factors import DRAWS
from .scoring import categories, frozen, future, summarize
from .virtual import increments


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"输入摘要变化 {path}")


def check_evidence(name, joint, geometry, images, main, cross):
    filename = name + ".npz"
    folder = joint / "matrix" / name / "00O"
    data, pairs, receipt = frozen(main / name)
    _, _, other = frozen(cross / name)
    for key in ("files", "inputs", "images", "geometry"):
        if receipt[key] != other[key]:
            raise ValueError(f"跨核摘要差异 {name} {key}")
    scores = load_json(main / name / "scores.json")
    for k, sha in receipt["inputs"].items():
        check(folder / k, sha)
    for k, sha in receipt["images"]["files"].items():
        check(images / name / k, sha)
    for k, sha in receipt["geometry"].items():
        check(geometry / k / filename, sha)
    check(geometry / "scores" / filename, scores["scores_sha"])
    if "versions" in scores:
        check(geometry / "long_history" / filename, scores["versions"]["sha"])
    if "depth_sha" in scores:
        check(joint / "depth" / filename, scores["depth_sha"])
    times = data["stamp"][pairs["index"]]
    if (np.any(pairs["cur_stamp"] > times+1e-6) or np.any(pairs["cur_stamp"] <= times-3.)
            or np.any(pairs["ref_stamp"] <= times-24.) or np.any(pairs["cur_stamp"]-pairs["ref_stamp"] < .4)):
        raise ValueError(f"视觉时钟跨窗 {name}")
    votes = future(geometry / "scores" / filename, data)
    if summarize(data, votes) != scores["groups"]:
        raise ValueError(f"面元结果复算不符 {name}")
    return scores, receipt, data, votes


def changed_rows(name, geometry, data, votes):
    """区分 G 的增量和独立于 D 的增量，逐条留出仅在评分阶段。"""
    near, far = categories(votes[:, :12]), categories(votes[:, 12:])
    filename = name + ".npz"
    with np.load(geometry / "decisions" / filename) as raw:
        d = raw["d"]
    with np.load(geometry / "additional" / filename) as extra:
        if not all(np.array_equal(extra[key], data[key]) for key in ("frame", "row")):
            raise ValueError(f"背景见证未对齐 {name}")
        backed = extra["backed"]
    for index in np.flatnonzero(data["enhanced"] != data["g"]):
        values = {k: data[k][index] for k in ("frame", "row", "g", "enhanced", "free_count", "hit_count",
                                               "seen_strengthen", "shift_strengthen", "weak", "stable_window")}
        labels = [next(k for k, v in mask.items() if v[index]) for mask in (near, far)]
        yield dict(name=name, d=d[index], backed=backed[index], **values, near=labels[0], far=labels[1])


def check_measurements(name, joint, geometry, sensors, audit, data, receipt):
    rows = []
    counts = load_json(audit / "virtual" / (name + "-increments.json"))
    for label, actual in counts.items():
        _, channel, gap = label.rsplit("-", 2)
        filename = label + ".npz"
        source = {"laser": sensors / name / "heldout.npz", "depth": joint / "depth" / (name + ".npz"),
                  "avia": sensors / ("M3DGR_" + name) / "avia.npz"}[channel]
        check(source, actual["source_sha"])
        check(geometry / "heldout" / filename, actual["baseline_sha"])
        with np.load(audit / "virtual" / "additional_heldout" / filename) as raw:
            expected = dict(raw)
        with np.load(audit / "factors" / "additional_heldout" / filename) as raw:
            for k in ("frame", "ids", "truth", "delay", "reference", "g", "both"):
                target = expected["physical" if k == "both" else k]
                if not np.array_equal(raw[k], target, equal_nan=True):
                    raise ValueError(f"分解前后射线不符 {label} {k}")
        for scope, use in (("all", np.ones(len(expected["frame"]), bool)), ("stable", None)):
            if scope not in actual:
                continue
            if scope == "stable":
                stable = data["stamp"] + int(gap) + .26 < receipt["instability_s"]
                use = np.isin(expected["frame"], np.unique(data["frame"][stable]))
            changes = increments(expected, use)
            if changes != actual[scope]:
                raise ValueError(f"增量复核失败 {label} {scope}")
            _, idx, n = np.unique(expected["frame"][use], return_inverse=True, return_counts=True)
            base = np.isfinite(expected["g"][use])
            for arm, fields in changes.items():
                delta = np.isfinite(expected[arm][use]).astype(int) - base
                loss = -100 * np.bincount(idx, weights=delta) / n
                rows.append(dict(name=name, channel=channel, gap=gap, scope=scope, arm=arm,
                                 rays=int(use.sum()), delta_hit=fields["helped"]-fields["harmed"],
                                 delta_cover=fields["gained"]-fields["lost"],
                                 worst_coverage_loss_pp=max(loss), frames_over_half_pp=int(sum(loss > .5)), **fields))
    return rows


def check_draws(audit, name, data):
    with np.load(audit / "factors" / "additional" / (name + ".npz")) as raw:
        views, group = np.unique(data["frame"], return_inverse=True)
        g, allowed = data["g"], raw["frustum"]
        size = np.bincount(group[raw["both"] & ~g], minlength=len(views))
        for key in DRAWS:
            draw = raw[key]
            n = np.bincount(group[draw & ~g], minlength=len(views))
            if np.any(draw & ~allowed) or not np.array_equal(n, size):
                raise ValueError(f"抽样不匹配 {name} {key}")


def audit_results(joint, geometry, sensors, images, main, cross, audit):
    evidence, changes, cases = [], [], []
    for name in SEQUENCES:
        scores, receipt, data, votes = check_evidence(name, joint, geometry, images, main, cross)
        cases.extend(changed_rows(name, geometry, data, votes))
        changes.extend(check_measurements(name, joint, geometry, sensors, audit, data, receipt))
        check_draws(audit, name, data)
        for key, metrics in scores["groups"].items():
            summary = {k: metrics[k] for k in ("n", "frames", "versions", "leaves", "area_m2", "volume_m3")}
            for field in ("near", "far", "unique_near", "unique_far", "states", "flags"):
                summary.update({field + "_" + k: v for k, v in metrics[field].items()})
            evidence.append(dict(name=name, arm=key, **summary))
    write_flat_csv(audit / "cases.csv", cases)
    write_flat_csv(audit / "geometry.csv", evidence)
    write_flat_csv(audit / "changes.csv", changes)
    result = dict(sequences=SEQUENCES, geometry=len(evidence), changes=len(changes), cases=len(cases),
                  total_rows=sum(x["n"] for x in evidence if x["arm"] == "all"),
                  frames=sum(x["frames"] for x in evidence if x["arm"] == "all"),
                  rays=sum(x["rays"] for x in changes if x["arm"] == "h" and x["scope"] == "all"))
    record(audit / "checks.json", result)
    return result
