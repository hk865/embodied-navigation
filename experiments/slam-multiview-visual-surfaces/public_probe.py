"""按公开序列原始点序运行几何归属对照。独立标签仅在帧内推断结束后用于评分。"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from fragment_claims import claim_fragments
from public_fov import compare_visibility
from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap, RawRayFrame, SphericalOccupancyConfig, SphericalOccupancyEngine,
    ShadowMidtermTracker, ShadowTrackConfig, sensor_profile_preset,
)
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import prepare_shadow_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slam-midterm-lidar-recall-refinement"))
import eval_unseen_blind as public_data

SETS = {"kitti00": "00", "kitti05": "05", "av2": "av2", "semindoor": "semindoor"}


def _association(evidence, tracker, pose):
    stamp = evidence.stamp_ns
    predictions = tracker.moving_predictions(stamp)
    early, continuation = prepare_shadow_candidates(evidence, tracker, mode="2a", predictions=predictions)
    tracking = tracker.update(early + continuation, stamp, len(evidence.in_range), sensor_origin=pose[:3, 3])
    return early, continuation, predictions, tracking


def _infer(frame, engine, tracker, comparison):
    decision, evidence = engine.process_frame_with_evidence(frame)
    args = _association(evidence, tracker, frame.T_odom_body)
    tracking = args[-1]
    base = decision.dynamic_mask | (tracking.point_track_ids > 0)
    start = perf_counter()
    result = claim_fragments(evidence, *args)
    duration = (perf_counter() - start) * 1000
    masks = {
        "base": base, "broad": result.broad & ~base,
        "conservative": result.conservative & ~base, "competitive": result.competitive & ~base,
        "multi": (result.count > 1) & ~base, "near": result.near & ~base,
        "locked": result.long_static & result.broad & ~base,
    }
    alternate = compare_visibility(evidence, *args)
    for arm in ("broad", "conservative", "competitive"):
        additional = getattr(alternate, arm) & ~base
        masks["finite_" + arm] = additional
        added = additional & ~getattr(result, arm)
        masks["out_of_fov_" + arm] = added & ~evidence.cur_valid
        masks["blind_" + arm] = added & evidence.cur_valid & ~evidence.in_range
        masks["retained_" + arm] = added & evidence.in_range
        masks["lost_" + arm] = masks[arm] & ~additional
    if comparison is not None:
        # 同一前向证据，单独推进保留盲区点的旧关联规则，检验 AV2 差异。
        legacy = replace(evidence, in_range=evidence.cur_valid)
        alternate = _association(legacy, comparison, frame.T_odom_body)[-1]
        alt = decision.dynamic_mask | (alternate.point_track_ids > 0)
        masks.update(cur_valid=alt, old_only=alt & ~base, new_only=base & ~alt,
                     blind=evidence.cur_valid & ~evidence.in_range)
    return masks, duration


def _score(masks, dynamic, static, labels):
    counts = Counter(dynamic=int(dynamic.sum()), static=int(static.sum()))
    for arm, mask in masks.items():
        counts[arm + "_tp"] = int(np.count_nonzero(mask & dynamic))
        counts[arm + "_fp"] = int(np.count_nonzero(mask & static))
    if labels is not None:
        for arm in ("base", "broad", "conservative", "competitive", "finite_broad", "finite_conservative", "finite_competitive"):
            bins = np.bincount(labels[masks[arm] & (dynamic | static)])
            for code in np.flatnonzero(bins):
                counts[f"{arm}_c{code}"] = int(bins[code])
    return counts


def run_one(spec):
    """按原点序对单条公开序列执行几何归属对照。"""
    name, root, output = spec
    tag = SETS[name]
    directory = root / f"DynamicMap_Benchmark_{tag}" / tag
    scans = public_data._list_pcds(directory)
    if not scans:
        raise FileNotFoundError(directory)
    kitti = name.startswith("kitti")
    mode = "semkitti259" if kitti else "gt-cloud"
    truth_tree = None if kitti else public_data._build_gt_dyn_tree(directory)
    profile = sensor_profile_preset("kitti64" if kitti else "os1_32")
    store = MidtermSpatialMap(voxel_size=0.5)
    store.register_submap("s0")
    engine = SphericalOccupancyEngine(store, SphericalOccupancyConfig(
        profile=profile, enable_cluster_voting=True, auto_calibrate_sensor=True,
        max_keyframes=10, kf_retention_policy="multiscale",
    ))
    cfg = ShadowTrackConfig(enable_moving_continuation=True)
    tracker = ShadowMidtermTracker(cfg)
    comparison = ShadowMidtermTracker(cfg) if name == "av2" else None
    total, latencies = Counter(), []
    started = perf_counter()
    with (output / (name + ".jsonl")).open("w", encoding="utf-8") as log:
        for i, path in enumerate(scans):
            hdr, pose, arr = public_data._read_pcd(path)
            field = public_data._detect_label_field(hdr, "")
            world, points, labels = public_data._extract_pts_and_label(arr, pose, field)
            frame = RawRayFrame(i, i * 100_000_000, "s0", pose, np.eye(4), points, np.zeros(3))
            masks, elapsed = _infer(frame, engine, tracker, comparison)
            latencies.append(elapsed)
            dyn, sta = public_data._decode_masks(labels, mode, world, truth_tree)
            radius = np.linalg.norm(points.astype(np.float64), axis=1)
            inside = np.isfinite(radius) & (radius > 0) & (radius <= profile.max_range)
            score = _score(masks, dyn & inside, sta & inside, labels if kitti else None)
            score.update(points=len(arr), in_range=int(inside.sum()))
            total.update(score)
            print(json.dumps(dict(i=i, scan=path.name, **score)), file=log, flush=True)
            if (i + 1) % 100 == 0:
                print(name, i + 1, len(scans), round(perf_counter() - started, 1), flush=True)
    report = dict(dataset=name, frames=len(scans), first=scans[0].name, last=scans[-1].name,
                  label_mode=mode, range_m=profile.max_range, totals=total, wall_s=perf_counter()-started,
                  claim_mean_ms=float(np.mean(latencies)), claim_p95_ms=float(np.percentile(latencies, 95)))
    (output / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(name, report, flush=True)
    return report


def main():
    """解析序列和并发参数，汇总各公开序列的独立评分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=list(SETS), default=list(SETS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(args.datasets)) as pool:
        scores = list(pool.map(run_one, [(name, args.root, args.output) for name in args.datasets]))
    (args.output / "summary.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
