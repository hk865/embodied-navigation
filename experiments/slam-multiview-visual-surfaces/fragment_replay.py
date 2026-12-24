"""在八段冻结时间轴上重放纯几何主体与碎片，独立列出候选流失位置。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap, ShadowMidtermTracker, ShadowTrackConfig, SphericalOccupancyConfig,
    SphericalOccupancyEngine, extract_continuation_candidates, prepare_shadow_candidates, sensor_profile_preset,
)
from baseline import NAMES, checked_file, frame_slices, load_sequence
from fragment_claims import claim_fragments, cluster_mask
from paired_input import iter_paired


def _audit_clusters(evidence, regular, extra, predictions, state, cfg):
    """逐簇复算更新前的几何门和已匹配主体，不能用更新后的尺寸解释拒绝原因。"""
    n = len(evidence.points_submap)
    continuation_id = np.zeros(n, dtype=np.int32)
    smaller, occupied, gated = [np.zeros(n, bool) for _ in range(3)]
    active = set(state.point_track_ids[regular].tolist())
    for number, cluster in enumerate(extra, 1):
        ids = cluster.point_indices
        continuation_id[ids] = number
        eligible = [(tid, ext) for tid, center, vel, ext in predictions
                    if np.linalg.norm(cluster.center - center) <= cfg.assoc_max_dist_m + 0.3 * np.linalg.norm(vel)]
        if not eligible:
            continue
        # 仅审计相对尺寸差这一充分拒绝条件，横向膨胀上限不计入该统计。
        gated[ids] = all(np.linalg.norm(ext - cluster.extent_xyz) > cfg.continuation_max_ext_ratio
                         * max(0.5, np.linalg.norm(ext)) for _, ext in eligible)
        smaller[ids] = all(np.linalg.norm(cluster.extent_xyz) < np.linalg.norm(ext) for _, ext in eligible)
        occupied[ids] = all(tid in active for tid, _ in eligible)
    return dict(cluster=continuation_id, smaller=smaller, occupied=occupied, size_rejected=gated)


def _predict(name, source, reference, output, expected):
    rec, path = load_sequence(reference / "paired", name)
    for rel, digest in rec["inputs"].items():
        checked_file(source / rel, digest)
    with np.load(path, allow_pickle=False) as frozen:
        valid, visible = frozen["valid"], frozen["visible"]
    previous = checked_file(reference / "candidates" / f"{name}.npz", expected[name]["masks_sha256"])
    with np.load(previous, allow_pickle=False) as archive:
        old = {k: archive[k] for k in ("early", "continuation", "dynamic_mask", "candidate_track_ids", "point_track_ids")}
    store = MidtermSpatialMap(0.5)
    store.register_submap("s0")
    config = SphericalOccupancyConfig(
        profile=sensor_profile_preset("os1_32"), enable_cluster_voting=True,
        auto_calibrate_sensor=True, max_keyframes=10, kf_retention_policy="multiscale",
    )
    tracker = ShadowMidtermTracker(ShadowTrackConfig(enable_moving_continuation=True))
    if asdict(config) != expected[name]["lidar"] or asdict(tracker.config) != expected[name]["tracker"]:
        raise ValueError("跟踪与占据配置已改变")
    engine = SphericalOccupancyEngine(store, config)
    columns, views = {}, []
    for sample, (meta, raw, _) in zip(iter_paired(source, name), frame_slices(rec["frames"]), strict=True):
        if (not np.array_equal(valid[raw], sample.valid) or not np.array_equal(meta["T_cam_odom"], sample.T_cam_odom)
                or any(meta[k] != v for k, v in sample.meta.items())):
            raise ValueError(f"输入与冻结时序不符 {name}")
        frame = sample.frame
        n = len(frame.points_lidar)
        decision, evidence = engine.process_frame_with_evidence(frame)
        stamp = evidence.stamp_ns
        predictions = tracker.moving_predictions(stamp)
        first, extra = prepare_shadow_candidates(evidence, tracker, predictions=predictions)
        # 仅用于查验小簇去向。此处不更新历史，原始候选仍以六点为下限。
        tiny = extract_continuation_candidates(
            evidence.points_submap, evidence, predictions, first, cfg=tracker.config, min_points=1,
        )
        small = cluster_mask([c for c in tiny if c.point_count < 6], n)
        state = tracker.update(first + extra, stamp, n, sensor_origin=(frame.T_odom_body @ frame.T_body_lidar)[:3, 3])
        regular = cluster_mask(first, n)
        values = dict(early=regular, continuation=cluster_mask(extra, n), dynamic_mask=decision.dynamic_mask,
                      candidate_track_ids=state.candidate_track_ids, point_track_ids=state.point_track_ids)
        for k in old:
            if not np.array_equal(old[k][raw], values[k]):
                raise ValueError(f"{name} 第 {frame.frame_id} 帧与冻结对照不同 {k}")
        claims = claim_fragments(evidence, first, extra, predictions, state, config=tracker.config)
        check = _audit_clusters(evidence, regular, extra, predictions, state, tracker.config)
        views.append(dict(frame=frame.frame_id, stamp_ns=stamp, predictions=[
            dict(track_id=t, center=c.tolist(), velocity=v.tolist(), extent=a.tolist())
            for t, c, v, a in predictions
        ], primary_ids=np.unique(state.point_track_ids[regular & (state.point_track_ids > 0)]).tolist()))
        # 用稀疏原始点号绑定后续图像查询。只保存预测球内、视野内、非主体点。
        ids = np.flatnonzero(claims.near & visible[raw] & ~regular)
        fields = dict(index=ids + raw.start, xyz=evidence.points_submap[ids], offset_ns=frame.point_time_offsets_ns[ids])
        flags = dict(**check, small=small, ground=evidence.true_ground, support=evidence.support_mask,
                     locked=claims.long_static, broad=claims.broad, conservative=claims.conservative,
                     competitive=claims.competitive, count=claims.count, owner=claims.owner)
        for key, value in fields.items():
            columns.setdefault(key, []).append(value)
        for key, value in flags.items():
            columns.setdefault(key, []).append(value[ids])
    file = output / f"{name}.npz"
    np.savez_compressed(file, **{key: np.concatenate(v) for key, v in columns.items()})
    print(name, len(views), sum(len(x) for x in columns["index"]), flush=True)
    return dict(masks_sha256=sha256_file(file), frames=views, matched_columns=list(old), points=len(valid))


def run(source, reference, output, workers):
    """沿冻结时间轴回放几何候选，统计碎片在哪一步流失。"""
    output.mkdir(parents=True, exist_ok=False)
    expected = load_json(reference / "candidates/manifest.json")
    base = sha256_file(reference / "paired/manifest.json")
    if expected["base_sha256"] != base:
        raise ValueError("配对时间轴已变更")
    fn = partial(_predict, source=source, reference=reference, output=output, expected=expected["sequences"])
    with ProcessPoolExecutor(workers) as pool:
        seq = dict(zip(NAMES, pool.map(fn, NAMES)))
    atomic_write_json(output / "manifest.json", dict(
        paired=base, candidates=sha256_file(reference / "candidates/manifest.json"), sequences=seq,
    ), indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(**vars(args))
