#!/usr/bin/env python3
"""Offline CLI comparing local Mesh first-hit occlusion vs voxel-ray & depth-reproj."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.semantic_mapping import (
    CandidateOcclusionInput,
    CausalDepthView,
    CausalVoxelRaycaster,
    HybridSceneStore,
    OcclusionPairSample,
    evaluate_occlusion_rerank_benchmark,
)


def _load_dataset(path: Path) -> tuple[
    list[OcclusionPairSample],
    np.ndarray,
    list[str],
    list[str],
    dict[str, np.ndarray],
    list[CausalDepthView],
]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    poses = {
        str(k): np.asarray(v, dtype=np.float64).reshape(4, 4)
        for k, v in raw["obs_poses_world"].items()
    }
    pts_w = np.asarray(raw["points_world"], dtype=np.float64).reshape(-1, 3)
    obs_ids = [str(x) for x in raw["observation_ids"]]
    submap_ids = [str(x) for x in raw["submap_ids"]]

    views: list[CausalDepthView] = []
    for v in raw.get("causal_depth_views", []):
        views.append(
            CausalDepthView(
                observation_id=str(v["observation_id"]),
                timestamp_ns=int(v["timestamp_ns"]),
                T_world_body=np.asarray(v["T_world_body"], dtype=np.float64).reshape(4, 4),
                depth_m=np.asarray(v["depth_m"], dtype=np.float32),
                hfov_deg=float(v.get("hfov_deg", 90.0)),
                camera_height_m=float(v.get("camera_height_m", 0.88)),
            )
        )

    samples: list[OcclusionPairSample] = []
    for s in raw["samples"]:
        cands = tuple(
            CandidateOcclusionInput(
                candidate_id=str(c["candidate_id"]),
                instance_id=str(c["instance_id"]),
                target_xyz_w=tuple(float(x) for x in c["target_xyz_w"]),
                patch_score=float(c["patch_score"]),
                gt_visible=bool(c["gt_visible"]),
                target_entity_id=c.get("target_entity_id"),
            )
            for c in s["candidates"]
        )
        samples.append(
            OcclusionPairSample(
                sample_id=str(s["sample_id"]),
                query_timestamp_ns=int(s["query_timestamp_ns"]),
                viewpoint_origin_w=tuple(float(x) for x in s["viewpoint_origin_w"]),
                gt_instance_id=str(s["gt_instance_id"]),
                candidates=cands,
            )
        )
    return samples, pts_w, obs_ids, submap_ids, poses, views


def _build_smoke_benchmark() -> tuple[
    list[OcclusionPairSample],
    np.ndarray,
    list[str],
    list[str],
    dict[str, np.ndarray],
    list[CausalDepthView],
]:
    """Deterministic two-room synthetic benchmark with wall occlusion & visible target."""
    g = np.arange(-2.5, 2.51, 0.12)
    xx, yy = np.meshgrid(g, g)
    floor = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    ceil = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 2.8)])
    wy, wz = np.meshgrid(np.arange(-2.5, 2.51, 0.10), np.arange(0.15, 2.65, 0.10))
    wall = np.column_stack([np.zeros(wy.size), wy.ravel(), wz.ravel()])
    pts_w = np.vstack([floor, ceil, wall])

    poses = {"obs_0": np.eye(4, dtype=np.float64)}
    obs_ids = ["obs_0"] * len(pts_w)
    submap_ids = ["submap_0"] * len(pts_w)

    T_view = np.eye(4, dtype=np.float64)
    T_view[:3, 3] = [-1.5, 0.0, 0.0]
    depth = np.full((64, 64), 4.0, dtype=np.float32)
    views = [
        CausalDepthView(
            observation_id="obs_0",
            timestamp_ns=1_000_000,
            T_world_body=T_view,
            depth_m=depth,
        )
    ]

    samples = [
        OcclusionPairSample(
            sample_id="smoke_wall_sep",
            query_timestamp_ns=2_000_000,
            viewpoint_origin_w=(-1.5, 0.0, 0.8),
            gt_instance_id="chair_near",
            candidates=(
                CandidateOcclusionInput(
                    candidate_id="c_behind_wall",
                    instance_id="chair_behind_wall",
                    target_xyz_w=(1.5, 0.0, 0.8),
                    patch_score=0.95,
                    gt_visible=False,
                ),
                CandidateOcclusionInput(
                    candidate_id="c_visible",
                    instance_id="chair_near",
                    target_xyz_w=(-0.5, 0.4, 0.8),
                    patch_score=0.82,
                    gt_visible=True,
                ),
            ),
        )
    ]
    return samples, pts_w, obs_ids, submap_ids, poses, views


def run_eval(
    *,
    dataset: Path | None = None,
    output: Path | None = None,
    smoke: bool = False,
    top_k: int = 20,
) -> dict[str, Any]:
    if dataset is not None:
        samples, pts_w, obs_ids, submap_ids, poses, views = _load_dataset(dataset)
    elif smoke:
        samples, pts_w, obs_ids, submap_ids, poses, views = _build_smoke_benchmark()
    else:
        raise ValueError("Specify --dataset <json> or --smoke")

    hybrid = HybridSceneStore.build_from_point_observations(
        points_world=pts_w,
        observation_ids=obs_ids,
        submap_ids=submap_ids,
        obs_poses_world=poses,
    )
    voxel_rc = CausalVoxelRaycaster(pts_w, voxel_m=0.10)
    report = evaluate_occlusion_rerank_benchmark(
        samples,
        voxel_raycaster=voxel_rc,
        causal_views=views,
        hybrid_store=hybrid,
        top_k=top_k,
    )
    report["hybrid_compression_stats"] = hybrid.compression_stats()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate mesh first-hit vs voxel/depth occlusion reranking.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to frozen occlusion benchmark JSON.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output report path.")
    parser.add_argument("--smoke", action="store_true", help="Run built-in synthetic smoke benchmark.")
    parser.add_argument("--top-k", type=int, default=20, help="Top-K candidates per query.")
    args = parser.parse_args(argv)

    report = run_eval(dataset=args.dataset, output=args.output, smoke=args.smoke, top_k=args.top_k)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
