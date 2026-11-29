"""Offline CPU smoke suite and dataset evaluation for TreeGraphRetriever."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..causal_memory import (
    CausalMemoryLedger,
    ImmutableObservation,
    InstanceObservationLink,
)
from ..scene_delta import (
    InstanceRerankerHead,
    PairedEpisodeOutcome,
    RerankCandidateFeatures,
    evaluate_persistent_vs_cleared_episodes,
    evaluate_same_room_instance_rerank,
)
from .retriever import TreeGraphRetriever


def _build_smoke_suite() -> dict[str, Any]:
    """Runs deterministic pure-CPU verification suite of Tree+Graph+Reranker."""
    ledger = CausalMemoryLedger()

    # Submap 0 (kitchen + living doorway) -> Submap 1 (stair landing -> office)
    ledger.publish_submap_pose("submap_0", 1, np.eye(4), published_ns=100)
    T1 = np.eye(4)
    T1[0, 3] = 5.0
    ledger.publish_submap_pose("submap_1", 1, T1, published_ns=200)

    T_obs0 = np.eye(4)
    T_obs0[0, 3] = 1.0
    ledger.record_observation(
        ImmutableObservation(
            observation_id="obs_kitchen_0",
            timestamp_ns=1000,
            frame_id="1",
            submap_id="submap_0",
            T_submap_obs=T_obs0,
            rgb_ref="kf_001.png",
            depth_16bit_png_ref="kf_001_depth.png",
            feature_model_ver="siglip_v1",
            lighting_anchor="daylight",
            metadata={"room_label": "kitchen", "floor_label": "floor_1", "place_label": "kitchen_counter"},
        )
    )
    T_obs1 = np.eye(4)
    T_obs1[0, 3] = 3.0
    ledger.record_observation(
        ImmutableObservation(
            observation_id="obs_doorway_1",
            timestamp_ns=2000,
            frame_id="2",
            submap_id="submap_0",
            T_submap_obs=T_obs1,
            rgb_ref="kf_002.png",
            depth_16bit_png_ref="kf_002_depth.png",
            feature_model_ver="siglip_v1",
            lighting_anchor="daylight",
            metadata={"room_label": "hallway", "floor_label": "floor_1", "place_label": "kitchen_hallway_door"},
        )
    )
    T_obs2 = np.eye(4)
    T_obs2[1, 3] = 2.0
    ledger.record_observation(
        ImmutableObservation(
            observation_id="obs_office_2",
            timestamp_ns=3000,
            frame_id="3",
            submap_id="submap_1",
            T_submap_obs=T_obs2,
            rgb_ref="kf_003.png",
            depth_16bit_png_ref="kf_003_depth.png",
            feature_model_ver="siglip_v1",
            lighting_anchor="daylight",
            metadata={"room_label": "office", "floor_label": "floor_1", "place_label": "office_desk"},
        )
    )

    ledger.record_trajectory_step_from_poses(
        from_observation_id="obs_kitchen_0",
        to_observation_id="obs_doorway_1",
        T_world_from=T_obs0,
        T_world_to=T_obs1,
        submap_id="submap_0",
    )
    ledger.record_trajectory_step_from_poses(
        from_observation_id="obs_doorway_1",
        to_observation_id="obs_office_2",
        T_world_from=T_obs1,
        T_world_to=T1 @ T_obs2,
        submap_id="submap_1",
    )

    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_mug_0",
            instance_id="mug_ceramic_white",
            observation_id="obs_kitchen_0",
            frame_id="1",
            timestamp_ns=1000,
            learned_ns=1100,
            local_center_xyz=(0.2, 0.4, 0.8),
            local_extent_xyz=(0.12, 0.12, 0.14),
            label="ceramic mug",
            confidence=0.92,
            feature_model_ver="siglip_v1",
        )
    )
    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_chair_1",
            instance_id="chair_blue_door",
            observation_id="obs_doorway_1",
            frame_id="2",
            timestamp_ns=2000,
            learned_ns=2100,
            local_center_xyz=(0.1, 0.1, 0.4),
            local_extent_xyz=(0.6, 0.6, 0.8),
            label="blue chair",
            confidence=0.88,
            feature_model_ver="siglip_v1",
        )
    )
    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_chair_2",
            instance_id="chair_office_black",
            observation_id="obs_office_2",
            frame_id="3",
            timestamp_ns=3000,
            learned_ns=3100,
            local_center_xyz=(0.3, 0.2, 0.45),
            local_extent_xyz=(0.6, 0.6, 0.85),
            label="chair",
            confidence=0.91,
            feature_model_ver="siglip_v1",
        )
    )

    ledger.attach_appearance_embedding(
        observation_id="obs_kitchen_0",
        frame_id="1",
        feature_model_ver="siglip_v1",
        vector=(0.95, 0.10, 0.05, 0.0),
        produced_ns=1150,
        source_label="ceramic mug",
    )
    ledger.attach_appearance_embedding(
        observation_id="obs_doorway_1",
        frame_id="2",
        feature_model_ver="siglip_v1",
        vector=(0.15, 0.92, 0.25, 0.05),
        produced_ns=2150,
        source_label="blue chair",
    )
    ledger.attach_appearance_embedding(
        observation_id="obs_office_2",
        frame_id="3",
        feature_model_ver="siglip_v1",
        vector=(0.18, 0.88, 0.22, 0.04),
        produced_ns=3150,
        source_label="chair",
    )

    retriever = TreeGraphRetriever()
    retriever.sync_from_sources(ledger, as_of_ns=3500, pose_revision=1)
    # Multi-parent link: doorway instance belongs to both kitchen & hallway branches.
    if "room:kitchen" in retriever.tree._nodes and "inst:chair_blue_door" in retriever.tree._nodes:
        retriever.tree.link_parent(child_id="inst:chair_blue_door", parent_id="room:kitchen")

    # Apply a loop closure revision upgrade and confirm 0 appearance/odometry recomputation.
    T1_loop = np.eye(4)
    T1_loop[0, 3] = 4.2
    T1_loop[1, 3] = -0.3
    ledger.publish_submap_pose("submap_1", 2, T1_loop, published_ns=4000)
    retriever.sync_from_sources(ledger, as_of_ns=4500, pose_revision=2)

    res_door = retriever.retrieve(
        "blue chair",
        query_visual_vec=(0.15, 0.92, 0.25, 0.05),
        region_hints=("kitchen",),
        as_of_ns=4500,
        pose_revision=2,
        emit_deltas=True,
    )
    res_fallback = retriever.retrieve(
        "ceramic mug",
        region_hints=("nonexistent_attic_room",),
        as_of_ns=4500,
        pose_revision=2,
    )

    # Disjoint train vs unseen test cases for same-room hard-negative rerank evaluation.
    train_cases = [
        (
            [
                RerankCandidateFeatures(
                    candidate_id="train_target_red_leather_chair",
                    appearance_cosine=0.72,
                    label_match=0.80,
                    description_match=0.90,
                    process_proximity=0.85,
                    topo_relation_score=0.90,
                    extent_prior_match=0.85,
                    view_quality_score=0.85,
                ),
                RerankCandidateFeatures(
                    candidate_id="train_distractor_gray_chair",
                    appearance_cosine=0.76,
                    label_match=0.80,
                    description_match=0.20,
                    process_proximity=0.20,
                    topo_relation_score=0.10,
                    extent_prior_match=0.30,
                    view_quality_score=0.40,
                ),
            ],
            0,
        ),
        (
            [
                RerankCandidateFeatures(
                    candidate_id="train_target_desk_lamp",
                    appearance_cosine=0.68,
                    label_match=0.85,
                    description_match=0.85,
                    process_proximity=0.75,
                    topo_relation_score=0.85,
                    extent_prior_match=0.80,
                    view_quality_score=0.90,
                ),
                RerankCandidateFeatures(
                    candidate_id="train_distractor_floor_lamp",
                    appearance_cosine=0.72,
                    label_match=0.85,
                    description_match=0.15,
                    process_proximity=0.35,
                    topo_relation_score=0.20,
                    extent_prior_match=0.25,
                    view_quality_score=0.50,
                ),
            ],
            0,
        ),
    ]
    unseen_test_cases = [
        (
            [
                RerankCandidateFeatures(
                    candidate_id="unseen_target_wooden_stool",
                    appearance_cosine=0.66,
                    label_match=0.82,
                    description_match=0.91,
                    process_proximity=0.82,
                    topo_relation_score=0.87,
                    extent_prior_match=0.83,
                    view_quality_score=0.89,
                ),
                RerankCandidateFeatures(
                    candidate_id="unseen_distractor_bar_stool",
                    appearance_cosine=0.74,
                    label_match=0.82,
                    description_match=0.14,
                    process_proximity=0.22,
                    topo_relation_score=0.11,
                    extent_prior_match=0.24,
                    view_quality_score=0.38,
                ),
            ],
            0,
        ),
        (
            [
                RerankCandidateFeatures(
                    candidate_id="unseen_target_coffee_table_mug",
                    appearance_cosine=0.70,
                    label_match=0.84,
                    description_match=0.88,
                    process_proximity=0.79,
                    topo_relation_score=0.84,
                    extent_prior_match=0.86,
                    view_quality_score=0.84,
                ),
                RerankCandidateFeatures(
                    candidate_id="unseen_distractor_sink_mug",
                    appearance_cosine=0.77,
                    label_match=0.84,
                    description_match=0.18,
                    process_proximity=0.28,
                    topo_relation_score=0.15,
                    extent_prior_match=0.29,
                    view_quality_score=0.42,
                ),
            ],
            0,
        ),
    ]
    reranker = InstanceRerankerHead()
    reranker.fit_pairwise_logistic(train_cases, epochs=120)
    rerank_metrics = evaluate_same_room_instance_rerank(unseen_test_cases, reranker)

    paired = evaluate_persistent_vs_cleared_episodes(
        [
            PairedEpisodeOutcome("ep_1", True, 0.84, False, 0.0),
            PairedEpisodeOutcome("ep_2", True, 0.78, True, 0.51),
            PairedEpisodeOutcome("ep_3", True, 0.74, True, 0.62),
        ]
    )

    return {
        "mode": "smoke",
        "multi_parent_recall_top1": res_door.candidates[0].entity_id if res_door.candidates else "",
        "fallback_triggered": res_fallback.fallback_triggered,
        "fallback_top1": res_fallback.candidates[0].entity_id if res_fallback.candidates else "",
        "appearance_recompute_count": res_door.appearance_recompute_count,
        "odometry_edge_recompute_count": res_door.odometry_edge_recompute_count,
        "rerank_metrics": rerank_metrics,
        "paired_episode_metrics": paired,
        "emitted_delta_count": len(res_door.emitted_deltas),
    }


def run_tree_graph_eval(
    *,
    smoke: bool = True,
    dataset_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Runs offline Tree+Graph+Reranker evaluation for thin CLI or unit tests."""
    if smoke or dataset_path is None:
        report = _build_smoke_suite()
    else:
        payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        outcomes = [
            PairedEpisodeOutcome(
                episode_id=str(item["episode_id"]),
                persistent_success=bool(item["persistent_success"]),
                persistent_spl=float(item["persistent_spl"]),
                cleared_success=bool(item["cleared_success"]),
                cleared_spl=float(item["cleared_spl"]),
            )
            for item in payload.get("paired_episodes", [])
        ]
        report = {
            "mode": "dataset",
            "dataset_path": str(dataset_path),
            "paired_episode_metrics": evaluate_persistent_vs_cleared_episodes(outcomes),
        }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
