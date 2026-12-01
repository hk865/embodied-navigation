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
from ..hybrid_store import HybridSceneStore
from ..scene_graph import DoorwayEdge, KeyframeSceneGraph
from ..scene_delta import (
    InstanceRerankerHead,
    PairedEpisodeOutcome,
    evaluate_persistent_vs_cleared_episodes,
    evaluate_same_room_instance_rerank,
)
from .retriever import TreeGraphRetriever


def _same_room_case(room: str, label: str, offsets: tuple[float, float]):
    """Collect production retrieval features from a labelled synthetic two-object scene."""
    ledger = CausalMemoryLedger()
    ledger.publish_submap_pose(room, 1, np.eye(4), published_ns=1)
    for i, offset in enumerate(offsets):
        oid, iid = f"{room}_view_{i}", f"{room}_{label}_{i}"
        frame, stamp = str(i), 10 + i
        transform = np.eye(4)
        transform[0, 3] = offset
        ledger.record_observation(ImmutableObservation(
            oid, stamp, frame, room, T_submap_obs=transform, metadata={"room_label": room},
        ))
        ledger.attach_instance_observation(InstanceObservationLink(
            link_id=iid, instance_id=iid, observation_id=oid, frame_id=frame,
            timestamp_ns=stamp, learned_ns=stamp, local_center_xyz=(0., 0., 0.),
            local_extent_xyz=(0.4, 0.4, 0.4), confidence=0.9, label=label, feature_model_ver="smoke",
        ))
        ledger.attach_appearance_embedding(
            observation_id=oid, frame_id=frame, feature_model_ver="smoke",
            vector=(0.8, 0.6) if i == 0 else (1., 0.), produced_ns=stamp + 1,
        )
    retriever = TreeGraphRetriever()
    retriever.sync_from_sources(ledger, as_of_ns=20, pose_revision=1)
    result = retriever.retrieve(label, query_visual_vec=(1., 0.), feature_model_ver="smoke",
                                query_world_xyz=(0., 0., 0.), region_hints=(room,),
                                as_of_ns=20, pose_revision=1, max_hops=0)
    features = [candidate.features for candidate in result.candidates]
    target = f"inst:{room}_{label}_0"
    target_index = next((i for i, f in enumerate(features) if f.candidate_id == target), -1)
    return features, target_index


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

    doorway = KeyframeSceneGraph()
    doorway.doorways.append(DoorwayEdge("hallway", "kitchen", [3., 0., 0.], 0.8,
                                        ["obs_doorway_1"]))
    hybrid = HybridSceneStore(
        anchor_poses_world={"obs_doorway_1": T_obs1}, pose_revision=1,
        anchor_submaps={"obs_doorway_1": "submap_0"})
    hybrid.attach_scene_graph_skeleton(doorway)
    retriever = TreeGraphRetriever()
    retriever.sync_from_sources(ledger, hybrid_store=hybrid, hybrid_published_ns=2200,
                                as_of_ns=3500, pose_revision=1)

    def counters():
        idx = retriever.appearance_index
        graph = retriever.graph
        return dict(matrix_rows=idx.matrix_row_count, matrix_builds=idx.matrix_build_count,
                    similarity_products=idx.similarity_product_count, edge_builds=graph.edge_build_count,
                    edge_redirects=graph.edge_redirect_count,
                    odometry_recomputes=graph.odometry_edge_recompute_count,
                    appearance_recomputes=graph.appearance_recompute_count)

    initial_counts = counters()
    # Apply a loop closure revision upgrade and confirm 0 appearance/odometry recomputation.
    T1_loop = np.eye(4)
    T1_loop[0, 3] = 4.2
    T1_loop[1, 3] = -0.3
    ledger.publish_submap_pose("submap_1", 2, T1_loop, published_ns=4000)
    retriever.sync_from_sources(ledger, hybrid_store=hybrid, hybrid_published_ns=2200,
                                as_of_ns=4500, pose_revision=2)
    loop_counts = {k: v - initial_counts[k] for k, v in counters().items()}

    res_door = retriever.retrieve(
        "blue chair",
        query_visual_vec=(0.15, 0.92, 0.25, 0.05), feature_model_ver="siglip_v1",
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

    train_cases = [_same_room_case("studio", "chair", (0.1, 4.0)),
                   _same_room_case("attic", "lamp", (0.3, 3.9))]
    unseen_test_cases = [_same_room_case("office", "stool", (0.2, 3.5)),
                         _same_room_case("kitchen", "mug", (0.1, 3.8))]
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
        "evidence_scope": "synthetic CPU fixtures with online retrieval features and supplied episode outcomes",
        "construction_work": initial_counts,
        "rigid_loop_work": loop_counts,
        "doorway_memberships": {
            room: retriever.tree.prune_candidates("", region_hints=(room,), as_of_ns=4500,
                pose_revision=2).leaf_membership.get("inst:chair_blue_door", 0.)
            for room in ("kitchen", "hallway")
        },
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
