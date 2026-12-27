"""工具规范声明及 EmbodiedAgentRuntime 工具集组装逻辑。"""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

from embodied_navigation.agent.contracts.fast_harness import (
    ExternalQueryPort,
    MemoryAnchorRecord,
    OcrBackend,
)
from embodied_navigation.agent.contracts.world import MemoryWorldPort
from embodied_navigation.agent.prompts.embodied_prompts import precise_stop_guidance
from embodied_navigation.agent.runtime import ToolCall, ToolResult, ToolSpec
from embodied_navigation.agent.tools.embodied_tools.commonsense import build_commonsense_tools
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext, ToolContext
from embodied_navigation.agent.tools.embodied_tools.four_d_curation import build_four_d_curation_tools
from embodied_navigation.agent.tools.embodied_tools.memory_vision import (
    handle_finish_task,
    handle_get_evidence,
    handle_inspect_vision,
    handle_observe_landmark,
    handle_query_world,
    handle_update_belief,
)
from embodied_navigation.agent.tools.embodied_tools.navigation import (
    handle_goto_pixel,
    handle_maneuver,
    handle_navigate_to,
    handle_query_pixel_3d,
    handle_scan_surroundings,
    handle_traverse_stairs,
)
from embodied_navigation.agent.tools.observation_views import (
    ObservationFrameStore,
    normalize_approach_profile,
    normalize_map_feed_mode,
    normalize_surround_mode,
)


def _has_commonsense_hooks(ctx: MemoryToolContext) -> bool:
    """判断记忆上下文是否显式挂载了任意常识扩展钩子。"""
    return any(
        getattr(ctx, attr, None) is not None
        for attr in ("ocr_backend", "external_query_port", "anchor_query_fn", "record_anchor_fn")
    )


def build_world_memory_tools(
    ctx: MemoryToolContext,
    *,
    include_commonsense_tools: bool | None = None,
    include_four_d_curation_tools: bool | None = None,
):
    """将检索、证据读取、实例信念与观测分割绑定到同一个世界。"""
    tools = [
        (
            ToolSpec(
                name="inspect_vision",
                description=(
                    "Run local open-vocabulary SAM 3 pixel segmentation + depth grounding on the "
                    "current front RGB with custom prompts (target + confusable classes + distractors) "
                    "returning candidate_scores distributions and 3D distances."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "prompts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Contrastive concepts to test simultaneously (2..10 short phrases).",
                        },
                        "mode": {"type": "string", "enum": ["disambiguate", "segment"], "default": "disambiguate"},
                    },
                    "required": ["prompts"],
                },
            ),
            partial(handle_inspect_vision, ctx),
        ),
        (
            ToolSpec(
                name="query_world",
                description=(
                    "Query the L0-L3 spatial memory (SigLIP + text + negative zone coverage) for "
                    "compact Top-K remembered objects (with persistent object_id and verification_state), "
                    "rooms/L3 frames, and optionally attach the global floorplan or ego-centric 2D local depth map. "
                    "If truncated=true, retry with specific keywords rather than assuming absence."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                        "include_floorplan": {"type": "boolean", "default": False},
                        "include_local_map": {"type": "boolean", "default": False},
                        "as_of_ns": {"type": "integer", "minimum": 0},
                        "pose_revision": {"type": "integer", "minimum": 0},
                    },
                    "required": ["query"],
                },
            ),
            partial(handle_query_world, ctx),
        ),
        (
            ToolSpec(
                name="get_evidence",
                description=(
                    "Attach raw historical L3 keyframe RGB(s) by keyframe_id OR by region_id "
                    "(returns that region's Set-Cover minimal texture keyframes + detailed summary)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "keyframe_id": {"type": "string"},
                        "region_id": {
                            "type": "string",
                            "description": "Region ID like 'R1' to inspect its texture keyframes.",
                        },
                    },
                },
            ),
            partial(handle_get_evidence, ctx),
        ),
        (
            ToolSpec(
                name="update_belief",
                description=(
                    "Update agent belief ('tentative', 'candidate', or 'refuted') on a memory object "
                    "by persistent object_id (preferred; legacy M1/M2 rejected if reassigned) or label "
                    "the current functional Zone. Explicit status is required; records "
                    "verification_source='agent_belief' without overwriting sensor verification; "
                    "unverified candidates cannot be refuted or self-confirmed."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "object_id": {
                            "type": "string",
                            "description": "Preferred persistent object_id (e.g. 'obj_0001'); legacy M1/M2 accepted when unchanged.",
                        },
                        "target_id": {
                            "type": "string",
                            "description": "Optional alias for persistent object_id or legacy candidate rank.",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["tentative", "candidate", "refuted"],
                            "description": "Required explicit belief status ('candidate' maps to 'tentative'; 'refuted' requires prior sensor verification).",
                        },
                        "new_label": {"type": "string"},
                        "note": {"type": "string"},
                        "zone_type": {"type": "string"},
                    },
                    "required": ["status"],
                },
            ),
            partial(handle_update_belief, ctx),
        ),
    ]
    should_register_commonsense = (
        _has_commonsense_hooks(ctx)
        if include_commonsense_tools is None
        else bool(include_commonsense_tools)
    )
    if should_register_commonsense:
        tools.extend(build_commonsense_tools(ctx))
    should_register_curation = (
        getattr(ctx, "curation_ledger", None) is not None
        if include_four_d_curation_tools is None
        else bool(include_four_d_curation_tools)
    )
    if should_register_curation:
        tools.extend(build_four_d_curation_tools(ctx))
    for _, handler in tools:
        setattr(handler, "_rank_snapshot_daemon", ctx.daemon)
    return tools


def build_agent_tools(
    *,
    daemon: MemoryWorldPort,
    active_target_getter: Callable[[], str],
    step_goal_fn: Callable[[Sequence[float]], dict[str, Any]],
    step_primitives_fn: Callable[[str, int], dict[str, Any]],
    step_stairs_fn: Callable[[str, Sequence[float] | None], dict[str, Any]] | None = None,
    record_zone_annotation_fn: Callable[[str, str], None] | None = None,
    surround_mode: str = "none",
    map_feed_mode: str = "global_only",
    enable_pixel_goal: bool = True,
    hfov_deg: float = 90.0,
    approach_profile: str = "standard",
    turn_step_deg: float = 30.0,
    frame_store: ObservationFrameStore | None = None,
    prior_object_ids: Collection[str] = (),
    ocr_backend: OcrBackend | None = None,
    external_query_port: ExternalQueryPort | None = None,
    anchor_query_fn: Callable[..., list[dict[str, Any]]] | None = None,
    record_anchor_fn: Callable[[MemoryAnchorRecord], Any] | None = None,
    max_external_queries: int = 3,
    include_commonsense_tools: bool | None = None,
    curation_ledger: Any | None = None,
    include_four_d_curation_tools: bool | None = None,
) -> list[tuple[ToolSpec, Callable[[ToolCall], ToolResult]]]:
    """根据注入的观测端口与运动执行器组装具身工具。"""
    out_root = daemon.output_dir.resolve()
    frames_dir = Path(getattr(daemon, "frames_dir", out_root / "frames"))
    surround_norm = normalize_surround_mode(surround_mode)
    map_feed_norm = normalize_map_feed_mode(map_feed_mode)
    approach_norm = normalize_approach_profile(approach_profile)
    cam_hfov_deg = float(hfov_deg)
    if not 0.0 < cam_hfov_deg < 180.0:
        raise ValueError("hfov_deg must lie between 0 and 180 degrees")
    turn_step_val = float(turn_step_deg)
    if not math.isfinite(turn_step_val) or not 0.0 < turn_step_val <= 120.0:
        raise ValueError(f"turn_step_deg must lie in (0, 120], got {turn_step_deg!r}")

    ctx = ToolContext(
        daemon=daemon,
        active_target_getter=active_target_getter,
        step_goal_fn=step_goal_fn,
        step_primitives_fn=step_primitives_fn,
        step_stairs_fn=step_stairs_fn,
        record_zone_annotation_fn=record_zone_annotation_fn,
        out_root=out_root,
        frames_dir=frames_dir,
        surround_norm=surround_norm,
        map_feed_norm=map_feed_norm,
        approach_norm=approach_norm,
        cam_hfov_deg=cam_hfov_deg,
        turn_step_val=turn_step_val,
        frame_store=frame_store,
        prior_object_ids=prior_object_ids,
        enable_pixel_goal=enable_pixel_goal,
        ocr_backend=ocr_backend,
        external_query_port=external_query_port,
        anchor_query_fn=anchor_query_fn,
        record_anchor_fn=record_anchor_fn,
        max_external_queries=max_external_queries,
        curation_ledger=curation_ledger,
    )

    finish_description = (
        "Immediately end the current subtask. For ObjectNav, consider visibility and "
        "stop_radius_m on the same floor. For map_report/eqa, provide summary and evidence_ids."
    )
    if approach_norm != "standard":
        finish_description = f"{finish_description} {precise_stop_guidance()}"

    tools_list: list[tuple[ToolSpec, Callable[[ToolCall], ToolResult]]] = [
        (
            ToolSpec(
                name="navigate_to",
                description=(
                    "Navigate toward a persistent memory object_id (preferred; M1/M2 ranks re-sort "
                    "every turn), frontier candidate (F1..F*), staircase portal (S1..S*), legacy "
                    "memory rank (M1..M*), or 3D [x, y, z] coordinate along the walkable NavMesh."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "object_id": {
                            "type": "string",
                            "description": (
                                "Preferred persistent object_id (e.g. 'obj_0001') for memory targets; "
                                "stable across turns unlike volatile M1/M2 ranks."
                            ),
                        },
                        "target_id": {
                            "type": "string",
                            "description": (
                                "Persistent object_id (preferred), frontier 'F1', stair portal 'S1', "
                                "or legacy rank 'M1'."
                            ),
                        },
                        "xyz": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Optional 3D [x, y, z] coordinates in meters (2D lists are rejected).",
                        },
                        "reason": {"type": "string"},
                    },
                },
            ),
            partial(handle_navigate_to, ctx),
        ),
        (
            ToolSpec(
                name="scan_surroundings",
                description=(
                    f"Turn in place ({int(round(turn_step_val))}..120 deg, quantized to multiples of "
                    f"{int(round(turn_step_val))} deg) to reveal hidden objects, doorways, or stairs. "
                    "Use returned executed_angle_deg and yaw_deg for true heading."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["left", "right"]},
                        "angle_deg": {"type": "number", "default": 60},
                        "reason": {"type": "string"},
                    },
                    "required": ["direction"],
                },
            ),
            partial(handle_scan_surroundings, ctx),
        ),
        (
            ToolSpec(
                name="maneuver",
                description=(
                    "Take 1..16 positive atomic steps: 'forward' translates forward (negative/zero "
                    "steps are rejected; no reverse); 'turn_left'/'turn_right' (and aliases "
                    "'left'/'right') TURN IN PLACE (rotation only, NOT lateral strafe)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "motion": {
                            "type": "string",
                            "enum": ["forward", "turn_left", "turn_right", "left", "right"],
                            "description": (
                                "forward = translate forward (positive steps only); "
                                "turn_left/left and turn_right/right = turn_in_place (NOT lateral strafe)."
                            ),
                        },
                        "steps": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 16,
                            "description": "Strict JSON integer in [1, 16] (<=0, >16, strings, and booleans are rejected).",
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["motion", "steps"],
                },
            ),
            partial(handle_maneuver, ctx),
        ),
        *build_world_memory_tools(
            ctx,
            include_commonsense_tools=include_commonsense_tools,
            include_four_d_curation_tools=include_four_d_curation_tools,
        ),
        (
            ToolSpec(
                name="finish_task",
                description=finish_description,
                parameters={
                    "type": "object",
                    "properties": {
                        "result_type": {
                            "type": "string",
                            "enum": ["arrived", "map_report", "eqa_answer"],
                            "default": "arrived",
                        },
                        "object_id": {
                            "type": "string",
                            "description": (
                                "Preferred persistent object_id of the reached target object "
                                "(stable across turns; preferred over volatile M1/M2)."
                            ),
                        },
                        "target_object_id": {
                            "type": "string",
                            "description": "Optional alias for persistent object_id of the reached target.",
                        },
                        "target_id": {
                            "type": "string",
                            "description": "Optional legacy candidate rank (e.g. 'M1') or persistent object_id.",
                        },
                        "target_label": {"type": "string"},
                        "summary": {"type": "string"},
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    },
                },
            ),
            partial(handle_finish_task, ctx),
        ),
    ]
    if step_stairs_fn is not None:
        tools_list.insert(
            1,
            (
                ToolSpec(
                    name="traverse_stairs",
                    description=(
                        "Ascend or descend a nearby staircase to reach an adjacent floor along "
                        "the walkable NavMesh. Call when you see stairs or want to explore another floor."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "direction": {
                                "type": "string",
                                "enum": ["down", "up"],
                                "description": "Whether to go 'down' or 'up' the staircase.",
                            },
                            "xy": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "Optional [x, y] stair anchor near the visible stairwell.",
                            },
                            "reason": {"type": "string"},
                        },
                        "required": ["direction"],
                    },
                ),
                partial(handle_traverse_stairs, ctx),
            ),
        )
    if enable_pixel_goal:
        tools_list.extend(
            [
                (
                    ToolSpec(
                        name="query_pixel_3d",
                        description=(
                            "Backproject a pixel [x, y] from an observed RGB view ('front', 'right', "
                            "'back', 'left', or 'mosaic') using the source frame depth into metric 3D world "
                            "coordinates, horizontal distance, and body-relative bearing (0 atomic steps)."
                        ),
                        parameters={
                            "type": "object",
                            "properties": {
                                "frame_id": {"type": "string", "description": "Source attachment frame_id. Coordinates refer to the whole transmitted attachment."},
                                "pixel_xy": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "description": "2D [x, y] coordinate in image pixels (or [0..1] when normalized=true).",
                                },
                                "view": {
                                    "type": "string",
                                    "enum": ["front", "right", "back", "left", "mosaic", "auto"],
                                    "default": "auto",
                                },
                                "normalized": {"type": "boolean", "default": False},
                            },
                            "required": ["pixel_xy"],
                        },
                    ),
                    partial(handle_query_pixel_3d, ctx),
                ),
                (
                    ToolSpec(
                        name="goto_pixel",
                        description=(
                            "Navigate along the walkable NavMesh toward the 3D point seen at pixel "
                            "[x, y] in an observed RGB view ('front', 'right', 'back', 'left', or 'mosaic') "
                            "using the source frame depth backprojection with automatic obstacle standoff."
                        ),
                        parameters={
                            "type": "object",
                            "properties": {
                                "frame_id": {"type": "string", "description": "Source attachment frame_id. Coordinates refer to the whole transmitted attachment."},
                                "pixel_xy": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "description": "2D [x, y] coordinate in image pixels (or [0..1] when normalized=true).",
                                },
                                "view": {
                                    "type": "string",
                                    "enum": ["front", "right", "back", "left", "mosaic", "auto"],
                                    "default": "auto",
                                },
                                "normalized": {"type": "boolean", "default": False},
                                "standoff_m": {
                                    "type": "number",
                                    "description": (
                                        "Optional standoff in meters before elevated surfaces. Under "
                                        "viewpoint profiles omit it so the automatic per-range limit "
                                        "applies; explicit values are clamped to that limit."
                                    ),
                                },
                                "reason": {"type": "string"},
                            },
                            "required": ["pixel_xy"],
                        },
                    ),
                    partial(handle_goto_pixel, ctx),
                ),
            ]
        )
    if not (daemon.vision_has_seg and daemon.vision_backend == "sam3"):
        tools_list.append(
            (
                ToolSpec(
                    name="observe_landmark",
                    description=(
                        "Ground a visible object along a camera-relative horizontal bearing (0=ahead, "
                        "+left, -right) using live depth raycast into 3D memory."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "bearing_deg": {"type": "number", "default": 0.0},
                        },
                        "required": ["label"],
                    },
                ),
                partial(handle_observe_landmark, ctx),
            )
        )
    # 在每个已注册处理器上挂载 daemon 引用，供 runtime 批级展示槽快照自动发现与冻结/提交
    for _spec, handler in tools_list:
        setattr(handler, "_rank_snapshot_daemon", daemon)
    return tools_list
