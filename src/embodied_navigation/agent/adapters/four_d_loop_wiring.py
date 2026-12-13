"""Adapter wiring concrete Mainline 1/2/3 + 4D modules into ``FourDEmbodiedLoop``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from embodied_navigation.agent.adapters.dynanav_adapter import DynaNavAdapter
from embodied_navigation.agent.runtime.arbiter import EventDrivenTaskArbiter
from embodied_navigation.agent.runtime.four_d_embodied_loop import FourDEmbodiedLoop
from embodied_navigation.agent.runtime.loop_clearance_gate import LoopClearanceGate
from embodied_navigation.localization_mapping.semantic_mapping import (
    FourDMemoryBridge,
    FourDObjectTracker,
    FourDTrackingConfig,
    SceneDeltaStream,
    TreeGraphRetriever,
)
from embodied_navigation.perception.dynamic_lidar_filter import (
    DynamicLidarFilterConfig,
    PerPointDynamicLidarFilter,
)
from embodied_navigation.perception.dynamic_track_estimator import (
    DynamicTrackIMMTracker,
    IMMTrackerConfig,
)


def build_default_four_d_components(
    *,
    run_dir: str | Path,
    mailbox: str | Path | None = None,
    map_source=None,
    layout_port=None,
    layout_planner=None,
    layout_executor=None,
    layout_footprint=None,
    body_support_offset_m=None,
    pose_source: str = "livo_post_vio",
    run_id: str | None = None,
    arbiter: EventDrivenTaskArbiter | None = None,
    ttl_s: float = 30.0,
    step_timeout_s: float = 20.0,
    tick_hook: Callable[[], None] | None = None,
    lidar_config: DynamicLidarFilterConfig | None = None,
    imm_config: IMMTrackerConfig | None = None,
    four_d_config: FourDTrackingConfig | None = None,
) -> dict[str, Any]:
    """Instantiate concrete L2/L3/4D/L7 modules wired to the DynaNav file mailbox."""
    delta_stream = SceneDeltaStream()
    retriever = TreeGraphRetriever(delta_stream=delta_stream)
    four_d_tracker = FourDObjectTracker(config=four_d_config)
    memory_bridge = FourDMemoryBridge(delta_stream=delta_stream)
    lidar_filter = PerPointDynamicLidarFilter(config=lidar_config)
    imm_tracker = DynamicTrackIMMTracker(config=imm_config)
    adapter = DynaNavAdapter(
        run_dir,
        mailbox=mailbox,
        map_source=map_source,
        layout_port=layout_port,
        layout_planner=layout_planner,
        layout_executor=layout_executor,
        layout_footprint=layout_footprint,
        body_support_offset_m=body_support_offset_m,
        pose_source=pose_source,
        run_id=run_id,
        arbiter=arbiter,
        ttl_s=ttl_s,
        step_timeout_s=step_timeout_s,
        tick_hook=tick_hook,
    )
    return {
        "lidar_filter": lidar_filter,
        "imm_tracker": imm_tracker,
        "four_d_tracker": four_d_tracker,
        "memory_bridge": memory_bridge,
        "retriever": retriever,
        "delta_stream": delta_stream,
        "adapter": adapter,
    }


def build_four_d_embodied_loop(
    run_dir: str | Path,
    *,
    mailbox: str | Path | None = None,
    map_source=None,
    layout_port=None,
    layout_planner=None,
    layout_executor=None,
    layout_footprint=None,
    body_support_offset_m=None,
    pose_source: str = "livo_post_vio",
    run_id: str | None = None,
    clearance_gate: LoopClearanceGate | None = None,
    arbiter: EventDrivenTaskArbiter | None = None,
    lidar_config: DynamicLidarFilterConfig | None = None,
    imm_config: IMMTrackerConfig | None = None,
    four_d_config: FourDTrackingConfig | None = None,
    ttl_s: float = 30.0,
    step_timeout_s: float = 20.0,
    tick_hook: Callable[[], None] | None = None,
) -> FourDEmbodiedLoop:
    """Build a ready-to-run ``FourDEmbodiedLoop`` with concrete Mainline 1/2/3/4D modules."""
    arb = arbiter or EventDrivenTaskArbiter()
    comps = build_default_four_d_components(
        run_dir=run_dir,
        mailbox=mailbox,
        map_source=map_source,
        layout_port=layout_port,
        layout_planner=layout_planner,
        layout_executor=layout_executor,
        layout_footprint=layout_footprint,
        body_support_offset_m=body_support_offset_m,
        pose_source=pose_source,
        run_id=run_id,
        arbiter=arb,
        ttl_s=ttl_s,
        step_timeout_s=step_timeout_s,
        tick_hook=tick_hook,
        lidar_config=lidar_config,
        imm_config=imm_config,
        four_d_config=four_d_config,
    )
    loop = FourDEmbodiedLoop(
        run_dir=run_dir,
        mailbox=mailbox,
        pose_source=pose_source,
        run_id=run_id,
        clearance_gate=clearance_gate,
        arbiter=arb,
        ttl_s=ttl_s,
        step_timeout_s=step_timeout_s,
        tick_hook=tick_hook,
        **comps,
    )
    loop.adapter.layout_route_dispatch = loop.dispatch_goal
    return loop


FourDEmbodiedLoop.set_default_components_builder(build_default_four_d_components)
