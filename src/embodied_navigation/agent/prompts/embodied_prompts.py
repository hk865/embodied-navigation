"""Agent 层的系统提示词、停止契约格式化与事件驱动 VLM 区域摘要辅助函数。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from embodied_navigation.agent.runtime import OpenCodeToolChatClient
from embodied_navigation.common.llm_config import (
    LlmClientConfig,
    encode_image_part as _encode_image_part,
)
from embodied_navigation.localization_mapping.semantic_mapping import RegionArchiveEntry

_WITHIN_RADIUS_RE = re.compile(
    r"\b(?P<verb>approach|get)\s+within\s+(?P<radius>\d+(?:\.\d+)?)\s*m\b",
    flags=re.IGNORECASE,
)
_STOP_CLAUSE_WITHIN_RE = re.compile(
    r"\bwithin\s+(?P<radius>\d+(?:\.\d+)?)\s*m"
    r"(?=\s+(?:is\s+safe|with\s+direct\s+line\s+of\s+sight|to\s+finish|before\s+finish|and\s+call\s+finish_task))",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class StopContract:
    """按基准与逼近档位解析后的单一事实源停止契约参数（供 Prompt、Runner 与 Verifier 共用）。"""

    benchmark: str
    official_success_radius_m: float
    guided_stop_radius_m: float
    online_surface_proxy_m: float | None
    verifier_stop_radius_m: float
    approach_radius_m: float
    distance_semantics: str

    def to_prompt_dict(self) -> dict[str, Any]:
        """导出供观测报文附带的紧凑停止契约字典。"""
        return {
            "benchmark": self.benchmark,
            "official_success_radius_m": round(self.official_success_radius_m, 3),
            "guided_stop_radius_m": round(self.guided_stop_radius_m, 3),
            "online_surface_proxy_m": (
                round(self.online_surface_proxy_m, 3)
                if self.online_surface_proxy_m is not None
                else None
            ),
            "verifier_stop_radius_m": round(self.verifier_stop_radius_m, 3),
            "approach_radius_m": round(self.approach_radius_m, 3),
            "distance_semantics": self.distance_semantics,
        }


def resolve_stop_contract(
    *,
    eval_mode_label: str | None = None,
    approach_profile: str = "standard",
    stop_radius_m: float = 1.8,
) -> StopContract:
    """根据显式基准与逼近档位拆分官方成功线、在线代理表面距与门控半径（显式基准优先于档位）。"""
    mode = str(eval_mode_label or "").strip().lower()
    ap = str(approach_profile or "standard").strip().lower()
    raw_radius = float(stop_radius_m)
    if raw_radius <= 0.0:
        raw_radius = 1.8

    # 显式基准名绝对优先于 approach_profile，防止 official_hm3d_ovon + stretch_viewpoint 被误判为 GOAT
    if "goat" in mode:
        return StopContract(
            benchmark="goat",
            official_success_radius_m=0.25,
            guided_stop_radius_m=0.20,
            online_surface_proxy_m=0.60,
            verifier_stop_radius_m=min(raw_radius, 1.00),
            approach_radius_m=raw_radius,
            distance_semantics="walkable_viewpoint_0_25m",
        )
    if "ovon" in mode:
        guided = min(0.90, raw_radius)
        return StopContract(
            benchmark="ovon",
            official_success_radius_m=1.00,
            guided_stop_radius_m=guided,
            online_surface_proxy_m=guided,
            verifier_stop_radius_m=guided,
            approach_radius_m=raw_radius,
            distance_semantics="2d_horizontal_surface_or_footprint",
        )
    if "objectnav" in mode:
        guided = min(0.90, raw_radius)
        return StopContract(
            benchmark="objectnav",
            official_success_radius_m=1.00,
            guided_stop_radius_m=guided,
            online_surface_proxy_m=guided,
            verifier_stop_radius_m=guided,
            approach_radius_m=raw_radius,
            distance_semantics="2d_horizontal_surface_or_footprint",
        )
    if ap == "stretch_viewpoint":
        return StopContract(
            benchmark="goat",
            official_success_radius_m=0.25,
            guided_stop_radius_m=0.20,
            online_surface_proxy_m=0.60,
            verifier_stop_radius_m=min(raw_radius, 1.00),
            approach_radius_m=raw_radius,
            distance_semantics="walkable_viewpoint_0_25m",
        )
    return StopContract(
        benchmark="generic",
        official_success_radius_m=raw_radius,
        guided_stop_radius_m=raw_radius,
        online_surface_proxy_m=(0.92 if ap == "strict_viewpoint" else None),
        verifier_stop_radius_m=raw_radius,
        approach_radius_m=raw_radius,
        distance_semantics="standard_stop_radius",
    )


def sanitize_subtask_instruction(
    instruction: str,
    *,
    contract: StopContract,
    enable_pixel_goal: bool = True,
) -> str:
    """按基准停止契约与像素工具开关改写指令中过宽的半径表述，消除 1.8m 早停诱导。"""
    text = str(instruction or "").strip()
    if not text:
        return text

    if contract.benchmark == "goat":
        approach_tools = (
            "query_pixel_3d/goto_pixel"
            if enable_pixel_goal
            else "navigate_to(object_id=...)/maneuver"
        )

        def _replace_goat(match: re.Match[str]) -> str:
            radius = float(match.group("radius"))
            if radius > 0.25:
                return (
                    f"close in via {approach_tools} to a <=0.20-0.25 m walkable viewpoint "
                    "(official_success_radius_m=0.25 m)"
                )
            return match.group(0)

        def _replace_goat_clause(match: re.Match[str]) -> str:
            radius = float(match.group("radius"))
            if radius > 0.25:
                return (
                    "within <=0.20-0.25 m walkable viewpoint (official_success_radius_m=0.25 m)"
                )
            return match.group(0)

        cleaned = _WITHIN_RADIUS_RE.sub(_replace_goat, text)
        cleaned = _STOP_CLAUSE_WITHIN_RE.sub(_replace_goat_clause, cleaned)
        return cleaned

    if contract.benchmark in ("ovon", "objectnav"):
        def _replace_2d(match: re.Match[str]) -> str:
            radius = float(match.group("radius"))
            if radius > 1.0:
                return (
                    f"{match.group('verb')} within {contract.guided_stop_radius_m:.2f} m "
                    f"(2D horizontal surface/footprint distance; "
                    f"official_success_radius_m={contract.official_success_radius_m:.2f} m)"
                )
            return match.group(0)

        return _WITHIN_RADIUS_RE.sub(_replace_2d, text)

    return text


def build_subtask_prompt(
    *,
    subtask_index: int,
    total_subtasks: int,
    target_category: str,
    instruction: str,
    stop_radius_m: float,
    max_primitive_steps: int,
    eval_mode_label: str | None = None,
    approach_profile: str = "standard",
    enable_pixel_goal: bool = True,
    is_transition: bool = False,
    confirmed_beliefs_reset: int = 0,
    goal_modality: str = "object",
    requires_fresh_verification: bool = False,
) -> str:
    """构建首任务与跨子任务切换提示词，显式对齐基准停止契约、可用工具与重新核验纪律。"""
    contract = resolve_stop_contract(
        eval_mode_label=eval_mode_label,
        approach_profile=approach_profile,
        stop_radius_m=stop_radius_m,
    )
    sanitized_instr = sanitize_subtask_instruction(
        instruction,
        contract=contract,
        enable_pixel_goal=enable_pixel_goal,
    )
    header = (
        f"## [NEXT_TASK {subtask_index}/{total_subtasks}]"
        if is_transition
        else f"## [TASK {subtask_index}]"
    )
    lines = [header, sanitized_instr]

    if contract.benchmark == "goat":
        lines.append(
            f"Target: '{target_category}', official_success_radius_m=0.25 "
            f"(guided_stop<=0.20-0.25 m walkable viewpoint; "
            f"online_surface_proxy_m={contract.online_surface_proxy_m:.2f}, "
            f"verifier_stop_radius_m={contract.verifier_stop_radius_m:.2f}), "
            f"approach_radius_m={contract.approach_radius_m:.2f} "
            f"(coarse approach bound ONLY — NOT safe to finish!), "
            f"atomic_budget={int(max_primitive_steps)}."
        )
        if enable_pixel_goal:
            lines.append(
                "Terminal precision rule: once within 1.0 m of the confirmed target, you MUST use "
                "`query_pixel_3d` / `goto_pixel` to close in to <=0.20-0.25 m walkable viewpoint "
                "before calling `finish_task`."
            )
        else:
            lines.append(
                "Terminal precision rule: pixel tools are disabled in this run; once within 1.0 m "
                "of the confirmed target, use `navigate_to(object_id=...)` and short "
                "`maneuver(motion='forward'|'turn_left'|'turn_right', steps=...)` + "
                "`inspect_vision` steps to close in to <=0.20-0.25 m walkable viewpoint before "
                "calling `finish_task`."
            )
    elif contract.benchmark in ("ovon", "objectnav"):
        lines.append(
            f"Target: '{target_category}', "
            f"official_success_radius_m={contract.official_success_radius_m:.2f}, "
            f"guided_surface_stop_m={contract.guided_stop_radius_m:.2f}, "
            f"verifier_stop_radius_m={contract.verifier_stop_radius_m:.2f} "
            f"(2D horizontal surface/footprint distance on the same floor; never judge elevated "
            f"wall items like mirror/picture/microwave or flat carpet/rug by 3D centroid distance), "
            f"atomic_budget={int(max_primitive_steps)}."
        )
    else:
        lines.append(
            f"Target: '{target_category}', stop_radius_m={contract.verifier_stop_radius_m:.2f}, "
            f"atomic_budget={int(max_primitive_steps)}."
        )

    if is_transition:
        modality = str(goal_modality or "object").strip().lower()
        modality_note = (
            "Match the exact TARGET_REFERENCE_IMAGE instance and local surroundings"
            if modality == "image"
            else (
                "Match the exact target description, attributes, and spatial relations"
                if modality == "description"
                else f"Verify the exact '{target_category}' instance"
            )
        )
        gate_note = (
            " The runtime fresh-verification gate is ACTIVE and will reject `finish_task` until "
            "you complete at least one valid current-frame verification or motion action in this subtask."
            if requires_fresh_verification
            else ""
        )
        lines.append(
            f"Subtask switch rule: prior subtask 'confirmed' belief states have been invalidated "
            f"(reset={int(confirmed_beliefs_reset)}, demoted to 'tentative'). Topology and memory "
            f"candidates remain available for approach via `query_world('{target_category}')` and "
            f"persistent `object_id`, but you MUST perform fresh current-frame visual/spatial "
            f"verification ({modality_note}) before calling `finish_task`.{gate_note}"
        )

    return "\n".join(lines)


AGENT_RUNTIME_SYSTEM_PROMPT = (
    "## [ROLE]\n"
    "You are an autonomous embodied indoor robot powered by a persistent multi-turn memory "
    "runtime, a self-updating 3D world model, and on-demand local vision/spatial tools.\n"
    "Maintain coherent multi-turn reasoning: remember which rooms/zones you entered, what "
    "stairwells or doorways you saw on earlier frames, and hypotheses you already tested.\n\n"
    "## [OBSERVATIONS]\n"
    "Attached images when present:\n"
    "- Front RGB (when local vision segmentation is active, colored masks/boxes + metric "
    "distances like '[V1] bed 1.1m (0.89)' are overlaid directly on the image).\n"
    "- Global 2.5D Floorplan (when moved between regions or requested via query_world): shows "
    "explored floor free/occupied geometry, robot trail, geometric+semantic Region IDs "
    "(R1*:living_room, R2~:kitchen, R3*:hallway) with doorway/passage links, remembered "
    "landmarks, M* memory targets (display ranks; always track persistent object_id), "
    "S* staircase portals (magenta diamonds), and F* unexplored frontiers.\n"
    "- Global Region Memory: structured index of explored regions with primary_label, "
    "detailed_description, connected_regions, and Set-Cover minimal texture_keyframe_ids "
    "(inspect any region visually via get_evidence(region_id='R1')).\n\n"
    "## [COGNITIVE & TOOL DISCIPLINE]\n"
    "1. Exploration budget is strictly measured in Habitat atomic physical steps (500 per subtask, "
    "shown in the status footer); information tools (query_world, inspect_vision, get_evidence, "
    "update_belief) cost 0 atomic steps.\n"
    "2. Explore systematically via navigate_to(target_id='F*') toward unexplored doorways and "
    "glimpsed zones (avoid repeatedly revisiting zones marked 'inspected_closeup').\n"
    "3. Multi-floor traversal: if you see a staircase leading up or down in RGB or an S* stair "
    "portal on the floorplan, and the current floor lacks the target room/object, call "
    "navigate_to(target_id='S1') or traverse_stairs(direction='down'|'up') to move onto the "
    "adjacent floor! Do NOT stay trapped on one floor.\n"
    "4. Persistent object_id & memory discipline: check memory first via query_world(query=...) "
    "when switching tasks. ALWAYS prefer persistent `object_id` (not transient display rank "
    "`M1/M2/M3`, which renumbers across turns) in `navigate_to`, `update_belief`, and "
    "`finish_task`; inspect `resolved_object_id`, `id_reassigned_warning`, and "
    "`coordinate_drift_m` in receipts. If `query_world` reports `truncated=true` "
    "(`returned_objects < total_objects`), NEVER assume the target is absent from memory — "
    "re-query with specific keywords.\n"
    "5. High-confusion pairs & negative-evidence backoff: before trusting confusable pairs "
    "(`mirror/window`, `refrigerator/chest freezer`, `microwave/toaster`, "
    "`flower vase/decorative vase`, `island/cabinet`, `carpet/rug`, `table/desk/nightstand/dresser`), "
    "call `inspect_vision(prompts=[...], mode='disambiguate')` with BOTH target and confusors. "
    "For 'table', target genuine tables (dining/coffee/office table or desk) — NOT nightstands, "
    "dressers, cabinets, vanity units, or kitchen counters. Whenever you see negative evidence "
    "(low score, `abstain`, empty detection, conflicting label, or close-up blank/white wall), "
    "NEVER force-guess from dataset priors or self-confirm via `update_belief`: back off half a "
    "step for a wider re-shot + contrastive check (at most 1-2 turns), then confirm or refute.\n"
    "6. Active belief revision & cross-subtask reset: `update_belief` requires an explicit "
    "`status` (`'tentative'`, `'candidate'`, or `'refuted'`) and NEVER substitutes for fresh "
    "current-frame visual verification (do NOT self-write `'confirmed'`). If a verified object "
    "is NOT the target, call `update_belief(object_id=..., status='refuted', new_label=..., "
    "note=...)` immediately. On subtask switches, prior `confirmed` states are invalidated — "
    "always verify the new target on the current frame.\n"
    "7. Strict tool-receipt & action semantics:\n"
    "   - `maneuver(motion='left'|'right'|'turn_left'|'turn_right', steps=...)` rotates IN PLACE "
    "(`turn_in_place`), NOT lateral strafing; `steps` must be a strictly positive integer (`> 0`). "
    "`navigate_to` `xyz` must be a 3D numeric list `[x, y, z]`.\n"
    "   - Trust ONLY receipt values: `executed_angle_deg` (not requested angle in "
    "`scan_surroundings`), `resolved_view` & `surface_warning` (when pixel tools are enabled, "
    "never treat floor/wall/ceiling hits as the target), and `reached_goal` / "
    "`waypoint_residual_m` (do NOT mistake `partial_progress` for reaching the goal).\n"
    "   - Never mix distance fields: distinguish `candidate_surface_distance_m`, "
    "`base_to_surface_m`, `base_to_footprint_2d_m`, `base_to_horizontal_2d_m`, "
    "`base_to_anchor_3d_m` / `anchor_distance_m`, and `waypoint_residual_m`. Never treat a tiny "
    "`waypoint_residual_m` or a disabled-gate `allowed=true` as distance confirmation.\n"
    "   - If `finish_task` is rejected by a stop gate, follow its structured `next_action` "
    "(`TURN_TO_TARGET`, `STEP_BACK_TO_VISIBILITY`, `MOVE_TO_STANDOFF`, `REACQUIRE_TARGET`, "
    "`DISAMBIGUATE_TARGET`, `CHANGE_FLOOR_OR_REACQUIRE`), `terminal_guidance`, and `distances` "
    "instead of repeating identical `finish_task` calls; if `gate_state='reject_exhausted'` "
    "or `force_replan_or_abort=true`, you MUST move/replan/re-observe before any further stop "
    "attempt or the subtask will terminate.\n"
    "8. Hard vs soft stop thresholds & finish_latch: hard stop criteria are (a) current-frame "
    "identity verified, (b) distance within the active task's official/guided stop radius, and "
    "(c) same floor & visible. Frontal centering or full-object framing is ONLY a soft "
    "preference. Once hard stop criteria are met, activate `finish_latch`: perform at most 1 "
    "quick contrastive verification turn and call `finish_task` immediately — do NOT waste "
    "4-10 turns micro-adjusting framing. Once within <=0.25 m of a confirmed target, do NOT back "
    "off just for a panoramic shot (turn in place; if forced to step back for negative-evidence "
    "re-check, return to the nearest valid stand point before stopping).\n"
    "9. Zero-step guard: if `navigate_to` reports `already_at_goal=true` (0 steps), do NOT repeat "
    "the same `navigate_to`; inspect/refute/finish_task or choose a different F*/S*.\n"
    "10. Always invoke registered tools to act or answer; never hallucinate coordinates."
)


SOFT_CONFIRMATION_SYSTEM_PROMPT = (
    "## [SOFT CONFIRMATION STOP GATE]\n"
    "When `finish_task` returns `needs_confirmation=true` with "
    "`next_action=REVIEW_EVIDENCE_THEN_CONFIRM`, "
    "carefully inspect `observation_bundle`: current front RGB, enlarged target crop, reference "
    "image (for image goals), real detection scores and competing classes, measured foreground "
    "depth, geometry, and memory belief. If the object is wrong (for example a bedside table "
    "instead of a table, or color/material mismatch) or too far, move closer or continue "
    "exploring to correct the mistake. If the multi-source evidence confirms the exact target "
    "and arrival, immediately call `finish_task(confirm=true, confirmation_token=<returned_token>)` "
    "to dock; do not loop without confirming. Turning in place, moving at most 0.75 m, or "
    "unrelated map updates preserve the token; switching subtasks, moving farther, or refuting "
    "the target invalidates it.\n"
)


def precise_stop_guidance() -> str:
    """精停 profile 下系统提示与 finish_task 工具描述共用的同一段停靠口径。"""
    return (
        "Hard stop criteria: verified target identity + within required stop radius + same floor "
        "& visible (centered framing is soft/optional). After the target instance is confirmed, "
        "keep closing in toward its visible near edge while an observed walkable stand point ahead "
        "is closer. Once within <=0.25 m or at the nearest walkable stand point, Never back off or "
        "side-step just to frame the whole object, get a frontal photo, or reproduce a "
        "reference-view composition; turn in place to re-check (if forced to back off for "
        "negative-evidence re-check, return to the nearest walkable stand point before stopping). "
        "Finish latch: once hard stop criteria are met, do at most 1 contrastive verification turn "
        "and call `finish_task` immediately — do NOT spend extra turns micro-adjusting framing."
    )


def build_agent_system_prompt(
    *,
    surround_mode: str = "none",
    map_feed_mode: str = "global_only",
    enable_pixel_goal: bool = True,
    approach_profile: str = "standard",
    eval_mode_label: str | None = None,
    stop_radius_m: float | None = None,
    stop_gate_mode: str = "strict",
) -> str:
    """根据当前启用的相机/地图/PixelGoal 与基准停止契约动态构建系统提示词。"""
    extras: list[str] = []
    if stop_gate_mode == "soft_confirm":
        extras.append(SOFT_CONFIRMATION_SYSTEM_PROMPT)
    sm = str(surround_mode or "none").strip().lower()
    if sm == "separate4":
        extras.append(
            "- 360° Surround Views (separate4): you receive 4 calibrated 90° RGB cameras "
            "(front 0°, right -90°, back 180°, left +90°). Spot doorways/targets in any direction "
            "without blind turns."
        )
    elif sm == "mosaic2x2":
        extras.append(
            "- 360° Surround View (mosaic2x2): single 2x2 composite image with exact quadrant "
            "coordinates: TL=front(0°), TR=right(-90°), BL=left(+90°), BR=back(180°)."
        )
    mf = str(map_feed_mode or "global_only").strip().lower()
    if mf in ("local_and_global", "compact_panel"):
        extras.append(
            "- Local + Global Maps: alongside the Global 2.5D Floorplan, an ego-centric 2D local "
            "depth map (6.5 m radius) and compact 4-dir clearance digest (`map_digest`) are provided."
        )
    if enable_pixel_goal:
        extras.append(
            "- PixelGoal Tools: use `query_pixel_3d(pixel_xy=[x,y], view=...)` (0 steps) to measure "
            "a visible pixel using its frame_id and depth (check `resolved_view`, `hit_height_m`, "
            "`upward_facing_surface`, and `surface_warning` so floor/wall/ceiling hits are never "
            "mistaken for the object). In a mosaic use whole-attachment pixel coordinates even when "
            "naming a tile. For separate images use that attachment’s pixels. Use "
            "`goto_pixel(pixel_xy=[x,y], view=...)` to navigate directly toward a doorway, floor "
            "patch, or glimpsed object."
        )

    ap = str(approach_profile or "standard").strip().lower()
    contract = resolve_stop_contract(
        eval_mode_label=eval_mode_label,
        approach_profile=ap,
        stop_radius_m=(1.8 if stop_radius_m is None else float(stop_radius_m)),
    )
    if contract.benchmark == "goat":
        if enable_pixel_goal:
            goat_approach = (
                "Once within 1.0 m of the confirmed target, you MUST use `query_pixel_3d` / "
                "`goto_pixel` to close in to a <=0.20-0.25 m walkable viewpoint before calling `finish_task`."
            )
        else:
            goat_approach = (
                "Pixel tools are disabled in this run; once within 1.0 m of the confirmed target, "
                "use `navigate_to(object_id=...)` and short `maneuver(motion='forward'|'turn_left'|'turn_right', steps=...)` "
                "+ `inspect_vision` steps to close in to a <=0.20-0.25 m walkable viewpoint before calling `finish_task`."
            )
        extras.append(
            f"- GOAT Stop Contract (`official_success_radius_m=0.25 m`, "
            f"`online_surface_proxy_m={contract.online_surface_proxy_m:.2f} m`, "
            f"`verifier_stop_radius_m={contract.verifier_stop_radius_m:.2f} m`): NEVER treat a "
            f"coarse `approach_radius` (such as 1.80 m) as safe to finish! {goat_approach}"
        )
    elif contract.benchmark == "ovon":
        extras.append(
            f"- OVON Stop Contract (`official_success_radius_m=1.00 m`, "
            f"`guided_surface_stop_m={contract.guided_stop_radius_m:.2f} m`, "
            f"`verifier_stop_radius_m={contract.verifier_stop_radius_m:.2f} m`): judge proximity by "
            "2D horizontal surface/footprint distance (`base_to_surface_m` / "
            "`base_to_footprint_2d_m` / `base_to_horizontal_2d_m` / `candidate_surface_distance_m`) "
            "on the same floor. For elevated wall items (`mirror`, `picture`, `painting`, `window`, "
            "`microwave`, `tv`, `shelf`) and flat floor items (`carpet`, `rug`, `mat`), NEVER use "
            "3D centroid distance."
        )

    if ap == "stretch_viewpoint":
        stretch_method = (
            "via `goto_pixel` without overriding `standoff_m` so it auto-tightens to ~0.15 m "
            "within 1.50 m, or persistent `object_id`"
            if enable_pixel_goal
            else "via `navigate_to(object_id=...)` and short `maneuver(motion='forward'|'turn_left'|'turn_right', steps=...)` steps"
        )
        # 严格遵循已解析的单一事实源契约上限，避免在显式 OVON/ObjectNav 场景下用固定 0.60m 覆盖 0.90m
        stretch_cap_m = (
            float(contract.online_surface_proxy_m)
            if contract.online_surface_proxy_m is not None
            else 0.60
        )
        extras.append(
            f"- Stretch Viewpoint Approach: do NOT call `finish_task` from > {stretch_cap_m:.2f} m "
            f"away when floor space ahead is walkable. Close in right up to the target front contour "
            f"({stretch_method}) so visible foreground surface depth is <= {stretch_cap_m:.2f} m before stopping. "
            + precise_stop_guidance()
        )
    elif ap == "strict_viewpoint":
        strict_method = (
            "via `goto_pixel` without overriding `standoff_m`—~0.40 m far and auto-tightening to "
            "~0.15 m when <= 1.25 m—or persistent `object_id`"
            if enable_pixel_goal
            else "via `navigate_to(object_id=...)` and short `maneuver(motion='forward'|'turn_left'|'turn_right', steps=...)` steps"
        )
        strict_cap_m = (
            float(contract.online_surface_proxy_m)
            if contract.online_surface_proxy_m is not None
            else 0.90
        )
        extras.append(
            f"- Strict Viewpoint Approach: do NOT call `finish_task` from > {strict_cap_m:.2f} m "
            "2D horizontal surface/footprint distance when floor space ahead is walkable (for "
            "elevated wall items and flat floor rugs/carpets, use 2D horizontal surface/footprint "
            "distance rather than 3D centroid distance). Walk right up to the object's front edge "
            f"({strict_method}) before stopping. "
            + precise_stop_guidance()
        )
    elif contract.benchmark == "goat":
        extras.append("- GOAT Precision Stop Discipline: " + precise_stop_guidance())

    if not extras:
        return AGENT_RUNTIME_SYSTEM_PROMPT
    return AGENT_RUNTIME_SYSTEM_PROMPT + "\n\n## [ACTIVE PERCEPTION & PIXELGOAL EXTENSIONS]\n" + "\n".join(extras)


def _build_vlm_region_summarizer(
    base_cfg: LlmClientConfig,
    output_root: Path,
    *,
    summary_model: str = "qwen3.8-flash",
    max_calls: int = 12,
) -> Callable[[RegionArchiveEntry, Sequence[str]], tuple[str | None, str | None] | None] | None:
    """创建用于事件驱动档案更新的快速非思考后台 VLM 区域摘要器（带调用上限与 token 统计）。"""
    if not base_cfg.provider or base_cfg.provider == "mock":
        return None
    fast_model = summary_model if base_cfg.provider == "opencode" else base_cfg.model
    fast_cfg = LlmClientConfig(
        provider=base_cfg.provider,
        base_url=base_cfg.base_url,
        model=fast_model,
        api_key=base_cfg.api_key,
        timeout_s=22.0,
        max_tokens=220,
        temperature=0.1,
        supports_vision=True,
        stream=False,
        extra_body={"enable_thinking": False} if "qwen" in str(fast_model or "").lower() else None,
    )
    if not fast_cfg.api_key:
        return None
    client = OpenCodeToolChatClient(fast_cfg)
    root_resolved = output_root.resolve()
    stats = {
        "calls": 0,
        "max_calls": max(0, int(max_calls)),
        "skipped_budget": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }

    def _summarize(
        region: RegionArchiveEntry, rgb_paths: Sequence[str]
    ) -> tuple[str | None, str | None] | None:
        import json as _json

        if stats["calls"] >= stats["max_calls"]:
            stats["skipped_budget"] += 1
            return None
        parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Summarize this indoor room/region from its minimal Set-Cover keyframes.\n"
                    f"Region ID: {region.region_id} | Floor: {region.floor_id} | "
                    f"Initial label: {region.primary_label} | Clearance: {region.clearance_m:.2f}m\n"
                    f"Detected objects: {list(region.objects[:8])}\n"
                    f"Connected regions: {[c['to'] + '(' + c['to_label'] + ') via ' + c['via'] for c in region.connected_regions[:5]]}\n"
                    "Return ONLY strict JSON: "
                    '{"primary_label": "living_room|bedroom|kitchen|dining_room|bathroom|office|hallway|stairwell|lobby|closet|laundry", '
                    '"detailed_description": "2 concise factual sentences describing layout, key furniture/landmarks, visual style, and visible doorways/exits."}'
                ),
            }
        ]
        attached = 0
        for rp in rgb_paths[:3]:
            try:
                resolved = Path(rp).resolve()
                resolved.relative_to(root_resolved)
            except (OSError, ValueError):
                continue
            if not resolved.is_file():
                continue
            part = _encode_image_part(resolved, allowed_roots=[root_resolved])
            if part is not None:
                parts.append(part)
                attached += 1
        if attached == 0:
            return None
        # 发起请求前即扣减调用预算，确保网络异常/超时请求同样计入上限
        stats["calls"] += 1
        turn = client.complete_turn(
            [
                {
                    "role": "system",
                    "content": "You are a concise spatial-memory indexer. Output ONLY valid JSON.",
                },
                {"role": "user", "content": parts},
            ],
            tools=(),
        )
        usage = getattr(turn, "usage", None)
        if usage is not None:
            stats["prompt_tokens"] += max(0, int(getattr(usage, "prompt_tokens", 0) or 0))
            stats["completion_tokens"] += max(0, int(getattr(usage, "completion_tokens", 0) or 0))
        if turn.fallback or not turn.content.strip():
            return None
        txt = turn.content.strip()
        start = txt.find("{")
        end = txt.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = _json.loads(txt[start : end + 1])
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        lbl = str(parsed.get("primary_label") or "").strip() or None
        desc = str(parsed.get("detailed_description") or "").strip() or None
        return (lbl, desc) if (lbl or desc) else None

    _summarize.metrics_dict = lambda: dict(stats)  # type: ignore[attr-defined]
    return _summarize

build_vlm_region_summarizer = _build_vlm_region_summarizer
