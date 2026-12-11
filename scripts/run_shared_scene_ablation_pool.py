#!/usr/bin/env python3
"""跨消融臂共享 Habitat 场景实例的高并发官方基准评测薄 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from embodied_navigation.agent.adapters.habitat_multi_arm_pool import (
    OfficialBenchmarkArmSpec,
    run_multi_arm_official_benchmark,
)
from embodied_navigation.agent.adapters.habitat_benchmark_spec import HabitatBenchmarkSpec
from embodied_navigation.agent.adapters.habitat_official_episodes import normalize_stop_gate_mode, select_episodes_from_manifest
from embodied_navigation.agent.runtime import (
    OpenCodeToolChatClient,
    build_default_deepseek_fallback,
    resolve_agent_thinking,
)
from embodied_navigation.common.llm_config import LlmClientConfig

_CHAT_CONFIG_KEYS = (
    "provider", "model", "base_url",
    "thinking_mode", "timeout_s",
    "fallback_provider", "fallback_model",
    "circuit_open_s", "sticky_session_route",
)

_ALLOWED_PLAN_KEYS = frozenset(
    {
        "arm_id",
        "benchmark",
        "episodes",
        "episodes_manifest",
        "scene_dataset",
        "scene_root",
        "output_dir",
        *_CHAT_CONFIG_KEYS,
        "vision_endpoint",
        "share_vision_cache",
        "vision_enhance_overlay",
        "vision_score_threshold",
        "vision_fuse_threshold",
        "stop_radius_m",
        "max_primitive_steps",
        "memory_carryover",
        "goat_object_category_pool",
        "stop_advances_subtask",
        "pre_stop_sensor_gate",
        "max_pre_stop_rejects",
        "stop_gate_mode",
        "reset_occupancy_per_subtask",
        "parity_profile",
        "max_context_tokens",
        "soft_compaction_tokens",
        "max_active_images",
        "max_payload_bytes",
        "image_offload_batch",
        "image_compress_max_bytes",
        "image_jpeg_quality",
        "enable_vlm_region_summary",
        "memory_backend",
        "ingest_views",
        "surround_mode",
        "max_subtask_turns",
        "map_feed_mode",
        "enable_pixel_goal",
        "approach_profile",
        "turn_angle_deg",
        "gpu_device_id",
        "seed",
        "resume",
    }
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiple Habitat official ablation arms over shared scene hosts."
    )
    parser.add_argument("--plan-json", required=True, help="JSON file describing multi-arm specs.")
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--max-concurrent-scenes", type=int, default=2)
    parser.add_argument("--max-llm-concurrency", type=int, default=20)
    parser.add_argument("--vision-timeout-s", type=float, default=30.0)
    parser.add_argument("--session-scratch-root", default="/dev/shm/embodied_nav_pool")
    return parser.parse_args(argv)


def _build_chat_client(cfg: dict[str, Any]) -> OpenCodeToolChatClient:
    provider = str(cfg.get("provider", "opencode"))
    model = str(cfg.get("model", "deepseek-v4.1-flash"))
    thinking_mode = str(cfg.get("thinking_mode", "default"))
    base_timeout_s = float(cfg.get("timeout_s", 120.0))
    base_url = str(cfg.get("base_url", "") or "").strip()
    extra_body, timeout_s, max_tokens = resolve_agent_thinking(
        model,
        thinking_mode,
        base_timeout_s=base_timeout_s,
    )
    primary = LlmClientConfig(
        provider=provider,
        base_url=(base_url or None),
        model=model,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        temperature=0.1,
        stream=True,
        extra_body=extra_body,
    )
    fb_provider = str(cfg.get("fallback_provider", "auto"))
    fb_model = str(cfg.get("fallback_model", "") or "").strip() or "deepseek-flash"
    fallbacks: list[LlmClientConfig] = []
    want_ds_fb = fb_provider == "deepseek_official" or (
        fb_provider == "auto"
        and provider in ("opencode", "opencode_go")
        and "deepseek" in model.lower()
    )
    if want_ds_fb:
        fb = build_default_deepseek_fallback(
            primary,
            thinking_mode=thinking_mode,
            model=fb_model,
            timeout_s=timeout_s,
        )
        if fb is not None:
            fallbacks.append(fb)
        elif fb_provider == "deepseek_official":
            raise SystemExit("ERROR: --fallback-provider deepseek_official missing DeepSeek key.")
        else:
            print("[WARN] --fallback-provider auto missing DeepSeek key; primary only.", file=sys.stderr)
    return OpenCodeToolChatClient(
        primary,
        fallback_configs=fallbacks,
        sticky_session_route=_strict_bool(cfg, "sticky_session_route", False, str(cfg.get("arm_id", ""))),
        circuit_open_s=float(cfg.get("circuit_open_s", 120.0)),
    )


def _strict_bool(cfg: dict[str, Any], key: str, default: bool, arm_id: str) -> bool:
    if key not in cfg:
        return default
    val = cfg[key]
    if not isinstance(val, bool):
        raise SystemExit(
            f"ERROR: arm {arm_id!r} field {key!r} must be a JSON boolean, got {type(val).__name__}: {val!r}"
        )
    return val


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan_doc = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
    if not isinstance(plan_doc, dict):
        raise SystemExit("ERROR: plan JSON root must be a JSON object.")
    unknown_top = sorted(set(plan_doc) - {"defaults", "arms"})
    if unknown_top:
        raise SystemExit(f"ERROR: unknown top-level keys in plan JSON: {unknown_top}")
    defaults: dict[str, Any] = dict(plan_doc.get("defaults") or {})
    unknown_defaults = sorted(set(defaults) - _ALLOWED_PLAN_KEYS)
    if unknown_defaults:
        raise SystemExit(f"ERROR: unknown keys in plan defaults: {unknown_defaults}")
    raw_arms = plan_doc.get("arms")
    if not isinstance(raw_arms, list) or not raw_arms:
        raise SystemExit("ERROR: plan JSON must contain a non-empty 'arms' list.")

    client_cache: dict[str, OpenCodeToolChatClient] = {}
    arm_specs: list[OfficialBenchmarkArmSpec] = []
    for idx, raw in enumerate(raw_arms):
        if not isinstance(raw, dict):
            raise SystemExit(f"ERROR: arm entry at index {idx} must be a JSON object.")
        unknown_arm = sorted(set(raw) - _ALLOWED_PLAN_KEYS)
        if unknown_arm:
            raise SystemExit(f"ERROR: unknown keys in arm[{idx}]: {unknown_arm}")
        merged = {**defaults, **raw}
        llm_key = json.dumps({k: merged.get(k) for k in _CHAT_CONFIG_KEYS}, sort_keys=True)
        if llm_key not in client_cache:
            client_cache[llm_key] = _build_chat_client(merged)

        benchmark = str(merged["benchmark"])
        arm_id = str(merged["arm_id"])
        stop_radius_m = float(merged.get("stop_radius_m", 1.0))
        max_primitive_steps = int(merged.get("max_primitive_steps", 500))
        goat_pool = _strict_bool(merged, "goat_object_category_pool", False, arm_id)
        episodes_manifest = merged.get("episodes_manifest")
        benchmark_spec = HabitatBenchmarkSpec(benchmark)
        episodes = benchmark_spec.load_episodes(
            merged["episodes"],
            stop_radius_m=stop_radius_m,
            max_primitive_steps=max_primitive_steps,
            goat_object_category_pool=goat_pool,
        )
        if episodes_manifest:
            episodes = select_episodes_from_manifest(episodes, episodes_manifest)

        arm_specs.append(
            OfficialBenchmarkArmSpec(
                arm_id=arm_id,
                episodes=episodes,
                scene_dataset_config=merged["scene_dataset"],
                output_dir=merged["output_dir"],
                chat_client=client_cache[llm_key],
                benchmark=benchmark,
                benchmark_spec=benchmark_spec,
                share_vision_cache=_strict_bool(merged, "share_vision_cache", True, arm_id),
                scene_root=merged.get("scene_root"),
                vision_endpoint=str(merged.get("vision_endpoint", "") or "").strip(),
                vision_enhance_overlay=_strict_bool(merged, "vision_enhance_overlay", True, arm_id),
                vision_score_threshold=float(merged.get("vision_score_threshold", 0.25)),
                vision_fuse_threshold=float(merged.get("vision_fuse_threshold", 0.35)),
                stop_radius_m=stop_radius_m,
                memory_carryover=_strict_bool(merged, "memory_carryover", True, arm_id),
                goat_object_category_pool=goat_pool,
                stop_advances_subtask=_strict_bool(merged, "stop_advances_subtask", True, arm_id),
                pre_stop_sensor_gate=_strict_bool(merged, "pre_stop_sensor_gate", False, arm_id),
                max_pre_stop_rejects=int(merged.get("max_pre_stop_rejects", 0)),
                stop_gate_mode=normalize_stop_gate_mode(merged.get("stop_gate_mode", "advisory")),
                reset_occupancy_per_subtask=_strict_bool(merged, "reset_occupancy_per_subtask", False, arm_id),
                parity_profile=merged.get("parity_profile"),
                max_context_tokens=int(merged.get("max_context_tokens", 1_000_000)),
                soft_compaction_tokens=int(merged.get("soft_compaction_tokens", 350_000)),
                max_active_images=(
                    None if "max_active_images" in merged and merged["max_active_images"] is None
                    else int(merged.get("max_active_images", 50))
                ),
                max_payload_bytes=(
                    None if "max_payload_bytes" in merged and merged["max_payload_bytes"] is None
                    else int(merged.get("max_payload_bytes", 14 * 1024 * 1024))
                ),
                image_offload_batch=int(merged.get("image_offload_batch", 20)),
                image_compress_max_bytes=(
                    None if "image_compress_max_bytes" in merged and merged["image_compress_max_bytes"] is None
                    else int(merged.get("image_compress_max_bytes", 200_000))
                ),
                image_jpeg_quality=int(merged.get("image_jpeg_quality", 85)),
                enable_vlm_region_summary=_strict_bool(merged, "enable_vlm_region_summary", True, arm_id),
                memory_backend=str(merged.get("memory_backend", "tree_graph")),
                ingest_views=str(merged.get("ingest_views", "surround4")),
                surround_mode=merged.get("surround_mode"),
                strict_ingest_parity=True,
                max_subtask_turns=int(merged.get("max_subtask_turns", 120)),
                map_feed_mode=str(merged.get("map_feed_mode", "compact_panel")),
                enable_pixel_goal=_strict_bool(merged, "enable_pixel_goal", True, arm_id),
                approach_profile=str(merged.get("approach_profile", "strict_viewpoint")),
                turn_angle_deg=float(merged.get("turn_angle_deg", 30.0)),
                gpu_device_id=int(merged.get("gpu_device_id", 0)),
                seed=int(merged.get("seed", 42)),
                resume=_strict_bool(merged, "resume", True, arm_id),
                episodes_manifest=episodes_manifest,
            )
        )

    t0 = time.perf_counter()
    scratch_root = str(args.session_scratch_root or "").strip() or None
    summaries = run_multi_arm_official_benchmark(
        arm_specs,
        max_workers=int(args.max_workers),
        max_concurrent_scenes=int(args.max_concurrent_scenes),
        max_llm_concurrency=int(args.max_llm_concurrency) if int(args.max_llm_concurrency) > 0 else None,
        vision_timeout_s=float(args.vision_timeout_s),
        session_scratch_root=scratch_root,
        write_arm_exit_receipts=True,
    )
    wall_s = int(round(time.perf_counter() - t0))
    failed_arms = [
        aid for aid, s in summaries.items()
        if int(s.get("episodes_crashed") or 0) > 0
        or int(s.get("episodes_completed_ok") or 0) != int(s.get("episodes_total_requested") or 0)
    ]
    print(
        json.dumps(
            {
                "status": "ok" if not failed_arms else "partial_failure",
                "arms": len(summaries),
                "failed_arms": failed_arms,
                "wall_s": wall_s,
            },
            ensure_ascii=False,
        )
    )
    return 0 if not failed_arms else 1


if __name__ == "__main__":
    sys.exit(main())
