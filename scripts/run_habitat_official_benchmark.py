#!/usr/bin/env python3
"""用于以 5 路场景并发评测官方 Habitat .json.gz 基准数据集的精简 CLI 入口。"""

from __future__ import annotations

import argparse
import json
import sys

from embodied_navigation.agent import (
    OFFICIAL_BENCHMARKS,
    OpenCodeToolChatClient,
    build_default_deepseek_fallback,
    export_episodes_manifest,
    load_official_episodes,
    resolve_agent_thinking,
    run_official_benchmark,
    sample_stratified_episodes,
    select_episodes_from_manifest,
)
from embodied_navigation.agent.adapters.habitat_official_episodes import normalize_stop_gate_mode
from embodied_navigation.agent.tools import (
    APPROACH_PROFILES,
    INGEST_VIEW_MODES,
    MAP_FEED_MODES,
    MEMORY_BACKENDS,
    SURROUND_MODES,
    resolve_ingest_and_surround_modes,
)
from embodied_navigation.agent.tools.habitat_scorer import BENCHMARK_PROFILES
from embodied_navigation.common.llm_config import LlmClientConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ObjectNav v2 / HM3D-OVON / GOAT-Bench .json.gz episodes with 5-way per-scene concurrency."
    )
    parser.add_argument("--benchmark", choices=OFFICIAL_BENCHMARKS, required=True)
    parser.add_argument("--parity-profile", choices=sorted(BENCHMARK_PROFILES),
                        help=(
                            "Headline scoring profile. ObjectNav defaults to hm3d_objectnav_v2 (0.25 m); "
                            "pass --parity-profile objectnav_v2_stretch for Stretch (0.1 m)."
                        ))
    parser.add_argument("--goat-object-category-pool", action="store_true",
                        help=(
                            "Accept every instance in the GOAT object task category only; "
                            "image and language/description tasks remain bound to their target instance."
                        ))
    parser.add_argument("--stop-advances-subtask", action="store_true",
                        help="Advance the sequential task at its first STOP.")
    parser.add_argument("--pre-stop-sensor-gate", action="store_true",
                        help="兼容旧命令；停止决策由 Agent 自主完成。")
    parser.add_argument("--max-pre-stop-rejects", type=int, default=0,
                        help="兼容旧命令；停止调用直接结束当前子任务。")
    parser.add_argument("--stop-gate-mode", type=normalize_stop_gate_mode, default="advisory",
                        help="纯提醒模式，兼容 strict 和 soft_confirm 旧参数。")
    parser.add_argument("--reset-occupancy-per-subtask", action="store_true",
                        help="Start each subtask with a fresh occupancy map.")
    parser.add_argument("--episodes", required=True, help="Path to .json.gz file or dataset directory.")
    parser.add_argument("--scene-dataset", required=True, help="Path to .scene_dataset_config.json.")
    parser.add_argument("--scene-root", default="", help="Optional HM3D scene root for relative scene_id.")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--memory-backend", choices=MEMORY_BACKENDS, default="legacy")
    parser.add_argument("--ingest-views", choices=INGEST_VIEW_MODES, default="front")
    parser.add_argument("--episodes-manifest", default="")
    parser.add_argument("--freeze-episodes-manifest", action="store_true", default=False)
    parser.add_argument("--provider", default="opencode")
    parser.add_argument("--base-url", default="", help="Optional OpenAI-compatible base URL override.")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument(
        "--fallback-provider",
        choices=("auto", "none", "deepseek_official"),
        default="auto",
    )
    parser.add_argument("--fallback-model", default="deepseek-flash")
    parser.add_argument("--sticky-session-route", action="store_true", help="每个会话优先沿用已成功服务的路由")
    parser.add_argument("--circuit-open-s", type=float, default=120.0)
    parser.add_argument(
        "--thinking-mode",
        choices=("disabled", "default", "medium", "high", "enabled"),
        default="default",
    )
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--vision-endpoint", default="")
    parser.add_argument("--no-vision-overlay", action="store_true", default=False)
    parser.add_argument("--vision-score-threshold", type=float, default=0.25)
    parser.add_argument("--vision-fuse-threshold", type=float, default=0.35)
    parser.add_argument("--stop-radius-m", type=float, default=1.0)
    parser.add_argument("--max-primitive-steps", type=int, default=500)
    parser.add_argument("--max-subtask-turns", type=int, default=120)
    parser.add_argument("--concurrent-workers", type=int, default=5)
    parser.add_argument("--scenes", nargs="*", default=[])
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--episodes-per-scene", type=int, default=0)
    parser.add_argument("--no-memory-carryover", action="store_true", default=False)
    parser.add_argument("--no-vlm-region-summary", action="store_true", default=False)
    parser.add_argument("--surround-mode", choices=SURROUND_MODES, default=None)
    parser.add_argument("--map-feed-mode", choices=MAP_FEED_MODES, default="local_and_global")
    parser.add_argument("--no-pixel-goal", action="store_true", default=False)
    parser.add_argument("--approach-profile", choices=APPROACH_PROFILES, default="strict_viewpoint")
    parser.add_argument("--turn-angle-deg", type=float, default=30.0)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--gpu-device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.freeze_episodes_manifest:
        if not str(args.episodes_manifest or "").strip():
            raise SystemExit("ERROR: --freeze-episodes-manifest requires --episodes-manifest.")
        all_eps = load_official_episodes(
            args.episodes,
            benchmark=args.benchmark,
            stop_radius_m=float(args.stop_radius_m),
            max_primitive_steps=int(args.max_primitive_steps),
            goat_object_category_pool=args.goat_object_category_pool,
            scenes=args.scenes or None,
        )
        sampled = sample_stratified_episodes(
            all_eps,
            max_episodes=(int(args.max_episodes) if int(args.max_episodes) > 0 else None),
            episodes_per_scene=(
                int(args.episodes_per_scene) if int(args.episodes_per_scene) > 0 else None
            ),
            seed=int(args.seed),
        )
        out_manifest = export_episodes_manifest(
            sampled,
            args.episodes_manifest,
            seed=int(args.seed),
            metadata={"benchmark": args.benchmark, "scenes": list(args.scenes or [])},
            parity_profile=args.parity_profile,
        )
        print(json.dumps({"episodes_manifest": str(out_manifest), "count": len(sampled)}, ensure_ascii=False, indent=2))
        return 0

    if not str(args.output_dir or "").strip():
        raise SystemExit("ERROR: --output-dir is required unless --freeze-episodes-manifest is set.")
    ingest_views, surround_mode = resolve_ingest_and_surround_modes(
        args.ingest_views, args.surround_mode, strict_match=True
    )

    extra_body, timeout_s, max_tokens = resolve_agent_thinking(
        args.model,
        args.thinking_mode,
        base_timeout_s=args.timeout_s,
    )
    cfg = LlmClientConfig(
        provider=args.provider,
        base_url=(str(args.base_url or "").strip() or None),
        model=args.model,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        temperature=0.1,
        stream=True,
        extra_body=extra_body,
    )
    fallbacks: list[LlmClientConfig] = []
    want_ds_fb = args.fallback_provider == "deepseek_official" or (
        args.fallback_provider == "auto"
        and args.provider in ("opencode", "opencode_go")
        and "deepseek" in str(args.model or "").lower()
    )
    if want_ds_fb:
        fb = build_default_deepseek_fallback(
            cfg,
            thinking_mode=args.thinking_mode,
            model=args.fallback_model,
            timeout_s=timeout_s,
        )
        if fb is not None:
            fallbacks.append(fb)
        elif args.fallback_provider == "deepseek_official":
            raise SystemExit("ERROR: --fallback-provider deepseek_official missing DeepSeek key.")
        else:
            print("[WARN] --fallback-provider auto missing DeepSeek key; primary only.", file=sys.stderr)

    chat_client = OpenCodeToolChatClient(
        cfg,
        fallback_configs=fallbacks,
        circuit_open_s=float(args.circuit_open_s),
        sticky_session_route=args.sticky_session_route,
    )
    use_manifest = bool(str(args.episodes_manifest or "").strip())
    episodes = load_official_episodes(
        args.episodes,
        benchmark=args.benchmark,
        stop_radius_m=float(args.stop_radius_m),
        max_primitive_steps=int(args.max_primitive_steps),
        goat_object_category_pool=args.goat_object_category_pool,
        scenes=(None if use_manifest else (args.scenes or None)),
        max_episodes=(None if use_manifest else (int(args.max_episodes) if int(args.max_episodes) > 0 else None)),
        episodes_per_scene=(
            None if use_manifest else (int(args.episodes_per_scene) if int(args.episodes_per_scene) > 0 else None)
        ),
    )
    if use_manifest:
        episodes = select_episodes_from_manifest(episodes, args.episodes_manifest)
    summary = run_official_benchmark(
        episodes,
        scene_dataset_config=args.scene_dataset,
        scene_root=(args.scene_root or None),
        output_dir=args.output_dir,
        parity_profile=args.parity_profile,
        goat_object_category_pool=args.goat_object_category_pool,
        stop_advances_subtask=args.stop_advances_subtask,
        pre_stop_sensor_gate=args.pre_stop_sensor_gate,
        stop_gate_mode=args.stop_gate_mode,
        max_pre_stop_rejects=int(args.max_pre_stop_rejects),
        reset_occupancy_per_subtask=args.reset_occupancy_per_subtask,
        chat_client=chat_client,
        benchmark=args.benchmark,
        vision_endpoint=str(args.vision_endpoint or "").strip(),
        vision_enhance_overlay=not bool(args.no_vision_overlay),
        vision_score_threshold=float(args.vision_score_threshold),
        vision_fuse_threshold=float(args.vision_fuse_threshold),
        max_workers=int(args.concurrent_workers),
        stop_radius_m=float(args.stop_radius_m),
        memory_carryover=not bool(args.no_memory_carryover),
        enable_vlm_region_summary=not bool(args.no_vlm_region_summary),
        memory_backend=str(args.memory_backend),
        ingest_views=ingest_views,
        surround_mode=surround_mode,
        strict_ingest_parity=True,
        max_subtask_turns=int(args.max_subtask_turns),
        episodes_manifest=(args.episodes_manifest or None),
        map_feed_mode=str(args.map_feed_mode),
        enable_pixel_goal=not bool(args.no_pixel_goal),
        approach_profile=str(args.approach_profile),
        turn_angle_deg=float(args.turn_angle_deg),
        gpu_device_id=int(args.gpu_device_id),
        seed=int(args.seed),
        resume=bool(args.resume),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
