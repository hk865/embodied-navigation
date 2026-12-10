"""跨消融臂共享 Habitat 场景实例的高并发评测调度池。

将多个实验臂（如 GOAT / OVON 多种记忆与工具消融配置）下共享同一静态场景与
渲染参数的待跑 episodes 聚合到同一个 ``SharedHabitatSceneHost``（显存仅占 1 份场景），
通过内存多线程并发执行数十路 Agent 会话，并用全局 LLM 并发信号量与可选 ``/dev/shm``
临时帧缓冲避免 API 限流与磁盘 I/O 竞争。

每个实验臂仍严格维护独立的 ``output_dir``、``.arm_run.lock``、``.arm_claim.json``、
``episodes/<scene>/<id>.json`` 与 ``summary.json``，与单臂 ``run_official_benchmark``
的断点续跑（``--resume``）格式 100% 兼容。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed, wait as wait_futures
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence

from embodied_navigation.agent.adapters.habitat_official_episodes import (
    OfficialEpisodeSpec,
    _PreparedOfficialArm,
    _arm_directory_lock,
    _prepare_official_benchmark_arm_locked,
    _validate_and_normalize_official_arm_args,
    normalize_stop_gate_mode,
)
from embodied_navigation.agent.adapters.habitat_scene_pool import SharedHabitatSceneHost
from embodied_navigation.agent.runtime import StrictIngestParityError
from embodied_navigation.common.runtime_io import atomic_write_json

_SAFE_ARM_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class OfficialBenchmarkArmSpec:
    """单个官方基准消融臂的声明式运行规格。"""

    arm_id: str
    episodes: Sequence[OfficialEpisodeSpec]
    scene_dataset_config: str | Path
    output_dir: str | Path
    chat_client: Any
    benchmark: str = "objectnav_v2"
    scene_root: str | Path | None = None
    vision_client: Any = None
    vision_endpoint: str = ""
    vision_enhance_overlay: bool = True
    vision_score_threshold: float = 0.25
    vision_fuse_threshold: float = 0.35
    stop_radius_m: float = 1.0
    memory_carryover: bool = True
    goat_object_category_pool: bool = False
    stop_advances_subtask: bool = False
    pre_stop_sensor_gate: bool = False
    max_pre_stop_rejects: int = 2
    stop_gate_mode: str = "strict"
    reset_occupancy_per_subtask: bool = False
    parity_profile: str | None = None
    max_context_tokens: int = 1_000_000
    soft_compaction_tokens: int = 350_000
    max_active_images: int | None = 50
    max_payload_bytes: int | None = 14 * 1024 * 1024
    image_offload_batch: int = 20
    image_compress_max_bytes: int | None = 200_000
    image_jpeg_quality: int = 85
    enable_vlm_region_summary: bool = True
    memory_backend: str = "legacy"
    ingest_views: str = "front"
    surround_mode: str | None = None
    strict_ingest_parity: bool = True
    max_subtask_turns: int | None = 120
    map_feed_mode: str = "global_only"
    enable_pixel_goal: bool = True
    approach_profile: str = "standard"
    turn_angle_deg: float = 30.0
    gpu_device_id: int = 0
    seed: int = 42
    disallow_cross_model_fallback: bool = True
    expected_model: str | None = None
    resume: bool = True
    episodes_manifest: str | Path | None = None
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None
    runner_factory_override: Callable[..., Any] | None = None


def run_multi_arm_official_benchmark(
    arms: Sequence[OfficialBenchmarkArmSpec],
    *,
    max_workers: int = 20,
    max_concurrent_scenes: int = 2,
    max_llm_concurrency: int | None = 20,
    vision_timeout_s: float = 30.0,
    session_scratch_root: str | Path | None = None,
    write_arm_exit_receipts: bool = False,
) -> dict[str, dict[str, Any]]:
    """按场景聚合多个实验臂，在少量显存场景实例上以高并发内存线程跑完所有待测 episodes。"""
    if not arms:
        return {}
    eff_workers = int(max_workers)
    if eff_workers <= 0:
        raise ValueError(f"max_workers must be positive, got {max_workers!r}")
    eff_scenes = int(max_concurrent_scenes)
    if eff_scenes <= 0:
        raise ValueError(f"max_concurrent_scenes must be positive, got {max_concurrent_scenes!r}")
    llm_sem: threading.Semaphore | None = None
    if max_llm_concurrency is not None:
        eff_llm = int(max_llm_concurrency)
        if eff_llm <= 0:
            raise ValueError(
                f"max_llm_concurrency must be positive or None, got {max_llm_concurrency!r}"
            )
        llm_sem = threading.Semaphore(eff_llm)

    # 先校验 arm_id 与输出目录唯一性，防止跨臂覆盖或同一目录重复加锁死锁
    seen_arm_ids: set[str] = set()
    seen_out_dirs: set[Path] = set()
    normalized_entries: list[tuple[OfficialBenchmarkArmSpec, tuple[Any, ...], Path]] = []
    for spec in arms:
        aid = str(spec.arm_id).strip()
        if not aid or not _SAFE_ARM_ID_RE.match(aid):
            raise ValueError(f"Invalid arm_id {spec.arm_id!r}; expected [A-Za-z0-9._-]+")
        if aid in seen_arm_ids:
            raise ValueError(f"Duplicate arm_id in multi-arm pool: {aid!r}")
        seen_arm_ids.add(aid)

        # 多臂入口与单臂入口共用同一合法值校验，默认严格门以保持历史行为。
        stop_gate_mode = normalize_stop_gate_mode(spec.stop_gate_mode)
        norm = _validate_and_normalize_official_arm_args(
            episodes=spec.episodes,
            output_dir=spec.output_dir,
            benchmark=spec.benchmark,
            memory_backend=spec.memory_backend,
            ingest_views=spec.ingest_views,
            surround_mode=spec.surround_mode,
            strict_ingest_parity=spec.strict_ingest_parity,
            max_subtask_turns=spec.max_subtask_turns,
            goat_object_category_pool=spec.goat_object_category_pool,
            parity_profile=spec.parity_profile,
            episodes_manifest=spec.episodes_manifest,
        )
        out_res = norm[7].resolve()
        if out_res in seen_out_dirs:
            raise ValueError(f"Duplicate output_dir across arms: {out_res}")
        seen_out_dirs.add(out_res)
        normalized_entries.append((spec, norm, out_res))

    # 按解析后的输出目录字典序获取全部目录排他锁，消除多进程交错加锁死锁风险
    lock_order = sorted(normalized_entries, key=lambda item: str(item[2]))
    prepared_by_id: dict[str, _PreparedOfficialArm] = {}
    spec_by_id: dict[str, OfficialBenchmarkArmSpec] = {}
    arm_order = [str(spec.arm_id).strip() for spec, _, _ in normalized_entries]

    with ExitStack() as stack:
        for _, norm, _ in lock_order:
            stack.enter_context(_arm_directory_lock(norm[7]))

        for spec, norm, _ in normalized_entries:
            (
                episodes,
                bench,
                mem_backend,
                ing_views,
                resolved_surround_mode,
                eff_max_turns,
                parity_profile,
                out_root,
            ) = norm
            aid = str(spec.arm_id).strip()
            bound_client = (
                spec.chat_client.with_concurrency_semaphore(llm_sem)
                if llm_sem is not None and hasattr(spec.chat_client, "with_concurrency_semaphore")
                else spec.chat_client
            )
            arm_ctx = _prepare_official_benchmark_arm_locked(
                arm_id=aid,
                episodes=episodes,
                scene_dataset_config=spec.scene_dataset_config,
                out_root=out_root,
                chat_client=bound_client,
                bench=bench,
                scene_root=spec.scene_root,
                vision_client=spec.vision_client,
                vision_endpoint=spec.vision_endpoint,
                vision_enhance_overlay=spec.vision_enhance_overlay,
                vision_score_threshold=spec.vision_score_threshold,
                vision_fuse_threshold=spec.vision_fuse_threshold,
                max_workers=eff_workers,
                stop_radius_m=spec.stop_radius_m,
                memory_carryover=spec.memory_carryover,
                goat_object_category_pool=spec.goat_object_category_pool,
                stop_advances_subtask=spec.stop_advances_subtask,
                pre_stop_sensor_gate=spec.pre_stop_sensor_gate,
                max_pre_stop_rejects=spec.max_pre_stop_rejects,
                stop_gate_mode=stop_gate_mode,
                reset_occupancy_per_subtask=spec.reset_occupancy_per_subtask,
                parity_profile=parity_profile,
                max_context_tokens=spec.max_context_tokens,
                soft_compaction_tokens=spec.soft_compaction_tokens,
                max_active_images=spec.max_active_images,
                max_payload_bytes=spec.max_payload_bytes,
                image_offload_batch=spec.image_offload_batch,
                image_compress_max_bytes=spec.image_compress_max_bytes,
                image_jpeg_quality=spec.image_jpeg_quality,
                enable_vlm_region_summary=spec.enable_vlm_region_summary,
                mem_backend=mem_backend,
                ing_views=ing_views,
                resolved_surround_mode=resolved_surround_mode,
                strict_ingest_parity=spec.strict_ingest_parity,
                eff_max_turns=eff_max_turns,
                map_feed_mode=spec.map_feed_mode,
                enable_pixel_goal=spec.enable_pixel_goal,
                approach_profile=spec.approach_profile,
                turn_angle_deg=spec.turn_angle_deg,
                gpu_device_id=spec.gpu_device_id,
                seed=spec.seed,
                disallow_cross_model_fallback=spec.disallow_cross_model_fallback,
                expected_model=spec.expected_model,
                resume=spec.resume,
                episodes_manifest=spec.episodes_manifest,
                vision_timeout_s=vision_timeout_s,
                session_scratch_root=session_scratch_root,
                session_id_prefix=aid,
                sim_factory_override=spec.sim_factory_override,
                runner_factory_override=spec.runner_factory_override,
            )
            prepared_by_id[aid] = arm_ctx
            spec_by_id[aid] = spec

        # 按完全兼容的底层仿真器参数键聚类所有跨臂待跑任务，实现单场景显存最大化复用
        SceneHostKey = tuple[str, str, str, float, int, str, int, int, int]
        scene_groups: dict[
            SceneHostKey,
            list[tuple[_PreparedOfficialArm, str, tuple[Any, ...]]],
        ] = {}
        t_pool_start = time.perf_counter()
        for aid in arm_order:
            arm_ctx = prepared_by_id[aid]
            spec = spec_by_id[aid]
            sim_override_tag = id(spec.sim_factory_override) if spec.sim_factory_override is not None else 0
            runner_override_tag = id(spec.runner_factory_override) if spec.runner_factory_override is not None else 0
            # 当使用自定义 runner 工厂建场时，将 seed 一并纳入分组键，防止首臂参数覆盖次臂自定义建场逻辑
            seed_group_tag = int(spec.seed) if runner_override_tag != 0 else 0
            for resolved_scene, items in arm_ctx.grouped_pending.items():
                skey: SceneHostKey = (
                    str(arm_ctx.scene_dataset_config),
                    resolved_scene,
                    arm_ctx.resolved_surround_mode,
                    round(float(arm_ctx.turn_angle_deg), 6),
                    int(arm_ctx.gpu_device_id),
                    arm_ctx.ing_views,
                    sim_override_tag,
                    runner_override_tag,
                    seed_group_tag,
                )
                bucket = scene_groups.setdefault(skey, [])
                for item in items:
                    bucket.append((arm_ctx, resolved_scene, item))

        # 优先调度任务最密集的共享场景，最大化持续并行度并减少长尾
        ordered_groups = sorted(
            scene_groups.items(),
            key=lambda kv: (-len(kv[1]), kv[0][1]),
        )

        if ordered_groups:
            total_tasks = sum(len(tasks) for _, tasks in ordered_groups)
            active_workers = max(1, min(eff_workers, total_tasks))
            active_scenes = max(1, min(eff_scenes, len(ordered_groups)))

            with ThreadPoolExecutor(max_workers=active_workers) as worker_pool:
                def _run_scene_group(
                    tasks: list[tuple[_PreparedOfficialArm, str, tuple[Any, ...]]],
                ) -> None:
                    first_arm, resolved_scene, _ = tasks[0]
                    try:
                        sim_factory = first_arm.make_sim_factory(resolved_scene)
                        host = SharedHabitatSceneHost(
                            sim_factory=sim_factory,
                            target_categories=(),
                            precompute_gt=False,
                        )
                    except Exception as exc:
                        by_arm: dict[str, list[tuple[_PreparedOfficialArm, tuple[Any, ...]]]] = {}
                        for arm_ctx, _, item in tasks:
                            by_arm.setdefault(arm_ctx.arm_id, []).append((arm_ctx, item))
                        for arm_tasks in by_arm.values():
                            arm_ctx = arm_tasks[0][0]
                            with arm_ctx.summary_lock:
                                for _, (key, ep, eff_ep_id, occ, art_path, exp_cfg) in arm_tasks:
                                    arm_ctx.record_failure(
                                        ep,
                                        eff_ep_id,
                                        occ,
                                        art_path,
                                        exp_cfg,
                                        f"scene_initialization_failed: {exc}",
                                        resolved_scene,
                                    )
                                arm_ctx.flush_summary_locked()
                        return

                    with host:
                        fut_to_task: dict[Any, tuple[_PreparedOfficialArm, str, tuple[Any, ...]]] = {}
                        try:
                            for arm_ctx, r_scene, item in tasks:
                                fut = worker_pool.submit(
                                    arm_ctx.run_episode_on_host,
                                    host,
                                    r_scene,
                                    item[0],
                                    item[1],
                                    item[2],
                                    item[3],
                                    item[4],
                                    item[5],
                                )
                                fut_to_task[fut] = (arm_ctx, r_scene, item)
                            for fut in as_completed(fut_to_task):
                                arm_ctx, r_scene, (key, ep, eff_ep_id, occ, art_path, exp_cfg) = fut_to_task[fut]
                                try:
                                    out_key, record, out_art = fut.result()
                                except Exception as exc:
                                    ov = exc.observed_views if isinstance(exc, StrictIngestParityError) else ()
                                    mv = exc.missing_views if isinstance(exc, StrictIngestParityError) else ()
                                    inc = exc.incomplete_frames if isinstance(exc, StrictIngestParityError) else 0
                                    with arm_ctx.summary_lock:
                                        arm_ctx.record_failure(
                                            ep,
                                            eff_ep_id,
                                            occ,
                                            art_path,
                                            exp_cfg,
                                            f"{type(exc).__name__}: {exc}",
                                            r_scene,
                                            observed_views=ov,
                                            missing_views=mv,
                                            incomplete_frames=inc,
                                        )
                                        arm_ctx.flush_summary_locked()
                                    continue
                                with arm_ctx.summary_lock:
                                    out_art.parent.mkdir(parents=True, exist_ok=True)
                                    atomic_write_json(out_art, record)
                                    arm_ctx.records_by_key[out_key] = record
                                    arm_ctx.flush_summary_locked()
                        finally:
                            # 异常退出时先取消未开始任务并等待全部在途任务退出，确保绝不在 worker 使用期间关闭 host
                            for pending_fut in fut_to_task:
                                pending_fut.cancel()
                            wait_futures(list(fut_to_task.keys()))

                with ThreadPoolExecutor(max_workers=active_scenes) as scene_pool:
                    scene_futs = [
                        scene_pool.submit(_run_scene_group, tasks)
                        for _, tasks in ordered_groups
                    ]
                    for sfut in as_completed(scene_futs):
                        sfut.result()

        summaries: dict[str, dict[str, Any]] = {}
        wall_s = int(round(time.perf_counter() - t_pool_start))
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for aid in arm_order:
            arm_ctx = prepared_by_id[aid]
            with arm_ctx.summary_lock:
                summary = arm_ctx.flush_summary_locked()
                summaries[aid] = summary
                if write_arm_exit_receipts:
                    crashed = int(summary.get("episodes_crashed") or 0)
                    planned = int(summary.get("episodes_total_requested") or 0)
                    ok_eps = int(summary.get("episodes_completed_ok") or 0)
                    arm_rc = 0 if (crashed == 0 and ok_eps == planned) else 1
                    atomic_write_json(
                        arm_ctx.out_root / "arm_exit.json",
                        {
                            "arm": aid,
                            "rc": arm_rc,
                            "episodes_completed_ok": ok_eps,
                            "episodes_crashed": crashed,
                            "episodes_total_requested": planned,
                            "wall_s": wall_s,
                            "finished_at": now_iso,
                            "mode": "shared_scene_pool",
                        },
                    )
        return summaries


__all__ = [
    "OfficialBenchmarkArmSpec",
    "run_multi_arm_official_benchmark",
]
