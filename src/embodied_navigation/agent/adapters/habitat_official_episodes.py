"""官方 HM3D-ObjectNav v2 / HM3D-OVON / GOAT-Bench .json.gz 加载器与 5 路并行评测器。

加载官方 Habitat 评测集中的真值 ``goals_by_category`` 与合法 ``view_points``，
仅用于私有评分与初始出生点设置；真值绝不会暴露给在线 Agent、
daemon、记忆图或校验工具。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
import fcntl
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import EXECUTOR_MODE
from embodied_navigation.agent.adapters.habitat_scene_pool import SharedHabitatSceneHost
from embodied_navigation.agent.runtime import OpenCodeToolChatClient, StrictIngestParityError
from embodied_navigation.agent.runtime.llm_transport import _is_same_model_family
from embodied_navigation.agent.runtime.types import AssistantTurn, TurnUsage
from embodied_navigation.agent.tools.observation_views import (
    detect_ingest_parity_violation,
    normalize_ingest_views,
    normalize_memory_backend,
    record_requires_strict_ingest_parity,
    resolve_ingest_and_surround_modes,
    validate_ingest_parity_record,
)
from embodied_navigation.agent.tools.habitat_scorer import (
    BENCHMARK_PROFILES,
    DEFAULT_PARITY_COLUMNS,
    DEFAULT_PARITY_PROFILES,
    _is_transport_error_termination,
    aggregate_dual_gate_metadata,
    build_academic_protocol,
    build_dual_radius_summary,
    dual_gate_metadata,
    classify_scene_split,
    evaluate_subtask_parity,
    extract_scene_code,
    is_official_viewpoint_reached,
    wilson_ci,
)
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.perception.vision_tools import VisionToolClient
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
    hab_to_mem,
)


# 兼容再导出：保持拆分前 habitat_official_episodes 模块的完整导入面
from .habitat_official_episodes_data import (
    OFFICIAL_BENCHMARKS,
    _DEFAULT_PARITY_PROFILE,
    _SAFE_TOKEN_RE,
    _STOP_GATE_MODES,
    normalize_benchmark_name,
    normalize_stop_gate_mode,
    _sanitize_token,
    _finite_vector,
    _quat_xyzw_float,
    OfficialGoalObject,
    OfficialSubtaskGoal,
    OfficialEpisodeSpec,
    _read_json_or_gz,
    _visible_json_files,
    _iter_dataset_json_files,
    _extract_view_points_hab,
    _normalize_goal_entry,
    _goal_input_error,
    _coerce_goal_collection,
    _lookup_goals_for_category,
    _build_subtask_instruction,
    _resolve_episode_id,
    _parse_single_goal_subtasks,
    _parse_goat_subtasks,
    load_official_episodes,
    resolve_scene_path,
    _goal_surface_points_mem,
    official_subtask_to_private_gt,
    evaluate_official_viewpoints_geodesic,
    _episode_artifact_path,
    _episode_sha256,
    sample_stratified_episodes,
    export_episodes_manifest,
    select_episodes_from_manifest,
    _build_episode_subtask_specs,
)
from .habitat_official_episodes_metrics import (
    _normalize_goal_type_bucket,
    _StrictSameModelChatClientProxy,
    _TRACKED_RUNTIME_COVERAGE_FIELDS,
    _compute_raw_field_presence,
    _merge_runtime_metrics_from_episode,
    _aggregate_runtime_metrics,
    _extract_parity_rows,
    _is_transport_error_reason,
    _format_shared_dual_column,
    _count_invalid_gt_crashed_receipts,
    summarize_official_benchmark_records,
    _enrich_episode_record,
)


@contextmanager
def _arm_directory_lock(out_root: Path):
    """持有目录级 ``fcntl.flock`` 非阻塞排他锁，阻止同臂或异臂多进程并发写入同一输出目录。"""
    lock_path = out_root / ".arm_run.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                f"Refusing concurrent overwrite in {out_root}: directory is locked by another active run"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def _expand_goat_object_category_pool(
    episodes: Sequence[OfficialEpisodeSpec],
    *,
    enabled: bool,
) -> list[OfficialEpisodeSpec]:
    """仅扩展 object 子任务类别池，图像与语言子任务保持实例绑定。"""
    if not enabled:
        return list(episodes)
    expanded: list[OfficialEpisodeSpec] = []
    for ep in episodes:
        subtasks: list[OfficialSubtaskGoal] = []
        for st in ep.subtasks:
            if st.goal_type == "object" and st.category_goal_pool is not None:
                pool = st.category_goal_pool
                st = replace(st, goals=pool, input_error=_goal_input_error(pool), closest_goal_object_id=None)
            elif st.goal_type == "object":
                st = replace(st, input_error="missing_full_object_category_pool")
            subtasks.append(st)
        expanded.append(replace(ep, subtasks=tuple(subtasks), goat_object_category_pool=True))
    return expanded


def run_official_benchmark(
    episodes: Sequence[OfficialEpisodeSpec],
    *,
    scene_dataset_config: str | Path,
    output_dir: str | Path,
    chat_client: Any,
    benchmark: str = "objectnav_v2",
    scene_root: str | Path | None = None,
    vision_client: Any = None,
    vision_endpoint: str = "",
    vision_enhance_overlay: bool = True,
    vision_score_threshold: float = 0.25,
    vision_fuse_threshold: float = 0.35,
    max_workers: int = 5,
    stop_radius_m: float = 1.0,
    memory_carryover: bool = True,
    goat_object_category_pool: bool = False,
    stop_advances_subtask: bool = False,
    pre_stop_sensor_gate: bool = False,
    max_pre_stop_rejects: int = 2,
    stop_gate_mode: str = "strict",
    reset_occupancy_per_subtask: bool = False,
    parity_profile: str | None = None,
    max_context_tokens: int = 1_000_000,
    soft_compaction_tokens: int = 350_000,
    max_active_images: int | None = 50,
    max_payload_bytes: int | None = 14 * 1024 * 1024,
    image_offload_batch: int = 20,
    image_compress_max_bytes: int | None = 200_000,
    image_jpeg_quality: int = 85,
    enable_vlm_region_summary: bool = True,
    memory_backend: str = "legacy",
    ingest_views: str = "front",
    surround_mode: str | None = None,
    strict_ingest_parity: bool = True,
    max_subtask_turns: int | None = 120,
    map_feed_mode: str = "global_only",
    enable_pixel_goal: bool = True,
    approach_profile: str = "standard",
    turn_angle_deg: float = 30.0,
    gpu_device_id: int = 0,
    seed: int = 42,
    # 官方评测默认强制同模型等价类容灾，防止不同版本/规模模型静默污染消融结果
    disallow_cross_model_fallback: bool = True,
    expected_model: str | None = None,
    resume: bool = True,
    episodes_manifest: str | Path | None = None,
    vision_timeout_s: float = 30.0,
    session_scratch_root: str | Path | None = None,
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None,
    runner_factory_override: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """按场景分组以多路并发运行官方 episodes，支持严格消融校验、防跨臂覆写与断点续跑。"""
    # 在任何目录写入、场景解析或底层运行器构造前拒绝非法停止门模式。
    stop_gate_mode = normalize_stop_gate_mode(stop_gate_mode)
    (
        episodes,
        bench,
        mem_backend,
        ing_views,
        resolved_surround_mode,
        eff_max_turns,
        parity_profile,
        out_root,
    ) = _validate_and_normalize_official_arm_args(
        episodes=episodes,
        output_dir=output_dir,
        benchmark=benchmark,
        memory_backend=memory_backend,
        ingest_views=ingest_views,
        surround_mode=surround_mode,
        strict_ingest_parity=strict_ingest_parity,
        max_subtask_turns=max_subtask_turns,
        goat_object_category_pool=goat_object_category_pool,
        parity_profile=parity_profile,
        episodes_manifest=episodes_manifest,
    )
    with _arm_directory_lock(out_root):
        return _run_official_benchmark_locked(
            episodes=episodes,
            scene_dataset_config=scene_dataset_config,
            out_root=out_root,
            chat_client=chat_client,
            bench=bench,
            scene_root=scene_root,
            vision_client=vision_client,
            vision_endpoint=vision_endpoint,
            vision_enhance_overlay=vision_enhance_overlay,
            vision_score_threshold=vision_score_threshold,
            vision_fuse_threshold=vision_fuse_threshold,
            max_workers=max_workers,
            stop_radius_m=stop_radius_m,
            memory_carryover=memory_carryover,
            goat_object_category_pool=goat_object_category_pool,
            stop_advances_subtask=stop_advances_subtask,
            pre_stop_sensor_gate=pre_stop_sensor_gate,
            max_pre_stop_rejects=max_pre_stop_rejects,
            stop_gate_mode=stop_gate_mode,
            reset_occupancy_per_subtask=reset_occupancy_per_subtask,
            parity_profile=parity_profile,
            max_context_tokens=max_context_tokens,
            soft_compaction_tokens=soft_compaction_tokens,
            max_active_images=max_active_images,
            max_payload_bytes=max_payload_bytes,
            image_offload_batch=image_offload_batch,
            image_compress_max_bytes=image_compress_max_bytes,
            image_jpeg_quality=image_jpeg_quality,
            enable_vlm_region_summary=enable_vlm_region_summary,
            mem_backend=mem_backend,
            ing_views=ing_views,
            resolved_surround_mode=resolved_surround_mode,
            strict_ingest_parity=strict_ingest_parity,
            eff_max_turns=eff_max_turns,
            map_feed_mode=map_feed_mode,
            enable_pixel_goal=enable_pixel_goal,
            approach_profile=approach_profile,
            turn_angle_deg=turn_angle_deg,
            gpu_device_id=gpu_device_id,
            seed=seed,
            disallow_cross_model_fallback=disallow_cross_model_fallback,
            expected_model=expected_model,
            resume=resume,
            episodes_manifest=episodes_manifest,
            vision_timeout_s=vision_timeout_s,
            session_scratch_root=session_scratch_root,
            sim_factory_override=sim_factory_override,
            runner_factory_override=runner_factory_override,
        )


def _validate_and_normalize_official_arm_args(
    *,
    episodes: Sequence[OfficialEpisodeSpec],
    output_dir: str | Path,
    benchmark: str,
    memory_backend: str,
    ingest_views: str,
    surround_mode: str | None,
    strict_ingest_parity: bool,
    max_subtask_turns: int | None,
    goat_object_category_pool: bool,
    parity_profile: str | None,
    episodes_manifest: str | Path | None,
) -> tuple[Sequence[OfficialEpisodeSpec], str, str, str, str, int, str | None, Path]:
    """统一校验单臂与多臂共享场景池的官方评测参数、冻结清单与输出目录。"""
    mem_backend = normalize_memory_backend(memory_backend)
    if not strict_ingest_parity:
        raise ValueError("strict_ingest_parity cannot be disabled in official benchmark ablation")
    ing_views, resolved_surround_mode = resolve_ingest_and_surround_modes(
        ingest_views, surround_mode, strict_match=True
    )
    if max_subtask_turns is None or int(max_subtask_turns) <= 0:
        raise ValueError("max_subtask_turns must be a positive integer in official benchmark")
    eff_max_turns = int(max_subtask_turns)
    bench = normalize_benchmark_name(benchmark)
    for idx, ep_item in enumerate(episodes):
        ep_bench = normalize_benchmark_name(ep_item.benchmark)
        if ep_bench != bench:
            raise ValueError(
                f"Episode at index {idx} has benchmark {ep_item.benchmark!r} != target benchmark {bench!r}"
            )

    if episodes_manifest is not None and str(episodes_manifest).strip():
        mpath = Path(episodes_manifest)
        if not mpath.is_file():
            raise FileNotFoundError(f"episodes_manifest does not exist: {mpath}")
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mrows = mdata.get("episodes") if isinstance(mdata, Mapping) else None
        if not isinstance(mrows, list):
            raise ValueError(f"Invalid episodes_manifest format: {mpath}")
        for key in ("official_profile_name", "parity_profile_name", "parity_profile"):
            if key not in mdata:
                continue
            frozen_name = mdata[key]
            if key == "parity_profile":
                if not isinstance(frozen_name, Mapping):
                    raise ValueError(f"Invalid frozen parity profile in {mpath}: expected an object at {key}")
                frozen_name = frozen_name.get("name")
            if not isinstance(frozen_name, str) or not frozen_name.strip():
                raise ValueError(f"Invalid frozen parity profile in {mpath}: {key} has no valid name")
            frozen_name = frozen_name.strip()
            if parity_profile is not None and parity_profile != frozen_name:
                raise ValueError(
                    f"Parity profile {parity_profile!r} conflicts with frozen profile {frozen_name!r} in {mpath}"
                )
            parity_profile = frozen_name
        if len(episodes) != len(mrows):
            raise ValueError(
                f"episodes length ({len(episodes)}) does not match episodes_manifest ({len(mrows)})"
            )
        for idx, (ep_item, mrow) in enumerate(zip(episodes, mrows)):
            if not isinstance(mrow, Mapping):
                raise ValueError(f"Invalid episodes_manifest entry at index {idx}: {mrow!r}")
            row_bench = normalize_benchmark_name(str(mrow.get("benchmark") or bench))
            row_ep = str(mrow.get("episode_id") or "")
            row_scene = str(mrow.get("scene_id") or "")
            row_code = str(mrow.get("scene_code") or "")
            row_sha = str(mrow.get("episode_sha256") or "")
            if (
                not row_sha
                or row_bench != ep_item.benchmark
                or row_ep != ep_item.episode_id
                or (row_scene and row_scene != ep_item.scene_id)
                or (row_code and row_code != ep_item.scene_code)
                or row_sha != _episode_sha256(ep_item)
            ):
                raise ValueError(
                    f"Episode at slot {idx} does not match episodes_manifest fingerprint: "
                    f"got ({ep_item.benchmark}, {ep_item.scene_id}, {ep_item.episode_id})"
                )

    if goat_object_category_pool and bench == "goat":
        episodes = _expand_goat_object_category_pool(episodes, enabled=True)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    return (
        episodes,
        bench,
        mem_backend,
        ing_views,
        resolved_surround_mode,
        eff_max_turns,
        parity_profile,
        out_root,
    )


@dataclass
class _PreparedOfficialArm:
    """已完成目录认领、断点恢复与待跑任务分组的实验臂运行时上下文。"""

    arm_id: str
    out_root: Path
    scene_dataset_config: Path
    resolved_surround_mode: str
    ing_views: str
    turn_angle_deg: float
    gpu_device_id: int
    summary_lock: threading.Lock
    records_by_key: dict[tuple[str, str, str, int], dict[str, Any]]
    grouped_pending: dict[
        str, list[tuple[tuple[str, str, str, int], OfficialEpisodeSpec, str, int, Path, dict[str, Any]]]
    ]
    make_sim_factory: Callable[[str], Callable[[], Any]] | None
    run_episode_on_host: Callable[
        [SharedHabitatSceneHost, str, tuple[str, str, str, int], OfficialEpisodeSpec, str, int, Path, Mapping[str, Any]],
        tuple[tuple[str, str, str, int], dict[str, Any], Path],
    ] | None
    record_failure: Callable[..., None] | None
    flush_summary_locked: Callable[[], dict[str, Any]]


def _copy_scratch_traces_and_cleanup(scratch_dir: Path, persist_dir: Path) -> None:
    """将 `/dev/shm` 临时会话目录中的轻量轨迹 JSONL 原子保留到结果盘，全部成功后再清理重型帧缓存。"""
    all_copied = True
    try:
        if scratch_dir.is_dir():
            for trace_file in scratch_dir.glob("*.jsonl"):
                if trace_file.is_file():
                    persist_dir.mkdir(parents=True, exist_ok=True)
                    dst = persist_dir / trace_file.name
                    tmp_dst = persist_dir / f".{trace_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                    try:
                        shutil.copy2(trace_file, tmp_dst)
                        os.replace(tmp_dst, dst)
                    except OSError:
                        all_copied = False
                        try:
                            if tmp_dst.exists():
                                tmp_dst.unlink()
                        except OSError:
                            pass
                        break
    except OSError:
        all_copied = False
    if all_copied:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _prepare_official_benchmark_arm_locked(
    *,
    arm_id: str,
    episodes: Sequence[OfficialEpisodeSpec],
    scene_dataset_config: str | Path,
    out_root: Path,
    chat_client: Any,
    bench: str,
    scene_root: str | Path | None,
    vision_client: Any,
    vision_endpoint: str,
    vision_enhance_overlay: bool,
    vision_score_threshold: float,
    vision_fuse_threshold: float,
    max_workers: int,
    stop_radius_m: float,
    memory_carryover: bool,
    goat_object_category_pool: bool,
    stop_advances_subtask: bool,
    pre_stop_sensor_gate: bool,
    max_pre_stop_rejects: int,
    stop_gate_mode: str,
    reset_occupancy_per_subtask: bool,
    parity_profile: str | None,
    max_context_tokens: int,
    soft_compaction_tokens: int,
    max_active_images: int | None,
    max_payload_bytes: int | None,
    image_offload_batch: int,
    image_compress_max_bytes: int | None,
    image_jpeg_quality: int,
    enable_vlm_region_summary: bool,
    mem_backend: str,
    ing_views: str,
    resolved_surround_mode: str,
    strict_ingest_parity: bool,
    eff_max_turns: int,
    map_feed_mode: str,
    enable_pixel_goal: bool,
    approach_profile: str,
    turn_angle_deg: float,
    gpu_device_id: int,
    seed: int,
    disallow_cross_model_fallback: bool,
    expected_model: str | None,
    resume: bool,
    episodes_manifest: str | Path | None,
    vision_timeout_s: float = 30.0,
    session_scratch_root: str | Path | None = None,
    session_id_prefix: str = "",
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None,
    runner_factory_override: Callable[..., Any] | None = None,
) -> _PreparedOfficialArm:
    """在目录级排他锁保护下完成单臂签名认领、断点恢复与场景待跑分组。"""
    from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner

    stop_gate_mode = normalize_stop_gate_mode(stop_gate_mode)
    eff_vision_timeout = float(vision_timeout_s)
    if not math.isfinite(eff_vision_timeout) or eff_vision_timeout <= 0.0:
        raise ValueError(f"vision_timeout_s must be finite and positive, got {vision_timeout_s!r}")
    scratch_root_path = Path(session_scratch_root) if session_scratch_root is not None and str(session_scratch_root).strip() else None

    arm_signature = {
        "benchmark": bench,
        "memory_backend": mem_backend,
        "ingest_views": ing_views,
        "surround_mode": resolved_surround_mode,
        "stop_gate_mode": stop_gate_mode,
    }
    # 先写入临时文件并 fsync 再通过 os.link 原子认领实验臂身份锁，消除空文件竞态读取窗口
    claim_path = out_root / ".arm_claim.json"
    claim_payload = json.dumps({"arm_signature": arm_signature}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tmp_claim_path = out_root / f".arm_claim.{os.getpid()}.{threading.get_ident()}.tmp"
    created_claim = False
    tmp_fd = os.open(tmp_claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        try:
            os.write(tmp_fd, claim_payload)
            os.fsync(tmp_fd)
        finally:
            os.close(tmp_fd)
        try:
            os.link(tmp_claim_path, claim_path)
            created_claim = True
        except FileExistsError:
            try:
                existing_claim = json.loads(claim_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Corrupted arm claim in {out_root}: {claim_path}") from exc
            if not isinstance(existing_claim, Mapping) or not isinstance(existing_claim.get("arm_signature"), Mapping):
                raise ValueError(f"Malformed arm claim in {out_root}: {claim_path}")
            existing_signature = dict(existing_claim["arm_signature"])
            # 旧实验臂签名没有该字段时按严格门解释，避免默认配置无法续跑。
            existing_signature.setdefault("stop_gate_mode", "strict")
            if existing_signature != arm_signature:
                raise ValueError(
                    f"Refusing cross-arm overwrite in {out_root}: "
                    f"existing={existing_signature} current={arm_signature}"
                )
    finally:
        tmp_claim_path.unlink(missing_ok=True)

    try:
        for check_name in ("summary.json", "manifest.json"):
            check_path = out_root / check_name
            if not check_path.is_file():
                continue
            try:
                existing_doc = json.loads(check_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Corrupted {check_name} in {out_root}; refusing overwrite") from exc
            if not isinstance(existing_doc, Mapping):
                raise ValueError(f"Invalid {check_name} structure in {out_root}; refusing overwrite")
            existing_arm = existing_doc.get("arm_signature")
            if isinstance(existing_arm, Mapping):
                existing_signature = dict(existing_arm)
                existing_signature.setdefault("stop_gate_mode", "strict")
                if any(
                    existing_signature.get(k) is not None and existing_signature.get(k) != v
                    for k, v in arm_signature.items()
                ):
                    raise ValueError(
                        f"Refusing cross-arm overwrite in {out_root}: "
                        f"existing={existing_signature} current={arm_signature}"
                    )
            elif check_name == "summary.json":
                prev_fields = {
                    k: existing_doc.get(k)
                    for k in ("benchmark", "memory_backend", "ingest_views", "surround_mode", "stop_gate_mode")
                    if existing_doc.get(k) is not None
                }
                prev_fields.setdefault("stop_gate_mode", "strict")
                if any(prev_fields.get(k) != arm_signature[k] for k in prev_fields):
                    raise ValueError(
                        f"Refusing cross-arm overwrite in {out_root}: "
                        f"existing={prev_fields} current={arm_signature}"
                    )
    except Exception:
        if created_claim:
            claim_path.unlink(missing_ok=True)
        raise
    profile = BENCHMARK_PROFILES[parity_profile or _DEFAULT_PARITY_PROFILE[bench]]
    if not episodes:
        atomic_write_json(
            out_root / "manifest.json",
            {
                "arm_signature": arm_signature,
                "planned_subtasks": [],
                "official_profile_name": profile.name,
                "official_success_distance_m": profile.success_distance_m,
            },
        )
        empty = summarize_official_benchmark_records(
            [], benchmark=bench, total_target_episodes=0, parity_profile=profile.name,
        )
        empty["arm_signature"] = arm_signature
        empty["memory_backend"] = mem_backend
        empty["ingest_views"] = ing_views
        empty["surround_mode"] = resolved_surround_mode
        empty["stop_gate_mode"] = stop_gate_mode
        empty["academic_protocol"] = build_academic_protocol(
            [],
            run_configs=[{
                "strict_ingest_parity": strict_ingest_parity,
                "ingest_views": ing_views,
                "surround_mode": resolved_surround_mode,
                "stop_gate_mode": stop_gate_mode,
            }],
            executor_mode=EXECUTOR_MODE,
        )
        empty["max_subtask_turns"] = eff_max_turns
        atomic_write_json(out_root / "summary.json", empty)
        # 空臂同样返回统一运行时上下文，单臂与共享池只消费空待跑分组和汇总
        return _PreparedOfficialArm(
            arm_id=arm_id,
            out_root=out_root,
            scene_dataset_config=Path(scene_dataset_config).resolve(),
            resolved_surround_mode=resolved_surround_mode,
            ing_views=ing_views,
            turn_angle_deg=float(turn_angle_deg),
            gpu_device_id=int(gpu_device_id),
            summary_lock=threading.Lock(),
            records_by_key={},
            grouped_pending={},
            make_sim_factory=None,
            run_episode_on_host=None,
            record_failure=None,
            flush_summary_locked=lambda: empty,
        )

    workers_req = max(1, int(max_workers))
    if workers_req > 1 and not hasattr(chat_client, "clone_for_session"):
        raise TypeError(
            "run_official_benchmark with max_workers > 1 requires chat_client.clone_for_session()"
        )

    # 官方运行启动时一次性固定期望模型，贯穿父客户端准入、克隆准入与每轮响应校验
    parent_cfg_init = getattr(chat_client, "config", None)
    parent_declared_model = str(
        getattr(parent_cfg_init, "model", "")
        or getattr(chat_client, "model", "")
        or ""
    ).strip()
    pinned_expected_model = str(expected_model or parent_declared_model or "").strip()

    def _assert_strict_same_model_client(
        client_obj: Any,
        *,
        label: str,
        expected_model_anchor: str = "",
        require_non_empty_anchor: bool = False,
    ) -> None:
        if not disallow_cross_model_fallback:
            return
        prim_cfg = getattr(client_obj, "config", None)
        prim_model = str(
            getattr(prim_cfg, "model", "")
            or getattr(client_obj, "model", "")
            or ""
        ).strip()
        anchor_model = str(expected_model_anchor or "").strip()
        if require_non_empty_anchor and not anchor_model:
            raise ValueError(
                f"Refusing official benchmark run ({label}) with disallow_cross_model_fallback=True: "
                "expected_model is empty and cannot be derived from chat_client; "
                "pass expected_model explicitly or set chat_client.config.model"
            )
        if anchor_model:
            if prim_model:
                if not _is_same_model_family(anchor_model, prim_model):
                    raise ValueError(
                        f"Refusing official benchmark run ({label}): "
                        f"primary model {prim_model!r} does not match expected model {anchor_model!r}"
                    )
            elif isinstance(client_obj, OpenCodeToolChatClient) or parent_declared_model:
                raise ValueError(
                    f"Refusing official benchmark run ({label}): "
                    f"primary model {prim_model!r} does not match expected model {anchor_model!r}"
                )
        eff_anchor = anchor_model or prim_model
        if isinstance(client_obj, OpenCodeToolChatClient):
            client_expected = str(getattr(client_obj, "expected_model", "") or "").strip()
            if (
                client_expected
                and eff_anchor
                and not _is_same_model_family(eff_anchor, client_expected)
            ):
                raise ValueError(
                    f"Refusing official benchmark run ({label}): "
                    f"expected_model {client_expected!r} does not match pinned model {eff_anchor!r}"
                )
            if not client_obj.disallow_cross_model_fallback or any(
                not _is_same_model_family(eff_anchor, str(getattr(fc, "model", "") or ""))
                for fc in client_obj.fallback_configs
            ):
                raise ValueError(
                    f"Refusing official benchmark run ({label}): "
                    "OpenCodeToolChatClient is not restricted to same-model-only routing"
                )
            return
        raw_fbs = tuple(getattr(client_obj, "fallback_configs", ()) or ())
        if raw_fbs:
            has_foreign_fb = any(
                not _is_same_model_family(eff_anchor, str(getattr(fc, "model", "") or ""))
                for fc in raw_fbs
            )
            if has_foreign_fb or not bool(getattr(client_obj, "disallow_cross_model_fallback", False)):
                raise ValueError(
                    f"Refusing official benchmark run ({label}) with disallow_cross_model_fallback=True: "
                    "custom chat_client carries fallback_configs that cannot enforce same-model-only routing"
                )

    # 严格同模型模式下，启动前对父客户端执行校验：
    # 1) 任何可执行补全的客户端在严格模式下必须固定非空 expected_model（否则直接 fail-fast）
    # 2) 非原生客户端含不可约束 fallback 或主模型冲突直接拦截
    if disallow_cross_model_fallback:
        parent_can_complete = callable(getattr(chat_client, "complete_turn", None))
        if isinstance(chat_client, OpenCodeToolChatClient):
            if not pinned_expected_model:
                raise ValueError(
                    "Refusing official benchmark run (parent_client) with disallow_cross_model_fallback=True: "
                    "expected_model is empty"
                )
            if parent_declared_model and not _is_same_model_family(
                pinned_expected_model, parent_declared_model
            ):
                raise ValueError(
                    f"Refusing official benchmark run (parent_client): "
                    f"primary model {parent_declared_model!r} does not match expected model {pinned_expected_model!r}"
                )
        else:
            _assert_strict_same_model_client(
                chat_client,
                label="parent_client",
                expected_model_anchor=pinned_expected_model,
                require_non_empty_anchor=parent_can_complete,
            )

    resolved_vision_endpoint = str(vision_endpoint or "").strip()
    if not resolved_vision_endpoint and vision_client is not None:
        resolved_vision_endpoint = str(getattr(vision_client, "endpoint", "") or "").strip()

    # 避免将凭据和瞬态连接状态写入运行收据。
    client_config = getattr(chat_client, "config", None)
    eff_fallback_configs = list(getattr(chat_client, "fallback_configs", ()))
    if disallow_cross_model_fallback and client_config is not None:
        primary_model_name = str(getattr(client_config, "model", "") or "")
        eff_fallback_configs = [
            fc for fc in eff_fallback_configs
            if _is_same_model_family(primary_model_name, str(getattr(fc, "model", "") or ""))
        ]
    configs = ([client_config] if client_config else []) + eff_fallback_configs
    chat_settings = [
        cfg.to_safe_dict() if hasattr(cfg, "to_safe_dict") else
        {key: getattr(cfg, key, None) for key in ("model", "provider", "temperature", "max_tokens")}
        for cfg in configs
    ]
    scene_cfg_path = Path(scene_dataset_config)
    config_digest = hashlib.sha256(scene_cfg_path.read_bytes()).hexdigest() if scene_cfg_path.is_file() else None
    privileges = {
        "localization": "simulator_exact_pose",
        "step_goal": "full_navmesh_shortest_path_follower",
        "traverse_stairs": "full_navmesh_landing_search",
        "dual_gate_euclidean_reference": "object_center",
    }

    def _expected_run_config(ep: OfficialEpisodeSpec, eff_ep_id: str, ep_sha: str) -> dict[str, Any]:
        seed_material = json.dumps([int(seed), bench, ep.scene_id, eff_ep_id]).encode()
        effective_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:4], "big")
        return {
            "benchmark": bench,
            "ablation_protocol_version": 3,
            "executor_mode": EXECUTOR_MODE,
            "evaluator_protocol": "profile_event_ledger",
            "parity_profile": {**asdict(profile), "column": profile.column, "comparator": profile.comparator},
            "episode_sha256": ep_sha,
            "scene_dataset_config": str(scene_cfg_path.resolve()),
            "scene_config_sha256": config_digest,
            "scene_root": str(Path(scene_root).resolve()) if scene_root else None,
            "episode_seed": effective_seed,
            "seed": seed,
            "chat_client": type(chat_client).__qualname__,
            "chat_configs": chat_settings,
            "model": getattr(chat_client, "model", None) or (pinned_expected_model or None),
            "requested_model": (
                pinned_expected_model
                or (str(getattr(client_config, "model", "") or "") if client_config is not None else "")
                or None
            ),
            "expected_model": pinned_expected_model or None,
            "disallow_cross_model_fallback": bool(disallow_cross_model_fallback),
            "circuit_open_s": getattr(chat_client, "circuit_open_s", None),
            **({"sticky_session_route": True} if getattr(chat_client, "sticky_session_route", False) else {}),
            "vision_endpoint_sha256": hashlib.sha256(resolved_vision_endpoint.encode()).hexdigest(),
            "vision_client": type(vision_client).__qualname__ if vision_client else None,
            "vision_enhance_overlay": vision_enhance_overlay,
            "vision_score_threshold": vision_score_threshold,
            "vision_fuse_threshold": vision_fuse_threshold,
            "max_context_tokens": max_context_tokens,
            "soft_compaction_tokens": soft_compaction_tokens,
            "max_active_images": max_active_images,
            "max_payload_bytes": max_payload_bytes,
            "image_offload_batch": image_offload_batch,
            "image_compress_max_bytes": image_compress_max_bytes,
            "image_jpeg_quality": image_jpeg_quality,
            "enable_vlm_region_summary": enable_vlm_region_summary,
            "executor_privileges": privileges,
            "approach_profile": approach_profile,
            "stop_radius_m": stop_radius_m,
            "memory_carryover": memory_carryover,
            "goat_object_category_pool": ep.goat_object_category_pool,
            "stop_advances_subtask": stop_advances_subtask,
            "pre_stop_sensor_gate": bool(pre_stop_sensor_gate),
            "max_pre_stop_rejects": max(0, int(max_pre_stop_rejects)),
            "stop_gate_mode": stop_gate_mode,
            "reset_occupancy_per_subtask": reset_occupancy_per_subtask,
            "memory_backend": mem_backend,
            "ingest_views": ing_views,
            "surround_mode": resolved_surround_mode,
            "strict_ingest_parity": bool(strict_ingest_parity),
            "strict_ablation_telemetry": bool(runner_factory_override is None or ing_views == "surround4"),
            "max_subtask_turns": eff_max_turns,
            "map_feed_mode": map_feed_mode,
            "enable_pixel_goal": enable_pixel_goal,
            "turn_angle_deg": turn_angle_deg,
            "gpu_device_id": gpu_device_id,
            "subtasks_count": len(ep.subtasks),
            "subtask_ids": [st.subtask_id for st in ep.subtasks],
            "subtask_goal_types": [st.goal_type for st in ep.subtasks],
        }

    # 为同 scene_id 或同 (scene_code, episode_id) 生成确定性去重后缀，彻底防止磁盘互相覆盖
    seen_ep_keys: set[tuple[str, str]] = set()
    seen_scene_code_keys: set[tuple[str, str]] = set()
    seen_art_paths: set[Path] = set()
    ep_slots: list[tuple[OfficialEpisodeSpec, str, Path, int, dict[str, Any]]] = []
    for ep in episodes:
        base_art = _episode_artifact_path(out_root, ep)
        occ = 1
        eff_ep_id = ep.episode_id
        art_path = base_art
        sc_key = ep.scene_code or Path(ep.scene_id).stem
        while (
            (ep.scene_id, eff_ep_id) in seen_ep_keys
            or (sc_key, eff_ep_id) in seen_scene_code_keys
            or art_path in seen_art_paths
        ):
            occ += 1
            eff_ep_id = f"{ep.episode_id}__dup{occ}"
            art_path = base_art.with_name(f"{base_art.stem}__dup{occ}{base_art.suffix}")
        seen_ep_keys.add((ep.scene_id, eff_ep_id))
        seen_scene_code_keys.add((sc_key, eff_ep_id))
        seen_art_paths.add(art_path)
        ep_sha = _episode_sha256(ep)
        slot_cfg = _expected_run_config(ep, eff_ep_id, ep_sha)
        cfg_bytes = json.dumps(slot_cfg, sort_keys=True, separators=(",", ":")).encode()
        slot_cfg["fingerprint_sha256"] = hashlib.sha256(cfg_bytes).hexdigest()
        ep_slots.append((ep, eff_ep_id, art_path, occ, slot_cfg))

    manifest = [
        {
            "slot_index": slot_idx,
            "benchmark": bench,
            "scene_id": ep.scene_id,
            "scene_code": ep.scene_code,
            "episode_id": eff_ep_id,
            "subtask_id": st.subtask_id,
            "report_path": str(art_path.relative_to(out_root)),
            "episode_sha256": slot_cfg["episode_sha256"],
            "run_config_sha256": slot_cfg["fingerprint_sha256"],
            "official_profile_name": profile.name,
            "official_success_distance_m": profile.success_distance_m,
            **({"source_episode_id": ep.episode_id, "occurrence_index": occ} if occ > 1 else {}),
        }
        for slot_idx, (ep, eff_ep_id, art_path, occ, slot_cfg) in enumerate(ep_slots)
        for st in ep.subtasks
    ]
    atomic_write_json(
        out_root / "manifest.json",
        {
            "arm_signature": arm_signature,
            "planned_subtasks": manifest,
            "official_profile_name": profile.name,
            "official_success_distance_m": profile.success_distance_m,
        },
    )

    records_by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    grouped_pending: dict[
        str, list[tuple[tuple[str, str, str, int], OfficialEpisodeSpec, str, int, Path, dict[str, Any]]]
    ] = {}
    summary_lock = threading.Lock()

    def _ep_key(ep_obj: OfficialEpisodeSpec, eff_ep_id: str, occ_idx: int) -> tuple[str, str, str, int]:
        return (ep_obj.scene_id, ep_obj.scene_code, eff_ep_id, occ_idx)

    ordered_keys = [_ep_key(ep, eff_ep_id, occ) for ep, eff_ep_id, _, occ, _ in ep_slots]

    def _resume_matches(
        existing: Mapping[str, Any], ep: OfficialEpisodeSpec, exp_cfg: Mapping[str, Any], eff_ep_id: str
    ) -> bool:
        if existing.get("status") != "ok":
            return False
        if existing.get("scene_id") != ep.scene_id or str(existing.get("episode_id")) != str(eff_ep_id):
            return False
        rc = existing.get("run_config")
        if not isinstance(rc, Mapping):
            return False
        rc = dict(rc)
        if "stop_gate_mode" not in rc:
            # 旧 strict 收据通过迁移字段并重算指纹参与比对，不改变历史文件。
            legacy_fingerprint = rc.get("fingerprint_sha256")
            rc.pop("fingerprint_sha256", None)
            legacy_recomputed = hashlib.sha256(
                json.dumps(rc, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if legacy_fingerprint != legacy_recomputed:
                return False
            rc["stop_gate_mode"] = "strict"
            migrated_fingerprint = hashlib.sha256(
                json.dumps(rc, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            rc["fingerprint_sha256"] = migrated_fingerprint
        # 用规范 JSON 序列化对比，防止 Python 中 True == 1 放过配置类型篡改
        if json.dumps(dict(rc), sort_keys=True, separators=(",", ":")) != json.dumps(
            dict(exp_cfg), sort_keys=True, separators=(",", ":")
        ):
            return False
        # 严格校验回执实际 subtasks 数量、唯一性与 ID 集合，防止缺失或重复子任务缩减分母后被续跑复用
        existing_subtasks = existing.get("subtasks")
        if not isinstance(existing_subtasks, list) or len(existing_subtasks) != len(ep.subtasks):
            return False
        if not all(isinstance(row, Mapping) for row in existing_subtasks):
            return False
        actual_sub_ids = [str(row.get("subtask_id") or "").strip() for row in existing_subtasks]
        expected_sub_ids = [str(st.subtask_id).strip() for st in ep.subtasks]
        if (
            not all(actual_sub_ids)
            or len(set(actual_sub_ids)) != len(actual_sub_ids)
            or set(actual_sub_ids) != set(expected_sub_ids)
        ):
            return False
        if detect_ingest_parity_violation(existing, run_config=exp_cfg) is not None:
            return False
        return True

    def _record_failure(
        ep: OfficialEpisodeSpec,
        eff_ep_id: str,
        occ: int,
        art_path: Path,
        run_config: Mapping[str, Any],
        reason: str,
        resolved_scene: str = "",
        subtask_errors: Mapping[str, str] | None = None,
        observed_views: Sequence[str] = (),
        missing_views: Sequence[str] = (),
        incomplete_frames: int = 0,
    ) -> None:
        dup_meta: dict[str, Any] = (
            {"source_episode_id": ep.episode_id, "occurrence_index": occ}
            if (occ > 1 or eff_ep_id != ep.episode_id)
            else {}
        )
        failure_subtasks = [
            {
                "subtask_id": st.subtask_id,
                "goal_type": st.goal_type,
                "scene_id": ep.scene_id,
                "scene_code": ep.scene_code,
                "episode_id": eff_ep_id,
                "valid_gt": not bool(_goal_input_error(st.goals)),
                "termination_reason": (subtask_errors or {}).get(st.subtask_id, reason),
            }
            for st in ep.subtasks
        ]
        record = {
            "status": "crashed", "executor_mode": EXECUTOR_MODE, "error": reason, "benchmark": ep.benchmark,
            "official_profile_name": run_config["parity_profile"]["name"],
            "official_success_distance_m": run_config["parity_profile"]["success_distance_m"],
            "academic_protocol": build_academic_protocol(
                failure_subtasks,
                run_configs=[run_config],
                episode_runs=[{
                    "scene_id": ep.scene_id, "scene_code": ep.scene_code,
                    "episode_id": eff_ep_id, "subtasks": failure_subtasks, "run_config": run_config,
                }],
                executor_mode=EXECUTOR_MODE,
            ),
            "episode_id": eff_ep_id, **dup_meta, "scene_id": ep.scene_id, "scene_code": ep.scene_code,
            "scene_split": classify_scene_split(ep.scene_id), "resolved_scene_path": resolved_scene,
            "run_config": run_config, "subtasks_count": len(ep.subtasks),
            "subtask_goal_types": [st.goal_type for st in ep.subtasks],
            "episode_all_subtasks_sr_0_25m": 0.0, "episode_all_subtasks_sr_1_0m": 0.0,
            "observed_ingest_view_names": sorted(str(v) for v in observed_views),
            "missing_ingest_view_names": sorted(str(v) for v in missing_views),
            "incomplete_surround_frames": int(incomplete_frames),
            "runtime_metrics": {},
            "subtasks": failure_subtasks,
        }
        art_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(art_path, record)
        records_by_key[_ep_key(ep, eff_ep_id, occ)] = record

    for ep, eff_ep_id, art_path, occ, exp_cfg in ep_slots:
        key = _ep_key(ep, eff_ep_id, occ)
        if resume and art_path.is_file():
            try:
                existing = json.loads(art_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and _resume_matches(existing, ep, exp_cfg, eff_ep_id):
                    records_by_key[key] = existing
                    continue
            except (OSError, ValueError):
                pass
        errors = {st.subtask_id: st.input_error for st in ep.subtasks if st.input_error}
        invalid_start = ep.start_position_hab is None or ep.start_rotation_xyzw is None
        if invalid_start or errors:
            reason = "invalid_episode_start" if invalid_start else "invalid_subtask_input"
            _record_failure(ep, eff_ep_id, occ, art_path, exp_cfg, reason, subtask_errors=errors)
            continue
        try:
            resolved_scene = resolve_scene_path(
                ep.scene_id, scene_dataset_config=scene_dataset_config, scene_root=scene_root,
            )
        except OSError as exc:
            _record_failure(ep, eff_ep_id, occ, art_path, exp_cfg, f"scene_resolution_failed: {exc}")
            continue
        grouped_pending.setdefault(resolved_scene, []).append((key, ep, eff_ep_id, occ, art_path, exp_cfg))

    def _flush_summary_locked() -> dict[str, Any]:
        ordered = [records_by_key[k] for k in ordered_keys if k in records_by_key]
        summary = summarize_official_benchmark_records(
            ordered,
            benchmark=bench,
            total_target_episodes=len(episodes),
            parity_profile=profile.name,
        )
        summary["subtasks_planned"] = len(manifest)
        summary["executor_privileges"] = privileges
        summary["stop_advances_subtask"] = stop_advances_subtask
        summary["pre_stop_sensor_gate"] = bool(pre_stop_sensor_gate)
        summary["max_pre_stop_rejects"] = max(0, int(max_pre_stop_rejects))
        summary["stop_gate_mode"] = stop_gate_mode
        summary["reset_occupancy_per_subtask"] = reset_occupancy_per_subtask
        summary["arm_signature"] = arm_signature
        summary["memory_backend"] = mem_backend
        summary["ingest_views"] = ing_views
        summary["surround_mode"] = resolved_surround_mode
        summary["strict_ingest_parity"] = bool(strict_ingest_parity)
        summary["max_subtask_turns"] = eff_max_turns
        summary["episodes_manifest"] = (str(episodes_manifest) if episodes_manifest else None)
        summary["goat_object_category_pool"] = all(ep.goat_object_category_pool for ep in episodes) if episodes else False
        summary["turn_angle_deg"] = round(float(turn_angle_deg), 3)
        atomic_write_json(out_root / "summary.json", summary)
        return summary

    with summary_lock:
        _flush_summary_locked()

    scene_cfg_str = str(scene_dataset_config)

    def _make_runner_for_scene(
        resolved_scene: str,
        *,
        sess_client: Any,
        sess_dir: Path,
        worker_vision: Any,
        ep_seed: int,
    ) -> Any:
        kwargs = {
            "scene_dataset_config": scene_cfg_str,
            "scene_id": resolved_scene,
            "chat_client": sess_client,
            "output_dir": sess_dir,
            "stop_radius_m": float(stop_radius_m),
            "memory_carryover": bool(memory_carryover),
            "stop_advances_subtask": stop_advances_subtask,
            "pre_stop_sensor_gate": bool(pre_stop_sensor_gate),
            "max_pre_stop_rejects": max(0, int(max_pre_stop_rejects)),
            "stop_gate_mode": stop_gate_mode,
            "reset_occupancy_per_subtask": reset_occupancy_per_subtask,
            "vision_client": worker_vision,
            "vision_enhance_overlay": bool(vision_enhance_overlay),
            "vision_score_threshold": float(vision_score_threshold),
            "vision_fuse_threshold": float(vision_fuse_threshold),
            "max_context_tokens": int(max_context_tokens),
            "soft_compaction_tokens": int(soft_compaction_tokens),
            "max_active_images": max_active_images,
            "max_payload_bytes": max_payload_bytes,
            "image_offload_batch": int(image_offload_batch),
            "image_compress_max_bytes": image_compress_max_bytes,
            "image_jpeg_quality": int(image_jpeg_quality),
            "enable_vlm_region_summary": bool(enable_vlm_region_summary),
            "memory_backend": mem_backend,
            "ingest_views": ing_views,
            "surround_mode": resolved_surround_mode,
            "strict_ingest_parity": bool(strict_ingest_parity),
            "map_feed_mode": str(map_feed_mode),
            "enable_pixel_goal": bool(enable_pixel_goal),
            "approach_profile": str(approach_profile),
            "turn_angle_deg": float(turn_angle_deg),
            "gpu_device_id": int(gpu_device_id),
            "seed": int(ep_seed),
        }
        if runner_factory_override is not None:
            return runner_factory_override(**kwargs)
        return HabitatAgentRunner(**kwargs)

    def _make_sim_factory(resolved_scene: str) -> Callable[[], Any]:
        if sim_factory_override is not None:
            return sim_factory_override(resolved_scene)
        probe_runner = _make_runner_for_scene(
            resolved_scene,
            sess_client=chat_client,
            sess_dir=out_root / "sessions" / "_probe",
            worker_vision=None,
            ep_seed=int(seed),
        )
        return probe_runner._create_sim

    def _run_episode_on_host(
        host: SharedHabitatSceneHost,
        resolved_scene: str,
        key: tuple[str, str, str, int],
        ep: OfficialEpisodeSpec,
        eff_ep_id: str,
        occ: int,
        art_path: Path,
        exp_cfg: Mapping[str, Any],
    ) -> tuple[tuple[str, str, str, int], dict[str, Any], Path]:
        t0 = time.perf_counter()
        # 对完整相对报告路径追加短哈希后缀，彻底避免跨目录同分隔符的会话目录与 session_id 碰撞
        rel_art = art_path.relative_to(out_root).as_posix()
        rel_tag = hashlib.sha256(rel_art.encode("utf-8")).hexdigest()[:8]
        safe_scene = art_path.parent.name
        safe_ep = art_path.stem
        sess_key = f"{safe_scene}__{safe_ep}__{rel_tag}"
        host_session_id = f"{session_id_prefix}__{sess_key}" if session_id_prefix else sess_key
        persist_sess_dir = out_root / "sessions" / sess_key
        use_scratch = scratch_root_path is not None
        if use_scratch:
            arm_tag = session_id_prefix or hashlib.sha256(str(out_root.resolve()).encode("utf-8")).hexdigest()[:8]
            scratch_root_path.mkdir(parents=True, exist_ok=True)
            sess_dir = Path(
                tempfile.mkdtemp(
                    prefix=f"p{os.getpid()}_{arm_tag}_{sess_key}_",
                    dir=str(scratch_root_path),
                )
            )
        else:
            sess_dir = persist_sess_dir
            sess_dir.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(chat_client, "clone_for_session"):
                clone_fn = chat_client.clone_for_session
                clone_kwargs: dict[str, Any] = {}
                # 分别探测严格同模型参数，保持只接收会话 ID 的旧客户端子类兼容
                try:
                    clone_params = inspect.signature(clone_fn).parameters
                    accepts_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in clone_params.values()
                    )
                    if isinstance(chat_client, OpenCodeToolChatClient) and (
                        accepts_var_kw or "disallow_cross_model_fallback" in clone_params
                    ):
                        clone_kwargs["disallow_cross_model_fallback"] = bool(
                            disallow_cross_model_fallback
                        )
                    if (
                        isinstance(chat_client, OpenCodeToolChatClient)
                        and pinned_expected_model
                        and (accepts_var_kw or "expected_model" in clone_params)
                    ):
                        clone_kwargs["expected_model"] = pinned_expected_model
                except (TypeError, ValueError):
                    pass
                sess_client = clone_fn(**clone_kwargs)
            else:
                sess_client = chat_client
            # 每个会话克隆重新准入并套逐轮响应校验，严格模式不得因并发降级
            sess_can_complete = callable(getattr(sess_client, "complete_turn", None)) or (
                runner_factory_override is None
            )
            _assert_strict_same_model_client(
                sess_client,
                label=f"session:{sess_key}",
                expected_model_anchor=pinned_expected_model,
                require_non_empty_anchor=sess_can_complete,
            )
            if disallow_cross_model_fallback and pinned_expected_model:
                sess_client = _StrictSameModelChatClientProxy(
                    sess_client,
                    expected_model=pinned_expected_model,
                )
            worker_vision = (
                VisionToolClient(resolved_vision_endpoint, timeout_s=eff_vision_timeout)
                if resolved_vision_endpoint
                else vision_client
            )
            ep_seed = exp_cfg["episode_seed"]
            runner = _make_runner_for_scene(
                resolved_scene,
                sess_client=sess_client,
                sess_dir=sess_dir,
                worker_vision=worker_vision,
                ep_seed=ep_seed,
            )
            subtasks = _build_episode_subtask_specs(ep, max_steps=eff_max_turns)
            priv_gt = official_subtask_to_private_gt(ep.subtasks)
            private_ref_poses = {
                st.subtask_id: (
                    st.image_goal_pos_hab,
                    st.image_goal_rot_xyzw,
                    st.image_goal_hfov_deg,
                )
                for st in ep.subtasks
                if st.goal_type == "image"
                and st.image_goal_pos_hab is not None
                and st.image_goal_rot_xyzw is not None
            }
            rep = runner.run_sequential_episode(
                subtasks,
                start_hab=ep.start_position_hab,
                start_rot_xyzw=ep.start_rotation_xyzw,
                private_gt_override=priv_gt,
                **(
                    {"private_ref_poses_by_subtask_id": private_ref_poses}
                    if private_ref_poses
                    else {}
                ),
                shared_scene_host=host,
                session_id=host_session_id,
                eval_mode_label=f"official_{bench}",
            )
            record = _enrich_episode_record(
                ep,
                rep,
                resolved_scene=resolved_scene,
                run_config=exp_cfg,
                effective_episode_id=eff_ep_id,
                occurrence_index=occ,
            )
            record["wall_s"] = round(float(record.get("wall_s") or (time.perf_counter() - t0)), 3)
            return key, record, art_path
        finally:
            if use_scratch:
                _copy_scratch_traces_and_cleanup(sess_dir, persist_sess_dir)

    return _PreparedOfficialArm(
        arm_id=arm_id,
        out_root=out_root,
        scene_dataset_config=Path(scene_dataset_config).resolve(),
        resolved_surround_mode=resolved_surround_mode,
        ing_views=ing_views,
        turn_angle_deg=float(turn_angle_deg),
        gpu_device_id=int(gpu_device_id),
        summary_lock=summary_lock,
        records_by_key=records_by_key,
        grouped_pending=grouped_pending,
        make_sim_factory=_make_sim_factory,
        run_episode_on_host=_run_episode_on_host,
        record_failure=_record_failure,
        flush_summary_locked=_flush_summary_locked,
    )


def _run_official_benchmark_locked(
    *,
    episodes: Sequence[OfficialEpisodeSpec],
    scene_dataset_config: str | Path,
    out_root: Path,
    chat_client: Any,
    bench: str,
    scene_root: str | Path | None,
    vision_client: Any,
    vision_endpoint: str,
    vision_enhance_overlay: bool,
    vision_score_threshold: float,
    vision_fuse_threshold: float,
    max_workers: int,
    stop_radius_m: float,
    memory_carryover: bool,
    goat_object_category_pool: bool,
    stop_advances_subtask: bool,
    pre_stop_sensor_gate: bool,
    max_pre_stop_rejects: int,
    stop_gate_mode: str,
    reset_occupancy_per_subtask: bool,
    parity_profile: str | None,
    max_context_tokens: int,
    soft_compaction_tokens: int,
    max_active_images: int | None,
    max_payload_bytes: int | None,
    image_offload_batch: int,
    image_compress_max_bytes: int | None,
    image_jpeg_quality: int,
    enable_vlm_region_summary: bool,
    mem_backend: str,
    ing_views: str,
    resolved_surround_mode: str,
    strict_ingest_parity: bool,
    eff_max_turns: int,
    map_feed_mode: str,
    enable_pixel_goal: bool,
    approach_profile: str,
    turn_angle_deg: float,
    gpu_device_id: int,
    seed: int,
    disallow_cross_model_fallback: bool,
    expected_model: str | None,
    resume: bool,
    episodes_manifest: str | Path | None,
    vision_timeout_s: float = 30.0,
    session_scratch_root: str | Path | None = None,
    sim_factory_override: Callable[[str], Callable[[], Any]] | None = None,
    runner_factory_override: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """在目录级排他锁保护下执行单臂签名认领、并发场景评测与汇总写入。"""
    workers_req = max(1, int(max_workers))
    arm = _prepare_official_benchmark_arm_locked(
        arm_id=out_root.name or "arm",
        episodes=episodes,
        scene_dataset_config=scene_dataset_config,
        out_root=out_root,
        chat_client=chat_client,
        bench=bench,
        scene_root=scene_root,
        vision_client=vision_client,
        vision_endpoint=vision_endpoint,
        vision_enhance_overlay=vision_enhance_overlay,
        vision_score_threshold=vision_score_threshold,
        vision_fuse_threshold=vision_fuse_threshold,
        max_workers=workers_req,
        stop_radius_m=stop_radius_m,
        memory_carryover=memory_carryover,
        goat_object_category_pool=goat_object_category_pool,
        stop_advances_subtask=stop_advances_subtask,
        pre_stop_sensor_gate=pre_stop_sensor_gate,
        max_pre_stop_rejects=max_pre_stop_rejects,
        stop_gate_mode=stop_gate_mode,
        reset_occupancy_per_subtask=reset_occupancy_per_subtask,
        parity_profile=parity_profile,
        max_context_tokens=max_context_tokens,
        soft_compaction_tokens=soft_compaction_tokens,
        max_active_images=max_active_images,
        max_payload_bytes=max_payload_bytes,
        image_offload_batch=image_offload_batch,
        image_compress_max_bytes=image_compress_max_bytes,
        image_jpeg_quality=image_jpeg_quality,
        enable_vlm_region_summary=enable_vlm_region_summary,
        mem_backend=mem_backend,
        ing_views=ing_views,
        resolved_surround_mode=resolved_surround_mode,
        strict_ingest_parity=strict_ingest_parity,
        eff_max_turns=eff_max_turns,
        map_feed_mode=map_feed_mode,
        enable_pixel_goal=enable_pixel_goal,
        approach_profile=approach_profile,
        turn_angle_deg=turn_angle_deg,
        gpu_device_id=gpu_device_id,
        seed=seed,
        disallow_cross_model_fallback=disallow_cross_model_fallback,
        expected_model=expected_model,
        resume=resume,
        episodes_manifest=episodes_manifest,
        vision_timeout_s=vision_timeout_s,
        session_scratch_root=session_scratch_root,
        session_id_prefix="",
        sim_factory_override=sim_factory_override,
        runner_factory_override=runner_factory_override,
    )

    for resolved_scene, scene_items in arm.grouped_pending.items():
        try:
            sim_factory = arm.make_sim_factory(resolved_scene)
            host = SharedHabitatSceneHost(
                sim_factory=sim_factory,
                target_categories=(),
                precompute_gt=False,
            )
        except Exception as exc:
            with arm.summary_lock:
                for key, ep, eff_ep_id, occ, art_path, exp_cfg in scene_items:
                    arm.record_failure(
                        ep, eff_ep_id, occ, art_path, exp_cfg,
                        f"scene_initialization_failed: {exc}", resolved_scene,
                    )
                arm.flush_summary_locked()
            continue

        with host:
            workers = max(1, min(workers_req, len(scene_items)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_to_meta = {
                    pool.submit(
                        arm.run_episode_on_host,
                        host,
                        resolved_scene,
                        key,
                        ep,
                        eff_ep_id,
                        occ,
                        art_path,
                        exp_cfg,
                    ): (key, ep, eff_ep_id, occ, art_path, exp_cfg)
                    for key, ep, eff_ep_id, occ, art_path, exp_cfg in scene_items
                }
                for fut in as_completed(fut_to_meta):
                    key, ep, eff_ep_id, occ, art_path, exp_cfg = fut_to_meta[fut]
                    try:
                        out_key, record, out_art = fut.result()
                    except Exception as exc:
                        ov = exc.observed_views if isinstance(exc, StrictIngestParityError) else ()
                        mv = exc.missing_views if isinstance(exc, StrictIngestParityError) else ()
                        inc = exc.incomplete_frames if isinstance(exc, StrictIngestParityError) else 0
                        with arm.summary_lock:
                            arm.record_failure(
                                ep, eff_ep_id, occ, art_path, exp_cfg,
                                f"{type(exc).__name__}: {exc}", resolved_scene,
                                observed_views=ov,
                                missing_views=mv,
                                incomplete_frames=inc,
                            )
                            arm.flush_summary_locked()
                        continue
                    with arm.summary_lock:
                        out_art.parent.mkdir(parents=True, exist_ok=True)
                        atomic_write_json(out_art, record)
                        arm.records_by_key[out_key] = record
                        arm.flush_summary_locked()

    with arm.summary_lock:
        return arm.flush_summary_locked()


__all__ = [
    "OFFICIAL_BENCHMARKS",
    "OfficialEpisodeSpec",
    "OfficialGoalObject",
    "OfficialSubtaskGoal",
    "evaluate_official_viewpoints_geodesic",
    "export_episodes_manifest",
    "load_official_episodes",
    "normalize_benchmark_name",
    "official_subtask_to_private_gt",
    "resolve_scene_path",
    "run_official_benchmark",
    "sample_stratified_episodes",
    "select_episodes_from_manifest",
    "summarize_official_benchmark_records",
    "normalize_stop_gate_mode",
]
