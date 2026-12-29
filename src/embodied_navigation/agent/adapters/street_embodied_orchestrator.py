"""街区/医院单指令具身闭环编排器（串联 S0/S1/S2、阶梯对冲快选与原生 Go2 仿真）。"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

from embodied_navigation.agent.adapters.backend_change_curator import BackendChangeCurator
from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import (
    OpenCodeTaskPlanner,
    extract_observation_sim_time_s,
    ingest_s2_curation_and_intent,
    resolve_thinking_options,
)
from embodied_navigation.agent.adapters.living_patrol_exam import (
    answer_living_patrol_questionnaire,
    export_living_alarm_reports,
    run_living_scorecard_subprocess,
)
from embodied_navigation.agent.adapters.street_patrol_config import (
    StreetPatrolConfig,
    freeze_street_patrol_config,
    load_street_patrol_config,
)
from embodied_navigation.agent.adapters.vlm_ocr import VlmSignageOcrBackend
from embodied_navigation.agent.runtime.hedged_fast_dispatch import (
    HedgedDispatchConfig,
    HedgedFastDispatcher,
)
from embodied_navigation.agent.runtime.llm_transport import RequestCancelToken
from embodied_navigation.agent.runtime.sentinel_transport import FastSentinelClient
from embodied_navigation.common.llm_config import LlmClientConfig, PROVIDER_PRESETS
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, read_json
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.project import project_root


def _contains_json_object(raw_text: str) -> bool:
    """判断流式响应文本中是否已出现首个完整 JSON 对象，用于 SSE 早停判定。"""
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw_text):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(raw_text[idx:])
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return True
    return False


def _build_hedged_slot_request_fn(
    sentinel_cfg: LlmClientConfig,
    allowed_image_roots: tuple[Path, ...],
) -> tuple[Any, Any]:
    """为对冲并发槽位构建线程安全且支持外部取消的请求回调及资源清理函数。"""
    slot_lock = threading.Lock()
    slot_clients: dict[int, FastSentinelClient] = {}

    def _get_slot_client(slot_idx: int) -> FastSentinelClient:
        with slot_lock:
            client = slot_clients.get(slot_idx)
            if client is None:
                client = FastSentinelClient(
                    sentinel_cfg,
                    allowed_image_roots=allowed_image_roots,
                )
                slot_clients[slot_idx] = client
            return client

    def _request_fn(
        messages: list[dict[str, Any]],
        slot_idx: int,
        _frame_seq: int,
        cancel_event: threading.Event,
    ) -> str:
        if cancel_event.is_set():
            return ""
        client = _get_slot_client(slot_idx)
        cancel_token = RequestCancelToken()
        done_event = threading.Event()

        def _watch_cancel() -> None:
            while not done_event.is_set():
                if cancel_event.wait(timeout=0.05):
                    if not done_event.is_set():
                        cancel_token.cancel()
                    return

        watcher = threading.Thread(target=_watch_cancel, daemon=True)
        watcher.start()
        try:
            body = client.build_request_body(messages)
            return client.transport.complete(
                body,
                deadline=time.monotonic() + float(sentinel_cfg.timeout_s),
                cancel_token=cancel_token,
                is_complete=_contains_json_object,
            )
        finally:
            done_event.set()
            watcher.join(timeout=0.1)

    def _close_slots() -> None:
        with slot_lock:
            clients = list(slot_clients.values())
            slot_clients.clear()
        for client in clients:
            try:
                client.transport.close()
            except Exception:
                pass

    return _request_fn, _close_slots


def build_hedged_street_runner(
    native_run_dir: Path,
    *,
    task_instruction: str,
    provider: str = "deepseek_official",
    planner_model: str | None = None,
    sentinel_model: str | None = None,
    pose_source: str = "livo_post_vio",
    max_hedges: int | None = None,
    stagger_ms: float | None = None,
    step_timeout_s: float | None = None,
    opening_scan: bool = False,
    preemption_cooldown_s: float | None = None,
    preemption_min_hits: int | None = None,
    fast_selector_hz: float | None = None,
    target_label: str | None = None,
    curator_cooldown_s: float | None = None,
    target_travel_m: float | None = None,
    short_hop_ttl_s: float | None = None,
    patrol_config: StreetPatrolConfig | None = None,
    patrol_deadline_sim_s: float | None = None,
) -> Phase5EmbodiedLiveRunner:
    """构建带阶梯对冲 S1 快选、`direction12` 动作集与统一配置的街区闭环运行器。"""
    cfg = patrol_config if patrol_config is not None else load_street_patrol_config()
    eff_max_hedges = int(cfg.fast_brain.max_hedges if max_hedges is None else max_hedges)
    eff_stagger_ms = float(cfg.fast_brain.stagger_ms if stagger_ms is None else stagger_ms)
    eff_step_timeout_s = float(cfg.motion.step_timeout_s if step_timeout_s is None else step_timeout_s)
    eff_preempt_cd = float(
        cfg.fast_brain.preemption_cooldown_s if preemption_cooldown_s is None else preemption_cooldown_s
    )
    eff_preempt_hits = int(
        cfg.fast_brain.preemption_min_hits if preemption_min_hits is None else preemption_min_hits
    )
    eff_fast_hz = float(cfg.fast_brain.hz if fast_selector_hz is None else fast_selector_hz)
    eff_curator_cd = float(
        cfg.perception_and_curator.curator_cooldown_s if curator_cooldown_s is None else curator_cooldown_s
    )
    eff_target_travel_m = cfg.target_travel_m if target_travel_m is None else target_travel_m
    eff_short_hop_ttl_s = float(cfg.motion.short_hop_ttl_s if short_hop_ttl_s is None else short_hop_ttl_s)

    run_dir = Path(native_run_dir).resolve()
    preset_model = str(PROVIDER_PRESETS.get(provider, {}).get("default_model", "deepseek-flash"))

    planner_extra, planner_to, planner_max_tokens = resolve_thinking_options(
        planner_model or preset_model,
        "disabled",
        base_timeout_s=cfg.slow_brain.timeout_s,
        base_max_tokens=cfg.slow_brain.max_tokens,
    )
    ocr_extra, ocr_to, ocr_max_tokens = resolve_thinking_options(
        sentinel_model or preset_model,
        "disabled",
        base_timeout_s=18.0,
        base_max_tokens=160,
    )
    sentinel_extra, _sentinel_to, _sentinel_max_tokens = resolve_thinking_options(
        sentinel_model or preset_model,
        "disabled",
        base_timeout_s=cfg.fast_brain.timeout_s,
        base_max_tokens=cfg.fast_brain.max_tokens,
    )

    planner_cfg = LlmClientConfig(
        provider=provider,
        model=planner_model,
        timeout_s=planner_to,
        max_tokens=planner_max_tokens,
        temperature=cfg.slow_brain.temperature,
        supports_vision=True,
        stream=True,
        extra_body=planner_extra,
    )
    ocr_cfg = LlmClientConfig(
        provider=provider,
        model=sentinel_model,
        timeout_s=ocr_to,
        max_tokens=ocr_max_tokens,
        temperature=0.0,
        supports_vision=True,
        stream=True,
        extra_body=ocr_extra,
    )
    sentinel_cfg = LlmClientConfig(
        provider=provider,
        model=sentinel_model,
        timeout_s=cfg.fast_brain.timeout_s,
        max_tokens=cfg.fast_brain.max_tokens,
        temperature=cfg.fast_brain.temperature,
        supports_vision=True,
        stream=True,
        extra_body=sentinel_extra,
    )

    planner_roots = (
        run_dir,
        run_dir / "capture",
        run_dir / "backend_curation",
        run_dir / "phase5_frames",
        run_dir / "phase5_live" / "frames",
    )
    sentinel_roots = (
        run_dir,
        run_dir / "phase5_frames",
        run_dir / "phase5_live" / "frames",
    )
    planner = OpenCodeTaskPlanner(planner_cfg, allowed_image_roots=planner_roots)
    ocr_backend = VlmSignageOcrBackend(ocr_cfg, min_max_tokens=128)
    request_fn, close_slots = _build_hedged_slot_request_fn(sentinel_cfg, sentinel_roots)
    dispatcher = HedgedFastDispatcher(
        config=HedgedDispatchConfig(
            stagger_ms=eff_stagger_ms,
            max_hedges=eff_max_hedges,
            disable_thinking=True,
            timeout_s=cfg.fast_brain.timeout_s,
            max_tokens=cfg.fast_brain.max_tokens,
        ),
        request_fn=request_fn,
    )
    orig_close = dispatcher.close

    def _close_with_slots() -> None:
        # 退出时先停异步对冲线程，再释放各槽位长连接池。
        orig_close()
        close_slots()

    dispatcher.close = _close_with_slots  # type: ignore[method-assign]

    backend_curator = BackendChangeCurator(
        run_dir / "capture",
        out_dir=run_dir / "backend_curation",
        run_dir=run_dir,
        pose_source=pose_source,
        provider=provider,
        model=sentinel_model,
        cooldown_s=eff_curator_cd,
        max_workers=1,
    )
    runner = Phase5EmbodiedLiveRunner(
        run_dir,
        task_instruction=task_instruction,
        planner=planner,
        ocr_backend=ocr_backend,
        target_label=target_label,
        pose_source=pose_source,
        step_timeout_s=eff_step_timeout_s,
        fast_selector_hz=eff_fast_hz,
        run_yield_drill=False,
        stop_on_exit=True,
        enable_fast_preemption=True,
        preemption_cooldown_s=eff_preempt_cd,
        preemption_min_hits=eff_preempt_hits,
        opening_scan=opening_scan,
        hedged_dispatcher=dispatcher,
        fast_action_schema="direction12",
        target_travel_m=eff_target_travel_m,
        backend_curator=backend_curator,
        max_subgoal_preempt_resumes=cfg.fast_brain.max_subgoal_preempt_resumes,
        inline_step_ocr=cfg.slow_brain.inline_step_ocr,
        short_hop_ttl_s=eff_short_hop_ttl_s,
        patrol_config=cfg,
        patrol_deadline_sim_s=patrol_deadline_sim_s,
    )
    if runner.bridge.fast_probe is not None:
        runner.bridge.fast_probe.stuck_watch_s = cfg.perception_and_curator.stuck_watch_s
        runner.bridge.fast_probe.stuck_escalate_s = cfg.perception_and_curator.stuck_escalate_s
    return runner


def _wait_for_fresh_pose(
    capture_dir: Path,
    *,
    timeout_s: float = 55.0,
) -> tuple[str, float] | None:
    """轮询邮箱观测直到出现新鲜且有限的 3D 位姿，返回 `(pose_source, sim_s)`。"""
    mailbox = waypoint_mailbox.mailbox_for(capture_dir)
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    next_heartbeat = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        obs = waypoint_mailbox.read_observation(mailbox)
        if isinstance(obs, dict):
            wps = obs.get("waypoints")
            if isinstance(wps, dict) and str(wps.get("phase", "")).lower() == "terminal":
                return None
            pose = obs.get("pose")
            if isinstance(pose, dict) and pose.get("fresh") is True:
                xyz = pose.get("position_xyz_m")
                if (
                    isinstance(xyz, (list, tuple))
                    and len(xyz) >= 3
                    and all(
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and math.isfinite(float(v))
                        for v in xyz[:3]
                    )
                ):
                    source = str(pose.get("source") or "livo_post_vio")
                    return source, extract_observation_sim_time_s(obs)
        now = time.monotonic()
        if now >= next_heartbeat:
            print("[street_agent] 等待新鲜位姿就绪...", flush=True)
            next_heartbeat = now + 5.0
        time.sleep(0.25)
    return None


def _send_fallback_stop(capture_dir: Path, pose_source: str = "livo_post_vio") -> dict[str, Any]:
    """在智能体异常或超时未触发正常停车时，尽最大努力向邮箱下发 stop 请求。"""
    mailbox = waypoint_mailbox.mailbox_for(capture_dir)
    run_id = waypoint_mailbox.run_id_for(mailbox) or ""
    try:
        return waypoint_mailbox.submit(
            mailbox,
            action="stop",
            ttl_s=15.0,
            pose_source=pose_source,
            run_id=run_id,
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _resolve_living_seconds(living: str) -> int:
    """从 `configs/simulation/street/living.json` 读取指定活体关卡的默认时长。"""
    spec = load_json(project_root() / "configs/simulation/street/living.json")
    return int(spec["episodes"][living]["seconds"])


def run_single_prompt_street_episode(
    *,
    task_instruction: str,
    domain: int,
    seconds: int | None,
    speed: float | None = None,
    scan_prefix: Path,
    lio_prefix: Path,
    urbanverse: Path | None = None,
    storefront: Path | None = None,
    living: str | None = None,
    bank: Path | None = None,
    population: int | None = None,
    seed: int | None = None,
    patrol_until: float | None = None,
    lio_threads: int | None = None,
    imu_profile: Path | None = None,
    operator_resolution_m: float | None = None,
    isaac_root: Path | None = None,
    max_steps: int | None = None,
    opening_scan: bool = False,
    provider: str = "deepseek_official",
    planner_model: str | None = None,
    sentinel_model: str | None = None,
    max_hedges: int | None = None,
    stagger_ms: float | None = None,
    agent_config: str | Path | None = None,
) -> dict[str, Any]:
    """启动原生街区/医院仿真并挂载单指令 S0/S1/S2 具身智能体完成闭环。"""
    from embodied_navigation.simulation.street import native

    eff_seconds = (
        int(seconds)
        if seconds is not None
        else (_resolve_living_seconds(living) if living else 150)
    )
    overrides: dict[str, Any] = {
        "motion": {"speed_mps": speed, "max_steps": max_steps},
        "fast_brain": {"max_hedges": max_hedges, "stagger_ms": stagger_ms},
        "simulation": {
            "operator_resolution_m": operator_resolution_m,
            "lio_threads": lio_threads,
        },
    }
    cfg = load_street_patrol_config(living=living, overlay_path=agent_config, overrides=overrides)
    eff_operator_res = cfg.simulation.operator_resolution_m
    eff_lio_threads = cfg.simulation.lio_threads
    eff_imu_profile = imu_profile
    if eff_imu_profile is None and cfg.simulation.imu_profile_relpath:
        candidate = project_root() / cfg.simulation.imu_profile_relpath
        if candidate.is_file():
            eff_imu_profile = candidate
    patrol_deadline_sim_s = max(15.0, float(eff_seconds) - float(cfg.motion.stop_margin_s))
    if patrol_until is not None:
        patrol_deadline_sim_s = min(patrol_deadline_sim_s, float(patrol_until))
    route_control = {
        "route_yaw_rate_rps": cfg.motion.route_yaw_rate_rps,
        "route_lateral_mps": cfg.motion.route_lateral_mps,
        "smooth_turn_max_error_deg": cfg.motion.route_smooth_turn_max_error_deg,
        "route_yaw_kp": cfg.motion.route_yaw_kp,
        "lookahead_m": cfg.motion.route_lookahead_m,
    }

    episode_holder: dict[str, Any] = {}

    def _agent_runner(capture_dir: Path) -> dict[str, Any]:
        native_run_dir = capture_dir.parent
        episode_dir = native_run_dir.parent
        episode_holder["episode_dir"] = str(episode_dir)
        summary_path = episode_dir / "embodied_agent_summary.json"
        frozen_path = freeze_street_patrol_config(cfg, episode_dir / "agent_config_frozen.json")
        summary: dict[str, Any] = {
            "task_instruction": task_instruction,
            "episode_dir": str(episode_dir),
            "frozen_config_path": str(frozen_path),
            "agent_config": cfg.to_dict(),
            "ok": False,
        }
        pose_source = "livo_post_vio"
        stop_confirmed = False
        try:
            ready = _wait_for_fresh_pose(capture_dir, timeout_s=cfg.motion.pose_wait_timeout_s)
            if ready is None:
                summary["error"] = "pose_unavailable_timeout"
                return summary
            pose_source, init_sim_s = ready
            summary["pose_source"] = pose_source
            summary["init_sim_s"] = round(init_sim_s, 3)
            runner = build_hedged_street_runner(
                native_run_dir,
                task_instruction=task_instruction,
                provider=provider,
                planner_model=planner_model,
                sentinel_model=sentinel_model,
                pose_source=pose_source,
                opening_scan=opening_scan,
                patrol_config=cfg,
                patrol_deadline_sim_s=patrol_deadline_sim_s,
            )
            agent_report = runner.run(max_steps=cfg.motion.max_steps)
            episode_holder["agent_report"] = agent_report
            stop_confirmed = (agent_report.get("stop_receipt") or {}).get("event") == "stop_accepted"
            summary.update(
                {
                    "ok": bool(stop_confirmed),
                    "terminal_status": agent_report.get("terminal_status"),
                    "steps_executed": agent_report.get("steps_executed"),
                    "estimated_travel_m": agent_report.get("estimated_travel_m"),
                    "accepted_goals": agent_report.get("accepted_goals"),
                    "reached_goals": agent_report.get("reached_goals"),
                    "native_reached_goals": agent_report.get("native_reached_goals"),
                    "subgoal_handoff_goals": agent_report.get("subgoal_handoff_goals"),
                    "fast_selector": agent_report.get("fast_selector"),
                    "backend_curator_stats": agent_report.get("backend_curator_stats"),
                    "curation_events": agent_report.get("curation_events"),
                    "dispatch_contacts": agent_report.get("dispatch_contacts"),
                    "slow_session": agent_report.get("slow_session"),
                    "s1_inner_loop_resumes": agent_report.get("s1_inner_loop_resumes"),
                    "stop_receipt": agent_report.get("stop_receipt"),
                }
            )
            return summary
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            return summary
        finally:
            if not stop_confirmed:
                summary["fallback_stop"] = _send_fallback_stop(capture_dir, pose_source=pose_source)
            atomic_write_json(summary_path, summary, ensure_ascii=False, indent=2)

    ok = native.run_go2(
        domain=domain,
        seconds=eff_seconds,
        speed=cfg.motion.speed_mps,
        scan_prefix=scan_prefix,
        lio_prefix=lio_prefix,
        urbanverse=urbanverse,
        storefront=storefront,
        isaac_root=isaac_root,
        living=living,
        bank=bank,
        population=population,
        seed=seed,
        patrol_until=patrol_until,
        lio_threads=eff_lio_threads,
        imu_profile=eff_imu_profile,
        operator_resolution_m=eff_operator_res,
        agent_runner=_agent_runner,
        route_control=route_control,
    )
    episode_dir_str = episode_holder.get("episode_dir")
    out: dict[str, Any] = {"episode_dir": episode_dir_str, "ok": bool(ok)}
    if episode_dir_str:
        ep_dir = Path(episode_dir_str)
        summary_path = ep_dir / "embodied_agent_summary.json"
        saved = read_json(summary_path)
        summary_obj: dict[str, Any] = dict(saved) if isinstance(saved, dict) else {}
        if ok and living:
            # 将耗时的终局报警与问卷移至主线程封包后执行，避免超过后台线程 join 宽限拖垮 summary 落盘。
            report_obj = episode_holder.get("agent_report")
            if not isinstance(report_obj, dict):
                loaded_rep = read_json(ep_dir / "native" / "phase5_live_report.json")
                report_obj = loaded_rep if isinstance(loaded_rep, dict) else None
            if isinstance(report_obj, dict):
                try:
                    reports = export_living_alarm_reports(ep_dir, report_obj, float(eff_seconds))
                    summary_obj["living_reports_count"] = len(reports)
                except Exception as exam_exc:
                    summary_obj["living_reports_error"] = f"{type(exam_exc).__name__}: {exam_exc}"
                try:
                    answers = answer_living_patrol_questionnaire(
                        ep_dir,
                        report_obj,
                        provider=provider,
                        model=planner_model,
                    )
                    summary_obj["living_answers_keys"] = sorted(answers)
                except Exception as exam_exc:
                    summary_obj["living_answers_error"] = f"{type(exam_exc).__name__}: {exam_exc}"
                atomic_write_json(summary_path, summary_obj, ensure_ascii=False, indent=2)
            reports_path = ep_dir / "agent_reports.json"
            answers_path = ep_dir / "agent_answers.json"
            if reports_path.is_file() and answers_path.is_file():
                scorecard = run_living_scorecard_subprocess(
                    ep_dir,
                    lio_prefix,
                    reports_path,
                    answers_path,
                )
                out["living_scorecard"] = scorecard
                execution = scorecard.get("execution") if isinstance(scorecard.get("execution"), dict) else {}
                out["ok"] = bool(
                    ok and execution.get("stop_ack") is True and execution.get("parking_confirmed") is True
                )
            else:
                out["ok"] = False
        if summary_obj:
            out["summary"] = summary_obj
    return out


__all__ = [
    "build_hedged_street_runner",
    "ingest_s2_curation_and_intent",
    "run_single_prompt_street_episode",
]
