"""用于实现真三层解耦并发的 Actor 模型共享场景 Habitat 宿主。

架构：
1. Vision Server（第 1 层）：单一无状态 GPU FastAPI 服务（SAM 3 + SigLIP）。
2. Agent Sessions（第 2 层）：N 个并发工作线程，各自拥有独立的
   ``PrefixStableContextManager``、``HierarchicalMemoryStore``、``GlobalRegionMemory``、
   ``TextureKeyframeSelector``、``DepthOccupancyGrid``、轻量 ``VisionToolClient``
   以及带故障转移的 LLM 客户端。
3. Shared Simulation Host（第 3 层）：绑定到专用 EGL 宿主线程的单个已加载 Habitat-Sim 场景实例，
   通过原子 RPC 队列复用各会话的机器人位姿槽位。

隔离契约：
- 槽位隔离覆盖**静态** HM3D 场景下三种固定离散身体动作（``move_forward``、``turn_left``、
  ``turn_right``）中的机器人**身体位姿（位置 + 旋转）**；动态物体、独立传感器安装位姿
  与物理仿真时间不按槽位隔离。
- 每次 ``create_session()`` 调用分配唯一的单调 ``generation`` 句柄；
  重复的活跃会话 ID 会被拒绝，``drop_session()`` 之后的过期代理会显式报错，
  而不会篡改其他活跃会话的位姿。
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from dataclasses import dataclass
import math
from pathlib import Path
import queue
import re
import threading
from typing import Any, Callable, Sequence, TypeVar

import numpy as np

from .scene_vision_cache import SceneVisionCache, SceneVisionProvider
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import ReferenceStateRestoreError
from embodied_navigation.perception.vision_tools import VisionToolClient
from embodied_navigation.planning.exploration.habitat import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
    build_private_hm3d_gt,
)

T = TypeVar("T")

_SAFE_DIR_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class _SessionPoseSlot:
    generation: int
    position: Any
    rotation: Any


def _clone_pose_value(val: Any) -> Any:
    if hasattr(val, "copy"):
        try:
            return val.copy()
        except Exception:
            pass
    if isinstance(val, np.ndarray):
        return val.copy()
    return val


def _clone_observations(obs: Any) -> Any:
    if isinstance(obs, dict):
        return {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in obs.items()
        }
    return obs


@dataclass
class _PureQuat:
    w: float
    x: float
    y: float
    z: float


@dataclass
class _PureAgentState:
    position: np.ndarray
    rotation: Any


def _snapshot_agent_state(st: Any) -> _PureAgentState:
    """将 Habitat/pybind11 的 AgentState 复制为纯 Python 线程安全对象。"""
    pos = np.asarray(st.position, dtype=np.float32).copy()
    rot = st.rotation
    if hasattr(rot, "w") and hasattr(rot, "x") and hasattr(rot, "y") and hasattr(rot, "z"):
        rot_safe: Any = _PureQuat(float(rot.w), float(rot.x), float(rot.y), float(rot.z))
    else:
        rot_safe = _clone_pose_value(rot)
    return _PureAgentState(position=pos, rotation=rot_safe)


def _validate_session_output_dirs(
    out_root: Path,
    session_specs: Sequence[tuple[str, Sequence[HabitatSubtaskSpec], int]],
) -> list[tuple[str, Path, Sequence[HabitatSubtaskSpec], int]]:
    """校验每个会话名称都映射到 ``out_root`` 下唯一的直接子目录。"""
    root_res = out_root.resolve()
    seen_names: set[str] = set()
    seen_dirs: set[Path] = set()
    validated: list[tuple[str, Path, Sequence[HabitatSubtaskSpec], int]] = []
    for raw_name, subs, seed in session_specs:
        name = str(raw_name).strip()
        if not name or name in (".", ".."):
            raise ValueError(f"Invalid session_name: {raw_name!r}")
        if "/" in name or "\\" in name or "\x00" in name:
            raise ValueError(f"Session name must not contain path separators: {raw_name!r}")
        if not _SAFE_DIR_RE.match(name):
            raise ValueError(f"Session name contains unsupported characters: {raw_name!r}")
        p = Path(name)
        if p.is_absolute() or len(p.parts) != 1:
            raise ValueError(f"Session name must be a single relative directory component: {raw_name!r}")
        cand = (root_res / name).resolve()
        if cand.parent != root_res:
            raise ValueError(f"Session output path escapes output_root: {raw_name!r}")
        if name in seen_names or cand in seen_dirs:
            raise ValueError(f"Duplicate session_name / output directory: {name!r}")
        seen_names.add(name)
        seen_dirs.add(cand)
        validated.append((name, cand, subs, int(seed)))
    return validated


class _ProxyAgentView:
    """由 ``HabitatSessionProxy.run_atomic`` 支撑的最小 ``sim.agents[0]`` 代理视图。"""

    def __init__(self, proxy: HabitatSessionProxy) -> None:
        self._proxy = proxy

    def get_state(self) -> Any:
        return self._proxy.run_atomic(lambda sim: _snapshot_agent_state(sim.agents[0].get_state()))

    def set_state(self, state: Any) -> None:
        pos = np.asarray(state.position, dtype=np.float32).copy()
        rot = state.rotation

        def _apply(sim: Any) -> None:
            st = sim.agents[0].get_state()
            st.position = pos
            if isinstance(rot, _PureQuat):
                import quaternion

                st.rotation = quaternion.quaternion(rot.w, rot.x, rot.y, rot.z)
            else:
                st.rotation = _clone_pose_value(rot)
            sim.agents[0].set_state(st)

        self._proxy.run_atomic(_apply)


class HabitatSessionProxy:
    """由 ``SharedHabitatSceneHost`` 支撑的线程安全单会话仿真器门面。

    与 ``HabitatWorldDaemon`` 接口兼容（``agents[0]``、``get_sensor_observations``、``step``），
    同时暴露 ``run_atomic(fn)`` 用于多步 follower / NavMesh 操作。
    固定代理方法（``get_state``、``get_sensor_observations``、``step``）在跨线程前
    会将所有原生 pybind11 缓冲区复制为线程安全的 Python/NumPy 对象。
    """

    def __init__(self, host: SharedHabitatSceneHost, session_id: str, *, generation: int) -> None:
        self._host = host
        self.session_id = str(session_id)
        self.generation = int(generation)
        self.agents = [_ProxyAgentView(self)]

    def run_atomic(self, fn: Callable[[Any], T]) -> T:
        return self._host.execute_for_session(
            self.session_id, fn, generation=self.generation
        )

    def get_sensor_observations(self) -> Any:
        return self.run_atomic(lambda sim: _clone_observations(sim.get_sensor_observations()))

    def step(self, action: str) -> Any:
        return self.run_atomic(lambda sim: _clone_observations(sim.step(action)))

    def drop(self) -> None:
        self._host.drop_session(self.session_id, generation=self.generation)


class SharedHabitatSceneHost:
    """服务多个并发隔离会话的单 EGL 线程 Habitat 场景宿主。

    在静态场景上隔离并发会话之间的机器人**身体位姿**（位置 + 旋转）。
    调用方绝对不能从 ``run_atomic`` 回调返回原生 pybind11 ``sim`` / ``agent`` / ``pathfinder`` 对象，
    也不得在回调内部重入调用宿主 RPC。
    """

    def __init__(
        self,
        *,
        sim_factory: Callable[[], Any],
        target_categories: Sequence[str] = (),
        precompute_gt: bool = True,
        gt_num_samples: int = 260,
        gt_seed: int = 42,
        gt_max_view_dist_m: float = 1.8,
        startup_timeout_s: float = 120.0,
        rpc_timeout_s: float = 60.0,
    ) -> None:
        self.vision_cache = SceneVisionCache()
        self._sim_factory = sim_factory
        self._target_categories = tuple(
            sorted({str(c).strip().lower() for c in target_categories if str(c).strip()})
        )
        self._precompute_gt = bool(precompute_gt)
        self._gt_num_samples = int(gt_num_samples)
        self._gt_seed = int(gt_seed)
        self._gt_max_view_dist_m = float(gt_max_view_dist_m)
        self._startup_timeout_s = float(startup_timeout_s)
        self._rpc_timeout_s = float(rpc_timeout_s)
        if not math.isfinite(self._startup_timeout_s) or self._startup_timeout_s <= 0.0:
            raise ValueError("startup_timeout_s 必须为有限正数")
        if not math.isfinite(self._rpc_timeout_s) or self._rpc_timeout_s <= 0.0:
            raise ValueError("rpc_timeout_s 必须为有限正数")
        self._cmd_q: queue.Queue[
            tuple[str | None, int | None, Callable[[Any], Any] | None, Future[Any]] | None
        ] = queue.Queue()
        self._slots: dict[str, _SessionPoseSlot] = {}
        self._next_generation: int = 0
        self._ready = threading.Event()
        self._startup_exc: BaseException | None = None
        self._closed = False
        self._unhealthy_reason: str | None = None
        self._close_lock = threading.Lock()
        self.private_gt: dict[str, list[HabitatObjectGT]] = {}
        self.gt_precomputed: bool = False
        self.gt_params: dict[str, Any] = {
            "num_samples": self._gt_num_samples,
            "seed": self._gt_seed,
            "max_view_dist_m": self._gt_max_view_dist_m,
            "categories": list(self._target_categories),
        }
        self.default_init_position: Any = None
        self.default_init_rotation: Any = None
        self.close_timed_out: bool = False
        self._owner_thread = threading.Thread(
            target=self._owner_loop, name="habitat-scene-owner", daemon=True
        )
        self._owner_thread.start()
        if not self._ready.wait(timeout=self._startup_timeout_s):
            with self._close_lock:
                self._closed = True
                self._unhealthy_reason = "startup_timeout"
            raise TimeoutError(
                f"SharedHabitatSceneHost 启动超过 {self._startup_timeout_s:.1f}s"
            )
        if self._startup_exc is not None:
            self._owner_thread.join(timeout=15.0)
            raise self._startup_exc

    def cached_vision(self, provider: Any, scene_id: str, endpoint: str = "") -> SceneVisionProvider:
        return SceneVisionProvider(provider, self.vision_cache, scene_id, endpoint)

    def _assert_not_owner_thread(self) -> None:
        if threading.get_ident() == self._owner_thread.ident:
            raise RuntimeError("Re-entrant RPC from habitat-scene-owner thread is forbidden")

    def _owner_loop(self) -> None:
        sim: Any = None
        try:
            try:
                sim = self._sim_factory()
                st0 = sim.agents[0].get_state()
                self.default_init_position = _clone_pose_value(st0.position)
                self.default_init_rotation = _clone_pose_value(st0.rotation)
                if self._precompute_gt and self._target_categories:
                    self.private_gt = build_private_hm3d_gt(
                        sim,
                        target_categories=self._target_categories,
                        num_samples=self._gt_num_samples,
                        seed=self._gt_seed,
                        max_view_dist_m=self._gt_max_view_dist_m,
                    )
                    self.gt_precomputed = True
            except BaseException as exc:  # pragma: no cover - surfaced to caller via _startup_exc
                self._startup_exc = exc
                self._ready.set()
                return
            self._ready.set()

            restore_failure = None
            while True:
                item = self._cmd_q.get()
                if item is None:
                    break
                session_id, expected_gen, fn, fut = item
                if fut.cancelled():
                    continue
                try:
                    if session_id is not None:
                        if restore_failure is not None:
                            raise RuntimeError("scene_quarantined_after_reference_restore") from restore_failure
                        sid = str(session_id).strip()
                        slot = self._slots.get(sid)
                        if slot is None or (
                            expected_gen is not None and slot.generation != expected_gen
                        ):
                            raise RuntimeError(
                                f"stale_or_dropped_session: {sid!r} (expected_gen={expected_gen})"
                            )
                        st = sim.agents[0].get_state()
                        st.position = _clone_pose_value(slot.position)
                        st.rotation = _clone_pose_value(slot.rotation)
                        sim.agents[0].set_state(st)
                        try:
                            res = fn(sim) if fn is not None else None
                        finally:
                            # 始终将仿真器 RPC 结束后的真实位姿回写至当前活跃槽位，
                            # 防止异常发生前的部分步进造成状态分叉。
                            if sid in self._slots and self._slots[sid].generation == slot.generation:
                                st_after = sim.agents[0].get_state()
                                self._slots[sid] = _SessionPoseSlot(
                                    generation=slot.generation,
                                    position=_clone_pose_value(st_after.position),
                                    rotation=_clone_pose_value(st_after.rotation),
                                )
                    else:
                        res = fn(sim) if fn is not None else None
                    if not fut.cancelled():
                        fut.set_result(res)
                except BaseException as exc:
                    if isinstance(exc, ReferenceStateRestoreError):
                        restore_failure = exc
                    if not fut.cancelled():
                        fut.set_exception(exc)
        finally:
            if sim is not None and hasattr(sim, "close"):
                try:
                    sim.close()
                except Exception:
                    pass

    def create_session(
        self,
        session_id: str,
        *,
        position: Any = None,
        rotation: Any = None,
    ) -> HabitatSessionProxy:
        """在此共享场景宿主上注册一个隔离的机器人位姿槽位。"""
        sid = str(session_id).strip()
        if not sid:
            raise ValueError("session_id must be non-empty")

        def _init_slot(sim: Any) -> int:
            if sid in self._slots:
                raise ValueError(f"Duplicate active session_id: {sid!r}")
            self._next_generation += 1
            gen = self._next_generation
            st = sim.agents[0].get_state()
            pos = _clone_pose_value(
                position if position is not None else self.default_init_position
            )
            rot = _clone_pose_value(
                rotation if rotation is not None else self.default_init_rotation
            )
            st.position = pos
            st.rotation = rot
            sim.agents[0].set_state(st)
            self._slots[sid] = _SessionPoseSlot(generation=gen, position=pos, rotation=rot)
            return gen

        gen = self.execute_raw(_init_slot)
        return HabitatSessionProxy(self, sid, generation=gen)

    def drop_session(self, session_id: str, *, generation: int | None = None) -> bool:
        """注销活跃会话槽位；若传入 ``generation``，则仅在代次匹配时注销。"""
        sid = str(session_id).strip()

        def _drop(_sim: Any) -> bool:
            slot = self._slots.get(sid)
            if slot is None:
                return False
            if generation is not None and slot.generation != int(generation):
                return False
            self._slots.pop(sid, None)
            return True

        return self.execute_raw(_drop)

    def _wait_future(self, fut: Future[T], timeout_s: float | None) -> T:
        """带截止时间等待宿主 RPC 完成；超时后标记宿主不健康以阻止后续会话堆积死锁。"""
        eff_timeout = self._rpc_timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
            raise ValueError("timeout_s 必须为有限正数")
        try:
            return fut.result(timeout=eff_timeout)
        except (TimeoutError, FuturesTimeoutError) as exc:
            fut.cancel()
            with self._close_lock:
                self._unhealthy_reason = "rpc_timeout"
            raise TimeoutError(f"SharedHabitatSceneHost RPC exceeded {eff_timeout:.1f}s") from exc

    def _drain_pending_futures(self) -> None:
        """宿主退出超时时排空队列中尚未完成的 RPC，避免同宿主其它线程永久阻塞。"""
        while True:
            try:
                item = self._cmd_q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                continue
            _sid, _gen, _fn, fut = item
            if not fut.done():
                fut.set_exception(RuntimeError("SharedHabitatSceneHost closed"))

    def execute_raw(self, fn: Callable[[Any], T], *, timeout_s: float | None = None) -> T:
        self._assert_not_owner_thread()
        with self._close_lock:
            if self._closed:
                raise RuntimeError("SharedHabitatSceneHost is closed")
            if self._unhealthy_reason is not None:
                raise RuntimeError(f"SharedHabitatSceneHost unhealthy: {self._unhealthy_reason}")
            fut: Future[T] = Future()
            self._cmd_q.put((None, None, fn, fut))
        return self._wait_future(fut, timeout_s)

    def execute_for_session(
        self,
        session_id: str,
        fn: Callable[[Any], T],
        *,
        generation: int | None = None,
        timeout_s: float | None = None,
    ) -> T:
        self._assert_not_owner_thread()
        with self._close_lock:
            if self._closed:
                raise RuntimeError("SharedHabitatSceneHost is closed")
            if self._unhealthy_reason is not None:
                raise RuntimeError(f"SharedHabitatSceneHost unhealthy: {self._unhealthy_reason}")
            fut: Future[T] = Future()
            self._cmd_q.put((str(session_id).strip(), generation, fn, fut))
        return self._wait_future(fut, timeout_s)

    def close(self) -> None:
        self._assert_not_owner_thread()
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._cmd_q.put(None)
        self._owner_thread.join(timeout=15.0)
        if self._owner_thread.is_alive():
            self.close_timed_out = True
            self._drain_pending_futures()
            raise TimeoutError("SharedHabitatSceneHost owner thread did not stop within 15s")

    def __enter__(self) -> SharedHabitatSceneHost:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def run_concurrent_scene_sessions(
    *,
    scene_dataset_config: str | Path,
    scene_id: str | Path,
    output_root: str | Path,
    session_specs: Sequence[tuple[str, Sequence[HabitatSubtaskSpec], int]],
    chat_client: Any,
    vision_client: Any = None,
    vision_endpoint: str = "",
    vision_enhance_overlay: bool = True,
    vision_score_threshold: float = 0.25,
    vision_fuse_threshold: float = 0.35,
    max_workers: int = 3,
    stop_radius_m: float = 1.8,
    max_context_tokens: int = 1_000_000,
    soft_compaction_tokens: int = 350_000,
    max_active_images: int | None = 50,
    max_payload_bytes: int | None = 14 * 1024 * 1024,
    image_offload_batch: int = 20,
    image_compress_max_bytes: int | None = 200_000,
    image_jpeg_quality: int = 85,
    enable_vlm_region_summary: bool = True,
    surround_mode: str = "none",
    map_feed_mode: str = "global_only",
    enable_pixel_goal: bool = True,
    approach_profile: str = "standard",
    turn_angle_deg: float = 30.0,
    gpu_device_id: int = 0,
    gt_num_samples: int = 260,
    gt_seed: int = 42,
    share_vision_cache: bool = True,
) -> dict[str, dict[str, Any]]:
    """在单个已加载的 Habitat 场景上并发运行多个独立的 Agent 会话。

    ``session_specs`` 中的每一项为 ``(session_name, subtasks, seed)``，各自拥有
    经校验的直接子输出目录、隔离的记忆与上下文、克隆的 LLM 客户端会话、
    轻量 ``VisionToolClient`` 以及机器人位姿槽位。
    """
    from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner

    if not session_specs:
        return {}

    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    validated_specs = _validate_session_output_dirs(out_root, session_specs)

    if len(validated_specs) > 1 and not hasattr(chat_client, "clone_for_session"):
        raise TypeError(
            "run_concurrent_scene_sessions with >1 session requires chat_client.clone_for_session()"
        )

    resolved_vision_endpoint = str(vision_endpoint or "").strip()
    if not resolved_vision_endpoint and vision_client is not None:
        resolved_vision_endpoint = str(getattr(vision_client, "endpoint", "") or "").strip()

    all_cats = tuple(
        sorted(
            {
                st.target_category.strip().lower()
                for _name, _dir, subs, _seed in validated_specs
                for st in subs
                if st.target_category.strip()
            }
        )
    )
    max_stop_r = max(
        (float(st.stop_radius_m) for _name, _dir, subs, _seed in validated_specs for st in subs),
        default=float(stop_radius_m),
    )

    probe_runner = HabitatAgentRunner(
        scene_dataset_config=scene_dataset_config,
        scene_id=scene_id,
        chat_client=chat_client,
        output_dir=out_root,
        stop_radius_m=stop_radius_m,
        vision_client=None,
        vision_enhance_overlay=vision_enhance_overlay,
        vision_score_threshold=vision_score_threshold,
        vision_fuse_threshold=vision_fuse_threshold,
        max_context_tokens=max_context_tokens,
        soft_compaction_tokens=soft_compaction_tokens,
        max_active_images=max_active_images,
        max_payload_bytes=max_payload_bytes,
        image_offload_batch=image_offload_batch,
        image_compress_max_bytes=image_compress_max_bytes,
        image_jpeg_quality=image_jpeg_quality,
        enable_vlm_region_summary=enable_vlm_region_summary,
        surround_mode=surround_mode,
        map_feed_mode=map_feed_mode,
        enable_pixel_goal=enable_pixel_goal,
        approach_profile=approach_profile,
        turn_angle_deg=turn_angle_deg,
        gpu_device_id=gpu_device_id,
        seed=gt_seed,
    )

    results: dict[str, dict[str, Any]] = {}
    with SharedHabitatSceneHost(
        sim_factory=probe_runner._create_sim,
        target_categories=all_cats,
        precompute_gt=True,
        gt_num_samples=gt_num_samples,
        gt_seed=gt_seed,
        gt_max_view_dist_m=max_stop_r,
    ) as host:

        def _run_one(
            name: str, sess_dir: Path, subs: Sequence[HabitatSubtaskSpec], seed: int
        ) -> tuple[str, dict[str, Any]]:
            sess_client = (
                chat_client.clone_for_session()
                if hasattr(chat_client, "clone_for_session")
                else chat_client
            )
            worker_vision = (
                VisionToolClient(resolved_vision_endpoint, timeout_s=10.0)
                if resolved_vision_endpoint
                else vision_client
            )
            if share_vision_cache and worker_vision is not None:
                worker_vision = host.cached_vision(worker_vision, str(scene_id), resolved_vision_endpoint)
            sess_runner = HabitatAgentRunner(
                scene_dataset_config=scene_dataset_config,
                scene_id=scene_id,
                chat_client=sess_client,
                output_dir=sess_dir,
                stop_radius_m=stop_radius_m,
                vision_client=worker_vision,
                vision_enhance_overlay=vision_enhance_overlay,
                vision_score_threshold=vision_score_threshold,
                vision_fuse_threshold=vision_fuse_threshold,
                max_context_tokens=max_context_tokens,
                soft_compaction_tokens=soft_compaction_tokens,
                max_active_images=max_active_images,
                max_payload_bytes=max_payload_bytes,
                image_offload_batch=image_offload_batch,
                image_compress_max_bytes=image_compress_max_bytes,
                image_jpeg_quality=image_jpeg_quality,
                enable_vlm_region_summary=enable_vlm_region_summary,
                surround_mode=surround_mode,
                map_feed_mode=map_feed_mode,
                enable_pixel_goal=enable_pixel_goal,
                approach_profile=approach_profile,
                turn_angle_deg=turn_angle_deg,
                gpu_device_id=gpu_device_id,
                seed=seed,
            )
            rep = sess_runner.run_sequential_episode(
                subs,
                shared_scene_host=host,
                session_id=name,
                eval_mode_label="concurrent_independent",
            )
            return name, rep

        workers = max(1, min(int(max_workers), len(validated_specs)))
        validated_specs.sort(key=lambda spec: sum(st.max_primitive_steps for st in spec[2]), reverse=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_meta = {
                pool.submit(_run_one, name, sess_dir, subs, seed): (name, seed)
                for name, sess_dir, subs, seed in validated_specs
            }
            for fut in as_completed(fut_to_meta):
                name, seed = fut_to_meta[fut]
                try:
                    out_name, rep = fut.result()
                    results[out_name] = rep
                except BaseException as exc:
                    results[name] = {
                        "status": "error",
                        "session_id": name,
                        "seed": seed,
                        "eval_mode": "concurrent_independent",
                        "sr": 0.0,
                        "spl": 0.0,
                        "false_stops": 0,
                        "wall_s": 0.0,
                        "runtime_metrics": {},
                        "error": f"{type(exc).__name__}: {exc}",
                    }
    return results


__all__ = [
    "HabitatSessionProxy",
    "SharedHabitatSceneHost",
    "run_concurrent_scene_sessions",
]
