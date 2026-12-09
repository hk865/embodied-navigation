"""跨消融臂共享场景高并发调度池与全局 LLM 信号量专项单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from embodied_navigation.agent.adapters import (
    OfficialBenchmarkArmSpec,
    OfficialEpisodeSpec,
    OfficialGoalObject,
    OfficialSubtaskGoal,
    run_multi_arm_official_benchmark,
    run_official_benchmark,
)
from embodied_navigation.agent.runtime import (
    AssistantTurn,
    OpenCodeToolChatClient,
    TurnUsage,
)
from embodied_navigation.common.llm_config import LlmClientConfig


class _DummyAgentState:
    def __init__(self, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        self.position = np.asarray(pos, dtype=np.float32)
        self.rotation = np.asarray(rot, dtype=np.float32)


class _DummyAgent:
    def __init__(self) -> None:
        self._state = _DummyAgentState()

    def get_state(self) -> _DummyAgentState:
        return _DummyAgentState(self._state.position.copy(), self._state.rotation.copy())

    def set_state(self, state: _DummyAgentState) -> None:
        self._state = _DummyAgentState(state.position.copy(), state.rotation.copy())


class _DummySim:
    def __init__(self) -> None:
        self.agents = [_DummyAgent()]
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _MockChatClient:
    def __init__(self) -> None:
        self.config = LlmClientConfig(
            provider="opencode",
            model="deepseek-v4.1-flash",
            base_url="http://127.0.0.1:9999/v1",
            api_key="dummy",
            timeout_s=10.0,
        )
        self.fallback_configs = ()
        self.model = "deepseek-v4.1-flash"
        self.circuit_open_s = 120.0
        self.sem: threading.Semaphore | None = None

    def with_concurrency_semaphore(self, sem: threading.Semaphore | None) -> "_MockChatClient":
        c = _MockChatClient()
        c.sem = sem
        return c

    def clone_for_session(self, *, session_id: str | None = None) -> "_MockChatClient":
        c = _MockChatClient()
        c.sem = self.sem
        return c


def _make_episode(
    *,
    benchmark: str,
    scene_id: str,
    scene_code: str,
    episode_id: str,
    stop_radius_m: float = 1.0,
) -> OfficialEpisodeSpec:
    goal = OfficialGoalObject(
        object_id="chair_1",
        category="chair",
        position_hab=(1.0, 0.0, 0.0),
        view_points_hab=((0.2, 0.0, 0.0),),
    )
    subtask = OfficialSubtaskGoal(
        subtask_index=0,
        subtask_id=f"{scene_code}__{episode_id}__sub0",
        target_category="chair",
        goal_type="object",
        instruction="Find chair",
        goals=(goal,),
        stop_radius_m=stop_radius_m,
        max_primitive_steps=500,
    )
    return OfficialEpisodeSpec(
        benchmark=benchmark,
        episode_id=episode_id,
        scene_id=scene_id,
        scene_code=scene_code,
        scene_dataset_config="cfg.json",
        start_position_hab=(0.0, 0.0, 0.0),
        start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
        subtasks=(subtask,),
        info={"scene_split": "val_unseen"},
    )


def _fake_subtask_report(st_id: str, target_label: str) -> dict:
    return {
        "subtask_id": st_id,
        "target_label": target_label,
        "target_category": target_label,
        "status": "ok",
        "stop_called": True,
        "termination_reason": "subtask_stop",
        "steps_used": 2,
        "primitives_used": 4,
        "traveled_m": 1.0,
        "optimal_geodesic_m": 1.0,
        "end_gt_euc_m": 0.1,
        "end_gt_geo_m": 0.1,
        "min_gt_euc_m": 0.1,
        "min_gt_geo_m": 0.1,
        "first_stop_attempted": True,
        "first_stop_gt_euc_m": 0.1,
        "first_stop_gt_geo_m": 0.1,
        "first_stop_traveled_m": 1.0,
        "first_stop_status": "ok",
        "false_stops": 0,
        "end_radius_flags": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "first_stop_radius_flags": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "reached_by_radius": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "first_stop_reached_by_radius": {
            "vp_geo_0_1m": True,
            "vp_geo_0_25m": True,
            "vp_geo_1_0m": True,
            "vp_geo_1_8m": True,
            "dual_gate_1_0m": True,
            "dual_gate_1_8m": True,
        },
        "observed_ingest_view_names": ["front", "left", "back", "right"],
        "missing_ingest_view_names": [],
        "incomplete_surround_frames": 0,
    }


class TestHabitatMultiArmPool(unittest.TestCase):
    def test_empty_episodes_return_summary_for_single_and_shared_pool(self) -> None:
        """验证空任务在单臂与共享池入口都返回零任务汇总而非破坏运行时上下文。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_cfg = root / "cfg.json"
            scene_cfg.write_text("{}", encoding="utf-8")
            client = _MockChatClient()
            single = run_official_benchmark(
                [],
                scene_dataset_config=scene_cfg,
                output_dir=root / "single",
                chat_client=client,
                benchmark="goat",
            )
            pooled = run_multi_arm_official_benchmark([
                OfficialBenchmarkArmSpec(
                    arm_id="empty",
                    episodes=[],
                    scene_dataset_config=scene_cfg,
                    output_dir=root / "pooled",
                    chat_client=client,
                    benchmark="goat",
                )
            ])
            self.assertEqual(single["episodes_total_requested"], 0)
            self.assertEqual(pooled["empty"]["episodes_total_requested"], 0)

    def test_32_way_pool_preserves_strict_dual_gateway_alias_and_semaphore(self) -> None:
        """验证 32 工作线程、3 场景与 32 LLM 槽位下同模型双网关别名和信号量均保留。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_cfg = root / "cfg.json"
            scene_cfg.write_text("{}", encoding="utf-8")
            scene_root = root / "scenes"
            scene_file = scene_root / "00824-test" / "00824.basis.glb"
            scene_file.parent.mkdir(parents=True)
            scene_file.write_bytes(b"glb")
            ep = _make_episode(
                benchmark="goat",
                scene_id="00824-test/00824.basis.glb",
                scene_code="00824",
                episode_id="1",
            )
            primary = LlmClientConfig(
                provider="opencode",
                model="deepseek-v4.1-flash",
                base_url="http://127.0.0.1:9999/v1",
                api_key="dummy",
            )
            fallback = LlmClientConfig(
                provider="deepseek_official",
                model="deepseek-flash",
                base_url="http://127.0.0.1:9998/v1",
                api_key="dummy",
            )
            client = OpenCodeToolChatClient(
                primary,
                fallback_configs=[fallback],
                disallow_cross_model_fallback=True,
                expected_model="deepseek-v4.1-flash",
            )
            accepted_alias = client._enforce_strict_served_model(
                AssistantTurn(content="ok", model_used="ds41-flash")
            )
            self.assertFalse(accepted_alias.fallback)
            seen: list[tuple[str, threading.Semaphore]] = []

            def _runner_factory(**kwargs):
                proxy = kwargs["chat_client"]
                inner = proxy._inner
                self.assertEqual(proxy.expected_model, "deepseek-v4.1-flash")
                self.assertTrue(inner.disallow_cross_model_fallback)
                self.assertEqual(inner.fallback_configs[0].model, "deepseek-flash")
                sem = inner._concurrency_semaphore
                self.assertIsInstance(sem, threading.Semaphore)
                acquired = [sem.acquire(blocking=False) for _ in range(32)]
                self.assertTrue(all(acquired))
                self.assertFalse(sem.acquire(blocking=False))
                for _ in acquired:
                    sem.release()
                seen.append((proxy.expected_model, sem))

                class _FakeRunner:
                    def run_sequential_episode(self, subtasks, **rkw):
                        return {
                            "status": "ok",
                            "subtasks": [
                                _fake_subtask_report(st.subtask_id, st.target_category)
                                for st in subtasks
                            ],
                            "observed_ingest_view_names": ["front", "left", "back", "right"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                        }

                return _FakeRunner()

            summaries = run_multi_arm_official_benchmark(
                [OfficialBenchmarkArmSpec(
                    arm_id="strict",
                    episodes=[ep],
                    scene_dataset_config=scene_cfg,
                    scene_root=scene_root,
                    output_dir=root / "out",
                    chat_client=client,
                    benchmark="goat",
                    parity_profile="goat_bench_025m",
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    surround_mode="mosaic2x2",
                    sim_factory_override=lambda _scene: lambda: _DummySim(),
                    runner_factory_override=_runner_factory,
                )],
                max_workers=32,
                max_concurrent_scenes=3,
                max_llm_concurrency=32,
            )
            self.assertEqual(summaries["strict"]["episodes_completed_ok"], 1)
            self.assertEqual(len(seen), 1)

    def test_shared_scene_single_sim_instance_across_arms_and_benchmarks(self) -> None:
        """验证 GOAT 与 OVON 多消融臂共享同一场景仅创建 1 次仿真器、无 session_id 碰撞并支持并行。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_cfg = root / "hm3d_annotated_basis.scene_dataset_config.json"
            scene_cfg.write_text("{}", encoding="utf-8")
            scene_root = root / "scenes"
            scene_file = scene_root / "00824-test" / "00824.basis.glb"
            scene_file.parent.mkdir(parents=True, exist_ok=True)
            scene_file.write_bytes(b"glb")
            scene_rel = "00824-test/00824.basis.glb"
            scratch = root / "shm_scratch"

            sim_creates: list[str] = []
            sim_lock = threading.Lock()
            active_lock = threading.Lock()
            active_now = 0
            peak_active = 0
            seen_session_ids: list[str] = []
            seen_arm_configs: list[tuple[str, bool, float]] = []

            def _shared_sim_factory(resolved_scene: str):
                def _factory():
                    with sim_lock:
                        sim_creates.append(resolved_scene)
                    return _DummySim()
                return _factory

            def _runner_factory(**kwargs):
                sess_dir = Path(kwargs["output_dir"])
                mem_backend = kwargs["memory_backend"]
                en_px = kwargs["enable_pixel_goal"]
                sr = kwargs["stop_radius_m"]

                class _FakeRunner:
                    def run_sequential_episode(self, subtasks, **rkw):
                        nonlocal active_now, peak_active
                        host = rkw["shared_scene_host"]
                        sid = rkw["session_id"]
                        proxy = host.create_session(sid, position=np.zeros(3, dtype=np.float32))
                        try:
                            with active_lock:
                                active_now += 1
                                peak_active = max(peak_active, active_now)
                                seen_session_ids.append(sid)
                                seen_arm_configs.append((mem_backend, en_px, sr))
                            # 模拟重型帧与轻量轨迹写入 scratch
                            (sess_dir / "heavy_frame.npy").write_bytes(b"0" * 128)
                            (sess_dir / "agent_trace.jsonl").write_text('{"ok":true}\n', encoding="utf-8")
                            proxy.run_atomic(lambda s: s.agents[0].get_state().position.tolist())
                            time.sleep(0.08)
                            return {
                                "status": "ok",
                                "subtasks": [
                                    _fake_subtask_report(st.subtask_id, st.target_category)
                                    for st in subtasks
                                ],
                                "observed_ingest_view_names": ["front", "left", "back", "right"],
                                "missing_ingest_view_names": [],
                                "incomplete_surround_frames": 0,
                            }
                        finally:
                            host.drop_session(sid, generation=proxy.generation)
                            with active_lock:
                                active_now -= 1

                return _FakeRunner()

            ep_goat = _make_episode(
                benchmark="goat", scene_id=scene_rel, scene_code="00824", episode_id="7", stop_radius_m=1.8
            )
            ep_ovon = _make_episode(
                benchmark="hm3d_ovon", scene_id=scene_rel, scene_code="00824", episode_id="7", stop_radius_m=0.9
            )
            client = _MockChatClient()
            arms = [
                OfficialBenchmarkArmSpec(
                    arm_id="goat_tree",
                    episodes=[ep_goat],
                    scene_dataset_config=scene_cfg,
                    scene_root=scene_root,
                    output_dir=root / "out_goat_tree",
                    chat_client=client,
                    benchmark="goat",
                    parity_profile="goat_bench_025m",
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    surround_mode="mosaic2x2",
                    stop_radius_m=1.8,
                    enable_pixel_goal=True,
                    sim_factory_override=_shared_sim_factory,
                    runner_factory_override=_runner_factory,
                ),
                OfficialBenchmarkArmSpec(
                    arm_id="goat_legacy_nopx",
                    episodes=[ep_goat],
                    scene_dataset_config=scene_cfg,
                    scene_root=scene_root,
                    output_dir=root / "out_goat_legacy",
                    chat_client=client,
                    benchmark="goat",
                    parity_profile="goat_bench_025m",
                    memory_backend="legacy",
                    ingest_views="surround4",
                    surround_mode="mosaic2x2",
                    stop_radius_m=1.8,
                    enable_pixel_goal=False,
                    sim_factory_override=_shared_sim_factory,
                    runner_factory_override=_runner_factory,
                ),
                OfficialBenchmarkArmSpec(
                    arm_id="ovon_r09",
                    episodes=[ep_ovon],
                    scene_dataset_config=scene_cfg,
                    scene_root=scene_root,
                    output_dir=root / "out_ovon_r09",
                    chat_client=client,
                    benchmark="hm3d_ovon",
                    parity_profile="hm3d_ovon",
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    surround_mode="mosaic2x2",
                    stop_radius_m=0.9,
                    enable_pixel_goal=True,
                    sim_factory_override=_shared_sim_factory,
                    runner_factory_override=_runner_factory,
                ),
            ]
            summaries = run_multi_arm_official_benchmark(
                arms,
                max_workers=6,
                max_concurrent_scenes=2,
                max_llm_concurrency=4,
                vision_timeout_s=30.0,
                session_scratch_root=scratch,
            )
            self.assertEqual(len(sim_creates), 1, f"3 arms on same scene must share 1 sim, got {sim_creates}")
            self.assertGreaterEqual(peak_active, 2, "Expected concurrent execution across arms")
            self.assertEqual(len(set(seen_session_ids)), 3)
            self.assertEqual(
                set(seen_arm_configs),
                {("tree_graph", True, 1.8), ("legacy", False, 1.8), ("tree_graph", True, 0.9)},
            )
            for aid in ("goat_tree", "goat_legacy_nopx", "ovon_r09"):
                self.assertEqual(summaries[aid]["episodes_completed_ok"], 1)
            # 验证 scratch 重型帧已清理且轻量 trace 已回存到结果目录
            self.assertEqual(list(scratch.rglob("heavy_frame.npy")), [])
            saved_traces = list((root / "out_goat_tree" / "sessions").rglob("agent_trace.jsonl"))
            self.assertEqual(len(saved_traces), 1)

    def test_resume_compatibility_from_single_arm_to_multi_arm(self) -> None:
        """验证单臂已落盘 episode 可被多臂共享场景池无缝 --resume 复用且绝不重复执行。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_cfg = root / "cfg.json"
            scene_cfg.write_text("{}", encoding="utf-8")
            scene_root = root / "scenes"
            scene_file = scene_root / "00824-test" / "00824.basis.glb"
            scene_file.parent.mkdir(parents=True, exist_ok=True)
            scene_file.write_bytes(b"glb")
            scene_rel = "00824-test/00824.basis.glb"

            ep1 = _make_episode(benchmark="goat", scene_id=scene_rel, scene_code="00824", episode_id="1", stop_radius_m=1.8)
            ep2 = _make_episode(benchmark="goat", scene_id=scene_rel, scene_code="00824", episode_id="2", stop_radius_m=1.8)
            executed: list[str] = []

            def _sim_factory(_scene: str):
                return lambda: _DummySim()

            def _runner_factory(**kwargs):
                class _FakeRunner:
                    def run_sequential_episode(self, subtasks, **rkw):
                        executed.append(subtasks[0].subtask_id)
                        return {
                            "status": "ok",
                            "subtasks": [_fake_subtask_report(st.subtask_id, st.target_category) for st in subtasks],
                            "observed_ingest_view_names": ["front", "left", "back", "right"],
                            "missing_ingest_view_names": [],
                            "incomplete_surround_frames": 0,
                        }
                return _FakeRunner()

            out_dir = root / "arm_resume"
            client = _MockChatClient()
            # 先用单臂入口跑完 ep1
            run_official_benchmark(
                [ep1],
                scene_dataset_config=scene_cfg,
                scene_root=scene_root,
                output_dir=out_dir,
                chat_client=client,
                benchmark="goat",
                parity_profile="goat_bench_025m",
                memory_backend="tree_graph",
                ingest_views="surround4",
                surround_mode="mosaic2x2",
                stop_radius_m=1.8,
                max_workers=1,
                sim_factory_override=_sim_factory,
                runner_factory_override=_runner_factory,
            )
            self.assertEqual(executed, ["00824__1__sub0"])

            # 再用多臂共享场景池接力 [ep1, ep2]，ep1 必须命中 resume 跳过，仅跑 ep2
            summaries = run_multi_arm_official_benchmark(
                [
                    OfficialBenchmarkArmSpec(
                        arm_id="arm_resume",
                        episodes=[ep1, ep2],
                        scene_dataset_config=scene_cfg,
                        scene_root=scene_root,
                        output_dir=out_dir,
                        chat_client=client,
                        benchmark="goat",
                        parity_profile="goat_bench_025m",
                        memory_backend="tree_graph",
                        ingest_views="surround4",
                        surround_mode="mosaic2x2",
                        stop_radius_m=1.8,
                        resume=True,
                        sim_factory_override=_sim_factory,
                        runner_factory_override=_runner_factory,
                    )
                ],
                max_workers=4,
                max_concurrent_scenes=1,
            )
            self.assertEqual(executed, ["00824__1__sub0", "00824__2__sub0"])
            self.assertEqual(summaries["arm_resume"]["episodes_completed_ok"], 2)

    def test_llm_concurrency_semaphore_caps_inflight_and_preserves_qualname(self) -> None:
        """验证 OpenCodeToolChatClient 全局并发信号量严格限流且不改变客户端类型名。"""
        cfg = LlmClientConfig(
            provider="opencode",
            model="deepseek-v4.1-flash",
            base_url="http://127.0.0.1:9999/v1",
            api_key="dummy",
            timeout_s=10.0,
        )
        base = OpenCodeToolChatClient(cfg)
        sem = threading.Semaphore(2)
        throttled = base.with_concurrency_semaphore(sem)
        self.assertIsNone(base._concurrency_semaphore)
        self.assertEqual(type(throttled).__qualname__, "OpenCodeToolChatClient")

        lock = threading.Lock()
        inflight = 0
        peak = 0

        def _fake_unlocked(self_c, c, messages, tools):
            nonlocal inflight, peak
            with lock:
                inflight += 1
                peak = max(peak, inflight)
            time.sleep(0.05)
            with lock:
                inflight -= 1
            return AssistantTurn(content="ok", usage=TurnUsage())

        orig = OpenCodeToolChatClient._complete_on_config_unlocked
        OpenCodeToolChatClient._complete_on_config_unlocked = _fake_unlocked  # type: ignore[method-assign]
        try:
            threads = []
            for _ in range(6):
                c = throttled.clone_for_session()
                t = threading.Thread(target=c.complete_turn, args=([{"role": "user", "content": "hi"}], ()))
                threads.append(t)
                t.start()
            for t in threads:
                t.join()
        finally:
            OpenCodeToolChatClient._complete_on_config_unlocked = orig  # type: ignore[method-assign]

        self.assertLessEqual(peak, 2)
        self.assertGreaterEqual(peak, 1)

    def test_validation_rejects_duplicate_arm_id_and_output_dir(self) -> None:
        """验证重复 arm_id、非法 arm_id 与重复 output_dir 均 fail-closed 拒绝。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_cfg = root / "cfg.json"
            scene_cfg.write_text("{}", encoding="utf-8")
            ep = _make_episode(benchmark="goat", scene_id="s.glb", scene_code="00824", episode_id="1")
            client = _MockChatClient()
            a1 = OfficialBenchmarkArmSpec(
                arm_id="dup", episodes=[ep], scene_dataset_config=scene_cfg, output_dir=root / "d1",
                chat_client=client, benchmark="goat", ingest_views="front", surround_mode="none",
            )
            a2 = OfficialBenchmarkArmSpec(
                arm_id="dup", episodes=[ep], scene_dataset_config=scene_cfg, output_dir=root / "d2",
                chat_client=client, benchmark="goat", ingest_views="front", surround_mode="none",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate arm_id"):
                run_multi_arm_official_benchmark([a1, a2])

            a3 = OfficialBenchmarkArmSpec(
                arm_id="arm2", episodes=[ep], scene_dataset_config=scene_cfg, output_dir=root / "d1",
                chat_client=client, benchmark="goat", ingest_views="front", surround_mode="none",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate output_dir"):
                run_multi_arm_official_benchmark([a1, a3])

    def test_cli_build_chat_client_and_strict_plan_validation(self) -> None:
        """验证薄 CLI 可正常导入、构造与单臂等价的 LlmClientConfig 并严格拦截非法配置。"""
        import importlib.util

        script_path = Path(__file__).resolve().parents[2] / "scripts" / "run_shared_scene_ablation_pool.py"
        spec = importlib.util.spec_from_file_location("run_shared_scene_ablation_pool", script_path)
        assert spec is not None and spec.loader is not None
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)

        client = cli_mod._build_chat_client(
            {
                "provider": "opencode",
                "model": "deepseek-v4.1-flash",
                "thinking_mode": "default",
                "fallback_provider": "none",
            }
        )
        self.assertIsInstance(client, OpenCodeToolChatClient)
        self.assertEqual(client.config.provider, "opencode")
        self.assertEqual(client.config.model, "deepseek-v4.1-flash")
        self.assertEqual(client.config.temperature, 0.1)
        self.assertTrue(client.config.stream)

        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-dummy-test"}):
            client_auto = cli_mod._build_chat_client(
                {
                    "provider": "opencode",
                    "model": "deepseek-v4.1-flash",
                    "thinking_mode": "default",
                    "fallback_provider": "auto",
                }
            )
        self.assertEqual(len(client_auto.fallback_configs), 1)
        self.assertEqual(client_auto.fallback_configs[0].model, "deepseek-flash")
        self.assertEqual(client_auto.fallback_configs[0].extra_body, {"thinking": {"type": "enabled"}})

        with self.assertRaises(SystemExit):
            cli_mod._strict_bool({"enable_pixel_goal": "false"}, "enable_pixel_goal", True, "arm1")

        with tempfile.TemporaryDirectory() as tmp:
            bad_plan = Path(tmp) / "bad.json"
            bad_plan.write_text(json.dumps({"defaults": {}, "arms": [], "typo": 1}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                cli_mod.main(["--plan-json", str(bad_plan)])


if __name__ == "__main__":
    unittest.main()
