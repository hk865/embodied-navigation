# agent · 顶层具身 Agent 编排层（Layer 7）

> 2026-12-11 盘点。固定基线 `main @ 03189e4`，候选 `refactor/orthogonal-core-and-perf @ 2e44f0b`，由用户审阅是否快进。本包共 52 个 Python 文件。

本包是仓库的**顶层独立 Agent 层**，遵循**单向向下依赖**原则：仅向上对接 CLI 入口，单向向下调用 `common/`、`perception/`、`localization_mapping/`、`planning/` 等能力层；底层 8 个子包严禁反向导入 `embodied_navigation.agent` 或 `agent_runtime`（包括包级别名与相对导入），且 `agent/runtime/` 严禁导入任何规划、感知、建图、可视化或仿真模块（由 `tests/unit/test_agent_runtime.py::test_agent_layer_unidirectional_dependency_guard` 做全仓 AST 机器校验）。

## 主题分支接口（2026-12-11）

本地主题分支 `refactor/orthogonal-core-and-perf` 于 `2e44f0b` 将导航停靠交给 Agent 自主决定。导航和视觉工具通过 `reminders` 提示身份和距离，`finish_task` 直接结束当前子任务。

| 消费方 | 接口与责任 |
| --- | --- |
| 工具 | `SensorPerceptionPort` 读取观测，`LocomotionActuatorPort` 提交航点，`SpatialMemoryPort` 提供记忆，`EpisodeHostPort` 管理宿主生命周期。工具注册时声明 `capabilities`，运行时据此识别完成与动作工具。 |
| 视觉与记忆 | `VisionProvider` 统一分割、嵌入和表面观测。Habitat 的 `ObservationIngestService` 落观测，`MemoryViewCoordinator` 维护因果视图，两项服务由守护进程组合。DynaNav 可注入独立世界和通用完成钩子，默认继续使用实测邮箱。 |
| 基准 | `BenchmarkSpec` 负责题目加载、提示片段、逐集评分与汇总。`ExperimentHarness` 管理场景驻留、最长集优先派单与收据交付。单臂、多臂均使用这条路径。 |
| 视觉缓存 | 共享宿主在同场景按 0.25 米位置桶、30 度航向桶及提示哈希索引，同时核对真实像素、模型与推理选项。每臂的 `share_vision_cache` 独立配置；深度投影、记忆写入与评分由该臂执行。 |

[协议定义](contracts/) · [世界传输测试](../../../tests/unit/test_world_transport_conformance.py) · [基准评分测试](../../../tests/unit/test_benchmark_scorer_conformance.py)

Habitat 导航结束由 `agent/tools/verifiers.py` 的 `AdvisoryFinishHook` 放行，`ReportFinishVerifier` 仍校验报告摘要。工具提醒来自 `agent/tools/embodied_tools/advisories.py`。4D 动态防碰撞使用独立的 `agent/runtime/loop_clearance_gate.py`。`AdvisoryFinishHook` 的返回值固定为 `allowed=True`，保留 `ObjectNavFinishVerifier` 兼容别名，钩子零读取真值 `semantic_sensor`。前置提醒按观测写入 `inspect_vision`、`navigate_to`、`goto_pixel`、`maneuver` 的 `reminders` 字段。旧配置由 `adapters/habitat_official_episodes_data.py` 的 `normalize_stop_gate_mode` 归一，默认及历史 `strict`、`soft_confirm` 均返回 `advisory`。

## 一、三层解耦并发与超时降级架构图

```mermaid
flowchart TD
  CLI["scripts/run_habitat_agent_eval.py"] --> POOL["agent/adapters/habitat_scene_pool.py · run_concurrent_scene_sessions"]
  CLI --> RUNNER["agent/adapters/habitat_runner/ · HabitatAgentRunner"]

  subgraph TIER2["Tier 2 · 多会话隔离并发层 (每会话独立记忆 + 上下文 + 轻量 VisionClient + 路由客户端)"]
    S1["Session 1 · EmbodiedAgentRuntime + PrefixStableContext + HierarchicalMemoryStore"]
    S2["Session 2 · EmbodiedAgentRuntime + PrefixStableContext + HierarchicalMemoryStore"]
    SK["Session K · EmbodiedAgentRuntime + PrefixStableContext + HierarchicalMemoryStore"]
  end

  POOL --> S1
  POOL --> S2
  POOL --> SK

  subgraph LLM_ROUTE["LLM 传输与三态熔断降级路由 (agent/runtime/llm_transport.py)"]
    CLI_LLM["OpenCodeToolChatClient · _SharedCircuitState (closed / open / half_open)"]
    PRI["主通道: 配置主路由 (默认 OpenCode Go deepseek-v4.1-flash)"]
    FB["可选备选通道: DeepSeek Official (deepseek-flash, 需配置凭据)"]
    CLI_LLM -->|"正常路由 / half_open 单探测者"| PRI
    CLI_LLM -. "可选: timeout / 429 / 5xx / 断流 -> 自动降级并共享熔断冷却" .-> FB
  end

  S1 <-->|"SSE Tool Calling + reasoning_content"| CLI_LLM
  S2 <-->|"SSE Tool Calling + reasoning_content"| CLI_LLM
  SK <-->|"SSE Tool Calling + reasoning_content"| CLI_LLM

  subgraph TIER1["Tier 1 · 可选无状态共享视觉服务 (--vision-endpoint 启用, 单 GPU 实例)"]
    VSRV["perception/vision_tool_server.py · SAM 3 + SigLIP (threading.Lock)"]
  end

  S1 -. "可选 HTTP (无状态)" .-> VSRV
  S2 -. "可选 HTTP (无状态)" .-> VSRV
  SK -. "可选 HTTP (无状态)" .-> VSRV

  subgraph TIER3["Tier 3 · 共享仿真场景宿主 (Actor 单 EGL 线程)"]
    HOST["SharedHabitatSceneHost · 1 份 .basis.glb + Per-Session Pose Slot(generation) + RPC Queue"]
  end

  S1 -->|"run_atomic (排队执行单会话 RPC)"| HOST
  S2 -->|"run_atomic (排队执行单会话 RPC)"| HOST
  SK -->|"run_atomic (排队执行单会话 RPC)"| HOST
```

## 二、单回合多轮推理与降级数据流

```mermaid
sequenceDiagram
  participant S as Session Worker (独立内存/上下文)
  participant RT as EmbodiedAgentRuntime
  participant TX as OpenCodeToolChatClient (Failover)
  participant V as 可选 Shared Vision Server (--vision-endpoint)
  participant H as SharedHabitatSceneHost (Single EGL Thread)

  loop 直到 Agent 调用 finish_task / 原子步耗尽(默认500) / 连续12轮无新增原子步 / 轮数上限或连续错误退出
    RT->>RT: needs_compaction() ? (估算 >= 155K 且组数 > 1 -> 注入世界里程碑并裁剪)
    RT->>TX: complete_turn(messages, tools)
    alt 主通道正常 (或 half_open 唯一探测者成功)
      TX-->>RT: AssistantTurn (provider_used, reasoning_content, tool_calls)
    else 主通道 timeout / 429 / 5xx / 截断或损坏 SSE 且已配置备站
      TX->>TX: 置共享熔断为 open (circuit_open_s)，到期后转 half_open 仅放行单探测者
      TX-->>RT: 立即切备站重试 (记录 fallback_switched_from 与整轮耗时)
    else 显式拒绝 (content_filter) 或 损坏 SSE 帧
      TX-->>RT: 丢弃残缺 tool_calls、禁止跨站重试 -> runtime 直接安全终止或报错
    else 上下文过长 (http_400:context_length)
      TX-->>RT: 不触发降级 -> 交由 runtime.py 强制裁剪上下文恢复
    end

    alt 工具调用为 navigate_to / traverse_stairs / maneuver / scan
      S->>H: run_atomic(校验 generation 句柄、恢复位姿、小批执行、finally 回存真实位姿)
      H-->>S: 纯 Python 位姿快照 + NumPy RGB-D 副本
      S-->>V: 可选 HTTP 视觉检测与 SigLIP 嵌入 (无状态共享服务)
      S->>S: 更新 DepthOccupancyGrid / TextureKeyframeSelector / GlobalRegionMemory
    else 工具调用为 finish_task
      RT->>S: AdvisoryFinishHook
      Note right of S: 记录只读距离与提醒，接受本次结束声明并触发评分回调
    end
  end
```

## 三、目录结构与逐文件职责

| 模块（相对本目录） | 行数 | 职责 |
| --- | ---: | --- |
| [__init__.py](__init__.py) | 139 | 顶层具身 Agent 层（第 7 层） |
| [adapters/__init__.py](adapters/__init__.py) | 69 | 将下层机器人/仿真栈接入 Agent 层的环境适配器包 |
| [adapters/dynanav_adapter.py](adapters/dynanav_adapter.py) | 1,391 | 将 EmbodiedAgentRuntime 接入 DynaNav / Isaac Sim 邮箱的薄第 7 层适配器 |
| [adapters/dynanav_streaming.py](adapters/dynanav_streaming.py) | 1,807 | 通过 DynaNav 邮箱执行带层级记忆与视觉哨兵的单轮静态任务 |
| [adapters/four_d_embodied_eval.py](adapters/four_d_embodied_eval.py) | 831 | 纯 CPU 确定性端到端 4D 具身导航闭环基准（B8） |
| [adapters/four_d_loop_wiring.py](adapters/four_d_loop_wiring.py) | 115 | 将主线 1/2/3 与 4D 模块组装注入 `FourDEmbodiedLoop` 的接线适配器 |
| [adapters/habitat_benchmark_spec.py](adapters/habitat_benchmark_spec.py) | 46 | 官方导航数据集的执行器提示、逐集评分与汇总契约 |
| [adapters/habitat_daemon.py](adapters/habitat_daemon.py) | 727 | 自更新 Habitat-Sim WorldDaemon，负责将传感器数据桥接至分层空间记忆与因果账本 |
| [adapters/habitat_daemon_causal.py](adapters/habitat_daemon_causal.py) | 1,913 | Habitat 因果记忆协调服务，管理信念同步、前缀查询与位姿修订重投影 |
| [adapters/habitat_daemon_ingest.py](adapters/habitat_daemon_ingest.py) | 1,425 | Habitat 守护进程的传感器摄入服务：视角外参、检测融合与关键帧记录 |
| [adapters/habitat_episode_jobs.py](adapters/habitat_episode_jobs.py) | 95 | 将官方 episode 的锁、失败口径与原子收据接入通用场景池 |
| [adapters/habitat_episode_metrics.py](adapters/habitat_episode_metrics.py) | 309 | 在线整集报告与离线成绩单共用的运行指标归并 |
| [adapters/habitat_multi_arm_pool.py](adapters/habitat_multi_arm_pool.py) | 306 | 跨消融臂共享 Habitat 场景实例的高并发评测调度池 |
| [adapters/habitat_official_episodes.py](adapters/habitat_official_episodes.py) | 1,371 | 官方 HM3D-ObjectNav v2 / HM3D-OVON / GOAT-Bench .json.gz 加载器与 5 路并行评测器 |
| [adapters/habitat_official_episodes_data.py](adapters/habitat_official_episodes_data.py) | 1,042 | 官方基准（OVON / GOAT / SG3D）数据集规范、加载采样与几何评估数据结构 |
| [adapters/habitat_official_episodes_metrics.py](adapters/habitat_official_episodes_metrics.py) | 858 | 官方基准运行指标合并、分段 token 恢复、字段覆盖与成绩单汇总 |
| [adapters/habitat_runner/__init__.py](adapters/habitat_runner/__init__.py) | 7 | 闭环 Habitat-Sim HM3D 评测器包 |
| [adapters/habitat_runner/runner.py](adapters/habitat_runner/runner.py) | 992 | 由独立 EmbodiedAgentRuntime 驱动的闭环 Habitat-Sim HM3D 评测器 |
| [adapters/habitat_runner/runner_belief_sync.py](adapters/habitat_runner/runner_belief_sync.py) | 72 | 跨子任务信念状态降级同步、账本时间映射与时点回放辅助函数 |
| [adapters/habitat_runner/sim_helpers.py](adapters/habitat_runner/sim_helpers.py) | 443 | Habitat-Sim 初始化、接近度评估与参考视角渲染辅助函数 |
| [adapters/habitat_runner/stepping.py](adapters/habitat_runner/stepping.py) | 553 | HabitatAgentRunner 的基元动作、航点导航、楼梯通行及步级接近度统计 |
| [adapters/habitat_scene_pool.py](adapters/habitat_scene_pool.py) | 603 | 用于实现真三层解耦并发的 Actor 模型共享场景 Habitat 宿主 |
| [adapters/scene_vision_cache.py](adapters/scene_vision_cache.py) | 125 | 静态场景中跨会话共享纯视觉推理结果，深度投影和记忆写入由各臂独立执行 |
| [adapters/sentinel_coordinator.py](adapters/sentinel_coordinator.py) | 389 | 将异步视觉哨兵的裁决接入 DynaNav 动作邮箱 |
| [contracts/__init__.py](contracts/__init__.py) | 18 | 具身推理内核与平台和基准之间的公共契约 |
| [contracts/benchmark.py](contracts/benchmark.py) | 102 | 跨平台基准的数据、提示、评分契约与共享场景执行器 |
| [contracts/tools.py](contracts/tools.py) | 95 | 工具的声明式能力、插件和按注册顺序导出的工具集 |
| [contracts/world.py](contracts/world.py) | 203 | 跨平台具身工具的传感、动作、记忆和运行周期接口 |
| [prompts/__init__.py](prompts/__init__.py) | 15 | 用于顶层 Agent 编排的提示词模板与后台 VLM 摘要器 |
| [prompts/embodied_prompts.py](prompts/embodied_prompts.py) | 592 | Agent 层的系统提示词、停止契约格式化与事件驱动 VLM 区域摘要辅助函数 |
| [runtime/__init__.py](runtime/__init__.py) | 93 | 独立的第 7 层 EmbodiedAgentRuntime 包（支持多轮对话、KV-cache 友好且任务无关） |
| [runtime/arbiter.py](runtime/arbiter.py) | 880 | 轻量事件驱动任务仲裁器与跨主线事件契约（ADR-0005） |
| [runtime/context.py](runtime/context.py) | 814 | 支持惰性 200K 上下文压缩以提升 KV-cache 命中率的前缀稳定多轮上下文管理器 |
| [runtime/four_d_embodied_loop.py](runtime/four_d_embodied_loop.py) | 916 | 全栈 4D 具身导航闭环编排器（L7 运行时，永不发布速度指令、严禁读取真值） |
| [runtime/hooks.py](runtime/hooks.py) | 123 | `EmbodiedAgentRuntime` 的生命周期钩子接口与默认安全钩子 |
| [runtime/llm_transport.py](runtime/llm_transport.py) | 1,930 | 面向 EmbodiedAgentRuntime 的 OpenAI 兼容流式多轮工具调用与推理传输层 |
| [runtime/loop_clearance_gate.py](runtime/loop_clearance_gate.py) | 597 | 本体系回环净空门控与 4D 停前几何校验器（L7 纯 CPU 运行时） |
| [runtime/runtime.py](runtime/runtime.py) | 750 | 任务无关的多轮 ReAct / 工具调用 EmbodiedAgentRuntime |
| [runtime/sentinel_transport.py](runtime/sentinel_transport.py) | 1,193 | 具身导航的异步哨兵、单轮决策传输与动作代次管理 |
| [runtime/types.py](runtime/types.py) | 111 | 独立第 7 层 EmbodiedAgentRuntime 的核心值类型定义 |
| [tools/__init__.py](tools/__init__.py) | 99 | 通用具身工具构建器与可插拔完成校验器包 |
| [tools/capture_observation.py](tools/capture_observation.py) | 23 | 采集与当前观测帧对齐的各深度相机世界坐标外参 |
| [tools/embodied_tools/__init__.py](tools/embodied_tools/__init__.py) | 15 | 注册到 EmbodiedAgentRuntime 上的通用具身工具契约与处理函数包 |
| [tools/embodied_tools/advisories.py](tools/embodied_tools/advisories.py) | 117 | 从当前工具回执生成停靠前的只读提醒 |
| [tools/embodied_tools/builder.py](tools/embodied_tools/builder.py) | 460 | 工具规范声明及 EmbodiedAgentRuntime 工具集组装逻辑 |
| [tools/embodied_tools/context.py](tools/embodied_tools/context.py) | 181 | 具身 Agent 工具共享上下文与候选点格式化辅助模块 |
| [tools/embodied_tools/memory_vision.py](tools/embodied_tools/memory_vision.py) | 999 | 视觉检验、世界记忆查询、历史证据回溯、置信更新及完成处理函数 |
| [tools/embodied_tools/navigation.py](tools/embodied_tools/navigation.py) | 1,811 | 导航、基元微调机动、楼梯通行与像素目标（PixelGoal）工具处理函数 |
| [tools/habitat_scorer.py](tools/habitat_scorer.py) | 1,342 | 纯 CPU 官方 Habitat 评测指标对齐器（HM3D / OVON / GOAT-Bench）与双半径对账工具 |
| [tools/observation_frames.py](tools/observation_frames.py) | 129 | 按 episode 局部保存的 RGB-D 附件锚点，与 RGB 图像保存在同一数据卷 |
| [tools/observation_views.py](tools/observation_views.py) | 1,002 | 360 度环视视图渲染、紧凑地图摘要馈送以及 PixelGoal 3D 深度反投影模块 |
| [tools/verifiers.py](tools/verifiers.py) | 243 | 记录导航结束时的只读诊断，并核对报告任务的交付内容 |

`embodied_navigation.agent` 和 `embodied_navigation.agent.tools` 均导出 `AdvisoryFinishHook`、`ObjectNavFinishVerifier` 和 `measure_detection_foreground_surface`。

## 四、关键工程边界与验证范围

1. **反向依赖彻底清零**：共享的 `LlmClientConfig`、`PROVIDER_PRESETS` 与安全图编码 `encode_image_part` 位于 `common/llm_config.py`；AST 单测持续守卫 `agent/` 单向向下依赖及 `agent/runtime/` 隔离性。
2. **线程安全与多臂并发边界**：
   - `SharedHabitatSceneHost` 隔离**静态 HM3D 场景中的机器人机体位姿（位置与四元数）**，`habitat_multi_arm_pool.py` 在此之上调度跨臂同场景并发（24–32 路已跑通）；`finally` 始终回存真实位姿以防异常状态分叉。
   - `DepthOccupancyGrid.render_global_floorplan()` / `render_local_map()` 采用 NumPy 与 PIL 在每次调用独占的像素画布上渲染，可并行绘图。
3. **现行版本实测与诚实边界（2026-12-11，`refactor/orthogonal-core-and-perf @ 2e44f0b`）**：
   - **去门禁与测试矩阵**：`2e44f0b` 已删除 `stop_pipeline/`、`soft_confirmation.py`、`runner_credentials.py`、`verifier_surface_checks.py` 及 8 个纯门禁测试；全仓 `compileall` 退出码 `0`，Habitat Python 3.9.19 45 模块 `540/540` PASS，系统 Python 3.12 `tests/unit` `1,447` 条（`1,437` pass / `7` skip / `3` `test_proprio_joint_ekf.py` 缺 `torch` 错误）、`tests/regression` `60` 条（`57` pass / `3` USD skip / `0` fail）、`test_architecture_guards` `5/5` PASS，PyTorch 2.7 `test_proprio_*` `29` 条（`28` pass / `1` skip）。
   - **12-11 两轮 Habitat EGL 并发实测**：两轮均配置 `workers=32 / scenes=4 / --max-llm-concurrency 24`。Round 1（`runs/20261211-post-4wave-soft32/`，`536b12d`）各对应臂相对 12-10（`24 workers / 3 scenes`）观测到 GOAT 每轮工具耗时 `tool_s/t` 降 `44.4%–70.0%`（重构独立净贡献待同配置对照），并暴露旧门禁截断丢失令牌（23 次）、硬拒过杀及 210 个超时空轮；Round 2（`runs/20261211-advisory-no-gate-4arm/`，`2e44f0b`，4 臂）达成 `CRASH=0`、`TE=0`、`finish_task` `129/129` 放行、**486 份工具回执共送达 `559` 条前置 `reminders`**（18 个空轮），GOAT `r09` `vp@0.25m 60.00% / @1.0m 82.22%`（`ptok=69.33M`），OVON `r09__tree_graph` `vp@0.25m 50.00%`（`ptok=7.61M`）。
   - **诚实差距与待验项**：纯提醒下 GOAT `@0.25m` 低于 12-10 最佳软门（`r09` `60.00%` vs `68.89%`；`r18` `46.67%` vs `75.56%`），主因无门禁时 Agent 常停在 **`0.267–0.466 m`**；无门禁条件下 `r09` 在成功率（`60.00%` / `82.22%`）、`@0.25m SPL`（`0.2879`）、轮次（`464`）与 Token（`69.33M`）领先 `r18`，但 `@1.0m SPL` 是 `r18` 更高（`0.4012` vs `0.3517`）；全部 Habitat EGL 成绩仍基于 3 栋 GOAT / 5 栋 OVON 开发子集、四相机 `surround4` 与特权 `privileged_navmesh_follower`（`comparable_to_unprivileged_leaderboard=false`），尚未按去重未见建筑数、集数与子任务数扩样或切换非特权执行器；经 `adapters/dynanav_adapter.py` 接回 Isaac Sim / DynaNav 主线的真实动态物理闭环仍在待验队列。
4. **历史运行与审查记录（截至 2026-12-10，当时的阻断项仅对应已被 `2e44f0b` 移除的旧软门）**：
   - **已验证（`0914143` + 12-10 EGL 对照）**：
     - 全仓编译 `compileall` 退出码 `0`；Python 3.12 `tests/unit` `1,476` 条（`0914143` 实跑 `1,466` 通过、`7` 跳过、`3` 缺 `torch` 错误，且与 `8310573` 逐 test ID 1:1 守恒；`d36b173` 最新全量复跑另见 1 条未改动文件 `test_planar_ba_launcher_wiring` `grace_window` 锁释放报错）与 `tests/regression` `60 条中 57 通过、3 跳过、0 失败`。
     - 32 路 R1–R9 契约 + P0 OVON `0.9 m` 基线（`dcbb2c6`，`runs/20261210-tool-contracts-32way/`）：`ovon__v2_r09__bounded_gate2` 达 `vp@1.0m = 50.0% / SPL 0.2196`、`vp@0.25m = 40.0% / 0.1516`，`ptok = 35.67M`（较 12-08 `152.31M` 降 76.6%）；GOAT strict 暴露过拒问题（`20.00%–24.44%`）。
     - 24 路 `soft_confirm` 首轮实测（`8310573`，`runs/20261210-soft-confirm-24way/`）：全 6 臂 `TE = 0`、`stop_gate_replan_exhausted = 0`。`goat__soft_tree_graph_r18_gate` 在 3 栋 6 ep / 45 子任务开发集取得 `vp@0.25m = 75.56% / SPL 0.4255`、`vp@1.0m = 91.11% / SPL 0.5190`；`ovon__soft_r09__legacy_gate` 在 5 栋 20 ep 取得 `vp@0.25m = 50.00% / SPL 0.2593`、`vp@1.0m = 65.00% / SPL 0.3002`（`ptok = 9.05M`）。
   - **阻断项与未闭环边界（`gpt-6.2-astra` 审查：`BLOCK`，仅针对历史 `soft_confirm` 分支）**：
     - **`soft_confirm` P1-1..P1-5 待修**：`gpt-6.2-astra` 检出允许无令牌 `confirm=true` 绕过（P1-1）、`object_id=None` 挑战不可兑现（P1-2）、软门无有限退避退出（P1-3）、隐式声明重解析与证据不一致（P1-4），以及 `goat__soft_tree_graph_r18_nogate` 实测仍走 `soft_confirm` 并触发 `42` 次 `modality_visual_check`（P1-5）；该停前门禁链已于 `2e44f0b` 随 `soft_confirmation.py` 等一并删除；
     - 拆分兼容性已核验旧入口核心导出（`verifiers.py`、`habitat_daemon.py`、`habitat_official_episodes.py`、`runner.py`；注：`normalize_stop_gate_mode` 定义于 `habitat_official_episodes_data.py` 并由 `habitat_official_episodes.py` 重导出），尚待补齐 `runner`/`verifier` 全套 `mock.patch` 专项核对。
