# agent · 顶层具身 Agent 编排层（Layer 7）

> 盘点日期：`2026-12-10` · 规模：`43` 个 `.py` · 主线基线 `main @ 03189e4`，候选增量 `feat/soft-confirmation-stop-gate`（含 `0914143` 拆分）

本包是仓库的**顶层独立 Agent 层**，遵循**单向向下依赖**原则：仅向上对接 CLI 入口，单向向下调用 `common/`、`perception/`、`localization_mapping/`、`planning/` 等能力层；底层 8 个子包严禁反向导入 `embodied_navigation.agent` 或 `agent_runtime`（包括包级别名与相对导入），且 `agent/runtime/` 严禁导入任何规划、感知、建图、可视化或仿真模块（由 `tests/unit/test_agent_runtime.py::test_agent_layer_unidirectional_dependency_guard` 做全仓 AST 机器校验）。

## 主题分支接口（2026-12-11）

Wave 0 的在线索引、Wave 1 的停门策略和 Wave 2 的时空记忆切片，在 Wave 3 通过以下接口接入平台。对应实现位于 `refactor/orthogonal-core-and-perf` 的 `74884cc` 加工作树差异。

| 消费方 | 接口与责任 |
| --- | --- |
| 工具 | `SensorPerceptionPort` 读取观测，`LocomotionActuatorPort` 提交航点，`SpatialMemoryPort` 提供记忆，`EpisodeHostPort` 管理宿主生命周期。工具注册时声明 `capabilities`，运行时据此选择停前核验与复查。 |
| 视觉与记忆 | `VisionProvider` 统一分割、嵌入和表面观测。Habitat 的 `ObservationIngestService` 落观测，`MemoryViewCoordinator` 维护因果视图，两项服务由守护进程组合。DynaNav 可注入独立世界和绑定的停前策略，默认继续使用实测邮箱。 |
| 基准 | `BenchmarkSpec` 负责题目加载、提示片段、逐集评分与汇总。`ExperimentHarness` 管理场景驻留、最长集优先派单与收据交付。单臂、多臂均使用这条路径。 |
| 视觉缓存 | 共享宿主在同场景按 0.25 米位置桶、30 度航向桶及提示哈希索引，同时核对真实像素、模型与推理选项。每臂的 `share_vision_cache` 独立配置；深度投影、记忆写入与评分由该臂执行。 |

[协议定义](contracts/) · [世界传输测试](../../../tests/unit/test_world_transport_conformance.py) · [基准评分测试](../../../tests/unit/test_benchmark_scorer_conformance.py)

## 一、三层解耦并发与超时降级架构图

```mermaid
flowchart TD
  CLI["scripts/run_habitat_agent_eval.py (241 行)"] --> POOL["agent/adapters/habitat_scene_pool.py · run_concurrent_scene_sessions"]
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

  loop 直到 finish_task 通过 / 原子步耗尽(默认500) / 连续12轮无新增原子步 / 轮数上限或连续错误退出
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
      RT->>S: ObjectNavFinishVerifier / SoftConfirmationVerifier
      Note right of S: strict 模式强制阻断；soft_confirm 首次拦停并返回多视角与表面探测证据，待次轮显式确认后放行
    end
  end
```

## 三、目录结构与逐文件职责

```text
src/embodied_navigation/agent/
├── README.md                              # 本文件
├── __init__.py                            # 135 行：顶层统一导出契约
├── runtime/                               # 纯任务无关、环境无关的多轮执行内核（禁止 import 下层业务/可视化包）
│   ├── __init__.py                        # 93 行
│   ├── types.py                           # 110 行：ToolSpec/Call/Result、TurnUsage、AssistantTurn、FinishCheckResult
│   ├── hooks.py                           # 84 行：BeforeTurnHook、AfterToolHook（剥离宿主路径键 + 裁剪）、BeforeFinishHook
│   ├── llm_transport.py                   # 1581 行：OpenCodeToolChatClient（SSE 流式、三态共享熔断、备站路由、损坏帧/content_filter 阻断）
│   ├── context.py                         # 814 行：PrefixStableContextManager（冻结前缀 + Append-Only + 惰性压缩）
│   ├── arbiter.py                         # 1045 行：ADR-0005 事件驱动仲裁器（DynamicOccupancy/LocalizationHealth/SceneDelta/TaskEvent）
│   ├── loop_clearance_gate.py             # 612 行：回环净空门 + 4D 前置 STOP 几何校验器（validate_stop_with_4d_memory）
│   ├── four_d_embodied_loop.py            # 973 行：全栈 4D 具身闭环编排器
│   └── runtime.py                         # 742 行：EmbodiedAgentRuntime（原子步预算、工具契约门禁与软确认停靠联动）
├── prompts/                               # 系统提示词与事件驱动 VLM 区域摘要器
│   ├── __init__.py                        # 15 行
│   └── embodied_prompts.py                # 629 行：AGENT_RUNTIME_SYSTEM_PROMPT、R1–R9 约束与区域摘要器
├── tools/                                 # 通用具身工具集与可插拔终止验证门
│   ├── __init__.py                        # 97 行
│   ├── capture_observation.py             # 23 行：观测捕获契约辅助
│   ├── observation_frames.py              # 129 行：帧数据结构与编码边界
│   ├── observation_views.py               # 1002 行：四向环视 / mosaic2x2 / 视角渲染与图像封装
│   ├── habitat_scorer.py                  # 1340 行：Habitat ObjectNav/OVON/GOAT 口径评分工具
│   ├── soft_confirmation.py               # 565 行：R1–R9 二次确认软门禁（首停退回观测证据、次轮显式确认放行）
│   ├── verifier_surface_checks.py         # 1188 行：从 verifiers.py 拆出的局部表面几何、距离与可视化验证辅助
│   ├── verifiers.py                       # 1516 行：ObjectNavFinishVerifier、Strict/Soft 停止门控、ReportFinishVerifier
│   └── embodied_tools/                    # 工具契约与处理器子包（__init__ / context / builder / memory_vision / navigation）
└── adapters/                              # 环境适配器（将底层仿真/机器人栈接入统一 WorldDaemon / Mailbox 接口）
    ├── __init__.py                        # 69 行：导出 Habitat 与 DynaNav 适配器
    ├── dynanav_adapter.py                 # 1367 行：DynaNavAdapter 接通 DynaNav action_epoch 邮箱（不写 cmd_vel、不读仿真真值）
    ├── four_d_loop_wiring.py              # 115 行：装配 B6/B7/B4 实现进 FourDEmbodiedLoop
    ├── four_d_embodied_eval.py            # 831 行：全栈 4D 闭环 5 工况纯 CPU 端到端评测套件
    ├── habitat_scene_pool.py              # 597 行：SharedHabitatSceneHost（单 EGL 线程 Actor + generation 句柄）、HabitatSessionProxy
    ├── habitat_multi_arm_pool.py          # 398 行：多臂共享场景宿主的 24–32 路高并发基准调度器
    ├── habitat_daemon.py                  # 514 行：HabitatWorldDaemon 主入口（核心建图/观测逻辑已拆分至下列两模块）
    ├── habitat_daemon_ingest.py           # 1289 行：HabitatWorldDaemon 感知帧入库、Set-Cover 纹理帧与区域摘要逻辑
    ├── habitat_daemon_causal.py           # 1945 行：HabitatWorldDaemon 因果记忆账本与跨子任务/树图检索衔接
    ├── habitat_official_episodes.py       # 1452 行：Habitat 官方数据集批量评测编排
    ├── habitat_official_episodes_data.py  # 1033 行：HM3D ObjectNav/OVON/GOAT 集加载与统一 episode 规范化
    ├── habitat_official_episodes_metrics.py # 1097 行：official summary 汇总、runtime_metrics 与分模态口径输出
    └── habitat_runner/                    # HabitatAgentRunner 子包
        ├── __init__.py                    # 7 行
        ├── sim_helpers.py                 # 303 行
        ├── stepping.py                    # 553 行
        ├── runner.py                      # 1970 行：单/多集 Agent 主运行器（从 198 KB 拆薄至 105 KB）
        ├── runner_belief_sync.py          # 350 行：run/step 信仰态与局部记忆同步
        └── runner_credentials.py          # 1998 行：R1–R9 停止凭证校验、停前门控交互与状态记录
```

## 四、关键工程边界与验证范围

1. **反向依赖彻底清零**：共享的 `LlmClientConfig`、`PROVIDER_PRESETS` 与安全图编码 `encode_image_part` 位于 `common/llm_config.py`；AST 单测持续守卫 `agent/` 单向向下依赖及 `agent/runtime/` 隔离性。
2. **线程安全与多臂并发边界**：
   - `SharedHabitatSceneHost` 隔离**静态 HM3D 场景中的机器人机体位姿（位置与四元数）**，`habitat_multi_arm_pool.py` 在此之上调度跨臂同场景并发（24–32 路已跑通）；`finally` 始终回存真实位姿以防异常状态分叉。
   - `DepthOccupancyGrid.render_global_floorplan()` / `render_local_map()` 采用 NumPy 与 PIL 在每次调用独占的像素画布上渲染，可并行绘图。
3. **当前已验证 vs 待验证范围（2026-12-10）**：
   - **已验证（`0914143` + 12-10 EGL 对照）**：
     - 全仓编译 `compileall` 退出码 `0`；Python 3.12 `tests/unit` `1,476` 条（`0914143` 实跑 `1,466` 通过、`7` 跳过、`3` 缺 `torch` 错误，且与 `8310573` 逐 test ID 1:1 守恒；`d36b173` 最新全量复跑另见 1 条未改动文件 `test_planar_ba_launcher_wiring` `grace_window` 锁释放报错）与 `tests/regression` `60 条中 57 通过、3 跳过、0 失败`。
     - 32 路 R1–R9 契约 + P0 OVON `0.9 m` 基线（`dcbb2c6`，`runs/20261210-tool-contracts-32way/`）：`ovon__v2_r09__bounded_gate2` 达 `vp@1.0m = 50.0% / SPL 0.2196`、`vp@0.25m = 40.0% / 0.1516`，`ptok = 35.67M`（较 12-08 `152.31M` 降 76.6%）；GOAT strict 暴露过拒问题（`20.00%–24.44%`）。
     - 24 路 `soft_confirm` 首轮实测（`8310573`，`runs/20261210-soft-confirm-24way/`）：全 6 臂 `TE = 0`、`stop_gate_replan_exhausted = 0`。`goat__soft_tree_graph_r18_gate` 在 3 栋 6 ep / 45 子任务开发集取得 `vp@0.25m = 75.56% / SPL 0.4255`、`vp@1.0m = 91.11% / SPL 0.5190`；`ovon__soft_r09__legacy_gate` 在 5 栋 20 ep 取得 `vp@0.25m = 50.00% / SPL 0.2593`、`vp@1.0m = 65.00% / SPL 0.3002`（`ptok = 9.05M`）。
   - **阻断项与未闭环边界（`gpt-6.2-astra` 审查：`BLOCK`）**：
     - **`soft_confirm` P1-1..P1-5 待修**：`gpt-6.2-astra` 检出允许无令牌 `confirm=true` 绕过（P1-1）、`object_id=None` 挑战不可兑现（P1-2）、软门无有限退避退出（P1-3）、隐式声明重解析与证据不一致（P1-4），以及 `goat__soft_tree_graph_r18_nogate` 实测仍走 `soft_confirm` 并触发 `42` 次 `modality_visual_check`（P1-5），修毕并重测前不可合入 `main`；另余 R9 5 项窄 `strict` 边缘；
     - 拆分兼容性已核验旧入口核心导出（`verifiers.py`、`habitat_daemon.py`、`habitat_official_episodes.py`、`runner.py`；注：`normalize_stop_gate_mode` 仅保留在 `habitat_official_episodes.py`），尚待补齐 `runner`/`verifier` 全套 `mock.patch` 专项核对；
     - 当前全部 Habitat EGL 成绩均基于 **3 栋 GOAT / 5 栋 OVON 开发子集**与特权 NavMesh 跟随（`comparable_to_unprivileged_leaderboard=false`），未扩样至未见建筑或去特权闭环；
     - 通过 `adapters/dynanav_adapter.py` 接回 Isaac Sim / DynaNav 主线的真实动态物理闭环仍在待验队列。
