# 快速响应具身导航 Harness 与轻量语义记忆三路并行设计

> 状态：设计冻结草案（2026-12-23）｜分支：`feat/fast-embodied-agent-harness`（基线 `main @ 20019d7`）
> 上游锚点：Wave 2A 干净基座 `feat/slam-midterm-dynamic-track @ b8bc3c8`｜Codex Wave 2B 实验线 `exp/slam-multiview-visual-surfaces @ 0a82f64`（只读参考，不合入、不改动）

---

## 1. 背景、现状锚定与第一性原则

### 1.1 为什么现在把主攻方向切到 Agent Harness 与轻量记忆

截至 2026-12-23，底层 SLAM 与动态占据底座已经足够支撑 **VLN + 记忆 + 动态避障**闭环，继续在毫米级定位或精细网格拆件上深挖的边际收益已经很小：

| 模块 / 基线 | 实测能力与边界（来自本仓库既有实验） | 结论 |
|---|---|---|
| **定位与建图底座**<br>`main @ 20019d7` + Codex 2B `0a82f64` | Go2 Isaac 物理四趟实走（143 m）：原生 LIO / Post-VIO `8–9 mm`、后端 `12–16 mm`（D 趟原生 `34.8–39.8 mm`，后端 `15.9–17.5 mm`）；Codex 外部连续发布器在不动原生滤波器下将 B/C/D 压至 `2.65–4.85 mm`，双进程 200 Hz 连续发布 P95 `1.7 ms`（单步跳变 `9.6 → 1.0 mm`）。 | **已够用，暂缓继续扩坑**。仅保留未来择机摘取 `0020`（视觉 patch 越界修复）与外部连续发布器。 |
| **动态占据与 Track**<br>Wave 2A `b8bc3c8` | 离线 Isaac 四区全密度 `SA 99.93% / DA 93.1% / Prec 91.98%`（逐束补偿后 F1 `96.84%`）；已提供 `ShadowStepOutput`、`ShadowTrackSnapshot` 与逐点实例 ID（`point_track_ids`、`occupied_voxel_keys`）。 | **可作为 Layer 0 反射与 2A 动态隔离输入**，但尚未接入 `agent/` 与 `semantic_mapping/`。 |
| **语义分割与视觉编码**<br>Codex 2B `0a82f64` | 本机 `RTX 5070 Ti` 跑 `SigLIP B/16`（`768×432`）单帧 **`8.51 ms`（P95 `9.03 ms`）**、显存 `249 MiB`（含历史查询 `9.02 ms`）；`Grounding DINO Tiny` 中位 `90.7 ms/帧`。全屋精细 3D 资产分割仅分离 **`33/123`** 资产（休息区 `8/8`、办公室常见椅/杯/电脑 `14/14`）。 | **记忆召回不需要毫米级轮廓**；轻量 3D 锚点 + 关键帧裁剪图 + SigLIP 向量 + OCR 足以支撑召回与动态标注。 |

### 1.2 明确的非目标与已验证反例

1. **禁止用语义/动态嫌疑直接降低前端 ESIKF 权重**：既有 `Corridor02` 降权导致轨迹崩至 `31–59 m`；Codex 2B 在 D 趟强行屏蔽疑似反射或强制加光度使位置误差由 `34.8 mm` 恶化至 `39.2 mm` / `33.98 mm`；2B 补偿光流直接写回激光占据暴增 `96,322` 个误报；原生逐帧热切换修正将 D 趟拉崩至 `927.95 mm`。**语义只用来给 2A Track 贴标签、做动态隔离、做记忆召回和辅助上层决策。**
2. **禁止用端到端 VLA 替代通用大脑**：视觉流带宽极高但信息密度极低，语言/符号带宽极低但密度极高且可跨半小时持久化。VLA 缺乏全局信息增益规划与常识工具调用能力（如找导览图、看路标、调地图 API、问路人）。VLA 若引入，仅作为**未来可插拔的中层局部执行器**。
3. **禁止在当前阶段追求全屋水密/可操作 3D 网格拆件**：记忆召回与导航决策只消费轻量 3D 锚点、房间拓扑、未探索 Frontier 与最佳视角图块索引。

### 1.3 四层解耦 + 纵向时空记忆数据库架构

```mermaid
flowchart TD
    S["传感器流 (10 Hz LiDAR / 200 Hz IMU / RGB)"] --> L0["Layer 0: 本地反射与快探针 (10-30 Hz, 同步最高优先级)"]
    L0 -->|"物理急停/抢占 (2A Track + LoopClearanceGate)"| EXEC["可插拔中层执行器 (PCT/SCAN + RouteTracker, 未来可换 VLA)"]
    L0 -->|"状态增量 Delta + 异常中断 token"| CTX["三段式 Context 组装器 (95%+ KV 前缀缓存)"]
    DB[("纵向时空记忆数据库 (Memory IR + 场景图 + 锚点 + 动态隔离区)")] <-->|"压缩检索 2K-10K 结构化状态"| CTX
    L0 -->|"2A ShadowTrackSnapshot"| DB
    VIS["本地视觉编码 (SigLIP 8.5ms / OCR 插件)"] --> DB
    CTX --> L1["Layer 1: 异步快选层 (DeepSeek 10K+5图, 2-3 Hz 流水线)"]
    L1 -->|"9-10 tok 预设预案 ID (带 epoch)"| ARB["Epoch 仲裁器 (Layer0 > 最新 Layer1 > Layer2)"]
    L1 -->|"ESCALATE_SLOW_BRAIN"| L2["Layer 2: 事件驱动慢脑 (通用强模型 + 常识工具)"]
    L2 <-->|"query_world / inspect_signage / ask_human"| DB
    L2 -->|"子目标 / 预案更新 / 记忆写入"| ARB
    ARB --> EXEC
```

---

## 2. 实测物理与延迟边界（类 Skydive 双速架构依据）

### 2.1 云端 API 与本机算力实测对照

以下数据均在当前 Linux 主机实测（`deepseek_official / deepseek-chat` 实际返回 `deepseek-flash`，非思考模式 `reasoning_tokens=0`，HTTP/1.1 Keep-Alive 全程零重连；图像来自 `runs/livo-isaac-walk/20261217-moving/input/lobby-walk/images`）：

| 测速条件 | `prompt` / `cache_hit` (tok) | 200 / 429 | 并发 `max_in_flight` | 单帧 E2E (min / avg / P95 / max) | 有效输出 Hz | 连续输出间隔 `Δt_out` (avg / P95 / max) | 过期丢弃 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `128K + 20×768×432` 冷 / 热 | 132,010 / 0 → 131,712 | 1 / 0 | 1 | TTFT `1,213 / 1,277 ms` | ~`0.5` | — | — |
| `20K + 10×768×432` 冷启 | 20,174 / 0 | 1 / 0 | 1 | `1,278.0 ms` | `0.78` | — | 0 |
| `20K + 10×768×432` 热缓存 | 20,174 / 19,968 (99.0%) | 5 / 0 | 1 | `463.6 / 1,102.1 / 1,479.2 / 1,479.2 ms` | `0.91` | — | 0 |
| `20K + 9缓存 + 1新 384×216` | 20,536 / 20,096 (97.9%) | 5 / 0 | 1 | `620.2 / 1,099.1 / 1,538.9 / 1,538.9 ms` | `0.91` | — | 0 |
| 下限（`332 tok + 1×384×216`） | 332 / 0 | 5 / 0 | 1 | `494.8 / 686.4 / 1,232.0 / 1,232.0 ms` | `1.46` | — | 0 |
| `10K + 4缓存 + 1新 384×216` 串行 | 9,923 / 9,472 (95.5%) | 5 / 0 | 1 | `468.9 / 708.3 / 875.9 / 875.9 ms` | `1.41` | — | 0 |
| **`10K + 4缓存 + 1新` 3 Hz 流水线** | 9,927 / 9,472 (95.4%) | **15 / 0** | **4** | `401.2 / 742.3 / 1,082.7 / 1,193.3 ms` | **`3.18`** | `314.9 / 656.3 / 895.1 ms` | 0 |
| **`10K + 4缓存 + 1新` 2 Hz 流水线** | 9,927 / 9,728 (98.0%) | **10 / 0** | **3** | `432.3 / 787.5 / 1,450.8 / 1,450.8 ms` | `1.73` | `577.4 / 939.4 / 939.4 ms` | **1** |

- **本机 GPU 参考**：`RTX 5070 Ti`（16 GB，约 `14.2 GB` 空闲）；`SigLIP B/16` 单帧 `8.51 ms`（`249 MiB`），`Grounding DINO Tiny` 中位 `90.7 ms/帧`；当前尚未安装本地 `ollama` / `vllm` / `llama_cpp`。
- **必须区分三个独立指标**（严禁混为一谈）：
  1. **稳态刷新率（Throughput）**：`10K + 5 图` 在 `max_in_flight ≤ 4` 时可零限流维持 **`~3 Hz`** 刷新（实测 `3.18 Hz`）；
  2. **单帧决策年龄（Decision Age / E2E Latency）**：光 Keep-Alive 响应头均值 `hdr_ms` 已达 **`234.7–259.9 ms`**（公网 RTT + 网关路由），因此每条云端结果必然基于 **`0.40–1.45 s` 前（均值 `742.3 ms`）** 的观测；
  3. **最坏盲窗（Worst-case Blind Gap `max Δt_out`）**：云端尾延迟抖动导致消费端最长出现 **`895.1 ms`（3 Hz）/ `939.4 ms`（2 Hz）** 无新结果到达，且发生过乱序迟到（`tick=05` 耗时 `1,450.8 ms`，晚于 `tick=06` 返回被丢弃）。

### 2.2 借鉴 OpenAI Skydive 的可迁移工程思想（不依赖内部 WebRTC Infra）

| Skydive 思想 | 在本仓库的近似实现方式 | 坚决不硬模仿的部分 |
|---|---|---|
| **Act-While-Perceiving（边走边看）** | 异步流水线持续发帧与执行重叠，取消“停住 → 截图 → 等推理 → 走一步”阻塞回合。 | 不向云端 REST API 强推 30 fps 原视频。 |
| **Two-Tier Synchronous Safety Monitor** | **Layer 0 本地快探针**（`10–30 Hz` 零训练物理/几何/2A 触发器）同步抢占兜底；仅疑点或异常才升级 Layer 1/2。 | 不靠云端 API 承担硬实时急停。 |
| **时间感与长会话 KV Cache 稳定** | 三段式 Context（固定 `Prefix A` 预案与拓扑 + 温 `Prefix B` 4 锚点图 + 易变 `Delta Tail` 精确 `Δt/Δp`/2A Track 变化/告警 token）。 | 不依赖单实例常驻原生视频 KV Cache。 |
| **On-Screen Overlay（视觉自省）** | 将 2A Track 框/速度箭头、规划路径与禁行区画到 `384×216` 局部 BEV 或前视叠加图作为 5 图之一。 | — |
| **输入抢占与乱序丢弃** | 单调 `action_epoch` + `state_epoch` 校验：本地 Layer 0 抢占 > 最新有效 epoch 的 Layer 1 快选 > Layer 2；丢弃一切迟到旧 epoch。 | — |

---

## 3. 现有代码复用与精确缺口盘点

以下行号均来自 `main @ 20019d7` 的三路只读源码核查（Wave 2A 快照字段核自 `feat/slam-midterm-dynamic-track @ b8bc3c8`）。

### 3.1 模块 A：运行时与传输（`agent/runtime/` 与 `agent/adapters/`）

- **直接复用**：
  - `src/embodied_navigation/agent/runtime/llm_transport.py`：`_HttpConnectionPool`（`L686-729`）、`_SharedCircuitState`（`L515-683`）、`RequestCancelToken`（`L1736-1768`）、`JsonDecisionTransport`（`L1785-1929`）；
  - `src/embodied_navigation/agent/runtime/sentinel_transport.py`：`SentinelVerdict`（`L41-51`）、`ActiveSlamSpinTracker`（`L54-174`）、`FastSentinelClient`（`L598-767`）、`AsyncDecisionRunner`（`L793-1193`，已实现 `frame_seq`/`action_epoch`/`capture_time_s` 过期丢弃）；
  - `src/embodied_navigation/agent/runtime/arbiter.py`：`LocalizationHealth`（`L72-180`）、`TaskEvent`（`L183-226`）、`ActiveTaskSegment`（`L229-247`）、`ArbiterDecision`（`L250-259`）、`EventDrivenTaskArbiter`（`L265-880`）；
  - `src/embodied_navigation/agent/runtime/loop_clearance_gate.py`：`LoopClearanceGate`（`L89-282`）、`validate_stop_with_4d_memory`（`L315-597`）；
  - `src/embodied_navigation/agent/runtime/four_d_embodied_loop.py`：`FourDEmbodiedLoop`（`L110-916`，`step` 在 `L529-916`）；
  - `src/embodied_navigation/agent/runtime/context.py`：`PrefixStableContextManager`（`L184-814`）；
  - `src/embodied_navigation/agent/runtime/runtime.py`：`EmbodiedAgentRuntime`（`L51-750`）；
  - `src/embodied_navigation/agent/adapters/dynanav_adapter.py`：`DynaNavAdapter`（`L54-1391`，`wait_for_action_with_arbiter` 在 `L610-1057`）。
- **精确缺口（本轮必补）**：
  1. `JsonDecisionTransport`（`llm_transport.py:1785-1851`）每次新建连接并强制 `conn.close()`，**未接入 `_HttpConnectionPool`**，必须改造为 Keep-Alive 复用并完整排空流；
  2. `AsyncDecisionRunner`（`sentinel_transport.py:793-1193`）当前仅 **1 个工作线程 + 1 个覆盖槽**，不支持多路在飞流水线（`max_in_flight=3–4`），且新 `submit()` 不主动取消旧 epoch 的 `RequestCancelToken`；
  3. `build_visual_first_messages`（`sentinel_transport.py:384-470`）仅发 2 条短消息且最多 2 张图，缺乏 **`10K + 5 图` 三段式前缀缓存组装器**（含精确 `Δt/Δp`、2A Track 变化与局部 BEV 叠加槽）；
  4. **Layer 0 缺统一 `10–30 Hz` 本地快探针**：`DynaNavAdapter.wait_for_action_with_arbiter`（`50 Hz` 轮询）未接通 `FourDEmbodiedLoop.step()`，且缺少**卡滞/震荡/零进度、近障 TTC、视觉突变**触发器；
  5. **Layer 1 → Layer 2 升级握手缺失**：`VALID_SENTINEL_ACTS` 只有 `CONT|PREEMPT|CANCEL|STOP|SPIN`，缺少 `PLAYBOOK` 选择与 `ESCALATE_SLOW_BRAIN`；`DynaNavAdapter`（`L801-808`）把 `fork_query` 当 no-op，不能在不先发低层 `CANCEL` 的情况下唤醒慢脑。

### 3.2 模块 B：轻量语义锚点、记忆数据库与 2A 动态隔离（`semantic_mapping/` + `perception/`）

- **直接复用**：
  - `src/embodied_navigation/perception/vision_tool_server.py`：`Sam3Backend`（`L73-155`）、`YoloeBackend`（`L157-236`）、`GroundingDinoBackend`（`L238-306`）、`HfSiglipEmbedder`（`L308-355`）、`create_vision_app`（`L436-546`，`POST /segment_text` 已支持 `include_crop_embeddings=True`）；
  - `src/embodied_navigation/perception/vision_tools.py`：`VisionDetection`（`L55-65`）、`GroundedDetection`（`L67-108`）、`ground_detections_with_depth`（`L441-506`）、`VisionToolClient`（`L579-805`）；
  - `src/embodied_navigation/localization_mapping/semantic_mapping/memory_ir/`：`ObservationEvent` / `EntityObservationEvent` / `StateTransitionEvent` / `TopologyEdgeEvent`（`events.py:50-153`）、`SpatioTemporalMemoryLog`（`log.py:139-260`）、6 个只读视图（`views.py:16-194`）；
  - `src/embodied_navigation/localization_mapping/semantic_mapping/hierarchical_memory/`：`HierarchicalMemoryStore`（`store.py:47-1293`）、`ObjectEvidenceMeta`（`types.py:404-580`）、`coarse_to_fine_search`（`retrieval.py:941-1233`）；
  - `src/embodied_navigation/localization_mapping/semantic_mapping/tree_graph_retrieval/`：`AppearanceMatrixIndex`（`indices.py:98-538`）、`TreeGraphRetriever`（`retriever.py:92-1317`）；
  - `src/embodied_navigation/localization_mapping/semantic_mapping/four_d_memory_bridge.py`：`export_dynamic_occupancy_dicts`（`L51-207`）、`FourDMemoryBridge`（`L222-708`）。
- **精确缺口（本轮必补）**：
  1. **动态隔离漏洞**：`FourDMemoryBridge.sync_from_tracker`（`L474-480`）仍把 `movable_class == "dynamic_agent"` 的快照写入静态 `retriever`（仅抑制 `SceneDelta`），且 `retrieve_active_candidates`（`L640-682`）、`HierarchicalMemoryStore`、`TreeGraphRetriever._sync_instances`、`RetrievalIndexView` 均只过滤 `stale`/`refuted`，**未做动态实体隔离**；
  2. **Wave 2A `ShadowTrackSnapshot` 尚未桥接**：`src/` 主干内尚无消费 2A 快照（`track_id, lifecycle, center, velocity, extent_xyz, point_indices, occupied_voxel_keys`）并为其挂接轻量语义标签（行人/推车/开关门）与动态隔离区的适配器；`perception/dynamic_track_estimator.py:578-632` 的 `to_occupancy_record()` 也丢弃了 3D bbox、簇点与语义字段；
  3. **缺少轻量化静态锚点与路标/OCR 字段**：`ObjectNode` / `ObjectEvidenceMeta` / `AppearanceEntry` 均缺少 `anchor_kind("object"|"signage"|"directory")`、`best_crop_box_xyxy`、`best_crop_path`、`best_crop_score`、`ocr_text`；`store.py:624-633` 仅对向量取均值而非保留最佳视角裁剪图及对应 SigLIP 向量；
  4. **OCR 后端空白**：`perception/` 与 `semantic_mapping/` 中尚无 OCR 接口（本轮先定义可插拔 `OcrBackend` 协议 + 本地/Mock 实现，不强绑重依赖）。

### 3.3 模块 C：契约、常识工具与动态 VLN 评测（`agent/contracts/` + `agent/tools/` + `four_d_embodied_eval.py`）

- **直接复用**：
  - `src/embodied_navigation/agent/contracts/world.py`：`LocomotionActuatorPort`（`L27-29`）、`SpatialMemoryPort`（`L32-82`）、`MemoryWorldPort`（`L148-193`）；
  - `src/embodied_navigation/agent/contracts/tools.py`：`_TOOL_CAPABILITIES`（`L13-26`）、`ToolPlugin` / `ToolRegistry`（`L36-95`）；
  - `src/embodied_navigation/agent/contracts/benchmark.py`：`BenchmarkSpec`（`L22-40`）、`ExperimentHarness`（`L43-102`）；
  - `src/embodied_navigation/agent/tools/embodied_tools/builder.py`：`build_world_memory_tools`（`L38-146`）、`build_agent_tools`（`L149-460`）；
  - `src/embodied_navigation/agent/adapters/four_d_embodied_eval.py`：5 个确定性纯 CPU 场景（`L132-831`）。
- **精确缺口（本轮必补）**：
  1. **缺少预设应急/战术预案库（`TacticalPlaybook`）与快选输出契约**：`VALID_TASK_ACTIONS`（`arbiter.py:29-37`）与 `TaskEvent`（`L183-226`）无 `playbook_id` 及有界运动参数；`LocomotionActuatorPort` 无战术机动方法；
  2. **缺少常识信息获取工具**：无 `inspect_signage`（凑近/高分裁剪读路标或大厅导览图并写入记忆 DB）、无面向 `(objects, signage, rooms, floor_id, connectivity)` 的结构化记忆查询接口、无带预算与离线回退的 `ask_human` / `query_external` 扩展钩子；
  3. **缺少动态 VLN + 记忆召回 + 响应频率统一评测器**：`four_d_embodied_eval.py` 未接入 `BenchmarkSpec`，也不输出 `Layer 0/1` 频率、`decision_age` P50/P95、`max Δt_out`、`stale_drop_rate`、记忆召回 F1、动态隔离泄漏数、VLN SR/SPL 与动态碰撞数。

---

## 4. 冻结共享接口契约（3 路并行零冲突边界）

开工前先在 `agent/contracts/` 与 `localization_mapping/semantic_mapping/` 冻结以下薄契约；三路各自只在自己的文件白名单内实现，**严禁私自改写契约字段名**。

```python
# 1) Layer 0 -> Arbiter / Layer 1 快速探针信号
@dataclass(frozen=True)
class FastProbeSignal:
    stamp_ns: int
    action_epoch: int
    state_epoch: int
    level: Literal["clear", "watch", "preempt", "escalate"]
    flags: tuple[str, ...]          # 例: ("NEAR_DYN", "STUCK_2.3s", "VISUAL_ANOMALY", "PATH_BLOCKED")
    min_clearance_m: float | None
    nearest_track_id: int | None
    nearest_ttc_s: float | None
    stuck_duration_s: float
    delta_translation_m: float      # 相对上次发帧位移（给无状态云端提供时间/运动感）
    delta_time_s: float
    recommended_reflex: str | None  # 例: "HOLD" | "SLOW" | "STOP" | None

# 2) 预设战术预案与 Layer 1 极短输出契约（9-10 tok 级）
@dataclass(frozen=True)
class TacticalPlaybook:
    playbook_id: str                # 例: "NOOP" | "CONT" | "YIELD_LEFT" | "YIELD_RIGHT" | "HOLD_WAIT" | "DETOUR" | "MARK_HAZARD" | "ESCALATE_SLOW"
    description: str
    body_forward_mps: float = 0.0
    body_lateral_mps: float = 0.0
    yaw_rate_rps: float = 0.0
    duration_s: float = 0.0
    reverse: bool = False
    requires_clear_side: bool = False
    wakes_slow_brain: bool = False

@dataclass(frozen=True)
class FastSelectorVerdict:
    playbook_id: str
    risk: int                       # 0..3
    target_id: str | None = None
    reason_code: str = ""
    action_epoch: int = 0
    state_epoch: int = 0
    frame_seq: int = 0
    capture_time_s: float = 0.0
    latency_ms: float = 0.0
    escalate: bool = False

# 3) 三段式 KV-Cache 上下文包（目标 ~10K tok + 最多 5 张 384x216 图）
@dataclass(frozen=True)
class ThreeSegmentContextBundle:
    prefix_a_frozen: str            # ~7K tok: 预设预案库 + 楼层拓扑 + 任务红线（分钟级不变）
    prefix_b_warm: str              # ~2K tok: 近期子图摘要与房间边界（仅 revision 变更更新）
    prefix_b_images: tuple[str, ...] # 最多 4 张锚点/时序参考图或 1 张局部 BEV 叠加图
    delta_tail_text: str            # ~0.4K tok: Δt, Δp, FastProbeSignal, 2A Track 速度变化, 上一动作进度
    delta_tail_image: str | None    # 最新 1 张前视 384x216 图
    prefix_revision: int = 0

# 4) 轻量静态锚点 & 2A 动态 Track 语义标签记录
@dataclass(frozen=True)
class MemoryAnchorRecord:
    anchor_id: str
    anchor_kind: Literal["object", "signage", "directory"]
    room_id: str
    floor_id: str
    label: str
    world_center_xyz: tuple[float, float, float]
    world_extent_xyz: tuple[float, float, float]
    best_keyframe_id: str
    best_crop_box_xyxy: tuple[int, int, int, int] | None
    best_crop_path: str | None
    best_crop_score: float
    embedding: tuple[float, ...] | None   # SigLIP B/16 L2 归一化向量
    ocr_text: str = ""
    source_observation_id: str = ""
    quarantined_dynamic: bool = False

@dataclass(frozen=True)
class DynamicTrackTagRecord:
    track_id: int
    stamp_ns: int
    lifecycle: str                        # 映射 Wave 2A ShadowTrackLifecycle 值
    center_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    occupied_voxel_keys: tuple[tuple[int, int, int], ...]
    semantic_label: str = "dynamic_unknown"
    label_confidence: float = 0.0
    quarantine_from_static_memory: bool = True

# 5) 端到端动态 VLN + 记忆 + 频率统一指标
@dataclass(frozen=True)
class DynamicVlnEvalMetrics:
    layer0_probe_hz: float
    layer1_effective_hz: float
    decision_age_p50_ms: float
    decision_age_p95_ms: float
    max_output_gap_ms: float
    stale_drop_rate: float
    http_429_count: int
    memory_recall_precision: float
    memory_recall_recall: float
    memory_recall_f1: float
    dynamic_quarantine_leak_count: int
    vln_sr: float
    vln_spl: float
    dynamic_collision_count: int
    playbook_trigger_count: int
```

### 4.1 抢占与过期丢弃不变量

1. **严格优先级**：`Layer 0 本地快探针抢占 > 最新有效 epoch 的 Layer 1 快选 > Layer 2 慢脑计划`。
2. **乱序丢弃**：消费端维护 `(action_epoch, state_epoch, last_applied_frame_seq)`；任何迟到结果（`action_epoch < active` 或同 epoch 下 `frame_seq < last_applied_frame_seq`）一律静默丢弃并计入 `stale_drop_rate`。
3. **动态隔离不变量**：凡 `quarantine_from_static_memory=True` 或与当前活跃 `DynamicTrackTagRecord.occupied_voxel_keys` 重叠的观测，不得写入静态 `HierarchicalMemoryStore`、`TreeGraphRetriever` 静态实例表或 `RetrievalIndexView` 静态召回集。

---

## 5. 三路并行子 Agent 施工方案与隔离红线

在用户确认启动后，先在 `feat/fast-embodied-agent-harness` 落盘第 4 节共享契约（Phase 0），再开 3 个独立 worktree 零冲突并行施工（各自均从 Phase 0 提交分出）：

| 施工线 | 分支 / Worktree（均在 `${PROJECT_ROOT}/../embodied-navigation.worktrees/`） | 允许触达的文件白名单 | 核心交付 | 定向测试范围 |
|---|---|---|---|---|
| **Stream 1**<br>快速响应 Harness | `feat/agent-fast-harness` | `agent/runtime/llm_transport.py`、`sentinel_transport.py`、`arbiter.py`、`four_d_embodied_loop.py`、`agent/adapters/dynanav_adapter.py`、`sentinel_coordinator.py`；新增 `agent/runtime/fast_probe.py`、`context_bundle.py` | 1. `JsonDecisionTransport` 接入 `_HttpConnectionPool` Keep-Alive；<br>2. `AsyncDecisionRunner` 升级有界多路流水线（`max_in_flight=4`）+ 旧 epoch socket 取消；<br>3. 三段式 `10K+5图` 组装器 + 局部 BEV 叠加槽；<br>4. `Layer 0` 10–30 Hz 卡滞/近障/突变探针 + `ESCALATE_SLOW` 握手与预案执行。 | `tests/unit/test_agent_runtime*.py`、`test_sentinel*.py`、`test_arbiter*.py`、`test_four_d_loop*.py` + 新增流水线/乱序丢弃单测 |
| **Stream 2**<br>轻量语义锚点与 2A 隔离 | `feat/semantic-memory-anchors` | `localization_mapping/semantic_mapping/four_d_memory_bridge.py`、`hierarchical_memory/{types,store,retrieval}.py`、`tree_graph_retrieval/{indices,retriever}.py`、`memory_ir/views.py`；新增 `semantic_mapping/anchor_index.py`、`dynamic_tag_bridge.py` | 1. 修补 `FourDMemoryBridge` / `HierarchicalMemoryStore` / `TreeGraphRetriever` 动态隔离漏洞（`dynamic_quarantine_leak_count == 0`）；<br>2. 消费 Wave 2A `ShadowTrackSnapshot`（零耦合协议适配）并挂接 `SigLIP B/16` 标签与隔离；<br>3. 扩展 `object`/`signage`/`directory` 轻锚点索引（最佳视角裁剪图 + SigLIP + `ocr_text`）及检索加权；<br>4. 预留可插拔 `OcrBackend` 协议。 | `tests/unit/test_four_d_*.py`、`test_hierarchical_memory*.py`、`test_tree_graph_*.py` + 新增隔离/锚点/OCR 召回单测 |
| **Stream 3**<br>常识工具与动态 VLN 评测 | `feat/commonsense-tools-and-eval` | `agent/contracts/world.py`、`agent/tools/embodied_tools/{builder,context,memory_vision,navigation}.py`、`agent/prompts/embodied_prompts.py`、`agent/adapters/four_d_embodied_eval.py`；新增 `agent/contracts/playbooks.py`、`agent/tools/embodied_tools/commonsense.py` | 1. 预设 `TacticalPlaybook` 目录与快选输出解析器；<br>2. 常识信息获取工具：`inspect_signage`、结构化 `query_memory_schema`（查物体/路标/房间/楼层）、可选 `ask_human` / `query_external` 钩子（带超时与离线回退）；<br>3. 接入 `BenchmarkSpec` 的动态 VLN + 记忆召回 + 响应频率评测套件（含行人/倾倒物/路标歧义/乱序抖动模拟）。 | `tests/unit/test_embodied_tools*.py`、`test_four_d_embodied_eval*.py` + 新增工具/预案/评测指标单测 |

### 工程隔离与仓库卫生红线

- **严禁触碰**：`main @ 20019d7` 工作树、Codex 正在运行的 `exp/slam-multiview-visual-surfaces` 工作树、`feat/slam-midterm-dynamic-track @ b8bc3c8` 工作树、以及其他既有 SLAM worktree；
- **严禁读取**：冻结终验集 `M3DGR/Dynamic02.bag`；
- **严禁远端推送**：全部仅在本地分支提交，合入 `main` 由用户独立审阅执行；
- **卫生规范**：新增注释/docstring/文档一律中文；零本机绝对路径；Python 单文件 `<= 105,000 B`；普通 Python CLI 脚本 `<= 290` 行；不删除或放松既有单测断言；不新增功能开关环境变量。

---

## 6. 分阶段里程碑、硬验收门槛与诚实边界

| 阶段 | 工作内容 | 硬验收门槛 |
|---|---|---|
| **Phase 0**<br>契约冻结 | 在 `feat/fast-embodied-agent-harness` 提交本文档与第 4 节共享契约 stub，跑通 `compileall` 与 `test_architecture_guards.py`。 | `5/5` 架构守护通过，三路零导入冲突。 |
| **Phase 1**<br>三路并行开发 | Stream 1/2/3 各自独立分支完成实现与确定性 CPU 单测（支持 Flash 子代理或 DSH Worker 执行，关键变更经 Codex/主控审查）。 | 各自全量定向单测全绿，`tests/regression` 零新增失败，动态隔离泄漏 `= 0`。 |
| **Phase 2**<br>集成与真实接口压测 | 合并三路至 `feat/fast-embodied-agent-harness`，实测真实 `deepseek_official / deepseek-chat` `10K+5图` Keep-Alive 流水线 + 本机 `RTX 5070 Ti` `SigLIP B/16`。 | `Layer 1` 稳态刷新 `>= 2.5 Hz`、HTTP 429 `= 0`、乱序丢弃率 100% 生效；`SigLIP` 编码 `< 15 ms/帧`；全量 `tests/unit` 与 `tests/regression` 相对 `20019d7` 零新增失败。 |
| **Phase 3**<br>Isaac 动态办公室闭环 | 在冻结 Office 场景叠加动态行人 + 导览牌/房间标识 + 异常障碍物，实走 `VLN + 记忆召回 + 动态避障`。 | `Layer 0` 物理防撞响应 **`>= 10 Hz`**（本地抢占 `< 100 ms`），组合响应满足 `>= 5 Hz`；记忆召回 `F1` 与路标消歧成功率显著优于无锚点基线；诚实分列云端决策年龄与最坏盲窗。 |

### 诚实边界与后续可选升级

- **云端语义年龄上限**：只要 `Layer 1` 走公网 API，受限于 `~235 ms` `hdr_ms` 底噪，单帧决策年龄仍为 `~0.4–1.4 s`；因此安全永远由本地 `Layer 0` 负责，云端只负责战术预案快选与慢脑推理。
- **可选 Phase 3+ 端侧快脑升级**：本机 `RTX 5070 Ti (16 GB)` 后续可部署量化 3B–7B 本地 VLM（配常驻 KV Prefix Cache）替代云端 `Layer 1`，预期可把语义层本身压入 `< 250–300 ms`（消除公网 RTT 与 `~0.9 s` 尾延迟盲窗）。
- **OCR 与外部工具**：本轮只冻结协议与轻量/模拟后端，真机或高分辨率场景下的 OCR 模型选型与外部地图 API 密钥配置留待 Phase 3 前由用户确认。
