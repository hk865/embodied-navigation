# Phase 5 真实 Isaac Sim Go2 办公闭环实走报告

> 日期：2026-12-24｜分支：`feat/embodied-v1-integration`（起点 `ba7c299`）
> 运行目录：`$PROJECT_DATA_ROOT/embodied-navigation/runs/phase5-isaac-go2/20261224-go2-full-124932`（`ROS_DOMAIN_ID=221`）
> 隔离声明：未改动 `main` 或原分支；未推送远端；未触碰 `M3DGR/Dynamic02.bag`；未干扰任何外部进程。

---

## 1. 结论总览

在真实 **Isaac Sim Go2 办公楼场景**（`office_deinstanced_flattened.usdc` + `--backend-pose` + PCT/SCAN + FAST-LIVO2 + 平面 BA 后端）上，一次性打通 **`YIELD_LEFT` 物理让行预案 + `5/5` 慢脑多步找路（闭环方形大回环）+ 运动中 `402` 次连续云端快选 + 实景云端 VLM OCR + 优雅停机**。

| 维度 | 实测结果 | 备注 |
|---|---|---|
| 物理航点执行 | **`5/5`（100%）接受并到达**，总航程 `19.74 m`（步间累计 `14.914 m`） | 总耗时 `171.49 s`，`stop_accepted=true`，`capture_exit=0` |
| `YIELD_LEFT` 物理预案 | **`maneuver_complete`**（`1.26 s`），位移 **`0.1256 m`**，偏航 **`+6.63°`** | `forward=0.20, lateral=0.05, yaw_rate=0.15, dur=1.0`，零钳位 |
| SLAM 后端实时表现 | **`80` 关键帧、`1` 个真实回环、`8/8` 平面 BA 提交**（耗时 `0.137 s`） | `526` 平面簇 / `7,458` 观测，`zupt_pivot_count=5` |
| 运动中云端快选（`3 Hz` 节拍） | **`402/405` 合法解析（`99.26%`）、`0` 超时、`377/402`（`93.78%`）Keep-Alive 复用** | 有效 **`2.291 Hz`**，`P50 = 720.96 ms` / `P95 = 1,086.30 ms`，乱序丢弃 `6.72%` |
| 实景云端 `VlmSignageOcrBackend` | `5` 次真实 Front RGB，`568–1,089 ms`；Step 2 实景识别 **`"EXIT"`（`conf=0.72`）** | 零本地 OCR 依赖；无字画面全部诚实返回空（零幻觉） |

---

## 2. 逐步骤实走轨迹与慢脑决策

| 步 | 起点 `(x, y, z)` / 偏航 | 动作 / 目标 | 慢脑理由（摘要） | 延迟 | OCR 实景输出 | 结果 |
|---:|---|---|---|---:|---|---|
| 演练 | 原点 | `YIELD_LEFT` | 有界转向+侧移让行预案验证 | `1.26 s` | — | `completed`（`0.1256 m / +6.63°`） |
| 1 | `(0.14, 0.04, 0.02)` / `-0.1°` | `goto F4` | 大厅右侧开阔通道 | `2.20 s` | `""` (`1,089 ms`) | `completed` |
| 2 | `(4.83, -0.58, 0.02)` / `-6.2°` | `goto W2` | 见安全出口门墙，向北沿走廊推进 | `2.41 s` | **`"EXIT"` (`0.72`, `610 ms`)** | `completed` |
| 3 | `(4.83, 3.14, 0.03)` / `+88.5°` | `goto W3` | 沿开阔前方继续探索 | `2.47 s` | `""` (`659 ms`) | `completed` |
| 4 | `(4.85, 5.86, 0.00)` / `+95.1°` | `goto W1` | 转向左侧开口寻找办公桌 | `1.72 s` | `""` (`568 ms`) | `completed` |
| 5 | `(1.11, 5.88, -0.02)` / `-178.4°` | `goto W3` | 电梯关闭，返回开阔大厅找相邻区域 | `1.96 s` | `""` (`618 ms`) | `completed` |

- 运动中快选预案分布：`CONT × 184`、`ESCALATE_SLOW × 216`、`NOOP × 5`；`max_reason_len = 14`。

---

## 3. 新增薄代码与联调修复

- `src/embodied_navigation/agent/adapters/dynanav_phase5_runner.py`：挂载活跃 DynaNav 运行目录，复用 `waypoint_mailbox`、`dynanav_sop.py snapshot`、`OpenCodeTaskPlanner`、`MidtermHarnessBridge`、`ThreeSegmentContextBuilder`、`AsyncDecisionRunner(max_in_flight=4)` 与 `VlmSignageOcrBackend`。
- `scripts/run_dynanav_phase5_task.py`：薄 CLI 入口（`105` 行）。
- `tests/unit/test_phase5_live_runner.py`：纯 CPU 确定性桩单测。
- **实走中发现并当场修复的 3 个问题**：`l0_overview()` → `l0_global_topology()`、`OpenCodeTaskPlanner.decide` 改为关键字传参、`_empty_shadow_step` 改由 `ShadowMidtermTracker().update([], stamp_ns, 0)` 生成、并补齐慢脑 `goto_xyz` 分发分支。
- 启动时复用源码摘要匹配的既有缓存 `dynanav_scan_ca754ab_20261120T163007Z/install`（零重编译）。

---

## 4. 诚实边界与待改进项

1. **静态 USD 场景边界**：`office_deinstanced_flattened.usdc` 当前无动画 USD 行人，本轮未测动态行人迎面横穿下的物理急停/绕让，因此 `MidtermHarnessBridge` 输入的是空同戳 `ShadowStepOutput`。
2. **快选 `max_output_gap_ms = 3,959.6 ms`**：源自步骤之间停顿拍快照 + 调用慢脑的跨步空档，非连续行走期间中断。
3. **任务终止状态**：5 步预算内 Go2 完成了一个 `19.74 m` 大厅-走廊大回环并闭合 1 次回环，但尚未到达办公桌终点（`terminal_status = max_steps_reached`）。
4. **未在线消费 `MidtermSnapshot` 真实点云流**：下一步可在原生 `FAST-LIVO2` ROS 节点直接发布实时 `ShadowTrackSnapshot` / `SurfaceTrust` 话题并注入动画行人做动态避让物理验收。
