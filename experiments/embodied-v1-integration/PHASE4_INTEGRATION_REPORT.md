# Phase 4 联合集成与真机全栈验证报告（Wave 3 SLAM + Fast Agent Harness）

> 日期：2026-12-24｜分支：`feat/embodied-v1-integration`（合并起点：`feat/slam-wave3-integration @ d1089d6` × `feat/fast-embodied-agent-harness @ 907b2cc`）
> 前序报告：[Wave 3 `REPORT.md`](../slam-wave3-integration/REPORT.md) · [Dynamic02 盲验](../slam-wave3-integration/BLIND_DYNAMIC02_REPORT.md) · [Harness Phase 3](../fast-embodied-agent-harness/PHASE3_HARDENING_REPORT.md)
> 隔离声明：未改动 `main`、Wave 3 或 Harness 原分支；未推送远端；未再触碰 `M3DGR/Dynamic02.bag`。

---

## 1. 合流与新增模块

两分支相对 `main @ 20019d7` 的改动文件集合（`117` 与 `39` 个文件）**零交集**，`ort` 合并零冲突、零导入环。

| 模块 | 职责 |
|---|---|
| `src/embodied_navigation/agent/adapters/midterm_harness_bridge.py` | 单向消费 Wave 3 统一只读出口 `MidtermSnapshot`，串联 2A 动态轨迹标注（自动调用 `make_projected_crop_extractor` 2D 紧裁剪）、动态记忆隔离、2B 四态 `SurfaceTrust` 风险标志、2C `DegeneracyStatus` 退化标志与 Layer 0 `LocalFastProbe`，导出 `to_submap_summary()` 喂给三段式快选上下文 |
| `src/embodied_navigation/agent/adapters/vlm_ocr.py` | 按用户选定的“云端 VLM 识字”方案实现 `VlmSignageOcrBackend`（零本地 OCR 依赖，满足 `OcrBackend` 协议）；支持路径 / `PIL.Image` / `ndarray`，裁剪复用 `crop_track_roi`，禁用思考模式，异常/畸形输出安全降级为空检测 |
| `src/embodied_navigation/localization_mapping/semantic_mapping/dynamic_tag_bridge.py` | **联调修复真接口错配**：在 `extract_shadow_tracks` 中新增对 Wave 3 `ShadowStepOutput.active_snapshots` 字段的鸭子类型支持（原仅识别 `tracks/snapshots/active_tracks`） |
| `tests/unit/test_phase4_embodied_integration.py` | 3 条端到端确定性单测：真实 `ShadowMidtermTracker` → `read_midterm_snapshot` → 隔离/探针/上下文/Arbiter、`VlmSignageOcrBackend` → `inspect_signage` → `query_memory_schema`（`<= 5600 B`）、以及 `localization_mapping/` 零反向导入守卫 |

---

## 2. 真机全栈冒烟实测（RTX 5070 Ti + 云端 DeepSeek）

- **环境**：`envs/vision-tools` + 本地 `siglip-base-patch16-224` + 真实 `lobby-walk` `768×432` JPEG + 云端 `deepseek_official / deepseek-chat`（`supports_vision=True`）。
- **GPU `SigLIP` + `MidtermHarnessBridge`**：
  - 模型加载 `1.999 s`；含首次文本提示编码的完整 `bridge.consume(...)` 耗时 `285.63 ms`；
  - 2D 投影框紧裁剪识别 `"a walking person in an office lobby"`，置信度 **`0.0812`**（对比 Phase 3 整图 `0.0618` 提升 **+31%**）；
  - 光学与退化标志：`OPTICAL_GLASS_PRESENT`、`DEGENERACY_WARNING`；
  - 动态隔离：`quarantine_registered=2`、`quarantine_block_status="quarantined_dynamic"`、**`quarantine_leak_count=0`**。
- **云端 `VlmSignageOcrBackend`（零本地 OCR 包）**：
  - 单次识别 **`694.4 ms`**；
  - 合成清晰路牌图一字不差识别 **`"ROOM 204 -> LAB B\nEXIT <- LOBBY"`**，置信度 **`0.98`**；
  - `inspect_signage` 写入 `AnchorIndex`（`ok=true`）并经 `query_memory_schema("204")` 精确命中（`matches=1`）。
- **云端 `10K+5图` 快选流水线（含 `max_tokens=32` 故意压测）**：
  - 冷启预热 `731.5 ms`（`HOLD_WAIT`, `ped_crossing`）；
  - `8` ticks @ `3.0 Hz`（`max_in_flight=4`）：**`8/8` 100% 合法解析**、`max_reason_len = 12`（严格符合 `ASCII<=12` 约束，零截断）、全部输出 `HOLD_WAIT / ped_crossing`；
  - `prefix_ratio = 0.97`，`9` 次请求 **`6` 次 Keep-Alive 连接复用**；
  - 决策年龄 **`P50 = 541.08 ms` / `P95 = 745.55 ms`**，最大输出间隔 **`567.96 ms`**；
  - 诚实记录：本次 8-tick 短突发中因乱序 `completed_watermark` 丢弃了 `25%` 过期回包，有效输出频率为 **`2.095 Hz`**。

---

## 3. 三环境全量验收矩阵

| 环境 | 命令 / 范围 | 结果 |
|---|---|---|
| 系统 Python 3.12 | `compileall -q src scripts tests` | exit `0` |
| 系统 Python 3.12 | `test_phase4_embodied_integration.py` + `test_architecture_guards.py` + `test_midterm_readout.py` | **`13/13` PASS**（含 `5/5` 架构守护） |
| 系统 Python 3.12 | `unittest discover -s tests/unit` | **`1,636` 条：`1,626` pass / `7` skip / `3` 既有缺 `torch` 错 / `0` fail**（`154.1 s`） |
| 系统 Python 3.12 | `unittest discover -s tests/regression` | **`60` 条：`57` pass / `3` USD skip / `0` fail** |
| Habitat Python 3.9 | `compileall -q src scripts` + 6 个 Harness/Phase 4 套件 | exit `0`；**`39/39` PASS** |
| PyTorch 2.7 (`envs/vision-tools`) | `unittest discover -s tests/unit -p 'test_proprio_*.py'` | **`35/35` PASS** |

---

## 4. 诚实边界与下一步

1. 当前云端 `deepseek_official` 已证实可用并支持视觉输入；在真实弱光/斜视/模糊运动帧上的路牌 OCR 准确率尚需实走验证。
2. 联合系统尚未在 Isaac Sim Go2 动态办公室物理闭环中同时开启 Wave 3 ROS 节点 + `MidtermHarnessBridge` + 3 Hz 快选实走（这是下一阶段端到端实物验收）；另外 `main @ 20019d7` 仍保持洁净基线，待用户审阅决定快进/合并。
