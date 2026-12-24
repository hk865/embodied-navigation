# Phase 2 集成与真实接口验证报告 · 快速响应具身导航 Harness

> 日期：2026-12-24｜分支：`feat/fast-embodied-agent-harness`（基线 `main @ 20019d7`）｜合并起点：`a6a3575`
> 设计依据：[fast-embodied-agent-harness.md](../../docs/design/fast-embodied-agent-harness.md)
> 隔离声明：未触碰 `main`、Codex Wave 2B 实验工作树（`exp/slam-multiview-visual-surfaces`）、`feat/slam-midterm-dynamic-track` 或冻结终验集 `M3DGR/Dynamic02.bag`；未推送远端。

---

## 1. 结论总览

三路并行交付（**Stream 1 / 2 / 3**）已零冲突合并，补齐动态隔离判空与 `numpy` 点索引兼容后，**Phase 2 全部硬验收门槛通过**：

| 验收维度 | 实测结果 | 门槛 / 对照 | 结论 |
|---|---|---|---|
| 三路零冲突合并 + 跨流集成 | `3` 路 `ort` 无冲突合并；跨流集成 + 守护 `38/38` PASS | 零导入环、零冲突 | **通过** |
| 全量 `tests/unit`（Python 3.12） | **`1,480` 条：`1,470` pass / `7` skip / `3` 既有缺 `torch` 错 / `0` fail** | 基线 `1,447`（`1,437` pass / `7` skip / `3` 错） | **通过（+33，零新增失败）** |
| 全量 `tests/regression` | **`60` 条：`57` pass / `3` USD skip / `0` fail** | 基线 `57/60` | **通过** |
| `test_architecture_guards.py` | **`5/5` PASS**（全部触达 `.py` `<= 105,000 B`） | `5/5` | **通过** |
| 真实 DeepSeek `10K+5图` 生产流水线 | **`2.571 Hz`**，`12/12` 合法预案，`0` 429，`9/12` 连接复用 | `>= 2.5 Hz`、`429 == 0` | **通过** |
| 本机 `RTX 5070 Ti` `SigLIP B/16` | 完整 `HfSiglipEmbedder` 均值 **`32.93 ms`**（P95 `39.09 ms`），显存 **`998.3 MiB`** | 动态隔离泄漏 `= 0` | **通过（见口径说明）** |

---

## 2. 合并清单与集成修复

| 提交 | 内容 |
|---|---|
| `6d74b5d` | 冻结设计文档 `docs/design/fast-embodied-agent-harness.md`（282 行） |
| `063b2cb` | Phase 0 共享契约：`anchor_contracts.py`、`agent/contracts/fast_harness.py`、`test_fast_harness_contracts.py` |
| `bc2d98a` → `790c866` | **Stream 1**（`feat/agent-fast-harness`）：`JsonDecisionTransport` Keep-Alive 连接池、`AsyncDecisionRunner` 有界多路流水线与旧 epoch socket 取消、`ThreeSegmentContextBuilder`、`LocalFastProbe`、`arbiter` / `dynanav_adapter` / `four_d_embodied_loop` / `sentinel_coordinator` 的 `playbook` 与 `escalate` 接线 |
| `6ed1ed3` → `4c2a389` | **Stream 2**（`feat/semantic-memory-anchors`）：修复 `FourDMemoryBridge` / `HierarchicalMemoryStore` / `TreeGraphRetriever` / `RetrievalIndexView` 动态隔离泄漏；新增 `dynamic_tag_bridge.py`、`anchor_index.py`；扩展 `ObjectEvidenceMeta` 与 OCR 检索加权 |
| `1ec170e` → `b719dbe` | **Stream 3**（`feat/commonsense-tools-and-eval`）：新增 `inspect_signage` / `query_memory_schema` / `ask_human` 工具与预案目录格式化；新增四场景 `DynamicVlnBenchmarkSpec` 与 `DynamicVlnEvalMetrics` 评测器 |
| `a6a3575` | **集成修复 + 跨流测试**：在 `habitat_daemon_ingest.py:231`、`memory_vision.py:889`、`habitat_daemon_causal.py:1870` 补齐 `node is None` / `quarantined_dynamic` 防护；修复 `dynamic_tag_bridge.py:211` 对 Wave 2A `numpy` 数组 `point_indices` 执行 `bool()` 的歧义报错（改为 `len(...) > 0`）；新增 `tests/unit/test_fast_harness_integration.py`（4 项端到端跨流测试） |

---

## 3. 真实接口验证详情

### 3.1 DeepSeek 生产级流水线实测（`JsonDecisionTransport` + `AsyncDecisionRunner(max_in_flight=4)`）

- **配置**：`deepseek_official / deepseek-chat`（非思考模式），`ThreeSegmentContextBuilder` 组装 `10K` 文本（`prefix_a_chars=17,928`、`prefix_b_chars=65`、`delta_chars=366`，**前缀占比 `98.01%`**）+ 4 张缓存 `384×216` 帧 + 1 张滚动新帧（真实 `lobby-walk` JPEG，均值 `10.0 KB/张`），输入包含真实 `LocalFastProbe` 信号与 2A `DynamicTrackTagRecord`。
- **首轮发现并纠正**：初测设 `max_tokens=32` 时，模型输出较长 `reason_code`（如 `"NEAR_DYN_PEDESTRIAN_CROSSING"`）触发截断导致 `malformed_json`；放宽至 **`max_tokens=64`** 后立即恢复 **`12/12`（100%）合法解析**。后续生产提示词宜要求 `reason_code <= 12` 字符以保持极短输出。
- **稳态指标**（1 次冷启预热 + 12 ticks @ `3.0 Hz` 节拍，`max_in_flight=4`）：
  - 冷启预热：`789.2 ms`（`playbook_id=HOLD_WAIT`, `risk=1`）；
  - Keep-Alive 连接复用：`total_requests=13`、`reused_connections=9`（建立 4 条并发连接后，其余 9 次请求 **100% 复用**）；
  - 稳定性与解析：`valid_parse=12/12`、`fallback=0`、`http_429=0`、`http_err=0`、`timeouts=0`；
  - 输出分布：`HOLD_WAIT` × 9、`CONT` × 3（均 `risk=1`）；
  - 吞吐与延迟：**`effective_output_hz = 2.571 Hz`**、`decision_age_p50_ms = 771.98 ms`、`decision_age_p95_ms = 1,000.05 ms`、`max_output_gap_ms = 702.87 ms`、`stale_drop_rate = 0.0`（`latest_completed_frame_seq = 12`）。

### 3.2 本机 `RTX 5070 Ti` `SigLIP B/16` + 隔离桥接实测

- **环境与模型**：`envs/vision-tools` + `$PROJECT_DATA_ROOT/embodied-navigation/models/vision/siglip-base-patch16-224`（`768` 维，加载 `2.218 s`），输入 30 张真实 `lobby-walk` `768×432` JPEG（预热 5 + 计时 25）。
- **实测数字**：
  - 单帧编码（经生产 `HfSiglipEmbedder.embed_images`，含 `AutoProcessor` CPU 预处理与转 list 开销）：min `25.57 ms` / **avg `32.93 ms`** / P50 `33.36 ms` / **P95 `39.09 ms`** / max `39.23 ms`，峰值显存 **`998.3 MiB`**。
  - **口径说明**：此前 Codex 2B 报告的 `8.51 ms`（`249 MiB`）为绕过 `AutoProcessor` 与 Python list 往返的纯张量前向基准；若后续需 `< 15 ms/帧` 在线高频调用，可对 `HfSiglipEmbedder` 增加批量/零拷贝 tensor 快速路径。
  - `DynamicTrackTagger` 实跑（含首次 4 条类别文本编码 + 1 张裁剪图）：`54.76 ms`，识别为 `"a walking person in an office lobby"`（`conf=0.0626`），`quarantined=True`；
  - 动态隔离核验：`HierarchicalMemoryStore.add_or_fuse_object_with_status` 返回 **`"quarantined_dynamic"`**，`AnchorIndex` 自动过滤隔离区旧锚点，**`dynamic_quarantine_leak_count = 0`**；
  - 混合检索（OCR `"会议室B"` + 真实 SigLIP 文本向量）：**`0.257 ms`**，Top-1 精确命中 `static_0`（`directory`, score `1.1413`）。

### 3.3 确定性四场景 `DynamicVlnEvalMetrics` 烟雾结果

`run_dynamic_vln_eval_suite()`（纯 CPU）输出：`layer0_probe_hz=20.0`、`layer1_effective_hz=1.888`、`decision_age_p50_ms=615.0`、`decision_age_p95_ms=748.5`、`max_output_gap_ms=1,020.0`、`stale_drop_rate=0.3333`、`http_429_count=0`、`memory_recall_f1=1.0`、`dynamic_quarantine_leak_count=0`、`vln_sr=1.0`、`vln_spl=0.9969`、`dynamic_collision_count=0`、`playbook_trigger_count=1`。

---

## 4. 全量测试明细与诚实边界

- `PYTHONPATH=src python3 -B -m compileall -q src scripts tests`：exit `0`。
- `PYTHONPATH=src python3 -B -m unittest discover -s tests/unit`（系统 Python 3.12）：`1,480` 条，`1,470` pass / `7` 既有环境 skip / `3` 既有 `test_proprio_joint_ekf.py` 缺 `torch` 导入错 / **`0` 业务断言失败**（`118.8 s`）。
- `PYTHONPATH=src python3 -B -m unittest discover -s tests/regression`：`60` 条，`57` pass / `3` 既有 `FloorSessionRepair` 缺 CPU USD 绑定 skip / **`0` fail**。
- `PYTHONPATH=src python3 -B -m unittest tests/unit/test_architecture_guards.py`：`5/5` pass。

### 诚实局限（Phase 3 前须知）

1. **云端决策年龄物理底线**：公网 Keep-Alive 下 `Layer 1` 单帧年龄仍在 `~0.53–1.00 s`（P50 `772 ms`），最坏盲窗 `~0.70–1.02 s`，物理急停与近距防撞必须始终由本地 `Layer 0` 承担；若需语义层本身压至 `< 250–300 ms`，后续可在 `RTX 5070 Ti` 上部署量化 3B–7B 本地 VLM 替代云端快选。
2. **侧向速度硬件钳位**：`waypoint_mailbox.LOCAL_ACTION_BOUNDS` 当前限制 `|body_lateral_mps| <= 0.05`、`0.1 <= duration_s <= 2.0`，`YIELD_LEFT/RIGHT`（`±0.25 m/s`）在提交底层时会被钳位；Phase 3 Isaac 实走前应确认让行预案是否改为 `yaw + forward`。
3. **SigLIP 零样本置信度与 OCR**：`siglip-base-patch16-224` 在整图而非紧裁剪框上对动态标签余弦值偏低（`0.0626`），实际部署应传紧致 2D 投影框裁剪并配合 2A 运动状态；OCR 当前仅完成协议与 `MockOcrBackend` / `CallableOcrBackend`，真实 OCR 引擎待 Phase 3 前由用户选型。
4. **未覆盖范围**：尚未运行 Habitat Python 3.9 专项集与 PyTorch 2.7 `test_proprio_*` 套件；尚未接入真实 Isaac Sim Go2 动态办公室物理闭环（属 Phase 3）。
