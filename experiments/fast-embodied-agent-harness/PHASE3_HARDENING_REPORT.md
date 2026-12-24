# Phase 3 生产加固与三环境验证报告 · 快速响应具身导航 Harness

> 日期：2026-12-24｜分支：`feat/fast-embodied-agent-harness`（起点 `70b014d`）
> 前序报告：[PHASE2_REPORT.md](PHASE2_REPORT.md)
> 隔离声明：未触碰 `main`、Wave 2A–2D / Wave 3 SLAM 工作树或冻结终验集 `M3DGR/Dynamic02.bag`；未推送远端。

---

## 1. 结论总览

针对 Phase 2 暴露的 3 项工程问题完成定向加固，并补齐 Habitat Python 3.9 与 PyTorch 2.7 跨三环境验收：

| 加固项 | 改动位置 | 验证结果 |
|---|---|---|
| `YIELD_LEFT / YIELD_RIGHT` 侧向钳位 | `agent/contracts/fast_harness.py` | 由 `±0.25 m/s` 改为合法的转向+侧移弧线（`forward=0.20, lateral=±0.05, yaw_rate=±0.15, duration_s=1.0`）；全部 9 条默认预案均通过 `LOCAL_ACTION_BOUNDS` 断言 |
| 快选输出截断防护 | `agent/runtime/context_bundle.py`、`sentinel_transport.py` | 提示词模板收紧为 `reason_code:"<ASCII<=12>"`；新增 `FAST_SELECTOR_MIN_MAX_TOKENS = 64` 与 `FastSentinelClient.evaluate_fast_selector`，低 `max_tokens=32` 配置自动提升至 `64` |
| `HfSiglipEmbedder` 设备端张量快路径 | `perception/vision_tool_server.py` | 从 `image_processor` 读取 `SizeDict/size`、`resample`（bicubic/bilinear）、`mean/std`、`rescale_factor` 缓存于设备端；单帧均值 **`33.24 ms → 3.33 ms`（提速 `9.98×`）**，逐帧余弦相似度 **`0.999745`**，零告警 |
| 2D 紧裁剪投影辅助 | `semantic_mapping/dynamic_tag_bridge.py` | 新增 `project_track_bbox_xyxy`、`crop_track_roi`、`make_projected_crop_extractor`（兼容 `PIL.Image` 与 `ndarray`，拒收相机后方与过小框） |

---

## 2. 本机 GPU `SigLIP B/16` 快路径实测

- **模型与输入**：`$PROJECT_DATA_ROOT/embodied-navigation/models/vision/siglip-base-patch16-224`（CUDA，bfloat16 autocast）；`$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-isaac-walk/20261217-moving/input/lobby-walk/images` 30 张 `768×432` JPEG（预热 5 + 计时 25）。
- **读取参数**：`size=(224, 224)`、`interp=bicubic`（匹配 `resample=3`）、`rescale_factor=1/255`。

| 路径 | 均值 | P50 | P95 | Min / Max | 峰值显存 | 逐帧余弦（相对原路径） |
|---|---:|---:|---:|---:|---:|---:|
| 原 `AutoProcessor` | `33.24 ms` | `32.90 ms` | `39.35 ms` | `26.97 / 41.40 ms` | `998.3 MiB` | 基线 (`1.000000`) |
| 新 `embed_images_array`（初测带不可写告警） | `3.44 ms` | `3.39 ms` | `3.77 ms` | `3.25 / 4.16 ms` | `998.3 MiB` | min `0.999601` / avg **`0.999745`** / max `0.999864` |
| 新 `embed_images`（列表） | `3.38 ms` | `3.31 ms` | `3.64 ms` | `3.26 / 3.65 ms` | `998.3 MiB` | 与 array 同源 |
| 修复不可写拷贝后 `-W error::UserWarning` | **`3.33 ms`** | **`3.27 ms`** | **`3.60 ms`** | — | `998.3 MiB` | 零告警 |

### 诚实说明

- **裁剪置信度实测**：在未绑定真行人投影框的 `lobby-walk` 第 10 帧上，人工固定中心框（`0.30..0.70, 0.15..0.90`）相对整图的 `DynamicTrackTagger` 最高余弦为 `0.0556` vs `0.0618`（均命中 `"a walking person in an office lobby"`）。因此**随机中心裁剪并不自动提置信度**，在线部署应配合 2A 实测 AABB 经 `make_projected_crop_extractor` 精准裁剪。
- **未改动默认 `build_request_body`**：为兼容既有 `test_embodied_audit_fixes.py` 断言，仅在新增 `evaluate_fast_selector` 快选路径强制 `max_tokens >= 64`。

---

## 3. 三环境全量测试矩阵

| 环境 | 命令 | 结果 |
|---|---|---|
| 系统 Python 3.12 | `PYTHONPATH=src python3 -B -m compileall -q src scripts tests` | exit `0` |
| 系统 Python 3.12 | `unittest tests/unit/test_architecture_guards.py` + 5 个 Harness 套件 | **`41/41` PASS**（含 `5/5` 架构守护） |
| 系统 Python 3.12 | `unittest discover -s tests/unit` | **`1,483` 条：`1,473` pass / `7` skip / `3` 既有缺 `torch` 错 / `0` fail**（`121.5 s`） |
| 系统 Python 3.12 | `unittest discover -s tests/regression` | **`60` 条：`57` pass / `3` USD skip / `0` fail** |
| Habitat Python 3.9 | `compileall -q src scripts` + 5 个 Harness 套件 | exit `0`；**`36/36` PASS**（零 Py3.9 typing 兼容问题） |
| PyTorch 2.7 (`envs/vision-tools`) | `unittest tests/unit/test_proprio_*.py` | **`29` 条：`28` pass / `1` skip / `0` fail** |

- 触达源码文件最大为 `sentinel_transport.py`（`57,618 B`），远低于 `105,000 B` 上限。
- 剩余未覆盖：真实 Isaac Sim Go2 动态办公室物理闭环与真实 OCR 引擎选型（待后续阶段开展）。
