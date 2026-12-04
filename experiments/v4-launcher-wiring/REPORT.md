# V4 定向 Planar BA 主启动器接入与验证报告（Step 1）

本报告总结 Step 1（将 V4 滑窗 + 全局 Planar BA 接入主启动器）在分支 `feat/v4-planar-ba-launcher-wiring`（基于 `exp/live-v4-ba-sliding-window @ aada1f1`，经审计验证的工程代码提交为 `1c3f8101ee0bec7fc39083bf1d3debf152da5ed1`）的工程改动、Codex `gpt-6.2-astra` 审计放行结论与 `@exp-runner` 离线/ROS2 实测复验结果。

所有运行产物均归档于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261205-v4-launcher-wiring/v4_wiring_verify_20261204T200921Z/`（含 `manifest.json`、3 份配置快照、`eval_*` 完整束与 `ros2_node_smoke/`）。

---

## 1. 改动清单与关键设计

相对基线 `aada1f1..1c3f810` 共改动 10 个文件，覆盖启动器接线、后端关停/落盘/降级韧性、文档同步与定向单测：

| 文件 | 核心职责与加固内容 |
|---|---|
| `scripts/run_dynanav_native_exploration.sh` | 默认 `BACKEND_CONFIG` 由 `slam_backend_stabilized.json` 切换至 `configs/localization_mapping/slam_combined_lidar_gravity_ba.json`；保留 `--backend-config` 覆盖（室外斜坡用 `slam_combined_lidar_ba_outdoor.json`）与调用方 `PWD` 相对路径解析；用临时副本预检 `BackendConfig.from_json` 消除 TOCTOU；将后端放进独立 `set -m` 监督子进程并关闭 `9>&-` 独占锁继承；`cleanup()` 提供 90s 优雅退出窗，并通过统一 `reap_pgid_processes`（`os.pidfd_open` + `/proc` 二次校验 + `signal.pidfd_send_signal`）覆盖超时与外部强杀逃逸兜底清扫。 |
| `src/embodied_navigation/localization_mapping/backend/node.py` | 早期注册 `SIGINT`/`SIGTERM`；启动日志打印 `floor_gravity_world_calibration`、`planar_ba*`、`planar_ba_cpp_available` 及无 C++ 降级提示；新增 `begin_shutdown_and_wait()` 关停回调屏障；`finally` 分阶段独立容错执行屏障等待、executor 关闭、逐帧 spool 排空、`finalize()` 与 `save_map()`（即使 `finalize()` 异常仍抢救 `save_map()` 并保留非零退出码与 `backend_status.json`）。 |
| `src/embodied_navigation/localization_mapping/backend/backend.py` | 新增 Planar BA 计数与 C++ 降级状态字段（`planar_ba_attempts`、`planar_ba_committed`、`planar_ba_skipped_no_cpp`、`planar_ba_cpp_available`、`planar_ba_degraded`、`cpp_accel_error` 等）；无 C++ 时提前短路并回退周期性 `gravity_optimize_every` PGO。 |
| `src/embodied_navigation/localization_mapping/backend/map_store.py` | `MapStore.save()` / `load()` 使用目录 fd `fcntl.flock` 加锁、`_validate_existing_manifest()` 防符号链接/损坏清单/错配文件名、临时目录写入带 tag 的 `.npz` 后原子替换 `map.json`，再清理过期旧帧。 |
| `src/embodied_navigation/localization_mapping/backend/accel.py` | 新增 `get_accel_status()` 与 `_LOAD_ERROR`；优先检查 `.so` 缓存并将源码/编译器/Eigen/CDLL/符号绑定异常全部收口为可观察降级，不中断主进程。 |
| `README.md`、`src/embodied_navigation/localization_mapping/README.md`、`src/embodied_navigation/localization_mapping/backend/README.md` | 同步默认后端配置、室内/室外预设切换、`--backend-pose` / `--truth-pose --with-slam-observer`、90s 退出预算与 `MapStore` 原子落盘说明。 |
| `tests/unit/pct_budget_acceptance_fixtures.py`、`tests/unit/test_planar_ba_launcher_wiring.py` | 补齐 3 份后端配置 fixture 与 20 项定向单测（预设严格解析、主启动器默认/覆盖/报错、回调屏障、`finalize()+save_map` 顺序与异常隔离、`MapStore` 原子落盘、C++ 缺失降级、监督子进程信号/PGID/`pidfd`/真实 `flock` 锁隔离与不泄漏）。 |

---

## 2. 静态检查、全量测试与 Codex 终审

- **Codex `gpt-6.2-astra` 终审（`#160`）**：对 `aada1f1..1c3f810` 完成只读复审，确认 **0 个 P0 / P1 阻断项**，签发 `AUDIT_GO`（仅附一条非阻断 P2 提示：`before_cleanup` 子用例仅断言 `done.returncode != 0`，未额外断言 `backend_exit.txt == "137"`）。
- **静态与测试套件（`@exp-runner` `#164` 在 `1c3f810` 实测）**：
  - `PYTHONPATH=src python3 -B -m compileall -q src scripts tests`：通过（exit 0）
  - `git diff --check aada1f1..HEAD`：通过（exit 0）；无新增宿主机绝对路径
  - `PYTHONPATH=src python3 -B -m unittest discover -s tests/unit`：**827 passed in 90.182s**（0 failed, 0 skipped）
  - `PYTHONPATH=src python3 -B -m unittest discover -s tests/regression`：**60 passed in 10.100s**（0 failed, 3 skipped by environment）
  - C++ 加速库状态：`get_accel_lib() is not None`，`get_accel_status() == (True, None)`

---

## 3. ROS2 `node.py` 链路与同输入离线 3 组对照（`@exp-runner` `#164`）

### 3.1 启动器与 ROS2 `node.py` 关闭/落盘实测

- `scripts/run_dynanav_native_exploration.sh --help` 默认 `--backend-config` 为 `configs/localization_mapping/slam_combined_lidar_gravity_ba.json`，并明确标注室外斜坡使用 `configs/localization_mapping/slam_combined_lidar_ba_outdoor.json`。
- ROS2 Jazzy `node.py --help` exit 0；60-KF 真实 spool + `SIGTERM` 冒烟：
  - `node_rc=0`、`drain_wait_s=1.40s`、`sigterm_to_exit_s=0.27s`、`keyframes=60`
  - `planar_ba_runs=3`（`global=2`, `committed=3`, `cpp_available=True`）
  - `floor_gravity_world_calibration_enabled=True`、`gravity_world_calibrated=True`
  - `finalize.wall_s=0.035s`，`map.json`（49,408 B）与 `backend_status.json` 完整落盘。
- 全量 1,916-KF `MapStore.save()` 原子落盘耗时 **`0.559s`**（加 `finalize()` `1.645s`–`2.335s`，总收尾约 `2.2s`–`2.9s`，远低于 45s/90s 关停预算）。

### 3.2 同输入离线 3 组精度与稳定性对照

输入数据：`runs/20261123-stage1-twofloor/stage1_visual_backend_twofloor_20261123T002000Z/map`（1,916 KFs），真值：`capture/truth_scoring_stream.jsonl` + `observer/preflight.json`。

| 配置方案 | 回环 / 错误 | 耗时 (p95) | Online Adopted ATE (Z / Tilt) | Final Init-SE3 ATE (Max / Z / Tilt) | Final Umeyama-SE3 ATE | Layer 2 Peak ATE / Neg Steps | Layer 3 p95 IQR / Max Shift | Planar BA / `finalize` |
|---|---|---:|---|---|---|---|---|---|
| **`slam_combined_lidar_gravity_ba.json`（新默认）** | 61 / 0 | 193.92s (221.9ms) | `0.0212m` (`0.0127m` / `0.33deg`) | **`0.0179m`** (`0.0804m` / `0.0083m` / `0.15deg`) | **`0.0127m`** | `0.0216m` / `0` | `0.0154m` / `0.1507m` | `221/221` (`skipped_no_cpp=0`) / `1.645s` (`34790.38 -> 33861.24`) |
| `slam_backend_stabilized.json`（旧默认） | 82 / 0 | 105.47s | `0.9434m` (`0.9401m` / `1.78deg`) | `0.9511m` (`3.0917m` / `0.9480m` / `1.75deg`) | `0.3298m` | `0.9511m` / `3` | `0.0442m` / `0.7820m` | — |
| `slam_combined_lidar_ba_outdoor.json`（室外预设） | 60 / 0 | 195.41s | `0.0949m` (`0.0936m` / `0.44deg`) | `0.0681m` (`0.1866m` / `0.0663m` / `0.36deg`) | `0.0282m` | — | — | `220/220` / `2.335s` |

---

## 4. 未验证边界与后续建议

- **未验证边界**：Step 1 本轮未拉起完整 Isaac Sim GUI 或在线 RoboGauge + FAST-LIVO2 实机全链路闭环（仅完成了单测/回归、ROS2 `node.py` 关闭落盘冒烟、以及 1,916-KF 同输入离线三组对照）。
- **上机重点关注**：实机两层跑图时重点核对室内平坦地面假设下 `floor_gravity_world_calibration=True` 的起算水平度与斜坡切用 `--backend-config configs/localization_mapping/slam_combined_lidar_ba_outdoor.json` 的表现；确认在线退出阶段 `finalize()` + `save_map()` 在 45s–90s 内无截断落盘。
