# V4 定向 Planar BA 主启动器接入与验证报告（Step 1）

本报告记录 Step 1（将 V4 滑窗 + 全局 Planar BA 接入主启动器）在分支 `feat/v4-planar-ba-launcher-wiring`（基于 `exp/live-v4-ba-sliding-window @ aada1f1`，经审计放行的工程代码提交为 `1c3f8101ee0bec7fc39083bf1d3debf152da5ed1`）的工程改动、Codex `gpt-6.2-astra` 审计发现与修复摘要、`@exp-runner` 离线与 ROS2 实测结果、未验证边界及复现命令。

所有运行产物归档于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261205-v4-launcher-wiring/v4_wiring_verify_20261204T200921Z/`（`manifest.json` 含 3 份配置快照、`eval_*` 完整束与 `ros2_node_smoke/`）。

---

## 1. 改动清单

相对基线 `aada1f1..1c3f810` 共改动 10 个文件：

| 文件 | 核心职责与实现摘要 |
|---|---|
| `scripts/run_dynanav_native_exploration.sh` | 默认 `BACKEND_CONFIG` 由 `slam_backend_stabilized.json` 切至 `configs/localization_mapping/slam_combined_lidar_gravity_ba.json`；保留 `--backend-config` 覆盖（室外斜坡切用 `slam_combined_lidar_ba_outdoor.json`）与调用方 `PWD` 相对路径解析；用临时副本预检 `BackendConfig.from_json` 后冻结写入 `$RUN/configuration/slam_backend_config.json`；以 `set -m` 监督子进程隔离后端 PGID 并关闭 `9>&-` 独占锁继承；`cleanup()` 提供 90s 优雅等待并统一由 `reap_pgid_processes` 执行 `os.pidfd_open` + `/proc` 二次校验强杀。 |
| `src/embodied_navigation/localization_mapping/backend/node.py` | 早期注册 `SIGINT`/`SIGTERM`；启动日志输出 `floor_gravity_world_calibration`、`planar_ba*`、`planar_ba_cpp_available` 及 C++ 不可用警告；新增 `begin_shutdown_and_wait()` 回调屏障；`finally` 按阶段独立容错执行屏障等待、timer/executor 停止、逐帧 spool 排空、`finalize()`、`save_map()` 与 `write_status_file()`（异常不互吞且仍抢救 `save_map()` 并返回非零）。 |
| `src/embodied_navigation/localization_mapping/backend/backend.py` | 新增 Planar BA 计数与降级观测字段（`planar_ba_attempts`、`planar_ba_committed`、`planar_ba_skipped_no_cpp`、`planar_ba_cpp_available`、`planar_ba_degraded`、`cpp_accel_error` 等）；无 C++ 时在拷贝点云前早退并回退周期性 `gravity_optimize_every` PGO。 |
| `src/embodied_navigation/localization_mapping/backend/map_store.py` | `save()` / `load()` 使用目录 fd `fcntl.flock` 加锁；`_validate_existing_manifest()` 拒收符号链接、损坏清单或非法键；先写 `.save_tmp.*` 带 hex tag 的 `.npz`，移入目录并原子替换 `map.json` 后再清理旧引用文件。 |
| `src/embodied_navigation/localization_mapping/backend/accel.py` | 新增 `get_accel_status()` 与 `_LOAD_ERROR`；优先查 `.so` 缓存并将编译器/Eigen/`CDLL`/符号绑定异常全部收口为可观察降级。 |
| `README.md`、`src/embodied_navigation/localization_mapping/README.md`、`src/embodied_navigation/localization_mapping/backend/README.md` | 同步默认配置文件、室内外切换说明、`--backend-pose` / `--truth-pose --with-slam-observer`、90s 退出预算与 `MapStore` 原子落盘契约。 |
| `tests/unit/pct_budget_acceptance_fixtures.py`、`tests/unit/test_planar_ba_launcher_wiring.py` | 补齐 3 份预设 fixture 与 20 项定向单测，覆盖配置解析、主启动器默认/覆盖/报错、回调屏障、异常隔离、`MapStore` 原子性、C++ 缺失降级、监督子进程信号/PGID/`pidfd`/真实 `flock` 锁释放。 |

---

## 2. Codex `gpt-6.2-astra` 审计发现与修复摘要

在多轮只读对抗审计后，`@astra-auditor` 对 `1c3f810` 确认 **0 个 P0 / P1 阻断项**并签发 `AUDIT_GO`（`#160`）。审计期间定位并根治的关键工程问题如下：

1. **启动器配置文件 TOCTOU 与目录误判**：改为先复制到临时副本再调 `BackendConfig.from_json` 校验并冻结移动；校验 `$RUN/map/map.json` 为非空常规文件（拒收同名目录）。
2. **`BackendNode` 关停并发与部分失败吞错**：加 `begin_shutdown_and_wait()` 挡住 `on_odometry` / `poll` 在途并发；将 `finally` 拆分为互不掩盖的阶段，`finalize()` 失败或 spool 单帧被拒/清理失败时仍推进 `save_map()` 且保留非零退出码。
3. **`MapStore` 并发覆写与旧帧残留**：改为目录级 `fcntl.flock` + 严格文件名正则 + hex tag `.npz` 原子发布 `map.json` 后再删旧文件。
4. **`accel.py` 与 `backend.py` 降级边界**：`g++` / `Eigen` / `.so` 权限或符号异常不再抛到调用方，缺 C++ 时自动回退到周期性重力 PGO。
5. **后端进程组隔离与反误杀/不卡锁**：以独立 `set -m` 监督子进程运行后端并显式 `9>&-` 关闭仿真独占锁继承；收割完后端即清空 `backend_child` 并屏蔽 `TERM/INT/HUP`；监督等待循环去掉 `127` 特判以保真 `0`/`42`/`127` 退出码；清扫统一复用 `reap_pgid_processes`（忽略组外 `/proc/<pid>/stat` `PermissionError`，使用 `os.pidfd_open` + `/proc` 二次校验 + `signal.pidfd_send_signal`），并在 `cleanup()` 宽限期后兜底以 `escaped` 模式（`cmdline` 含 `"$RUN/map"` + 叶子节点自底向上）清理外部 `SIGKILL` 逃逸后端。
6. **非阻断 P2 提示（不卡放行）**：`test_planar_ba_launcher_wiring.py` 的 `before_cleanup` 子用例仅断言 `done.returncode != 0`，未额外断言 `run_kill_sup/backend_exit.txt == "137"`。

---

## 3. 全量测试、ROS2 实测与同输入离线 3 组对照（`@exp-runner` `#164`）

### 3.1 静态检查、单测/回归与 ROS2 `node.py` 链路

- `compileall -q src scripts tests`：exit 0；`git diff --check aada1f1..HEAD`：exit 0；无新增宿主机绝对路径。
- `tests/unit`：**827 passed in 90.182s**（0 failed, 0 skipped）；`tests/regression`：**60 passed in 10.100s**（0 failed, 3 skipped by environment）。
- C++ 加速库：`get_accel_lib() is not None`，`get_accel_status() == (True, None)`。
- 启动器与 ROS2 Jazzy `node.py`：
  - `run_dynanav_native_exploration.sh --help` 默认 `--backend-config` 为 `configs/localization_mapping/slam_combined_lidar_gravity_ba.json`；`node.py --help` exit 0。
  - 60-KF 真实 spool + `SIGTERM`：`node_rc=0`、`drain_wait_s=1.40s`、`sigterm_to_exit_s=0.27s`、`keyframes=60`、`planar_ba_runs=3`（`global=2`, `committed=3`, `cpp_available=True`）、`floor_gravity_world_calibration_enabled=True`、`gravity_world_calibrated=True`、`finalize` `wall_s=0.035s`（`clusters_used=264`, `obs_used=4106`, `accepted_steps=6`, `error 1606.98 -> 1584.76`）、`map.json`（49,408 B）与 `backend_status.json` 完整落盘。
  - 全量 1,916-KF `MapStore.save()` 原子落盘 **`0.559s`**（加 `finalize()` `1.645s`–`2.335s`，总收尾约 `2.2s`–`2.9s`，远低于 45s/90s 退出预算）。

### 3.2 同输入离线 3 组精度与演化对照

输入：`runs/20261123-stage1-twofloor/stage1_visual_backend_twofloor_20261123T002000Z/map`（1,916 KFs），真值：`capture/truth_scoring_stream.jsonl` + `observer/preflight.json`。

| 配置方案 | 回环 / 错误 | 耗时 (p95) | Online Adopted ATE (Z / Tilt) | Final Init-SE3 ATE (Max / Z / Tilt) | Final Umeyama-SE3 ATE | Layer 2 Peak ATE / Neg Steps | Layer 3 p95 IQR / Max Shift | Planar BA / `finalize` |
|---|---|---:|---|---|---|---|---|---|
| **`slam_combined_lidar_gravity_ba.json`（新默认）** | 61 / 0 | 193.92s (221.9ms) | `0.0212m` (`0.0127m` / `0.33deg`) | **`0.0179m`** (`0.0804m` / `0.0083m` / `0.15deg`) | **`0.0127m`** | `0.0216m` / `0` | `0.0154m` / `0.1507m` | `221/221` (`skipped_no_cpp=0`) / `1.645s` (`34790.38 -> 33861.24`) |
| `slam_backend_stabilized.json`（旧默认） | 82 / 0 | 105.47s | `0.9434m` (`0.9401m` / `1.78deg`) | `0.9511m` (`3.0917m` / `0.9480m` / `1.75deg`) | `0.3298m` | `0.9511m` / `3` | `0.0442m` / `0.7820m` | `0/0` / — |
| `slam_combined_lidar_ba_outdoor.json`（室外预设） | 60 / 0 | 195.41s | `0.0949m` (`0.0936m` / `0.44deg`) | `0.0681m` (`0.1866m` / `0.0663m` / `0.36deg`) | `0.0282m` | `0.0883m` / `0` | `0.0225m` / `0.4758m` | `220/220` / `2.335s` (`35572.96 -> 35190.19`) |

---

## 4. 未验证边界与复现命令

- **未验证边界**：Step 1 未拉起完整 Isaac Sim GUI 或在线 RoboGauge + FAST-LIVO2 实机全链路闭环；后续实机/服务器联调需重点验证室内起算平面假设与斜坡切换 `--backend-config configs/localization_mapping/slam_combined_lidar_ba_outdoor.json` 时的建图与退出落盘。
- **复现命令**（仓库根执行）：

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src python3 -B -m unittest tests/unit/test_planar_ba_launcher_wiring.py -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression
bash scripts/run_dynanav_native_exploration.sh --help

PYTHONPATH=src python3 -B scripts/eval_slam_backend.py \
  --map-dir "$PROJECT_DATA_ROOT/embodied-navigation/runs/20261123-stage1-twofloor/stage1_visual_backend_twofloor_20261123T002000Z/map" \
  --truth "$PROJECT_DATA_ROOT/embodied-navigation/runs/20261123-stage1-twofloor/stage1_visual_backend_twofloor_20261123T002000Z/capture/truth_scoring_stream.jsonl" \
  --preflight-json "$PROJECT_DATA_ROOT/embodied-navigation/runs/20261123-stage1-twofloor/stage1_visual_backend_twofloor_20261123T002000Z/observer/preflight.json" \
  --config configs/localization_mapping/slam_combined_lidar_gravity_ba.json \
  --output-dir "$PROJECT_DATA_ROOT/embodied-navigation/runs/20261205-v4-launcher-wiring/repro_default"
```
