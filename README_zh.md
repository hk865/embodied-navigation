# 工程入口（中文简版）

> 盘点日期：2026-12-08 · 统一全模块基线 `feat/unified-main-base`（基于 `main @ 16864a6` 合龙 7 大主线模块并含合龙审计修复 `49b0f5b`，待快进 `main`）

完整说明与英文/双语架构总览已合并到根 [README.md](README.md)，本文件保留中文快速导航入口，与 [README.md](README.md) 保持口径一致。

## 从这里开始

| 想了解 | 读这里 |
| --- | --- |
| 项目定位、统一九包架构、端到端数据流、顶层目录与快速启动 | [README.md](README.md) |
| 当前阶段目标、Phase 1–5 里程碑、已入库 vs 待闭环边界 | [docs/plan/ROADMAP.md](docs/plan/ROADMAP.md) |
| 活体待办、2026-12-08 10 臂 EGL 成绩、Arena 摘取队列与分支台账 | [docs/plan/TASKS.md](docs/plan/TASKS.md) |
| 外部顶会标杆（`SuperNav` / `SuperMap` / `CGFM-Nav` / `GLIM`）与内部实测水位 | [docs/plan/BASELINES.md](docs/plan/BASELINES.md) |
| 全分支架构图谱与模块教程（SLAM / Agent / 记忆） | [docs/architecture/README.md](docs/architecture/README.md) · [SLAM 教程](docs/slam-tutorial/README.md) · [Agent 教程](docs/agent-tutorial/README.md) |
| 全部活跃子模块职责与逐文件说明 | [src/embodied_navigation/README.md](src/embodied_navigation/README.md) · [agent](src/embodied_navigation/agent/README.md) · [proprio_observer](src/embodied_navigation/localization_mapping/proprio_observer/README.md) · [visualization](src/embodied_navigation/visualization/README.md) |
| 入口脚本、配置、测试与测试计划 | [scripts/README.md](scripts/README.md) · [configs/README.md](configs/README.md) · [tests/README.md](tests/README.md) · [TEST_PLANS](docs/plan/TEST_PLANS.md) |
| 文档分类索引（权威说明 / ADR / 调研 / 实验历史 / 依赖） | [docs/README.md](docs/README.md) |
| 协作规则、测试与分支验收、数据卷规则 | [AGENTS.md](AGENTS.md) |

## 三条最常用命令

```sh
# 默认自主探索（V4 Planar BA 后端接线 + FAST-LIVO2 前端 + 实测 PCT + 原生 SCAN + RoboGauge）
bash scripts/run_dynanav_native_exploration.sh

# 真值位姿调试模式（跳过 SLAM，仅用于隔离规划问题）
bash scripts/run_dynanav_native_exploration.sh --truth-pose

# CPU 语法、单测与回归（main @ 16864a6 沿用 646/650 + 60 历史记录；统一基线以目标 SHA 现场重跑为准）
PYTHONPATH=src python3 -B -m compileall -q src scripts
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression
```

## 边界

- 唯一主线是 D 路径（Isaac Sim / DynaNav）；Gazebo A 路径已整块退役，不要按旧文档恢复 `start.py` / `launch/` / `control/`。
- 7 大主线模块源码与教程/架构文档均已并入本统一基线，但**“源码入库 + CPU/离线已验”不等于“已完成全部在线 Isaac 物理闭环”**：新启动器壳 Isaac GUI 冒烟、`Dynamic01` 独立外参标定、本体 EKF 在线接线、4D 动态行人/搬移 Isaac 闭环与 OVON `--stop-radius-m 0.9` 仍在收口队列。
- 运行产物写数据卷 `$PROJECT_DATA_ROOT/embodied-navigation/`，不进仓库；数据卷布局见根 [README.md](README.md) 第 5.3 节。
- 仿真、GPU 推理与实机验收不在 CPU 测试内，未验证项必须在汇报中写明。
