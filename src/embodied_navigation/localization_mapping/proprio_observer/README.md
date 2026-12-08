# `proprio_observer` · 四足本体动力学运动观测与联合滤波

> 盘点日期：2026-12-04 · 所在分支栈：`exp/proprio-motion-observer-train` → `exp/proprio-joint-ekf-tight-coupling` · 合规口径：核心推理与滤波层严格纯 CPU（NumPy/SciPy，无顶层 `torch` 导入、无 ROS/Isaac 依赖）；仅训练/仿真采数入口按需加载 PyTorch 与 Isaac Lab。

本包面向 Unitree Go2 具身导航（D 路径 Isaac Sim / DynaNav + RoboGauge MoE-CTS），解决强动态遮挡或激光退化下基于视觉/激光里程计易被行人撕裂的问题：在不用未训练仿真真值作弊的前提下，结合**精确解析腿部正运动学（含球形足端滚动修正）**、**残差/噪声自校准物理观测器**与**6D/9D/12D-OU 多维度卡尔曼滤波**，输出严格对齐采样时刻且协方差校准的速度、短窗相对位移先验与位置/零偏估计。

---

## 1. 当前文件夹结构与逐文件职责

| 文件 | 核心职责 | 关键接口 |
| --- | --- | --- |
| [README.md](README.md) | 本文件：模块定位、三代模型与三类滤波器边界、验证命令。 | — |
| [__init__.py](__init__.py) | 包文档入口。 | 无副作用 |
| [go2_kinematics.py](go2_kinematics.py) | Go2 解析腿部 FK、解析 Jacobian、球形足端滚动修正（NumPy/PyTorch）与纯 GPU `go2hv_torque_torch`；显式校验 `r_foot` 维度防 `B=4` 错广播。 | `go2_leg_fk_velocity_np`、`go2_leg_fk_velocity_torch`、`go2hv_torque_torch` |
| [fk_ekf_observer.py](fk_ekf_observer.py) | V3 物理主导可微 FK-EKF 观测器：`PHYS_DIM=78`（零 `foot_contact`）+ 2 层因果 GRU + float64 Cholesky 3×3 信息滤波，支持 `step_one` 单步实时推理与 `fk_ekf_loss`（Beta-NLL + 逐腿/ZUPT 辅助损失）。 | `build_fk_ekf_observer`、`build_phys_features_torch`、`fk_ekf_loss` |
| [joint_ekf.py](joint_ekf.py) | **纯 NumPy/SciPy 联合滤波器核心（无顶层 `torch`）**：`JointPvEkf6D`（6D `[p_w, v_w]` 解析 $P_{pv}$）、`TightCoupledEkf9D`（9D `[p_w, v_w, b_a]` + 连续零偏随机游走 5 组交叉噪声块 $Q_b$）、`ColoredSlipEkf12D`（12D `[p_w, v_w, b_a, s_b]` OU 有色接触滑移）。 | `JointPvEkf6D`、`TightCoupledEkf9D`、`ColoredSlipEkf12D`、`fuse_leg_and_zupt_world` |
| [joint_ekf_eval.py](joint_ekf_eval.py) | 跨模型长轨迹（ATE/1s-RPE/drift%/NEES）、`0.1 s` 短窗 `dp_nees`、独立留出集 Bartlett 自相关校准与公平 `10 Hz LiDAR + 2.0 s 盲区` 对比套件（真正松耦合 vs 共享位置 6D vs 9D vs 12D-OU）。 | `extract_v3_raw_outputs_torch`、`evaluate_joint_ekf_suite`、`evaluate_lidar_blackout_suite` |
| [trajectory_eval.py](trajectory_eval.py) | 梯形积分位置评估（严格 $T^2/4$ 端点方差权重 + 支持全 `cov_mat` 非对角旋转）、Bartlett 相关时间估计与 3D NEES 统计。 | `evaluate_trajectory_metrics`、`estimate_error_corr_time` |
| [b6_bridge.py](b6_bridge.py) | 将 `ProprioMotionPrior` 转接为 B6 动态前端所需 `Se3Trajectory` 与卡尔曼马氏门控权重。 | `prior_to_se3_step`、`mahalanobis_gate_weight`、`adapt_imm_or_lidar_prior` |
| [surrogate.py](surrogate.py) | 纯 CPU 确定性带噪真值动力学代理（显式隔离 `surrogate` 标签，仅作 B6 对照验证）。 | `SurrogateNoiseConfig`、`generate_calibrated_motion_priors` |
| [contract.py](contract.py) / [run_io.py](run_io.py) / [batch_policy.py](batch_policy.py) | V1/V2/V3 共用样本/窗口契约、离线读写与冻结 `BatchMoeCtsPolicy` 批量推理器。 | `ProprioMotionPrior`、`BatchMoeCtsPolicy` |
| [model.py](model.py) / [dataset.py](dataset.py) / [training.py](training.py) | V1 异方差 TCN 基线（保留用于跨代对照与历史单测）。 | `build_proprio_observer` |
| [v2_observer.py](v2_observer.py) / [v2_training.py](v2_training.py) | V2 两级解耦因果 Transformer 本体观测器（保留用于 53 条离线验证对照）。 | `build_v2_observer` |

---

## 2. 验证入口与环境边界

- **CPU 纯 NumPy/SciPy/PyTorch 单元测试（仓库根，共 29 条全绿）**：
  ```bash
  PYTHONPATH=src python3 -B -m compileall -q src scripts tests
  PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p "test_proprio*.py" -v
  ```
- **Isaac Lab 真机级对比评测（需 Linux + Isaac Lab）**：
  - 在线训练：`scripts/train_proprio_rl_online.py`（4096 并行 RL 环境 + `+0..3.5 kg` 物理读回校验的质量随机化 + 4 子步世界系比力预积分）。
  - 6D/9D/12D-OU 与盲区对比：`scripts/compare_joint_ekf_approaches.py`。
- **边界**：当前尚未合入在线 C++/ROS 2 `FAST-LIVO2` 前端或真实硬件真机测试，所有结论限定在 Isaac Lab 200 Hz 物理仿真与离线数据集对照口径内。
