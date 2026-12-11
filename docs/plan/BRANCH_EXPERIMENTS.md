# 全分支新增特性与动态/记忆专项实验设计（2026-12-03）

## 2026-12-11 已执行的两轮对照

收据根为 `$PROJECT_DATA_ROOT/embodied-navigation/runs/`。读取每轮的 `pipeline_*_done.json` 核对提交和退出码，再查 `ablation_scorecard.md` 与 `arms/*/summary.json`。

| 批次目录 | 提交与条件 | 实测与解释 |
| --- | --- | --- |
| `20261211-post-4wave-soft32/` | `536b12d`，6 臂、`workers=32 / scenes=4 / --max-llm-concurrency 24`、软门；`surround4` + `privileged_navmesh_follower`，`comparable_to_unprivileged_leaderboard=false` | 相对 12-10（`24 workers / 3 scenes`），各对应臂观测到 GOAT 每轮工具耗时下降 **44.4%–70.0%**，出现 23 次确认令牌丢失与 210 个超时空轮。 |
| `20261211-advisory-no-gate-4arm/` | `2e44f0b`，4 臂、`workers=32 / scenes=4 / --max-llm-concurrency 24`、纯提醒无门禁；`surround4` + `privileged_navmesh_follower`，`comparable_to_unprivileged_leaderboard=false` | `129/129` 次结束放行，**486 份工具回执送达 559 条提醒**，观测 18 个空轮，传输终止与崩溃均为零。两轮同时改变代码、结束策略、实验臂组成及外部负载条件，重构独立净贡献待同配置对照。 |

分半径成绩、同臂成本与开发子集限制见[实测台账](BASELINES.md)。以下保留 12-03 的实验设计与排期；**2026-12-11 口径注**：Wave 2（`74884cc`）已将记忆入口统一为 `memory_ir/` 并退役 `eval_static_task_suite.py` / `run_habitat_memory_eval.py`，`2e44f0b` 已彻底移除 `soft_confirmation.py` / `stop_pipeline/` / `verifier_surface_checks.py` / `runner_credentials.py`。在现行 `habitat_official_episodes.py` 中，布尔参数 `--pre-stop-sensor-gate` 固定置为 `pre_stop_sensor_gate = False`。模式参数 `--stop-gate-mode` 则由 `normalize_stop_gate_mode` 统一归一为 `"advisory"`，`ObjectNavFinishVerifier` 即 `AdvisoryFinishHook` 兼容别名，恒返回 `allowed=True`。当前后续实验优先切回 Wave 3 拆分 `FactorGraph` 后的 12-04/05 真实 bag 同输入 SLAM 回归与通用 2.5D/房间拓扑空间理解。

> 本文档与 [活跃分支测试计划 TEST_PLANS](TEST_PLANS.md)（聚焦 Phase 4 `D1/D2/D3` SLAM 后端稳健化基线）**互补**：专门针对当时 16 条活跃分支的新增特性设计受控验证与消融实验，重点突出**动态环境感知-记忆-流式仲裁闭环（E-DYN-1 至 E-DYN-5）**、**跨代记忆与 3D/4D 表征消融（E-MEM-1 至 E-MEM-4）**、**Habitat B1 分层评测矩阵（E-B1）**与 **V4 SLAM 滑窗联合 BA 验证（E-SLAM-V4）**。
>
> 合规红线：严禁使用环境变量做功能开关；严禁在正式探索或闭环停前门控中使用仿真真值；所有运行产物落盘至 `$PROJECT_DATA_ROOT/embodied-navigation/runs/<批次>/<run-id>/` 并附 `manifest.json`。

---

## 1. 三层验证梯度总览

| 层级 | 算力与环境要求 | 核心职责 | 典型耗时与准出要求 |
|---|---|---|---|
| **Tier-1（CPU 离线确定性 Smoke & 单测）** | 纯 CPU（Python 3.12 + numpy/scipy），零 GPU/VLM/Isaac | 验证因果时间戳单调性、零未来泄漏、状态机仲裁、回环平移剥离与离线数学门控 | 秒级–分钟级；所有纯 CPU `--smoke` 门槛 `100%` 通过且单测/回归零新增失败 |
| **Tier-2（冻结数据包 / 基准回放与 PyTorch/GPU 消融）** | 单卡 GPU（VRAM <= 16 GB，PyTorch）+ VLM / `:8114`（SAM3 + SigLIP） | 在冻结真实包（`D1/D2/D3`、`R3LIVE`、`M3DGR`）、合成训练集 Smoke 与分层 Habitat Episodes 上跑同输入严格消融 | 小时级；必须使用离线固化的分层均匀子集 JSON 与固定配置 overlay |
| **Tier-3（Isaac Sim / Isaac Lab / 真机物理闭环全链路）** | Linux + Isaac Sim / Isaac Lab (`pxr` / `isaaclab`) + ROS 2 | 验证多地形采数、实时动态行人穿越、抢占取消与滑窗 BA 联机闭环 | 端到端闭环；核验零碰撞、抢占延迟、轨迹 ATE 与任务成功率 |

---

## 2. 动态特性专项实验组（E-DYN-1 至 E-DYN-5）

### 2.1 实验总表

| 实验包 | 目标分支 | 核心验证假设与新增特性 | 控制变量 / 基线对比组 | 核心验收指标与门限 |
|---|---|---|---|---|
| **E-DYN-1** | `B6`: `exp/slam-dynamic-and-generalize` | 逐点静态-动态分离 + LiDAR KF-IMM + 切向光度更新器在不误删静物的前提下大幅压低横穿误差与鬼影 | `static_only` vs `lidar_kf_imm` vs `lidar_kf_imm_tangential_photo` | `static_32beam_false_clear_rate == 0.0`, `static_32beam_gt_voxel_overlap_count == 0`, `crossing F1 >= 0.70`, `ghost_residual_rate < 0.35`, `track_coverage >= 0.80`, 横向 RMSE 严小于 `lidar_kf_imm` |
| **E-DYN-2** | `exp/proprio-motion-observer-train` → `exp/proprio-joint-ekf-tight-coupling` + `B6` | ① **离线纯 CPU 代理验证**（`surrogate.py` + `b6_bridge.py`）；② **V3 4096-RL FK-EKF 在线训练**（`train_proprio_rl_online.py`）与 **6D/9D/12D-OU + 公平 LiDAR 盲区对比**（`compare_joint_ekf_approaches.py`） | **纯 CPU 代理三组**：`truth_pose` vs `calibrated_wheel_gps` vs `uncalibrated_slip_spike`；**V3 + 联合滤波对比**：`baseline_3d` vs `joint_6d` vs `tight_9d` vs `tight_12d_ou`；**盲区四组**：`true_loose_6d_odom` vs `shared_pos_6d` vs `tight_9d_res` vs `tight_12d_ou` | ① 代理：`calibrated_wheel_gps` `delta_nees` ∈ `[4.5,7.5]`、`crossing F1 >= 0.65`；② V3+EKF：`mass_dr_verified=True`、`tight_12d_ou` 零 `r_scale` 长轨/盲区 `pos_nees` ∈ `[1.2, 3.5]` (`cov_95 >= 0.93`)、`0.1 s` 短窗 `dp_rmse < 0.010 m` |
| **E-DYN-3** | `B7`: `feat/4d-object-seg-tracking` | 回环背景平移剥离 + 延迟视觉消歧 + 3D Ray-AABB 自由射线清零 + 保持集约束铰接/刚体运动学拟合 | 无平移剥离朴素跟踪 vs 完整因果 `FourDObjectTracker`；`static` / `rigid` vs `articulated` | `causal_false_moves == 0`, `stale_revisit_relative_reduction >= 0.25`, `causal_false_deletion_rate == 0.0`, `zero_future_leak_before_learned_ns`, 开关门/抽屉 held-out RMSE 严低于刚体与静态基线 |
| **E-DYN-4** | `B8`: `feat/4d-memory-and-embodied-loop` | 4D 记忆经 `FourDMemoryBridge`（`SceneDeltaStream`）驱动 `LoopClearanceGate` 与 `EventDrivenTaskArbiter` 反手抢占与停前四重校验 | 纯 `B2`（无 4D 记忆桥）vs 完整 `B8`（`FourDEmbodiedLoop`） | `static_false_cancels == 0`, `not_visible_false_deltas == 0`, `rerouted_instance_id == true_instance_id`, `loop_gate_decision == "cancel"`, `all_stops_verified`, `invalid_stops_rejected` |
| **E-DYN-5** | `B2`: `feat/agent-streaming-monitor`（已包含祖先 `feat/agent-preemptable-active-slam`） | 1-slot SSE 断连、PCT 20 ms 快停、`yaw` `gyro_z` 转向阻尼防过冲、`action_epoch` 抢占与 `arbiter` `brake/idle` 误停抑制 | 轮询阻塞式执行 vs 流式中断 + 哨兵看门狗（`max_fork_in_flight_s=1.5`） | 过时帧抢占拒绝率 `100%`、PCT 取消延迟、巡航零 LLM 直通率（`nominal_corridor`）、运行期 `terminal STOP == 0` |

### 2.2 动态实验核心执行细节

#### E-DYN-1（`B6` 动态 LiDAR 过滤与切向光度更新）
- **Tier-1 离线 Smoke 命令**（在 `exp/slam-dynamic-and-generalize` 分支或其独立工作树执行）：
  `PYTHONPATH=src python3 -B scripts/eval_dynamic_slam_ablation.py --smoke --duration-s 3.0`
- **专项门禁细节**：
  1. **静态零误擦红线**：32 线稀疏扫掠场景 `static_32beam_false_clear_rate == 0.0` 且 `static_32beam_gt_voxel_overlap_count == 0`（严禁把静物稀疏射线误当作动态体清除）。
  2. **切向光度四门控验证**：迎头径向误差限制 `headon radial_rmse_m <= imm + 0.015`，而纯横向穿越 `transverse_rmse_m` 与 `common_transverse_rmse_m` 必须显著优于纯 `lidar_kf_imm`；弱纹理区与遮挡区必须被正确拒收（`weak_texture reject_rate >= 0.90`、`occluded reject_rate >= 0.80`）。
- **Tier-2 实包迁移**：在 `M3DGR` 动态行人序列与自采动态走廊数据包上按同样三组对比重跑，汇报静态底图建图 ATE、动态鬼影率与计算帧耗时。

#### E-DYN-2（本体运动观测器训练与动力学先验桥）
- **Tier-1 纯 CPU 带噪真值代理闭环（无需 PyTorch/CUDA/Isaac，立即可跑）**：
  - `PYTHONPATH=src python3 -B scripts/eval_dynamic_with_surrogate_motion.py --smoke --duration-s 3.0`（在 `exp/proprio-motion-observer-train` 工作树执行；所有输出先验均显式隔离标记 `regime="surrogate_nominal_noisy_truth"` / `"surrogate_slip_noisy_truth"`，严禁混淆为真实学习模型或正式在线真值定位源）。
  - 在同一 32 线 LiDAR + 30 Hz Camera 物理传感器流下，同输入对比 `truth_pose`（无噪上界）、`calibrated_wheel_gps`（`0.20 s` 锚点 + `1.0–1.5 s` `3.0x` 打滑协方差准确匹配）与 `uncalibrated_slip_spike`（同打滑但协方差失配，验证 NEES 检出与 `mahalanobis_gate_weight` 骤降）。
- **Tier-2 训练 Smoke（需 PyTorch 与已有 `--dataset-dir`，无 Isaac 依赖）**：
  - `PYTHONPATH=src python3 -B scripts/train_proprio_observer.py --dataset-dir <SMOKE_DS> --output-dir <OUT> --config configs/localization_mapping/proprio_observer_train.json --init-mode from_scratch --device cpu --smoke`（最多 3 个 epoch、每轮 8 个 batch 验证损失下降与 `val_nll` 输出；传 `--device cpu` 避开无 CUDA 环境报错）。
- **Tier-3 Isaac Sim/Lab 采数、在线训练与 6D/9D/12D-OU 对比（需 Isaac Lab）**：
  - V3 4096 并行 RL 在线训练（100 轮 `24.58M` 帧，含物理读回校验的质量随机化 `+0..3.5 kg`、4 子步世界系比力预积分）：`PYTHONPATH=src <ISAACLAB_SH> -p scripts/train_proprio_rl_online.py --output-dir <OUT>`。
  - 6D/9D/12D-OU 与公平 `10 Hz LiDAR + 2.0 s 盲区` 对照：`PYTHONPATH=src <ISAACLAB_SH> -p scripts/compare_joint_ekf_approaches.py --checkpoint <BEST_V3_PT> --offline-dataset <V2_DS> --run-online-eval --output-dir <OUT>`，对比真松耦合（0.1 s 增量窗不回流前端）、共享位置 6D、9D 紧耦合与 12D-OU，要求 `mass_dr_verified=True` 且无未验证越层回流。

#### E-DYN-3（`B7` 因果 4D 实例追踪）
- **Tier-1 离线 Smoke 命令**（在 `feat/4d-object-seg-tracking` 分支执行）：
  `PYTHONPATH=src python3 -B scripts/eval_4d_object_tracking.py --smoke`
- **五场景消融验证设计**：
  1. `loop_shift_15cm`：验证 15 cm 闭环整体跳变下，`estimate_background_shift` 能完全剥离回环漂移（`causal_false_moves == 0` vs `unstripped_false_moves > 0`）。
  2. `moved_and_occluded`：验证 3D Ray-AABB 自由清除条件与遮挡窗口，遮挡时仅置 `not_visible` / `occluded_predicted`（`causal_false_deletion_rate == 0.0`），真正移走空置后实现 `stale_revisit_relative_reduction >= 0.25`。
  3. `stopped_pedestrian_and_occlusion`：行人短暂停步并被临时遮挡时，验证既不发生假删除，也不因静止期误切动态状态导致轨迹断裂。
  4. `crossing_ambiguity_swap`：同标签 `< 1.15 m` 交错时先标记 `pending_ambiguity`，待后续外观确认再执行 `submit_delayed_disambiguation`（`cos >= 0.50` 且边际 `>= 0.20`），保证 `zero_future_leak_before_learned_ns`、降低 `causal_total_id_switches` 并提升 `causal_mean_idf1`。
  5. `articulated_door_vs_static`：包含转动门（`revolute`）与平移抽屉（`prismatic`）对照静态干扰物，核验在 `min_articulation_samples >= 5` 且保持集改善 `>= 20%` 时升级铰接模型，静态噪声物体被 held-out RMSE 门挡回 `static`/`rigid`。

#### E-DYN-4 & E-DYN-5（`B8` 4D 记忆-流式仲裁闭环 + `B2`/`APAS` 抢占控制）
- **Tier-1 离线 Smoke 命令**（在 `feat/4d-memory-and-embodied-loop` 分支执行）：
  `PYTHONPATH=src python3 -B scripts/eval_4d_embodied_loop.py --smoke`
- **五场景闭环验证设计**：
  1. `static_multifloor_and_28cm_loop`：多层静物加 28 cm 闭环跳变，要求 `static_false_cancels == 0` 与 `not_visible_false_deltas == 0`。
  2. `dynamic_pedestrian_preempt_cancel_resume`：行人迎面/横穿挡路时触发 `preempt` 备选绕行或可恢复 `cancel(run_continues=True, 非 terminal_stop)`，行人离开后能 `resume` 原任务。
  3. `furniture_moved_and_pre_stop`：家具被搬移且旧位空置时，触发 `stale_delta_emitted` 打断前往旧坐标的动作，且旧址误停请求被 `validate_stop_with_4d_memory` 全数拦下（`invalid_stops_rejected`）。
  4. `crossing_ambiguity_and_swap`：确认 `zero_future_leak` 因果边界并在消歧后重路由至 `rerouted_instance_id == true_instance_id`。
  5. `loop_clearance_crisis`：回环修正后新航点净空不足且备选仍被动态占满时，触发 `loop_gate_decision == "cancel"`。
- **Tier-3 Isaac Sim 联机动态对比**：在同一 Isaac 多层室内动态行人场景下，固定底层规划器，对比 **M1（纯 `B2` 仅局部避障 + 哨兵）** 与 **M2（`B8`: `B4+B7` 记忆流驱动 `B2` 仲裁）** 在目标中途被搬移/双同类物体交换场景下的绕行耗时、多余重访次数与假阳性 `cancel` 率。

---

## 3. 记忆系统与 3D/4D 表征消融矩阵（E-MEM-1 至 E-MEM-4）

> 核心目标：把**记忆当作可独立消融的第一类实验对象**，定量回答两个问题：① 每代记忆增量带来的召回/误停收益是否显著高于计算开销；② 将环视感知、前沿检索与 B3/B4 合入当前仅使用 Phase 5 Base 记忆的 **B1** 后，真实提升了多少比例？

| 实验包 | 分支与入口命令 | 单变量消融设计 | 必报指标与晋升条件 |
|---|---|---|---|
| **E-MEM-1** (`B3` Mesh 遮挡门控) | `feat/memory-hybrid-store-build`: `PYTHONPATH=src python3 -B scripts/eval_mesh_occlusion_rerank.py --smoke --top-k 20`（全量加 `--dataset ... --output ...`） | 仅体素/2D 投影候选 vs 启用 `_AnchorBVH` + 平面片 + `DetailPointResidual(0.06m)` 遮挡门控 | ADR-0005 全量门禁：`vis_top1 >= +5 pp`、`occ_false_keep` 降 `>= 25%`、**`visible_false_kill_delta_pp <= +2.0 pp`**、`p95 <= 50 ms`（全量评测样本门槛 `>= 3 scenes / >= 120 pairs`） |
| **E-MEM-2** (`B4` 树图检索 & **B1 累积融合消融**) | `feat/memory-tree-graph-retrieval`: `PYTHONPATH=src python3 -B scripts/eval_memory_tree_graph.py --smoke`；跨分支将改造逐项叠加入 B1 做对照 | **① 检索器内消融**：全局暴力检索 vs 5 层多父树剪枝 + `0.75m` 子图体素 + 4 边图扩散 + 7 维无坐标重排；**② B1 累积四阶升级（需合入联调后测）**：`S0: B1-Base(仅前视SAM3)` → `S1: S0 + 环视SAM3记忆入库`（纯多视角增益）→ `S2: S1 + SigLIP前沿打分`（纯探索启发增益）→ `S3: S2 + B3 Mesh遮挡 + B4 TreeGraph检索`（纯记忆后端增益） | ① 闭环 `recompute_count == 0`；② 每阶相对前一阶在跨视点回访、重游及遮挡干扰 Episode 上的 `SR`/`SPL` 净增量与 `no_matching_target_in_memory` 降幅 |
| **E-MEM-3** (`B5` 离线真值级资产重建) | `exp/recon-3d-mesh-assets`: `PYTHONPATH=src python3 -B scripts/run_offline_recon_assets.py --smoke`（全量必传 `--ledger-json <LEDGER> --output-dir <OUT>`，可选 `--hybrid-store-dir`, `--export-pbr`, `--export-colmap`, `--twodgs-backend {2dgs,pgsr}`） | 直接切片点云 vs `CausalMemoryLedger` 因果前缀重放；无自由空间惩罚 vs 锁重力 `7-DoF` + `FreeSpaceRay` 铰链惩罚对齐 | `Voxel IoU`、`Chamfer`、`F-score(tau=0.05m)`、`final_intrusion_rate`、显存红线（Hunyuan3D `<= 14 GB` / 2DGS `<= 16 GB`） |
| **E-MEM-4** (`SKG` 结构场景图) | `feat/semantic-keyframe-graph`: `scripts/build_semantic_scene_graph.py` + `tests/unit` 全量场景图单测 | 无 LOS 欧氏距离聚类 vs 36 扇区 `_edge_free_space_ok` 隔墙门控 + 斜坡 NMS（`sep=1.8m`）+ 两阶段原子同步 | 平行走廊错合并数 `== 0`、门洞保留与跨层 `FloorNode` 误切数、回环后旧 `revision` 原子回滚 |

---

## 4. B1 Habitat 分层消融与 V4 SLAM 联合 BA 验证（E-B1 & E-SLAM-V4）

### 4.1 `E-B1`：Habitat 三榜公平分层 2x2 消融（`feat/agent-habitat-benchmarks`）
1. **分母与离线分层抽样纪律（硬规定）**：禁止在挑过的小样本上宣称全榜收益；`load_official_episodes` 按文件顺序 FIFO 截断（`--seed` 仅控 pathfinder/episode 运行随机种子，不负责数据抽样）。因此必须**先用独立离线分层脚本按场景/目标类别均匀抽取固定子集 `.json.gz`**（如 `ObjectNav v2` 50+、`HM3D-OVON` 50+、`GOAT` 20+ 多子任务序列）后传入 `--episodes`，每组均以 `manifest.json` 校验 `episode_sha256`、`run_config_sha256` 与 `__dupN` 去重路径，并通过 `replay_run_directory` 自动剔除 `stale`/`corrupt`。
2. **2 x 2 首停传感器门控消融矩阵（全部开启 `--stop-advances-subtask`）**：
   - **关键源码机制**：`ObjectNavFinishVerifier` 仅在 `--stop-advances-subtask` 为真时才依据 `--pre-stop-sensor-gate` 开关决定放行还是执行纯传感器停前拦截（当 `--stop-advances-subtask` 关闭时，全部停前传感器与记忆门控对所有组无条件执行）。因此对比 `--pre-stop-sensor-gate` 净收益时，**4 组必须统一传入 `--stop-advances-subtask`**：

| 实验组 | 固定 `--stop-advances-subtask` | `--pre-stop-sensor-gate` | `--approach-profile` | 专项观测假设 |
|---|---|---|---|---|
| **G00** | 开启 | 关闭 | `strict_viewpoint` | 基线对照：首次 STOP 直接推进并记录真实误停占比（镜子/电视/远距误停） |
| **G10** | 开启 | 开启（`--max-pre-stop-rejects 2`） | `strict_viewpoint` | 隔离 `--pre-stop-sensor-gate` 对假阳性 STOP 的拦截净收益，统计 `confusable_class_override`、`target_surface_too_far` 与 `pre_stop_bypassed_after_limit` |
| **G01** | 开启 | 关闭 | `stretch_viewpoint` | 隔离贴近视点策略（`Follower radius=0.08m`, `standoff 0.15/0.25m`）在无传感器拦停时的 `SR`/`SPL` 与卡墙风险 |
| **G11** | 开启 | 开启（`--max-pre-stop-rejects 2`） | `stretch_viewpoint` | **首停+贴近完整组合**：测得传感器门控 + 贴近策略联合后的真实 `SR`/`SPL`/`SoftSPL`、`first_stop_*` 一次停准率及平均工具步数 |

- **非首停全量门控基线 + GOAT 跨子任务记忆消融**：
  - 若运行关闭 `--stop-advances-subtask` 的传统严格多轮停前门控（默认全门控常开），单独对比 `strict_viewpoint` vs `stretch_viewpoint`。
  - 在 `GOAT` 顺序多子任务中，统一固定 `--stop-advances-subtask --pre-stop-sensor-gate` 后，对比默认保留跨子任务记忆（`memory_carryover=True`）vs **`--reset-occupancy-per-subtask --no-memory-carryover`**（注意：仅传 `--reset-occupancy-per-subtask` 只清 `occ_grid`，不会清空 `HierarchicalMemoryStore`/`GlobalRegionMemory`，必须加 `--no-memory-carryover` 才是真正无记忆重探）。

### 4.2 `E-SLAM-V4`：重力标定、朝向平面 BA 与在线滑窗矩阵
> 详细 `D1/D2/D3` 数据集、评测命令及 Phase 4 后端 `B0–B3` 分解见 [TEST_PLANS.md](TEST_PLANS.md)。本节补充 V4 三支链逐级增量验收：

1. **级联顺序**：`exp/slam-v4-gravity-calibration`（`kf_0` 重力标定）→ `exp/slam-v4-oriented-planar-ba`（引入 `propose_immediate` 与朝向平面 BA 去畸变）→ `exp/live-v4-ba-sliding-window`（实时滑窗 BA 联机闭环）。
2. **关键判据与配置区分**：室内多楼层（`D1`/`D2`）使用开启 `floor_gravity_world_calibration` 的预设（如 `configs/localization_mapping/slam_combined_lidar_gravity_ba.json`）；室外含长斜坡序列（`R3LIVE`/`M3DGR`）必须改用关闭该标定的室外预设（`slam_combined_lidar_ba_outdoor.json`）防斜坡强扭俯仰发散。核验三层轨迹下室内 `Roll/Pitch Max < 1.5 deg`、滑窗与 PGO 无拉锯震荡，以及 `backend.py` 在 `_gravity_world_calibrated` 与 `loop_count == 0` 条件下的重力标定触发时机（`pose_graph.py` 始终固定首帧作 gauge 锚点）。

---

## 5. 三波次推进排期与晋升决策

| 波次 | 执行内容 | 依赖条件 | 晋升 / 合入判据 |
|---|---|---|---|
| **Wave 1（纯 CPU 离线 Smoke 全家桶）** | ① 当前分支 `compileall` + `tests/unit` + `tests/regression`；② `E-DYN-1`（B6）、`E-DYN-2` 带噪真值代理（`eval_dynamic_with_surrogate_motion.py --smoke`）、`E-DYN-3`（B7）、`E-DYN-4`（B8）、`E-MEM-1`（B3）、`E-MEM-2`（B4）、`E-MEM-3`（B5）全部 `--smoke` | 仅 Python 3.12 + numpy/scipy，无需 GPU/Isaac，每支工作树 5 分钟内跑完 | 所有纯 CPU `--smoke` 门槛零违约退出 `0`；作为后续重构回归护栏 |
| **Wave 2（GPU / PyTorch + VLM + 冻结实包消融）** | ① `train_proprio_observer.py --device cpu --smoke`（需 PyTorch 与 `--dataset-dir`）与全量 TCN 训练；② `E-B1` 分层 2x2 + GOAT 消融；③ `E-SLAM-V4` + `E-DYN-1`（`D1/D2/D3` + `R3LIVE`/`M3DGR`）；④ **`E-MEM-2`（`S0 -> S1 -> S2 -> S3` 累积融合消融）**；⑤ `E-MEM-3` B5 Hunyuan3D + 2DGS | 单卡 GPU（PyTorch，VRAM `<= 16 GB`）+ `:8114`（SAM3 + SigLIP）+ Habitat/冻结数据卷 | `E-MEM-1` 满足 ADR-0005 全部门禁；`S3` 相对 `S0` 带来明确 `SR/SPL` 净正增益且无超时回归 |
| **Wave 3（Isaac Sim / Isaac Lab / 真机物理全动态闭环）** | ① `collect_proprio_observer_isaac.py --smoke` 与全量 Isaac Lab 多地形采数 -> TCN 训练 -> `b6_bridge.py` 先验注入验证；② `E-DYN-4` + `E-DYN-5`（`B8`: `B2 + B4 + B7 + V4 SLAM`）Isaac Sim 实时动态行人穿越闭环 | Linux 主机 + Isaac Sim/Lab (`pxr` / `isaaclab`) + ROS 2 | 静态零误停、动态行人抢占/取消/恢复连续运行稳定、移走目标旧址零误停 |

> **淘汰与归档纪律**：任何实验分支若在 Wave 1–3 中出现回归、算力超 16 GB 失控或复杂性收益不足（例如某融合组合耗时大涨而 SR 持平），均按 [AGENTS.md](../../AGENTS.md) 将完整结论写入对应 `experiments/<批次>/REPORT.md`（<= 300 行），保留分支记录并停止向 `main` 推广。
