# Go2 本体运动观测器训练

## 策略和观测器分别学什么

分支 `exp/proprio-motion-observer-train` 在离线数据上比较观测器初始化、输入和方差校准。这样可以锁定 DynaNav 已验证的楼梯策略，在相同轨迹和相同划分上复算各观测器；新模型通过独立的 B6 接口参与后续回放。现有导航启动器继续使用经过哈希校验的部署权重。

| 依据 | 在本工程的取舍 |
|---|---|
| Legolas 在仿真上训练腿惯里程计，其输入消融显示关节、先前动作和 IMU 的组合优于单一模态。 | 保存真实执行动作，以仿真真值监督相对运动。增加多种控制行为，降低单一步态与速度标签的偶然关联。[CoRL 论文，表 2](https://proceedings.mlr.press/v270/wasserman25a.html) |
| AirIO 研究飞行器机体系运动与不确定性观测，配合滤波器传播。 | 保留机体系速度和可校准的方差；四足侧另建关节、接触、动作分支。迁移对照只加载本地 AirIO 的六轴惯性编码器，重学速度与不确定性头。[AirIO 论文](https://arxiv.org/abs/2501.15659) |
| Go2 MoE-CTS 用带特权信息的教师和多专家学生学习运动控制。 | 锁定部署学生及其输入缩放、速度相关的关节力矩包络和动作历史。观测器优化器只持有观测网络的参数。[原作者实现](https://github.com/wty-yy/go2_rl_lab) |
| 项目称为 PrO 的设想是把本体表征与导航策略联合优化。仓库文献复核和本次检索都未能从这个简称唯一定位原论文。 | 将其保留为二阶段对照。可核对的同类工作 GUIDE 在导航奖励下学习基于本体历史的空间表征，两者的论文身份须分别看待。[项目文献复核](../plan/research/2026-11-novelty-audit-and-directions.md) · [GUIDE 原文](https://arxiv.org/abs/2606.10832) |

默认 `init_mode=from_scratch` 随机初始化**观测器**。运动策略如果同时跟随观测误差更新，优化器可以通过改变步态、少走难路甚至减少运动来使误差下降。此时输入分布与任务难度都发生变化，无法将误差改善归因于状态估计；原部署权重的楼梯证据也无法迁移至新策略。

`from_airio_backbone` 严格匹配 `motion_body_rot` 检查点的 `feature_encoder.net.*`，载入两个一维卷积和批归一化参数、统计量。源模型的方向输入、循环层与预测头不参与四足初始化。短窗微调沿用归一化的运行统计。两种监督模式都可用 `training.use_latent` 消融 32 维策略表征，默认关闭以保留跨策略可移植性。

`joint_rl_finetune_planned` 是显式预留接口，当前选择会在启动监督训练前退出。后续联合实验应从第一阶段最佳观测器和部署策略的独立副本开始，引入导航成功、摔倒、动作代价与里程计误差，按同种子比较冻结组、联合组和从零联合组。真梯通过率、转向/驻停、全轨迹漂移和校准均需要独立评估。

## 实际环境与采样分布

本机 Isaac Sim `6.0.1-rc.7`、Isaac Lab 源码版本 `3.0.0`、`rsl-rl-lib 5.0.1`、`torch 2.10.0+cu128`。Gym 注册表实查有 `Isaac-Velocity-Flat-Unitree-Go2-v0`、`Isaac-Velocity-Rough-Unitree-Go2-v0`，以及相应的 `-Play-v0`。内置任务走 `ManagerBasedRLEnv`，`scene.terrain.terrain_generator.sub_terrains` 配置崎岖地形，Go2 的 `actions.joint_pos.scale` 为 0.25。内置策略观测含机身线速度，崎岖配置还有高度扫描，直接馈给冻结策略会违反部署契约。

本采集器从 Isaac Lab 的 `InteractiveScene`、`Articulation`、`ImuCfg` 与 PhysX 接触传感器搭场景，加载数据卷的 Go2 描述和两份策略。使用本仓 `robot/unitree/robogauge` 契约复现关节顺序、默认姿态与力矩限制。参考工程 `go2_rl_lab` 提供学生和专家模型定义，`RL_for_unitree` 提供另一套 Go2 任务和评测参考；当前第二策略直接加载冻结的循环学生。原 DynaNav 的 `capture/policy.py` 以 50 Hz 动作驱动，`capture/frames.py` 的 10 Hz RGB-D 管线独立于本采集器。

| 场景 | 配置权重 | 实际物理变化 |
|---|---:|---|
| 平地 | 20% | 平面，静/动摩擦系数 0.85/0.70 |
| 崎岖 | 20% | 行进方向每 0.1 m 采高程，随机幅值 3 cm，以出生点找平 |
| 斜坡 | 15% | 8%–18% 坡度 |
| 楼梯 | 20% | 三级上、三级下，深 0.29 m，高 0.04–0.085 m |
| 低摩擦 | 15% | 静/动摩擦系数 0.08/0.05 |
| 推扰 | 10% | 平地，每 64 个策略步施加侧向 ±40 N，持续 0.1 s |

| 行为来源 | 目标权重 | 轨迹含义 |
|---|---:|---|
| `robogauge_moe_cts` | 55% | 冻结的主力策略 |
| `deterministic_student` | 10% | 独立的冻结循环策略，可在配置中置零 |
| `noisy_moe_cts` | 20% | 主策略动作加标准差 0.12 的高斯扰动，下一帧回填实际动作 |
| `zupt` | 15% | 主策略接收零命令，实测速度、角速度和接触决定静止标签 |

地形按环境名额离散化，一次启动内固定；8 个环境的实际地形比例有取整误差。策略在每 256 步的新回合分配，余数带入下一批。地形按回合、策略及样本数的实际覆盖可由分片统计；更换采集配置的种子可产生独立的地形几何与指令。观测器输入按配置注入独立高斯噪声，标准差依次为加速度 0.12 m/s²、角速度 0.012 rad/s、关节角 0.004 rad、关节速度 0.08 rad/s；接触位以 1% 概率翻转。标签取加噪前的物理量。

## 等价策略与时间窗

原 `TorchMoeCtsHistoryExporter.forward` 限制单环境。IR 和状态字典中，`obs_history` 是形状为 (1, 450) 的缓冲；六块宽度依次是 3、3、3、12、12、12。每块内部按时间保存十帧。整个缓冲统一左移 45 项会破坏特征布局。批量实现用一份 (N, 450) 的环境私有历史，加上本帧 45 项后，以预计算索引一次取出六块的“旧九帧 + 本帧”。单环境复位只清相应行。单帧、历史归一化均调用导出模块，这个哈希的两个模块都是恒等映射。

历史进入原 `student_moe_encoder`，八个专家门控输出 L2 归一化的 32 维隐变量。隐变量与当前 45 维观测拼接，原 actor 的层宽为 77 → 512 → 256 → 128 → 12。权重和偏置直接来自已校验文件，CUDA 采集关闭 TF32。学生回合由其自己的 256 维 GRU 控制，另用同一 MoE 编码器读取实际执行历史，为观测器生成含义一致的 latent。每条分片保存执行者名称，清单标明隐变量来源。

物理步 5 ms，动作保持四步。时间戳是区间末的仿真纳秒；动作、命令与 latent 来自该区间开始，IMU 比力、陀螺、关节、接触与真值取自区间结束。存储的关节、足端按 FR、FL、RR、RL 排列，腿内为 hip、thigh、calf。MoE 推理另按 FL、FR、RL、RR 组帧。世界系 Z 向上，位姿四元数落盘为 wxyz。接触点须靠近足球中心 0.034 m 且受力超过 1 N。任一承重足接触点水平速度超过 0.15 m/s 为滑移；机身速度低于 0.05 m/s、角速度低于 0.12 rad/s 且至少两足承重为 ZUPT。

一条真实复位轨迹占一个分片，倾覆、越界或回合结束都截断历史。固定种子先按策略、再按地形分配独立 `episode_id`，最后生成重叠滑窗。8 帧窗的首尾相隔 140 ms，窗尾速度在窗尾机体系表达，平移为窗首机体系中的位移，旋转向量对应窗首姿态逆乘窗尾姿态。真值位置、四元数、速度、滑移与静止标签均留在监督侧。随机划分保证轨迹隔离，同一几何仍可能在两侧出现；验证新地形泛化需要另采未见地图。

## 网络与 B6 边界

49 维因果传感序列进入膨胀率 1、2、4 的残差时序卷积。输出为速度三维、相对运动六维、各自对角对数方差和滑移 logit。对数方差裁剪在 [-12, 8]，指数解码后量纲为 (m/s)²、m²、rad²。每轴高斯 NLL 为半倍的标准化平方误差、对数方差和常数之和，另加按轴的标准化残差二阶矩校准项、真值静止窗速度平方惩罚及滑移 BCE。最佳轮按验证 NLL 选择。速度 RMSE 以三维误差模长计算；95% 覆盖率采用三自由度卡方阈值 7.8147；验证集没有静止窗时驻停指标保存为 JSON null。

在推理侧将单窗输出转为 NumPy，用 `ProprioMotionPrior.from_prediction` 解码。取**窗首**的世界系锚点右乘相对变换得到窗尾位姿。重叠窗须锚定各自起点，如串联传播则采用首尾相接的增量，避免重复积分。桥接器为 B6 的 `filter_scan(..., trajectory, T_body_lidar=...)` 提供窗内插值轨迹，为 `update_from_lidar(..., robot_pose_world=...)` 提供窗尾自车位姿。外参由原先的标定传入。使用整窗运动的去畸变要等窗尾到达。

`mahalanobis_gate_weight` 对同一坐标系中的独立观测与预测创新计算 exp(−½ Σ rᵢ²/Sᵢ)，S 为两者方差之和；旋转创新应先在同一局部切空间计算。输出是相对一致性权重，调用方可在融合前消费。现有 IMM 的目标状态与激光测量噪声仍由动态目标跟踪器维护。当前验收覆盖桥接几何、插值和权重；B6 在线 A/B 需另测静态点误删率、动态点漏检和跟踪误差。共享 IMU 的两个估计存在相关性时，直接相加的独立假设需要另行建模。

## 从本地采样到训练

在当前检出根执行。数据卷链接和模型均由当前检出的配置解析，采集与训练分别使用新目录。

```bash
set -a
. ./.env.local
set +a
export PYTHONPATH=src
isaac_python="$HOME/isaacsim/python.sh"
root="$PROJECT_DATA_ROOT/embodied-navigation/runs/proprio-observer"
cfg=configs/localization_mapping/proprio_observer_train.json
findmnt -T "$PROJECT_DATA_ROOT"
df -h "$PROJECT_DATA_ROOT"
nvidia-smi
run_id=$(date -u +%Y%m%dT%H%M%SZ)
"$isaac_python" -B scripts/collect_proprio_observer_isaac.py --config "$cfg" \
  --num-envs 8 --steps-per-env 8192 --output-dir "$root/$run_id/dataset"
"$isaac_python" -B scripts/train_proprio_observer.py --config "$cfg" \
  --dataset-dir "$root/$run_id/dataset" --output-dir "$root/$run_id/train" --init-mode from_scratch
```

采集入口 `--smoke` 默认为 8×128 帧和 `smoke-collect/dataset`，重复验证时指定新的 `--output-dir`。训练入口 `--smoke` 最多三轮、每轮最多八个训练批次，验证仍使用整个保留集。迁移试验在相同数据上指定另一个输出目录，并加 `--init-mode from_airio_backbone --airio-checkpoint "$airio_checkpoint"`。模型文件保存参数和构造维度，配套 `metrics.json` 和 `manifest.json` 保存逐轮指标、配置与拆分，可按相同 episode 清单复核。
