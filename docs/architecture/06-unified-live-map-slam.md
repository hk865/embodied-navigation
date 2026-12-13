# Unified Live-Map SLAM 与连续低停顿导航架构规格（2026-12-13）

> 状态：**设计与验收规格**（Phase A 已有实验实现，保留完整物理验收目标）。本文档基于当前分支真实代码盘点与 `run_12`–`run_16` Isaac 多层/动态实测取证确立，旨在将“唯一活地图、共享内存零拷贝 ABI、可插拔 C++17 前端 SLAM、控制向量软防漂、动态预测、纹理细化体素、视觉-VIO-稀疏 LIO 平面先验与在线语义拓扑”收敛为一套工程可控、分阶段验收的统一架构。

> 2026-12-13 实现边界见 [Phase A 审计与验证](../../experiments/live-map-astra-hardening/REPORT.md)。双槽采用单写者协议，Python 与 C++ 读者在序号复核后交付独立快照。LVFT 标志位从低至高表示协方差有效、视觉退化、激光退化和变换无效。动态点在下采样前通过外参与 `T_world_odom` 转到世界系查询，未来、超过 500 ms 或无定位的掩码失效。
>
> 执行端核对切片、原生块和共享内存世代，跨代期间禁止沿用未重验的速度。原生 SCAN 仍使用启动时载入的块，适配器记录实际消费键并按当前切片重验新候选和剩余轨迹。第 1 节描述施工前问题，第 8 节列出目标。

---

## 1. 文档定位与问题根因（基于实测证据）

`run_12`（单层平地 30.49 m，零碰撞）验证了 `VerifiedMapCore` 异步打包（`blocks.pack` 单关键帧 `132.3 ms`）和 DeepSeek 实时工具链的可行性；但当任务切到**地下室-中间平台-上层办公厅多层楼梯 + 3 名动态行人（`run_13`–`run_16`）**时，连续暴露出五类深层架构断点：

1. **离线审计快照误作在线规划热通道**：[backend/node.py](../../src/embodied_navigation/localization_mapping/backend/node.py) 每 `15.0 s` 导出一次约 `22 MB` 的全量 `planner_map_slice.json`；只要快照 `key` 发生变更，[pct_scan_worker.py](../../src/embodied_navigation/simulation/dynanav/pct_scan_worker.py) 就停止并重启 `scan_planner_node` 且重刷 `scan_planner_voxels.bin`，而 [pct_scan_waypoints.py](../../src/embodied_navigation/simulation/dynanav/pct_scan_waypoints.py) 触发 `map_slice_revoked` 将速度强行置零——局部规划既等不到高频更新，又在更新瞬间被动停车。
2. **静止无控制门控引发前端姿态慢漂与重力泄漏甩飞**：`run_16` 逐帧回放 `raw_scan_odometry.sqlite` 与 `truth_scoring_stream.jsonl` 证实，机器人在 `t=60–155 s` 物理完全静止（真值稳定在 `[-14.415, -9.818, -2.940]`、`rpy=[-0.60°, -4.77°, -82.01°]`）；但前端 `FAST-LIVO2` IESKF 在无 ZUPT 与控制先验约束下，`roll` 以约 `-0.30 °/s`、`pitch` 以约 `-0.11 °/s` 匀速偏斜，在 `t=152 s` 总倾角达到 `19.4°` 时激光面片匹配失锁，随后重力分量 $a_{\text{leak}} \approx g\sin(19.4^\circ) \approx 3.25\text{ m/s}^2$ 触发纯 IMU 二次积分抛物线甩飞至 `[-5979, -2032, -524] m`。
3. **低机位传感器在楼梯口的几何盲区**：Go2 激光安装高度约 `0.35 m`，站立在地下室楼梯口时只能扫描到前 `1.12–1.72 m`（前 2–3 级台阶，约 66 个体素），更高踏面被阶梯自身遮挡；纯靠单帧 LIO 无法看清整段楼梯趋势。
4. **局部推广表面列塌缩全图体素块陷阱（`run_14` 已局部修复）**：`VerifiedMapCore` 仅推广出 4 个零星平面列时，旧逻辑将全图切回“严格表面列”分支，导致体素自由净空 `inf_free` 由 `16,253` 暴跌至 `844`。该三处旁路已修通（实测 `run_15` / `run_16` `inf_free` 恢复至 `18,875–20,061`），但表面推广率偏低这一上游事实仍导致 `pose_health` 长期停留在 `covariance_valid=False`。
5. **已有模块“写了未接线”与真实能力空白**：

| 能力域 | 仓库已有模块 | 实时 Isaac 主链现状 |
|---|---|---|
| 地图切片与局部体素块 | [verified_map/core.py](../../src/embodied_navigation/localization_mapping/verified_map/core.py)、[planner_map_bridge.py](../../src/embodied_navigation/simulation/dynanav/planner_map_bridge.py) | 已接线，但绑死在 15s 大包 JSON + `map_slice_revoked` 重启 |
| 6DoF 弱方向特征选点 | [information_selection.py](../../src/embodied_navigation/localization_mapping/backend/information_selection.py)、[adaptive_scan.py](../../src/embodied_navigation/localization_mapping/backend/adaptive_scan.py)、[planar_ba.py](../../src/embodied_navigation/localization_mapping/backend/planar_ba.py) | `backend.py` 已调用，因 `verified_surfaces` 稀疏导致长期退回 `insufficient_coverage` |
| 退化健康与本体观测 | [pose_health.py](../../src/embodied_navigation/localization_mapping/backend/pose_health.py)、[modality_scheduler.py](../../src/embodied_navigation/localization_mapping/backend/modality_scheduler.py)、[proprio_observer/joint_ekf.py](../../src/embodied_navigation/localization_mapping/proprio_observer/joint_ekf.py) | `node.py` 因 `covariance_valid=False` 过滤掉 `pose_health`；`proprio_observer` 与 $u_t$ 未接前端 |
| 动态过滤、逐出与 4D 预测 | [static_landmarks.py](../../src/embodied_navigation/localization_mapping/backend/static_landmarks.py)、[dynamic_track_estimator.py](../../src/embodied_navigation/perception/dynamic_track_estimator.py)、[dynamic_clearance.py](../../src/embodied_navigation/planning/dynamic_clearance.py) | 消费端已接；缺乏 10Hz 动态点簇跟踪实时写入 `dynamic_tracks` |
| 在线语义与房间拓扑 | [verified_map/objects.py](../../src/embodied_navigation/localization_mapping/verified_map/objects.py)、[semantic_mapping/layout/view.py](../../src/embodied_navigation/localization_mapping/semantic_mapping/layout/view.py)、[region_memory.py](../../src/embodied_navigation/localization_mapping/semantic_mapping/region_memory.py) | 启动脚本 [run_dynanav_native_exploration.sh](../../scripts/run_dynanav_native_exploration.sh) 硬编码 `--semantic-provider none` |
| 物体/纹理驱动细化体素 | 仅有关键帧选择 [texture_keyframe_selector.py](../../src/embodied_navigation/localization_mapping/semantic_mapping/texture_keyframe_selector.py) 与离线 Mesh | **缺失**：当前全图固定单一 `0.15 m` 体素 |
| 视觉+VIO+稀疏 LIO 前方先验 | 仅离线/Habitat RGB-D 投影工具 [depth.py](../../src/embodied_navigation/perception/depth.py) | **缺失**：前视 RGB 尚未作为近似斜坡/走廊 `visual_prior` 写入活地图 |

---

## 2. 第一性原理：唯一活地图（无快慢两图解耦，只有两类操作）

系统自始至终**只维护一份锚定在位姿图 $G=(\{T_k\}, E)$ 上的唯一活地图**（`Anchored Adaptive Voxel-Moment Map`），演进自 [verified_map/core.py](../../src/embodied_navigation/localization_mapping/verified_map/core.py) 与 [moments.py](../../src/embodied_navigation/localization_mapping/verified_map/moments.py)。不存在独立同步的“快地图”和“慢地图”；区别只在于作用在这同一份地图上的**两类操作**：

1. **流式原地增量写入（10–20 Hz，热更新、零停车）**：实时去畸变 LiDAR、视觉+VIO+稀疏 LIO 平面先验、动态行人跟踪与局部纹理细化直接写入同一份活地图，按节点自身状态字段隔离，局部规划器热读不中断、不杀进程。
2. **事件驱动后端校正（按需介入，只修正锚点 $T_k$ 与生命周期状态）**：仅由 **ZUPT（配合 $u_t=0$）、宏观回环、非连续点/面/静态地标重观测、半静态穿透驱逐、语义锚点确认或前端失锁求救** 触发；日常关键帧微调静默记账，**仅当回环导致显著位姿跳变（`> 0.15 m` 或 `> 3°`）时才置位重投影标志通知规划重算**。

```mermaid
flowchart TB
    subgraph Streams["实时感知与控制输入 (10-20 Hz)"]
        LIO["去畸变 LiDAR 与 VIO"]
        RGB["同步前视 RGB"]
        CTRL["底盘控制向量 u_t 与本体关节状态"]
    end

    subgraph LiveMap["唯一活地图 (Anchored Adaptive Voxel-Moment Map)"]
        VOX["两级自适应体素: 0.15m 粗格与 0.05m 细化子体素<br/>几何二阶矩 N/μ/Σ + 纹理梯度 + anchor_id"]
        STAT["统一状态字段:<br/>visual_prior | candidate | verified | dynamic | evicted"]
        DYN["4D 动态轨迹槽 dynamic_tracks"]
        SEM["语义实体 objects 与房间门梯拓扑"]
    end

    subgraph Backend["事件驱动后端校正器 (不另造第二张图)"]
        TRIG["触发条件: ZUPT | 回环 | 非连续再匹配 | 穿透驱逐 | 失锁恢复"]
        OPT["弱方向选点 + V4 Planar BA + FactorGraph 修正锚点位姿"]
    end

    subgraph ReadSide["下游按范围与状态直读 (热更新不中断)"]
        SCAN["局部避障 SCAN 与 2.5D ESDF<br/>仅消费 verified 与 dynamic"]
        PCT["全局 PCT 与 3D 候选及 DeepSeek<br/>可读 verified 与 visual_prior 及语义拓扑"]
    end

    LIO -->|"原地写入体素矩与动态掩码"| LiveMap
    RGB -->|"锚定前方平面先验与高梯度细化"| LiveMap
    CTRL -->|"零速门控与 0.3s 失锁监控"| TRIG
    TRIG --> OPT -->|"更新锚点位姿与状态<br/>大跳变(>0.15m或3度)才通知重规划"| LiveMap
    LiveMap --> SCAN
    LiveMap --> PCT
```

### 2.1 单源体素数据结构字段

每个粗体素（`0.15 m`）及按需裂变的子体素（`0.05 m`）在同一结构内承载四组字段：
- **几何充分统计量**：点计数 $N$、均值 $\mu$、未归一化二阶散射矩阵 $\Sigma$（支持 $O(1)$ 刚体变换与平面参数 $(n, d, \Sigma_{\text{plane}})$ 派生）、同面归属 `physical_group_id`；
- **视觉与细化摘要**：局部高梯度纹理块摘要（复用 [visual.py](../../src/embodied_navigation/localization_mapping/backend/visual.py) `patch7x7` / `orb`）、纹理梯度幅值与裂变掩码 `split_mask`；
- **动态与语义标识**：占据对数几率 `log_odds`、生命周期 `state`（`visual_prior | candidate | verified | dynamic | evicted`）、绑定锚点 `anchor_id`、语义后验 `semantic_p` 与结构角色 `semantic_role`（永久结构 / 半静态 / 动态禁入）；
- **防双计所有权**：近期消费的 `capture_ids` 集合与时间窗水印。

---

## 3. 可插拔前端 SLAM 架构与 `FAST-LIVO2` 复制改造策略

严守仓库 `third_party/` 不可原地破坏基线的规则：`third_party/fast_livo2/`（含既有 `0001`–`0013` 补丁）保留原封不动，作为随时可一键回切的对照基线。新架构采用**“复制部分核心源码作自有底座 + 允许破坏性重构 + 固定数据契约一键回切”**策略：

1. **复制抽离、放开重构的自有前端**：从 `third_party/fast_livo2/` 只复制我们需要的核心 C++ 文件（IMU 预积分、RTX LiDAR 去畸变、RGB 时空对齐、IESKF 紧耦合滤波器及 ROS 节点入口）到自有目录 `src/embodied_navigation/localization_mapping/live_frontend/`。此后它完全属于我们自己的新前端源码底座，**允许按需要做彻底的破坏性重构、裁剪冗余逻辑与重写内部结构**（不再受 `third_party/` 补丁包约束）。
2. **固定共享内存二进制布局与话题契约实现一键切换**：前端与“唯一活地图 / 后端 / 规划器”之间不耦合内部类与私有状态，仅通过标准化的输入话题与 `/dev/shm` 二进制布局交互：
   - **输入**：原始 LiDAR / IMU / RGB 传感器流、底盘控制向量 $u_t$（可选叠加本体关节速度）、以及只读共享内存段 `live_frontend_features.shm`；
   - **输出**：高频估计位姿与速度残差 $(\hat{T}_t, \hat{v}_t, r_v)$、去畸变点云帧、配准后视觉特征块与完整帧水印；
   - **一键切换与可替换性**：启动器通过参数 `--frontend live_frontend|fast_livo2` 控制运行后端：默认启用改造后的 `live_frontend`，需要对照或兜底时一条参数即可直接切回原版 `third_party/fast_livo2`；将来接入其他开源或自研 SLAM 前端（如 `FAST-LIO2`、`Point-LIO`、`GLIM` 等），也只需要按同一二进制布局与话题接口改写薄适配层即可无痛替换。
3. **重逻辑外置原则**：`0.05 m` 自适应细化、视觉+VIO+稀疏 LIO 平面先验、4D 动态轨迹预测、2.5D ESDF、6DoF 弱方向信息选点、V4 Planar BA 与语义拓扑**全部留在仓库自有 C++17 内核与 Python 活地图中**，前端始终保持高频轻量化滤波。

---

## 4. C++17 / Python 语言边界与 `/dev/shm` 零拷贝共享内存 ABI

系统采用 **C++17 热路径计算内核 + `/dev/shm` 无锁双缓冲二进制 ABI + Python 编排调度与语义智能**，杜绝跨进程 20MB JSON 序列化与进程杀停：

| 模块层 | 语言 | 职责 | 承载位置 |
|---|---|---|---|
| **实时前端 SLAM 与热路径几何内核** | C++17 | 共享内存头/段读写封装、两级体素二阶矩合并、局部 2.5D ESDF 增量更新、6DoF 弱方向特征预算筛选、V4 定向平面 BA、10Hz 动态点簇分割 | `localization_mapping/live_frontend/`、`localization_mapping/backend/_cpp/`、`third_party/scan/patches/` |
| **活地图编排、生命周期、视觉/语义与高层控制** | Python 3.12 | `mmap` + `np.frombuffer` 零拷贝直读/发布、事件触发调度、视觉-VIO-LIO 平面先验、房间/门梯拓扑、DeepSeek 工具链与全量单测回归 | `verified_map/`、`backend/`、`perception/`、`planning/`、`agent/`、`simulation/dynanav/` |

### 4.1 两段 `/dev/shm` 无锁双缓冲二进制布局

每段共享内存均采用 **固定定长头 + A/B 双槽位（原子偶/奇 `seqlock` 序列号）**，写端先写备用槽位再原子翻转 `active_slot` 与 `generation`，C++ 与 Python 读端零拷贝直读：

1. **段 1：`live_planner_local.shm`（替代 `15s` `planner_map_slice.json` + 杀重启 `scan_planner_voxels.bin`）**
   - **Header (`magic="LVPL"`)**：`version`、`generation`（64 位单调递增）、`pose_revision`、`as_of_ns`、`origin_xyz`、`voxel_m`、`shape(sx, sy, sz)`、`active_slot`、`flags`（含 `FLAG_REPROJECT_REQUIRED`，仅真实大回环跳变 `> 0.15 m` 或 `> 3°` 时置位）；
   - **Payload A**：机器人周围局部窗口（如 `10×10×5 m`）三态体素（`raw` 与按实测踏面净空膨胀后的 `inflated`）+ 对齐局部 2.5D ESDF 距离场（`float32`）；
   - **Payload B**：定长紧凑 `dynamic_tracks` 数组（`track_id`、`pos_W`、`vel_W`、`half_axes_m`、`cov_2d`、未来 `0.5/1.0/1.5/2.0/3.0 s` 预测走廊外包盒）。
   - **零停车语义**：`generation` 递增代表热更新——`scan_planner_node` 与轨迹跟随器每周期就地切换指针，**不再触发 `map_slice_revoked` 停车与子进程重启**；仅当 `FLAG_REPROJECT_REQUIRED` 置位或轨迹碰撞门报错时才执行重规划/避让。

2. **段 2：`live_frontend_features.shm`（替代整包 `verified_surfaces.json`）**
   - **Header (`magic="LVFT"`)**：`version`、`generation`、`pose_revision`、`T_world_odom(4x4)`、`center_xyz`、`radius_m`、`active_slot`、`health_flags`；
   - **Payload A（静态面块）**：经 6DoF 弱方向预算筛选后的 `verified` 平面块数组（`physical_group_id`、`anchor_id`、`normal_W`、`offset_W`、`plane_cov(3x3)`、`bounds_W`、`static_prior`、`capture_id_watermark`）；
   - **Payload B（细化纹理锚点 + 动态掩码）**：`0.05 m` 子体素内高梯度视觉描述子锚点，以及实时动态物体 AABB 剔除盒列表。

---

## 5. 前后端特征读取与防双计契约

遵循“**单次提取、存为充分统计量、按作用域过滤读取、按证据源防双计**”原则：

| 维度 | 前端读取（10–20 Hz，预算 `< 5 ms`） | 后端读取（事件驱动） |
|---|---|---|
| **访问窗口** | 预测位姿 $\hat{T}_t$ 视锥 / 周边 `10–15 m`（`live_frontend_features.shm`） | 局部关键帧滑窗，或粗召回命中的历史候选子图 |
| **过滤红线** | **严格仅读 `state == verified`**；硬屏蔽 `dynamic`（行人）与 `visual_prior`（视觉外推） | 读取几何二阶矩 $(N, \mu, \Sigma)$、静态地标与关键帧描述子；忽略 `dynamic`；`evicted` 立即撤回旧约束 |
| **选择策略** | 先分解预测协方差 $P^-$ 找弱方向；同 `physical_group_id` 按 [information_selection.py](../../src/embodied_navigation/localization_mapping/backend/information_selection.py) 按块替换限额防大平面过计数；仅弱方向不足时由 [modality_scheduler.py](../../src/embodied_navigation/localization_mapping/backend/modality_scheduler.py) 按 **视觉纹理 → 半静态面 → 本体 EKF** 顺序补齐 | **两级读取**：先用 [color_scan_context.py](../../src/embodied_navigation/localization_mapping/backend/color_scan_context.py)、[visual_retrieval.py](../../src/embodied_navigation/localization_mapping/backend/visual_retrieval.py) 与永久语义结构做 $O(\log K)$ 粗召回，再仅对命中子图取 `verified` 面/细化锚点验真 |
| **防双计契约** | 通过 [adaptive_scan.py](../../src/embodied_navigation/localization_mapping/backend/adaptive_scan.py) 跟踪已消费 `capture_id` / 像素块 / 时间窗，同一物理观测绝不重复入算 | 仅以独立关键帧和有效证据批次进入因子图与 V4 Planar BA，优化完仅原地刷新锚点位姿 $\{T_k\}$ 与状态 |

---

## 6. 六大核心能力收拢规格

### 6.1 控制向量 $u_t$ + 退化感知 + 本体软融合（防静止漂移与甩飞）

- **三源软 ZUPT/重力门控**（禁止单纯靠“IMU+RGB 不动”做硬冻结，以免动态行人经过画面或斜坡微滑/白墙缓行误触发）：
  1. 当底盘控制指令 $u_t = [v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}}] = 0$ **且** IMU/足端接触未出现突发外力冲击时，向前端 IESKF 注入带协方差的软零速/零角速及重力倾角先验（$v \approx 0, \omega \approx 0, R^\top g_W \approx a_{\text{imu}}$）；
  2. 当 $u_t \neq 0$ 时禁止触发 ZUPT；当 $u_t = 0$ 但 IMU 检测到冲击或打滑角速度跳变时立即撤销 ZUPT。
- **0.3 s 级控制-估计失锁残差**：以一阶滞后滤波后的预期控制速度 $\tilde{u}_t$ 实时校核估计速度残差 $r_v = \|\hat{v}_t - \tilde{u}_t\|$ 与非物理飞点阈值（位置范数/单步跳变），越界后在 `0.3 s` 内置 `degraded_vio` 并切换本体先验（[proprio_observer/joint_ekf.py](../../src/embodied_navigation/localization_mapping/proprio_observer/joint_ekf.py)）或触发后端静态地标重定位。

### 6.2 特征优化与弱方向选点

打通活地图局部二阶矩向 `verified` 平面的稳定晋升门限（消除 `verified_surfaces=0` 堵点），令后端 [pose_health.py](../../src/embodied_navigation/localization_mapping/backend/pose_health.py) 实时产出有效 `covariance_6x6`、`weak_directions` 与 `covariance_valid=True`，通过共享内存反馈给前端做弱方向特征补全与非连续历史面再匹配，由窗口 V4 Planar BA（实测约 `12 ms/次`）持续收敛。

### 6.3 实时动态检测、三层逐出与地图约束 4D 轨迹预测

- **动态行人（10 Hz）**：基于 [dynamic_lidar_filter.py](../../src/embodied_navigation/perception/dynamic_lidar_filter.py) 与 [dynamic_track_estimator.py](../../src/embodied_navigation/perception/dynamic_track_estimator.py) 在体素残差层聚类运动目标并估计速度，结合活地图已建走廊/楼梯可通行拓扑做 **1.5–3.0 s 地图约束短时轨迹预测**，写入 `live_planner_local.shm` 叠加到局部 2.5D ESDF 与 [dynamic_clearance.py](../../src/embodied_navigation/planning/dynamic_clearance.py)，同时严禁动态点进入静态配准与 Planar BA。
- **半静态变更（事件）**：延续并强化射线穿透驱逐闭环——新实测自由射线穿过旧占据体素时，将对应体素置为 `evicted`，发出 `SceneDelta` 并回溯删除失效静态地标（[static_landmarks.py](../../src/embodied_navigation/localization_mapping/backend/static_landmarks.py)）。

### 6.4 视觉 + VIO + 稀疏 LIO 前方近似平面先验

针对 Go2 低机位楼梯遮挡痛点：
- 利用近处少量实测 LIO 点对当前地面或前 2–3 级台阶踏面拟合带绝对尺度的基准面/斜坡包络（$n^\top p + d = 0$），再结合同步前视 RGB（连通平坦域射线交面，或用視锥内稀疏 LIO 点在线仿射定标单目深度 $\hat{d} = \alpha d_{\text{mono}} + \beta$）向机器人前方外推 `5–12 m`，以 **`state = "visual_prior"`** 原地写入活地图；
- **安全隔离**：底层 SCAN 与足端控制严格屏蔽 `visual_prior`；仅开放给全局 PCT、楼梯/走廊候选生成与滚动抢占判断趋势；当机器人推进 `2–3 m` 内获得真实 LiDAR 命中即就地晋升为 `verified`，若射线证伪（如下行台阶井口悬空）则立即标为 `evicted`。

### 6.5 物体与纹理驱动的两级自适应细化体素

- 采用两级结构代替全图高精密铺：**基础 `0.15 m` 稀疏体素 + 按需裂变 $3\times 3\times 3$ 的 `0.05 m` 子体素**；
- **自动裂变判据**（满足其一即细化，空旷平地与单调白墙保持 `0.15 m` 粗格）：
  1. **几何多面交界**：粗体素二阶矩特征值不呈单平面分布（$\lambda_2 / \lambda_1$ 超阈值，如楼梯踏面棱边、门框、家具细腿）；
  2. **高视觉纹理梯度**：RGB 反投落入该体素的图像灰度/Sobel 梯度密度高于阈值；
  3. **前景语义物体边界**：命中在线分割的物体实例边界（`objects`）。
- **有界内存回收**：离开当前局部活跃半径且几何稳定为单平面的细化块支持合并回粗体素，仅保留二阶矩与代表纹理关键帧引用，保持内存增幅可控。

### 6.6 在线语义实体与房间拓扑闭环

- 解除启动器 `--semantic-provider none` 限制，让在线语义测量通过统一事件接入 [verified_map/objects.py](../../src/embodied_navigation/localization_mapping/verified_map/objects.py)，物体统一绑定 `anchor_id` 与存在期 `[tau_first_ns, tau_last_ns]`，并由 [semantic_mapping/layout/view.py](../../src/embodied_navigation/localization_mapping/semantic_mapping/layout/view.py) 与 [region_memory.py](../../src/embodied_navigation/localization_mapping/semantic_mapping/region_memory.py) 按拓扑变更事件维护房间、门洞与跨楼层连通关系；
- **语义反哺定位与规划**：永久结构类（墙、柱、楼梯井、门框）提供跨走廊/跨楼层非连续再匹配线索；高动态语义类（行人、推车）硬禁止成为定位锚点。

---

## 7. 由此派生的连续低停顿导航状态机

核心设计目标：**默认连续滚动推进，取消一切由地图刷新、切片序列化或固定轮次检查触发的人为停顿；仅保留物理上绝对必要的“避让”与“主动校准”两类停顿。**

```mermaid
stateDiagram-v2
    [*] --> CRUISING: "PCT 全局路径就绪且位姿健康"
    CRUISING --> APPROACHING_PREEMPT_READY: "实际前进达标且距目标 <= preempt_lead_m 且无挡路"
    APPROACHING_PREEMPT_READY --> SEAMLESS_HANDOFF: "DeepSeek 提前预选下一个远距或登楼目标 (preempt=True)"
    SEAMLESS_HANDOFF --> CRUISING: "热切换参考轨迹，全程不停速"

    CRUISING --> YIELD_AVOIDANCE: "dynamic_tracks 4D 预测或局部 ESDF 侵入安全包络"
    YIELD_AVOIDANCE --> CRUISING: "动态轨迹净空恢复或局部平滑绕行成功"

    CRUISING --> ACTIVE_CALIBRATION: "r_v 超限或 pose_health 退化或未知前沿/大回环重投影"
    ACTIVE_CALIBRATION --> CRUISING: "软 ZUPT 稳态收敛或闭环重定位完成"
```

---

## 8. 分阶段落地计划（Phase A → B → C → D）与硬验收门禁

每阶段独立施工、独立跑通 CPU 单测/回归与 Isaac 真仿真闭环后方可进入下一阶段：

| 阶段 | 核心交付范围 | 定量与功能验收门禁 |
|---|---|---|
| **Phase A：共享内存热更新 + 控制向量防漂 + `pose_health` 激活** | 1. 落地 C++17 / Python 共享内存结构定义 `live_planner_local.shm` 与 `live_frontend_features.shm`；<br>2. 解除日常增量写入引发的 `map_slice_revoked` 停车与 SCAN 杀重启（仅大跳变 `> 0.15 m / 3°` 置 `FLAG_REPROJECT_REQUIRED`）；<br>3. 克隆 `FAST-LIVO2` 为可控前端，接入底盘 $u_t$ 三源软 ZUPT 与 `0.3 s` 残差 $r_v$；<br>4. 打通平面晋升与弱方向特征选点。 | ① 机器人静止 `120 s`（含镜头前行人干扰）姿态零慢漂、无重力甩飞；<br>② 连续航点切换零 `map_slice_revoked` 伪停顿；<br>③ 现有全量单测与回归 `0` 新增失败。 |
| **Phase B：实时动态跟踪 + 2.5D ESDF + 地图约束轨迹预测** | 1. 10Hz 动态点簇跟踪 + 基于走廊/楼梯拓扑的 `1.5–3.0 s` 轨迹预测写入 `dynamic_tracks`；<br>2. 局部 2.5D ESDF 与 `DynamicClearance` 联合驱动 `YIELD_AVOIDANCE` 平滑绕行/避让；<br>3. 动态点硬剔除出前端配准与静态 BA。 | ① 3 名动态行人并发穿行场景零碰撞；<br>② 仅在行人真挡路时进入 `YIELD_AVOIDANCE`，其余保持巡航；<br>③ 地图不残流行人鬼影。 |
| **Phase C：两级纹理细化体素 + 视觉-VIO-稀疏 LIO 平面先验** | 1. 活地图升级 `0.15 m` 粗格 + `0.05 m` 按需裂变与合并回收；<br>2. 接入稀疏 LIO 锚定前视 RGB 近似平面先验（`visual_prior → verified / evicted`）。 | ① Go2 在地下室楼梯口开局即可生成整段楼梯向上路线；<br>② 楼梯棱边/物体自动细化为 `0.05 m`、空旷走廊保持 `0.15 m`（内存增幅 `< 25%`）。 |
| **Phase D：在线语义拓扑闭环 + 端到端基准回归** | 1. 启动器开启实时语义物体与房间/门/楼梯拓扑写入；<br>2. 结构语义反哺跨楼层非连续再匹配；<br>3. 完整运行 Isaac 多层+动态百米级 DeepSeek 实测，以及既有真实 bag SLAM 基准对照。 | ① 实测完成地下室 → 中间平台 → 上层大厅连续百米级自主探索（移动率显著提升、零人为停顿）；<br>② 真实 bag SLAM Online 与 Final ATE 精度无退化。 |
