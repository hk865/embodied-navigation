# Isaac Sim 复访时，连续面能改善哪些导航与重建结果？

2026-12-23，新加坡。`exp/slam-multiview-visual-surfaces`，代码 `f5775ec`。实走用 `0a82f64` 加每趟在 `<代次>-input` 归档的 `mission.patch`、`additions.tar.gz`、`native.sha256`，包含未提交文件。主对照两趟的已跟踪补丁逐字节相同。实走结束后补了外层退出码传递、停车失败回归与离线分析入口，未用最后的外壳再开仿真。

**决定**　继续在复访实验中用外置校正，保留原生前端、最终 BA 与原始关键帧。当前证据支持改善行走时的位置估计和独立视角下的表面重建。没有看出停点更准或全程更快。暂不替换默认控制源，不覆盖旧图，不改 FAST-LIVO2 的 EKF、八叉树或平面协方差。

数据卷入口为 `runs/slam-multiview-visual-surfaces/20261223T045023Z/`。先看 `delivery/index.html` 和 `manifest.json`。采集时每趟的 `capture/`、`map/`、`surface/` 对应原始执行、原生后端和独立反馈，`evaluation/<代次>/` 才是离线计算。归档后已按授权清理 8 个实走 MCAP，保留报告与配套证据。下列数字均来自回退修订前的实走，详见[收口清单](CLOSURE_MANIFEST.md)。文中的“实走”指 Go2 在 Isaac Sim 物理步进中实际执行，未连接真机。

2026-12-24 收口时，[发布器](../../src/embodied_navigation/localization_mapping/continuous_surface/publisher.py)与[可选启动接线](../../scripts/dynanav/exploration_surface.sh)已抽离实验目录。下表保留原始实走条件和结果。新增四态光路、实例光流与支廊回退的离线证据见[收口清单](CLOSURE_MANIFEST.md)。

## 控制器究竟用了什么

1. [原生启动器](../../scripts/run_dynanav_native_exploration.sh)只有在显式给 `--surface-profile` 时才启动[实验接线](launcher.sh)。两组运行同一份项目补丁版 FAST-LIVO2（至 0020，核心库 SHA-256 前缀 `7e54c5b6524f`）、PCT 全局规划、SCAN 局部规划、原生航点跟踪和 Go2 策略。控制速限 0.70 m/s。原生组直接消费 10 Hz `post_vio_odometry`。同负载并行发布表面估计，但不驱动该组。未测无补丁上游或关闭旁路的资源消耗。
2. [在线发布器](live_feed.py)收到视觉后里程计才触发，取该事件前可用的整扫、IMU 和相机。复用[前次 3 趟实测冻结地图 ABC](../continuous-surface-feedback/REPORT.md)，897 个建图时刻，几何版本 `ABC-bb206a7e…`。依赖相近的起点与朝向。没有把本次结束后的图带回本次在线控制。
3. [分束与去畸变](../continuous-surface-feedback/arrival_stream.py)先按线号轮换留出 1/4，最多 2,304 束拟合、768 束复核，端点与逐束原点一起补偿。首交点面残差估计刚体校正和扫内一阶扰动。2C 采用 `exp/slam-degeneracy-guard-and-selection @ e9c4e1c` 的约束选择器，运行前查文件哈希。弱方向按信息量保护。独立束支撑不足或代价变差时保持上次校正。[实际策略](../continuous-surface-feedback/feedback.py)为 `sweep`，`bundle=False, photo="none", split=True, motion=True`。2D 五帧联合优化未接入。RGB 参与原生 VIO 与贴图，未追加光度反馈、语义或玻璃判别。
4. `anchor` 是测量同戳的 10 Hz 校正。`tracking` 以 200 Hz IMU 从最近已交付锚点重积分，最多五帧估计末速度，[单独平滑地图校正](../continuous-surface-feedback/pose_continuity.py)，时间常数 50 ms。`inertial` 对未修正的原生位姿采用同一传播。锚点仿真年龄超过 250 ms 或接收墙钟年龄超过 500 ms 停发。两条高频输出按同一 IMU 戳与锚点索引核验。控制器按 50 Hz 取实际可用的测量。
5. [规划接线](../../src/embodied_navigation/simulation/dynanav/pct_scan_worker.py)用同一整数纳秒的 `C = T_anchor · inverse(T_post)`。已去畸变的 LIO 世界点云及该扫位姿只做一次刚体换系，选已收到且不晚于本扫的最近 C，不回改旧体素。`tracking_repeat` 确认 4,768/4,771 对同戳锚点。记录的 3,309 个规划扫描变换全部可追溯，0 次借用未来锚点，锚点年龄 P50/P95 为 100/200 ms。原生图和操作员观察图维持 LIO 系。交互目标由[当代测量配对](paired_views.py)转换到控制系。
6. 操作者按本代的实测点云、图像和高度图逐段给目标。两趟都从楼梯口经售货机、消防柜、长廊、配电柜支廊返回。先到可见位置再决定下一段，未复用旧路线坐标。封闭门内和其他楼层未验证。仅在无活动目标、请求速度为零且站稳后[暂停读图](decision_clock.py)。两趟各 14/12 次暂停的进出计数一致。原生拒绝、超时、取消均保留。
7. 真值位姿与参考深度单独记录，停车后由[独立审计](../isaac-robot-reconstruction/physical_audit.py)和[评分](score_drive.py)读取。检查 `ground_truth_navigation=false` 和逐控制记录 `no_gt_pose_used`。按第一帧原生 IMU 对齐，保留机身到 IMU 杆臂，无整轨拟合。另以历史 A 的坐标评分，表面轨迹两趟分别为 4.92/4.62 mm。实走控制按记录的消费时间戳和数值核对，无最近帧替代。

## 主对照与局部失败

原生 `native_confirm`（ROS 域 91），表面加 IMU `tracking_repeat`（域 88）。同一办公室、同一物理起点、相同传输和控制参数。两条独立行程的当代观测和航点不同，无法估计总体成功率或显著性。详见每趟 `navigation.json`、`effects.json` 和 `checks.json`。

| 指标 | 原生驱动 | 表面加 IMU 驱动 |
|---|---:|---:|
| 水平实走 / IMU 首末距离，m | 66.673 / 0.263 | 65.485 / 0.312 |
| 到达 / 受理的航点数 | 11 / 12 | 10 / 10 |
| 六步环视，完成 / 实际受理 | 0 / 1 | 2 / 3 |
| 航点动作 / 独立转向，仿真 s | 351.84 / 67.62 | 326.50 / 97.92 |
| 两类动作合计，仿真 s | 419.46 | 424.42 |
| 航点动作内规划 / 前进 / 转向 / 制动，s | 25.52 / 112.74 / 200.12 / 13.34 | 20.60 / 114.84 / 176.92 / 14.14 |
| 实收不同局部轨迹条数 | 105 | 103 |
| 水平动时均速 / 峰速，m/s | 0.516 / 0.751 | 0.489 / 0.754 |
| 首次制动时到目标的真实水平距离均值，cm | 28.00 | 29.86 |
| 到点回执时真实水平距离均值，cm | 27.15 | 29.43 |
| 首末高度图新增已分类格，m² | 152.31 | 155.17 |
| 行走控制样本数 / 消费测量平均年龄，ms | 6,067 / 142.09 | 6,292 / 1.69 |
| 行走控制时刻 3D 位置 RMSE / P95，mm | 83.44 / 142.66 | 8.24 / 15.21 |
| 沿运动 / 侧向 / 垂向 RMSE，mm | 81.51 / 5.65 / 16.91 | 4.05 / 3.76 / 6.11 |
| 行走控制时刻偏航 RMSE，° | 0.915 | 0.030 |
| 表面接受 / 总触发 | 3,470 / 4,777 | 3,457 / 4,771 |
| 里程计回调至锚点发布墙钟 P95，ms | 7.40 | 7.67 |
| 原生后端关键帧 / 回环数 | 274 / 20 | 273 / 19 |

- 行走取相邻有效控制样本间水平速度 > 0.1 m/s 的航点阶段。制动与到点仅统计成功目标。原生捕获半径 0.30 m，高差门槛 0.18 m，低速判定 0.04 m/s、持续 0.5 s。反馈组首次制动时**估计**距离为 29.90 cm，接近实距 29.86 cm。原生组估计 29.30 cm，实际已到 28.00 cm。原生的滞后与更靠近目标同时出现，不宜将短几厘米直接解释为控制更好。
- 原生返程一条长目标因支撑未观测被拒，分两段返回。首个航点原生 78.78 s、表面 22.32 s，实收 22/8 条局部轨迹。表面在第三个行走目标又用了 81.08 s。航点动作计时按相位拆分，前进与旋转重叠时优先计前进。高度图用首次、末次第 0 层 code 0/1 格求差，5 cm 格，非楼层覆盖率。两趟机身接触计数为零，但 `contact_contract_validated=false`，不构成安全验证。
- 原生环视首步超时，角度合格且空间确认有效最长仅 0.44 s，短于 0.5 s。表面前两步完成，第三步超时时偏航差 3.33°，超出 0.05 rad。转向空间过期占各自转向记录的 55.5% / 15.2%。保持原有门槛。
- 支廊末端支撑不足时，冻结上次校正会局部变差。两趟全部支撑拒绝共 354/387 帧，最长连续 351/219 帧。这些帧的同戳 3D 位置 RMSE 从原生 12.63/9.30 mm 变成 14.09/12.34 mm。

### 相同时刻能分出两项贡献

用[控制归因](control_effects.py)按高频发布索引锁住当时真正能用的那一对锚点。两条保持值使用该锚点原值，两条高频流来自实收 MCAP。表中是同一趟行走控制时刻的 3D RMSE，mm。粗体是这趟真正用于控制的列，其余为同轨迹对照，不能当成另一次驾驶。

| 实走 | 保持原生 | 保持表面 | 原生加 IMU | 表面加 IMU |
|---|---:|---:|---:|---:|
| tracking_repeat | 87.27 | 83.72 | 24.49 | **8.24** |
| tracking_walk | 87.79 | 84.64 | 26.18 | **10.61** |
| inertial_walk，异常结束前 | 83.55 | 81.50 | **20.71** | 8.18 |

单独由 10 Hz 表面位姿驱动的 `surface_walk` 行走误差 85.53 mm，同戳原生保持值 86.57 mm。时间传播消掉了大部分沿运动方向的滞后，表面约束继续改善传播的起点。各组合存在耦合，不能线性相加。未完成同一传输配置下原生位姿加 IMU 传播驱动的正常整趟，不能把实际到点与用时差异单独归给表面。

## 最终地图

每趟按原生轨迹分散选择 300 个建图时刻，另取 60 个非关键帧留出。每组分别使用完全相同的原始激光束（两趟各 9,511,099 和 9,509,524 束），按 15 ms 渲染时钟相位与 IMU 重建逐束时刻，一次去畸变。3 cm TSDF 提取网格，简化到 25%，按实测量程及邻接面法向一致性做两轮顶点优化。取原生 RGB 与曝光位姿烘焙。输出是带实拍纹理的米制可见表面，无碰撞体、无背面补全，未训练 3DGS。

- `post` 是本趟原生视觉更新后轨迹。`anchor` 是同戳在线表面轨迹，建图不使用高频平滑外推。`final` 用原生 Planar BA 最终优化轨迹。反馈组也运行了原生前后端。相同原始输入下改用哪条轨迹建图才是列间的可控差异。
- 统一用独立第三趟 `native_loop` 的 60 个机位和原始激光检验，首帧对齐。[跨趟几何](cross_score.py)计 1,895,048 束、步长 2 的 3,919,148 个有效深度像素。3 cm 通过率的分母包含漏建。P95 和 RMSE 仅对命中处计。[外观](score_export.py)读回实际 GLB 的面、UV、纹理并核对，计 15,676,711 个有效 RGB 像素。按原分辨率显示单帧深度，允许与步长 2 的汇总略有出入。

| 实走来源 | 建图轨迹 | 同戳位置 RMSE mm | 跨趟激光 3 cm % | 激光 P95 mm | 深度 3 cm % | 边缘 3 cm % | RGB PSNR dB / SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| 原生 | post | 16.12 | 86.71 | 90.59 | 80.36 | 74.24 | 23.98 / .841 |
| 原生 | anchor | 4.79 | 97.58 | 16.36 | 96.36 | 94.15 | 25.25 / .897 |
| 原生 | final | 11.23 | 87.59 | 138.13 | 86.36 | 79.48 | 24.75 / .856 |
| 表面加 IMU | post | 18.20 | 80.27 | 236.33 | 75.55 | 67.13 | 23.97 / .825 |
| 表面加 IMU | anchor | 4.67 | 97.79 | 14.71 | 96.63 | 94.50 | 25.72 / .900 |
| 表面加 IMU | final | 12.15 | 91.80 | 48.92 | 90.73 | 85.76 | 25.11 / .865 |

- 同趟留出深度 3 cm 通过率按 `post / anchor / final` 分别为 82.74/96.56/87.09% 与 76.08/95.40/89.93%。同趟的留出图像仍可参与原生里程计。跨趟比较排除了这部分共用，仍是同一个场景。
- 两趟跨趟深度的 60/60 个机位中 `anchor` 都优于 `post`，对 `final` 则分别为 60/60、57/60（步长 2）。`03000` 配电柜附近有 BA 更好的局部。曝光、前后景遮挡与没有被测到的面仍会留下长尾。表面驱动的 `anchor` 跨趟激光 RMSE 仍有 149.37 mm。误差大于 30 cm 的 10,541 束只占命中的 0.56%，却占平方误差的 99.25%。
- [关键帧质心](mapstore_quality.py)与网格射线是两个问题。用实际保存的 MapStore 质心，仅按三条位姿重放。地图到独立扫描 3 cm 近邻占比分别为 87.20/90.29/91.53% 和 86.41/90.24/91.24%。反向为 92.59/94.84/95.14% 和 91.30/93.94/94.39%。两组均是最终 BA 的质心最好。没有改写或测出原生八叉树平面质量的提升。

### 连续正则项有多大贡献

固定 `anchor` 和训练射线。`field` 提取初始网格，`compact` 简化，`smooth` 为平滑对照。`rays` 和 `refined` 从完全相同的简化网格开始，核对顶点与面索引一致。后两列换连续项系数 0 与 2，其他量程迭代参数不变。

| 激光 3 cm % | field | compact | smooth | rays | refined |
|---|---:|---:|---:|---:|---:|
| 原生采集 | 96.280 | 96.300 | 96.412 | 97.458 | 97.580 |
| 表面加 IMU 采集 | 96.456 | 96.473 | 96.497 | 97.719 | 97.791 |

连续正则多出 0.122、0.072 个百分点。大幅增益主要伴随建图位姿改善。位姿固定后，逐束测距拟合的贡献大于相邻面正则。最终 BA 轨迹在原生采集上只平滑为 88.70%，联合拟合为 87.59%，没有普遍单调收益。

### 新测量补回什么

用 `tools/prior_contrast.py` 把历史三趟冻结几何也投到同一组射线，按旧图及新图的正确、过近、过远、无交点交叉计数，仅用于事后评分。旧图直接评分激光 81.84%，深度 79.85%。两份新 `anchor` 网格都只使用该趟的原始测距重建，历史面只参与估姿。

| 激光束 | 原生趟新网格 | 反馈趟新网格 |
|---|---:|---:|
| 历史无交点的 278,730 束中，新图误差 ≤3 cm | 261,030 | 266,066 |
| 旧图超差或缺失，新图正确 | 311,704 | 316,511 |
| 旧图正确，新图超差或缺失 | 13,482 | 14,287 |
| 新图激光通过率高于旧图的机位数 | 26 / 60 | 24 / 60 |

总体收益集中在旧图缺测的视角。相对旧图逐机位激光通过率变化中位数为 −0.21、−0.19 个百分点。下一步按可靠共视和自由空间检查局部替换，尤其保留支廊、前后景边界的反例。这里没有把旧图无交点等同于新房间或真实的可通行区域。

## 全部行走记录与传输问题

| 代次 | 控制源 | 实走 m | 到达 / 受理 | 收尾与用途 |
|---|---|---:|---:|---|
| native_loop | 原生 | 59.67 | 10/10 | 正常，未启读图暂停，用作第三趟公共参考，末次图像早于终点 |
| surface_walk | 表面低频 | 60.96 | 11/13 | 正常，隔离同戳校正 |
| tracking_walk | 表面加 IMU | 61.12 | 10/13 | 正常，同层远目标曾受高差影响 |
| inertial_walk | 原生加 IMU | 65.91 | 12/16 | 收尾取消一项，前端异常，启动器 7 |
| native_walk | 原生 | 70.29 | 11/13 | 前端异常，启动器 7 |
| tracking_repeat | 表面加 IMU | 65.49 | 10/10 | 正常，主对照 |
| native_repeat | 原生 | 39.94 | 7/9 | 仿真中断，启动器 1，不能计为闭环 |
| native_confirm | 原生 | 66.67 | 11/12 | 正常，主对照 |

- `tracking_walk` 序号 16 的同层目标把坐标系小倾角外推到了远处，水平已到约 10 cm，高差仍有 18.54 cm，被原生门限拒绝。随后只对操作者明确指定的同层目标解出保持当前控制系高度的投影，楼梯不能用此换算。没有放宽控制门限。
- `native_walk`、`inertial_walk` 在仿真约 501.7/504.3 s 出现前端八扫容量错误。录包端相机源时间较当时已收 IMU 落后超过 800 ms 共 12/39 帧。两趟采集器停车且录包退出 0，启动器均失败，未算成功。
- 后三趟仅给 Isaac 侧相机与整扫可靠写端加载[话题配置](sensor_writer.xml)。独立写端验证见 `checks/writer/`，心跳 3 s → 50 ms，可靠队列深度 128 不变。配置语义见 [Fast DDS 写端](https://fast-dds.docs.eprosima.com/en/2.14.x/fastdds/xml_configuration/datawriter.html) 和 [ROS 2 Fast DDS 适配器](https://github.com/ros2/rmw_fastrtps)。两趟主对照未再观察到上述超 800 ms 的相机样本。录包端与原生回调端不同，尚不能认定故障根因。
- `native_repeat` 有 RTX 传感器插件栈，末指令为零但无停车回执。`partial.json` 只给共同有效时段，末尾两条控制记录超出评分参考。仅凭栈无法断定责任模块。
- 正常收尾要求停车、采集器和录包退出 0、原生流水线排空及启动器成功。观察器退出 143 时另查 `pipeline_v19_summary.json` 的完成和提交数。按实际生命周期日志判定。旧交互外壳可能未向其调用者传递失败。现有[前台脚本](console.sh)已检查下层退出码和停车校验，覆盖启动失败、停车失败回归。

## 复核

在本实验分支仓库根执行。先确认数据卷挂载及容量。全量重建需要另开有足够空间的输出目录。已有结果可直接读取，无需重跑。两组实走配置和记录头在 `<代次>-input`，冻结运行配置在 `<代次>/configuration`。

```bash
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
base="$data/runs/slam-multiview-visual-surfaces"
R="$base/20261223T045023Z"
prior="$base/20261222T032514Z"
map="$base/20261222T161257Z"
pkg="$base/20261221T142140Z/packages"
trial=experiments/surface-navigation
work="$base/$(date -u +%Y%m%dT%H%M%SZ)"
findmnt -T "$R"
df -h "$R"
```

新实走需按 [DynaNav 交互规程](../../.agents/skills/dynanav-explore/SKILL.md)单独选择当前空闲 ROS 域、全新的运行名和输出目录，`guard` 指 2C 固定检出。`build` 为 `prior/revision_build` 所指的已安装构建，含原构建记录对应的短路径。只用项目启动器启动控制。如下命令仅启动一次，`control` 选 `native`、`anchor`、`inertial` 或 `tracking`。

```bash
bash "$trial/console.sh" "$work" "$mission" "$domain" "$control" "$prior" "$map" "$guard" \
    "$build" "$prior/scan_build/install" 1800
```

每次查看 `<代次>-input/evidence/view_*` 的本代五图。按当前视野发单条 `level X Y 依据`，或指定控制系 `goto X Y Z 依据`。`scan` 是原生六步环视，`cancel` 取消，`stop` 请求停车并核对收尾。逐次目标与失败记录在 `capture/interactive/receipts.jsonl`。该过程不能按旧坐标无人值守复刻。

[分阶段评测](evaluate.sh)在新输出目录复算。这里以 `native_loop` 作独立参考，再处理两趟主对照。系统 Python 3.12 和 ROS 2 Jazzy 用于解包及实收核对，`ROS_SETUP` 指向对应 `setup.bash`。按本机原构建导入消息和共享库。重建用前次的 Python 3.11、PyTorch CUDA、OpenCV、embreex、trimesh 及网格依赖。不要把 ROS 与重建环境的 Python 路径混用。

```bash
ros_step() (
    source "$ROS_SETUP"
    prefix="$prior/revision_build/install/ros"
    dep="$data/build_cache/native_validation_20261108T124116Z/project/install/ros"
    export PYTHONPATH="$map/packages:$prefix/lib/python3.12/site-packages:$PYTHONPATH"
    export LD_LIBRARY_PATH="$dep/lib:$prefix/lib:$LD_LIBRARY_PATH"
    export AMENT_PREFIX_PATH="$dep:$prefix:$AMENT_PREFIX_PATH"
    bash "$trial/evaluate.sh" "$@"
)
map_step() (
    export PATH="$data/envs/vision-tools/bin:$PATH" PYTHONPATH="$pkg"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    bash "$trial/evaluate.sh" "$@"
)
set -e
for mission in native_loop native_confirm tracking_repeat; do
    ros_step record "$R/$mission" "$work"
    if [[ "$mission" != native_loop ]]; then map_step mesh "$R/$mission" "$work"; fi
    map_step reference "$R/$mission" "$work"
    map_step control "$R/$mission" "$work"
    ros_step verify "$R/$mission" "$work"
    if [[ "$mission" != native_loop ]]; then
        for step in geometry ablation appearance; do
            map_step "$step" "$R/$mission" "$work" "$work/native_loop"
        done
    fi
done
```

- `control`、`verify` 两段用保留的输入独立重算。两趟导航与核验文件逐字节相同，`effects.json` 跨数值环境最大绝对差低于 1.1×10⁻¹¹。网格与图集的各个实际阶段本轮均已运行，收尾新封装的整条命令未再重新烘焙六份 GLB。
- 数据卷 `tools/prior_contrast.py` 取历史实走根、历史面根和待比较代次名。读取本次封存的 `common/native_loop` 与独立评分射线，`prior_contrast.json` 为旧图到新图的 4×4 计数。`tools/review_render.py` 从实际 GLB 重新投影，逐机位复核编码前 MSE。`checks/records/` 有实走 MCAP、时序、真值、配置与源代码索引。已授权的清理对象和释放量见 `storage/REPORT.md`。两份待机包只保留审计证据，不能回放。
- `f5775ec` 在独立 LF 克隆与 `0a82f64` 比较。`compileall` 通过。系统 Python 3.12.3 全量 1,719，1,709 通过、7 环境跳过、3 项 `test_proprio_joint_ekf` 缺 torch，名单与起点一致。回归 57/60，3 项 USD 环境跳过。专用 PyTorch 环境 29/29，Isaac USD 回归 60/60，导航相关 52/52。命令、逐项跳过和错误名见数据卷 `tools/final_check.sh`、`tools/compare_tests.py` 和 `verified/checks/results.json`。没有合入主线或推送。
