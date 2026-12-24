# Wave 2B 收口清单

2026-12-24，实验分支 `exp/slam-multiview-visual-surfaces`。2A 联调父提交 `b8bc3c8`，实走实现 `f5775ec`，结论冻结于 `8712f67`。
下列三个单元供 `main` 分别审阅。按文件和职责摘取，保留各自的测试，整条实验分支不进入默认链路。

本地收口按职责分成 `83976d1`（纯中文说明）、`94a2e04`（启动与采集接线）和 `157980e`（支撑回退与测试）。历史实走基于修订前代码，回退只能随外置发布器一起审阅。

| 单元 | 可单独验证的收益 | 默认边界 |
| --- | --- | --- |
| 视觉补丁 | 消除前向视觉更新在粗层的越界采样 | 原生构建时应用，只改合法支持域 |
| 外置发布器 | 复访行走控制时刻 3D 位置 RMSE 从 83.44 降至 8.24 mm | 只读原生状态，独立话题，允许只观察 |
| 规划换系 | 3,309 扫均能追溯所用变换，借用未来锚点 0 次 | 仅显式 `--surface-profile` 接入，可用合成锚点独测 |

## 一、前向视觉更新的采样边界

- 取 [0020-vio-patch-footprint.patch](../../third_party/fast_livo2/patches/0020-vio-patch-footprint.patch) 在 `323ce7a` 的完整版本，首版来自 `134c2cb`。只摘 [构建清单](../../src/embodied_navigation/localization_mapping/fast_livo2_source.py) 的 0020 登记。前序补丁顺序须与目标源码匹配，禁止直接改上游源码。
- 每层每轮按实际步长、中心差分和双线性插值覆盖范围判定。清空本层无效行，下一层允许重新进入。无测量时终止该层并清除旧增益，避免误缩协方差。
- [证据](../isaac-robot-reconstruction/REPORT.md)来自前 759 帧。403 帧共 5,949 次越界，其中第 3 层 5,936 次。修复后同输入配对中，两路各 2,806 次输出和 153 份后端快照核对一致。仅说明这次配对，未证明任意调度下确定或定位精度上升。
- [原生测试](../../tests/native/dynanav_lio/test_vio_patch_support.cpp)及 [CMake 接线](../../tests/native/dynanav_lio/CMakeLists.txt)中 `test_surface_lifecycle` 的源文件增量。运行 `--gtest_filter=PatchSupport.*`，逐项检查粗层越界后恢复、两端边界、空支持协方差与增益、有效行计数。
- 风险在不同相机分辨率、金字塔与构建补丁上下文。摘取时重建并复跑原生测试，不能由 Python 测试替代。无需表面地图、导航换系或 0021。

## 二、连续面锚点与 200 Hz IMU 只读发布

- 入口为 [live_feed.py](live_feed.py) 和 [tracking_clock.py](tracking_clock.py)。原生视觉后里程计触发一次，整扫、相机与 IMU 按已到达消息取用。首交点面拟合使用至多 2,304 束，独立留出至多 768 束复核。估计和控制均不读真值。
- [连续面模块](../continuous-surface-feedback/)中的 `live_surface.py`、`arrival_stream.py`、`observable_map.py`、`feedback.py` 提供时序、逐束补偿、固定面与复核。实测策略为 `sweep`，保留弱方向保护与扫内运动项，未启用光度反馈和 2D 五帧联合优化。
- `online_prediction.py`、`inertial_prediction.py`、`pose_continuity.py` 负责传播和连续输出。相同输入分别产生 `/dynanav/surface/anchor`、`inertial`、`tracking` 三种输出。保留原生 EKF、八叉树、平面统计、关键帧和最终 BA。
- 运行需要已标定的历史面包、初始换系、来源 `e9c4e1c` 的 2C 选择器及哈希、原生视觉后消息与整扫类型。历史 ABC 图来自 897 个建图时刻，起点和朝向相近。新场景需独立验证配准和覆盖率。
- 当前实验按 [launcher.sh](launcher.sh) 解析同级模块。直接复制入口会缺依赖。摘取时保留以下导入或把在线函数与离线评分拆开，避免把建图、渲染和训练流程带入运行时。
  - 连续面目录还需 `clock_pairing`、`descriptor_recovery`、`frozen_layers`、`native_receipt`、`photometric_factors`、`plane_window`、`replay_feedback`、`visits`、`visual_recovery`。
  - [机器人重建目录](../isaac-robot-reconstruction/)提供 `inertial_support`、`initial_motion`、`read_recording`、`render_clock`、`robot_stream`、`shutter`。
  - [表面重建目录](../isaac-surface-reconstruction/)提供 `map_localization`、`observations`、`surface_adjust`、`surface_mesh`。
- [实走对照](REPORT.md)的 83.44 与 8.24 mm 来自不同趟。固定同一趟 `tracking_repeat`，保持原生、保持表面、原生加传播、表面加传播依次为 87.27、83.72、24.49、8.24 mm。高频传播本身贡献显著。到点距离均值 27.15 → 29.43 cm，总动作时间 419.46 → 424.42 s，不能声称到点更准或更快。

### 支廊回退属于本轮离线修订

连续拒接最长 351、219 帧，旧策略在拒接帧上把同戳位置误差从原生 12.63、9.30 mm 放大到 14.09、12.34 mm。下述回退未参加上述实走。

- 只计视觉后测量。连续拒接超过 5 帧或最近有效支撑超过 500 ms 时，按源时钟用一秒三次平滑曲线撤回表面校正。单次推进至多 100 ms。复核通过后逐步恢复。若启动期已长时间缺面，首个有效校正也逐步引入。参数根据 10 Hz 测量和五帧速度窗选定，未作实走调优。
- 在固定初始地图系中插值机体位置和短弧旋转。权重归零后沿用原生增量。两路速度分开估计，权重随实际生效的锚点传递。惯性预测不刷新支撑。原生锚点超过仿真 250 ms 或接收墙钟 500 ms 仍停止高频发布。
- [连续面测试](../../tests/unit/test_continuous_surface_feedback.py)核对逐束、时序与复核。[导航测试](../../tests/unit/test_surface_navigation.py)的 `SurfaceFallbackTests` 核对两种触发、长拒接、重获支撑、跨半周旋转、因果传播与停发。用消息替身驱动实际监听回调，核对重复消息、曝光位姿、规划锚点和两路高频输出。保留 `surface_weight`、`rejected_streak`、`support_age_ns` 便于后验核查。

## 三、按需给 PCT 和 SCAN 换系

- [启动器](../../scripts/run_dynanav_native_exploration.sh)及 [分段脚本](../../scripts/dynanav/)负责解析、冻结与进程监督。只有显式传入 `--surface-profile` 才加载 [launcher.sh](launcher.sh)。`native` 仅旁观，`anchor` 与 `tracking` 用表面锚点，`inertial` 用原生视觉后参考。禁止与真值控制或既有后端换系叠加。
- [采集入口](../../src/embodied_navigation/simulation/dynanav/experiment.py)冻结 `reliable_source_writers`，[发布端](../../src/embodied_navigation/simulation/dynanav/capture/ros_interface.py)与 [采集收据](../../src/embodied_navigation/simulation/dynanav/capture_go2_rgbd.py)共用实际配置。可选 [DDS 写端配置](sensor_writer.xml)仅给采集进程。原生订阅沿用已有传输约定。
- [pct_scan_worker.py](../../src/embodied_navigation/simulation/dynanav/pct_scan_worker.py)接收的是 `--alignment-topic`。按相同整数纳秒和相同子坐标系配对，计算 `C = T_anchor · inverse(T_post)`。只用已收到且不晚于本扫的最近 C，已去畸变的世界点云与该扫位姿只变换一次，不重写旧体素。
- `tracking_repeat` 实配 4,768/4,771 个锚点，扫描使用的锚点年龄 P50/P95 为 100/200 ms。规划器选过去锚点的规则与高频发布的时效门分开。缺配、延迟、旧体素与新控制系偏移仍需监测。
- 独测用 `test_surface_navigation.py` 的 `ProfileTests`、`AnchorTests`、`MeasurementTests`，再跑 `test_dynanav_pct_scan_worker.py`、`test_dynanav_capture_orchestration.py` 和 `test_planar_ba_launcher_wiring.py`。未给参数时维持原生默认链路。

## 禁止合入的实验臂

| 已验证反例 | 结论 |
| --- | --- |
| [原生逐帧热切](../continuous-surface-feedback/REPORT.md) | D 趟内部位置 RMSE 达 927.95 mm，发布端仅 5.475 mm 会掩盖退化。排除原生热切与实验桥接补丁。 |
| [补偿光流直接写回占据](../slam-multiview-visual-surfaces/REPORT.md) | 新增 96,322 个误报。保留可拒判证据，不据此逐出静态地图。 |
| [强制屏蔽疑似反射](../continuous-surface-feedback/REPORT.md) | D 趟仅屏蔽时 34.807 → 39.217 mm，固定激光面上叠加屏蔽时 15.956 → 20.468 mm。保留稳定视觉锚点。 |

## 本轮离线核验

在 Python 3.12.3 上核对 `157980e` 对应的代码。指定两组共 33 项通过，其中架构 5 项、表面导航 28 项。连同采集、换系、规划预算、启动器和重建等关联回归，合计 34 组、448 项通过，零跳过。另通过 9 个启动脚本的语法检查和 `git diff --check`。在仓库根目录可复核编译与指定两组测试。

```bash
PYTHONPATH=src python3 -B -m compileall -q -f src scripts tests experiments
PYTHONPATH=src:tests/unit python3 -B -m unittest test_architecture_guards test_surface_navigation
```

12 月 21–23 日四批资料已按授权裁减为报告、图表和配套证据。原包及重建输入已清理，不能据此原样重放。历史清理收据为数据卷 `runs/storage-maintenance/20261223T124947Z/REPORT.md`。本轮未改原生源码，未重跑原生 C++ 测试、Isaac Sim 行走或 2DGS 训练。修订后的实走误差尚未测量。
