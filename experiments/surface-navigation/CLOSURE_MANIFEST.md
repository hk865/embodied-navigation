# Wave 2B 收口清单

2026-12-24，实验分支 `exp/slam-multiview-visual-surfaces`。2A 联调父提交 `b8bc3c8`，实走实现 `f5775ec`，结论冻结于 `8712f67`。
下列三个单元供 `main` 分别审阅。按文件和职责摘取，保留各自的测试，整条实验分支不进入默认链路。

本地收口按职责分成 `83976d1`（纯中文说明）、`94a2e04`（启动与采集接线）和 `157980e`（支撑回退与测试）。本轮以 `0adcb1a` 为基线。历史实走早于支廊回退和四态接线，后两者仅有离线证据。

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

- [定位包](../../src/embodied_navigation/localization_mapping/continuous_surface/)独立提供连续面图、观测、求解、传播和发布。原入口跨目录的 19 项依赖（连续面反馈 9、机器人重建 6、表面重建 4）已从在线导入链移除。实验入口保留复用接口与离线对照，渲染和训练不随发布器加载。
- [面图](../../src/embodied_navigation/localization_mapping/continuous_surface/graph.py)按共边构网。`FrozenSurface.from_revision` 核对 `physical.npz`、`support.npz`、`layers.npz` 的摘要，保留原始激光散布、平面偏置方差与光学属性。地图名取自冻结版号。
- `LiveSurface` 只用已到达的整扫、相机与惯性消息。原生视觉后里程计触发一次 `CausalFeedback.update`。沿用 `sweep` 的弱方向保护与扫内运动项，至多 2,304 束拟合、独立留出至多 768 束复核。在线链不启用光度反馈、五帧优化或真值。
- [发布器](../../src/embodied_navigation/localization_mapping/continuous_surface/publisher.py)调用 `TrackingPair.correct` 和 `predict`，分别在 `/dynanav/surface/` 下发布 `anchor`、`inertial`、`tracking`。原生 EKF、八叉树和最终 BA 保持独立。
- 仿真发布另需已标定历史图、初始换系、消息类型、首交加速库和 2C 保护器。可注入选择器接口，历史配置由 `read_guard` 校验来源 `e9c4e1c` 对应的固定摘要。历史 ABC 图来自 897 个建图时刻，起点和朝向相近。换场景须另验配准与覆盖。
- [实走对照](REPORT.md)的 83.44 与 8.24 mm 来自不同趟。固定同一趟 `tracking_repeat`，保持原生、保持表面、原生加传播、表面加传播依次为 87.27、83.72、24.49、8.24 mm。高频传播本身贡献显著。到点距离均值 27.15 → 29.43 cm，总动作时间 419.46 → 424.42 s，不能声称到点更准或更快。

### 支廊回退的离线验证

连续拒接最长 351、219 帧，旧策略在拒接帧上把同戳位置误差从原生 12.63、9.30 mm 放大到 14.09、12.34 mm。下述回退未参加上述实走。

- 只计视觉后测量。连续拒接超过 5 帧或最近有效支撑超过 500 ms 时，按源时钟用一秒三次平滑曲线撤回表面校正。单次推进至多 100 ms。复核通过后逐步恢复。若启动期已长时间缺面，首个有效校正也逐步引入。参数根据 10 Hz 测量和五帧速度窗选定，未作实走调优。
- 在固定初始地图系中插值机体位置和短弧旋转。权重归零后沿用原生增量。两路速度分开估计，权重随实际生效的锚点传递。惯性预测不刷新支撑。原生锚点超过仿真 250 ms 或接收墙钟 500 ms 仍停止高频发布。
- [连续面测试](../../tests/unit/test_continuous_surface_feedback.py)核对逐束、时序与复核。[导航测试](../../tests/unit/test_surface_navigation.py)的 `SurfaceFallbackTests` 核对两种触发、长拒接、重获支撑、跨半周旋转、因果传播与停发。用消息替身驱动实际监听回调，核对重复消息、曝光位姿、规划锚点和两路高频输出。保留 `surface_weight`、`rejected_streak`、`support_age_ns` 便于后验核查。

## 三、按需给 PCT 和 SCAN 换系

- [启动器](../../scripts/run_dynanav_native_exploration.sh)及 [分段脚本](../../scripts/dynanav/)负责解析、冻结与进程监督。只有显式传入 `--surface-profile` 才加载[可选接线](../../scripts/dynanav/exploration_surface.sh)。`native` 仅旁观，`anchor` 与 `tracking` 用表面锚点，`inertial` 用原生视觉后参考。禁止与真值控制或既有后端换系叠加。
- [采集入口](../../src/embodied_navigation/simulation/dynanav/experiment.py)冻结 `reliable_source_writers`，[发布端](../../src/embodied_navigation/simulation/dynanav/capture/ros_interface.py)与 [采集收据](../../src/embodied_navigation/simulation/dynanav/capture_go2_rgbd.py)共用实际配置。可选 [DDS 写端配置](sensor_writer.xml)仅给采集进程。原生订阅沿用已有传输约定。
- [pct_scan_worker.py](../../src/embodied_navigation/simulation/dynanav/pct_scan_worker.py)接收的是 `--alignment-topic`。按相同整数纳秒和相同子坐标系配对，计算 `C = T_anchor · inverse(T_post)`。只用已收到且不晚于本扫的最近 C，已去畸变的世界点云与该扫位姿只变换一次，不重写旧体素。
- `tracking_repeat` 实配 4,768/4,771 个锚点，扫描使用的锚点年龄 P50/P95 为 100/200 ms。规划器选过去锚点的规则与高频发布的时效门分开。缺配、延迟、旧体素与新控制系偏移仍需监测。
- 独测用 `test_surface_navigation.py` 的 `ProfileTests`、`AnchorTests`、`MeasurementTests`，再跑 `test_dynanav_pct_scan_worker.py`、`test_dynanav_capture_orchestration.py` 和 `test_planar_ba_launcher_wiring.py`。未给参数时维持原生默认链路。

## 四态光路与实例证据

[SurfaceTrust](../../src/embodied_navigation/localization_mapping/surface_trust.py) 描述实际首交面。三个位独立解释。未知无法证明可通行，不能单凭未知新增障碍或空闲票。

| 属性 | 视觉可看穿 | 物理阻断 | 可建强视觉或语义锚 |
| --- | --- | --- | --- |
| `SOLID` | 否 | 是 | 是 |
| `TRANSMISSIVE_GLASS` | 是 | 是 | 否 |
| `SPECULAR_MIRROR` | 否 | 是 | 否 |
| `UNKNOWN` | 未证实 | 未证实 | 否 |

- [证据归并](../../src/embodied_navigation/localization_mapping/continuous_surface/optics.py)要求物理首面。旧图有至少三次前层支持且无风险、未知或后层候选时可认定实体。玻璃或镜面另需 `confirmed_transmission` 或 `confirmed_reflection`。冲突或单有疑点留为未知。本轮没有训练材质识别器。
- 2A 逐束查询把可记空区间截止在首面前，粗栅格也排除首交所在格。球面历史剔除越界远回波，近处遮挡仍有效。[实例裁剪](../../src/embodied_navigation/localization_mapping/midterm_map/candidate_observation.py)先算全帧可见性，再按指定的正 `candidate_track_ids` 查询光流。空集合只维护视觉历史，默认仍保留未分配的续跟候选。两者均不改变激光删除权。
- 2C 可在可观性打分前调用 `visual_anchors` 复核当前宿主与相机视线。[光度图块](../continuous-surface-feedback/photometric_factors.py)和[独立描述子](../continuous-surface-feedback/descriptor_recovery.py)均已接入，镜中虚像和透射后层不能提供强约束。激光首面的点面残差仍可用。旧光度成绩不能当作新筛选的收益。
- [语义观测](../../src/embodied_navigation/localization_mapping/semantic_mapping/core.py)用 `with_optical_boundaries` 按子图和逐束原点生成新观测。`LayeredMap` 在实例传播和迟到修订时排除虚像。[局部栅格](../../src/embodied_navigation/simulation/dynanav/operator_map/grid.py)用 `mark_surface_rays` 接收同层首交，后续空闲射线止于边界。旧调用方须显式传入属性才能使用该能力。

## 禁止合入的实验臂

| 已验证反例 | 结论 |
| --- | --- |
| [原生逐帧热切](../continuous-surface-feedback/REPORT.md) | D 趟内部位置 RMSE 达 927.95 mm，发布端仅 5.475 mm 会掩盖退化。排除原生热切与实验桥接补丁。 |
| [补偿光流直接写回占据](../slam-multiview-visual-surfaces/REPORT.md) | 新增 96,322 个误报。保留可拒判证据，不据此逐出静态地图。 |
| [强制屏蔽疑似反射](../continuous-surface-feedback/REPORT.md) | D 趟仅屏蔽时 34.807 → 39.217 mm，固定激光面上叠加屏蔽时 15.956 → 20.468 mm。保留稳定视觉锚点。 |

## 采集配置兼容边界

[配置解析](../../src/embodied_navigation/simulation/dynanav/capture/publishing.py)以显式字段为准，包括 `false`。启动时写入本次 `experiment.json`，`ros_interface.py` 不直接读取环境。仅在对应配置缺失时兼容下表的旧入口，未增加新开关。

| 旧入口 | 兼容用途与依据 |
| --- | --- |
| `DYNANAV_EXPERIMENT` | 输出目录缺配置时，给两参数采集探针提供旧配置路径。 |
| `PROBE_STEPS` | 未给 `duration_s` 的探针限定步数。前两项由 `test_dynanav_capture_orchestration.py` 覆盖。 |
| `DYNANAV_RECORD_RELIABLE` | `reliable_source_writers`，旧录包探针指定传感器写端的可靠传输。 |
| `DYNANAV_PUBLISH_TRACE` | `publish_trace`，记录发布调用和返回，不能证明对端收到。上项和本项由同一采集编排测试覆盖。 |
| `DYNANAV_RTX_COMPLETE_SCAN` | `rtx_complete_scan`，整扫时序证书和发布端共用。`run_dynanav_native_exploration.sh` 和 `build_dynanav_fast_livo2.py` 均导出 `1`，另有 `test_dynanav_rtx_complete_scan.py` 覆盖。 |

`git grep -nE 'NAV_STOP_REQUEST|NAV_END_SIM' 0adcb1a -- src scripts tests experiments` 显示前者由 `experiment.py` 指向输出目录的 `stop_request.json`，暂停、控制与驻车现直接共用此文件。后者仅在 `control.py` 读取，已移除，沿用非交互指令接收 38 秒和时效检查 210 秒的原默认上限。外部自定义这两项不再生效。

`PROBE_RTF` 传递仿真实时率，`ISAAC_SIM_ROOT` 定位仿真安装目录。表面启动脚本的 `FASTLIVO_REPLAY_RELIABLE=1` 沿用原生订阅约定，`FASTRTPS_DEFAULT_PROFILES_FILE` 分别指定传输配置。它们没有参与材料判定或位姿决策。

## 本轮离线核验

- Python 3.12.3 运行 50 组相关单测，656 项全通过，含架构 5 项、表面导航 28 项和新增 18 项。编译、11 份启动脚本语法与 `git diff --check` 均通过。新进程只加 `src`，逐一导入连续面模块，检查未加载实验脚本、智能体、仿真与 ROS 包。另用 `src` 和单个 `continuous-surface-feedback` 目录加载离线回放，无需把两套重建脚本加入模块路径。
- `tests/regression` 共 60 项，通过 57 项。缺 CPU 版 USD 绑定，`FloorSessionRepair` 的全楼层幂等、失败回滚、非法楼层拒绝 3 项沿用基线跳过。按授权在本工作树临时目录逐字节核对回归副本，仅用 `0adcb1a` 的桥接头文件、实现和测试源编译快照测试，结束后清除临时副本。
- 用解析墙面与固定选择器对照 `0adcb1a` 的 `sweep`。136 帧决策和锚点逐项一致，2,700 对高频预测逐值一致。两条支廊分别连续拒接 219、351 帧，10 Hz 时前 5 帧保持，至第 15 帧权重归零，恢复支撑后单调回升。
- 三廊道测试覆盖近障、斜射、子图旋转与迟到掩码。1 米粗格中，2.65 米玻璃后的 6 米回波不能清空玻璃格。四帧双目标合成纹理保留近遮挡，末帧全查 39 点，分实例各查 15 和 24 点，空请求查 0 点。轨迹号和删除掩码相同。该对照没有测实际延迟或识别精度。
- 构造四个描述子均完美匹配的反例，两点在实体上，玻璃和镜面各一点。旧逻辑放行四点，新逻辑只保留两个实体点。复用历史宿主且回访视线被镜面挡住时，匹配数降到零。

```bash
PYTHONPATH=src python3 -B -m compileall -q -f src scripts tests experiments
PYTHONPATH=src:tests/unit python3 -B -m unittest test_architecture_guards test_surface_navigation \
  test_continuous_surface_runtime test_surface_trust test_surface_instance_flow
```

12 月 21–23 日四批资料已按授权裁减为报告、图表和配套证据。原包及重建输入已清理，不能据此原样重放。历史清理收据为数据卷 `runs/storage-maintenance/20261223T124947Z/REPORT.md`。本轮未访问原生检出目录，未重跑视觉补丁原生测试、Isaac Sim 行走或 2DGS 训练。未测修订后的实走误差。
