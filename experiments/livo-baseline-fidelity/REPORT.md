# FAST-LIVO2 单目参考更新与激光邻格对照

2026-12-16 · `fix/livo-baseline-fidelity` · 仓内 `main@20019d7` 移植版 · 仅本地研究

[任务书](../../docs/design/livo-baseline-fidelity/PLAN.md) · [原话](../../docs/design/livo-baseline-fidelity/原话.md) · [公共约定](../../docs/design/livo-baseline-fidelity/研究约定.md) · [追加登记](../../docs/design/livo-baseline-fidelity/ADDITIONAL.md)

**决策**　保留对照，暂不替换默认前端。单目参考维护确实被激活。Dynamic03 和 Dynamic01 均未看到位置和留出深度同时改善。邻格的量纲问题可以从源码确认，其改动对轨迹需要单独检验。

## 一、处理路径和可推翻假设

- [本地 processFrame](../../third_party/fast_livo2/fast_livo2_core/src/vio.cpp#L2255) 在单目更新状态后维护观测列表。`git grep -n updateReferencePatch -- third_party/fast_livo2/fast_livo2_core/{include,src}` 在父提交只有声明、定义、注释中的计时行。移植版 [README](../../third_party/fast_livo2/fast_livo2_core/README.md#L24) 已注明差异。[港大公开代码](https://github.com/hku-mars/FAST-LIVO2/blob/main/src/vio.cpp#L1693-L1697) 在维护地图点后调用重选。未从本地提交历史确定移植时的取舍原因。
- A 保留当前路径。单个观测先成为参考，多观测且缺失参考时已有光度比较。A 不等同于永远固定首帧。
- [B](../../third_party/fast_livo2/patches/reference-refresh.patch) 在普通单目路径、启用法向时接上维护函数。已初始化、未收敛、历史观测数大于 5 且本轮新增观测才参与。平面通过距离和协方差门后刷新法向。视角候选评分为不同帧间逐对 |NCC| 均值加视线余弦。参考变更影响后续帧，不回写本帧先验。
- [旧函数](../../third_party/fast_livo2/fast_livo2_core/src/vio.cpp#L1269) 缓存均值非零时，局部变量可能未赋值。相关性分子与两个分母也会跨配对累加。干预臂复用已有 calculateNCC，逐对计算。没有执行存在未定义行为的原函数。此处未引入平面重投影评分、有符号 NCC 或独立留出图块评分。0.5 m 根格只适配当前配置。
- [N](../../third_party/fast_livo2/patches/reference-normal-only.patch) 和 [P](../../third_party/fast_livo2/patches/reference-view-only.patch) 均叠加在 B 补丁上，分别只保留法向或参考重选。前者包含法向收敛导致的历史清理，后者分数也参与观测淘汰。两者会改变未来候选池，统计以点次计，不能拿切换次数当正确率。
- [C](../../third_party/fast_livo2/patches/metric-neighbor.patch) 主格点面失败后用世界点 p 的米坐标和中心 c±h/4 比较选择邻格。原逻辑用按 h 归一化、负值另减 1 的坐标做比较。[父提交](../../third_party/fast_livo2/fast_livo2_core/src/voxel_map.cpp#L1046) 仅诊断分支另算米制候选。BC 将 C 与 B 共同施加。主格边界和重算策略维持原样。
- 所有补丁只在数据卷构建副本中应用。同一可执行文件切换编译好的共享库，启动时读取进程的实际库路径并核对。源码差分与主线隔离，没有直接修改第三方源文件。

## 二、数据、指标和解释边界

- [回放器](replay.py) 同一 MCAP 原始序列化消息、记录顺序与传感器时戳，初始等待发布订阅全部发现。相机参数节点与前端独立，隔离 ROS 域。ROS 2 Jazzy，0.9 倍速，三 OpenMP 线程，四个逻辑 CPU，核号及发布延迟见各收据。并行跑各组，不作整机实时性结论。
- Dynamic03 为 56,903 条 IMU、2,846 扫、2,845 张图像，各完整组均输出 2,842 个激光状态和 2,842 个视觉后状态。Dynamic01 为 35,032 条 IMU、1,752 扫、1,751 张图像，各输出 1,748、1,747 个状态。发布输入相同用摘要核验。未逐条证明回调消费顺序。记录初始重力及输出时间，未把发布量等同于状态实际消费量。
- [评分](score.py) 对各自传感器时间有支撑的轨迹插值，相邻状态间隔上限 0.16 秒。以同一组参考时间进行无尺度 SE(3) 位置对齐，保留所有参考行，补充相邻不足 10 ms 且同位置只计首条的敏感性。1 秒位移为全局对齐后两时刻的世界系位移差，时间容差 0.05 秒。未用真值姿态，未验证真值与 IMU 的实际杆臂、时间偏移及 Dynamic01 独立外参。相邻行高度相关。
- [深度留出](depth.py) 从原始 ROS1 包每 15 帧取一张，得到室外 569 张、室内 351 张。前端仅用激光、IMU、彩色图像，不订阅此通道。按 T_CI = T_CL T_IL⁻¹，T_WC = T_WI T_CI⁻¹ 将较早深度生成的局部点云投影到约 1 秒和 3 秒后。正深度范围 0.4 至 6 米，按 4 像素网格取源点，同像素留最近深度。只比较目标有深度的点，报告共同可比源像素的绝对深度偏差中位数。该指标也受遮挡、动态、空洞、标定和设备共源影响，衡量短程视角一致性，不能代替完整静态重建真值。

## 三、首轮数字

Dynamic03 共同 2,590 个位置时刻，误差单位 mm。激光输出已经继承过往帧的视觉反馈。两列深度限定 A/N/P/B 共同源点。

| 组 | 刷新资格点次 | 法向变化 | 参考切换 | 激光 RMSE | 视觉后 RMSE | 短间隔去重 | 1 秒位移 | 深度 1 秒 | 深度 3 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A 仓内版 | 未记录 | — | — | 179.065 | 179.448 | 174.503 | 58.505 | 69.34 | 125.45 |
| N 法向 | 29,822 | 3,690 | 0 | 179.671 | 180.057 | 175.046 | 58.396 | 69.25 | 124.77 |
| P 参考 | 59,899 | 0 | 19,922 | 179.150 | 179.474 | 174.396 | 58.502 | 69.21 | 125.96 |
| B 联合 | 34,793 | 4,211 | 14,723 | 179.921 | 180.271 | 175.256 | 58.297 | 69.49 | 126.72 |

- 四组有 2,841 次视觉更新。前 12 秒独立预检 A/B 的轨迹相同，B 无重选资格。全程 A/B 前 166 行视觉后结果相同，随后分开。联合更新相对 A 的位置 RMSE 增大 0.823 mm，而 1 秒位移误差略降。按 B−N−P+A 的位置交互项约 +0.19 mm。去重后 P 和 A 次序翻转，不足以支持推广。
- 深度 1 秒各组覆盖约 42.07%，共同可比 1,895,067 点。3 秒约 16.76%，共同可比 732,253 点。长跨度的低覆盖要同时保留。
- Dynamic01 共同 52,015 个视觉后位置时刻。A→B 的视觉后位置 RMSE 145.245→145.421，1 秒位移 31.760→31.699。激光输出的共同 52,041 行为 143.015→143.055。B 发生 11,127 次参考切换与 314 次法向变化。1 秒深度共同 3,878,591 点，52.09→52.36，覆盖约 63.97%。3 秒共同 1,905,214 点，91.15→91.67，覆盖约 31.87%。

## 四、追加干预、重复和负对照

在 Dynamic03 的 A、B、C、BC 及两次复跑之间，统一使用 2,590 个位置时刻，以及 1 秒共同源点 1,890,019 个、3 秒共同源点 728,992 个。交集变化会影响深度指标，不能与上一表交叉相减。

| 组 | 视觉后 RMSE（mm） | 1 秒位移（mm） | 深度 1 秒（mm） | 深度 3 秒（mm） |
|---|---:|---:|---:|---:|
| A 原版 | 179.448 | 58.505 | 69.30 | 125.04 |
| B 联合 | 180.271 | 58.297 | 69.45 | 126.34 |
| C 米制邻格 | 180.137 | 58.543 | 69.30 | 125.42 |
| BC 两类同时改变 | 180.632 | 58.598 | 68.84 | 125.08 |
| A 复跑 | 179.352 | 58.530 | 69.21 | 124.76 |
| B 复跑 | 180.173 | 58.388 | 69.58 | 125.78 |

- C 相对 A 增加 0.689 mm，BC 相对 B 增加 0.361 mm。交互项 BC−B−C+A 约 −0.33 mm，组合仍未跑赢 A。C 实施 2,840 次视觉更新。需要核验实际进入第二候选的点、误关联与主格边界。本轮不把更多候选当作更多有效约束。
- 换用不同 CPU 组复跑，A 和 B 的各自输出时间戳完全相同，日志中初始重力也同为 (4.7258, 0.2675, −8.5925)。轨迹没有逐字节复现，A 首个差异在零起第 332 行，B 首行末位已不同。相同世界系下逐时刻位置最大差约 33.3 和 27.0 mm。B−A 首次 +0.823 mm，复跑 +0.821 mm。只有两次同序列重复，不能推断跨路线显著性。未追溯到首扫消费的完整 IMU 编号，不能据此断定初始化已经确定。
- 关闭图像后，A 和 B 在 Dynamic03 首 60 秒的纯激光惯性负对照输入摘要相同，均为 11,989 条 IMU、600 扫，输出 596 行激光位姿，逐字节一致。只说明该片段未检测到视觉以外的路径变化。

## 五、复现与检查

本轮数据卷目录为 `$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-baseline-fidelity/20261216-reference`。单组 receipt.json 保留实际核心、库摘要、输入和终止状态。variants.json、geometry.json、indoor.json 按组保存位置、深度和覆盖。manifest.json 关联收据、脚本和工作树差分。各组日志单独保留，未使用原始 ROS 包外的网络资产。

在工作树根运行，安装 ROS 2 Jazzy、现有消息依赖、系统 NumPy、SciPy、PyYAML、OpenCV 和 rosbags。第三、四参数可覆盖本地两份已构建的 ROS 传感器依赖前缀。复现脚本按组串行调度以防核号冲突，本次实际不同核上的各组部分并发，不能从墙钟差异推断算法的实时开销。首轮构建后为复现补充了纯 LIO 参数、额外组名并规范了补丁空白，已核对重新应用后的 C++ 源与运行副本一致。

```bash
source .env.local
source /opt/ros/jazzy/setup.bash
base="$PROJECT_DATA_ROOT/embodied-navigation"
out="$base/runs/livo-baseline-fidelity/$(date -u +%Y%m%dT%H%M%SZ)"
ex=experiments/livo-baseline-fidelity
findmnt -T "$base"
df -h "$base"
for stage in build depth pilot variants indoor geometry control score; do
    bash "$ex/reproduce.sh" "$out" "$stage" || exit 1
done
PYTHONPATH=src python3 -B -m unittest discover -s "$ex" -v
python3 -B "$ex/seal.py" "$out" "$PROJECT_DATA_ROOT"
```

- 脚本语法、四个补丁复原、两个 C++ 包构建、四项评分测试均通过。验证插值空洞、无尺度对齐、覆盖与去重、投影遮挡。
- 系统 Python 3.12，`PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit` 首次指定数据卷临时目录及单核时，启动器预算测试少收到一次调用。同一文件未修改，按常规临时目录重新运行该套件 11/11。四核重跑全套 1,447 项，1,437 通过、7 跳过、3 项既有 torch 导入错误，0 断言失败。vision-tools 环境重跑 test_proprio_joint_ekf.py 7/7。对应回归命令将 tests/unit 换成 tests/regression，57 通过、3 跳过。逐项输出保存在 qa 下。
- 单测跳过涉及 test_fk_ekf_causality_reset_and_imu_fallback、test_fk_ekf_end_to_end_loss_descent、test_go2_torch_np_and_torque_parity、test_motion_loss_descent、test_v2_causal_invariance_and_monotonic_covariance、test_v2_three_stage_training_smoke（缺张量库），test_frozen_policy_parity（冻结权重）。回归跳过 test_all_floors_session_only_idempotent_and_source_unchanged、test_failed_authoring_rolls_back_session_and_restores_edit_target、test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits（缺 CPU USD）。
- 下一阶段要在更多路线复测首扫 IMU 范围、图块独立留出误差、邻格命中后的实际关联真伪和匹配覆盖，另测动态、退化并存时的失败率。未接后端修订反馈或 Isaac 在线导航，当前没有合入建议。
