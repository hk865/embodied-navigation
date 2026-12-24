# 固定预算局部 BA 与增量热图反馈复核

2026-12-24 · `exp/slam-midterm-ba-frontend-feedback` · Wave 2D 第二轮

代码从 `ca4b3ac` 继续，起始检出 `3690362` 只多上一轮报告。第一轮增量实现 `ca3748c`，同轮收据核验 `2361871`，增加几何检验后的最终实测 `3c8e1b7`。下文称前者为“初版增量”，后者为“留出检验”。原始全树替换对照见 `git show 3690362:experiments/slam-midterm-ba-frontend-feedback/REPORT.md`。

**研究验收通过，暂不推广。** 保留门控增量臂作候选，外置臂作对照，淘汰初版按几何偏差大小优先替换的策略。走廊上 FIFO 门控臂的端差从初版增量的 45.30270 m 降至 0.50763 m。这个新结果与上一轮未配对的原生 0.508071 m 只在数值上接近。固定节拍两臂反而从约 0.44 m 增至 1.70 / 0.98 m。动态包最佳实验臂为自适应门控，在线 ATE 0.22367 m，仍比同源原生 0.17437 m 高约 28.3%。未选择跨轮逐格最优值拼表。

## 先核查三倍差异

**0.508071 m 与 1.653947 m 属于两份轨迹。** 读取同一份 `online.txt` 第 16–22 列原生位姿和第 2–8 列首发位姿，复算首帧逆乘末帧后与摘要逐项核对。下表为上一轮自适应外置臂，单位 m。

| 原收据与摘要 | 走廊轨迹 SHA-256 前缀 | 原生端差 | 外置端差 | 动态原生 ATE | 动态外置 ATE |
|---|---|---:|---:|---:|---:|
| `comparison`，`scores.log` | 7f3955f4756d | 0.508071 | 0.604140 | 0.173581 | 0.275684 |
| `single`，`single-summary.log` | 7f3955f4756d | 0.508071 | 0.604140 | 0.174371 | 0.225165 |
| `locked`，`locked-summary.log` | c7c7ee603f23 | 1.747421 | 1.653947 | 0.174371 | 0.225165 |

- 三份走廊记录的 2928 个相机戳全部相同。首次原生位置差为 6.92×10⁻¹⁹ m，在任何 BA 修订和换图之前已经出现。零起算第 128 帧首次超过 1 mm，末帧达 1.79434 m。外置臂换图、重锚均为零，逐帧满足 `T_WB = T_WO T_OB`。这排除了时间错位和回切导致本次“断崖”。不同启动产生首帧末位差异的底层原因仍未确定。
- 新 [配对入口](matrix.py)从上一轮 `locked` 固定每包 FIFO 外置臂前 16 个原生位姿和整数相机戳，只接受首次匹配者。未匹配的前缀正常关闭并存档，不读评分。新[核验器](audit.py)将冻结流、完整首发文件和原生轨迹摘要绑定到同一对照，跨轮拼接立即拒绝。[评分](score.py)另查两外置臂全程一致，各反馈臂至首次有效交换当帧与对应外置臂逐值一致。
- 两轮各六组每包均使用同一冻结流、配置与外参。Corridor02 为 58672 个 IMU 样本、2934 扫、2932 张取用图像，Dynamic03 为 56903、2846、2843。流摘要 `2738661b3968`、`99b2cc782e1b`，配置 `ce9b2c2892b8`。激光按末束可用时刻进入，保留首束戳及束时。相机每三张取一张。IMU 加速度转米每二次方秒。仅评分读取参考，`use_gps: false`。

## 实现与约束

- [固定十帧窗](../../src/embodied_navigation/localization_mapping/midterm_map/native/window.hpp)每五个有效曝光取一帧，至多 4096 点。FIFO-10 用最近十帧。Adaptive-Covis-Parallax-Anchor 在 36 帧内按 1 m 共视格累计 `1 + 3 min(1, sin θ / 0.30)`，θ 是两原点到格心的视线夹角。保留最近三帧、退化前良态锚点，跨队列驻留最多 37 帧。匹配少于 20 或法线二阶矩最小特征值低于 0.025 进入退化，达到 0.04 恢复。
- [联合解算](../../src/embodied_navigation/localization_mapping/midterm_map/native/bundle.cpp)固定锚点或最老帧，联合原生边和定向平面，单轮建簇、至多四步。至少 12 簇、代价下降、每节点平移和转角改变量不超过 8 cm 和 0.035 rad 才接受。窗口预算与航程无关。外部日志、记忆账本和原生热图不计入窗口常量内存。
- [臂 1](replay.cpp)只对外提供左校正。臂 2 每四个关键帧检查局部写图，要求满窗、BA 接受、0.22 m 格内跨帧复见，本帧支撑至少 200 点且至少 20%。臂 3 同节拍，额外使用上轮原有门槛授权写图。漂移 (3.5, 25] cm、旋转小于 0.05236 rad、三个良态关键帧连续支撑，间隔小于 0.9 s，漂移变化小于 15 mm、方向余弦大于 0.94、转角变化小于 0.005 rad，成功写图冷却 10 s。三臂均取消硬复位。
- [补丁 0022](../../third_party/fast_livo2/patches/0022-local-feedback.patch)复用补丁 0013 的原生 `HotSwapChannel` 单槽双缓冲。候选回到当前原生系，在原表仅换已有平面根，每次最多 128 个。校验整对已完成、来源帧、版本、指针及宿主。未涉及的激光根和 `feat_map` 历史保留。只在相交视觉桶中，对旧面支持而新面不支持的点绑定原生 `VisualPatchRef` 并逐点失效，清理匹配缓存和借用指针。优先核对实际参考图块，未选参考才回退最早观测。面归属按空间和残差判定，未声称恢复了历史邻根匹配的完整谱系。
- 初版增量在新面样本数不小于旧面时，按法向中心偏移相对合并方差排序。大偏移也可能来自交叉面。留出检验保留超出中心合并标准差的条件，增加法向绝对余弦至少 0.9。建候选树时剔除当前帧，重叠支撑区须有至少六个当前帧点，按点面均方误差正增益排序。当前帧仍参与 BA、复见投票和原生估计，只从候选面拟合留出。
- [修订桥](revision_bridge.py)在每次 BA 接受时递增 `pose_revision`。原生端直接向既有 `FourDEmbodiedLoop.step` 同步交付 `T_WO`、`T_WB` 和整数曝光戳。读取实际 `SubmapPoseEvent`、记忆前缀、检索图、体素索引、桥接和运行时版本后才确认。单条握手，无第二条地图队列。热图使用同一版本，可跳过无更新的代次。
- [连续发布](publication.hpp)在最新已交付相机状态副本上调用原生 `prop_imu_once`，重放已收到的后续 IMU，再按每个新 IMU 戳首发一次。参考 `8712f67` 的 `MotionContinuity`，用末速度和去偏角速度推进上次发布，残差保留系数为 `exp(-Δt/0.05)`，旋转沿最短弧插值。锚点超过 250 ms 停发。关闭原生独立定时线程，按传感器时钟回放，未测实时控制器和墙钟传输延迟。上轮 Go2 的 8.24 mm 属于另一批数据。

## 评分边界

下表 F 为 FIFO-10，A 为自适应，数字表示臂。两包六组约 10 Hz 的原生首发姿态均以 IMU 原点计。Dynamic03 是 2594 个去重 RTK 位置，全程无尺度刚体对齐，ATE 为三维位置均方根。Δ1、Δ5 为世界系 1 / 5 s 位移差均方根，仅作 RPE 代理。未补 GNSS 杆臂，缺口超过 0.25 s 不插值、不跨段。匹配 2840 帧，覆盖 99.91%，2830 / 2790 对。

Corridor02 仅有首末 ArUco 相对变换，无法计算逐时刻 ATE 和 1 / 5 s RPE。端差用首帧逆乘末帧与参考直接比较，未补标记相机至 IMU 外参。60–115 s 段取 548 个相邻位移，步长受真实运动影响。所有评分的数值只在各自口径内对照。

## Online · 相机配对首发

按首次发布的测量时刻计分。原生行在同一外置记录中直接读取未校正位姿，初版增量列用于比较本轮前后两次实现。

| 窗臂 | Dynamic03 ATE / Δ1 / Δ5 m | Corridor02 端差 m / ° | 段步长 P95 / 最大 m | 初版增量动态 ATE / 走廊端差 m |
|---|---|---|---|---|
| 原生 | 0.17437 / 0.05147 / 0.08899 | 1.74742 / 37.68679 | 0.10350 / 0.12960 | 0.17437 / 1.74742 |
| F1 | 0.29043 / 0.05174 / 0.09115 | 1.63076 / 37.13265 | 0.10319 / 0.12960 | 0.29043 / 1.63076 |
| A1 | 0.22516 / 0.05317 / 0.09170 | 1.65395 / 37.46561 | 0.10350 / 0.12960 | 0.22516 / 1.65395 |
| F2 | 0.33198 / 0.05199 / 0.09087 | 1.69753 / 37.40024 | 0.10189 / 0.11632 | 0.27485 / 0.43819 |
| A2 | 0.25684 / 0.05322 / 0.09062 | 0.98245 / 37.75296 | 0.10513 / 0.12383 | 0.27404 / 0.43869 |
| F3 | 0.25644 / 0.05199 / 0.08991 | 0.50763 / 37.54494 | 0.10334 / 0.11382 | 0.26937 / 45.30270 |
| A3 | 0.22367 / 0.05297 / 0.08976 | 0.96235 / 37.89538 | 0.10470 / 0.11933 | 0.22266 / 2.71368 |

## Final · 末次局部修订

关键帧取最后一次局部优化，非关键帧插值相对首发的左修正，平移线性、旋转球面插值，尾端保持。首末值不变，端差与 Online 相同。未做全局 BA。

| 窗臂 | Dynamic03 ATE / Δ1 / Δ5 m | Corridor02 端差 m / ° | 段步长 P95 / 最大 m | 初版增量动态 ATE / 走廊端差 m |
|---|---|---|---|---|
| F1 | 0.29059 / 0.05175 / 0.09086 | 1.63076 / 37.13265 | 0.10395 / 0.13058 | 0.29059 / 1.63076 |
| A1 | 0.22416 / 0.05258 / 0.09277 | 1.65395 / 37.46561 | 0.10456 / 0.12948 | 0.22416 / 1.65395 |
| F2 | 0.33172 / 0.05174 / 0.09087 | 1.69753 / 37.40024 | 0.10183 / 0.11651 | 0.27454 / 0.43819 |
| A2 | 0.25682 / 0.05232 / 0.09032 | 0.98245 / 37.75296 | 0.10533 / 0.12396 | 0.27370 / 0.43869 |
| F3 | 0.25607 / 0.05176 / 0.08993 | 0.50763 / 37.54494 | 0.10290 / 0.11475 | 0.26920 / 45.30270 |
| A3 | 0.22282 / 0.05207 / 0.08858 | 0.96235 / 37.89538 | 0.10509 / 0.11926 | 0.22391 / 2.71368 |

## Online · IMU 时钟上的控制消费口径

[逐样本复算](stream_metrics.py)核对锚点年龄、版本、原生传播、左校正、速度外推和旋转递推。C、D 分别为走廊和动态包。每臂各输出 58588 / 56839 个样本，平均 200.00 / 199.98 Hz，锚点最大年龄 199.88 / 201.78 ms。未校正原生传播在 Dynamic03 的 ATE 为 0.17444 m，Corridor02 端差 1.74809 m。前后步长指同一传播和左校正目标在平滑前后的相邻位移。

| 窗臂 | 动态 ATE / Δ1 / Δ5 m | 走廊端差 m | C 最大步长前 / 后 mm | D 最大步长前 / 后 mm |
|---|---|---|---|---|
| F1 | 0.29025 / 0.05299 / 0.09183 | 1.63207 | 59.16 / 10.79 | 52.67 / 8.65 |
| A1 | 0.22502 / 0.05411 / 0.09220 | 1.65508 | 63.90 / 11.16 | 52.67 / 9.17 |
| F2 | 0.33179 / 0.05310 / 0.09151 | 1.69804 | 56.39 / 11.57 | 34.49 / 8.21 |
| A2 | 0.25665 / 0.05419 / 0.09121 | 0.98205 | 42.85 / 10.88 | 54.48 / 10.10 |
| F3 | 0.25626 / 0.05307 / 0.09050 | 0.50784 | 49.47 / 11.09 | 44.46 / 8.65 |
| A3 | 0.22367 / 0.05389 / 0.09033 | 0.96255 | 47.08 / 12.06 | 71.43 / 11.51 |

## 换图、修订和掉点

两包合计确认 6900 次位姿修订。热图实际提交 474 次、空增量 131 次，替换 15048 个根，硬重锚 0 次。最慢交换 19.672 μs，达到或超过 1 ms 的有 0 次。准备与旧根释放在交换区外同步执行，关键帧中端总耗时最高 905.74 ms。该峰值在动态 A3 零起算第 328 个关键帧出现，当次未换图，选帧与 BA 合计 15.78 ms，其余同步等待、清图和调度耗时无法再拆分。准备与回收分位数仅取实际换图事件。回放负载包含并发测试，不能据此保证生产环境的实时尾延迟。

每臂 C、D 分别得到 2928 / 2840 个配对位姿，视觉实际更新 2927 / 2839 次，只有首次曝光未更新。相机起始各 4 / 3 帧、IMU 起始各 84 / 64 个样本未发位姿。按冻结源戳核对，启动后相机轨迹和 IMU 发布均无内部或尾部缺口。“失效 / 保留”只计选中根内各次检查的视觉点，累计失效 4074、保留 113573，未按全程唯一点去重。峰值 RSS 含原生热图。

| 组 | 修订 / 驻留峰值 / 重激活 | 实换 / 空 | 根 / 失效 / 保留 | 交换 P95 / 最大 μs | 准备 / 回收 P95 ms | 总 P95 / 最大 ms | RSS MiB |
|---|---|---|---|---|---|---|---|
| CF1 | 584 / 10 / 0 | 0 / 0 | 0 / 0 / 0 | — | — | 10.15 / 12.84 | 1333 |
| CA1 | 584 / 37 / 195 | 0 / 0 | 0 / 0 / 0 | — | — | 11.58 / 16.68 | 1347 |
| CF2 | 584 / 10 / 0 | 140 / 4 | 6875 / 1970 / 50744 | 9.589 / 19.672 | 27.71 / 0.95 | 34.40 / 46.13 | 1344 |
| CA2 | 584 / 37 / 203 | 140 / 4 | 6305 / 1748 / 47991 | 8.771 / 13.727 | 28.01 / 0.99 | 34.83 / 44.48 | 1350 |
| CF3 | 584 / 10 / 0 | 2 / 0 | 86 / 17 / 668 | 9.705 / 10.035 | 26.59 / 0.76 | 18.14 / 34.00 | 1331 |
| CA3 | 584 / 37 / 205 | 5 / 0 | 287 / 95 / 1909 | 7.026 / 7.124 | 30.06 / 0.78 | 20.03 / 38.68 | 1351 |
| DF1 | 566 / 10 / 0 | 0 / 0 | 0 / 0 / 0 | — | — | 21.91 / 93.00 | 3195 |
| DA1 | 566 / 36 / 950 | 0 / 0 | 0 / 0 / 0 | — | — | 27.96 / 69.16 | 3202 |
| DF2 | 566 / 10 / 0 | 102 / 38 | 1052 / 158 / 8449 | 6.188 / 10.250 | 77.50 / 5.81 | 78.33 / 547.14 | 3202 |
| DA2 | 566 / 36 / 936 | 71 / 69 | 363 / 74 / 3191 | 6.258 / 8.241 | 59.32 / 5.23 | 81.90 / 230.69 | 3211 |
| DF3 | 566 / 10 / 0 | 9 / 11 | 66 / 11 / 519 | 4.198 / 4.359 | 75.39 / 5.50 | 74.16 / 245.89 | 3195 |
| DA3 | 566 / 36 / 926 | 5 / 5 | 14 / 1 / 102 | 1.921 / 1.973 | 45.47 / 4.35 | 71.57 / 905.74 | 3212 |

与上一轮 `locked` 相比，本轮两包四份外置 `online.txt` 全部字段逐值一致。两轮与固定参考前缀一致所需的尝试次数，按 F1、A1、F2、A2、F3、A3 排列。初版增量为 C 1/1/1/1/1/1，D 1/1/1/1/1/1。留出检验为 C 1/1/1/2/1/1，D 5/1/2/4/1/6。留出检验的两包外置原生全程一致，另八项截至首次实换帧的原生对照也逐值一致。每种配置只取首份配对样本，不推断跨启动的统计优势。

## 追查走廊 F3 的反向运动

初版增量 F3 在 35.53 / 47.54 s 两次换图后进入弱约束区，第三次换图前已偏离 F1 原生轨迹约 20.8 m。按[原生前后状态](velocity_audit.py)逐曝光核对日志，零起算 545→665 帧即 54.544→66.552 s。沿原生 x 轴累计各阶段的速度变化，单位 m/s。最后一列是同期与各自 F1 原生位置的距离。

| 实现 | 起始 / 结束速度 | 传播 / 激光 / 视觉增量 | 起始 / 结束位置差 m |
|---|---|---|---|
| 初版增量 F1 | 0.8845 / 0.7372 | -0.2158 / -0.3333 / 0.4018 | 0.0000 / 0.0000 |
| 初版增量 F3 | 0.8914 / -2.7869 | -0.5764 / -6.6558 / 3.5538 | 0.0081 / 13.0294 |
| 初版增量 A3 | 0.8919 / 0.8595 | -0.1477 / 0.0450 / 0.0704 | 0.0064 / 1.1727 |
| 留出检验 F1 | 0.8845 / 0.7372 | -0.2158 / -0.3333 / 0.4018 | 0.0000 / 0.0000 |
| 留出检验 F3 | 0.9124 / 0.9183 | -0.1198 / 1.4459 / -1.3202 | 0.0051 / 1.0932 |
| 留出检验 A3 | 0.9667 / 0.8502 | -0.1458 / 1.6523 / -1.6230 | 0.0101 / 1.0156 |

初版增量的主要负向速度变化发生在激光更新，视觉净抵消一部分。采样窗内没有硬换系。高频连续化能压低位置突跳，不能修复上游方向错误。新旧平面法向、留出残差、排序和参考图块选择同时变动，无法把改善单独归因给其中一项，也未确定某个具体错配面。两个版本各独立复跑 F3 一次，原生与外置合档、高频档、修订档分别逐字节相同，交换帧完全一致。

## 验收与边界

- 本地 `3c8e1b7`，系统 Python 3.12.3、GCC 13.3、ROS 2 Jazzy。执行 `PYTHONPATH=src python3 -B -m compileall -q src scripts tests experiments/slam-midterm-ba-frontend-feedback` 退出 0。七个指定文件逐个检查模块、类、函数文档字符串与行注释的中文字符，原 22 项已补齐。未借用外部自动门禁的执行结果。
- `PYTHONPATH=src python3 -B -m unittest -v tests.unit.test_architecture_guards tests.unit.test_midterm_feedback tests.unit.test_midterm_m3dgr tests.unit.test_midterm_map_bridge tests.unit.test_midterm_audit tests.unit.test_midterm_revision tests.unit.test_midterm_stream` 共 36 / 36，含架构 5、跨轮身份与增量 3、运行时 4、高频 4。测试需要本机允许本地进程套接字。
- `PYTHONPATH=src python3 -B -m unittest discover -s tests/regression -v` 57 通过、3 项 CPU USD 缺失跳过，0 失败。跳过 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。
- `PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v` 1468 / 1478 通过，7 跳过，3 项 `test_proprio_joint_ekf` 缺 `torch` 导入错误，0 断言失败。与 `ca4b3ac` 和 `2e4e5f9` 逐名核对，未新增失败或跳过。系统环境跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。Python 3.11.17、PyTorch 2.8.0 环境执行 `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$VISION_PYTHON" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py' -v`，28 通过，仅冻结策略权重对照跳过。
- [原生测试](../../tests/native/dynanav_lio/test_local_feedback.cpp)与其余可独立构建目标共 8 / 8。验证原生五份状态与全协方差不变、视觉与邻根保留、增量冲突拒绝、同帧交换、旧面胜出、单束不足和相交垂直面拒绝。`git ls-tree -r --name-only ca4b3ac | grep multicamera_shadow.hpp` 零命中，`git grep -n multicamera_shadow.hpp ca4b3ac -- tests/native` 命中两个测试和一个工具。历史 `dynanav_multicamera_shadow_native` 和 `dynanav_visual_snapshot_native` 缺此头文件，未运行。
- 本轮仅复跑两个真包，没有重开 Isaac、重做 Go2 或修改默认启动器。Go2 留存材料和只读复评限制见上轮报告。所有本轮代码和报告在指定分支本地提交，未推送。评审和部署仍需用户独立决定。

## 收据与复现

数据卷 `runs/slam-midterm-ba-frontend-feedback/20261224T082305Z/` 为本轮根。初版增量在根下，留出检验在 `holdout/`。分别保留 `locked/manifest.json`、`locked/scores.json`、逐臂 `receipt.json` 和 `agent_revisions.txt`、`velocity.json`、`repeat/manifest.json`、`verified/ctest.log`、`tests-focused.log`、`unit.log` 及 `regression.log`。根下 `origin.json` 复核上轮身份，`manifest.json` 汇总 SHA-256、覆盖、测试与报告。数据卷原件未另行备份。

原生库使用上轮数据卷 `verified/check` 的暂存副本，在新目录逆序退补丁，再与其 `source_stage.json` 中的 84 份原始摘要逐个核对。共享库只需底座与 0023。0022 仅新增回放头文件，应用全补丁后比对 core 除这一头文件以外完全相同，再把头文件装入本轮独立安装前缀。初版与留出检验的共享库摘要相同，均为 `10a5c82d6870`。两版回放程序分别为 `314ed5bad223`、`b4d4f96b291f`。

以下在指定检出根使用 Bash，传入 ROS 2 安装前缀 `ROS_PREFIX`、新建批次名 `RUN_ID` 与原有数据根。复用上述已校验的未打补丁副本和上轮相同的冻结输入。若重新生成传感器流，需要原包收据和安装 rosbags、OpenCV 的 Python 3.12，见 [转流入口](m3dgr.py)。不同转换脚本摘要的收据不能混用。

```bash
set -e
D="$PROJECT_DATA_ROOT/embodied-navigation"
U="$D/runs/slam-midterm-ba-frontend-feedback"
findmnt -T "$U"
df -h "$U"
E=experiments/slam-midterm-ba-frontend-feedback
N=third_party/fast_livo2
H="$U/$RUN_ID"
B="$H/verified"
F="$B/install/ros"
mkdir -p "$B" "$H/roslog"
cp -a "$U/20261224T082305Z/verified/source-base" "$B/source-base"
cp "$N/patches/0022-local-feedback.patch" "$B/source-base/$N/patches/"
source "$ROS_PREFIX/setup.bash"
P="$D/build_cache/native_validation_20261108T124116Z/project/install/ros"
M="$D/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
export PYTHONPATH="src:$PYTHONPATH" ROS_LOG_DIR="$H/roslog"
export AMENT_PREFIX_PATH="$F:$P:$M:$AMENT_PREFIX_PATH" LD_LIBRARY_PATH="$F/lib:$M/lib:$P/lib:$LD_LIBRARY_PATH"
python3 -B -c 'import sys; from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source as stage; stage(*sys.argv[1:])' "$B/source-base/$N" "$B/active"
args=("-DCMAKE_INSTALL_PREFIX=$F" "-DCMAKE_PREFIX_PATH=$F;$P;$M;$ROS_PREFIX" -DCMAKE_BUILD_TYPE=Release "-DPython3_EXECUTABLE=$(command -v python3)")
cmake -S "$B/active/source/$N/fast_livo2_core" -B "$B/patched" "${args[@]}"
cmake --build "$B/patched" --parallel 5
cmake --install "$B/patched"
cmake -S "$E" -B "$B/replay" "${args[@]}"
cmake --build "$B/replay" --parallel 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B "$E/matrix.py" "$B/replay/replay" "$U/m3dgr" "$H/locked" --workers 6 --reference "$U/locked"
python3 -B "$E/score.py" "$U/m3dgr" "$H/locked"
python3 -B "$E/velocity_audit.py" "$H/locked/Corridor02"
cmake -S tests/native/dynanav_lio -B "$B/test" "${args[@]}"
cmake --build "$B/test" --parallel 3 --target test_dynanav_{lio,post_vio,ouster,sync_observation,same_pair,complete_scan} test_multicamera_joint test_local_feedback
mkdir -p "$B/test-run"
DEMO_RUN_DIR="$B/test-run" ROS_AUTOMATIC_DISCOVERY_RANGE=OFF ctest --test-dir "$B/test" -R '^dynanav_(lio|post_vio|ouster|sync_observation|same_pair|complete_scan|multicamera_joint|local_feedback)_native$' --output-on-failure
```
