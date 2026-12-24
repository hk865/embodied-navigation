# 固定十帧局部 BA 与前端反馈同输入对照

2026-12-24 · `exp/slam-midterm-ba-frontend-feedback` · 父提交 `2e4e5f9` · 原生实现 `61fae49` · 评分与验收 `ca4b3ac`

**结论为 BLOCKED。** 两个真包的 12 组全部完成，外置发布保留为实验对照。当前自适应窗在动态序列上优于 FIFO 外置臂，但两窗都劣于同一原生轨迹。两种反哺都加大了走廊端点偏差。淘汰本轮两种反哺参数及热图替换策略，暂不转功能分支。Go2 留存材料仅够复评旧轨迹与选帧几何，无法做新三臂回放。

## 冻结输入与可比范围

沿用 `8712f67` 的教训。其 D 趟无门限逐帧回切曾达 927.95 mm，Go2 行走外置校正加 200 Hz 传播为 83.44 → 8.24 mm。本轮主表在约 10 Hz 的相机配对结束时打点，`imu_rate_odom: false`，不复用这些数字作为新结果。仅参考 `e9c4e1c` 的入廊锚点思路。

| 序列 | 原包 SHA-256 前缀 | 冻结流前缀 | IMU / 整扫 / 取用图像 | 有效帧 / 关键帧 | 时长 |
|---|---|---|---|---|---|
| Corridor02 | f6ac8ab3e82f | 2738661b3968 | 58672 / 2934 / 2932 | 2928 / 586 | 292.924 s |
| Dynamic03 | a54b687a924e | 99b2cc782e1b | 56903 / 2846 / 2843 | 2840 / 568 | 284.157 s |

[一次转流](m3dgr.py)核验原包收据。按末束可用时刻排序，激光首束纳秒戳，保留束时和线号，转成原生可读的 32 字节点。加速度乘 9.80665，每三张取一张灰度图。[同一外参和配置](m3dgr.yaml)摘要 `ce9b2c2892b8`，`use_gps: false`。两窗三臂按相同相机时戳输出 IMU 原点姿态。原包的参考文件只在转流完成后归档，回放进程只接收传感器流和配置。

- [选帧器](../../src/embodied_navigation/localization_mapping/midterm_map/native/window.hpp)每五帧取一次，最多 4096 点，每四点取一做 1 m 体素索引。FIFO-10 保留最近十帧。Adaptive-Covis-Parallax-Anchor 保留最近三帧和退化前最后一帧，余位按共视格累计 `1 + 3 min(1, sin θ / 0.30)`，θ 为两原点指向格心的夹角。纯原地转动无视差加分。候选队列 36，另可跨队列钉住一帧，优化窗始终至多十帧。
- 用点面匹配法线二阶矩的最小特征值衡量弱轴。少于 20 个匹配或该值低于 0.025 进入退化，到 0.04 恢复。退化时钉住良态帧并禁止整次重锚。该判据保护平移弱轴，未单独诊断旋转退化。
- [局部解算](../../src/embodied_navigation/localization_mapping/midterm_map/native/bundle.cpp)复用现有定向平面 BA，在 1 m 格内每帧至少六点，联合平面与按时间缩放信息的原生里程计边。重锚后把里程计还原到连续起始系。固定锚点或最老帧，建簇一轮、内迭代至多四步。须有至少 12 簇、代价下降、单节点更新不超过 8 cm 和 0.035 rad。两包每臂各接受 584、566 次。
- [原生回放](replay.cpp)的臂 1 只输出 `T_WO` 和 `T_WB = T_WO T_OB`，保留原生状态与地图。臂 2 在原生系建第二套图，0.22 m 格至少两帧复见，满窗、解算接受且当前支撑至少 200 点及 20% 才可每四个关键帧提交一次。复见只能过滤单帧物体。新激光树重查同戳激光法线，用该帧原图重建视觉参考，两图在整对处理完毕后一起交换。
- 臂 3 同节拍，额外要求机身漂移在 (3.5, 25] cm、旋转小于 0.05236 rad，连续三个良态关键帧均合格，相邻间隔小于 0.9 s，漂移向量差小于 15 mm、方向余弦大于 0.94、转角差小于 0.005 rad。提交后冷却 10 s。[补丁 0022](../../third_party/fast_livo2/patches/0022-local-feedback.patch)在单所有者帧边界持锁切换地图与五份状态，同步更新速度、重力、19 维协方差及交叉项、去畸变历史和视觉参考。右扰动姿态误差、机体系偏置与曝光不变，外部校正归一。
- [补丁 0023](../../third_party/fast_livo2/patches/0023-vio-patch-support.patch)参考 `8712f67` 的视觉采样层边界与空观测增益处理，另修复未采用图像块的分配。三臂共用。两个补丁均经 `fast_livo2_source.py` 在暂存副本应用。默认导航入口未启用实验回放的反馈调用。

## 配对与评分

探查轮曾发生重锚后旋转失去正交性、候选被拒。改用归一化四元数和机身原点计算校正，原始探查收据保留在 `first/`、`paired/`。正式矩阵 `comparison/` 在固定稠密代数线程后仍有首帧约 10⁻¹⁸ 量级差异，外置两窗原生位置全程差的均方根达 1.62339 m 和 0.02012 m。另限单线程复跑 `single/` 仍出现差异，根因未定。两轮未经配对的结果不作臂间裁决。

[配对](pair.py)固定正式矩阵每包首个 FIFO 外置臂，比较首 16 个原生位姿和相机戳，复用匹配者，余者按首次前缀一致接受，未按误差选轨迹。走廊自适应 1、2 臂各在第 1、3 次补跑配对，动态对应两臂均第 1 次。其余八组直接复用。未匹配短轨保留在 `locked/attempts/`。原生二进制与库摘要分别为 `d0e0fc87ad03`、`4ff09e95ab4b`。

[评分核验](score.py)逐组校验完整流计数、文件摘要、相机戳、窗口预算和校正合成。两包两窗外置原生位姿全程逐值相同，臂 1、2 截至首次换图均相同 56 帧，臂 2、3 首次重锚前分别相同 135 / 195 帧和 295 / 255 帧。以上十项核验全部通过。每格只取一份配对轨迹，不能据此推定跨启动稳定性。

[评分口径](m3dgr_metrics.py)统一用米和度。Dynamic03 的 2594 个去重 RTK 位置没有可用姿态，ATE 为全程无尺度刚体对齐后的三维位置均方根。Δ1、Δ5 是世界系 1 s、5 s 位移差均方根，仅作 RPE 代理，未补 GNSS 杆臂。超过 0.25 s 空档不插值、不跨段。匹配 2840 帧，覆盖 99.91%，2830 / 2790 对。

Corridor02 仅有首末 ArUco 相对变换，无法计算逐时刻 ATE 和 1 / 5 s RPE。表中端差是首帧逆乘末帧与参考变换直接比较的平移差范数和旋转差角，未补标记相机与 IMU 外参，不能解读为精确漂移。首扫后 60–115 s 取 548 个相邻步长，最大时间间隔 0.10159 s。步长反映输出连续性，也受实际运动影响。

## 真包 Online

每帧只读首次发布。两张真包表的 Dynamic03 三列依次为 ATE / Δ1 / Δ5，单位 m。Corridor02 给出端差和退化段步长。原生行直接取外置臂未施加校正的同一轨迹。

| 窗 / 臂 | Dynamic03 三列 | Corridor02 端差 m / ° | 段内步长 P95 / 最大 m |
|---|---|---|---|
| 原生 | 0.17437 / 0.05147 / 0.08899 | 1.7474 / 37.69 | 0.10350 / 0.12960 |
| FIFO / 1 | 0.29043 / 0.05174 / 0.09115 | 1.6308 / 37.13 | 0.10319 / 0.12960 |
| 自适应 / 1 | 0.22516 / 0.05317 / 0.09170 | 1.6539 / 37.47 | 0.10350 / 0.12960 |
| FIFO / 2 | 0.48818 / 0.05271 / 0.09577 | 2.7399 / 39.18 | 0.10075 / 0.11034 |
| 自适应 / 2 | 0.41205 / 0.05440 / 0.09560 | 3.3527 / 40.88 | 0.09969 / 0.13912 |
| FIFO / 3 | 0.40206 / 0.05274 / 0.09486 | 2.6802 / 39.30 | 0.09977 / 0.11877 |
| 自适应 / 3 | 0.47699 / 0.05396 / 0.09618 | 3.4864 / 40.63 | 0.09877 / 0.11171 |

## 真包 Final

每个关键帧取其末次局部优化结果，向非关键帧插值相对首发的左修正，平移线性、旋转球面插值，末段保持。本轮只做局部修订，首末位置未变，故端差相同。

| 窗 / 臂 | Dynamic03 三列 | Corridor02 端差 m / ° | 段内步长 P95 / 最大 m |
|---|---|---|---|
| FIFO / 1 | 0.29059 / 0.05175 / 0.09086 | 1.6308 / 37.13 | 0.10395 / 0.13058 |
| 自适应 / 1 | 0.22416 / 0.05258 / 0.09277 | 1.6539 / 37.47 | 0.10456 / 0.12948 |
| FIFO / 2 | 0.48797 / 0.05256 / 0.09594 | 2.7399 / 39.18 | 0.10063 / 0.11035 |
| 自适应 / 2 | 0.41091 / 0.05399 / 0.09576 | 3.3527 / 40.88 | 0.09962 / 0.13921 |
| FIFO / 3 | 0.40128 / 0.05259 / 0.09497 | 2.6802 / 39.30 | 0.09961 / 0.11878 |
| 自适应 / 3 | 0.47529 / 0.05375 / 0.09658 | 3.4864 / 40.63 | 0.09900 / 0.11152 |

## 预算、退化与交换

C、D 分别表示 Corridor02、Dynamic03。F 为 FIFO，A 为自适应。驻留是局部窗持有的关键帧峰值。各计时列单独取分位数，选帧含抽点与法线统计，准备含复见过滤和两图构建，回收含旧图释放。总耗时为关键帧中端处理，未计入原生 LIO / VIO 和磁盘输入。

| 组 | 弱 / 钉扎 / 重激活 / 驻留 | 选帧 / BA P95 ms | 换图 / 重锚 | 交换 P95 / 最大 μs | 准备 / 回收 P95 ms | 总 P95 / 最大 ms | 进程峰值 MiB |
|---|---|---|---|---|---|---|---|
| C F1 | 202 / 0 / 0 / 10 | 0.78 / 8.20 | 0 / 0 | — | — | 8.90 / 12.97 | 1330 |
| C A1 | 202 / 202 / 195 / 37 | 4.54 / 15.18 | 0 / 0 | — | — | 20.78 / 92.39 | 1356 |
| C F2 | 197 / 0 / 0 / 10 | 0.77 / 6.41 | 144 / 0 | 3.117 / 5.356 | 42.00 / 5.26 | 44.14 / 62.02 | 244 |
| C A2 | 197 / 197 / 196 / 37 | 4.02 / 12.67 | 144 / 0 | 4.581 / 9.656 | 78.14 / 10.34 | 72.82 / 235.02 | 254 |
| C F3 | 196 / 0 / 0 / 10 | 0.75 / 6.27 | 144 / 3 | 3.534 / 10.021 | 42.12 / 5.09 | 46.64 / 60.52 | 237 |
| C A3 | 203 / 203 / 168 / 37 | 2.77 / 11.39 | 144 / 3 | 3.021 / 8.445 | 52.24 / 6.40 | 53.57 / 160.06 | 252 |
| D F1 | 0 / 0 / 0 / 10 | 1.89 / 42.26 | 0 / 0 | — | — | 45.82 / 165.18 | 3193 |
| D A1 | 0 / 0 / 950 / 36 | 3.63 / 9.56 | 0 / 0 | — | — | 13.18 / 18.29 | 3206 |
| D F2 | 0 / 0 / 0 / 10 | 2.73 / 25.76 | 140 / 0 | 4.869 / 5.865 | 85.57 / 80.07 | 131.01 / 479.69 | 342 |
| D A2 | 0 / 0 / 938 / 36 | 2.79 / 5.59 | 140 / 0 | 1.789 / 7.288 | 21.15 / 19.80 | 43.19 / 49.06 | 348 |
| D F3 | 0 / 0 / 0 / 10 | 2.05 / 27.90 | 140 / 11 | 9.216 / 21.678 | 76.69 / 70.65 | 131.37 / 597.55 | 343 |
| D A3 | 0 / 0 / 965 / 36 | 3.04 / 5.74 | 140 / 11 | 4.547 / 9.931 | 23.98 / 23.58 | 46.90 / 55.53 | 355 |

- 1136 次交换全部小于 1 ms，换入视觉体素最少 6 个。28 次重锚均在非退化帧，发布轨迹跨重锚帧的单步位移最大 0.1012 m。走廊四个反哺组在退化时仍各换图 49、49、49、50 次。门控只保护复位，局部双图仍可改变后续匹配。外置自适应最长连续 111 个弱关键帧，选定段中 101 个弱帧全部钉住，未显示端点优势。
- 由于原生平面编号及诊断上下文跨实例共享，准备和回收在交换区外同步执行。关键帧中端总耗时最高 597.55 ms，不能据此宣称实时无阻塞。并发与补跑负载不同，不作细粒度加速归因。每次只遍历有上限的候选、点和求解变量，4000 帧用例覆盖长廊淘汰。进程峰值还包含原生热图，外置臂最高约 3.13 GiB。未证明整个前端恒定内存。
- 相对 FIFO 外置，自适应外置在动态包在线 ATE 降约 22.5%，但两项位移误差均上升，且 ATE 比原生高约 29.1%。重锚相对纯图在 FIFO 有改善，在自适应反向恶化。保留选帧器与原子接缝作研究，发布链沿用原生。后续应先解决原生启动数值差异，检验退化时保留长时地图的必要性，再评估异步建图。

## Go2 冻结复评

只读 `runs/slam-multiview-visual-surfaces/`。其中 `20261223T045023Z/RETENTION.md` 明记八趟实走 MCAP 已经授权裁减。在十个批次内按 `*.mcap*`、`*.bag`、`*.db3` 查找，均为零。逐条解析八份地图，原始关键帧点云存在 0 / 2060。未重开仿真，未由最终模型反造传感器。要解阻需找回同一批次的激光、相机、IMU、标定和时钟配对原始记录或等价无损副本。

[复评](go2_frozen.py)保留七趟 33346 帧，五趟正常，两趟异常退出标 *，另有 `native_repeat` 中断且只有部分材料。旧记录的 21 组全程位置、1 s 相对平移和弱段位置均已对账。下表单位均为 mm，首帧 IMU 对齐，列内为位置 ATE / 机体系平移 RPE 1 s / 5 s 的均方根。每 10 或 50 帧一对，时戳相对理想 10 Hz 偏差至多 1 ns。以下是旧发布器的结果，不能归入 Wave 2D 三臂。

### Go2 历史 Online

| 趟次 | 帧 | 原生 post | 旧发布 anchor |
|---|---:|---|---|
| native_confirm | 4777 | 16.12 / 9.04 / 10.81 | 4.79 / 3.93 / 4.39 |
| tracking_repeat | 4771 | 18.20 / 10.58 / 13.33 | 4.67 / 4.57 / 5.51 |
| native_loop | 4392 | 20.83 / 8.44 / 10.51 | 5.32 / 4.01 / 4.53 |
| surface_walk | 4323 | 15.15 / 10.68 / 12.18 | 4.53 / 4.46 / 4.84 |
| tracking_walk | 5125 | 19.15 / 9.07 / 12.20 | 5.95 / 4.45 / 5.79 |
| inertial_walk * | 4992 | 14.33 / 9.53 / 11.78 | 4.91 / 4.83 / 5.53 |
| native_walk * | 4966 | 17.38 / 9.45 / 11.37 | 4.81 / 4.27 / 4.63 |

支廊稳定性取旧发布器支撑不足的连续区间作代理，未按地理边界标注。前两趟拒绝 354 / 387 帧，最长连续 351 / 219 帧。维持上一次校正，局部 ATE 分别从 12.63 → 14.09、9.30 → 12.34。只在同一拒绝区间配对，原生与旧发布 1 s / 5 s 相对平移误差相同，两趟分别 7.90 / 9.29、9.62 / 11.39。全程改善并未消除支廊局部偏差。

### Go2 历史 Final

| 趟次 | 留存 final 全程 | 支撑不足段 |
|---|---|---|
| native_confirm | 11.23 / 10.16 / 12.45 | 14.71 / 9.85 / 12.77 |
| tracking_repeat | 12.15 / 11.49 / 13.99 | 15.12 / 10.41 / 10.80 |
| native_loop | 12.44 / 9.12 / 11.70 | 17.73 / 6.66 / 8.52 |
| surface_walk | 12.12 / 11.04 / 12.53 | 15.56 / 6.24 / 7.28 |
| tracking_walk | 11.56 / 9.90 / 12.35 | 14.27 / 8.75 / 9.91 |
| inertial_walk * | 12.53 / 10.88 / 13.83 | 12.83 / 12.32 / 11.58 |
| native_walk * | 13.53 / 10.81 / 13.51 | 15.79 / 7.52 / 9.77 |

### Go2 选帧几何

[复用同一选帧器](go2_window.py)核验 ABC 三趟历史几何哈希。每趟 299 个视角。偶数面块选帧，奇数面块留出评估，870 个满窗、2233510 个观测按观测数加权，未共视记零。无退化触发。支撑表来自事后建图，不能替代真实局部 BA 或闭环验证。

| 窗 | 最佳视线夹角正弦均值 | 共视覆盖 | 重激活 | 驻留峰值 |
|---|---:|---:|---:|---:|
| FIFO-10 | 0.1033 | 91.45% | 0 | 10 |
| 自适应 | 0.2428 | 89.29% | 1429 | 36 |

## 测试收据

本地指定检出，系统 Python 3.12.3，GCC 13.3，ROS 2 Jazzy。代码提交 `ca4b3ac` 相对 `2e4e5f9` 同环境新增失败为零。未另建分支或克隆，仍需独立验收。

| 入口 | 结果 |
|---|---|
| `PYTHONPATH=src python3 -B -m compileall -q src scripts tests experiments/slam-midterm-ba-frontend-feedback` | 退出 0 |
| `PYTHONPATH=src python3 -B -m unittest -v tests.unit.test_architecture_guards tests.unit.test_midterm_feedback tests.unit.test_midterm_m3dgr tests.unit.test_midterm_map_bridge` | 架构 5、此次新增 13、底座 7，共 25 / 25 |
| `PYTHONPATH=src python3 -B -m unittest discover -s tests/regression -v` | 基线与当前均 57 通过、3 跳过、0 失败 |
| `PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v` | 基线 1444 / 1454，当前 1457 / 1467。均 7 跳过、3 缺 torch 导入错误、0 断言失败 |
| `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$VISION_PYTHON" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py' -v` | Python 3.11.17、PyTorch 2.8.0，28 通过，仅冻结策略跳过。另一次重复补测在本次完成后停止 |
| [原生 CTest](../../tests/native/dynanav_lio/CMakeLists.txt) | 8 / 8 可构建目标通过。含同源非空双图、拒绝不变性、交换时延、五份状态及全协方差。完整构建受历史缺件阻塞 |

基线与当前逐名比较一致。回归 `FloorSessionRepair` 缺 CPU USD 绑定，跳过 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。系统单测跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。三个导入错误均在 `test_proprio_joint_ekf`，另用 PyTorch 单独跑该模块 7 / 7。

`git ls-tree -r --name-only 2e4e5f9 | grep multicamera_shadow.hpp` 零命中，`git grep -n multicamera_shadow.hpp 2e4e5f9 -- tests/native` 命中两个测试和一个回放程序。缺此头文件的 `dynanav_multicamera_shadow_native` 和 `dynanav_visual_snapshot_native` 未跑。未改原有断言、跳过条件或超时。

## 复现与留存

实测根为 `$PROJECT_DATA_ROOT/embodied-navigation/runs/slam-midterm-ba-frontend-feedback`。见 `manifest.json`、`m3dgr/*/manifest.json`、`locked/{manifest,scores}.json`、各臂 `receipt.json`、`go2/frozen.json` 和 `go2/heldout-final/windows.json`。配对脚本摘要与 `ad15927` 相同，走廊配对时两文件尚未提交。原生构建后调整了 0023 的补丁上下文，重新暂存后比对 core 内容无差异。测试收据为 `*-base.log`、`*-code.log`、`proprio-single-core.log` 和 `verified/ctest-available.log`。保留数据卷原件，无另行备份。

在仓库根执行，传入 `RUN_ID` 新目录名、`ROS_PREFIX` 安装前缀和带 rosbags、OpenCV 的 Python 3.12 解释器 `BAG_PYTHON`。P、M 为本次复用的 vikit / Livox 与完整扫消息依赖，需对应本机已构建前缀。先核对挂载和剩余容量。

```bash
set -e
D="$PROJECT_DATA_ROOT"
R="$D/embodied-navigation/runs"
U="$R/slam-midterm-ba-frontend-feedback/$RUN_ID"
findmnt -T "$R"
df -h "$R"
E=experiments/slam-midterm-ba-frontend-feedback
for name in Corridor02 Dynamic03; do
  "$BAG_PYTHON" -B "$E/m3dgr.py" "$name" "$D/SLAM/M3DGR" "$U/m3dgr"
done
source "$ROS_PREFIX/setup.bash"
export PYTHONPATH="src:$PYTHONPATH"
B="$U/verified"
F="$B/install/ros"
P="$D/embodied-navigation/build_cache/native_validation_20261108T124116Z/project/install/ros"
M="$D/embodied-navigation/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
export AMENT_PREFIX_PATH="$F:$P:$M:$AMENT_PREFIX_PATH" LD_LIBRARY_PATH="$F/lib:$P/lib:$M/lib:$LD_LIBRARY_PATH"
python3 -B -c 'import sys; from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source as stage; stage(*sys.argv[1:])' third_party/fast_livo2 "$B/active"
args=("-DCMAKE_INSTALL_PREFIX=$F" "-DCMAKE_PREFIX_PATH=$F;$P;$M;$ROS_PREFIX" -DCMAKE_BUILD_TYPE=Release "-DPython3_EXECUTABLE=$(command -v python3)")
cmake -S "$B/active/source/third_party/fast_livo2/fast_livo2_core" -B "$B/patched" "${args[@]}"
cmake --build "$B/patched" --parallel 5
cmake --install "$B/patched"
cmake -S "$E" -B "$B/replay" "${args[@]}"
cmake --build "$B/replay" --parallel 4
python3 -B "$E/matrix.py" "$B/replay/replay" "$U/m3dgr" "$U/comparison" --workers 3
for name in Corridor02 Dynamic03; do
  python3 -B "$E/pair.py" "$B/replay/replay" "$U/m3dgr" "$U/comparison" "$U/locked" "$name"
done
python3 -B "$E/score.py" "$U/m3dgr" "$U/locked"
S="$R/slam-multiview-visual-surfaces"
python3 -B "$E/go2_frozen.py" "$S/20261223T045023Z" "$U/go2"
python3 -B "$E/go2_window.py" "$S/20261222T032514Z/extension/survey/triple" "$S/20261222T161257Z/models/ABC" "$U/go2/heldout-final"
cmake -S tests/native/dynanav_lio -B "$B/test" "${args[@]}"
cmake --build "$B/test" --parallel 3 --target test_dynanav_{lio,post_vio,ouster,sync_observation,same_pair,complete_scan} test_multicamera_joint test_local_feedback
mkdir -p "$B/test-run" "$U/roslog"
DEMO_RUN_DIR="$B/test-run" ROS_LOG_DIR="$U/roslog" ROS_AUTOMATIC_DISCOVERY_RANGE=OFF ctest --test-dir "$B/test" -R '^dynanav_(lio|post_vio|ouster|sync_observation|same_pair|complete_scan|multicamera_joint|local_feedback)_native$' --output-on-failure
```
