# 在七帧前端撤销历史匹配

2026-12-14，`exp/retractable-lag-smoothing`。实验共同父提交 `exp/temporal-visibility @ 72d2a73`，与 `main` 的 merge-base 为 `20019d7`。最终运行时代码和测试为 `f4746a4`。参见[架构、公式和冷启动](../../docs/architecture/09-retractable-lag.md)。

**结论**　复用惯性预积分、逐点信息和窗口内的消元结果，可以在标签迟到时修正当前状态。同一次回放内，与从保留行重建的结果一致。Dynamic01 上按标签撤销带来的轨迹收益很小，中心帧还略有损失。保留独立实验，建议核准后归档，暂不替换原滤波器，不接控制。

## 实验设计与分母

只使用 Dynamic01 的原始图像、激光和 IMU 回放，ROS 2 Jazzy，0.8 倍速。以消息头纳秒为准，IMU 偏移为零，关闭驱动时戳修正。提取 35,032 条 IMU 样本。真值与 Dynamic02 独立标定只用于 `strict` 评分。相机和雷达外参随配置冻结。没有逐点动态真值，不能估计实包上的行人召回率。

- 同一个 LIVO 实例建立和维护关联。窗口复用统一地图提交的第 4 帧标记和该时刻的观测。现有 `dynamic_split_enabled=true`，依据 [visibility_commit.cpp](../../src/embodied_navigation/localization_mapping/unified_map_core/src/visibility_commit.cpp) 的 `center.rejected[i] || ...Dynamic`，掩码取原分流与多帧判定的并集。所有组的原局部地图都已受原分流影响。
- [求解对照](solve.cpp)将同一次回放分为原后验 `reference`、同模型全保留 `all`、仅撤销有效激光行 `lidar`、再按 10 厘米邻近关系撤销视觉块 `joint`、以及从保留行重新聚合的 `rebuild`。只有 `joint − all` 才隔离窗口撤销的效果。视觉缺少精确同源索引，未验证直接按同一纹理块 ID 撤销。
- 固定关联、权重、去畸变、原地图和线性化点。窗口使用自定起点先验、15 维状态、固定重力与每帧独立曝光，和原滤波器的模型不同。首帧只作为先验。求解结果不回写原前端的后续匹配、TF、控制、后端或持久地图。实验位姿有单独话题。
- 1,748 帧激光，1,747 个视觉后验，对应 1,741 个完整七帧窗口。当前解和中心解分开评测，分别匹配 1,747 与 1,741 个真值。中心轨迹去掉头尾各三帧，不能跨两组直接比较 RMSE。轨迹均单独做全程 SE(3) 对齐，表中单位为毫米。

## 最终同次回放

下表使用 `f4746a4` 的 `live_trace.yaml`，一次运行同步记录原后验、两路在线解和全部冻结观测。离线读取相同的观测重新求解。`all`、`lidar` 和 `rebuild` 仅供离线消融。

| 阶段与方法 | 3D ATE RMSE | 1 米 RPE | 5 米 RPE | 10 米 RPE |
|---|---:|---:|---:|---:|
| 当前 · 原后验 | 143.544099 | 68.8831 | 227.7652 | 290.2469 |
| 当前 · 全保留 | 143.057662 | 68.5093 | 227.1028 | 289.3486 |
| 当前 · 激光撤销 | 143.056589 | 68.5090 | 227.1011 | 289.3463 |
| 当前 · 联合撤销 | 143.057010 | 68.5089 | 227.1018 | 289.3467 |
| 当前 · 从保留行重建 | 143.057010 | 68.5089 | 227.1018 | 289.3467 |
| 中心 · 原后验 | 143.168836 | 68.8857 | 227.7457 | 290.1576 |
| 中心 · 全保留 | 142.707402 | 68.4491 | 227.1142 | 289.3422 |
| 中心 · 激光撤销 | 142.721771 | 68.4545 | 227.1399 | 289.3737 |
| 中心 · 联合撤销 | 142.720021 | 68.4576 | 227.1332 | 289.3694 |
| 中心 · 从保留行重建 | 142.720021 | 68.4576 | 227.1332 | 289.3694 |

在线和离线的两个 `joint` 解在未对齐坐标系下最大位置差 9.93e-16 米，最大角度差 1.63e-14 度。以相同采集时刻逐条比对，没有用最近邻补帧。第 7 帧与中心时刻的传感器时间差中位数 299.831 毫秒、P95 为 303.289 毫秒。另用前 100 帧复算，全部 10 个输出文件都与整包相同前缀逐字节一致。前缀实验固定原关联，并不检验原传感器同步器内部的所有时序。

相对 `all`，`joint` 的当前轨迹 RMSE 变化 -0.000652 毫米，中心轨迹变化 +0.012619 毫米。当前帧位置改变量中位数 0.00301 毫米、最大 0.26205 毫米，中心帧分别为 0.04126 与 2.60709 毫米。轨迹中原后验换成 `all` 时的变化不能归功于删点。

### 点数和方向信息

73,921 个疑似动态点中，40,816 个有实际正权重的点面行，占 16,096,961 行的 0.254%。另撤销 209 / 35,526 个视觉块。点数仅覆盖拥有完整掩码的中心帧。

固定旋转，按激光平移块 `A = Σ w n nᵀ`，计算撤销前后差值 `D`。所有中心帧的原平移块均满秩。跨帧的 `Σ tr(D) / Σ tr(A)` 为 0.347%。取原 A 最小特征值的单位向量 v，`vᵀ D v / vᵀ A v` 的中位数为 0.521%，P95 为 3.579%，最大 5.180%。逐帧在所有平移方向上找最大相对损失，整包最大 5.202%。这一诊断未对旋转或 IMU 边缘化，不等价于完整六维退化判定。原前端 `well_cond=1748, true_deg=0`。

### 重算代价

固定相同输入和未修改的先验，1,741 次中心修正。计时单位为微秒，P50 加速比按中位数相除。

| 操作 | P50 | P95 |
|---|---:|---:|
| 视觉近邻查找与图块减项 | 0.389 | 1.583 |
| 增量撤销和状态重算 | 7.976 | 10.025 |
| 重建中心帧并解算 | 68.708 | 85.213 |
| 重建全部七帧并解算 | 452.450 | 526.404 |
| 单次新惯性区间构造与线性化 | 28.652 | 33.131 |

增量求解比重建中心帧快 8.614 倍，比重建七帧快 56.726 倍。中心帧起向后重算 4 个块，全窗回代。对每一个在窗状态，与两种重建方式的增量向量差范数最大 2.05e-15，该数混合不同量纲，仅用于浮点一致性核查。与全重建的轨迹评分相同。

- `incremental_us` 含激光撤销、重消曝光、替换信息和解算。视觉查找与减项另计 `match_us`。两种重建也复用先验、IMU、关联和保留标记。三项均不含原始点配准、初次累计和可见性窗口。固定计时顺序、编译参数与机器负载会影响比例。
- `f4746a4` 记录密集流，`updateLag` 计时含写盘，均值 5.876 毫秒。早期 `84bef5e` 单独打开 `live.yaml` 时均值为 0.594 毫秒，未包括原始图块导出和搜索。原窗口总计时包含 `updateLag`，不可重复相加。未测最终版关闭记录的端到端加速。
- 单独的合成 IMU 微基准使用 20 步 × 5 毫秒，每组 200 次，40 组交替执行。复用区间重新线性化中位数 0.963 微秒，重新积分再线性化 24.294 微秒。完整窗口直接复用双端线性约束。

## 受控退化走廊

[线性试验](corridor.cpp)令真实纵向速度 1 米/秒，初速度高估 0.05 米/秒，每帧 200 个墙、地面法向不提供纵向信息。第 4 帧注入 64 行误差 12 厘米、标准差 5 厘米的虚假纵向约束。第 7 帧给定正确标签。可选纹理用正负梯度和共享曝光构造每帧等效 2 厘米纵向观测。

| 第 7 帧纵向误差，毫米 | 无注入 | 撤销 0 行 | 撤销 32 行 | 撤销 64 行 |
|---|---:|---:|---:|---:|
| 仅几何与惯性 | 30.000 | 233.107 | 227.532 | 30.000 |
| 增加理想静态纹理 | 1.302 | 64.397 | 46.922 | 1.302 |

删尽后回到无注入结果。只删一半时，剩余的假约束仍占优。没有纵向观测时，即使标签完美也保留惯性初值误差。这个试验不包含真实图像、检测器错漏、现场退化或非线性重匹配。

## 早期对照及复核

1. `9863a67` 首份记录的原始后验 TUM 与共同父分支逐字节一致。`b820217` 对该冻结流重算，当前 `reference / all / joint` 的 ATE 分别为 143.544099 / 143.250014 / 143.249371。73,921 个标签撤销 40,816 个有效激光行和 230 个视觉块，最弱平移方向信息占比中位数 0.521%。数据见 `solver-9sjLSJ`。
2. `84bef5e` 另一次仅在线发布的原后验 ATE 为 143.432153，与首份记录的原位置差中位数 2.54 毫米、最大 21.41 毫米。起点重力、采集戳和消息数相同，跨回放差异来源未定位。再同步打开记录和在线求解，使用当次输入，两路位置差均低于 1e−14 米。当次 `all / joint` 当前 ATE 为 143.136052 / 143.134428。跨运行差别已大于撤销收益，不用跨运行排名。
3. 早期版本视觉层回滚时可能保留前一轮图块，未配对的帧也可能残留缓存。最终版改为每帧清空、随检查点回滚，并在裁切 IMU 左端点前检查原始采样间隙。主表全量复跑。用 `cmp` 核验首份与最终版的 `reference_current.tum` 和 `translation.csv` 分别逐字节相同，视觉块总数从 40,160 变为 35,526。各次都使用相同的严格评分和独立标定。

## 复现

从本分支根目录运行。选用独立空闲 ROS 域，预留原始包和诊断空间。默认执行同步记录与发布。若只测发布耗时，将叠加配置改为 `live.yaml`，该次不会产生 `lag.bin`。

```bash
set -eo pipefail
source .env.local
root="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$root"
df -h "$root"
source /opt/ros/jazzy/setup.bash
deps="$root/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros:$root/build_cache/native_validation_20261108T124116Z/project/install/ros"
export CMAKE_PREFIX_PATH="$deps:$CMAKE_PREFIX_PATH" AMENT_PREFIX_PATH="$deps:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$(echo "$deps" | cut -d: -f1)/lib:$(echo "$deps" | cut -d: -f2)/lib:$LD_LIBRARY_PATH"
data="$root/cache/slam_baselines/M3DGR_Dynamic01"
bag="$data/sensors_livo_10hz_mcap"
calib="$root/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json"
exp=experiments/retractable-lag-smoothing
parent="$root/runs/retractable-lag-smoothing"
mkdir -p "$parent"
o=$(mktemp -d "$parent/paired-XXXXXX")
export ROS_LOG_DIR="$o/roslog" TMPDIR="$o" PYTHONPATH="$PWD/src:$PYTHONPATH"
MAKEFLAGS=-j3 colcon --log-base "$o/log" build \
  --base-paths "$PWD/src/embodied_navigation/localization_mapping/live_frontend" \
  --build-base "$o/build" --install-base "$o/install" --executor sequential \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
python3 -B "$exp/export_imu.py" "$bag" "$o/imu.bin"
bash experiments/temporal-visibility/replay.sh "$o/install" "$bag" "$o/live" 177 0.8 \
  "$exp/live_trace.yaml" /dynanav/slam/lag_current /dynanav/slam/lag_center
bash "$exp/benchmark.sh" "$o/live/lag.bin" "$o/imu.bin" "$data/gt.tum" "$calib" | tee "$o/benchmark.log"
solver=$(grep -F "$parent/solver-" "$o/benchmark.log" | tail -1)
python3 -B "$exp/check_live.py" --capture "$o/live" --reference "$solver" \
  --truth "$data/gt.tum" --calibration "$calib" --output "$o/online_results"
```

本次数据位于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/retractable-lag-smoothing/`。`paired/manifest.json` 记录版本、源差异、配置、哈希和检查结果，`paired/final_capture`、`paired/final_check` 为最终录包与对照，`paired/comparison.png` 为图解。最终冻结重算见 `solver-dIzuni/manifest.json`，包含源码快照、前缀核查、计时与轨迹评分。预积分微基准见 `preintegration-CcXzdk/manifest.json`。未做异地备份。

## 工程验证

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/regression
PYTHONPATH=src "$root/envs/vision-tools/bin/python" -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'
```

系统 Python 3.12.3、LF 独立克隆，`f4746a4` 限制数值库单线程并用 `taskset -c 2,4,7` 复验。单测 1,741 项中 1,731 通过，7 项跳过，另有 3 项已知依赖错误。回归 94 项中 91 通过，3 项跳过。 新增两项测试包含预积分有限差分、跨左边界间隙、重复撤销、共享曝光消元及跨 18 帧的稠密解对照。早期 `84bef5e` 并发全量的 `test_dedup_roi_delta_and_speed` 曾以 67.47 毫秒超过 50 毫秒，单独复跑 10/10 同模块通过，限并发全量也通过此断言。未修改既有门槛。

- 系统解释器缺 `torch` 的三项既有错误为 `test_go2_r_foot_broadcast_b4_safe`、`test_joint_6d_matches_fk_ekf_velocity_and_cov_parity`、`test_sym_inv_low_variance_and_rodrigues_zero_grad`。独立 PyTorch 环境在 `84bef5e` 的 29 项本体测试通过 28 项，跳过 `test_frozen_policy_parity`。
- 单测跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。回归缺 CPU USD 绑定跳过 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。
- 尚未检验真实退化序列、硬件满速、独立运动起步、回写后重新匹配、Isaac 物理闭环。下一步应在真实弱约束片段记录纵向误差、纹理梯度在弱向上的投影和假约束残留，验证按弱向选择同面静态纹理的效果。
