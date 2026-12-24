# Wave 2C 原生退化保护和真实量纲标定

2026-12-24，`exp/slam-degeneracy-guard-and-selection`，父提交 `2e4e5f9`，本轮起点 `e9c4e1c`。上一轮离线几何代理见 [深度审计](DEEP_EVAL_AUDIT.md)。下文只统计本轮原生全程回放。

**结论为 BLOCKED，保留默认关闭。** 三条序列的判别早停臂都复现了原版在线轨迹。投影没有挽救长廊，首末误差从 3.37 km 扩大到 28.79 km。室外序列回原点偏差也扩大了。良态对照没有触发投影，轨迹不变。两条退化序列缺连续真值，三条均缺连续有效姿态真值，无法完成全部 ATE、机体系 RPE 验收。

## 1. 原生路径和实验控制

- [0014 补丁](../../third_party/fast_livo2/patches/0014-degeneracy-subspace-guard.patch) 按 [构建清单](../../src/embodied_navigation/localization_mapping/fast_livo2_source.py) 在 0011–0013 后应用。原版动态库来自起点，当时 0014 仅含独立头。源码树中的 `fast_livo2_core/` 无差异。
- [驱动](replay_degeneracy.cpp) 在同一进程里向 `LIVMapper` 串行注入定时点云和 IMU，经 `sync_packages → processImu → stateEstimationAndMapping → handleLIO → VoxelMapManager::StateEstimation`，更新状态、协方差和局部图。未用外部定位、视觉或真值反馈。相机实验单独离线进行。
- `lio.guard.enabled` 和 `lio.guard.project` 默认均为 `false`。原版不计算谱，选点臂只开前者，投影臂两者都开。每次重线性化复用原生匹配的雅可比和逆方差，滞回取上一帧末轮结果。预算截断必须核验全量谱。实际回放不设硬预算。
- **选点比只衡量判别器读取的行数。** 每批 64 行，最小特征值达标即停止读后续行，末批达标不算早停。每个臂的滤波器均使用 100% 原生有效测量形成正规方程，保证良态零扰动。早停不节省匹配和雅可比构建成本，本轮没有端到端加速证据。
- 令 `D=diag(1/2,1/2,1/2,1,1,1)`，前三维为机体系旋转，后三维为世界系平移，特征长度 2 m。判别阵为 `D H D`，其中 `H=Jᵀ W J`。仅在全量仍弱且存在有效行时，将测量项替换为 `D⁻¹ P (D H D) P D⁻¹` 和 `D⁻¹ P D (Jᵀ W z)`，`P=V强 V强ᵀ`。完整 19 维先验、传播、增益与协方差公式保持原状。快照只在真实退化时导出最小特征值及机体系平移分量，不为体素质心伪造束时。
- [输入冻结](freeze_native_inputs.py) 保留绝对消息头时间、每点纳秒偏移和线号，使用已有定时点接口。MID360 加速度乘 9.81，室外 Avia 保持 SI。二者实测原始模长中位数约 1.00 和 9.72。两套雷达到惯导平移分别为 `[-0.011,-0.02329,0.04412]`、`[0.04165,0.02326,-0.0284]` m，旋转均为单位阵。盲区 0.5/0.8 m，表面滤波 0.1 m，地图体素 0.5 m。逐臂参数见 `params.txt`，输入校验见 `input/inputs.json`。
- 每条序列的三臂共用一份冻结输入。长廊、室外、良态依次输入 2934、867、2846 扫，输出 2931、864、2843 帧，跨度 293.000、86.300、284.201 s，最大相邻间隔 0.1021、0.1034、0.1047 s 以内。初始化和边界未补帧。时间轴逐行相同。连续输出不能证明未失跟。

## 2. 真实权重标定

`voxel_map.cpp::BuildJacobianRows` 实际使用 `wᵢ=1/(0.001+σ平面+nᵀΣ点n)`，量纲 m⁻²。未额外套用固定方差或 Huber 核。以初次构建 `guard` 的无投影全量谱为标定输入（判别参数依次传 `1 2 1e30`，全程复核无早停），按第一条激光消息的相对时刻取窗，未读取 GT 选阈值。全程权重均值的中位数依次为 847.84、581.29、764.54 m⁻²。

| Corridor02 窗口 | 帧数 | 帧均权重中位数 | 全量最小特征值分位数（m⁻²） |
|---|---:|---:|---|
| 大厅 [0,40) s | 396 | 643.06 | P05 449834.27 |
| 第一段长廊 [60,115) s | 550 | 864.62 | P10 62221.83，P50 96561.50 |

按大厅 P05、长廊 P10/P50 的顺序向上取至 2500 m⁻² 的整数倍，得到 `lambda_early_stop=450000`、`lambda_degenerate=62500`、`lambda_recover=97500`。长廊总逆方差中位数 4146648.5 取整至 4150000。正支撑帧三线同乘 `min(1,Σwᵢ/4150000)`，降低冷启动时仅因权重小而误投影的风险。末轮无约束计入退化，无测量可投影。独立 Python 几何代理沿用旧参数，不在原生回放中使用。阈值来自同一开发序列，缺乏独立外推验收。

## 3. Online

[评分程序](eval_native_metrics.py) 在绝对时间重叠段做无尺度 Umeyama SE(3) 刚体对齐，单位 m。表中 1/5 s 为精确时间窗的世界系位置增量 RMSE。Dynamic03 的 2594 条 RTK 位置有 2842 个前端匹配点，1/5 s 有效对数为 2832/2792。姿态全为单位占位，**机体系 1/5 s RPE 三序列均不可得**。未拟合天线杆臂。

Corridor02.txt 仅提供一组 ArUco 首末变换与时长。按 [数据集首末算法](https://github.com/sjtuyinjie/M3DGR/blob/main/ArUco_evaluate.py) 对比 IMU 首末相对平移，传感器系未明，另在收据中给出换至相机系的敏感性结果。室外包只用回原点条件报告首末距离。两者的首末列不可作 ATE，也不能跨序列排名。破折号代表无相应真值或未测。

| 序列 | 臂 | ATE | 1 s 增量 | 5 s 增量 | 首末指标 | 跟踪判断 |
|---|---|---:|---:|---:|---:|---|
| Corridor02 | 原版 | — | — | — | 3370.613 | 失跟 |
| Corridor02 | 选点 | — | — | — | 3370.613 | 失跟 |
| Corridor02 | 选点＋投影 | — | — | — | 28790.957 | 失跟 |
| degenerate_seq_00 | 原版 | — | — | — | 4.619 | 有漂移，未证实失跟 |
| degenerate_seq_00 | 选点 | — | — | — | 4.619 | 有漂移，未证实失跟 |
| degenerate_seq_00 | 选点＋投影 | — | — | — | 8.784 | 疑似短时失跟 |
| Dynamic03 | 原版 | 0.17366 | 0.05187 | 0.08869 | — | 未见失跟 |
| Dynamic03 | 选点 | 0.17366 | 0.05187 | 0.08869 | — | 未见失跟 |
| Dynamic03 | 选点＋投影 | 0.17366 | 0.05187 | 0.08869 | — | 未见失跟 |

以首个有效输出为时间零点。长廊原版和选点臂在 225.8 s 首次出现帧间速度超过 10 m/s，投影臂在 54.9 s 首次投影、107.2 s 首次超过 10 m/s，最大值 612.71 m/s，113 帧没有测量约束。结合数公里首末偏差判为失跟。室外投影在 65.8 s 出现 19.86 m/s 单次跳变，原版最大 3.56 m/s。速度只用于异常定位，室外缺少连续真值，无法认定精确失跟时刻。良态三臂最大 1.18 m/s 以内，均未触发既有 ATE 发散规则。

| 序列 | 臂 | 判别选点比 | 退化帧比 | 早停帧比 | 投影帧比 | P50/P95（ms） |
|---|---|---:|---:|---:|---:|---:|
| Corridor02 | 原版 | 100% | — | 0 | 0 | 12.19 / 22.30 |
| Corridor02 | 选点 | 87.73% | 39.10% | 25.83% | 0 | 18.94 / 36.64 |
| Corridor02 | 选点＋投影 | 84.57% | 66.67% | 16.55% | 62.91% | 17.89 / 26.38 |
| degenerate_seq_00 | 原版 | 100% | — | 0 | 0 | 45.29 / 57.56 |
| degenerate_seq_00 | 选点 | 97.43% | 8.45% | 16.32% | 0 | 76.72 / 108.80 |
| degenerate_seq_00 | 选点＋投影 | 97.58% | 9.03% | 16.20% | 9.14% | 55.88 / 68.84 |
| Dynamic03 | 原版 | 100% | — | 0 | 0 | 36.04 / 76.32 |
| Dynamic03 | 选点 | 57.48% | 0 | 99.12% | 0 | 65.90 / 105.93 |
| Dynamic03 | 选点＋投影 | 57.48% | 0 | 99.12% | 0 | 48.62 / 69.36 |

判别选点为全程末轮选中行数之和除以末轮候选总数，原版按全部有效行作参照。退化和早停取末轮，投影帧计入任意一轮发生过投影的帧。计时包括 `handleFirstFrame`、IMU 去畸变、估计和局部地图更新，排除读包、接收预处理、同步等待和后台写盘。主表为首次完整运行，三序列并行，按表中序列顺序固定 CPU 0–3、8–11、4–7。系统同时有编译或测试负载，耗时只作观测，不作加速比。失跟后候选集合也已经改变。

## 4. Final

`SnapshotBridge` 每隔至少 1.2 s 写出至多 4096 个雷达系点，三序列每臂分别 234、70、226 帧，均已排空且无丢弃。核对每个快照与原生时间、位姿后，用 `slam_combined_lidar_ba_outdoor.json` 实跑 `SlamBackend`。在关键帧上计算 `Cᵢ=T终局ᵢ·T前端ᵢ⁻¹`，平移线性插值、旋转球面插值后左乘原始轨迹，首尾用最近修正。全部主臂均执行并提交了 16 步平面 BA，`converged=false`，回环数依序为 0、0、2。后端不向在线估计回注。

| 序列 | 臂 | ATE | 1 s 增量 | 5 s 增量 | 首末指标 | BA 代价前→后 |
|---|---|---:|---:|---:|---:|---|
| Corridor02 | 原版 | — | — | — | 3362.774 | 6413→6645 |
| Corridor02 | 选点 | — | — | — | 3362.774 | 6413→6645 |
| Corridor02 | 选点＋投影 | — | — | — | 28784.788 | 3057→3041 |
| degenerate_seq_00 | 原版 | — | — | — | 0.963 | 3680→3162 |
| degenerate_seq_00 | 选点 | — | — | — | 0.963 | 3680→3162 |
| degenerate_seq_00 | 选点＋投影 | — | — | — | 8.665 | 3512→3280 |
| Dynamic03 | 原版 | 0.19833 | 0.05680 | 0.11237 | — | 2699→2799 |
| Dynamic03 | 选点 | 0.19833 | 0.05680 | 0.11237 | — | 2699→2799 |
| Dynamic03 | 选点＋投影 | 0.19833 | 0.05680 | 0.11237 | — | 2699→2799 |

三条序列的原版和选点臂 `online.txt`、`final.tum` 均逐字节相同，Dynamic03 投影臂也相同。终局不能恢复长廊失跟。室外原版回原点偏差缩小，投影臂仍严重偏离。良态对照中后端使 ATE 及两档增量误差均恶化，三个实验臂结果一致。

## 5. 附加对照与视觉实测

- 跨核心复核暴露了浮点敏感性。将长廊移到 CPU 12–15 后，原版和接线后关闭保护的输出仍逐字节相同，但相对 CPU 0–3 首帧已差约 9×10⁻¹⁹，失跟后的首末结果大幅不同。两类核心上均失跟。未将该变化归因于特定指令或缓存实现。
- 在两条退化序列追加保守阈值对照。以激光深度误差 0.02 m 定义入退化线 `1/0.02²=2500`、恢复线 5000，保留早停线和支撑缩放。独立对照在 CPU 12–15 和 16–19 运行，用同类核心上的关闭臂核对。长廊直到 280.7 s 才首次投影，已晚于速度异常。室外最高帧间速度为 23.46 m/s。保守阈值也没有稳定止损。

| 附加 Online 首末指标（m） | 同核心类型关闭 | 保守投影 |
|---|---:|---:|
| Corridor02 | 1512.049 | 1521.725 |
| degenerate_seq_00 | 4.619 | 6.339 |

| 附加 Final 首末指标（m） | 同核心类型关闭 | 保守投影 |
|---|---:|---:|
| Corridor02 | 1511.038 | 1523.365 |
| degenerate_seq_00 | 0.963 | 9.563 |

- [视觉评测](eval_visual_patches.py) 取长廊 [60,115) 和 [180,193) s 每秒第一对同戳 RGB-D，用最近全量激光最弱轴，最大时差 32.63 ms。以 [相机标定](m3dgr_geometry.py) 和真实深度求 5×5 光度雅可比，机体系白化弱向得分为 `‖Rᵥ⁻¹ᐟ² Jᵥ D u弱‖²`。与全向排序各用至多 48 块，按入退化线筛得 17/68 帧，不含滞回续帧。
- 弱向信息比中位 1.1155，未参与选点的外圈像素在沿弱轴 ±1 mm 时的灰度差平方和比中位 1.0757，**3/17 帧下降**。真实次帧双向 LK 往返误差 ≤1 像素通过率由 581/731（79.48%）降到 576/729（79.01%），**下降 0.47 个百分点**。灵敏度提升没有转化成更高跟踪率。
- 独立取 60 s 白墙框估计单帧噪声方差 2.4416 灰度²，双帧按 4.8832 计，最低纹理标准差 7 灰度级。命中退化的 5 个手标白墙框共 429 个候选，质量门开启时全部拒收，关闭时选 20 块、仅 7 块通过 LK。含非退化帧的 9 个评估框共 871 个候选也全拒收。只验证选点与拒收，不推断轨迹收益。
- `FineStructureProtector.protect_surfaces(..., keyframe_id=...)` 按完整关键帧列表累计连续命中，默认需 2 帧。子图、面元身份、无向法向桶均须稳定，中心相对首次命中移动超过半个细体素即重计。漏观、穿空、倒序重置，同帧重试不累加。不传帧号保留单帧查询。动态边缘和缓慢移动仅做单测，未接入本次滤波。

## 6. 复现与收据

实验数据位于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/slam-degeneracy-guard-and-selection/` 下的 `native-20261224` 与 `visual-20261224`。主表见 `summary.json`，原始记录按序列名和臂名分目录存放，逐帧记录为 `frames.csv`，在线和终局为 `online.txt`、`final.tum`，评分收据分为 `online_metrics.json` 和 `final_metrics.json`。主回放使用 `stock` 和 `calibrated` 构建，最终 `verified` 在此基础上修复有限预算的全量核验，实际无硬预算路径相同。`recheck` 保存最终构建复核。固定相同核心组后，关闭保护、仅选点、选点加投影三种配置各自对照主表三臂，9 份在线轨迹和用复跑快照重新优化的 9 份终局轨迹，分别与主实验对应文件逐字节相同。视觉评分重新计算后与原收据逐字节相同。原生数据不入仓。

### 构建

Linux，ROS 2 Jazzy，系统 Python 3.12.3，C++17。工作树缺少 `.env.local`，从已核实挂载的新加卷解析项目数据目录。构建前检查挂载与容量。本机消息生成器截断中文挂载路径，复用既有 `dynanav_sensor_msgs` 安装，消息定义已与源码做字节对照。全量 CTest 的两份历史夹具引用了本分支祖先 `e154ca1` 已删除的头，按下列方式仅在构建目录提供原始依赖。未将其恢复进仓库。示例变量均由调用方提供，`RUN` 指向新的数据卷目录，`DEP` 指向 Livox/Vikit 安装前缀，`MSG` 指向已核对的消息前缀，`ROS_PREFIX` 为 Jazzy 安装前缀。

```bash
set -e
source "$ROS_PREFIX/setup.bash"
export PYTHONPATH="src:$PYTHONPATH"
E=experiments/slam-degeneracy-guard-and-selection
V=third_party/fast_livo2
mkdir -p "$RUN/headers"
git show 4ab5440:src/embodied_navigation/localization_mapping/frontend/native/multicamera_shadow.hpp > "$RUN/headers/multicamera_shadow.hpp"
export ROS_LOG_DIR="$RUN/roslogs"
export CPLUS_INCLUDE_PATH="$RUN/headers"
diff "$V/dynanav_sensor_msgs/msg/CompleteLidarScan.msg" "$MSG/share/dynanav_sensor_msgs/msg/CompleteLidarScan.msg"
git apply --check "$V/patches/0014-degeneracy-subspace-guard.patch"
for name in stock verified; do
  (
    B="$RUN/$name"
    vendor="$V"
    if test "$name" = stock; then
      mkdir "$RUN/original"
      git archive e9c4e1c "$V" | tar -x -C "$RUN/original"
      vendor="$RUN/original/$V"
    fi
    python3 -B -c 'import sys; from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source; stage_fast_livo2_source(*sys.argv[1:])' "$vendor" "$B"
    P="$B/install/ros"
    export LD_LIBRARY_PATH="$P/lib:$DEP/lib:$MSG/lib:$LD_LIBRARY_PATH"
    export AMENT_PREFIX_PATH="$P:$DEP:$MSG:$AMENT_PREFIX_PATH"
    flags=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P" -DCMAKE_PREFIX_PATH="$P;$DEP;$MSG;$ROS_PREFIX" -DPython3_EXECUTABLE="$(command -v python3)")
    for pkg in fast_livo2_core fast_livo2_ros; do
      cmake -S "$B/source/$V/$pkg" -B "$B/build/$pkg" "${flags[@]}"
      cmake --build "$B/build/$pkg" --parallel 4
      cmake --install "$B/build/$pkg"
    done
    cmake -S tests/native/dynanav_lio -B "$B/build/test" "${flags[@]}"
    cmake --build "$B/build/test" --target replay_degeneracy
    if test "$name" = verified; then
      cmake --build "$B/build/test" --parallel 4
      ctest --test-dir "$B/build/test" --output-on-failure
    fi
  )
done
```

### 回放与评分

`R3LIVE_BAG` 指向用户指定的室外原包。示例依次运行各序列，首次实测按序列并行，耗时依赖主机负载。重复运行使用新目录，保持输入与历史证据原样。

```bash
M="$PROJECT_DATA_ROOT/SLAM/M3DGR"
for bag in "$M/Corridor02.bag" "$R3LIVE_BAG" "$M/Dynamic03.bag"; do
  seq=$(basename "$bag" .bag)
  out="$RUN/$seq"
  case "$seq" in
    Corridor02) cores=0-3; sensor=mid360;;
    Dynamic03) cores=4-7; sensor=mid360;;
    degenerate_seq_00) cores=8-11; sensor=avia;;
  esac
  python3 -B "$E/freeze_native_inputs.py" --bag "$bag" --output "$out/input"
  for arm in calibration baseline select project; do
    name=verified
    mode=$arm
    thresholds=(62500 97500 450000)
    if test "$arm" = baseline; then name=stock; fi
    if test "$arm" = calibration; then mode=select; thresholds=(1 2 1e30); fi
    B="$RUN/$name"
    P="$B/install/ros"
    LD_LIBRARY_PATH="$P/lib:$DEP/lib:$MSG/lib:$LD_LIBRARY_PATH" AMENT_PREFIX_PATH="$P:$DEP:$MSG:$AMENT_PREFIX_PATH" \
      taskset -c "$cores" "$B/build/test/replay_degeneracy" "$out/input" "$out/$arm" "$sensor" "$mode" "${thresholds[@]}"
    if test "$arm" = calibration; then
      if test "$seq" = Corridor02; then python3 -B "$E/summarize_native.py" --run "$RUN" --calibrate-only; fi
    else
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B "$E/eval_native_metrics.py" --arm-dir "$out/$arm" --m3dgr-dir "$M"
    fi
  done
  cmp "$out/baseline/online.txt" "$out/select/online.txt"
done
python3 -B "$E/summarize_native.py" --run "$RUN" > "$RUN/summary.json"
python3 -B "$E/eval_visual_patches.py" --bag "$M/Corridor02.bag" --frames "$RUN/Corridor02/calibration/frames.csv" --lambda-degenerate 62500 --reference-weight 4150000 > "$RUN/visual.json"
```

最终构建复核时将原版替换为 `verified` 的 `baseline` 模式，保留 CPU 分组和阈值，在独立的 `recheck/<序列>/<臂>` 下重新运行三臂和后端，对照主实验逐个比较 `online.txt` 和 `final.tum`。保守投影复用冻结输入，模式为 `project`，末三个参数为 `2500 5000 450000`。原始输入中两份 MID360 收据的 `median_acc_g` 与最终脚本统一后的 `median_acc_raw` 均表示转换前的模长中位数。

### 测试收据

- 最终补丁 SHA-256 为 `843000eba209fee24d0b0be1e915bd5e2fd359dd4888146e530c7266a6294c64`。原树及叠加 0011–0013 后的副本均通过 `git apply --check`，暂存补丁摘要相同。核心库及 ROS 节点编译成功，原生 CTest **10/10**，含新增参数、预算、早停、滞回和混合轴投影测试。原生快照中，三序列选点臂分别有 91、7、0 帧带全量弱谱，投影臂为 148、7、0。
- 系统 Python 3.12.3 的 `compileall` 成功，定向测试 **57/57**，含架构守护 **5/5**。起点 `e9c4e1c` 源码快照单测 1462 条，1452 通过。本轮 1475 条，1465 通过。两次均 7 跳过、3 个 `test_proprio_joint_ekf` 缺 `torch` 导入错、零断言失败。回归均 60 条，57 通过、3 个 `FloorSessionRepair` 因缺 USD 绑定跳过。失败与跳过名单无新增。
- 系统单测跳过项为 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。在 `vision-tools` Python 3.11、PyTorch 2.8.0 环境，5 个本体套件 29 条中 28 通过，仅 `test_frozen_policy_parity` 缺真实策略样本跳过。
- 计数绑定到本次提交的代码树及外部 `manifest.json`。没有进行 Isaac 在线验收，不建议推广此硬投影设置。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests "$E"
PYTHONPATH=src:tests/unit python3 -B -m unittest -v tests.unit.test_architecture_guards tests.unit.test_degeneracy_guard tests.unit.test_midterm_map_bridge tests.unit.test_corridor_visual_patches tests.unit.test_degeneracy_native_metrics tests.unit.test_slam_backend_config_and_imu_patch
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression -v
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PROJECT_DATA_ROOT/embodied-navigation/envs/vision-tools/bin/python" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py' -v
git diff --check
```
