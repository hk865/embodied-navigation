# Wave 2C 第二轮｜连续谱阻尼、视觉与轮速、主动感知快照

2026-12-24 · `exp/slam-degeneracy-guard-and-selection` · 固定父提交 `2e4e5f9` · 本轮起点 `59b7ca2`。上轮报告可用 `git show 59b7ca2:experiments/slam-degeneracy-guard-and-selection/REPORT.md` 查看。

**结论为 BLOCKED，保持默认关闭。** 原生接线与数值验证已完成。长廊引入视觉和单轴轮速后避免了原版的持续发散。相同主参数下，单视觉的在线首末误差小于联合臂。连续阻尼保留了激光梯度，但独立用于纯 LIO 时两条退化序列都比原版差。缺少两条连续位置真值和三条有效姿态真值，尚不能完成全量 ATE 和机体系 RPE 验收。

## 1. 输入、分臂和评分

- 直接复用上轮三份冻结输入及每点束时。依长廊、室外、良态顺序，分别为 2934/867/2846 扫、2931/864/2843 个有效输出、234/70/226 个快照。逐臂核对时间轴，关闭保护臂与上轮原版按字节比较。主对照固定 CPU 0–3、8–11、4–7，补充恢复线对照同为 0–3。
- 每帧经 [回放器](replay_degeneracy.cpp) 串行调用原生同步、去畸变、`LIVMapper`、迭代更新与局部地图。只在 [0014 构建补丁](../../third_party/fast_livo2/patches/0014-degeneracy-subspace-guard.patch) 接入。传播、完整 19 维先验和原有滤波更新公式保持不变。视觉与轮速从真实消息预计算，按消息头时间送入本帧迭代。没有使用真值反馈、模拟本体、姿态差分轮速或未来观测。未运行在线传感器调度或 Isaac 物理闭环。
- 原版列由关闭保护的本轮二进制复跑，分别与上轮原版动态库的 `online.txt`、`final.tum` 逐字节一致。选点臂仅判别。阻尼臂在原生更新中加入弱向先验。视觉、轮速和联合三臂均以阻尼臂为底座。三条序列均复跑前三臂，后面三臂使用长廊的实际 RGB-D 和轮速。
- [评分](eval_native_metrics.py) 仅将 Dynamic03 的 RTK 位置用于全重叠段无尺度 SE(3) 对齐。位置 ATE 为 3D RMSE。1/5 s 列为精确时间间隔的**世界系位置增量 RMSE**，2842 个匹配点和 2832/2792 个有效时间窗。RTK 姿态均为单位占位，不拟合天线杆臂。
- Corridor02 仅有一组 ArUco 首末变换，按[首末协议](https://github.com/sjtuyinjie/M3DGR/blob/main/ArUco_evaluate.py) 计算 IMU 首末相对平移差，另在收据列相机系敏感性。室外包按回原点假设取首末距离。两项都不能替代 ATE。三条序列的机体系 1/5 s RPE 均保留为空值。表内距离单位 m，破折号表示无对应评分。

## 2. Online

| 序列 | 臂 | ATE | 1 s 增量 | 5 s 增量 | 首末指标 | 最大速度 m/s | 判断 |
|---|---|---:|---:|---:|---:|---:|---|
| Corridor02 | 原版 | — | — | — | 3370.613 | 207.046 | 失跟 |
| Corridor02 | 仅选点 | — | — | — | 3370.613 | 207.046 | 失跟 |
| Corridor02 | 阻尼 | — | — | — | 9429.760 | 411.577 | 失跟 |
| Corridor02 | 阻尼＋视觉 | — | — | — | 0.489 | 1.438 | 未见持续发散 |
| Corridor02 | 阻尼＋轮速 | — | — | — | 10.356 | 1.625 | 局部反向、漂移 |
| Corridor02 | 阻尼＋视觉＋轮速 | — | — | — | 3.585 | 1.378 | 局部反向 |
| degenerate_seq_00 | 原版 | — | — | — | 4.619 | 3.563 | 漂移 |
| degenerate_seq_00 | 仅选点 | — | — | — | 4.619 | 3.563 | 漂移 |
| degenerate_seq_00 | 阻尼 | — | — | — | 5.231 | 1.499 | 漂移加大 |
| Dynamic03 | 原版 | 0.17366 | 0.05187 | 0.08869 | — | 1.172 | 未见失跟 |
| Dynamic03 | 仅选点 | 0.17366 | 0.05187 | 0.08869 | — | 1.172 | 未见失跟 |
| Dynamic03 | 阻尼 | 0.17366 | 0.05187 | 0.08869 | — | 1.172 | 未见失跟 |

上轮硬投影在长廊首末误差 28790.957 m、113 个末轮零约束帧，本轮纯阻尼为 9429.760 m、43 帧。室外由上轮硬投影的 8.784 m 降至 5.231 m。两轮同时改变了尺度、阈值和更新项，不能把差值全部归因于软阻尼，也不能单凭首末误差证明唯一失跟根因。

| 序列 | 臂 | 判别选点比 | 末轮退化 | 末轮早停 | 阻尼帧 | 视觉/轮速帧 | P50/P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Corridor02 | 原版 | 100% | — | 0 | 0 | 0/0 | 10.93/20.77 |
| Corridor02 | 仅选点 | 83.39% | 31.93% | 37.19% | 0 | 0/0 | 12.56/21.71 |
| Corridor02 | 阻尼 | 82.93% | 36.20% | 37.02% | 950 | 0/0 | 13.42/22.97 |
| Corridor02 | 视觉 | 76.99% | 7.13% | 58.07% | 94 | 212/0 | 11.95/18.77 |
| Corridor02 | 轮速 | 76.89% | 9.45% | 57.56% | 105 | 0/280 | 11.66/17.57 |
| Corridor02 | 联合 | 77.11% | 9.79% | 58.31% | 157 | 288/288 | 13.14/25.49 |
| degenerate_seq_00 | 原版 | 100% | — | 0 | 0 | 0/0 | 42.11/53.63 |
| degenerate_seq_00 | 仅选点 | 99.996% | 8.45% | 0.81% | 0 | 0/0 | 47.36/60.67 |
| degenerate_seq_00 | 阻尼 | 99.995% | 8.68% | 0.81% | 69 | 0/0 | 50.74/72.40 |
| Dynamic03 | 原版 | 100% | — | 0 | 0 | 0/0 | 28.78/48.66 |
| Dynamic03 | 仅选点 | 59.64% | 0 | 99.79% | 0 | 0/0 | 28.58/48.30 |
| Dynamic03 | 阻尼 | 59.64% | 0 | 99.79% | 0 | 0/0 | 38.24/62.51 |

判别选点比为末轮读取行数之和除以末轮候选总数。全量正规方程始终用于滤波和定标。早停仅节约增量判别读取。阻尼与辅助观测按任一轮使用计帧，末轮退化单独统计。计时从首帧处理至建图结束，不含预提取、读包、同步及异步写盘。实测并发编译、评分和单测负载不同，不据此判断加速。

## 3. Final

[后端配置](../../configs/localization_mapping/slam_combined_lidar_ba_outdoor.json) 固定。快照与在线位姿逐个核对，每臂独立运行平面 BA。以关键帧修正 `T终局·T前端⁻¹` 左乘前端轨迹，平移线性插值，旋转球面插值，边界用最近修正。各主臂均提交 16 步，`converged=false`，未回注在线状态。

| 序列 | 臂 | ATE | 1 s 增量 | 5 s 增量 | 首末指标 | 回环 |
|---|---|---:|---:|---:|---:|---:|
| Corridor02 | 原版 | — | — | — | 3362.774 | 0 |
| Corridor02 | 仅选点 | — | — | — | 3362.774 | 0 |
| Corridor02 | 阻尼 | — | — | — | 9427.395 | 0 |
| Corridor02 | 视觉 | — | — | — | 0.280 | 8 |
| Corridor02 | 轮速 | — | — | — | 11.833 | 0 |
| Corridor02 | 联合 | — | — | — | 0.278 | 8 |
| degenerate_seq_00 | 原版 | — | — | — | 0.963 | 0 |
| degenerate_seq_00 | 仅选点 | — | — | — | 0.963 | 0 |
| degenerate_seq_00 | 阻尼 | — | — | — | 2.446 | 0 |
| Dynamic03 | 原版 | 0.19833 | 0.05680 | 0.11237 | — | 2 |
| Dynamic03 | 仅选点 | 0.19833 | 0.05680 | 0.11237 | — | 2 |
| Dynamic03 | 阻尼 | 0.19833 | 0.05680 | 0.11237 | — | 2 |

长廊联合臂首末误差经回环后大幅缩小，但首末重合无法排除中段错误。良态三臂逐字节一致，后端相对各自在线结果均有恶化。

## 4. 失跟前与补充消融

首个有效输出为零点。原版在 192.8 s 已出现持续反向，193.7 s 超过 1.5 m/s，225.8005 s 才首次超过 10 m/s。阻尼臂在 218.4993 s 超过 10 m/s。速度仅作异常指示。

| 长廊 Online | [0,225.8) 速度 P95 / 峰值 m/s | [193.15,193.85) 前向位移 m | 反向帧 |
|---|---:|---:|---:|
| 原版 | 4.956 / 9.948 | −0.947 | 7 |
| 阻尼 | 7.259 / 17.442 | −3.234 | 7 |
| 视觉 | 0.988 / 1.139 | +0.573 | 0 |
| 轮速 | 0.982 / 1.625 | +0.112 | 3 |
| 联合 | 0.984 / 1.148 | −0.500 | 7 |

联合臂在 192.2 s 末轮相对谱升至 0.01424，退出退化，连续 17 帧没有使用已有的两路观测。末尾 7 帧轮速与视觉积分分别为 +0.635、+0.590 m，与轨迹反号。193.9 s 再次进入退化。两路速度参与估计，只用于一致性分析。

据此在同一开发序列将恢复线单独从 0.012 提到 0.020。主参数保持原样。恢复线改变了更早的关联历史，补充联合臂最后一次融合在 192.5 s，上述 7 帧也未直接使用辅助速度。改善不能归因于该窗强制开启融合。

| 补充 Online | 视觉 | 轮速 | 联合 |
|---|---:|---:|---:|
| 首末误差 m | 0.382 | 0.716 | 0.405 |
| 7 帧前向位移 m | +0.658 | +0.588 | +0.662 |
| 参与融合帧数 | 403 | 514 | 310 |

| 补充 Final | 视觉 | 轮速 | 联合 |
|---|---:|---:|---:|
| 首末误差 m | 0.279 | 0.276 | 0.279 |
| 回环 | 8 | 8 | 7 |

第二组 CPU 12–15 上原版与同组历史原版字节相同，补充联合臂仍阻止持续发散。浮点敏感性仍存在。下表按阶段独立列同组对照。

| 跨核心 Online 首末误差 m | 原版 | 补充联合 |
|---|---:|---:|
| CPU 12–15 | 1512.049 | 1.291 |

| 跨核心 Final 首末误差 m | 原版 | 补充联合 |
|---|---:|---:|
| CPU 12–15 | 1511.038 | 0.279 |

## 5. 实现与独立验证

### 连续谱与真实量纲

- [Python 实现](../../src/embodied_navigation/localization_mapping/midterm_map/degeneracy_guard.py) 与 C++ 采用旋转在前、平移在后的切向量。有效匹配的距离中位数为 L₀，`D=diag(1/L₀,1/L₀,1/L₀,1,1,1)`。选点臂三序列 L₀ 中位数为 3.028、15.835、8.612 m。
- `H=JᵀWJ` 复用前端逐点逆方差。对 `DHD=V diag(λ) Vᵀ` 取 `s=max(Σw,λmax)`，`ρ=λmin/s`，空约束按退化处理。这相当于取单位总权重下的最小信息与逆条件数二者较小值。整批复制和统一方差缩放不改变 ρ，单测还覆盖了测距与房间几何同比缩放。
- 本轮原生默认按相对谱判别，进入、恢复和早停为 0.008、0.012、0.05。它们是开发参数。选点臂 [0,40) 大厅的 ρ 第 5 百分位约 0.0526，[180,193) 的第 10 百分位约 0.0074，[193,225) 中位数约 0.00373。批次固定 64 行，各批都用全量 s。Python 旧接口保留绝对量纲兼容，使用 `normalized=True` 并传 `point_ranges_m` 开启同一策略。
- 入线 τ=0.008×s。令 `uᵢ=clip(1−λᵢ/τ,0,1)`，`B=D⁻¹ V diag(0.05τ uᵢ²(3−2uᵢ)) Vᵀ D⁻¹`。原生测量块加 B，右端加 `B(x传播⊟x当前)`，保留原激光梯度。进入线处精度及一阶导数连续，滞回续帧不强加阻尼。无匹配时不从阈值凭空生成激光约束。
- `lio.guard.enabled` 和沿用的校正开关 `lio.guard.project` 默认均为 false。后者启用连续先验。执行 `git grep -n 'project_measurement(' -- tests/native/dynanav_lio third_party/fast_livo2/patches/0014*` 仅见旧函数定义和两项原生历史回归调用。三序列选点臂、良态阻尼臂的两阶段轨迹均与原版逐字节相同。

### 本体与视觉

- [联合 EKF](../../src/embodied_navigation/localization_mapping/proprio_observer/joint_ekf.py) 统一以同一雅可比变换均值和完整协方差。速度到位移取 `Δp=dt·R·v`、`Σp=dt²·RΣvRᵀ`。局部到世界使用 R_wb，反向用转置。直接速度更新保留速度方差，连续白噪声积分按原过程模型处理。Python 兜底先边缘化强轴再求逆，默认同系 1 s 保持旧接口，实际调用需给真实时间窗。
- [单轴轮速](freeze_wheel_velocity.py) 取 5867 条 `/odom` 的 `twist.linear.x`，跳过位姿区。按标定表求惯导系前进轴 (0.867275,0.048128,0.495498)。横向杆臂 1.026 m 可疑，未用于修正均值，转弯时按偏航率扩大不确定度。有效运动档方差下限为 0.001 (m/s)²。该包为轮式平台，未将轮速冒充四足关节观测。
- [真实视觉](estimate_visual_velocity.py) 取 2932 帧同戳彩深。每格选 5×5 图块，最多 160 块。结构张量小特征值至少 9 且不低于大特征值的 5%。双向 LK、前帧深度与后帧像素、PnP 随机一致性及内点精化得到带杆臂修正的惯导系速度，误差传播给出速度标准差，含未独立标定的经验下限。
- 角点门使 LK 通过率从 373215/468929（79.59%）升至 358185/421376（85.00%），合格速度由 2909/2931 降到 2902/2931，最大间隙 1.101 s。全程两种视觉设置合算 P50/P95 为 17.52/22.32 ms。最终代码重提取的速度文件逐字节一致。
- 另用 [弱向图块评测](eval_visual_patches.py) 对 [60,115) 与 [180,193) 每秒抽一帧。按相对入线命中 4/68 帧，弱向排序 LK 从 137/173 提至 89/98，保留总量也下降。加角点门后全向排序为 89/97，弱向排序留出像素响应比中位数 1.028，1 帧下降。全部 9 个白墙框 871 候选拒收。此项离线方向排序独立于全程视觉速度提取。
- 原生每帧只取 (上次激光时刻, 当前时刻] 内各自最新速度，无可用数据就不添加。以传播旋转转到里程计系，按实际帧间隔和方差，仅向弱平移子空间添加信息。轮速仅一行，强轴分量冻结在传播点。多源同时有效时按独立噪声近似叠加，未建模相关性。[0,40) 与原版前向速度的轮速/视觉相关系数为 0.9961/0.9938，残差 RMSE 为 0.0468/0.0588 m/s。

### 防伪良态与主动感知

- `FineStructureProtector.static_candidate_mask` 联动 `min_survival_keyframes`（默认 2），按稳定面元历史和逐行动态簇掩码联合过滤。传给 `dalio_incremental_select(static_mask=...)`，在测距统计和组装候选阵之前生效。C++ `guard_keep` 在关联后、雅可比构造前接受上游筛选。实包未提供独立动态簇与跨帧面元身份，未假定有动态检测能力。
- [遮挡反例](../../tests/unit/test_degeneracy_guard.py) 在 360 个走廊匹配上叠加 360 个行人或 720 个车辆多向匹配。未过滤的 λmin 为 1443.06/2102.63，ρ 为 0.08017/0.07788，均误判良态。过滤已标动态簇及单帧新面元后，沿廊信息列严格为零，ρ 约 1.0×10⁻¹⁶，两例均判退化。
- 原生发布全量谱，旋转弱轴在机体系，平移弱轴在里程计系。对最多 256 个匹配按 `|J D u弱|≥0.25` 选至多 64 个弱向敏感细体素，世界坐标按 0.125 m 向下取整。它们是观测候选，未认证为长期静态地标。无约束帧返回零方向和空键，良态关键帧清空残留键。视觉更新不得重复旋转已发布的里程计系方向。
- [中端接口](../../src/embodied_navigation/localization_mapping/midterm_map/store.py) 原子发布冻结快照，按运行代次和时间戳拒绝迟到覆盖。主实验与恢复线对照共 37500 帧，实读 2994 个关键帧，337 个退化快照，279 个含细体素，共 1806 个键。已核对实际时钟、谱、退化状态及平移方向。仅导出只读状态，不触发转头或发控制指令。对 `localization_mapping/` 用 `git grep` 检查导入 `agent` 的匹配数为 0。

```python
from embodied_navigation.localization_mapping.midterm_map import MidtermMapStore

store = MidtermMapStore()
store.ingest_snapshot_bridge_dir(keyframe_dir)
status, tracks = store.read_observability_snapshot()
if status and status.is_degenerate and any(status.weak_direction_odom):
    axis = status.weak_direction_odom
    candidates = status.fine_voxel_keys
    minimum = status.min_eigenvalue
```

## 6. 复现与测试

数据根下 `embodied-navigation/runs/slam-degeneracy-guard-and-selection/` 内，上轮 `native-20261224` 为 OLD，本轮 `soft-20261224` 内 `release` 为正式构建。每臂含 `params.txt`、`frames.csv`、`online.txt`、`final.tum`、快照及独立评分。总清单见 `manifest.json`，主对照及恢复线见 `summary.json`，跨核心复核单列 `cross/`。

本树缺 `.env.local`，已核实新加卷挂载与容量。示例在仓库根执行。RUN 为全新数据卷目录，VENDOR 为外部冻结的原版源码副本根，DEP、MSG 分别为 Livox/Vikit 和消息安装前缀。ROS 消息生成器曾截断中文挂载路径，复用了定义逐字节一致的安装。历史多相机夹具依赖已删除头，仅在外部构建目录提供祖先版本。

```bash
set -e
source "$ROS_PREFIX/setup.bash"
export PYTHONPATH="src:$PYTHONPATH" ROS_LOG_DIR="$RUN/roslogs"
E=experiments/slam-degeneracy-guard-and-selection
V=third_party/fast_livo2
M="$PROJECT_DATA_ROOT/SLAM/M3DGR"
B="$RUN/release"
P="$B/install/ros"
mkdir -p "$RUN/headers" "$RUN/vendor"
cp -a "$VENDOR/." "$RUN/vendor/"
cp "$V/patches/0014-degeneracy-subspace-guard.patch" "$RUN/vendor/patches/"
git show 4ab5440:src/embodied_navigation/localization_mapping/frontend/native/multicamera_shadow.hpp > "$RUN/headers/multicamera_shadow.hpp"
export CPLUS_INCLUDE_PATH="$RUN/headers"
diff "$V/dynanav_sensor_msgs/msg/CompleteLidarScan.msg" "$MSG/share/dynanav_sensor_msgs/msg/CompleteLidarScan.msg"
git apply --check "$V/patches/0014-degeneracy-subspace-guard.patch"
python3 -B -c 'import sys; from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source; stage_fast_livo2_source(*sys.argv[1:])' "$RUN/vendor" "$B"
export LD_LIBRARY_PATH="$P/lib:$DEP/lib:$MSG/lib:$LD_LIBRARY_PATH"
export AMENT_PREFIX_PATH="$P:$DEP:$MSG:$AMENT_PREFIX_PATH"
flags=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P" -DCMAKE_PREFIX_PATH="$P;$DEP;$MSG;$ROS_PREFIX" -DPython3_EXECUTABLE="$(command -v python3)")
for pkg in fast_livo2_core fast_livo2_ros; do
  cmake -S "$B/source/$V/$pkg" -B "$B/build/$pkg" "${flags[@]}"
  cmake --build "$B/build/$pkg" --parallel 5
  cmake --install "$B/build/$pkg"
done
cmake -S tests/native/dynanav_lio -B "$B/build/test" "${flags[@]}"
cmake --build "$B/build/test" --parallel 3
ctest --test-dir "$B/build/test" --output-on-failure
A="$RUN/Corridor02/aiding"
python3 -B "$E/freeze_wheel_velocity.py" --bag "$M/Corridor02.bag" --calibration "$M/calibration.md" --output "$A"
python3 -B "$E/estimate_visual_velocity.py" --bag "$M/Corridor02.bag" --output "$A/visual.txt"
function replay_guard_arm() {
  local seq=$1 arm=$2 cores=$3 out=$4 recover=$5 sensor=mid360
  if test "$seq" = degenerate_seq_00; then sensor=avia; fi
  taskset -c "$cores" "$B/build/test/replay_degeneracy" "$OLD/$seq/input" "$out/$seq/$arm" "$sensor" "$arm" .008 "$recover" .05 "$A"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B "$E/eval_native_metrics.py" --arm-dir "$out/$seq/$arm" --m3dgr-dir "$M"
}
for arm in baseline select soft; do
  replay_guard_arm Corridor02 "$arm" 0-3 "$RUN" .012
  replay_guard_arm degenerate_seq_00 "$arm" 8-11 "$RUN" .012
  replay_guard_arm Dynamic03 "$arm" 4-7 "$RUN" .012
done
for arm in visual wheel fused; do
  replay_guard_arm Corridor02 "$arm" 0-3 "$RUN" .012
  replay_guard_arm Corridor02 "$arm" 0-3 "$RUN/recovery" .020
done
for arm in baseline fused; do replay_guard_arm Corridor02 "$arm" 12-15 "$RUN/cross" .020; done
python3 -B "$E/summarize_native.py" --run "$RUN" --reference-run "$OLD" > "$RUN/summary.json"
python3 -B "$E/eval_visual_patches.py" --bag "$M/Corridor02.bag" --frames "$RUN/Corridor02/select/frames.csv" --ratio-enter .008 --require-corners
```

去掉 `--require-corners` 即可复核弱向图块的对照。主实验实跑各序列并行，以上按顺序复现。冻结输入可经上轮报告的 [原包适配](freeze_native_inputs.py) 重新生成。原包、参考文件和原始收据保留在数据卷。

- Linux、ROS 2 Jazzy、C++17。0014 SHA-256 为 `bfca993bd208d4ab3b3200cdf652f67d8eca831dac1a310a5cfeb85bd7068645`。原树及已叠加 0011–0013 的副本均通过应用检查。核心库和 ROS 节点编译通过，CTest 10/10，含原生传播中心、速度旋转和时间尺度测试。
- Python 3.12.3 编译通过，定向 75/75（含架构 5/5），OpenCV 集成 2/2。系统全量由起点 1475 条增至 1493 条，1483 通过，7 跳过，3 个 `test_proprio_joint_ekf` 缺 torch 导入错误。回归 60 条，57 通过，3 个 `FloorSessionRepair` 缺 CPU USD 绑定跳过。逐项名单与起点相同。提供冻结策略样本后，Python 3.11.17、PyTorch 2.8.0 环境本体 35/35 通过。
- 系统单测跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。后续优先在有连续位姿真值的独立序列复核恢复时机和协方差，保留本轮负结果。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests "$E"
PYTHONPATH=src:tests/unit python3 -B -m unittest -v tests.unit.test_architecture_guards tests.unit.test_degeneracy_guard tests.unit.test_midterm_map_bridge tests.unit.test_corridor_visual_patches tests.unit.test_degeneracy_native_metrics tests.unit.test_slam_backend_config_and_imu_patch tests.unit.test_visual_velocity tests.unit.test_proprio_velocity_units
PYTHONPATH=src python3 -B "$E/test_visual_velocity_opencv.py" -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression -v
PYTHONPATH=src PROJECT_DATA_ROOT="$PROJECT_DATA_ROOT" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PROJECT_DATA_ROOT/embodied-navigation/envs/vision-tools/bin/python" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py' -v
git diff --check
```
