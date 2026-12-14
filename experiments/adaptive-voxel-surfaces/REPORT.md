# 统一体素纹理地图中的自适应分面

2026-12-14，独立实验 `exp/adaptive-voxel-surfaces`。从 `exp/temporal-visibility @ c527e65` 分出，与 `main` 的共同祖先为 `20019d7`。首轮运行 `bb82793`，修订版及单测 `02ce017`，留出评测 `49c0304`。未合入或推送。

**结论**　保留 0.5 米索引，允许同一格内有两个独立表面。Dynamic01 上，仅用激光选择面数，就能把后续观测的平均绝对点面距离从 17.61 毫米降至 14.35 毫米。稳定纹理有助于分开相距 6–8 厘米的合成平面，但误拆增多。真实回放的纹理空间覆盖下降，前端位姿和动态标签保持原样。

**决策**　保留实验供复查，建议核准后打附注标签归档，暂不转功能分支。后续优先独立验证激光分面，将视觉证据用于跨帧关联和拒绝误配。接入前端前，应在有动态标注和弱方向的片段上分别验收残影、静态结构保留和定位误差。

## 地图如何表示和匹配

1. 沿用[七帧可见性窗口](../../docs/architecture/08-temporal-visibility.md)。中心点先完成动态、确认与未知分类。建图只对关键帧已确认的点分组，导航点云继续保留障碍物。冷启动无需旧图，有相对位姿时第 7 帧可处理第 4 帧。静止时由时间触发关键帧。运动中的惯性冷启动沿用原前端，未做独立验证。
2. [分面器](../../src/embodied_navigation/localization_mapping/unified_map_core/src/adaptive_surface.cpp)用点簇二阶矩求平面。格内至少 10 点且单平面法向均方根厚度超过 10 毫米时，沿法向、坐标轴及对角线寻找分界，再交替分配点和重拟合。只接受两面总平方误差小于单面的 35%、两侧质心到对面的距离均至少 4 厘米的候选。
3. 每面要求厚度不超过 20 毫米，最小两特征值之差至少为 (25 毫米)²。每侧至少 5 个点距本面小于 3 厘米、距另一面大于 3 厘米且残差相差超过 2 厘米，避免少数离群点借用交线上的墙点成面。
4. 两个质心到对面的距离均至少 8 厘米，或法向内积绝对值不超过 0.85，即可仅靠激光拆分。其余通过几何筛选的候选，两侧要各有一个不重叠的 7×7 灰度采样区，按平面重投影到之前和之后各至少一个命中帧，均通过对比度与归一化相关性 0.80 检查。单墙上的颜色边界不能独立触发分面。光度稳定本身也不能证明存在两个深度层。
5. [跨帧关联](../../src/embodied_navigation/localization_mapping/unified_map_core/src/visibility_commit.cpp)每次提交按统一图现有表面中心建临时索引。首面优先沿用空闲的网格编号，附加面另分配编号。点簇、图块、射线按同一个 `surface_id` 入图。对可靠历史面，用平均绝对点面距离加法向差惩罚作一一匹配。两种指派代价相差不到 1 厘米时放弃本次写入。只有一个可靠历史面时，新面与其法向距离达到 8 厘米且自身几何充分，也可以分时建立第二个身份。
6. 穿空时只把射线指向动态小格内唯一可靠且支撑范围覆盖交点的面，再由统一图检查位姿、遮挡及测距余量。位姿修订后重算几何与支撑范围。沿用同一份 [UnifiedReversibleMap](../../src/embodied_navigation/localization_mapping/unified_map_core/src/reversible_voxel_map.cpp)，保持原始点和压缩点簇两种模式。

本次每格每次最多提出两面。后端位姿修订可能把多个旧面移到同一格。已有混合点簇不会自动追溯拆分，历史面不可靠时仍有混面风险。`deferred_points` 表示该批次放弃写入的点数，没有自动重试队列。它仅统计关键帧关联，不能直接除以全程确认点数当作丢点率。

## 用真实后续观测检验激光几何

从父版冻结回放 `/dynanav/slam/confirmed_cloud` 提取 `camera_init` 系 XYZ。每 14 个中心时刻取第 1 和第 8 个，丢弃不足一整对的尾部。共 124 对互不重叠的七帧窗口，中心间隔中位数 699.646 毫秒。前一中心帧建模，后一中心帧仅评分。49,767 个至少含 10 点的格次中 3,608 个分面，其中 3,509 个在后一帧被再次观测。

| 方法 | 全部 785,103 点 MAE（毫米） | RMSE（毫米） | 仅分面格 65,726 点 MAE（毫米） |
|---|---:|---:|---:|
| 固定 0.50 米，每格一个面 | 17.612 | 38.315 | 55.160 |
| 固定 0.25 米，证据不足回退到父面 | 15.053 | 35.099 | 41.332 |
| 0.50 米格内激光自适应分面 | **14.355** | **33.383** | **16.255** |

- 三组用相同测试点。细格点数不足 5、近共线或缺少观测时回退到父面，共 359,019 点。自适应组按同格最近旧采样点所属的面做关联，禁止试算两个残差后取较小值。该近邻方法仅用于本次[离线检验](holdout.cpp)，与线上关键帧簇关联有区别。
- 相对粗格和细格，全量 MAE 分别下降 18.49% 和 4.64%，分别有 124/124 和 98/124 对改善。分面子集有 56,271 点更近、9,455 点更远。子集由算法选出，不能将其增益外推到全场。
- 这里使用已估计位姿和经过窗口预筛的点，不传纹理。结果衡量局部几何对后续点的解释能力，无法推出动态召回率、位姿精度或跨场景泛化。

## 有标签的合成几何

[完整对照和反例](SYNTHETIC.md)使用独立复验种子 30–59，假设已知位姿和七帧共视。以下为稳定纹理的 900 个静止双平面样本。精确分割要求每个点都分对。误合、误拆分别以异面点对和同面点对为分母。

| 方法 | 精确分割 | 6 厘米 / 180 | 8 厘米 / 180 | 异面误合 | 同面误拆 |
|---|---:|---:|---:|---:|---:|
| 固定单面 | 0 | 0 | 0 | 100% | 0% |
| 激光 | 254 | 0 | 26 | 62.840% | 0.059% |
| 激光与纹理 | 391 | 58 | 104 | 40.847% | 2.611% |

前景只剩 4 点时，两种自适应方案均为 0/300 精确，纹理辅助时有 36 格错误分面，仅激光有 1 格。两种方案均恢复 60/60 个直角墙。在黑白单墙、斜墙和单墙加两个离群点三组中均无误拆，每组 60 格。合成场景仅模拟贴墙几何，物体未运动。

## 真实传感器回放

ROS 2 Jazzy，M3DGR Dynamic01 原始传感器 MCAP，0.8 倍播放。前端和相机 YAML 与父版逐字节一致。按消息头纳秒戳配对，真值和独立 Dynamic02 外参仅作严格 SE(3) 评分。首轮后收紧分时建面、身份匹配和有限支撑的穿空归属。下表前六项来自 1,611 个共同发布快照的末张，按表面质心落格。详见[比较口径](COMPARE.md)。

| 指标 | 父版 | 首轮 | 修订版 |
|---|---:|---:|---:|
| 发布表面 | 2,108 | 2,479 | 2,507 |
| 至少一个表面的格 | 2,108 | 2,168 | 2,183 |
| 同格两个表面 | 0 | 311 | 324 |
| 有纹理的表面 | 539 | 615 | 588 |
| 有纹理的格 | 539 | 534 | 512 |
| 保留的纹理观测 | 1,648 | 1,723 | 1,598 |
| 全程不同格并集 | 2,315 | 2,318 | 2,227 |
| 全程有纹理的格并集 | 568 | 542 | 514 |
| 几何直接分面提议 | 0 | 9,167 | 9,167 |
| 纹理辅助分面提议 | 0 | 66 | 66 |
| 关联时未写入的点 | 未统计 | 294,959 | 379,615 |
| 图块验证次数 / 加入批次 | 190,262 / 4,175 | 205,692 / 3,342 | 205,692 / 2,990 |
| 可见性处理累计毫秒 / 中心帧数 | 17.70 | 20.10 | 20.36 |
| 轨迹 ATE RMSE（毫米） | 143.544 | 143.544 | 143.544 |

分面提议在历史身份关联前计数，跨关键帧可重复，不含分时新增面。纹理辅助约占 0.71%。表面增多可以集中在同一位置，纹理覆盖和总覆盖要另外看。实包缺逐面真值，无法判断 324 格中有多少正确分开了人和墙。机器负载不完全一致，耗时只供粗估。

三次回放均有 1,748 帧激光里程计、1,747 帧视觉后验，逐帧位姿相同。导航、确认和动态点云的时间戳、点数和有序 XYZ 全部相同。1,741 个中心帧、313 个关键帧，共 16,219,253 个确认点、73,921 个动态点和 448,005 个未知点。前端报告退化帧为 0/1,748。

在 `02ce017` 执行 `git grep -n 'query_tracking_surfaces(' -- src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src` 只命中 `temporal_mapping.cpp:91` 的发布路径。分面发生在中心帧分类之后，尚未反馈给前端配准。此次未证明动态点进一步移除或退化方向恢复，也未做 Isaac 在线物理验收。[前端三种反馈实验](../temporal-visibility/REPORT.md#三个前端分支的同输入对照)在其他分支完成。

**回放异常**　最终运行的外层调度进程收到 SIGTERM，返回 143，原因未定位。四个 ROS 子进程仍在独立运行。等待播放器结束、核对工作目录后，按脚本顺序向前端、记录器和参数节点发送 SIGINT。记录器确认关闭，子进程全部退出。重新执行评分和配对均成功，覆盖与上文逐帧核查一致。该次外层进程没有正常退出。

## 复现与材料

数据根以 `.env.local` 为准。`runs/adaptive-voxel-surfaces/` 下 `paired/` 和 `final/` 分别保存两轮构建、配置、日志、录包及评分。`final/manifest.json` 含提交、输入、校验和、测试和异常收尾记录，`final/comparison.png` 为结果图，`final/spatial/` 保存留出样本和逐对结果。保留在项目数据卷，未另作异地备份。

在本分支根目录执行，复用[父版冻结回放](../temporal-visibility/REPORT.md)和已有 ROS 依赖缓存。核对挂载和容量后继续，域 179 需空闲。输出写入新目录。

```bash
source .env.local
root="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$root"
df -h "$root"
source /opt/ros/jazzy/setup.bash
deps="$root/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros:$root/build_cache/native_validation_20261108T124116Z/project/install/ros"
export CMAKE_PREFIX_PATH="$deps:$CMAKE_PREFIX_PATH" AMENT_PREFIX_PATH="$deps:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$(cut -d: -f1 <<< "$deps")/lib:$(cut -d: -f2 <<< "$deps")/lib:$LD_LIBRARY_PATH"
data="$root/cache/slam_baselines/M3DGR_Dynamic01"
calib="$root/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json"
base="$root/runs/temporal-visibility/livo-paired"
o=$(mktemp -d "$root/runs/adaptive-voxel-surfaces/repeat-XXXXXX")
export TMPDIR="$o" ROS_LOG_DIR="$o/roslog" PYTHONPATH="$PWD/src:$PYTHONPATH"
exp=experiments/adaptive-voxel-surfaces
core=src/embodied_navigation/localization_mapping/unified_map_core
g++ -std=c++17 -O2 -I/usr/include/eigen3 -I"$core/include" "$exp/holdout.cpp" \
  "$core"/src/{adaptive_surface,temporal_texture,reversible_voxel_map}.cpp -o "$o/holdout"
python3 -B "$exp/holdout.py" "$base/window_capture" "$o/holdout" "$o/spatial"
MAKEFLAGS=-j4 colcon --log-base "$o/log" build \
  --base-paths "$PWD/src/embodied_navigation/localization_mapping/live_frontend" \
  --build-base "$o/build" --install-base "$o/install" --executor sequential \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
bash experiments/temporal-visibility/replay.sh "$o/install" "$data/sensors_livo_10hz_mcap" "$o/capture" 179 0.8
python3 -B scripts/eval_visibility_replay.py --capture "$o/capture" --output "$o/score" \
  --truth "$data/gt.tum" --calibration "$calib" --require-window
python3 -B "$exp/compare.py" --reference "$base/window_capture" --reference-metrics "$base/window/metrics.json" \
  --candidate "$o/capture" --candidate-metrics "$o/score/metrics.json" --output "$o/score/comparison.json"
```

## 工程验证

在 `02ce017` 的 LF 干净克隆上，系统 Python 3.12.3 编译通过。单测 1,739 项中 1,729 通过、7 跳过、3 错误，回归 94 项中 91 通过、3 跳过。错误和跳过名单与父版运行代码 `d81e033` 的 `livo-paired/tests.json` 相同。`49c0304` 只补充实验评测和说明。新增 [C++ 测试](../../tests/unit/test_adaptive_surface.cpp)由原有测试入口编译运行，覆盖换序、遮挡、分时建面、射线归属和修订后重放。原断言保留。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m compileall -q src scripts tests
taskset -c 2,4,7 python3 -B -m unittest discover -v -s tests/unit
taskset -c 2,4,7 python3 -B -m unittest discover -v -s tests/regression
# 在 vision-tools 的 Python 3.11 环境补测
taskset -c 8,10 python -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'
```

- 系统 Python 缺 `torch`，错误为 `test_go2_r_foot_broadcast_b4_safe`、`test_joint_6d_matches_fk_ekf_velocity_and_cov_parity`、`test_sym_inv_low_variance_and_rodrigues_zero_grad`。
- 单测跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。独立 PyTorch 环境 29 项通过 28 项，仅跳过 `test_frozen_policy_parity`。
- 回归缺 CPU USD 绑定，跳过 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。
