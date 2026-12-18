# 等预算视觉选择、静态支持和弱向恢复

[任务书](../../docs/design/livo-visual-observability/PLAN.md) · [用户原话](../../docs/design/livo-visual-observability/原话.md) · [公共约定](../../docs/design/livo-visual-observability/研究约定.md) · [首轮协议](../../docs/design/livo-visual-observability/PROTOCOL.md) · [追加登记](../../docs/design/livo-visual-observability/LINEARIZATION.md)

2026-12-16，`exp/livo-visual-observability`，固定父提交 `20019d7`。**保留为实验，暂缓替换 FAST-LIVO2 默认选点。** 在清晰且确实几何退化的解析走廊，弱向选择改善受控轴向扰动恢复。引入近距离高梯度运动面后，它更容易偏向该物体。限制在历史支持区域有时能反转结果。真实素材的局部试验尚未确认普遍收益。

## 哪些量真正测过

- 每种解析场景 64 次配对试验。每次独立取 256 个左右墙面、地板与顶面点面约束，96 个视觉块候选。参考亮度是解析正弦函数，当前响应按完整位姿扰动投影后重新采样。每块四行位于中心横纵各偏移 2 像素处，假定块内深度恒定。使用不同方向和频率生成各块，邻块没有强制拼成连续图像。
- **真实素材只用于生成截面**。从 M3DGR 原始 Corridor02 与 Dynamic03 各均匀取 32 处，全部取得同头时间的 D435i 彩色与对齐深度，配最近 Mid360 扫描。以首点后 50 ms 为中点估计，两组最大中心时差 49.77、49.89 ms。单扫未去畸变，在相机系截取 0.5 m 以外激光点并限制相机距离 12 m，沿用后端 `registration.estimate_normals`，随机抽取 256 点。没有跨帧激光关联，信息矩阵是几何代理。相机 640 × 480，内外参取包旁 `calibration.md`，相机右下前，深度毫米转米。
- 光度候选用真实灰度图平滑后梯度、有效深度 0.7 至 6 m、块内深度差小于 10 cm。分别平均 89.81、47.94 块。真实图像响应在同帧另一个亚像素位置双线性插值，位移由受控 SE(3) 扰动生成。激光响应也由同一扰动和独立噪声生成。**没有跑真实轨迹、动静分割或地图重建**。没有使用包内里程计、GNSS 或未来帧，不能把这些数字称为 ATE。
- 解析和真实素材试验均为单次联合最小二乘，非 19 维滤波前端。传感器与估计模型部分共享，试验只验证局部选择机制。主实验 6,080 条，包含解析主臂、两组噪声模型对照及真实截面。另有 5,888 条扰动试验。一倍组交叉重合 1,472 条。全量复算扣除计时后逐行一致。

## 数学与接口

实现见[算子](../../src/embodied_navigation/localization_mapping/visual_observability.py)、[测量生成](stimulus.py)、[评分](evaluate.py)。使用左扰动，位移在前，旋转在后，尺度矩阵 D 的对角元为 (1,1,1,¼,¼,¼)，即 4 m 特征长度。标准差为 4 mm 的六维等效扰动中，第三轴放大 2.5 倍。估计时六维先验标准差均为 15 mm，不读取注入值。

- 激光行 $[n^T,(p\times n)^T]D/0.02$。从激光信息阵取最小特征向量 u，不含视觉和姿态先验。记录最弱投影绝对误差、正交补误差、平移和转角。真实素材的前两个特征值之比中位数为 0.69 和 0.66。最弱向未必接近零空间，也未必是前进方向。
- 视觉行 $\nabla I^T J_\pi[I,-[p]_\times]D$，另有共享亮度偏移列。块内协方差 $4I+4\mathbf{1}\mathbf{1}^T$，白化后以整块为单位取 8 块共 32 行。亮度偏移先验标准差 5 灰度级。候选不足时拒绝，本次没有短缺。历史池由四次历史深度中至少两次在当前面 10 cm 内构成，缺测不支持。解析模拟假定已准确重投影，未接入另一分支的激光历史筛选。
- 选择器只接收几何先验、可见性与历史支持、梯度、位置和白化行。基准为 4×4 格按轮次取高梯度。全向按白化后的六列平方和，弱向按 $\|J u\|^2$，条件增益逐块选择使 $u^T(H+J^TJ)^{-1}u$ 最小的候选，u 追加零亮度分量。这与单弱向边际信息的对数增益排序一致，保留其余自由度和曝光耦合。各臂统一解七维状态，未把更新投影回弱向。
- 参考历史提交 `66c3291` 的 `unified_frontend_estimator_visual.cpp:61` 纹素弱子空间打分。本次比较整块、单弱向和条件增益，未复现或声称采用 Voxel-LIVO 内部选点策略。

## 首轮结果

以下为最弱向 RMSE，单位为等效毫米。解析走廊中该方向为光轴平移。支持筛选仅在注明时启用。

| 条件 | 纯几何 | 分区梯度 | 全向 | 弱向 | 条件增益 |
|---|---:|---:|---:|---:|---:|
| 清晰 | 9.670 | 3.181 | 2.125 | 1.929 | 1.603 |
| 微弱纹理 | 9.670 | 9.606 | 9.602 | 9.954 | 10.097 |
| 重复纹理 | 9.670 | 9.631 | 9.044 | 9.315 | 9.418 |
| 18% 深度标准差 | 9.670 | 3.457 | 3.116 | 2.638 | 2.310 |
| 15 级曝光偏移标准差 | 9.670 | 3.293 | 2.157 | 1.925 | 1.600 |
| 遮挡 | 9.670 | 3.857 | 2.406 | 2.280 | 1.892 |
| 遮挡且限历史支持 | 9.670 | 3.495 | 3.281 | 3.190 | 2.952 |
| 横穿 | 9.670 | 5.601 | 4.776 | 7.131 | 3.534 |
| 横穿且限历史支持 | 9.670 | 3.823 | 2.286 | 2.287 | 1.808 |
| 由静转动且限历史支持 | 9.670 | 5.820 | 4.804 | 7.127 | 3.877 |
| Corridor02 素材 | 5.059 | 4.235 | 5.702 | 4.363 | 7.785 |
| Dynamic03 素材 | 5.143 | 4.833 | 4.547 | 4.288 | 4.130 |

清晰走廊里，网格、全向、弱向、条件增益的**三轴平移 RMSE** 依次为 5.415、4.825、5.325、5.266 mm。条件增益的正交补误差 7.696 mm，高于网格的 6.366 mm。重复纹理条件增益的平移误差达 21.505 mm，高于纯几何 11.204 mm。单方向改善不能替代整个位姿验收。忽略块内相关后清晰场景的弱向选择误差从 1.929 升到 2.478 mm，曝光偏移近乎锁死时曝光组从 1.925 升到 8.878 mm。

横穿模拟人为设置近距离高对比目标，额外移动 2.5 像素。弱向选中的动态行占比 99.4%，筛后为零。网格与弱向四格差分之差为 −3.07 mm。由静转动时当前测量完全相同，只替换历史深度。动态行仍占 99.4%。遮挡场景加入历史支持限制后平均候选由 68 降至 22.4，弱向收益回退。下一步应在历史候选上用留出的当前运动证据复核，并检查覆盖，不能把历史静态永久化。

同截面有放回配对重采样 4,000 次，弱向减网格的 95% 百分位区间，清晰为 [−2.04, −0.49] mm，Corridor02 为 [−0.86, 0.81]，Dynamic03 为 [−1.75, 0.59]。序列内截面存在相关性，区间仅作描述。Python 选点中位数在清晰场景为网格 47、全向 15、弱向 17、条件增益 739 微秒，不含建图与估计。离线并发负载下不能用于实时承诺。

## 追加扰动

保持噪声、先验和测量截面不变。下表为全平移 RMSE，毫米，依次为纯几何、网格、弱向和条件增益。

| 素材 | ¼ 倍 | ½ 倍 | 1 倍 | 2 倍 |
|---|---|---|---|---|
| Corridor02 | 6.05 / 2.56 / 3.35 / 2.82 | 5.95 / 2.85 / 3.85 / 3.24 | 5.79 / 5.83 / 7.43 / 6.77 | 5.68 / 17.36 / 19.78 / 18.31 |
| Dynamic03 | 5.93 / 3.39 / 3.61 / 3.17 | 5.92 / 3.85 / 4.02 / 3.66 | 5.92 / 7.33 / 7.14 / 7.09 | 5.97 / 15.99 / 15.41 / 15.08 |

优先验证多尺度重投影、步长控制、独立像素残差下降和退回纯几何，然后比较选点。扰动幅度同时改变了信噪比，不能将全部差异归因于线性化。下一轮接入真实前端须保留实际对应、曝光变量、时间同步和在线轨迹，在未参与选择的视角核验重建。

## 复现与验收

数据卷位置为 `$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-visual-observability/20261216-preregistered`。原始袋、标定、输入截面校验及工作树快照见 `sources.sha256`、`manifest.json` 和 `worktree.patch`。先在对应工作树复原提交与补丁。使用系统 Python 3.12、numpy 1.26.4、scipy 1.11.4。提取需要可导入 rosbags 0.11.3 与 OpenCV 4.6.0，本次经独立的 ROS Python 包目录提供。使用卷上既有 `input` 可跳过提取。每轮使用新目录，勿覆盖已有记录。

```bash
set -e
source .env.local
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
e=experiments/livo-visual-observability
run="$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-visual-observability/${RUN_ID:?请指定新编号}"
mkdir -p "$(dirname "$run")"
mkdir "$run"
taskset -c 8-9 python3 -B "$e/extract.py" "$PROJECT_DATA_ROOT/SLAM/M3DGR" "$run/input"
taskset -c 8-9 python3 -B "$e/evaluate.py" "$run/input" "$run/scores.csv"
taskset -c 8-9 python3 -B "$e/scales.py" "$run/input" "$run/scales.csv"
for arm in evaluate scales; do
  taskset -c 8-9 python3 -B "$e/$arm.py" "$run/input" "$run/$arm-replay.csv"
done
python3 -B "$e/summarize.py" "$run/scores.csv" > "$run/summary.json"
python3 -B "$e/summarize.py" "$run/scales.csv" > "$run/scales.json"
python3 -B "$e/verify.py" "$run"
python3 -B -m unittest discover -s tests/unit -p test_visual_observability.py -v
```

定向单测 7/7 通过，包含独立有限差分、显式消元、协方差白化、预算及遮挡。补充全仓验证运行 `python3 -B -m compileall -q src scripts tests experiments/livo-visual-observability` 及 `python3 -B -m unittest discover -s tests/unit -v`、`python3 -B -m unittest discover -s tests/regression -v`。环境同上，缓存与临时文件在数据卷。详见 `unit.log`、`regression.log` 和 `torch.log`。

- 编译检查通过。系统 Python 单测 1,454 项，1,444 通过、7 跳过、3 项缺 torch 导入错误，无断言失败。数据卷 vision-tools 环境单独运行 `python -B -m unittest discover -s tests/unit -p test_proprio_joint_ekf.py -v`，7/7 通过。
- 跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。
- 回归 60 项，57 通过，3 项因缺 USD 绑定跳过，分别为 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。未合入，未执行 Isaac 在线闭环及独立 LF 克隆验收。
