# 既有后端与历史修订

2026-12-16 · `exp/livo-backend-correction` · 父提交 `20019d7` · [任务书](../../docs/design/livo-backend-correction/PLAN.md) · [用户原话](../../docs/design/livo-backend-correction/原话.md) · [公共约定](../../docs/design/livo-backend-correction/研究约定.md)

**结论**　这份双层楼仿真回放中，已有图优化加一次终局平面 BA 能把全程对齐的轨迹误差从 62.15 mm 降至 13.99 mm，首发值完全不变。要改善当时的定位，还需在运行中更新。周期 BA 对首发的帮助远大于单加回环。增加回环对齐后的微小优势随评分方式改变。六组全量回放都成功，仍需在真实动态退化路线独立验证。

## 从原话到算法

Q1、Q6 关注可否在 FAST-LIVO2 后面纠正历史。仓库已有 [回环提议](../../src/embodied_navigation/localization_mapping/backend/loop_proposer.py)、[优化调度](../../src/embodied_navigation/localization_mapping/backend/optimizer.py)和 [MapStore](../../src/embodied_navigation/localization_mapping/backend/map_store.py)。地图的持久记录含帧键、时戳、局部激光点、前端里程计和外参。重放重新构图，旧世界位姿不参与新图的先验。图优化修改关键帧位姿，查询时将局部点重投影。首发轨迹取当步通过准入的修正变换乘以前端位姿。终局可改历史，无法改变当时已发出的位姿。

Q2、Q9 要求检查建图与定位是否同步改善。固定首帧规范，位姿图边惩罚 log(Zᵢⱼ⁻¹ Tᵢ⁻¹ Tⱼ)，加地板和重力等先验。平面项将每帧的点数、一阶矩、二阶矩变换到同一局部原点，按法向与偏移聚类。消去平面后，对点簇协方差最小特征值 λ₀，当前 [C++ 核](../../src/embodied_navigation/localization_mapping/backend/_cpp/slam_backend_accel.cpp) 代价为 m c² log(1 + λ₀/(σ²c²))，m 为该簇的帧观测数。固定格 1 m，平面噪声 0.03 m，窗口 30 帧，每 10 帧触发局部、50 帧触发全局，回环可改变调度。图优化、体素面元与视觉纹理块有不同的观测和更新接口。本实验未接入视觉或 Mesh 残差。

## 设计与数据

- 复用 11 月双层楼历史 Isaac 仿真记录，关键帧 1,916 个，仿真时间 4.3 至 3,577.3 秒，使用已冻结里程计及局部点云。四组共享 [V4 配置](../../configs/localization_mapping/slam_combined_lidar_gravity_ba.json)，公共图 G 保留地板、重力、静止检测、相邻帧 ICP 修复与修正准入。L 指允许 ScanContext 候选经几何验收，关闭时把最近排除数扩至 1,916。B 指在线滑窗、周期全局和终局 BA。关闭在线 BA 会改变重力图优化调度，G+B 不能当作纯平面残差消融。
- 四组全部前端输入位姿、时间、杆臂和真值数组逐项相同。每组摄入错误 0，缺图节点 0。仿真真值只参与评分。按预检中 IMU 相对 base 的杆臂 (0.0201531, 0, −0.0051090) m 转到机体原点。
- 见过公共图和图加 B 的结果后，追加两组 T，只在终局全图执行一次 BA，固定其余调度。两对 `online_adopted`、`online_graph`、前端和真值、对齐变换逐元素相同，回环事件文件逐字节相同。单次 T 分别耗时 2.86、2.62 秒。
- 历史 12 月 13 日报告使用另一个有未提交改动的 `32b90fa` 工作树，解析配置还包含本树没有的 `adaptive_geometry`。本轮重新计算所有组。历史 52 次回环及 14.2 mm 不能直接用作本轮组合臂。

## 定位结果

两个对齐方法均不估尺度。全程按各轨迹分别做刚体 Umeyama。起始用前端最初 5 秒求一个共用变换。5 m 相对平移误差取 1,830 对。表中距离均为 RMSE，单位 mm，角度为度。按顺序重放不含 ROS 调度延迟，未测导航采用修订后的闭环行为。

### 首发值

| 算法 | 全程位置 | 起始位置 | 全程角度 | 5 m 相对平移 |
|---|---:|---:|---:|---:|
| 前端 |398.51|1057.25|3.116|106.67|
| G |62.26|114.41|0.315|41.03|
| G+L |63.34|81.92|0.463|40.77|
| G+B |19.96|21.13|0.270|32.33|
| G+L+B |18.75|21.21|0.335|30.50|

### 终局值

| 算法 | 全程位置 | 起始位置 | 全程角度 | 5 m 相对平移 |
|---|---:|---:|---:|---:|
| G |62.15|114.42|0.177|33.48|
| G+L |49.32|69.78|0.261|29.08|
| G+B |13.03|15.04|0.165|21.78|
| G+L+B |12.65|17.92|0.163|18.32|
| G+T |13.99|17.26|0.169|23.16|
| G+L+T |14.18|17.33|0.164|18.27|

全程位置误差的四格交互量 y(L+B) − y(L) − y(B) + y(G) 首发约 −2.29 mm，终局约 +12.45 mm。回环和 BA 的终局收益有重叠。B 会改变被采纳的关联和调度，与 L 共同改变运行轨迹。该量只描述这条序列，没有独立重复或显著性结论。

| 算法 | 采纳回环 / 同步通过修正准入 | BA 提交 | 末次簇 / 帧簇观测 | 墙钟 s | 每步 P95 ms |
|---|---:|---:|---:|---:|---:|
| G |0 / 0|0|—|29.2|37.5|
| G+L |62 / 24|0|—|235.8|294.8|
| G+B |0 / 0|184|4191 / 63665|46.1|29.7|
| G+L+B |61 / 22|221|4187 / 63648|257.3|299.3|
| G+T |0 / 0|1|4160 / 63668|30.5|30.9|
| G+L+T |62 / 24|1|4168 / 63714|240.5|300.5|

同步通过指同一步的事件中 `loop` 和 `adopted` 都为真。准入也可能接纳独立里程计修复或稍后接纳历史修正。所有含 BA 臂的终局求解均使用 C++、收敛并提交。G+L+B 峰值 1,755 ms。并行开发负载下的墙钟用于排查热点，不能证明实时性。

## 地图留出验证

只在前两组跑完后确定评分细节。采集的缓存 MCAP 含 12,840 条 RTX 扫描，缓存中 90,306 个真值位置与原采集按时间插值逐坐标差不超过 1 微米。每 120 条选一帧，107 个候选中整次扫描离后端关键帧至少 0.30 秒的有 65 帧，覆盖 87.2 至 1,822.7 秒。每帧从量程 0.5 至 12 m 均匀无放回取 1,024 点，共 66,560 个。按原生逐点发射时间与真值位姿还原世界坐标。此留出针对后端关键帧，前端可能看过原始扫描。地图由全程 6,144,311 个关键帧点按各自轨迹重新拼合，首发拼图也在离线评分。无独立场景表面真值，测量只代表单向几何一致性。

每点取最近 12 个地图点，最远不超过 35 cm。用协方差法向拟合有限平面，厚度标准差至多 25 mm，第二主方向标准差至少 20 mm。按共同有效点求到面的 RMSE。用真值关键帧位姿拼图仅作噪声参照。以下取初始共用对齐，单位 mm。

| 拼图位姿 | 原始面支持率 | 原始最近邻 10cm 内 | 原始共同 RMSE | 均匀后面支持率 | 均匀后共同 RMSE | 均匀后全体最近邻 P95 |
|---|---:|---:|---:|---:|---:|---:|
| 真值参考 |22.89%|99.99%|7.98|99.34%|7.54|33.56|
| 前端 |35.08%|80.95%|68.81|82.18%|59.89|603.17|
| G 首发 |44.75%|97.32%|38.96|86.56%|38.89|89.81|
| G 终局 |44.42%|97.07%|40.08|88.02%|39.09|93.17|
| G+L 首发 |34.77%|99.63%|27.74|93.09%|29.93|67.49|
| G+L 终局 |29.06%|99.77%|21.26|97.39%|27.94|65.10|
| G+B 首发 |25.27%|100.00%|10.17|98.52%|8.61|35.34|
| G+B 终局 |23.26%|99.99%|9.34|99.35%|10.16|35.20|
| G+L+B 首发 |24.67%|100.00%|9.46|98.65%|8.50|35.33|
| G+L+B 终局 |23.34%|99.99%|8.79|99.32%|9.57|34.75|

原始共同支持仅 3,150 点。真值拼图支持率也很低，提示重叠密集会缩小近邻支撑域。看到该结果后追加统一 5 cm 世界格质心降采样，保持平面与查询条件不变，共同支持增到 43,081 点。组合臂终局比首发的 P95 更小，均匀后的到面 RMSE 却上升。两种评分的共同有效点不同，不能据此推断墙面确实变差。全程刚体对齐下，均匀化后共 39,475 点，G、G+L、G+B、G+L+B 终局分别为 29.66、28.56、9.59、8.95 mm。T 仅用于轨迹和终局前等价性复核。

## 复现

在本工作树根目录，按数据卷规则选新目录。Linux、Python 3.12.3、NumPy 1.26.4、SciPy 1.11.4、ROS 2 Jazzy 与系统 C++/Eigen。先读卷内 `AGENTS.md` 并核验挂载和容量。原收据位于 `runs/livo-backend-correction/20261216-v4-decomposition/manifest.json`，原始两次启动壳存于 `first-source/`。合并精简后的入口生成的六份配置已逐字节核对一致。

```bash
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
origin="$data/runs/20261123-stage1-twofloor/stage1_visual_backend_twofloor_20261123T002000Z"
ds="$data/cache/slam_baselines/Isaac_TwoFloor_Explore"
out="$data/runs/livo-backend-correction/$(date -u +%Y%m%dT%H%M%SZ)"
taskset -c 16-19 bash experiments/livo-backend-correction/compare.sh "$origin" "$out" arms
taskset -c 16,18 bash experiments/livo-backend-correction/compare.sh "$origin" "$out" terminal
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="$PWD/src:$PYTHONPATH" XDG_CACHE_HOME="$out/cache" TMPDIR="$out/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmd=(python3 -B scripts/eval_slam_heldout_geometry.py --source "$origin" --run "$out")
taskset -c 16 "${cmd[@]}" --sample "$ds"
for method in initial umeyama; do
  taskset -c 17 "${cmd[@]}" --alignment "$method"
  taskset -c 17 "${cmd[@]}" --alignment "$method" --uniform
done
PYTHONPATH=src:tests/unit python3 -B -m unittest -v test_oriented_planar_ba test_slam_backend_stabilization test_slam_factor_graph test_slam_backend_evaluation test_slam_heldout_geometry test_architecture_guards
```

四套既有测试 64 条，新增时间隔离、边界、细线和杆臂四条，架构守护五条均通过。首次评分沿用旧回放数组名失败，按本树已对齐机体数组修正，四种评分均已重跑成功。

**下一步**　保持实验分支待验证。先在独立真实动态与退化路线重复四格，测时间顺序、未见视角重影、双向覆盖与反馈延迟。在反馈试验中，关键帧以地图版本为单位提交新锚点，旧查询快照失效后再重建受影响的空间索引。前端滤波器若已经融合过同源测量，需要独立检查相关性。未做滤波先验重置、动态因子撤销、视觉联合 BA、导航在线闭环或合入。
