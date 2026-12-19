# Wave 2A 中端双向占据动态分割与可插拔 Track 实验报告

**日期**：2026-12-19  
**分支**：`exp/slam-midterm-dynamic-occupancy`（基于 `feat/slam-midterm-map-bridge @ 2e4e5f9`）  
**数据输入**：`$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-isaac-walk/20261217-moving`（仅通过 CLI 参数传入，只读）

## 1. 实现范围

在 `src/embodied_navigation/localization_mapping/midterm_map/` 新增两份正交模块并在 `__init__.py` 统一导出，未修改 `third_party/fast_livo2/fast_livo2_core/` 或既有 `store.py`/`queries.py`/`types.py`：

1. **Wave 2A-1（`dynamic_occupancy.py`）**：
   - `SurfaceLifecycleState`（`CANDIDATE`/`ACTIVE`/`VERIFIED`/`DISPUTED`/`EVICTED`）与 `PointDynamicClass`（`STATIC`/`DYNAMIC_FREE_SPACE`/`DYNAMIC_OCCLUSION`/`DYNAMIC_SURFACE_EVICTED`/`UNKNOWN`）；
   - `estimate_local_support_mask`：按 `support_cell_size` 水平格网划分 `3×3` 子格提取局部最低点并迭代内点精修 `z = a*x + b*y + c`（最大倾角 `35°`），覆盖地面/斜坡/楼梯且不假设 `z==0`；
   - `FreeSpaceGrid`：按安全自由段体素化（`int64` 打包键 + `np.searchsorted` 查表）记录按帧去重的自由计数与静态占据计数，排除射线自身终点及当帧静态占据体素，采用 `free_count >= ever_free_min_count and free_count > occ_count` 双向判定降低掠射自污染；
   - `RangeImageOcclusionDetector`：维护上一帧子图系点云并重投影至当前雷达球面距离图 `(az, el)`，对上一帧距离图做邻域最小值膨胀（方位角环绕），检测 `prev_depth - curr_depth > depth_jump_thresh` 的迎面遮挡候选；
   - `MidtermDynamicOccupancyEngine`：过滤前调用 `trace_ordered_rays`，`UNKNOWN`/`OCCLUDED` 零投票，`HIT`/`FREE`（含 `frozen=True` 表面）持续记证；支持矛盾区局部静态/动态子面拆分、冻结鬼影清退、视觉 Patch 同步失效与 `HotMapDoubleBuffer` 发布；判定结束后仅用非动态射线更新 `FreeSpaceGrid`。
2. **Wave 2A-2（`dynamic_tracker.py`）**：
   - `cluster_dynamic_points`：网格哈希（边长 `eps / sqrt(3)`）+ 并查集欧氏连通分量聚类，硬排除 `support_mask`；
   - `IMMTrackFilter`：统一 6D 笛卡尔状态双模型（`CV` + `CTRV`）交互多模型滤波，兼容低速行人与 `15 m/s` 高速弯道车辆；
   - `estimate_cluster_velocity_icp` 与 `deskew_dynamic_cluster_points`：trimmed 平移 ICP 速度估计与帧内束时去畸变（在提供 `point_time_offsets_ns` 时先对齐 `curr_pts` 与 `prev_pts` 消除偏置）；
   - `MidtermDynamicTracker`：`linear_sum_assignment` 匈牙利关联（IMM 马氏距离 + 3D 尺寸相似度，无 IoU 依赖），支持新建/确认/滑行/删除/`handoff_to_backend_4d`；`predict_prior_mask` 仅对已确认且确有运动的轨迹生效，并且 `tracker.update` 仅接收观测动态掩码（切断先验框自膨胀正反馈）。

## 2. 调试中发现并修复的真实缺陷

1. **去畸变系统偏置（`dynamic_tracker.py`）**：初版仅对 `prev_pts` 去畸变而未对 `curr_pts` 去畸变，导致 `1.2 m/s` 行人速度 RMSE 达 `0.600 m/s`。对 `curr_pts` 在 ICP 前同步去畸变后恢复到 `< 0.5 m/s` 通过。
2. **掠射射线自由空间自污染（`dynamic_occupancy.py`）**：在真实 OS1 32 线 `lobby-walk`（`--point-stride 4`）上，初版 `FreeSpaceGrid` 仅排除本射线终点体素，导致相邻掠射射线将斜墙/天花板/地板体素误标为 `ever-free`（`SA=0.6651`，`AA=0.8069`，90% 误检距首帧静态点 `<= 0.154 m`）。加入当帧 `occ_keys` 排除（`SA→0.7339`）与双向占据计数 `free_count > occ_count` 后，`lobby-walk`（`stride=4`）升至 `SA=0.8896`、`AA=0.9170`（误检减少 `67.0%`）。
3. **静止误检簇先验框正反馈雪崩（`dynamic_tracker.py` + `dynamic_occupancy.py`）**：在真实 `lobby-walk` 上，初版 `predict_prior_mask` 无条件外扩 `>= 0.25 m` 并回馈 `tracker.update`，使误检墙体逐帧膨胀，`2A-1+2A-2` 的 `SA` 跌至 `0.3209`（峰值 `160–171` Track）。改为仅对运动轨迹（`speed >= stationary_speed_thresh`）施加紧致先验（`min(0.20, 0.05 + 0.02 * speed)`），且 `tracker.update` 仅吃观测掩码后，`lobby-walk`（`stride=4`）`SA` 回升至 `0.8565`（`+53.56 pts`），`AA` 升至 `0.9010`。

## 3. 确定性单元测试结果

`tests/unit/test_midterm_dynamic_occupancy.py` 覆盖 7 个场景：
1. 物理误差死区、大掠射角与无效回波（`NaN`/零距/超距）严格零投票；
2. 冻结平面（`frozen=True`）鬼影穿空清退 + 绑定视觉 Patch 失效 + `HotMapDoubleBuffer` `< 1 ms` 消费；
3. 高速车辆（`15 m/s`，单帧 `1.5 m`）触发 `ever-free` 与 `RangeImage` 迎面遮挡首现拦截；
4. 紧贴静态墙慢移白板触发矛盾区局部细分，静态墙保留（绑定有效）且动态子面清退；
5. `20°` 斜坡行走动态物体，`0%` 斜坡静态点被误吞，聚类硬排除支撑面；
6. 同时跟踪 `1.2 m/s` 行人与 `15 m/s` 弯道车辆（含真实帧内束时畸变与去畸变），`IDSW == 0`、两类目标速度 RMSE `< 0.5 m/s`、快照写入 `MidtermSpatialMap`，且关闭 `2A-2`（`enabled=False`）与不传 `tracker` 时 `2A-1` 输出逐点完全一致；
7. 动态目标持续静止超过 `stationary_handoff_s` 后触发 `handoff_to_backend_4d` 并停止导出实时快照。

校验命令与结果：
- `PYTHONPATH=src python3 -B -m compileall -q src scripts`：exit 0；
- `PYTHONPATH=src:tests/unit python3 -B -m unittest -v tests/unit/test_midterm_dynamic_occupancy.py tests/unit/test_midterm_map_bridge.py tests/unit/test_architecture_guards.py`：`19/19` PASS；
- `PYTHONPATH=src python3 -B -m unittest discover -s tests/regression`：`60` 条（`57` pass / `3` skip / `0` fail）。

## 4. 本机 `livo-isaac-walk` 全密度实测对照（`stride=1`）

评测脚本：`experiments/slam-midterm-dynamic-occupancy/eval_local_isaac_walk.py`（249 行）。使用各段原生 FAST-LIVO2 `results/<seq>/ref/post_vio_odometry.tum` 插值位姿（共评估 125 帧，`t=1.4–13.8 s`），全密度 OS1 32 线输入（`~32,000` 点/帧，`max_range=30.0 m`）；`person.i8` 仅在 `process_frame` 返回后用于离线计算 `SA`/`DA`/`AA`。

| 序列 | 实验臂 | 含人帧数 | SA（静态正确率） | DA（动态召回率） | AA（均衡准确率） | 单帧均值 (ms) | P95 (ms) | 峰值 Track 数 | `free` 分类点数 | `occ` 分类点数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corridor-walk` | `2A-1` | 89 | 0.9391 | 0.9628 | 0.9509 | 65.66 | 70.69 | 0 | 268,686 | 8 |
| `corridor-walk` | `2A-1+2A-2` | 89 | 0.9133 | 0.9634 | 0.9383 | 94.18 | 141.63 | 67 | 268,702 | 100,645 |
| `lobby-walk` | `2A-1` | 76 | 0.9230 | 0.9511 | 0.9370 | 135.96 | 144.93 | 0 | 326,332 | 0 |
| `lobby-walk` | `2A-1+2A-2` | 76 | 0.8641 | 0.9525 | 0.9083 | 258.74 | 436.48 | 177 | 319,725 | 240,582 |
| `room-walk` | `2A-1` | 72 | 0.9487 | 0.9517 | 0.9502 | 97.29 | 104.13 | 0 | 222,067 | 4 |
| `room-walk` | `2A-1+2A-2` | 72 | 0.8989 | 0.9564 | 0.9277 | 167.33 | 234.65 | 106 | 217,190 | 202,207 |
| `stairs-walk` | `2A-1` | 89 | 0.9114 | 0.9691 | 0.9403 | 133.49 | 142.72 | 0 | 371,706 | 0 |
| `stairs-walk` | `2A-1+2A-2` | 89 | 0.8448 | 0.9732 | 0.9090 | 256.31 | 407.54 | 163 | 366,399 | 266,208 |

四区算术平均：
- **`2A-1`**：`SA = 0.9306`，`DA = 0.9587`，`AA = 0.9446`，单帧平均 `108.1 ms`；
- **`2A-1+2A-2`**：`SA = 0.8803`（`-0.0503`），`DA = 0.9614`（`+0.0027`），`AA = 0.9208`（`-0.0238`），单帧平均 `194.1 ms`。

单测补充对照（`lobby-walk`，全密度 125 帧，仅运行 `RangeImageOcclusionDetector` 不启用 `FreeSpaceGrid`）：`SA = 1.0000`（仅 `8` 个静态误检）、`DA = 0.0246`（`531 / 21,554`），说明对慢速步行行人，`FreeSpaceGrid` 贡献了绝大多数召回，同时也引入了几乎全部静态误检；而 `RangeImageOcclusionDetector` 在慢行场景几乎零误检，更适合捕捉高速物体首现与大幅迎面遮挡。

## 5. 已知局限与风险

1. **残留静态误检簇对 `2A-2` 先验的负面影响**：在真实室内场景中，`2A-1` 尚余 `5.1%–8.9%` 的静态误检点（多位于远离机器人的地板/天花板掠射边界与几何角点）。当开启 `2A-2` 时，这些零散误检簇会生成 `67–177` 个短命 Track，经 `predict_prior_mask` 造成额外 `2.6–6.7 pts` 的 `SA` 回退，并使单帧耗时增加 `43%–92%`。后续应在 `2A-2` 中增加“累计位移/局部持续时间”准入或将 `prior_mask` 仅用于关联提示而非直接覆写逐点动态标签。
2. **本机实测未挂载在线 `SurfaceElement` 建面**：`eval_local_isaac_walk.py` 中 `MidtermSpatialMap` 初始无预建表面元素，因此真实数据评测仅覆盖了 `FreeSpaceGrid`、`RangeImageOcclusionDetector`、`estimate_local_support_mask` 与 `MidtermDynamicTracker`；双向射线-面元生命周期演进、冻结鬼影清退与矛盾区细分目前仅由确定性单测验证，需待与前端建面链路联调后再做真包验证。
3. **Python 原型实时性**：`2A-1` 在 32k 点/帧全密度下均值 `65.7–136.0 ms`，在 `lobby-walk` 与 `stairs-walk` 略超 `100 ms`（10 Hz）预算；工程化落地需下沉 `FreeSpaceGrid` 射线步进与距离图投影至 C++17。
4. **已知数据标签限制**：`livo-isaac-walk` 原始记录存在 `250` 个超出出场时段且超两渲染步容差的 `person.i8` 异常标签（四区分别 `127/4/5/114`），且四区均无高速车辆（`15 m/s`）与跨楼连续闭环轨迹，评测结论不能直接外推到室外高速驾驶场景。
5. **定位误差未闭环评估**：本报告仅评测逐点动态分割与运行耗时，尚未把过滤后的点云回喂 FAST-LIVO2 前端验证 ATE/RPE 改善。
