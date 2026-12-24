# Phase 6 双层动画行人接入与长程探索实测报告

> 日期：2026-12-24｜分支：`feat/embodied-v1-integration`（起点 `f33a773`）
> 运行目录：`$PROJECT_DATA_ROOT/embodied-navigation/runs/phase6-dynamic-twofloor-100m/`（`ROS_DOMAIN_ID=222`）
> 隔离声明：未改动 `main` 或原分支；未推送远端；未触碰 `M3DGR/Dynamic02.bag`；未保留任何运行产物或 `.env.local` 入库；零模拟器真值输入导航/规划/定位。

---

## 1. 核心结论（诚实口径）

1. **两层楼真实骨骼动画行人已落地并双模态实锤**：在 `office_deinstanced_flattened.usdc` 会话层挂载 **3 位骨骼步态行人**（地下室大厅红衣、二楼大厅蓝衣、二楼走廊绿衣，`biped_demo_meters.usd` + `walk.skelanim.usd`，`81` 帧、`33,560` 三角面 + 同级运动学胶囊碰撞体）。
   - **前视 RGB**：清晰可见行人迈步、摆臂、到达端点折返转身；
   - **32 线 RTX LiDAR**：行人包围盒稳定命中 **`105–155` 点/扫**（`y_mean: -1.631 → -1.483 → +0.874 m`），且在 `v4` 地下室 2D 占据图（`x ≈ +3.53 m`）中留下了清晰的动态鬼影带，直观复现了长程探索中动态行人对静态地图的污染。
2. **最高真值物理里程为 `85.81 m`（距 `100 m` 目标尚差 `14.19 m`，未虚报碰撞后发散的 SLAM 里程）**：
   - 主成果 **`v4`** 连续运行 **`21m19s`（`t = 921 s`）零崩溃**，优雅收尾（`capture_exit=0`、`backend_exit=0`、`map.json 418,999 B`）；
   - **真实物理里程**（`truth_scoring_stream.jsonl` 事后核验）：总计 **`85.81 m`**（碰撞前 **`78.78 m`**，地下室 `54.38 m` + 两段楼梯自主登顶二楼 **`Δz = +3.36 m`**，物理高度 `[-3.00, +0.36] m`）；
   - **SLAM 后端实时表现**：**`514` 关键帧、`22` 次真实回环、`67/67` 平面 BA 提交**（累计 `2.36 s`，`1,318` 平面簇 / `19,239` 观测，`zupt_pivot_count=50`，`last_error=None`）；
   - **二楼面对面会合**：`stair_floor2_top/rgb.png` 清晰拍到二楼蓝衣行人迈步走过 `RECEPTION` 前台。
3. **真实物理碰撞暴露出下一代安全护栏核心缺口**：
   - `v4` 在二楼人工盲推 `+X` 脉冲（未开快选抢占）时，左前腿与 `ped_upper_hall_Collider` 发生真实 PhysX 碰撞（`t = 909.32 s`, `impulse = 108.54 N·s`），导致侧翻与 SLAM 里程跳变（`1,489 m`）；
   - `v5` 在一楼返航途中于侧后方盲区与 `ped_basement_lobby_Collider` 发生真实 PhysX 碰撞（`t = 219.65 s`, `impulse = 57.67 N·s`, `8` 对接触）。
   - **根因结论**：仅靠 **前视 RGB 云端快选**（`~700–1,000 ms` RTT + `min_hits=2` 迟滞 + 无侧后方视野），且 `PCT/SCAN` 尚未消费在线动态占据/跟踪信号时，无法阻止运动学行人从侧后方盲区撞击或盲推脉冲穿行。

---

## 2. `v1`–`v5` 五轮实测演进与缺陷闭环

| 轮次 | 真值/里程 | 楼层与回环 | 退出状态 | 暴露问题与已落地修复 |
|---|---|---|---|---|
| `v1` | 启动验证 | 1F（双模态行人实锤） | `exit 0` | `yaw` 动作字段误传 `yaw_delta_rad` → 修正为契约字段 `delta_yaw_rad` |
| `v2` | `2.49 m`（估计） | 1F / `kf=177` / `0` 回环 | `exit 1`（楼梯边电机保护） | `3 Hz` 快选 `cancel_accepted` **4/4 打通**；发现 `prefix_b_images` 冻结出生点前 4 帧（含红衣行人）引发幽灵行人持续误抢占 → 修复为抢占模式仅送当前帧 + `min_hits=2` 迟滞 + `25 s` 冷却 + `turning_circle` 护栏 |
| `v3` | `52.54 m`（估计） | 1F / `kf=268` / **`12` 回环** / 0 行人碰撞 | `exit 139`（`t=471.6 s`） | `20 Hz` 跨子帧 `points_attr.Set` 刷新 `3×16,782` 顶点触发 `librtx.rtxsensor` 段错误 → 修复为对齐 `render_tick` 的 `10 Hz` 纯 TLAS 位姿更新 + 同层 `14 m` 内 `5 Hz` 骨骼网格 LOD |
| **`v4`** | **`85.81 m` 真值**（碰撞前 `78.78 m`） | **1F + 两段楼梯 + 2F（`Δz=+3.36 m`）** / `kf=514` / **`22` 回环** | **`capture=0, backend=0`**（`21m19s` 零崩溃） | **5 Hz LOD 彻底根除崩溃**；1F 红衣行人零碰撞（`min_sep=0.832 m`）；楼梯口盲区（`x=+0.43`）致 `cands: []`，人工盲推 `+X` 撞上二楼蓝衣行人（`impulse=108.54 N·s`） |
| `v5` | 返航阶段中断 | 1F / `kf=154` / `4` 回环 | 手动 `stop` | 返航时侧后方盲区遭 `ped_basement_lobby_Collider` 撞击（`t=219.65 s`, `impulse=57.67 N·s`, `8` 对接触），导致侧翻与 LIVO 发散 |

---

## 3. 代码变更与单测验证

- 新增 [animated_pedestrians.py](../../src/embodied_navigation/simulation/dynanav/capture/animated_pedestrians.py)：纯 CPU 可导入配置解析与轨迹运动学、USD Session Layer 骨骼步态预蒙皮（`81` 帧/`33,560` 三角面）、同级运动学胶囊碰撞体、`10 Hz` TLAS + 同层 `14 m` 内 `5 Hz` 骨骼网格 LOD。
- 接入 [capture_go2_rgbd.py](../../src/embodied_navigation/simulation/dynanav/capture_go2_rgbd.py)（保留原退役 `pedestrian`/`dynamic_hold` `ValueError` 守卫不变）与 [experiment.py](../../src/embodied_navigation/simulation/dynanav/experiment.py)。
- 新增双层配置 [twofloor_animated_pedestrians.json](../../configs/simulation/dynanav/twofloor_animated_pedestrians.json)（零本机绝对路径）。
- 升级 [dynanav_phase5_runner.py](../../src/embodied_navigation/agent/adapters/dynanav_phase5_runner.py) 与 [run_dynanav_phase5_task.py](../../scripts/run_dynanav_phase5_task.py)（`124` 行）：支持 `3 Hz` 快选迟滞抢占（`cancel` 带 `action_epoch`、续接会话同步、仅送当前帧、转弯不安全降级 `HOLD_WAIT`）、防连续 `scan` 死循环、三段中轴纠偏爬楼梯与二楼盲区兜底候选。
- 单测与守卫：新增 [test_animated_pedestrians.py](../../tests/unit/test_animated_pedestrians.py)（`4/4`）、扩展 [test_phase5_live_runner.py](../../tests/unit/test_phase5_live_runner.py)（`2/2`）、[test_architecture_guards.py](../../tests/unit/test_architecture_guards.py)（`5/5`）及 `compileall` 全部通过；纯 CPU Isaac USD 内存冒烟验证 `root_unchanged=True`。

---

## 4. 下一步建议（真正实现零碰撞 `100 m+` 双层闭环）

1. **Layer 0 360° 本地高频动态安全层（`< 50 ms`）**：基于实时 32 线 RTX LiDAR / `MidtermSnapshot` 的 `360°` 近距动态簇检测（覆盖侧后方盲区），在 `1.2 m` 内自动触发急停/侧向斥力避让，不再依赖 `~700 ms` 前视云端快选独自兜底。
2. **打通 `PCT/SCAN` 在线动态占据隔离**：直接将 Wave 3 的 `MidtermSnapshot` 动态轨与清退鬼影回流至局部代价图，消除 `height_chart_000.png` 中的行人拖影带。
3. **修复二楼楼梯口盲区 `cands: []`**：允许 `operator_map` / 候选生成器沿已确认登顶方向向前外推 `2.0 m` 种子点，彻底取消手工脱离盲区。
