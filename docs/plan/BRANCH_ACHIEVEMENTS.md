# 全分支成果全景总览（BRANCH ACHIEVEMENTS）

> 2026-12-13 盘点。固定基线为本地 `main @ 20019d7`（已快进合入原 `refactor/orthogonal-core-and-perf @ 20019d7`；本地远端跟踪引用 `origin/main` 仍为 `16864a6`）。四分支联合底座与文档分支现已在独立集成工作树 `exp/verified-map-integration @ 4fe5ae7` 完成 0 文本冲突合并、跨分支全链路实测与 3 项联调修复（尚未合入 `main`）。

## 2026-12-13 四分支联合集成与实测修补（`exp/verified-map-integration @ 4fe5ae7`，未入 `main`）

在 `exp/verified-map-integration` 上按 `2893b73` + `9a4b8e3` + `1624f95` + `2a54997` + `0fb6ba0` 合入 0 文本冲突后，完成全量回归与真实数据集（M3DGR `Dynamic01/02/03`、`Corridor02`、1,916-KF V4、HM3D `00801–00805`、ROS 2 C++ SCAN）验收，并提交 `ffbb044`（`offset_W` 夹具）与 `4fe5ae7`（3 项并行修复）：

| 验证项 | 修复前（`ffbb044`） | 修复后（`4fe5ae7`） |
|---|---|---|
| 编译 / 守卫 / 回归 / 单元（Py3.12） | `guards 5/5`，`reg 91/94`，`unit 1,606/1,616` | `compileall` Py3.12 & Py3.9 PASS；**`guards 5/5`**；**`reg 91/94`（0 fail）**；**`unit 1,613/1,623`（7 skip, 3 既有 `torch` 缺包错, 0 fail）** |
| 1,916-KF 双层建筑 V4 重放（`eval_slam_backend.py`） | `198.63s`（`p95=226.6ms`），Init `18.4 mm`，Umeyama `14.2 mm / Z 8.59 mm` | 同上通过（Accepted 52 / Degenerate rejected 32） |
| M3DGR `Dynamic02 → Dynamic01` 独立交叉标定严口径 | `b6_dynamic_3layer` `301.62 mm / Z 3.98 mm` vs `v4_planar_ba` `967.85 mm` | 同上通过（`glim_global 148.79 mm`、`ig_lio 139.16 mm`） |
| 5 条真实 ROS bag 全链路（含新下载 `Dynamic02`/`Corridor02`） | 总计 `4m 32s`；`M3DGR_Dynamic03` `frame_59` **`3.296 s`**；未对齐致 Dynamic01/02 保留 `20.4%–21.8%` | 总计 **`1m 07s`**；`Dynamic03` `frame_59` **`0.108 s`（30.5×）**、`Corridor02` **`0.030 s`（38.0×）**；对齐后 Dynamic01/02 静态保留 **`93.7%–94.4%`** |
| 原生 ROS 2 SCAN 冒烟（`ros_smoke.py`） | `STATUS pending REASON no_measured_support` | 普通跟踪 `STATUS tracking [4,5,6] EXIT 0` + 紧急障碍 **`NATIVE_OBSTACLE_HOLD_OK 7 EXIT 0`** |
| 3D 重建与 4D 烟雾 | 离线 Chamfer `0.1948→0.1489 m`；HM3D `00801` `133` 实体 + COLMAP 4,000 点；4D 3 脚本均 exit 0 | 同上通过 |
| HM3D `00801-HaxA7YrQdEC` 真无特权运行 | `move_forward` 全拒（`0.0 m`），`verified=0`，`rooms=0/doors=0` | `seed=105` 解锁 `move_forward` 实移 **`1.146 m`** / `verified=9`；诚实局限：`hfov=160°` 致第 10 步 `RGBDOdometry` `localization_lost`（`1.741 m`），暂未生成 `floor/wall` 拓扑（`rooms=0`） |
| **Isaac Sim 真实动态行人物理闭环**（`live_run_v5`） | `capture/pedestrian.py` 新增 SessionLayer `RigidPrim` 行人（免 200Hz USD 改写）+ 分类 `"floor"` 与 `node.py`/`pct_scan_worker.py` 接缝修补 | **零真值实跑 `0/0` 退出**：`18,000` 步 / `899` RTX 扫描 / `500` RGB，`scan_connected=True`，`68/68` SCAN `rebo replan` 成功；Go2 行进 **`net_xy=3.0503 m / path_xy=5.7723 m`**（峰值 `1.0136 m/s`），`pedestrian_0` 行程 `31.29 m`、最近 `0.3827 m` 且**零碰撞**；动态 SLAM 剪枝 `27` 点 / 逐出 `4` 体素；诚实边界：`lio_deskewed_map` 契约禁雕自由空间，`verified_map` `492` 表面维持 `candidate` |

| **`VerifiedMapCore` 三支柱实时稀疏体素统一** | `loose` 数万碎文件阻塞停机、`rays`/索引重算、稀疏帧 `columns=0` 时规划与前沿无法消费 `VerifiedMapCore` | `async_pack` 单包持久化（ext4 15-KF **`465.8 → 132.3 ms/kf`**、`640 → 3` 文件，**`3.52×`**）+ 标量 DDA/惰性 `SpatialIndex` + `VoxelField.occupied_points` & `_voxel_segment` 直供 `PCT`/`SCAN`/`LongRangeNavigator`；定位 `run_11` 后修复 `write_voxel_block` 空域膨胀（`inf_free: 548 → 31,725`）与 `BackendNode.publish_planner_slice` 节流防抖 |
| **Isaac Sim 实时 `DeepSeek` + 统一地图闭环**（`run_12_deepseek`） | 新建 `dynanav_live_agent.py` + `run_dynanav_deepseek_agent.py`（57 行）接通 `deepseek_official:deepseek-flash` 视觉与 `F*` 前沿选点 | **`360.015s` 全链路 `0/0/0` 退出**：`72,000` 步/`3,598` RTX 扫描，`ground_truth_navigation=False`，`blocks/` **`0`** 散文件（`blocks.pack` `162.39 MB`），`planner_bridge.published=13`（`107 KF / 9 loops / 18 BA`，final ATE RMSE **`0.2016 m`**）；DeepSeek 完成 **`24/24` 轮**（`0` 重试/`93.06%` KV-cache/延迟 `p50=1.09s`/`13` 帧 RGB/`25` 工具调用），真值 **`path_xy=30.487 m`** 且**零墙面/家具碰撞**（因 `--max-turns 24` 与 11 次 `query_world(mode='memory')` 未拉满百米；纯规则修复后百米重跑与 ESDF/轨迹预测待后续收口） |

收据：`$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-verified-map-e2e-validation/REPORT.md`、`$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-isaac-dynamic-pedestrian-closed-loop/REPORT.md` 与 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-isaac-100m-realtime-nav/REPORT.md`。

## 2026-12-13 VerifiedMapCore 四分支联合底座交付（基于 `main @ 20019d7`，未合入）

四条并行特性分支基于共同祖先 `main @ 20019d7` 完成冻结契约施工，跨分支文件重叠为 `0`（合计 172 文件，`+21,101 / -1,006`）。

| 分支 | 提交 SHA（相对 `20019d7`） | 规模 | 代表性机制与主要模块 | 实测收据与客观限制 |
| --- | --- | --- | --- | --- |
| `feat/verified-map-core` | `2893b73`（`2893b73a905c3e823d8967f6623fff3548ceb07e`） | 31 文件<br>`+4,005 / -132` | `localization_mapping/verified_map/`（`core.py`、`types.py`、`contracts.py`、`evidence.py`、`lifecycle.py`、`moments.py`、`objects.py`、`projection.py`、`spatial_index.py`、`storage.py`）、`memory_ir/`（`codec.py`、`map_events.py`、`values.py`）、`causal_memory.py` 薄委托、`backend_adapter.py` 与 `four_d_tracking` 适配：四态生命周期（`candidate` / `verified` / `tentative` / `evicted`、`static_gate_weight`、`planning_effect`）、截断对数几率 `[-3.5, +3.5]`、单 `capture_id` 一票制、`SnapshotKey` 事务边界（`end_offset` + `pose_revision`）、10 元二阶矩 `AnchorContribution` 零重算重投影 | **已验**：双环境编译与 5/5 守卫通过；Py3.9 新增 `45/45`；Py3.12 单元 `1,478` 通过 / `7` 跳过 / `3` 缺 `torch` 错误（`0` 失败），回归 `61` 通过 / `3` 跳过；PyTorch 本体 `28/29`（1 skip）；`0.30 m` 双锚墙重影、未动射线重放、历史快照不漂移及 3 个持久化中断边界均通过；`128` 次单帧行人入骨架为 `0` 次、`128` 次遮挡/无效穿空误降权为 `0` 次、完整窗口恢复 `128/128`。<br>**收据**：`$PROJECT_DATA_ROOT/embodied-navigation/runs/verified-map-core/stage2-MVZt5Lbo/RECEIPT.md`。<br>**限制**：真实 bag 整扫描性能与 Isaac 物理闭环待联合验收 |
| `feat/degeneracy-adaptive-slam` | `9a4b8e3`（`24b62c8..9a4b8e3`；完整 `9a4b8e35341323f542e412c5846fd6463030d57c`） | 50 文件<br>`+5,438 / -332` | `localization_mapping/backend/`（`observability.py`、`information_selection.py`、`modality_scheduler.py`、`map_core_bridge.py`、`pose_health.py`、`consistency_metrics.py`、`adaptive_scan.py`、`raw_scan_spool.py`、`odometry_output.py`、`surfaces.py` 等 + `_cpp/plane_information.{cpp,hpp}`）、`perception/dynamic_lidar_filter.py`、`proprio_observer/`、`third_party/fast_livo2/patches/0013-adaptive-scan-evidence.patch`、`scripts/eval_slam_{backend,baselines}.py`（235 / 284 行）：共享面 Schur 消元、6-DoF 白化退化谱 `PoseHealth`、前端选点与单次后验、弱向模态调度、原始射线建档、位姿修订与 `ANEES` 一致性评分（`backend.py` 441 行） | **已验**：双环境编译退出 0，新增单测与回归各 `60/60`、守卫 `5/5`；Py3.12 全量单测 `1,502` 项中 `1,492` 通过 / `7` 跳过 / `3` 缺 `torch` 错误，回归 `65` 项中 `62` 通过 / `3` 跳过；PyTorch 2.8.0 本体 `28/29`；C++ 后端加速库空缓存编译加载，FAST-LIVO2 三项补丁应用后由 ROS Jazzy `g++ 13.3` 链接出 `libfast_livo2_core.so`（SHA256 `4bcd0e2b7433576a817059f539d74837365ee98bf96064acebbde5b5a3dba237`）；在分支 1 `2893b73` 上完成 8 帧 254 射线交接、修订 6→7、重启日志前缀 46 / 历史 38 查询与先验读隔离联调。<br>**收据**：`$PROJECT_DATA_ROOT/embodied-navigation/runs/degeneracy-adaptive-slam/20261212T202259Z-9a4b8e3/manifest.json`。<br>**限制**：直接调用旧 `evaluate_tum_against_gt` 且算法与协议全缺省时仍回退 `legacy_unversioned` 历史拟合（冻结所有权外 `test_constant_sensor_extrinsic_rotation_decoupled_rpe` 依赖），待合并后收敛；真实 bag Online/Final 轨迹与视觉/关节融合收益、Isaac 物理闭环待测 |
| `feat/map-derived-planning` | `1624f95`（`1624f9526c9e876c9f832ef152325288fcde25c2`） | 41 文件<br>`+5,714 / -423` | `planning/`（`map_view.py`、`support_layers.py`、`distance_fields.py`、`dynamic_clearance.py`、`reachability.py`、`local_trajectory.py`）、`navigation/{continuous_follower,habitat_discrete}.py`、`simulation/dynanav/planner_map_bridge.py`、`operator_map/snapshot_view.py`、`third_party/{pct/patches/directed_support_edges.patch,scan/patches/zz_planner_voxel_updates.patch}`、`agent/adapters/habitat_unprivileged.py`：统一规划切片 `PlannerMapView`、多层支撑、三态体素、增量 ESDF、五态路线报价 `RouteResult`、DynaNav 控制撤销与无特权纯传感器执行器（由 `run_official_benchmark` / `OfficialBenchmarkArmSpec` 的 `executor_kind` 启用） | **已验**：双环境编译与守卫 `5/5` 通过，新增 `43/43` 与既有相关 `174/174` 通过；Py3.12 单测 `1,485` 项（7 skip、3 缺 `torch` 错、0 失败；对应 EKF 文件在 PyTorch 环境 `7/7` 通过）、回归 `62/65`（3 skip）；Py3.9 全量单测 `1,342` / 回归 `33` 零新增失败；1,000 次修订（250 次门框横移 30 cm 跨瓦片）增量 ESDF 最大差值 `0 m`；撤销后 10,000 次控制调用注入 2,500 次迟到样条非零命令 `0`；真实 ROS 2 重放确认 `pose_revision` 不变时新增 `candidate` 障碍撤销活动样条；消费相邻分支快照/`PoseHealth`/门洞目标双规划入口返回同版 `0.6 m` 路线；受限端口对 `pathfinder`/真位姿/语义传感器越权调用为 `0`，HM3D `00770` 私有四臂冒烟（90° 纯传感器两臂因未知支撑驻停，两特权臂前进 `0.25 m`；155° 前视四起点 2 前进 `0.25 m`、2 驻停）。<br>**收据**：`$PROJECT_DATA_ROOT/embodied-navigation/runs/map-derived-planning/20261212T193124Z/manifest.json`（及 `20261212T194925Z-native/manifest.json`）。<br>**限制**：旧 CLI 暂未开放 `executor_kind`；`00770` 自设核验点均记 `comparable_to_unprivileged_leaderboard=false`；Isaac 物理闭环、整机 20 Hz 与 GOAT/OVON 官方扩样待测 |
| `feat/layout-topology-agent-tools` | `2a54997`（`2a54997e7fa9db87c5c0caf7931efa15c8c92649`） | 50 文件<br>`+5,944 / -119` | `semantic_mapping/layout/`（15 模块：`models`, `view`, `surfaces`, `relations`, `skeleton`, `partition`, `fingerprint`, `doorways`, `digest`, `contact_union`, `geometry`, `rgbd_evidence`, `rgbd_objects`, `wall_sections`, `__init__.py`）、`hybrid_store/{types,contact,planes}.py`、`scene_graph/`、`region_memory.py`、`visualization/layout_floorplan.py`、`agent/contracts/world.py`、`agent/tools/{observation_views.py,embodied_tools/layout.py}` 等、`agent/adapters/{habitat_daemon*,dynanav_adapter,four_d_loop_wiring}.py`（`habitat_daemon_causal.py` `93,777 B`）、`scripts/dynanav_exploration.py`（124 行）：`Layout25DView` 2.5D 布局与空间关系、房门 ID 迁移、历史切片查询、5,600 B `compact_digest`、`anchor_constellation` & `room_fingerprint` 与双世界工具接入（保持工具数原值与 `AdvisoryFinishHook` 恒放行契约） | **已验**：双环境编译、守卫 `5/5`、新增 `55/55` 全通过；Py3.12 全量单测 `1,472` 通过 / `7` 跳过 / `3` 缺 `torch` 错误，回归 `77` 通过 / `3` 跳过；Py3.9 全量单测 `1,290` 通过 / `8` 跳过 / `1` 失败 / `40` 错误，回归 `44` 通过 / `3` 跳过 / `1` 错误（相对 `20019d7` 零新增失败）；PyTorch 本体 `28/29`（1 skip）；CPU 联测跑通走廊侧发现未知门 → 穿门先返回 `approach_only` → 补测远侧支撑后返回 `reachable`，以及执行换版步停控制。<br>**收据**：`$PROJECT_DATA_ROOT/embodied-navigation/runs/layout-topology-stage-two/20261212T193135Z/RECEIPT.md`（及 `manifest.json`）。<br>**限制**：输入为合成标定 RGB-D 与受控邮箱；Isaac 在线物理闭环、Habitat EGL 未见建筑指标与真实 bag 轨迹精度仍待实测 |

## 2026-12-11 候选分支交付（已快进并入 `main @ 20019d7`）

| 提交 | 源码变化与验证范围 |
| --- | --- |
| `95d3f6a` | 消除在线 `HybridSceneStore` 的二次复杂度重建，复用 `TreeGraphRetriever`；修复 `no_carryover` 跨子任务 token 累加与 `publish_global_map` 缓存键。拆分 SAM3/SigLIP 锁，以 PIL 绘制平面图，向量化动态 LiDAR 滤波，加入虚拟时钟测试和架构守护。HTTP 长连接池随后在 `536b12d` 增加 `max_idle_s=10.0` 与陈旧 TLS 连接重试。 |
| `d806538` → `5a2426f` → `721dde9` → `2e44f0b` | 从声明与证据流水线、令牌截断修正、拒绝策略调整，演进至纯提醒。删除 `runner_credentials.py`（2,025 行，GOAT 参考图裁剪迁至 `sim_helpers.py`）、`soft_confirmation.py`（302 行）、`verifier_surface_checks.py`（1,180 行）和 `stop_pipeline/`（7 个文件，按 Git 删除计数合计 699 行），同步移除 7 个门禁测试模块和 1 个共享桩。`verifiers.py`（243 行）仅对 Habitat 导航结束钩子（`AdvisoryFinishHook` / 兼容别名 `ObjectNavFinishVerifier`）恒返回 `allowed=True`（零 GT 读取），同文件 `ReportFinishVerifier` 保留报告摘要校验，4D 动态防碰撞门 `loop_clearance_gate.py`（597 行）完整保留；前置提醒抽至 `embodied_tools/advisories.py`（117 行），`normalize_stop_gate_mode` 默认 `"advisory"` 并归一历史 `"strict"`/`"soft_confirm"`。 |
| `74884cc` | `semantic_mapping/memory_ir/` 的 `events.py`、`log.py`、`views.py` 定义事件、`SpatioTemporalMemoryLog` 和 6 个具体记忆视图。退役 `eval_static_task_suite.py`、`run_habitat_memory_eval.py`、`habitat_memory_runner/`、`static_task_suite.py` 及其测试 `test_static_task_suite.py`。 |
| `94f8a63` | 拆分公共几何（`common/geometry/` 4 模块）与 SLAM 因子后端（`backend.py` 2,560L→301L 编排门面，拆出 `factor_graph.py` 等 6 个核心运行模块并新增 `config.py` / `trajectory_metrics.py` 辅助模块，同包共新增 8 个 `.py`），新增跨平台协议 `agent/contracts/` 及逐臂视觉缓存 `agent/adapters/scene_vision_cache.py`。实测最长 Python CLI 289 行（`scripts/run_shared_scene_ablation_pool.py`，守护上限 290 行），现行生产与脚本导入环为零（`6 → 0`）。 |
| `ff1af04`、`2213d7f`、`ac44fa0` | 修复 Habitat Python 3.9 运行时、Pillow 8.4 位图字体、`hashlib` 及连接复用兼容。 |

两轮实测均为真实 Habitat EGL 开发子集（GOAT 每臂 3 栋/6 集/45 子任务、OVON 每臂 5 栋/20 集，`surround4` + `privileged_navmesh_follower`，`comparable_to_unprivileged_leaderboard=false`），均配置 `workers=32, scenes=4, --max-llm-concurrency 24`。Round 1（`runs/20261211-post-4wave-soft32/`，`536b12d`，6 臂，18,966s，`rc=0, CRASH=0`）各对应臂相对 12-10（`24 workers / 3 scenes`）观测到 GOAT `tool_s/t` 降 **44.4%–70.0%**（重构独立净贡献待同配置对照），同时暴露 >6,000 字符截断丢 token 23 次与硬拒过杀、210 个超时空轮；Round 2（`runs/20261211-advisory-no-gate-4arm/`，`2e44f0b`，4 臂，16,506s，`rc=0, CRASH=0, TE=0, pre_stop_gate_rejects=0`）完成 `129/129` 放行，**486 份工具回执共送达 `559` 条提醒**，观测 18 个空轮，GOAT `r09` 在成功率（`60.00%/82.22%`）、`0.25m SPL`（`0.2879`）、轮次（`464`）与 tokens（`69.33M`）胜出，`r18` 在 `@1.0m SPL`（`0.4012` vs `0.3517`）更高；无门禁 GOAT `@0.25m` 低于 12-10 软门主因停在 `0.267–0.466m`。Wave 3 拆分 `FactorGraph` 架构后**尚未重跑真实 bag SLAM 基准**，V4 GUI 冒烟、`Dynamic01` 独立外参、本体 EKF 在线接线、4D 物理闭环、非特权与跨未见建筑扩样（按去重建筑数/集数/子任务数核验）仍待补跑；研发重心已切回真实 SLAM 回归 + 2.5D/房间拓扑理解。[两轮真实 EGL 对照](BASELINES.md) · [三环境测试矩阵](../../tests/README.md#主题分支自验)

## 0. 2026-12-10 主线合龙与历史软门记录（`soft_confirm` 已于 `2e44f0b` 退场）

- **`main @ 03189e4` 已吸收 Phase 4 / Phase 5 全主线底座**：原 `V4-PlanarBA`、`B6` 动态 SLAM、`Proprio-EKF`、`B1+B3+B4`、`B5` 离线重建、`B7+B8` 4D 闭环及早期 `SharedHabitatSceneHost` 均已合入 `main`（详见 [TASKS.md](TASKS.md)）；**新增 `habitat_multi_arm_pool.py` 多臂调度池（`feat/shared-scene-high-concurrency @ 43c5b01`）经演进链已并入当前候选 `refactor/orthogonal-core-and-perf @ 2e44f0b`**。
- **2026-12-10 工具契约与二次确认软门禁历史快照（`feat/soft-confirmation-stop-gate`，当时 `gpt-6.2-astra` 审查结论：`BLOCK`；2026-12-11 已由 `2e44f0b` 彻底移除替代）**：
  - **R1–R9 与 P0 OVON `0.9 m` 基线（`dcbb2c6`，32 路 8 臂）**：将 OVON 停止口径修回 `0.9 m`，验证 `ovon__v2_r09__bounded_gate2` 达 `vp@1.0m = 50.0% / SPL 0.2196`、`vp@0.25m = 40.0% / 0.1516`、`ptok = 35.67M`（较 12-08 `152.31M` 降 76.6%）；同时暴露过严 `strict` 凭证门把 GOAT 记忆延续臂压低至 `20.00%–24.44%`。
  - **`soft_confirm` 二次确认软门禁（`8310573`，24 路 6 臂；对应 `soft_confirmation.py` 已于 `2e44f0b` 删除）**：曾由 `soft_confirmation.py` 在首次停靠返回观测证据包并在二次确认轮复核后放行，`TE=0`。在 **3 个并发共享场景池（含 GOAT 3 栋 6 ep / 45 子任务 + OVON 5 栋 20 ep）** 上，`goat__soft_tree_graph_r18_gate` 曾取得 **`vp@0.25m = 75.56% / SPL 0.4255`**、**`vp@1.0m = 91.11% / SPL 0.5190`**；`ovon__soft_r09__legacy_gate` 曾达 **`vp@0.25m = 50.00% / SPL 0.2593`**、**`vp@1.0m = 65.00% / SPL 0.3002`**。**历史纠偏与退场说明**：① 当时 `r18_nogate` 实测仍处于 `soft_confirm` 且触发 `42` 次 `modality_visual_check`，不可作为纯无门基线；② Astra 检出 `8310573` 存在 **P1-1..P1-5** 缺陷判 `BLOCK`，后于 `2026-12-11` 在 `2e44f0b` 按用户裁决彻底移除全部停前门禁并由纯提醒 `AdvisoryFinishHook` 替代，不再针对已删除模块修复 P1-1..P1-5；③ 全部 EGL 数据仍属特权局部规划/导航网格口径（`comparable_to_unprivileged_leaderboard=false`）。
  - **超大模块拆分（`0914143`）**：拆分 `agent/` 与 `tests/unit/` 内 >105 KB 超大文件，变动文件均 `<= 105 KB`；相对 `8310573` 逐 test ID 1:1 守恒（`1,476` 条）；`0914143` 实测 `1,466/1,476` 通过（7 skip + 3 缺 `torch`），`tests/regression` `60 条中 57 通过、3 跳过、0 失败`；`d36b173` 最新复跑另见既有未改动 `test_planar_ba_launcher_wiring` `grace_window` 锁释放报错（1 条）。

> 下文第 1–4 节保留 `2026-12-04` 历史谱系拆解，便于追溯各模块最初来自哪条分支及当时的专题实验结论；当前是否已并入 `main` 以第 0 节与 [TASKS.md](TASKS.md) 为准。

---

## 1. 仓库分支演进拓扑总览

```mermaid
flowchart LR
  MAIN["main 2144e5f\n(D路径 7层干净基线)"] --> S1["feat/stage1-exploration-and-backend-wiring ce523f9"]
  MAIN --> V3["exp/slam-v3-combined 31214e8"]
  V3 --> G4["exp/slam-v4-gravity-calibration e459e67"]
  G4 --> P4["exp/slam-v4-oriented-planar-ba 6da00f3"]
  P4 --> V4["exp/live-v4-ba-sliding-window aada1f1"]

  S1 --> SKG["feat/semantic-keyframe-graph 46e0b48"]
  S1 --> APAS["feat/agent-preemptable-active-slam 8aebc95"]
  S1 --> V4

  V4 --> B6["B6: exp/slam-dynamic-and-generalize 5555d55"]
  B6 --> PROP["Proprio-V3: exp/proprio-motion-observer-train 6501fe9"]
  PROP --> PROP_EKF["Proprio-EKF: exp/proprio-joint-ekf-tight-coupling"]
  PROP -. "Se3Trajectory 动力学先验桥" .-> B6

  V4 --> SMS["feat/static-memory-streaming a7fd71a\n(Phase 5 Base)"]
  SKG --> SMS
  APAS --> SMS

  SMS --> B1["B1: feat/agent-habitat-benchmarks 8c4df9c"]
  SMS --> B2["B2: feat/agent-streaming-monitor 815c81d"]
  SMS --> B3["B3: feat/memory-hybrid-store-build 4a0ca70"]
  B3 --> B4["B4: feat/memory-tree-graph-retrieval 3c19618"]
  B3 --> B5["B5: exp/recon-3d-mesh-assets 4febc3d"]

  B6 --> B7["B7: feat/4d-object-seg-tracking 01e45f5"]
  B3 --> B7
  B2 --> B8["B8: feat/4d-memory-and-embodied-loop 7941d3c"]
  B4 --> B8
  B7 --> B8
```

---

## 2. 活跃分支成果总表

| 编号 / 归属 | 分支名 | 当前 HEAD（相对 `main`） | 核心交付能力与模块 | 关键实测验证成果 | 当前缺口 / 下一步 |
|---|---|---|---|---|---|
| **Base-Main** | `main` | `2144e5f` (`+0`) | D 路径 7 层干净底座（A/B/C 路径退役）、`FAST-LIVO2` 0011 IMU + yaw 延迟修复、严格 `BackendConfig`、`650` 单测 | Phase 3 真机/仿真爬梯 `+0.53 m` 零碰撞；`D3` 同口径 `876 KFs` 基线奠基 | 集成评审总汇分支 |
| **V4-Grav** | `exp/slam-v4-gravity-calibration` | `e459e67` (`+40`) | `kf_0` 地面法向重力世界校准、`add_gravity_prior` / `add_z_prior`、闭环前周期开环调平 | 室内两层 `Roll/Pitch Max` 稳压 `< 1.5°`，消除无回环段 Z/俯仰漂移 | 室外大斜坡需切换禁用 `floor_gravity_world_calibration` |
| **V4-PlanarBA** | `exp/slam-v4-oriented-planar-ba` | `6da00f3` (`+45`) | 法向定向 3D 平面 BA（BALM2 充分统计量 + C++ Matrix-Free Schur 补 PCG）、统一 PGO+BA 防乒乓、`propose_immediate` 修复、`slam_combined_lidar_ba_outdoor.json` | Wave 2：`D1` 终图 **`0.0324 m`**（Umeyama **`0.0211 m`**，Tilt **`1.29°`**）；`D2` Umeyama **`0.0241 m`**（`Z 0.0184 m`）；`R3LIVE park_00` `outdoor_ba` Z 闭合 **`0.0007 m`** vs `indoor_gravity_ba` `0.8793 m` | 需根据室内/户外大斜坡选对应预设 |
| **V4-Live** | `exp/live-v4-ba-sliding-window` | `aada1f1` (`+49`) | 在线滑窗定向平面 BA、`object_mesh_memory.py` Surface Nets、`7` 层冻结基线与阶段五蓝图 | 1h 51m / `343.72 m` 两层真物理闭环：Umeyama 终图 **`2.02 cm`** / 在线 **`2.68 cm`**，点云体积压缩至 **`29 MB`** Mesh | 待与 B6 动态滤除集成入实机主脚本 |
| **APAS** | `feat/agent-preemptable-active-slam` | `8aebc95` (`+33`) | `EventLoop` / 1-slot SSE 哨兵、`action_epoch` 抢占邮箱、`PCT` 子进程快停、陀螺仪 `yaw` 阻尼安全门 | 纯 CPU 回归与邮箱抢占测试全绿（`stale_action_epoch` 拒收率 100%） | 能力已抽出并重构进 `B2` |
| **Proprio-V3** | `exp/proprio-motion-observer-train` | `6501fe9` | 冻结 MoE-CTS + 4096 并行 Isaac Lab 在线 DR 采数、`go2_kinematics.py` 精确滚动 FK、`fk_ekf_observer.py` 物理主导 3×3 可微信息 EKF（`PHYS_DIM=78`，零 `foot_contact`）、`trajectory_eval.py` ATE/RPE/NEES 评测、`b6_bridge.py` 注入 `B6` | V3-100it（`24,576,000` 帧，含 `+0..3.5 kg` 负载 DR）：在线 201 长轨迹 `vel_rmse=0.10393`, `vel_nees_3d=2.8882`, `ate_rmse=0.1581 m`, CPU 单线程 `0.4629 ms/step` (`2160.3 Hz`)；PyTorch/CPU 单测全通过 | 3×3 速度积分丢弃 $P_{pv}$ 需靠 Bartlett `15.6×` 补丁；见下方 `Proprio-EKF` 分支 |
| **Proprio-EKF** | `exp/proprio-joint-ekf-tight-coupling` | `HEAD`（本地已提交） | 纯 NumPy/SciPy `JointPvEkf6D`（解析 $P_{pv}$ + 0.1 s 短窗复位）、`TightCoupledEkf9D`（完整连续零偏 $Q_b$）、**`ColoredSlipEkf12D`（3D OU 慢变滑移）**；**经 GPT-6.2-Astra 高推理审阅修复 `A1–A5/B1–B7`**（Cholesky 3×3 求逆、4 子步世界系预积分、延迟包零双消费、`mass_dr_verified=True`、真松耦合 vs 紧耦合盲区公平对照） | 干净 Isaac Mass-DR（`287` 轨/`64,284` 帧，`7.287..10.761 kg` 读回核验）：**`tight_12d_ou` 零 `r_scale` 长轨 `pos_nees=1.4001`（`cov95=96.94%`）、2.0 s 盲区 `blackout_pos_nees=1.9241`（`cov95=96.85%`）**；`tight_9d_res(r_scale=4)` 取得最低 `vel_rmse=0.08637 m/s`、`0.1 s dp_rmse=0.008074 m`；`29/29` 本体单测全绿 | 尚未接回在线 `FAST-LIVO2`/B6 实景动态大闭环（需先按路径 2/3 将 0.1 s 联合先验接入 `b6_bridge`） |
| **B1** | `feat/agent-habitat-benchmarks` | `8c4df9c` (`+103`) | Habitat 官方 `ObjectNav v2 / OVON / GOAT` Scorer 对齐、360° `separate4 / mosaic2x2` + `PixelGoal`、`pre_stop_sensor_gate`、`stretch_viewpoint`、`manifest` 防篡改校验 | Wave 2 配对 5 集消融：`G10` 停靠门拦截 `6` 次使 `vp@0.1m` 提升至 `20.00%`（`G01=0.00%`）、`SPL 0.4213`；`G11` 在 `00853/3` 把误停从 `12.79 m` 救回至 `0.58 m`，**15 集基线** `vp@1.0m=86.67%` / `vp@0.25m=66.67%` / `dual@1.8m=66.67%` | 待合入 `S1-S3`（环视 SAM3 + SigLIP 前沿 + B3/B4），补齐 ≥50 集分层评测；修复 `00824/3` 门控过拒回退 |
| **B2** | `feat/agent-streaming-monitor` | `815c81d` (`+97`) | 瘦身版 `EventDrivenTaskArbiter`（取消独立危险小模型）、`AsyncDecisionRunner` 按需轻量 Fork、修旧版 `llm_agent_client` / `native_waypoints` 2 Bug、`DynaNavAdapter` 接回 Isaac | 10k 并发压力测试（`p50 ~75 ns`）、流式 `cancel/preempt` 状态机与 `idle/brake` 运行期禁发 `STOP` 单测全通过 | 尚缺 Isaac Sim Tier-3 实机连跑 |
| **B3** | `feat/memory-hybrid-store-build` | `4a0ca70` (`+99`) | `CausalMemoryLedger`（只追加幂等 + 单调 `pose_revision` + 负存在 3 条件）、16-bit 深度 PNG 落盘、`HybridSceneStore`（平面片 + Surface Nets + 0.06 m 细部残差）+ `_AnchorBVH` 零重建遮挡检测 | 真数据 HM3D 三场景（`00800/00824/00827`）：整体存储压缩 **`9.1x–14.44x`**、`ledger_roundtrip_equal=True`；遮挡三场景汇总因 `top1_gain=-3.08 pp` 按 ADR-0005 门槛关闭 `enable_mesh_rerank=false` | 与 B4 共同待合入 B1 (`S3`) 后测端到端任务增益 |
| **B4** | `feat/memory-tree-graph-retrieval` | `3c19618` (`+116`) | `TreeGraphRetriever`（5 层多父树剪枝 + 全局回退 + `0.75 m` 局部体素 + 4 边图扩散 + 7 维无坐标重排）、`SceneDeltaStream`、回环零重算重投影 | 真数据 HM3D 三场景 `top1 = 0.7714 / 0.7273 / 0.6759`、`mrr = 0.8661 / 0.8329 / 0.8125`（远超 flat SigLIP `0.10 / 0.05 / 0.06`）、回环 `appearance/odom_recompute_count == 0` | P95 时延 `51–83 ms` 待进一步压优；待 `B1+B3+B4` 联调 |
| **B5** | `exp/recon-3d-mesh-assets` | `4febc3d` (`+112`) | `offline_recon_assets`：严格因果前缀重放导出、`GravityLockedSurfaceAligner` + `FreeSpaceRay` 惩罚、PBR（OBJ/MTL/USDA）、COLMAP 稀疏导出与 `2DGS` 串行显存调度计划 | Wave 2 真数据 `00800-TEEsavR23oF` 实跑导出 `1,120` 派生实体、COLMAP `83/83` 图像 + `4,000` 3D 点 + `causal_scene` 掩码、生成 `16 GB` 串行 `2dgs` 执行计划 | 本机缺 Hunyuan3D 本地权重走 CPU 几何原型降级；`2DGS` 为 `planned_dry_run` 待真训 |
| **B6** | `exp/slam-dynamic-and-generalize` | `5555d55` (`+93`) | 逐点 SE(3) 去畸变 + 32 线保护锥防误擦 `PerPointDynamicLidarFilter`、`IMMTracker` + 切向光度四门控更新、**新增 ADR-0006 三层静态增强**（半静态体素驱逐+非因果 `odom` 系滞后清洗+`static_landmarks.py` 星座回环+多视角子图表面增强） | 合成烟雾零静物误擦、`crossing F1 > 0.70`；`Dynamic01` 因果过滤将终图 ATE 从 `0.9678 -> 0.1741 m`（三层在线 **`1.1681 m`**）；`Dynamic03` 三层全开把终图 Umeyama 3D 从 `1.7903 m`（因果 `2.0683 m`）降至 **`1.5387 m`（Z `0.0520 m`）**；`D1` 默认全关维持 `0.0324 m / 0.0211 m` 零回归、全开零误回环（`0.0207 m`）；**965 单测 / 60 回归通过** | `Dynamic03` 室外杂簇致纯几何星座相对 `arm2` 多 `+77.3 ms/kf`，后续接入 `B3/B4/B7` 语义实例过滤误提案并继续降耗 |
| **B7** | `feat/4d-object-seg-tracking` | `01e45f5` (`+114`) | `FourDObjectTracker`（`track_id ↔ instance_id`、`estimate_background_shift` 回环平移剥离、延迟外观消歧、3D Ray-AABB `occluded_predicted` 防护、`min_articulation_samples >= 5` 铰接门） | `--smoke` 五场景全部达标：回环偏移误报 `0`、`zero_future_leak_before_learned_ns`、开关门/抽屉 held-out RMSE 低于刚体基线 | 尚待接真实视频分割（GroundSAM2/SAM3）跑实景多行人序列 |
| **B8** | `feat/4d-memory-and-embodied-loop` | `7941d3c` (`+156`) | `FourDMemoryBridge`（同/跨子图 `pose_revision` 对齐）、`LoopClearanceGate`、`validate_stop_with_4d_memory`、`FourDEmbodiedLoop` 汇合 `B2 + B4 + B7` | `--smoke` 五场景通过：`static_false_cancels == 0`、`not_visible_false_deltas == 0`、行人挡路取消/离开恢复、家具搬空停前全拦截 | 尚待 Wave 3 Isaac Sim 动态行人联机物理大闭环与 B1 合流 |

---

## 3. 分主线关键成果与工程洞察

### 3.1 主线 0 & 主线 3：静态 V4 高精度底座、本体动态观测器与 B6 动态 SLAM 演进

1. **为什么 V4 能把 343 m 两层室内压进 2 cm**：
   - 经 `exp/slam-v4-gravity-calibration`（`e459e67`）与 `exp/slam-v4-oriented-planar-ba`（`6da00f3`）两级突破：首帧地面法向标定统一重力方向后，再将**面片观测原点朝向约束（$n \cdot (-ray) > 0$）**融入 C++ Matrix-Free Schur 补 3D 平面 BA，从数学上根除了跨楼层薄楼板正反异面误合并与“压扁效应”；同帧 PGO-vs-BA 统一调度彻底消除了在线位姿乒乓抖动（1h 51m 长轨均值累计修订抖动从 `4.97 m` 降至 `0.34 m`，Umeyama 终图 **`2.02 cm`**）。
   - 同时通过 `R3LIVE hku_park_00` 对照证实了**室内平地重力先验与户外长斜坡的严格隔离必要性**（错误开启室内重力先验导致 209 m 户外坡道在线 Z 闭合漂移达 `0.8793 m`，切换 `outdoor_ba` 后立即归零至 `0.0007 m`）。
2. **动态前端与本体动力学先验桥（`B6` + `Proprio-V3 / Joint-EKF`）**：
   - `exp/proprio-motion-observer-train`（`6501fe9`）完成了 V1 TCN → V2 解耦因果 Transformer → V3 4096 并行 Isaac Lab 物理主导 FK-EKF（100 轮 `24.58M` 帧 `+0..3.5 kg` 负载 DR，`vel_rmse ≈ 0.088~0.104 m/s`、CPU `2.16 kHz`）；
   - `exp/proprio-joint-ekf-tight-coupling` 经 **GPT-6.2-Astra** 严审并修复 A1–A5/B1–B7 后，在 `287` 条 Mass-DR 干净轨上拆清了位置置信度失准的双重物理根因（状态 $\mathbf{P}_{pv}$ 交叉项与 50 Hz 接触滑移时间自相关），证明 **`ColoredSlipEkf12D` 无需人工倍乘系数** 即可在正常行走与 `2.0 s` LiDAR 盲区均稳定维持 `pos_nees ∈ [1.40, 2.12]`（`cov_95 ≈ 97%`），而 `JointPvEkf6D / TightCoupledEkf9D(r_scale=4.0)` 在 `0.1 s` 短窗可输出 `8.1~8.2 mm` 精度、`dp_cov_95 > 98%` 的先验供 `b6_bridge.py` 接入 `B6`。
   - **ADR-0006 三层优化补齐了纯点云动态剔除的盲区**：针对因果过滤在视野边缘残留动态点（非因果滞后）以及过度删点导致强遮挡场景丢回环的问题（如 `M3DGR Dynamic03` 纯过滤后回环 `7 -> 4`），新增 Layer 2 半静态体素驱逐与历史残影清洗、Layer 1 静态物体星座图 SE(3) 回环提议及 Layer 3 多视角融合表面子图增强。

### 3.2 主线 1：具身 Agent 评测基线与事件驱动流式控制（`B1` + `B2`）

1. **Habitat 三榜对齐与首停传感器门控真实收益与局限（`B1`）**：
   - 基于常驻 `:8114`（SAM 3 + SigLIP）与统一 `eval_habitat_scorer.py`，解决了视点距离口径对齐、多集去重与断点防篡改问题。
   - 5 集同起点消融证明：`--pre-stop-sensor-gate` 成功在 `G10` / `G11` 上各自拦截 `6` / `5` 次远距/混淆类别错停（例如把 `00853/3` 从 `12.79 m` 错停救回至 `0.58 m`），并将 `vp@0.1m` 从 `0.00%` 提高到 `20.00%`；但也暴露出 **门控过拒与路径漂移回退**（`00824/3` `chair` 从 `G01` 的 `0.12 m` 退步到 `G10/G11` 的 `4.89 / 5.43 m`），且当前 B1 仍只有前视入库（待合入环视感知与 B3/B4）。
2. **事件驱动仲裁与抢占安全性（`B2` + `APAS`）**：
   - 将冗余的 2–3 Hz 高频动态危险小模型和重复语义建图从决策层剥离，保留纯轻量看门狗 + 1-slot SSE + `action_epoch` 抢占控制，并在状态机层面彻底封死“导航运动过程中误发终止 `STOP`”的历史隐患。

### 3.3 主线 2 & 4D：因果底层记忆、零重算树图检索与 4D 演化闭环（`B3`–`B5`, `B7`–`B8`）

1. **可回溯、零重算的记忆底座设计（`B3` + `B4`）**：
   - 确立不可变 `observation_id` 与单调 `pose_revision` 账本制度，将大平面 Mesh、Surface Nets 与 0.06 m 细部残差压缩至原点数体积的 **1/9–1/14**，并将外观向量与过程里程碑完全解耦出绝对世界坐标，真数据实测回环重投影实现 **`0` 次外观或里程边重算**、树图检索准确率 **5–14 倍优于扁平 SigLIP 检索**。
   - 对“Mesh 遮挡重排”采取严格的 ADR-0005 定量门槛检验：在三场景实测对比体素射线暂呈 `-3.08 pp`，按纪律诚实保持禁用，不虚增复杂性。
2. **从静态 3D 记忆到 4D 动态实例闭环（`B5` + `B7` + `B8`）**：
   - 离线重建旁路（`B5`）已跑通 HM3D 真实场景因果前缀导出、COLMAP 稀疏包与 `2DGS` 16 GB 显存安全调度；
   - `B7` 与 `B8` 已在纯 CPU 严格五场景协议下验证“回环跳变免误报移动”、“遮挡休眠不假删”、“行人在场可恢复绕行/离开即复航”、“家具搬空拦截旧址 `STOP`”。

---

## 4. 已验证 vs 未验证边界与后续集成路线

1. **明确尚未验证的高优先级工作**：
   - **跨分支融合（`S1 -> S2 -> S3`）**：将环视 SAM 3 入库、SigLIP 前沿启发与 `B3/B4` 记忆内核真正合入 `B1`，跑 `ObjectNav v2 / OVON / GOAT` **≥ 50 集分层 2×2 消融**；
   - **重权重 GPU 生成与微调**：`exp/proprio-motion-observer-train` 接入真实 `AirIO` 预训练权重对照，以及 `B5` 本地安装 `Hunyuan3D` 权重和实跑 `2DGS` 训练；
   - **Wave 3 Isaac Sim / Isaac Lab 全链路真物理动态闭环**：在带实时行人穿梭与关节/IMU 物理噪声的 Isaac 场景下联合跑通 `V4/B6 + Proprio + B8 (B2+B4+B7) + PCT/SCAN`。
2. **建议合入推进顺序**（遵守 `AGENTS.md` 逐包独立审阅）：
   - 第一批：`V4-PlanarBA` (`6da00f3`) + `B6`（`exp/slam-dynamic-and-generalize` 三层静态增强）经同数据集复核后并入运行主干；
   - 第二批：`B3` (`4a0ca70`) → `B4` (`3c19618`) 合入主记忆接口，随后接入 `B1` (`8c4df9c`) 完成 `S1–S3` 评测；
   - 第三批：`B2` (`815c81d`) + `B7` (`01e45f5`) → `B8` (`7941d3c`) 合流打通 Wave 3 Isaac 动态闭环；`B5` (`4febc3d`) 保持离线旁路按需调用。

---

## 5. 架构决策与设计文档索引

- [ADR-0001: LIVO Yaw 延迟修复与管道重叠](adr/0001-livo-yaw-pipeline-overlap.md)
- [ADR-0002: 具身 Agent 异步控制与地图演进](adr/0002-embodied-agent-async-and-map-outlook.md)
- [ADR-0003: 流式 Fork 控制与语义场景图](adr/0003-streaming-fork-control-and-semantic-scene-graph.md)
- [ADR-0004: 增量 Mesh/3DGS 旁路与三层 SLAM 后端评测器](adr/0004-incremental-mesh-3dgs-and-layered-backend-eval.md)
- [ADR-0005: 因果关键帧记忆、混合检索与 3 主线+4D 8 分支规划](adr/0005-causal-keyframe-memory-hybrid-retrieval-and-4d-evolution.md)
- [ADR-0006: 非因果双向清理、静态物体持久度追踪与 SLAM 后端三层反哺闭环](adr/0006-noncausal-static-object-persistence-and-slam-feedback.md)
