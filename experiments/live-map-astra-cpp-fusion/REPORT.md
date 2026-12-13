# Phase B 核心验收 · 2026-12-13

本地实验分支 `exp/live-map-astra-cpp-fusion` 的固定父提交为 `f136d54`，与 `main` 的共同祖先为 `20019d7`。本报告随实现提交，最终 SHA 和日志见 `$PROJECT_DATA_ROOT/embodied-navigation/runs/live-map-astra-cpp-fusion/20261213T123535Z/manifest.json`。保留实验分支，待完整信号与 Isaac 联调后转特性分支送审。

## 实际接线

- `live_frontend_core/src/LIVMapper.cpp` 每次扫描锁定一份 LVFT 快照。拒绝未来、超过 1 s、非刚体或未完成的修正。点由 `camera_init` 经过 `R p + t` 到 `map`，动态盒按速度外推到扫描时刻，截止时间包含端点。降采样前后、迭代配准和最终静态写入均检查动态掩码。无快照、空槽或读失败时清除本帧先验。
- `live_surface_frame.{hpp,cpp}` 与 `voxel_map.cpp` 将世界系单位法向和偏置变到里程计系，使用 `n_O = Rᵀ n_W`、`d_O = d_W + n_Wᵀ t`。投影足点返回原世界系有限边界检查。静态面须已验证、`static_prior > 0.5`、协方差有效且无退化。本实验取 6 cm 残差上限和 6 cm 噪声标准差下限，叠加切平面协方差并按静态置信度降权。每轮最多查 256 点、补 32 行，局部已匹配点不再追加，同物理组只计一次。
- `control_consistency.h` 用 ROS 接收时间读取扫描结束前 300 ms 内的 Twist。指令为零、IMU 静稳且速度一致才施加有限增益的速度、倾角和陀螺偏差观测。校正前在里程计系比较控制预期与估计速度，连续超过 1.2 m/s 达 300 ms 触发 `[CONTROL_DIVERGENCE]`。断流和回时清空计时，非物理跳变立即报告。
- `live_map_shm/live_map_shm.hpp` 与 `verified_map/live_shm.py` 共用单写双槽、原子序号与读写屏障。Python 侧依赖 Linux `libatomic.so.1`。二进制结构尺寸不变，LVPL 头保留区前 32 字节携带切片摘要。读者复制稳定槽，复核序号后才换代。
- `backend/{map_core_bridge,node}.py`、`verified_map/track_geometry.py`、`planning/dynamic_clearance.py` 与 `simulation/dynanav/planner_map_bridge.py` 统一世界系盒、可用时间与预测插值。局部窗口预留网格边界余量，跨配置扩容先关闭旧进程，再原子替换文件。
- `planning/scan_source.py` 将唯一 ABI 头暂存到构建树。`third_party/scan/patches/zzz_0008_live_planner_shm.patch` 在里程计、参考、状态机、转向和碰撞回调边界切换完整新代。重投影标记代不采纳。原始和膨胀占据保留未知态，逐层 ESDF 双线性插值提供 B 样条代价与梯度，双圆柱净空按轨迹到达时刻查询当前与 0.5、1、1.5、2、3 s 预测盒。
- `pct_scan_worker.py`、`pct_scan_waypoints.py` 与 `planning/scan_handoff.py` 对齐地图令牌和位姿版本。旧代在途参考确认及放弃回执可结清，运动候选必须匹配当前切片。同会话、同配置、里程计已追上且轨迹仍净空时热更。位姿跳变超过 0.15 m 或 3°、路径阻断等仍走重规划。未配置 `grid_map.live_planner_shm` 时保留 `scan_planner_voxels.bin`。
- 启动器只修正已有帮助文案的所有格，两个脚本分别为 683、645 行。清理自有文件中的本机路径示例，原始第三方源码及已有补丁保持不变。

## 构建与复现

在仓库根目录执行，先从本地数据配置取得 `PROJECT_DATA_ROOT`。新建构建目录时 SCAN 的目录必须尚不存在。已有同摘要收据会复用二进制。

```bash
ROOT=$PWD
D="$PROJECT_DATA_ROOT/embodied-navigation"
(
set -e
source /opt/ros/jazzy/setup.bash
N="$D/build_cache/native_validation_20261108T124116Z/project/install/ros"
R="$D/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
source "$N/setup.bash"
export CMAKE_PREFIX_PATH="$R:$N:$CMAKE_PREFIX_PATH"
mkdir -p /tmp/live_frontend_ws_fusion
cd /tmp/live_frontend_ws_fusion
CMAKE_BUILD_PARALLEL_LEVEL=4 colcon build --base-paths "$ROOT/src/embodied_navigation/localization_mapping/live_frontend" --executor sequential --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DPython3_EXECUTABLE=/usr/bin/python3
)
(
source /opt/ros/jazzy/setup.bash && PYTHONPATH=src:$PYTHONPATH python3 -B -c 'from embodied_navigation.simulation.dynanav.pct_scan_worker import build_scan; print(build_scan("/tmp/scan_planner_ws_fusion", jobs=4))'
)
```

前端 2 包完成，SCAN 6 包完成，含 `scan_planner_msgs` 和 `scan_planner`，链接产物为 `install/lib/scan_planner/scan_planner_node`。构建有非致命警告。8 个补丁按文件名顺序逐个返回 0，`patches.log` 为空。原检出按暂存参数、另一个换行归一化的临时副本按严格 `git apply --check --verbose` 各验证一次，均无偏移。两次独立暂存文件哈希一致。`scan_source_digest()` 与收据均为 `178ea61ac420db38029e29a7d3e10229e9cd44b9d76ee23c58ea5df37170f295`。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src:tests/unit python3 -B -m unittest test_architecture_guards test_live_map_shm_abi test_phaseA_control_and_hot_update test_verified_map_pack_and_unified_nav test_planner_native_handoff
PYTHONPATH=src:tests/unit python3 -B -m unittest test_live_fusion_bridge test_live_shm_consistency test_lvft_fusion test_scan_live_fusion test_scan_source_staging_acceptance test_planner_dynamic_clearance
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src:tests/unit "$D/envs/vision-tools/bin/python" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py' -v
RUN="$D/runs/live-map-astra-cpp-fusion/20261213T123535Z"
OUT=$(mktemp -d /tmp/fusion_replay.XXXXXXXX)
ln -s "$(mktemp -d "$RUN/replay.XXXXXXXX")" "$OUT/bag3_live_frontend"
PHASEA_REPO="$PWD" PHASEA_FE_PREFIX=/tmp/live_frontend_ws_fusion/install PHASEA_OUT_DIR="$OUT" python3 -B "$RUN/run_phaseA_bag_tests.py"
```

## 验证范围

- Python 3.12.3 编译通过。指定单测 32/32、补充单测 28/28，含 15 项新增测试。回归 94 项中 91 通过，`FloorSessionRepair` 三项缺 CPU USD 绑定。全量与逐项跳过名单保存在数据卷日志中。
- 起点 `f136d54` 全量 1656 项中 1645 通过、1 个启动器帮助断言失败、3 个 `test_proprio_joint_ekf` 导入错误、7 跳过。最终全量结果以同提交检出的数据卷日志为准，3 个导入错误和 7 个跳过与起点相同，帮助断言已通过。跳过涉及 `ProprioFkEkfChecks` 3 项、`ProprioObserverChecks` 1 项、`ProprioObserverV2Checks` 2 项及冻结策略 1 项。Python 3.11.17 / PyTorch 2.8.0 补跑本体套件 29 项，28 通过，仅冻结策略对照跳过。
- 最终安装库的合成点面配准中，绕 z 轴旋转 90° 后加平移 (10,20,1)，世界系 x=8 对应里程计系 y=2。无快照、有效平面、动态框覆盖、过期 1 ns 时分别引入 0、1、0、1 行。有效先验使 y 校正 7.13 mm，方差由 0.01 降至 0.00642355。
- ROS 2 Jazzy 真实 SCAN 节点使用合成网格。PID 4050001 连续 7 代共 9 次查询，第 3 代标记重投影且保持第 2 代，预测盒覆盖及过期分别阻断和放行。PID 4050036 同一参考连续产生运动、急停、恢复运动。PID 4050071 未配置共享路径，两次都读到文件中的占据。
- 指定脚本实际输出在 `/tmp/fusion_bag_tests/phaseA_bag_tests.json`，另存于数据卷。第 1 项用 `run_16` 的 3882 行里程计、静止段零指令假设、真值角速率和固定重力离线计算，软零速 619/620。前端 C++ 守卫独立读取同段差分速度，152.9 s 首次超阈值，153.2 s 以 1.953 m/s 触发，持续 0.300 s，距脚本 152.0 s 参考点 1.2 s。
- 第 2 项 `Dynamic01` 154 帧、36 回环，前端、在线采用和最终轨迹的三维 ATE RMSE 分别为 6.1485、5.0207、4.9597 m。`degenerate_seq_00` 88 帧、0 回环，脚本未提供真值。两序列均 0 错误。各自前 30 帧均写 LVFT 30 次和 LVPL 7 次，重投影分别 2、0 次，协方差有效均为 0/30，不能归因于前端先验。
- 第 3 项 `clock_contract_route_20261114T231217Z_recording` 的 5 个数据库分片已删除，核查数据卷 `runs/20261115-cleanup/20261115T145926Z-approved-diagnostics-bags/deletion_journal.jsonl` 第 4、6、8、10、12 行。只验证了 ready、相机/IMU/完整扫描订阅、日志无 NaN 和主动中断退出（130），0 关键帧，播放返回值为空。
- 补测 `Isaac_TwoFloor_Explore/sensors_lio_mcap` 22 s，LVFT 缺失、空槽、回退 `fast_livo2` 分别产生 7、6、6 个有限位姿关键帧，每帧 4096 点，三次播放均返回 0。另以 0.25 倍速回放 20 s，缺失和空槽各 6 帧，共 5 帧时间戳一致，位姿矩阵逐元素最大绝对差约 0.00050。原速和降速都有 IMU/LiDAR 同步告警，不能用这些异步采样帧证明逐帧数值等价或相机链路正确。
- `git grep -n 'DynamicTrackSnapshot(' -- src` 的实例构造在 `verified_map/projection.py`，当前仅产生逐出记录。活动行人需上游提供。未知语义默认静态先验 0.5，保持中性。`git grep -n '"/cmd_vel"' -- src scripts configs` 命中前端声明和默认值，在线底盘指令源仍须联调。本轮未做 Isaac 在线物理闭环。
