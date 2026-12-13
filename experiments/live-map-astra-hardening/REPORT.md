# Phase A 活地图审计与验证

2026-12-13，本地实验分支 `exp/live-map-astra-hardening`。固定基线与共同祖先为 `main @ 20019d7`，起点为 `f136d54`，上两次提交为 `47aec21` 与 `91357ee`。以下行号均指起点，避免改动后行号漂移。详细设计见[活地图规格](../../docs/architecture/06-unified-live-map-slam.md)。

## 缺陷和修复

表中 `backend/`、`verified_map/`、`live_map_shm/` 以 `src/embodied_navigation/localization_mapping/` 为根。前端 C++ 源文件位于其 `live_frontend/live_frontend_core/src/`。规划交接位于 `src/embodied_navigation/planning/`，执行器和采集位于 `src/embodied_navigation/simulation/dynanav/`。

| 级别 | 起点文件及行号 | 根因及修复 |
|---|---|---|
| P0 | `live_map_shm/live_map_shm.hpp:311,368,524,584`、`verified_map/live_shm.py:330,360,576,606` | 普通字段加栅栏不能保证跨进程一致性。保留 POD 和偏移，按对齐字使用 C++17 原子内建函数，Python 使用 `libatomic`。单写端先抢占偶序号，发布用释放序，读端以获取序和末次复核拒绝撕裂。|
| P0 | `live_map_shm.hpp:291,356,378,571,594`、`live_shm.py:260,294,372,524,624` | 容量、三维乘积、槽长和指针检查不足。验证小端、头布局、文件大小、元数据镜像、五种容量和计数，拒绝静默截断。|
| P0 | `live_map_shm.hpp:166,186`、`live_shm.py:221,244,455,479` | 原地缩容可导致旧读端收到 `SIGBUS`。新文件预分配后原子替换，读者核对文件身份并重映射，保留世代和撤销水位。|
| P1 | `live_shm.py:175,418,689`、`live_map_shm.hpp:438` | 过滤非法变换和三维旋转跳变，修复只读写入、描述符泄漏及把零时戳视为无限有效的问题。|
| P0 | `LIVMapper.cpp:825–856`、`backend/map_core_bridge.py:393–400` | 原始点、局部轨迹盒和世界系混用，全被剔除时还会回用原云。宿主锚变换和速度推进生成世界盒，雷达点经外参、估计位姿、`T_world_odom` 后在下采样前查询。拒绝未来、过期、超 500 ms 和非法变换，空帧撤回配对。|
| P0 | `LIVMapper.cpp:519–522,571–579,871–928` | 旧命令和缺测 IMU 可触发阻尼，姿态与协方差不同步。实发控制优先，传感器和接收年龄均限 250 ms。使用连续静止窗口、`−Rᵀg`、右扰动和完整 19 维 Joseph 更新与重置雅可比。|
| P0 | `LIVMapper.cpp:747,929–951`、`backend/control_consistency.py:61–151`、`capture/control.py:314,477`、`capture/ros_interface.py:40,556` | 原判据只看停下后的速度，缺少实际控制回路。同戳合并 LIO 和 VIO 健康，校正前检查机体系速度，持续超限 0.3 秒触发，低于阈值 80% 连续 0.3 秒恢复。失锁、过期或缺失回执撤销控制。旧包离线守卫在无航向时比较水平速率。|
| P0 | `vio.cpp:78,208,1574,1910–1949`、`LIVMapper.cpp:1645` | 图像步长、长度、投影深度、网格与金字塔边缘可越界。验证消息、深度和采样邻域，纠正格数截断。|
| P1 | `vio.cpp:968,1127,1787,2059` | 未采纳图块泄漏，退回迭代仍沿用错误增益。回收图块，状态和增益一起回滚，无观测时不收缩协方差。|
| P1 | `backend/snapshot_bridge.cpp:89,122,192`、`LIVMapper.cpp:3172,3183` | 关闭时可能漏最后一帧，输出缺少对应阶段的后验。先观察停机再排空，只输出已保留阶段的有限正定 6×6 位姿协方差。|
| P0 | `pct_scan_worker.py:81–129,1026–1041` | 缺执行曲线、姿态或当前切片仍可热采纳。验证同源完整键、里程计和轨迹，在切片锁内替换同源 PLVX 后提交 LVPL 并核验。|
| P0 | `pct_scan_worker.py:763–784,909–959,1093–1146` | 同键位姿跳变未撤销，迟到样条能覆盖急停。按校正源时间、轨迹编号和世代水位撤销旧规划。|
| P0 | `pct_scan_waypoints.py:75–132,148–179,260–276`、`native_waypoints.py:649–691`、`scan_handoff.py:48–93` | 只在键变化时检查造成过期、错会话、重投影及重复里程计沿用速度。核查打开的文件、执行作用域、时钟和剩余路径，每次发令前检查世代与制动时限。|
| P0 | `planner_map_bridge.py:59–69,376–384` | 空图和稀疏图只检查两层高度，可能漏掉机身障碍。检查连续扫掠及实测脚下支撑，无支撑拒行。|
| P1 | `planner_map_bridge.py:104–111,153–156,240–303` | 同键变化丢失、预测下界当中心、未知格正净空及扩容私自关闭描述符。冻结几何，健康独立刷新，世界盒按五时刻重采样，分层计算有符号 ESDF，扩容复用公开接口。|
| P0 | `backend/node.py:319–358,374–422` | 失锁和无定位可当单位阵，过期或空图未及时撤销。失锁立即转发并使特征无效，区分进程与持久地图纪元，按源时钟标记切片期限，动态变化、跳变、空图与 BA 提交优先发布。|
| P1 | `backend/node.py:116,145,326–358`、`backend/map_core_bridge.py:359–412` | 健康位 2 和 4 互换、窗口中心与数据不同步、未知协方差当成零、失败后误去重。绑定同一快照和世界系中心，按组分配窗口预算，分开重试磁盘与 LVFT，检查原文件与发布序号，退出关闭映射。|
| P1 | `verified_map/projection.py:349,561–653`、`backend/map_core_bridge.py:435` | 分片法向回退仍取了分片矩。改取完整捕获矩，只在本格累加局部贡献。旧会话恢复冻结阈值。无引用新锚复用不可变几何，移动旧锚和解锁悬空观测仍重投影。面片、相关锚及噪声不变才复用协方差，缓存上限 4,096。|
| P1 | `verified_map/storage.py:85,232–251,277–289,307`、`backend/map_core_bridge.py:308` | 失败批次可能吞掉停止标记，后续清单可引用缺失块。按需启动线程，失败后只排空并上报，重试同步提交时重新暂存块，保证先验也关闭。|
| P1 | `scripts/run_dynanav_native_exploration.sh:10,56,498,594` | 安装目录相对路径、共享文件名和前端选项传递不一致。按调用目录解析，运行独占共享路径，退出清理，采集配置记录实际前端。|

## 复现

在工作树根执行，`PROJECT_DATA_ROOT` 取本机项目数据卷，`PHASEA_SCRIPT` 指向任务指定的外部脚本。构建使用空目录，旧构建另行保留。回放输出目录为数据卷运行目录的符号链接。

```bash
set +u
source /opt/ros/jazzy/setup.bash
export DATA_ROOT="$PROJECT_DATA_ROOT/embodied-navigation"
source "$DATA_ROOT/build_cache/native_validation_20261108T124116Z/project/install/ros/setup.bash" || true
export AMENT_PREFIX_PATH="$DATA_ROOT/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros:$DATA_ROOT/build_cache/native_validation_20261108T124116Z/project/install/ros:/opt/ros/jazzy"
export CMAKE_PREFIX_PATH="$AMENT_PREFIX_PATH"
ws=/tmp/live_frontend_ws_hardening
mkdir -p "$ws/src"
ln -s "$PWD/src/embodied_navigation/localization_mapping/live_frontend" "$ws/src/live_frontend"
ln -s "$PWD/src/embodied_navigation/localization_mapping/live_map_shm" "$ws/src/live_map_shm"
(cd "$ws" && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3)
```

CPU 测试使用干净的系统 Python 3.12 环境。附加测试使用临时 C++17 程序覆盖跨语言 ABI、滤点、控制量测、视觉回退、关键帧和规划块。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src:tests/unit python3 -B -m unittest test_architecture_guards test_live_map_shm_abi test_phaseA_control_and_hot_update test_verified_map_pack_and_unified_nav test_planner_native_handoff
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression
PYTHONPATH=src:tests/unit python3 -B -m unittest test_live_backend_hardening test_live_frontend_hardening test_live_planner_hardening
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p 'test_verified_map*.py'
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src "$DATA_ROOT/envs/vision-tools/bin/python" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py'
PHASEA_REPO="$PWD" PHASEA_FE_PREFIX="/tmp/live_frontend_ws_hardening/install" PHASEA_OUT_DIR="/tmp/hardening_bag_tests" python3 -B "$PHASEA_SCRIPT"
git diff --check
```

## 证据与边界

- 数据卷 `runs/live-map-astra-hardening/20261213T124012Z/` 保存 `phaseA_bag_tests.json`、`supplement/verified.json` 和运行清单。构建 2/2，编译检查通过。指定组合 40/40，加固套件 43/43，`test_verified_map*` 57/57，回归 91 通过、3 项缺 CPU USD 绑定跳过。套件有重叠，不相加。全量名单按最终提交在独立 LF 克隆复核，随运行清单保存。
- `run_16` 3,882 行，90–152 秒静止窗口 620/620 触发，首次降级 153.2 秒，较 152 秒参考点晚 1.2 秒。离线脚本使用零指令和合成模长，不能证明真实静止姿态无漂移。
- `Dynamic01` 全部 154 帧、36 回环，前端、在线、最终三维 ATE RMSE 分别为 6.1485、5.0207、4.9597 米。`degenerate_seq_00` 全部 88 帧、0 回环。两个序列各取前 30 帧接地图，已验证面分别为 3,893/5,928、626/1,497，历史位姿协方差均为 0/30。各写 LVFT 30 次、LVPL 7 次，重投影分别 2、0 次。全轨迹和地图窗口均 0 错误。
- 独立合成测试先生成 25,000 个占用体素，再提交 154 个无引用锚。提交耗时中位数从 4.774 降到 0.133 毫秒，P95 从 8.424 降到 0.151 毫秒。起点已按脏锚重投影，省去的是无关联提交对全部几何容器的复制。未对有历史锚移动的长程曲线外推这一比率。
- 指定第三包仅保留元数据，登记的 5 个分片缺失。LIVO 订阅就绪，未播放，关键帧 0，主动中断后启动器返回 130。另以域 223 和同一构建回放 `Isaac_TwoFloor_Explore/sensors_lio_mcap` 前 60 秒，2 倍速，播放退出 0，主动中断启动器返回 130。315 对同戳里程计与健康，21/21 关键帧具正定协方差，86,016 点，458 条 IMU/雷达时间差警告，未证明 DDS 零丢包或 LIVO 精度。
- 原生 SCAN 按 `third_party/scan/patches/zz_planner_voxel_updates.patch:87` 仅在启动时载入块，适配器按最新切片重验，保留实际消费键。外部程序仍须避免并发截短同一映射文件。未做 Isaac 120 秒静止抗干扰、行人闭环及连续航点无伪停车验收。建议补齐录包后继续在功能分支验证，暂不合入 `main`。
