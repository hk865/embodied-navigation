# SLAM Wave 3 选择性集成评审

2026-12-24 · `feat/slam-wave3-integration` · 代码验收点 `6d929fa`

**结论为暂缓合入，保留默认关闭。** 动态点和污染平面根已在采样、重拟合与留出前筛出，仍未消除 `Dynamic03` 回退。联合组的 Online ATE 比原生高 43.6%。`Corridor02` 的两次同配置联合组端差为 0.533 m 和 1.929 m，未能稳定小于 1 m。短大厅序列有 ATE 改善，端差反而增大，且没有触发换根。

## 选择范围与生效位置

| 固定来源 | 本地评审树保留内容 | 本轮验证边界 |
|---|---|---|
| 2A `b8bc3c8` | 唯一父线。保留 `0013/0015/0016/0017`、纯激光四态占据与影子跟踪。调整补丁上下文及原生逐点掩码交接 | 不用流场裁决占据。未压缩时掩码和原始匹配行对齐，压缩后另用原始束定位受污染的根 |
| 2B `95acece` | 依据 `experiments/surface-navigation/CLOSURE_MANIFEST.md` 取 12 个连续面模块、共享材质、光路和候选观测及它们的必要依赖。保留前向 VIO 分层边界、清零无效行、空测量退出和旧增益重置 | `0020` 还合入 2D 的按需图块分配。未取 `0021`、重复的 `0023`、逐帧硬切、光流直灌或盲目屏蔽反光 |
| 2C `01e8597` | `0014` 连续谱阻尼、因果视觉和轮速补救、只读可观测性。Python 的 `select_static_matches` 按源点号合并动态、确认移动与退役面，再传给 `static_candidate_mask` | 原生逐点门在压紧残差前剔除动态行。Python 跨关键帧生存门、异帧拒收、镜面与玻璃后层锚点拒收有定向测试 |
| 2D `d15b26b` | `0022`、自适应局部平面 BA、帧边界 `HotSwapChannel`、修订桥、惯导传播和连续发布 | 每次最多 128 根。同面法向绝对内积至少 0.9，当前帧仅留出检验拟合结果。按宿主反查邻桶，未知宿主按空间键回退，提交前复核绑定。保留旧 `bind(-1)` 语义，显式清退用 `unbind` |

只按模块取后三条来源。共同祖先与集成去向登记在[任务板](../../docs/plan/TASKS.md)。`0001–0010` 已固化，构建副本依次应用 `0011–0017、0020、0022`。全目录 19 张补丁已在临时前像上逐张正向 `git apply --check` 再应用，含 `0007` 的测试、配置和说明。逐文件对照构建副本相同。GNU patch 对既有 `0012` 报过上下文模糊匹配，独立 Git 重建已核实结果。

## 实验和配对

- 每个序列四组共用传感器流、外参、可执行文件、库和 `0020`。原生关闭动态、守卫、BA 与热换。2D 使用自适应窗口和增量换根。2A+2D 再按固定采样槽过滤动态点及同一激光根内的点，准备候选树时重查当前污染根。联合组再启用 2C，包含 2B 共用支持域与连续发布递推核验。
- **联合组的 2B 范围有限。** 三份输入没有配准到相应现场的冻结材质图。现有 `physical.npz` 来自另一套 A/ABC 建图。回放没有加载该图或另行施加连续面几何校正。镜后虚像和透射后层通过合成光路、视觉预算与 PnP 筛选测试，未在这三段上做实包材质验收。2B 的 `MotionContinuity` 在评分进程逐样本重算 2D 发布结果，不参与轨迹选优。
- 2C 用 `0.008/0.020/0.05` 进入、退出与预警门限。走廊复用 2C 冻结的视觉、轮速和前向轴，仅消费上一激光时刻后、当前时刻及以前的最近观测。其余序列不伪造补救流。四组均为 `filter_lio_input=false, clean_map=false`。2A+2D 的弱向选窗仍取原生匹配，联合组的守卫可在未触发谱阻尼时剔除动态行。本轮未覆盖同时打开原生输入过滤和清图时静态点不足 80 的回退路径。
- 主矩阵对应 `3abfbd3`，独立守卫对照对应 `c23b462`。后续修改为配对工具、标准测试目标、Python 异帧掩码检查。复跑沿用同一原生程序 `fc443f416d9e` 和库 `2a8c6cdcf4df`。程序只收测量流和配置，真值由评分进程读取。
- 首次运行保留在 `matrix`。主表按同一曝光戳和校正前位置、四元数逐值配对。`Dynamic03` 首轮两动态组在第 0 帧已有约 4×10⁻¹⁵ 差异，第 7 帧开始出现掩码，所以仅匹配前 7 帧，取各自首次匹配的完整复跑。其余两序列首轮四组前 16 帧一致。另取走廊仅守卫组的前 16 帧，重放原生和联合组，检验另一启动前缀。四次均首次匹配，选择时不读真值。每个序列的 2D、2A+2D 在首次提交换根前（含提交帧）原生位姿与对应原生组逐值相同。
- Online 是同戳首次发布的 `T_world_odom · T_odom_body`。Final 用最后一次窗口修订的关键帧相对首发的左校正，对非关键帧线性插值平移、球面插值旋转，尾端保持末校正。没有全局回环优化。耗时按实际回放计一次，Final 不重复计费。

## 评分口径

| 输入与流摘要前缀 | 首发覆盖 | 可用误差，长度单位 m，角度单位 ° |
|---|---|---|
| Dynamic03 · `99b2cc782e1b` | 2,840/2,843 图，2,594 个去重 RTK 位置 | 全程无尺度刚体对齐 ATE，1/5 秒为世界系位移差均方根代理，2,830/2,790 对。参考缺姿态，不能算旋转 RPE。间隙大于 0.25 s 不插值。端差比较首末位移，未补 GNSS 杆臂 |
| Corridor02 · `2738661b3968` | 2,928/2,932 图 | 仅 ArUco 首末相对变换。端差列为相对平移差与旋转差，未补标记相机至 IMU 外参。缺逐时真值，ATE 与 RPE 留空 |
| lobby-walk · `c2e37af2c0ac` | 126/130 图，12.5 s | Isaac 录包的机体指令参考，非独立外测。全程刚体对齐 ATE，1/5 秒为 SE(3) 相对平移和转角均方根，116/76 对。端差为首末相对平移误差 |

## Online 首发

| 序列 | 组别 | ATE | 1 s 相对误差 | 5 s 相对误差 | 端差 |
|---|---|---:|---:|---:|---:|
| Dynamic03 | 原生 | 0.174371 | 0.051467 | 0.088993 | 0.156104 |
| Dynamic03 | 2D | 0.223673 | 0.052969 | 0.089757 | 0.417079 |
| Dynamic03 | 2A+2D | 0.250647 | 0.053791 | 0.091314 | 0.585014 |
| Dynamic03 | 联合 | 0.250367 | 0.053551 | 0.091171 | 0.591309 |
| Corridor02 | 原生 | — | — | — | 0.508071 / 37.816° |
| Corridor02 | 2D | — | — | — | 0.603559 / 37.565° |
| Corridor02 | 2A+2D | — | — | — | 0.802840 / 37.545° |
| Corridor02 | 联合 | — | — | — | 0.533077 / 37.338° |
| lobby-walk | 原生 | 0.002056 | 0.002859 / 0.0229° | 0.004380 / 0.0298° | 0.001403 |
| lobby-walk | 2D | 0.001997 | 0.003055 / 0.0288° | 0.003018 / 0.0375° | 0.001509 |
| lobby-walk | 2A+2D | 0.002006 | 0.003109 / 0.0281° | 0.003075 / 0.0373° | 0.001575 |
| lobby-walk | 联合 | 0.001881 | 0.002786 / 0.0301° | 0.002860 / 0.0368° | 0.002407 |

## Final 末次局部修订

| 序列 | 组别 | ATE | 1 s 相对误差 | 5 s 相对误差 | 端差 |
|---|---|---:|---:|---:|---:|
| Dynamic03 | 原生 | 0.174371 | 0.051467 | 0.088993 | 0.156104 |
| Dynamic03 | 2D | 0.222816 | 0.052065 | 0.088576 | 0.417063 |
| Dynamic03 | 2A+2D | 0.250130 | 0.053148 | 0.090430 | 0.585011 |
| Dynamic03 | 联合 | 0.250942 | 0.052915 | 0.091837 | 0.591310 |
| Corridor02 | 原生 | — | — | — | 0.508071 / 37.816° |
| Corridor02 | 2D | — | — | — | 0.603559 / 37.565° |
| Corridor02 | 2A+2D | — | — | — | 0.802840 / 37.545° |
| Corridor02 | 联合 | — | — | — | 0.533077 / 37.338° |
| lobby-walk | 原生 | 0.002056 | 0.002859 / 0.0229° | 0.004380 / 0.0298° | 0.001403 |
| lobby-walk | 2D | 0.001922 | 0.002840 / 0.0266° | 0.003014 / 0.0285° | 0.001509 |
| lobby-walk | 2A+2D | 0.001903 | 0.002830 / 0.0262° | 0.003004 / 0.0283° | 0.001575 |
| lobby-walk | 联合 | 0.001765 | 0.002518 / 0.0252° | 0.002588 / 0.0272° | 0.002407 |

## 首轮差异、复跑与开关对照

下表前两行保留 Dynamic03 第一轮未配对的原始结果。走廊三行使用第二种启动前缀。仅守卫组关闭动态、局部优化与热换。表内相对误差列为 1/5 秒位移差。

| 序列 | 组别 | Online ATE | 相对误差 | 端差 | Final ATE | 相对误差 | 端差 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dynamic03 | 联合 | 0.286160 | 0.053327 / 0.093404 | 0.679728 | 0.285370 | 0.052366 / 0.091865 | 0.679721 |
| Dynamic03 | 2A+2D | 0.250490 | 0.052871 / 0.091093 | 0.475499 | 0.251011 | 0.052536 / 0.090792 | 0.475503 |
| Dynamic03 | 仅守卫 | 0.174371 | 0.051467 / 0.088993 | 0.156104 | 0.174371 | 0.051467 / 0.088993 | 0.156104 |
| Corridor02 | 联合 | — | — / — | 1.929344 | — | — / — | 1.929344 |
| Corridor02 | 原生 | — | — / — | 1.747421 | — | — / — | 1.747421 |
| Corridor02 | 仅守卫 | — | — / — | 0.613711 | — | — / — | 0.613711 |

- Dynamic03 配对后，2D、2A+2D、联合组相对原生 Online ATE 分别增加 28.3%、43.7%、43.6%。联合组关键帧剔除了 49,987 个动态采样点和另 10,857 个同根采样点。用同次回放的原生状态单独评分，四组 ATE 依次为 0.174371、0.172264、0.173457、0.172616。偏差主要在叠加地图左校正后显现。原生状态已经受换根影响，不能作为独立消融，也不能据此给出唯一因果解释。
- Dynamic03 单开守卫时，2,840 帧 `online.txt` 与原生逐字节相同，退化、投影、视觉和轮速补救计数均为 0。联合组同样没有启动阻尼，但精度发生回退。走廊主表联合组末次迭代退化 462 帧，109 帧有阻尼，视觉和轮速各参与 463 帧。第二组对应 838、390、839、839。补救按帧内任一次迭代统计。仅守卫的 0.614 m 与同前缀原生 1.747 m、联合 1.929 m 应一起看。
- 后续优先在服务器上固定初值和数值归约顺序，分离只发修订与只换根的效果，检查弱方向累计校正和关键帧留出误差。待多次配对稳定后再评估推广。需另备对应场景的材质图与外参复核光路。

## 耗时、换根与连续性

前 12 行对应配对主表，后 6 行对应补充表。根数为合计与单次最大，失效为精确撤销的视觉点。提交计时含版本复核、换根、索引和视觉引用更新。准备从复见过滤计至候选树及留出验证结束，覆盖空提交在内的所有尝试。单帧包含配对的激光、视觉、局部优化、同步修订和回收，排除解码、同步等待和逐 IMU 输出。多组并发且复跑负载不同，不能按耗时差推算独立加速比。

| 序列 | 组别 | 提交/准备 | 根数 | 失效 | 提交 P95 / 最大 µs | 准备最大 ms | 单帧均值 / P95 / 最大 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Dynamic03 | 原生 | 0/0 | 0/0 | 0 | — / — | — | 60.89 / 89.86 / 182.33 |
| Dynamic03 | 2D | 5/10 | 14/4 | 1 | 4.151 / 4.309 | 74.40 | 67.15 / 110.92 / 184.55 |
| Dynamic03 | 2A+2D | 6/7 | 37/13 | 5 | 2.248 / 2.387 | 37.72 | 43.82 / 70.86 / 141.28 |
| Dynamic03 | 联合 | 6/11 | 32/9 | 8 | 2.894 / 3.321 | 31.06 | 45.63 / 73.68 / 144.38 |
| Corridor02 | 原生 | 0/0 | 0/0 | 0 | — / — | — | 28.64 / 51.83 / 93.56 |
| Corridor02 | 2D | 3/3 | 187/70 | 31 | 16.901 / 17.250 | 29.88 | 32.58 / 58.89 / 105.60 |
| Corridor02 | 2A+2D | 6/6 | 321/74 | 84 | 17.925 / 18.292 | 31.79 | 35.36 / 61.36 / 127.80 |
| Corridor02 | 联合 | 6/6 | 331/66 | 84 | 18.225 / 19.596 | 31.19 | 37.14 / 62.52 / 126.02 |
| lobby-walk | 原生 | 0/0 | 0/0 | 0 | — / — | — | 86.07 / 115.50 / 128.98 |
| lobby-walk | 2D | 0/0 | 0/0 | 0 | — / — | — | 87.11 / 118.72 / 145.52 |
| lobby-walk | 2A+2D | 0/0 | 0/0 | 0 | — / — | — | 99.33 / 139.90 / 166.54 |
| lobby-walk | 联合 | 0/0 | 0/0 | 0 | — / — | — | 99.80 / 135.79 / 161.69 |
| 补充 · Dynamic03 | 联合 | 9/35 | 34/14 | 12 | 3.364 / 3.452 | 105.76 | 72.63 / 119.14 / 260.59 |
| 补充 · Dynamic03 | 2A+2D | 7/19 | 30/14 | 9 | 4.242 / 4.444 | 86.68 | 71.06 / 115.44 / 206.27 |
| 补充 · Dynamic03 | 仅守卫 | 0/0 | 0/0 | 0 | — / — | — | 46.64 / 65.99 / 122.70 |
| 补充 · Corridor02 | 联合 | 1/1 | 64/64 | 54 | 14.487 / 14.487 | 24.54 | 25.73 / 41.56 / 68.14 |
| 补充 · Corridor02 | 原生 | 0/0 | 0/0 | 0 | — / — | — | 19.06 / 30.04 / 49.37 |
| 补充 · Corridor02 | 仅守卫 | 0/0 | 0/0 | 0 | — / — | — | 23.22 / 33.35 / 50.91 |

- 最多 74 根，成功提交最大 19.596 µs，低于 1 ms。候选准备可达 105.76 ms，完整流程不满足亚毫秒延迟。无提交的行不计延迟。
- Dynamic03、Corridor02、大厅预热分别跳过 3/4/3 张图、64/84/104 个 IMU 样本。大厅尾部另有 1 张未配对。各组首末曝光之间的图像戳连续一致，除首帧初始化外每帧均有视觉更新。未见新增断帧或发布重启，走廊缺少可逐帧判断几何失跟的真值。
- 按传感器时间发布 56,839/58,588/2,505 个样本，频率 199.98/200.00/200.00 Hz，最大间隔 7.109/6.752/5.000 ms。每个样本与输入 IMU 后缀同戳，按名义周期估计段内缺样为 0。联合组的 2B 连续性重算与 2D 输出逐元素最大绝对差低于 8×10⁻¹⁵。没有测量墙钟 200 Hz 保证或 Isaac 在线闭环。

## 只读交付与验证

- [统一出口](../../src/embodied_navigation/localization_mapping/midterm_map/readout.py)在帧边界提供 `tracking.point_track_ids`、`active_snapshots[].occupied_voxel_keys`、`surface_trust`、`observability`、已确认的 `pose_revision`。不消费待热换增量，不回读未来修订，不提供被覆盖的历史。18 次运行共核对 5,238 份修订，记忆、桥、运行时与检索图版本逐条一致。
- `git grep -nE '(from|import) .*(\bagent\b|\bexperiments\b)' -- src/embodied_navigation/localization_mapping` 命中 0。上层消费者单向依赖定位建图。[只读测试](../../tests/unit/test_midterm_readout.py)在隔离进程核对读取不加载 Agent、仿真、控制、机器人、实验或 ROS。
- Python 3.12.3 使用独立 LF 克隆，第三方 `-text` 文件保持原貌。`b8bc3c8` 单测 1,494 项，1,484 通过、7 跳过、3 错误。`6d929fa` 单测 1,595 项，1,585 通过、7 跳过、3 错误。两次均为 0 断言失败。回归均为 57/60 通过、3 跳过。编译检查通过。
- 系统环境缺少 `torch` 的错误为 `test_go2_r_foot_broadcast_b4_safe`、`test_joint_6d_matches_fk_ekf_velocity_and_cov_parity`、`test_sym_inv_low_variance_and_rodrigues_zero_grad`。单测跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。数据卷 Python 3.11.17、PyTorch 2.8.0+cu128 的 `test_proprio_*.py` 35/35 通过。
- 缺 CPU USD 绑定，回归跳过 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。
- ROS 2 Jazzy、Release 构建，核心库、ROS 入口与回放器编译成功。标准目标 9/9，完整 CTest 12/12。三个历史多相机相关目标构建时用 `4ab5440` 的缺失测试头文件，仅放在外部目录。邻根宿主变更用例在旧库失败、修复后通过。

## 复现与证据

数据根下 `runs/slam-wave3-integration/20261224-review/final/` 是本报告的证据目录。查看 `manifest.json`、`matrix/<序列>/{manifest,scores}.json`、`controls`、`pair/<序列>-<组别>/{matched,scores}.json`、`acceptance` 及构建日志。配对评分文件只替换本次复跑的那一组。上一级的试跑和 `verified` 仅用于调试，未并入主表。

在仓库根加载所在检出的数据根，核验挂载、空间后选择新目录。先建库，使用本机已生成的消息和依赖前缀。复现时需保留完整 Git 历史、ROS 2 Jazzy、Eigen、OpenCV、PCL 和 Python 数值环境。

```bash
source .env.local
D="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$D"
df -h "$D"
R="$D/runs/slam-wave3-integration/$(date -u +%Y%m%dT%H%M%SZ)"
B="$R/build"
F="$B/install/ros"
E=experiments/slam-wave3-integration
N=third_party/fast_livo2
L=src/embodied_navigation/localization_mapping
DEP="$D/build_cache/native_validation_20261108T124116Z/project/install/ros"
MSG="$D/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
mkdir -p "$R/headers" "$R/roslogs" "$B/test-run"
git show "4ab5440:$L/frontend/native/multicamera_shadow.hpp" > "$R/headers/multicamera_shadow.hpp"
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="src:$PYTHONPATH" CPLUS_INCLUDE_PATH="$R/headers" ROS_LOG_DIR="$R/roslogs"
export AMENT_PREFIX_PATH="$F:$DEP:$MSG:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$F/lib:$MSG/lib:$DEP/lib:$LD_LIBRARY_PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -c 'import sys; from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source as stage; stage(*sys.argv[1:])' "$N" "$B/active"
python3 -B "$E/verify_patches.py" "$B/active/source/$N"
build_review_target() {
    cmake -S "$1" -B "$B/$2" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$F" \
        "-DCMAKE_PREFIX_PATH=$F;$DEP;$MSG;/opt/ros/jazzy" "-DPython3_EXECUTABLE=$(command -v python3)"
    cmake --build "$B/$2" --parallel 3
}
build_review_target "$B/active/source/$N/fast_livo2_core" core
cmake --install "$B/core"
build_review_target "$B/active/source/$N/fast_livo2_ros" frontend
cmake --install "$B/frontend"
build_review_target tests/native/dynanav_lio test
build_review_target "$E" replay
DEMO_RUN_DIR="$B/test-run" ROS_AUTOMATIC_DISCOVERY_RANGE=OFF ctest --test-dir "$B/test" --output-on-failure
M="$D/runs/slam-midterm-ba-frontend-feedback/m3dgr"
A="$D/runs/slam-degeneracy-guard-and-selection/soft-20261224/Corridor02/aiding"
python3 -B "$E/freeze_lobby.py" "$D/runs" "$R"
for scene in Dynamic03 Corridor02 lobby-walk; do
    src="$M/$scene"
    if [[ "$scene" == lobby-walk ]]; then src="$R/$scene"; fi
    python3 -B "$E/matrix.py" "$B/replay/replay" "$src" "$R/matrix/$scene" "$A"
    python3 -B "$E/score.py" "$R/matrix/$scene"
done
for scene in Dynamic03 Corridor02; do
    python3 -B "$E/matrix.py" "$B/replay/replay" "$M/$scene" "$R/controls/$scene" "$A" --guard-only
    python3 -B "$E/score.py" "$R/controls/$scene"
done
```

复跑示例见下。走廊用 `Corridor02`、`native` 或 `combined`，前缀目标传 `"$R/controls/Corridor02/guard_only"`。实际测量分配独立 ROS 域并发回放，顺序复现时单帧耗时和起始浮点状态可能变化。

```bash
for arm in dynamic combined; do
    dst="$R/pair/Dynamic03-$arm"
    python3 -B "$E/pair.py" "$B/replay/replay" "$R/matrix/Dynamic03" "$arm" native "$A" "$dst" 175
    python3 -B "$E/score.py" "$R/matrix/Dynamic03" --paired "$dst"
done
```

独立克隆在未加载 ROS 的系统环境执行以下命令，数据根取自相同检出。

```bash
export PYTHONPATH=src
python3 -B -m compileall -q src scripts tests experiments/slam-wave3-integration
python3 -B -m unittest discover -v -s tests/unit
python3 -B -m unittest discover -v -s tests/regression
PROJECT_DATA_ROOT="$PROJECT_DATA_ROOT" "$D/envs/vision-tools/bin/python" -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'
```
