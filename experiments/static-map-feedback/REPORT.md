# 统一图向前端反馈对定位的影响

2026-12-14，本地分支 `exp/static-map-feedback`，从 `exp/temporal-visibility @ 72d2a73` 分出，和 `main` 的 merge-base 为 `20019d7`。父分支运行时代码为 `d81e033`。本次运行时代码及测试为 `da1f9f7`，单行消融和比较器为 `1848fbc`。

**结论**　统一表面的反馈已经真实改变里程计更新。联合反馈相对 A 的轨迹误差均方根仅减少 0.119 毫米，P95 增加 0.533 毫米，几何单独反馈的均方根稍差。暂不转功能分支，建议审阅后归档。若继续研究，优先试验可撤销原始匹配的状态优化，并检验有真值的退化序列。

## 方法和边界

[历史表面查验](../../src/embodied_navigation/localization_mapping/unified_map_core/include/embodied_navigation/unified_map_core/static_feedback.hpp)使用前一次统一地图提交产生的只读索引。只收录已验证、未待分裂、占据权重大于零、厚度标准差不高于 4 厘米的表面。表面缺少足够支持时初始化厚度为 10 厘米，不入索引。索引读取与 RViz 是否订阅无关，没有独立位姿、建图或生命周期。在线实验在原前端线程内顺序读写，未测并发的后端位姿修订。

- LIO 开始前核对地图快照、重置、位姿和标定版本。当前扫描时戳必须严格晚于历史窗口最后一帧的时戳，防止中心帧的将来证据被误当成过去信息。当前点云和相机仍在求解完毕后交给窗口，历史错误状态没有回滚。
- [激光配准](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src/voxel_map.cpp)保留原局部细面残差，每轮按当前迭代位姿重新查验。点落在同一 0.5 米体素、法向夹角余弦绝对值至少为 0.94、离已验证面超过 12 厘米时，将原创新门之后的正权重乘 0.25。只在至少有 24 项的第二次及后续迭代生效，沿用原门控后少于 20 内点时的回退。未加独立观测，未替换原细面。与历史面垂直的门框、地图空白区和未验证区域均沿用原权重。
- [视觉选点](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src/vio.cpp)将法向已初始化、同体素、法向一致、离面不超过 4 厘米且历史面保有纹理的候选绑定到真实 `surface_id`。它们共享原有的每面最多 4 项配额。其余候选沿用独立编号。只消费历史验证标记和面编号，未将旧纹理再次作为光度因子更新。
- 阈值是本次探索性选择。12 厘米为入选厚度上限的 3 倍，沿用前端既有创新距离下限。历史体素中的两块真实平行结构也可能触发降权，静态覆盖不足处则无法抑制动态点。此法没有单独检测行人。

## 同输入实验

A 是先前的七帧窗口，仅在当前帧估计之后更新统一图。B 使用以上两项因果反馈。Bg 保留激光反馈，只用[一行补丁](geometry-only.patch)取消视觉反馈指针赋值。其余源文件完全相同，两种二进制都运行真实 LIO 与 VIO 更新。Bg 的图像仍参与 VIO 与入图库存纹理验证。

复用 A 的 Dynamic01 传感器 MCAP，配置与相机外参逐字节相同。只有原始相机、激光和 IMU 进入前端，后端快照与 LVFT 输入关闭。Dynamic01 真值和 Dynamic02 独立标定只参与 `strict` 在线轨迹评分。两项反馈的作用会随后续重新关联和位姿累积改变，不把整条轨迹的差异当作独立单次更新。

**起点核查**　首次在域 175 串行回放 B 和 Bg，首个 VIO 后验均比 A 晚约 0.3 秒，初始重力与 A 不同。原样保留输出，排除出对比。后改用 `ros2 bag play --delay 2` 先留出发现时间，再在独立域 179、180 以相同的 0.8 倍速播放。两臂初始重力均恢复到 A 的 (4.4669, 0.2384, −8.7308)。[比较器](compare.py)检查同戳原始姿态与位移、首个非空表面输出前完全一致、两次配置字节相同，避免将起步差异误计为配准收益。

## 实测结果

三臂有 1,748 帧 LIO、1,747 帧 VIO 后验，在线轨迹 1,747/1,747 与真值配对，覆盖同一时段。全部输出 1,741 个完整中心帧。下表为位移毫米、姿态角度，轨迹采用 Umeyama SE(3) 对齐，RPE 为相对位移 RMSE，回访为评分器的 `revisit_se3.rmse_mm`。

| 组别 | 3D ATE RMSE | ATE P95 | 姿态 RMSE | 1 米 RPE | 5 米 RPE | 10 米 RPE | 回访 | 首尾闭合误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A 原窗口 | 143.544 | 230.854 | 1.564 | 68.883 | 227.765 | 290.247 | 106.361 | 302.175 |
| Bg 几何 | 143.595 | 231.314 | 1.565 | 69.078 | 228.097 | 290.489 | 106.200 | 300.467 |
| B 几何与纹理配额 | 143.425 | 231.387 | 1.564 | 68.855 | 227.601 | 290.005 | 106.294 | 300.592 |

- 首个非空表面快照为 `1732437231484706048 ns`。对照 A，Bg 和 B 各自的前 19 个 LIO 与 VIO 位姿逐位相同。两组首次不同均出现在第 20 帧 `1732437231584646144 ns`，与前端记录的第一行权重变化同戳，晚于快照 99.94 毫秒。B 相对 A 的在线 VIO 位置偏移中位数 3.94 毫米，最大 26.11 毫米。
- Bg 与 B 的首次差异出现在第 122 帧视觉后验，下一帧才传到激光里程计。B 中 35,966 个视觉候选绑定了真实表面编号，Bg 为 0。该数值统计关联成功的候选，不能当作实际淘汰数。
- Bg、B 分别有 30,777、30,781 行实效降权，同一束在不同迭代中可重复计数。三组分别有 73,921、73,847、73,823 次疑似动态点观测，末次全量快照各含 2,108、2,113、2,108 个已验证且无需分裂的表面，其中 539、543、531 个有纹理。实包缺少逐点运动标签，这些计数无法说明动态召回率。
- 未预热 B 与 Bg 均为 1,745 个 LIO、1,744 个 VIO，位姿起点即与 A 不同。即使只比较两次未预热结果，严格比较器也拒绝了首次反馈之前已出现的约 `2.24×10⁻¹⁴` 米差异。其 ATE 分别为 142.383、142.314 毫米，不纳入三组主表，不据此择优。
- 三组前端都将 1,748 帧全部判为良态。动态物体短暂提供的假约束可能仍然存在，仅凭这一段数据无法证明弱向恢复。单条序列、单次同起点回放、0.8 倍速，亦未证明满速性能、其他场景泛化或后端修订的一致性。

## 工程验证

两份源码以 `MAKEFLAGS=-j3` 在 ROS 2 Jazzy 构建成功，保留既有 CMake 查找警告和 `boundary_timing.h` 未使用返回值警告。新增的 [C++ 检查](../../tests/unit/test_static_feedback.cpp)覆盖同帧和未来拒绝、时钟回退、版本变化、角度及体素边界、纹理独立门槛、归档前存疑隔离和 6 个候选缩为 4 个同面配额。独立编译和运行通过。

在新 LF 克隆上执行下列命令，系统 Python 3.12.3，原始日志与跳过清单保留在数据卷。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/regression
PYTHONPATH=src python3 -B -m unittest -v tests.unit.test_causal_hybrid_memory_store tests.unit.test_long_range_realtime_navigation tests.unit.test_streaming_monitor_arbiter
```

前三轮完整测试使用 `da1f9f7`，第四轮使用 `1848fbc`（仅新增实验比较器和单行补丁）。前两轮分别在既有 `test_occlusion_comparison_dda_causal_prefix_and_hole_unknown` 出现 65.09 和 69.44 毫秒耗时，超出 50 毫秒断言。第三轮仅限资源，用 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0-5` 运行同一级别全量测试，该项通过。`test_dedup_roi_delta_and_speed` 用时 55.30 毫秒超过 50 毫秒，`test_8_stale_rgb_capture_time_and_future_occupancy_rejected` 的过期事件计数为 0。未更改原测试、断言、跳过条件及超时。

第四轮使用默认资源，1,740 项单测中 1,729 通过、7 跳过、3 项既有环境错误、1 项新增耗时失败（网格首交 P95 为 63.53 毫秒）。四轮回归均为 94 项，91 通过、3 项缺 CPU USD 绑定跳过。父提交 `72d2a73` 同机并发诊断使用 `-f`，上述网格耗时项通过，1,207 项时首次遇到缺少 `torch` 退出。此诊断未跑完全量，不能判定新增耗时失败的原因。

上述三项所在模块在 `72d2a73` 和 `1848fbc` 各自单独合跑 51/51 通过，独立结果不替代全量结论。系统环境原有 `test_proprio_joint_ekf` 三项缺 `torch` 导入错误。另用 Python 3.11.17、PyTorch 2.8.0+cu128 执行 `OMP_NUM_THREADS=1 PYTHONPATH=src python -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'`，28 通过，1 项冻结策略对照缺权重跳过。

在 `1848fbc` 原 LF 克隆确认工作树干净后，追加一次限制数值库并发的全量复验。上面三条编译、单测及回归命令的 `python3` 前均加 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3,5,9`。编译通过，1,740 项单测中 1,730 通过、7 跳过、3 项缺 `torch` 导入错误，回归仍为 91 通过、3 跳过。对照 A 的 `d81e033` 记录，此轮失败和跳过名单逐项一致。该结果不能消除前四轮负载下的性能与时序风险。原收据保留为 `manifest-bc1f964.json`，本轮配置、退出码与日志见数据卷 `affinity-status.log`、`affinity-unit.log` 和 `affinity-regression.log`。

## 复现

在仓库根执行。依赖 Linux、ROS 2 Jazzy、MCAP、Eigen3、PCL、OpenCV、colcon 和 `demo_nodes_cpp`。上游基础组件和测试输入见[七帧窗口报告](../temporal-visibility/REPORT.md)。如下取已评分、带统一面快照的 A 包作对照，直接通过同戳 LIO 和 VIO 七元组比较位姿首个差异。重现前应确认磁盘和 ROS 域。

```bash
set -eo pipefail
source .env.local
root="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$root"
df -h "$root"
source /opt/ros/jazzy/setup.bash
deps="$root/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros:$root/build_cache/native_validation_20261108T124116Z/project/install/ros"
export CMAKE_PREFIX_PATH="$deps:$CMAKE_PREFIX_PATH" AMENT_PREFIX_PATH="$deps:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="${deps%:*}/lib:${deps#*:}/lib:$LD_LIBRARY_PATH"
data="$root/cache/slam_baselines/M3DGR_Dynamic01"
calib="$root/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json"
ref="$root/runs/temporal-visibility/livo-paired/window_capture"
exp=experiments/static-map-feedback
mkdir -p "$root/runs/static-map-feedback"
run=$(mktemp -d "$root/runs/static-map-feedback/replay-XXXXXX")
export TMPDIR="$run" ROS_LOG_DIR="$run/roslog" PYTHONPATH="$PWD/src:$PYTHONPATH"
cp experiments/temporal-visibility/{replay.sh,frontend.yaml,camera.yaml} "$run/"
sed -i 's/--rate "$rate"/--rate "$rate" --delay 2/' "$run/replay.sh"
for arm in B Bg; do
  out="$run/$arm"
  mkdir -p "$out/source"
  git archive da1f9f7 src | tar -x -C "$out/source"
  domain=179
  if [[ $arm == Bg ]]; then
    patch -d "$out/source" -p1 < "$exp/geometry-only.patch"
    domain=180
  fi
  MAKEFLAGS=-j3 colcon --log-base "$out/log" build \
    --base-paths "$out/source/src/embodied_navigation/localization_mapping/live_frontend" \
    --build-base "$out/build" --install-base "$out/install" --executor sequential \
    --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
  bash "$run/replay.sh" "$out/install" "$data/sensors_livo_10hz_mcap" "$out/capture" "$domain" 0.8
  python3 -B scripts/eval_visibility_replay.py --capture "$out/capture" --output "$out/score" \
    --truth "$data/gt.tum" --calibration "$calib" --require-window
  python3 -B "$exp/compare.py" "$ref" "$out/capture"
done
python3 -B "$exp/compare.py" "$run/Bg/capture" "$run/B/capture"
```

原始证据在 `$PROJECT_DATA_ROOT/embodied-navigation/runs/static-map-feedback/feedback-72d2a73/`。`warmup/` 为 B，`warmup/geometry/` 为 Bg。两者各含 `capture/` 和 `score/`。`warmup/{a-b,a-bg,bg-b}.json` 给出配对首差和同一局部系轨迹偏移，后者并非对真值的误差。`manifest.json` 汇总哈希、分支差分、域、配置、输入、计数、打分、测试和跳过清单。未预热的两次输出保留在 `capture/` 和 `geometry/capture/`。
