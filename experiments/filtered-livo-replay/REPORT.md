# 二次 LIVO 回放中提前剔除首遍动态候选

2026-12-14。本地实验 `exp/filtered-livo-replay`，与 `main` 的共同祖先为 `20019d7`。起点 `exp/temporal-visibility @ 72d2a73`，其中 `82c4bd5` 后只做了分支登记。运行时代码、导出工具和单测见 `c9cafb5`。

**结论**　剔除操作确实在第一帧有标签的激光更新前生效，静态几何与位姿历史随之改变。但实包全轨迹 SE(3) 对齐后的 3D ATE RMSE 仅从 143.544 降到 143.485 毫米，短距离相对误差略增。仅凭本次结果不支持上线双遍定位。保留可复现实验，建议核准后归档。

## 实验设计

对照 A 使用[前次实验](../temporal-visibility/REPORT.md)的完整 Dynamic01 前端回放 `window_capture`。它先由原有前端更新位姿，再以七帧窗口验证建图点，第一遍将疑似动态点发布在 `/dynanav/slam/window_dynamic`。该话题包含中心帧原实时门拒绝的点与双向窗口判为动态的点。未知点不在其中。

C 使用同一份原始传感器 MCAP、同样的标定与配置，重新启动前端，独立完成 IMU 初始化、传播、去畸变、激光配准和视觉跟踪。唯一新增输入是从 A 的双向窗口导出的同步局部候选。A 使用了中心帧之后的三帧，约 0.3 秒的未来信息。因此 C 仅用于离线消融。评测标识 `offline_two_pass`，通用评分器中 `trajectory_type=unknown`，不归入实时或全局后端轨迹。

### 如何让过滤影响位姿

1. [回映代码](../../src/embodied_navigation/localization_mapping/backend/replay_labels.py)使用同一采集纳秒戳的 `/aft_mapped_to_init` 激光里程计锚及外参。首遍点生成于视觉更新前，故使用 `p_L = inverse(T_W_I × T_I_L) p_W`，不使用视觉后验回映。导出文件只含帧数、点数、采集时戳和局部激光坐标，不传首遍世界位姿、地图或真值。
2. 在[前端当前帧](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src/LIVMapper.cpp)去畸变及 PCL 0.1 米采样后、建图初始化与 `StateEstimation` 前调用[掩码匹配](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/include/fast_livo2_core/core/replay_mask.hpp)。第二次去畸变会因速度及偏置变化而改变采样点，无法假定数组索引稳定。仅当同戳双方在 2 厘米内均有唯一匹配才剔除该点，留存歧义项和未匹配项。门限在回放前取为采样格边长的五分之一，不用真值调节。
3. 匹配对象是下采样后的采集帧质心，无法据此认定同一物理束。未覆盖首尾帧不补票，标签间时戳不匹配或整帧被剔除时中止实验，评分时还检查所有中心帧是否消费完毕。原始去畸变点云仍用于导航。视觉仅间接受到激光位姿与候选变化的影响，未额外过滤旧视觉轨迹或改变视觉更新算法。
4. 对照复跑使用与 C 同一二进制、无标签，检验代码与构建变化。未启动控制器、后端回环、LVFT 先验或 Isaac。两个回放均为 ROS 2 Jazzy、域 176、速率 0.8，依次执行。真值 `gt.tum` 和独立 Dynamic02 标定仅用于回放后的严格评测。

## 结果

### 掩码覆盖及副作用

- 首遍导出与 C 消费均为 1,741 帧、73,921 个标签。全部中心帧都有有效剔除。71,194 个标签通过双向唯一匹配，覆盖 96.31%，对应点之间的距离均方根 3.528 毫米。1,628 个没有候选，1,099 个存在歧义，均不据此删除。
- 首遍中心帧共 16,741,179 次采样观测，剔除数相当于其 0.425%。二次去畸变与采样会改变总数，C 的中心观测为 16,670,493 次，通过两次门的静态候选 16,222,771 次、残余疑似动态 20,372 次、未知 427,350 次。轨迹与地图变化会令同一窗口重新分类。缺少逐点运动真值，不能用残余候选数推断动态漏检率。
- 导航点云 1,748 帧，合计 32,675,402 个原始去畸变点，各帧时戳与点数完全相同。位姿变化会改变世界系坐标，未声称坐标逐字节一致。
- 两路位置均在首个有标签的中心时戳 `1732437229985496064 ns` 首次变化。按同戳原始世界系位置差大于 1e-9 米统计，激光里程计 1,745 / 1,748 帧改变，位置差均方根 4.059 毫米，视觉后验 1,744 / 1,747 帧改变，均方根 5.813 毫米。这项比较不做真值对齐。

### 定位精度

首遍和 C 的每条激光、视觉位姿均与真值成功配对。主评分使用 `/post_vio_odometry` 及独立标定，按同一严格协议评测。以下均为毫米。

| 指标 | 首遍 A | 二次 C |
|---|---:|---:|
| 激光里程计全程 SE(3) ATE RMSE | 142.302 | 142.294 |
| 视觉后验全程 SE(3) ATE RMSE | 143.544 | 143.485 |
| 视觉后验全程 SE(3) ATE 中位数 | 129.446 | 130.039 |
| 视觉后验全程 SE(3) ATE P95 | 230.854 | 230.335 |
| 1 米相对平移 RMSE | 68.883 | 68.939 |
| 5 米相对平移 RMSE | 227.765 | 227.890 |
| 10 米相对平移 RMSE | 290.247 | 290.146 |
| 首 5 秒 SE(3) 对齐后的全程 ATE RMSE | 728.158 | 845.064 |
| 首尾相对位移误差 | 302.175 | 303.933 |

**疑似动态较多的片段**　事后按首遍疑似动态标签数分层。1 米相对误差的 1,725 个区间中，1,719 个完整覆盖了有标签帧。每段按含两端的标签数取帧均值，上四分位（每帧至少约 60.36 个，430 段）的平移 RMSE 从 79.654 降到 79.269 毫米，余下 1,289 段从 64.897 升到 65.134 毫米。分段重叠且标签数不代表动态物体数，不能据此给出独立显著性或因果结论。

**初始对齐敏感性**　头 5 秒共 51 个匹配时刻，首遍经安装杆臂校正的去均值位置矩阵奇异值为 4.873 / 0.019 / 0.010 米，轨迹近共线。该段两臂位置差均方根约 3.246 毫米，分别拟合的旋转却相差 5.856°。作为诊断，固定 A 的初段 SE(3) 变换同时评估两条轨迹，全程 ATE RMSE 为 728.158 与 728.169 毫米。标准评分保留表中各自独立对齐的结果，不能直接把两者相差约 117 毫米解读成滤波漂移增量。见数据卷 `alignment.py` 与 `alignment.json`。

**结论边界**　两臂原有前端均把全部 1,748 帧判为良态。未验证真实退化环境性能。仅从本次一段实包可知，有效回映大部分疑似动态质心仍不足以证明定位稳定改善。未测真值动态掩码、独立视觉剔除、其他速度与场景，不据此推断滤波器不适合本任务。若继续改进，应记录被剔除点原本能否形成有效残差以及对弱方向信息矩阵的贡献。

**同构建对照**　第一次无掩码对照的激光输出只有 1,745 帧，视觉后验从首遍第 4 个时戳开始。它虽然能完成单独评分，但没有通过逐帧覆盖核验。原始结果留在 `control-late-start/`，不参与结论。复跑保留速率 0.8，只对播放器加 `--delay 2`，在首条消息前留出 DDS 发现时间。首遍 A 与有标签 C 的实测没有该等待，均通过完整覆盖核验。分支复现脚本已统一添加等待，仍须检查时戳。

重试完成后，1,748 帧激光与 1,747 帧视觉后验的原始位置逐帧精确复现 A，导航时戳和逐帧点数一致。视觉 TUM 文件逐字节一致，SHA-256 为 `e5e645f0af0b422cc0a1494d673b547ccc87f74c9b68f8fe71c287d74e7167e1`。

## 复现

先按[首遍复现步骤](../temporal-visibility/REPORT.md)检查数据盘、配置 ROS 2 及驱动依赖。以下从已有 A 回放提取标签，在本分支编译。使用独立空闲 ROS 域，原始传感器包不改写。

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
a="$root/runs/temporal-visibility/livo-paired/window_capture"
data="$root/cache/slam_baselines/M3DGR_Dynamic01"
calib="$root/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json"
mkdir -p "$root/runs/filtered-livo-replay"
run=$(mktemp -d "$root/runs/filtered-livo-replay/pass-XXXXXX")
export PYTHONPATH="$PWD/src:$PYTHONPATH" TMPDIR="$run" ROS_LOG_DIR="$run/roslog"
python3 -B scripts/export_replay_labels.py --capture "$a" --output "$run/labels.txt"
MAKEFLAGS=-j3 colcon --log-base "$run/log" build \
  --base-paths src/embodied_navigation/localization_mapping/live_frontend \
  --build-base "$run/build" --install-base "$run/install" --executor sequential \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
for arm in c control; do
  args=()
  if [[ $arm == c ]]; then args=("$run/labels.txt"); fi
  bash experiments/temporal-visibility/replay.sh "$run/install" "$data/sensors_livo_10hz_mcap" \
    "$run/${arm}_capture" 176 0.8 "${args[@]}"
  python3 -B scripts/eval_visibility_replay.py --capture "$run/${arm}_capture" \
    --output "$run/$arm" --truth "$data/gt.tum" --calibration "$calib" --require-window
done
# 原始首遍的 TUM 在相邻 window/ 中，要求无掩码对照完整重现。
cmp "$(dirname "$a")/window/frontend.tum" "$run/control/frontend.tum"
# 核对 C 与首遍的视觉采集时间，不能只比较输出行数。
diff <(cut -d' ' -f1 "$(dirname "$a")/window/frontend.tum") <(cut -d' ' -f1 "$run/c/frontend.tum")
```

实测收据见 `$PROJECT_DATA_ROOT/embodied-navigation/runs/filtered-livo-replay/pass-local/manifest.json`。本次采集目录为 `capture` 与 `control_capture`。`comparison.png` 显示首遍候选密度、含杆臂修正的两遍位置差与定位评分，生成程序为同目录的 `plot.py`。额外的 `compare.py`、`c-comparison.json`、`control-comparison.json` 可核对逐帧导航点数、时间戳和激光位姿。使用加载 ROS 2 的 Python 在仓库根调用 `python3 -B "$run/compare.py" c` 或 `control`，其中 `run` 指向实测收据目录。

## 测试

LF 独立克隆 `c9cafb5`，命令与[父提交报告](../temporal-visibility/REPORT.md)相同。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/regression
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit -p test_replay_mask.py
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit -p test_causal_hybrid_memory_store.py
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit -p test_long_range_realtime_navigation.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 2,7 python3 -B -m unittest discover -v -s tests/unit
```

- Python 3.12.3 编译通过，新增三项测试和五项架构守护通过。独立 C++17 测试使用 `-Wall -Wextra -Werror`。
- 第一次全量单测与其他回放、测试并发，`test_occlusion_comparison_dda_causal_prefix_and_hole_unknown` 的 `mesh_first_hit` 延迟 P95 为 68.89 毫秒，超过既有 50 毫秒阈值，单独复跑该模块 12/12 通过。没有修改测试或放宽阈值。第二次全量中前项恢复，另一个 `test_dedup_roi_delta_and_speed` 在 20,000 点插入上测得 73.48 毫秒，超过既有 50 毫秒阈值。该项首轮通过，所在模块单独复跑 10/10 通过。
- 为减少并发资源竞争，第三次运行固定 CPU 亲和、数值库单线程。1,742 项中 1,732 项通过、7 项跳过、3 项错误，错误和跳过列表与父提交一致。前两轮的耗时断言本轮均通过。
- 回归 94 项中 91 项通过，3 项 `FloorSessionRepair` 缺 CPU USD 绑定跳过。系统环境中 3 项 `test_proprio_joint_ekf` 缺少 PyTorch，另用 Python 3.11.17 和 PyTorch 2.8.0+cu128 执行 `PYTHONPATH=src python -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'`，28/29 通过，`test_frozen_policy_parity` 缺冻结权重跳过。完整错误及跳过名单在数据卷收据。
- 两个 ROS 包均成功编译。出现 PCL 查找 FLANN 时 CMake 策略提醒及原 `boundary_timing.h` 忽略返回值警告。
