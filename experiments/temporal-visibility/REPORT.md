# 七帧可见性验证与统一体素纹理图

2026-12-14，本地实验 `exp/temporal-visibility`。父提交 `feat/slam-unified-reversible-map @ 5e841c5`，与 `main` 的共同祖先为 `20019d7`。运行时代码与测试在 `d81e033`，跨度对照、共享基准源码和显示配置在 `a648987`。不含父分支工作树三处未提交的视觉改动。详见[架构与时序](../../docs/architecture/08-temporal-visibility.md)。

**结论**　现有统一图足以承载几何、纹理和动态证据。前后帧验证能减少快速移动前景在静态候选中的残留。只看七帧无法识别始终停着的人，少量残留仍会掩盖走廊退化。实包上验证了延迟写入、纹理回读和在线轨迹保持，缺少逐点真值，不能据此宣称动态召回率或定位精度改善。

**处置**　保留实验分支供审阅，建议核准后按归档流程保留，暂不转 `feat/` 或合入 `main`。继续验证时优先让同一张图为慢移候选保留更长时间的证据，另取更严格的稳定观测判断退化。避障仍需看见运动中的人。

## 一张图，两个时间尺度

- 当前帧走原 LIO、VIO 和局部配准缓存，导航继续使用完整点云。没有历史地图时先沿用原前端估计相对位姿。首个完整窗口在第 7 帧交付第 4 帧，静止时新增的时间触发也能积累关键帧。运动起步实验已给定相对位姿，独立的运动 IMU 初始化仍待验证。
- 前后三帧分别检查中心点。更近的遮挡、无有效束或投影越界均不投穿空票。只有光束应穿过此处并实际打到更远处才支持自由空间。至少三次同位置命中且没有穿空，同时通过实时门才进入静态候选。未知点暂不写入。
- 局部点簇和经过平面重投影验证的灰度块共用 `surface_id`。失配纹理单独隔离，不用一次外观变化删除墙面。集中写入已有 `UnifiedReversibleMap`，没有新增持久地图。因果掩码只否决中心点，邻帧的被拒点仍可能提供几何支持。
- 本窗口主要防止新增污染。撤销已入图表面仍依靠原实时过滤器提供的合格负射线。归档重占的单测使用人工注入负射线，不能当作真实旧残影清除率。

## 合成实验，已知逐点真值

[几何对照](GEOMETRY.md)使用 11 个场景、3 个种子，每次从空历史起步，10 Hz、21 帧，共同评分每次的 15 个中心帧。前景为宽 0.54 米的移动平板。误纳指前景被放进静态候选的比例。未知既不算误纳，也不算检出。下表的交集为线上采用的规则，基线是独立调用的因果体素过滤器。

| 条件 | 因果误纳 | 交集误纳 | 交集动态召回 | 背景保留 |
|---|---:|---:|---:|---:|
| 传感器静止，前景横穿 | 62.56% | 7.15% | 77.57% | 94.88% |
| 传感器运动，前景横穿 1.6 m/s | 57.76% | 7.07% | 77.19% | 94.98% |
| 前景距后墙 30 厘米 | 100% | 0% | 75.74% | 100% |
| 首帧已有前景 | 93.57% | 11.43% | 61.58% | 94.97% |
| 慢移 0.5 m/s | 100% | 78.76% | 0.04% | 96.40% |
| 全窗停留的可移动前景 | 100% | 100% | 0% | 96.48% |

贴墙场景有 2,805 个前景点处于未知状态。零误纳不等于全部检出。移动传感器横穿组中 251,055 个背景点里有 9 个误判为动态，12,599 个未知。

### 多等几帧是否值得

[跨度对照](SPAN.md)固定七次观测，仅改变采样间隔。为保证同一批输入，三组只比较每个种子共同可见的第 10–12 帧，分母与上表不同。

| 间隔 | 等待 | 慢移误纳 | 慢移召回 | 慢移组背景保留 | 快速横穿时检出走廊纵向弱约束 |
|---|---:|---:|---:|---:|---:|
| 100 毫秒 | 0.3 秒 | 79.28% | 0.04% | 96.15% | 0/3 |
| 200 毫秒 | 0.6 秒 | 36.24% | 5.56% | 95.57% | 3/3 |
| 300 毫秒 | 0.9 秒 | 17.87% | 44.40% | 95.19% | 3/3 |

走廊弱向检验使用模拟器法向和 4 厘米假定误匹配残差，每个种子只测第 11 帧。空走廊判退化、真实门框判良态符合预期。三种间隔在慢移组均误判良态。另一种要求窗口首尾都命中的对照也恢复了快速横穿时的弱向，但全序列背景保留从 94.98% 降到 83.93%。这两种策略均未接入在线估计。

## Dynamic01，冻结点云对照

从基线前端导出 1,748 帧 `/cloud_registered_full`，全部有同戳激光里程计。统一按 0.10 米体素求质心，以同一个世界系输入比较四种筛选策略。共 1,742 个中心帧、16,453,563 点。未来 1.50–1.70 秒的同一 0.15 米体素是否再次出现回波只用于评分。详情及完整混淆表见[几何对照](GEOMETRY.md)。

- 因果组隔离 8,250 点，交集隔离 72,675 点，另有 439,672 个未知。隔离点增多不能推断真实召回率。
- 静态重现率从 62.81% 升到 63.91%，但实际再次观测到的静态候选由 10,260,809 降至 10,120,234。被新增拦截的候选中约 28.10% 仍有重现，存在误删或暂缓写入的代价。
- 独立的[纹理运动对照](PATCHES.md)在合成等深切向移动和静态纹理上分别判对 32/32。在实包 123,508 个锚中只有 2.55% 得到明确纹理判定。深度支持、纹理异常的 383 次观测中，215 次在窗外仍有深度支持。此试验搜索局部像移，与在线平面重投影的取样和阈值不同。

## Dynamic01，两次完整前端回放

两个版本分别编译并在独立 ROS 域以 0.8 倍速回放同一段约 175 秒的 MCAP。传感器输入为 1,752 帧激光、1,751 帧 RGB、35,032 条 IMU。`frontend.yaml` 关闭外部后端快照和共享内存先验。使用 Dynamic02 独立标定与 Dynamic01 真值，仅在评分阶段评价 `/post_vio_odometry`。

| 检查 | 5e841c5 | 七帧入图 |
|---|---:|---:|
| 激光里程计 / 导航点云 | 1,748 / 1,748 | 1,748 / 1,748 |
| 在线视觉后验匹配真值 | 1,747 / 1,747 | 1,747 / 1,747 |
| 严格协议、SE(3) 对齐后 3D ATE RMSE | 143.544 毫米 | 143.544 毫米 |
| 原前端判退化 | 0 / 1,748 | 0 / 1,748 |
| 末次生命周期统计中已验证表面 | 2,152 | 2,169 |

两份在线 TUM 文件逐字节一致。此处没有后端最终轨迹，也没有真实退化段的改善证据。实验臂同时引入静止时间触发、纹理留存和占据去重，表面数量变化无法单独归因于动态过滤。

- 1,747 次同戳相机配对形成 1,741 个完整中心帧。最后一个激光帧没有同戳视觉后验，故比冻结激光对照少交付一帧。两路中心点云逐戳完整。前端下采样和创新门与离线质心对照不同，不能直接相减。
- 对 16,741,179 次点观测，16,219,253 次通过候选门，73,921 次疑似动态，448,005 次未知。只有 313 个几何关键帧进入提交，累计 190,262 个纹理尝试中有 4,175 个通过。贴图成功数按历次提交累计。
- 实录 1,611 次全量快照，含仅负射线触发的更新。首个非空快照比首个中心帧的采集时刻晚 1.499 秒。末次从已验证表面中排除待分裂项后显示 2,108 个质心，539 个带纹理，覆盖 25.57%。每面保留 0/1/2/3/4 个纹理块的表面数分别为 1,569/110/66/46/317。
- 固定三帧的传感器时延中位数为 299.83 毫秒，P95 为 303.29 毫秒。队列推进和地图提交计时合计 30.824 秒，按 1,747 次入队平均 17.64 毫秒，不含图像准备和话题发布。0.8 倍回放尚不能证明满速实时性。

## 三个前端分支的同输入对照

2026-12-14，从共同提交 `72d2a73` 分出三条本地实验分支。均以 Dynamic01 原始传感器 MCAP 为输入，独立 Dynamic02 标定只供评分。当前轨迹共有 1,747 个相同采集时刻，指标为全程 SE(3) 对齐后的 3D ATE RMSE 和 1 米相对位移 RMSE，单位毫米。B、C 实际改变原前端的更新，D 额外输出窗口解，未回写原配准或控制。

| 方案 | 报告所在提交 | ATE | 1 米 RPE | 有何变化 |
|---|---|---:|---:|---|
| A 仅在统一图提交时验证 | `82c4bd5` | 143.544 | 68.883 | 后验轨迹与父版逐字节相同 |
| B 仅反馈几何 | `28f11fd` | 143.595 | 69.078 | 仅使用历史已验证面降权 |
| B 几何与纹理 | `28f11fd` | 143.425 | 68.855 | 增加同一纹理表面的视觉配额，ATE P95 升 0.533 毫米 |
| C 双遍重放 | `388e88e` | 143.485 | 68.939 | 用首遍标签在激光更新前剔除 71,194 个点，依赖未来三帧 |
| D 同一窗口全保留 | `abb3d13` | 143.057662 | 68.5093 | 原后验作线性化点，窗口使用自己的起点先验与惯性约束 |
| D 撤销几何与近邻图块 | `abb3d13` | 143.057010 | 68.5089 | 只撤销已到达的历史标签，当前解随动 |

D 的两行源自同一次采集，用两行之差检验撤销。独立回放间原后验本身也有变化，不能依约千分之一毫米的差别排名。D 可单独交付约 300 毫秒前的中心解，在同戳 1,741 个中心时刻，撤销使其 ATE 从 142.707402 升到 142.720021 毫米。40,816 个有效撤销仅占正权重点面行的 0.254%。固定关联下，增量重算耗时中位数 7.976 微秒，重建中心帧 68.708 微秒，重建整个窗口 452.450 微秒。三项均不包括建立匹配、图块查找和可见性判断。

**决策**　保留原滤波传播及统一图。短窗口撤销算得足够快，但暂不把实验状态接进里程计或控制。此包原始前端未报退化，合成退化走廊在已知错误标签下可回到无污染结果。若无静态纵向观测，初速度误差仍在。优先验证真实弱方向上的纹理贡献和慢移漏判。三条实验均建议用户核准后归档，未合并、未推送。

查阅各分支独立报告与复现入口可使用以下只读命令。

```bash
git show 28f11fd:experiments/static-map-feedback/REPORT.md
git show 388e88e:experiments/filtered-livo-replay/REPORT.md
git show abb3d13:experiments/retractable-lag-smoothing/REPORT.md
git show abb3d13:docs/architecture/09-retractable-lag.md
```

## 看正确的图层

[专用 RViz 配置](verified.rviz)默认只显示 `/dynanav/slam/verified_surfaces`，固定系为 `camera_init`，衰减为零，每次接收整张图，强度表示留存纹理数。它显示稀疏表面质心，不等于彩色稠密重建。需要逐帧检查时勾选 `confirmed_cloud` 和 `window_dynamic`。两者使用中心帧采集时间，表面快照使用提交时的激光帧时间。原 `/cloud_registered` 的历史叠加和 `/cloud_effected` 匹配点不能作为已验证地图的残影指标。

```bash
source .env.local
source /opt/ros/jazzy/setup.bash
runs="$PROJECT_DATA_ROOT/embodied-navigation/runs/temporal-visibility"
# 在两个终端使用同一个空闲 ROS 域，先启动 RViz。
ROS_DOMAIN_ID=174 rviz2 -d experiments/temporal-visibility/verified.rviz
ROS_DOMAIN_ID=174 ros2 bag play "$runs/livo-paired/window_capture/output" \
  --topics /dynanav/slam/verified_surfaces /dynanav/slam/confirmed_cloud /dynanav/slam/window_dynamic
```

## 复现

仓库根执行。依赖 Linux、ROS 2 Jazzy、MCAP、PCL、Eigen3、OpenCV、colcon、`demo_nodes_cpp` 及本项目既有驱动依赖。先确认数据卷和容量。若只跑合成，按 [GEOMETRY.md](GEOMETRY.md)、[SPAN.md](SPAN.md) 和 [PATCHES.md](PATCHES.md) 的独立入口执行。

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
exp=experiments/temporal-visibility
mkdir -p "$root/runs/temporal-visibility"
run=$(mktemp -d "$root/runs/temporal-visibility/paired-XXXXXX")
export ROS_LOG_DIR="$run/roslog" TMPDIR="$run" PYTHONPATH="$PWD/src:$PYTHONPATH"
# 两个域应与已有回放及在线系统隔离。
for arm in baseline window; do
  out="$run/$arm"
  mkdir "$out"
  sha=5e841c5
  domain=173
  args=(--export-scans)
  if [[ $arm == window ]]; then
    sha=d81e033
    domain=174
    args=(--require-window)
  fi
  git archive "$sha" src | tar -x -C "$out"
  MAKEFLAGS=-j5 colcon --log-base "$out/log" build \
    --base-paths "$out/src/embodied_navigation/localization_mapping/live_frontend" \
    --build-base "$out/build" --install-base "$out/install" --executor sequential \
    --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
  bash "$exp/replay.sh" "$out/install" "$data/sensors_livo_10hz_mcap" "$out/capture" "$domain" 0.8
  python3 -B scripts/eval_visibility_replay.py --capture "$out/capture" --output "$out" \
    --truth "$data/gt.tum" --calibration "$calib" "${args[@]}"
done
bash "$exp/benchmark.sh" "$run/baseline/scans.bin"
bash "$exp/span.sh"
python3 -B scripts/eval_temporal_patches.py --capture "$run/baseline/capture" \
  --images "$data/sensors_livo_10hz_mcap" --output "$run/patches"
```

本次存档根为 `$PROJECT_DATA_ROOT/embodied-navigation/runs/temporal-visibility/`。`livo-paired/manifest.json` 列出输入哈希、外参、差分、两次回放和评分。首次运行的两个采集目录分别为 `livo-paired/capture/` 与 `livo-paired/window_capture/`。`livo-paired/unified.png` 和 `render.py` 是末次表面分布、纹理覆盖与逐帧隔离点数的图和生成程序。几何、跨度、纹理的复跑收据分别在 `geometry-20261214T035829Z-CYBP3M`、`span-20261214T035829Z-2f0m0S`、`patches-d81e033`。保留原始输出，复现命令使用新目录。

## 工程验证

在两个独立 LF 克隆上用 Python 3.12.3 执行以下命令。首轮实验组单测进程收到终止信号退出 143，改用另一个全新克隆完整重跑。没有改动旧测试、跳过条件或超时。

```bash
PYTHONPATH=src python3 -B -m compileall -q src scripts tests
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/unit
PYTHONPATH=src python3 -B -m unittest discover -v -s tests/regression
```

| 检出 | 编译 | 单测通过 / 跳过 / 错误 | 回归通过 / 跳过 / 错误 |
|---|---|---|---|
| 5e841c5 | 通过 | 1,719 / 7 / 3 | 91 / 3 / 0 |
| d81e033 | 通过 | 1,729 / 7 / 3 | 91 / 3 / 0 |

两侧跳过和错误名单完全相同，详见数据卷 `livo-paired/tests.json`。系统环境缺少 `torch`，均在 `test_proprio_joint_ekf` 报三项导入错误。另用 Python 3.11.17、PyTorch 2.8.0+cu128 运行 `PYTHONPATH=src python -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'`，28 通过，1 项因缺冻结权重跳过。新增 10 项均通过，含独立编译运行的三个 C++ 测试程序。回归跳过的三项为缺 CPU USD 绑定的 `FloorSessionRepair`。

两次 colcon 构建各完成两个包，均有既存的 `boundary_timing.h` 忽略写入返回值警告。后续提交只涉及实验基准、配置和文档，独立复跑两组 C++ 基准。RViz 用原生配置解析器核对固定系、默认话题和零衰减。未验收 GUI 实际显示、Isaac 物理闭环、后端在线修订、设备满速负载及跨场景动态真值。
