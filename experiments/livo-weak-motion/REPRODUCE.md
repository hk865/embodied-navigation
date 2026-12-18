# 相邻位移约束的复现实验

适用于本地独立工作树 `exp/livo-weak-motion`。先读[预登记和追加假设](../../docs/design/livo-weak-motion/弱方向相邻位移.md)及[报告](REPORT.md)。三棵工作树的 Git 起点均为 `20019d707d71c302b4b708176ac3b9dd4f2c2cdd`，每棵树都有未提交差分。功能依赖实验快照，单独检出共同祖先无法复现。

## 输入与安装

在本工作树根目录，以 Bash 和系统 Python 3.12 执行。依赖 ROS 2 Jazzy、colcon、CMake、G++ C++17、OpenCV、Eigen、PCL、NumPy、SciPy、Matplotlib、PyYAML、Noto Sans CJK JP。数据卷的已构建前缀提供 livox_ros_driver2、vikit 和 dynanav_sensor_msgs。先加载 [environment.sh](environment.sh) 再启用严格模式。设置 `JOINT`、`GHOST` 为 `exp/livo-joint-frontend`、`exp/livo-ghost-frontend` 的本地检出根。另取一个未使用的 `RUN_ID`，不要复用下列原始记录路径。只在数据卷生成运行产物。执行前核对本机核型、可用域和容量。本次总额度 7.5 GB，数据卷还需给并行任务留余量。

```bash
a=experiments/livo-weak-motion
source "$a/environment.sh"
set -eo pipefail
findmnt -T "$data"
df -h "$data"
cat "$data/AGENTS.md"
runs="$data/runs"
origin="$runs/livo-weak-motion/20261216-bearing"
channel="$runs/livo-ghost-frontend/20261216-causal/channel"
root="$runs/livo-weak-motion/${RUN_ID:?选用未使用的运行名}"
joint=$(realpath "${JOINT:?联合前端工作树}")
ghost=$(realpath "${GHOST:?历史维护工作树}")
(cd "$channel/sources" && sha256sum --quiet -c "$channel/frozen/channels/sources.sha256")
mkdir "$root"
mkdir "$root"/{qa,protocol,tmp}
cp docs/design/livo-weak-motion/弱方向相邻位移.md "$root/protocol/registered.md"
```

原始预登记各个时间点的文本在 `$origin/protocol/{registered,scope,direct,second}.md`。原始 `manifest.json` 中两份源 bag 路径相对 `$PROJECT_DATA_ROOT`，其余输入相对项目数据根，记录版本、实测文件摘要与最终 Git 差分。若功能工作树已变，在相同父提交的独立检出上按相对路径恢复 `$origin/archive/{worktree,joint,ghost}/`，分别对应本树、联合树、历史树。运行前核对冻结摘要，另行设置各检出的本地配置，不覆盖现有检出。

- Corridor02 从 `runs/livo-replay-evidence/20261216-sensors/M3DGR_Corridor02/sensors_livo_10hz_mcap` 读取。Dynamic01 从 `cache/slam_baselines/M3DGR_Dynamic01/sensors_livo_10hz_mcap` 读取。配置模板来自 `runs/unified-map-live-frontend/m3dgr_d03/baseline_fast_livo2_livo` 和相同层级的 d01。启动器按组冻结外参、内参、传输与算法参数。
- 只在估计完成后读取独立运动核验 `runs/livo-temporal-ghost-geometry/20261216-corridor`、Corridor02 标板 `endpoint.json`、Dynamic01 原参考 `gt.tum`、两个序列的 `avia.npz`、`runs/livo-joint-frontend/20261216-closed-loop/depth` 中对应的深度及同批 `render.so`。预留线路不进入本组读数、筛选或评分。
- 原 00G 来自联合批次的 `cross-P` 与 `matrix`，11W 加历史维护与 11W 正常组来自历史批次 `channels-{full,watch}-{P,E}`，动态对照来自历史批次 `dev2-temporal-{P,E}`。比较时按回执中的实际核型取组。

## 编译和单测

```bash
taskset -c 4-7 bash "$a/check.sh" "$root" 2>&1 | tee "$root/qa/check.log"
for unit in test_livo_motion_metrics test_architecture_guards; do
    PYTHONPATH=src taskset -c 4-7 python3 -B -m unittest discover -s tests/unit \
        -p "$unit.py" -v 2>&1 | tee "$root/qa/$unit.log"
done
taskset -c 4-7 bash "$a/build.sh" "$channel" "$root/bundle" 4 velocity
taskset -c 4-7 bash "$a/build.sh" "$channel" "$root/coupled" 4 coupled
taskset -c 4-7 bash "$a/check_step.sh" "$root/coupled" 2>&1 | tee "$root/qa/step-final.log"
for lib in bundle coupled; do
    (cd "$root/$lib/sources" && sha256sum --quiet -c "$root/$lib/frozen/adjacent/sources.sha256")
    cmp "$origin/$lib/frozen/adjacent/sources.sha256" "$root/$lib/frozen/adjacent/sources.sha256"
done
```

[build.sh](build.sh) 每次校验并复制父快照，注入[本组 C++ 源](../../src/embodied_navigation/localization_mapping/_cpp/livo_weak_motion/)，只对新副本应用 [弱向更新补丁](../../third_party/fast_livo2/patches/weak-motion.patch)。第二套另加 [位置速度联合补丁](../../third_party/fast_livo2/patches/adjacent-step.patch)。首批冻结补丁与交付文本的两行空白上下文不同，实际展开的源码 SHA 表一致。编译路径、库版本可能改变二进制摘要，回执仍须与本次每套冻结库相符。

## 回放和逐帧审计

下列命令顺序执行即可。首次运行在两个终端各取一个核型并发，同一核型内部严格串行。先跑只观察，核对无干预输出，再跑其余组。P 核绑 4–7、ROS 域 193，E 核绑 8 和 13–15、域 194，每组四线程。ROS 参数服务只读当前运行目录的配置。估计器依次消费原三通道消息，此处没有实时发布订阅压力测试。

```bash
for cpu in P E; do
    bash "$a/replay.sh" "$root" "$joint" "$ghost" "$cpu" observe:full observe:grid compare:grid
    PYTHONPATH="$joint/src:$PYTHONPATH" taskset -c 4-7 python3 -B "$a/audit.py" \
        "$root" "$ghost" "$root/qa/control-$cpu" observe-{full,grid}-"$cpu" "compare-grid-$cpu"
    bash "$a/replay.sh" "$root" "$joint" "$ghost" "$cpu" \
        conflict:full conflict:grid conflict:watch continuous:grid continuous:full \
        conflict:dynamic continuous:watch direct:grid opposed:grid direct:full opposed:full \
        direct:watch opposed:watch
done
export PYTHONPATH="$joint/src:$PYTHONPATH"
taskset -c 4-7 python3 -B "$a/audit.py" "$root" "$ghost" "$root/qa/all" \
    observe-{full,grid}-{P,E} {conflict,continuous,direct,opposed}-{full,grid,watch}-{P,E} \
    conflict-dynamic-{P,E} compare-grid-{P,E}
```

全量 32 次。组名由策略、母臂、核型构成。前两项 `observe` 及走廊 `conflict` 全量记录逐点写入。其余 `map_stride=10` 仅抽取记录流，完整地图、平面快照和首发保留。`compare` 选第二套库的 `observe`。验证 `qa/all/equivalence.json` 中关干预组的首发、实际平面、按步长重放的更新散列以及非耗时决策相同。若关干预出现不一致，须暂停归因，核对库、核型、参数、窗口和输入。主结果 `qa/all/motion.csv` 包含相邻估计、逐次真实修正误差、最早时序变化和两段方向判据。

## 留出评测与封存

```bash
for cpu in P E; do
    bash "$a/score.sh" "$root" "$joint" "$cpu" conflict:dynamic
    bash "$a/score.sh" "$root" "$joint" "$cpu" {conflict,continuous,direct,opposed}:{full,grid,watch}
done
taskset -c 4-7 python3 -B "$a/pairs.py" "$root" "$root/scores/pairs.csv"
taskset -c 4-7 python3 -B "$joint/experiments/livo-joint-frontend/inventory.py" \
    "$root" "$root/scores/inventory.csv" --hash-maps
MPLCONFIGDIR="$root/tmp/matplotlib" taskset -c 4-7 python3 -B "$a/figure.py" "$root"
PYTHONPATH=src taskset -c 4-7 python3 -B "$a/freeze.py" "$root" "$joint" "$ghost"
du -sb "$root"
df -h "$data"
```

评分沿用两核各自的 00O 参考、逐帧快照与后续约 1 秒的真实留出传感器。视角、射线编号、真值、时间戳须配对，覆盖和 10 厘米命中使用全分母，共同预测区另算中位误差。报告的两段地图按快照时刻切分。全程还给出逐一移除不重叠 10 秒分块的覆盖率与命中率变化范围，尾块按实际长度。轨迹评测按同一传感器时间基准的窗口起点切分。动态真值与外参只支撑开发配对，不以该次重放声称独立泛化。封存时额外统计已有 dev2-temporal 组的原始激光谱，只读 Dynamic01、Dynamic03、Corridor02、Hilti_Exp18 各自的 laser.csv，不回放其他序列。图表保留于数据卷 `figures/`，实跑证据和分支快照不写进仓库。
