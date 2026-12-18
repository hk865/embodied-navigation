# 复现联合前端与评分

适用于 `exp/livo-joint-frontend`，父提交 `20019d707d71c302b4b708176ac3b9dd4f2c2cdd`。实验差分独立于主线。先看[预登记](../../docs/design/livo-joint-frontend/方案.md)与[补充划分](../../docs/design/livo-joint-frontend/STRATA.md)。不覆盖现有回放目录。只在**副本的源树**应用补丁。

## 环境与输入

在已配置 ROS 2 Jazzy 的 Bash、仓库根执行。工具为系统 Python 3.12，NumPy、SciPy、PyYAML、OpenCV、rosbag2_py、colcon、Eigen、PCL、C++17 和项目依赖。原 ROS 1 包提取另需 rosbags。先从本地配置读取 PROJECT_DATA_ROOT，核对项目数据卷 AGENTS.md、挂载与可用空间。实验目录需自行取一个未使用的名字。数百次的全套回放需事先规划空间，以下可以只跑一个序列或几个臂。

```bash
set -eo pipefail
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$data"
df -h "$data"
exp=experiments/livo-joint-frontend
out="$data/runs/livo-joint-frontend/${RUN_ID:?选择新的运行目录名}"
pack="$data/runs/livo-replay-evidence/20261216-sensors"
cache="$data/cache/slam_baselines"
calib="$data/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json"
dep="$data/build_cache/native_validation_20261108T124116Z/project/install/ros"
dyn="$data/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
export CMAKE_PREFIX_PATH="$dep:$dyn:$CMAKE_PREFIX_PATH"
export AMENT_PREFIX_PATH="$dep:$dyn:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$dep/lib:$dyn/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$dep/lib/python3.12/site-packages:$dyn/lib/python3.12/site-packages:$PYTHONPATH"
bash "$exp/build.sh" "$out" 3
```

dep 提供 livox_ros_driver2 和 vikit，dyn 提供 dynanav_sensor_msgs，路径可替换为本机等价安装。启动时核对动态库，避免意外加载旧安装的 FAST-LIVO2。每个 frozen 子目录保留源码摘要与运行库。control 为仅回放入口，raw 添加真实树记录，bounds 再补视觉边界，main 是三因子试验库名，与 Git 主分支无关。extra 增加因子拆分，sweep 增加撤面，cache/reuse 用于数值和性能，likelihood/positive/activation/consistent/paired 用于事后机制核验。历史实验需另建以 reuse 停止的源码树。

| 序列 | 传感器目录 | 参数模板目录 |
|---|---|---|
| Dynamic01 | `$cache/M3DGR_Dynamic01` | `$data/runs/unified-map-live-frontend/m3dgr_d01/baseline_fast_livo2_livo` |
| Dynamic03 | `$cache/M3DGR_Dynamic03` | 上行 d01 换 d03 |
| Corridor02 | `$pack/M3DGR_Corridor02` | 同 Dynamic03 |
| Dynamic02 | `$pack/M3DGR_Dynamic02` | 同 Dynamic01 |
| Hilti_Exp18 | `$pack/Hilti_Exp18` | 传感器目录本身 |

建包、留出激光与控制点见 `exp/livo-replay-evidence` 分支的实验报告及该批 manifest.json。各序列输入同一 MCAP，原相机内参和雷达、相机、惯性外参从表内模板复制冻结。同一算法的多个序列可使用同一组名。分组命名和算法配置分开。历史回放中分配到不同核心的首批组按 receipt.json 归类，重做可直接使用下列后缀。发布订阅时每个并行进程分配独占域。先检查机器同核 CPU 编号，示例仅适用本次电脑的拓扑。

```bash
seq=Dynamic01
sensors="$cache/M3DGR_$seq"
bag="$sensors/sensors_livo_10hz_mcap"
template="$data/runs/unified-map-live-frontend/m3dgr_d01/baseline_fast_livo2_livo"
for item in P:0-3:160 E:8,13-15:161; do
    IFS=: read -r cpu cpus domain <<< "$item"
    bash "$exp/batch.sh" "$out" "$out" "$seq" "$bag" "$template" "$cpus" "$domain" \
        "matrix-$cpu:main:matrix" "ref-$cpu:control:ref" "orig-$cpu:raw:00O" "guard-$cpu:bounds:00O" \
        "extra-$cpu:extra:14W" "sweep-$cpu:sweep:15W,06O"
done
bash "$exp/transport.sh" "$out" main "$bag" "$out/matrix-P/$seq/11W" 0-3 165 1 "ros-full/$seq/11W"
```

命令最后的分组格式是 `结果目录:运行库:臂的逗号列表或matrix:可选配置文件`。单臂改为 `matrix-P:main:00O`。原始接收匹配和串行窗口由 ros_replay.py 检查，额外地图按 inventory.py 核对。输入固定后切换部署核心仍可改变分块。实验仅通过 YAML 设置参数，批处理内沿用既有日志、通信和线程配置。

## 主表和辅助评分

评分读只读的原传感器副本。每段 M3DGR 在原对齐深度流隔 15 帧提取，已有 `depth/<序列>.npz` 经摘要检查后可以复用。Hilti 跳过深度提取。对已封存运行复评请先复制评分所需的输入，勿把脚本输出写回旧汇总。原参考标定只用于 Dynamic01 的附加相对运动。

```bash
mkdir -p "$out/depth" "$out/scores"
python3 -B "$exp/depth.py" "$ROS1_BAG" "$out/depth/$seq.npz"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:"$PYTHONPATH"
python3 -B "$exp/rollup.py" "$out" "$cache" "$pack" "$seq" --table "$out/scores/combined.csv"
python3 -B "$exp/effects.py" "$out" "$cache" "$pack" "$seq"
python3 -B "$exp/validate.py" "$out" "$cache" "$pack" "$calib" "$out/scores/validation" "$out/scores/delay-1"
python3 -B "$exp/inventory.py" "$out" "$out/scores/inventory.csv" --hash-maps
```

只做少数组时 rollup.py 加 `--partial --cpu P`，必须含同核 00O，不运行整矩阵 effects.py。完整实验在 rollup 和 effects 最后一次同时传入全部序列。输出 all.csv、effects.csv、weak.csv、directions.csv、divergence.csv、baseline.csv。清单的 complete 指消息处理完整，失跟需看 lost_s、位姿尾部和控制点。+3 秒用 rollup 的 `--gap 3` 或 variants 的同名选项。coverage 与 hit 的分母为所有有效目标射线，median 另查共同命中区。

附加对照只跑所需臂。以 D03 单次试配复用、Hilti 只在弱向缩编、图块同候选复核为例，分别按表设置参数并使组名和变体标签一致。

```bash
bash "$exp/batch.sh" "$out" "$out" "$seq" "$bag" "$template" "$cpus" "$domain" \
    "cost-once-reuse:reuse:11W:$exp/once-reuse.yaml"
python3 -B "$exp/variants.py" "$out" "$cache" "$pack" "$out/scores/timing" "$seq" "$cpu" 11W \
    "once-reuse=$out/cost-once-reuse/$seq/11W"
```

```bash
bash "$exp/batch.sh" "$out" "$out" Hilti_Exp18 "$bag" "$template" "$cpus" "$domain" \
    "activation-conditional-$cpu:activation:00W,00G:$exp/conditional.yaml" \
    "paired-trigger-$cpu:paired:00W:$exp/pairs-trigger.yaml"
```

M3DGR 图块记录组用 `paired-$cpu:paired:00W:$exp/pairs.yaml`。完成 P、E 后 `python3 -B "$exp/paired.py" "$out" "$out/scores/paired" "$seq"`，先核对首发和地图，再比留出预测。每组须与对应主臂或 Hilti 条件式组完全一致。完整算法参数可由各 folder 内的 frontend.yaml、receipt.json 的 config 和 library 追溯。

人区验证需要 `exp/livo-revisit-gate` 提供的人区脚本目录 people_module 和掩码目录 masks。Dynamic03 在下方命令额外传 `--aligned "$out/scores/recovery/aligned/$cpu/$seq"`。换参考时仅改 `--query 15W` 和结果名。动态掩码不传给前端。

```bash
python3 -B "$exp/recovery.py" "$masks/$seq.npz" "$people_module" "$out" "$out/scores/delay-1/$cpu/$seq" \
    "$out/scores/recovery/$seq-$cpu-00O.csv" --query 00O --arms 00O 01O 11W 00W 14W 15W 06O
```

## 联合与历史维护的同口径复评

在所有需要比较的运行组完成后执行。history 指另一工作树 exp/livo-ghost-frontend 的数据卷运行根。生成步骤只使用实际已完成的组，不把没有的通道、位姿或测距补成零。相对运动按[口径](../../docs/design/livo-joint-frontend/RELATIVE.md)复核。历史维护分支应先执行其 REPRODUCE 中的 audit.py。以不同批次复用脚本时，保持评分文件夹名及组名不变。

```bash
groups=("$out/scores/delay-1" "$out/scores"/{extras,consistency,timing}/delay-1)
groups+=("$history/scores"/{dev2-00O,dev2-00W,dev2-11W,line-00O,support-00O}/delay-1)
groups+=("$history/scores"/{reserve-00O,reserve-00W,reserve-11W,channels-11W,channels-00O}/delay-1)
python3 -B "$exp/validate.py" "$out" "$cache" "$pack" "$calib" "$out/scores/validation" "${groups[@]}"
python3 -B "$exp/comparison.py" "$out/scores" "$history/scores" "$out/scores/validation" "$out/comparison"
```

本地打开 comparison/index.html。独立生成的 catalog.csv 可直接复核各行的原始表格来源。validation/blocks.csv 含三种块长以及每块原始分母。某个组合缺少发布数据时请先查 inventory.csv 和对应 receipt.json，再判定是否可比。

## 全程矩阵的独立核验

生成各自的主表后执行。check_matrix 逐一核对 12 臂集合、核型、程序库、预算、主表指向的原始回放、输入摘要、真实窗口、两条轨迹、树和写图是否存在，重复与额外 isolation 组另检五文件字节一致。同核型只指本试验机 P 为编号 0–7，E 为 8–19，迁移到不同 CPU 须重新识别拓扑并修改对应编号。此处不使用辅助脚本 map_score 的旧文件复用。补充局部与脉冲复评时先在上文的 groups 里加下方三个目录。清单中 complete 是采集完整，serial_equivalent 为全长并复现窗口、双轨迹、写入、树及如有的历史事件。历史首轮冻结库名 ref 与 build.sh 新建的 control 都指仅接入回放的对照。

```bash
cd "$JOINT"
python3 -B "$exp/check_matrix.py" "$out" "$out/scores/verified-matrix.csv" \
    Dynamic01 Dynamic03 Corridor02 Hilti_Exp18 Dynamic02
python3 -B "$exp/inventory.py" "$out" "$out/scores/inventory-audited.csv" --hash-maps
groups+=("$history/scores"/{influence-11W,local-00O,local-11W}/delay-1)
python3 -B "$exp/validate.py" "$out" "$cache" "$pack" "$calib" "$out/scores/validation" "${groups[@]}"
```

## 仅用既有输出汇总补充验证

JOINT、history、motion 分别为联合工作树、历史在线和相邻运动运行根。前两个复核需要先完成各自的原生预测。相邻运动可省略，届时不传 --motion。交换运动只在三段开发集进行，输出目录须为空或尚未创建，使用已有结果时直接读取 effects.csv。

```bash
cd "$JOINT"
export PYTHONPATH="src:$PYTHONPATH"
python3 -B "$exp/local_motion.py" "$out" "$pack" "$history" "$out/scores/local-motion" Dynamic01 Dynamic03 Corridor02
python3 -B "$exp/validate.py" "$out" "$cache" "$pack" "$calib" "$out/scores/validation/motion" "$motion/scores/delay-1"
python3 -B "$exp/comparison.py" "$out/scores" "$history/scores" "$out/scores/validation" "$out/comparison" --motion "$motion"
```

## 冻结与交付的格式差异

为通过 Git 严格空白检查，交付时删除 metrics.py 最后一空行，缩短 serial-replay.patch 和 reuse-associations.patch 最后一段的空白上下文各一行，并同步上下文行数。两套依次应用后，实际核心目录逐文件相同，paired 的 49 项源摘要一致，Python 语法树相同。复核早期冻结摘要时，这三个文件优先从原运行根 qa/exports/livo-joint-frontend/format/original 按原相对路径读取。该目录旁的 original.sha256、delivery.sha256 给出对应关系。未更改早期预登记或结果。
