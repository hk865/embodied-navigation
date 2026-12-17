# 几何提交时序

2026-12-17 · exp/livo-map-commit-order · 父提交 49a5af8 · [共同预登记](../livo-value-evidence/DESIGN.md)

**问题**　现有 LIO 后提交与视觉后提交可能得到不同地图。保持初图和匹配规则。

**计算**　pᵂ=TᵂᵢTⁱₗpᴸ，比较视觉增量对点和法向的影响。激光与视觉时刻须对齐，缺图回退只提交一次。

**消融**　原顺序、延后、临时几何供视觉查询再提交。分开固定轨迹重投影与改变下帧输入的闭环，记录失配帧、覆盖、延迟和轨迹。

## 实测结论

本轮仅建议保留延后提交作为待复验机制。Dynamic03 定位略好，激光和独立深度给出混合结果。Dynamic01 定位和两类测距误差均回退。Hilti 的可评分短段同时改善定位和留出激光预测，但只有一个控制点，不能推断全程精度。走廊未观察到逆行，延后提交的前向速度误差反而增加。**不推广为默认实现，建议归档，暂不转入 feat。**

### 实现和证据边界

- 共同入口为 FAST-LIVO2 串行 MCAP，CPU 0–3，ROS 2 Jazzy，域 163。原代码接入 [小型补丁](../../third_party/fast_livo2/patches/map-commit-order.patch) 和 [提交核](../../src/embodied_navigation/localization_mapping/_cpp/map_commit/commit_order.cpp)。初始 BuildVoxelMap、匹配、同对视觉收到的激光副本及激光时刻裁剪中心保持原样。初图生成独立于后续 UpdateVoxelMap 的一次性计数。
- early 为控制库。audit 是同一候选库的原顺序，仅在实际写入后另算反事实投影。late 在同对视觉处理结束后，用视觉更新得到的状态重新投影并按原公式传播写入协方差。未应用视觉时沿用激光投影。无配对时在下一激光或回放结束前回退，时间不同直接报错。preview 在 late 基础上按激光位姿复制本帧触及的根、更新临时八叉树、恢复面编号计数，让视觉射线先查临时根，结束后释放。仅在单线程依次驱动单实例时使用该实现。
- 在四套 45 秒和走廊 120 秒中，early 与 audit 的首发、视觉后、输入窗、视觉应用表、平面快照五份文件逐字节相同。late 与 preview 也逐字节相同。early 与 late 的两条轨迹均从第 3 条记录开始不同，实际八叉树快照不同。没有替换显示云。每个 45 秒臂有 447 条首发，候选库逐帧核验各 447 次正式提交。两个动态序列各有 446 对配对，结尾回退 1 帧。另两序列均有 447 对。激光和视觉配对严格比较内部时刻，外部核验按 ROS 原转换顺序还原 TUM 纳秒。
- 首发来自当前激光解，延后写入只能经后续关联影响以后的状态。本试验同时改变写入中心与协方差，未拆分两者，也没有重算本帧滤波或历史位姿。未运行完整未见序列、在线节点、回环和 Isaac Sim。

### 固定轨迹下，同批激光点的投影差

在与 early 等价的 audit 中，保持轨迹和实际写入不变，比较同对视觉前后位姿作用于同一批去畸变降采样点。令 Δp = p⁺ − p⁻。下表按点加权给出三维位移 RMS、已有非零匹配法向上 nᵀΔp 的 RMS 和 0.5 m 根键变化比例。法向取本帧迭代中最后一次有效关联，部分点可能已退出最终迭代。指标只衡量写入敏感性，不能证明哪份地图更准。

|前 45 秒|点数|有法向|三维 mm|法向 mm|跨根 %|
|---|---:|---:|---:|---:|---:|
|Dynamic01|4,242,269|4,084,479|12.32|5.60|2.65|
|Dynamic03|2,721,531|2,348,291|10.06|4.69|2.15|
|Corridor02|3,344,643|3,174,725|11.60|5.68|2.52|
|Hilti Exp18|1,021,921|829,877|12.10|3.40|1.66|

### 改变真实地图后的连续回放

下表每格为 early → late，同一发布流共同可插值时间戳，位置经无尺度 SE(3) 对齐。动态序列仅有位置参考，1 秒与 5 秒为对齐后误差向量之差的 RMS。Hilti 最后两列使用部分位姿参考的 SE(3) 相对位移误差。单位均为 mm。

|序列|发布|参考数|位置 RMSE|1 秒|5 秒|
|---|---|---:|---:|---:|---:|
|Dynamic01|首发|12,849|139.68 → 142.52|29.34 → 29.28|109.37 → 111.74|
|Dynamic01|视觉后|12,818|143.10 → 146.67|32.75 → 31.56|112.84 → 117.08|
|Dynamic03|首发|309|93.00 → 90.83|37.42 → 37.00|76.70 → 76.04|
|Dynamic03|视觉后|308|94.40 → 92.02|38.36 → 37.80|77.98 → 77.06|
|Hilti Exp18|首发|400|829.08 → 212.29|189.77 → 38.36|712.81 → 129.65|
|Hilti Exp18|视觉后|400|829.39 → 212.44|189.83 → 38.42|713.90 → 129.97|

窗口内参考覆盖 100%，全参考分别有 52,134、2,594、789 点。Hilti 仅覆盖控制点 0，无距离对。其视觉后 1 秒和 5 秒相对角误差 1.840° → 0.914°、4.711° → 2.285°，视觉实际应用 437 → 445 帧。各臂未见超过 0.16 秒的发布间隔或 1 秒超过 5 m 的跳变。该健康检查无法排除连续漂移。

Corridor02 的首尾参考仅覆盖第一端。另按同条件从头连续运行 120 秒，各臂 1,196 条首发、1,195 条视觉后、1,194 次视觉应用，快照仍只取早段 14 帧。对留出图像 PnP 在 [50,117) 秒的 127 对有效帧核验，125 对参考速度大于 0.4 m/s，四臂两种发布均无估计低于 −0.15 m/s 的逆向冲突。首发投影位移 59.533 → 58.608 m，视觉后 59.536 → 58.615 m。视觉后速度绝对误差中位 0.0637 → 0.0819 m/s，P95 为 0.2693 → 0.2892 m/s。留出图像只能作为运动一致性旁证。

### 真实地图留出预测

公共评分读取每臂视觉处理后保存的实际叶面，每 30 个视觉过程一次，最多 14 帧。用该臂约一秒后的视觉后位姿查询视线。深度取光轴深度，Avia 整通道留出，Hilti 在原始激光中按索引留出。表内覆盖和 10 cm 内命中均以全部有效测距为分母。绝对误差中位只取 early、late、preview 共同可预测射线。结果包含位姿与地图的联合影响，不能直接用于断言动静分类准确率。

|序列 / 渠道|全体 / 共同|覆盖 %|命中 %|共同中位 mm|
|---|---:|---:|---:|---:|
|Dynamic01 深度|60,905 / 56,208|93.52 → 93.59|22.91 → 20.63|206.33 → 215.76|
|Dynamic01 Avia|18,341 / 16,904|93.22 → 93.82|7.86 → 7.69|284.15 → 301.08|
|Dynamic03 深度|27,879 / 20,326|74.94 → 75.06|34.15 → 34.06|114.79 → 116.32|
|Dynamic03 Avia|6,667 / 5,564|86.77 → 86.58|19.08 → 19.26|210.08 → 204.82|
|Corridor02 深度|48,434 / 44,805|94.52 → 94.21|31.28 → 33.08|180.97 → 173.87|
|Corridor02 Avia|13,815 / 12,080|89.52 → 89.76|6.95 → 6.42|497.86 → 482.92|
|Hilti 激光|24,961 / 16,901|70.72 → 76.12|34.92 → 41.33|93.42 → 75.41|

### 临时查询和计算成本

四套模板中 `vio.raycast_en` 均为 false，实际查询均为 0。另取 Dynamic01 前 12 秒，各臂同时打开射线。preview 构造 104,760 个临时根次，执行 65,362 次几何查询，命中临时根 **0 次**，与 late 仍同输出。查 [vio.cpp](../../third_party/fast_livo2/fast_livo2_core/src/vio.cpp#L428) 第 408、428–445、577–579 行，激光当前点先登记在 0.5 m 的 sub_feat_map 中，射线碰到该键即停止，正常同格临时根无法到达。另一处 updateReferencePatch 经 `git grep -n 'updateReferencePatch(' -- third_party/fast_livo2/fast_livo2_core` 只有声明和定义。该结果否定了在当前查询规则下为此路径复制临时树的价值，尚未衡量显式消费临时结构的价值。

同一配对 LIO 和 VIO 的计算耗时相加，列出 P50 / P95 毫秒。共同快照在计时后写出，候选库含诊断和第二次投影。一次运行受共享主机影响，不能视为硬实时上限。

|序列|early|audit|late|preview|late / preview 峰值 MiB|
|---|---:|---:|---:|---:|---:|
|Dynamic01|21.71 / 26.93|24.43 / 30.82|24.94 / 31.84|26.45 / 31.91|407 / 404|
|Dynamic03|21.75 / 25.87|24.32 / 28.48|25.86 / 30.40|42.58 / 52.24|822 / 903|
|Corridor02|19.90 / 27.53|21.49 / 29.32|21.17 / 29.18|24.02 / 31.33|427 / 438|
|Hilti Exp18|6.41 / 16.23|6.75 / 17.96|6.75 / 19.09|7.23 / 30.36|461 / 501|

下一步优先核验 Hilti 的首个分歧和后续视觉应用变化，将位姿重投影与写入协方差分开消融。若要使用暂存几何，应先指定可读取的消费者，检查独立留出残差，并防止同帧自匹配。跨根比例、射线数或视觉应用次数不能单独证明收益。

## 复现与留存

实现 3a2f640，评分修正 83dba3c。原批次在 `$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-map-commit-order/20261217-causal`。留存 16 个 45 秒回放、4 个 120 秒回放、3 个 12 秒探针，含计时、实际配置、首发与视觉后轨迹及有界近场叶面。未留全量地图。逐臂输入、窗口和覆盖见 receipt.json、scores/*.json 与 manifest.json。控制库补入只读快照后重编，本次实际源码清单是 base/frozen/control/with_snapshot.sha256，早期 sources.sha256 的 joint_replay.cpp 对应补快照之前。所有控制回放加载 snapshot.sha256 对应库。候选库源码见 base/frozen/candidate/sources.sha256。

在本分支仓库根执行。先核对卷、空间与隔离目录。以下代码按同一提交直接生成带快照控制库。当前默认使用 CPU 0–3，其他机器须重新核对核型和线程设置。

```bash
set -eo pipefail
e=experiments/livo-value-evidence
a=experiments/livo-map-commit-order
source "$e/env.sh"
findmnt -T "$data"
df -h "$data"
out=$(mktemp -d "$data/runs/livo-map-commit-order/replay.XXXXXXXX")
export TMPDIR="$out"
taskset -c 0-3 bash "$e/build.sh" "$out/base" 3
taskset -c 0-3 bash "$a/overlay.sh" "$out/base"
bash "$a/replay.sh" "$out" early audit late preview corridor
bash "$a/probe.sh" "$out"
mkdir "$out/scores"
V=$(git worktree list --porcelain | awk '/^worktree /{p=substr($0,10)} $2=="refs/heads/exp/livo-value-match-visual"{print p}')
test -n "$V"
D="$out/long/Corridor02"
PYTHONPATH="$V/src" python3 -B "$V/experiments/livo-value-match-visual/opposed.py" \
  "$data/runs/livo-temporal-ghost-geometry/20261216-corridor" "$out/scores/direction.json" \
  early="$D/early" audit="$D/audit" late="$D/late" preview="$D/preview"
PYTHONPATH=src python3 -B "$a/evaluate.py" "$data" "$out" matrix long probe
bash "$e/qa.sh" "$out/qa" 83dba3c
```

走廊运动核取视觉分支 9505090，校验见 opposed.sha256。地图评分由公共分支 exp/livo-value-evidence 的 experiments/livo-value-evidence/maps.py 统一执行，输入依赖该分支的 map_query.py、render_leaves.cpp，摘要见 map-code.sha256。原读数和逐文件输入摘要在 `runs/livo-value-evidence/20261217-causal/maps/commit/{序列}/{渠道}/{scores,inputs}.json`，评分结果摘要见 map-scores.sha256。重放到新目录时应将公共评分器的 commit 输入根指向本次新建的 out/matrix，保持三臂和留出源相同，输出使用新目录。

## 工程复核

Python 3.12.3 独立 LF 检出，3a2f640 和 83dba3c 均由公共 qa.sh 运行 compileall、unit、regression。编译通过，单测 1,468 项中 1,458 通过、7 跳过、3 项 test_proprio_joint_ekf 因缺 torch 报错。回归 60 项中 57 通过、3 跳过，无新增失败。逐项跳过和报错名单见 qa 与 qa-scoring 的 unit.log 和 regression.log。评分修正处理 Hilti 的秒与整纳秒往返舍入，未改变构建库。复核了公共地图评分的 7 组 × 3 臂 × 5 个输入文件哈希，105 项一致。报告提交只改文档。
