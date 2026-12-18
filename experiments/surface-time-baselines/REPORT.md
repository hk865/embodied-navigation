# 历史跨度对穿空和纹理复核的影响

2026-12-16，`exp/surface-time-baselines`，父提交 `7e4bc58`，与本地 `main` 共同祖先 `20019d7`。本轮为工作树差异，首轮及补测收据分别位于数据卷 `runs/surface-time-baselines/20261216-cgqhEo/manifest.json` 和 `runs/surface-time-baselines/sensitivity-stratified-11/manifest.json`。

**结论**　时间跨度应随观测方向和可见性选择。把三份历史参考从近邻改到约 5 秒前，0.1 m/s 远墙切向板的运动召回由 0% 升到 22.72%，贴墙仅 5.14%。沿视线靠近可达 58.12%，远离始终 0%。历史前景会挡住当前更远的落点。不同方向需要分别复查旧位置腾空和新位置占用。直接把三份参考拉到 5 秒，真实户外静态候选比例从 57.88% 降至 27.73%（随机相位五种子均值）。暂不接入前端，保留独立算子与对照供审阅，建议审核后归档。

## 算法与计数

- [历史查询](../../src/embodied_navigation/localization_mapping/unified_map_core/src/temporal_visibility.cpp)复用原七帧算子的球面方向索引、距离门与遮挡优先级，增加 `CausalVisibility`。当前帧先查过去，再入历史，一条对照扫描最多一票。按传感器戳寻找最近锚，允许 45 ms 误差；跨流、间隔超过 0.5 s 或标定换代清历史。无回波或时戳不符记缺测。当前和历史均假设测距标准差 0.02 m，基础距离门 0.105 m，穿空还需越过横向偏差的两倍裕量。
- 每点固定三次比较。近邻取过去 0.1、0.2、0.3 s；0.5、1、2、5 秒各臂分别查询标注时长及再往前 0.1、0.2 s。混合取 0.1、1、5 s。至少两票穿空判动态，至少两票命中且无穿空才准入静态候选，其他情况记未知。三个参照共享当前测量，票数不代表独立概率。只做点级分流，没有实例扩展、实际 ICP 行录制或撤销。
- [纹理复核](../../src/embodied_navigation/localization_mapping/unified_map_core/src/temporal_texture.cpp)复用已有平面反投影、灰度插值与 7×7 归一化互相关。共视成立后查询过去视图，ZNCC 小于 0.80 记不相容，低对比度、时序不符和越界记缺测。至少两份不相容只标记光度异常，不修改激光结果。没有使用未来帧。
- [场景与回放](benchmark.cpp)及[纹理对照](texture.hpp)均使用种子 11–15，每组传感器静止或沿 x 轴移动 0.04 m/s，物体静止预热 6 s，随后 4 s 计分，10 Hz。各场景、各模态按相同数据分别比较六臂。按点或块汇总，配对单位为种子和场景。相邻采样有相关性，不作独立显著性检验。

## 合成激光

已知自身位姿，平板初始深度 3 m，宽 0.60 m、高 0.72 m。远墙深度 5 m，近墙 3.18 m。每帧按固定方向网格重新求交，方向相位随种子变化，径向高斯噪声标准差 0.01 m。近墙不安排穿墙的后退组。下表分母为每次真实可见的运动板点，含未知，单位均为百分比。末列为可见静态墙获准静态的比例。

| 过去参考 | 慢横移远墙 | 慢横移近墙 | 慢靠近远墙 | 慢远离远墙 | 快横移远墙 | 快横移近墙 | 静态墙保留 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 近邻 | 0 | 0 | 0 | 0 | 33.26 | 2.88 | 99.23 |
| 0.5 s | 0 | 0 | 0 | 0 | 94.03 | 9.36 | 98.42 |
| 1 s | 7.82 | 1.83 | 0 | 0 | 93.95 | 9.51 | 98.28 |
| 2 s | 14.99 | 3.47 | 56.66 | 0 | 94.03 | 9.30 | 98.16 |
| 5 s | 22.72 | 5.14 | 58.12 | 0 | 94.03 | 9.12 | 97.94 |
| 混合 | 5.83 | 0.92 | 0 | 0 | 93.95 | 6.06 | 99.36 |

- 每组慢横移 37,600 点。5 s 时，远墙误纳静态 77.03%、未知 0.25%；近墙误纳 90.66%、未知 4.19%。固定传感器与移动传感器的远墙召回分别为 24.14%、21.30%。5 秒跨度包含物体尚未运动的预热段，不能解释成连续运动五秒。等待本身没有产生跨视角。
- 单帧至少 10% 板点被检出才算一次起动提示，这个诊断门在第一轮后添加。5 s 臂在十条配对输入中，慢横移远墙、慢横移贴墙、慢靠近均 10/10 有提示，中位延迟分别为 1.15、2.55、1.8 s，对应位移约 11.5、25.5、18 cm；慢远离为 0/10。近邻在这四组均 0/10。此计时不等价于旧表面归档时间。
- 混合臂慢靠近的未知率 58.04%。短参考仍命中，长参考孤立穿空，固定两票门无法报动。慢远离在 5 s 臂有 70.87% 未知。必须分开统计未知与检出。
- 1.5 m/s 快横移远墙在 0.5 s 已有 94.03% 召回。远墙与贴墙表现差异提示近邻命中和穿空裕量会限制贴墙判别。可见静态墙每臂 5,220,592 点均无动态误报。平板静止时两种墙距均 100% 保留；另设 800 次被静止板遮挡的真实墙点探针，每臂 2,400 票均为遮挡、无误清票。未模拟实际动态人体姿态与细柱。

## 合成纹理

另设深度 4 m 的共视平面，横向以 0.1 m/s 移动，无可见边界。焦距 200 px，1 s 约移动 5 px，三个固定世界点共 1,200 个块探针。逐像素重采样并施加线性曝光变化和噪声。下表为光度不相容率，不等于运动召回。

| 材质 | 近邻 | 0.5 s | 1 s | 2 s | 5 s | 混合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 丰富纹理 | 7.33 | 92.50 | 93.50 | 93.33 | 92.58 | 92.50 |
| 5 px 周期纹理 | 97.83 | 97.83 | 41.92 | 52.25 | 73.50 | 38.67 |
| 无纹理 | 0 | 0 | 0 | 0 | 0 | 0 |

有纹理的静止对照均无异常，无纹理静止和移动均 100% 未知。周期纹理的位移接近整周期时会重新对齐。只验证解析几何下的光度一致性，尚未估计光流协方差或实包纹理真值，不能直接硬拒整面。

## 真实传感器派生流

读取 7e4bc58 的历史观测流，按帧内点和给定后验位姿投世界系，使用冻结的激光平移外参重构视线。逐帧使用历史全点，预热至少 5.2 s 后每帧等距选 128 个当前点。算法不读取旧动静标签、旧面号、旧准入或旧穿空射线。上游筛选、点顺序和本帧后验已冻结，不能消除相应选择偏差。以帧姿态近似发射原点，未使用逐束时戳。无独立运动真值，以下只统计静态候选 / 动态候选 / 未知占比（%）。原中点采样存在尾部偏差，分流结论优先看文末随机相位补测。

| 过去参考 | Dynamic01 | Dynamic03 |
| --- | ---: | ---: |
| 近邻 | 94.12 / 0.24 / 5.64 | 57.87 / 0.86 / 41.27 |
| 0.5 s | 90.15 / 0.43 / 9.42 | 52.48 / 1.66 / 45.87 |
| 1 s | 85.92 / 0.59 / 13.49 | 48.17 / 1.70 / 50.13 |
| 2 s | 79.28 / 0.68 / 20.04 | 40.94 / 1.68 / 57.38 |
| 5 s | 67.22 / 0.72 / 32.05 | 27.74 / 1.29 / 70.97 |
| 混合 | 87.78 / 0.42 / 11.79 | 45.47 / 0.94 / 53.58 |

Dynamic01 全量读取 1,747 帧、16,795,469 点，评分 1,694 帧、216,832 点；Dynamic03 全量读取 2,842 帧、23,883,879 点，评分 2,789 帧、356,992 点。包含遮挡的非缺测票比例从近邻的 96.51% / 84.07% 降到 5 s 的 74.94% / 66.38%。两包均没有重跑在线定位。5 s 的远墙慢横移误纳相对近邻降低 22.97%，但静态墙保留下降 1.29 个百分点，贴墙收益也未达到方案建议门限。没有足够证据转功能分支。

## 首轮复现与检查

在本工作树执行，构建依赖 C++17、CMake、Eigen3 和 Python 3。核对数据卷后新建独立结果目录。下述两份冻结配置的激光到 IMU 平移均为 (-0.011, -0.02329, 0.04412) m。

```bash
source .env.local
runs="$PROJECT_DATA_ROOT/embodied-navigation/runs"
mkdir -p "$runs/surface-time-baselines"
out=$(mktemp -d "$runs/surface-time-baselines/replicate-XXXXXX")
core=src/embodied_navigation/localization_mapping/unified_map_core
ex=experiments/surface-time-baselines
export TMPDIR="$out"
taskset -c 12-14 cmake -S "$core" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
taskset -c 12-14 cmake --build "$out/build" -j2
taskset -c 12-14 ctest --test-dir "$out/build" --output-on-failure
taskset -c 12-14 g++ -std=c++17 -O3 -Wall -Wextra -I"$core/include" -isystem /usr/include/eigen3 "$ex/benchmark.cpp" "$out/build/libunified_map_core.a" -o "$out/benchmark"
taskset -c 12-14 "$out/benchmark" > "$out/synthetic.csv"
taskset -c 12-14 "$out/benchmark" texture > "$out/texture.csv"
taskset -c 12-14 "$out/benchmark" "$runs/unified-surface-observation/m3dgr_d01/observations.umcobs" D01 -0.011 -0.02329 0.04412 > "$out/D01.csv"
taskset -c 12-14 "$out/benchmark" "$runs/m3dgr-dynamic03-outdoor-ablation/arm2_stage1_hook1/observations.umcobs" D03 -0.011 -0.02329 0.04412 > "$out/D03.csv"
taskset -c 12-14 python3 -B "$ex/summarize.py" "$out"
```

[汇总程序](summarize.py)校验六臂配对、逐行判定及票数守恒，输出按种子、传感器运动、场景分组的 `summary.csv`。激光合成与两包条件回放各重复一次，三份逐帧 CSV 均逐字节一致。初始核心 CTest 2/2，增加[因果验证用例](../../src/embodied_navigation/localization_mapping/unified_map_core/tests/test_causal_visibility.cpp)后 3/3。未启动 ROS 或 Isaac。

系统 Python 3.12.3 下执行 `PYTHONPATH=src taskset -c 12 python3 -B -m unittest discover -s tests/regression` 及同命令的 `tests/unit`。另跑架构守护 7 条全部通过。回归 94 条，91 通过，`FloorSessionRepair` 3 条缺 CPU USD 绑定跳过。历史核心首次基线编译开始时 CPU 绑定未生效，已在编译时修正；本轮实验运行均限制在 CPU 12–14 内。

系统 Python 单测 1,762 条，1,750 通过，7 条跳过（本体 FK、observer、observer_v2 的张量测试与冻结策略对照），`test_proprio_joint_ekf` 3 条缺 torch 导入错。另有 `test_occlusion_comparison_dda_causal_prefix_and_hole_unknown` 和 `test_dedup_roi_delta_and_speed` 两个 50 ms 性能断言首次失败，实测 71.31 和 65.68 ms；不改阈值，用 `PYTHONPATH=src:tests/unit taskset -c 12-14 python3 -B -m unittest -v` 加两条完整测试名独立复跑均通过（`retry.log`）。未在同机同负载复跑父提交全部 Python 测试，不能据此作零回归结论。

数据卷 `envs/vision-tools` 补跑 `PYTHONPATH=src taskset -c 12-14 "$PROJECT_DATA_ROOT/embodied-navigation/envs/vision-tools/bin/python" -B -m unittest discover -s tests/unit -p 'test_proprio_*.py' -v`，29 条 28 通过（含上述 3 条），仅 `test_frozen_policy_parity` 因未加载冻结权重跳过。

## 补测：点顺序与相位敏感性

[观测写入](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src/unified_observation_hook.cpp#L503)先追加上游静态列表，再追加动态列表。固定中点会跳过很短的尾部。首轮表格保留原始结果，实包分流优先参考下表。只改变当前点的采样，保持原六臂、帧、历史全点、外参和每帧 128 个点不变。

对每帧长度 N、样本数 n，取均匀随机整数 U ∈ [0,N)，选取 ⌊(iN+U)/n⌋，i 从 0 至 n−1。六臂共享一个相位，各帧重新抽取，同帧无重复，各索引的边际入样概率均为 n/N。每包分别从种子 11 至 15 初始化 `std::mt19937`。种子 0 为原中点，两包逐帧 CSV 均与首轮逐字节一致。种子 11 独立复跑两包的结果也逐字节一致。

固定中点在每帧最后 16 个索引中至少采到一个点的帧数为 D01 的 0/1,694、D03 的 1/2,789。五次随机相位累计为 1,794/8,470 和 3,647/13,945，分别为 21.18%、26.15%。末 16 个索引只用于检测尾部覆盖，不能代表实际动态点数。

| 过去参考 | D01 静态 / 动态 / 未知均值 % | D03 静态 / 动态 / 未知均值 % |
| --- | ---: | ---: |
| 近邻 | 94.012 / 0.233 / 5.755 | 57.882 / 0.841 / 41.277 |
| 0.5 s | 90.115 / 0.444 / 9.441 | 52.502 / 1.663 / 45.835 |
| 1 s | 85.818 / 0.601 / 13.581 | 48.121 / 1.705 / 50.174 |
| 2 s | 79.219 / 0.707 / 20.074 | 40.843 / 1.647 / 57.510 |
| 5 s | 67.123 / 0.741 / 32.135 | 27.728 / 1.289 / 70.983 |
| 混合 | 87.663 / 0.456 / 11.881 | 45.392 / 0.921 / 53.686 |

两包十二组的三类比例中，相对原中点的最大绝对变化为 0.1261 个百分点。动态候选变化最大的是 D01 混合，0.4243% → 0.4560%，绝对增 0.0317 个百分点，相对约增 7.5%。动态候选在五个种子间最大极差为 0.0480 个百分点。延长跨度增加未知的趋势仍然成立。五次采样共享同一批传感器数据，不能视作五个独立序列。统计仍按帧等权，无法消除上游筛选和位姿选择偏差，未测动态召回或整机实时吞吐。

补测产物单列于数据卷 `runs/surface-time-baselines/sensitivity-stratified-11/`，见 `manifest.json`、`sensitivity.csv` 及种子子目录。首轮产物未改动。复用首轮核心静态库，以单线程低优先级在 CPU 12–13 串行执行。以下命令在上节构建和首轮回放后执行。

```bash
for seed in 11 12 13 14 15 0; do
  mkdir -p "$out/$seed"
  for name in D01 D03; do
    if [ "$name" = D01 ]; then
      input="$runs/unified-surface-observation/m3dgr_d01"
    else
      input="$runs/m3dgr-dynamic03-outdoor-ablation/arm2_stage1_hook1"
    fi
    taskset -c 12-13 nice -n 17 ionice -c 3 "$out/benchmark" "$input/observations.umcobs" "$name" \
      -0.011 -0.02329 0.04412 "$seed" > "$out/$seed/$name.csv" 2> "$out/$seed/$name.log"
    if [ "$seed" = 0 ]; then cmp "$out/$name.csv" "$out/$seed/$name.csv"; fi
  done
done
taskset -c 12-13 nice -n 17 ionice -c 3 python3 -B "$ex/summarize.py" "$out" --phase
```
