# 公共来源与等价性

2026-12-17 · exp/livo-value-evidence · 父提交 20019d7 · [共同预登记](../livo-value-evidence/DESIGN.md)

**问题**　用观测来源把原始束、降采样、点面行、视觉参考和地图写入关联。记录器不改变状态或资格。

**计算**　同一预测先验、输入及浮点环境下，比较每次更新前后 x、P、实际行、pv 写入及顺序的摘要。子集匹配不能冒充全量建图。

**消融**　记录关闭与仅记录，单一构建、同输入同核型，查原始来源、运行时、峰值内存。任何不可解释的轨迹、状态或写入差异先阻断下游。

## 核验与结论

本次用 Dynamic03 连续首 12 s 的串行 MCAP，CPU 0–3，ROS 2 Jazzy。控制库和记录库共用可执行文件、串行解码和视觉边界修复。观测关闭、摘要、详细三组输入均为 2386 IMU、120 激光、120 图像。117 次 LIO、116 次视觉过程、115 次视觉应用。两条轨迹、输入窗口、图像更新表三组逐字节一致。摘要和详细两档的激光行与状态协方差、视觉与地图输入摘要相同。完全关闭记录的库没有内部摘要，只能比对可观测输出。

|档位|LIO P95 ms|视觉 P95 ms|峰值 KiB|
|---|---:|---:|---:|
|关闭|15.018|7.080|395444|
|摘要|18.065|7.283|397904|
|详细|25.234|6.239|409172|

详细档还原 1,055,561 条原始束关联，739,045 个地图提交输入、620,275 个末轮点面行、757 个视觉建点来源、17,448 条候选。首次尝试漏了串行解码入口，已补齐后复跑。提交输入不保证冻结树接受。耗时仅单次观测，详细档限短窗。准入独立实验，禁止由此推断长期等价或精度收益。

来源契约与单测取自 65c6b57。串行驱动、构建、评分、视觉边界补丁参考 exp/livo-joint-frontend 本地工作树的实验实现，已收录本次实际使用版本。原始束链针对 OUST64 单相机串行回放，浮点暂存的编号受精确整数范围限制。系统 Python 初版 1805b10 独立 LF 检出 1468 条单测，3 项缺 torch、7 跳过，60 条回归 3 跳过，未新增断言失败。最终 QA 与具体跳过项以数据卷 qa-final 为准。

## 重放

在本实验检出根目录，选数据卷新目录。旧目录为 runs/livo-value-evidence/20261217-causal，最终记录库名为 record，首次 instrument 的结果不参与评分。新构建 instrument 直接含修正。

```bash
e=experiments/livo-value-evidence
source "$e/env.sh"
out="$data/runs/livo-value-evidence/new"
mkdir "$out"
export TMPDIR="$out"
bash "$e/build.sh" "$out/control" 4
bash "$e/instrument.sh" "$out/control" 4
bash "$e/replay.sh" "$out/control" "$out/control/frozen/control" "$out/off" Dynamic03 12 163 0-3
bash "$e/replay.sh" "$out/control" "$out/control/frozen/instrument" "$out/summary" Dynamic03 12 163 0-3
bash "$e/replay.sh" "$out/control" "$out/control/frozen/instrument" "$out/detail" Dynamic03 12 163 0-3 --extra "$e/detail.yaml"
python3 -B "$e/verify.py" "$out" > "$out/verify.json"
PYTHONPATH=src python3 -B "$e/score.py" Dynamic03 "$data/cache/slam_baselines/M3DGR_Dynamic03" "$out/pose.json" control="$out/off" summary="$out/summary" detail="$out/detail"
bash "$e/qa.sh" "$out/qa-final" HEAD
```

保留研究分支供审阅，不向主线推广。

## 后续评分补充

七分支分叉点固定在 49a5af8。后续只补交叉评分，不改变已验公共运行库。取 exp/livo-joint-frontend 工作树的 render_leaves.cpp、map_query.py 及 camera_poses，改用本支轨迹插值和收据核对。前端各支在视觉处理结束后每三十次、至多十四次读真实叶平面。map_query 按本臂视觉后位姿渲染约一秒后的独立深度及激光，地图和轨迹误差共同起作用。每组按相同目标时刻与射线核验。有效观测作命中与覆盖分母，中位和尾误差另按共同可见。估计的过近层恢复、原正确区域失覆盖只是代理。首次三分支分数见 maps，最终四分支另写 maps-final 并校验代码哈希。

```bash
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
out="$data/runs/livo-value-evidence/20261217-causal"
g++ -std=c++17 -O3 -fPIC -shared src/embodied_navigation/localization_mapping/_cpp/livo_experiment/render_leaves.cpp -o "$out/render.so"
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 -B experiments/livo-value-evidence/maps.py "$data" "$out"
```

需先完成四条真实前端分支的 45 秒矩阵，固定目录直接对应原台账，缺失组会提示等待。完整组应有 28 张 scores.json。跨组核组与初值细节不同，各组只对自己的原臂算差。
