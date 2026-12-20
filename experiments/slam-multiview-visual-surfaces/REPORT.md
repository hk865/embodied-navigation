# Wave 2B 多视角视觉运动基准与首轮离线消融

2026-12-19 至 20 日，本地 `exp/slam-multiview-visual-surfaces` 与本地 `main` 的共同祖先为 `20019d7`。下文记录首轮实验。原始代码可从本地附注标签 `archive/20261220-multiview-visual-baseline`（`27d4eb3`，父提交 `e7cadb7`）直接复现，也可用 `e7cadb7` 加原数据卷的 `changes.patch` 恢复。

首轮补丁已变基到 `feat/slam-midterm-dynamic-track @ b8bc3c8`，对应提交为 `ffd9d12`。[冻结入口](baseline.py) 沿用先进先出的关键帧窗口，直接取激光占据判决。新增的 `C_multi10` 与 `ShadowMidtermTracker` 需另设对照组。不同运行的配置字段和计时可能不同，须在各自目录内生成成套证据与评分，再核对逐点数组和分段结果。

**结论**　冻结逐束补偿后的 2A 结果作为对照。2B 只输出可拒判的视觉证据，暂不写回占据或面元，暂不转功能分支。直接并入补偿光流会新增 96,322 个误报。限制到已有激光运动支撑后，新增 25 个真阳性和 5 个误报，全部 8 次横穿的首检时间不变。仅靠几何邻域能补回更多点，也引入更多误报。后续实验须保留该对照。

本次只做运动支路的离线测量。未接入原生图块生命周期、静态面元多视图精化、2C 选点、2D 优化或闭环定位。首轮实验时，生命周期修复在独立工作树中验证。

## 先复现再冻结

1. 在干净的 `exp/slam-midterm-lidar-recall-refinement @ e7cadb7` 上运行 `unified-auto`。KITTI-00 共 141 帧，动态 F1 为 0.8945，误报 6,882，5–50 米骑行类仍为 0/174 点。当前 KITTI 输入仅作激光对照。Isaac 四个行人段的平均 SA、DA、精确率分别为 0.9993、0.9309、0.9198。相对留存结果，除九个计时值外逐字段相同。历史脚本按扫起点插值 `post_vio_odometry`，不与下表直接相减。
2. 选用 `runs/livo-isaac-walk/20261217-moving` 的走廊、大厅、房间、楼梯，每区无人和横穿各一段。每段 130 扫，首发位姿能覆盖整扫且有当前图像的为第 4–128 扫（从 0 编号）。共 1,000 扫、31,740,074 束。当前行人速度为 1.08 m/s。仿真录制回放不代表真机或在线验收。
3. [输入配对](paired_input.py)读取 `images.csv` 实际曝光时刻。走廊行人段有一帧比文件名晚 16.67 ms。只用 `ref/aft_mapped_to_init.tum` 到曝光时刻的位姿前缀，把逐束起点和回波一起变换到曝光时的雷达系，保留原始点序。首发位姿可继承此前视觉融合历史，“激光”指当前分类器只用激光几何。仿真时间按纳秒，假设扫末再过 100 ms 交付，未测在线发布耗时。
4. [冻结](baseline.py)保存每段外参、相机参数、前端位姿、图片摘要、实际激光参数、全量掩码和可见点。可见域为视野内同像素最前方实测回波，无法保证真实材质可跟踪。先冻结八段预测，后由[独立评分](evaluate.py)读取 `person.i8` 和时序疑点。范围为有限且 0 < r ≤ 30 m、标签为 0 或 1。原始 250 个疑点中，选中扫描内剔除 241 个，另 9 个在窗外。保留未剔除口径，激光召回为 93.8829%。
5. 主评分共 31,702,826 点、98,515 行人点。相机可见 8,000,045 点，其中 66,874 个行人点。未匹配、不可见及预热期的有效点都保留在全量分母。使用累计混淆矩阵计算比率。给定两次横穿脚本，以 7.5 秒分隔事件。同扫命中不少于 4 个人物点且达到该扫人物点的 10% 计检出，首检延迟从事件首束至首个检出扫的模拟交付时刻。另统计同扫至少 4 个静态误报的帧数。

### 独立拆分逐束补偿的影响

独立对照使用 `fix/midterm-surface-lifecycle` 当时未提交的修改。两次复核所加载的 22 个工程模块均与稍后提交的 `9199867` 逐文件摘要一致。首轮基准不含该提交，变基后的分支已包含它。冻结投影参数后，未补偿为 TP 92,453 / FP 42,110 / F1 79.3322%，补偿后为 TP 92,715 / FP 257 / F1 96.8369%。原始点重新自标定得到 FP 42,013。修复树补偿后的 31,740,074 个激光判决与本实验冻结结果逐点一致。这里的变化来自几何处理，不计入 2B。复核脚本、独立引擎补丁与重跑记录在数据卷 `checks/deskew-report.md`。

## 同一冻结输入上的比较

[观测器](../../src/embodied_navigation/localization_mapping/midterm_map/visual_motion.py)从当前回波回查过去 0.1 s 与 0.3 s 的图像。静态投影初始化双向金字塔 LK，检验图块深度边界、遮挡、实测深度支撑、往返误差及零均值归一化互相关。长短两次均达到 5 像素/秒、方向余弦至少 0.85 时才投运动票。阈值在八段视觉评分前固定，无效观测保持未知。

`raw` 与 `compensated` 共用同一批 3,381,647 个匹配。前者用观测位移，后者减掉静态世界点因相机运动产生的预计位移。所有行都是离线并集，不会改变下一帧的地图或位姿。

| 全量评分 | 补回点 | 新增误报点 | 总误报点 | 无人段误报点 | 误报帧 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 冻结激光 | 0 | 0 | 257 | 70 | 16 | 99.7236% | 94.1126% | 96.8369% |
| 原始位移 `raw` | 263 | 1,984,610 | 1,984,867 | 1,054,382 | 777 | 4.4747% | 94.3795% | 8.5444% |
| 补偿位移 `compensated` | 86 | 96,322 | 96,579 | 51,119 | 687 | 49.0025% | 94.1999% | 64.4686% |
| 可见域几何邻域 `neighbors` | 2,294 | 318 | 575 | 77 | 36 | 99.3984% | 96.4412% | 97.8975% |
| 匹配域几何邻域 `matched` | 57 | 74 | 331 | 70 | 22 | 99.6445% | 94.1704% | 96.8302% |
| 匹配域邻域加补偿位移 `supported` | 25 | 5 | 262 | 70 | 17 | 99.7183% | 94.1380% | 96.8478% |

后三行是看到直接合并的误报后追加的[探索性对照](support.py)，不能视为独立终验。取 2A 当前聚类尺度 0.20 m 作为半径，至少 6 个同扫可见激光动态点作为支撑。仅用原始种子，不递归扩张。`neighbors` 对所有可见点检查几何，不使用图像内容。`matched` 只对通过跟踪质量检查的点应用相同规则。`supported` 再要求补偿位移通过。后两者相差 32 个真阳性与 69 个误报。该方案依赖已有的激光检出，无法发现整簇漏检。

各组都检出 8/8 次横穿，平均首检延迟均为 152.52 ms。激光基准为 TP 92,715、FN 5,800。`supported` 新增真阳性按走廊、大厅、房间、楼梯分布为 11、3、6、5，5 个误报都在大厅行人段。少量点的增益未改变目标级检出，误报帧仍多一帧。

### 漏检点去了哪里

| 对应检查 | 人物点 | 其中激光漏检点 |
|---|---:|---:|
| 全量 | 98,515 | 5,800 |
| 相机可见 | 66,874 | 4,105 |
| 有历史且图块在边界内 | 65,487 | 3,955 |
| 当前图块深度一致 | 42,565 | 2,378 |
| 短窗双向、深度及纹理通过 | 4,576 | 651 |
| 长窗也通过 | 867 | 275 |
| 长短窗补偿运动一致 | 607 | 86 |

相机可见漏检点中只有 6.70% 通过两段匹配。逐步索引来自独立只读跟踪，已与冻结的行人段 `checked` 和 `motion` 逐点核对。下一步应先验证按同一物理面裁剪图块、逐帧短距跟踪再作跨帧重投影，并利用位姿、深度和时间不确定度检验残差。保留遮挡和弱纹理拒判。加入独立慢移和背景穿越样本，复核静态体素保留、同格背景误伤及首检，满足原有 2A 门槛再考虑写回。

### 受控运动和运行成本

[合成平面](controlled_scene.py)保持射线和几何一致，5 m 深处的纹理以 0.1 m/s 横移，每 0.1 s 移动 0.768 像素。12 帧共 13,572 点，补偿后检出 9,576 点，含预热和边界的全量召回 70.56%。相机平移静墙、纯旋转和静态遮挡均为 0 个误报。无纹理慢移全部拒判。这仅验证可观测条件下的运动分离。

本机 Python 3.12.3、NumPy 1.26.4、SciPy 1.11.4、OpenCV 4.6.0，光流使用 4 线程。首次激光判决均值 47.36 ms，分段 P95 为 40.28–59.44 ms，最大 60.25 ms。光流两臂共用计算均值 34.46 ms，分段 P95 为 34.18–103.22 ms，最大 148.39 ms。阶段分别计时，排除读取、解码和评分，存在并发测试负载，不能推断在线队列、帧率或中端整链耗时。

## 分支兼容性

在数据卷独立解出 `9199867` 的完整源码，加上本实验差分后，29 项中端、1 项原生面元生命周期、22 项视觉单测及 4 项 OpenCV 实验测试均通过。该检查不改变任何分支，也未运行在线接线。先前只切换模块搜索路径的尝试混用了两套源码，构建器找不到对应的 `0016` 补丁，已单列作废。

## 复现

本次数据卷记录在 `$PROJECT_DATA_ROOT/embodied-navigation/runs/slam-multiview-visual-surfaces/20261219T155122Z/`。从项目根目录运行，使用新目录，先核对挂载和空间。未使用保留终验包。

```bash
set -eo pipefail
export PYTHONPATH=src
e=experiments/slam-multiview-visual-surfaces
b="$e/benchmark.py"
d="$PROJECT_DATA_ROOT/embodied-navigation/runs"
i="$d/livo-isaac-walk/20261217-moving"
k="$PROJECT_DATA_ROOT/SLAM/public_dynamic/DynamicMap_Benchmark_00/00"
findmnt -T "$d"
df -h "$d"
o="$d/slam-multiview-visual-surfaces/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$d/slam-multiview-visual-surfaces"
mkdir "$o"
mkdir "$o/baseline" "$o/experiment" "$o/checks"
export TMPDIR="$o/checks"
python3 -B experiments/slam-midterm-lidar-recall-refinement/eval_lidar_ablation.py \
  --stage unified-auto --kitti-dir "$k" --isaac-dir "$i" --json-out "$o/baseline/lidar.json"
python3 -B "$b" freeze --source "$i" --base "$o/paired"
python3 -B "$b" score --source "$i" --base "$o/paired" --output "$o/baseline/score.json"
x="$o/experiment"
python3 -B "$b" controlled --output "$x/controlled.json"
python3 -B "$b" evidence --source "$i" --base "$o/paired" --output "$x/evidence"
python3 -B "$b" support --base "$o/paired" --evidence "$x/evidence/compensated" --output "$x/support"
for a in evidence/raw evidence/compensated support/neighbors support/matched support/supported
do
  python3 -B "$b" score --source "$i" --base "$o/paired" --evidence "$x/$a" \
    --reference "$o/baseline/score.json" --output "$x/${a##*/}.json"
done
python3 -B -m unittest discover -s tests/unit -p 'test_visual_*.py'
python3 -B -m unittest discover -s "$e" -p 'test_probe.py'
```

`paired/manifest.json` 连到每段索引和数组。`baseline/score.json` 锁定标签、疑点和激光分数。`experiment/` 保留五组预测、分段及合计分数，`checks/` 记录独立复查。从原始录制完整重跑，112 个数组以及六组分段、合计、事件分数逐项相同。各次耗时会变，清单摘要不作为跨运行等价判据。顶层 `manifest.json` 保存命令、文件摘要、测试名单和补丁位置。

首轮系统环境全量单测由 `e7cadb7` 的 1,470 项增至 `27d4eb3` 的 1,488 项，新增 18 项均通过。两次均有 7 项跳过和 3 项缺少 PyTorch 的导入错误。两次回归均为 57 项通过、3 项缺 USD 跳过。另在 Python 3.11.17 与 PyTorch 2.8.0 环境复核本体测试，两次均 28 项通过、1 项冻结策略对照跳过。独立 OpenCV 实验测试 4 项通过。
