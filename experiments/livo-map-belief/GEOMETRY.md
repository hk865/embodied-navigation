# 公共批量几何算子

目标是固定第一阶段各实验共同使用的拟合、有限求交和原始点到几何面的对应。现有 [后端表面提取](../../src/embodied_navigation/localization_mapping/backend/surfaces.py) 只选水平与竖直面并按邻域合并。此处按原始体素分别保留任意方向的矩形、几何散布和逐点归属，供多面、局部支撑及关联策略独立替换。

- 分组按三维格键与可选分面标签，负标签暂存。按组求中心化二阶矩和最小特征方向，拒绝点数不足、共线或过厚组。切向范围限于组内点投影的包围矩形。矩形内部可能有孔，局部支撑需要另行验证。
- 逐束光心对应采样时刻。按批次建立方向树，由有限矩形的外接球和光心移动范围给出保守候选，候选逐个使用真实光心求交。输出所有层，供下游处理遮挡与背景重现。
- 验收覆盖空输入、共线、分层、斜面和尺度，按射线逐面遍历独立核对移动光心下全部相交面、斜距和局部坐标。只记录测试用例与单核耗时，不持久化点云或地图。

## 接口

[geometry.py](../../src/embodied_navigation/localization_mapping/probability_map/geometry.py) 使用同一个米制坐标系，以浮点数组逐行保存点。输入可通过 [batch.py](../../src/embodied_navigation/localization_mapping/probability_map/batch.py) 的 `Scans.load` 取得。

- `fit_planes(points, voxel_m=0.5, min_points=8, max_rms=0.035, *, labels=None)` 返回 `Planes`。每格、每个非负整数标签各自基于组内等权测量拟合。最小特征值的平方根不得超过厚度阈值，第二小特征值须至少为格边长 5% 的平方，且严格大于最小特征值的两倍。此为过滤线状和近各向同性组的参考规则，有效性待验证。
- `refit_plane(points, voxel_m=0.5, min_points=8, max_rms=0.035)` 用于固定位姿修订前的点归属，仍以相同参数检验可成面性。即使跨格也合并拟合，返回零或一行。若失效，须由上层重新关联。重拟合前后切轴可能改变，旧支撑和证据需重新投影。
- 构造自定义 `Planes(center, normal, u, v, half, scatter, cells, rms, assignment)` 时，前四项均为 N×3，分别是矩形中心、单位法向与两条单位切轴，方向两两垂直。法向符号固定为最大绝对分量取正，求交接受正反面。矩形中心是包围框中点，可能偏离样本均值。`half` 为 N×2 半宽。`scatter` 为 N×3×3 的组内中心化二阶矩除以点数，描述形状。估计参数的不确定度应另算。`cells` 为 N×3 的原始格键，重新拟合时取中心所在格，未枚举跨格引用。`rms` 为长度 N 的厚度。`assignment` 与原始点数相同，值为面行号或 -1。行号仅在本批次有效。
- `intersect(planes, origins, directions, *, min_range=0.5, max_range=12., min_cos=0.2)` 输入 M×3 光心与方向，也可共用一个长度 3 的光心。方向自动归一化。只取正向斜距，距离与绝对入射余弦阈值含边界。返回 `Hits(ray, plane, depth, uv)` 前三项长度均为 K，最后一项为 K×2 的切向有符号米制偏移。以射线号、斜距和面行号排序。若只需首层，应先应用各实验的支撑掩码与几何资格，再按射线取第一个有效交点。求交不会基于当前回波截断背景。

树检索按批次光心均值 $o$ 建立方向约束。若矩形半对角为 $r$，光心至 $o$ 最大偏移为 $b$，则命中矩形的方向必与中心距 $d$、半径 $r+b$ 的包络球相交。$d>r+b$ 时半锥角为 $\arcsin((r+b)/d)$，否则保留所有方向。批次光心分散会增加候选数。交点精查使用各束实际光心。

## 单元及公共输入复核

2026-12-17，基线 `20019d7` 加当前分支工作树。系统 Python 3.12、核 2、单线程，单测 5/5。每序列首个短窗用第 0 至 3 帧拟合，第 4 帧查询，与独立逐面穷举对比。表中耗时为一次预热后七次中位数，未计入文件加载和地图发布。

| 序列 | 拟合点 | 面数 | 查询束数 | 有交点的束 | 全层交点数 | 拟合 ms | 求交 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Corridor02 | 32,000 | 294 | 8,000 | 6,603 | 6,873 | 4.62 | 5.16 |
| Dynamic01 | 32,000 | 575 | 8,000 | 5,322 | 5,599 | 4.11 | 5.21 |
| Dynamic03 | 19,480 | 261 | 4,738 | 2,879 | 2,905 | 2.30 | 3.80 |

15,377 个交点全部通过束号、面号、距离和局部坐标核验。最大斜距数值差约 3.55×10⁻¹⁵ m。这仅证明上述样本的检索与穷举一致。矩形是否可信、重访时是否仍然存在及其对定位的影响尚需另验。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:tests/unit
taskset -c 2 python3 -B -m unittest discover -s tests/unit -p test_probability_geometry.py -v
taskset -c 2 python3 -B - "$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-map-belief/20261217-foundation/inputs" <<'PY'
from pathlib import Path
import sys, time
import numpy as np
from embodied_navigation.localization_mapping.probability_map.batch import Scans
from test_probability_geometry import fit_planes, intersect, brute_force
for file in sorted(Path(sys.argv[1]).glob('*.npz')):
    s = Scans.load(file)
    x = s.xyz[s.span(0,4)]
    o,u,_ = s.rays(s.span(4,5))
    print(file.name, len(x), len(o))
    stats = []
    for _ in range(8):
        a=time.perf_counter(); p=fit_planes(x); b=time.perf_counter(); h=intersect(p,o,u); c=time.perf_counter()
        stats.append([b-a,c-b])
    expected=brute_force(p,o,u)
    actual=np.column_stack([h.ray,h.depth,h.plane,h.uv])
    np.testing.assert_array_equal(expected[:,[0,2]],actual[:,[0,2]])
    np.testing.assert_allclose(expected,actual,atol=1e-9,rtol=1e-10)
    print(len(p),len(h),np.unique(h.ray).size,'timing',np.median(stats[1:],axis=0)*1000.,'depth',np.max(abs(expected[:,1]-h.depth)))
PY
```
