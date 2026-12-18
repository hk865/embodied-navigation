# HKairport01 原始 IMU 与 RTK 位置对时交叉检查

2026-12-16，`exp/pose-information-budget`，基于 `66c3291` 的工作树。[交叉检查程序](mars_clock_check.py)直接读 Livox IMU 原始 CDR 与两份 RTK CSV。没有使用任何被评分臂的位姿、激光建图结果、已融合参考轨迹或 SLAM 误差。

**建议对这批原始 RTK 位置采用预设 δ = −0.2 s，同时保留原时钟敏感性对照。** 沿用 [MARS-LVIG-GT 给出的定义与精度说明](https://github.com/thlsealight/MARS-LVIG-GT#ground-truth-for-mars-lvig-dataset)，δ = t_GNSS − t_IMU，作者估计精度约 0.1 s。以 RTK 位置为索引时，原始位置消息 `header` **加 0.2 s** 再查询 IMU 时钟下的轨迹。以 IMU 为索引时对应查询 RTK(t − 0.2 s)。[评分程序](../../src/embodied_navigation/localization_mapping/budget_score.py)的 `reference[:,0]-delta` 符号相符。公开融合轨迹已在 IMU 中心和 IMU 时间上，不应重复修正。原始天线位置还须按实际外参处理杆臂。

## 原始通道与方法

- 输入来自第三方 MCAP 转换，截取自包内第 75 秒。首个 IMU 头时间为 1671606485.306081 s。146,680 条 IMU 覆盖 704.796 s，中位间隔 4.976 ms，最大 6.385 ms。3,900 条 RTK 位置均满足位置状态 50、连接状态 1，头时间间隔 198.21–201.86 ms。录制时间减头时间中位数分别为 2.7169 s 与 3.0002 s，有传输和批处理延迟，不据此直接标定。
- 计分仅取首个 IMU 后 [120, 690) s，避开前 100 s 的评测区。均匀分为六段，每段 95 s。原始通道首次插值起点为 105 s，滤波与候选时差均未跨入前 100 s。以 0.2 s 统一取样，每段 475 个对比点。对 δ 从 −1 到 +1 s、每 0.05 s 扫描一次，固定相同支撑，计算 IMU(t) 与 RTK(t + δ) 的 Pearson 相关。
- 主检验利用比力模长在旋转下不变。用 RTK 位置头时间的实际间隔对局部东、北、天位置做中心二阶差分，计算 ‖p″ + (0,0,9.80665)‖，与 Livox 加速度模长乘 9.80665 比较。IMU 信号按 100 Hz 插值后用两个 0.2 s 方窗卷积成对称三角窗，近似匹配二阶差分的积分范围。两端再分别施加同一对称高斯平滑，σ 取 0.25、0.50、1.00 s。RTK 使用[既有状态筛选和局部位置函数](../../src/embodied_navigation/localization_mapping/budget_score.py)。
- 辅助检验对 RTK 航向解绕后中心差分，比较陀螺在低通比力方向的负投影，近似顺时针航向角速度。IMU 端配套 0.4 s 对称方窗。RTK 航向只有记录时间，按记录顺序与位置逐一配对，最大记录时差 0.313 ms 以内，航向状态均为 50，借用位置头时间。相同到达时间不保证同一测量时刻。
- 解析竖直及偏航运动自检给 RTK 注入 −0.20、0、+0.20 s。两种信号、三尺度及全部时段均找回对应符号和值。实验对时假设和评分臂独立。

## 结果

| 通道 | 平滑 σ (s) | r(−0.2) | r(0) | r(+0.2) | 全段峰值 δ (s) | 六个子段峰值 δ (s)，按时间顺序 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 比力模长 | 0.25 | 0.9069 | 0.8387 | 0.6866 | −0.20 | −0.20、−0.20、−0.20、−0.25、−0.20、−0.20 |
| 比力模长 | 0.50 | 0.9777 | 0.9610 | 0.9182 | −0.20 | −0.20、−0.15、−0.30、−0.20、−0.25、−0.20 |
| 比力模长 | 1.00 | 0.9891 | 0.9827 | 0.9662 | −0.20 | −0.20、−0.15、−0.30、−0.15、−0.20、−0.20 |
| 航向角速度 | 0.25 | 0.9823 | 0.9971 | 0.9758 | 0 | 0、0、0、0、0、0 |
| 航向角速度 | 0.50 | 0.9903 | 0.9992 | 0.9865 | 0 | 0、−0.05、0、0、0、0 |
| 航向角速度 | 1.00 | 0.9960 | 0.9998 | 0.9947 | 0 | 0、−0.15、0、−0.05、0、0 |

比力的 18 个子段与尺度组合中，−0.2 s 均优于 0 和 +0.2 s，相对 0 的相关增益中位数 0.0510。11 个组合峰值恰为 −0.20 s，范围 −0.30 至 −0.15 s。各尺度共享输入，且时间样本自相关，不能当作 18 次独立试验。航向在 15 个组合中的峰值为零，辅助对照**不支持对所有 RTK 字段统一移时**。未确定差异来自独立消息处理延迟、量化或角速度近似中的哪一项。

比力模长对竖直运动尤为敏感，低动态下的水平响应弱。未补偿天线与 IMU 间角加速度和向心加速度，未拟合时钟漂移。平滑后相关峰会变宽，0.05 s 搜索步长不代表物理同步精度。结果只支持本段位置通道的有效时间差，未直接核验前 100 s 内时差是否恒定，更不能由此推断任一 SLAM 臂的精度。

## 复现

本轮结果为数据卷 `embodied-navigation/runs/pose-information-budget/20261216-mars-hk01/audit/clock/final.json`，保留原始输入摘要、IMU 记录哈希、依赖及脚本哈希、已知时差自检、每组相关曲线和覆盖率。`final.log` 与首次运行的数值摘要逐字节相同。系统 Python 3.12.3、NumPy 1.26.4、SciPy 1.11.4。无需 ROS。

```bash
set -eu
source .env.local
out="$PROJECT_DATA_ROOT/embodied-navigation/runs/pose-information-budget/20261216-mars-hk01/audit/clock"
findmnt -T "$PROJECT_DATA_ROOT"
df -h "$PROJECT_DATA_ROOT"
mkdir -p "$out"
dest=$(mktemp -d "$out/check-XXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src taskset -c 18-19 python3 -B experiments/pose-information-budget/mars_clock_check.py \
  "$PROJECT_DATA_ROOT/SLAM/MARS-LVIG" "$dest/clock.json"
```
