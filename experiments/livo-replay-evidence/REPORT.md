# FAST-LIVO2 联合实验的真包、留出测距与评分依据

2026-12-16，`exp/livo-replay-evidence`，Git 共同基线 `main@20019d707d71c302b4b708176ac3b9dd4f2c2cdd`。本地工作树未提交。[用户原话](../../docs/design/livo-replay-evidence/原话.md) · [首轮假设](../../docs/design/livo-replay-evidence/研究约定.md) · [联动设计](../../docs/design/livo-replay-evidence/联动验证.md) · [联合预登记](../../docs/design/livo-replay-evidence/方案.md) · [输入协议](../../docs/design/livo-replay-evidence/PROTOCOL.md) · [Hilti 协议](../../docs/design/livo-replay-evidence/HILTI.md) · [追加核验及时间顺序](../../docs/design/livo-replay-evidence/REFERENCES.md)。

## 一、结论和评价权限

- 交付两个 M3DGR 三通道新包、一个 Hilti 三通道新包、四组 Avia 独立通道及一组同设备留出点。真值、深度、Avia、控制点和未送入的 Pandar 点均在前端输入之外。未用候选位姿或 Dynamic02 新评分选择数据转换和标定。算法总表由联合前端组生成。
- 室内 Dynamic01、Dynamic02 能检验全程位置趋势，保留动捕刚体到 IMU 平移未知的局限。Dynamic02 的前段曾参与 Dynamic01 的安装旋转标定。Dynamic03 提供天线位置参照，未证实每帧固定解。Corridor02 只适合压力测试和首尾单项几何复核。Hilti Exp18 有部分时间段的稠密位姿参考和三个控制点，必须分表。
- 70 至 80 秒 Hilti 图像约束减少且运动有变化。原始时钟、雷达点时差、IMU 物理量和相机姿态链均有交叉证据。没有发现整帧错时或逆用安装姿态的迹象。不同算法臂的失跟成因需要由前端状态和重放记录判断。
- 各组的同步原始测距本身已相差数厘米至数十厘米。跨时渲染误差包括时钟、视差、遮挡、运动、采样、外参、深度误差与地图误差，禁止将全部偏差归给动静滤除。不同测距视角需分开评价，在共同有效区域和总覆盖上同时报告。

## 二、三通道及真实时钟

所有正式派生输入位于数据卷 `$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-replay-evidence/20261216-sensors`，下文简写为 `$run`。仅对该目录生成派生数据。原包及既有缓存保留只读。M3DGR 的 [作者标定](https://github.com/sjtuyinjie/M3DGR/blob/5fc892c84defef42feb2418f7d38897bef40f490/calibration.md) 与本地文本仅末尾空行有差异。

| 序列 | 扫描 | IMU | 图像 | 验证 |
|---|---:|---:|---:|---|
| Dynamic01 | 1,752 | 35,032 | 1,751 | 原始包重转后与历史缓存逐消息比对 |
| Dynamic02 | 1,502 | 30,037 | 1,501 | 新包写入、完整回读及独立重转一致 |
| Corridor02 | 2,934 | 58,672 | 2,932 | 同上 |
| Hilti Exp18 | 1,093 | 43,656 | 1,094 | 新包逐条回读，另逐扫核对旧缓存 |

M3DGR 固定话题为 `/livox/mid360/imu_mps2`、`/livox/mid360/points`、`/camera/color/image_raw`。按消息头时间归并，单通道序号与时间必须递增。IMU 加速度从 g 乘 9.80665，角速度保持原值。三组原始加速度模均值依次为 0.9977、0.9979、1.0041 g。相机 640×480、bgr8、行步长 1,920 字节，从原始零起每三取一。MID-360 以 32 字节 Ouster 兼容布局保存米、强度、线号及相对纳秒，保留原始点序。三组扫内时间会局部倒序，各扫平均约 143 至 146 处，不能据数组下标匀分时间。设备起时与头戳差绝对值不超过 245 ns。

Dynamic01 的 38,535 条记录顺序、头戳、通道及数据字段均匹配。历史图像 CDR 按固定帧名与编码确认字段间的填充字节存在差异，偏移 43、62、63 各出现 13、13、1,750 次。仅对该布局的这三个偏移豁免，其余逐字节检查。新制 MCAP 写入和回读的记录摘要完全一致。该摘要覆盖记录时间、通道序号、长度和 CDR，不等于整个 MCAP 文件的摘要。

## 三、M3DGR 位置与坐标

记 `T_AB` 为 B 到 A 的刚体变换。移植版 [LIVMapper](../../third_party/fast_livo2/fast_livo2_core/src/LIVMapper.cpp) 对激光点先应用 `T_IL` 再应用状态 `T_WI`。[视觉模块](../../third_party/fast_livo2/fast_livo2_core/src/vio.cpp) 用 `T_CI = T_CL inv(T_IL)`。因此估计相机位姿为 `T_WC = T_WI T_IL inv(T_CL)`，即使输出帧名是 livox_frame，也不能擅自将 IMU 原点当作雷达、相机或真值测点。M3DGR 的 MID-360 到内置 IMU 为单位旋转和平移 [−0.011, −0.02329, 0.04412] m。原生模板的彩色内参与公开针孔模型相同。

### 动态室内

Dynamic01 与 Dynamic02 分别有 52,134 和 44,295 行 `/vrpn_client_node/UGV/pose`。正式文本按十进制恢复纳秒，较包头最大差均为 616 ns。位置及四元数分量绝对差不超过约 5.01×10⁻⁷，Dynamic01 的旧缓存与文本转 float64 后全部相等。最大采样间隙 89.93 和 90.04 ms，各有 71 和 45 个间隙超过 20 ms。行密度不能解释为独立等间隔观测。

历史 `runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json` 的标定输入摘要与 Dynamic02 文本精确相符。拟合区间为 1732437479.942 至 1732437509.441 秒，旋转角 178.7814°，`T_sensor_body` 平移为零，时间偏差为零。该文件没有证明真实杆臂为零。用其旋转核对 0.2 秒角增量，扣除常值后，在 MID-360 取样偏移 ±100、±50、±20、0 ms 中，零偏移对两段均最小。此时相对 VRPN 的角增量均方根差为 0.00394/0.00475 rad，相对 D435i IMU 为 0.00117/0.00119 rad。仅检验数量级，未改前端参数。

### 动态室外

Dynamic03 原始 4,269 行逐行对应 `/mavros/global_position/raw/fix`，时间较包头最大差 608 ns。以首点为原点，从 WGS84 经纬高独立换算 ENU，三个轴较文本最大差依次为 0.179、0.021、0.742 mm。原文件有 728 次相邻倒序。按时刻排序、同刻保留第一行后得到 2,594 行，和既有缓存完全相同。最大间隔 202.56 ms。四元数全为单位占位，禁止作为姿态真值。

该通道状态码均为 0，位置协方差 xx 的中位数为 0.49 m²，不能推定厘米精度，也不能把协方差直接当实测误差。文本直接对应接收机位置。若公开 GNSS 天线到 Avia 的偏移适用于此通道，经过 MID-360 到 IMU 的刚体链后天线约在 IMU 系 [−0.28450, 0.00080, −0.21113] m。数据中存在另一接收机，实际天线归属尚未独立确认。建议把杆臂补偿仅作敏感性检查。

## 四、Corridor02 只能做首尾复核

[论文](https://arxiv.org/html/2507.08364v1) 与 [数据说明](https://github.com/sjtuyinjie/M3DGR/blob/5fc892c84defef42feb2418f7d38897bef40f490/README.md) 明确走廊用 ArUco 测首尾。[官方脚本](https://github.com/sjtuyinjie/M3DGR/blob/5fc892c84defef42feb2418f7d38897bef40f490/ArUco_evaluate.py#L112-L139) 对估计轨迹取 `inv(T_first) T_last`，从末尾回退重复姿态，旋转误差使用矩阵差的 Frobenius 范数。脚本不负责 IMU 到相机杆臂，旋转差也不能当米或角度。

我们先从原包求几何，最后才比较 `Corridor02.txt`。最初与末尾各 1 s 有 29/30 对 RGB-D，均检测到 3 列 4 行共 12 枚标记，角点坐标最大标准差为 0.153/0.087 像素。以标记中心距为尺度，联合估计边长比 0.79095，在 48 个角点上分端 PnP。用对齐深度按毫米估计的格间距分别为 71.18/70.84 mm。按板到相机变换 `B0, B1` 算出 `T_Cend_Cstart = B1 inv(B0)`。

| 比较量 | 平移差 | 旋转角差 |
|---|---:|---:|
| 发布矩阵与独立求得的 T_Cend_Cstart | 80.36 mm | 0.181° |
| 发布矩阵与 T_Cstart_Cend | 476.36 mm | 54.548° |
| 12 个实测中心三维配准与 PnP | 70.38 mm | 5.019° |

发布平移为 [0.18466, −0.00168, −0.08814] m，RGB-D 定标结果约 [0.25762, −0.00478, −0.12167] m。若输入轨迹为 `T_WC`，脚本的顺序与实测旋转方向相反。MID-360 点面 ICP 的平移为 [0.30820, −0.01314, −0.12395] m，末级有效比例约 61.3%。Avia 未收敛，取值不用于评分。标记实际尺寸、深度标尺及安装误差均不足以独立定标，不能据此选误差较低的方向、缩放参考或声称绝对轨迹精度。

## 五、同时刻测距和独立留出

以下只使用原始扫和最近一帧对齐深度。无前端姿态、时差运动补偿或地图。每台雷达从零起每十扫抽一，相机光轴深度及激光投影深度均限制在 0.5 至 6 m。同像素取最近点。子集要求深度 5×5 邻域均有效、极差不超过 80 mm，且逐点与参考图像时差不超过 15 ms。偏差定义为激光投影 z 减去深度 z，单位 mm。各行按有效像素池计算。

| 序列 / 雷达 | 有效扫 / 抽扫 | 全部像素 | 绝对中位 / P95 | 子集像素 | 子集绝对中位 / 有符号中位 |
|---|---:|---:|---:|---:|---:|
| Dynamic01 MID-360 | 176/176 | 436,682 | 134.0 / 1110.3 | 105,771 | 118.4 / +113.8 |
| Dynamic01 Avia | 173/176 | 1,511,485 | 126.1 / 1137.3 | 307,632 | 85.2 / −64.2 |
| Dynamic03 MID-360 | 285/285 | 435,034 | 79.5 / 737.8 | 79,128 | 47.2 / +45.6 |
| Dynamic03 Avia | 285/285 | 878,913 | 98.4 / 727.1 | 81,371 | 51.7 / −18.2 |
| Corridor02 MID-360 | 294/294 | 546,717 | 81.8 / 768.4 | 105,639 | 61.8 / +46.7 |
| Corridor02 Avia | 294/294 | 1,516,402 | 268.9 / 1554.5 | 240,670 | 163.1 / −24.2 |

Avia 的 `timebase` 是设备时钟。初探错误地把它当 ROS 时间，导致与图像相差约 17 亿秒。该批诊断保留在 `failed-device-clock`，全部排除。正式使用 `scan_ns + int64(dt_ns)`，以相机最近头戳配对，若扫内中位时刻差超过 100 ms 即拒绝。两台雷达的直接标定与经相机组合的 `T_MID_Avia` 相差仅 0.763 μm、0.0000414°。这说明发布数值内部一致，实际跨传感器误差仍需独立测量。

每扫按原始 6 条线号的非零坐标分别等距选最多 250 点，按原索引排序，保留标签、强度和逐点相对时间。Dynamic01、Dynamic03、Corridor02、Dynamic02 分别为 1,751 / 2,845 / 2,933 / 1,502 扫，共 2,555,248 / 4,267,500 / 4,369,806 / 2,141,515 点。Dynamic01 极少数扫仅 16 点，需披露覆盖。Avia 是未送入前端的第二激光，不是独立测绘地图。

## 六、Hilti 真实走廊

[Hilti-Oxford 官方平台](https://hilti-challenge.com/dataset-2022) 发布的 Exp18。标定来自 [官方固定修订](https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2022/tree/e62017f907007fdc5ab8c721842e4ae7359d7f49/calibration/calibration_files)。数据归 Lintong Zhang 等贡献者，按 CC BY-NC-SA 3.0 仅保留本地派生件。输入点来自此前经原包校验的逐扫缓存，扫描头是采集起点。原始 1,094 扫中的第一扫缺少起始 IMU，覆盖扫中零起每五点取一。新包按头时间交付整扫，旧 `pose-information-budget/hiltiA` 按最后一点时刻交付、同样保留起始头戳。旧组是纯 LIO 且有选面，初始化时可用样本数和处理条件不同。

- 对照包内全部 43,656 条 IMU，使用原始 m/s² 和 rad/s，无乘 9.80665。对照全部 12,833,788 个前端点的 xyz、强度、相对纳秒和线号。另从原始包每扫首尾及每 31 点抽一，共 2,073,457 条原始浮点秒与还原时间相差最多 0.2385 μs。留出每扫原始下标 `2 + 19k` 且排除 5 的倍数，共 2,702,069 条，逐点核对互斥，32 线均覆盖。与输入同一设备和扫描，不能当独立地图真值。
- cam0 从 40 Hz 每四帧取一，按 Kalibr 等距模型把 720×540 灰度整流为焦距 350 像素、主点 [319.5,239.5] 的 640×480 零畸变针孔。三通道灰度相等。原图采样域为 [113.59,622.12] × [45.89,461.79]，无黑边。由前端参数还原的 T_CI 最大元素误差 4.45×10⁻¹⁶ 以内。[Kalibr 约定](https://github.com/ethz-asl/kalibr/wiki/yaml-formats) 为 IMU 时刻等于图像时刻加偏移。原图戳不改，前端 `img_time_offset` 只加一次 1.90712 ms，`hilti_en=false` 避免二次降帧。首图早于首个保留扫描 78.93 ms，其余 1,093 图校时后处于相应扫描内，较扫头中位 20.80 ms。
- 部分稠密参考 `*_imu.txt` 对应 T_WI，共 789 行、86.596 s，有 30 个间隙超过 150 ms，最大 1.300154 s，尾段 22.599 s 无参考。稀疏 `*_imu_3dof.txt` 三行分别对应 P30、P7、P36，头行字段说明与实际不符，输出已去掉该行。时间与包内标记之差为 −53、+128、−34 ns。四元数是占位。
- [官方评分脚本](https://github.com/Hilti-Research/hilti-slam-challenge-2022/blob/e4aacf7c111ab832a0bdffe3f069255454068540/evaluation-2022/evaluation.py#L192-L237) 仅对原文件后缀 `_imu.txt` 采用零杆臂，给稀疏控制使用 `p_tip = p_WI + R_WI [0.059, −0.00855, 0.1964]ᵀ` 米。不能直接以更名的 `gt.tum` 调原脚本。P30、P7 有稠密参考支撑，P36 超出范围。前两点的测量距离 5.64695 m，稠密轨迹插值加杆臂得 5.70550 m，相差 58.55 mm。三点与稠密轨迹独立对齐，披露插值窗口，禁止对缺口外推。

### 失跟时段的事后诊断

不使用候选轨迹。用参考运动和逐点投影给图像角点关联深度，相邻帧用正反 LK 检查。要求四种校时扰动同样有参考支撑。下表时间相对第一个保留扫描，按合格点池计算像素误差。

| 时间 | 图像对 | 有参考及合格匹配的对数 | 角点与双向匹配中位 | 参考预测的中位光流误差 |
|---|---:|---:|---:|---:|
| 0–60 s | 600 | 500 | 398 / 181.5 | 0.978 px |
| 60–70 s | 100 | 88 | 400 / 322 | 1.215 px |
| 70–80 s | 100 | 55 | 192.5 / 79.5 | 2.325 px |
| 80–90 s | 100 | 61 | 108 / 79.5 | 2.175 px |
| 90 s 至结束 | 192 | 0 | 286 / 280 | 无支撑 |

70 至 80 秒内 100 个扫描、3,992 条 IMU，最大 IMU 间隙 2.535 ms。此前十秒角速度 P99 达 4.236 rad/s。全程有支撑的 704 对中共 59,402 个对应，官方校时、零偏与反号的中位误差 1.124、1.126、1.133 px，另偏 −100/+100 ms 为 6.308/6.205 px，误用逆外参为 17.958 px。可排查大的方向和时序错误，尚不能区分毫秒级校时或独立证明某臂改善。匹配数量也受纹理、遮挡、运动和曝光共同影响。

## 七、复现与验收

见 [复现入口](reproduce.sh) 和 [校验脚本](checksums.py)。在独立工作树根预先加载 ROS 2 Jazzy，使用 Python 3.12、rosbags 0.11.3、NumPy 1.26.4、SciPy 1.11.4、OpenCV 4.6 含 ArUco 及 PyYAML 6.0.1。依赖公开原包、先前已校验的 Hilti 缓存、冻结的 Dynamic01 模板和本次数据目录下的 Hilti 标定。以新目录名执行，不覆盖旧产物。对照记录摘要而非容器名或文件修改时间。

```bash
bash experiments/livo-replay-evidence/reproduce.sh replicate-sensors
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p test_livo_replay_evidence.py -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p test_architecture_guards.py -v
```

实测按上述各转换命令分步执行，封装脚本仅做 Bash 语法检查。15 个专项单测、5 个架构守护通过，无跳过。Python 3.12 `compileall -q src scripts tests` 通过。未启动全量回归、未验证 Isaac、未审阅算法分支的估计轨迹。Git 使用临时索引检查含新增文件的工作树差异。保留为独立研究证据，建议复盘后打归档标签，不随算法分支直接合入。

| 机读路径，相对 $run | 内容 |
|---|---|
| `manifest.json`、`input_output_checksums.json`、`worktree.patch` | 运行环境、来源、原始包与发布件摘要、基线差异 |
| `verify-{Dynamic01,Dynamic02,Corridor02}/channels.json` | 逐条重转与比对，最终脚本复核在 `final-*` |
| `M3DGR_{Dynamic02,Corridor02}/channels.json`、`Hilti_Exp18/channels.json` | 写入和回读记录摘要，包在同级 `sensors_livo_10hz_mcap` |
| `reference_audit.json`、`M3DGR_Corridor02/endpoint.json` | 参考时钟、坐标、控制、稠密间隙与端点对照 |
| `{Dynamic01,Dynamic03,Corridor02}-projection.json` | 同时刻距离、分母、误差及遮挡边界 |
| `M3DGR_*/avia.json`、`M3DGR_*/avia.npz` | 逐组留出测距与安装变换 |
| `Hilti_Exp18/{heldout.npz,timing.json,gt.tum,control.tum}` | 点级留出、光流复核、两种位置参考 |
