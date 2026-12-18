# 动态 SLAM 的参考真值与选集

2026-12-16，面向激光、IMU 和相机前端。选择原则是能否在所测尺度上独立观察目标量。先区分测量设备、输出参考点、时间同步、参考生成是否重用被测传感器，最后才比较误差。以下为公开资料核查，实际跑过的组见[本轮报告](REPORT.md)。

## 优先验证

| 数据与依据 | 参考来自哪里 | 适合判定 | 使用限制 |
|---|---|---|---|
| 港大 MaRS [MARS-LVIG](https://mars.hku.hk/dataset.html) | M300 RTK 天线位置，另有 DJI L1 测绘地图 | HKairport01 做开阔空域几何、转弯、远距关联。AMvalley02/03 或 Featureless_GNSS01–03 专测退化 | 前者官网没有标为退化。位置和地图分开打分，RTK 位置不支持姿态结论。相对海拔、杆臂、时钟要独立审计 |
| [Hilti–Oxford 2022](https://hilti-challenge.com/dataset-2022) | 地面控制点稀疏定位。Exp14、16、18 另有以先验扫描图为参照的稠密六自由度估计 | 走廊、楼层、低纹理。Exp18 用稠密轨迹看趋势，稀疏点另核 | [论文 V-B/C](https://robots.ox.ac.uk/~mfallon/publications/2023RAL_zhang.pdf)说明稠密轨迹用激光、惯性和 ICP，通常约 1–2 cm。控制点的毫米级精度不能外推到稠密轨迹 |
| [GEODE](https://thisparticle.github.io/geode/) | 平面场景 Vicon，室内有 Leica MS60，室外有 GNSS/INS-RTK，楼梯有 RTC360 参考地图 | 测几何弱方向、跨雷达和楼梯，优先 Vicon 平面段 | 按设备、序列和刚体坐标系分别查验。棱镜平移或扫描图不能替代完整姿态 |
| [NTU VIRAL](https://ntu-aris.github.io/ntu_viral_dataset/) | 外部全站仪测量机载棱镜 | 独立三维位置对照和跨平台复测 | 从估计姿态旋转约 0.4 m 的 IMU 至棱镜杆臂，按官方说明检查 Ouster 抖动和跟踪中断，单棱镜不提供完整姿态 |
| [M3DGR](https://github.com/sjtuyinjie/M3DGR) | 本地 Dynamic01 是 VRPN 六自由度，Dynamic03 为卫星定位位置参考，具体天线与时间仍需核定 | 既有室内、室外动态回归 | D02 已用于 D01 安装偏角标定。D03 四元数占位。两包当前评测没有独立的逐点动静标签 |
| [UTS Techlab](https://uts-ri.github.io/lidar_inertial_motion_correction/dataset.html) | Vicon 测激光位姿，空场图生成点级动静标签 | 行人、停走、动态点进入匹配、静态误拒 | 按作者，暂时站住的人仍可能标动态。未知点排除，区分当下运动和相对空场新增。原始激光与 IMU 可作输入，注册版只作评分 |
| [Bonn RGB-D Dynamic](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/) | OptiTrack 相机位姿和静态场景参考图 | 辅助验证遮挡、历史清图与纹理模块 | RGB-D 专项，无法直接与全传感器 LIVO 按同输入排名 |
| [Oxford Newer College](https://ori-drs.github.io/newer-college-dataset/) | BLK360 先验图推算厘米级六自由度轨迹 | 手持运动和建图复核，延伸至 Oxford Spires 多视角数据 | 先验图精度高于推算位姿精度，数据版本和传感器组合分别冻结 |

## 容易造成误判的对照

- [KITTI 官方里程计评测](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)明确说明 2013 年因短段 GPS/OXTS 真值误差影响评分，改用 100–800 m 子段。保留长程车载漂移比较，不能据此概括每条真值都不可靠。1 m 误差、贴墙分面或毫米级模块差异另选数据。
- [港大 FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2)的困难场景可测是否丢跟、回到起点和重建外观。没有独立连续真值就不输出绝对轨迹精度。MARS-LVIG 的[后处理参考仓库](https://github.com/thlsealight/MARS-LVIG-GT)还使用 Avia 自带 IMU，不能与原始 RTK 独立计成两套真值。
- [Hilti–Trimble–Oxford 2026](https://arxiv.org/abs/2607.06464)主打全景视觉惯性和楼层平面先验。仅因发布时间更近，无法替代需要原始激光和 IMU 的走廊测试。

## 评分约定

1. 估计器只接收冻结的传感器输入与标定。绝对位置、姿态、动态标签和测量点仅用于离线验收。分开记录原始包、转换器、发布流哈希、坐标系、首尾和缺口。
2. 先确定时钟与参考点。若采用 δ = t_GNSS − t_IMU，则在 t_GNSS − δ 处取估计姿态，比较 p_WI + R_WI l_IA 与天线位置。不可对已转换到 IMU 时钟的轨迹重复校正。记录传输时间不能代替采样时间。
3. 分别报告每臂可评分区间和共同参考行。离散位置做无缩放刚体对齐，姿态和机体系相对位姿只在有有效旋转参考时计分。三点独立测量优先核对点间距离，避免三个点既拟合又评分。单独报告首次失效、连续缺测、重访、算力。
4. 动态剔除按“正权重匹配泄漏、静态误拒、未知率、历史残留寿命”分列。几何按共同命中点误差、覆盖与长尾分列。参考精度不足以区分的结果保留为趋势。
5. 在路线与设备独立的留出集上复验，未做视觉、动态真值或回环的实验不外推到对应模块。首批建议优先补 UTS 两条 Techlab 和 GEODE Vicon 序列，再用港大明确标注的退化段做匹配的 LIO/LIVO 对照。
