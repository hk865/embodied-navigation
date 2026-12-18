# Hilti Exp18 追加数据协议

2026-12-16。完成 M3DGR Dynamic01 同源核验和 Dynamic02、Corridor02 转换后追加。尚未运行本轮 Hilti 定位或查看分组评分。M3DGR Corridor02 仅有孤立变换，另选有独立位置控制点与部分 6 自由度参考的真实走廊，检验退化场景的定位和地图。该序列上一轮用于激光惯性试验，属于开发数据。参见 [联合预登记](方案.md)。

## 数据与接口

- 采用 [Hilti-Oxford 2022 官方平台](https://hilti-challenge.com/dataset-2022) Exp18 Corridor Lower Gallery 2。以 [指定修订](https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2022/tree/e62017f907007fdc5ab8c721842e4ae7359d7f49/calibration/calibration_files) 的 cam0/1 Kalibr 标定和 PandarXT-32 到 IMU 的标定为准，核对 Git 对象摘要。归属 Lintong Zhang 等的 Hilti-Oxford Dataset（2023），CC BY-NC-SA 3.0，派生数据只存本地数据卷。
- 输入含所有有效 IMU 记录、扫描起止均有 IMU 支撑的 Pandar 全扫中零起下标为 5 倍数的点、零起每 4 取 1 的 cam0 画面。只用真实头时钟，按头戳合并。MCAP 用 `/alphasense/imu`、`/hesai/points` 和 `/alphasense/cam0/image_rect`。没有用辅助真值、标记、其他画面、留出测距生成姿态或估计静态。
- 激光沿用此前完整包逐点缓存，保留各扫原始起点、Pandar 局部点坐标、强度、线号与逐点相对纳秒。32 字节 Ouster 兼容布局。检查第一扫缺少起始 IMU 的事实并剔除该扫，不补边界。与旧缓存末点才交付整扫的时序分开，不能混排名次。
- cam0 原始为 720×540 灰度等距投影。用 Kalibr 内参与等距畸变将图像重采样至 640×480 零畸变针孔，焦距均 350 像素，主点在网格正中，输出三通道相同的 bgr8。保持头戳不变。根据 [Kalibr 的定义](https://github.com/ethz-asl/kalibr/wiki/yaml-formats)，IMU 时刻等于相机头戳加 timeshift_cam_imu。检查 FAST-LIVO2 回调与设置，确保只加一次。
- 原生外参按 T_AB 将 B 化为 A 的记法，配置 extrinsic_R、extrinsic_T 为 T_IL，Rcl、Pcl 为 T_CL = T_CI T_IL。预整流以原 cam0 光轴为轴，不引入额外旋转。
- 为几何评分另存被排除的逐点测距样本。每扫候选零起下标 i = 2 + 19k，并去除 i mod 5 = 0，保证原下标无交集。检查留出线号覆盖。样本与前端使用同一激光设备和同一扫，不能据此宣称独立传感器地图真值。

## 验收与局限

- 清点头时钟、相机分辨率、校时后的配对边界、传感器单位、刚体变换链、逐点相对时间和线束覆盖，比较写入与回读摘要。冻结前端配置并核实参考覆盖。异常和回退留痕。
- 稀疏 IMU 位置控制点独列，6DoF 参考只用于在真实支撑时间内评测，不外插或填补大空洞。几何图比较由主控采用相同留出集合及扫描内运动补偿。保留完整输出、覆盖率与失败事件，不用分数挑相机标定。
- 产物限 `$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-replay-evidence/20261216-sensors/Hilti_Exp18`。使用 `heldout.npz` 的 scan_ns、scan_index 及 offsets 切分 xyz、dt_ns、index、ring，时间单位 ns，xyz 位于传感器局部系，单位米。
