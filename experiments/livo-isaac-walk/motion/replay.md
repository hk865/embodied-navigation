# 原生移动回放

本目录在 `exp/livo-isaac-walk` 工作树上复用 `exp/livo-surface-retirement` 的冻结库，配合 [设计与协议](REPORT.md) 和 [轨迹评分](score_method.md)。采集与评分分开运行。

## 试验边界

- 只接收 `cloud.bin`、`imu.csv`、`images.csv`、对应图片、`calib.json`。估计端不读取真值轨迹、行人身份、场景对象或静态重演。没有外部位姿初始化、真值去畸变、人工面板、点云预滤或地图转储。
- 编译 [replay.cpp](replay.cpp) 时从同一检出的 `joint_replay.cpp` 原样提取 `sync_packages → handleFirstFrame → processImu → stateEstimationAndMapping` 循环和计时收据。原库处理激光去畸变、关联、更新、写图和视觉。仿真提供的 XYZ、扫描内纳秒、从零开始的线号装成标准 Ouster 字段，未提供的强度统一置零。线号从 uint16 无损转 uint8。扫描标头保留采样起点，整包到达时刻取起点加 100 ms。IMU 和图像以记录时刻到达，平手按 IMU、激光、图像的顺序，逐包排空就绪的同步窗。不在结尾补虚拟扫描或强制发布无覆盖的图像。
- 相机和前端以历史清退实验的 Dynamic01 配置为模板，内外参只用本次标定，IMU 与雷达为单位变换。输入改为 32 线 Ouster，768×432 画面使用 24 像素网格（两维均整除，兼容原网格整数除法）。图像使用 OpenCV 的 BGR 解码。原版和清退两臂除 `experiment.retirement` 为 0 或 1 外一致。CPU 3 亲和、原构建参数和原生默认串行入口。正常初始化会舍弃部分早期样本，原同步器末尾可保留未配齐的数据。
- `receipt.json` 记录实际装载的库、可执行文件、归一化配置与输入摘要、读入数量、尾部队列、同步窗、两轨时间范围、实际视觉更新、撤面次数。单序列 `inputs.json` 包含传感器文件逐项摘要和运行时 Git 状态。读取完整不代表所有数据均进入更新，另见 `windows.csv`、`image_updates.csv` 和 `input.csv`。
- 使用 `runs/livo-isaac-walk/20261217-moving/frontend/probe` 下 13 扫静止片段核验适配器。两臂分别执行 7 次视觉更新。该片段来自初采时间检查，独立于正式评分。

## 复现

需要保留数据卷的 `runs/livo-surface-retirement/20261217-history/base`（构建参数、头、源快照和维护版库）及同级 `O/matrix/Dynamic01/B1` 内的前端、相机模板和 ROS 通信配置。在新目录逐一按原名链接正式传感器输入，禁止覆盖已有组。

```bash
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$data"
df -h "$data"
src="$data/runs/livo-isaac-walk/20261217-moving"
run="$data/runs/livo-isaac-walk/${run_id:?选择新运行名}"
mkdir "$run" && mkdir "$run/input" "$run/results" || exit 1
here=experiments/livo-isaac-walk/motion
bash "$here/replay.sh" "$run" --build || exit 1
for f in "$src"/input/*/complete; do
    seq=$(basename "$(dirname "$f")")
    ln -s "$src/input/$seq" "$run/input/$seq" || exit 1
    bash "$here/replay.sh" "$run" "$seq" || exit 1
done
```
