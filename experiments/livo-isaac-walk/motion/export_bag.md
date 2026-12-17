# 将移动试次导出为 ROS 2 Jazzy MCAP

从仓库根目录运行。依赖 Jazzy 的 rosbag2_py、MCAP 存储插件、rclpy、sensor_msgs 和系统 OpenCV、NumPy。命令只创建新目录，先检查外置数据卷和余量。下例仅读前四圈，若要导出整段，去掉 `--limit-scans 4`，另选全新包目录。图像会从 JPEG 解码为原始像素，整包占用会增加。

```bash
source .env.local
export PROJECT_DATA_ROOT
source /opt/ros/jazzy/setup.bash
run="$PROJECT_DATA_ROOT/embodied-navigation/runs/livo-isaac-walk/20261217-moving"
findmnt -T "$run"
df -h "$run"
bag="$run/${bag_name:?指定未使用的包目录名}"
python3 -B experiments/livo-isaac-walk/motion/export_bag.py "$run/input/corridor-walk" "$bag" --limit-scans 4
ros2 bag info "$bag"
```

- [导出器](export_bag.py) 复用 [三路读取器](dataset.py) 和 [仓库基准的顺序读写方式](../../slam-baselines-benchmark/prepare_isaac_ros2.py)。[原生回放](replay.cpp) 仍直接读取采集输入。标定另见输入目录的 `calib.json`，真值和人像身份均不写包。
- 顺序与原生回放相同。同一到达时刻依次为 `/os1/imu`、`/os1/points`、`/office/color`。IMU 和图像按 CSV 纳秒时间戳，图像为 BGR8。相机取 `images.csv` 的实际时刻。点云头为圈首，记录时刻为圈首加 100 ms。各消息 frame_id 与回放一致为空，未单独构造 TF。IMU 只提供角速度和比力，默认姿态字段不能用于定姿。
- PointCloud2 每点 24 字节，小端。xyz 和零强度为 float32，偏移 0、4、8、12。t 为偏移 16 的 uint32 纳秒，ring 为偏移 20 的 uint8，末尾补三零。回读逐条核对接收时间、话题和全部消息字段。单文件元数据的分项若异常，只有容器、总数、复读三方一致时才同步分项。
- 2026-12-17 在 `export-test/sensors` 实测走廊行人试次的前四圈，85 条 IMU、4 圈共 126,310 点、4 帧图像，合计 93 条，时间范围 0.98–1.40 s。单独读取容器与目录均报 93 条。原生成的 `files[0].message_count` 为 186，保留原件 `export-test/native_metadata.yaml` 并修正该单项。独立 `export-test/check.py` 按 C++ 逐字节核验通过，摘要见 `check.json`。测试目录约 6.8 MiB。该步骤只导出四扫，样包用于格式验证，不能用来复现整段 ATE。

随后在独立的 `lobby-walk` 包目录导出大厅行人整段，逐条核验 2,609 条 IMU、130 圈点云和 130 张图像，共 2,869 条。真值轨迹与标定分别见 `input/lobby-walk/truth.tum` 和 `input/lobby-walk/calib.json`。入口见 [移动试验](REPORT.md)。
