# Hilti 2022 exp18 传感器缓存与对时核查

2026-12-16，`exp/pose-information-budget`，父提交 `66c3291`。[转换器](hilti_extract.py)仅在离线使用。原始来源为 [Hilti SLAM Challenge 2022](https://hilti-challenge.com/dataset-2022)，详见本次输入目录的 `README.md` 和 `lidar_calibration.yaml`。前文记录下载前缀和完整索引小样，文末补充全包验证。另见 `extracted/full/manifest.json` 及[主实验报告](REPORT.md)。

## 转换

在仓库根运行。`ROSBAGS_DIR` 指向现有 Python 3.11 依赖目录，包含 `rosbags`、`lz4` 及同 ABI 的 NumPy。读取 ROS1 bag 无需 ROS 节点。指定新输出目录，避免覆盖已使用的缓存。

```bash
set -eu
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
dir="$data/runs/pose-information-budget/20261216-mars-hk01/audit/hilti"
stem=exp18_corridor_lower_gallery_2
tool=experiments/pose-information-budget/hilti_extract.py
findmnt -T "$dir"
df -h "$dir"
PYTHONPATH="${ROSBAGS_DIR:?}" taskset -c 15-17 python3.11 -B "$tool" \
    "$dir/$stem.bag" "$dir/extracted/full"
```

- 默认严格模式首先读取 ROS1 尾索引，逐块解压，检查实际块数和每个话题的消息数，记录原包及缓存 SHA-256。失败不发布目标目录。实验过程中目录名带 `.building`，失败后应换新名保留旧记录。
- 若需要再次检查正在下载的包，将上面最后两个参数替换为 `--prefix "$dir/$stem.bag.part" "$dir/extracted/prefix-next"`。只读取开读时文件大小以内的完整块，`prefix=true` 不代表完整包。已完成块内部格式损坏仍会报错。
- 提取时校验传感器消息时间等于记录时间、帧 ID 稳定、同话题时间递增、扫描内逐点时间非递减。保留原始顺序和未滤波测量，不读取真值控制提取，不做点云去畸变或 IMU 零偏修正。

## 缓存接口

`frames.npz` 的 `scan_ns` 和 `imu_ns` 是各传感器消息的 int64 绝对纳秒。`gyro`、`accel` 分别为与 `imu_ns` 对应的 N×3 双精度角速度和加速度，单位 rad/s、m/s²。`offsets` 是从 0 开始、长度为扫描数加 1 的激光点前缀和，单位是点。`first_dt_ns` 和 `last_dt_ns` 给出每扫首末点相对纳秒。`covered` 是首末点均处在 IMU 起止时刻内的扫描下标，仍需另查内部断流。

```python
from pathlib import Path
import numpy as np

def load_scan(cache, i):
    cache = Path(cache)
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("intensity", "<f4"), ("t", "<u4"), ("ring", "<u2")])
    points = np.memmap(cache / "points.bin", mode="r", dtype=dtype)
    with np.load(cache / "frames.npz", allow_pickle=False) as frames:
        start, stop = frames["offsets"][i:i + 2]
        scan = points[start:stop]
        point_ns = frames["scan_ns"][i] + scan["t"].astype(np.int64)
    return scan, point_ns
```

- 激光 `/hesai/pandar`，`sensor_msgs/PointCloud2`，`PandarXT-32`，约 10 Hz。原布局小端 48 B，x/y/z 为 float32 位于 0/4/8，强度 float32 位于 16，绝对秒 timestamp float64 位于 24，ring uint16 位于 32。缓存 22 B 无填充，单位为米，保留强度和原始线号。前缀实测强度为 0 到 255 的整数值，线号为 0 到 31，无非有限坐标或强度。
- `header.stamp` 是扫描起点。按 `round((timestamp − header.sec) × 1e9) − header.nanosec` 得到缓存 `t`，沿正方向增加。保留亚微秒的首点偏移，绝对秒的浮点精度不等价于纳秒测量精度。第一扫起点为 `1649856227623466000` ns，首点强度 18、线号 0、偏移 969 ns，尾点强度 5、线号 31、偏移 100003019 ns。下一扫起点为 `1649856227723471000` ns，首点偏移 880 ns。不要把首点再次归零，也不要给扫描统一加 0.1 s。
- IMU `/alphasense/imu`，`sensor_msgs/Imu`，`imu_sensor_frame`，约 400 Hz。首条 `1649856227670770220` ns 晚于首扫开始。前缀完整覆盖的扫描下标为 1 至 228。首 300 个加速度样本均值约为 `[0.162, −0.006, −9.666]` m/s²，未翻转符号。标定文件中的重力向量属于标定姿态，不能替代本序列的实测初始化。
- 标定 `PandarXT-32.parent=imu`，按父系表达子系的姿态读 `q_xyzw=[0.7071068,−0.7071068,0,0]`。采用 `p_I = R_IL p_L + t_IL`，行主序 `R_IL=[0,−1,0, −1,0,0, 0,0,−1]`，`t_IL=[−0.001,−0.00855,0.055]` m。此旋转自逆，平移不能随意换向。没有从前缀重新估计毫米级平移。

## 真值与计分边界

- `exp18_corridor_lower_gallery_2_imu.txt` 为 IMU 原点六自由度真值，789 行，顺序 `t_s x y z qx qy qz qw`，对应 `T_WI`。范围 `1649856227.723471` 至 `1649856314.319139`，共 86.596 s，30 个间隔大于 0.15 s，最大缺口 1.300154 s。建议在已有真值时刻插值估计并披露有效覆盖，禁止用真值填满断档。若里程计表达激光原点，先按 `T_WI = T_WL T_IL⁻¹` 转换。
- 下载前缀中 222 条落入扫描起点范围的稠密真值，与最近激光起点距离均小于 0.24 µs。首条真值正好对应第二扫起点。若前端输出末点时刻，使用实际输出时间和各扫末点时间核对，按时间匹配，不按固定行号平移。
- 独立检查仅用于判断时间方向。对 216 个连续真值间隔（小于 0.15 s 且两端距 IMU 边界至少 0.25 s），比较 `log(R_iᵀR_{i+1})` 与原始陀螺仪三轴梯形积分。在 ±0.2 s 范围按 5 ms 取样，零偏移误差最小，角增量向量 RMSE 为 0.00522 rad。−0.1 s 和 +0.1 s 分别为 0.02095、0.02148 rad。零偏移误用逆旋转或 wxyz 得 0.03243、0.06905 rad。该积分为时序诊断近似，不能作为完整预积分精度结论。
- `*_imu_3dof.txt` 实际仅三行位置记录，读时间及第 2 至 4 列，尾部单位四元数不能用作姿态。首条时间与 `/Point_name` 中 P30 的记录吻合到微秒。前两条位置与最近稠密位置相差约 0.403、0.114 m，第三条比稠密轨迹结束晚 21.361 s。两种真值分别报告，不拼接或混合打分。

## 本机核验

数据卷 `audit/hilti/extracted/prefix` 的开读快照为 1,798,385,664 B，解压 1,643 个完整块，原包头声明 7,813 个块。缓存有 229 扫、9,130 条 IMU、13,705,346 点，首点相对时间 1 至 999 ns，末点约 99.027 至 100.758 ms。逐点核查见 `extracted/fields-prefix.log`，对时核查见 `extracted/gt-prefix.log`。

另从前缀保留前 15 扫及对应消息构造有尾索引的小样 `extracted/strict-fixture.bag`，实测严格模式成功提取 581 条 IMU 和 914,296 点。所有索引与前缀相同，20,114,512 B 点记录逐字节一致。对仍在下载的原始 `.bag.part` 直接运行严格模式会因缺少尾索引而拒绝，未发布输出目录。原始下载文件保持只读。

## 全包核验与运行期复核

后续从 [Hilti 官方数据仓库的固定修订](https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2022/tree/e62017f907007fdc5ab8c721842e4ae7359d7f49) 完成下载。原包 8,657,654,860 字节，SHA-256 为 `98373b52f207b9ace3914792b5604a6642f89441190cabca6acbaf1d17249280`，与发布方一致。全包通过严格检查，7,813/7,813 块，43,656 条 IMU，1,094 扫共 64,227,729 点。首扫缺开头 IMU，实际发布余下 1,093 扫。缓存保留全点，发布时按原下标每五点取一，扫描头时间不变，末点后交付整扫。五个图像话题和标记没有发给前端。

789 条稠密参考距最近扫描起点均小于 0.24 µs，结束时间比末扫起点早 22.599 s。全包 756 个连续间隔的角增量误差在零时差处最小，RMSE 0.002902 rad。偏移 −100 ms、+100 ms 分别得到 0.02870、0.02913 rad。控制点 P30、P7、P36 分别核对了原包标记时间。原始核查记录为 `extracted/gt-full.log` 与 `extracted/full/manifest.json`。

[接收端](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src/liv_publishers.cpp)在首扫前忽略 IMU。首条已覆盖扫描结束与下一条 IMU 只相隔约 99 µs，异步话题到达顺序可能变化。按原始 IMU 零起算的切片计算加速度均值模，`[61:97]` 为 9.66658，`[62:97]` 为 9.66723，分别吻合运行日志的两种初始化。未直接采集回调次序。另在首扫前后各留 80 ms 墙钟间隔，独立复放两对实验，原始传感器时戳、顺序和发布内容均不改变。分层结果见[主报告](REPORT.md)。复现时先检查 `IMU Initials` 日志，再匹配同初始化实验。
