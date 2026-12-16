# 共同测量短窗

## 提取前约定

固定 `00O` 首发轨迹，在有效时长 20%、50%、80% 处各取一个中心对称 6 秒区间。每 200 ms 选首个 MID360 原包，逐束按真实相对时刻截在 6 秒内。保留 0.5 到 12 m 的有限有效回波，按原行号等秩采样至多 8000 行，禁止由轨迹外推或通过缺测补点。覆盖三个已公开开发序列 Dynamic01、Dynamic03、Corridor02。三段独立，跨窗不构造连续时间观测。每个分支共用一套输入，避免各实验臂重建和保存完整地图。只验证在给定估计轨迹下的观测处理，无法据此判断定位收益。

## 数据定义

- 融合传感器输入来自 `runs/livo-replay-evidence/20261216-sensors/input_output_checksums.json` 追溯的 M3DGR 10 Hz MCAP，此处只读 `/livox/mid360/points`。原始包指送入 00O 的点消息，转换之前已舍去的字段不可恢复。逐序列 JSON 包含源 bag 登记摘要、实读 MCAP 摘要、轨迹与外参收据。此次未重算源 bag 摘要，不使用真值。
- 轨迹来自 `runs/livo-joint-frontend/20261216-closed-loop/matrix/{sequence}/00O/aft_mapped_to_init.tum`。按同目录冻结的 `frontend.yaml` 取 IMU 系下雷达外参。取点方式参照 `runs/livo-ghost-evidence/20261216-dense/source.py`，光心变换参照同目录 `beams.py`。使用整数纳秒，以首发起点为零在相对秒上插值位置和四元数。相邻位姿跨度大于 160 ms 时只保留准确落在轨迹节点上的测量。
- `stamp_ns`、`T_world_body`、`window`、`frame` 每帧一条，分别是包头纳秒、包头时刻 IMU 到世界的 4×4 齐次变换、从零计的短窗号与同主题原包号。世界系是各自首发轨迹的初始化参考系。帧 i 在扁平数组中对应 `offsets[i]:offsets[i+1]`。每段首包所在的时间格始于该段起点。
- `time_ns` 是包头加无符号 32 位纳秒偏移，`sample` 是原包内从零计的点序，`ring` 为线号，`lidar` 为原雷达系三维坐标。强度须有限且线号低于配置上限。以原始行号排序，**包内时刻并不单调**。需要按时间消费时按 `time_ns` 排序并保留 `sample`。时序窗口左闭右开。
- 设逐束位姿为 $(R,p)$，外参为 $(R_{IL},t_{IL})$，则世界光心 `origin` 为 $p+Rt_{IL}$，世界端点 `xyz` 为 $p+R(t_{IL}+R_{IL}z_L)$，距离单位为米。可用包头位姿的逆变换构造帧内去畸变局部坐标。相邻轨迹节点可包含观测后的状态，当前输入专用于离线条件比较，不能作为因果首发估计或独立真值。

## 本轮核验

原包候选数按选中消息中的全部行数统计。筛选后列包含量程、强度、线号、时间边界和插值可用性检查。三序列均有 3×30 帧，时间分格间隔约 200 ms，每个入选原包覆盖约 100 ms。

| 序列 | 原包候选行 | 筛选后 | 最终抽样 | 世界坐标独立复算最大差异，m |
|---|---:|---:|---:|---:|
| Dynamic01 | 1,799,904 | 1,670,409 | 720,000 | 4.39e−14 |
| Dynamic03 | 1,799,808 | 705,933 | 586,571 | 5.62e−14 |
| Corridor02 | 1,798,944 | 1,451,681 | 720,000 | 2.22e−14 |

边界用例 2/2 通过。逐包回查全部 2,026,571 束原值、线号及时间，按相对旋转向量独立复算全部包头位姿和每帧五个抽样光心与端点。差异仅衡量代码一致性，不反映真实标定和定位误差。三份输入文件与收据、日志共约 141.2 MiB。原始输入位于数据卷的 `runs/livo-map-belief/20261217-foundation/inputs`。

## 复现

在本地工作树根，系统 Python 3.12、ROS 2 Jazzy、NumPy、SciPy 和 PyYAML 环境中执行。将 `ROS_PREFIX` 设为 ROS 安装前缀，选择一个未使用的输出目录。脚本只读共享输入，重新提取无需旧地图文件。

```bash
set -eo pipefail
data="$(sed -n 's/^PROJECT_DATA_ROOT=//p' .env.local)/embodied-navigation"
findmnt -T "$data"
df -h "$data"
source "$ROS_PREFIX/setup.bash"
export PYTHONPATH="src:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out="$data/runs/livo-map-belief/$(date -u +%Y%m%dT%H%M%SZ)/inputs"
e=experiments/livo-map-belief
taskset -c 3 python3 -B "$e/test_extract.py"
taskset -c 3 python3 -B "$e/extract.py" "$data" "$out"
taskset -c 3 python3 -B "$e/test_extract.py" --verify "$data" "$out"
```
