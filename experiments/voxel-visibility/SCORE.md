# Dynamic01 在线定位与分流对照

在运行 ROS 2 Jazzy 的本分支工作树根目录执行。每一臂包含 `capture/frontend.yaml`、`capture/camera.yaml`、`capture/frontend.log` 和 `capture/output` 下的完整 MCAP。调用者选取要对照的运行目录，末级名称用作臂名，顺序中第一臂提供时戳及配置基准。E 使用完整的 `clean/E`，排除首次未完成的 `E`。

```bash
source .env.local
source /opt/ros/jazzy/setup.bash
root="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$root"
df -h "$root"
run="$root/runs/voxel-visibility/abcd"
out=$(mktemp -d "$run/score-XXXXXX")
export TMPDIR="$out" ROS_LOG_DIR="$out/roslog"
PYTHONPATH="$PWD/src:$PYTHONPATH" python3 -B experiments/voxel-visibility/score.py \
  --truth "$root/cache/slam_baselines/M3DGR_Dynamic01/gt.tum" \
  --calibration "$root/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json" \
  --output "$out/summary.json" --runs "$run"/{A,B,C,D} "$run/clean/E"
```

## 配对与评分

- [评分脚本](score.py)逐话题按录包原顺序检查采集纳秒戳严格递增，核对坐标系和里程计有效性。激光里程计、匹配点云、动态点云及日志的 1,748 条记录必须逐帧同戳，空动态帧也须发布。视觉后验覆盖前 1,747 个激光时刻，末尾仅有激光。各臂的采集时戳和两份配置的字节摘要必须一致。比较在整数纳秒域完成，汇总中的时戳摘要对完整的激光时戳列按小端有符号 64 位计算 SHA-256。
- 在线得分使用视觉更新后的 `/post_vio_odometry`，复用[项目评分器](../../src/embodied_navigation/localization_mapping/backend/baseline_benchmark.py)的 TUM 导出、`causal_online` 和 `strict` 协议。只在评分阶段读取真值及 Dynamic02 独立外参。要求 1,747 个后验时刻全部配对真值，保留发散状态。匹配数与整个真值文件的时间或路径覆盖百分比采用不同分母。
- `ate_mm` 是全程 SE(3) 刚体对齐的三维位置 RMSE。按真值累计路径配对，`rpe_1m_mm` 是 1 米区间的相对位姿平移 RMSE，`rpe_pairs` 为有效区间数。均不做尺度拟合。每臂目录保留 `frontend.tum`、完整 `metrics.json` 和 `frames.csv`，跨臂摘要见 `summary.json`。

## 体素分流与耗时

- `rows` 是末轮点面行数，按采集时戳与 `/cloud_effected` 点数核对。`used` 只计末轮求解中加权雅可比列非零的行。`dynamic` 是同帧状态更新后被分流为动态的点数，逐帧与 `/dynanav/slam/dynamic_cloud` 核对。
- `conflict` 按同帧源点下标统计 `used` 与 `dynamic` 的交集。无需近邻容差，避免把更新前后的世界系坐标差当作不同源点。在本组实验中未启用外部动态框，求解和分流之间源点表保持对齐。`conflict_over_used_pct` 与 `conflict_over_dynamic_pct` 用各自全程累计数作分母，零分母记空值。前者表示参与匹配后又被本臂标记为动态的比例，后者表示本臂动态标签中有多少参与末轮匹配。分流策略会改变标签集合，两个比例均不能作为真实动态误用率或召回率。
- `retired` 计动态核输出的体素退役事件，`evicted` 计前端平面清退数量，两项不必一一对应。重复位置可多次出现。缺少逐点身份和静态真值，仅从这两项无法判断误删或残影。
- `split_ms` 覆盖 `SeparateDynamicAndStaticPoints`。计时 `lio_ms` 从去畸变点云准备好后的配准准备阶段开始，到本帧地图写入结束，包含分流，不含后续滑图及视觉更新。均报告逐帧耗时的均值、中位数和第 95 百分位，受并发负载影响。
