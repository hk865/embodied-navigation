# Dynamic01 冻结父回放对照

按[原回放流程](../temporal-visibility/REPORT.md)编译、回放并用 `eval_visibility_replay.py --require-window` 评分。保留 ROS 2 Jazzy 的 Python 路径。令 `capture` 为新回放目录，`scores` 为对应的评分目录。下面的 `comparison.json` 必须是新文件。

```bash
source .env.local
source /opt/ros/jazzy/setup.bash
base="$PROJECT_DATA_ROOT/embodied-navigation/runs/temporal-visibility/livo-paired"
PYTHONPATH="$PWD/src:$PYTHONPATH" python3 -B experiments/adaptive-voxel-surfaces/compare.py \
  --reference "$base/window_capture" --reference-metrics "$base/window/metrics.json" \
  --candidate "$capture" --candidate-metrics "$scores/metrics.json" \
  --output "$scores/comparison.json"
```

## 读数

- 对照要求前端与相机 YAML、评分协议、外参摘要相同。激光里程计、视觉后验、导航点云和两种中心帧点云按各自消息头纳秒戳严格配对。位姿差取未对齐的原始世界系数值。点数和按点排列的 XYZ 摘要分开比较，重排也会改变摘要。
- `verified_surfaces` 发布于地图提交时，时间与中心帧不同。只在双方共同快照比较，报告各自独占快照数。按世界系质心的三维坐标分别除以 0.5 米并向下取整。`cells` 为有质心的格，`multi_cells` 为至少两个质心的格，`textured_cells` 为至少一个质心的纹理观测数非零的格。`textured_multi_cells` 为后两者交集。`views` 是当时保留的观测数总和。
- `last_common` 是末个共同快照，`mean` 按共同快照等权平均，`peak` 逐列取最大，`cumulative` 为全程不同格的并集大小。位置偏移可使同一表面跨格。若 `identical_pose_history=false`，对照含轨迹变化的影响。
- `retained` 用相邻共同快照的同类格交集计数之和除以前帧同类格数之和。`sustained_1s` 从每个共同快照到首次满一秒的共同快照取全程交集，再按起始格数加权。相邻时差大于 0.5 秒时断开，两者均不跨越断流。零分母对应 `null`。这种留存反映地图快照连续性，不具备表面身份跟踪或逐帧重观测含义。
- 已发布质心没有法向、对象身份或逐面真值。多面格数量、覆盖和留存不能单独证明几何分离正确或动态点被清除。

程序自检使用冻结父数据独立读取两遍，另用小样例检查负坐标落格、同格多面、时间中断及位姿变化。日志、输入摘要和断言位于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/adaptive-voxel-surfaces/paired/compare-check/` 下的 `check.log`、`manifest.json` 和 `check.py`。
