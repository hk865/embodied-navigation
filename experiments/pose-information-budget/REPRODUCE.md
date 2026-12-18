# 复评、复现和收据

在 `exp/pose-information-budget` 工作树根目录执行。父提交为 `66c3291`，归档的 `worktree.patch` 含本地新增文件。已有配置、数据卷、ROS 2 Jazzy 和 Python 3.12 环境与首次回放相同。所有命令从 `.env.local` 读取数据根，先检查挂载与容量。本机归档约 22 GiB，无外部备份。

## 从既有输出复评

无需 ROS、原始点云或相机。安装 NumPy、SciPy、PyYAML，保留数据卷上的参考与实验输出。每次复评均写入新的 `rescore-*` 子目录。

```bash
source .env.local
findmnt -T "$PROJECT_DATA_ROOT"
df -h "$PROJECT_DATA_ROOT"
tool=experiments/pose-information-budget/replay.sh
bash "$tool" score 20261216-mars-hk01
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p 'test_budget_replay.py'
```

[评分模块](../../src/embodied_navigation/localization_mapping/budget_score.py)检查输入摘要、倍速、进程状态。每组保存 `frontend.yaml`、`frontend.log`、`receipt.json`、`poses.tum`。轨迹为在线 IMU 原点的 TUM 格式，四元数 xyzw。收据的 `complete_input_and_output` 只说明计划数据已发送、有输出且进程成功退出。跟踪状态另看尾部缺口、拒绝计数、控制点和逐条输出。

## 从冻结的输入和配置重新构建

[回放入口](replay.sh)使用数据卷既有的原版和统一前端模板，来源为 `runs/unified-map-live-frontend/m3dgr_d03`。依赖两个既有 ROS 安装前缀，见脚本中 `dep`、`dyn`。在新机器上需按工作区构建相同依赖。先将 `ROS_SETUP` 指向 Jazzy 的 `setup.bash`，给下列运行选择可用 CPU 和空闲本机 ROS 域。示例按顺序执行，可分配不同域与互不相交的 CPU 分组并行。不要复用旧输出名。

```bash
set -e
tool=experiments/pose-information-budget/replay.sh
id="budget-$(date -u +%Y%m%dT%H%M%SZ)"
export ROS_SETUP
bash "$tool" build "$id"
for dataset in mars hilti m3dgr; do
  for arm in A B C1 C2; do
    bash "$tool" run "$id" "$dataset" "$arm" 0-3 90
  done
  if [[ $dataset != mars ]]; then
    bash "$tool" run "$id" "$dataset" slots 0-3 90
  fi
done
for arm in A B C1 C2 slots; do
  bash "$tool" run "$id" hilti "$arm" 0-3 90 "repeat$arm"
done
for tag in midrange highrange; do
  bash "$tool" run "$id" hilti C2 0-3 90 "$tag"
done
for arm in B C2; do
  for tag in "spaced$arm" "spaced${arm}copy"; do
    bash "$tool" run "$id" hilti "$arm" 0-3 90 "$tag"
  done
done
bash "$tool" score "$id"
```

- MaRS 采用[第三方 MCAP 镜像](https://huggingface.co/datasets/DapengFeng/MCAP/tree/579b47b2fef6b478dbd59947826ed27761bcdb60/mars_lvig/HKairport01)的既有 CDR 缓存。冻结的时差校验见 [CLOCK](CLOCK.md)。`fixedA/B/C1/C2` 使用最初的库，`diagB/C1` 在增加日志后重跑。四份 B 和 C1 轨迹逐字节相同。上面的脚本统一重建含诊断的库，保留对应输出名称。
- Hilti 原包下载和转换见 [HILTI](HILTI.md)。归档的前四组使用逐项读取 NPZ 的版本，后续改为一次读入元数据。发布摘要核对相同。脚本复跑使用一次读入版本。控制点与稠密参考分开计。
- M3DGR 复用 `cache/slam_baselines/M3DGR_Dynamic03/sensors_livo_10hz_mcap` 及 `gt.tum`。`slow*` 是 0.42 倍速。失败的 `d03*` 和 `mars*` 单独保留。回放包时长分别小于 300 和 150 秒的上限（Dynamic03 和 Hilti），不向尾部补消息。
- `hilti-pair-a/b` 与 `hilti-init-a/b` 按本次实测的初始化排列。其他机器或复跑的交付顺序可能不同。必须核对 JSON 中 `diagnostics.*.imu_initial_printed`，分组不一致时重新组合评分，不能照搬组名作为同初始化证据。调试打印一致也不保证所有状态位相同。独立重放首扫间隔实验采用 `--first-scan-spacing-ms 80`。
- 构建、数据卷和 Python 测试收据见 `manifest.json`、`qa/`。首次编译和中间调试产物保留供追溯。归档的测量结果以主报告指定的正式复评输出为准。

原始脚本副本在 `qa/hilti_extract.py` 和 `qa/mars_clock_check.py`，整理后的复查清单位于 `qa/rechecked-hilti/manifest.json` 和 `qa/rechecked-clock-final.json`。另有 `qa/plot_hilti.py` 使用归档轨迹生成末段位移图，依赖 Matplotlib 与 Noto Sans CJK 字体。
