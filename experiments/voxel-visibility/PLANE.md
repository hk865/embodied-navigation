# 八叉树叶面的原生清退对照

2026-12-14，`exp/voxel-visibility`。将[同一合成点列](compare_planes.cpp)分别链接 A 至 D 实际回放构建的 `liblive_frontend_core.so`。使用 `ldd` 核实每次加载本组安装目录的库，重复运行的 CSV 逐字节一致。

**D 在四种应撤销的情况下都清退了对应叶面，同时保留了两个仍有观测的墙面。** B 和 C 解除了邻格保护，却都误删了这两面墙。七个确定性构造只验证清退路径，不能替代真实场景的动态分割、误删率或轨迹评测。

## 体素退役和前端失效分开计

下表每格为首次「体素退役 / 叶面失效」的帧号，以物体离开或被遮挡后的首帧为 1。横线表示后续 20 帧均未发生。体素退役取前端 `retired_cells_` 首次非零，本夹具中只有原前景体素可能腾空。叶面失效直接读 `plane_ptr_->is_plane_`，不使用日志替代。

| 预置叶面及后续观测 | 应清叶面 | A 原始 `be01f89` | B 去邻格保护 `a07dd89` | C 完整穿空 `ba9203a` | D 逐面复核 `98a444d` |
|---|---|---|---|---|---|
| 15 点，回波远 3 米 | 是 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| 65 点冻结，回波远 3 米 | 是 | 3 / — | 3 / — | 3 / — | 3 / 3 |
| 15 点，回波远 0.25 米 | 是 | — / — | — / — | 3 / 3 | 3 / 3 |
| 65 点冻结，回波远 0.25 米 | 是 | — / — | — / — | 3 / — | 3 / 3 |
| 邻格墙面仍可见 | 否 | — / — | 3 / 3 | 3 / 3 | 3 / — |
| 同格墙端仍可见 | 否 | — / — | 3 / 3 | 3 / 3 | 3 / — |
| 被更近的物体遮挡 | 否 | — / — | — / — | — / — | — / — |
| 叶面判断正确数 | | 4/7 | 2/7 | 3/7 | 7/7 |

## 观测条件和解释

- 固定世界坐标，单位米，10 Hz。传感器在 (0.125, 0.125, 0.125)，原前景小块中心为 (2.125, 0.125, 0.125)。先命中 6 帧，再对照 20 帧。原前景每帧 24 个点。远、近背景的 x 分别为 5.125 和 2.375，遮挡物为 1.125。
- 由真实 `VoxelOctoTree::init_octo_tree` 先对 15 或 65 个支撑点拟合一个叶面，冻结上限 50。随后调用真实 `VoxelMapManager::SeparateDynamicAndStaticPoints`。各帧只允许动态核和清退过程更新状态，未调用前端定位、VIO 或新点写入，避免改变支撑点数。四组均采用同样的 0.5 米前端根格和 0.25 米动态格。
- 两个保墙样例中，预置叶面为 x 等于 2.125 的有限墙片，前景占据其旁边空隙。邻格墙面的 y 范围为 0.255 至 0.325，同格墙端为 0.15 至 0.29。每帧另有 24 个真实墙点，y 范围为 0.268 至 0.288。前景移开后，射线穿过空隙打到远背景。应清的是该处的历史占用，墙面仍应参与下次匹配。
- [D 的逐面复核](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/include/fast_livo2_core/core/plane_retirement.hpp)要求清退格的首尾两次实测射线穿过同一叶面。交点须位于该动态格、叶边界和切向三倍标准差椭圆内，回波须沿法向越过噪声余量。质心不在本格、候选不唯一或同根格仍有支持该面的回波时保留。清退后原地重置叶面、清空旧样本并重新允许拟合。
- 另用 [D 的独立断言](test_plane_retirement.cpp)验证同一帧、跨标定、无效位姿、遮挡、支撑之外和近处回波均不得触发清退。模拟的 70 点冻结叶清退后可仅从 6 个新点重新拟合。含两个子叶的 9 帧分流案例只在穿空第 3 帧停用目标，保留背景叶。全部断言通过。
- 这组实验采用根格与动态格对齐的配置。D 只在体素归档事件发生时复核，错过该时刻或无法唯一关联到叶面仍可能保留残影，不能由这七个样例推断所有已归档体素的叶面均会同步消失。

## 复现

先按[主报告](REPORT.md)完成四组 ROS 构建。以下命令使用本次数据卷的构建目录、已冻结的 ROS 环境和一个新的输出目录。

```bash
source .env.local
root="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$root"
df -h "$root"
run="$root/runs/voxel-visibility/abcd"
source "$run/setup.sh"
ep=experiments/voxel-visibility
out=$(mktemp -d "$run/planes/repeat-XXXXXX")
bash "$ep/check_planes.sh" "$run/D" "$out/verified"
for arm in A B C D
do
    bash "$ep/check_planes.sh" "$run/$arm" "$out/$arm" "$ep/compare_planes.cpp" > "$out/$arm.csv"
    cmp "$run/planes/$arm.csv" "$out/$arm.csv"
done
```

原始结果保留于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/voxel-visibility/abcd/planes/`，包括 `manifest.json`、四份 CSV、`verified.log` 和各组实际加载库的路径记录。
