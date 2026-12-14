# 多传感器重投影第一轮审查与独立复算

2026-12-15 本地 `exp/multisensor-reprojection`，基于 `exp/unified-surface-observation @ 7e4bc58` 的未提交差异。评测对象为 `M3DGR_Dynamic01` 已冻结的真实观测流。保留数据卷原件，在临时目录分别运行原二进制和修正后二进制。以下主结果采用修正后口径，原件六表见附录。

**结论**　四组联合损失均为同体素基线更低。在线位姿、`verified_or_active` 下，基线为 3.5822，DDA 为 5.4830。若对相同几何下的全部遮挡免罚，DDA 会降至 2.1983。仅激光首命中与远回波冲突就贡献 3.2848。DDA 在视觉上正确拦下 65,578 个合成遮挡，无法抵消激光代价。保留为离线对照，按实验分支流程建议归档，暂不推广为默认匹配器。

## 1. 因果性与物理核查

- `HeldOutPredictionEvaluator::process_frame` 先调用只读回调，再执行 `ingest_frame`。各组合独立重建台账，时刻 t 的候选面、几何、协方差、生命周期、退役叠层与参考块均取自截至 t−1 的台账。参考块还须满足 `stamp_ns < frame.stamp_ns`。参考位姿下的支撑重定位也在预测之后入账。双模式前缀、当前帧及未来帧扰动测试覆盖该顺序。
- 这项因果保证限定在地图。两模式均给定当前位姿、静态标记、射线方向、相机参数和曝光。`SameVoxelNearest` 按实测端点体素与槽位查历史面，具有距离信息优势。`PredictiveOcclusionDDA` 从射线逐格找首面，实测端点用于生成探针、识别异面与计算残差。当前灰度采样和当前点云法向用于评分。在线位姿含当前帧估计，参考位姿通过 `Dynamic02` 独立标定与全轨迹刚体对齐获得。因此不能声称在未知当前观测、未知位姿下盲预测，或称参考臂在线因果。
- 修复两个射线原点。目标相机中心由 $T_{CW}=(R,t)$ 得 $o_W=-R^\top t$。激光用 $o_W=T_{WI}o_I$，从预热期起冻结首条外参有效的命中射线原点，不用自由射线或未来帧补值。缺少有效命中外参时沿用惯导原点假设。该流首帧已有 512 条命中射线，152 帧共 77,824 条命中射线均与冻结外参 $(-0.011,-0.02329,0.04412)$ m 一致。该口径假设刚性安装、点已在帧坐标系表示，未恢复逐束发射时刻的运动。
- 射线 $p=o+td$ 与平面 $n^\top(p-c)=0$ 相交，单位方向和法向给出 $r^{pred}=t=n^\top(c-o)/(n^\top d)$。激光要求 $0.3\le t\le20$ m、$|n^\top d|\ge0.2$。DDA 按距离遍历 0.5 m 体素，交点须在当前分段、锚定体素及切向圆盘内。同格所有可用槽位取最小有效距离，命中后结束搜索。两模式使用相同过滤与求交约束。
- 令 $P=I-nn^\top$，圆盘条件为 $\|P(p-c)\|^2\le9\,\mathrm{tr}(P\Sigma_{raw})/2$。当前切向先验为每轴 0.02 m²，半径约 0.4243 m。该模型用两轴平均方差，未拟合各向异性椭圆。`Active` 跟踪协方差的 4 倍膨胀只进入不确定度，避免扩大表面。
- 固定方向、法向及位姿时，$\partial t/\partial c=n^\top/(d^\top n)$。假设独立测距噪声，$\sigma_{r,pred}^2=0.03^2+(n^\top\Sigma_W n)/(d^\top n)^2$，$\Sigma_W$ 取跟踪协方差。$r_L=r_{obs}-t$，$\mathrm{NIS}=r_L^2/\sigma_{r,pred}^2$。这是一阶条件模型，未含姿态、法向或时钟误差。跨面 NIS 偏大，未验证概率校准。
- $r_N=1-|n_{obs}^\top n_{pred}|$ 消除法向符号歧义，数值截至 [0,1]。当前静态点在 0.3 m 邻域按遍历顺序最多取 24 点，至少 6 点，通过平面性筛选后计算 PCA 法向。只统计可见且有法向的探针。修正 P95 的分桶尺度，取 201 个等宽桶中累计达到 95% 的桶上界。
- 视觉每帧最多 256 个历史候选。参考中心射线与平面的交点须在锚定体素、切向支撑和目标视野内，失败保留为未匹配。深度为目标光心到该点的欧氏距离。按块中心判断遮挡，逐像素平面重投影、双线性采样、曝光补偿。`photometric_rmse` 为各块灰度 RMSE 的均值，`pixel_rmse` 为全部采样像素的灰度 RMSE。没有稠密深度真值、像素坐标误差或逐像素遮挡验证。

## 2. 遮挡与联合计分

预测只接受异面且严格满足 $t_{occ}<t_{ref}-0.25\,\mathrm m$ 的前景，等号可见。激光用实测距离作参照，视觉用目标相机至参考交点的距离并排除目标面。视觉合成真值以 1 m 粗格与包围盒枚举候选，在全局区间验交。它与预测共用历史地图、遍历基础函数及几何判据，检验两种候选搜索的一致性。100% 只适用于可计算的合成真值，不能外推真实场景遮挡准确率。真值字段只参与评分。

- $E=(\sum L_L+\sum L_V)/(N_L+N_V)$，每条探针计一次，遮挡、未匹配和未知均留在分母。激光无命中计 25，所有命中含遮挡冲突均计 $\min(\mathrm{NIS},25)$。`lidar_occluded_loss_sum` 已包含在 `lidar_loss_sum` 中。`explained_pct` 包含冲突，仅表示有几何命中。覆盖率为可见命中数除以全部激光探针。激光 MAE、偏差、RMSE 和未截断 NIS 仅统计可见命中。
- 视觉只有真阳性使用 `occluded_penalty=0`。误拦、漏拦、真值未知或未匹配均计 25，重叠原因只计一次。其余计 $\min(\mathrm{RMSE}_{块}^2/(6^2+\sigma_{ref}^2),25)$。视觉采样统计包含基线采到的漏拦块。`diagnostic_zero_cost_joint` 在相同新几何下模拟旧的遮挡全免、漏拦按采样计分，仅供反事实核对。
- 视觉拦截率分母为全部视觉探针，分子为预测遮挡数。混淆矩阵只含 `truth_available`。准确率、召回率、精确率分别为 $(TP+TN)/N_{有效}$、$TP/(TP+FN)$、$TP/(TP+FP)$。零分母报告 0。按下表四组顺序，真值不可用数为 46,662、46,166、82,194、81,031。两模式每组总探针数、真值数及最终台账状态一致。
- 双墙合成场景含 12 条远回波与 9 个视觉块。DDA 拦截 6 块，TP=6、FP=FN=0，基线漏拦 6 块。DDA 的 $E=12\times25/21$，基线 $E=6\times25/21$。相同纹理不能消除漏拦代价。测试另覆盖平移与旋转外参、预热后无射线帧、阈值等号及两侧、无支撑中心、法向与斜入射方差。

## 3. 修正后八组独立复算

`official_scorable=true`、`diagnostic_mode=false`、`manifest.verified=true`。流观察 1,748 帧，中止 1 帧，入账 1,747 帧，预热 5 帧，评测 1,742 帧。核读流中帧序与时间戳严格递增，40,776 个视觉块均与所属帧时间戳及关键帧编号相符。激光 16,795,469 点，步长 1，预热后每组 16,741,221 个静态探针。自由射线 3,062 条。摘要仍有 1 条退出时待投递的前景退役通知。未限容或裁剪保留半径。

逐组复算三态总数、同面与跨面加权误差、覆盖率、拦截率、混淆矩阵和联合损失。DDA 四组中，基线视觉损失和减去 DDA 视觉损失和均等于 $25\,TP$，正式 E 减去免罚诊断值均等于激光遮挡损失和除以总探针数。各项先用未舍入值计算。平均耗时含建索引、法向和合成真值，整组墙钟还含读流、入账和汇总。

### 联合损失分解

| 模式 | 位姿 / 状态子集 | 总探针 | 激光损失和 | 其中激光遮挡 | 视觉损失和 | 全部遮挡免罚诊断 | 正式 E |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 17,167,283 | 56,606,446.19 | 0.00 | 4,890,733.26 | 3.5249 | 3.5822 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 17,167,283 | 90,877,737.26 | 56,390,549.31 | 3,251,283.26 | 2.1983 | 5.4830 |
| SameVoxelNearest | online_pose / verified_only | 17,164,784 | 60,919,682.46 | 0.00 | 4,651,309.85 | 3.7757 | 3.8201 |
| PredictiveOcclusionDDA | online_pose / verified_only | 17,164,784 | 85,996,031.67 | 45,597,869.07 | 3,351,384.85 | 2.5488 | 5.2053 |
| SameVoxelNearest | ref_pose / verified_or_active | 17,155,979 | 145,199,284.12 | 0.00 | 5,211,540.10 | 8.7199 | 8.7673 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 17,155,979 | 166,020,207.76 | 75,769,382.36 | 3,861,015.10 | 5.4857 | 9.9022 |
| SameVoxelNearest | ref_pose / verified_only | 17,153,275 | 150,880,861.20 | 0.00 | 4,982,821.92 | 9.0503 | 9.0865 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 17,153,275 | 159,796,166.72 | 60,238,415.89 | 3,923,471.92 | 6.0327 | 9.5445 |

### 联合损失与耗时

| 模式 | 位姿 / 状态子集 | 联合损失 `E` | 平均预测耗时 (ms/frame) | 整组墙钟 (s) |
| --- | --- | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 3.5822 | 8.59 | 18.570 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 5.4830 | 11.86 | 24.659 |
| SameVoxelNearest | online_pose / verified_only | 3.8201 | 9.15 | 20.111 |
| PredictiveOcclusionDDA | online_pose / verified_only | 5.2053 | 11.80 | 24.446 |
| SameVoxelNearest | ref_pose / verified_or_active | 8.7673 | 8.34 | 18.205 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 9.9022 | 12.34 | 25.625 |
| SameVoxelNearest | ref_pose / verified_only | 9.0865 | 8.49 | 18.789 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 9.5445 | 12.01 | 24.648 |

### 激光测距

| 模式 | 位姿 / 状态子集 | probes | VisibleHit | Occluded | Unmapped | coverage | explained | MAE (m) | bias (m) | RMSE (m) | NIS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 16,741,221 | 14,651,973 | 0 | 2,089,248 | 87.52% | 87.52% | 0.0202 | +0.0013 | 0.0382 | 0.3079 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 16,741,221 | 13,540,061 | 2,308,048 | 893,112 | 80.88% | 94.67% | 0.0546 | -0.0288 | 0.3211 | 65.5992 |
| SameVoxelNearest | online_pose / verified_only | 16,741,221 | 14,477,066 | 0 | 2,264,155 | 86.48% | 86.48% | 0.0201 | +0.0012 | 0.0379 | 0.3064 |
| PredictiveOcclusionDDA | online_pose / verified_only | 16,741,221 | 13,777,312 | 1,868,275 | 1,095,634 | 82.30% | 93.46% | 0.0586 | -0.0330 | 0.3395 | 73.9940 |
| SameVoxelNearest | ref_pose / verified_or_active | 16,741,221 | 11,297,085 | 0 | 5,444,136 | 67.48% | 67.48% | 0.0544 | +0.0038 | 0.0767 | 0.8126 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 16,741,221 | 11,941,117 | 3,328,956 | 1,471,148 | 71.33% | 91.21% | 0.1676 | -0.0781 | 0.5512 | 96.1949 |
| SameVoxelNearest | ref_pose / verified_only | 16,741,221 | 11,061,137 | 0 | 5,680,084 | 66.07% | 66.07% | 0.0547 | +0.0038 | 0.0770 | 0.8084 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 16,741,221 | 12,160,767 | 2,704,021 | 1,876,433 | 72.64% | 88.79% | 0.1790 | -0.0887 | 0.6336 | 126.6803 |

### 可见激光按表面拆分

| 模式 | 位姿 / 状态子集 | 同面命中 | 同面占比 | 同面 MAE / RMSE / NIS | 跨面命中 | 跨面占比 | 跨面 MAE / RMSE / NIS |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| SameVoxelNearest | online_pose / verified_or_active | 14,651,973 | 100.00% | 0.0202 / 0.0382 / 0.3079 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 12,162,226 | 89.82% | 0.0188 / 0.0352 / 0.2821 | 1,377,835 | 10.18% | 0.3701 / 1.0012 / 642.1569 |
| SameVoxelNearest | online_pose / verified_only | 14,477,066 | 100.00% | 0.0201 / 0.0379 / 0.3064 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | online_pose / verified_only | 12,361,845 | 89.73% | 0.0188 / 0.0350 / 0.2833 | 1,415,467 | 10.27% | 0.4059 / 1.0541 / 717.7394 |
| SameVoxelNearest | ref_pose / verified_or_active | 11,297,085 | 100.00% | 0.0544 / 0.0767 / 0.8126 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 7,576,879 | 63.45% | 0.0584 / 0.0800 / 0.8482 | 4,364,238 | 36.55% | 0.3571 / 0.9056 / 261.7291 |
| SameVoxelNearest | ref_pose / verified_only | 11,061,137 | 100.00% | 0.0547 / 0.0770 / 0.8084 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 7,764,801 | 63.85% | 0.0588 / 0.0802 / 0.8416 | 4,395,966 | 36.15% | 0.3913 / 1.0485 / 348.9550 |

### 可见激光的法向残差

| 模式 | 位姿 / 状态子集 | 样本数 | 覆盖（占 VisibleHit / 占全部探针） | 均值 | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 12,810,485 | 87.43% / 76.52% | 0.0172 | 0.0796 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 11,821,901 | 87.31% / 70.62% | 0.0216 | 0.0945 |
| SameVoxelNearest | online_pose / verified_only | 12,660,134 | 87.45% / 75.62% | 0.0170 | 0.0796 |
| PredictiveOcclusionDDA | online_pose / verified_only | 12,015,726 | 87.21% / 71.77% | 0.0221 | 0.0995 |
| SameVoxelNearest | ref_pose / verified_or_active | 10,070,329 | 89.14% / 60.15% | 0.0173 | 0.0647 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 10,391,515 | 87.02% / 62.07% | 0.0289 | 0.1244 |
| SameVoxelNearest | ref_pose / verified_only | 9,866,652 | 89.20% / 58.94% | 0.0171 | 0.0647 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 10,581,898 | 87.02% / 63.21% | 0.0290 | 0.1244 |

### 视觉块

| 模式 | 位姿 / 状态子集 | probes | VisibleMatched | Occluded | Unmatched | 覆盖率 | 光度 RMSE | 像素 RMSE | ZNCC | NIS | 预测深度 (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 426,062 | 357,205 | 0 | 68,857 | 83.84% | 26.4210 | 41.6917 | 0.31251 | 12.7809 | 4.0683 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 426,062 | 294,587 | 65,578 | 65,897 | 69.14% | 23.8138 | 38.2807 | 0.32518 | 10.7751 | 3.7522 |
| SameVoxelNearest | online_pose / verified_only | 423,563 | 355,198 | 0 | 68,365 | 83.86% | 26.4798 | 41.7424 | 0.31066 | 12.8119 | 4.0628 |
| PredictiveOcclusionDDA | online_pose / verified_only | 423,563 | 305,735 | 51,997 | 65,831 | 72.18% | 24.3828 | 39.0527 | 0.31937 | 11.2141 | 3.8431 |
| SameVoxelNearest | ref_pose / verified_or_active | 414,758 | 315,731 | 0 | 99,027 | 76.12% | 26.4724 | 41.9957 | 0.29957 | 12.9679 | 3.9180 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 414,758 | 264,013 | 54,021 | 96,724 | 63.65% | 23.8933 | 38.1388 | 0.30404 | 10.6954 | 3.7020 |
| SameVoxelNearest | ref_pose / verified_only | 412,054 | 314,230 | 0 | 97,824 | 76.26% | 26.4784 | 42.0213 | 0.29941 | 12.9838 | 3.9109 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 412,054 | 273,684 | 42,374 | 95,996 | 66.42% | 24.3801 | 38.9240 | 0.30248 | 11.1403 | 3.7583 |

### 视觉遮挡与合成真值

| 模式 | 位姿 / 状态子集 | 拦截数 | 拦截比例 | 真值总数（可用） | 真值遮挡 | TP | FP | FN | accuracy | recall | precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 0 | 0.00% | 379,400 | 65,578 | 0 | 0 | 65,578 | 82.7153% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 65,578 | 15.39% | 379,400 | 65,578 | 65,578 | 0 | 0 | 100.0000% | 100.0000% | 100.00% |
| SameVoxelNearest | online_pose / verified_only | 0 | 0.00% | 377,397 | 51,997 | 0 | 0 | 51,997 | 86.2222% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | online_pose / verified_only | 51,997 | 12.28% | 377,397 | 51,997 | 51,997 | 0 | 0 | 100.0000% | 100.0000% | 100.00% |
| SameVoxelNearest | ref_pose / verified_or_active | 0 | 0.00% | 332,564 | 54,021 | 0 | 0 | 54,021 | 83.7562% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 54,021 | 13.02% | 332,564 | 54,021 | 54,021 | 0 | 0 | 100.0000% | 100.0000% | 100.00% |
| SameVoxelNearest | ref_pose / verified_only | 0 | 0.00% | 331,023 | 42,374 | 0 | 0 | 42,374 | 87.1991% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | ref_pose / verified_only | 42,374 | 10.28% | 331,023 | 42,374 | 42,374 | 0 | 0 | 100.0000% | 100.0000% | 100.00% |

## 4. 输入与产物核验

输入路径相对于 `$PROJECT_DATA_ROOT/embodied-navigation/`。清单记录采集基于 `3f4555a` 的工作树，当前审查基线为 `7e4bc58`。对齐使用 52,134 个真值位姿，估计轨迹 1,748 个位姿全部匹配。归档、两次复算与第一阶段的参考轨迹逐字节相同。

| 输入 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `runs/unified-surface-observation/m3dgr_d01/observations.umcobs` | `1,521,311,971` | `9316eb3d2013eda3ffaaf2609a1f576906d199b4ba9051e9a29808a83b941552` |
| `runs/unified-surface-observation/m3dgr_d01/observations.umcobs.summary.json` | `1,361` | `af0dcf68f576375f6caeff193336bd7ab429a3e4c9a4d61c4c8497c4ca8f50ab` |
| `runs/unified-surface-observation/m3dgr_d01/aft_mapped_to_init.tum` | `149,547` | `f78df46e5d865ccf4f66e565e805c8123f69ccedaa14f4495ee057e70c0c25bf` |
| `runs/unified-surface-observation/m3dgr_d01/post_vio_odometry.tum` | `149,956` | `693c74ef1e6bff4c87ff13af1a7a40d4e504e1e7effc169ebb1b70f296108a10` |
| `runs/unified-surface-observation/m3dgr_d01/run_manifest.json` | `1,920` | `46200218298e5a8c64c12f4e3c899bed685182fd0271aac3429e899b7098c0d0` |
| `runs/unified-surface-observation/m3dgr_d01/frontend.frozen.yaml` | `3,214` | `291fa2cea7dc20c2c08fb714f9ed70f9a23d990ea9c624949ee9e179e8cc5854` |
| `cache/slam_baselines/M3DGR_Dynamic01/gt.tum` | `4,530,318` | `008ea2ab5427f6e466dbed2f37599fc346556caa649b2b79efdca3a0f0c88311` |
| `runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json` | `971` | `f192eabf152c8fbaa0a23a58a8332d682a749d26015b0eee224a67122285c2b8` |

数据卷 `runs/multisensor-reprojection/m3dgr_d01/` 保留原件。复算使用独立临时目录，未覆盖两阶段归档。下表为本轮实际文件，运行耗时及参考轨迹输出路径会影响指标文件哈希。

| 产物 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `归档 metrics.json` | `25,115` | `7538a82e02c34275133d40a1750384ea81d84d26a399e63cf274642163e196ef` |
| `归档 run_command.txt` | `1,593` | `9d297e82d561d400bf99c85f87ea1937b7068d9706575894b225f3ed06acb34f` |
| `共用 reference_imu_in_slam_world.tum` | `4,483,018` | `8b734d760a4fb211f118a703f0eb59ef2069181731c1f6a7569c0fd9a0366fcf` |
| `原二进制` | `448,432` | `50954b4d70ce5943a0d9764b1a7db5775317456e1a4eabdd5d275c5268c3903a` |
| `原二进制复算 metrics.json` | `25,046` | `101a86c77980b2fd2348eac87c226137231cc09d5865a91641feff0b7e13ab9a` |
| `修正后复算 metrics.json` | `28,344` | `b96134ea01bb085d580eeedeabc4d1de1157346aa24b0d28c14d4bdc63f006a0` |
| `修正后二进制` | `433,904` | `0cdbc630196998f472d9bf942308564ef026516459b8d089841c1c027f117622` |

- 原 `run_command.txt` 记录 2026-12-15 01:25:39 至 01:28:32（新加坡时间），退出码 0，172.62 s，峰值 215,740 KiB，八组墙钟和 170.4621011 s。原二进制独立重放用时 176.37 s，峰值 215,604 KiB。排除 `alignment.out_ref_tum`、每组 `mean_predict_ms_per_frame` 与 `predict_wall_ms` 后，完整 JSON 相等。
- 修正复算为同日 01:48:40 至 01:51:37，退出码 0，177.21 s，峰值 215,152 KiB，八组墙钟和 175.054730443 s。均为共享主机上的单次运行。`git diff --cached 7e4bc58 -- src scripts/eval_multisensor_reprojection.py tests` 的 SHA-256 为 `baf1bae1897c80b0298b591ad8998bc5edae8eaf89c9f48d799cd791c6b4ebb3`。
- 共享几何与命令行解析抽取后，`eval_surface_prediction` 四组各 21 个字段与第一阶段 `metrics.json` 完全一致。第一阶段 E 依次为 2.0841、2.3568、6.2717、6.6404，匹配与评分定义不同，不据此比较增益。

## 5. 历史归档原值

以下六表逐行对应数据卷原 `metrics.json`，只用于审计。旧版误用相机平移和惯导原点，视觉中心未限制到有效支撑，遮挡探针全部免罚，法向 P95 使用旧分桶。原参考位姿两组各有 1 个漏拦，归档缺少逐探针证据，无法归因。原排名不作为当前结论。

### 激光测距

| 模式 | 位姿 / 状态子集 | probes | VisibleHit | Occluded | Unmapped | coverage | explained | MAE (m) | bias (m) | RMSE (m) | NIS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 16,741,221 | 14,624,655 | 0 | 2,116,566 | 87.36% | 87.36% | 0.0202 | +0.0013 | 0.0383 | 0.3073 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 16,741,221 | 13,489,573 | 2,341,089 | 910,559 | 80.58% | 94.56% | 0.0554 | -0.0297 | 0.3255 | 67.9798 |
| SameVoxelNearest | online_pose / verified_only | 16,741,221 | 14,450,528 | 0 | 2,290,693 | 86.32% | 86.32% | 0.0201 | +0.0012 | 0.0380 | 0.3058 |
| PredictiveOcclusionDDA | online_pose / verified_only | 16,741,221 | 13,735,351 | 1,892,815 | 1,113,055 | 82.05% | 93.35% | 0.0595 | -0.0339 | 0.3444 | 76.9301 |
| SameVoxelNearest | ref_pose / verified_or_active | 16,741,221 | 11,277,221 | 0 | 5,464,000 | 67.36% | 67.36% | 0.0545 | +0.0037 | 0.0768 | 0.8122 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 16,741,221 | 11,924,610 | 3,333,343 | 1,483,268 | 71.23% | 91.14% | 0.1691 | -0.0798 | 0.5575 | 98.1494 |
| SameVoxelNearest | ref_pose / verified_only | 16,741,221 | 11,041,586 | 0 | 5,699,635 | 65.95% | 65.95% | 0.0549 | +0.0036 | 0.0771 | 0.8079 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 16,741,221 | 12,141,509 | 2,711,628 | 1,888,084 | 72.52% | 88.72% | 0.1804 | -0.0902 | 0.6382 | 128.4073 |

### 可见激光按表面拆分

| 模式 | 位姿 / 状态子集 | 同面命中 | 同面占比 | 同面 MAE / RMSE / NIS | 跨面命中 | 跨面占比 | 跨面 MAE / RMSE / NIS |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| SameVoxelNearest | online_pose / verified_or_active | 14,624,655 | 100.00% | 0.0202 / 0.0383 / 0.3073 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 12,108,688 | 89.76% | 0.0189 / 0.0353 / 0.2816 | 1,380,885 | 10.24% | 0.3762 / 1.0118 / 661.6111 |
| SameVoxelNearest | online_pose / verified_only | 14,450,528 | 100.00% | 0.0201 / 0.0380 / 0.3058 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | online_pose / verified_only | 12,316,843 | 89.67% | 0.0189 / 0.0352 / 0.2825 | 1,418,508 | 10.33% | 0.4125 / 1.0667 / 742.4582 |
| SameVoxelNearest | ref_pose / verified_or_active | 11,277,221 | 100.00% | 0.0545 / 0.0768 / 0.8122 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 7,555,135 | 63.36% | 0.0586 / 0.0801 / 0.8464 | 4,369,475 | 36.64% | 0.3603 / 0.9149 / 266.3932 |
| SameVoxelNearest | ref_pose / verified_only | 11,041,586 | 100.00% | 0.0549 / 0.0771 / 0.8079 | 0 | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 7,743,281 | 63.78% | 0.0590 / 0.0803 / 0.8399 | 4,398,228 | 36.22% | 0.3942 / 1.0551 / 352.9956 |

### 可见激光的法向残差

| 模式 | 位姿 / 状态子集 | 样本数 | 覆盖（占 VisibleHit / 占全部探针） | 均值 | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 12,789,511 | 87.45% / 76.40% | 0.0172 | 0.0796 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 11,776,180 | 87.30% / 70.34% | 0.0217 | 0.0945 |
| SameVoxelNearest | online_pose / verified_only | 12,639,837 | 87.47% / 75.50% | 0.0171 | 0.0796 |
| PredictiveOcclusionDDA | online_pose / verified_only | 11,978,571 | 87.21% / 71.55% | 0.0221 | 0.0995 |
| SameVoxelNearest | ref_pose / verified_or_active | 10,054,180 | 89.15% / 60.06% | 0.0173 | 0.0647 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 10,375,777 | 87.01% / 61.98% | 0.0289 | 0.1194 |
| SameVoxelNearest | ref_pose / verified_only | 9,850,765 | 89.22% / 58.84% | 0.0171 | 0.0647 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 10,565,031 | 87.02% / 63.11% | 0.0290 | 0.1244 |

### 视觉块

| 模式 | 位姿 / 状态子集 | probes | VisibleMatched | Occluded | Unmatched | 覆盖率 | 光度 RMSE | 像素 RMSE | ZNCC | NIS | 预测深度 (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 426,062 | 399,163 | 0 | 26,899 | 93.69% | 26.8874 | 41.8686 | 0.30638 | 12.8896 | 6.1118 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 426,062 | 254,163 | 153,363 | 18,536 | 59.65% | 27.1698 | 41.8163 | 0.29769 | 12.8574 | 4.9459 |
| SameVoxelNearest | online_pose / verified_only | 423,563 | 396,702 | 0 | 26,861 | 93.66% | 26.9295 | 41.8960 | 0.30472 | 12.9064 | 6.1147 |
| PredictiveOcclusionDDA | online_pose / verified_only | 423,563 | 256,955 | 147,791 | 18,817 | 60.67% | 27.2696 | 41.9617 | 0.29568 | 12.9469 | 4.9944 |
| SameVoxelNearest | ref_pose / verified_or_active | 414,758 | 387,952 | 0 | 26,806 | 93.54% | 27.1200 | 42.4146 | 0.28848 | 13.2280 | 6.3553 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 414,758 | 237,065 | 159,706 | 17,987 | 57.16% | 26.3516 | 40.0722 | 0.27793 | 11.8072 | 4.9916 |
| SameVoxelNearest | ref_pose / verified_only | 412,054 | 385,713 | 0 | 26,341 | 93.61% | 27.1014 | 42.4044 | 0.28848 | 13.2216 | 6.3618 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 412,054 | 247,431 | 146,306 | 18,317 | 60.05% | 26.1036 | 40.0254 | 0.27781 | 11.7797 | 5.1052 |

### 视觉遮挡与合成真值

| 模式 | 位姿 / 状态子集 | 拦截数 | 拦截比例 | 真值总数（可用） | 真值遮挡 | TP | FP | FN | accuracy | recall | precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 0 | 0.00% | 425,812 | 153,363 | 0 | 0 | 153,363 | 63.9834% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 153,363 | 36.00% | 425,812 | 153,363 | 153,363 | 0 | 0 | 100.0000% | 100.0000% | 100.00% |
| SameVoxelNearest | online_pose / verified_only | 0 | 0.00% | 423,312 | 147,791 | 0 | 0 | 147,791 | 65.0870% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | online_pose / verified_only | 147,791 | 34.89% | 423,312 | 147,791 | 147,791 | 0 | 0 | 100.0000% | 100.0000% | 100.00% |
| SameVoxelNearest | ref_pose / verified_or_active | 0 | 0.00% | 413,889 | 159,707 | 0 | 0 | 159,707 | 61.4131% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 159,706 | 38.51% | 413,889 | 159,707 | 159,706 | 0 | 1 | 99.9998% | 99.9994% | 100.00% |
| SameVoxelNearest | ref_pose / verified_only | 0 | 0.00% | 411,402 | 146,307 | 0 | 0 | 146,307 | 64.4370% | 0.0000% | 0.00% |
| PredictiveOcclusionDDA | ref_pose / verified_only | 146,306 | 35.51% | 411,402 | 146,307 | 146,306 | 0 | 1 | 99.9998% | 99.9993% | 100.00% |

### 联合损失与耗时

| 模式 | 位姿 / 状态子集 | 联合损失 `E` | 平均预测耗时 (ms/frame) | 整组墙钟 (s) |
| --- | --- | ---: | ---: | ---: |
| SameVoxelNearest | online_pose / verified_or_active | 3.5222 | 8.42 | 17.939 |
| PredictiveOcclusionDDA | online_pose / verified_or_active | 2.1597 | 11.58 | 23.674 |
| SameVoxelNearest | online_pose / verified_only | 3.7723 | 8.55 | 18.327 |
| PredictiveOcclusionDDA | online_pose / verified_only | 2.5059 | 11.74 | 24.046 |
| SameVoxelNearest | ref_pose / verified_or_active | 8.6735 | 8.62 | 18.757 |
| PredictiveOcclusionDDA | ref_pose / verified_or_active | 5.3945 | 12.16 | 24.992 |
| SameVoxelNearest | ref_pose / verified_only | 9.0041 | 8.28 | 17.902 |
| PredictiveOcclusionDDA | ref_pose / verified_only | 5.9376 | 12.16 | 24.825 |

## 6. 复现与签认

从仓库根目录执行，预设 `PROJECT_DATA_ROOT` 与独立 Release 构建目录 `UMC_BUILD_DIR`。本次检出未提供 `.env.local`，按数据卷挂载、归档收据与文件摘要确认输入。重放输出选择新建临时目录。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
cmake -S src/embodied_navigation/localization_mapping/unified_map_core -B "$UMC_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$UMC_BUILD_DIR" -j4
ctest --test-dir "$UMC_BUILD_DIR" --output-on-failure
data="$PROJECT_DATA_ROOT/embodied-navigation"
out=$(mktemp -d) || exit 1
/usr/bin/time -f 'ELAPSED_S %e MAXRSS_KB %M EXIT %x' python3 -B scripts/eval_multisensor_reprojection.py \
  --run-dir "$data/runs/unified-surface-observation/m3dgr_d01" \
  --gt-tum "$data/cache/slam_baselines/M3DGR_Dynamic01/gt.tum" \
  --calib-json "$data/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json" \
  --dataset M3DGR_Dynamic01 --umc-build-dir "$UMC_BUILD_DIR" --out "$out/metrics.json"
python3 -B -m unittest -v tests.unit.test_architecture_guards tests.unit.test_multisensor_reprojection
```

CTest 3/3，架构守护 7/7，多传感器定向单测 10/10 通过。`unified_map_core` 只依赖 C++17 与 Eigen3，源文件均在 900 行及 90,000 B 内。新入口 60 行。共用台账、投影采样、射线求交与轨迹解析。诊断不反馈决策。新增和修改的注释、文档字符串已按中文逐项核对。

`git grep` 检索核心头文件、命名空间与构建依赖，ROS、PCL、OpenCV 命中均为 0。按架构守护的 `LOCAL_PATH` 表达式扩查 `git ls-files` 的非测试文本，差分中绝对路径命中 0 处。全树仍有 11 处，均在基线已存在的 `third_party/` 内（`fast_livo2` 3 处、`livox_ros_driver2` 8 处）。`git diff --cached --name-only 7e4bc58 -- third_party/` 为空，按规则 9 保留。这是存量路径问题，本轮未引入。

系统 Python 3.12.3，`python3 -B -m compileall -q src scripts tests` 通过。分别从 `7e4bc58` 和暂存源码导出隔离副本，执行 `python3 -B -m unittest discover -s tests/unit -v` 和同命令的 `tests/regression`。单测临时夹具转到内存文件系统后完整重跑，未调整断言或超时。基线 1,762 条，2 个耗时失败，3 个导入错，7 条跳过。候选 1,772 条，1,762 条通过，0 个断言失败，同样 3 个导入错、7 条跳过。回归两边均为 94 条，91 条通过，3 条跳过。

- 基线 `test_occlusion_comparison_dda_causal_prefix_and_hole_unknown` 与 `test_dedup_roi_delta_and_speed` 并行运行时超出 50 ms，隔离复跑 2/2 通过。两边 `test_proprio_joint_ekf` 均缺 `torch`，候选在 Python 3.11.17 / PyTorch 2.8.0 下用 `python -B -m unittest -v tests.unit.test_proprio_joint_ekf` 复跑 7/7 通过。
- 单测跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`（缺张量库）、`test_frozen_policy_parity`（未加载冻结权重）。
- 回归缺 CPU USD 绑定，跳过 `FloorSessionRepair` 的 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。

本轮签认范围为离线实现、计分契约及该冻结流的可复现性。未重采数据、未验证真实遮挡标注、其他序列泛化或 ROS / Isaac 在线闭环。合并与推送由用户决定。

P0: 0, P1: 0

VERDICT: APPROVE
