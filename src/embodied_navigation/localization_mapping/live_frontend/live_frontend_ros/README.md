# live_frontend_ros

2026-12-15 本地分支 `refactor/unified-map-live-frontend` 的 ROS 2 入口为 `live_frontend_mapping`。`src/main.cpp` 调用 `fast_livo2_core::run_mapping`。节点生命周期、传感器同步和前端接口见 [live_frontend_core](../live_frontend_core/README.md)。

前端已实装统一地图与单先验 19 维 L+V+IMU 联合估计器，不再默认拒绝估计与提交：`UnifiedFrontendMap` 以 `Candidate -> Active -> Verified <-> Disputed <-> Archived` 五态管理物理表面（独立扫描命中晋升、自由穿空经不同视角确认争议与归档、重新命中可恢复），`UnifiedFrontendEstimator` 在唯一传播先验上完成关联门控、矩压缩/Woodbury 消元、弱子空间视觉选点与 L+V+ZUPT 单次 Schur 求解；`LIVMapper::runUnifiedEstimationAndCommit` 是唯一求解与终态原子写图入口，收敛失败、步长超阈值或写图被拒的帧不发布为已收敛后验。位姿协方差与 `/post_vio_odometry` 输出契约见 [live_frontend_core](../live_frontend_core/README.md#位姿协方差与-post-vio-输出契约)。

验证范围（截至 2026-12-15 审计后返修）：CTest 的 `unified_frontend_*` 套件覆盖地图多槽/切基/五态生命周期/穿空与 reset、矩压缩与联合求解对拍、退化长廊，以及 `unified_frontend_remediation_test` 的 P0/P1 反例；`live_frontend_mapping` 曾在 `M3DGR_Dynamic01` 与 `M3DGR_Dynamic03` 上完成 4 臂在线回放（见 [实验报告](../../../../../experiments/unified-map-live-frontend/REPORT.md)），但该报告记录的是返修前版本且存在审计已指出的统计与评分口径待更正项。**返修后版本尚未重新执行真实包回放、独立外参标定评分、实时性/内存采样与 Isaac 在线验证**，导航或定位基线使用前必须完成上述复测。配置需与真实雷达、IMU 和相机标定一致；样例 `config/` 和 `launch/` 不代表项目启动器的冻结配置。

输入、终态话题、冷启动和后续实包验收条件见[统一前端设计规范](../../../../../docs/architecture/07-unified-frontend-teardown-and-design.md)。
