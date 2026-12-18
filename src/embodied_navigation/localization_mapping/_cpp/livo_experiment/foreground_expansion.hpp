#pragma once

#include "revisit_gate.hpp"

namespace livo_revisit {

// 输入必须对应同一帧的同一姿态，世界 z 近似竖直。仅补写 dynamic。
// 返回新增拒绝点数。传播源始终从原始射线票重建，重复调用不会外扩。
std::size_t expand_foreground(const Eigen::Vector3d &origin,
                              const std::vector<Eigen::Vector3d> &points,
                              std::vector<Evidence> &evidence);

} // namespace livo_revisit
