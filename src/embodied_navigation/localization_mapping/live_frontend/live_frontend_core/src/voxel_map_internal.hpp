#pragma once
// 体素地图各翻译单元共享的内部诊断通道声明。
// 这些符号只允许在 src/voxel_octree.cpp 中定义一次：thread_local 缓冲如果按翻译单元
// 各自定义，会把同一次扫描的平面事件拆进不同副本，导致 103 号诊断行丢失或列宽不一致。
#include "voxel_map.h"

#include <cstddef>
#include <vector>

namespace voxel_map_internal {

// 当前线程累计的平面事件行（按块追加，列宽由首行写入决定）。
extern thread_local std::vector<double> diag_map_rows;
// 当前线程已写入的平面事件行数。
extern thread_local std::size_t diag_map_count;

// 记录一次八叉树平面事件：0 为平面拟合事件，1 为平面冻结事件。
void diag_plane_event(const VoxelOctoTree &tree, int event);
// 把当前线程缓冲的平面事件行作为一条 103 号诊断记录发出。
void diag_map_emit(int operation);

} // 命名空间 voxel_map_internal
