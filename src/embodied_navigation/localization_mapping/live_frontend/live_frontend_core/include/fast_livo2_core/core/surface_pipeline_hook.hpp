#pragma once
// 可插拔表面观测挂钩，默认不挂载实现。
#include <cstdint>
#include <string>
#include <vector>

#include "voxel_map.h"
#include "vio.h"

namespace embodied_navigation::live_frontend {

// 表面管线的配对契约：每次 on_post_lio_surfaces(scan_seq, rev_kf_id, ...) 之后，
// 必须恰好收到一次终止回调——要么 on_keyframe_committed(...)，要么
// on_keyframe_aborted(...)，且三者的 scan_seq / rev_kf_id 相同。
// UnifiedObservationPipelineHook 在检索前主动撤除在线主图中处于 Disputed 或 Archived
// 状态的表面所绑定的视觉点。退出前通过 finalize() 校验观测流关闭与最终摘要发布。
class SurfacePipelineHook {
  public:
    virtual ~SurfacePipelineHook() = default;

    // 退出前显式收尾（幂等）：校验观测流尾收据/刷新/关闭与最终摘要原子发布；
    // 失败时填充 error_out 并返回 false，由 LIVMapper::run 向上抛出运行失败。
    // 基类默认空实现只观察，直接返回 true，保持零钩子路径行为不变。
    virtual bool finalize(std::string *error_out = nullptr) {
        (void)error_out;
        return true;
    }

    // LIO 位姿输出与地图更新完成后触发。
    // scan_seq 是单调递增的 LIO 扫描序号（每个扫描一个）；rev_kf_id 是本扫描新插入的
    // 可逆地图关键帧 ID，本扫描没有插入关键帧（静止或证据不足）时为 0。
    virtual void on_post_lio_surfaces(uint64_t /*scan_seq*/, uint64_t /*rev_kf_id*/,
                                      int64_t /*stamp_ns*/, const StatesGroup & /*state*/,
                                      const VoxelMapManager & /*voxel_map*/,
                                      const PointCloudXYZI::Ptr & /*feats_down_body*/) {}

    // VIO 检索稀疏地图点之前触发，可用于按已退役表面 ID 撤除关联视觉点。
    virtual void on_pre_vio_retrieve(int64_t /*stamp_ns*/, VIOManager & /*vio_manager*/) {}

    // 关键帧正常结束：VIO 已跑完（可能整帧未更新），或 ONLY_LIO / ONLY_LO 没有配对视觉时
    // 由 LIO 直接提交。vio_manager 为空表示本帧没有视觉处理，实现方不得解引用该指针。
    virtual void on_keyframe_committed(uint64_t /*scan_seq*/, uint64_t /*rev_kf_id*/,
                                       int64_t /*stamp_ns*/, bool /*vio_updated*/,
                                       const StatesGroup & /*state*/,
                                       const VoxelMapManager & /*voxel_map*/,
                                       const VIOManager * /*vio_manager*/) {}

    // 关键帧被丢弃：空点云、配对被回收、非法输出、关停等。reason 是静态英文字面量，
    // 只用于日志与统计，其生命周期不晚于进程。
    virtual void on_keyframe_aborted(uint64_t /*scan_seq*/, uint64_t /*rev_kf_id*/,
                                     int64_t /*stamp_ns*/, const char * /*reason*/) {}
};

} // 命名空间 embodied_navigation::live_frontend
