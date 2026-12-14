#pragma once

#include "reversible_voxel_map.hpp"
#include "temporal_visibility.hpp"

namespace embodied_navigation::unified_map {

// 激光与掩码同索引。暂存的是有时戳的观测，不维护第二份表面状态。
struct PendingScan {
    VisibilityScan scan;
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    uint64_t calibration_revision = 1;
    std::vector<uint8_t> rejected;
    std::vector<ClearedRayEvidence> cleared;
    std::optional<VisualPatchEvidence> camera;
    bool attach_camera(VisualPatchEvidence image);
};

struct CommittedScan {
    int64_t stamp_ns = 0;
    std::vector<Eigen::Vector3d> confirmed_W;
    std::vector<Eigen::Vector3d> dynamic_W;
    size_t unknown = 0;
    size_t patches = 0;
    size_t patch_trials = 0;
    size_t geometry_splits = 0, texture_splits = 0, deferred_points = 0;
    bool keyframe = false;
};

class VisibilityCommitQueue {
  public:
    std::optional<CommittedScan> push(PendingScan frame, UnifiedReversibleMap &map);
  private:
    TemporalVisibility visibility_;
    uint64_t reset_generation_ = 0;
    uint64_t pose_revision_ = 0;
    std::deque<PendingScan> frames_;
    std::optional<Eigen::Isometry3d> last_pose_;
    uint64_t next_id_ = 1;
    uint64_t next_surface_id_ = 1;
    int64_t last_commit_ns_ = 0;
};

}
