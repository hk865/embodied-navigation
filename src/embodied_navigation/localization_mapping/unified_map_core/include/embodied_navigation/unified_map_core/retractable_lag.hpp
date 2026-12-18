#pragma once

#include "inertial_interval.hpp"
#include <deque>
#include <optional>

namespace embodied_navigation::unified_map {

using PoseRow = Eigen::Matrix<double, 7, 1>;
using PoseGram = Eigen::Matrix<double, 7, 7>;
using PatchGram = Eigen::Matrix<double, 8, 8>;
using LagVector = Eigen::Matrix<double, 15, 1>;
using LagMatrix = Eigen::Matrix<double, 15, 15>;

// 每行存白化后的 [旋转雅可比、平移雅可比、残差]。一帧内按原始点索引寻址。
class ScanInformation {
  public:
    explicit ScanInformation(size_t count);
    void add(size_t index, const PoseRow &weighted_row);
    bool remove(size_t index);
    [[nodiscard]] const PoseGram &gram() const { return gram_; }
    [[nodiscard]] PoseGram rebuild() const;
  private:
    std::vector<std::optional<PoseRow>> rows_;
    PoseGram gram_ = PoseGram::Zero();
    size_t active_ = 0;
};

// 同一帧的曝光是所有图块共用的未知量，撤销图块后再消元。
// 增广信息矩阵允许半正定；零曝光列直接回退，非零曝光列须通过严格正门限。
PoseGram eliminate_exposure(const PatchGram &augmented);

struct LagPrior {
    LagMatrix H = LagMatrix::Zero();
    LagVector g = LagVector::Zero();
};

// 固定关联、固定线性化点下的块三对角系统。过期帧只留下边界先验。
// 构造期允许半正定先验；求解按对角缩放特征值拒绝秩亏和近奇异，不添加抖动。
class RetractableLag {
  public:
    explicit RetractableLag(const LagPrior &initial);
    // 首节点已含在初始先验内，之后每帧提交一次预积分和当帧观测。
    void append(const InertialRows &edge, const PoseGram &observations);
    void replace(size_t index, const PoseGram &observations);
    // 返回所有在窗状态的切空间增量，索引按采集顺序递增。
    std::vector<LagVector> solve();
    [[nodiscard]] size_t size() const { return nodes_.size(); }
    [[nodiscard]] size_t last_eliminations() const { return last_eliminations_; }
    // 只读快照，供同窗重建对照。首节点自身观测尚未计入该先验。
    [[nodiscard]] LagPrior boundary_prior() const { return nodes_.front().incoming; }
  private:
    struct Node {
        PoseGram observations = PoseGram::Zero();
        LagPrior incoming, left, right;
        // 记录 Schur 消元前的对角尺度，用于识别跨帧相减产生的伪正对角。
        LagVector incoming_diag_ref = LagVector::Zero();
        LagMatrix cross = LagMatrix::Zero(), gain = LagMatrix::Zero();
        LagVector correction = LagVector::Zero();
    };
    std::deque<Node> nodes_;
    size_t dirty_ = 0;
    size_t last_eliminations_ = 0;
};

} // 命名空间 embodied_navigation::unified_map
