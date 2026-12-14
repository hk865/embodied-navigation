#include "embodied_navigation/unified_map_core/retractable_lag.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <stdexcept>

namespace embodied_navigation::unified_map {

ScanInformation::ScanInformation(size_t count) : rows_(count) {}

void ScanInformation::add(size_t index, const PoseRow &row) {
    auto &slot = rows_.at(index);
    if (slot) throw std::invalid_argument("duplicate point constraint");
    slot = row;
    ++active_;
    gram_.noalias() += row * row.transpose();
}

bool ScanInformation::remove(size_t index) {
    auto &slot = rows_.at(index);
    // 原点可能没有匹配或已经被创新门拒绝，重复撤销不能再次扣除。
    if (!slot) return false;
    gram_.noalias() -= *slot * slot->transpose();
    slot.reset();
    if (--active_ == 0) gram_.setZero();
    return true;
}

PoseGram ScanInformation::rebuild() const {
    PoseGram sum = PoseGram::Zero();
    for (const auto &row : rows_) if (row) sum.noalias() += *row * row->transpose();
    return sum;
}

PoseGram eliminate_exposure(const PatchGram &A) {
    PoseGram out;
    out.topLeftCorner<6,6>() = A.topLeftCorner<6,6>();
    out.topRightCorner<6,1>() = A.topRightCorner<6,1>();
    out.bottomLeftCorner<1,6>() = A.bottomLeftCorner<1,6>();
    out(6,6) = A(7,7);
    if (A(6,6) > 0.) {
        PoseRow column;
        column << A.block<6,1>(0,6), A(7,6);
        out.noalias() -= column * column.transpose() / A(6,6);
    }
    return out;
}

RetractableLag::RetractableLag(const LagPrior &initial) {
    nodes_.emplace_back().incoming = initial;
}

void RetractableLag::append(const InertialRows &edge, const PoseGram &observations) {
    if (nodes_.size() == 7) {
        // 只有在下一节点已得到旧帧消元结果之后才可滑动。
        if (!dirty_) solve();
        nodes_.pop_front();
        --dirty_;
    }
    dirty_ = std::min(dirty_, nodes_.size() - 1);
    auto &prev = nodes_.back();
    const auto a = edge.J.leftCols<15>();
    const auto b = edge.J.rightCols<15>();
    prev.left.H.noalias() = a.transpose() * a;
    prev.left.g.noalias() = a.transpose() * edge.residual;
    prev.right.H.noalias() = b.transpose() * b;
    prev.right.g.noalias() = b.transpose() * edge.residual;
    prev.cross.noalias() = a.transpose() * b;
    nodes_.emplace_back().observations = observations;
}

void RetractableLag::replace(size_t index, const PoseGram &observations) {
    nodes_.at(index).observations = observations;
    dirty_ = std::min(dirty_, index);
}

std::vector<LagVector> RetractableLag::solve() {
    last_eliminations_ = nodes_.size() - dirty_;
    // 重算最早改动处以后的消元消息，前缀的增益与常数项可复用。
    for (size_t i = dirty_; i < nodes_.size(); ++i) {
        auto &x = nodes_[i];
        LagMatrix H = x.incoming.H + x.left.H;
        LagVector g = x.incoming.g + x.left.g;
        H.topLeftCorner<6,6>() += x.observations.topLeftCorner<6,6>();
        g.head<6>() += x.observations.topRightCorner<6,1>();
        const Eigen::LLT<LagMatrix> factor(H);
        if (factor.info() != Eigen::Success) throw std::runtime_error("singular lag information");
        x.correction = factor.solve(-g);
        if (i + 1 == nodes_.size()) continue;
        x.gain = factor.solve(x.cross);
        auto &next = nodes_[i+1].incoming;
        next.H.noalias() = x.right.H - x.cross.transpose() * x.gain;
        next.H = (0.5 * (next.H + next.H.transpose())).eval();
        next.g.noalias() = x.right.g + x.cross.transpose() * x.correction;
    }
    dirty_ = nodes_.size();
    std::vector<LagVector> dx(nodes_.size());
    dx.back() = nodes_.back().correction;
    for (size_t i = nodes_.size() - 1; i > 0; --i)
        dx[i-1].noalias() = nodes_[i-1].correction - nodes_[i-1].gain * dx[i];
    return dx;
}

} // namespace embodied_navigation::unified_map
