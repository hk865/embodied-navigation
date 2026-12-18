#include "information_trace.hpp"
#include "ghost_memory.hpp"
#include "voxel_map.h"
#include <array>
#include <vector>

namespace livo_ghost {
void InformationTrace::open() {
    out_.exceptions(std::ios::badbit | std::ios::failbit);
    out_.open("leverage.bin", std::ios::binary);
}

void InformationTrace::begin(double time, const Memory& memory, bool soft) {
    stamp_ = time;
    memory_ = &memory;
    soft_ = soft;
}

void InformationTrace::record(const VoxelMapManager& map, int iteration,
                              const Eigen::MatrixXd& jacobian, const Eigen::VectorXd& precision,
                              const Eigen::VectorXd& measurement, const Vector& rhs,
                              const Vector& prior, const Vector& step) {
    if (!out_.is_open()) return;
    using Matrix = Eigen::Matrix<double,6,6>;
    const int count = static_cast<int>(map.ptpl_list_.size());
    int suspects = 0, stable = 0, suspect_stable = 0, changed = 0;
    std::vector<unsigned char> held(count);
    for (int i = 0; i < count; ++i) {
        const auto& p = map.ptpl_list_[i];
        held[i] = memory_->blocked(p.history_id_);
        const int hit = map.history_flags_[p.scan_index_] & 1;
        stable += hit;
        suspects += held[i];
        suspect_stable += held[i] * hit;
    }
    const bool before = map.use_support_ && stable >= 50;
    const bool after = map.use_support_ && stable - suspect_stable >= 50;
    Matrix loss = Matrix::Zero();
    Vector gradient = Vector::Zero();
    for (int i = 0; i < count; ++i) {
        const auto& p = map.ptpl_list_[i];
        const bool hit = map.history_flags_[p.scan_index_] & 1;
        const double a = before && !hit ? map.uncertain_weight_ : 1.;
        const double b = (after && !hit) || held[i] ? map.uncertain_weight_ : 1.;
        if (a == b) continue;
        ++changed;
        const double w = precision[i] * (a-b) / (soft_ ? b : a);
        const Vector row = jacobian.row(i).transpose();
        loss.noalias() += (w * row) * row.transpose();
        gradient.noalias() += (w * measurement[i]) * row;
    }
    const std::array<double,12> head{
        stamp_, double(map.block_front_), double(iteration), double(soft_), double(count),
        double(suspects), double(stable), double(suspect_stable), double(changed),
        double(before), double(after), double(map.support_used_)};
    auto emit = [&](const auto& a) {
        out_.write(reinterpret_cast<const char*>(a.data()), sizeof(double)*a.size());
    };
    emit(head);
    emit(map.measurement_info_);
    emit(loss);
    const Matrix covariance = map.state_.cov.block<6,6>(0,0);
    emit(covariance);
    emit(rhs);
    emit(gradient);
    emit(prior);
    emit(step);
}
}  // namespace livo_ghost
