#include "embodied_navigation/unified_map_core/retractable_lag.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <stdexcept>

namespace embodied_navigation::unified_map {
namespace {

constexpr double kLagSymmetryTolerance = 1e-8;
constexpr double kLagPsdTolerance = 1e-12;
constexpr double kPatchPsdTolerance = 1e-10;
constexpr double kScaledMinEigenvalue = 1e-10;

// 校验有限性与近似对称性，返回对称化矩阵；对称误差按 Frobenius 范数相对度量。
template <typename MatrixType>
MatrixType symmetric_information(const MatrixType &matrix, double tolerance) {
    if (!matrix.allFinite()) {
        throw std::runtime_error("non-finite lag information");
    }
    const MatrixType symmetric = (0.5 * (matrix + matrix.transpose())).eval();
    if (!symmetric.allFinite()) {
        throw std::runtime_error("non-finite lag information");
    }
    if ((matrix - matrix.transpose()).norm() > tolerance * std::max(1.0, matrix.norm())) {
        throw std::runtime_error("asymmetric lag information");
    }
    return symmetric;
}

// 半正定检查允许无约束方向，仅拒绝超过数值容差的负特征值。
template <typename MatrixType>
Eigen::SelfAdjointEigenSolver<MatrixType>
require_positive_semidefinite(const MatrixType &symmetric, double tolerance) {
    Eigen::SelfAdjointEigenSolver<MatrixType> eigen(symmetric);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite()) {
        throw std::runtime_error("singular or ill-conditioned lag information");
    }
    const double min_eigenvalue = eigen.eigenvalues().minCoeff();
    const double max_eigenvalue = eigen.eigenvalues().maxCoeff();
    if (min_eigenvalue < -tolerance * std::max(1.0, max_eigenvalue)) {
        throw std::runtime_error("non-positive semi-definite lag information");
    }
    return eigen;
}

// 节点求解同时检查绝对对角与消元前对角占比，防止舍入噪声经缩放被放大。
LagMatrix checked_lag_system(const LagMatrix &matrix, const LagVector &rhs,
                             const LagVector &pre_diagonal) {
    if (!rhs.allFinite()) {
        throw std::runtime_error("non-finite lag information");
    }
    if (!pre_diagonal.allFinite() || (pre_diagonal.array() < 0.0).any()) {
        throw std::runtime_error("non-finite lag diagonal reference");
    }
    const LagMatrix symmetric = symmetric_information(matrix, kLagSymmetryTolerance);
    for (int k = 0; k < 15; ++k) {
        const double diagonal = symmetric(k, k);
        if (!(diagonal > 1e-12) || !(diagonal > 1e-13 * pre_diagonal(k))) {
            throw std::runtime_error("singular or ill-conditioned lag information");
        }
    }
    const LagVector scaling = symmetric.diagonal().array().sqrt().inverse().matrix();
    const LagMatrix scaled = scaling.asDiagonal() * symmetric * scaling.asDiagonal();
    if (!scaled.allFinite()) {
        throw std::runtime_error("non-finite scaled lag information");
    }
    Eigen::SelfAdjointEigenSolver<LagMatrix> eigen(scaled);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite() ||
        eigen.eigenvalues().minCoeff() < kScaledMinEigenvalue ||
        Eigen::LLT<LagMatrix>(symmetric).info() != Eigen::Success) {
        throw std::runtime_error("singular or ill-conditioned lag information");
    }
    // 非对角/耦合零空间在 Schur 消元后可能只在组合方向上残留 1e-16 级舍入噪声：
    // 用 symmetric - 1e-13 * diag(pre_diagonal) 的 LLT 检查捕获任意方向的虚假信息，实际求解仍用原 symmetric。
    LagMatrix directional_check = symmetric;
    directional_check.diagonal() -= 1e-13 * pre_diagonal;
    if (Eigen::LLT<LagMatrix>(directional_check).info() != Eigen::Success) {
        throw std::runtime_error("singular or ill-conditioned lag information");
    }
    return symmetric;
}

void require_finite_prior(const LagPrior &prior) {
    if (!prior.H.allFinite() || !prior.g.allFinite()) {
        throw std::runtime_error("non-finite lag information");
    }
}

} // 匿名命名空间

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
    const PatchGram symmetric = symmetric_information(A, kLagSymmetryTolerance);
    const auto input_eigen = require_positive_semidefinite(symmetric, kPatchPsdTolerance);
    const double input_scale = std::max(1.0, input_eigen.eigenvalues().maxCoeff());
    const double exposure = symmetric(6, 6);
    const bool empty_exposure = std::abs(exposure) <= 1e-15 && symmetric.col(6).isZero(1e-15);
    if (!empty_exposure && (!std::isfinite(exposure) || !(exposure > 1e-12))) {
        throw std::runtime_error("exposure block must be finite and strictly positive");
    }
    PoseGram out;
    out.topLeftCorner<6,6>() = symmetric.topLeftCorner<6,6>();
    out.topRightCorner<6,1>() = symmetric.topRightCorner<6,1>();
    out.bottomLeftCorner<1,6>() = symmetric.bottomLeftCorner<1,6>();
    out(6,6) = symmetric(7,7);
    if (!empty_exposure) {
        PoseRow column;
        column << symmetric.block<6,1>(0,6), symmetric(7,6);
        out.noalias() -= column * column.transpose() / exposure;
    }
    out = (0.5 * (out + out.transpose())).eval();
    if (!out.allFinite()) {
        throw std::runtime_error("non-finite exposure elimination result");
    }
    Eigen::SelfAdjointEigenSolver<PoseGram> output_eigen(out);
    if (output_eigen.info() != Eigen::Success || !output_eigen.eigenvalues().allFinite() ||
        output_eigen.eigenvalues().minCoeff() < -kPatchPsdTolerance * input_scale) {
        throw std::runtime_error("non-positive semi-definite exposure elimination result");
    }
    if (!empty_exposure) {
        // 仅在实际执行曝光舒尔补时清理相减舍入噪声；零曝光直通必须保留先验中的极小正特征值。
        constexpr double kSchurNoiseEigenFloor = 1e-13;
        const double rounding_floor = kSchurNoiseEigenFloor * input_scale;
        const auto &evals = output_eigen.eigenvalues();
        if (evals.minCoeff() < rounding_floor) {
            // 清理消元相减在输入尺度容差内产生的微小正负舍入特征值，防止伪信息污染后续滑窗求解。
            Eigen::Matrix<double, 7, 1> cleaned = evals;
            bool all_zero = true;
            for (int k = 0; k < 7; ++k) {
                if (cleaned(k) <= rounding_floor) {
                    cleaned(k) = 0.0;
                } else {
                    all_zero = false;
                }
            }
            if (all_zero) {
                out.setZero();
            } else {
                out = output_eigen.eigenvectors() * cleaned.asDiagonal() *
                    output_eigen.eigenvectors().transpose();
                out = (0.5 * (out + out.transpose())).eval();
            }
        }
    } else if (output_eigen.eigenvalues().minCoeff() < 0.0) {
        // 零曝光直通只夹除容差内负特征值并原样保留极小正特征值，防止负分量穿过半正定检查。
        const Eigen::Matrix<double, 7, 1> clamped = output_eigen.eigenvalues().cwiseMax(0.0);
        out = output_eigen.eigenvectors() * clamped.asDiagonal() *
              output_eigen.eigenvectors().transpose();
        out = (0.5 * (out + out.transpose())).eval();
    }
    return out;
}

RetractableLag::RetractableLag(const LagPrior &initial) {
    require_finite_prior(initial);
    // 构造期只要求先验半正定；无约束方向可由后续扫描观测补足。
    const LagMatrix symmetric = symmetric_information(initial.H, kLagSymmetryTolerance);
    require_positive_semidefinite(symmetric, kLagPsdTolerance);
    nodes_.emplace_back().incoming = initial;
    nodes_.back().incoming.H = symmetric;
    nodes_.back().incoming_diag_ref = symmetric.diagonal().cwiseMax(0.0);
}

void RetractableLag::append(const InertialRows &edge, const PoseGram &observations) {
    if (!edge.J.allFinite() || !edge.residual.allFinite() || !observations.allFinite()) {
        throw std::runtime_error("non-finite lag observation");
    }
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
    require_finite_prior(prev.left);
    require_finite_prior(prev.right);
    if (!prev.cross.allFinite()) {
        throw std::runtime_error("non-finite lag cross information");
    }
    nodes_.emplace_back().observations = observations;
}

void RetractableLag::replace(size_t index, const PoseGram &observations) {
    if (!observations.allFinite()) {
        throw std::runtime_error("non-finite lag observation");
    }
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
        require_finite_prior(x.incoming);
        require_finite_prior(x.left);
        require_finite_prior(x.right);
        H.topLeftCorner<6,6>() += x.observations.topLeftCorner<6,6>();
        g.head<6>() += x.observations.topRightCorner<6,1>();
        LagVector pre_diagonal = x.incoming_diag_ref + x.left.H.diagonal().cwiseMax(0.0);
        pre_diagonal.head<6>() += x.observations.topLeftCorner<6,6>().diagonal().cwiseMax(0.0);
        const LagMatrix symmetric = checked_lag_system(H, g, pre_diagonal);
        const Eigen::LLT<LagMatrix> factor(symmetric);
        x.correction = factor.solve(-g);
        if (!x.correction.allFinite()) {
            throw std::runtime_error("non-finite lag correction");
        }
        if (i + 1 == nodes_.size()) continue;
        x.gain = factor.solve(x.cross);
        if (!x.gain.allFinite()) {
            throw std::runtime_error("non-finite lag marginalization gain");
        }
        auto &next = nodes_[i+1].incoming;
        next.H.noalias() = x.right.H - x.cross.transpose() * x.gain;
        next.H = (0.5 * (next.H + next.H.transpose())).eval();
        next.g.noalias() = x.right.g + x.cross.transpose() * x.correction;
        nodes_[i+1].incoming_diag_ref = x.right.H.diagonal().cwiseMax(0.0).cwiseMax(
            (x.cross.transpose() * x.gain).diagonal().cwiseMax(0.0));
        require_finite_prior(next);
    }
    dirty_ = nodes_.size();
    std::vector<LagVector> dx(nodes_.size());
    dx.back() = nodes_.back().correction;
    for (size_t i = nodes_.size() - 1; i > 0; --i)
        dx[i-1].noalias() = nodes_[i-1].correction - nodes_[i-1].gain * dx[i];
    for (const auto &state : dx) {
        if (!state.allFinite()) {
            throw std::runtime_error("non-finite lag solution");
        }
    }
    return dx;
}

} // 命名空间 embodied_navigation::unified_map
