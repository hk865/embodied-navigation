#pragma once

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace plane_correlation {

struct Stats {
    int rows = 0, groups = 0, multiple = 0, repeat_rows = 0, max_count = 0, raised = 0;
    double independent = 0., shared = 0., scalar_error = 0.;
};

// 每个面的中心误差只沿该面法向贡献，四维因子允许法向本身的协方差降秩。
template<class Row>
Eigen::Matrix4d factor(const Row& r) {
    Eigen::Matrix<double,4,6> projection = Eigen::Matrix<double,4,6>::Zero();
    projection.topLeftCorner<3,3>().setIdentity();
    projection.bottomRightCorner<1,3>() = -r.normal_.transpose();
    const Eigen::Matrix4d cov = projection * r.plane_var_ * projection.transpose();
    Eigen::LDLT<Eigen::Matrix4d> decomposition(cov);
    // 法向为单位向量，径向上的舍入负值应为零。若显著非半正定则停止本次实验。
    if (decomposition.info() != Eigen::Success ||
        decomposition.vectorD().minCoeff() < -1e-10*std::max(1.,cov.cwiseAbs().maxCoeff()))
        throw std::runtime_error("indefinite plane covariance");
    const Eigen::Matrix4d lower = decomposition.matrixL();
    return decomposition.transpositionsP().transpose() *
           (lower * decomposition.vectorD().cwiseMax(0.).cwiseSqrt().asDiagonal());
}

struct Entry {
    int next;
    Eigen::Vector4d u;
    double precision;
};

// 只更新求解器的 HᵀR⁻¹。inv 仍为已调权的边际精度，零权行不参与共享项。
template<class Rows, class Prior>
Stats apply(int mode, const Rows& rows, const Prior& prior, const Eigen::Matrix3d& ext_r,
            const Eigen::Vector3d& ext_t, const Eigen::MatrixXd& h, Eigen::MatrixXd& ht,
            const Eigen::VectorXd& inv) {
    Stats s;
    if (!mode) return s;
    std::vector<Entry> entries(rows.size());
    std::unordered_map<uint64_t,int> heads;
    heads.reserve(rows.size());
    for (int i=0; i<inv.size(); ++i) {
        if (!inv(i)) {
            ht.col(i).setZero();
            continue;
        }
        ++s.rows;
        const auto& r = rows[i];
        const uint64_t key = (uint64_t(uint32_t(r.fit_id_))<<32) | uint32_t(r.fit_version_);
        auto it = heads.emplace(key,-1).first;
        entries[i].next = it->second;
        it->second = i;
    }
    s.groups = static_cast<int>(heads.size());
    for (const auto& kv : heads) {
        const int start = kv.second;
        if (entries[start].next < 0) {
            const double trace = inv(start)*h.row(start).squaredNorm();
            s.independent += trace;
            s.shared += trace;
            s.max_count = std::max(s.max_count,1);
            continue;
        }
        const auto& first = rows[start];
        const Eigen::Matrix4d root = factor(first);
        Eigen::Matrix4d system = Eigen::Matrix4d::Identity();
        Eigen::Matrix<double,4,6> cross = Eigen::Matrix<double,4,6>::Zero();
        int count = 0;
        double before = 0., after = 0.;
        for (int i=start; i>=0; i=entries[i].next) {
            const auto& r = rows[i];
            const Eigen::Vector3d world = prior.rot_end*(ext_r*r.point_b_+ext_t)+prior.pos_end;
            Eigen::Vector4d b;
            b << world - r.center_, 1.;
            auto& e = entries[i];
            e.u.noalias() = root.transpose()*b;
            const double d = 1./inv(i)-e.u.squaredNorm();
            if (!(d > 0.)) throw std::runtime_error("invalid independent variance");
            e.precision = 1./d;
            system.noalias() += (e.precision*e.u)*e.u.transpose();
            cross.noalias() += (e.precision*e.u)*h.row(i);
            before += inv(i)*h.row(i).squaredNorm();
            ++count;
        }
        const Eigen::Matrix<double,4,6> correction = system.llt().solve(cross);
        for (int i=start; i>=0; i=entries[i].next) {
            const auto& e = entries[i];
            const Eigen::Matrix<double,6,1> column =
                e.precision*(h.row(i).transpose()-correction.transpose()*e.u);
            after += column.dot(h.row(i).transpose());
            if (mode == 1) ht.col(i) = column;
        }
        if (!(after > 0.) || !std::isfinite(after))
            throw std::runtime_error("invalid plane information");
        if (mode == 2) {
            const double ratio = after/before;
            double actual = 0.;
            for (int i=start; i>=0; i=entries[i].next) {
                ht.col(i) *= ratio;
                actual += ht.col(i).dot(h.row(i).transpose());
            }
            s.scalar_error = std::max(s.scalar_error,std::abs(actual/after-1.));
        }
        s.independent += before;
        s.shared += after;
        ++s.multiple;
        s.repeat_rows += count;
        s.max_count = std::max(s.max_count,count);
        s.raised += after > before*(1.+1e-12);
    }
    return s;
}

}
