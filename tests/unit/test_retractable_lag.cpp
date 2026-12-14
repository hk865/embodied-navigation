// 用从未边缘化的批量稠密解检查滑窗、迟到观测、消元和回代。
#include "fast_livo2_core/core/lag_measurements.h"
#include <Eigen/Cholesky>
#include <iostream>
#include <stdexcept>

using namespace embodied_navigation::unified_map;

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    lag_fusion::SampleBuffer buffer;
    for (auto t : {0, 5, 10, 60}) buffer.samples.push_back({t*1000000LL, Eigen::Vector3d::Zero(),
                                                           t*Eigen::Vector3d::Ones()});
    const auto span = buffer.interval(2000000,8000000,2.);
    check(span.size()==3 && span.front().stamp_ns==2000000 && span.back().stamp_ns==8000000 &&
          span.back().accel.x()==10., "首尾时间或因果保持不正确");
    bool rejected = false;
    try { buffer.interval(55000000,60000000,1.); }
    catch (const std::runtime_error &) { rejected = true; }
    check(rejected, "截短左端点不应掩盖原始 IMU 间隙");
    ScanInformation scan(120);
    for (int i = 0; i < 99; ++i) scan.add(i, PoseRow::Random());
    for (int i = 0; i < 50; ++i) {
        check(scan.remove(i) && !scan.remove(i), "重复扣除了观测");
        check((scan.rebuild() - scan.gram()).norm() < 1e-10, "撤销不等于重建");
    }
    check(!scan.remove(110), "未匹配点不应修改状态");
    for (int i = 50; i < 99; ++i) scan.remove(i);
    check(scan.gram().isZero(), "删除全部观测仍有残留");
    Eigen::Matrix<double, 32, 8> pixels = Eigen::Matrix<double, 32, 8>::Random();
    const auto exposure = pixels.col(6);
    Eigen::Matrix<double, 32, 7> J;
    J << pixels.leftCols<6>(), pixels.col(7);
    const auto condensed = eliminate_exposure(pixels.transpose() * pixels);
    const auto projected = J - exposure * (exposure.transpose() * J) / exposure.squaredNorm();
    check((projected.transpose() * projected - condensed).norm() < 1e-10, "曝光消元不一致");

    LagPrior prior;
    prior.H = LagMatrix::Identity();
    RetractableLag lag(prior);
    constexpr int frames = 18;
    Eigen::MatrixXd full = Eigen::MatrixXd::Zero(15*frames,15*frames);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(15*frames);
    full.topLeftCorner<15,15>() = prior.H;
    std::vector<PoseGram> observations(1, PoseGram::Zero());
    for (int k = 1; k < frames; ++k) {
        InertialRows edge;
        edge.J.leftCols<15>() = -LagMatrix::Identity() + .01 * LagMatrix::Random();
        edge.J.rightCols<15>().setIdentity();
        edge.residual.setRandom();
        const auto j = 15*(k-1);
        full.block<30,30>(j,j) += edge.J.transpose() * edge.J;
        g.segment<30>(j) += edge.J.transpose() * edge.residual;
        const PoseRow a = PoseRow::Random();
        const PoseGram z = a*a.transpose();
        observations.push_back(z);
        lag.append(edge,z);
        full.block<6,6>(15*k,15*k) += z.topLeftCorner<6,6>();
        g.segment<6>(15*k) += z.topRightCorner<6,1>();
        if (k >= 6) {
            const int c = k - 3;
            lag.replace(3, PoseGram::Zero());
            full.block<6,6>(15*c,15*c) -= observations[c].topLeftCorner<6,6>();
            g.segment<6>(15*c) -= observations[c].topRightCorner<6,1>();
        }
        const auto dx = lag.solve();
        const int n = 15*(k+1);
        const Eigen::VectorXd batch = full.topLeftCorner(n,n).llt().solve(-g.head(n));
        for (int i = 0; i < int(dx.size()); ++i)
            check((dx[i]-batch.segment<15>(n-15*(int(dx.size())-i))).norm() < 1e-9, "边缘化或回代错误");
        if (k>=6) check(lag.last_eliminations()==4, "未复用未改动前缀");
        lag.solve();
        check(!lag.last_eliminations(), "无改动不应重新分解");
    }
    std::cout << "逐点撤销、曝光消元和跨窗稠密解一致\n";
}
