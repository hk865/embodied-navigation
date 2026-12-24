#include "window.hpp"
#include <unordered_map>

// 对接同仓库 backend/_cpp/slam_backend_accel.cpp 的行主序接口。
extern "C" void cpp_solve_planar_window(
    double*, int, int, const double*, int, const int*,
    const int*, const int*, const double*, const double*, const int*, int,
    const int*, const double*, const double*, const int*, int, const double*,
    const int*, const double*, const double*, const int*, int,
    const double*, int, int, double, int, double, double, double, double,
    int, double, double, int, int, int*, int*, int*, int*, double*, double*, double*);

Eigen::Matrix4d planar_increment(const Eigen::Matrix<double,6,1>&);
Eigen::Matrix<double,6,1> planar_offset(const Eigen::Matrix4d&);

namespace midterm {

Projection project(const Information &plane, const Tangent &gradient, const Pose &offset) {
    Projection out;
    // 按原有里程计信息比用 5 m 杆臂统一平移与角度。判秩只看消元后的平面块。
    const Tangent scale = (Tangent() << 1.,1.,1.,.2,.2,.2).finished();
    const auto d = scale.asDiagonal();
    const Information h = d * (.5 * (plane + plane.transpose())) * d;
    Eigen::SelfAdjointEigenSolver<Information> solver(h);
    if (solver.info() != Eigen::Success) return out;
    const auto &lambda = solver.eigenvalues();
    out.minimum = lambda[0];
    out.ratio = lambda[5] > 0 ? lambda[0] / lambda[5] : 0;
    // 六轴均须有不差于 5 cm 的条件标准差，且条件数不超过 125。先验不能填补缺秩。
    if (out.minimum < 400. || out.ratio < .008) return out;
    const auto &v = solver.eigenvectors();
    // 以捕获时的相对里程计为零点，在线时 offset 为单位阵。复访把梯度搬回同一先验中心。
    const Tangent rhs = d * (plane * planar_offset(offset.matrix()) - gradient);
    // 半秒一帧，原边标准差为 1 cm / 2 mrad。发布采用两倍精度，即信息量的四倍。
    const Tangent weight = (lambda.array() + 4.e4).inverse();
    const Tangent step = d * (v * (weight.asDiagonal() * (v.transpose() * rhs)));
    out.delta.matrix() = planar_increment(step);
    out.observable = true;
    return out;
}

Quality optimize(const Batch &frames, uint64_t pinned) {
    Quality q;
    const int n = int(frames.size());
    if (n < 3) return q;
    using Transform = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
    using Weight = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
    std::vector<double> poses(16*n), xyz, inverse(16*(n-1)), info(36*(n-1));
    std::vector<int> offsets{0}, a, b, robust(n-1, 0);
    // 第一个节点固定坐标系。入廊时将良态帧移到首位，里程计边仍按时间相连。
    Batch ordered = frames;
    std::vector<int> index;
    for (int i=0; i<n; ++i) {
        index.push_back(i);
        if (frames[i]->stamp == pinned) {
            std::swap(ordered[0], ordered[i]);
            std::swap(index[0], index[i]);
        }
    }
    for (int i=0; i<n; ++i) {
        Eigen::Map<Transform>(poses.data()+16*i) = ordered[i]->world.matrix();
        for (const auto &p : ordered[i]->points)
            xyz.insert(xyz.end(), p.body.data(), p.body.data()+3);
        offsets.push_back(int(xyz.size()/3));
        if (!i) continue;
        a.push_back(index[i-1]);
        b.push_back(index[i]);
        const Pose z_inv = frames[i]->odom.inverse()*frames[i-1]->odom;
        Eigen::Map<Transform>(inverse.data()+16*(i-1)) = z_inv.matrix();
        // 跨越被跳过的帧时按时间累积里程计方差，避免远锚点把漂移锁死。
        const double dt = double(frames[i]->stamp-frames[i-1]->stamp)*1.e-9;
        Eigen::Map<Weight> W(info.data()+36*(i-1));
        W.setZero();
        W.diagonal() << 1.e4, 1.e4, 1.e4, 2.5e5, 2.5e5, 2.5e5;
        W /= std::max(1., dt/.5);
    }
    std::vector<double> systems(42*n, 0.);
    int converged = 0;
    cpp_solve_planar_window(poses.data(), n, 1, xyz.data(), offsets.back(), offsets.data(),
        a.data(), b.data(), inverse.data(), info.data(), robust.data(), n-1,
        nullptr, nullptr, nullptr, nullptr, 0, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, 0,
        1., 6, .08, .05, .9, .10, n, .03, 2., 1, 4,
        &converged, &q.clusters, &q.observations, &q.accepted, &q.before, &q.after, systems.data());
    // 单次建簇保证前后代价可比，避免低重叠的病态解直接污染下一次线性化。
    if (q.accepted == 0 || q.clusters < 12 || !(q.after < q.before)) return q;
    for (int i=0; i<n; ++i) {
        Pose result(Eigen::Map<Transform>(poses.data()+16*i));
        const Pose shift = ordered[i]->world.inverse()*result;
        if (!result.matrix().allFinite() || shift.translation().norm() > .08 ||
            Eigen::AngleAxisd(shift.linear()).angle() > .035) return q;
    }
    for (int i=0; i<n; ++i) {
        const auto *block = systems.data() + 42*i;
        auto &k = *ordered[i];
        k.projection = project(Eigen::Map<const Information>(block), Eigen::Map<const Tangent>(block+36),
                               k.initial.inverse()*k.world);
        ordered[i]->world.matrix() = Eigen::Map<Transform>(poses.data()+16*i);
        ordered[i]->index();
    }
    q.retained = true;
    return q;
}

struct CellHash {
    size_t operator()(const Cell &c) const {
        return (c[0]*73856093u) ^ (c[1]*19349663u) ^ (c[2]*83492791u);
    }
};

// 不把一次扫到的移动物体直接写回热图。每个格子按不同关键帧投票，密度不能替代复见。
std::vector<Sample> cleanMap(const Batch &frames, const Pose &target_from_world, int &supported) {
    struct Votes { uint64_t last=0; int count=0; };
    std::unordered_map<Cell, Votes, CellHash> votes;
    constexpr double width = .22;
    std::vector<Sample> out;
    for (const auto &k : frames) {
        for (const auto &p : k->points) {
            auto &v = votes[cell(k->world*p.body, width)];
            if (v.last != k->stamp) { v.last = k->stamp; ++v.count; }
        }
    }
    supported = 0;
    for (const auto &k : frames) {
        const Pose pose = target_from_world*k->world;
        for (const auto &p : k->points) {
            if (votes.at(cell(k->world*p.body, width)).count < 2) continue;
            if (k == frames.back()) ++supported;
            out.push_back({pose*p.body, pose.linear()*p.covariance*pose.linear().transpose()});
        }
    }
    return out;
}
} // 命名空间 midterm
