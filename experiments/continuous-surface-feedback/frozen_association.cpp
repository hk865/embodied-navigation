#include "voxel_map.h"
#include "frozen_association.hpp"
#include "degeneracy_subspace_guard.hpp"
#include <Eigen/Cholesky>
#include <chrono>
#include <numeric>
#include <fstream>
#include <unordered_map>

namespace surface_prior {
namespace {
using Vec = Eigen::Vector3d;
using Mat = Eigen::Matrix3d;
using Clock = std::chrono::steady_clock;

struct Patch {
    Vec center, axis;
    double radius, variance;
    Mat ellipse;
};

struct Bucket {
    std::vector<int> planes;
    std::vector<Vec> optical;
};

using Key = std::array<int, 3>;
struct Hash {
    size_t operator()(const Key &key) const {
        return size_t(key[0])*73856093u ^ size_t(key[1])*19349663u ^ size_t(key[2])*83492791u;
    }
};

std::vector<Patch> patches;
std::unordered_map<Key, Bucket, Hash> buckets;
Usage usage;
bool matching, screening, selecting, blending, timed, averaged, uses_state, mean_time;
double duration;
std::vector<double> offsets;
bool previous_weak = false;
bool active = false;
Mat map_rotation = Mat::Identity();
Vec map_origin = Vec::Zero();
constexpr double pitch = .20;
constexpr double photo_radius = .06;

Key key(const Vec &x) {
    return {int(std::floor(x[0]/pitch)), int(std::floor(x[1]/pitch)), int(std::floor(x[2]/pitch))};
}

template <typename F>
void fill(const Vec &x, double radius, F insert) {
    auto lo = key(x.array()-radius), hi = key(x.array()+radius);
    for (int i=lo[0]; i<=hi[0]; ++i)
        for (int j=lo[1]; j<=hi[1]; ++j)
            for (int k=lo[2]; k<=hi[2]; ++k)
                insert(buckets[{i, j, k}]);
}

const Patch *find(const PointToPlane &row, double &gap) {
    const Vec point = active ? map_rotation*row.point_w_+map_origin : row.point_w_;
    const Vec normal = active ? map_rotation*row.normal_ : row.normal_;
    auto it = buckets.find(key(point));
    if (it == buckets.end())
        return nullptr;
    const Patch *best = nullptr;
    double score = 1.e30;
    for (int id : it->second.planes) {
        const auto &p = patches[id];
        if (std::abs(p.axis.dot(normal)) < .975)
            continue;
        Vec dx = point-p.center;
        const double d = p.axis.dot(dx);
        if (std::abs(d) >= .085 || dx.squaredNorm() > p.radius*p.radius)
            continue;
        const double tangential = dx.dot(p.ellipse*dx);
        if (tangential > 8.)
            continue;
        const double cost = tangential+d*d/(p.variance+.0004);
        if (cost < score) {
            score = cost;
            best = &p;
            gap = d;
        }
    }
    return best;
}
}

void activate(const Mat &rotation, const Vec &origin) {
    if (!matching || blending || screening || timed || uses_state)
        throw std::runtime_error("重投影只允许独立历史图查询或预算查询");
    // 串行回放只有一个消费者，下一次扫描开始前整体替换只读地图的坐标变换。
    map_rotation = rotation;
    map_origin = origin;
    active = true;
}

void configure(const std::string &file, const std::string &arm) {
    active = false;
    mean_time = arm == "velocity_mean";
    uses_state = arm == "velocity_map" || arm == "velocity_local" || arm == "velocity_budget" || mean_time;
    averaged = arm == "averaged";
    timed = arm == "drift" || arm == "timed_map" || arm == "timed_budget" || averaged;
    selecting = arm == "budget" || arm == "sparse_blend" || arm == "timed_budget" || arm == "velocity_budget";
    blending = arm == "blend" || arm == "sparse_blend";
    matching = arm == "map" || arm == "both" || selecting || blending || arm == "timed_map" || averaged
               || arm == "velocity_map" || mean_time;
    screening = arm == "vision" || arm == "both";
    if (!matching && !screening && arm != "local" && arm != "drift" && arm != "velocity_local")
        throw std::runtime_error("未知反馈实验臂");
    if (!matching && !screening)
        return;
    std::ifstream src(file);
    src.exceptions(std::ios::badbit | std::ios::failbit);
    size_t planes, points;
    src >> planes >> points;
    for (size_t i=0; i<planes; ++i) {
        Patch p;
        for (int k=0; k<3; ++k) src >> p.center[k];
        for (int k=0; k<3; ++k) src >> p.axis[k];
        src >> p.radius >> p.variance;
        for (int r=0; r<3; ++r)
            for (int c=0; c<3; ++c) src >> p.ellipse(r,c);
        patches.push_back(p);
        if (matching)
            fill(p.center, p.radius, [i](Bucket &b) { b.planes.push_back(int(i)); });
    }
    for (size_t i=0; i<points; ++i) {
        Vec x;
        src >> x[0] >> x[1] >> x[2];
        if (screening)
            fill(x, photo_radius, [&x](Bucket &b) { b.optical.push_back(x); });
    }
}

// 点云下采样后同一行段常是整片地板，按互质步长确定性地交错取行，避免前缀偏向某一高度。
static std::vector<uint8_t> choose(const std::vector<PointToPlane> &rows, const Mat &rotation,
                                   const Vec &origin) {
    const size_t n = rows.size();
    size_t stride = size_t(n*.61803398875);
    while (std::gcd(stride, n) != 1) ++stride;
    std::vector<fastlivo_backend::Vec6> jac(n);
    // 以单条合格点面测量为单位。仅计选择的信息量，真正更新仍走原始的机体系噪声模型。
    std::vector<double> variance(n, 1.);
    for (size_t i=0; i<n; ++i) {
        const auto &row = rows[(i*stride)%n];
        const auto &normal = row.normal_;
        Vec a = rotation.transpose()*((row.point_w_-origin).cross(normal));
        jac[i] = {a[0], a[1], a[2], normal[0], normal[1], normal[2]};
    }
    fastlivo_backend::DegeneracyGuardParams config;
    config.enabled = true;
    fastlivo_backend::DalioBatchSelector selector(config);
    const auto outcome = selector.select(jac, variance, previous_weak, 0, false);
    usage.stopped += outcome.early_stopped;
    usage.weak += outcome.is_degenerate;
    previous_weak = outcome.is_degenerate;
    std::vector<uint8_t> keep(n);
    for (size_t i=0; i<n; ++i) keep[(i*stride)%n] = outcome.selected_mask[i];
    return keep;
}

static void blend(PointToPlane &row, const Patch &p, double sign, double d) {
    // 一次用邻近四个局部视角与一份独立历史支撑的比例作保守对照，未标定为最优融合比例。
    constexpr double a = .2;
    const double local = row.dis_to_plane_;
    const double remote = sign*d;
    const Vec normal = (1.-a)*row.normal_+a*sign*p.axis;
    const double distance = ((1.-a)*local+a*remote)/normal.norm();
    Eigen::Matrix<double, 1, 6> jac;
    jac << (row.point_w_-row.center_).transpose(), -row.normal_.transpose();
    double variance = jac*row.plane_var_*jac.transpose();
    variance = (1.-a)*std::max(0., variance)+a*p.variance+a*(1.-a)*std::pow(local-remote, 2);
    row.normal_ = normal.normalized();
    row.center_ = row.point_w_-distance*row.normal_;
    row.d_ = -row.normal_.dot(row.center_);
    row.dis_to_plane_ = distance;
    row.plane_var_.setZero();
    row.plane_var_.bottomRightCorner<3,3>() = variance*(row.normal_*row.normal_.transpose());
}

void associate(std::vector<PointToPlane> &rows, const Mat &rotation, const Vec &origin) {
    ++usage.calls;
    usage.considered += int(rows.size());
    if (!matching)
        return;
    auto start = Clock::now();
    const auto selected = selecting ? choose(rows, rotation, origin) : std::vector<uint8_t>();
    for (size_t i=0; i<rows.size(); ++i) {
        if (selecting && !selected[i]) continue;
        auto &row = rows[i];
        ++usage.queried;
        double d;
        const Patch *p = find(row, d);
        if (!p)
            continue;
        // 只替换原本已通过本地关联的测量目标，不追加同一束的第二份因子。
        ++usage.replaced;
        const Vec axis = active ? map_rotation.transpose()*p->axis : p->axis;
        const double sign = axis.dot(row.normal_) < 0. ? -1. : 1.;
        if (blending) {
            blend(row, *p, sign, d);
            continue;
        }
        row.normal_ = sign*axis;
        row.center_ = active ? map_rotation.transpose()*(p->center-map_origin) : p->center;
        row.d_ = -row.normal_.dot(row.center_);
        row.dis_to_plane_ = sign*d;
        // 沿切向的法向扰动与沿法向的平面偏置分开，保留原生机体系测量方差。
        const Mat normal = axis*axis.transpose();
        row.plane_var_.setZero();
        row.plane_var_.topLeftCorner<3,3>() = .012*.012*(Mat::Identity()-normal);
        row.plane_var_.bottomRightCorner<3,3>() = p->variance*normal;
    }
    usage.elapsed_ms += std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

bool uses_velocity() { return uses_state; }
bool models_motion() { return timed || uses_state; }

void interval(double seconds) { duration = seconds; }

void begin_rows() { offsets.clear(); }

void row_time(double milliseconds) {
    // 同步器已经把点的时间转成相对于 IMU 传播起点的毫秒数。下采样后的时间是体素质心时刻。
    const double t = (milliseconds*.001-duration)/.1;
    if (!std::isfinite(t) || t > 1.e-4 || milliseconds < -.01 || duration <= 0.)
        throw std::runtime_error("点时刻超出本次传播区间");
    offsets.push_back(t);
    ++usage.timed_rows;
    usage.first = std::min(usage.first, t);
    usage.last = std::max(usage.last, t);
}

static Eigen::VectorXd relative_time(Eigen::Index n, bool mean) {
    if (size_t(n) != offsets.size())
        throw std::runtime_error("关联行与时间列长度不一致");
    Eigen::VectorXd t = Eigen::Map<const Eigen::VectorXd>(offsets.data(), n);
    if (mean && n) t.setConstant(t.mean());
    return t;
}

Eigen::Vector3d velocity_block(const Eigen::MatrixXd &jac, const Eigen::MatrixXd &weighted,
                               const Eigen::VectorXd &residual, Eigen::Ref<Eigen::MatrixXd> info) {
    auto start = Clock::now();
    // 线速度是世界坐标系的第 7 至 9 列。时间在这里恢复为秒，按扫描终点反推点的平移。
    const Eigen::VectorXd t = .1*relative_time(jac.rows(), mean_time);
    const Eigen::MatrixXd left = weighted.bottomRows(3)*t.asDiagonal();
    info.block(7, 0, 3, 6).noalias() = left*jac;
    info.block(0, 7, 6, 3) = info.block(7, 0, 3, 6).transpose().eval();
    info.block(7, 7, 3, 3).noalias() = left*(t.asDiagonal()*jac.rightCols(3));
    const Vec out = left*residual;
    usage.elapsed_ms += std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    return out;
}

Eigen::VectorXd velocity_solution(const Eigen::Ref<const Eigen::MatrixXd> &posterior,
                                  const Eigen::Ref<const Eigen::MatrixXd> &info,
                                  const Eigen::VectorXd &rhs, const Vec &rate_rhs,
                                  const Eigen::VectorXd &prior, Eigen::Ref<Eigen::MatrixXd> gain) {
    // 行内点来自传播速度，迭代关联只更新了位姿。速度创新中的传播差与迭代回拉项相消。
    gain.noalias() = posterior*info;
    return prior + posterior.leftCols(6)*rhs + posterior.middleCols(7, 3)*rate_rhs
           - gain.leftCols(6)*prior.head(6);
}

void marginalize(const Eigen::MatrixXd &jac, Eigen::MatrixXd &weighted) {
    if (!timed || !jac.rows()) return;
    auto start = Clock::now();
    using Block = Eigen::Matrix<double, 6, 6>;
    Eigen::VectorXd t = relative_time(jac.rows(), averaged);
    // 在当前去畸变结果附近，给一次扫描加一个有先验的六维漂移。只消去增量，不再去畸变。
    Eigen::MatrixXd motion = t.asDiagonal()*jac;
    Block cross = weighted*motion;
    Eigen::MatrixXd right = weighted*t.asDiagonal();
    Block normal = right*motion;
    normal.diagonal().head<3>().array() += 1./(.003*.003);
    normal.diagonal().tail<3>().array() += 1./(.008*.008);
    // 同时作用于信息矩阵和创新项，保留原生状态和协方差更新公式。
    weighted.noalias() -= cross*normal.ldlt().solve(right);
    usage.elapsed_ms += std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

bool exclude(const Eigen::Vector3d &point) {
    ++usage.visual;
    if (!screening)
        return false;
    auto it = buckets.find(key(point));
    if (it == buckets.end())
        return false;
    for (const auto &x : it->second.optical) {
        if ((point-x).squaredNorm() < photo_radius*photo_radius) {
            ++usage.removed;
            return true;
        }
    }
    return false;
}

Usage boundary() {
    const auto last = usage;
    usage = {};
    return last;
}
}
