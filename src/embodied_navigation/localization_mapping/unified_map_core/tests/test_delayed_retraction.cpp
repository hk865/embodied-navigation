#include "embodied_navigation/unified_map_core/retractable_lag.hpp"
#include "test_surface_observation_test_support.hpp"

#include <Eigen/Cholesky>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
using namespace embodied_navigation::unified_map;
using umc_test::require;
using umc_test::Vec;
using States = std::vector<LagVector>;
using Pixel = Eigen::Matrix<double, 8, 1>;
using Clock = std::chrono::steady_clock;
constexpr int event_frame = 10;
constexpr int end_frame = event_frame + 50;
constexpr int64_t frame_ns = 100000000;
constexpr int static_rows = 40;
constexpr int bad_rows = 12;
constexpr double tolerance = 1e-8;
const auto old_surface = encode_surface_id({2, 0, 0}, 1);
const auto new_surface = encode_surface_id({2, 0, 0}, 2);

// 单个实例在一帧内的全部贡献。原始行仅供冷重建和校验，增量路径只触及指定点及图块增广块。
struct Frame {
    std::vector<PoseRow> lidar;
    std::vector<Pixel> pixels;
    PatchGram bad_patch = PatchGram::Zero();
    PoseGram clean = PoseGram::Zero();
    PoseGram observed = PoseGram::Zero();

    PoseGram rebuild() const {
        ScanInformation scan(static_rows);
        for (int i = 0; i < static_rows; ++i) scan.add(i, lidar[i]);
        PatchGram patches = PatchGram::Zero();
        for (const auto &r : pixels) patches.noalias() += r * r.transpose();
        return scan.gram() + eliminate_exposure(patches);
    }
};

struct Factor {
    ScanInformation scan;
    PatchGram patches;
    uint64_t surface = old_surface, revision = 1;
    bool active = true;

    explicit Factor(const Frame &f) : scan(f.lidar.size()), patches(f.bad_patch) {
        for (size_t i = 0; i < f.lidar.size(); ++i) scan.add(i, f.lidar[i]);
        for (const auto &p : f.pixels) patches.noalias() += p * p.transpose();
    }

    PoseGram gram() const { return scan.gram() + eliminate_exposure(patches); }

    bool retract(const Frame &f, uint64_t id, uint64_t version) {
        if (!active || surface != id || revision != version) return false;
        for (size_t i = static_rows; i < f.lidar.size(); ++i)
            require(scan.remove(i), "未命中指定实例的激光行");
        patches -= f.bad_patch;
        active = false;
        return true;
    }
};

// 真值为静止，合成点面行的 x 方向较弱。模拟共享曝光的光度雅可比，不加载图像。
std::vector<Frame> fixture(unsigned seed, int mode) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise;
    auto draw = [&]() { return noise(rng); };
    std::vector<Frame> frames(end_frame + 1);
    for (int t = 1; t <= end_frame; ++t) {
        auto &f = frames[t];
        for (int i = 0; i < static_rows + bad_rows; ++i) {
            const bool bad = i >= static_rows;
            const Vec point{draw(), draw(), draw()};
            Vec normal{0.1 * draw(), draw(), draw()};
            if (bad) normal = Vec::UnitX();
            normal.normalize();
            PoseRow row;
            row << 20 * point.cross(normal), 20 * normal, bad ? -5. : draw() * 0.1;
            if (!bad || (t == event_frame && (mode & 1))) f.lidar.push_back(row);
        }
        for (int i = 0; i < 40; ++i) {
            const bool bad = i >= 32;
            Pixel r;
            for (int j = 0; j < 6; ++j) r[j] = 10 * draw();
            r[3] *= bad ? 2.0 : 0.1;
            r[6] = 3. + draw();
            r[7] = bad ? -0.25 * r[3] : draw() * 0.1;
            if (!bad) f.pixels.push_back(r);
            else if (t == event_frame && (mode & 2)) f.bad_patch.noalias() += r * r.transpose();
        }
        f.clean = f.rebuild();
        f.observed = Factor(f).gram();
    }
    return frames;
}

LagPrior prior() {
    LagPrior p;
    p.H.diagonal() << 400,400,400,100,100,100,100,100,100,2500,2500,2500,2500,2500,2500;
    return p;
}

InertialRows stationary_edge() {
    std::vector<ImuReading> imu;
    for (int i = 0; i <= 20; ++i)
        imu.push_back({i * frame_ns / 20, Vec::Zero(), Vec(0., 0., 9.81)});
    const InertialState s;
    return InertialInterval(imu, s).linearize(s, s, Vec(0., 0., -9.81));
}

template <typename A, typename B>
double relative(const A &x, const B &y) {
    return (x - y).norm() / std::max(1., y.norm());
}

double difference(const States &x, const States &y) {
    require(x.size() == y.size(), "滑窗长度改变");
    double error = 0., norm = 0.;
    for (size_t i = 0; i < x.size(); ++i) {
        error += (x[i] - y[i]).squaredNorm();
        norm += y[i].squaredNorm();
    }
    return std::sqrt(error) / std::max(1., std::sqrt(norm));
}

// 独立组装从首帧起的稠密系统，避免同一求解器自证。
double dense_check(const std::vector<Frame> &frames, const InertialRows &edge, int last, const States &x) {
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(15 * (last + 1), 15 * (last + 1));
    Eigen::VectorXd g = Eigen::VectorXd::Zero(H.rows());
    H.topLeftCorner<15,15>() = prior().H;
    for (int i = 1; i <= last; ++i) {
        const int offset = 15 * i;
        H.block<30,30>(offset - 15, offset - 15) += edge.J.transpose() * edge.J;
        g.segment<30>(offset - 15) += edge.J.transpose() * edge.residual;
        H.block<6,6>(offset, offset) += frames[i].clean.topLeftCorner<6,6>();
        g.segment<6>(offset) += frames[i].clean.topRightCorner<6,1>();
    }
    const auto llt = H.llt();
    require(llt.info() == Eigen::Success, "稠密系统缺秩");
    const Eigen::VectorXd y = llt.solve(-g);
    States target;
    for (int i = last + 1 - static_cast<int>(x.size()); i <= last; ++i)
        target.emplace_back(y.segment<15>(15 * i));
    return difference(x, target);
}

// 退役只改变台账可见状态，验证同格第二槽位不受影响，也不能误报底图已经物理删除。
void check_retirement(int delay) {
    UnifiedSurfaceLedger ledger;
    std::vector<Vec> points;
    for (int i = 1; i <= 4; ++i)
        for (int j = 1; j <= 4; ++j) points.emplace_back(1.2, i * .1, j * .1);
    auto frame = umc_test::make_plane_frame(1, event_frame * frame_ns, points, old_surface);
    for (auto &p : points) p.x() += .15;
    auto adjacent = umc_test::make_plane_frame(1, frame.stamp_ns, points, new_surface);
    frame.lidar_points.insert(frame.lidar_points.end(), adjacent.lidar_points.begin(), adjacent.lidar_points.end());
    require(ledger.ingest_observation_frame(frame), "未建立双槽地图");
    FusedSurfaceEstimate original, sibling, after;
    require(ledger.lookup_surface(old_surface, original) && original.state != LifecycleState::Archived &&
            ledger.lookup_surface(new_surface, sibling), "槽位缺失");
    ObservationFrameRecord decision;
    decision.stamp_ns = (event_frame + delay) * frame_ns;
    decision.retired_surface_ids = {old_surface};
    require(ledger.ingest_observation_frame(decision) && ledger.lookup_surface(old_surface, after) &&
            after.state == LifecycleState::Archived, "显式退役未生效");
    require(ledger.lookup_surface(new_surface, after) && after.state == sibling.state &&
            after.version == sibling.version, "退役误伤相邻槽");
    require(ledger.map().get_surface(old_surface).has_value(), "底图物理记录消失");
}

void check_rebinding(const Frame &f) {
    Factor factor(f);
    factor.surface = new_surface;
    factor.revision++;
    const auto before = factor.gram();
    require(!factor.retract(f, old_surface, 1) && !factor.retract(f, new_surface, 1) &&
            !factor.retract(f, old_surface, 2) && relative(factor.gram(), before) == 0.,
            "旧槽或旧修订错误扣减");
    require(factor.retract(f, new_surface, 2) && !factor.retract(f, new_surface, 2) &&
            !factor.retract(f, old_surface, 1) && relative(factor.gram(), f.clean) < tolerance,
            "重复或乱序扣减破坏正确结果");
}

template <typename F>
double elapsed_us(F &&fn) {
    const auto t = Clock::now();
    fn();
    return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}

// 比较同一窗口和边界先验下的二次目标，省略两者相同的先验常数。
double objective(const LagPrior &boundary, const States &x, int first, const InertialRows &edge,
                 const std::vector<Frame> &frames, const PoseGram &event) {
    double total = x.front().dot(boundary.H * x.front() + 2. * boundary.g);
    for (size_t i = 0; i < x.size(); ++i) {
        const size_t t = first + i;
        const auto &gram = t == event_frame ? event : frames[t].clean;
        PoseRow r;
        r << x[i].head<6>(), 1.;
        total += r.dot(gram * r);
        if (i) total += (edge.J.leftCols<15>() * x[i-1] + edge.J.rightCols<15>() * x[i] +
                          edge.residual).squaredNorm();
    }
    return total;
}

double position_mm(const States &x) { return 1000. * x.back().segment<3>(3).norm(); }

void evaluate(unsigned seed, int mode, int delay, int repeats, const std::vector<Frame> &frames,
              const InertialRows &edge) {
    const int last = event_frame + delay;
    const auto &event = frames[event_frame];
    RetractableLag kept(prior()), oracle(prior()), checkpoint(prior());
    States dirty, clean;
    for (int t = 1; t <= last; ++t) {
        if (t == event_frame) checkpoint = kept;
        kept.append(edge, frames[t].observed);
        oracle.append(edge, frames[t].clean);
        dirty = kept.solve();
        clean = oracle.solve();
    }
    const int first = last + 1 - static_cast<int>(kept.size());
    const bool inside = event_frame >= first;
    require(inside == (delay <= 6), "七节点边界不符合预期");
    const double dense = dense_check(frames, edge, last, clean);
    require(dense < tolerance, "即时剔除与独立稠密解不符");
    const auto boundary = kept.boundary_prior();
    const auto reference = oracle.boundary_prior();
    const double prior_h = relative(boundary.H, reference.H);
    const double prior_g = relative(boundary.g, reference.g);
    if (!inside) require(prior_g > tolerance, "坏观测未进入边界先验");
    else require(prior_h < tolerance && prior_g < tolerance, "窗内更新污染边界先验");
    // 先预热一次。各路径使用同一组已白化 IMU 边和未改动帧的观测块。
    for (int rep = -1; rep < repeats; ++rep) {
        auto lag = kept;
        Factor factor(event);
        States updated, rebuilt, replayed;
        PoseGram reduced = PoseGram::Zero();
        double incremental_us = -1., rebuild_us = -1., replay_us = -1.;
        auto update = [&] {
            if (!inside) {
                updated = lag.solve();
                require(lag.last_eliminations() == 0, "窗外误改已边缘化的状态");
                return;
            }
            incremental_us = elapsed_us([&] {
                require(factor.retract(event, old_surface, 1), "实例撤销未命中");
                reduced = factor.gram();
                lag.replace(event_frame - first, reduced);
                updated = lag.solve();
            });
            require(lag.last_eliminations() == size_t(delay + 1), "消元未从受影响节点开始");
        };
        auto rebuild = [&] {
            rebuild_us = elapsed_us([&] {
                RetractableLag window(boundary);
                for (int t = first; t <= last; ++t) {
                    const PoseGram block = t == event_frame ? event.rebuild() : frames[t].observed;
                    if (t == first) window.replace(0, block);
                    else window.append(edge, block);
                }
                rebuilt = window.solve();
            });
        };
        auto replay = [&] {
            replay_us = elapsed_us([&] {
                auto restored = checkpoint;
                for (int t = event_frame; t <= last; ++t) {
                    restored.append(edge, t == event_frame ? event.rebuild() : frames[t].observed);
                    replayed = restored.solve();
                }
            });
        };
        if (rep % 2) { update(); rebuild(); replay(); }
        else { replay(); rebuild(); update(); }
        const auto &target = inside ? clean : dirty;
        const double h = inside ? relative(reduced.topLeftCorner<6,6>(), event.clean.topLeftCorner<6,6>()) : -1;
        const double g = inside ? relative(reduced.topRightCorner<6,1>(), event.clean.topRightCorner<6,1>()) : -1;
        const double gram = inside ? relative(reduced, event.clean) : -1;
        const double reference_delta = difference(updated, target);
        const double window_delta = difference(updated, rebuilt);
        const double replay_delta = difference(replayed, clean);
        const double cost = objective(boundary, updated, first, edge, frames, reduced);
        const double rebuilt_cost = objective(boundary, rebuilt, first, edge, frames, event.clean);
        const double cost_delta = std::abs(cost - rebuilt_cost) / std::max(1., std::abs(rebuilt_cost));
        require(h < tolerance && g < tolerance && gram < tolerance && reference_delta < tolerance &&
                window_delta < tolerance && replay_delta < tolerance && cost_delta < tolerance, "撤销、重建或重放结果超出误差门限");
        if (rep >= 0)
            std::cout << seed << ',' << mode << ',' << delay << ',' << rep << ',' << (inside ? "replace" : "map_only")
                      << ',' << h << ',' << g << ',' << gram << ',' << prior_h << ',' << prior_g << ','
                      << reference_delta << ',' << window_delta << ',' << replay_delta << ',' << dense << ','
                      << difference(rebuilt, clean) << ',' << cost_delta << ',' << position_mm(dirty) << ',' << position_mm(clean) << ','
                      << position_mm(updated) << ',' << position_mm(replayed) << ',' << incremental_us << ','
                      << rebuild_us << ',' << replay_us << '\n';
    }
}
} // 匿名命名空间

int main(int argc, char **argv) {
    if (argc != 2 || std::stoi(argv[1]) <= 0) return 2;
    const int repeats = std::stoi(argv[1]);
    const auto edge = stationary_edge();
    constexpr int delays[] = {0, 1, 3, 6, 7, 20, 50};
    for (int delay : delays) check_retirement(delay);
    std::cout << std::setprecision(16)
              << "seed,mode,delay,rep,action,H,g,gram,prior_H,prior_g,reference_dx,window_dx,replay_dx,dense_dx,"
                 "window_oracle_dx,objective,keep_mm,oracle_mm,updated_mm,replay_mm,incremental_us,rebuild_us,replay_us\n";
    for (unsigned seed : {13, 37, 71, 101, 127}) {
        for (int mode : {1, 2, 3}) {
            const auto frames = fixture(seed, mode);
            check_rebinding(frames[event_frame]);
            for (int delay : delays) evaluate(seed, mode, delay, repeats, frames, edge);
        }
    }
}
