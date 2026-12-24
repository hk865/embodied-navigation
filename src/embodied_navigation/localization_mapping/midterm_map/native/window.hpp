#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <memory>
#include <set>
#include <vector>

namespace midterm {
using Pose = Eigen::Isometry3d;
using Point = Eigen::Vector3d;
using Cell = std::array<int, 3>;

inline Cell cell(const Point &p, double width) {
    return {int(std::floor(p.x()/width)), int(std::floor(p.y()/width)), int(std::floor(p.z()/width))};
}

struct Sample {
    Point body;
    Eigen::Matrix3d covariance;
};

// 拟合坐标系只为重建局部平面服务。发布坐标系按同一时刻的里程计先验独立估计。
enum class Publication { Geometry, Regularized };
using Information = Eigen::Matrix<double,6,6>;
using Tangent = Eigen::Matrix<double,6,1>;

struct Projection {
    Pose delta = Pose::Identity();
    double minimum = 0, ratio = 0;
    bool observable = false;
};

Projection project(const Information &plane, const Tangent &gradient, const Pose &offset);

struct Frame {
    uint64_t stamp = 0;
    Pose world = Pose::Identity(), odom = Pose::Identity();
    Pose initial = Pose::Identity(), published = Pose::Identity();
    Projection projection;
    bool revisable = false;
    std::vector<Sample> points;
    std::set<Cell> visible;
    size_t dynamic_points = 0, dynamic_surface_points = 0, dynamic_roots = 0;

    void index() {
        visible.clear();
        for (size_t i=0; i<points.size(); i+=4)
            visible.insert(cell(world * points[i].body, 1.0));
    }
};
using Key = std::shared_ptr<Frame>;
using Batch = std::vector<Key>;

// 用共同可见体素中心处的两束视线夹角正弦计分。原地旋转和沿同一射线平移均无贡献。
inline double score(const Frame &now, const Frame &old) {
    double value = 0;
    for (const auto &key : now.visible) {
        if (!old.visible.count(key)) continue;
        const Point center(key[0]+.5, key[1]+.5, key[2]+.5);
        const Point a = center - now.world.translation(), b = center - old.world.translation();
        const double sine = a.cross(b).norm() / std::max(1e-9, a.norm()*b.norm());
        value += 1.0 + 3.0*std::min(1.0, sine/.30);
    }
    return value;
}

class Window {
    bool adaptive;
    std::deque<Key> recent;
    Key healthy, pinned;
    std::set<uint64_t> previous;
public:
    static constexpr size_t budget = 10, cache = 36;
    int reactivated = 0;
    explicit Window(bool adaptive): adaptive(adaptive) {}
    size_t resident() const { return recent.size() + (pinned && pinned->stamp < recent.front()->stamp); }
    uint64_t anchor() const { return pinned ? pinned->stamp : 0; }

    Batch push(const Key &frame, bool weak) {
        if (!recent.empty() && frame->stamp <= recent.back()->stamp)
            throw std::invalid_argument("帧时间必须严格递增");
        recent.push_back(frame);
        if (recent.size() > (adaptive ? cache : budget)) recent.pop_front();
        reactivated = 0;
        if (!adaptive) return {recent.begin(), recent.end()};
        frame->index();
        if (weak) pinned = healthy;
        else { healthy = frame; pinned.reset(); }
        Batch out;
        if (pinned) out.push_back(pinned);
        // 最近三帧维持惯导短基线，余量给共视和视差，分数相同优先新帧。
        std::vector<std::pair<double, Key>> ranked;
        for (auto i=recent.rbegin(); i!=recent.rend(); ++i) {
            if (*i == pinned) continue;
            if (i - recent.rbegin() < 3) out.push_back(*i);
            else ranked.emplace_back(score(*frame, **i), *i);
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
            return a.first > b.first;
        });
        for (const auto &entry : ranked) {
            if (out.size() == budget) break;
            out.push_back(entry.second);
        }
        std::sort(out.begin(), out.end(), [](const Key &a, const Key &b) { return a->stamp < b->stamp; });
        for (const auto &k : out)
            if (k != frame && !previous.count(k->stamp)) ++reactivated;
        previous.clear();
        for (const auto &k : out) previous.insert(k->stamp);
        return out;
    }
};

// 里程计旋转由浮点矩阵多次连乘得到。先用单位四元数构造相对旋转，再按当前机身原点求平移。
// 不把 R 的转置近似逆误差经连续 T_WO 与原生状态的往返乘法放大。
inline Pose relativeCorrection(const Pose &world, const Pose &raw) {
    Pose delta = Pose::Identity();
    delta.linear() = (Eigen::Quaterniond(world.linear()) *
                      Eigen::Quaterniond(raw.linear()).conjugate()).normalized().toRotationMatrix();
    delta.translation() = world.translation()-delta.linear()*raw.translation();
    return delta;
}

// 在线只发布当前帧的绝对后验，不将上一次已发布的增量重复积分。
// 复访只替换当时允许修订的关键帧，冻结帧不能在尾端借未来观测解除门控。
inline bool updatePublication(Publication mode, const Batch &batch, bool blocked, Pose &left) {
    auto &now = *batch.back();
    now.published = left * now.odom;
    if (mode == Publication::Geometry || blocked) return false;
    now.revisable = true;
    for (const auto &frame : batch)
        if (frame->revisable && frame->projection.observable)
            frame->published = frame->odom * frame->projection.delta;
    left = relativeCorrection(now.published, now.odom);
    return true;
}

// 退化时禁止整次复位，防止联合旋转和平移把变化重新耦合到弱轴。
class ReanchorGate {
    int consistent = 0;
    uint64_t last = 0, until = 0;
    Point previous = Point::Zero();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
public:
    bool observe(uint64_t stamp, const Point &drift, const Eigen::Matrix3d &R,
                 bool weak, bool supported) {
        if (stamp <= last) throw std::invalid_argument("重复门控时间");
        const double length = drift.norm();
        const bool eligible = stamp >= until && !weak && supported && length > .035 && length <= .25
                              && Eigen::AngleAxisd(R).angle() < .05236;
        const bool follows = stamp-last < 900000000 && (drift-previous).norm() < .015 &&
            drift.dot(previous) > .94*length*previous.norm() &&
            Eigen::AngleAxisd(rotation.transpose()*R).angle() < .005;
        consistent = eligible ? (follows ? consistent+1 : 1) : 0;
        previous = drift;
        rotation = R;
        last = stamp;
        return consistent >= 3;
    }
    void committed() {
        until = last + 10000000000ULL;
        consistent = 0;
    }
};

struct Quality {
    int clusters = 0, observations = 0, accepted = 0;
    double before = 0, after = 0;
    bool retained = false;
};

Quality optimize(const Batch &frames, uint64_t pinned);
std::vector<Sample> cleanMap(const Batch &frames, const Pose &target_from_world, int &supported);
} // 命名空间 midterm
