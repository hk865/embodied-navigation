#pragma once

#include "window.hpp"
#include <fast_livo2_core/core/LIVMapper.h>
#include <sys/socket.h>
#include <deque>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace midterm {

inline void writePose(std::ostream &out, const Pose &pose) {
    Eigen::Quaterniond q(pose.linear());
    out << ' ' << pose.translation().transpose() << ' ' << q.normalized().coeffs().transpose();
}

// 只有既有运行时确认同一子图版本后，回放才能对外使用新修订。没有后台积压或重排。
inline void publishRevision(int fd, uint64_t revision, uint64_t stamp, const Pose &correction,
                            const Pose &body) {
    std::ostringstream row;
    row << std::setprecision(17) << revision << ' ' << stamp;
    writePose(row, correction);
    writePose(row, body);
    row << '\n';
    const auto data = row.str();
    char ack = 0;
    if (send(fd, data.data(), data.size(), MSG_NOSIGNAL) != ssize_t(data.size()) ||
        recv(fd, &ack, 1, 0) != 1 || ack != 'K')
        throw std::runtime_error("子图位姿修订未得到运行时确认");
}

// 控制消费口径独立于估计器。整扫交付滞后时，从相机时刻重放已到达的惯导样本。
// 每个惯导戳最多首发一次，后来的校正只影响未来输出，不回写原生状态。
class Tracking {
    struct Reading {
        uint64_t stamp;
        Point acceleration, gyro;
    };
    static constexpr uint64_t fresh = 250000000;
    std::deque<Reading> recent;
    StatesGroup state;
    Pose prior = Pose::Identity(), correction = Pose::Identity();
    uint64_t anchor = 0, integrated = 0, published = 0, revision = 0;
    std::ofstream output;

    void integrate(LIVMapper &mapper, const Reading &r) {
        mapper.prop_imu_once(state, double(r.stamp - integrated)*1.e-9, r.acceleration, r.gyro);
        integrated = r.stamp;
    }

public:
    explicit Tracking(const std::string &directory): output(directory+"/tracking.txt") {
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output << std::setprecision(17);
    }

    void update(LIVMapper &mapper, uint64_t stamp, const Pose &left, uint64_t version) {
        anchor = stamp;
        revision = version;
        correction = left;
        state = mapper._state;
        integrated = stamp;
        for (const auto &r : recent)
            if (r.stamp > stamp && r.stamp-stamp <= fresh) integrate(mapper, r);
    }

    void measure(LIVMapper &mapper, uint64_t stamp, const sensor_msgs::msg::Imu &msg) {
        const auto &a = msg.linear_acceleration, &g = msg.angular_velocity;
        recent.push_back({stamp, {a.x,a.y,a.z}, {g.x,g.y,g.z}});
        while (stamp-recent.front().stamp > fresh) recent.pop_front();
        if (!anchor || stamp <= anchor || stamp-anchor > fresh) return;
        integrate(mapper, recent.back());
        Pose live = Pose::Identity();
        live.linear() = state.rot_end;
        live.translation() = state.pos_end;
        const Point velocity = correction.linear()*state.vel_end;
        const Point omega = recent.back().gyro-state.bias_g;
        const Pose target = correction*live;
        Pose smooth = target;
        // 参考连续面复访的末速度传输。只衰减地图修正残差，保留本步机体运动。
        if (published && stamp-published <= fresh) {
            const double dt = double(stamp-published)*1.e-9;
            const double keep = std::exp(-dt/.05);
            smooth.translation() += keep*(prior.translation()+dt*velocity-target.translation());
            const Eigen::Quaterniond predicted(prior.linear()*Exp(omega,dt));
            const Eigen::Quaterniond goal(target.linear());
            smooth.linear() = goal.normalized().slerp(keep,predicted.normalized()).toRotationMatrix();
        }
        prior = smooth;
        published = stamp;
        output << stamp << ' ' << anchor << ' ' << revision;
        for (const Pose &pose : {smooth,target,live}) writePose(output,pose);
        output << ' ' << velocity.transpose() << ' ' << omega.transpose() << '\n';
    }
};

} // 命名空间 midterm
