#include "LIVMapper.h"
#include "bearing.hpp"
#include <omp.h>

namespace joint_frontend {
struct MotionFrame {
    livo_weak::Policy policy = livo_weak::Policy::observe;
    livo_weak::Tracker tracker;
    Eigen::Vector3d previous = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d imu_shift = Eigen::Vector3d::Zero();
    double time = 0;
    std::ofstream trace;
};

void Session::configure_motion(LIVMapper& m) {
    const auto policy = m.node->declare_parameter<std::string>("experiment.adjacent_motion", "off");
    if (policy == "off") return;
    motion_ = std::make_shared<MotionFrame>();
    if (policy == "conflict") motion_->policy = livo_weak::Policy::conflict;
    else if (policy == "continuous") motion_->policy = livo_weak::Policy::continuous;
    else if (policy != "observe") throw std::invalid_argument("invalid adjacent_motion");
    cv::setNumThreads(4);
    if (!m.recorder.active()) return;
    auto& out = motion_->trace;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open("motion.csv");
    out << std::setprecision(17);
    out << "time,dt,near_count,ratio,translation,weak,wx,wy,wz,status,corners,supported,"
           "tracked,checked,inliers,cells,passed,condition,rms,validation_rms,dx,dy,dz,"
           "sigma,imu_shift,lidar_step,lidar_speed,measured_speed,residual,conflict,"
           "applied,gain,prior,after,cost_ms\n";
}

void Session::save_motion_prior(const LIVMapper& m) {
    if (!motion_ || !motion_->time) return;
    // 下一轮无时长的 VIO 传播会覆盖 state_propagat，提前保留本区间速度差。
    const double dt = stamp_ - motion_->time;
    if (dt > 0.)
        motion_->imu_shift = m.state_propagat.vel_end -
                            (m.state_propagat.pos_end - motion_->previous) / dt;
}

void Session::estimate_motion(LIVMapper& m) {
    if (!motion_) return;
    const double start = omp_get_wtime();
    auto& f = *motion_;
    auto& v = *m.vio_manager;
    v.adjacent_updated = false;
    const auto& image = m.LidarMeasures.measures.back().img;
    if (image.empty()) return;
    auto& state = m._state;
    const auto& map = *m.voxelmap_manager;
    const double dt = f.time ? stamp_ - f.time : 0.;
    const livo_weak::Camera camera{v.fx, v.fy, v.cx, v.cy, v.Rci, v.Pci};
    livo_weak::LocalGeometry geometry;
    const M3D cw = v.Rci * state.rot_end.transpose();
    std::vector<livo_weak::Surface> samples;
    samples.reserve(map.pv_list_.size());
    // 沿用当前匹配和写入资格。被拒的近点只能否决被遮挡的背景，不能提供静态深度。
    for (size_t i = 0; i < map.pv_list_.size(); ++i) {
        const auto& item = map.pv_list_[i];
        const auto flags = map.history_flags_[i];
        const bool use = (flags & 14) == 12 &&
                         !(v.hold_ghost && v.hold_ghost(item.history_id)) &&
                         !(v.reject_world && v.reject_world(item.point_w));
        const V3D p = v.Rcl * item.point_b + v.Pcl;
        samples.push_back({p, cw * item.normal, use});
        if (use) {
            const V3D offset = state.rot_end * (map.extR_ * item.point_b + map.extT_);
            const double weight = map.support_used_ && !(flags & 1) ? uncertain_ : 1.;
            geometry.add(offset, item.normal, weight);
        }
    }
    const auto axis = geometry.axis();
    const auto result = f.tracker.advance(image, std::move(samples), camera, f.rotation,
                                          state.rot_end, axis, dt);
    const auto& w = axis.w;
    const double step = w.dot(state.pos_end - f.previous);
    const double speed = w.dot(state.vel_end);
    double observation = 0;
    livo_weak::Update update;
    if (result.status == livo_weak::Status::ready) {
        const V3D delta = camera.imu_step(f.rotation, state.rot_end, result.movement);
        observation = w.dot(delta / dt + f.imu_shift);
        update = livo_weak::correct(f.policy, w, observation, result.sigma, dt,
                                    state.pos_end, state.vel_end, state.cov);
        v.adjacent_updated = update.applied;
    }
    if (!f.trace.is_open()) return;
    f.trace << stamp_ << ',' << dt << ',' << geometry.count << ',' << axis.ratio << ','
            << axis.translation << ',' << axis.active << ',' << w.x() << ',' << w.y() << ','
            << w.z() << ',' << int(result.status) << ',' << result.corners << ','
            << result.supported << ',' << result.tracked << ',' << result.checked << ','
            << result.inliers << ',' << result.cells << ',' << result.passed << ','
            << result.condition << ',' << result.rms << ',' << result.validation_rms << ','
            << result.movement.x() << ',' << result.movement.y() << ',' << result.movement.z()
            << ',' << result.sigma << ',' << w.dot(f.imu_shift) << ',' << step << ',' << speed
            << ',' << observation << ',' << update.residual << ',' << update.conflict << ','
            << update.applied << ',' << update.gain << ',' << update.prior << ',' << update.after
            << ',' << 1000. * (omp_get_wtime() - start) << '\n';
}

void Session::remember_motion(const LIVMapper& m) {
    if (!motion_ || m.LidarMeasures.measures.back().img.empty()) return;
    motion_->time = stamp_;
    motion_->rotation = m._state.rot_end;
    motion_->previous = m._state.pos_end;
}
} // 命名空间 joint_frontend
