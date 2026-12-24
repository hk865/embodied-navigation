// 复用现有相机、激光与原生节点夹具，独立检查真实管理器所有权。
#define main original_ouster_fixture_main
#include "test_ouster_mode.cpp"
#undef main
#include <fast_livo2_core/backend/local_feedback.hpp>

namespace {
void check_local_feedback() {
    auto owner = node("local_feedback_test", {{"vio.grid_size", 16}}, true);
    LIVMapper mapper(owner, owner->get_name());
    auto &manager = *mapper.voxelmap_manager;
    auto &camera = *mapper.vio_manager;
    cv::Mat image(240, 320, CV_8UC1);
    cv::RNG(5).fill(image, cv::RNG::UNIFORM, 0, 255);
    camera.new_frame_ = std::make_unique<Frame>(camera.cam, image);
    const int exposure_id = camera.new_frame_->id_;
    std::vector<pointWithVar> points;
    for (int i = -20; i <= 20; ++i)
        for (int j = -20; j <= 20; ++j) {
            pointWithVar p;
            p.point_w = p.point_b = V3D(i * .057, j * .057, 3.1);
            p.var = M3D::Identity() * .001;
            points.push_back(p);
        }
    mapper._pv_list = points;
    mapper._state.gravity = V3D(0, 0, -9.81);
    mapper._state.vel_end = V3D(.4, .7, .1);
    mapper._state.inv_expo_time = .97;
    mapper._state.bias_a = V3D(.2, .1, .03);
    mapper._state.bias_g = V3D(.01, .02, .03);
    const Eigen::Matrix<double, 19, 19> seed = Eigen::Matrix<double, 19, 19>::Random();
    mapper._state.cov = seed * seed.transpose() + Eigen::Matrix<double, 19, 19>::Identity();
    const auto original = mapper._state;
    fastlivo_backend::LocalFeedback feedback;
    auto staged = feedback.prepare(manager.config_setting_, 100, points);
    feedback.seedVisual(*staged, mapper, M3D::Identity(), V3D::Zero());
    require(!staged->visual.feat_map.empty() && !staged->lidar.voxel_map_.empty(),
            "同源新图缺少激光或视觉支撑");
    require(manager.voxel_map_.empty() && camera.feat_map.empty(), "准备阶段污染原生图");
    mapper.pending_pair.phase = PendingLivoPair::LioReady;
    require(!feedback.commit(mapper, 100, std::move(staged)).applied, "配对中途换图");
    mapper.pending_pair.retire(PendingLivoPair::VioCompleted);
    require(!feedback.commit(mapper, 101, std::move(staged)).applied, "跨帧提交");
    auto first = feedback.commit(mapper, 100, std::move(staged));
    require(first.applied && !first.reanchored && first.voxels && first.visual_voxels,
            "未能同步替换激光及视觉");
    require(camera.new_frame_->id_ == exposure_id && Frame::frame_counter_ == exposure_id + 1,
            "同戳视觉重投影增加了帧号");
    require((mapper._state - original).isZero() && mapper._state.cov == original.cov,
            "纯换图改写原生滤波器");
    staged.reset();
    auto *first_root = manager.voxel_map_.begin()->second;
    auto *first_reference = camera.feat_map.begin()->second;
    auto invalid = feedback.prepare(manager.config_setting_, 200, points,
                                    -M3D::Identity(), V3D::Zero(), true);
    require(!feedback.commit(mapper, 200, std::move(invalid)).applied, "接受反射矩阵");
    auto stale = feedback.prepare(manager.config_setting_, 100, points);
    require(!feedback.commit(mapper, 100, std::move(stale)).applied, "重复换图");
    require(manager.voxel_map_.begin()->second == first_root &&
            camera.feat_map.begin()->second == first_reference && (mapper._state - original).isZero(),
            "拒绝的候选部分生效");

    // 注入非轴对齐刚体变换和非对角协方差，验证偏置、重力与所有交叉项。
    const M3D rotation = Eigen::AngleAxisd(.15, V3D(2, 3, 4).normalized()).toRotationMatrix();
    const V3D translation(.1, -.2, .3);
    for (auto &p : points)
        p.point_w = rotation * p.point_b + translation;
    mapper.state_propagat = mapper.latest_ekf_state = mapper.imu_propagate = manager.state_ = original;
    auto correction = feedback.prepare(manager.config_setting_, 200, points, rotation, translation, true);
    feedback.seedVisual(*correction, mapper, rotation, translation);
    auto second = feedback.commit(mapper, 200, std::move(correction));
    require(second.applied && second.reanchored && second.visual_voxels && second.voxels,
            "重锚换图缺失");
    require(correction->lidar.voxel_map_.begin()->second == first_root &&
            correction->visual.feat_map.begin()->second == first_reference, "旧图所有权未移交");
    correction.reset();
    require(camera.new_frame_->pos().isApprox(translation, 1e-6), "视觉新旧系混杂");
    Eigen::Matrix<double, 19, 19> jac = Eigen::Matrix<double, 19, 19>::Identity();
    for (int i : {3, 7, 16})
        jac.block<3, 3>(i, i) = rotation;
    for (const auto *state : {&mapper._state, &mapper.state_propagat, &mapper.latest_ekf_state,
                              &mapper.imu_propagate, &manager.state_}) {
        require(state->cov.isApprox(jac * original.cov * jac.transpose()), "协方差交叉项换系错误");
        require(state->rot_end.isApprox(rotation) && state->pos_end.isApprox(translation) &&
                state->gravity.isApprox(rotation * original.gravity) &&
                state->vel_end.isApprox(rotation * original.vel_end), "状态未同步换系");
        require(state->inv_expo_time == original.inv_expo_time && state->bias_a == original.bias_a &&
                state->bias_g == original.bias_g, "本体系偏置或曝光被改写");
    }
    require(first.swap_ns < 1000000 && second.swap_ns < 1000000, "交换超出帧边界预算");
    std::cout << "换图与重锚耗时（纳秒） " << first.swap_ns << ' ' << second.swap_ns
              << "，视觉体素数 " << first.visual_voxels << ' ' << second.visual_voxels << '\n';
    for (auto &entry : manager.voxel_map_)
        delete entry.second;
    manager.voxel_map_.clear();
}
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    try {
        check_local_feedback();
        rclcpp::shutdown();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        rclcpp::shutdown();
        return 1;
    }
}
