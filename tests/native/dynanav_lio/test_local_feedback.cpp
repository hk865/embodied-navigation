// 使用与回放相同的原生相机、激光和整对交接夹具。
#define main original_ouster_fixture_main
#include "test_ouster_mode.cpp"
#undef main
#include <fast_livo2_core/backend/local_feedback.hpp>

namespace {
using Feedback = fastlivo_backend::LocalFeedback;

std::vector<pointWithVar> plane(double x, double z, int n = 36) {
    std::vector<pointWithVar> points;
    for (int i = 0; i < n; ++i) {
        pointWithVar p;
        p.point_w = p.point_b = V3D(x + .05 + (i % 3 + 3 * ((i / 6) % 2)) * .08,
                                    .05 + (i / 3 % 2 + 2 * (i / 12)) * .08, z);
        p.var = M3D::Identity() * .0001;
        points.push_back(p);
    }
    return points;
}

// 在真实视觉桶和两个帧内借用缓存中同时登记同一点，检验按点失效的所有权。
VisualPoint *observation(VIOManager &camera, const V3D &p, double variance, int id) {
    auto *point = new VisualPoint(p);
    point->covariance_ = M3D::Identity() * variance;
    auto *feature = new Feature(point, new float[camera.patch_size_total]{}, V2D(160, 120),
                                V3D::UnitZ(), Sophus::SE3<double>(), 0);
    feature->id_ = id;
    point->addFrameRef(feature);
    camera.insertPointIntoVoxelMap(point);
    camera.retrieve_voxel_points.push_back(point);
    auto &s = *camera.visual_submap;
    s.voxel_points.push_back(point);
    s.search_levels.push_back(0);
    s.propa_errors.push_back(id);
    s.errors.push_back(id);
    s.inv_expo_list.push_back(1.);
    s.warp_patch.push_back({float(id)});
    camera.diagnostic_point_ids_[point] = id;
    camera.total_points = int(s.voxel_points.size());
    return point;
}

void finish(LIVMapper &m, uint64_t stamp) {
    m.pending_pair.begin(0, 0, nullptr, stamp, true);
    m.pending_pair.retire(PendingLivoPair::VioCompleted);
}

void check_local_feedback() {
    auto owner = node("local_feedback_test", {{"vio.grid_size", 16}}, true);
    LIVMapper mapper(owner, owner->get_name());
    auto &manager = *mapper.voxelmap_manager;
    auto &camera = *mapper.vio_manager;
    const VOXEL_LOCATION changed(0, 0, 6), outside(1, 0, 6);
    manager.UpdateVoxelMap(plane(0., 3.10));
    manager.UpdateVoxelMap(plane(.5, 3.10));
    auto *old = manager.voxel_map_.at(changed);
    auto *neighbor = manager.voxel_map_.at(outside);
    auto *lost = observation(camera, {.18, .18, 3.1}, .0001, 4);
    auto *kept = observation(camera, {.20, .20, 3.1}, .04, 5);
    auto *far = observation(camera, {.70, .20, 3.1}, .0001, 6);
    auto *far_bucket = camera.feat_map.at(outside);
    auto *hist = kept->obs_.back();
    mapper._state.gravity = V3D(0, 0, -9.81);
    mapper._state.vel_end = V3D(.4, .7, .1);
    mapper._state.inv_expo_time = .97;
    mapper._state.bias_a = V3D(.2, .1, .03);
    mapper._state.bias_g = V3D(.01, .02, .03);
    const Eigen::Matrix<double, 19, 19> seed = Eigen::Matrix<double, 19, 19>::Random();
    mapper._state.cov = seed * seed.transpose() + Eigen::Matrix<double, 19, 19>::Identity();
    const auto original = mapper._state;
    mapper.state_propagat = mapper.latest_ekf_state = mapper.imu_propagate = manager.state_ = original;
    Feedback feedback;
    const auto updated = plane(0., 3.20);
    std::vector<V3D> validation;
    for (const auto &p : plane(.01, 3.19, 24)) validation.push_back(p.point_w);
    finish(mapper, 100);
    auto incomplete = feedback.prepare(mapper, 100, {}, 1, validation);
    require(!feedback.commit(mapper, 100, std::move(incomplete)).applied, "空输入不应提交");
    auto obsolete = feedback.prepare(mapper, 100, updated, 1, validation);
    auto ready = feedback.prepare(mapper, 100, updated, 2, validation);
    require(!feedback.commit(mapper, 100, std::move(obsolete)).applied, "交错旧版覆盖新版");
    obsolete.reset();
    mapper.pending_pair.phase = PendingLivoPair::LioReady;
    require(!feedback.commit(mapper, 100, std::move(ready)).applied, "配对中途换图");
    mapper.pending_pair.phase = PendingLivoPair::Retired;
    require(!feedback.commit(mapper, 101, std::move(ready)).applied, "跨帧提交");
    require(manager.voxel_map_.at(changed) == old && camera.feat_map.at(changed)->voxel_points[0] == lost,
            "准备或拒绝阶段改写原生图");
    auto receipt = feedback.commit(mapper, 100, std::move(ready));
    require(receipt.applied && receipt.pose_seq == 2 && receipt.voxels == 1 &&
            receipt.invalidated == 1 && receipt.preserved == 1 && receipt.visual_voxels == 1,
            "增量范围或版本错误");
    require(manager.voxel_map_.at(changed) != old && manager.voxel_map_.at(outside) == neighbor,
            "误替换无关激光根");
    require(!feedback.commit(mapper, 100, std::move(ready)).applied, "单槽被重复消费");
    ready.reset();
    require(camera.feat_map.at(changed)->voxel_points == std::vector<VisualPoint *>{kept} &&
            kept->obs_.back() == hist && hist->id_ == 5 && camera.feat_map.at(outside) == far_bucket &&
            far_bucket->voxel_points.front() == far, "误删或重建无关历史视觉");
    require(camera.total_points == 2 && camera.visual_submap->voxel_points[0] == kept &&
            camera.visual_submap->warp_patch[0][0] == 5 &&
            camera.retrieve_voxel_points[0] == nullptr && camera.retrieve_voxel_points[1] == kept &&
            camera.diagnostic_point_ids_.size() == 2, "帧内失效引用仍被借用");
    for (auto *state : {&mapper._state, &mapper.state_propagat, &mapper.latest_ekf_state,
                              &mapper.imu_propagate, &manager.state_})
        require(((*state) - original).isZero() && state->cov == original.cov,
                "增量反馈改写原生状态或交叉协方差");
    finish(mapper, 200);
    auto stale = feedback.prepare(mapper, 200, updated, 2, validation);
    require(!feedback.commit(mapper, 200, std::move(stale)).applied, "旧版本在新帧复活");
    auto weak = feedback.prepare(mapper, 200, plane(0., 3.10, 12), 3, validation);
    auto empty = feedback.commit(mapper, 200, std::move(weak));
    require(!empty.applied && empty.empty && empty.pose_seq == 3, "稀疏候选覆盖高支撑原生面");
    require(receipt.swap_ns < 1000000, "交换超出帧边界预算");
    // 相同候选在当前帧更支持旧面时不得覆盖，也不得用孤立一束决定整个根。
    finish(mapper, 300);
    auto reject = feedback.prepare(mapper, 300, plane(0., 3.1), 4, validation);
    require(feedback.commit(mapper, 300, std::move(reject)).empty, "覆盖了留出误差更小的旧面");
    finish(mapper, 400);
    auto sparse = feedback.prepare(mapper, 400, plane(0., 3.1), 5, {V3D(.2,.2,3.1)});
    require(feedback.commit(mapper, 400, std::move(sparse)).empty, "单束主导整个平面");
    finish(mapper, 500);
    auto corner = plane(0., 3.10);
    for (auto &p : corner) p.point_w = V3D(.20, p.point_w.y(), 3.+p.point_w.x());
    auto vertical = feedback.prepare(mapper, 500, corner, 6, validation);
    require(feedback.commit(mapper, 500, std::move(vertical)).empty, "相交垂直面错误替换");
    std::cout << "局部增量换图纳秒 " << receipt.swap_ns << "，视觉失效与保留 "
              << receipt.invalidated << ' ' << receipt.preserved << '\n';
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
