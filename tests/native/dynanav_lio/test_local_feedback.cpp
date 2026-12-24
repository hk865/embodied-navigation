// 使用与回放相同的原生相机、激光和整对交接夹具。
#define main original_ouster_fixture_main
#include "test_ouster_mode.cpp"
#undef main
#include "feedback_sampling.hpp"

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

// 邻根匹配允许视觉点与支撑面位于不同体素。绑定优先于坐标，未绑定点再按几何判别。
void check_neighbor_support() {
    auto owner = node("neighbor_support_test", {{"vio.grid_size", 16}}, true);
    LIVMapper mapper(owner, owner->get_name());
    auto &manager = *mapper.voxelmap_manager;
    auto &camera = *mapper.vio_manager;
    const VOXEL_LOCATION changed(0, 0, 6), outside(1, 0, 6);
    manager.UpdateVoxelMap(plane(0., 3.10));
    manager.UpdateVoxelMap(plane(.5, 3.10));
    auto *old = manager.voxel_map_.at(changed);
    const auto host = old->plane_ptr_->id_;
    const auto other = manager.voxel_map_.at(outside)->plane_ptr_->id_;
    auto *crossing = observation(camera, {.51, .20, 3.10}, .0001, 1);
    auto *foreign = observation(camera, {.49, .20, 3.10}, .0001, 2);
    auto *unbound = observation(camera, {.24, .20, 3.10}, .0001, 3);
    camera.surface_index_.bind(crossing->host_surface_id_, outside, host);
    camera.surface_index_.bind(foreign->host_surface_id_, changed, other);
    std::vector<V3D> held;
    for (const auto &p : plane(.01, 3.19, 24)) held.push_back(p.point_w);
    finish(mapper, 100);
    Feedback feedback;
    auto ready = feedback.prepare(mapper, 100, plane(0., 3.20), 1, held);
    camera.surface_index_.bind(crossing->host_surface_id_, outside, other);
    require(!feedback.commit(mapper, 100, std::move(ready)).applied &&
            manager.voxel_map_.at(changed) == old && camera.total_points == 3,
            "准备后邻桶宿主变化仍提交");
    camera.surface_index_.bind(crossing->host_surface_id_, outside, host);
    camera.surface_index_.bind(unbound->host_surface_id_, changed, other);
    require(!feedback.commit(mapper, 100, std::move(ready)).applied &&
            manager.voxel_map_.at(changed) == old, "准备后无宿主点重新绑定仍提交");
    camera.surface_index_.unbind(unbound->host_surface_id_, changed);
    const auto result = feedback.commit(mapper, 100, std::move(ready));
    require(result.applied && result.invalidated == 2 && result.visual_voxels == 2,
            "邻桶绑定点或未绑定点漏清退");
    ready.reset();
    require(camera.total_points == 1 && camera.visual_submap->voxel_points.front() == foreign &&
            camera.feat_map.at(changed)->voxel_points == std::vector<VisualPoint *>{foreign} &&
            camera.releaseSurfaceSupport({host}, fastlivo_surface::Loss::Retired) == 0 &&
            camera.releaseSurfaceSupport({other}, fastlivo_surface::Loss::Retired) == 1,
            "邻面有效视觉点或反向索引被损坏");
    for (auto &entry : manager.voxel_map_) delete entry.second;
    manager.voxel_map_.clear();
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
    // 真正的表面编号超过 32 位时也必须保持身份。
    const auto surface = old->plane_ptr_->id_ = int64_t(1) << 34;
    camera.surface_index_.bind(lost->host_surface_id_, changed, surface);
    camera.surface_index_.bind(kept->host_surface_id_, changed, surface);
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
    // 同一份留出面证据，前端未压缩与已剔除动态束时都应隔离污染根，保留邻根。
    require(!mapper.midterm_dynamic_enable_, "默认配置改变了原生动态开关");
    mapper._pv_list = {updated[0], updated[1], plane(.5, 3.2).front()};
    midterm::Frame baseline;
    require(midterm::sampleFrame(mapper, baseline) == 3 && baseline.points.size() == 3,
            "关闭动态过滤仍丢失静态支撑");
    mapper.midterm_dynamic_enable_ = true;
    manager.guard_dynamic_mask = mapper.midterm_dynamic_mask_ = {1, 0, 0};
    for (const auto &p : mapper._pv_list)
        for (int j = 0; j < 3; ++j)
            mapper.midterm_pts_lidar_.push_back(float(p.point_b[j]));
    midterm::Frame filtered;
    require(midterm::sampleFrame(mapper, filtered) == 3 && filtered.points.size() == 1 &&
            filtered.dynamic_points == 1 && filtered.dynamic_surface_points == 1 &&
            filtered.dynamic_roots == 1 && filtered.points[0].body.x() > .5,
            "动态束或同根面进入了局部平面拟合");
    mapper._pv_list.erase(mapper._pv_list.begin());
    manager.guard_dynamic_mask.clear();
    midterm::Frame compact;
    require(midterm::sampleFrame(mapper, compact) == 2 && compact.points.size() == 1 &&
            compact.points[0].body.x() > .5, "压缩点列错误复用了原始下标");
    finish(mapper, 50);
    Feedback blocked;
    auto contaminated = blocked.prepare(mapper, 50, updated, 1, validation);
    auto rejected = blocked.commit(mapper, 50, std::move(contaminated));
    require(rejected.empty && !rejected.applied && manager.voxel_map_.at(changed) == old,
            "留出帧的动态面被历史点重建并写回");
    mapper.midterm_dynamic_enable_ = false;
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
    std::vector<VoxelMapManager::ActivePlaneEntry> active;
    manager.collectActivePlanes(active, V3D::Zero(), 10.);
    require(active.size() == 2 && std::any_of(active.begin(), active.end(), [&](const auto &e) {
        return e.node == manager.voxel_map_.at(changed) && e.surface_id == surface;
    }), "热换后粗块索引仍指向已释放的旧树，或复拟合丢失原面身份");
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
    require(camera.releaseSurfaceSupport({surface}, fastlivo_surface::Loss::Retired) == 1 &&
            camera.feat_map.count(changed) == 0 && camera.feat_map.at(outside) == far_bucket,
            "复拟合后旧宿主未保留正确的可撤销视觉绑定");
    std::cout << "局部增量换图纳秒 " << receipt.swap_ns << "，视觉失效与保留 "
              << receipt.invalidated << ' ' << receipt.preserved << '\n';
    // 给同一个提交提供超过上限的独立平面，检查实际写入的指针数量。
    std::vector<pointWithVar> proposals;
    std::vector<VoxelOctoTree *> original_roots;
    std::vector<V3D> checks;
    for (int i = 2; i < 132; ++i) {
        const double x = .5*i;
        manager.UpdateVoxelMap(plane(x, 3.10));
        original_roots.push_back(manager.voxel_map_.at(VOXEL_LOCATION(i, 0, 6)));
        const auto candidate = plane(x, 3.20);
        proposals.insert(proposals.end(), candidate.begin(), candidate.end());
        for (const auto &p : plane(x + .01, 3.19, 24)) checks.push_back(p.point_w);
    }
    finish(mapper, 600);
    auto many = feedback.prepare(mapper, 600, proposals, 7, checks);
    const auto bounded = feedback.commit(mapper, 600, std::move(many));
    size_t replaced = 0;
    for (size_t i = 0; i < original_roots.size(); ++i)
        replaced += manager.voxel_map_.at(VOXEL_LOCATION(i+2, 0, 6)) != original_roots[i];
    require(bounded.voxels == 128 && replaced == bounded.voxels, "平面根预算或回执错误");
    std::cout << "满预算换图纳秒 " << bounded.swap_ns << '\n';
    for (auto &entry : manager.voxel_map_)
        delete entry.second;
    manager.voxel_map_.clear();
}
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    try {
        check_local_feedback();
        check_neighbor_support();
        rclcpp::shutdown();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        rclcpp::shutdown();
        return 1;
    }
}
