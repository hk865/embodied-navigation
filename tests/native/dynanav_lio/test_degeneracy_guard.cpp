// 检查原生参数、批次截断、滞回和白化投影，不改动传播器。
#include <fast_livo2_core/core/LIVMapper.h>
#include <gtest/gtest.h>
#include <cmath>
#include <chrono>
#include "velocity_aiding.hpp"

namespace {
using namespace fastlivo_backend;

rclcpp::NodeOptions lidarOptions() {
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        {"common.img_en", 0}, {"common.allow_lio_only", true}, {"preprocess.lidar_type", 0},
        {"extrin_calib.extrinsic_T", std::vector<double>{0.,0.,0.}},
        {"extrin_calib.extrinsic_R", std::vector<double>{1.,0.,0.,0.,1.,0.,0.,0.,1.}},
    });
    return options;
}

TEST(DegeneracyGuard, MapperOffUnlessConfigured) {
    auto options = lidarOptions();
    auto node = std::make_shared<rclcpp::Node>("guard_default", options);
    LIVMapper mapper(node, node->get_name());
    const auto &params = mapper.voxelmap_manager->guard_params;
    EXPECT_FALSE(params.enabled);
    EXPECT_FALSE(params.project);
    auto local = params.for_weight(params.reference_weight / 2);
    EXPECT_EQ(local.lambda_degenerate, 31250);
    EXPECT_EQ(local.lambda_recover, 48750);
    EXPECT_EQ(local.lambda_early_stop, 225000);
    options.append_parameter_override("lio.guard.enabled", true);
    options.append_parameter_override("lio.guard.project", true);
    auto active = std::make_shared<rclcpp::Node>("guard_active", options);
    LIVMapper enabled(active, active->get_name());
    EXPECT_TRUE(enabled.voxelmap_manager->guard_params.enabled);
    EXPECT_TRUE(enabled.voxelmap_manager->guard_params.project);
    options.append_parameter_override("lio.guard.lambda_early_stop", 1.);
    auto invalid = std::make_shared<rclcpp::Node>("guard_invalid", options);
    EXPECT_THROW(LIVMapper(invalid, invalid->get_name()), std::invalid_argument);
}

TEST(DegeneracyGuard, SnapshotOnlyProtectsStaticRowsWhenLioKeepsBoth) {
    auto options = lidarOptions();
    options.append_parameter_override("lio.guard.enabled", true);
    auto node = std::make_shared<rclcpp::Node>("guard_snapshot", options);
    LIVMapper mapper(node, node->get_name());
    auto &map = *mapper.voxelmap_manager;
    map.preserve_lio_rows = true;
    map.guard_length = 1.;
    map.guard_result.is_degenerate = true;
    map.guard_result.selected_count = 1;
    map.guard_result.eigenvectors[18] = 1.;
    // 两个面都能约束弱方向，只有第二个面是静态，导出不能改变原生匹配。
    for (int i = 1; i <= 2; ++i) {
        auto &row = map.ptpl_list_.emplace_back();
        row.guard_static_ = i == 2;
        row.point_b_ = row.center_ = V3D(i, 0., 0.);
        row.normal_ = V3D::UnitX();
    }
    mapper.p_imu->imu_need_init = false;
    mapper.LidarMeasures.last_lio_update_time = 1.;
    mapper.feats_down_body->resize(1);
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::path(testing::TempDir()) / ("guard-export-" + std::to_string(unique));
    ASSERT_TRUE(std::filesystem::create_directory(dir));
    mapper.backend_snapshots = std::make_unique<SnapshotBridge>(BridgeOptions{dir});
    mapper.backendLioSnapshot();
    mapper.backend_snapshots->close();
    EXPECT_EQ(map.ptpl_list_.size(), 2u);
    EXPECT_EQ(mapper.backend_snapshots->stats().written, 1u);
    std::string metadata;
    for (const auto &file : std::filesystem::directory_iterator(dir)) {
        if (!file.is_directory()) continue;
        std::ifstream input(file.path() / "metadata.json");
        std::getline(input, metadata);
    }
    EXPECT_NE(metadata.find(R"("fine_voxel_keys":[[16,0,0]])"), std::string::npos);
    std::filesystem::remove_all(dir);
}

TEST(DegeneracyGuard, CurrentSourceIndexExcludesDynamicReturnsBeforeCompaction) {
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = .5;
    map.config_setting_.max_layer_ = 1;
    map.config_setting_.sigma_num_ = 3.;
    map.config_setting_.layer_init_num_ = {5, 5};
    map.config_setting_.max_points_num_ = 100;
    map.config_setting_.planner_threshold_ = .005;
    std::vector<pointWithVar> points;
    for (int i = 0; i < 30; ++i) {
        auto &p = points.emplace_back();
        p.point_w = p.point_b = V3D(.1 + .05*(i%6), .1 + .05*(i/6), 3.2);
        p.var = p.body_var = M3D::Identity() * .001;
    }
    map.UpdateVoxelMap(points);
    points.resize(3);
    points[0].point_w = V3D(10., 10., 10.);
    map.guard_dynamic_mask = {0, 1, 0};
    std::vector<PointToPlane> matches;
    map.BuildResidualListOMP(points, matches);
    ASSERT_EQ(matches.size(), 2u);
    map.guard_params.enabled = true;
    map.BuildResidualListOMP(points, matches);
    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0].point_b_, points[2].point_b);
    // 旁路筛选时保留原生行，但动态点不能替静态子空间提供秩。
    map.preserve_lio_rows = true;
    map.BuildResidualListOMP(points, map.ptpl_list_);
    ASSERT_EQ(map.ptpl_list_.size(), 2u);
    EXPECT_FALSE(map.ptpl_list_[0].guard_static_);
    EXPECT_TRUE(map.ptpl_list_[1].guard_static_);
    Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(2,6);
    jacobian(0,3) = 2.;
    jacobian(1,4) = 3.;
    Eigen::Matrix<double,6,6> info = jacobian.transpose() * jacobian;
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(6);
    StatesGroup prior;
    map.apply_guard(jacobian, Eigen::VectorXd::Ones(2), prior, info, rhs);
    EXPECT_EQ(info(3,3), 4.);
    EXPECT_EQ(map.guard_result.H_candidate[21], 0.);
    EXPECT_EQ(map.guard_result.H_candidate[28], 9.);
    EXPECT_TRUE(map.guard_activated);
    map.guard_dynamic_mask.clear();
    map.BuildResidualListOMP(points, matches);
    EXPECT_EQ(matches.size(), 2u);
    map.clearMemOutOfMap(1, -1, 1, -1, 1, -1);
}

TEST(DegeneracyGuard, AidingStreamKeepsLatestOnlyInsideCurrentInterval) {
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::path(testing::TempDir()) / ("guard-aiding-" + std::to_string(unique));
    ASSERT_TRUE(std::filesystem::create_directory(dir));
    std::ofstream(dir / "forward.txt") << "0 1 0\n";
    std::ofstream(dir / "proprio.txt") << "1 0 1 0 .1\n1.5 0 2 0 .2\n2 0 3 0 .3\n3 0 4 0 .4\n";
    AidingStream encoder(dir, true, true);
    EXPECT_EQ(encoder.take(0, 1).sigma, 0.);
    const auto current = encoder.take(1, 2);
    EXPECT_EQ(current.velocity_body, V3D(0., 3., 0.));
    EXPECT_EQ(current.axis_body, V3D::UnitY());
    EXPECT_EQ(encoder.take(2, 2.5).sigma, 0.);
    EXPECT_EQ(encoder.take(2.5, 3).sigma, .4);
    std::filesystem::remove(dir / "forward.txt");
    std::filesystem::remove(dir / "proprio.txt");
    std::filesystem::remove(dir);
}

TEST(DegeneracyGuard, StopsReadingOnlyAfterCompleteStrongBatch) {
    DalioBatchSelector selector({true, 2., 6, 9., 3., 5.});
    int reads = 0;
    auto read = [&](size_t i, Vec6 &row) {
        ++reads;
        row[i % 6] = i % 6 < 3 ? 2. : 1.;
        return 10.;
    };
    const auto strong = selector.select_rows(18, read, true);
    EXPECT_EQ(reads, 6);
    EXPECT_EQ(strong.selected_count, 6u);
    EXPECT_TRUE(strong.early_stopped);
    EXPECT_FALSE(strong.is_degenerate);
    EXPECT_FALSE(selector.select_rows(6, read, false).early_stopped);
    const auto starved = selector.select_rows(18, read, false, 3, true);
    EXPECT_TRUE(starved.is_budget_starved);
    EXPECT_FALSE(starved.is_degenerate);
    const auto limited = selector.select_rows(18, read, false, 3);
    EXPECT_TRUE(limited.is_budget_starved);
    EXPECT_FALSE(limited.is_degenerate);
    EXPECT_EQ(limited.H_candidate, starved.H_candidate);
    Mat6 h{}, hp{};
    Vec6 g{1., 2., 3., 4., 5., 6.}, gp{};
    h[1] = h[6] = 0.3;
    project_measurement(h, g, strong, 2., hp, gp);
    EXPECT_EQ(hp, h);
    EXPECT_EQ(gp, g);
}

TEST(DegeneracyGuard, WeakFrameUsesAllRowsAndProjectsInWhitenedCoordinates) {
    DalioBatchSelector selector({true, 2., 6, 9., 3., 5.});
    auto read = [](size_t i, Vec6 &row) {
        row[i] = i < 3 ? 2. : 1.;
        return i == 3 ? 4. : 20.;
    };
    EXPECT_FALSE(selector.select_rows(6, read, false).is_degenerate);
    const auto weak = selector.select_rows(6, read, true);
    EXPECT_TRUE(weak.is_degenerate);
    EXPECT_FALSE(weak.early_stopped);
    EXPECT_EQ(weak.selected_count, 6u);
    EXPECT_EQ(weak.weak_dim, 1u);
    // 构造旋转和平移混合的弱向量，原坐标直接正交投影会产生不同结果。
    auto mixed = weak;
    mixed.eigenvectors.fill(0);
    const double a = std::sqrt(.5);
    mixed.eigenvectors[0] = mixed.eigenvectors[18] = mixed.eigenvectors[3] = a;
    mixed.eigenvectors[21] = -a;
    for (int k : {1, 2, 4, 5})
        mixed.eigenvectors[k*6+k] = 1.;
    Mat6 h{}, hp{};
    h[0] = 4.;
    h[21] = 1.;
    Vec6 g{2., 0., 0., 1., 0., 0.}, gp{};
    project_measurement(h, g, mixed, 2., hp, gp);
    EXPECT_NEAR(hp[0], 2., 1e-12);
    EXPECT_NEAR(hp[3], -1., 1e-12);
    EXPECT_NEAR(hp[18], -1., 1e-12);
    EXPECT_NEAR(hp[21], .5, 1e-12);
    for (double value : gp)
        EXPECT_NEAR(value, 0., 1e-12);
}

TEST(DegeneracyGuard, ContinuousPriorRetainsGradientAndMatchesPropagatedCenter) {
    VoxelMapManager map;
    auto &params = map.guard_params;
    params.enabled = params.normalized = params.project = true;
    params.ratio_enter = 0.01;
    params.prior_strength = 0.5;
    map.ptpl_list_.resize(6);
    for (int i = 0; i < 6; ++i)
        map.ptpl_list_[i].point_b_ = V3D(i < 3 ? 1. : 3., 0., 0.);
    StatesGroup propagated;
    propagated.pos_end[0] = 0.25;
    for (double weight : {1., 100.}) {
        Eigen::MatrixXd rows = Eigen::MatrixXd::Identity(6,6);
        rows.diagonal().head<3>().setConstant(2.);
        rows(3,3) = std::sqrt(.03);
        Eigen::Matrix<double,6,6> info = weight * rows.transpose() * rows;
        Eigen::VectorXd rhs = Eigen::VectorXd::Ones(6);
        map.apply_guard(rows, Eigen::VectorXd::Constant(6, weight), propagated, info, rhs);
        EXPECT_NEAR(map.guard_length, 2., 1e-12);
        EXPECT_NEAR(map.guard_ratio, .005, 1e-12);
        EXPECT_TRUE(map.guard_result.is_degenerate);
        EXPECT_TRUE(map.guard_projected);
        // u=0.5 的平滑权重为 0.5，额外精度为 0.5 × 0.06 × 0.5。
        EXPECT_NEAR(info(3,3), .045 * weight, 1e-10);
        EXPECT_NEAR(rhs(3), 1. + .015 * weight * .25, 1e-10);
        EXPECT_EQ(info(4,4), weight);
        EXPECT_EQ(rhs(4), 1.);
    }
}

TEST(DegeneracyGuard, VelocityUsesFrameRotationAndDtSquared) {
    VoxelMapManager map;
    auto &params = map.guard_params;
    params.enabled = params.normalized = params.project = true;
    params.prior_strength = 0.;
    StatesGroup propagated;
    propagated.rot_end << 0., -1., 0., 1., 0., 0., 0., 0., 1.;
    map.wheel_velocity.axis_body = V3D(0., -1., 0.);
    map.wheel_velocity.velocity_body = 2 * map.wheel_velocity.axis_body;
    map.wheel_velocity.sigma = .5;
    map.visual_velocity.velocity_body = V3D(5., -1., 0.);
    map.visual_velocity.sigma = 1.;
    for (const double dt : {.1, .2}) {
        map.guard_dt = dt;
        Eigen::MatrixXd rows = Eigen::MatrixXd::Identity(6,6);
        rows(3,3) = 0.;
        Eigen::Matrix<double,6,6> info = rows.transpose() * rows;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(6);
        map.apply_guard(rows, Eigen::VectorXd::Ones(6), propagated, info, rhs);
        EXPECT_TRUE(map.used_wheel && map.used_visual);
        EXPECT_NEAR(info(3,3), 5. / (dt * dt), 1e-9);
        EXPECT_NEAR(rhs(3), 9. / dt, 1e-9);
        EXPECT_EQ(info(4,4), 1.);
        EXPECT_EQ(rhs(4), 0.);
    }
}

} // 匿名命名空间

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    rclcpp::init(0, nullptr);
    const int result = RUN_ALL_TESTS();
    rclcpp::shutdown();
    return result;
}
