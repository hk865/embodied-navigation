// 检查原生参数、批次截断、滞回和白化投影，不改动传播器。
#include <fast_livo2_core/core/LIVMapper.h>
#include <gtest/gtest.h>
#include <cmath>

namespace {
using namespace fastlivo_backend;

TEST(DegeneracyGuard, MapperOffUnlessConfigured) {
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        {"common.img_en", 0}, {"common.allow_lio_only", true}, {"preprocess.lidar_type", 0},
        {"extrin_calib.extrinsic_T", std::vector<double>{0.,0.,0.}},
        {"extrin_calib.extrinsic_R", std::vector<double>{1.,0.,0.,0.,1.,0.,0.,0.,1.}},
    });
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
} // 匿名命名空间

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    rclcpp::init(0, nullptr);
    const int result = RUN_ALL_TESTS();
    rclcpp::shutdown();
    return result;
}
