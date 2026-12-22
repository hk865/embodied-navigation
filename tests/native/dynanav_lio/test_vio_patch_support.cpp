// 在真实前向视觉更新里复现 Go2 的金字塔尺度、额外搜索层和图像边界。
#include "fast_livo2_core/core/vio.h"
#include <gtest/gtest.h>

namespace {
class PatchSupport : public ::testing::Test {
  protected:
    vk::PinholeCamera camera{512, 512, 1., 256., 256., 256., 256.};
    cv::Mat image = cv::Mat(512, 512, CV_8UC1, cv::Scalar(100));
    StatesGroup state, prior;
    VIOManager vio;
    std::vector<std::unique_ptr<VisualPoint>> points;

    void SetUp() override {
        vio.cam = &camera;
        vio.state = &state;
        vio.state_propagat = &prior;
        vio.grid_size = 16;
        vio.patch_size = 8;
        vio.patch_pyrimid_level = 4;
        vio.normal_en = true;
        vio.raycast_en = false;
        vio.inverse_composition_en = false;
        vio.exposure_estimate_en = true;
        vio.img_point_cov = 100.;
        vio.max_iterations = 1;
        vio.setImuToLidarExtrinsic(V3D::Zero(), M3D::Identity());
        std::vector<double> rotation{1,0,0,0,1,0,0,0,1}, translation{0,0,0};
        vio.setLidarToCameraExtrinsic(rotation, translation);
        vio.initializeVIO();
        vio.new_frame_.reset(new Frame(&camera, image));
        vio.compute_jacobian_time = vio.update_ekf_time = 0;
        vio.total_points = 0;
        state.cov.setIdentity();
        state.inv_expo_time = 1.;
        prior = state;
    }

    void add(int u, int v, int search_level) {
        auto xyz = V3D((u-256)/256., (v-256)/256., 1.);
        points.emplace_back(std::make_unique<VisualPoint>(xyz));
        auto &map = *vio.visual_submap;
        map.voxel_points.push_back(points.back().get());
        map.search_levels.push_back(search_level);
        map.warp_patch.emplace_back(vio.warp_len, 100.f);
        map.errors.push_back(-1.f);
        map.inv_expo_list.push_back(1.);
        ++vio.total_points;
    }
};

TEST_F(PatchSupport, CoarseSearchCanLeaveFrameAndRecoverAtNextLevel) {
    // 首趟第 335 号图像的采样锚点。粗层步长 32，需要左右各 160 像素。
    add(416, 96, 2);
    const StatesGroup before = state;
    vio.updateState(image, 3);
    EXPECT_FALSE(vio.last_frame_ekf_updated);
    EXPECT_EQ(vio.visual_submap->errors[0], -1.f);
    EXPECT_EQ((state-before).norm(), 0.);
    vio.updateState(image, 2);
    EXPECT_TRUE(vio.last_frame_ekf_updated);
    EXPECT_EQ(vio.visual_submap->errors[0], 0.f);
}

TEST_F(PatchSupport, GradientAndBilinearFootprintsRespectBothEnds) {
    // 左边恰好到像素 0 可取，右边恰好到 512 已离开图像。
    add(80, 80, 1);
    add(432, 368, 1);
    add(368, 432, 1);
    add(416, 416, 1);
    add(79, 80, 1);
    add(80, 79, 1);
    vio.updateState(image, 3);
    EXPECT_EQ(vio.visual_submap->errors, (std::vector<float>{0, -1, -1, 0, -1, -1}));
    EXPECT_TRUE(vio.last_frame_ekf_updated);
}

TEST_F(PatchSupport, EmptySupportPreservesCovarianceAndClearsOldGain) {
    add(12, 256, 2);
    vio.G.setIdentity();
    vio.computeJacobianAndUpdateEKF(image);
    EXPECT_FALSE(vio.last_frame_ekf_updated);
    EXPECT_EQ((state-prior).norm(), 0.);
    EXPECT_EQ((state.cov-prior.cov).norm(), 0.);
    EXPECT_TRUE(vio.G.isZero());
}

TEST_F(PatchSupport, MeasurementCountsOnlyValidRows) {
    add(256, 256, 0);
    add(12, 256, 2);
    vio.measurement_only = true;
    vio.updateState(image, 0);
    EXPECT_EQ(vio.measurement_pixels, 64);
    EXPECT_DOUBLE_EQ(vio.measurement_information(6, 6), 6400.);
    EXPECT_EQ((state-prior).norm(), 0.);
}
}  // 匿名命名空间
