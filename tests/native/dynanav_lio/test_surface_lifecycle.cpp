#include "fast_livo2_core/core/vio.h"
#include <gtest/gtest.h>

namespace {
using fastlivo_surface::Loss;
std::vector<pointWithVar> plane_points(double height) {
    std::vector<pointWithVar> points;
    for (int x = -3; x <= 3; ++x) {
        for (int y = -2; y <= 2; ++y) {
            auto &p = points.emplace_back();
            p.point_w = V3D(.25 + .04*x, .25 + .05*y, height);
            p.var = M3D::Identity() * .001;
        }
    }
    return points;
}

TEST(SurfaceLifecycle, SameAddressRebuildAndSlidingSubtree) {
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = .5;
    map.config_setting_.max_layer_ = 1;
    map.config_setting_.sigma_num_ = 3;
    map.config_setting_.layer_init_num_ = {5, 5};
    map.config_setting_.max_points_num_ = 100;
    map.config_setting_.planner_threshold_ = .005;
    map.track_surface_lifecycle_ = true;
    const VOXEL_LOCATION key(0, 0, 6);
    auto *root = new VoxelOctoTree(1, 0, 5, 100, .005);
    map.voxel_map_.emplace(key, root);
    map.registerCoarseVoxel(key, root);
    root->octo_state_ = 1;
    root->init_octo_ = true;
    root->voxel_center_[0] = root->voxel_center_[1] = .25;
    root->voxel_center_[2] = 3.25;
    auto *low = root->leaves_[0] = new VoxelOctoTree(1, 1, 5, 100, .005);
    auto *high = root->leaves_[1] = new VoxelOctoTree(1, 1, 5, 100, .005);
    low->init_octo_ = high->init_octo_ = true;
    auto *plane = low->plane_ptr_;
    low->init_plane(plane_points(3.1), plane);
    high->init_plane(plane_points(3.4), high->plane_ptr_);
    const auto old_id = plane->id_, kept_id = high->plane_ptr_->id_;
    ASSERT_GE(old_id, 0);
    ASSERT_NE(old_id, kept_id);
    low->init_plane(plane_points(3.1), plane);
    EXPECT_EQ(old_id, plane->id_);

    std::vector<VoxelMapManager::ActivePlaneEntry> active;
    map.collectActivePlanes(active, V3D::Zero(), 10.);
    ASSERT_EQ(active.size(), 2u);
    EXPECT_EQ(active[0].surface_id, old_id);
    EXPECT_EQ(active[1].surface_id, kept_id);
    EXPECT_TRUE(active[0].root_key == active[1].root_key);
    pointWithVar point;
    point.point_w = V3D(.26, .26, 3.4);
    point.var = M3D::Identity() * .001;
    bool matched = false;
    double probability = 0.;
    PointToPlane residual{};
    map.build_single_residual(point, root, 0, matched, probability, residual);
    ASSERT_TRUE(matched);
    EXPECT_EQ(point.host_surface_id, kept_id);

    ASSERT_EQ(map.applyRetiredNodes({low}, {key}, 100, 50), 1u);
    EXPECT_FALSE(plane->is_init_);
    EXPECT_EQ(plane->id_, -1);
    EXPECT_TRUE(high->plane_ptr_->is_plane_);
    EXPECT_EQ(high->plane_ptr_->id_, kept_id);
    // 写入同根体素的两个叶节点，只有被撤掉的叶处于冷却。
    map.last_map_update_stamp_ns_ = 149;
    auto a = plane_points(3.1).front();
    auto b = plane_points(3.4).front();
    map.UpdateVoxelMap({a, b});
    EXPECT_TRUE(low->temp_points_.empty());
    EXPECT_EQ(high->temp_points_.size(), 1u);
    map.last_map_update_stamp_ns_ = 150;
    std::vector<pointWithVar> restore;
    for (const auto &p : plane_points(3.1))
        if (p.point_w.x() <= .25 && p.point_w.y() <= .25)
            restore.push_back(p);
    map.UpdateVoxelMap(restore);
    ASSERT_TRUE(plane->is_plane_);
    EXPECT_EQ(plane, low->plane_ptr_);
    const auto rebuilt_id = plane->id_;
    EXPECT_NE(rebuilt_id, old_id);
    EXPECT_NE(rebuilt_id, kept_id);

    active.clear();
    std::vector<int64_t> removed;
    map.clearMemOutOfMap(1, -1, 1, -1, 1, -1, &removed);
    EXPECT_EQ(removed, (std::vector<int64_t>{rebuilt_id, kept_id}));
    EXPECT_TRUE(map.voxel_map_.empty());
    EXPECT_TRUE(map.coarse_chunks_.empty());
    EXPECT_EQ(map.lost_surface_ids_.size(), 0u);
}

TEST(SurfaceLifecycle, LastResidualMustMatchOnlyWhenCleaning) {
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = .5;
    map.config_setting_.sigma_num_ = 3.;
    map.config_setting_.max_layer_ = 1;
    std::vector<pointWithVar> points(1);
    points[0].point_w = V3D(1., 1., 3.);
    points[0].host_surface_id = 0;
    points[0].normal = V3D::UnitZ();
    std::vector<PointToPlane> matches;
    map.BuildResidualListOMP(points, matches);
    EXPECT_TRUE(matches.empty());
    EXPECT_EQ(points[0].normal, V3D::UnitZ());
    map.track_surface_lifecycle_ = true;
    map.BuildResidualListOMP(points, matches);
    EXPECT_TRUE(matches.empty());
    EXPECT_EQ(points[0].normal, V3D::Zero());
    EXPECT_EQ(points[0].host_surface_id, -1);
}

TEST(SurfaceLifecycle, RefitLossDetachesPointsAndExposesChildren) {
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = .5;
    auto *root = new VoxelOctoTree(1, 0, 5, 100, .0001);
    root->voxel_center_[0] = root->voxel_center_[1] = .25;
    root->voxel_center_[2] = 3.25;
    root->quater_length_ = .125;
    root->layer_init_num_ = {5, 5};
    root->temp_points_ = plane_points(3.1);
    root->init_octo_tree();
    const auto old = root->plane_ptr_->id_;
    ASSERT_GE(old, 0);
    const VOXEL_LOCATION key(0, 0, 6);
    map.voxel_map_.emplace(key, root);
    map.registerCoarseVoxel(key, root);
    VIOManager vio;
    auto *pt = new VisualPoint(V3D(.2, .2, 3.1));
    vio.insertPointIntoVoxelMap(pt, old);
    for (const auto &p : plane_points(3.4))
        root->UpdateOctoTree(p, 10, &map.lost_surface_ids_);
    ASSERT_FALSE(root->plane_ptr_->is_plane_);
    EXPECT_EQ(root->plane_ptr_->id_, -1);
    EXPECT_EQ(map.lost_surface_ids_, std::vector<int64_t>{old});
    std::vector<VoxelMapManager::ActivePlaneEntry> active;
    map.collectActivePlanes(active, V3D::Zero(), 10.);
    ASSERT_FALSE(active.empty());
    for (const auto &entry : active)
        EXPECT_NE(entry.surface_id, old);
    EXPECT_EQ(vio.releaseSurfaceSupport({old}, Loss::Refit), 0u);
    EXPECT_EQ(pt->host_surface_id_, -1);
    EXPECT_EQ(vio.releaseSurfaceSupport({old}, Loss::Retired), 0u);
    EXPECT_EQ(vio.feat_map.at(key)->voxel_points.at(0), pt);
    map.clearMemOutOfMap(1, -1, 1, -1, 1, -1);
}

TEST(SurfaceLifecycle, VisualOwnershipAndFrameCaches) {
    VIOManager vio;
    vio.visual_submap = new SubSparseMap;
    const VOXEL_LOCATION key(0, 0, 6);
    auto add = [&](double x, int64_t host) {
        auto *point = new VisualPoint(V3D(x, .25, 3.1));
        vio.insertPointIntoVoxelMap(point, host);
        return point;
    };
    auto *old = add(.1, 0);
    auto *kept = add(.2, 1);
    auto *unknown = add(.3, -1);
    auto *other_cell = add(-.01, 0);
    vio.diagnostic_point_ids_ = {{old, 1}, {kept, 2}, {other_cell, 3}};
    vio.visual_submap->voxel_points = {old, kept};
    vio.visual_submap->errors = {1, 2};
    vio.retrieve_voxel_points = {kept, other_cell, old};
    vio.total_points = 2;
    vio.has_ref_patch_cache = true;
    EXPECT_EQ(vio.releaseSurfaceSupport({-1, 999}, Loss::Retired), 0u);
    ASSERT_EQ(vio.total_points, 2);
    ASSERT_EQ(vio.releaseSurfaceSupport({0, 0}, Loss::Retired), 2u);
    ASSERT_EQ(vio.feat_map.size(), 1u);
    EXPECT_EQ(vio.feat_map.at(key)->count, 2);
    EXPECT_EQ(vio.feat_map.at(key)->voxel_points, (std::vector<VisualPoint *>{kept, unknown}));
    EXPECT_TRUE(vio.visual_submap->voxel_points.empty());
    EXPECT_TRUE(vio.visual_submap->errors.empty());
    EXPECT_EQ(vio.total_points, 0);
    EXPECT_FALSE(vio.has_ref_patch_cache);
    EXPECT_EQ(vio.diagnostic_point_ids_.size(), 1u);
    EXPECT_EQ(vio.diagnostic_point_ids_.at(kept), 2u);
    for (auto *p : vio.retrieve_voxel_points)
        EXPECT_EQ(p, nullptr);
    EXPECT_EQ(vio.releaseSurfaceSupport({0}, Loss::Retired), 0u);
    EXPECT_EQ(vio.releaseSurfaceSupport({1}, Loss::Retired), 1u);
    EXPECT_EQ(vio.feat_map.at(key)->voxel_points.at(0), unknown);
}

TEST(SurfaceLifecycle, FrontAndMeasurementFramesPreserveSupport) {
    for (const bool measurement_only : {false, true}) {
        vk::PinholeCamera camera(256, 256, 1., 200., 200., 128., 128.);
        StatesGroup state;
        VIOManager vio;
        vio.cam = &camera;
        vio.state = &state;
        vio.grid_size = 16;
        vio.patch_size = 8;
        vio.patch_pyrimid_level = 2;
        vio.normal_en = true;
        vio.raycast_en = false;
        vio.inverse_composition_en = false;
        vio.img_point_cov = 100.;
        vio.measurement_only = measurement_only;
        vio.setImuToLidarExtrinsic(V3D::Zero(), M3D::Identity());
        std::vector<double> rotation{1,0,0,0,1,0,0,0,1}, translation{0,0,0};
        vio.setLidarToCameraExtrinsic(rotation, translation);
        vio.initializeVIO();
        cv::Mat image(256, 256, CV_8UC1);
        cv::RNG(123).fill(image, cv::RNG::UNIFORM, 0, 255);
        auto points = plane_points(3.1);
        for (auto &p : points) {
            p.normal = V3D::UnitZ();
            p.host_surface_id = 123;
        }
        vio.processFrame(image, points, {}, 1.);
        if (measurement_only)
            vio.finishMeasurementFrame(points);
        ASSERT_FALSE(vio.feat_map.empty());
        EXPECT_GT(vio.releaseSurfaceSupport({123}, Loss::Retired), 0u);
        EXPECT_TRUE(vio.feat_map.empty());
        const auto position = points.front().point_w;
        fastlivo_surface::clear_pending_support(points, {123});
        EXPECT_EQ(points.front().point_w, position);
        EXPECT_EQ(points.front().normal, V3D::Zero());
        EXPECT_EQ(points.front().host_surface_id, -1);
        vio.processFrame(image, points, {}, 2.);
        if (measurement_only)
            vio.finishMeasurementFrame(points);
        EXPECT_TRUE(vio.feat_map.empty());
    }
}
} // namespace
