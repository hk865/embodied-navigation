/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"
#include <utility>

LIVMapper::LIVMapper(rclcpp::Node::SharedPtr &node, std::string node_name)
    : node(node ? node : std::make_shared<rclcpp::Node>(node_name)), extT(0, 0, 0),
      extR(M3D::Identity()) {
    (void)fastlivo_diag::Logger::instance();
    extrinT.assign(3, 0.0);
    extrinR.assign(9, 0.0);
    cameraextrinT.assign(3, 0.0);
    cameraextrinR.assign(9, 0.0);

    p_pre.reset(new Preprocess());
    p_imu.reset(new ImuProcess());

    readParameters(this->node);
    const char *option = std::getenv("FASTLIVO_PIPELINE_MODE");
    pipeline_mode = option ? option : "serial";
    if (pipeline_mode != "serial" && pipeline_mode != "rx_decode" && pipeline_mode != "staged")
        throw std::runtime_error("FASTLIVO_PIPELINE_MODE must be serial, rx_decode or staged");
    const char *copy = std::getenv("FASTLIVO_IMAGE_COPY_OPT");
    if (copy && std::string(copy) != "0" && std::string(copy) != "1")
        throw std::runtime_error("FASTLIVO_IMAGE_COPY_OPT must be 0 or 1");
    image_copy_opt = copy && std::string(copy) == "1";
    const char *imu_priority = std::getenv("FASTLIVO_SERIAL_IMU_PRIORITY");
    if (imu_priority && std::string(imu_priority) != "0" && std::string(imu_priority) != "1")
        throw std::runtime_error("FASTLIVO_SERIAL_IMU_PRIORITY must be 0 or 1");
    serial_imu_priority = imu_priority && std::string(imu_priority) == "1";
    if (serial_imu_priority && pipeline_mode != "serial")
        throw std::runtime_error("FASTLIVO_SERIAL_IMU_PRIORITY requires serial mode");
    const bool ouster_lidar = p_pre->lidar_type == OUST64 && allow_ouster_lidar;
    if ((p_pre->lidar_type != 0 && !ouster_lidar) || use_gps || hilti_en ||
        this->node->get_parameter("preprocess.hilti_en").as_bool() || !lidar_en ||
        (!img_en && !allow_lio_only) || !imu_en)
        throw std::runtime_error("V19 requires generic cloud or Ouster (common.allow_ouster_lidar=true), "
                                 "IMU+RGB, GPS off, HILTI off; "
                                 "LIO-only additionally requires common.allow_lio_only=true");
    if (ouster_lidar && (!require_complete_imu || p_pre->feature_enabled ||
                         p_pre->N_SCANS < 1 || p_pre->N_SCANS > 128 ||
                         p_pre->point_filter_num < 1))
        throw std::runtime_error("Ouster requires common.require_complete_imu=true, "
                                 "feature_extract_enabled=false, scan_line in [1,128], "
                                 "and point_filter_num >= 1");
    if (complete_scan_watermark && (!ouster_lidar || !img_en || !same_pair_vio_handoff ||
                                    !require_complete_imu || p_pre->N_SCANS != 32 ||
                                    lidar_time_offset != 0.0))
        throw std::runtime_error("Complete scan requires OS1 32-line LIVO, same-pair, complete IMU and original LiDAR time");
    if (img_en && !require_complete_imu) {
        RCLCPP_WARN(node->get_logger(), "Unified LIVO waits for IMU coverage at image time");
        require_complete_imu = true;
    }
    loadVoxelConfig(this->node, voxel_config_);

    feats_undistort.reset(new PointCloudXYZI());
    feats_down_body.reset(new PointCloudXYZI());
    feats_down_world.reset(new PointCloudXYZI());
    pcl_w_wait_pub.reset(new PointCloudXYZI());
    pcl_wait_pub.reset(new PointCloudXYZI());
    pcl_wait_save.reset(new PointCloudXYZRGB());
    pcl_wait_save_intensity.reset(new PointCloudXYZI());

    initializeComponents(this->node);

    // 构造唯一统一前端可逆地图与单一先验估计器。所有参数在这里完成有限性、
    // 相互约束与安全下限校验，避免非法外部配置静默污染在线估计。
    using namespace embodied_navigation::live_frontend;
    const auto finite_nonnegative = [&](const char *name) {
        const double value = this->node->get_parameter(name).as_double();
        if (!std::isfinite(value) || value < 0.0)
            throw std::invalid_argument(std::string(name) + " must be finite and nonnegative");
        return value;
    };
    const auto positive = [&](const char *name) {
        const double value = finite_nonnegative(name);
        if (value <= 0.0) throw std::invalid_argument(std::string(name) + " must be positive");
        return value;
    };
    const auto int_at_least = [&](const char *name, int64_t minimum) {
        const int64_t value = this->node->get_parameter(name).as_int();
        if (value < minimum)
            throw std::invalid_argument(std::string(name) + " must be >= " + std::to_string(minimum));
        return value;
    };

    UnifiedFrontendMapConfig map_cfg;
    map_cfg.voxel_size_m = positive("lio.voxel_size");
    if (map_cfg.voxel_size_m < 0.05) throw std::invalid_argument("lio.voxel_size must be >= 0.05");
    map_cfg.ray_max_range_m = finite_nonnegative("lio.ray_max_range_m");
    map_cfg.ray_angular_resolution_rad = finite_nonnegative("lio.ray_angular_resolution_rad");
    const bool free_ray_enabled =
        map_cfg.ray_max_range_m > 0.0 && map_cfg.ray_angular_resolution_rad > 0.0;
    if (!free_ray_enabled) {
        RCLCPP_INFO(this->node->get_logger(),
                    "[UNIFIED_FRONTEND] free-ray eviction disabled: lio.ray_max_range_m=%.3f "
                    "lio.ray_angular_resolution_rad=%.6f (both must be positive)",
                    map_cfg.ray_max_range_m, map_cfg.ray_angular_resolution_rad);
        // 量程或角间隔任一未知即整体关闭，禁止只凭单边参数退役历史面。
        map_cfg.ray_max_range_m = 0.0;
        map_cfg.ray_angular_resolution_rad = 0.0;
    }
    map_cfg.max_slots_per_voxel =
        static_cast<uint32_t>(int_at_least("unified_map.max_slots_per_voxel", 1));
    map_cfg.max_active_surfaces =
        static_cast<size_t>(int_at_least("unified_map.max_active_surfaces", 1));
    map_cfg.local_window_radius_m = finite_nonnegative("unified_map.local_window_radius_m");
    map_cfg.min_plane_points = static_cast<uint32_t>(int_at_least("unified_map.min_plane_points", 3));
    map_cfg.max_plane_thickness_m = positive("unified_map.max_plane_thickness_m");
    map_cfg.min_second_span_m = finite_nonnegative("unified_map.min_second_span_m");
    map_cfg.min_spectral_gap = finite_nonnegative("unified_map.min_spectral_gap");
    map_cfg.curvature_eps_m = finite_nonnegative("unified_map.curvature_eps_m");
    map_cfg.freeze_min_points = static_cast<uint32_t>(int_at_least("unified_map.freeze_min_points", 1));
    map_cfg.support_margin_m = finite_nonnegative("unified_map.support_margin_m");
    map_cfg.active_min_hits = static_cast<uint32_t>(int_at_least("unified_map.active_min_hits", 1));
    map_cfg.verify_min_hits = static_cast<uint32_t>(int_at_least("unified_map.verify_min_hits", 1));
    if (map_cfg.verify_min_hits < map_cfg.active_min_hits)
        throw std::invalid_argument("unified_map.verify_min_hits must be >= active_min_hits");
    map_cfg.verify_span_ns = int_at_least("unified_map.verify_span_ns", 0);
    map_cfg.active_cov_inflation = positive("unified_map.active_cov_inflation");
    if (map_cfg.active_cov_inflation < 1.0)
        throw std::invalid_argument("unified_map.active_cov_inflation must be >= 1.0");
    map_cfg.occlusion_margin_m = finite_nonnegative("unified_map.occlusion_margin_m");
    map_cfg.min_pass_cos = finite_nonnegative("unified_map.min_pass_cos");
    if (map_cfg.min_pass_cos > 1.0)
        throw std::invalid_argument("unified_map.min_pass_cos must be <= 1.0");
    map_cfg.min_clear_range_m = finite_nonnegative("unified_map.min_clear_range_m");
    if (free_ray_enabled && map_cfg.min_clear_range_m >= map_cfg.ray_max_range_m)
        throw std::invalid_argument("unified_map.min_clear_range_m must be < lio.ray_max_range_m");
    map_cfg.dispute_passes = static_cast<uint32_t>(int_at_least("unified_map.dispute_passes", 1));
    map_cfg.archive_passes = static_cast<uint32_t>(int_at_least("unified_map.archive_passes", 1));
    if (map_cfg.archive_passes < map_cfg.dispute_passes)
        throw std::invalid_argument("unified_map.archive_passes must be >= dispute_passes");
    map_cfg.max_texel_footprint_px = finite_nonnegative("unified_map.max_texel_footprint_px");
    map_cfg.min_texel_grid = static_cast<int>(int_at_least("unified_map.min_texel_grid", 1));
    map_cfg.max_texel_grid = static_cast<int>(int_at_least("unified_map.max_texel_grid", 1));
    if (map_cfg.min_texel_grid > map_cfg.max_texel_grid)
        throw std::invalid_argument("unified_map.min_texel_grid must be <= max_texel_grid");
    unified_map_ = std::make_unique<UnifiedFrontendMap>(map_cfg);

    UnifiedFrontendEstimatorConfig est_cfg;
    est_cfg.max_iterations = static_cast<int>(int_at_least("unified_map.max_iterations", 1));
    est_cfg.rot_converge_deg = finite_nonnegative("unified_map.rot_converge_deg");
    est_cfg.trans_converge_cm = finite_nonnegative("unified_map.trans_converge_cm");
    est_cfg.scale_l0_m = positive("unified_map.scale_l0_m");
    est_cfg.chi2_gate = unified_chi2_gate_;
    est_cfg.info_threshold = finite_nonnegative("unified_map.info_threshold");
    est_cfg.min_marginal_gain = finite_nonnegative("unified_map.min_marginal_gain");
    est_cfg.max_selected_surfaces =
        static_cast<size_t>(int_at_least("unified_map.max_selected_surfaces", 1));
    est_cfg.max_selected_lidar_pts = unified_max_selected_;
    est_cfg.huber_delta_lidar_sigma = positive("unified_map.huber_delta_lidar_sigma");
    est_cfg.huber_delta_visual_sigma = positive("unified_map.huber_delta_visual_sigma");
    est_cfg.exposure_estimate_en = exposure_estimate_en;
    est_cfg.zupt_enabled = unified_zupt_enabled_ && control_soft_zupt_enabled;
    est_cfg.selection_enabled = unified_selection_enabled_;
    est_cfg.dynamic_split_enabled = unified_dynamic_split_enabled_;
    est_cfg.visual = visual_cfg_;
    est_cfg.default_model_sigma_m = finite_nonnegative("unified_map.default_model_sigma_m");
    est_cfg.visual_selection.scale_l0_m = est_cfg.scale_l0_m;
    est_cfg.visual_selection.min_grad_norm = finite_nonnegative("unified_map.visual_min_grad_norm");
    est_cfg.visual_selection.min_weak_score = finite_nonnegative("unified_map.visual_min_weak_score");
    est_cfg.visual_selection.base_budget =
        static_cast<size_t>(int_at_least("unified_map.visual_base_budget", 0));
    est_cfg.visual_selection.degeneracy_extra_budget =
        static_cast<size_t>(int_at_least("unified_map.visual_degeneracy_extra_budget", 0));
    est_cfg.visual_selection.grid_cell_px =
        static_cast<int>(int_at_least("unified_map.visual_grid_cell_px", 1));
    est_cfg.visual_selection.max_per_surface =
        static_cast<size_t>(int_at_least("unified_map.visual_max_per_surface", 1));
    unified_estimator_ = std::make_unique<UnifiedFrontendEstimator>(est_cfg);
    RCLCPP_INFO(this->node->get_logger(),
                "[UNIFIED_FRONTEND] voxel=%.3f slots=%u window=%.1fm free_ray=%d selection=%d "
                "selected=%zu chi2=%.2f max_iter=%d visual_budget=%zu+%zu",
                map_cfg.voxel_size_m, map_cfg.max_slots_per_voxel, map_cfg.local_window_radius_m,
                int(free_ray_enabled), int(est_cfg.selection_enabled), est_cfg.max_selected_lidar_pts,
                est_cfg.chi2_gate, est_cfg.max_iterations, est_cfg.visual_selection.base_budget,
                est_cfg.visual_selection.degeneracy_extra_budget);

    initializeFiles();
    initializeBackendSnapshots();
    path.header.stamp = this->node->now();
    path.header.frame_id = odom_frame;
}

void LIVMapper::readParameters(rclcpp::Node::SharedPtr &node) {
    // declare parameters
    this->node->declare_parameter<std::string>("common.lid_topic", "/livox/lidar");
    this->node->declare_parameter<std::string>("common.imu_topic", "/livox/imu");
    this->node->declare_parameter<bool>("common.ros_driver_bug_fix", false);
    this->node->declare_parameter<bool>("common.require_complete_imu", false);
    this->node->declare_parameter<bool>("debug.sensor_sync_diagnostics", false);
    this->node->declare_parameter<int>("common.img_en", 1);
    this->node->declare_parameter<bool>("common.allow_lio_only", false);
    this->node->declare_parameter<bool>("common.allow_ouster_lidar", false);
    complete_scan_watermark = this->node->declare_parameter<bool>("common.complete_scan_watermark", false);
    // 旧配置仍可加载。联合估计没有允许跨帧交接的路径。
    if (!this->node->declare_parameter<bool>("common.same_pair_vio_handoff", true))
        RCLCPP_WARN(node->get_logger(), "Unified LIVO always requires same-pair handoff");
    // Explicit source-cache hard limits. Zero preserves existing configurations;
    // the RTX configuration opts in. Never evict unconsumed sensor evidence.
    for (const auto *name : {"common.max_buffered_images", "common.max_buffered_imu",
                             "common.max_buffered_prop_imu"})
        this->node->declare_parameter<int64_t>(name, 0);
    const auto buffer_limit = [&](const char *name) {
        const auto value = this->node->get_parameter(name).as_int();
        if (value < 0) throw std::invalid_argument(std::string(name) + " must be nonnegative");
        return static_cast<size_t>(value);
    };
    max_buffered_images = buffer_limit("common.max_buffered_images");
    max_buffered_imu = buffer_limit("common.max_buffered_imu");
    max_buffered_prop_imu = buffer_limit("common.max_buffered_prop_imu");
    RCLCPP_INFO(this->node->get_logger(),
                "[PAIR_HANDOFF] enabled=%d cache_caps image=%zu imu=%zu prop_imu=%zu",
                int(same_pair_vio_handoff), max_buffered_images, max_buffered_imu, max_buffered_prop_imu);
    this->node->declare_parameter<int>("common.lidar_en", 1);
    this->node->declare_parameter<std::string>("common.img_topic", "/left_camera/image");

    this->node->declare_parameter<bool>("vio.normal_en", true);
    this->node->declare_parameter<bool>("vio.inverse_composition_en", false);
    this->node->declare_parameter<int>("vio.max_iterations", 5);
    this->node->declare_parameter<int>("vio.img_point_cov", 100);
    this->node->declare_parameter<bool>("vio.raycast_en", false);
    this->node->declare_parameter<bool>("vio.exposure_estimate_en", true);
    this->node->declare_parameter<double>("vio.inv_expo_cov", 0.1);
    this->node->declare_parameter<int>("vio.grid_size", 5);
    this->node->declare_parameter<int>("vio.grid_n_height", 17);
    this->node->declare_parameter<int>("vio.patch_pyrimid_level", 4);
    this->node->declare_parameter<int>("vio.patch_size", 8);
    this->node->declare_parameter<int>("vio.outlier_threshold", 100);
    // Offsets are seconds: LiDAR/image offsets are added, but imu_time_offset
    // is subtracted. exposure_time_init separately shifts image capture time.
    this->node->declare_parameter<double>("time_offset.exposure_time_init", 0.0);
    this->node->declare_parameter<double>("time_offset.img_time_offset", 0.0);
    this->node->declare_parameter<double>("time_offset.imu_time_offset", 0.0);
    this->node->declare_parameter<double>("time_offset.lidar_time_offset", 0.0);
    this->node->declare_parameter<bool>("uav.imu_rate_odom", false);
    this->node->declare_parameter<bool>("uav.gravity_align_en", false);

    this->node->declare_parameter<std::string>("evo.seq_name", "01");
    this->node->declare_parameter<bool>("evo.pose_output_en", false);
    this->node->declare_parameter<double>("imu.gyr_cov", 1.0);
    this->node->declare_parameter<double>("imu.acc_cov", 1.0);
    this->node->declare_parameter<int>("imu.imu_int_frame", 30);
    this->node->declare_parameter<bool>("imu.stationary_initialization_en", false);
    this->node->declare_parameter<double>("imu.init_max_gyro_norm", .03);
    this->node->declare_parameter<double>("imu.init_max_acc_norm_error", 1.2);
    this->node->declare_parameter<double>("imu.init_max_acc_axis_std", .40);
    this->node->declare_parameter<double>("imu.init_max_sample_gap", .03);
    this->node->declare_parameter<double>("imu.init_min_span", 2.9);
    this->node->declare_parameter<bool>("imu.imu_en", true);
    this->node->declare_parameter<bool>("imu.gravity_est_en", true);
    this->node->declare_parameter<bool>("imu.ba_bg_est_en", true);

    // blind is the blind-zone radius in metres (squared below); filter sizes are metres.
    this->node->declare_parameter<double>("preprocess.blind", 0.01);
    this->node->declare_parameter<bool>("preprocess.hilti_en", false);
    this->node->declare_parameter<double>("preprocess.filter_size_surf", 0.5);
    this->node->declare_parameter<int>("preprocess.lidar_type", AVIA);
    this->node->declare_parameter<int>("preprocess.scan_line", 6);
    this->node->declare_parameter<int>("preprocess.point_filter_num", 3);
    this->node->declare_parameter<bool>("preprocess.feature_extract_enabled", false);

    this->node->declare_parameter<int>("pcd_save.interval", -1);
    this->node->declare_parameter<bool>("pcd_save.pcd_save_en", false);
    this->node->declare_parameter<bool>("image_save.img_save_en", false);
    this->node->declare_parameter<int>("image_save.interval", 1);

    this->node->declare_parameter<int>("pcd_save.type", 0);
    this->node->declare_parameter<bool>("pcd_save.colmap_output_en", false);
    this->node->declare_parameter<double>("pcd_save.filter_size_pcd", 0.5);
    this->node->declare_parameter<vector<double>>("extrin_calib.extrinsic_T", vector<double>{});
    this->node->declare_parameter<vector<double>>("extrin_calib.extrinsic_R", vector<double>{});
    this->node->declare_parameter<vector<double>>("extrin_calib.Pcl", vector<double>{});
    this->node->declare_parameter<vector<double>>("extrin_calib.Rcl", vector<double>{});
    this->node->declare_parameter<double>("debug.plot_time", -10);
    this->node->declare_parameter<int>("debug.frame_cnt", 6);

    this->node->declare_parameter<double>("publish.blind_rgb_points", 0.01);
    this->node->declare_parameter<int>("publish.pub_scan_num", 1);
    this->node->declare_parameter<bool>("publish.pub_effect_point_en", false);
    this->node->declare_parameter<bool>("publish.dense_map_en", false);
    this->node->declare_parameter<bool>("publish.publish_base_tf", false);
    this->node->declare_parameter<bool>("publish.post_vio_odometry_en", false);
    this->node->declare_parameter<std::string>("publish.base_frame", "base_footprint");
    this->node->declare_parameter<std::string>("publish.odom_frame", "camera_init");
    this->node->declare_parameter<std::string>("publish.child_frame", "aft_mapped");

    // 仅识别旧参数，禁止从真值订阅或更新。
    this->node->declare_parameter<bool>("common.use_gps", false);
    this->node->declare_parameter<double>("common.gps_cov", 0.01);

    // 控制零速约束、失锁检测和前端特征共享内存。
    this->node->declare_parameter<std::string>("control.cmd_vel_topic", "/cmd_vel");
    this->node->declare_parameter<bool>("control.soft_zupt_enabled", true);
    this->node->declare_parameter<double>("control.residual_divergence_mps", 1.2);
    this->node->declare_parameter<double>("control.divergence_window_s", 0.30);
    this->node->declare_parameter<std::string>("live_map.frontend_features_shm", "");
    this->node->declare_parameter<bool>("unified_map.selection_enabled", true);
    this->node->declare_parameter<int>("unified_map.max_selected", 320);
    this->node->declare_parameter<double>("unified_map.chi2_gate", 16.0);
    this->node->declare_parameter<bool>("unified_map.zupt_enabled", false);
    this->node->declare_parameter<bool>("unified_map.dynamic_split_enabled", true);
    // 统一前端地图与联合估计器参数。旧 YAML 无需新增键；未配置时使用与
    // UnifiedFrontendMapConfig / UnifiedFrontendEstimatorConfig 一致的默认值。
    const std::pair<const char *, int64_t> unified_int_defaults[] = {
        {"unified_map.max_slots_per_voxel", 8},
        {"unified_map.max_active_surfaces", 8000},
        {"unified_map.min_plane_points", 5},
        {"unified_map.freeze_min_points", 50},
        {"unified_map.active_min_hits", 2},
        {"unified_map.verify_min_hits", 3},
        {"unified_map.verify_span_ns", 500000000},
        {"unified_map.dispute_passes", 1},
        {"unified_map.archive_passes", 2},
        {"unified_map.min_texel_grid", 8},
        {"unified_map.max_texel_grid", 64},
        {"unified_map.max_iterations", 8},
        {"unified_map.max_selected_surfaces", 64},
        {"unified_map.visual_base_budget", 8},
        {"unified_map.visual_degeneracy_extra_budget", 24},
        {"unified_map.visual_grid_cell_px", 64},
        {"unified_map.visual_max_per_surface", 4},
    };
    for (const auto &[name, value] : unified_int_defaults)
        this->node->declare_parameter<int64_t>(name, value);
    const std::pair<const char *, double> unified_double_defaults[] = {
        {"lio.ray_max_range_m", 0.0},
        {"lio.ray_angular_resolution_rad", 0.0},
        {"unified_map.local_window_radius_m", 45.0},
        {"unified_map.max_plane_thickness_m", 0.08},
        {"unified_map.min_second_span_m", 0.05},
        {"unified_map.min_spectral_gap", 1e-4},
        {"unified_map.curvature_eps_m", 0.01},
        {"unified_map.support_margin_m", 0.05},
        {"unified_map.active_cov_inflation", 4.0},
        {"unified_map.occlusion_margin_m", 0.25},
        {"unified_map.min_pass_cos", 0.20},
        {"unified_map.min_clear_range_m", 0.30},
        {"unified_map.max_texel_footprint_px", 4.0},
        {"unified_map.rot_converge_deg", 0.01},
        {"unified_map.trans_converge_cm", 0.015},
        {"unified_map.scale_l0_m", 2.0},
        {"unified_map.info_threshold", 20.0},
        {"unified_map.min_marginal_gain", 1e-4},
        {"unified_map.huber_delta_lidar_sigma", 3.0},
        {"unified_map.huber_delta_visual_sigma", 3.0},
        {"unified_map.default_model_sigma_m", 0.01},
        {"unified_map.visual_min_grad_norm", 2.0},
        {"unified_map.visual_min_weak_score", 1e-2},
    };
    for (const auto &[name, value] : unified_double_defaults)
        this->node->declare_parameter<double>(name, value);

    // get parameter
    this->node->get_parameter("common.lid_topic", lid_topic);
    this->node->get_parameter("common.imu_topic", imu_topic);
    this->node->get_parameter("common.ros_driver_bug_fix", ros_driver_fix_en);
    this->node->get_parameter("common.require_complete_imu", require_complete_imu);
    this->node->get_parameter("debug.sensor_sync_diagnostics", sensor_sync_diagnostics);
    this->node->get_parameter("common.img_en", img_en);
    this->node->get_parameter("common.allow_lio_only", allow_lio_only);
    this->node->get_parameter("common.allow_ouster_lidar", allow_ouster_lidar);
    this->node->get_parameter("common.lidar_en", lidar_en);
    this->node->get_parameter("common.img_topic", img_topic);

    this->node->get_parameter("vio.normal_en", normal_en);
    this->node->get_parameter("vio.inverse_composition_en", inverse_composition_en);
    this->node->get_parameter("vio.max_iterations", max_iterations);
    this->node->get_parameter("vio.img_point_cov", IMG_POINT_COV);
    this->node->get_parameter("vio.raycast_en", raycast_en);
    this->node->get_parameter("vio.exposure_estimate_en", exposure_estimate_en);
    this->node->get_parameter("vio.inv_expo_cov", inv_expo_cov);
    this->node->get_parameter("vio.grid_size", grid_size);
    this->node->get_parameter("vio.grid_n_height", grid_n_height);
    this->node->get_parameter("vio.patch_pyrimid_level", patch_pyrimid_level);
    this->node->get_parameter("vio.patch_size", patch_size);
    this->node->get_parameter("vio.outlier_threshold", outlier_threshold);
    this->node->get_parameter("time_offset.exposure_time_init", exposure_time_init);
    this->node->get_parameter("time_offset.img_time_offset", img_time_offset);
    this->node->get_parameter("time_offset.imu_time_offset", imu_time_offset);
    this->node->get_parameter("time_offset.lidar_time_offset", lidar_time_offset);
    this->node->get_parameter("uav.imu_rate_odom", imu_prop_enable);
    this->node->get_parameter("uav.gravity_align_en", gravity_align_en);

    this->node->get_parameter("evo.seq_name", seq_name);
    this->node->get_parameter("evo.pose_output_en", pose_output_en);
    this->node->get_parameter("imu.gyr_cov", gyr_cov);
    this->node->get_parameter("imu.acc_cov", acc_cov);
    this->node->get_parameter("imu.imu_int_frame", imu_int_frame);
    this->node->get_parameter("imu.imu_en", imu_en);
    this->node->get_parameter("imu.gravity_est_en", gravity_est_en);
    this->node->get_parameter("imu.ba_bg_est_en", ba_bg_est_en);

    this->node->get_parameter("preprocess.blind", p_pre->blind);
    p_pre->blind_sqr = p_pre->blind * p_pre->blind;
    this->node->get_parameter("preprocess.filter_size_surf", filter_size_surf_min);
    this->node->get_parameter("preprocess.lidar_type", p_pre->lidar_type);
    this->node->get_parameter("preprocess.scan_line", p_pre->N_SCANS);
    this->node->get_parameter("preprocess.point_filter_num", p_pre->point_filter_num);
    this->node->get_parameter("preprocess.feature_extract_enabled", p_pre->feature_enabled);

    this->node->get_parameter("pcd_save.interval", pcd_save_interval);
    this->node->get_parameter("pcd_save.pcd_save_en", pcd_save_en);
    this->node->get_parameter("pcd_save.type", pcd_save_type);
    this->node->get_parameter("pcd_save.colmap_output_en", colmap_output_en);
    this->node->get_parameter("pcd_save.filter_size_pcd", filter_size_pcd);
    this->node->get_parameter("image_save.img_save_en", img_save_en);
    this->node->get_parameter("image_save.interval", img_save_interval);
    this->node->get_parameter("extrin_calib.extrinsic_T", extrinT);
    this->node->get_parameter("extrin_calib.extrinsic_R", extrinR);
    this->node->get_parameter("extrin_calib.Pcl", cameraextrinT);
    this->node->get_parameter("extrin_calib.Rcl", cameraextrinR);
    this->node->get_parameter("debug.plot_time", plot_time);
    this->node->get_parameter("debug.frame_cnt", frame_cnt);

    this->node->get_parameter("publish.blind_rgb_points", blind_rgb_points);
    this->node->get_parameter("publish.pub_scan_num", pub_scan_num);
    this->node->get_parameter("publish.pub_effect_point_en", pub_effect_point_en);
    this->node->get_parameter("publish.dense_map_en", dense_map_en);
    this->node->get_parameter("publish.publish_base_tf", publish_base_tf);
    this->node->get_parameter("publish.post_vio_odometry_en", post_vio_odometry_en);
    this->node->get_parameter("publish.base_frame", base_frame);
    this->node->get_parameter("publish.odom_frame", odom_frame);
    this->node->get_parameter("publish.child_frame", raw_body_frame);

    // GPS / ground truth fusion
    this->node->get_parameter("common.use_gps", use_gps);

    this->node->get_parameter("control.cmd_vel_topic", cmd_vel_topic);
    this->node->get_parameter("control.soft_zupt_enabled", control_soft_zupt_enabled);
    this->node->get_parameter("control.residual_divergence_mps", control_residual_divergence_mps);
    this->node->get_parameter("control.divergence_window_s", control_divergence_window_s);
    this->node->get_parameter("live_map.frontend_features_shm", frontend_features_shm_path);
    bool unified_sel_en = true;
    int unified_max_sel = 320;
    double unified_chi2 = 16.0;
    this->node->get_parameter("unified_map.selection_enabled", unified_sel_en);
    this->node->get_parameter("unified_map.max_selected", unified_max_sel);
    this->node->get_parameter("unified_map.chi2_gate", unified_chi2);
    this->node->get_parameter("unified_map.zupt_enabled", unified_zupt_enabled_);
    this->node->get_parameter("unified_map.dynamic_split_enabled", unified_dynamic_split_enabled_);
    unified_selection_enabled_ = unified_sel_en;
    if (unified_max_sel < 1 || !std::isfinite(unified_chi2) || unified_chi2 <= 0.0)
        throw std::invalid_argument("invalid unified_map.max_selected or unified_map.chi2_gate");
    unified_max_selected_ = static_cast<size_t>(unified_max_sel);
    unified_chi2_gate_ = unified_chi2;
    if (!(std::isfinite(control_divergence_window_s) && control_divergence_window_s > 0. &&
          std::isfinite(control_residual_divergence_mps) && control_residual_divergence_mps > 0.))
        throw std::invalid_argument("invalid control divergence threshold or window");
}

void LIVMapper::initializeComponents(rclcpp::Node::SharedPtr &node) {
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min,
                                   filter_size_surf_min);

    // 缺省参数是空数组。拒绝越界读取及相机标定缺失时静默退回单位外参。
    if (extrinT.size() != 3 || extrinR.size() != 9 ||
        (img_en && (cameraextrinT.size() != 3 || cameraextrinR.size() != 9)))
        throw std::invalid_argument("invalid LiDAR/IMU or camera extrinsics");
    extT << VEC_FROM_ARRAY(extrinT);
    extR << MAT_FROM_ARRAY(extrinR);

    // 无效标定会污染首帧候选，必须在进入去畸变前拒绝。
    if (!extT.allFinite() || !extR.isUnitary(1e-3) || !(extR.determinant() > 0.))
        throw std::invalid_argument("invalid LiDAR to IMU transform");
    // 消除配置浮点舍入造成的微小正交偏差，避免下游 SO(3) 断言中止。
    extR = Eigen::Quaterniond(extR).normalized().toRotationMatrix();
    if (img_en) {
        // 加载器只查询已声明的本地畸变系数，且未知型号会回退到示例针孔标定。
        const auto &overrides = node->get_node_parameters_interface()->get_parameter_overrides();
        for (const auto &[name, value] : overrides) {
            if ((name.rfind("cam_", 0) == 0 || name == "scale" ||
                 name.rfind("parameter_blackboard.", 0) == 0) && !node->has_parameter(name))
                node->declare_parameter(name, value);
        }
        const auto model = vk::getRemoteParam<std::string>(node, "parameter_blackboard", "cam_model", "");
        if (model != "Pinhole" && model != "Ocam" && model != "EquidistantCamera" &&
            model != "PolynomialCamera" && model != "ATAN")
            throw std::invalid_argument("missing or unknown camera model");
        vk::AbstractCamera *camera = nullptr;
        if (!vk::camera_loader::loadFromRosNs(node, "parameter_blackboard", camera))
            throw std::runtime_error("Camera model not correctly specified.");
        visual_cam_.reset(camera);

        cam_fx_ = visual_cam_->fx();
        cam_fy_ = visual_cam_->fy();
        cam_cx_ = visual_cam_->cx();
        cam_cy_ = visual_cam_->cy();
        const M3D R_L_I = extR.transpose();
        const V3D t_L_I = -extR.transpose() * extT;
        M3D R_C_L;
        V3D t_C_L;
        R_C_L << MAT_FROM_ARRAY(cameraextrinR);
        t_C_L << VEC_FROM_ARRAY(cameraextrinT);
        if (!t_C_L.allFinite() || !R_C_L.isUnitary(1e-3) || !(R_C_L.determinant() > 0.) ||
            !(cam_fx_ > 0. && cam_fy_ > 0.) || !std::isfinite(cam_fx_) || !std::isfinite(cam_fy_) ||
            !std::isfinite(cam_cx_) || !std::isfinite(cam_cy_))
            throw std::invalid_argument("invalid camera calibration");
        R_C_I_ = Eigen::Quaterniond(R_C_L * R_L_I).normalized().toRotationMatrix();
        t_C_I_ = R_C_L * t_L_I + t_C_L;

        visual_cfg_.grid_size = grid_size;
        visual_cfg_.grid_n_height = grid_n_height;
        visual_cfg_.patch_pyramid_level = patch_pyrimid_level;
        visual_cfg_.patch_size = patch_size;
        visual_cfg_.max_iterations = max_iterations;
        visual_cfg_.img_point_cov = IMG_POINT_COV;
        visual_cfg_.outlier_threshold = outlier_threshold;
        visual_cfg_.normal_en = normal_en;
        visual_cfg_.inverse_composition_en = inverse_composition_en;
        visual_cfg_.exposure_estimate_en = exposure_estimate_en;
        visual_cfg_.raycast_en = raycast_en;
        visual_cfg_.colmap_output_en = colmap_output_en;
    }

    p_imu->set_extrinsic(extT, extR);
    p_imu->lidar_type = p_pre->lidar_type;
    p_imu->set_gyr_cov_scale(V3D(gyr_cov, gyr_cov, gyr_cov));
    p_imu->set_acc_cov_scale(V3D(acc_cov, acc_cov, acc_cov));
    p_imu->set_inv_expo_cov(inv_expo_cov);
    p_imu->set_gyr_bias_cov(V3D(0.0001, 0.0001, 0.0001));
    p_imu->set_acc_bias_cov(V3D(0.0001, 0.0001, 0.0001));
    p_imu->set_imu_init_frame_num(imu_int_frame);
    StationaryImuInitialization::Limits initialization_limits;
    bool stationary_initialization_en = false;
    node->get_parameter("imu.stationary_initialization_en", stationary_initialization_en);
    node->get_parameter("imu.init_max_gyro_norm", initialization_limits.gyro_norm);
    node->get_parameter("imu.init_max_acc_norm_error",
                        initialization_limits.acceleration_norm_error);
    node->get_parameter("imu.init_max_acc_axis_std", initialization_limits.acceleration_axis_std);
    node->get_parameter("imu.init_max_sample_gap", initialization_limits.max_sample_gap);
    node->get_parameter("imu.init_min_span", initialization_limits.min_span);
    p_imu->configure_stationary_initialization(stationary_initialization_en, initialization_limits);

    if (!imu_en)
        p_imu->disable_imu();
    if (!gravity_est_en)
        p_imu->disable_gravity_est();
    if (!ba_bg_est_en)
        p_imu->disable_bias_est();
    if (!exposure_estimate_en)
        p_imu->disable_exposure_est();

    slam_mode_ = (img_en && lidar_en) ? LIVO : imu_en ? ONLY_LIO : ONLY_LO;
}

void LIVMapper::initializeFiles() {
    const std::filesystem::path &log_dir = log_directory;
    std::error_code create_error;
    std::filesystem::create_directories(log_dir, create_error);
    if (create_error) {
        RCLCPP_WARN(this->node->get_logger(),
                    "Cannot create log directory '%s': %s. File logging is disabled.",
                    log_dir.c_str(), create_error.message().c_str());
        pcd_save_en = false;
        img_save_en = false;
        pose_output_en = false;
        colmap_output_en = false;
        return;
    }

    auto ensure_output_directory = [this](const std::filesystem::path &directory,
                                          const char *output_name) {
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error) {
            RCLCPP_ERROR(this->node->get_logger(),
                         "Cannot create %s directory '%s': %s. This output is disabled.",
                         output_name, directory.c_str(), error.message().c_str());
            return false;
        }
        return true;
    };

    if (pcd_save_en && !ensure_output_directory(log_dir / "pcd", "PCD"))
        pcd_save_en = false;
    if (img_save_en && !ensure_output_directory(log_dir / "image", "image"))
        img_save_en = false;
    if (pose_output_en)
        ensure_output_directory(log_dir / "result", "pose");

    if (colmap_output_en && ensure_output_directory(log_dir / "Colmap/sparse/0", "COLMAP"))
        fout_points.open(log_dir / "Colmap/sparse/0/points3D.txt", std::ios::out);
    if (pcd_save_en)
        fout_lidar_pos.open(log_dir / "pcd/lidar_poses.txt", std::ios::out);
    if (img_save_en)
        fout_visual_pos.open(log_dir / "image/image_poses.txt", std::ios::out);
    if (std::getenv("FASTLIVO_DISABLE_STATE_LOG") &&
        std::string(std::getenv("FASTLIVO_DISABLE_STATE_LOG")) == "1")
        return;
    fout_pre.open((log_dir / "mat_pre.txt").string(), std::ios::out);
    fout_out.open((log_dir / "mat_out.txt").string(), std::ios::out);
    RCLCPP_INFO(node->get_logger(), "[DEMO_LOG] directory=%s", log_dir.c_str());
}

void LIVMapper::initializeSubscribersAndPublishers(rclcpp::Node::SharedPtr &node,
                                                   image_transport::ImageTransport &it_) {
    auto replay_qos = rclcpp::SensorDataQoS().keep_last(64);
    const char *replay_reliable = std::getenv("FASTLIVO_REPLAY_RELIABLE");
    if (replay_reliable && std::string(replay_reliable) == "1") replay_qos.reliable();
    if (complete_scan_watermark) {
        // Exact ROS remaps do not apply to a suffix. Resolve the selected base
        // input first, then subscribe to that source's typed envelope.
        const auto complete_topic = this->node->get_node_topics_interface()->resolve_topic_name(lid_topic) + "/complete_scan";
        sub_pcl = this->node->create_subscription<fastlivo_scan::Certificate>(
            complete_topic, (replay_reliable && std::string(replay_reliable) == "1") ? replay_qos : rclcpp::SensorDataQoS().keep_last(4),
            std::bind(&LIVMapper::receive_complete_scan, this, std::placeholders::_1));
        RCLCPP_INFO(node->get_logger(), "[COMPLETE_SCAN] enabled topic=%s contract=1", complete_topic.c_str());
    } else if (p_pre->lidar_type == AVIA) {
        sub_pcl = this->node->create_subscription<livox_ros_driver2::msg::CustomMsg>(
            lid_topic, (replay_reliable && std::string(replay_reliable) == "1") ? replay_qos : rclcpp::SensorDataQoS().keep_last(4),
            std::bind(&LIVMapper::livox_pcl_cbk, this, std::placeholders::_1));
    } else {
        sub_pcl = this->node->create_subscription<sensor_msgs::msg::PointCloud2>(
            lid_topic, (replay_reliable && std::string(replay_reliable) == "1") ? replay_qos : rclcpp::SensorDataQoS().keep_last(4),
            std::bind(&LIVMapper::receive_cloud, this, std::placeholders::_1));
    }
    if (serial_imu_priority) {
        imu_priority_group =
            this->node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
        rclcpp::SubscriptionOptions imu_options;
        imu_options.callback_group = imu_priority_group;
        sub_imu = this->node->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic, (replay_reliable && std::string(replay_reliable) == "1") ? rclcpp::QoS(replay_qos).keep_last(2048) : rclcpp::SensorDataQoS().keep_last(512),
            std::bind(&LIVMapper::receive_imu, this, std::placeholders::_1), imu_options);
    } else {
        sub_imu = this->node->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic, (replay_reliable && std::string(replay_reliable) == "1") ? rclcpp::QoS(replay_qos).keep_last(2048) : rclcpp::SensorDataQoS().keep_last(512),
            std::bind(&LIVMapper::receive_imu, this, std::placeholders::_1));
    }
    if (img_en) {
        sub_img = this->node->create_subscription<sensor_msgs::msg::Image>(
            img_topic, (replay_reliable && std::string(replay_reliable) == "1") ? replay_qos : rclcpp::SensorDataQoS().keep_last(4),
            std::bind(&LIVMapper::receive_image, this, std::placeholders::_1));
    }
    pubControlHealth = this->node->create_publisher<std_msgs::msg::String>("/dynanav/control/health", 10);
    sub_executed_cmd = this->node->create_subscription<geometry_msgs::msg::TwistStamped>(
        "/dynanav/control/command", rclcpp::SensorDataQoS().keep_last(32),
        [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr msg) {
            const auto &v = msg->twist;
            std::lock_guard<std::mutex> lock(mtx_cmd_vel);
            const auto &stamp = msg->header.stamp;
            const double seconds = stamp.sec >= 0 && stamp.nanosec < 1'000'000'000U
                ? stamp2Sec(stamp) : -1.;
            commands_.push({seconds, diag_receipt(), V3D(v.linear.x, v.linear.y, v.angular.z)}, true);
        });
    if (!cmd_vel_topic.empty()) {
        sub_cmd_vel = this->node->create_subscription<geometry_msgs::msg::Twist>(
            cmd_vel_topic, rclcpp::SensorDataQoS().keep_last(1),
            std::bind(&LIVMapper::cmd_vel_cbk, this, std::placeholders::_1));
        RCLCPP_INFO(this->node->get_logger(),
                    "[LIVE_FRONTEND] cmd_vel=%s soft_zupt=%d div_mps=%.2f lvft_shm=%s",
                    cmd_vel_topic.c_str(), int(control_soft_zupt_enabled),
                    control_residual_divergence_mps, frontend_features_shm_path.c_str());
    }

    pubNavigationCloud =
        this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_full", 10);
    pubDynamicCloud =
        this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/dynanav/slam/dynamic_cloud", 10);
    pubLaserCloudFullRes =
        this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", 100);
    pubNormal = this->node->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/visualization_marker", 100);
    pubSubVisualMap = this->node->create_publisher<sensor_msgs::msg::PointCloud2>(
        "/cloud_visual_sub_map_before", 100);
    pubLaserCloudEffect =
        this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", 100);
    pubLaserCloudMap =
        this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/Laser_map", 100);
    pubOdomAftMapped =
        this->node->create_publisher<nav_msgs::msg::Odometry>("/aft_mapped_to_init", 10);
    if (post_vio_odometry_en) {
        pubPostVioOdometry =
            this->node->create_publisher<nav_msgs::msg::Odometry>("/post_vio_odometry", 10);
        pubPostVioOdometryStatus = this->node->create_publisher<std_msgs::msg::String>(
            "/post_vio_odometry_status", 10);
    }
    pubPath = this->node->create_publisher<nav_msgs::msg::Path>("/path", 10);
    plane_pub = this->node->create_publisher<visualization_msgs::msg::Marker>("/planner_normal", 1);
    voxel_pub = this->node->create_publisher<visualization_msgs::msg::MarkerArray>("/voxels", 1);
    pubLaserCloudDyn = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj", 100);
    pubLaserCloudDynRmed =
        this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj_removed", 100);
    pubLaserCloudDynDbg =
        this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj_dbg_hist", 100);
    mavros_pose_publisher = this->node->create_publisher<geometry_msgs::msg::PoseStamped>(
        "/mavros/vision_pose/pose", 10);
    pubImage = this->node->create_publisher<sensor_msgs::msg::Image>("/rgb_img", 1);
    RCLCPP_INFO(this->node->get_logger(),
                "[ INIT ] rgb_img publisher created, node=%s serial_imu_priority=%d",
                this->node->get_name(), int(bool(imu_priority_group)));
    pubImuPropOdom =
        this->node->create_publisher<nav_msgs::msg::Odometry>("/LIVO2/imu_propagate", 10000);
    imu_prop_timer =
        this->node->create_wall_timer(0.004s, std::bind(&LIVMapper::receive_tick, this));
    voxel_map_pub_ =
        this->node->create_publisher<visualization_msgs::msg::MarkerArray>("/planes", 10000);
}

void LIVMapper::cmd_vel_cbk(const geometry_msgs::msg::Twist::ConstSharedPtr &msg_in) {
    // 无戳兼容入口使用本节点 ROS 时钟。与扫描时域不同或消息滞留时拒绝。
    std::lock_guard<std::mutex> lock(mtx_cmd_vel);
    commands_.push({node->now().seconds(), diag_receipt(),
                    V3D(msg_in->linear.x, msg_in->linear.y, msg_in->angular.z)}, false);
}

void LIVMapper::publishControlHealth(double scan_s, const live_control::Verdict &verdict) {
    if (verdict.changed && verdict.degraded) {
        RCLCPP_ERROR(node->get_logger(),
                     "[CONTROL_DIVERGENCE] residual_mps=%.3f pos_norm=%.2f",
                     verdict.residual_mps.value_or(-1.), _state.pos_end.norm());
    } else if (verdict.changed) {
        RCLCPP_INFO(node->get_logger(), "[CONTROL_RECOVERED]");
    }
    std_msgs::msg::String health;
    health.data = nlohmann::json{
        {"stamp_ns", std::llround(scan_s * 1e9)},
        {"degraded_vio", verdict.degraded},
        {"residual_mps", verdict.residual_mps ? nlohmann::json(*verdict.residual_mps)
                                              : nlohmann::json(nullptr)},
    }.dump();
    pubControlHealth->publish(health);
}

void LIVMapper::prepareLiveControl(LidarFrameInput &frame) {
    const double scan_s = LidarMeasures.last_lio_update_time;
    {
        std::lock_guard<std::mutex> lock(mtx_cmd_vel);
        frame.command = commands_.at(scan_s, diag_receipt());
    }
    // 留下同戳的修正前检查，终态再由 on_vio 复核。该监视器不写滤波状态。
    const auto &prior = frame.prior;
    const auto verdict = control_monitor_.on_lio(
        scan_s, prior.pos_end, prior.rot_end.transpose() * prior.vel_end, frame.command,
        control_residual_divergence_mps, control_divergence_window_s, true);
    frame.control_allows_stationary = verdict.allow_stationary;
    if (verdict.degraded) publishControlHealth(scan_s, verdict);

    // 在切换到无 IMU 的图像包前，按本次传播用过的真实样本构造静止窗口。
    const double scale = G_m_s2 / p_imu->IMU_mean_acc_norm;
    for (const auto &sample : LidarMeasures.measures.back().imu) {
        const auto &a = sample->linear_acceleration;
        const auto &w = sample->angular_velocity;
        frame.imu_window.add(stamp2Sec(sample->header.stamp),
                             V3D(a.x, a.y, a.z) * scale - prior.bias_a,
                             V3D(w.x, w.y, w.z) - prior.bias_g);
    }
}

void LIVMapper::savePCD() {
    if (pcd_save_en &&
        (pcl_wait_save->points.size() > 0 || pcl_wait_save_intensity->points.size() > 0) &&
        pcd_save_interval < 0) {
        std::string raw_points_dir = (log_directory / "pcd/all_raw_points.pcd").string();
        std::string downsampled_points_dir =
            (log_directory / "pcd/all_downsampled_points.pcd").string();
        pcl::PCDWriter pcd_writer;

        if (img_en) {
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr downsampled_cloud(
                new pcl::PointCloud<pcl::PointXYZRGB>);
            pcl::VoxelGrid<pcl::PointXYZRGB> voxel_filter;
            voxel_filter.setInputCloud(pcl_wait_save);
            voxel_filter.setLeafSize(filter_size_pcd, filter_size_pcd, filter_size_pcd);
            voxel_filter.filter(*downsampled_cloud);

            try {
                pcd_writer.writeBinary(raw_points_dir,
                                       *pcl_wait_save); // Save the raw point cloud data
            } catch (const pcl::IOException &error) {
                RCLCPP_ERROR(node->get_logger(), "Failed to save final raw RGB PCD: %s",
                             error.what());
                return;
            }
            std::cout << GREEN << "Raw point cloud data saved to: " << raw_points_dir
                      << " with point count: " << pcl_wait_save->points.size() << RESET
                      << std::endl;

            try {
                pcd_writer.writeBinary(downsampled_points_dir,
                                       *downsampled_cloud); // Save the downsampled point cloud data
            } catch (const pcl::IOException &error) {
                RCLCPP_ERROR(node->get_logger(), "Failed to save final downsampled PCD: %s",
                             error.what());
                return;
            }
            std::cout << GREEN
                      << "Downsampled point cloud data saved to: " << downsampled_points_dir
                      << " with point count after filtering: " << downsampled_cloud->points.size()
                      << RESET << std::endl;

            if (colmap_output_en) {
                fout_points << "# 3D point list with one line of data per point\n";
                fout_points << "#  POINT_ID, X, Y, Z, R, G, B, ERROR\n";
                for (size_t i = 0; i < downsampled_cloud->size(); ++i) {
                    const auto &point = downsampled_cloud->points[i];
                    fout_points << i << " " << std::fixed << std::setprecision(6) << point.x << " "
                                << point.y << " " << point.z << " " << static_cast<int>(point.r)
                                << " " << static_cast<int>(point.g) << " "
                                << static_cast<int>(point.b) << " " << 0 << std::endl;
                }
            }
        } else {
            try {
                pcd_writer.writeBinary(raw_points_dir, *pcl_wait_save_intensity);
            } catch (const pcl::IOException &error) {
                RCLCPP_ERROR(node->get_logger(), "Failed to save final intensity PCD: %s",
                             error.what());
                return;
            }
            std::cout << GREEN << "Raw point cloud data saved to: " << raw_points_dir
                      << " with point count: " << pcl_wait_save_intensity->points.size() << RESET
                      << std::endl;
        }
    }
}
