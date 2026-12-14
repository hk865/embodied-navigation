/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"
#include "unified_observation_hook.hpp"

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
    VoxelMapConfig voxel_config;
    loadVoxelConfig(this->node, voxel_config);

    visual_sub_map.reset(new PointCloudXYZI());
    feats_undistort.reset(new PointCloudXYZI());
    feats_down_body.reset(new PointCloudXYZI());
    feats_down_world.reset(new PointCloudXYZI());
    pcl_w_wait_pub.reset(new PointCloudXYZI());
    pcl_wait_pub.reset(new PointCloudXYZI());
    pcl_wait_save.reset(new PointCloudXYZRGB());
    pcl_wait_save_intensity.reset(new PointCloudXYZI());
    voxelmap_manager.reset(new VoxelMapManager(voxel_config, voxel_map));
    // 将 readParameters 阶段读取的统一地图门控与动静分流参数注入已构造的 VoxelMapManager。
    voxelmap_manager->unified_selection_enabled_ = unified_selection_enabled_;
    voxelmap_manager->unified_selection_cfg_.max_selected = unified_max_selected_;
    voxelmap_manager->unified_selection_cfg_.chi2_gate = unified_chi2_gate_;
    voxelmap_manager->unified_dynamic_split_enabled_ = unified_dynamic_split_enabled_;
    {
        embodied_navigation::unified_map::UnifiedMapConfig rev_cfg;
        rev_cfg.max_surfaces = 6000;
        rev_cfg.retain_radius_m = 30.0;
        rev_cfg.store_raw_points = false;
        voxelmap_manager->unified_reversible_map_.set_config(rev_cfg);
    }
    vio_manager.reset(new VIOManager());
    root_dir = ROOT_DIR;
    initializeFiles();
    initializeComponents(this->node); // initialize components errors
    // 显式启用后才挂载观测导出与主动撤点逻辑。持久编号绑定和主图射线校验始终执行。
    if (unified_surface_observation_enabled_) {
        auto hook = std::make_shared<embodied_navigation::live_frontend::UnifiedObservationPipelineHook>(
            unified_observation_stream_path_,
            voxelmap_manager->unified_reversible_map_.current_metadata().calibration_revision);
        setSurfacePipelineHook(std::move(hook));
    }
    initializeBackendSnapshots();
    path.header.stamp = this->node->now();
    path.header.frame_id = odom_frame;
}

LIVMapper::~LIVMapper() {
    // 关停前终止仍待配对的扫描，避免钩子实现留下悬挂状态。
    closePendingSurfaceScan(false, nullptr, false, "shutdown");
    if (this->node && (lvft_fused_frames_ > 0 || !frontend_features_shm_path.empty())) {
        RCLCPP_INFO(this->node->get_logger(),
                    "[LVFT_FUSION] summary fused_frames=%zu total_priors=%zu",
                    lvft_fused_frames_, lvft_fused_priors_);
    }
    if (this->node && voxelmap_manager && voxelmap_manager->unified_frames_ > 0) {
        const double nf = static_cast<double>(voxelmap_manager->unified_frames_);
        const auto rev_sum = voxelmap_manager->unified_reversible_map_.lifecycle_summary();
        RCLCPP_INFO(
            this->node->get_logger(),
            "[UNIFIED_MAP_CORE] summary frames=%zu well_cond=%zu cov_deficit=%zu true_deg=%zu "
            "avg_cand=%.1f avg_gated_out=%.1f avg_sel=%.1f zupt_fired=%zu zupt_cv_blocked=%zu "
            "pre_dyn_box=%zu dyn_box=%zu dyn_ray=%zu dyn_nis=%zu static_kept=%zu ghost_evicted=%zu "
            "rev_kfs=%zu rev_verified=%zu rev_active=%zu rev_disputed=%zu rev_archived=%zu",
            voxelmap_manager->unified_frames_, voxelmap_manager->unified_well_cond_,
            voxelmap_manager->unified_cov_deficit_, voxelmap_manager->unified_true_deg_,
            voxelmap_manager->unified_total_cand_ / nf,
            voxelmap_manager->unified_total_gated_out_ / nf,
            voxelmap_manager->unified_total_sel_ / nf, unified_zupt_fired_,
            unified_zupt_cv_blocked_, voxelmap_manager->pre_dyn_box_pts_,
            voxelmap_manager->dyn_box_pts_, voxelmap_manager->dyn_ray_pts_,
            voxelmap_manager->dyn_nis_pts_, voxelmap_manager->static_kept_pts_,
            voxelmap_manager->ghost_planes_evicted_, rev_sum.keyframes, rev_sum.verified,
            rev_sum.active, rev_sum.disputed, rev_sum.archived);
    }
    try {
        stop_ingress(false);
    } catch (...) {
    }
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
    same_pair_vio_handoff = this->node->declare_parameter<bool>("common.same_pair_vio_handoff", false);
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

    // ---- GPS / Ground Truth Fusion ----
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
    this->node->declare_parameter<bool>("unified_map.surface_observation_enabled", false);
    this->node->declare_parameter<std::string>("unified_map.observation_stream_path", "");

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
    this->node->get_parameter("common.gps_cov", gps_cov);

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
    this->node->get_parameter("unified_map.surface_observation_enabled",
                              unified_surface_observation_enabled_);
    this->node->get_parameter("unified_map.observation_stream_path",
                              unified_observation_stream_path_);
    unified_selection_enabled_ = unified_sel_en;
    unified_max_selected_ = static_cast<size_t>(std::max(32, unified_max_sel));
    unified_chi2_gate_ = std::max(4.0, unified_chi2);
    if (!(std::isfinite(control_divergence_window_s) && control_divergence_window_s > 0. &&
          std::isfinite(control_residual_divergence_mps) && control_residual_divergence_mps > 0.))
        throw std::invalid_argument("invalid control divergence threshold or window");
}

void LIVMapper::initializeComponents(rclcpp::Node::SharedPtr &node) {
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min,
                                   filter_size_surf_min);

    // extrinT.assign({0.04165, 0.02326, -0.0284});
    // extrinR.assign({1, 0, 0, 0, 1, 0, 0, 0, 1});
    // cameraextrinT.assign({0.0194384, 0.104689,-0.0251952});
    // cameraextrinR.assign({0.00610193,-0.999863,-0.0154172,-0.00615449,0.0153796,-0.999863,0.999962,0.00619598,-0.0060598});

    extT << VEC_FROM_ARRAY(extrinT);
    extR << MAT_FROM_ARRAY(extrinR);

    voxelmap_manager->extT_ << VEC_FROM_ARRAY(extrinT);
    voxelmap_manager->extR_ << MAT_FROM_ARRAY(extrinR);

    if (img_en) {
        if (!vk::camera_loader::loadFromRosNs(this->node, "parameter_blackboard", vio_manager->cam))
            throw std::runtime_error("Camera model not correctly specified.");

        vio_manager->grid_size = grid_size;
        vio_manager->patch_size = patch_size;
        vio_manager->outlier_threshold = outlier_threshold;
        vio_manager->setImuToLidarExtrinsic(extT, extR);
        vio_manager->setLidarToCameraExtrinsic(cameraextrinR, cameraextrinT);
        vio_manager->state = &_state;
        vio_manager->state_propagat = &state_propagat;
        vio_manager->max_iterations = max_iterations;
        vio_manager->img_point_cov = IMG_POINT_COV;
        vio_manager->normal_en = normal_en;
        vio_manager->inverse_composition_en = inverse_composition_en;
        vio_manager->raycast_en = raycast_en;
        vio_manager->grid_n_width = grid_n_width;
        vio_manager->grid_n_height = grid_n_height;
        vio_manager->patch_pyrimid_level = patch_pyrimid_level;
        vio_manager->exposure_estimate_en = exposure_estimate_en;
        vio_manager->colmap_output_en = colmap_output_en;
        vio_manager->initializeVIO();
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

    if (std::getenv("FASTLIVO_DISABLE_STATE_LOG") &&
        std::string(std::getenv("FASTLIVO_DISABLE_STATE_LOG")) == "1")
        return;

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

    if (pcd_save_en && colmap_output_en) {
        const std::string folderPath = std::string(ROOT_DIR) + "/scripts/colmap_output.sh";

        std::string chmodCommand = "chmod +x " + folderPath;

        int chmodRet = system(chmodCommand.c_str());
        if (chmodRet != 0) {
            std::cerr << "Failed to set execute permissions for the script." << std::endl;
            return;
        }

        int executionRet = system(folderPath.c_str());
        if (executionRet != 0) {
            std::cerr << "Failed to execute the script." << std::endl;
            return;
        }
    }
    if (colmap_output_en)
        fout_points.open(std::string(ROOT_DIR) + "Log/Colmap/sparse/0/points3D.txt", std::ios::out);
    if (pcd_save_en)
        fout_lidar_pos.open(std::string(ROOT_DIR) + "Log/pcd/lidar_poses.txt", std::ios::out);
    if (img_save_en)
        fout_visual_pos.open(std::string(ROOT_DIR) + "Log/image/image_poses.txt", std::ios::out);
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
    if (use_gps) {
        sub_gps = this->node->create_subscription<nav_msgs::msg::Odometry>(
            "/ground_truth/odometry", 10,
            std::bind(&LIVMapper::gps_cbk, this, std::placeholders::_1));
        RCLCPP_INFO(this->node->get_logger(), "[ GPS ] GPS/ground-truth fusion ENABLED");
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
    voxelmap_manager->voxel_map_pub_ =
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

void LIVMapper::updateLiveControl() {
    if (p_imu->imu_need_init) return;
    const double scan_s = LidarMeasures.last_lio_update_time;
    std::optional<live_control::Command> command;
    {
        std::lock_guard<std::mutex> lock(mtx_cmd_vel);
        command = commands_.at(scan_s, diag_receipt());
    }
    // 必须检查零速量测注入前的残差，避免修正量本身掩盖失锁。
    const auto verdict = control_monitor_.on_lio(
        scan_s, _state.pos_end, _state.rot_end.transpose() * _state.vel_end, command,
        control_residual_divergence_mps, control_divergence_window_s, slam_mode_ == LIVO);
    if (slam_mode_ != LIVO || verdict.degraded) publishControlHealth(scan_s, verdict);

    // 仅当去偏陀螺+比力一致、底盘无命令且 L/V 在可观方向测得零相对位移时才允许静止更新，防匀速误触发。
    embodied_navigation::unified_map::StationaryObservation zupt_obs;
    const auto &imu_vec = LidarMeasures.measures.back().imu;
    const double scale = G_m_s2 / p_imu->IMU_mean_acc_norm;
    if (!imu_vec.empty()) {
        V3D mean_acc = V3D::Zero();
        V3D mean_gyr = V3D::Zero();
        for (const auto &sample : imu_vec) {
            const auto &a = sample->linear_acceleration;
            const auto &w = sample->angular_velocity;
            mean_acc += V3D(a.x, a.y, a.z) * scale - _state.bias_a;
            mean_gyr += V3D(w.x, w.y, w.z) - _state.bias_g;
        }
        const double inv_n = 1.0 / static_cast<double>(imu_vec.size());
        zupt_obs.specific_force_debiased_mps2 = mean_acc * inv_n;
        zupt_obs.gyro_debiased_rads = mean_gyr * inv_n;
    }
    if (command) {
        zupt_obs.has_cmd_vel = true;
        zupt_obs.cmd_vel_mps = command->body;
    }
    const double dt_lio = scan_s - prev_lio_stamp_s_;
    zupt_obs.lv_observable =
        (prev_lio_stamp_s_ >= 0.0 && dt_lio > 0.01 && dt_lio <= 0.5 && voxelmap_manager &&
         voxelmap_manager->effct_feat_num_ >= 50 &&
         voxelmap_manager->last_lidar_diag_.status ==
             embodied_navigation::unified_map::ObservabilityStatus::WellConditioned);
    zupt_obs.lv_rel_shift_m = zupt_obs.lv_observable ? (_state.pos_end - prev_lio_pos_).norm() : 0.0;
    prev_lio_pos_ = _state.pos_end;
    prev_lio_stamp_s_ = scan_s;

    const auto zupt_dec = stationary_detector_.update(zupt_obs);
    if (zupt_dec.velocity_uncertain) {
        ++unified_zupt_cv_blocked_;
    }

    const bool allow_zupt_now =
        verdict.allow_stationary || (unified_zupt_enabled_ && zupt_dec.is_stationary);
    if (!control_soft_zupt_enabled || !allow_zupt_now) return;

    live_control::StationaryWindow window;
    for (const auto &sample : imu_vec) {
        const auto &a = sample->linear_acceleration;
        const auto &w = sample->angular_velocity;
        window.add(stamp2Sec(sample->header.stamp), V3D(a.x, a.y, a.z) * scale - _state.bias_a,
                   V3D(w.x, w.y, w.z) - _state.bias_g);
    }
    if (!window.ready(scan_s)) return;
    const auto correction = live_control::stationary_correction(
        window.statistics(), _state.vel_end, _state.rot_end, _state.gravity, _state.cov,
        ba_bg_est_en, gravity_est_en);
    if (correction) {
        ++unified_zupt_fired_;
        // 原三标量 Exp 截断 1e-5 以下的角增量。静止微调也须与协方差重置完全一致。
        auto increment = correction->delta;
        _state.rot_end *= Sophus::SO3<double>::exp(increment.head<3>()).matrix();
        increment.head<3>().setZero();
        _state += increment;
        _state.cov = correction->covariance;
        voxelmap_manager->state_ = _state;
    }
}

void LIVMapper::savePCD() {
    if (pcd_save_en &&
        (pcl_wait_save->points.size() > 0 || pcl_wait_save_intensity->points.size() > 0) &&
        pcd_save_interval < 0) {
        std::string raw_points_dir = std::string(ROOT_DIR) + "Log/pcd/all_raw_points.pcd";
        std::string downsampled_points_dir =
            std::string(ROOT_DIR) + "Log/pcd/all_downsampled_points.pcd";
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
