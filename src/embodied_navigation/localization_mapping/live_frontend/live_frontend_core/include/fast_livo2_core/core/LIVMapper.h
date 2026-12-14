/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#ifndef LIV_MAPPER_H
#define LIV_MAPPER_H

#include "IMU_Processing.h"
#include "vio.h"
#include "preprocess.h"
#include "ordered_ingress.h"
#include "pending_pair.h"
#include "complete_scan.h"
#include "fast_livo2_core/backend/snapshot_bridge.hpp"
#include <thread>
#if __has_include(<cv_bridge/cv_bridge.hpp>)
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <image_transport/image_transport.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include "live_control.h"
#include "embodied_navigation/unified_map_core/visibility_commit.hpp"
#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"
#include <nav_msgs/msg/path.hpp>
#include "live_map_shm.hpp"
#include <chrono>

#include <std_msgs/msg/string.hpp>
// FAST-LIVO2 top-level node: owns the ROS subscriptions/publishers, the
// ingress queue that orders LiDAR/IMU/image packets, and the LIO/VIO/backend
// pipeline. IngressPacket carries one received message through decode and
// commit; all *_ns/_wall_ns members are nanoseconds (source, receipt or
// CPU/receive timestamps) and kind selects which cloud/image/imu field is set.
class LIVMapper {
  public:
    LIVMapper(rclcpp::Node::SharedPtr &node, std::string node_name);
    ~LIVMapper();
    // V17: receiver/decoder owns no estimator, map, sync buffer or diagnostics context.
    struct IngressPacket {
        uint64_t sequence = 0, source_ns = 0, receipt_wall_ns = 0, raw_enqueue_wall_ns = 0,
                 decoder_pop_wall_ns = 0, decode_begin_wall_ns = 0, decode_end_wall_ns = 0,
                 ready_enqueue_wall_ns = 0;
        uint64_t decode_tid = 0, receive_cpu_begin = 0, receive_cpu_end = 0;
        size_t reserved_bytes = 0;
        int kind = 0;
        double receipt = 0, decoded_at = 0;
        uint64_t receive_tid = 0, decode_cpu_begin = 0, decode_cpu_end = 0;
        std::exception_ptr decode_error;
        sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud_message;
        fastlivo_scan::Certificate::ConstSharedPtr complete_scan;
        sensor_msgs::msg::Image::ConstSharedPtr image_message;
        sensor_msgs::msg::Imu::ConstSharedPtr imu_message;
        PointCloudXYZI::Ptr cloud;
        cv::Mat image;
    };
    bool ingress_enabled = true, image_copy_opt = false, ingress_started = false,
         ingress_stopped = false;
    std::string pipeline_mode = "serial";
    bool serial_imu_priority = false;
    rclcpp::CallbackGroup::SharedPtr imu_priority_group;
    uint64_t ingress_sequence = 0, ingress_committed = 0;
    fastlivo_ingress::OrderedQueue<std::shared_ptr<IngressPacket>> ingress_queue{512, 64ULL * 1024 *
                                                                                          1024};
    rclcpp::executors::SingleThreadedExecutor::SharedPtr ingress_executor;
    std::thread ingress_thread, cloud_decode_thread, image_decode_thread;
    std::ofstream ingress_trace, ingress_lifecycle;
    const IngressPacket *committing_ingress = nullptr;
    std::shared_ptr<IngressPacket> rejected_ingress;
    void receive_cloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &);
    void receive_complete_scan(const fastlivo_scan::Certificate::ConstSharedPtr &);
    void receive_cloud_packet(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &,
                              const fastlivo_scan::Certificate::ConstSharedPtr &);
    void receive_image(const sensor_msgs::msg::Image::ConstSharedPtr &);
    void receive_imu(const sensor_msgs::msg::Imu::ConstSharedPtr &);
    void receive_tick();
    void start_ingress();
    void stop_ingress(bool normal = false);
    void decode_ingress(const std::shared_ptr<IngressPacket> &);
    void admit_ingress(const std::shared_ptr<IngressPacket> &);
    void lifecycle_ingress(const char *);
    void commit_ingress();
    void initializeSubscribersAndPublishers(rclcpp::Node::SharedPtr &nh,
                                            image_transport::ImageTransport &it_);
    void initializeComponents(rclcpp::Node::SharedPtr &node);
    void initializeFiles();
    void run(rclcpp::Node::SharedPtr &node);
    void gravityAlignment();
    void handleFirstFrame();
    void stateEstimationAndMapping();
    void handleVIO();
    void handleLIO();
    bool same_pair_vio_handoff = false;
    bool complete_scan_watermark = false;
    fastlivo_scan::Watermark scan_watermark;
    bool completeScanCovers(const LidarMeasureGroup &meas, double target) const;
    PendingLivoPair pending_pair;
    size_t max_buffered_images = 0, max_buffered_imu = 0, max_buffered_prop_imu = 0;
    void checkBufferCapacity(const char *queue, size_t count, size_t limit);
    bool pendingImageMatches() const;
    void retirePendingPair(PendingLivoPair::Outcome outcome, bool consume_image);
    void initializeBackendSnapshots();
    void backendLioSnapshot();
    void backendVioSnapshot(bool updated);
    std::unique_ptr<fastlivo_backend::SnapshotBridge> backend_snapshots;
    void savePCD();
    void processImu();

    bool sync_packages(LidarMeasureGroup &meas);
    void prop_imu_once(StatesGroup &imu_prop_state, const double dt, V3D acc_avr, V3D angvel_avr);
    void imu_prop_callback();
    void transformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t,
                        const PointCloudXYZI::Ptr &input_cloud, PointCloudXYZI::Ptr &trans_cloud);
    void pointBodyToWorld(const PointType &pi, PointType &po);
    void RGBpointBodyLidarToIMU(PointType const *const pi, PointType *const po);
    void RGBpointBodyToWorld(PointType const *const pi, PointType *const po);
    void standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg);
    void livox_pcl_cbk(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &msg_in);
    void imu_cbk(const sensor_msgs::msg::Imu::ConstSharedPtr &msg_in);
    void img_cbk(const sensor_msgs::msg::Image::ConstSharedPtr &msg_in);
    void publish_img_rgb(const rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr &pubImage,
                         VIOManagerPtr vio_manager);
    void publish_frame_world(
        const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudFullRes,
        VIOManagerPtr vio_manager);
    void publish_visual_sub_map(
        const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubSubVisualMap);
    void publish_effect_world(
        const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudEffect,
        const std::vector<PointToPlane> &ptpl_list);
    void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr
                              &pmavros_pose_publisherubOdomAftMapped);
    // Opt-in pose-only final state after processFrame; neither this topic nor
    // its same-stamp status claims that every frame retained a visual update.
    void publish_post_vio_odometry(bool visual_update_applied);
    void publish_mavros(
        const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &mavros_pose_publisher);
    void publish_path(const rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr &pubPath);
    void readParameters(rclcpp::Node::SharedPtr &node);
    template <typename T> void set_posestamp(T &out);
    template <typename T>
    void pointBodyToWorld(const Eigen::Matrix<T, 3, 1> &pi, Eigen::Matrix<T, 3, 1> &po);
    template <typename T> Eigen::Matrix<T, 3, 1> pointBodyToWorld(const Eigen::Matrix<T, 3, 1> &pi);
    cv::Mat getImageFromMsg(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg);

    std::mutex mtx_buffer, mtx_buffer_imu_prop;
    std::condition_variable sig_buffer;

    SLAM_MODE slam_mode_;
    std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> voxel_map;

    string root_dir;
    const std::filesystem::path log_directory = fastlivo_diagnostics::directory();
    string lid_topic, imu_topic, seq_name, img_topic;
    string base_frame = "base_footprint";
    std::string odom_frame = "camera_init", raw_body_frame = "aft_mapped";
    V3D extT;
    M3D extR;

    int feats_down_size = 0, max_iterations = 0;

    double res_mean_last = 0.05;
    double gyr_cov = 0, acc_cov = 0, inv_expo_cov = 0;
    double blind_rgb_points = 0.0;
    double last_timestamp_lidar = -1.0, last_timestamp_imu = -1.0, last_timestamp_img = -1.0;
    double filter_size_surf_min = 0;
    double filter_size_pcd = 0;
    double _first_lidar_time = 0.0;
    double match_time = 0, solve_time = 0, solve_const_H_time = 0;

    bool lidar_map_inited = false, pcd_save_en = false, img_save_en = false,
         pub_effect_point_en = false, pose_output_en = false, ros_driver_fix_en = false,
         hilti_en = false;
    int img_save_interval = 1, pcd_save_interval = -1, pcd_save_type = 0;
    int pub_scan_num = 1;

    StatesGroup imu_propagate, latest_ekf_state;

    bool new_imu = false, state_update_flg = false, imu_prop_enable = true, ekf_finish_once = false;
    deque<sensor_msgs::msg::Imu> prop_imu_buffer;
    sensor_msgs::msg::Imu newest_imu;
    double latest_ekf_time;
    nav_msgs::msg::Odometry imu_prop_odom;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubImuPropOdom;
    double imu_time_offset = 0.0;
    double lidar_time_offset = 0.0;

    bool gravity_align_en = false, gravity_align_finished = false;

    // ---- GPS / Ground Truth Fusion (ESIKF internal) ----
    bool use_gps = false;
    bool require_complete_imu = false;
    bool sensor_sync_diagnostics = false;
    bool gps_received = false;
    V3D gps_position = V3D::Zero();
    V3D gps_orientation = V3D::Zero(); // Euler angles (roll, pitch, yaw)
    double gps_cov = 0.01;             // GPS position measurement covariance
    bool gps_fuse_orientation = true;  // also constrain orientation
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_gps;
    void gps_cbk(const nav_msgs::msg::Odometry::ConstSharedPtr &msg);
    void gpsUpdate();

    bool sync_jump_flag = false;

    bool lidar_pushed = false, imu_en, gravity_est_en, flg_reset = false, ba_bg_est_en = true;
    bool dense_map_en = false;
    bool publish_base_tf = false;
    bool post_vio_odometry_en = false;
    bool post_vio_has_published_stamp = false;
    int64_t post_vio_last_published_stamp_ns = 0;
    int img_en = 1, imu_int_frame = 3;
    bool allow_lio_only = false;
    bool allow_ouster_lidar = false;
    uint64_t lio_sparse_cloud_drops = 0;
    bool normal_en = true;
    bool exposure_estimate_en = false;
    double exposure_time_init = 0.0;
    bool inverse_composition_en = false;
    bool raycast_en = false;
    int lidar_en = 1;
    bool is_first_frame = false;
    int grid_size, patch_size, grid_n_width, grid_n_height, patch_pyrimid_level;
    int outlier_threshold;
    double plot_time;
    int frame_cnt;
    double img_time_offset = 0.0;
    struct PairedCloud {
        PointCloudXYZI::Ptr cloud;
    };
    deque<PairedCloud> lid_raw_data_buffer;
    deque<double> lid_header_time_buffer;
    deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;
    deque<cv::Mat> img_buffer;
    deque<double> img_time_buffer;
    // Exact received stamps, kept beside the existing calibrated image times.
    deque<uint64_t> img_source_stamp_buffer;
    vector<pointWithVar> _pv_list;
    vector<double> extrinT;
    vector<double> extrinR;
    vector<double> cameraextrinT;
    vector<double> cameraextrinR;
    int IMG_POINT_COV;

    PointCloudXYZI::Ptr visual_sub_map;
    PointCloudXYZI::Ptr feats_undistort;
    PointCloudXYZI::Ptr feats_down_body;
    PointCloudXYZI::Ptr feats_down_world;
    PointCloudXYZI::Ptr pcl_w_wait_pub;
    PointCloudXYZI::Ptr pcl_wait_pub;
    PointCloudXYZRGB::Ptr pcl_wait_save;
    PointCloudXYZI::Ptr pcl_wait_save_intensity;

    ofstream fout_pre, fout_out, fout_visual_pos, fout_lidar_pos, fout_points;

    pcl::VoxelGrid<PointType> downSizeFilterSurf;

    V3D euler_cur;

    LidarMeasureGroup LidarMeasures;
    StatesGroup _state;
    StatesGroup state_propagat;

    nav_msgs::msg::Path path;
    nav_msgs::msg::Odometry odomAftMapped;
    geometry_msgs::msg::Quaternion geoQuat;
    geometry_msgs::msg::PoseStamped msg_body_pose;

    PreprocessPtr p_pre;
    ImuProcessPtr p_imu;
    VoxelMapManagerPtr voxelmap_manager;
    VIOManagerPtr vio_manager;

    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr plane_pub;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr voxel_pub;
    std::shared_ptr<rclcpp::SubscriptionBase> sub_pcl;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_cmd_vel;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr sub_executed_cmd;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pubControlHealth;
    std::string cmd_vel_topic = "/cmd_vel";
    std::string frontend_features_shm_path;
    bool control_soft_zupt_enabled = true;
    double control_residual_divergence_mps = 1.2;
    double control_divergence_window_s = 0.30;
    std::mutex mtx_cmd_vel;
    live_control::CommandHistory commands_;
    live_control::ControlMonitor control_monitor_;
    embodied_navigation::unified_map::StationaryHypothesisDetector stationary_detector_;
    V3D prev_lio_pos_ = V3D::Zero();
    double prev_lio_stamp_s_ = -1.0;
    // 按 6.3-Astra §XI 要求，ZUPT 默认关闭（显式启用），静止检测器仍运行影子遥测。
    bool unified_zupt_enabled_ = false;
    // 统一地图选点/门控 ROS 参数缓存（在 voxelmap_manager 构造完成后注入）。
    bool unified_selection_enabled_ = true;
    size_t unified_max_selected_ = 320;
    double unified_chi2_gate_ = 16.0;
    // 是否启用前端 10 Hz 动静点分流（默认开启）。
    bool unified_dynamic_split_enabled_ = true;
    embodied_navigation::unified_map::VisibilityCommitQueue visibility_queue_;
    std::optional<embodied_navigation::unified_map::PendingScan> pending_scan_;
    void attachTexture();
    void commitVisibility();
    std::ofstream lag_stream_;
    std::shared_ptr<struct LagOutput> lag_output_;
    void initializeLag();
    void summarizeLag() const;
    void lagImu(const sensor_msgs::msg::Imu &sample);
    void updateLag(int64_t stamp_ns,
                   const std::optional<embodied_navigation::unified_map::CommittedScan> &center);
    void advanceVisibility(int64_t stamp_ns, uint64_t revision);
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubConfirmed, pubWindowDynamic, pubVerified;
    size_t window_count_ = 0, window_keyframes_ = 0, window_cameras_ = 0;
    size_t window_confirmed_ = 0, window_dynamic_ = 0, window_unknown_ = 0;
    size_t window_patches_ = 0, window_trials_ = 0;
    double window_ms_ = 0.0;
    size_t unified_zupt_fired_ = 0;
    size_t unified_zupt_cv_blocked_ = 0;
    void publishControlHealth(double scan_s, const live_control::Verdict &verdict);
    void updateLiveControl();
    embodied_navigation::live_map_shm::LiveFrontendFeaturesReader lvft_reader_;
    embodied_navigation::live_map_shm::LiveFrontendFeaturesSnapshot lvft_snap_;
    size_t lvft_fused_frames_ = 0;
    size_t lvft_fused_priors_ = 0;
    void cmd_vel_cbk(const geometry_msgs::msg::Twist::ConstSharedPtr &msg_in);
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFullRes;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubNavigationCloud;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubDynamicCloud;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pubNormal;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubSubVisualMap;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubPostVioOdometry;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pubPostVioOdometryStatus;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudDyn;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudDynRmed;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudDynDbg;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pubImage;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr mavros_pose_publisher;
    rclcpp::TimerBase::SharedPtr imu_prop_timer;
    rclcpp::Node::SharedPtr node;

    int frame_num = 0;
    double aver_time_consu = 0;
    double aver_time_icp = 0;
    double aver_time_map_inre = 0;
    bool colmap_output_en = false;
};
#endif
