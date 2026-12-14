/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#ifndef VOXEL_MAP_H_
#define VOXEL_MAP_H_

#include "common_lib.h"
#include "live_surface_frame.hpp"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"
#include <Eigen/Dense>
#include <fstream>
#include <math.h>
#include <mutex>
#include <array>
#include <omp.h>
#include <pcl/common/io.h>
#include <rclcpp/rclcpp.hpp>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

// Hash-space constants: VOXELMAP_HASH_P is the prime used to fold the integer
// voxel index, VOXELMAP_MAX_N bounds the intermediate value before adding x.
#define VOXELMAP_HASH_P 116101
#define VOXELMAP_MAX_N 10000000000

// 体素平面自增 ID：必须跨翻译单元共享唯一一份计数与存储，
// 因此这里只做外部声明，唯一定义位于 src/voxel_octree.cpp。
extern int voxel_plane_id;

// Map configuration. Units: max_voxel_size_/sliding_thresh in metres,
// dept_err_ in metres and beam_err_ in degrees (DEG2RAD is applied when the
// body covariance is built).
typedef struct VoxelMapConfig {
    double max_voxel_size_;
    int max_layer_;
    int max_iterations_;
    std::vector<int64_t> layer_init_num_;
    int max_points_num_;
    double planner_threshold_;
    double beam_err_;
    double dept_err_;
    double sigma_num_;
    bool is_pub_plane_map_;

    // config of local map sliding
    double sliding_thresh;
    bool map_sliding_en;
    int half_map_size;
} VoxelMapConfig;

typedef struct PointToPlane {
    Eigen::Vector3d point_b_;
    Eigen::Vector3d point_w_;
    Eigen::Vector3d normal_;
    Eigen::Vector3d center_;
    Eigen::Matrix<double, 6, 6> plane_var_;
    M3D body_cov_;
    int layer_;
    double d_;
    double eigen_value_;
    bool is_valid_;
    float dis_to_plane_;
    // Read-only diagnostic sidecar, never used by association or estimation.
    size_t diag_source_index_ = 0;
    int diag_origin_ = 0, diag_plane_id_ = -1, diag_plane_points_ = 0;
    double diag_candidate_sigma_ = 0, diag_probability_ = 0;
    double diag_radius_ = 0, diag_min_eigen_ = 0, diag_mid_eigen_ = 0, diag_max_eigen_ = 0;
    Eigen::Vector3d diag_voxel_center_ = Eigen::Vector3d::Zero();
    double diag_quarter_length_ = 0;
    uint64_t diag_birth_sequence_ = 0, diag_update_sequence_ = 0, diag_update_count_ = 0;
    uint64_t diag_birth_stamp_ns_ = 0, diag_update_stamp_ns_ = 0;
    bool diag_frozen_ = false;
} PointToPlane;

typedef struct VoxelPlane {
    Eigen::Vector3d center_;
    Eigen::Vector3d normal_;
    Eigen::Vector3d y_normal_;
    Eigen::Vector3d x_normal_;
    Eigen::Matrix3d covariance_;
    Eigen::Matrix<double, 6, 6> plane_var_;
    float radius_ = 0;
    float min_eigen_value_ = 1;
    float mid_eigen_value_ = 1;
    float max_eigen_value_ = 1;
    float d_ = 0;
    int points_size_ = 0;
    bool is_plane_ = false;
    bool is_init_ = false;
    int id_ = 0;
    bool is_update_ = false;
    uint64_t diag_birth_sequence_ = 0, diag_update_sequence_ = 0, diag_update_count_ = 0;
    uint64_t diag_birth_stamp_ns_ = 0, diag_update_stamp_ns_ = 0;
    VoxelPlane() {
        plane_var_ = Eigen::Matrix<double, 6, 6>::Zero();
        covariance_ = Eigen::Matrix3d::Zero();
        center_ = Eigen::Vector3d::Zero();
        normal_ = Eigen::Vector3d::Zero();
    }
} VoxelPlane;

class VOXEL_LOCATION {
  public:
    int64_t x, y, z;

    VOXEL_LOCATION(int64_t vx = 0, int64_t vy = 0, int64_t vz = 0) : x(vx), y(vy), z(vz) {}

    bool operator==(const VOXEL_LOCATION &other) const {
        return (x == other.x && y == other.y && z == other.z);
    }
};

// Hash value
namespace std {
template <> struct hash<VOXEL_LOCATION> {
    int64_t operator()(const VOXEL_LOCATION &s) const {
        using std::hash;
        using std::size_t;
        return ((((s.z) * VOXELMAP_HASH_P) % VOXELMAP_MAX_N + (s.y)) * VOXELMAP_HASH_P) %
                   VOXELMAP_MAX_N +
               (s.x);
    }
};
} // namespace std

struct DS_POINT {
    float xyz[3];
    float intensity;
    int count = 0;
};

// Body-frame measurement covariance of a point: range_inc is the range
// increment in metres, degree_inc the angular increment in degrees.
void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc,
                 Eigen::Matrix3d &cov);

// One node of the per-voxel octree: leaves contain the raw point-with-variance
// samples, the node itself may hold a fitted VoxelPlane once it is dense
// enough. layer_ counts octree depth (0 = root voxel of max_voxel_size_).
class VoxelOctoTree {

  public:
    VoxelOctoTree() = default;
    std::vector<pointWithVar> temp_points_;
    VoxelPlane *plane_ptr_;
    int layer_;
    int octo_state_; // 0 is end of tree, 1 is not
    VoxelOctoTree *leaves_[8];
    double voxel_center_[3]; // x, y, z
    std::vector<int> layer_init_num_;
    float quater_length_;
    float planer_threshold_;
    int points_size_threshold_;
    int update_size_threshold_;
    int max_points_num_;
    int max_layer_;
    int new_points_;
    bool init_octo_;
    bool update_enable_;

    VoxelOctoTree(int max_layer, int layer, int points_size_threshold, int max_points_num,
                  float planer_threshold)
        : max_layer_(max_layer), layer_(layer), points_size_threshold_(points_size_threshold),
          max_points_num_(max_points_num), planer_threshold_(planer_threshold) {
        temp_points_.clear();
        octo_state_ = 0;
        new_points_ = 0;
        update_size_threshold_ = 5;
        init_octo_ = false;
        update_enable_ = true;
        for (int i = 0; i < 8; i++) {
            leaves_[i] = nullptr;
        }
        plane_ptr_ = new VoxelPlane;
    }

    ~VoxelOctoTree() {
        for (int i = 0; i < 8; i++) {
            delete leaves_[i];
        }
        delete plane_ptr_;
    }
    void init_plane(const std::vector<pointWithVar> &points, VoxelPlane *plane);
    void init_octo_tree();
    void cut_octo_tree();
    void UpdateOctoTree(const pointWithVar &pv);

    VoxelOctoTree *find_correspond(Eigen::Vector3d pw);
    VoxelOctoTree *Insert(const pointWithVar &pv);
};

void loadVoxelConfig(rclcpp::Node::SharedPtr &node, VoxelMapConfig &voxel_config);

class VoxelMapManager {
  public:
    VoxelMapManager() = default;
    VoxelMapConfig config_setting_;
    embodied_navigation::live_frontend::LiveSurfaceFrame live_frame_;
    bool unified_selection_enabled_ = true;
    embodied_navigation::unified_map::LidarSelectionConfig unified_selection_cfg_{2.0, 16.0, 20.0, 1e-5, 320};
    embodied_navigation::unified_map::LidarDiagnosisResult last_lidar_diag_{};
    size_t unified_frames_ = 0;
    size_t unified_well_cond_ = 0;
    size_t unified_cov_deficit_ = 0;
    size_t unified_true_deg_ = 0;
    size_t unified_total_cand_ = 0;
    size_t unified_total_gated_out_ = 0;
    size_t unified_total_sel_ = 0;
    // 本次 LIO Jacobian 构造通过创新卡方门控的内点数量（OpenMP 归约后写入）。
    size_t last_gated_in_count_ = 0;
    // 本轮迭代是否启用马氏创新门控（iterCount == 0 仅粗对齐，iterCount >= 1 开启）。
    bool apply_unified_gate_this_iter_ = false;
    // 实时 10 Hz 动静分流、可逆四态地图核心与遥测累计计数。
    bool unified_dynamic_split_enabled_ = true;
    embodied_navigation::unified_map::RealtimeDynamicFilter dynamic_filter_;
    embodied_navigation::unified_map::UnifiedReversibleMap unified_reversible_map_;
    std::vector<uint8_t> pv_nis_outlier_;
    std::vector<pointWithVar> static_pv_list_;
    std::vector<Eigen::Vector3d> dynamic_points_world_;
    std::vector<embodied_navigation::unified_map::ClearedRayEvidence> pending_cleared_rays_;
    // 本扫描实际写入 UnifiedReversibleMap 的命中/穿空射线副本，供表面观测挂钩在
    // on_post_lio_surfaces 中读取；仅在挂钩启用时才有下游消费者，默认路径只做轻量拷贝。
    std::vector<embodied_navigation::unified_map::RawRayEvidence> last_rev_kf_rays_;
    // 本扫描是否真正把静态正几何点簇写入可逆地图（纯穿空关键帧或位姿非法时为 false）。
    bool last_rev_kf_lidar_admitted_ = false;
    size_t pre_dyn_box_pts_ = 0;
    size_t dyn_box_pts_ = 0;
    size_t dyn_ray_pts_ = 0;
    size_t dyn_nis_pts_ = 0;
    size_t static_kept_pts_ = 0;
    size_t ghost_planes_evicted_ = 0;
    int current_frame_id_ = 0;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr voxel_map_pub_;
    std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> voxel_map_;

    PointCloudXYZI::Ptr feats_undistort_;
    PointCloudXYZI::Ptr feats_down_body_;
    PointCloudXYZI::Ptr feats_down_world_;

    M3D extR_;
    V3D extT_;
    float build_residual_time, ekf_time;
    float ave_build_residual_time = 0.0;
    float ave_ekf_time = 0.0;
    int scan_count = 0;
    StatesGroup state_;
    V3D position_last_;

    V3D last_slide_position = {0, 0, 0};

    geometry_msgs::msg::Quaternion geoQuat_;

    int feats_down_size_;
    int effct_feat_num_;
    std::vector<M3D> cross_mat_list_;
    std::vector<M3D> body_cov_list_;
    std::vector<pointWithVar> pv_list_;
    std::vector<PointToPlane> ptpl_list_;
    std::vector<std::array<double, 60>> diagnostic_query_rows_;

    VoxelMapManager(VoxelMapConfig &config_setting,
                    std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &voxel_map)
        : config_setting_(config_setting), voxel_map_(voxel_map) {
        current_frame_id_ = 0;
        feats_undistort_.reset(new PointCloudXYZI());
        feats_down_body_.reset(new PointCloudXYZI());
        feats_down_world_.reset(new PointCloudXYZI());
    };

    void StateEstimation(StatesGroup &state_propagat);
    // LIO_JACOBIAN_PARALLEL_BEGIN production_rows_interface
    void BuildJacobianRows(StatesGroup &state_propagat, Eigen::MatrixXd &Hsub,
                           Eigen::MatrixXd &Hsub_T_R_inv, Eigen::VectorXd &R_inv,
                           Eigen::VectorXd &meas_vec, bool diagnostic_detail,
                           std::vector<double> &diagnostic_solver_sigma,
                           std::vector<M3D> &diagnostic_solver_body_world);
    // LIO_JACOBIAN_PARALLEL_END production_rows_interface
    void TransformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t,
                        const PointCloudXYZI::Ptr &input_cloud,
                        pcl::PointCloud<pcl::PointXYZI>::Ptr &trans_cloud);

    void BuildVoxelMap();
    V3F RGBFromVoxel(const V3D &input_point);

    void SeparateDynamicAndStaticPoints(const V3D &sensor_origin_W,
                                        int64_t stamp_ns = 0,
                                        bool pose_valid = true,
                                        bool extrinsic_valid = true,
                                        uint64_t calibration_revision = 1);

    void UpdateVoxelMap(const std::vector<pointWithVar> &input_points);

    void BuildResidualListOMP(std::vector<pointWithVar> &pv_list,
                              std::vector<PointToPlane> &ptpl_list);

    void build_single_residual(pointWithVar &pv, const VoxelOctoTree *current_octo,
                               const int current_layer, bool &is_sucess, double &prob,
                               PointToPlane &single_ptpl, double *diagnostic_query = nullptr);

    void pubVoxelMap();

    void mapSliding();
    void clearMemOutOfMap(const int &x_max, const int &x_min, const int &y_max, const int &y_min,
                          const int &z_max, const int &z_min);

  private:
    void GetUpdatePlane(const VoxelOctoTree *current_octo, const int pub_max_voxel_layer,
                        std::vector<VoxelPlane> &plane_list);

    void pubSinglePlane(visualization_msgs::msg::MarkerArray &plane_pub, const std::string plane_ns,
                        const VoxelPlane &single_plane, const float alpha,
                        const Eigen::Vector3d rgb);
    void CalcVectQuation(const Eigen::Vector3d &x_vec, const Eigen::Vector3d &y_vec,
                         const Eigen::Vector3d &z_vec, geometry_msgs::msg::Quaternion &q);

    void mapJet(double v, double vmin, double vmax, uint8_t &r, uint8_t &g, uint8_t &b);
};
typedef std::shared_ptr<VoxelMapManager> VoxelMapManagerPtr;

#endif // VOXEL_MAP_H_
