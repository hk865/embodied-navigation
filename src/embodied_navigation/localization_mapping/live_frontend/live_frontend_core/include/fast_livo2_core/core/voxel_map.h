#ifndef VOXEL_MAP_H_
#define VOXEL_MAP_H_

#include "common_lib.h"
#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <vector>

// 激光物理建图配置（保留现有 ROS 参数接口；底层地图已替换为 UnifiedFrontendMap）。
struct VoxelMapConfig {
    double max_voxel_size_ = 0.5;
    int max_layer_ = 1;
    int max_iterations_ = 5;
    std::vector<int64_t> layer_init_num_{5, 5, 5, 5, 5};
    int max_points_num_ = 50;
    double planner_threshold_ = 0.01;
    double beam_err_ = 0.02;
    double dept_err_ = 0.05;
    double sigma_num_ = 3.0;
    bool is_pub_plane_map_ = false;

    double sliding_thresh = 8.0;
    bool map_sliding_en = false;
    int half_map_size = 100;
};

// 点到统一物理平面的几何残差与可视化兼容结构（供 RViz 发布与轻量摘要使用）。
struct PointToPlane {
    Eigen::Vector3d point_b_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d point_w_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_ = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d center_ = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 6> plane_var_ = Eigen::Matrix<double, 6, 6>::Zero();
    M3D body_cov_ = M3D::Zero();
    int layer_ = 0;
    double d_ = 0.0;
    double eigen_value_ = 0.0;
    bool is_valid_ = false;
    float dis_to_plane_ = 0.0f;
};

// 根据激光雷达球坐标测距方差（米）和角度发散方差（度）计算载体系下 3x3 物理噪声协方差。
void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc,
                 Eigen::Matrix3d &cov);

// 声明并读取 lio.* / local_map.* 相关 ROS 参数。
void loadVoxelConfig(rclcpp::Node::SharedPtr &node, VoxelMapConfig &voxel_config);

#endif // VOXEL_MAP_H_
