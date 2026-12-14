/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

// 体素平面可视化实现：平面收集、标记发布与协方差迹配色。
#include "voxel_map.h"

void VoxelMapManager::pubVoxelMap() {
    double max_trace = 0.25;
    double pow_num = 0.2;
    rclcpp::Rate loop(500);
    float use_alpha = 0.8;
    visualization_msgs::msg::MarkerArray voxel_plane;
    voxel_plane.markers.reserve(1000000);
    std::vector<VoxelPlane> pub_plane_list;
    for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); iter++) {
        GetUpdatePlane(iter->second, config_setting_.max_layer_, pub_plane_list);
    }
    for (size_t i = 0; i < pub_plane_list.size(); i++) {
        V3D plane_cov = pub_plane_list[i].plane_var_.block<3, 3>(0, 0).diagonal();
        double trace = plane_cov.sum();
        if (trace >= max_trace) {
            trace = max_trace;
        }
        trace = trace * (1.0 / max_trace);
        trace = pow(trace, pow_num);
        uint8_t r, g, b;
        mapJet(trace, 0, 1, r, g, b);
        Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
        double alpha;
        if (pub_plane_list[i].is_plane_) {
            alpha = use_alpha;
        } else {
            alpha = 0;
        }
        pubSinglePlane(voxel_plane, "plane", pub_plane_list[i], alpha, plane_rgb);
    }
    voxel_map_pub_->publish(voxel_plane);
    loop.sleep();
}

void VoxelMapManager::GetUpdatePlane(const VoxelOctoTree *current_octo,
                                     const int pub_max_voxel_layer,
                                     std::vector<VoxelPlane> &plane_list) {
    if (current_octo->layer_ > pub_max_voxel_layer) {
        return;
    }
    if (current_octo->plane_ptr_->is_update_) {
        plane_list.push_back(*current_octo->plane_ptr_);
    }
    if (current_octo->layer_ < current_octo->max_layer_) {
        if (!current_octo->plane_ptr_->is_plane_) {
            for (size_t i = 0; i < 8; i++) {
                if (current_octo->leaves_[i] != nullptr) {
                    GetUpdatePlane(current_octo->leaves_[i], pub_max_voxel_layer, plane_list);
                }
            }
        }
    }
    return;
}

void VoxelMapManager::pubSinglePlane(visualization_msgs::msg::MarkerArray &plane_pub,
                                     const std::string plane_ns, const VoxelPlane &single_plane,
                                     const float alpha, const Eigen::Vector3d rgb) {
    visualization_msgs::msg::Marker plane;
    plane.header.frame_id = "camera_init";
    plane.header.stamp = rclcpp::Time();
    plane.ns = plane_ns;
    plane.id = single_plane.id_;
    plane.type = visualization_msgs::msg::Marker::CYLINDER;
    plane.action = visualization_msgs::msg::Marker::ADD;
    plane.pose.position.x = single_plane.center_[0];
    plane.pose.position.y = single_plane.center_[1];
    plane.pose.position.z = single_plane.center_[2];
    geometry_msgs::msg::Quaternion q;
    CalcVectQuation(single_plane.x_normal_, single_plane.y_normal_, single_plane.normal_, q);
    plane.pose.orientation = q;
    plane.scale.x = 3 * sqrt(single_plane.max_eigen_value_);
    plane.scale.y = 3 * sqrt(single_plane.mid_eigen_value_);
    plane.scale.z = 2 * sqrt(single_plane.min_eigen_value_);
    plane.color.a = alpha;
    plane.color.r = rgb(0);
    plane.color.g = rgb(1);
    plane.color.b = rgb(2);
    plane.lifetime = rclcpp::Duration::from_seconds(0.01);
    plane_pub.markers.push_back(plane);
}

void VoxelMapManager::CalcVectQuation(const Eigen::Vector3d &x_vec, const Eigen::Vector3d &y_vec,
                                      const Eigen::Vector3d &z_vec,
                                      geometry_msgs::msg::Quaternion &q) {
    Eigen::Matrix3d rot;
    rot << x_vec(0), x_vec(1), x_vec(2), y_vec(0), y_vec(1), y_vec(2), z_vec(0), z_vec(1), z_vec(2);
    Eigen::Matrix3d rotation = rot.transpose();
    Eigen::Quaterniond eq(rotation);
    q.w = eq.w();
    q.x = eq.x();
    q.y = eq.y();
    q.z = eq.z();
}

// Jet-like colormap used for the plane covariance trace in pubVoxelMap(): the
// normalized value v in [vmin, vmax] selects a segment of the piecewise
// red/green/blue ramp below.
void VoxelMapManager::mapJet(double v, double vmin, double vmax, uint8_t &r, uint8_t &g,
                             uint8_t &b) {
    r = 255;
    g = 255;
    b = 255;

    if (v < vmin) {
        v = vmin;
    }

    if (v > vmax) {
        v = vmax;
    }

    double dr, dg, db;

    if (v < 0.1242) {
        db = 0.504 + ((1. - 0.504) / 0.1242) * v;
        dg = dr = 0.;
    } else if (v < 0.3747) {
        db = 1.;
        dr = 0.;
        dg = (v - 0.1242) * (1. / (0.3747 - 0.1242));
    } else if (v < 0.6253) {
        db = (0.6253 - v) * (1. / (0.6253 - 0.3747));
        dg = 1.;
        dr = (v - 0.3747) * (1. / (0.6253 - 0.3747));
    } else if (v < 0.8758) {
        db = 0.;
        dr = 1.;
        dg = (0.8758 - v) * (1. / (0.8758 - 0.6253));
    } else {
        db = 0.;
        dg = 0.;
        dr = 1. - (v - 0.8758) * ((1. - 0.504) / (1. - 0.8758));
    }

    r = (uint8_t)(255 * dr);
    g = (uint8_t)(255 * dg);
    b = (uint8_t)(255 * db);
}
