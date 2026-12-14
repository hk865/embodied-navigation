/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

// 体素地图八叉树构建、平面拟合与地图更新实现。
// 内容：全局平面 ID 计数与平面事件诊断缓冲的唯一定义、点协方差、参数读取、
// VoxelOctoTree 的初始化/切分/插入/匹配、体素地图构建与增量更新、
// 瞬态幽灵平面退役，以及地图滑窗内存回收。
#include "voxel_map.h"
#include "voxel_map_internal.hpp"
#include "diagnostics.h"
#include "surface_support_diagnostics.h"
// BOUNDARY_TIMING_BEGIN include
#include "boundary_timing.h"
// BOUNDARY_TIMING_END include
#include <limits>

using namespace Eigen;

// 全局平面 ID 计数器：整个进程唯一一份，所有翻译单元通过 voxel_map.h 的 extern 声明访问。
int voxel_plane_id = 0;

namespace voxel_map_internal {
// 地图构建与更新均为串行调用，每次调用只投递一份有界的平面事件缓冲。
thread_local std::vector<double> diag_map_rows;
thread_local size_t diag_map_count = 0;
void diag_plane_event(const VoxelOctoTree &tree, int event) {
    auto &logger = fastlivo_diag::Logger::instance();
    if (!logger.detail())
        return;
    const auto &p = *tree.plane_ptr_;
    const auto context = logger.context();
    auto &v = diag_map_rows;
    v.insert(
        v.end(),
        {double(event), double(tree.layer_), tree.voxel_center_[0], tree.voxel_center_[1],
         tree.voxel_center_[2], double(tree.quater_length_), double(p.id_), double(p.is_plane_),
         double(p.is_init_), double(p.points_size_), double(p.diag_birth_sequence_),
         double(p.diag_update_sequence_), double(p.diag_update_count_),
         p.diag_birth_stamp_ns_ * 1e-9, p.diag_update_stamp_ns_ * 1e-9,
         (static_cast<int64_t>(context.stamp_ns) - static_cast<int64_t>(p.diag_birth_stamp_ns_)) *
             1e-9,
         double(tree.update_enable_), double(tree.init_octo_)});
    fastlivo_diag::append(v, p.center_);
    fastlivo_diag::append(v, p.normal_);
    if (p.is_plane_) {
        fastlivo_diag::append(v, p.x_normal_);
        fastlivo_diag::append(v, p.y_normal_);
    } else
        v.insert(v.end(), 6, std::numeric_limits<double>::quiet_NaN());
    v.insert(v.end(), {double(p.d_), double(p.radius_), double(p.min_eigen_value_),
                       double(p.mid_eigen_value_), double(p.max_eigen_value_)});
    fastlivo_diag::append(v, p.plane_var_);
    fastlivo_diag::append(v, p.covariance_);
    ++diag_map_count;
}
void diag_map_emit(int operation) {
    if (!fastlivo_diag::Logger::instance().detail() || diag_map_count == 0)
        return;
    const auto width = diag_map_rows.size() / diag_map_count;
    std::vector<double> v{1.0, double(operation), double(diag_map_count), double(width)};
    v.insert(v.end(), diag_map_rows.begin(), diag_map_rows.end());
    fastlivo_diag::Logger::instance().emit(103, -1, -1, std::move(v));
}
} // 命名空间 voxel_map_internal

using voxel_map_internal::diag_map_count;
using voxel_map_internal::diag_map_emit;
using voxel_map_internal::diag_map_rows;
using voxel_map_internal::diag_plane_event;

// Point covariance from LiDAR range noise (range_inc, m) and angular noise
// (degree_inc, deg); pb is the point in the sensor frame (a zero z is nudged to
// 0.0001 only to keep the basis construction below well defined).
void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc,
                 Eigen::Matrix3d &cov) {
    if (pb[2] == 0)
        pb[2] = 0.0001;
    float range = sqrt(pb[0] * pb[0] + pb[1] * pb[1] + pb[2] * pb[2]);
    float range_var = range_inc * range_inc;
    Eigen::Matrix2d direction_var;
    direction_var << pow(sin(DEG2RAD(degree_inc)), 2), 0, 0, pow(sin(DEG2RAD(degree_inc)), 2);
    Eigen::Vector3d direction(pb);
    direction.normalize();
    Eigen::Matrix3d direction_hat;
    direction_hat << 0, -direction(2), direction(1), direction(2), 0, -direction(0), -direction(1),
        direction(0), 0;
    Eigen::Vector3d base_vector1(1, 1, -(direction(0) + direction(1)) / direction(2));
    base_vector1.normalize();
    Eigen::Vector3d base_vector2 = base_vector1.cross(direction);
    base_vector2.normalize();
    Eigen::Matrix<double, 3, 2> N;
    N << base_vector1(0), base_vector2(0), base_vector1(1), base_vector2(1), base_vector1(2),
        base_vector2(2);
    Eigen::Matrix<double, 3, 2> A = range * direction_hat * N;
    cov = direction * range_var * direction.transpose() + A * direction_var * A.transpose();
}

// Declare and read the "lio.*"/"local_map.*" ROS parameters used by the voxel
// map. voxel_size/dept_err/sliding_thresh are metres; beam_err is degrees.
// layer_init_num is the per-level point quota.
void loadVoxelConfig(rclcpp::Node::SharedPtr &node, VoxelMapConfig &voxel_config) {
    // Validate the candidate switch and observation-only record contract once.
    (void)fastlivo_surface::enabled();
    (void)fastlivo_surface_diag::config();
    // declare parameter
    node->declare_parameter<bool>("publish.pub_plane_en", false);
    node->declare_parameter<int>("lio.max_layer", 1);
    node->declare_parameter<double>("lio.voxel_size", 0.5);
    node->declare_parameter<double>("lio.min_eigen_value", 0.01);
    node->declare_parameter<double>("lio.sigma_num", 3);
    node->declare_parameter<double>("lio.beam_err", 0.02);
    node->declare_parameter<double>("lio.dept_err", 0.05);

    // Declaration of parameter of type std::vector<int> won't build, https://github.com/ros2/rclcpp/issues/1585
    node->declare_parameter<vector<int64_t>>("lio.layer_init_num",
                                             std::vector<int64_t>{5, 5, 5, 5, 5});
    node->declare_parameter<int>("lio.max_points_num", 50);
    node->declare_parameter<int>("lio.min_iterations", 5);
    node->declare_parameter<bool>("local_map.map_sliding_en", false);
    node->declare_parameter<int>("local_map.half_map_size", 100);
    node->declare_parameter<double>("local_map.sliding_thresh", 8.0);

    // get parameter
    node->get_parameter("publish.pub_plane_en", voxel_config.is_pub_plane_map_);
    node->get_parameter("lio.max_layer", voxel_config.max_layer_);
    node->get_parameter("lio.voxel_size", voxel_config.max_voxel_size_);
    node->get_parameter("lio.min_eigen_value", voxel_config.planner_threshold_);
    node->get_parameter("lio.sigma_num", voxel_config.sigma_num_);
    node->get_parameter("lio.beam_err", voxel_config.beam_err_);
    node->get_parameter("lio.dept_err", voxel_config.dept_err_);
    node->get_parameter("lio.layer_init_num", voxel_config.layer_init_num_);
    node->get_parameter("lio.max_points_num", voxel_config.max_points_num_);
    node->get_parameter("lio.min_iterations", voxel_config.max_iterations_);
    node->get_parameter("local_map.map_sliding_en", voxel_config.map_sliding_en);
    node->get_parameter("local_map.half_map_size", voxel_config.half_map_size);
    node->get_parameter("local_map.sliding_thresh", voxel_config.sliding_thresh);
}

void VoxelOctoTree::init_plane(const std::vector<pointWithVar> &points, VoxelPlane *plane) {
    // cut_octo_tree calls this member on a parent with a child's plane/supports.
    // Diagnostics must refer to that owner, rather than mixing child supports
    // with the parent's plane id, center and layer. The estimator is unchanged.
    const VoxelOctoTree *plane_tree = this;
    if (plane != plane_ptr_)
        for (const auto leaf : leaves_)
            if (leaf && leaf->plane_ptr_ == plane) {
                plane_tree = leaf;
                break;
            }
    plane->plane_var_ = Eigen::Matrix<double, 6, 6>::Zero();
    plane->covariance_ = Eigen::Matrix3d::Zero();
    plane->center_ = Eigen::Vector3d::Zero();
    plane->normal_ = Eigen::Vector3d::Zero();
    plane->points_size_ = points.size();
    plane->radius_ = 0;
    for (auto pv : points) {
        plane->covariance_ += pv.point_w * pv.point_w.transpose();
        plane->center_ += pv.point_w;
    }
    plane->center_ = plane->center_ / plane->points_size_;
    plane->covariance_ =
        plane->covariance_ / plane->points_size_ - plane->center_ * plane->center_.transpose();
    Eigen::EigenSolver<Eigen::Matrix3d> es(plane->covariance_);
    Eigen::Matrix3cd evecs = es.eigenvectors();
    Eigen::Vector3cd evals = es.eigenvalues();
    Eigen::Vector3d evalsReal;
    evalsReal = evals.real();
    Eigen::Matrix3f::Index evalsMin, evalsMax;
    evalsReal.rowwise().sum().minCoeff(&evalsMin);
    evalsReal.rowwise().sum().maxCoeff(&evalsMax);
    int evalsMid = 3 - evalsMin - evalsMax;
    Eigen::Vector3d evecMin = evecs.real().col(evalsMin);
    Eigen::Vector3d evecMid = evecs.real().col(evalsMid);
    Eigen::Vector3d evecMax = evecs.real().col(evalsMax);
    Eigen::Matrix3d J_Q;
    J_Q << 1.0 / plane->points_size_, 0, 0, 0, 1.0 / plane->points_size_, 0, 0, 0,
        1.0 / plane->points_size_;
    // && evalsReal(evalsMid) > 0.05
    //&& evalsReal(evalsMid) > 0.01
    const bool legacy_planar = evalsReal(evalsMin) < planer_threshold_;
    const bool surface_validity = fastlivo_surface::enabled();
    fastlivo_surface::Quality surface_quality;
    // With flag 0, the extra computation is for selected diagnostics only.
    // A rejected historical fit follows the original nonplane octree flow.
    if (surface_validity || fastlivo_surface_diag::selected(*plane_tree))
        surface_quality = fastlivo_surface::assess(points, plane->center_, evecMin,
                                                   evalsReal(evalsMid), evalsReal(evalsMax));
    if (legacy_planar && (!surface_validity || surface_quality.accepted)) {
        for (int i = 0; i < points.size(); i++) {
            Eigen::Matrix<double, 6, 3> J;
            Eigen::Matrix3d F;
            for (int m = 0; m < 3; m++) {
                if (m != (int)evalsMin) {
                    Eigen::Matrix<double, 1, 3> F_m =
                        (points[i].point_w - plane->center_).transpose() /
                        ((plane->points_size_) * (evalsReal[evalsMin] - evalsReal[m])) *
                        (evecs.real().col(m) * evecs.real().col(evalsMin).transpose() +
                         evecs.real().col(evalsMin) * evecs.real().col(m).transpose());
                    F.row(m) = F_m;
                } else {
                    Eigen::Matrix<double, 1, 3> F_m;
                    F_m << 0, 0, 0;
                    F.row(m) = F_m;
                }
            }
            J.block<3, 3>(0, 0) = evecs.real() * F;
            J.block<3, 3>(3, 0) = J_Q;
            plane->plane_var_ += J * points[i].var * J.transpose();
        }

        plane->normal_ << evecs.real()(0, evalsMin), evecs.real()(1, evalsMin),
            evecs.real()(2, evalsMin);
        plane->y_normal_ << evecs.real()(0, evalsMid), evecs.real()(1, evalsMid),
            evecs.real()(2, evalsMid);
        plane->x_normal_ << evecs.real()(0, evalsMax), evecs.real()(1, evalsMax),
            evecs.real()(2, evalsMax);
        plane->min_eigen_value_ = evalsReal(evalsMin);
        plane->mid_eigen_value_ = evalsReal(evalsMid);
        plane->max_eigen_value_ = evalsReal(evalsMax);
        plane->radius_ = sqrt(evalsReal(evalsMax));
        plane->d_ =
            -(plane->normal_(0) * plane->center_(0) + plane->normal_(1) * plane->center_(1) +
              plane->normal_(2) * plane->center_(2));
        plane->is_plane_ = true;
        plane->is_update_ = true;
        if (!plane->is_init_) {
            plane->id_ = voxel_plane_id;
            voxel_plane_id++;
            plane->is_init_ = true;
        }
    } else {
        plane->is_update_ = true;
        plane->is_plane_ = false;
    }
    if (fastlivo_diag::Logger::instance().enabled()) {
        const auto context = fastlivo_diag::Logger::instance().context();
        if (plane->diag_update_count_ == 0) {
            plane->diag_birth_sequence_ = context.sequence;
            plane->diag_birth_stamp_ns_ = context.stamp_ns;
        }
        plane->diag_update_sequence_ = context.sequence;
        plane->diag_update_stamp_ns_ = context.stamp_ns;
        ++plane->diag_update_count_;
        diag_plane_event(*plane_tree, 0);
    }
    fastlivo_surface_diag::snapshot(
        *plane_tree, points, evecMin,
        Eigen::Vector3d(evalsReal(evalsMin), evalsReal(evalsMid), evalsReal(evalsMax)),
        legacy_planar, surface_quality);
}

void VoxelOctoTree::init_octo_tree() {
    if (temp_points_.size() > points_size_threshold_) {
        init_plane(temp_points_, plane_ptr_);
        if (plane_ptr_->is_plane_ == true) {
            octo_state_ = 0;
            // new added
            if (temp_points_.size() > max_points_num_) {
                update_enable_ = false;
                diag_plane_event(*this, 1);
                std::vector<pointWithVar>().swap(temp_points_);
                new_points_ = 0;
            }
        } else {
            octo_state_ = 1;
            cut_octo_tree();
        }
        init_octo_ = true;
        new_points_ = 0;
    }
}

void VoxelOctoTree::cut_octo_tree() {
    if (layer_ >= max_layer_) {
        octo_state_ = 0;
        return;
    }
    for (size_t i = 0; i < temp_points_.size(); i++) {
        int xyz[3] = {0, 0, 0};
        if (temp_points_[i].point_w[0] > voxel_center_[0]) {
            xyz[0] = 1;
        }
        if (temp_points_[i].point_w[1] > voxel_center_[1]) {
            xyz[1] = 1;
        }
        if (temp_points_[i].point_w[2] > voxel_center_[2]) {
            xyz[2] = 1;
        }
        int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
        if (leaves_[leafnum] == nullptr) {
            leaves_[leafnum] =
                new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1],
                                  max_points_num_, planer_threshold_);
            leaves_[leafnum]->layer_init_num_ = layer_init_num_;
            leaves_[leafnum]->voxel_center_[0] =
                voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[1] =
                voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[2] =
                voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
            leaves_[leafnum]->quater_length_ = quater_length_ / 2;
        }
        leaves_[leafnum]->temp_points_.push_back(temp_points_[i]);
        leaves_[leafnum]->new_points_++;
    }
    for (uint i = 0; i < 8; i++) {
        if (leaves_[i] != nullptr) {
            if (leaves_[i]->temp_points_.size() > leaves_[i]->points_size_threshold_) {
                init_plane(leaves_[i]->temp_points_, leaves_[i]->plane_ptr_);
                if (leaves_[i]->plane_ptr_->is_plane_) {
                    leaves_[i]->octo_state_ = 0;
                    // new added
                    if (leaves_[i]->temp_points_.size() > leaves_[i]->max_points_num_) {
                        leaves_[i]->update_enable_ = false;
                        diag_plane_event(*leaves_[i], 1);
                        std::vector<pointWithVar>().swap(leaves_[i]->temp_points_);
                        new_points_ = 0;
                    }
                } else {
                    leaves_[i]->octo_state_ = 1;
                    leaves_[i]->cut_octo_tree();
                }
                leaves_[i]->init_octo_ = true;
                leaves_[i]->new_points_ = 0;
            }
        }
    }
}

void VoxelOctoTree::UpdateOctoTree(const pointWithVar &pv) {
    if (!init_octo_) {
        new_points_++;
        temp_points_.push_back(pv);
        if (temp_points_.size() > points_size_threshold_) {
            init_octo_tree();
        }
    } else {
        if (plane_ptr_->is_plane_) {
            if (update_enable_) {
                new_points_++;
                temp_points_.push_back(pv);
                if (new_points_ > update_size_threshold_) {
                    init_plane(temp_points_, plane_ptr_);
                    new_points_ = 0;
                }
                if (temp_points_.size() >= max_points_num_) {
                    update_enable_ = false;
                    diag_plane_event(*this, 1);
                    std::vector<pointWithVar>().swap(temp_points_);
                    new_points_ = 0;
                }
            }
        } else {
            if (layer_ < max_layer_) {
                int xyz[3] = {0, 0, 0};
                if (pv.point_w[0] > voxel_center_[0]) {
                    xyz[0] = 1;
                }
                if (pv.point_w[1] > voxel_center_[1]) {
                    xyz[1] = 1;
                }
                if (pv.point_w[2] > voxel_center_[2]) {
                    xyz[2] = 1;
                }
                int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
                if (leaves_[leafnum] != nullptr) {
                    leaves_[leafnum]->UpdateOctoTree(pv);
                } else {
                    leaves_[leafnum] =
                        new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1],
                                          max_points_num_, planer_threshold_);
                    leaves_[leafnum]->layer_init_num_ = layer_init_num_;
                    leaves_[leafnum]->voxel_center_[0] =
                        voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
                    leaves_[leafnum]->voxel_center_[1] =
                        voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
                    leaves_[leafnum]->voxel_center_[2] =
                        voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
                    leaves_[leafnum]->quater_length_ = quater_length_ / 2;
                    leaves_[leafnum]->UpdateOctoTree(pv);
                }
            } else {
                if (update_enable_) {
                    new_points_++;
                    temp_points_.push_back(pv);
                    if (new_points_ > update_size_threshold_) {
                        init_plane(temp_points_, plane_ptr_);
                        new_points_ = 0;
                    }
                    if (temp_points_.size() > max_points_num_) {
                        update_enable_ = false;
                        diag_plane_event(*this, 1);
                        std::vector<pointWithVar>().swap(temp_points_);
                        new_points_ = 0;
                    }
                }
            }
        }
    }
}

VoxelOctoTree *VoxelOctoTree::find_correspond(Eigen::Vector3d pw) {
    if (!init_octo_ || plane_ptr_->is_plane_ || (layer_ >= max_layer_))
        return this;

    int xyz[3] = {0, 0, 0};
    xyz[0] = pw[0] > voxel_center_[0] ? 1 : 0;
    xyz[1] = pw[1] > voxel_center_[1] ? 1 : 0;
    xyz[2] = pw[2] > voxel_center_[2] ? 1 : 0;
    int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];

    // printf("leafnum: %d. \n", leafnum);

    return (leaves_[leafnum] != nullptr) ? leaves_[leafnum]->find_correspond(pw) : this;
}

VoxelOctoTree *VoxelOctoTree::Insert(const pointWithVar &pv) {
    if ((!init_octo_) || (init_octo_ && plane_ptr_->is_plane_) ||
        (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ >= max_layer_))) {
        new_points_++;
        temp_points_.push_back(pv);
        return this;
    }

    if (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ < max_layer_)) {
        int xyz[3] = {0, 0, 0};
        xyz[0] = pv.point_w[0] > voxel_center_[0] ? 1 : 0;
        xyz[1] = pv.point_w[1] > voxel_center_[1] ? 1 : 0;
        xyz[2] = pv.point_w[2] > voxel_center_[2] ? 1 : 0;
        int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
        if (leaves_[leafnum] != nullptr) {
            return leaves_[leafnum]->Insert(pv);
        } else {
            leaves_[leafnum] =
                new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1],
                                  max_points_num_, planer_threshold_);
            leaves_[leafnum]->layer_init_num_ = layer_init_num_;
            leaves_[leafnum]->voxel_center_[0] =
                voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[1] =
                voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[2] =
                voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
            leaves_[leafnum]->quater_length_ = quater_length_ / 2;
            return leaves_[leafnum]->Insert(pv);
        }
    }
    return nullptr;
}

void VoxelMapManager::TransformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t,
                                     const PointCloudXYZI::Ptr &input_cloud,
                                     pcl::PointCloud<pcl::PointXYZI>::Ptr &trans_cloud) {
    pcl::PointCloud<pcl::PointXYZI>().swap(*trans_cloud);
    trans_cloud->reserve(input_cloud->size());
    for (size_t i = 0; i < input_cloud->size(); i++) {
        pcl::PointXYZINormal p_c = input_cloud->points[i];
        Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
        p = (rot * (extR_ * p + extT_) + t);
        pcl::PointXYZI pi;
        pi.x = p(0);
        pi.y = p(1);
        pi.z = p(2);
        pi.intensity = p_c.intensity;
        trans_cloud->points.push_back(pi);
    }
}

void VoxelMapManager::BuildVoxelMap() {
    // BOUNDARY_TIMING_BEGIN map_build
    fastlivo_timing::Scope timing_map_build(16);
    // BOUNDARY_TIMING_END map_build
    if (fastlivo_diag::Logger::instance().detail()) {
        diag_map_rows.clear();
        diag_map_count = 0;
    }
    float voxel_size = config_setting_.max_voxel_size_;
    float planer_threshold = config_setting_.planner_threshold_;
    int max_layer = config_setting_.max_layer_;
    int max_points_num = config_setting_.max_points_num_;
    std::vector<int> layer_init_num = convertToIntVectorSafe(config_setting_.layer_init_num_);

    std::vector<pointWithVar> input_points;

    for (size_t i = 0; i < feats_down_world_->size(); i++) {
        pointWithVar pv;
        pv.point_w << feats_down_world_->points[i].x, feats_down_world_->points[i].y,
            feats_down_world_->points[i].z;
        V3D point_this(feats_down_body_->points[i].x, feats_down_body_->points[i].y,
                       feats_down_body_->points[i].z);
        M3D var;
        calcBodyCov(point_this, config_setting_.dept_err_, config_setting_.beam_err_, var);
        M3D point_crossmat;
        point_crossmat << SKEW_SYM_MATRX(point_this);
        var = (state_.rot_end * extR_) * var * (state_.rot_end * extR_).transpose() +
              (-point_crossmat) * state_.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() +
              state_.cov.block<3, 3>(3, 3);
        pv.var = var;
        const auto source_context = fastlivo_diag::Logger::instance().context();
        pv.surface_diag_sequence = source_context.sequence;
        pv.surface_diag_stamp_ns = source_context.stamp_ns;
        input_points.push_back(pv);
    }

    uint plsize = input_points.size();
    for (uint i = 0; i < plsize; i++) {
        const pointWithVar p_v = input_points[i];
        float loc_xyz[3];
        for (int j = 0; j < 3; j++) {
            loc_xyz[j] = p_v.point_w[j] / voxel_size;
            if (loc_xyz[j] < 0) {
                loc_xyz[j] -= 1.0;
            }
        }
        VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
        auto iter = voxel_map_.find(position);
        if (iter != voxel_map_.end()) {
            voxel_map_[position]->temp_points_.push_back(p_v);
            voxel_map_[position]->new_points_++;
        } else {
            VoxelOctoTree *octo_tree = new VoxelOctoTree(max_layer, 0, layer_init_num[0],
                                                         max_points_num, planer_threshold);
            voxel_map_[position] = octo_tree;
            voxel_map_[position]->quater_length_ = voxel_size / 4;
            voxel_map_[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
            voxel_map_[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
            voxel_map_[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
            voxel_map_[position]->temp_points_.push_back(p_v);
            voxel_map_[position]->new_points_++;
            voxel_map_[position]->layer_init_num_ = layer_init_num;
        }
    }
    for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); ++iter) {
        iter->second->init_octo_tree();
    }
    diag_map_emit(1);
    fastlivo_surface_diag::summary(1);
}

V3F VoxelMapManager::RGBFromVoxel(const V3D &input_point) {
    int64_t loc_xyz[3];
    for (int j = 0; j < 3; j++) {
        loc_xyz[j] = floor(input_point[j] / config_setting_.max_voxel_size_);
    }

    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    int64_t ind = loc_xyz[0] + loc_xyz[1] + loc_xyz[2];
    uint k((ind + 100000) % 3);
    V3F RGB((k == 0) * 255.0, (k == 1) * 255.0, (k == 2) * 255.0);
    // cout<<"RGB: "<<RGB.transpose()<<endl;
    return RGB;
}

namespace {
// 递归查找包含指定世界坐标的八叉树叶节点，仅对叶节点且质心落入穿空域的瞬态低支撑幽灵平面（points_size_ < 25）执行退役。
size_t evict_transient_plane_at(VoxelOctoTree *node, const Eigen::Vector3d &p_W) noexcept {
    if (!node) {
        return 0;
    }
    const double half_extent = 2.0 * static_cast<double>(node->quater_length_);
    if (std::abs(p_W.x() - node->voxel_center_[0]) > half_extent ||
        std::abs(p_W.y() - node->voxel_center_[1]) > half_extent ||
        std::abs(p_W.z() - node->voxel_center_[2]) > half_extent) {
        return 0;
    }
    bool has_children = false;
    size_t evicted = 0;
    for (int i = 0; i < 8; ++i) {
        if (node->leaves_[i] != nullptr) {
            has_children = true;
            evicted += evict_transient_plane_at(node->leaves_[i], p_W);
        }
    }
    if (!has_children && node->plane_ptr_ && node->plane_ptr_->is_plane_ &&
        node->plane_ptr_->points_size_ < 25 &&
        (node->plane_ptr_->center_ - p_W).lpNorm<Eigen::Infinity>() <= 0.18) {
        node->plane_ptr_->is_plane_ = false;
        ++evicted;
    }
    return evicted;
}
} // 匿名命名空间

void VoxelMapManager::SeparateDynamicAndStaticPoints(const V3D &sensor_origin_W,
                                                     int64_t stamp_ns,
                                                     bool pose_valid,
                                                     bool extrinsic_valid,
                                                     uint64_t calibration_revision) {
    static_pv_list_.clear();
    dynamic_points_world_.clear();
    if (!unified_dynamic_split_enabled_ || pv_list_.size() < 24) {
        static_pv_list_ = pv_list_;
        static_kept_pts_ += static_pv_list_.size();
        return;
    }
    const size_t n = pv_list_.size();
    std::vector<Eigen::Vector3d> points_W;
    points_W.reserve(n);
    std::vector<uint8_t> box_excluded(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const auto &pw = pv_list_[i].point_w;
        points_W.push_back(pw);
        if (live_frame_.excluded(pw)) {
            box_excluded[i] = 1;
        }
    }
    const auto split = dynamic_filter_.classify_and_update(
        sensor_origin_W, points_W, box_excluded, pv_nis_outlier_,
        stamp_ns, pose_valid, extrinsic_valid, calibration_revision);

    static_pv_list_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (split.is_dynamic[i] != 0) {
            dynamic_points_world_.push_back(pv_list_[i].point_w);
        } else {
            static_pv_list_.push_back(pv_list_[i]);
        }
    }
    // 严格隔离动态点：绝不因静态点数偏少而把动态点塞回 static_pv_list_，仍保留动态发布、射线证据与残影驱逐。
    dyn_box_pts_ += split.box_excluded_count;
    dyn_ray_pts_ += split.free_space_dynamic_count;
    dyn_nis_pts_ += split.nis_outlier_count;
    static_kept_pts_ += static_pv_list_.size();
    for (const auto &cr : split.newly_evicted_rays) {
        if (pending_cleared_rays_.size() >= 256) {
            pending_cleared_rays_.erase(pending_cleared_rays_.begin());
        }
        pending_cleared_rays_.push_back(cr);
    }

    // 针对刚被可信射线穿空确认归档的空域体素，同步清理前端八叉树中的瞬态幽灵平面。
    const float voxel_size = config_setting_.max_voxel_size_;
    for (const auto &center_W : split.newly_evicted_centers_W) {
        float loc_xyz[3];
        for (int j = 0; j < 3; ++j) {
            loc_xyz[j] = static_cast<float>(center_W[j]) / voxel_size;
            if (loc_xyz[j] < 0) {
                loc_xyz[j] -= 1.0f;
            }
        }
        VOXEL_LOCATION pos(static_cast<int64_t>(loc_xyz[0]), static_cast<int64_t>(loc_xyz[1]),
                           static_cast<int64_t>(loc_xyz[2]));
        auto it = voxel_map_.find(pos);
        if (it != voxel_map_.end()) {
            ghost_planes_evicted_ += evict_transient_plane_at(it->second, center_W);
        }
    }
}

void VoxelMapManager::UpdateVoxelMap(const std::vector<pointWithVar> &input_points) {
    // BOUNDARY_TIMING_BEGIN map_update
    fastlivo_timing::Scope timing_map_update(5);
    // BOUNDARY_TIMING_END map_update
    if (fastlivo_diag::Logger::instance().detail()) {
        diag_map_rows.clear();
        diag_map_count = 0;
    }
    float voxel_size = config_setting_.max_voxel_size_;
    float planer_threshold = config_setting_.planner_threshold_;
    int max_layer = config_setting_.max_layer_;
    int max_points_num = config_setting_.max_points_num_;
    std::vector<int> layer_init_num = convertToIntVectorSafe(config_setting_.layer_init_num_);
    uint plsize = input_points.size();
    for (uint i = 0; i < plsize; i++) {
        pointWithVar p_v = input_points[i];
        const auto source_context = fastlivo_diag::Logger::instance().context();
        p_v.surface_diag_sequence = source_context.sequence;
        p_v.surface_diag_stamp_ns = source_context.stamp_ns;
        float loc_xyz[3];
        for (int j = 0; j < 3; j++) {
            loc_xyz[j] = p_v.point_w[j] / voxel_size;
            if (loc_xyz[j] < 0) {
                loc_xyz[j] -= 1.0;
            }
        }
        VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
        auto iter = voxel_map_.find(position);
        if (iter != voxel_map_.end()) {
            voxel_map_[position]->UpdateOctoTree(p_v);
        } else {
            VoxelOctoTree *octo_tree = new VoxelOctoTree(max_layer, 0, layer_init_num[0],
                                                         max_points_num, planer_threshold);
            voxel_map_[position] = octo_tree;
            voxel_map_[position]->layer_init_num_ = layer_init_num;
            voxel_map_[position]->quater_length_ = voxel_size / 4;
            voxel_map_[position]->voxel_center_[0] = (0.5 + position.x) * voxel_size;
            voxel_map_[position]->voxel_center_[1] = (0.5 + position.y) * voxel_size;
            voxel_map_[position]->voxel_center_[2] = (0.5 + position.z) * voxel_size;
            voxel_map_[position]->UpdateOctoTree(p_v);
        }
    }
    diag_map_emit(2);
    fastlivo_surface_diag::summary(2);
}

void VoxelMapManager::mapSliding() {
    if ((position_last_ - last_slide_position).norm() < config_setting_.sliding_thresh) {
        std::cout << RED << "[DEBUG]: Last sliding length "
                  << (position_last_ - last_slide_position).norm() << RESET << "\n";
        return;
    }

    //get global id now
    last_slide_position = position_last_;
    double t_sliding_start = omp_get_wtime();
    float loc_xyz[3];
    for (int j = 0; j < 3; j++) {
        loc_xyz[j] = position_last_[j] / config_setting_.max_voxel_size_;
        if (loc_xyz[j] < 0) {
            loc_xyz[j] -= 1.0;
        }
    }
    // VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);//discrete global
    clearMemOutOfMap((int64_t)loc_xyz[0] + config_setting_.half_map_size,
                     (int64_t)loc_xyz[0] - config_setting_.half_map_size,
                     (int64_t)loc_xyz[1] + config_setting_.half_map_size,
                     (int64_t)loc_xyz[1] - config_setting_.half_map_size,
                     (int64_t)loc_xyz[2] + config_setting_.half_map_size,
                     (int64_t)loc_xyz[2] - config_setting_.half_map_size);
    double t_sliding_end = omp_get_wtime();
    std::cout << RED << "[DEBUG]: Map sliding using " << t_sliding_end - t_sliding_start << " secs"
              << RESET << "\n";
    return;
}

void VoxelMapManager::clearMemOutOfMap(const int &x_max, const int &x_min, const int &y_max,
                                       const int &y_min, const int &z_max, const int &z_min) {
    int delete_voxel_cout = 0;
    // double delete_time = 0;
    // double last_delete_time = 0;
    for (auto it = voxel_map_.begin(); it != voxel_map_.end();) {
        const VOXEL_LOCATION &loc = it->first;
        bool should_remove = loc.x > x_max || loc.x < x_min || loc.y > y_max || loc.y < y_min ||
                             loc.z > z_max || loc.z < z_min;
        if (should_remove) {
            // last_delete_time = omp_get_wtime();
            delete it->second;
            it = voxel_map_.erase(it);
            // delete_time += omp_get_wtime() - last_delete_time;
            delete_voxel_cout++;
        } else {
            ++it;
        }
    }
    std::cout << RED << "[DEBUG]: Delete " << delete_voxel_cout << " root voxels" << RESET << "\n";
    // std::cout<<RED<<"[DEBUG]: Delete "<<delete_voxel_cout<<" voxels using "<<delete_time<<" s"<<RESET<<"\n";
}
