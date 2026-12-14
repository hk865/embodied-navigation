/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "voxel_map.h"
#include "diagnostics.h"
#include "surface_support_diagnostics.h"
// BOUNDARY_TIMING_BEGIN include
#include "boundary_timing.h"
// BOUNDARY_TIMING_END include
#include <limits>
#include <optional>
// LIO_JACOBIAN_PARALLEL_BEGIN configuration
#include <cstdlib>
#include <cstring>
#include <stdexcept>
namespace {
int lio_jacobian_threads() {
    // Read once per process. The run scope freezes this startup environment.
    static const int threads = [] {
        const char *value = std::getenv("FASTLIVO_LIO_JACOBIAN_THREADS");
        if (!value || std::strcmp(value, "4") == 0)
            return 4;
        if (std::strcmp(value, "1") == 0)
            return 1;
        throw std::invalid_argument("FASTLIVO_LIO_JACOBIAN_THREADS must be 1 or 4");
    }();
    return threads;
}
constexpr int lio_jacobian_parallel_min_rows = 256;
}
// LIO_JACOBIAN_PARALLEL_END configuration
using namespace Eigen;
namespace {
// Map construction/update is serial. Keep one bounded-size emission per call.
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
}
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

// LIO_JACOBIAN_PARALLEL_BEGIN production_rows_method
void VoxelMapManager::BuildJacobianRows(StatesGroup &state_propagat, MatrixXd &Hsub,
                                        MatrixXd &Hsub_T_R_inv, VectorXd &R_inv, VectorXd &meas_vec,
                                        bool diagnostic_detail,
                                        std::vector<double> &diagnostic_solver_sigma,
                                        std::vector<M3D> &diagnostic_solver_body_world) {
    // LIO_JACOBIAN_PARALLEL_BEGIN independent_rows
    const int jacobian_threads = lio_jacobian_threads();
    const bool apply_gate = apply_unified_gate_this_iter_ && effct_feat_num_ >= 24;
    const Eigen::Matrix<double, 6, 6> P_pose = state_.cov.block<6, 6>(0, 0);
    const double chi2_gate = unified_selection_cfg_.chi2_gate;
    size_t gated_out_count = 0;
// State/map/ptpl inputs are fixed for this iteration. Each i owns its
// Hsub row, Hsub_T_R_inv column and scalar/diagnostic slots. The implicit
// barrier precedes the unchanged original Eigen products and update.
#ifdef MP_EN
#pragma omp parallel for schedule(static) reduction(+ : gated_out_count)                           \
    num_threads(jacobian_threads) if (jacobian_threads > 1 &&                                      \
                                          effct_feat_num_ >= lio_jacobian_parallel_min_rows)
#endif
    // LIO_JACOBIAN_PARALLEL_END independent_rows
    for (int i = 0; i < effct_feat_num_; i++) {
        auto &ptpl = ptpl_list_[i];
        V3D point_this(ptpl.point_b_);
        point_this = extR_ * point_this + extT_;
        V3D point_body(ptpl.point_b_);
        M3D point_crossmat;
        point_crossmat << SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/

        V3D point_world = state_propagat.rot_end * point_this + state_propagat.pos_end;
        Eigen::Matrix<double, 1, 6> J_nq;
        J_nq.block<1, 3>(0, 0) = point_world - ptpl_list_[i].center_;
        J_nq.block<1, 3>(0, 3) = -ptpl_list_[i].normal_;

        M3D var;
        // V3D normal_b = state_.rot_end.inverse() * ptpl_list_[i].normal_;
        // V3D point_b = ptpl_list_[i].point_b_;
        // double cos_theta = fabs(normal_b.dot(point_b) / point_b.norm());
        // ptpl_list_[i].body_cov_ = ptpl_list_[i].body_cov_ * (1.0 / cos_theta) * (1.0 / cos_theta);

        // point_w cov
        // var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose() +
        //       state_propagat.cov.block<3, 3>(3, 3) + (-point_crossmat) * state_propagat.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose();

        // point_w cov (another_version)
        // var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ * (state_propagat.rot_end * extR_).transpose() +
        //       state_propagat.cov.block<3, 3>(3, 3) - point_crossmat * state_propagat.cov.block<3, 3>(0, 0) * point_crossmat;

        // point_body cov
        var = state_propagat.rot_end * extR_ * ptpl_list_[i].body_cov_ *
              (state_propagat.rot_end * extR_).transpose();

        double sigma_l = J_nq * ptpl_list_[i].plane_var_ * J_nq.transpose();
        if (diagnostic_detail) {
            diagnostic_solver_sigma[i] = sigma_l;
            diagnostic_solver_body_world[i] = var;
        }

        R_inv(i) = 1.0 / (0.001 + sigma_l +
                          ptpl_list_[i].normal_.transpose() * var * ptpl_list_[i].normal_);
        // R_inv(i) = 1.0 / (sigma_l + ptpl_list_[i].normal_.transpose() * var * ptpl_list_[i].normal_);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D A(point_crossmat * state_.rot_end.transpose() * ptpl_list_[i].normal_);
        Hsub.row(i) << VEC_FROM_ARRAY(A), ptpl_list_[i].normal_[0], ptpl_list_[i].normal_[1],
            ptpl_list_[i].normal_[2];
        double w_eff = 1.0;
        if (apply_gate) {
            Eigen::Matrix<double, 6, 1> j_col;
            j_col << A[0], A[1], A[2], ptpl_list_[i].normal_[0], ptpl_list_[i].normal_[1],
                ptpl_list_[i].normal_[2];
            const double R_i = (R_inv(i) > 1e-12) ? (1.0 / R_inv(i)) : 1e6;
            const double S_i = j_col.dot(P_pose * j_col) + R_i;
            const double r_i = ptpl_list_[i].dis_to_plane_;
            const double nis_i = (S_i > 1e-12) ? ((r_i * r_i) / S_i) : 1e12;
            if (nis_i > chi2_gate) {
                w_eff = 0.0;
                ++gated_out_count;
            } else if (nis_i > 9.0) {
                // 基于创新方差 S_i 的温和 Huber 降权（仅对 >3*sqrt(S_i) 残差生效），避免 iter-0 误降权拖慢收敛。
                w_eff = 3.0 / std::sqrt(nis_i);
            }
        }
        const double r_inv_eff = R_inv(i) * w_eff;
        Hsub_T_R_inv.col(i) << A[0] * r_inv_eff, A[1] * r_inv_eff, A[2] * r_inv_eff,
            ptpl_list_[i].normal_[0] * r_inv_eff, ptpl_list_[i].normal_[1] * r_inv_eff,
            ptpl_list_[i].normal_[2] * r_inv_eff;
        meas_vec(i) = -ptpl_list_[i].dis_to_plane_;
    }
    if (apply_gate && static_cast<size_t>(effct_feat_num_) - gated_out_count < 20) {
        // 极端跳变保护：门控后内点不足 20 时恢复未门控权重，防止滤波失锁。
        for (int i = 0; i < effct_feat_num_; ++i) {
            Hsub_T_R_inv.col(i) = Hsub.row(i).transpose() * R_inv(i);
        }
        last_gated_in_count_ = static_cast<size_t>(effct_feat_num_);
    } else {
        last_gated_in_count_ = static_cast<size_t>(effct_feat_num_) - gated_out_count;
    }
}
// LIO_JACOBIAN_PARALLEL_END production_rows_method

// One LIO EKF update pass: rebuild the per-point body/world covariances,
// collect point-to-plane residuals (BuildResidualListOMP), then iterate the
// Kalman update up to max_iterations_. Rotation increments are radians scaled
// by 57.3 for degrees; translation metres are scaled by 100 for centimetres.
// Rematch/convergence conditions or the last iteration trigger the covariance
// update; reaching the iteration cap does not prove convergence.
void VoxelMapManager::StateEstimation(StatesGroup &state_propagat) {
    // BOUNDARY_TIMING_BEGIN lio_estimate_all
    fastlivo_timing::Scope timing_lio_estimate_all(4);
    // BOUNDARY_TIMING_END lio_estimate_all
    auto &diagnostics = fastlivo_diag::Logger::instance();
    const bool diagnostic_enabled = diagnostics.detail();
    const bool diagnostic_detail = diagnostics.detail();
    cross_mat_list_.clear();
    cross_mat_list_.reserve(feats_down_size_);
    body_cov_list_.clear();
    body_cov_list_.reserve(feats_down_size_);

    // build_residual_time = 0.0;
    // ekf_time = 0.0;
    // double t0 = omp_get_wtime();

    for (size_t i = 0; i < feats_down_body_->size(); i++) {
        V3D point_this(feats_down_body_->points[i].x, feats_down_body_->points[i].y,
                       feats_down_body_->points[i].z);
        if (point_this[2] == 0) {
            point_this[2] = 0.001;
        }
        M3D var;
        calcBodyCov(point_this, config_setting_.dept_err_, config_setting_.beam_err_, var);
        body_cov_list_.push_back(var);
        point_this = extR_ * point_this + extT_;
        M3D point_crossmat;
        point_crossmat << SKEW_SYM_MATRX(point_this);
        cross_mat_list_.push_back(point_crossmat);
    }

    vector<pointWithVar>().swap(pv_list_);
    pv_list_.resize(feats_down_size_);

    int rematch_num = 0;
    MD(DIM_STATE, DIM_STATE) G, H_T_H, I_STATE;
    G.setZero();
    H_T_H.setZero();
    I_STATE.setIdentity();

    bool flg_EKF_inited, flg_EKF_converged, EKF_stop_flg = 0;
    for (int iterCount = 0; iterCount < config_setting_.max_iterations_; iterCount++) {
        std::optional<StatesGroup> diagnostic_before;
        double diagnostic_start = 0, diagnostic_residual_done = 0, diagnostic_solution_done = 0;
        const int diagnostic_rematch_before = rematch_num;
        if (diagnostic_enabled) {
            diagnostic_before.emplace(state_);
            diagnostic_start = omp_get_wtime();
        }
        double total_residual = 0.0;
        pcl::PointCloud<pcl::PointXYZI>::Ptr world_lidar(new pcl::PointCloud<pcl::PointXYZI>);
        TransformLidar(state_.rot_end, state_.pos_end, feats_down_body_, world_lidar);
        M3D rot_var = state_.cov.block<3, 3>(0, 0);
        M3D t_var = state_.cov.block<3, 3>(3, 3);
        for (size_t i = 0; i < feats_down_body_->size(); i++) {
            pointWithVar &pv = pv_list_[i];
            pv.point_b << feats_down_body_->points[i].x, feats_down_body_->points[i].y,
                feats_down_body_->points[i].z;
            pv.point_w << world_lidar->points[i].x, world_lidar->points[i].y,
                world_lidar->points[i].z;

            M3D cov = body_cov_list_[i];
            M3D point_crossmat = cross_mat_list_[i];
            cov = state_.rot_end * cov * state_.rot_end.transpose() +
                  (-point_crossmat) * rot_var * (-point_crossmat.transpose()) + t_var;
            pv.var = cov;
            pv.body_var = body_cov_list_[i];
        }
        ptpl_list_.clear();

        // double t1 = omp_get_wtime();

        BuildResidualListOMP(pv_list_, ptpl_list_);
        if (diagnostic_enabled)
            diagnostic_residual_done = omp_get_wtime();

        // build_residual_time += omp_get_wtime() - t1;

        for (int i = 0; i < ptpl_list_.size(); i++) {
            total_residual += fabs(ptpl_list_[i].dis_to_plane_);
        }
        effct_feat_num_ = ptpl_list_.size();
        /*** Computation of Measuremnt Jacobian matrix H and measurents covarience
     * ***/
        MatrixXd Hsub(effct_feat_num_, 6);
        MatrixXd Hsub_T_R_inv(6, effct_feat_num_);
        VectorXd R_inv(effct_feat_num_);
        VectorXd meas_vec(effct_feat_num_);
        meas_vec.setZero();
        std::vector<double> diagnostic_solver_sigma;
        std::vector<M3D> diagnostic_solver_body_world;
        if (diagnostic_detail) {
            diagnostic_solver_sigma.resize(effct_feat_num_);
            diagnostic_solver_body_world.resize(effct_feat_num_);
        }
        // 两阶段门控：iterCount == 0 执行全量内点粗对齐以吸收断帧后的 IMU 漂移，iterCount >= 1 再启用创新卡方门控剔除动态外点。
        apply_unified_gate_this_iter_ = unified_selection_enabled_ && (iterCount >= 1);
        // LIO_JACOBIAN_PARALLEL_BEGIN production_rows_call
        BuildJacobianRows(state_propagat, Hsub, Hsub_T_R_inv, R_inv, meas_vec, diagnostic_detail,
                          diagnostic_solver_sigma, diagnostic_solver_body_world);
        // LIO_JACOBIAN_PARALLEL_END production_rows_call
        EKF_stop_flg = false;
        flg_EKF_converged = false;
        /*** Iterative Kalman Filter Update ***/
        MatrixXd K(DIM_STATE, effct_feat_num_);
        auto &&HTz = Hsub_T_R_inv * meas_vec;
        H_T_H.block<6, 6>(0, 0) = Hsub_T_R_inv * Hsub;
        // EigenSolver<Matrix<double, 6, 6>> es(H_T_H.block<6,6>(0,0));
        MD(DIM_STATE, DIM_STATE) &&K_1 = (H_T_H.block<DIM_STATE, DIM_STATE>(0, 0) +
                                          state_.cov.block<DIM_STATE, DIM_STATE>(0, 0).inverse())
                                             .inverse();
        G.block<DIM_STATE, 6>(0, 0) = K_1.block<DIM_STATE, 6>(0, 0) * H_T_H.block<6, 6>(0, 0);
        auto vec = state_propagat - state_;
        VD(DIM_STATE)
        solution = K_1.block<DIM_STATE, 6>(0, 0) * HTz + vec.block<DIM_STATE, 1>(0, 0) -
                   G.block<DIM_STATE, 6>(0, 0) * vec.block<6, 1>(0, 0);
        int minRow, minCol;
        state_ += solution;
        if (diagnostic_enabled)
            diagnostic_solution_done = omp_get_wtime();
        auto rot_add = solution.block<3, 1>(0, 0);
        auto t_add = solution.block<3, 1>(3, 0);
        if ((rot_add.norm() * 57.3 < 0.01) && (t_add.norm() * 100 < 0.015)) {
            flg_EKF_converged = true;
        }
        V3D euler_cur = state_.rot_end.eulerAngles(2, 1, 0);

        /*** Rematch Judgement ***/

        if (flg_EKF_converged ||
            ((rematch_num == 0) && (iterCount == (config_setting_.max_iterations_ - 2)))) {
            rematch_num++;
        }

        /*** Convergence Judgements and Covariance Update ***/
        if (!EKF_stop_flg &&
            (rematch_num >= 2 || (iterCount == config_setting_.max_iterations_ - 1))) {
            /*** Covariance Update ***/
            // _state.cov = (I_STATE - G) * _state.cov;
            state_.cov.block<DIM_STATE, DIM_STATE>(0, 0) =
                (I_STATE.block<DIM_STATE, DIM_STATE>(0, 0) - G.block<DIM_STATE, DIM_STATE>(0, 0)) *
                state_.cov.block<DIM_STATE, DIM_STATE>(0, 0);
            // total_distance += (_state.pos_end - position_last).norm();
            position_last_ = state_.pos_end;
            geoQuat_ =
                tf::createQuaternionMsgFromRollPitchYaw(euler_cur(0), euler_cur(1), euler_cur(2));

            // VD(DIM_STATE) K_sum  = K.rowwise().sum();
            // VD(DIM_STATE) P_diag = _state.cov.diagonal();
            EKF_stop_flg = true;
            // 在收敛步使用先验位姿协方差与更新后残差+物理距离下限评估马氏外点，防止后验协方差过小或树冠/路沿粗糙度误判。
            matched_sources_.clear();
            for (int i = 0; i < effct_feat_num_; ++i) {
                if (Hsub_T_R_inv.col(i).squaredNorm() > 0.)
                    matched_sources_.push_back(ptpl_list_[i].diag_source_index_);
            }
            pv_nis_outlier_.assign(pv_list_.size(), 0);
            if (unified_selection_enabled_ && effct_feat_num_ >= 24) {
                const Eigen::Matrix<double, 6, 6> P_prior = state_propagat.cov.block<6, 6>(0, 0);
                const double chi2_gate = unified_selection_cfg_.chi2_gate;
                for (int i = 0; i < effct_feat_num_; ++i) {
                    if (ptpl_list_[i].diag_origin_ == 3) {
                        continue;
                    }
                    const size_t src_idx = ptpl_list_[i].diag_source_index_;
                    if (src_idx >= pv_nis_outlier_.size()) {
                        continue;
                    }
                    const Eigen::Matrix<double, 1, 6> j_row = Hsub.row(i);
                    const double R_i = (R_inv(i) > 1e-12) ? (1.0 / R_inv(i)) : 1e6;
                    const double S_i = (j_row * P_prior * j_row.transpose())(0, 0) + R_i;
                    const V3D p_imu = extR_ * ptpl_list_[i].point_b_ + extT_;
                    const V3D p_w_post = state_.rot_end * p_imu + state_.pos_end;
                    const double r_post = ptpl_list_[i].normal_.dot(p_w_post) + ptpl_list_[i].d_;
                    const double nis_i = (S_i > 1e-12) ? ((r_post * r_post) / S_i) : 1e12;
                    if (std::abs(r_post) > 0.12 && nis_i > chi2_gate) {
                        pv_nis_outlier_[src_idx] = 1;
                    }
                }
            }
            // 在收敛步执行单次 O(1) 6x6 尺度归一化信息矩阵特征值分解，生成弱方向基 U_w 供视觉分支使用。
            if (unified_selection_enabled_ && effct_feat_num_ >= 24) {
                Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Identity();
                const double inv_l0 = 1.0 / std::max(1e-3, unified_selection_cfg_.scale_l0_m);
                D(0, 0) = inv_l0;
                D(1, 1) = inv_l0;
                D(2, 2) = inv_l0;
                const Eigen::Matrix<double, 6, 6> H_unscaled = H_T_H.block<6, 6>(0, 0);
                const Eigen::Matrix<double, 6, 6> H_bar = D.transpose() * H_unscaled * D;
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(
                    0.5 * (H_bar + H_bar.transpose()));
                last_lidar_diag_.H_candidate = H_bar;
                last_lidar_diag_.H_selected = H_bar;
                last_lidar_diag_.evals_candidate = es.eigenvalues();
                last_lidar_diag_.evals_selected = es.eigenvalues();
                last_lidar_diag_.gated_in_count = last_gated_in_count_;
                std::vector<int> weak_cols;
                for (int k = 0; k < 6; ++k) {
                    if (es.eigenvalues()(k) < unified_selection_cfg_.info_threshold) {
                        weak_cols.push_back(k);
                    }
                }
                if (weak_cols.empty()) {
                    last_lidar_diag_.status =
                        embodied_navigation::unified_map::ObservabilityStatus::WellConditioned;
                    last_lidar_diag_.weak_basis_U_w.resize(6, 0);
                    ++unified_well_cond_;
                } else {
                    last_lidar_diag_.status = embodied_navigation::unified_map::
                        ObservabilityStatus::TrueGeometricDegeneracy;
                    last_lidar_diag_.weak_basis_U_w.resize(
                        6, static_cast<Eigen::Index>(weak_cols.size()));
                    for (size_t wi = 0; wi < weak_cols.size(); ++wi) {
                        last_lidar_diag_.weak_basis_U_w.col(static_cast<Eigen::Index>(wi)) =
                            es.eigenvectors().col(weak_cols[wi]);
                    }
                    ++unified_true_deg_;
                }
                ++unified_frames_;
                unified_total_cand_ += static_cast<size_t>(effct_feat_num_);
                unified_total_gated_out_ +=
                    static_cast<size_t>(effct_feat_num_) - last_gated_in_count_;
                unified_total_sel_ += last_gated_in_count_;
            }
        }
        if (diagnostic_enabled) {
            std::array<double, 60> sums{};
            size_t primary_count = 0, neighbor_count = 0;
            for (const auto &q : diagnostic_query_rows_) {
                for (int j = 1; j <= 7; ++j)
                    sums[j] += q[j];
                for (int j = 37; j <= 45; ++j)
                    sums[j] += q[j];
                if (q[8] == 1)
                    ++primary_count;
                else if (q[8] == 2)
                    ++neighbor_count;
            }
            size_t weight_invalid = 0, weight_nonpositive = 0, measurement_invalid = 0;
            for (int i = 0; i < effct_feat_num_; ++i) {
                weight_invalid += !std::isfinite(R_inv(i));
                weight_nonpositive += R_inv(i) <= 0;
                measurement_invalid += !std::isfinite(meas_vec(i));
            }
            const bool emit_detail = diagnostic_detail && (iterCount == 0 || EKF_stop_flg);
            std::vector<double> aggregate{1.0,
                                          double(feats_down_size_),
                                          double(effct_feat_num_),
                                          double(diagnostic_rematch_before),
                                          double(rematch_num),
                                          double(flg_EKF_converged),
                                          double(EKF_stop_flg),
                                          double(config_setting_.max_iterations_),
                                          total_residual,
                                          diagnostic_start,
                                          diagnostic_residual_done,
                                          diagnostic_solution_done,
                                          omp_get_wtime(),
                                          double(diagnostic_detail),
                                          double(emit_detail),
                                          double(diagnostic_query_rows_.size()),
                                          sums[1],
                                          sums[3],
                                          sums[4],
                                          sums[5],
                                          sums[6],
                                          sums[7],
                                          sums[2],
                                          double(diagnostic_query_rows_.size()) - sums[2],
                                          double(primary_count),
                                          double(neighbor_count),
                                          sums[37],
                                          sums[38],
                                          sums[39],
                                          sums[40],
                                          sums[41],
                                          sums[42],
                                          sums[43],
                                          sums[44],
                                          sums[45],
                                          double(weight_invalid),
                                          double(weight_nonpositive),
                                          double(measurement_invalid),
                                          config_setting_.sigma_num_,
                                          config_setting_.max_voxel_size_,
                                          double(config_setting_.max_points_num_)};
            fastlivo_diag::state(aggregate, state_propagat);
            fastlivo_diag::state(aggregate, *diagnostic_before);
            fastlivo_diag::state(aggregate, state_);
            fastlivo_diag::append(aggregate, diagnostic_before->cov);
            fastlivo_diag::append(aggregate, state_.cov);
            fastlivo_diag::append(aggregate, H_T_H.block<6, 6>(0, 0));
            fastlivo_diag::append(aggregate, HTz);
            fastlivo_diag::append(aggregate, vec);
            fastlivo_diag::append(aggregate, solution);
            fastlivo_diag::append(aggregate, K_1);
            fastlivo_diag::append(aggregate, G.block<DIM_STATE, 6>(0, 0));
            diagnostics.emit(100, iterCount, -1, std::move(aggregate));
            if (emit_detail) {
                std::vector<double> constraints;
                constraints.reserve(3 + effct_feat_num_ * 112);
                constraints.insert(constraints.end(), {1.0, double(effct_feat_num_), 0.0});
                const size_t row_begin = constraints.size();
                for (int i = 0; i < effct_feat_num_; ++i) {
                    const auto &p = ptpl_list_[i];
                    constraints.insert(
                        constraints.end(),
                        {double(p.diag_source_index_), double(p.diag_origin_),
                         double(p.diag_plane_id_), double(p.layer_), double(p.diag_birth_sequence_),
                         double(p.diag_update_sequence_), double(p.diag_update_count_),
                         double(p.diag_frozen_), p.diag_birth_stamp_ns_ * 1e-9,
                         p.diag_update_stamp_ns_ * 1e-9, p.diag_candidate_sigma_,
                         p.diag_probability_, p.diag_radius_, p.diag_min_eigen_, p.diag_mid_eigen_,
                         p.diag_max_eigen_, double(p.diag_plane_points_)});
                    fastlivo_diag::append(constraints, p.diag_voxel_center_);
                    constraints.push_back(p.diag_quarter_length_);
                    fastlivo_diag::append(constraints, p.point_b_);
                    fastlivo_diag::append(constraints, p.point_w_);
                    fastlivo_diag::append(constraints, p.normal_);
                    fastlivo_diag::append(constraints, p.center_);
                    constraints.insert(constraints.end(), {p.d_, double(p.dis_to_plane_)});
                    fastlivo_diag::append(constraints, Hsub.row(i));
                    constraints.insert(constraints.end(),
                                       {R_inv(i), meas_vec(i), diagnostic_solver_sigma[i]});
                    fastlivo_diag::append(constraints, p.plane_var_);
                    fastlivo_diag::append(constraints, p.body_cov_);
                    fastlivo_diag::append(constraints, diagnostic_solver_body_world[i]);
                    fastlivo_diag::append(constraints, pv_list_[p.diag_source_index_].var);
                }
                constraints[2] = effct_feat_num_
                                     ? double((constraints.size() - row_begin) / effct_feat_num_)
                                     : 107.0;
                diagnostics.emit(101, iterCount, -1, std::move(constraints));
                std::vector<double> queries{1.0, double(diagnostic_query_rows_.size()), 60.0};
                queries.reserve(3 + 60 * diagnostic_query_rows_.size());
                for (const auto &q : diagnostic_query_rows_)
                    queries.insert(queries.end(), q.begin(), q.end());
                diagnostics.emit(102, iterCount, -1, std::move(queries));
            }
        }
        if (EKF_stop_flg)
            break;
    }

    // double t2 = omp_get_wtime();
    // scan_count++;
    // ekf_time = t2 - t0 - build_residual_time;

    // ave_build_residual_time = ave_build_residual_time * (scan_count - 1) / scan_count + build_residual_time / scan_count;
    // ave_ekf_time = ave_ekf_time * (scan_count - 1) / scan_count + ekf_time / scan_count;

    // cout << "[ Mapping ] ekf_time: " << ekf_time << "s, build_residual_time: " << build_residual_time << "s" << endl;
    // cout << "[ Mapping ] ave_ekf_time: " << ave_ekf_time << "s, ave_build_residual_time: " << ave_build_residual_time << "s" << endl;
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
} // namespace

void VoxelMapManager::SeparateDynamicAndStaticPoints(const V3D &sensor_origin_W,
                                                     int64_t stamp_ns,
                                                     bool pose_valid,
                                                     bool extrinsic_valid,
                                                     uint64_t calibration_revision) {
    static_pv_list_.clear();
    dynamic_points_world_.clear();
    matched_dynamic_ = retired_cells_ = 0;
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

    // 失效或重复的观测不能被解释为整帧静态。
    if (!split.integrated) return;
    retired_cells_ = split.newly_evicted_centers_W.size();
    // 有框时求解后会压紧点表，旧下标失效。本对照不启用外部框。
    if (!live_frame_.hasBoxes()) {
        for (const auto i : matched_sources_) matched_dynamic_ += split.is_dynamic[i] != 0;
    }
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

void VoxelMapManager::BuildResidualListOMP(std::vector<pointWithVar> &pv_list,
                                           std::vector<PointToPlane> &ptpl_list) {
    // BOUNDARY_TIMING_BEGIN residual_query
    fastlivo_timing::Scope timing_residual_query(3);
    // BOUNDARY_TIMING_END residual_query
    const bool diag_enabled = fastlivo_diag::Logger::instance().detail();
    if (diag_enabled)
        diagnostic_query_rows_.assign(pv_list.size(), std::array<double, 60>{});
    int max_layer = config_setting_.max_layer_;
    double voxel_size = config_setting_.max_voxel_size_;
    double sigma_num = config_setting_.sigma_num_;
    ptpl_list.clear();
    std::vector<PointToPlane> all_ptpl_list(pv_list.size());
    std::vector<unsigned char> useful_ptpl(pv_list.size());
    std::vector<size_t> index(pv_list.size());
    for (size_t i = 0; i < index.size(); ++i) {
        index[i] = i;
        useful_ptpl[i] = false;
    }
#ifdef MP_EN
    omp_set_num_threads(MP_PROC_NUM);
#pragma omp parallel for
#endif
    for (int i = 0; i < index.size(); i++) {
        pointWithVar &pv = pv_list[i];
        // 迭代位姿会改变点的里程计坐标，不能沿用预测位姿生成的掩码。
        if (live_frame_.excluded(pv.point_w)) continue;
        // 已知被多次可信射线穿空的动态空域体素跳过静态残差匹配。
        if (unified_dynamic_split_enabled_ && dynamic_filter_.is_known_dynamic_voxel(pv.point_w))
            continue;
        double *diag = diag_enabled ? diagnostic_query_rows_[i].data() : nullptr;
        if (diag) {
            diag[0] = i;
            for (int j = 13; j < 19; ++j)
                diag[j] = std::numeric_limits<double>::quiet_NaN();
            diag[9] = -1;
            diag[46] = diag[47] = diag[48] = diag[49] = std::numeric_limits<double>::quiet_NaN();
            diag[54] = diag[56] = std::numeric_limits<double>::infinity();
            diag[55] = diag[57] = diag[58] = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < 3; ++j) {
                diag[19 + j] = pv.point_w[j];
                diag[22 + j] = pv.point_b[j];
            }
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    diag[28 + 3 * r + c] = pv.var(r, c);
        }
        float loc_xyz[3];
        for (int j = 0; j < 3; j++) {
            loc_xyz[j] = pv.point_w[j] / voxel_size;
            if (loc_xyz[j] < 0) {
                loc_xyz[j] -= 1.0;
            }
        }
        VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
        if (diag) {
            diag[10] = position.x;
            diag[11] = position.y;
            diag[12] = position.z;
            for (int j = 0; j < 3; ++j)
                diag[25 + j] = loc_xyz[j];
        }
        auto iter = voxel_map_.find(position);
        if (iter != voxel_map_.end()) {
            VoxelOctoTree *current_octo = iter->second;
            if (diag) {
                diag[1] = 1;
                diag[59] = current_octo->plane_ptr_->is_plane_;
            }
            PointToPlane single_ptpl;
            bool is_sucess = false;
            double prob = 0;
            build_single_residual(pv, current_octo, 0, is_sucess, prob, single_ptpl, diag);
            if (diag) {
                diag[3] = is_sucess;
                if (is_sucess)
                    single_ptpl.diag_origin_ = 1;
            }
            if (!is_sucess) {
                VOXEL_LOCATION near_position = position;
                if (diag)
                    diag[4] = 1;
                if (loc_xyz[0] > (current_octo->voxel_center_[0] + current_octo->quater_length_)) {
                    near_position.x = near_position.x + 1;
                } else if (loc_xyz[0] <
                           (current_octo->voxel_center_[0] - current_octo->quater_length_)) {
                    near_position.x = near_position.x - 1;
                }
                if (loc_xyz[1] > (current_octo->voxel_center_[1] + current_octo->quater_length_)) {
                    near_position.y = near_position.y + 1;
                } else if (loc_xyz[1] <
                           (current_octo->voxel_center_[1] - current_octo->quater_length_)) {
                    near_position.y = near_position.y - 1;
                }
                if (loc_xyz[2] > (current_octo->voxel_center_[2] + current_octo->quater_length_)) {
                    near_position.z = near_position.z + 1;
                } else if (loc_xyz[2] <
                           (current_octo->voxel_center_[2] - current_octo->quater_length_)) {
                    near_position.z = near_position.z - 1;
                }
                auto iter_near = voxel_map_.find(near_position);
                if (diag) {
                    VOXEL_LOCATION corrected = position;
                    int64_t *coordinates[3] = {&corrected.x, &corrected.y, &corrected.z};
                    for (int j = 0; j < 3; ++j) {
                        if (pv.point_w[j] >
                            current_octo->voxel_center_[j] + current_octo->quater_length_)
                            ++*coordinates[j];
                        else if (pv.point_w[j] <
                                 current_octo->voxel_center_[j] - current_octo->quater_length_)
                            --*coordinates[j];
                    }
                    diag[13] = near_position.x;
                    diag[14] = near_position.y;
                    diag[15] = near_position.z;
                    diag[16] = corrected.x;
                    diag[17] = corrected.y;
                    diag[18] = corrected.z;
                    diag[5] = iter_near != voxel_map_.end();
                    diag[6] = voxel_map_.find(corrected) != voxel_map_.end();
                    diag[7] = !(near_position == corrected);
                }
                if (iter_near != voxel_map_.end()) {
                    build_single_residual(pv, iter_near->second, 0, is_sucess, prob, single_ptpl,
                                          diag);
                }
                if (diag && is_sucess)
                    single_ptpl.diag_origin_ = 2;
            }
            if (diag) {
                diag[2] = is_sucess;
                if (is_sucess) {
                    single_ptpl.diag_source_index_ = i;
                    diag[8] = single_ptpl.diag_origin_;
                    diag[9] = single_ptpl.diag_plane_id_;
                    diag[46] = single_ptpl.diag_probability_;
                    diag[47] = single_ptpl.diag_candidate_sigma_;
                    diag[48] = single_ptpl.diag_radius_;
                    diag[49] = single_ptpl.layer_;
                    diag[50] = single_ptpl.diag_birth_sequence_;
                    diag[51] = single_ptpl.diag_update_sequence_;
                    diag[52] = single_ptpl.diag_update_count_;
                    diag[53] = single_ptpl.diag_frozen_;
                }
            }
            if (is_sucess) {
                single_ptpl.diag_source_index_ = i;
                useful_ptpl[i] = true;
                all_ptpl_list[i] = single_ptpl;
            } else {
                useful_ptpl[i] = false;
            }
        }
    }
    for (size_t i = 0; i < useful_ptpl.size(); i++) {
        if (useful_ptpl[i]) {
            ptpl_list.push_back(all_ptpl_list[i]);
        }
    }
    live_frame_.addPriors(pv_list, useful_ptpl, [&](size_t i, const auto &prior) {
        const auto &pv = pv_list[i];
        PointToPlane row{};
        row.point_b_ = pv.point_b;
        row.point_w_ = pv.point_w;
        row.body_cov_ = pv.body_var;
        row.normal_ = prior.normal;
        row.center_ = prior.center;
        row.d_ = prior.offset;
        row.dis_to_plane_ = prior.residual;
        // 将面先验方差放进中心块，原雅可比按单位法向投影一次，并保留当前束的测距噪声。
        row.plane_var_.setZero();
        row.plane_var_.bottomRightCorner<3, 3>() = M3D::Identity() * prior.variance;
        row.diag_source_index_ = i;
        row.diag_origin_ = 3;
        ptpl_list.push_back(row);
    });
}

void VoxelMapManager::build_single_residual(pointWithVar &pv, const VoxelOctoTree *current_octo,
                                            const int current_layer, bool &is_sucess, double &prob,
                                            PointToPlane &single_ptpl, double *diagnostic_query) {
    if (diagnostic_query)
        ++diagnostic_query[37];
    int max_layer = config_setting_.max_layer_;
    double sigma_num = config_setting_.sigma_num_;

    double radius_k = 3;
    Eigen::Vector3d p_w = pv.point_w;
    if (current_octo->plane_ptr_->is_plane_) {
        if (diagnostic_query)
            ++diagnostic_query[38];
        VoxelPlane &plane = *current_octo->plane_ptr_;
        Eigen::Vector3d p_world_to_center = p_w - plane.center_;
        float dis_to_plane = fabs(plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) +
                                  plane.normal_(2) * p_w(2) + plane.d_);
        float dis_to_center = (plane.center_(0) - p_w(0)) * (plane.center_(0) - p_w(0)) +
                              (plane.center_(1) - p_w(1)) * (plane.center_(1) - p_w(1)) +
                              (plane.center_(2) - p_w(2)) * (plane.center_(2) - p_w(2));
        float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);
        if (diagnostic_query) {
            if (!std::isfinite(range_dis))
                ++diagnostic_query[44];
            diagnostic_query[56] = std::min(diagnostic_query[56], double(dis_to_plane));
            diagnostic_query[57] = std::max(diagnostic_query[57], double(dis_to_plane));
        }

        if (range_dis <= radius_k * plane.radius_) {
            Eigen::Matrix<double, 1, 6> J_nq;
            J_nq.block<1, 3>(0, 0) = p_w - plane.center_;
            J_nq.block<1, 3>(0, 3) = -plane.normal_;
            double sigma_l = J_nq * plane.plane_var_ * J_nq.transpose();
            sigma_l += plane.normal_.transpose() * pv.var * plane.normal_;
            if (diagnostic_query) {
                if (!std::isfinite(sigma_l))
                    ++diagnostic_query[45];
                diagnostic_query[54] = std::min(diagnostic_query[54], sigma_l);
                diagnostic_query[55] = std::max(diagnostic_query[55], sigma_l);
            }
            if (dis_to_plane < sigma_num * sqrt(sigma_l)) {
                is_sucess = true;
                if (diagnostic_query)
                    ++diagnostic_query[42];
                double this_prob =
                    1.0 / (sqrt(sigma_l)) * exp(-0.5 * dis_to_plane * dis_to_plane / sigma_l);
                if (diagnostic_query)
                    diagnostic_query[58] = std::max(diagnostic_query[58], this_prob);
                if (this_prob > prob) {
                    prob = this_prob;
                    pv.normal = plane.normal_;
                    single_ptpl.body_cov_ = pv.body_var;
                    single_ptpl.point_b_ = pv.point_b;
                    single_ptpl.point_w_ = pv.point_w;
                    single_ptpl.plane_var_ = plane.plane_var_;
                    single_ptpl.normal_ = plane.normal_;
                    single_ptpl.center_ = plane.center_;
                    single_ptpl.d_ = plane.d_;
                    single_ptpl.layer_ = current_layer;
                    single_ptpl.dis_to_plane_ = plane.normal_(0) * p_w(0) +
                                                plane.normal_(1) * p_w(1) +
                                                plane.normal_(2) * p_w(2) + plane.d_;
                    if (diagnostic_query) {
                        ++diagnostic_query[43];
                        single_ptpl.diag_plane_id_ = plane.id_;
                        single_ptpl.diag_plane_points_ = plane.points_size_;
                        single_ptpl.diag_candidate_sigma_ = sigma_l;
                        single_ptpl.diag_probability_ = this_prob;
                        single_ptpl.diag_radius_ = plane.radius_;
                        single_ptpl.diag_min_eigen_ = plane.min_eigen_value_;
                        single_ptpl.diag_mid_eigen_ = plane.mid_eigen_value_;
                        single_ptpl.diag_max_eigen_ = plane.max_eigen_value_;
                        single_ptpl.diag_voxel_center_ << current_octo->voxel_center_[0],
                            current_octo->voxel_center_[1], current_octo->voxel_center_[2];
                        single_ptpl.diag_quarter_length_ = current_octo->quater_length_;
                        single_ptpl.diag_birth_sequence_ = plane.diag_birth_sequence_;
                        single_ptpl.diag_update_sequence_ = plane.diag_update_sequence_;
                        single_ptpl.diag_update_count_ = plane.diag_update_count_;
                        single_ptpl.diag_birth_stamp_ns_ = plane.diag_birth_stamp_ns_;
                        single_ptpl.diag_update_stamp_ns_ = plane.diag_update_stamp_ns_;
                        single_ptpl.diag_frozen_ = !current_octo->update_enable_;
                    }
                }
                return;
            } else {
                if (diagnostic_query)
                    ++diagnostic_query[41];
                // is_sucess = false;
                return;
            }
        } else {
            if (diagnostic_query)
                ++diagnostic_query[40];
            // is_sucess = false;
            return;
        }
    } else {
        if (diagnostic_query)
            ++diagnostic_query[39];
        if (current_layer < max_layer) {
            for (size_t leafnum = 0; leafnum < 8; leafnum++) {
                if (current_octo->leaves_[leafnum] != nullptr) {

                    VoxelOctoTree *leaf_octo = current_octo->leaves_[leafnum];
                    build_single_residual(pv, leaf_octo, current_layer + 1, is_sucess, prob,
                                          single_ptpl, diagnostic_query);
                }
            }
            return;
        } else {
            return;
        }
    }
}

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
