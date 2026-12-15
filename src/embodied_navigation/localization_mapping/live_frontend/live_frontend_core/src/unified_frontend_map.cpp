#include "unified_frontend_map.hpp"
#include "unified_frontend_map_internal.hpp"
#include "voxel_map.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// 根据激光雷达测距噪声与角发散度计算载体系点协方差（从旧 voxel_octree.cpp 保留纯物理公式）。
void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc,
                 Eigen::Matrix3d &cov) {
    if (pb[2] == 0.0) {
        pb[2] = 0.0001;
    }
    const double range = pb.norm();
    const double range_var = static_cast<double>(range_inc) * static_cast<double>(range_inc);
    const double ang_var = std::pow(std::sin(DEG2RAD(static_cast<double>(degree_inc))), 2);
    Eigen::Matrix2d direction_var = Eigen::Matrix2d::Zero();
    direction_var(0, 0) = ang_var;
    direction_var(1, 1) = ang_var;

    Eigen::Vector3d direction = pb.normalized();
    Eigen::Matrix3d direction_hat;
    direction_hat << 0.0, -direction(2), direction(1), direction(2), 0.0, -direction(0),
        -direction(1), direction(0), 0.0;
    Eigen::Vector3d base_vector1(1.0, 1.0, -(direction(0) + direction(1)) / direction(2));
    base_vector1.normalize();
    Eigen::Vector3d base_vector2 = base_vector1.cross(direction).normalized();
    Eigen::Matrix<double, 3, 2> basis;
    basis.col(0) = base_vector1;
    basis.col(1) = base_vector2;
    const Eigen::Matrix<double, 3, 2> tangent_jac = range * direction_hat * basis;
    cov = direction * range_var * direction.transpose() +
          tangent_jac * direction_var * tangent_jac.transpose();
}

void loadVoxelConfig(rclcpp::Node::SharedPtr &node, VoxelMapConfig &voxel_config) {
    node->declare_parameter<bool>("publish.pub_plane_en", false);
    node->declare_parameter<int>("lio.max_layer", 1);
    node->declare_parameter<double>("lio.voxel_size", 0.5);
    node->declare_parameter<double>("lio.min_eigen_value", 0.01);
    node->declare_parameter<double>("lio.sigma_num", 3.0);
    node->declare_parameter<double>("lio.beam_err", 0.02);
    node->declare_parameter<double>("lio.dept_err", 0.05);
    node->declare_parameter<std::vector<int64_t>>("lio.layer_init_num",
                                                  std::vector<int64_t>{5, 5, 5, 5, 5});
    node->declare_parameter<int>("lio.max_points_num", 50);
    node->declare_parameter<int>("lio.min_iterations", 5);
    node->declare_parameter<bool>("local_map.map_sliding_en", false);
    node->declare_parameter<int>("local_map.half_map_size", 100);
    node->declare_parameter<double>("local_map.sliding_thresh", 8.0);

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

namespace embodied_navigation::live_frontend {
namespace detail {

namespace {

void update_index_entries(RuntimeMapState &st, const RuntimeSurface &s) {
    for (const unified_map::VoxelKey &key : s.occupied_voxels) {
        auto &list = st.occupied_index[key];
        if (std::find(list.begin(), list.end(), s.surface_id) == list.end()) {
            list.push_back(s.surface_id);
        }
    }
    if (s.occupied_voxels.empty()) {
        auto &list = st.occupied_index[s.center_voxel];
        if (std::find(list.begin(), list.end(), s.surface_id) == list.end()) {
            list.push_back(s.surface_id);
        }
    }
    auto &centers = st.center_index[s.center_voxel];
    if (std::find(centers.begin(), centers.end(), s.surface_id) == centers.end()) {
        centers.push_back(s.surface_id);
    }
}

void erase_surface_from_index(RuntimeMapState &st, const RuntimeSurface &s) {
    const auto erase_from = [&](auto &map, const unified_map::VoxelKey &key) {
        auto it = map.find(key);
        if (it == map.end()) return;
        auto &list = it->second;
        list.erase(std::remove(list.begin(), list.end(), s.surface_id), list.end());
        if (list.empty()) map.erase(it);
    };
    for (const unified_map::VoxelKey &key : s.occupied_voxels) erase_from(st.occupied_index, key);
    if (s.occupied_voxels.empty()) erase_from(st.occupied_index, s.center_voxel);
    erase_from(st.center_index, s.center_voxel);
}

} // namespace

void recompute_occupied_voxels(RuntimeSurface &s, const std::vector<Eigen::Vector3d> &support_points_W,
                               double voxel_size_m) {
    const double vs = std::max(1e-3, voxel_size_m);
    s.center_voxel = voxel_key_of(s.center_W, vs);
    std::vector<unified_map::VoxelKey> all;
    all.reserve(support_points_W.size() + 1);
    for (const Eigen::Vector3d &p : support_points_W) {
        if (p.allFinite()) all.push_back(voxel_key_of(p, vs));
    }
    all.push_back(s.center_voxel);
    VoxelKeyLess less;
    std::sort(all.begin(), all.end(), less);
    all.erase(std::unique(all.begin(), all.end()), all.end());
    if (all.size() > kMaxOccupiedVoxels) {
        std::vector<std::pair<double, unified_map::VoxelKey>> scored;
        scored.reserve(all.size());
        for (const auto &key : all) {
            scored.emplace_back((voxel_center_W(key, vs) - s.center_W).squaredNorm(), key);
        }
        std::sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) {
            if (a.first != b.first) return a.first < b.first;
            return VoxelKeyLess{}(a.second, b.second);
        });
        all.clear();
        all.reserve(kMaxOccupiedVoxels);
        for (size_t i = 0; i < kMaxOccupiedVoxels && i < scored.size(); ++i) {
            all.push_back(scored[i].second);
        }
        if (std::find_if(all.begin(), all.end(), [&](const auto &k) {
                return k == s.center_voxel;
            }) == all.end()) {
            all.back() = s.center_voxel;
        }
        std::sort(all.begin(), all.end(), less);
        all.erase(std::unique(all.begin(), all.end()), all.end());
    }
    s.occupied_voxels = std::move(all);
}

void compute_sigma_pi(RuntimeSurface &s, const UnifiedFrontendMapConfig &cfg) {
    const Eigen::Matrix3d fallback = Eigen::Matrix3d::Identity() * 0.01;
    const double l0 = std::max(0.0, s.eigenvalues_asc.x());
    const double l1 = std::max(0.0, s.eigenvalues_asc.y());
    const double l2 = std::max(0.0, s.eigenvalues_asc.z());
    if (!s.eigen_valid || s.point_count < cfg.min_plane_points) {
        s.sigma_pi = fallback;
    } else {
        const double sigma2 = std::max(l0, 0.005 * 0.005);
        const double n = std::max(1.0, static_cast<double>(s.point_count));
        const double var_h = sigma2 / n + 1e-4;
        const double var_n1 = sigma2 / (n * std::max(l1, 0.02 * 0.02)) + 1e-6;
        const double var_n2 = sigma2 / (n * std::max(l2, 0.02 * 0.02)) + 1e-6;
        // 角度方差先由 PCA 切向主轴 V_t 给出，再经 R2=E^T V_t 旋转到稳定切基 E，保留交叉项。
        const Eigen::Vector3d n_axis = s.normal_W.allFinite() ? s.normal_W.normalized() : Eigen::Vector3d::UnitZ();
        Eigen::Vector3d v1 = s.pca_v1_W;
        Eigen::Vector3d v2 = s.pca_v2_W;
        if (!v1.allFinite() || !v2.allFinite()) {
            v1 = s.tangent_frame.has_valid_basis ? s.tangent_frame.e1_W : Eigen::Vector3d::UnitX();
            v2 = s.tangent_frame.has_valid_basis ? s.tangent_frame.e2_W : Eigen::Vector3d::UnitY();
        }
        // 正交化 PCA 切向基并投影到当前切平面，消除数值漂移造成的非单位/非正交。
        v1 -= n_axis * n_axis.dot(v1);
        if (!(v1.norm() > 1e-9)) {
            v1 = s.tangent_frame.has_valid_basis ? s.tangent_frame.e1_W : n_axis.unitOrthogonal();
        }
        v1.normalize();
        v2 -= n_axis * n_axis.dot(v2);
        v2 -= v1 * v1.dot(v2);
        if (!(v2.norm() > 1e-9)) v2 = n_axis.cross(v1).normalized();
        v2.normalize();
        Eigen::Vector3d e1 = s.tangent_frame.has_valid_basis ? s.tangent_frame.e1_W : v1;
        Eigen::Vector3d e2 = s.tangent_frame.has_valid_basis ? s.tangent_frame.e2_W : v2;
        e1 -= n_axis * n_axis.dot(e1);
        e1.normalize();
        e2 = n_axis.cross(e1).normalized();
        Eigen::Matrix2d R2;
        R2 << e1.dot(v1), e1.dot(v2), e2.dot(v1), e2.dot(v2);
        const Eigen::Matrix2d cov_pca = Eigen::Vector2d(var_n1, var_n2).asDiagonal();
        Eigen::Matrix2d sigma_nu_e = R2 * cov_pca * R2.transpose();
        sigma_nu_e = 0.5 * (sigma_nu_e + sigma_nu_e.transpose());
        s.sigma_pi = Eigen::Matrix3d::Zero();
        s.sigma_pi.topLeftCorner<2, 2>() = sigma_nu_e;
        s.sigma_pi(2, 2) = var_h;
        if (!s.sigma_pi.allFinite() || (s.sigma_pi.diagonal().array() <= 0.0).any() ||
            !(s.sigma_pi.topLeftCorner<2, 2>().determinant() > 0.0) || !(std::abs(R2.determinant()) > 0.5)) {
            s.sigma_pi = fallback;
        }
    }
    s.sigma_6d.setZero();
    if (s.tangent_frame.has_valid_basis) {
        const Eigen::Vector3d n = s.normal_W.normalized();
        Eigen::Matrix<double, 6, 3> A = Eigen::Matrix<double, 6, 3>::Zero();
        A.block<3, 1>(0, 0) = s.tangent_frame.e1_W;
        A.block<3, 1>(0, 1) = s.tangent_frame.e2_W;
        A.block<3, 1>(3, 2) = n;
        s.sigma_6d = A * s.sigma_pi * A.transpose();
        s.sigma_6d = 0.5 * (s.sigma_6d + s.sigma_6d.transpose());
    }
}

bool spectral_geometry_ok(const RuntimeSurface &s, const UnifiedFrontendMapConfig &cfg) noexcept {
    if (!s.eigen_valid) return false;
    const double l0 = std::max(0.0, s.eigenvalues_asc.x());
    const double l1 = std::max(0.0, s.eigenvalues_asc.y());
    return std::sqrt(l0) <= cfg.max_plane_thickness_m &&
           std::sqrt(l1) >= cfg.min_second_span_m && s.spectral_gap >= cfg.min_spectral_gap &&
           s.point_count >= cfg.min_plane_points;
}

bool geometry_qualified(const RuntimeSurface &s, const UnifiedFrontendMapConfig &cfg) noexcept {
    return spectral_geometry_ok(s, cfg) && s.occupancy_log_odds >= 0.0;
}

void build_initial_geometry(RuntimeSurface &s, const Eigen::Vector3d &sensor_W,
                            const std::vector<Eigen::Vector3d> &support_points_W,
                            const UnifiedFrontendMapConfig &cfg) {
    unified_map::Cluster10d agg;
    for (const Eigen::Vector3d &p : support_points_W) agg.add_point(p, 1.0);
    s.point_count = static_cast<uint32_t>(std::max<size_t>(0, support_points_W.size()));
    Eigen::Vector3d center = s.center_W;
    if (agg.weight_sum > 0.0) center = agg.first_moment / agg.weight_sum;
    Eigen::Vector3d normal = s.normal_W;
    Eigen::Vector3d evals = Eigen::Vector3d::Zero();
    double gap = 0.0;
    bool eigen_valid = false;
    const auto summary = agg.eigen_geometry(cfg.min_plane_points);
    if (summary.valid) {
        eigen_valid = true;
        center = summary.centroid;
        normal = summary.normal;
        evals = summary.eigenvalues_asc.cwiseMax(0.0);
        gap = std::max(0.0, evals.y() - evals.x());
        s.pca_v1_W = summary.tangent_v1;
        s.pca_v2_W = summary.tangent_v2;
    } else {
        const auto fallback = agg.eigen_geometry(3);
        if (fallback.valid) {
            normal = fallback.normal;
            s.pca_v1_W = fallback.tangent_v1;
            s.pca_v2_W = fallback.tangent_v2;
        } else {
            const Eigen::Vector3d dir = center - sensor_W;
            normal = dir.norm() > 1e-6 ? dir.normalized() : Eigen::Vector3d::UnitZ();
            // 点簇不足以求 PCA 主轴时先用稳定切基占位，sigma_pi 仍回退对角 0.01。
            s.pca_v1_W = Eigen::Vector3d::UnitX();
            s.pca_v2_W = Eigen::Vector3d::UnitY();
        }
    }
    if (!normal.allFinite() || normal.norm() < 1e-9) normal = Eigen::Vector3d::UnitZ();
    normal.normalize();
    if (normal.dot(sensor_W - center) < 0.0) normal = -normal;
    s.center_W = center;
    s.normal_W = normal;
    s.offset_W = -normal.dot(center);
    s.eigenvalues_asc = evals;
    s.spectral_gap = gap;
    s.eigen_valid = eigen_valid;
    build_tangent_frame_first(s, support_points_W, cfg);
    compute_sigma_pi(s, cfg);
    recompute_occupied_voxels(s, support_points_W, cfg.voxel_size_m);
}

void rebuild_geometry_from_kf(RuntimeSurface &s, const RuntimeMapState &st,
                              const UnifiedFrontendMapConfig &cfg, bool force_recompute) {
    if (s.is_converged && !force_recompute) return;
    unified_map::Cluster10d agg;
    std::vector<Eigen::Vector3d> support_points_W;
    size_t total_points = 0;
    for (const auto &[kf_id, cluster] : s.kf_clusters_I) {
        const auto it = st.keyframe_poses.find(kf_id);
        if (it == st.keyframe_poses.end()) continue;
        agg.merge(cluster.transformed(it->second));
        total_points += cluster.point_count;
    }
    for (const auto &[kf_id, pts] : s.kf_points_I) {
        const auto it = st.keyframe_poses.find(kf_id);
        if (it == st.keyframe_poses.end()) continue;
        for (const Eigen::Vector3d &p_I : pts) {
            support_points_W.push_back(it->second * p_I);
        }
    }
    s.point_count = static_cast<uint32_t>(std::max<size_t>(total_points, support_points_W.size()));
    if (support_points_W.empty()) return;
    const Eigen::Vector3d old_normal = s.normal_W;
    const bool had_basis = s.tangent_frame.has_valid_basis;
    Eigen::Vector3d center = s.center_W;
    if (agg.weight_sum > 0.0) center = agg.first_moment / agg.weight_sum;
    Eigen::Vector3d normal = old_normal;
    Eigen::Vector3d evals = Eigen::Vector3d::Zero();
    double gap = 0.0;
    bool eigen_valid = false;
    const auto summary = agg.eigen_geometry(cfg.min_plane_points);
    if (summary.valid) {
        eigen_valid = true;
        center = summary.centroid;
        normal = summary.normal;
        if (normal.dot(old_normal) < 0.0) normal = -normal;
        evals = summary.eigenvalues_asc.cwiseMax(0.0);
        gap = std::max(0.0, evals.y() - evals.x());
        s.pca_v1_W = summary.tangent_v1;
        s.pca_v2_W = summary.tangent_v2;
    } else {
        if (!normal.allFinite() || normal.norm() < 1e-9) {
            const auto fallback = agg.eigen_geometry(3);
            normal = fallback.valid ? fallback.normal : Eigen::Vector3d::UnitZ();
        }
    }
    if (!normal.allFinite() || normal.norm() < 1e-9) normal = Eigen::Vector3d::UnitZ();
    normal.normalize();
    s.center_W = center;
    s.normal_W = normal;
    s.offset_W = -normal.dot(center);
    s.eigenvalues_asc = evals;
    s.spectral_gap = gap;
    s.eigen_valid = eigen_valid;
    if (had_basis) {
        update_tangent_frame_parallel_transport(s, old_normal, support_points_W, cfg);
    } else {
        build_tangent_frame_first(s, support_points_W, cfg);
    }
    compute_sigma_pi(s, cfg);
    recompute_occupied_voxels(s, support_points_W, cfg.voxel_size_m);
}

void index_add_surface(RuntimeMapState &st, const RuntimeSurface &s) {
    update_index_entries(st, s);
}

void index_remove_surface(RuntimeMapState &st, const RuntimeSurface &s) {
    erase_surface_from_index(st, s);
}

void index_update_surface(RuntimeMapState &st, RuntimeSurface &s,
                          const std::vector<Eigen::Vector3d> &support_points_W, double voxel_size_m) {
    erase_surface_from_index(st, s);
    recompute_occupied_voxels(s, support_points_W, voxel_size_m);
    update_index_entries(st, s);
}

void index_rebuild_all(RuntimeMapState &st, double voxel_size_m) {
    st.center_index.clear();
    st.occupied_index.clear();
    for (auto &[sid, s] : st.surfaces) {
        const double vs = std::max(1e-3, voxel_size_m);
        s.center_voxel = voxel_key_of(s.center_W, vs);
        if (std::find_if(s.occupied_voxels.begin(), s.occupied_voxels.end(),
                         [&](const auto &k) { return k == s.center_voxel; }) == s.occupied_voxels.end()) {
            s.occupied_voxels.push_back(s.center_voxel);
            std::sort(s.occupied_voxels.begin(), s.occupied_voxels.end(), VoxelKeyLess{});
            if (s.occupied_voxels.size() > kMaxOccupiedVoxels) {
                s.occupied_voxels.erase(s.occupied_voxels.begin());
            }
        }
        update_index_entries(st, s);
    }
}

void remove_surface_locked(RuntimeMapState &st, uint64_t surface_id) {
    const auto it = st.surfaces.find(surface_id);
    if (it == st.surfaces.end()) return;
    erase_surface_from_index(st, it->second);
    st.surfaces.erase(it);
}

void append_keyframe_points(RuntimeSurface &s, uint64_t keyframe_id, const Eigen::Isometry3d &T_W_new,
                            const std::vector<Eigen::Vector3d> &points_I, const RuntimeMapState &st) {
    // 10 标量簇已精确累加全部支持点，原始支持点仅作支撑域重建与重分桶采样，上限 64 点控制户外大点云耗时。
    constexpr size_t kMaxFoldedSupportPoints = 64;
    const auto cap_support_points = [](std::vector<Eigen::Vector3d> &pts) {
        if (pts.size() <= kMaxFoldedSupportPoints) return;
        std::vector<Eigen::Vector3d> sampled;
        sampled.reserve(kMaxFoldedSupportPoints);
        const size_t total = pts.size();
        for (size_t i = 0; i < kMaxFoldedSupportPoints; ++i) {
            sampled.push_back(pts[(i * total) / kMaxFoldedSupportPoints]);
        }
        pts.swap(sampled);
    };
    auto kf_it = s.kf_clusters_I.find(keyframe_id);
    if (kf_it != s.kf_clusters_I.end()) {
        auto &pts = s.kf_points_I[keyframe_id];
        for (const Eigen::Vector3d &p : points_I) {
            kf_it->second.add_point(p, 1.0);
            pts.push_back(p);
        }
        cap_support_points(pts);
        return;
    }
    auto &new_cluster = s.kf_clusters_I[keyframe_id];
    auto &new_points = s.kf_points_I[keyframe_id];
    while (s.kf_clusters_I.size() > kMaxKeyframeClusters) {
        auto oldest = s.kf_clusters_I.begin();
        if (oldest->first == keyframe_id) break;
        // 仅折叠已淘汰出回放窗的旧关键帧；窗内关键帧保留原始归属，保证后端修订可精确重放。
        if (oldest->first >= st.earliest_replayable_kf_id) break;
        const uint64_t old_kf = oldest->first;
        const auto pose_it = st.keyframe_poses.find(old_kf);
        if (pose_it == st.keyframe_poses.end()) break;
        const Eigen::Isometry3d T_rel = T_W_new.inverse() * pose_it->second;
        new_cluster.merge(oldest->second.transformed(T_rel));
        const auto pts_it = s.kf_points_I.find(old_kf);
        if (pts_it != s.kf_points_I.end()) {
            for (const Eigen::Vector3d &p : pts_it->second) new_points.push_back(T_rel * p);
            s.kf_points_I.erase(pts_it);
        }
        s.kf_clusters_I.erase(oldest);
    }
    for (const Eigen::Vector3d &p : points_I) {
        new_cluster.add_point(p, 1.0);
        new_points.push_back(p);
    }
    cap_support_points(new_points);
}

uint64_t reference_image_key(const std::shared_ptr<const ReferenceImage> &image) noexcept {
    if (!image) return 0;
    if (image->evidence.keyframe_id != 0) return image->evidence.keyframe_id;
    if (image->source_stamp_ns != 0) return image->source_stamp_ns;
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(image.get()));
}

std::shared_ptr<SurfaceTexelPatch> create_default_patch(RuntimeSurface &s, RuntimeMapState &st,
                                                        const UnifiedFrontendMapConfig &cfg,
                                                        uint64_t requested_patch_id) {
    const SurfaceTangentFrame &tf = s.tangent_frame;
    const Eigen::Vector2d center_uv = point_tangent_uv(tf, s.center_W);
    const double span = std::max(0.0, tf.span_radius_m);
    const double raw_grid = std::ceil(2.0 * span / 0.08);
    const int hi = std::max(8, std::min(cfg.max_texel_grid, 16));
    const int lo = std::min(std::max(8, cfg.min_texel_grid), hi);
    const int grid = std::clamp(static_cast<int>(raw_grid), lo, hi);
    const double res = std::max(0.01, 2.0 * std::max(span, 0.10) / static_cast<double>(grid));
    // 删除无界 used_patch_ids 集合，改用严格单调全局计数器：新补丁号取 max(next, requested)，
    // 既保证全局唯一不回退，也让请求了显式 patch_id 的首批纹素在后续样本中可按同号命中。
    // 保留首个默认补丁。其余按最后观测帧淘汰，平局时淘汰最早创建的补丁。
    if (s.patches.size() >= kMaxPatchesPerSurface) {
        const auto oldest = std::min_element(s.patches.begin() + 1, s.patches.end(),
            [](const auto &a, const auto &b) {
                return a->last_observed_keyframe_id < b->last_observed_keyframe_id;
            });
        s.patch_eviction_watermark = std::max(s.patch_eviction_watermark, (*oldest)->last_observed_keyframe_id);
        s.patches.erase(oldest);
    }
    const uint64_t patch_id = std::max(st.next_patch_id, requested_patch_id);
    st.next_patch_id = std::max(st.next_patch_id + 1, requested_patch_id + 1);
    auto patch = std::make_shared<SurfaceTexelPatch>();
    patch->patch_id = patch_id;
    patch->surface_id = s.surface_id;
    patch->local_uv_center_m = center_uv;
    patch->resolution_uv_m = Eigen::Vector2d(res, res);
    patch->grid_u = grid;
    patch->grid_v = grid;
    patch->texels.assign(static_cast<size_t>(grid) * static_cast<size_t>(grid),
                         SurfaceTexelPatch::Texel{});
    s.patches.push_back(patch);
    return patch;
}

SurfaceTexelPatch *mutable_patch(RuntimeSurface &s, size_t patch_index, PatchWorkSet &work) {
    if (patch_index >= s.patches.size()) return nullptr;
    const std::shared_ptr<const SurfaceTexelPatch> old = s.patches[patch_index];
    if (!old) return nullptr;
    auto it = work.patches.find(old->patch_id);
    if (it != work.patches.end() && it->second.get() == old.get()) return it->second.get();
    auto copy = std::make_shared<SurfaceTexelPatch>(*old);
    work.patches[old->patch_id] = copy;
    s.patches[patch_index] = copy;
    return copy.get();
}

void recompute_texel_stat(SurfaceTexelPatch::Texel &texel) {
    double precision = 0.0;
    double weighted = 0.0;
    for (const TexelObservation &view : texel.views) {
        if (!std::isfinite(view.intensity) || !std::isfinite(view.variance) ||
            view.variance <= 1e-12) {
            continue;
        }
        const double w = 1.0 / view.variance;
        precision += w;
        weighted += w * view.intensity;
    }
    texel.history_precision = precision;
    texel.mean = precision > 0.0 ? weighted / precision : 0.0;
}

void add_reference_to_pool(RuntimeMapState &st, const std::shared_ptr<const ReferenceImage> &image,
                           const UnifiedFrontendMapConfig &cfg, PatchWorkSet &work) {
    (void)cfg;
    if (!image) return;
    for (const auto &existing : st.reference_pool) {
        if (existing == image) return;
    }
    st.reference_pool.push_back(image);
    while (st.reference_pool.size() > kMaxReferenceImages) {
        const std::shared_ptr<const ReferenceImage> evicted = st.reference_pool.front();
        st.reference_pool.pop_front();
        // 逐出最旧参考图像：仅清理引用它的表面纹素视图并重算统计；仅对受影响 patch 做写时复制。
        std::vector<uint64_t> affected_sids;
        const auto ref_it = st.image_surface_refs.find(evicted.get());
        if (ref_it != st.image_surface_refs.end()) {
            affected_sids.assign(ref_it->second.begin(), ref_it->second.end());
            st.image_surface_refs.erase(ref_it);
        }
        for (uint64_t sid : affected_sids) {
            const auto sit = st.surfaces.find(sid);
            if (sit == st.surfaces.end()) continue;
            RuntimeSurface &s = sit->second;
            for (size_t pi = 0; pi < s.patches.size(); ++pi) {
                const std::shared_ptr<const SurfaceTexelPatch> &patch = s.patches[pi];
                if (!patch) continue;
                // 逐出参考图只拷贝真正引用它的补丁，默认补丁与旧视图可继续共享。
                const auto uses_image = [&](const auto &texel) {
                    return std::any_of(texel.views.begin(), texel.views.end(),
                                       [&](const auto &v) { return v.source == evicted; });
                };
                if (std::none_of(patch->texels.begin(), patch->texels.end(), uses_image)) continue;
                SurfaceTexelPatch *mp = mutable_patch(s, pi, work);
                if (!mp) continue;
                for (auto &texel : mp->texels) {
                    auto &views = texel.views;
                    const size_t before = views.size();
                    views.erase(std::remove_if(views.begin(), views.end(),
                                               [&](const TexelObservation &v) {
                                                   return v.source == evicted;
                                               }),
                                views.end());
                    if (views.size() != before) recompute_texel_stat(texel);
                }
            }
        }
    }
}

void insert_texel_view(SurfaceTexelPatch::Texel &texel, const TexelObservation &obs, uint64_t source_key) {
    if (!obs.source || !std::isfinite(obs.intensity) || !std::isfinite(obs.variance) ||
        obs.variance <= 1e-12) {
        return;
    }
    for (size_t i = 0; i < texel.views.size(); ++i) {
        if (reference_image_key(texel.views[i].source) == source_key) {
            texel.views.erase(texel.views.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }
    texel.views.push_back(obs);
    if (texel.views.size() > kMaxTexelViews) {
        texel.views.erase(texel.views.begin(),
                          texel.views.begin() +
                              static_cast<ptrdiff_t>(texel.views.size() - kMaxTexelViews));
    }
    recompute_texel_stat(texel);
}

SurfacePrimitiveView make_surface_primitive_view(const RuntimeSurface &s) {
    SurfacePrimitiveView view;
    view.surface_id = s.surface_id;
    view.source_group_id = s.source_group_id;
    view.occupied_voxels = s.occupied_voxels;
    view.anchor_keyframe_id = s.anchor_keyframe_id;
    view.version = s.version;
    view.state = s.state;
    view.is_converged = s.is_converged;
    view.static_prior = s.static_prior;
    view.occupancy_log_odds = s.occupancy_log_odds;
    view.tracking_variance_scale = s.tracking_variance_scale;
    view.point_count = s.point_count;
    view.capture_count = s.capture_count;
    view.independent_passes = s.independent_passes;
    view.independent_view_count = static_cast<uint32_t>(s.free_views.size());
    view.consistent_motion_frames = s.consistent_motion_frames;
    view.first_hit_ns = s.first_hit_ns;
    view.last_hit_ns = s.last_hit_ns;
    view.center_W = s.center_W;
    view.normal_W = s.normal_W;
    view.offset_W = s.offset_W;
    view.eigenvalues_asc = s.eigenvalues_asc;
    view.spectral_gap = s.spectral_gap;
    view.sigma_pi = s.sigma_pi;
    view.sigma_6d = s.sigma_6d;
    view.tangent_frame = s.tangent_frame;
    view.texels = s.patches;
    return view;
}

void rebuild_published_view(RuntimeMapState &st, const UnifiedFrontendMapConfig &cfg,
                            const unified_map::SnapshotMetadata &meta) {
    auto view = std::make_shared<FrozenFrontendMapView>();
    view->meta = meta;
    view->config = cfg;
    view->bootstrap_allowed = st.bootstrap_allowed;
    view->last_tracking_id = st.last_tracking_id;
    view->last_tracking_stamp_ns = st.last_tracking_stamp_ns;
    view->last_tracking_T_W_I = st.last_tracking_T_W_I;
    std::vector<const RuntimeSurface *> tracking;
    std::vector<const RuntimeSurface *> pending;
    tracking.reserve(st.surfaces.size());
    pending.reserve(st.surfaces.size());
    for (const auto &[sid, s] : st.surfaces) {
        if (s.state == unified_map::LifecycleState::Active ||
            s.state == unified_map::LifecycleState::Verified) {
            tracking.push_back(&s);
        } else {
            pending.push_back(&s);
        }
    }
    std::sort(tracking.begin(), tracking.end(), [](const RuntimeSurface *a, const RuntimeSurface *b) {
        const int ra = (a->state == unified_map::LifecycleState::Verified) ? 0 : 1;
        const int rb = (b->state == unified_map::LifecycleState::Verified) ? 0 : 1;
        if (ra != rb) return ra < rb;
        return a->surface_id < b->surface_id;
    });
    std::sort(pending.begin(), pending.end(), [](const RuntimeSurface *a, const RuntimeSurface *b) {
        return a->surface_id < b->surface_id;
    });
    view->tracking_surfaces.reserve(tracking.size());
    view->pending_surfaces.reserve(pending.size());
    view->id_to_index.reserve(tracking.size() * 2 + 16);
    view->voxel_to_indices.reserve(tracking.size() * 3 + 16);
    view->pending_voxel_to_indices.reserve(pending.size() * 3 + 16);
    for (const RuntimeSurface *s : tracking) view->tracking_surfaces.push_back(make_surface_primitive_view(*s));
    for (const RuntimeSurface *s : pending) view->pending_surfaces.push_back(make_surface_primitive_view(*s));
    for (size_t i = 0; i < view->tracking_surfaces.size(); ++i) {
        const SurfacePrimitiveView &s = view->tracking_surfaces[i];
        view->id_to_index[s.surface_id] = i;
        for (const unified_map::VoxelKey &key : s.occupied_voxels) {
            auto &indices = view->voxel_to_indices[key];
            if (indices.empty() || indices.back() != i) indices.push_back(i);
        }
    }
    // 待复核/待确认面按占据体素（空则中心体素）建索引，供估计器射线生成快速定位 Disputed 面。
    for (size_t i = 0; i < view->pending_surfaces.size(); ++i) {
        const SurfacePrimitiveView &s = view->pending_surfaces[i];
        if (s.occupied_voxels.empty()) {
            auto &indices = view->pending_voxel_to_indices[voxel_key_of(s.center_W, cfg.voxel_size_m)];
            if (indices.empty() || indices.back() != i) indices.push_back(i);
            continue;
        }
        for (const unified_map::VoxelKey &key : s.occupied_voxels) {
            auto &indices = view->pending_voxel_to_indices[key];
            if (indices.empty() || indices.back() != i) indices.push_back(i);
        }
    }
    st.published_view = view;
}

void prune_surfaces_if_needed(RuntimeMapState &st, const UnifiedFrontendMapConfig &cfg,
                              const Eigen::Vector3d &robot_W, int64_t now_ns) {
    using State = unified_map::LifecycleState;
    if (cfg.max_active_surfaces == 0 || st.surfaces.size() <= cfg.max_active_surfaces) return;
    const size_t target = std::max<size_t>(1, (cfg.max_active_surfaces * 3) / 4);
    const double r2 = cfg.local_window_radius_m > 0.0
                          ? (cfg.local_window_radius_m * cfg.local_window_radius_m) : -1.0;
    const int64_t fresh_horizon_ns = std::max<int64_t>(2'000'000'000LL, 3 * cfg.verify_span_ns);
    const auto last_ts = [](const RuntimeSurface &s) { return std::max(s.last_hit_stamp_ns, s.last_hit_ns); };
    const auto is_fresh = [&](const RuntimeSurface &s) {
        const int64_t ts = last_ts(s);
        return now_ns > 0 && ts > 0 && now_ns >= ts && (now_ns - ts) <= fresh_horizon_ns;
    };

    // 1. 先移除局部滑窗外的非 Verified 表面；2. 再按距当前机位由远及近逐出滑窗外非新鲜 Verified。
    if (r2 > 0.0) {
        std::vector<uint64_t> out_non_verified;
        for (const auto &[sid, s] : st.surfaces) {
            if (s.state != State::Verified && (s.center_W - robot_W).squaredNorm() > r2) out_non_verified.push_back(sid);
        }
        for (uint64_t sid : out_non_verified) {
            if (st.surfaces.size() <= target) break;
            remove_surface_locked(st, sid);
        }
    }
    if (st.surfaces.size() > target && r2 > 0.0) {
        struct OutVerifiedEntry { double dist2 = 0.0; int64_t ts = 0; uint64_t sid = 0; };
        std::vector<OutVerifiedEntry> out_verified;
        for (const auto &[sid, s] : st.surfaces) {
            if (s.state != State::Verified || is_fresh(s)) continue;
            const double d2 = (s.center_W - robot_W).squaredNorm();
            if (d2 > r2) out_verified.push_back({d2, last_ts(s), sid});
        }
        std::sort(out_verified.begin(), out_verified.end(), [](const auto &a, const auto &b) {
            return a.dist2 != b.dist2 ? a.dist2 > b.dist2 : (a.ts != b.ts ? a.ts < b.ts : a.sid < b.sid);
        });
        for (const auto &entry : out_verified) {
            if (st.surfaces.size() <= target) break;
            remove_surface_locked(st, entry.sid);
        }
    }

    const auto remove_stale_or_oldest = [&](int mode, bool stale_only, size_t goal) {
        // mode: 0=Candidate/Archived/Disputed, 1=Active, 2=Verified, 3=Candidate/Archived, 4=非Verified, 5=全部
        if (st.surfaces.size() <= goal) return;
        struct OrderKey { int64_t ts = 0; uint64_t anchor_kf = 0; uint64_t sid = 0; };
        std::vector<OrderKey> order;
        for (const auto &[sid, s] : st.surfaces) {
            if (stale_only && is_fresh(s)) continue;
            const bool match =
                (mode == 0) ? (s.state == State::Candidate || s.state == State::Archived || s.state == State::Disputed) :
                (mode == 1) ? (s.state == State::Active) :
                (mode == 2) ? (s.state == State::Verified) :
                (mode == 3) ? (s.state == State::Candidate || s.state == State::Archived) :
                (mode == 4) ? (s.state != State::Verified) : true;
            if (match) order.push_back({last_ts(s), s.anchor_keyframe_id, sid});
        }
        std::sort(order.begin(), order.end(), [](const auto &a, const auto &b) {
            return a.ts != b.ts ? a.ts < b.ts : (a.anchor_kf != b.anchor_kf ? a.anchor_kf < b.anchor_kf : a.sid < b.sid);
        });
        for (const auto &entry : order) {
            if (st.surfaces.size() <= goal) break;
            remove_surface_locked(st, entry.sid);
        }
    };

    // 3..5 严格保护新鲜前沿（<=2s，仅对窗内/全部陈旧面跳过）：优先清理陈旧 Candidate/Archived/Disputed，再陈旧 Active，最后陈旧 Verified。
    // 注意：步骤 1 在新鲜性判断之前就移除窗外非 Verified 面，故 2s 保护只对窗内面与窗外 Verified 生效。
    remove_stale_or_oldest(0, true, target);
    remove_stale_or_oldest(1, true, target);
    remove_stale_or_oldest(2, true, target);
    // 6. 仅当全部陈旧表面清完仍超硬上限时，执行兜底强剪（先 Candidate/Archived，再非 Verified，最后全部最旧）。
    if (st.surfaces.size() > cfg.max_active_surfaces) remove_stale_or_oldest(3, false, cfg.max_active_surfaces);
    if (st.surfaces.size() > cfg.max_active_surfaces) remove_stale_or_oldest(4, false, cfg.max_active_surfaces);
    if (st.surfaces.size() > cfg.max_active_surfaces) remove_stale_or_oldest(5, false, cfg.max_active_surfaces);
}

void prune_keyframe_poses(RuntimeMapState &st) {
    if (st.keyframe_poses.size() <= kMaxRecentKeyframes) return;
    // 每 64 次提交才全量扫描一次历史关键帧引用，避免 8000 面高频提交成为热路径瓶颈。
    if (++st.commits_since_kf_prune < 64) return;
    st.commits_since_kf_prune = 0;
    std::unordered_set<uint64_t> referenced;
    referenced.reserve(st.keyframe_poses.size() * 2 + 16);
    for (const auto &[sid, s] : st.surfaces) {
        for (const auto &[kf_id, cluster] : s.kf_clusters_I) {
            (void)cluster;
            referenced.insert(kf_id);
        }
    }
    std::vector<uint64_t> recent;
    recent.reserve(kMaxRecentKeyframes);
    for (auto it = st.keyframe_poses.rbegin();
         it != st.keyframe_poses.rend() && recent.size() < kMaxRecentKeyframes; ++it) {
        recent.push_back(it->first);
    }
    const std::unordered_set<uint64_t> recent_set(recent.begin(), recent.end());
    for (auto it = st.keyframe_poses.begin(); it != st.keyframe_poses.end();) {
        if (recent_set.count(it->first) == 0 && referenced.count(it->first) == 0) {
            it = st.keyframe_poses.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace detail

UnifiedFrontendMap::UnifiedFrontendMap(UnifiedFrontendMapConfig config)
    : config_(std::move(config)), runtime_(std::make_shared<detail::RuntimeState>()) {
    unified_map::UnifiedMapConfig core_cfg;
    core_cfg.voxel_size_m = config_.voxel_size_m;
    core_cfg.max_plane_thickness_m = config_.max_plane_thickness_m;
    core_cfg.min_spectral_gap = config_.min_spectral_gap;
    core_cfg.active_min_hits = config_.active_min_hits;
    core_cfg.verify_min_hits = config_.verify_min_hits;
    core_cfg.verify_span_ns = config_.verify_span_ns;
    core_cfg.active_cov_inflation = config_.active_cov_inflation;
    core_cfg.occlusion_margin_m = config_.occlusion_margin_m;
    core_cfg.min_pass_cos = config_.min_pass_cos;
    core_cfg.min_clear_range_m = config_.min_clear_range_m;
    core_cfg.dispute_passes = config_.dispute_passes;
    core_cfg.archive_passes = config_.archive_passes;
    core_cfg.max_surfaces = config_.max_active_surfaces;
    core_cfg.retain_radius_m = config_.local_window_radius_m;
    // 核心仅作轻量元数据/快照/水位镜像，不复制大量原始点云；关键帧簇归属由运行时账本保持。
    core_cfg.store_raw_points = false;
    reversible_core_ = std::make_unique<unified_map::UnifiedReversibleMap>(core_cfg);
    std::lock_guard<std::mutex> lock(runtime_->mutex);
    const auto initial_meta = reversible_core_->current_metadata();
    runtime_->snapshot_history.push_back(initial_meta);
    runtime_->T_map_odom = Eigen::Isometry3d::Identity();
    runtime_->earliest_replayable_kf_id = 0;
    runtime_->bootstrap_allowed = true;
    detail::rebuild_published_view(*runtime_, config_, initial_meta);
}

FrozenFrontendMapView UnifiedFrontendMap::acquire_read_view() const {
    std::lock_guard<std::mutex> lock(runtime_->mutex);
    if (runtime_->published_view) return *runtime_->published_view;
    FrozenFrontendMapView view;
    view.meta = reversible_core_->current_metadata();
    view.config = config_;
    view.bootstrap_allowed = runtime_->bootstrap_allowed;
    return view;
}

unified_map::SnapshotMetadata UnifiedFrontendMap::current_metadata() const {
    std::lock_guard<std::mutex> lock(runtime_->mutex);
    return reversible_core_->current_metadata();
}

unified_map::UnifiedReversibleMap::LifecycleSummary UnifiedFrontendMap::lifecycle_summary() const {
    std::lock_guard<std::mutex> lock(runtime_->mutex);
    unified_map::UnifiedReversibleMap::LifecycleSummary out;
    out.keyframes = runtime_->keyframe_poses.size();
    for (const auto &[sid, s] : runtime_->surfaces) {
        (void)sid;
        switch (s.state) {
        case unified_map::LifecycleState::Candidate:
            ++out.candidate;
            break;
        case unified_map::LifecycleState::Active:
            ++out.active;
            break;
        case unified_map::LifecycleState::Verified:
            ++out.verified;
            break;
        case unified_map::LifecycleState::Disputed:
            ++out.disputed;
            break;
        case unified_map::LifecycleState::Archived:
            ++out.archived;
            break;
        }
    }
    return out;
}

} // namespace embodied_navigation::live_frontend
