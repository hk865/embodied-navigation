#include "embodied_navigation/unified_map_core/multisensor_reprojector.hpp"

#include "embodied_navigation/unified_map_core/ray_traversal.hpp"
#include "prediction_geometry.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace embodied_navigation::unified_map {
namespace {

using namespace prediction_geometry;

// 在平面切空间按两条主轴方差均值构造等效圆盘，避免把平面外推到无支撑区域。
bool in_tangent_support(const AllowedSurface &surface, const Vec3 &point_W) {
    const Vec3 delta = point_W - surface.estimate.center_W;
    const Vec3 tangential = delta - delta.dot(surface.normal) * surface.normal;
    return tangential.squaredNorm() <= surface.support_radius_m * surface.support_radius_m;
}

// 容差只吸收分段边界舍入，量程与遮挡阈值保持严格的物理定义。
bool intersect_surface_in_segment(const AllowedSurface &surface, const Vec3 &origin,
                                  const Vec3 &ray_dir, double seg_enter, double seg_exit,
                                  double max_range_m, const MultisensorReprojectionConfig &config,
                                  double &t) {
    return intersect_ray_voxel_surface(
               surface.estimate, surface.normal, surface.estimate.voxel_key, origin, ray_dir,
               seg_enter, seg_exit, config.ledger_config.map_config.voxel_size_m,
               config.min_cos_inc, t) &&
           t >= config.min_hit_range_m && t <= max_range_m &&
           in_tangent_support(surface, origin + t * ray_dir);
}

// 单帧允许表面空间索引：同时支持 DDA 体素查询、同体素查表与独立粗格遮挡真值枚举。
struct SceneIndex {
    std::vector<AllowedSurface> surfaces;
    std::unordered_map<VoxelKey, std::vector<size_t>, VoxelKeyHash> by_voxel;
    std::unordered_map<uint64_t, size_t> by_surface_id;
};

// 从统一台账构建当前帧允许表面索引；显式退役叠层与过滤模式均与 Stage1 语义一致。
SceneIndex build_scene_index(const UnifiedSurfaceLedger &ledger,
                             const MultisensorReprojectionConfig &config) {
    SceneIndex scene;
    scene.surfaces = allowed_surfaces(ledger, config.filter_mode, config.support_envelope_sigma);
    for (size_t index = 0; index < scene.surfaces.size(); ++index) {
        const auto &surface = scene.surfaces[index].estimate;
        scene.by_voxel[surface.voxel_key].push_back(index);
        scene.by_surface_id[surface.surface_id] = index;
    }
    return scene;
}

// 激光和视觉共用首命中搜索，视觉排除目标面自身。同格多个槽位必须都求交再取最小值。
struct RayHit {
    const AllowedSurface *surface = nullptr;
    double t = 0.0;
};

RayHit find_nearest_surface_dda(const SceneIndex &scene, const Vec3 &origin, const Vec3 &ray_dir,
                                double max_range_m, const MultisensorReprojectionConfig &config,
                                uint64_t excluded_id = 0) {
    RayHit best;
    traverse_ray_voxels_dda(origin, ray_dir, config.min_hit_range_m, max_range_m,
                            config.ledger_config.map_config.voxel_size_m,
                            [&](const VoxelKey &key, double seg_enter, double seg_exit) {
        const auto found = scene.by_voxel.find(key);
        if (found == scene.by_voxel.end()) return true;
        for (size_t index : found->second) {
            const auto &surface = scene.surfaces[index];
            if (surface.estimate.surface_id == excluded_id) continue;
            double t = 0.0;
            if (intersect_surface_in_segment(surface, origin, ray_dir, seg_enter, seg_exit,
                                             max_range_m, config, t) &&
                (!best.surface || t < best.t)) {
                best = {&surface, t};
            }
        }
        return !best.surface;
    });
    return best;
}

// 合成遮挡真值索引：独立于 0.5 m 预测体素遍历，用 1.0 m 粗格 + 表面锚定体素/包络 AABB 重叠枚举。
struct OracleIndex {
    static constexpr double kCellSizeM = 1.0;
    std::unordered_map<VoxelKey, std::vector<size_t>, VoxelKeyHash> cells;
};

OracleIndex build_oracle_index(const SceneIndex &scene, double voxel_size_m) {
    OracleIndex index;
    for (size_t surface_index = 0; surface_index < scene.surfaces.size(); ++surface_index) {
        const auto &surface = scene.surfaces[surface_index];
        const VoxelKey &key = surface.estimate.voxel_key;
        const double margin = surface.support_radius_m + kRayVoxelBoundaryTolerance;
        const int64_t key_axis[3] = {key.x, key.y, key.z};
        int64_t low[3];
        int64_t high[3];
        for (int axis = 0; axis < 3; ++axis) {
            low[axis] = static_cast<int64_t>(std::floor(
                (static_cast<double>(key_axis[axis]) * voxel_size_m - margin) / OracleIndex::kCellSizeM));
            high[axis] = static_cast<int64_t>(std::floor(
                (static_cast<double>(key_axis[axis] + 1) * voxel_size_m + margin) /
                OracleIndex::kCellSizeM));
        }
        for (int64_t cx = low[0]; cx <= high[0]; ++cx) {
            for (int64_t cy = low[1]; cy <= high[1]; ++cy) {
                for (int64_t cz = low[2]; cz <= high[2]; ++cz) {
                    index.cells[VoxelKey{cx, cy, cz}].push_back(surface_index);
                }
            }
        }
    }
    return index;
}

// 合成遮挡真值：用粗格枚举独立复算目标表面是否被距离差严格大于 δ_occ 的允许异面表面遮挡。
bool oracle_occluded(const OracleIndex &oracle, const SceneIndex &scene, uint64_t target_surface_id,
                     const Vec3 &origin, const Vec3 &ray_dir, double t_ref,
                     const MultisensorReprojectionConfig &config) {
    const double limit = t_ref - config.occlusion_margin_m;
    if (!(limit > config.min_hit_range_m)) return false;
    bool occluded = false;
    traverse_ray_voxels_dda(
        origin, ray_dir, config.min_hit_range_m, limit, OracleIndex::kCellSizeM,
        [&](const VoxelKey &key, double, double) {
            const auto found = oracle.cells.find(key);
            if (found == oracle.cells.end()) return true;
            for (size_t index : found->second) {
                const auto &surface = scene.surfaces[index];
                if (surface.estimate.surface_id == target_surface_id) continue;
                // 真值枚举只按全局 [min_range, limit] 与支撑包络/锚定体素校验，不复用预测体素的 DDA 分段。
                double t = 0.0;
                if (intersect_surface_in_segment(surface, origin, ray_dir, config.min_hit_range_m,
                                                 limit, limit, config, t) && t < limit) {
                    occluded = true;
                    return false;
                }
            }
            return true;
        });
    return occluded;
}

} // 命名空间

ObservedNormalField::ObservedNormalField(const ObservationFrameRecord &frame,
                                         const Eigen::Isometry3d &T_W_I_eval,
                                         NormalFieldConfig config) {
    const size_t count = frame.lidar_points.size();
    valid_.assign(count, 0);
    normals_.assign(count, Vec3::UnitZ());
    const double radius = config.neighborhood_radius_m;
    if (!T_W_I_eval.matrix().allFinite() || count == 0 || !(radius > 0.0) ||
        !std::isfinite(radius) || config.max_neighbors < config.min_neighbors) {
        return;
    }
    const double inv_cell = 1.0 / radius;
    std::vector<Vec3> world(count);
    std::vector<size_t> order;
    order.reserve(count);
    std::unordered_map<VoxelKey, std::vector<uint32_t>, VoxelKeyHash> grid;
    grid.reserve(count / 2 + 1);
    for (size_t i = 0; i < count; ++i) {
        const auto &observation = frame.lidar_points[i];
        if (!observation.is_static || !observation.point_I.allFinite()) continue;
        const Vec3 point_W = T_W_I_eval * observation.point_I;
        if (!point_W.allFinite()) continue;
        world[i] = point_W;
        const VoxelKey key{static_cast<int64_t>(std::floor(point_W.x() * inv_cell)),
                           static_cast<int64_t>(std::floor(point_W.y() * inv_cell)),
                           static_cast<int64_t>(std::floor(point_W.z() * inv_cell))};
        grid[key].push_back(static_cast<uint32_t>(i));
        order.push_back(i);
    }
    std::vector<Vec3> neighbors;
    neighbors.reserve(config.max_neighbors);
    const double radius_sq = radius * radius;
    for (size_t i : order) {
        const Vec3 &center = world[i];
        const int64_t cell[3] = {static_cast<int64_t>(std::floor(center.x() * inv_cell)),
                                 static_cast<int64_t>(std::floor(center.y() * inv_cell)),
                                 static_cast<int64_t>(std::floor(center.z() * inv_cell))};
        neighbors.clear();
        bool full = false;
        for (int64_t dx = -1; dx <= 1 && !full; ++dx) {
            for (int64_t dy = -1; dy <= 1 && !full; ++dy) {
                for (int64_t dz = -1; dz <= 1 && !full; ++dz) {
                    const auto found = grid.find(VoxelKey{cell[0] + dx, cell[1] + dy, cell[2] + dz});
                    if (found == grid.end()) continue;
                    for (uint32_t j : found->second) {
                        if ((world[j] - center).squaredNorm() > radius_sq) continue;
                        neighbors.push_back(world[j]);
                        if (neighbors.size() >= config.max_neighbors) {
                            full = true;
                            break;
                        }
                    }
                }
            }
        }
        if (neighbors.size() < config.min_neighbors) continue;
        Vec3 mean = Vec3::Zero();
        for (const Vec3 &point : neighbors) mean += point;
        mean /= static_cast<double>(neighbors.size());
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (const Vec3 &point : neighbors) {
            const Vec3 delta = point - mean;
            covariance.noalias() += delta * delta.transpose();
        }
        covariance /= static_cast<double>(neighbors.size());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
        solver.computeDirect(covariance);
        if (solver.info() != Eigen::Success) continue;
        const Eigen::Vector3d eigenvalues = solver.eigenvalues();
        if (!(eigenvalues(1) > config.min_tangent_variance_m2)) continue;
        if (eigenvalues(0) > config.max_planarity_ratio * eigenvalues(1)) continue;
        Vec3 normal = solver.eigenvectors().col(0);
        const double norm = normal.norm();
        if (!(norm > 1e-9) || !normal.allFinite()) continue;
        normals_[i] = normal / norm;
        valid_[i] = 1;
        ++valid_count_;
    }
}

bool ObservedNormalField::estimate(size_t point_index, Vec3 &out_normal) const noexcept {
    if (point_index >= valid_.size() || valid_[point_index] == 0) return false;
    out_normal = normals_[point_index];
    return true;
}

MultisensorFramePredictor::MultisensorFramePredictor(MultisensorReprojectionConfig config)
    : config_(std::move(config)) {}

MultisensorFramePrediction MultisensorFramePredictor::predict(
    const UnifiedSurfaceLedger &ledger, const ObservationFrameRecord &frame,
    const Eigen::Isometry3d &T_W_I_eval, const Eigen::Isometry3d &T_C_W_eval,
    const std::optional<Eigen::Vector3d> &origin_I) const {
    MultisensorFramePrediction prediction;
    const double voxel_size_m = config_.ledger_config.map_config.voxel_size_m;
    const SceneIndex scene = build_scene_index(ledger, config_);
    const ObservedNormalField normals(frame, T_W_I_eval, config_.normal_config);
    const Vec3 origin = T_W_I_eval * (origin_I ? *origin_I : lidar_origin_I(frame).value_or(Vec3::Zero()));
    const size_t stride = std::max<size_t>(1, config_.lidar_holdout_stride);
    prediction.lidar_probes.reserve(frame.lidar_points.size() / stride + 1);
    for (size_t point_index = 0; point_index < frame.lidar_points.size(); point_index += stride) {
        const auto &observation = frame.lidar_points[point_index];
        if (!observation.is_static) continue;
        LidarProbePrediction probe;
        const Vec3 point_W = T_W_I_eval * observation.point_I;
        const Vec3 delta = point_W - origin;
        const double observed_range = delta.norm();
        if (!point_W.allFinite() || !std::isfinite(observed_range) || !(observed_range > 1e-9)) {
            prediction.lidar_probes.push_back(probe);
            continue;
        }
        const Vec3 ray_dir = delta / observed_range;
        const uint8_t slot = surface_slot_or_default(observation.surface_id);
        const uint64_t observed_surface_id =
            encode_surface_id_or_zero(point_W, voxel_size_m, slot);
        probe.observed_surface_id = observed_surface_id;
        probe.observed_range_m = observed_range;
        if (observed_surface_id == 0 || !(observed_range >= config_.min_hit_range_m)) {
            prediction.lidar_probes.push_back(probe);
            continue;
        }
        RayHit hit;
        if (config_.match_mode == ReprojectionMatchMode::SameVoxelNearest) {
            const auto found = scene.by_surface_id.find(observed_surface_id);
            if (found != scene.by_surface_id.end()) {
                const auto &surface = scene.surfaces[found->second];
                if (intersect_surface_in_segment(surface, origin, ray_dir, config_.min_hit_range_m,
                                                 config_.max_predict_range_m,
                                                 config_.max_predict_range_m, config_, hit.t)) {
                    hit.surface = &surface;
                }
            }
        } else {
            hit = find_nearest_surface_dda(scene, origin, ray_dir, config_.max_predict_range_m, config_);
        }
        if (hit.surface) {
            const auto &surface = *hit.surface;
            probe.predicted_surface_id = surface.estimate.surface_id;
            probe.predicted_range_m = hit.t;
            probe.residual_m = observed_range - hit.t;
            probe.cos_incidence = std::abs(ray_dir.dot(surface.normal));
            // 沿射线传播法向位置方差。历史前景与实测远回波冲突时也保留完整残差。
            probe.range_variance_m2 = config_.lidar_sigma_floor_m * config_.lidar_sigma_floor_m +
                                      surface.normal_variance / (probe.cos_incidence * probe.cos_incidence);
            probe.nis = probe.residual_m * probe.residual_m / probe.range_variance_m2;
            const bool occluded = probe.predicted_surface_id != observed_surface_id &&
                                  hit.t < observed_range - config_.occlusion_margin_m;
            probe.status = occluded ? LidarPredictionStatus::Occluded : LidarPredictionStatus::VisibleHit;
            Vec3 observed_normal;
            if (normals.estimate(point_index, observed_normal)) {
                probe.has_normal_residual = true;
                probe.normal_residual =
                    std::clamp(1.0 - std::abs(observed_normal.dot(surface.normal)), 0.0, 1.0);
            }
        }
        prediction.lidar_probes.push_back(probe);
    }
    if (camera_usable_for_frame(frame, config_.max_visual_probes_per_frame, T_C_W_eval)) {
        const std::vector<VisualCandidate> candidates =
            select_visual_candidates(ledger, frame, T_C_W_eval, scene.surfaces, config_.max_visual_probes_per_frame);
        const OracleIndex oracle = build_oracle_index(scene, voxel_size_m);
        // T_C_W 把世界点变到相机系，光心在世界系的位置是 −Rᵀt。
        const Vec3 camera_origin = T_C_W_eval.inverse().translation();
        prediction.visual_probes.reserve(candidates.size());
        for (const auto &candidate : candidates) {
            const AllowedSurface &surface = scene.surfaces[candidate.surface_index];
            const VisualPatchObservation &reference = candidate.reference;
            VisualProbePrediction probe;
            probe.surface_id = surface.estimate.surface_id;
            probe.visual_point_id = reference.visual_point_id;
            Vec3 reference_point_W;
            if (!reference_surface_intersection(reference, surface, reference_point_W) ||
                !point_in_voxel(reference_point_W, surface.estimate.voxel_key, voxel_size_m) ||
                !in_tangent_support(surface, reference_point_W) ||
                !projects_into_frame(frame, T_C_W_eval * reference_point_W)) {
                prediction.visual_probes.push_back(probe);
                continue;
            }
            const Vec3 to_reference = reference_point_W - camera_origin;
            const double reference_distance = to_reference.norm();
            probe.reference_distance_m = reference_distance;
            if (!to_reference.allFinite() || !(reference_distance > config_.min_hit_range_m)) {
                prediction.visual_probes.push_back(probe);
                continue;
            }
            const Vec3 view_dir = to_reference / reference_distance;
            probe.truth_available = true;
            probe.truth_occluded =
                oracle_occluded(oracle, scene, surface.estimate.surface_id, camera_origin,
                                view_dir, reference_distance, config_);
            if (config_.match_mode == ReprojectionMatchMode::PredictiveOcclusionDDA) {
                const double limit = reference_distance - config_.occlusion_margin_m;
                const auto hit = find_nearest_surface_dda(scene, camera_origin, view_dir, limit,
                                                          config_, probe.surface_id);
                if (hit.surface && hit.t < limit) {
                    probe.status = VisualPredictionStatus::Occluded;
                    probe.occluder_distance_m = hit.t;
                    probe.occluder_surface_id = hit.surface->estimate.surface_id;
                    prediction.visual_probes.push_back(probe);
                    continue;
                }
            }
            const PatchSampleResult sample =
                sample_visual_patch(frame, surface, reference, T_C_W_eval, config_.visual_sigma_floor);
            if (sample.valid) {
                probe.status = VisualPredictionStatus::VisibleMatched;
                probe.sampled = true;
                probe.photometric_rmse = sample.photometric_rmse;
                probe.pixel_residual_sq_sum = sample.pixel_residual_sq_sum;
                probe.pixel_count = sample.pixel_count;
                probe.zncc = sample.zncc;
                probe.nis = sample.nis;
            } else {
                probe.status = VisualPredictionStatus::Unmatched;
            }
            prediction.visual_probes.push_back(probe);
        }
    }
    return prediction;
}
} // 命名空间 embodied_navigation::unified_map
