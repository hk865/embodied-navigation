#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/retractable_lag.hpp"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "test_surface_observation_test_support.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace embodied_navigation::unified_map;

namespace {

using umc_test::make_plane_frame;
using umc_test::require;
using umc_test::require_near;
using umc_test::require_throws;
using Vec = Eigen::Vector3d;

// 生成 16 个完全相同位置点（二阶协方差为零，无法确定唯一平面法向）。
std::vector<Vec> coincident_points(const Vec &center) {
    return std::vector<Vec>(16, center);
}

// 生成同一体素内 16 个严格共线点（仅沿 x 轴展开，第二特征值为零）。
std::vector<Vec> collinear_points(const Vec &center) {
    std::vector<Vec> points;
    points.reserve(16);
    for (int i = 0; i < 16; ++i) {
        points.emplace_back(center.x() - 0.15 + 0.02 * static_cast<double>(i), center.y(),
                            center.z());
    }
    return points;
}

// 生成同一体素内的二维平面点网格；thickness 非零时按棋盘交错沿 z 轴加厚。
std::vector<Vec> grid_points(const Vec &center, double spacing, int side, double thickness = 0.0) {
    std::vector<Vec> points;
    points.reserve(static_cast<size_t>(side) * static_cast<size_t>(side));
    const double half = 0.5 * spacing * static_cast<double>(side - 1);
    for (int iy = 0; iy < side; ++iy) {
        for (int ix = 0; ix < side; ++ix) {
            const double layer =
                thickness == 0.0 ? 0.0 : (((ix + iy) % 2 == 0) ? thickness : -thickness);
            points.emplace_back(center.x() - half + spacing * ix, center.y() - half + spacing * iy,
                                center.z() + layer);
        }
    }
    return points;
}

// 构造第二特征值约 9e-6 的近退化平面：几何本身通过 1e-6 退化门控，但低于默认 1e-4 谱间隙门限。
std::vector<Vec> narrow_band_plane_points(const Vec &center) {
    std::vector<Vec> points;
    points.reserve(16);
    for (int i = 0; i < 16; ++i) {
        points.emplace_back(center.x() - 0.15 + 0.01 * static_cast<double>(i),
                            center.y() + ((i % 2 == 0) ? 0.003 : -0.003), center.z());
    }
    return points;
}

// 构造第二特征值约 1.21e-4 但谱间隙约 8.1e-5 的点簇，用于单独验证谱间隙门限。
std::vector<Vec> marginal_gap_plane_points(const Vec &center) {
    std::vector<Vec> points;
    const std::array<double, 4> xs{-0.15, -0.05, 0.05, 0.15};
    for (double x : xs) {
        for (double y : {-0.011, 0.011}) {
            for (double z : {-0.0063, 0.0063}) {
                points.emplace_back(center.x() + x, center.y() + y, center.z() + z);
            }
        }
    }
    return points;
}

// 单帧入库辅助：默认通过位姿/外参/标定校验，仅携带给定点簇。
KeyframeObservationBatch single_cluster_batch(uint64_t keyframe_id, int64_t stamp_ns,
                                              uint64_t surface_id, const std::vector<Vec> &points) {
    KeyframeObservationBatch batch;
    batch.keyframe_id = keyframe_id;
    batch.stamp_ns = stamp_ns;
    batch.lidar_clusters.push_back({surface_id, points, 0.8});
    return batch;
}

// 构造与当前快照对齐的后端位姿修订提案。
BackendDeltaProposal aligned_delta(const SnapshotMetadata &meta) {
    BackendDeltaProposal delta;
    delta.base_snapshot_id = meta.snapshot_id;
    delta.reset_generation = meta.reset_generation;
    delta.base_observation_watermark = meta.observation_watermark;
    delta.correction_reference_keyframe_id = meta.correction_reference_keyframe_id;
    delta.calibration_revision = meta.calibration_revision;
    return delta;
}

// 用留出预测评测确认退化点簇不会让后续 16 个探针得到虚高匹配。
PredictionEvalMetrics evaluate_degenerate_probes(const std::vector<Vec> &points, const Vec &center) {
    PredictionEvalConfig config;
    config.warmup_frames = 2;
    config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
    config.ledger_config.map_config.active_min_hits = 1;
    config.ledger_config.map_config.verify_min_hits = 1;
    config.ledger_config.map_config.verify_span_ns = 0;
    const uint64_t surface_id = encode_surface_id_from_point(center, 0.5, 0);
    std::vector<ObservationFrameRecord> frames;
    frames.reserve(3);
    for (uint64_t kf = 1; kf <= 3; ++kf) {
        frames.push_back(make_plane_frame(kf, static_cast<int64_t>(kf - 1) * 100'000'000LL, points,
                                         surface_id));
    }
    return HeldOutPredictionEvaluator(config).evaluate_stream(frames);
}

// 验证 P1-N1：eigen_geometry 拒绝退化点簇，地图不晋升退化平面，预测探针不误匹配，并检查谱间隙与厚度门控。
void check_degenerate_geometry_and_spectral_gate() {
    const Vec center(0.25, 0.25, 0.25);
    const uint64_t surface_id = encode_surface_id_from_point(center, 0.5, 0);
    const std::array<std::pair<const char *, std::vector<Vec>>, 2> degenerate{
        std::make_pair("16 个重合点", coincident_points(center)),
        std::make_pair("16 个严格共线点", collinear_points(center)),
    };
    UnifiedMapConfig permissive;
    permissive.active_min_hits = 1;
    permissive.verify_min_hits = 1;
    permissive.verify_span_ns = 0;
    for (const auto &[label, points] : degenerate) {
        const std::string name(label);
        Cluster10d cluster;
        for (const auto &point : points) {
            cluster.add_point(point, 1.0);
        }
        require(!cluster.eigen_geometry().valid, name + " 未被 eigen_geometry 判为退化");
        UnifiedReversibleMap map(permissive);
        require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, points)),
                name + " 正常批次未被采纳入库");
        const auto surface = map.get_surface(surface_id);
        require(surface.has_value(), name + " 未建立表面档案");
        require(!surface->plane_valid, name + " 被错误标记为有效平面");
        require(surface->state == LifecycleState::Candidate, name + " 被误晋升为 Active/Verified");
        const auto summary = map.lifecycle_summary();
        require(summary.active == 0 && summary.verified == 0,
                name + " 使退化点簇进入活跃或已验证生命周期");
        const PredictionEvalMetrics metrics = evaluate_degenerate_probes(points, center);
        require(metrics.frames_evaluated == 1, name + " 留出评测帧计数错误");
        require(metrics.lidar_total_probes == points.size(), name + " 留出评测探针计数错误");
        require(metrics.lidar_matched_probes == 0,
                name + " 后续探针得到虚高匹配，退化平面污染了预测评测");
    }

    // 近退化平面：eigen_geometry 通过 1e-6 退化门控，但默认 min_spectral_gap=1e-4 必须拒绝 plane_valid。
    const auto narrow = narrow_band_plane_points(center);
    Cluster10d narrow_cluster;
    for (const auto &point : narrow) {
        narrow_cluster.add_point(point, 1.0);
    }
    const auto narrow_geometry = narrow_cluster.eigen_geometry();
    require(narrow_geometry.valid, "近退化点簇被 1e-6 退化门控误拒");
    require(narrow_geometry.eigenvalues_asc(1) > 1e-6 &&
                narrow_geometry.eigenvalues_asc(1) < 1e-4,
            "近退化点簇第二特征值未落在 1e-6 与 1e-4 之间");
    {
        UnifiedReversibleMap map;
        require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, narrow)),
                "近退化点簇入库失败");
        const auto surface = map.get_surface(surface_id);
        require(surface && !surface->plane_valid,
                "第二特征值低于 min_spectral_gap 时 plane_valid 未置假");
    }
    {
        UnifiedMapConfig loose;
        loose.min_spectral_gap = 1e-6;
        UnifiedReversibleMap map(loose);
        require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, narrow)),
                "放开门限后的近退化点簇入库失败");
        const auto surface = map.get_surface(surface_id);
        require(surface && surface->plane_valid,
                "min_spectral_gap 配置未真正接通 plane_valid 判定");
    }
    // 谱间隙单独门控：第二特征值 1.21e-4 已过门限，但谱间隙 8.1e-5 不足，仍必须拒绝。
    const auto marginal = marginal_gap_plane_points(center);
    Cluster10d marginal_cluster;
    for (const auto &point : marginal) {
        marginal_cluster.add_point(point, 1.0);
    }
    const auto marginal_geometry = marginal_cluster.eigen_geometry();
    require(marginal_geometry.valid, "边际谱间隙点簇几何计算无效");
    require(marginal_geometry.eigenvalues_asc(1) >= 1e-4 &&
                marginal_geometry.spectral_gap < 1e-4,
            "边际谱间隙点簇未构造出第二特征值与谱间隙分离的情形");
    {
        UnifiedReversibleMap map;
        require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, marginal)),
                "边际谱间隙点簇入库失败");
        const auto surface = map.get_surface(surface_id);
        require(surface && !surface->plane_valid,
                "谱间隙低于 min_spectral_gap 时 plane_valid 未置假");
    }

    // 厚度门控保持不变：正常薄平面 plane_valid 且 needs_split=false；加厚后 needs_split=true 且不得晋升。
    {
        UnifiedMapConfig config;
        config.active_min_hits = 1;
        config.verify_min_hits = 1;
        config.verify_span_ns = 0;
        UnifiedReversibleMap thin_map(config);
        require(thin_map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, grid_points(center, 0.1, 5))),
                "正常薄平面入库失败");
        const auto thin = thin_map.get_surface(surface_id);
        require(thin && thin->plane_valid && !thin->needs_split &&
                    thin->state == LifecycleState::Verified,
                "正常薄平面几何标记或状态晋升错误");
        UnifiedReversibleMap thick_map(config);
        require(thick_map.ingest_keyframe(
                    single_cluster_batch(1, 0, surface_id, grid_points(center, 0.1, 5, 0.1))),
                "超厚点簇入库失败");
        const auto thick = thick_map.get_surface(surface_id);
        require(thick && thick->plane_valid && thick->needs_split,
                "超厚点簇未被标记 needs_split 或平面有效性被误清");
        require(thick->state == LifecycleState::Candidate,
                "超厚点簇被错误晋升为 Active/Verified");
    }
}

// 验证 P2-8：零曝光直通保留极小正特征值并夹除容差内负特征值，普通正定先验保持不变。
void check_zero_exposure_psd_cleaning() {
    // 曝光块与第 6 行/列严格为零；8x8 先验同时含 1e8、1e-18、1e-6 与容差内 -1e-3。
    PatchGram prior = PatchGram::Zero();
    prior(0, 0) = 1e8;
    prior(1, 1) = 1e-18;
    prior(2, 2) = 1e-6;
    prior(3, 3) = -1e-3;
    prior(4, 4) = 1e-5;
    prior(5, 5) = 1.0;
    prior(7, 7) = 1.0;
    require(prior.col(6).isZero(0.0) && std::abs(prior(6, 6)) <= 1e-15,
            "测试先验的曝光块不为零");
    // 输入确实处在 require_positive_semidefinite 的容差范围内（-1e-3 >= -1e-10 * 1e8）。
    const PoseGram direct = eliminate_exposure(prior);
    require(direct.allFinite(), "零曝光直通输出非有限");
    const Eigen::SelfAdjointEigenSolver<PoseGram> direct_eigen(direct);
    require(direct_eigen.info() == Eigen::Success, "零曝光直通输出特征分解失败");
    require(direct_eigen.eigenvalues().minCoeff() >= -1e-15,
            "零曝光直通输出仍含超出容差的负特征值");
    require((direct - direct.transpose()).norm() < 1e-15, "零曝光直通输出不对称");
    require(direct(1, 1) > 0.0 && direct(1, 1) <= 2e-18,
            "零曝光直通未保留 1e-18 极小正特征值");
    require_near(direct(2, 2), 1e-6, 1e-18, "零曝光直通未保留 1e-6 极小正先验");
    require_near(direct(0, 0), 1e8, 1e-6, "零曝光直通破坏 1e8 大尺度先验");
    require(std::abs(direct(3, 3)) < 1e-15, "零曝光直通未夹除容差内 -1e-3 负分量");

    // 非对角版本：经块对角正交变换混合 0..5 与 7 行/列，曝光行列仍严格为零，验证 V*diag(clamped)*V^T 重构。
    Eigen::Matrix<double, 8, 8> rotation = Eigen::Matrix<double, 8, 8>::Identity();
    rotation.block<3, 3>(0, 0) =
        Eigen::AngleAxisd(0.7, Vec(1.0, 2.0, 3.0).normalized()).toRotationMatrix();
    rotation.block<3, 3>(3, 3) =
        Eigen::AngleAxisd(-0.4, Vec(-1.0, 0.5, 2.0).normalized()).toRotationMatrix();
    const PatchGram rotated = rotation * prior * rotation.transpose();
    require(rotated.col(6).isZero(0.0) && std::abs(rotated(6, 6)) <= 1e-15,
            "正交变换后曝光块不再为零");
    const PoseGram rotated_out = eliminate_exposure(rotated);
    const Eigen::SelfAdjointEigenSolver<PoseGram> rotated_eigen(rotated_out);
    require(rotated_eigen.info() == Eigen::Success, "旋转零曝光输出特征分解失败");
    require(rotated_eigen.eigenvalues().minCoeff() >= -1e-15,
            "旋转零曝光输出仍含超出容差的负特征值");
    require((rotated_out - rotated_out.transpose()).norm() < 1e-10,
            "旋转零曝光重构结果不对称");
    // 被夹为零的负分量不贡献迹；迹应等于其余正特征值之和（1e8 + 2.000011）。
    require_near(rotated_out.trace(), 1e8 + 2.000011, 1e-4,
                 "旋转零曝光重构改变了正特征值总和");

    // 普通零曝光正定先验保持不变。
    PatchGram positive_definite = PatchGram::Zero();
    for (int i = 0; i < 8; ++i) {
        if (i != 6) {
            positive_definite(i, i) = 1.0 + static_cast<double>(i);
        }
    }
    PoseGram expected = PoseGram::Zero();
    for (int i = 0; i < 7; ++i) {
        expected(i, i) = (i < 6) ? 1.0 + static_cast<double>(i) : 8.0;
    }
    const PoseGram preserved = eliminate_exposure(positive_definite);
    require((preserved - expected).norm() < 1e-12,
            "普通零曝光正定先验被零曝光直通路径改动");

    // 输入 PSD 容差检查保持不变：超出容差的负特征值仍须抛错。
    PatchGram excessive = prior;
    excessive(3, 3) = -2e-2;
    require_throws<std::runtime_error>([&]() {
        (void)eliminate_exposure(excessive);
    }, "超出 PSD 容差的负特征值未被拒绝");
}

// 多视角视觉法向精化对照使用的合成平面真值：墙面中心、真法向与带 6° 初始偏差的 LiDAR 法向。
Vec planar_anchor() {
    return Vec(0.0, 0.0, 4.0);
}

Vec planar_true_normal() {
    return Vec(0.12, -0.08, -0.9895).normalized();
}

Vec planar_init_normal() {
    const Vec tilt_axis = Vec(1.0, 0.5, 0.0).normalized();
    return (Eigen::AngleAxisd(0.105, tilt_axis) * planar_true_normal()).normalized();
}

// 在给定法向初始偏差的平面上构造 98 个带 8 mm 厚度层级的合成 LiDAR 点。
std::vector<Vec> planar_surface_points(const Vec &anchor, const Vec &init_normal) {
    Vec t1 = init_normal.cross(Vec::UnitX());
    if (t1.norm() < 1e-3) {
        t1 = init_normal.cross(Vec::UnitY());
    }
    t1.normalize();
    const Vec t2 = init_normal.cross(t1).normalized();
    std::vector<Vec> points;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            for (int k = -1; k <= 1; k += 2) {
                points.push_back(anchor + 0.12 * i * t1 + 0.12 * j * t2 + 0.008 * k * init_normal);
            }
        }
    }
    return points;
}

// 合成墙面双频正弦纹理，供多视角光度法向精化使用。
double planar_texture(const Vec &point_W) {
    return 128.0 + 45.0 * std::sin(5.0 * point_W.x() + 2.0 * point_W.y()) *
                       std::cos(4.5 * point_W.y() - 1.5 * point_W.x());
}

// 渲染 320x240 合成墙面视图；extract_samples 为真时抽取 13x13 参考采样点集。
VisualPatchEvidence make_planar_patch(uint64_t keyframe_id, const Eigen::Isometry3d &T_C_W,
                                      const Vec &anchor_W, const Vec &true_normal_W,
                                      bool extract_samples) {
    VisualPatchEvidence evidence;
    evidence.keyframe_id = keyframe_id;
    evidence.stamp_ns = static_cast<int64_t>(keyframe_id) * 200'000'000LL;
    evidence.T_C_W = T_C_W;
    evidence.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-5;
    evidence.fx = 320.0;
    evidence.fy = 320.0;
    evidence.cx = 160.0;
    evidence.cy = 120.0;
    evidence.intensity_sigma = 1.5;
    evidence.image.width = 320;
    evidence.image.height = 240;
    evidence.image.intensities.assign(320u * 240u, 0.0f);
    const Eigen::Matrix3d R_cw = T_C_W.linear();
    const Vec C_W = -R_cw.transpose() * T_C_W.translation();
    for (int py = 0; py < evidence.image.height; ++py) {
        for (int px = 0; px < evidence.image.width; ++px) {
            const Vec ray_C((px - evidence.cx) / evidence.fx, (py - evidence.cy) / evidence.fy, 1.0);
            const Vec ray_W = R_cw.transpose() * ray_C;
            const double denom = true_normal_W.dot(ray_W);
            if (std::abs(denom) < 1e-5) {
                continue;
            }
            const double lambda = true_normal_W.dot(anchor_W - C_W) / denom;
            if (lambda <= 0.1) {
                continue;
            }
            const Vec hit_W = C_W + lambda * ray_W;
            evidence.image.intensities[static_cast<size_t>(py) * evidence.image.width + px] =
                static_cast<float>(planar_texture(hit_W));
        }
    }
    if (extract_samples) {
        for (int py = 96; py <= 144; py += 4) {
            for (int px = 136; px <= 184; px += 4) {
                evidence.sample_uv.emplace_back(static_cast<double>(px), static_cast<double>(py));
                evidence.sample_intensities.push_back(static_cast<double>(
                    evidence.image.intensities[static_cast<size_t>(py) * evidence.image.width + px]));
            }
        }
    }
    return evidence;
}

// 验证后端位姿修订后协方差按新法向刷新、平面有效性/厚度同步更新，并覆盖视觉法向覆盖与退化对照。
void check_backend_delta_covariance_refresh() {
    UnifiedMapConfig config;
    config.active_min_hits = 1;
    config.verify_min_hits = 1;
    config.verify_span_ns = 0;
    const Vec center(0.25, 0.25, 0.25);
    const uint64_t surface_id = encode_surface_id_from_point(center, 0.5, 0);
    const std::vector<Vec> plane_points = grid_points(center, 0.12, 4, 0.01);

    // 子项一：倾斜并平移关键帧位姿，验证世界系协方差公式与法向/中心/偏移同步重算。
    {
        UnifiedReversibleMap map(config);
        require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, plane_points)),
                "基准关键帧入库失败");
        const auto before = map.get_surface(surface_id);
        require(before && before->plane_valid && !before->needs_split &&
                    before->state == LifecycleState::Verified,
                "基准平面几何或生命周期错误");
        BackendDeltaProposal delta = aligned_delta(map.current_metadata());
        Eigen::Isometry3d revised = Eigen::Isometry3d::Identity();
        revised.linear() =
            Eigen::AngleAxisd(0.6, Vec(1.0, 1.0, 0.5).normalized()).toRotationMatrix();
        revised.translation() = Vec(1.2, -0.7, 2.3);
        delta.updated_keyframe_poses[1] = revised;
        const auto result = map.commit_backend_delta(delta);
        require(result.committed && result.rebucketed_surfaces == 1,
                "倾斜平移修订未提交或未触发跨体素重分桶");
        const auto after = map.get_surface(surface_id);
        require(after.has_value(), "修订后表面丢失");
        const Vec expected_normal = (revised.linear() * Vec::UnitZ()).normalized();
        const Vec actual_normal = after->normal_W.normalized();
        require(std::abs(actual_normal.dot(expected_normal)) > 1.0 - 1e-9,
                "修订后法向未随新位姿变换");
        require(after->plane_valid && !after->needs_split, "修订后平面有效性或厚度判定错误");
        const Vec expected_center = revised * center;
        require((after->center_W - expected_center).norm() < 1e-9,
                "修订后平面中心未按新位姿重算");
        // 4x4 网格沿法向厚度 ±0.01 对称分布，法向方差 1e-4；切平面两向保守方差 0.02。
        const double plane_var = 1e-4;
        const Eigen::Matrix3d nn = expected_normal * expected_normal.transpose();
        const Eigen::Matrix3d expected_cov =
            0.02 * (Eigen::Matrix3d::Identity() - nn) + plane_var * nn;
        require((after->cov_3x3 - expected_cov).norm() < 1e-9,
                "修订后世界系协方差不符合 0.02*(I-nn)+plane_var*nn 公式");
        require((after->cov_3x3 - after->cov_3x3.transpose()).norm() < 1e-12,
                "修订后协方差矩阵不对称");
        require_near(actual_normal.dot(after->cov_3x3 * actual_normal), plane_var, 1e-9,
                     "修订后沿法向方差不等于 plane_var");
        require_near(after->cov_3x3.trace() - plane_var, 0.04, 1e-9,
                     "修订后切平面两向方差不等于 0.02");
        require_near(after->offset_W, -after->normal_W.dot(after->center_W), 1e-12,
                     "修订后平面偏移未同步");
    }

    // 子项二：过厚对照。第二帧沿法向平移 0.2 m 后组合厚度 0.1 m 超过 0.08 m 门限。
    {
        UnifiedReversibleMap map(config);
        const std::vector<Vec> flat_points = grid_points(center, 0.1, 5);
        require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, flat_points)),
                "过厚对照首帧入库失败");
        require(map.ingest_keyframe(single_cluster_batch(2, 100'000'000, surface_id, flat_points)),
                "过厚对照次帧入库失败");
        const auto before = map.get_surface(surface_id);
        require(before && before->plane_valid && !before->needs_split,
                "过厚对照基准平面不应超厚");
        BackendDeltaProposal delta = aligned_delta(map.current_metadata());
        Eigen::Isometry3d shifted = Eigen::Isometry3d::Identity();
        shifted.translation() = Vec(0.0, 0.0, 0.2);
        delta.updated_keyframe_poses[2] = shifted;
        const auto result = map.commit_backend_delta(delta);
        require(result.committed, "过厚对照修订未提交");
        const auto after = map.get_surface(surface_id);
        require(after && after->plane_valid,
                "过厚对照修订后平面有效性被误清");
        require(after->needs_split, "位姿修订导致组合点簇超厚后 needs_split 未同步置位");
        const Vec normal = after->normal_W.normalized();
        require(std::abs(normal.dot(Vec::UnitZ())) > 1.0 - 1e-9, "过厚对照法向错误");
        require_near(normal.dot(after->cov_3x3 * normal), 0.01, 1e-9,
                     "过厚对照法向方差不等于层间厚度方差 0.01");
    }

    // 子项三：退化对照。两关键帧初始呈 L 形平面，修订第二帧位姿后落在同一直线上。
    {
        UnifiedReversibleMap map(config);
        std::vector<Vec> along_x;
        std::vector<Vec> along_y;
        for (int i = 0; i < 8; ++i) {
            along_x.emplace_back(0.05 + 0.05 * i, center.y(), center.z());
            along_y.emplace_back(center.x(), 0.05 + 0.05 * i, center.z());
        }
        require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, along_x)),
                "退化对照首帧入库失败");
        require(map.ingest_keyframe(single_cluster_batch(2, 100'000'000, surface_id, along_y)),
                "退化对照次帧入库失败");
        const auto before = map.get_surface(surface_id);
        require(before && before->plane_valid, "退化对照基准点簇应为有效平面");
        BackendDeltaProposal delta = aligned_delta(map.current_metadata());
        Eigen::Isometry3d aligned = Eigen::Isometry3d::Identity();
        aligned.linear() =
            Eigen::AngleAxisd(-0.5 * 3.14159265358979323846, Vec::UnitZ()).toRotationMatrix();
        aligned.translation() = Vec(0.0, 0.5, 0.0);
        delta.updated_keyframe_poses[2] = aligned;
        const auto result = map.commit_backend_delta(delta);
        require(result.committed, "退化对照修订未提交");
        const auto after = map.get_surface(surface_id);
        require(after.has_value(), "退化对照修订后表面丢失");
        require(!after->plane_valid, "位姿修订使组合点簇退化为共线后 plane_valid 未同步清除");
    }

    // 子项四：视觉法向覆盖下仍按新 LiDAR 几何刷新协方差/plane_valid/needs_split，并保留视觉法向。
    {
        const Vec anchor = planar_anchor();
        const Vec n_true = planar_true_normal();
        const Vec n_init = planar_init_normal();
        Eigen::Isometry3d T_cw_trans = Eigen::Isometry3d::Identity();
        T_cw_trans.translation() = -Vec(0.8, 0.25, 0.0);
        KeyframeObservationBatch kf1;
        kf1.keyframe_id = 1;
        kf1.stamp_ns = 1'000'000'000;
        kf1.lidar_clusters.push_back({101, planar_surface_points(anchor, n_init), 0.8});
        kf1.visual_patches.emplace_back(
            101, make_planar_patch(1, Eigen::Isometry3d::Identity(), anchor, n_true, true));
        Eigen::Isometry3d T_cw_rot = Eigen::Isometry3d::Identity();
        T_cw_rot.linear() =
            Eigen::AngleAxisd(0.08, Vec::UnitY()).toRotationMatrix();
        kf1.visual_patches.emplace_back(
            101, make_planar_patch(2, T_cw_rot, anchor, n_true, false));
        UnifiedReversibleMap map;
        require(map.ingest_keyframe(kf1), "视觉覆盖对照首帧入库失败");
        const auto pure_rotation = map.refine_surface_normal_multiview(101);
        require(!pure_rotation.updated && pure_rotation.reason == "insufficient_parallax",
                "纯旋转视角未被法向精化拒绝");
        KeyframeObservationBatch kf2;
        kf2.keyframe_id = 2;
        kf2.stamp_ns = 1'400'000'000;
        kf2.visual_patches.emplace_back(
            101, make_planar_patch(2, T_cw_trans, anchor, n_true, false));
        require(map.ingest_keyframe(kf2), "视觉覆盖对照次帧入库失败");
        const auto refined = map.refine_surface_normal_multiview(101);
        require(refined.updated, "多视角视觉法向精化未生效：" + refined.reason);
        const auto before = map.get_surface(101);
        require(before.has_value(), "视觉覆盖对照表面丢失");
        const Vec refined_normal = refined.refined_normal_W.normalized();
        require(std::abs(before->normal_W.normalized().dot(refined_normal)) > 1.0 - 1e-9,
                "精化后的视觉法向未写入表面");
        BackendDeltaProposal delta = aligned_delta(map.current_metadata());
        Eigen::Isometry3d revised = Eigen::Isometry3d::Identity();
        revised.linear() =
            Eigen::AngleAxisd(0.35, Vec(0.2, 0.9, -0.3).normalized()).toRotationMatrix();
        revised.translation() = Vec(0.45, -0.2, 1.1);
        delta.updated_keyframe_poses[1] = revised;
        const auto result = map.commit_backend_delta(delta);
        require(result.committed, "视觉覆盖对照修订未提交");
        const auto after = map.get_surface(101);
        require(after.has_value(), "视觉覆盖对照修订后表面丢失");
        require(after->plane_valid && !after->needs_split,
                "视觉法向覆盖下平面有效性或厚度判定未按新几何刷新");
        require((after->normal_W - before->normal_W).norm() < 1e-12,
                "位姿修订未保留视觉法向覆盖");
        const Vec expected_center = revised * anchor;
        require((after->center_W - expected_center).norm() < 1e-9,
                "视觉覆盖对照中心未按新位姿重算");
        // 视觉覆盖只固定法向方向，协方差仍按新 LiDAR 几何的平面厚度方差与世界系公式重建。
        const double plane_var = 0.008 * 0.008;
        const Eigen::Matrix3d nn = refined_normal * refined_normal.transpose();
        const Eigen::Matrix3d expected_cov =
            0.02 * (Eigen::Matrix3d::Identity() - nn) + plane_var * nn;
        require((after->cov_3x3 - expected_cov).norm() < 1e-9,
                "视觉法向覆盖下协方差未按新几何世界系公式刷新");
        const Vec lidar_normal_new = (revised.linear() * n_init).normalized();
        const Eigen::Matrix3d nn_lidar = lidar_normal_new * lidar_normal_new.transpose();
        const Eigen::Matrix3d lidar_cov =
            0.02 * (Eigen::Matrix3d::Identity() - nn_lidar) + plane_var * nn_lidar;
        require((after->cov_3x3 - lidar_cov).norm() > 1e-4,
                "视觉法向覆盖下协方差错误使用了未覆盖的 LiDAR 法向");
        require_near(after->offset_W, -after->normal_W.dot(after->center_W), 1e-12,
                     "视觉覆盖对照平面偏移未同步");
    }
}

// 验证 Rule 5 共享槽位 0 编码、编码越界语义、批次拒收不污染状态与正常平面仍可晋升 Verified。
void check_slot0_shared_encoding_and_verified_plane() {
    static_assert(noexcept(pack_slot0_bits(0, 0, 0)), "pack_slot0_bits 必须保持 noexcept");
    static_assert(noexcept(UnifiedReversibleMap::pack_grid_surface_id(std::declval<const Vec &>(), 0.5)),
                  "pack_grid_surface_id 必须保持 noexcept");
    const std::array<int64_t, 5> coordinates{-kSlot0Bias, kSlot0Bias - 1, -17, 0, 31};
    for (int64_t x : coordinates) {
        for (int64_t y : coordinates) {
            for (int64_t z : coordinates) {
                const uint64_t encoded = encode_surface_id(VoxelKey{x, y, z}, 0);
                const uint64_t shared = pack_slot0_bits(static_cast<uint64_t>(x + kSlot0Bias),
                                                       static_cast<uint64_t>(y + kSlot0Bias),
                                                       static_cast<uint64_t>(z + kSlot0Bias));
                require(encoded == shared, "槽位 0 编码与共享 pack_slot0_bits 不一致");
                require((encoded >> 63) == 1, "槽位 0 编码未置位 bit63");
                VoxelKey decoded{};
                uint8_t slot = 255;
                require(decode_surface_id(encoded, decoded, slot) && slot == 0 && decoded == VoxelKey{x, y, z},
                        "槽位 0 共享编码无法互逆解码");
            }
        }
    }
    // 显式核对位布局：bit63 置位，三轴偏置坐标依次占 bits42..62 / bits21..41 / bits0..20。
    const uint64_t explicit_expected =
        (1ULL << 63) | (static_cast<uint64_t>(1 + kSlot0Bias) << 42) |
        (static_cast<uint64_t>(2 + kSlot0Bias) << 21) |
        static_cast<uint64_t>(3 + kSlot0Bias);
    require(encode_surface_id(VoxelKey{1, 2, 3}, 0) == explicit_expected,
            "槽位 0 位布局与 bit63 + ux<<42 | uy<<21 | uz 不一致");
    require(UnifiedReversibleMap::pack_grid_surface_id(Vec(0.75, 1.25, 1.75), 0.5) ==
                explicit_expected,
            "地图槽位 0 打包未按显式位布局编码");
    // 地图打包路径与共享编码逐位一致，包括坐标边界点。
    for (int i = 0; i < 32; ++i) {
        const Vec point(0.137 * i - 4.0, 0.071 * i + 1.5, -0.053 * i + 2.25);
        const double inv = 2.0;
        const VoxelKey key{static_cast<int64_t>(std::floor(point.x() * inv)),
                           static_cast<int64_t>(std::floor(point.y() * inv)),
                           static_cast<int64_t>(std::floor(point.z() * inv))};
        require(UnifiedReversibleMap::pack_grid_surface_id(point, 0.5) ==
                    encode_surface_id(key, 0),
                "地图槽位 0 打包未复用共享位布局");
    }
    // 快速掩码语义：超出 21-bit 范围的坐标继续按掩码截断而不抛异常。
    const Vec far_point(3.0e8, -2.5e8, 1.5e8);
    const int64_t far_x = static_cast<int64_t>(std::floor(far_point.x() * 2.0));
    const int64_t far_y = static_cast<int64_t>(std::floor(far_point.y() * 2.0));
    const int64_t far_z = static_cast<int64_t>(std::floor(far_point.z() * 2.0));
    require(UnifiedReversibleMap::pack_grid_surface_id(far_point, 0.5) ==
                pack_slot0_bits(static_cast<uint64_t>(far_x + kSlot0Bias),
                                static_cast<uint64_t>(far_y + kSlot0Bias),
                                static_cast<uint64_t>(far_z + kSlot0Bias)),
            "pack_grid_surface_id 不再遵循快速掩码语义");
    // 越界编码仍抛 std::out_of_range。
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{kSlot0Bias, 0, 0}, 0);
    }, "槽位 0 正向越界未抛 out_of_range");
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{0, -kSlot0Bias - 1, 0}, 0);
    }, "槽位 0 负向越界未抛 out_of_range");
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{0, 0, 0}, 8);
    }, "非法槽位未抛 out_of_range");

    // 正常平面仍满足 Verified 晋升：关键帧拒收语义与完整生命周期一起验证。
    UnifiedMapConfig config;
    config.active_min_hits = 2;
    config.verify_min_hits = 3;
    config.verify_span_ns = 500'000'000;
    UnifiedReversibleMap map(config);
    const Vec center(0.25, 0.25, 0.25);
    const std::vector<Vec> points = grid_points(center, 0.1, 5);
    const uint64_t surface_id = encode_surface_id_from_point(center, 0.5, 0);
    require(surface_id == UnifiedReversibleMap::pack_grid_surface_id(center, 0.5),
            "槽位 0 表面编号与地图打包不一致");
    const SnapshotMetadata initial_meta = map.current_metadata();
    KeyframeObservationBatch bad_pose = single_cluster_batch(1, 0, surface_id, points);
    bad_pose.pose_valid = false;
    KeyframeObservationBatch bad_extrinsic = single_cluster_batch(1, 0, surface_id, points);
    bad_extrinsic.extrinsic_valid = false;
    KeyframeObservationBatch zero_calibration = single_cluster_batch(1, 0, surface_id, points);
    zero_calibration.calibration_revision = 0;
    KeyframeObservationBatch mismatched_calibration = single_cluster_batch(1, 0, surface_id, points);
    mismatched_calibration.calibration_revision = initial_meta.calibration_revision + 1;
    require(!map.ingest_keyframe(bad_pose) && !map.ingest_keyframe(bad_extrinsic) &&
                !map.ingest_keyframe(zero_calibration) && !map.ingest_keyframe(mismatched_calibration),
            "无效位姿、外参、标定版本为零或不匹配的批次未被拒绝");
    const SnapshotMetadata rejected_meta = map.current_metadata();
    require(rejected_meta.snapshot_id == initial_meta.snapshot_id &&
                rejected_meta.observation_watermark == initial_meta.observation_watermark &&
                rejected_meta.correction_reference_keyframe_id ==
                    initial_meta.correction_reference_keyframe_id &&
                map.lifecycle_summary().keyframes == 0 && !map.get_surface(surface_id),
            "被拒绝批次仍修改了地图状态或元数据");
    require(map.ingest_keyframe(single_cluster_batch(1, 0, surface_id, points)),
            "正常关键帧未返回采纳");
    require(map.get_surface(surface_id)->state == LifecycleState::Candidate,
            "正常平面首帧未保持 Candidate");
    require(map.ingest_keyframe(single_cluster_batch(2, 100'000'000, surface_id, points)),
            "正常关键帧第二帧未返回采纳");
    require(map.get_surface(surface_id)->state == LifecycleState::Active,
            "正常平面第二帧未晋升 Active");
    require(map.ingest_keyframe(single_cluster_batch(3, 700'000'000, surface_id, points)),
            "正常关键帧第三帧未返回采纳");
    const auto verified = map.get_surface(surface_id);
    require(verified && verified->state == LifecycleState::Verified,
            "正常平面满足跨度后未晋升 Verified");
    require(verified->plane_valid && !verified->needs_split, "正常平面几何标记错误");
    require(std::abs(verified->normal_W.normalized().z()) > 0.999, "正常水平面法向错误");
}

} // 匿名命名空间

void run_unified_surface_observation_core_tests() {
    check_degenerate_geometry_and_spectral_gate();
    check_zero_exposure_psd_cleaning();
    check_backend_delta_covariance_refresh();
    check_slot0_shared_encoding_and_verified_plane();
}
