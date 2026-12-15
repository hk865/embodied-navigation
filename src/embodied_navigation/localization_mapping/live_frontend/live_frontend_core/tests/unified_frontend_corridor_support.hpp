// 合成 X 向走廊退化测试的共享辅助头：几何/纹理渲染、预置点云、默认 patch 几何、
// 指标提取与 SPD 断言。仅由 tests/unified_frontend_corridor_test.cpp 包含。
#pragma once

#include "fast_livo2_core/core/common_lib.h"
#include "fast_livo2_core/core/live_control.h"
#include "fast_livo2_core/core/live_surface_frame.hpp"
#include "fast_livo2_core/core/unified_frontend_estimator.hpp"
#include "fast_livo2_core/core/unified_frontend_map.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace embodied_navigation::live_frontend;
using namespace embodied_navigation::unified_map;

namespace corridor_test {

constexpr double kPi = 3.14159265358979323846;
constexpr int kImgW = 640, kImgH = 480;
constexpr double kFx = 320.0, kFy = 320.0, kCx = 320.0, kCy = 240.0;
constexpr double kHalfWidth = 1.25, kFloorZ = -1.25, kCeilZ = 1.25;
constexpr double kRefX = 0.0, kTruthX = 0.5, kPriorOffsetX = 0.18, kPriorX = kTruthX + kPriorOffsetX;
constexpr double kIntensitySigma = 22.0, kIntensityVariance = kIntensitySigma * kIntensitySigma;
constexpr int64_t kStamp1 = 1'000'000'000LL, kStamp2 = 2'000'000'000LL, kStamp3 = 3'000'000'000LL;
constexpr int64_t kStamp4 = 4'000'000'000LL, kStamp5 = 5'000'000'000LL;
// 预置点离散：每 0.5 m 体素内取 0.14/0.29/0.44 m 偏移（距体素边界>=0.06 m），每簇 3×3=9 点。
constexpr int kPrepopXVoxels = 14;
constexpr double kPrepopXStart = 0.5, kPrepopVoxel = 0.5;
constexpr double kOffsetA = 0.14, kOffsetB = 0.29, kOffsetC = 0.44;
// 当前帧 LiDAR 点取体素支持中心：x=start+0.20、切向=start+0.25；先验 +0.18 后切向 u=+0.09。
constexpr int kCurXVoxels = 11;
constexpr double kCurXStart = 1.5, kCurXOffset = 0.20, kCurTOffset = 0.25;

struct PlaneSpec { Eigen::Vector3d point, normal; };
const PlaneSpec kPlanes[4] = {
    {Eigen::Vector3d(0.0, kHalfWidth, 0.0), Eigen::Vector3d(0.0, -1.0, 0.0)},
    {Eigen::Vector3d(0.0, -kHalfWidth, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0)},
    {Eigen::Vector3d(0.0, 0.0, kFloorZ), Eigen::Vector3d(0.0, 0.0, 1.0)},
    {Eigen::Vector3d(0.0, 0.0, kCeilZ), Eigen::Vector3d(0.0, 0.0, -1.0)},
};

struct Checks {
    int failures = 0;
    void require(bool cond, const std::string &what) {
        if (!cond) { ++failures; std::cerr << "[FAIL] " << what << std::endl; }
    }
};
#define CHECK(cond, msg) checks.require((cond), (msg))

struct RunMetrics {
    double x_error = 0.0, y_error = 0.0, z_error = 0.0, rot_error = 0.0, cov_x = 0.0;
    double weak_x_proj = 0.0, mean_nis = 0.0;
    int weak_cols = 0, diag_status = 0;
    size_t candidate_points = 0, verified_points = 0, selected_lidar_points = 0, selected_texels = 0;
    size_t rejected_ambiguous = 0, rejected_extrapolation = 0, rejected_spectral = 0;
    size_t rejected_mahalanobis = 0, rejected_single_source = 0, rejected_occluded = 0;
    bool converged = false, state_valid = false, used_visual = false;
};

// 相机外参：+Z_C→世界 +X、+X_C→-Y、+Y_C→-Z（右手系）。
Eigen::Matrix3d cameraRotation() {
    Eigen::Matrix3d R;
    R << 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0;
    return R;
}
Eigen::Isometry3d cameraExtrinsic() {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = cameraRotation();
    return T;
}
Eigen::Isometry3d poseX(double x) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() = Eigen::Vector3d(x, 0.0, 0.0);
    return T;
}
Eigen::Vector3d cameraCenterWorld(const Eigen::Isometry3d &T_W_I) {
    const Eigen::Isometry3d T_C_I = cameraExtrinsic();
    return T_W_I * (-T_C_I.linear().transpose() * T_C_I.translation());
}

// 归一化三角波（相位以周期为单位，输出 [-1,1]）：斜率幅值恒定，避免正弦在极值点
// 梯度归零导致 0.18 m 偏移修正后段失去信息；周期 >0.5 m 防止先验落入次峰。
double triangleWave(double cycles) {
    const double p = cycles - std::floor(cycles);
    return (p < 0.5) ? (4.0 * p - 1.0) : (3.0 - 4.0 * p);
}

// 沿世界 X 的多频程序化纹理（灰度 0..255）：三角条纹 0.70 m（主梯度恒定约 ±171 灰阶/m）
// + 低频正弦 1.90 m 包络 + 弱 y/z 分量打破等值线。
double textureIntensity(const Eigen::Vector3d &X) {
    const double x = X.x();
    const double v = 128.0 + 30.0 * triangleWave(x / 0.70 + 0.37) +
                     8.0 * std::sin(2.0 * kPi * x / 1.90 + 1.10) +
                     3.0 * std::sin(2.0 * kPi * (0.8 * X.y() + 0.6 * X.z()) / 0.45);
    return std::clamp(v, 8.0, 247.0);
}

// 按相机位姿逐像素光线求交渲染走廊四面，返回量化到整数灰阶的 GrayImageView。
GrayImageView renderTexture(const Eigen::Isometry3d &T_C_W) {
    GrayImageView img;
    img.width = kImgW;
    img.height = kImgH;
    img.intensities.assign(static_cast<size_t>(kImgW) * kImgH, 128.0f);
    const Eigen::Matrix3d R_CW = T_C_W.linear();
    const Eigen::Vector3d C_W = -R_CW.transpose() * T_C_W.translation();
    for (int py = 0; py < kImgH; ++py) {
        for (int px = 0; px < kImgW; ++px) {
            const Eigen::Vector3d d_C((px - kCx) / kFx, (py - kCy) / kFy, 1.0);
            const Eigen::Vector3d d_W = R_CW.transpose() * d_C;
            double best = std::numeric_limits<double>::infinity();
            for (const PlaneSpec &pl : kPlanes) {
                const double denom = pl.normal.dot(d_W);
                if (std::abs(denom) < 1e-9) continue;
                const double lam = pl.normal.dot(pl.point - C_W) / denom;
                if (lam > 0.02 && lam < best) best = lam;
            }
            double value = 128.0;
            if (std::isfinite(best)) value = std::round(textureIntensity(C_W + best * d_W));
            img.intensities[static_cast<size_t>(py) * kImgW + px] = static_cast<float>(value);
        }
    }
    return img;
}

// 预置支持点：四面 × 14 x 体素 × 4 切向体素 × 3×3 = 2016 点。
std::vector<Eigen::Vector3d> makeSupportWorldPoints() {
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(static_cast<size_t>(kPrepopXVoxels) * 4 * 9 * 4);
    const double offs[3] = {kOffsetA, kOffsetB, kOffsetC};
    for (int ix = 0; ix < kPrepopXVoxels; ++ix) {
        const double xb = kPrepopXStart + kPrepopVoxel * ix;
        for (int it = 0; it < 4; ++it) {
            const double tb = -1.0 + kPrepopVoxel * it;
            for (double ox : offs) for (double ot : offs) {
                const double x = xb + ox, t = tb + ot;
                pts.emplace_back(x, kHalfWidth, t);
                pts.emplace_back(x, -kHalfWidth, t);
                pts.emplace_back(x, t, kFloorZ);
                pts.emplace_back(x, t, kCeilZ);
            }
        }
    }
    return pts;
}

struct CurrentPoint { Eigen::Vector3d world; int plane = 0; };

// 当前帧真值点：四面 × 11 x 体素 × 4 切向体素 = 176 点，含 2e-4 m 级确定性微扰。
std::vector<CurrentPoint> makeCurrentWorldPoints() {
    std::vector<CurrentPoint> pts;
    pts.reserve(static_cast<size_t>(kCurXVoxels) * 16);
    for (int ix = 0; ix < kCurXVoxels; ++ix) {
        const double x = kCurXStart + kPrepopVoxel * ix + kCurXOffset;
        for (int it = 0; it < 4; ++it) {
            const double t = -1.0 + kPrepopVoxel * it + kCurTOffset;
            const Eigen::Vector3d raw[4] = {Eigen::Vector3d(x, kHalfWidth, t),
                                            Eigen::Vector3d(x, -kHalfWidth, t),
                                            Eigen::Vector3d(x, t, kFloorZ),
                                            Eigen::Vector3d(x, t, kCeilZ)};
            for (int p = 0; p < 4; ++p) {
                CurrentPoint cp;
                cp.plane = p;
                const Eigen::Vector3d &q = raw[p];
                cp.world = q + 2e-4 * Eigen::Vector3d(std::sin(7.1 * q.x() + 0.3),
                                                      std::cos(5.3 * q.z() + 1.7),
                                                      std::sin(3.7 * q.y() + 2.1));
                pts.push_back(cp);
            }
        }
    }
    return pts;
}

FrameMapCommitBatch makeBaseBatch(const FrozenFrontendMapView &view, CommitMode mode, uint64_t kf,
                                  int64_t stamp, const Eigen::Isometry3d &T_W_I) {
    FrameMapCommitBatch b;
    b.mode = mode;
    b.base = view.meta;
    b.keyframe_id = kf;
    b.stamp_ns = stamp;
    b.T_W_I = T_W_I;
    b.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4;
    b.pose_valid = b.extrinsic_valid = b.lidar_admitted = true;
    b.visual_admitted = false;
    return b;
}

void addLidarPoints(FrameMapCommitBatch &batch, const Eigen::Isometry3d &T_W_I,
                    const std::vector<Eigen::Vector3d> &world_pts,
                    const std::vector<uint64_t> &surface_ids, bool candidate_list) {
    const Eigen::Matrix3d R_T = T_W_I.linear().transpose();
    for (size_t i = 0; i < world_pts.size(); ++i) {
        FrameMapCommitBatch::PointSampleI s;
        s.point_index = i;
        s.surface_id = surface_ids.empty() ? 0 : surface_ids[i];
        s.point_I = R_T * (world_pts[i] - T_W_I.translation());
        s.cov_I = Eigen::Matrix3d::Identity() * 1e-4;
        s.static_prior = 0.5;
        (candidate_list ? batch.candidate_lidar_points : batch.static_lidar_points).push_back(s);
    }
}

// 由第 1 帧 pending 面几何反查每个支持点唯一归属的 surface_id。
std::vector<uint64_t> assignSupportSurfaceIds(const FrozenFrontendMapView &view,
                                              const std::vector<Eigen::Vector3d> &world_pts) {
    std::vector<uint64_t> ids(world_pts.size(), 0);
    for (const SurfacePrimitiveView &s : view.pending_surfaces) {
        const auto &f = s.tangent_frame;
        if (!f.has_valid_basis) continue;
        for (size_t i = 0; i < world_pts.size(); ++i) {
            if (ids[i] != 0) continue;
            const Eigen::Vector3d &p = world_pts[i];
            if (std::abs(f.normal_W.dot(p - s.center_W)) > 2e-3) continue;
            const double u = f.e1_W.dot(p - f.anchor_W), v = f.e2_W.dot(p - f.anchor_W);
            if (u < f.uv_min_m.x() - 1e-3 || u > f.uv_max_m.x() + 1e-3 ||
                v < f.uv_min_m.y() - 1e-3 || v > f.uv_max_m.y() + 1e-3) continue;
            ids[i] = s.surface_id;
        }
    }
    return ids;
}

struct DefaultPatchShape { int grid = 8; double res = 0.08; Eigen::Vector2d center_uv = Eigen::Vector2d::Zero(); };

// 默认 patch 预期几何（契约 §2.4 步骤 6）。
DefaultPatchShape expectedDefaultShape(const SurfacePrimitiveView &s, const UnifiedFrontendMapConfig &cfg) {
    const auto &f = s.tangent_frame;
    const double span = std::max(0.0, f.span_radius_m);
    const int upper = std::max(8, std::min(cfg.max_texel_grid, 16));
    const int lower = std::max(8, std::min(cfg.min_texel_grid, upper));
    DefaultPatchShape shape;
    shape.grid = std::clamp(static_cast<int>(std::ceil(2.0 * span / 0.08)), lower, upper);
    shape.res = std::max(0.01, 2.0 * std::max(span, 0.10) / shape.grid);
    shape.center_uv = Eigen::Vector2d(f.e1_W.dot(s.center_W - f.anchor_W), f.e2_W.dot(s.center_W - f.anchor_W));
    return shape;
}

Eigen::Vector3d texelWorldPoint(const SurfacePrimitiveView &s, const Eigen::Vector2d &uv) {
    const auto &f = s.tangent_frame;
    return f.anchor_W + f.e1_W * uv.x() + f.e2_W * uv.y() +
           f.normal_W * f.normal_W.dot(s.center_W - f.anchor_W);
}

std::shared_ptr<const SurfaceTexelPatch> findPatch(const SurfacePrimitiveView &s, uint64_t patch_id) {
    for (const auto &p : s.texels) if (p && p->patch_id == patch_id) return p;
    return nullptr;
}

bool projectPoint(const Eigen::Isometry3d &T_C_W, const Eigen::Vector3d &X_W, double &u, double &v, double &z) {
    const Eigen::Vector3d p_C = T_C_W * X_W;
    z = p_C.z();
    if (!(z > 0.05)) return false;
    u = kFx * p_C.x() / z + kCx;
    v = kFy * p_C.y() / z + kCy;
    return std::isfinite(u) && std::isfinite(v);
}
bool insideMargin(double u, double v, double m) {
    return u >= m && u <= (kImgW - 1) - m && v >= m && v <= (kImgH - 1) - m;
}
bool grazingOk(const Eigen::Vector3d &n, const Eigen::Vector3d &X, const Eigen::Vector3d &cam) {
    const Eigen::Vector3d d = X - cam;
    return d.norm() > 1e-6 && std::abs(n.dot(d.normalized())) >= 0.15;
}
cv::Mat grayToCv8U(const GrayImageView &g) {
    cv::Mat m(g.height, g.width, CV_8UC1);
    for (int y = 0; y < g.height; ++y)
        for (int x = 0; x < g.width; ++x)
            m.at<uchar>(y, x) = static_cast<uchar>(std::clamp(std::lround(g.intensities[static_cast<size_t>(y) * g.width + x]), 0L, 255L));
    return m;
}

StatesGroup makePrior(double x) {
    StatesGroup s;
    s.rot_end = Eigen::Matrix3d::Identity();
    s.pos_end = Eigen::Vector3d(x, 0.0, 0.0);
    s.vel_end.setZero(); s.bias_g.setZero(); s.bias_a.setZero(); s.gravity.setZero();
    s.inv_expo_time = 1.0;
    s.cov.setZero();
    s.cov.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-5;
    s.cov.block<3, 3>(3, 3) = Eigen::Vector3d(0.09, 0.0025, 0.0025).asDiagonal();
    s.cov(6, 6) = 1e-5;
    s.cov.block<3, 3>(7, 7) = Eigen::Matrix3d::Identity() * 1e-4;
    s.cov.block<3, 3>(10, 10) = Eigen::Matrix3d::Identity() * 1e-6;
    s.cov.block<3, 3>(13, 13) = Eigen::Matrix3d::Identity() * 1e-6;
    s.cov.block<3, 3>(16, 16) = Eigen::Matrix3d::Identity() * 1e-6;
    return s;
}
double rotationErrorRad(const Eigen::Matrix3d &R_est, const Eigen::Matrix3d &R_true) {
    return std::abs(Eigen::AngleAxisd(R_est.transpose() * R_true).angle());
}

struct PatchStats { size_t patches = 0, texels = 0, views = 0; double precision_sum = 0.0; };
PatchStats collectPatchStats(const FrozenFrontendMapView &view) {
    PatchStats st;
    for (const SurfacePrimitiveView &s : view.tracking_surfaces)
        for (const auto &p : s.texels) {
            if (!p) continue;
            ++st.patches;
            st.texels += p->texels.size();
            for (const auto &t : p->texels) { st.views += t.views.size(); st.precision_sum += t.history_precision; }
        }
    return st;
}

RunMetrics extractMetrics(const FrameEstimationResult &res) {
    RunMetrics m;
    const Eigen::Vector3d err = res.final_state.pos_end - Eigen::Vector3d(kTruthX, 0.0, 0.0);
    m.x_error = std::abs(err.x()); m.y_error = std::abs(err.y()); m.z_error = std::abs(err.z());
    m.rot_error = rotationErrorRad(res.final_state.rot_end, Eigen::Matrix3d::Identity());
    m.cov_x = res.final_state.cov(3, 3);
    m.weak_cols = static_cast<int>(res.lidar_diag.weak_basis_U_w.cols());
    if (m.weak_cols > 0) {
        Eigen::Matrix<double, 6, 1> ex = Eigen::Matrix<double, 6, 1>::Zero();
        ex(3) = 1.0;
        m.weak_x_proj = (res.lidar_diag.weak_basis_U_w.transpose() * ex).norm();
    }
    m.diag_status = static_cast<int>(res.lidar_diag.status);
    m.candidate_points = res.candidate_points; m.verified_points = res.verified_points;
    m.selected_lidar_points = res.selected_lidar_points; m.selected_texels = res.selected_texels;
    m.rejected_ambiguous = res.rejected_ambiguous; m.rejected_extrapolation = res.rejected_extrapolation;
    m.rejected_spectral = res.rejected_spectral_gap; m.rejected_mahalanobis = res.rejected_mahalanobis;
    m.rejected_single_source = res.rejected_single_source; m.rejected_occluded = res.rejected_occluded;
    m.mean_nis = res.mean_nis; m.converged = res.converged; m.state_valid = res.state_valid;
    m.used_visual = res.used_visual;
    return m;
}
bool covarianceIsSpd6(const Eigen::Matrix<double, 6, 6> &cov) {
    if (!cov.allFinite() || !cov.isApprox(cov.transpose(), 1e-9)) return false;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(cov);
    return solver.info() == Eigen::Success && solver.eigenvalues().minCoeff() > 0.0;
}

} // namespace corridor_test

using namespace corridor_test;
