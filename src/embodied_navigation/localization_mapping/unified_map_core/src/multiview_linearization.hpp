#pragma once

#include "embodied_navigation/unified_map_core/multiview_surface_refiner.hpp"
#include "surface_geometry_math.hpp"

namespace embodied_navigation::unified_map::refinement_detail {

using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat63 = Eigen::Matrix<double, 6, 3>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Row6 = Eigen::Matrix<double, 1, 6>;
using Mat32 = Eigen::Matrix<double, 3, 2>;

struct Plane {
    Vec3 n = Vec3::UnitZ(); Vec3 c = Vec3::Zero();
};
struct ActiveView {
    const RawVisualObservation *ref = nullptr; const RawVisualObservation *aux = nullptr;
    uint64_t aux_keyframe_id = 0; Eigen::Isometry3d ref_T_C_W = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d aux_T_C_W_orig = Eigen::Isometry3d::Identity(); Mat6 pose_info = Mat6::Zero(); double view_weight = 1.0; double sigma2 = 100.0;
    double beta = 0.0; bool world_pose = false;
    // 初始几何上有效的像素在同一次优化中保持不变。
    std::vector<uint8_t> support;
};
struct VisualNormal {
    double cost = 0.0; Mat3 Htt = Mat3::Zero(); Vec3 gt = Vec3::Zero(); Mat6 Hxx = Mat6::Zero();
    Mat63 Hxt = Mat63::Zero(); Vec6 gx = Vec6::Zero(); Vec6 Hxb = Vec6::Zero(); Vec3 Htb = Vec3::Zero();
    double hbb = 0.0; double gb = 0.0; uint32_t samples = 0;
};
struct PoseBlock {
    Mat6 Hxx = Mat6::Zero(); Mat63 Hxt = Mat63::Zero(); Vec6 gx = Vec6::Zero();
};

Eigen::Isometry3d exp_se3(const Vec6 &xi) noexcept;
Mat6 se3_left_jacobian(const Vec6 &xi) noexcept;
Plane advance_plane(const Plane &plane, const Vec3 &step) noexcept;
void accumulate_lidar_block(const Moment10d &m, const Plane &plane, const MultiviewRefinerConfig &cfg,
                            Mat3 &Htt, Vec3 &gt, Mat6 *Hxx, Mat63 *Hxt, Vec6 *gx, double &cost) noexcept;
bool accumulate_visual_view(const ActiveView &view, const Plane &plane, const std::map<uint64_t, Vec6> &xi,
                            const MultiviewRefinerConfig &cfg, VisualNormal &out,
                            std::vector<uint8_t> *initial_support = nullptr);
void eliminate_beta(VisualNormal &vn) noexcept;
void schur_reduce(const PoseBlock &pb, Mat3 &Htt, Vec3 &gt);

} // 命名空间 embodied_navigation::unified_map::refinement_detail
