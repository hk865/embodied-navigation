#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"
#include "gaussian_surface_helpers.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {

using gaussian_detail::clampd;
using gaussian_detail::kPi;

namespace {

struct SynthWall {
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d axis_a = Eigen::Vector3d::UnitX();
    Eigen::Vector3d axis_b = Eigen::Vector3d::UnitY();
    double a_min = 0.0, a_max = 0.0, b_min = 0.0, b_max = 0.0;
    uint16_t semantic_class = 0;
};

double synth_noise(uint64_t seed) {
    const double v = std::sin(static_cast<double>(seed) * 12.9898 + 78.233) * 43758.5453;
    return v - std::floor(v);
}

double synth_texture(const SynthWall &w, double a, double b) {
    const double phase = 0.35 * static_cast<double>(w.semantic_class);
    const double v = 128.0 + 48.0 * std::sin(2.0 * kPi * a / 0.62 + 0.4 + phase) +
                     32.0 * std::cos(2.0 * kPi * b / 0.47 + 0.7) +
                     16.0 * std::sin(2.0 * kPi * (a + b) / 0.29 + 1.1);
    return clampd(v, 8.0, 247.0);
}

struct SynthHit {
    int wall = -1;
    double t = 0.0;
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
};

SynthHit synth_raycast(const std::vector<SynthWall> &walls, const Eigen::Vector3d &origin,
                       const Eigen::Vector3d &dir) {
    SynthHit best;
    double best_t = 1e9;
    for (size_t wi = 0; wi < walls.size(); ++wi) {
        const auto &w = walls[wi];
        const double denom = w.normal.dot(dir);
        if (std::abs(denom) < 1e-6) continue;
        const double t = w.normal.dot(w.origin - origin) / denom;
        if (!(t > 0.05) || t >= best_t) continue;
        const Eigen::Vector3d p = origin + t * dir;
        const double a = (p - w.origin).dot(w.axis_a);
        const double b = (p - w.origin).dot(w.axis_b);
        if (a < w.a_min - 1e-6 || a > w.a_max + 1e-6 || b < w.b_min - 1e-6 || b > w.b_max + 1e-6) continue;
        best.wall = static_cast<int>(wi);
        best.t = t;
        best.p = p;
        best_t = t;
    }
    return best;
}

Eigen::Isometry3d synth_look_at(const Eigen::Vector3d &position, const Eigen::Vector3d &target) {
    const Eigen::Vector3d z = (target - position).normalized();
    const Eigen::Vector3d x = z.cross(Eigen::Vector3d::UnitZ()).normalized();
    const Eigen::Vector3d y = z.cross(x).normalized();
    Eigen::Matrix3d R_wc;
    R_wc.col(0) = x;
    R_wc.col(1) = y;
    R_wc.col(2) = z;
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = R_wc.transpose();
    T.translation() = -R_wc.transpose() * position;
    return T;
}

constexpr int kSynthWidth = 160;
constexpr int kSynthHeight = 120;
constexpr double kSynthFx = 150.0;
constexpr double kSynthFy = 150.0;
constexpr double kSynthCx = 80.0;
constexpr double kSynthCy = 60.0;

ObservationFrameRecord synth_build_frame(const std::vector<SynthWall> &walls,
                                         const Eigen::Isometry3d &T_C_W, uint64_t view_id,
                                         uint64_t keyframe_id, size_t classes, bool with_patches,
                                         bool with_semantics, bool patch_bias,
                                         std::unordered_map<uint64_t, size_t> &obs_index,
                                         std::vector<GaussianSemanticObservation> &observations,
                                         std::vector<uint16_t> *gt_semantic) {
    ObservationFrameRecord frame;
    frame.scan_seq = view_id + 1;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = static_cast<int64_t>(view_id + 1) * 1'000'000'000LL;
    frame.T_W_I = Eigen::Isometry3d::Identity();
    frame.T_C_W = T_C_W;
    frame.fx = kSynthFx;
    frame.fy = kSynthFy;
    frame.cx = kSynthCx;
    frame.cy = kSynthCy;
    frame.has_camera = true;
    frame.map_lidar_admitted = true;
    frame.calibration_revision = 1;
    frame.exposure_a = 1.0;
    frame.exposure_b = 0.0;
    GrayImageView img;
    img.width = kSynthWidth;
    img.height = kSynthHeight;
    img.intensities.resize(static_cast<size_t>(kSynthWidth) * kSynthHeight);
    if (gt_semantic) gt_semantic->assign(static_cast<size_t>(kSynthWidth) * kSynthHeight, 0xFFFFu);
    const Eigen::Matrix3d R_wc = T_C_W.linear().transpose();
    const Eigen::Vector3d origin = -R_wc * T_C_W.translation();
    for (int y = 0; y < kSynthHeight; ++y) {
        for (int x = 0; x < kSynthWidth; ++x) {
            const Eigen::Vector3d d_C((x - kSynthCx) / kSynthFx, (y - kSynthCy) / kSynthFy, 1.0);
            const SynthHit hit = synth_raycast(walls, origin, R_wc * d_C);
            const size_t idx = static_cast<size_t>(y) * kSynthWidth + x;
            if (hit.wall >= 0) {
                const auto &w = walls[hit.wall];
                img.intensities[idx] = static_cast<float>(synth_texture(w, (hit.p - w.origin).dot(w.axis_a),
                                                                        (hit.p - w.origin).dot(w.axis_b)));
                if (gt_semantic) (*gt_semantic)[idx] = w.semantic_class;
            } else {
                img.intensities[idx] = 0.0f;
            }
        }
    }
    frame.heldout_gray_image = img;
    std::unordered_map<uint64_t, uint16_t> surface_class;
    uint64_t pseed = view_id * 1000003ULL + 17ULL;
    for (size_t wi = 0; wi < walls.size(); ++wi) {
        const auto &w = walls[wi];
        for (double a = w.a_min + 0.03; a <= w.a_max - 0.03; a += 0.055) {
            for (double b = w.b_min + 0.03; b <= w.b_max - 0.03; b += 0.055) {
                const double na = (synth_noise(pseed++) - 0.5) * 0.0012;
                const double nb = (synth_noise(pseed++) - 0.5) * 0.0012;
                const double nn = (synth_noise(pseed++) - 0.5) * 0.0026;
                const Eigen::Vector3d p = w.origin + a * w.axis_a + b * w.axis_b + na * w.axis_a +
                                          nb * w.axis_b + nn * w.normal;
                const Eigen::Vector3d pc = T_C_W * p;
                if (!(pc.z() > 0.25)) continue;
                const double u = kSynthFx * pc.x() / pc.z() + kSynthCx;
                const double v = kSynthFy * pc.y() / pc.z() + kSynthCy;
                if (u < 2.0 || u > kSynthWidth - 3.0 || v < 2.0 || v > kSynthHeight - 3.0) continue;
                ObservationFrameRecord::LidarPointObs obs;
                obs.surface_id = encode_surface_id_from_point(p, 0.5, 0);
                obs.point_I = p;
                obs.point_W = p;
                obs.is_static = true;
                frame.lidar_points.push_back(obs);
                surface_class.emplace(obs.surface_id, w.semantic_class);
            }
        }
    }
    uint64_t patch_id = 1;
    uint64_t qseed = view_id * 7919ULL + 101ULL;
    if (with_patches) {
        for (size_t wi = 0; wi < walls.size(); ++wi) {
            const auto &w = walls[wi];
            for (double a = w.a_min + 0.10; a <= w.a_max - 0.10; a += 0.18) {
                for (double b = w.b_min + 0.10; b <= w.b_max - 0.10; b += 0.18) {
                    const Eigen::Vector3d p = w.origin + a * w.axis_a + b * w.axis_b;
                    const Eigen::Vector3d pc = T_C_W * p;
                    if (!(pc.z() > 0.25)) continue;
                    const double u0 = kSynthFx * pc.x() / pc.z() + kSynthCx;
                    const double v0 = kSynthFy * pc.y() / pc.z() + kSynthCy;
                    if (u0 < 8.0 || u0 > kSynthWidth - 9.0 || v0 < 8.0 || v0 > kSynthHeight - 9.0) continue;
                    VisualPatchObservation patch;
                    patch.surface_id = encode_surface_id_from_point(p, 0.5, 0);
                    patch.visual_point_id = patch_id++;
                    patch.keyframe_id = keyframe_id;
                    patch.stamp_ns = frame.stamp_ns;
                    patch.point_W = p;
                    patch.normal_W = w.normal;
                    patch.uv_px = Eigen::Vector2d(u0, v0);
                    patch.grad_uv = Eigen::Vector2d::Zero();
                    patch.fx = kSynthFx;
                    patch.fy = kSynthFy;
                    patch.cx = kSynthCx;
                    patch.cy = kSynthCy;
                    patch.T_C_W = T_C_W;
                    patch.exposure_a = 1.0;
                    patch.exposure_b = 0.0;
                    patch.intensity_sigma = 4.0;
                    patch.zncc_score = 0.85;
                    patch.patch_side = 8;
                    patch.ref_patch.resize(64);
                    for (int py = 0; py < 8; ++py) {
                        for (int px = 0; px < 8; ++px) {
                            const Eigen::Vector3d ray_C((u0 + px - 3.5 - kSynthCx) / kSynthFx,
                                                        (v0 + py - 3.5 - kSynthCy) / kSynthFy, 1.0);
                            const SynthHit h = synth_raycast(walls, origin, R_wc * ray_C);
                            double val = synth_texture(w, a, b);
                            if (h.wall >= 0) {
                                const auto &hw = walls[h.wall];
                                val = synth_texture(hw, (h.p - hw.origin).dot(hw.axis_a),
                                                    (h.p - hw.origin).dot(hw.axis_b));
                            }
                            if (patch_bias) val = 0.80 * val + 30.0; // 基准帧模拟跨帧辐射偏差，重访与留出视角无偏
                            val += (synth_noise(qseed++) - 0.5) * 6.0;
                            patch.ref_patch[static_cast<size_t>(py) * 8 + px] =
                                static_cast<float>(clampd(val, 0.0, 255.0));
                        }
                    }
                    frame.visual_patches.push_back(patch);
                    surface_class.emplace(patch.surface_id, w.semantic_class);
                }
            }
        }
    }
    if (with_semantics && classes > 0) {
        const bool wrong_view = (view_id % 3) == 2;
        for (const auto &[sid, gt] : surface_class) {
            double probs[kMaxGaussianSemanticClasses] = {0.0};
            if (classes == 1) {
                probs[0] = 1.0;
            } else {
                const double p_gt = wrong_view ? 0.40 : 0.72;
                const double p_neighbor = wrong_view ? 0.46 : 0.24;
                const size_t neighbor = (static_cast<size_t>(gt) + 1 + (view_id % (classes - 1))) % classes;
                probs[gt] = p_gt;
                probs[neighbor] = p_neighbor;
                const double rest = std::max(0.0, 1.0 - p_gt - p_neighbor);
                double other = 0.0;
                for (size_t c = 0; c < classes; ++c) if (c != gt && c != neighbor) other += 1.0;
                for (size_t c = 0; c < classes; ++c) {
                    if (c != gt && c != neighbor) probs[c] = other > 0.0 ? rest / other : 0.0;
                }
            }
            for (size_t c = 0; c < classes; ++c) probs[c] = std::max(1e-4, probs[c]);
            double sum = 0.0;
            for (size_t c = 0; c < classes; ++c) sum += probs[c];
            for (size_t c = 0; c < classes; ++c) probs[c] /= sum;
            GaussianSemanticObservation::ViewObs vo;
            vo.capture = static_cast<uint32_t>(view_id);
            vo.beta = 1.0;
            for (size_t c = 0; c < classes; ++c) {
                vo.probabilities.emplace_back(static_cast<uint16_t>(c), probs[c]);
                SemanticEvidence ev;
                ev.class_id = static_cast<uint16_t>(c);
                ev.log_prob = static_cast<float>(std::log(probs[c]));
                ev.hits = 1;
                frame.semantic_updates.emplace_back(sid, ev);
            }
            auto it = obs_index.find(sid);
            if (it == obs_index.end()) {
                GaussianSemanticObservation so;
                so.surface_id = sid;
                so.gt_class = gt;
                so.views.push_back(vo);
                obs_index[sid] = observations.size();
                observations.push_back(std::move(so));
            } else {
                observations[it->second].views.push_back(vo);
            }
        }
    }
    return frame;
}

} // 匿名命名空间

GaussianBenchmarkInput make_synthetic_semantic_benchmark(size_t semantic_classes) {
    const size_t classes = std::clamp<size_t>(semantic_classes, 1, kMaxGaussianSemanticClasses);
    const auto class_of = [classes](size_t base) {
        return static_cast<uint16_t>(std::min(base, classes - 1));
    };
    std::vector<SynthWall> walls;
    // 封闭房间：后墙 x=2.04、左右墙 y=±1.54、地面 z=0.02、天花板 z=2.02，全部指向房间内部。
    walls.push_back({Eigen::Vector3d(2.04, 0.0, 0.0), Eigen::Vector3d(-1.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 1.0, 0.0), Eigen::Vector3d(0.0, 0.0, 1.0), -1.54, 1.54, 0.02,
                     2.02, class_of(0)});
    walls.push_back({Eigen::Vector3d(0.0, -1.54, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0),
                     Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d(0.0, 0.0, 1.0), -1.54, 2.04, 0.02,
                     2.02, class_of(1)});
    walls.push_back({Eigen::Vector3d(0.0, 1.54, 0.0), Eigen::Vector3d(0.0, -1.0, 0.0),
                     Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d(0.0, 0.0, 1.0), -1.54, 2.04, 0.02,
                     2.02, class_of(1)});
    walls.push_back({Eigen::Vector3d(0.0, 0.0, 0.02), Eigen::Vector3d(0.0, 0.0, 1.0),
                     Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0), -1.54, 2.04, -1.54,
                     1.54, class_of(2)});
    walls.push_back({Eigen::Vector3d(0.0, 0.0, 2.02), Eigen::Vector3d(0.0, 0.0, -1.0),
                     Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0), -1.54, 2.04, -1.54,
                     1.54, class_of(0)});
    struct CameraSpec { Eigen::Vector3d position, target; };
    const CameraSpec base_cams[3] = {
        {Eigen::Vector3d(-0.95, -0.55, 1.25), Eigen::Vector3d(1.95, 0.0, 0.75)},
        {Eigen::Vector3d(-0.85, 0.55, 1.15), Eigen::Vector3d(1.95, 0.10, 0.70)},
        {Eigen::Vector3d(-0.65, 0.0, 1.35), Eigen::Vector3d(1.85, 0.0, 0.55)}};
    const CameraSpec revisit_cams[3] = {
        {Eigen::Vector3d(-1.02, -0.48, 1.28), Eigen::Vector3d(1.95, 0.05, 0.78)},
        {Eigen::Vector3d(-0.92, 0.48, 1.18), Eigen::Vector3d(1.95, 0.05, 0.72)},
        {Eigen::Vector3d(-0.55, 0.05, 1.32), Eigen::Vector3d(1.82, 0.02, 0.60)}};
    const CameraSpec heldout_cams[3] = {
        {Eigen::Vector3d(-0.98, 0.0, 1.30), Eigen::Vector3d(1.95, 0.0, 0.68)},
        {Eigen::Vector3d(-0.78, -0.52, 1.22), Eigen::Vector3d(1.95, 0.12, 0.75)},
        {Eigen::Vector3d(-0.75, 0.50, 1.20), Eigen::Vector3d(1.95, -0.08, 0.72)}};
    GaussianBenchmarkInput input;
    input.name = "synthetic_semantic";
    input.synthetic = true;
    input.semantic_classes = classes;
    std::unordered_map<uint64_t, size_t> obs_index;
    uint64_t view_id = 0;
    uint64_t keyframe_id = 1;
    for (const auto &c : base_cams) {
        input.base_frames.push_back(synth_build_frame(walls, synth_look_at(c.position, c.target), view_id++,
                                                      keyframe_id++, classes, true, true, true, obs_index,
                                                      input.semantic_observations, nullptr));
    }
    for (const auto &c : revisit_cams) {
        input.revisit_frames.push_back(synth_build_frame(walls, synth_look_at(c.position, c.target), view_id++,
                                                         keyframe_id++, classes, true, true, false, obs_index,
                                                         input.semantic_observations, nullptr));
    }
    for (const auto &c : heldout_cams) {
        GaussianEvalView view;
        view.frame = synth_build_frame(walls, synth_look_at(c.position, c.target), view_id++, keyframe_id++,
                                       classes, false, false, false, obs_index, input.semantic_observations,
                                       &view.gt_semantic);
        input.heldout_views.push_back(std::move(view));
    }
    return input;
}

} // 命名空间 embodied_navigation::unified_map
