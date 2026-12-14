#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/ray_traversal.hpp"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "test_surface_observation_test_support.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;
using umc_test::require;
using umc_test::require_near;
using umc_test::require_throws;

namespace {

using Vec = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;

// 构造与 z 轴垂直的 5x5 平面点阵（x/y 覆盖 0.05..0.45），质心为 (0.25, 0.25, z)。
std::vector<Vec> xy_grid(double z) {
    std::vector<Vec> points;
    for (int ix = 0; ix < 5; ++ix) {
        for (int iy = 0; iy < 5; ++iy) {
            points.emplace_back(0.05 + 0.1 * ix, 0.05 + 0.1 * iy, z);
        }
    }
    return points;
}

// 构造紧凑 5x5 平面点阵（x/y 覆盖 0.05..0.21），便于在非恒等旋转后整体落入单个体素。
std::vector<Vec> compact_xy_grid(double z) {
    std::vector<Vec> points;
    for (int ix = 0; ix < 5; ++ix) {
        for (int iy = 0; iy < 5; ++iy) {
            points.emplace_back(0.05 + 0.04 * ix, 0.05 + 0.04 * iy, z);
        }
    }
    return points;
}

// 构造与 x 轴垂直的 5x5 平面点阵（y 覆盖 0.05..0.45，z 覆盖 z0..z0+0.4），质心为 (x, 0.25, z0+0.2)。
std::vector<Vec> yz_grid(double x, double z0) {
    std::vector<Vec> points;
    for (int iy = 0; iy < 5; ++iy) {
        for (int iz = 0; iz < 5; ++iz) {
            points.emplace_back(x, 0.05 + 0.1 * iy, z0 + 0.1 * iz);
        }
    }
    return points;
}

std::vector<Vec> transform_points(const Eigen::Isometry3d &T, const std::vector<Vec> &points) {
    std::vector<Vec> out;
    out.reserve(points.size());
    for (const auto &point : points) {
        out.push_back(T * point);
    }
    return out;
}

// 构造具有严格递增时间/关键帧/扫描序号语义的空观测帧。
ObservationFrameRecord make_timed_frame(uint64_t keyframe_id, uint64_t scan_seq, int64_t stamp_ns) {
    ObservationFrameRecord frame;
    frame.keyframe_id = keyframe_id;
    frame.scan_seq = scan_seq;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = Eigen::Isometry3d::Identity();
    frame.calibration_revision = 1;
    return frame;
}

// 构造含静态激光点与统一表面编号的观测帧；point_W 默认由 T_W_I * point_I 计算。
ObservationFrameRecord make_lidar_frame(uint64_t keyframe_id, uint64_t scan_seq, int64_t stamp_ns,
                                        const std::vector<Vec> &points_I, const Eigen::Isometry3d &T_W_I,
                                        uint64_t surface_id, bool map_lidar_admitted = true) {
    ObservationFrameRecord frame = make_timed_frame(keyframe_id, scan_seq, stamp_ns);
    frame.T_W_I = T_W_I;
    frame.map_lidar_admitted = map_lidar_admitted;
    for (const auto &point_I : points_I) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = surface_id;
        observation.point_I = point_I;
        observation.point_W = T_W_I * point_I;
        observation.is_static = true;
        frame.lidar_points.push_back(observation);
    }
    return frame;
}

void write_text(const std::string &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(out), "无法写入临时文本文件");
    out << text;
    require(static_cast<bool>(out), "写入临时文本文件失败");
}

std::string read_text(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    require(static_cast<bool>(in), "无法读取临时文本文件");
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::string tum_line(double time_s, const Vec &position, double qx, double qy, double qz, double qw) {
    std::ostringstream out;
    out.precision(17);
    out << time_s << ' ' << position.x() << ' ' << position.y() << ' ' << position.z() << ' '
        << qx << ' ' << qy << ' ' << qz << ' ' << qw << '\n';
    return out.str();
}

std::string shell_quote(const std::string &value) {
    const std::string quote(1, '"');
    return quote + value + quote;
}

std::string write_stream(const std::string &tag, const std::vector<ObservationFrameRecord> &frames,
                         bool finish) {
    const std::string path = umc_test::temp_path("eval_cli", tag);
    {
        ObservationStreamWriter writer(path);
        for (const auto &frame : frames) {
            writer.write_frame(frame);
        }
        if (finish) {
            writer.finish();
        }
    }
    return path;
}

int run_stream_cli(const std::filesystem::path &binary, const std::string &stream_path,
                   const std::string &extra_args, const std::string &log_path) {
    const std::string command = shell_quote(binary.string()) + " --stream " +
                                shell_quote(stream_path) + " " + extra_args + " > " +
                                shell_quote(log_path) + " 2>&1";
    return umc_test::run_shell(command);
}

void append_le(std::vector<char> &out, uint64_t value, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) {
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFU));
    }
}

void append_f64(std::vector<char> &out, double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_le(out, bits, 8);
}

void append_isometry_le(std::vector<char> &out, const Eigen::Isometry3d &T) {
    for (int axis = 0; axis < 3; ++axis) {
        append_f64(out, T.translation()[axis]);
    }
    const Eigen::Quaterniond quaternion(T.linear());
    append_f64(out, quaternion.w());
    append_f64(out, quaternion.x());
    append_f64(out, quaternion.y());
    append_f64(out, quaternion.z());
}

// 手工构造 v1 观测流：无帧标记、无 UEOF 流尾、无几何准入与标定字段，仅含一帧一个静态激光点。
std::string write_minimal_v1_stream() {
    const std::string path = umc_test::temp_path("eval_cli", "legacy_v1.umcobs");
    std::vector<char> bytes;
    const std::string magic = "UMCOBS01";
    bytes.insert(bytes.end(), magic.begin(), magic.end());
    append_le(bytes, 1, 4);
    append_le(bytes, 0, 8);
    append_le(bytes, 1, 8);
    append_le(bytes, 0, 8);
    append_isometry_le(bytes, Eigen::Isometry3d::Identity());
    append_isometry_le(bytes, Eigen::Isometry3d::Identity());
    for (double value : {320.0, 320.0, 160.0, 120.0}) {
        append_f64(bytes, value);
    }
    append_le(bytes, 0, 1);
    append_le(bytes, 1, 4);
    append_le(bytes, 0, 8);
    for (double value : {0.25, 0.25, 0.5, 0.25, 0.25, 0.5}) {
        append_f64(bytes, value);
    }
    append_le(bytes, 1, 1);
    append_le(bytes, 0, 4);
    append_le(bytes, 0, 4);
    append_le(bytes, 0, 4);
    append_le(bytes, 0, 4);
    append_le(bytes, 0, 4);
    append_le(bytes, 0, 4);
    umc_test::write_bytes(path, bytes);
    return path;
}

struct DdaSegment {
    VoxelKey key{};
    double enter = 0.0;
    double exit = 0.0;
};

// 收集 DDA 回调并逐段验证：严格 enter < exit、落在 [t_min, t_max]、段端点位于体素内、非截断端点对齐体素边界。
std::vector<DdaSegment> collect_and_check_dda(const Vec &origin, const Vec &direction, double t_min,
                                              double t_max, double vs) {
    std::vector<DdaSegment> segments;
    traverse_ray_voxels_dda(
        origin, direction, t_min, t_max, vs,
        [&](const VoxelKey &key, double seg_enter, double seg_exit) {
            require(seg_enter < seg_exit, "DDA 回调未满足 seg_enter < seg_exit");
            require(seg_enter >= t_min - 1e-9 && seg_exit <= t_max + 1e-9,
                    "DDA 段超出 [t_min, t_max] 范围");
            if (!segments.empty()) {
                require_near(segments.back().exit, seg_enter, 1e-9, "DDA 相邻段不连续");
            }
            const Vec p_enter = origin + seg_enter * direction;
            const Vec p_exit = origin + seg_exit * direction;
            const double low[3] = {static_cast<double>(key.x) * vs,
                                   static_cast<double>(key.y) * vs,
                                   static_cast<double>(key.z) * vs};
            const double high[3] = {static_cast<double>(key.x + 1) * vs,
                                    static_cast<double>(key.y + 1) * vs,
                                    static_cast<double>(key.z + 1) * vs};
            const auto inside = [&](const Vec &point) {
                for (int axis = 0; axis < 3; ++axis) {
                    if (point[axis] < low[axis] - 1e-6 || point[axis] > high[axis] + 1e-6) {
                        return false;
                    }
                }
                return true;
            };
            require(inside(p_enter) && inside(p_exit), "DDA 段端点落在当前体素范围之外");
            const auto on_boundary = [&](const Vec &point) {
                for (int axis = 0; axis < 3; ++axis) {
                    if (std::abs(point[axis] - low[axis]) <= 1e-9 ||
                        std::abs(point[axis] - high[axis]) <= 1e-9) {
                        return true;
                    }
                }
                return false;
            };
            if (seg_enter > t_min + 1e-9) {
                require(on_boundary(p_enter), "DDA 段入口未对齐体素边界");
            }
            if (seg_exit < t_max - 1e-9) {
                require(on_boundary(p_exit), "DDA 段出口未对齐体素边界");
            }
            if (seg_exit - seg_enter > 1e-6) {
                const Vec p_mid = origin + 0.5 * (seg_enter + seg_exit) * direction;
                const VoxelKey mid_key{static_cast<int64_t>(std::floor(p_mid.x() / vs)),
                                       static_cast<int64_t>(std::floor(p_mid.y() / vs)),
                                       static_cast<int64_t>(std::floor(p_mid.z() / vs))};
                require(mid_key == key, "DDA 段中点所在体素与回调键不一致");
            }
            segments.push_back(DdaSegment{key, seg_enter, seg_exit});
            return true;
        });
    if (!segments.empty()) {
        require_near(segments.front().enter, t_min, 1e-9, "DDA 首段未从 t_min 开始");
        require_near(segments.back().exit, t_max, 1e-9, "DDA 末段未覆盖到 t_max");
    }
    return segments;
}

void check_dda_traversal() {
    const auto expect_seg = [](const DdaSegment &seg, int64_t x, int64_t y, int64_t z,
                               double enter, double exit, const std::string &label) {
        require(seg.key == VoxelKey{x, y, z} && std::abs(seg.enter - enter) <= 1e-9 &&
                    std::abs(seg.exit - exit) <= 1e-9,
                label);
    };
    {
        const auto segs = collect_and_check_dda(Vec(-0.2, 0.25, 0.25), Vec(1, 0, 0), 0.0, 1.5, 0.5);
        require(segs.size() == 4, "正向轴向 DDA 段数错误");
        expect_seg(segs[0], -1, 0, 0, 0.0, 0.2, "正向首段键或区间错误");
        expect_seg(segs[1], 0, 0, 0, 0.2, 0.7, "正向第二段键或区间错误");
        expect_seg(segs[2], 1, 0, 0, 0.7, 1.2, "正向第三段键或区间错误");
        expect_seg(segs[3], 2, 0, 0, 1.2, 1.5, "正向末段键或区间错误");
    }
    {
        const auto from_boundary =
            collect_and_check_dda(Vec(1.0, 0.25, 0.25), Vec(-1, 0, 0), 0.0, 1.2, 0.5);
        require(from_boundary.size() == 3, "负向边界起点 DDA 段数错误");
        expect_seg(from_boundary[0], 1, 0, 0, 0.0, 0.5, "负向边界起点首段未跳过零长度体素");
        expect_seg(from_boundary[1], 0, 0, 0, 0.5, 1.0, "负向第二段错误");
        expect_seg(from_boundary[2], -1, 0, 0, 1.0, 1.2, "负向末段错误");
        const auto from_inside =
            collect_and_check_dda(Vec(1.2, 0.25, 0.25), Vec(-1, 0, 0), 0.0, 1.3, 0.5);
        require(from_inside.size() == 4, "负向内部起点 DDA 段数错误");
        expect_seg(from_inside[0], 2, 0, 0, 0.0, 0.2, "负向内部首段错误");
        expect_seg(from_inside[3], -1, 0, 0, 1.2, 1.3, "负向内部末段错误");
    }
    {
        const auto segs =
            collect_and_check_dda(Vec(0.1, 0.1, 0.1), Vec(1, 1, 0).normalized(), 0.0, 2.0, 0.5);
        require(segs.size() == 4, "双轴同步穿越 DDA 段数错误");
        for (size_t i = 0; i < segs.size(); ++i) {
            require(segs[i].key.z == 0 && segs[i].key.x == static_cast<int64_t>(i) &&
                        segs[i].key.y == static_cast<int64_t>(i),
                    "双轴同步穿越体素键未沿对角线推进");
        }
    }
    {
        const auto segs =
            collect_and_check_dda(Vec(0.25, 0.25, 0.25), Vec(1, 1, 1).normalized(), 0.0, 2.0, 0.5);
        require(segs.size() == 3, "三轴同步穿越 DDA 段数错误");
        for (const auto &seg : segs) {
            require(seg.key.x == seg.key.y && seg.key.y == seg.key.z,
                    "三轴同步穿越体素键未沿对角线推进");
        }
        const auto mixed = collect_and_check_dda(
            Vec(1.4, -0.2, 0.9), Vec(-1.0, -1.0, -2.0).normalized(), 0.3, 1.8, 0.5);
        require(mixed.size() >= 5, "混合斜射线 DDA 覆盖不足");
    }
    {
        const auto segs = collect_and_check_dda(Vec(-0.2, 0.25, 0.25), Vec(1, 0, 0), 0.4, 1.0, 0.5);
        require(segs.size() == 2, "子区间 DDA 段数错误");
        expect_seg(segs[0], 0, 0, 0, 0.4, 0.7, "子区间首段错误");
        expect_seg(segs[1], 1, 0, 0, 0.7, 1.0, "子区间末段错误");
    }
    {
        size_t calls = 0;
        traverse_ray_voxels_dda(Vec(-0.2, 0.25, 0.25), Vec(1, 0, 0), 0.0, 1.5, 0.5,
                                [&](const VoxelKey &, double, double) {
                                    ++calls;
                                    return false;
                                });
        require(calls == 1, "DDA 访问者返回 false 后未提前终止");
        calls = 0;
        const auto visitor = [&](const VoxelKey &, double, double) {
            ++calls;
            return true;
        };
        traverse_ray_voxels_dda(Vec::Zero(), Vec(1, 0, 0), 1.0, 1.0, 0.5, visitor);
        traverse_ray_voxels_dda(Vec::Zero(), Vec(1, 0, 0), 2.0, 1.0, 0.5, visitor);
        traverse_ray_voxels_dda(Vec::Zero(), Vec::Zero(), 0.0, 1.0, 0.5, visitor);
        traverse_ray_voxels_dda(Vec::Zero(), Vec(1, 0, 0), 0.0, 1.0, 0.0, visitor);
        require(calls == 0, "非法 DDA 输入不应触发回调");
    }
}

void check_clearance_dda_and_long_plane_guard() {
    SurfaceLedgerConfig ledger_config;
    ledger_config.map_config.voxel_size_m = 0.5;
    ledger_config.map_config.active_min_hits = 1;
    ledger_config.map_config.verify_min_hits = 1;
    ledger_config.map_config.verify_span_ns = 0;
    const UnifiedMapConfig &map_config = ledger_config.map_config;
    UnifiedSurfaceLedger ledger(ledger_config);

    // 表面 A：平面 x=1.47，质心位于体素 (2,0,0)；表面 B：平面 x=1.4125，质心位于体素 (2,0,1)。
    const VoxelKey key_a{2, 0, 0};
    const uint64_t surface_a = encode_surface_id(key_a, 0);
    (void)ledger.ingest_observation_frame(
        umc_test::make_plane_frame(1, 0, yz_grid(1.47, 0.05), surface_a));
    const VoxelKey key_b{2, 0, 1};
    const uint64_t surface_b = encode_surface_id(key_b, 1);
    (void)ledger.ingest_observation_frame(
        umc_test::make_plane_frame(2, 100000000LL, yz_grid(1.4125, 0.55), surface_b));
    // 表面 C：平面 x=2.38，质心位于体素 (4,1,0)，沿短弦方向更远处形成第二个真实穿空命中。
    std::vector<Vec> points_c;
    for (int iy = 0; iy < 5; ++iy) {
        for (int iz = 0; iz < 5; ++iz) {
            points_c.emplace_back(2.38, 0.72 + 0.06 * iy, 0.05 + 0.1 * iz);
        }
    }
    const VoxelKey key_c{4, 1, 0};
    const uint64_t surface_c = encode_surface_id(key_c, 0);
    (void)ledger.ingest_observation_frame(
        umc_test::make_plane_frame(3, 200000000LL, points_c, surface_c));
    FusedSurfaceEstimate est_a;
    FusedSurfaceEstimate est_b;
    require(ledger.lookup_surface(surface_a, est_a) && est_a.plane_valid && !est_a.needs_split,
            "表面 A 未建立有效平面");
    require(ledger.lookup_surface(surface_b, est_b) && est_b.plane_valid && !est_b.needs_split,
            "表面 B 未建立有效平面");
    const auto voxel_a_ids = ledger.surfaces_in_voxel(key_a);
    require(std::find(voxel_a_ids.begin(), voxel_a_ids.end(), surface_a) != voxel_a_ids.end(),
            "台账体素索引未登记表面 A");
    const auto voxel_b_ids = ledger.surfaces_in_voxel(key_b);
    require(std::find(voxel_b_ids.begin(), voxel_b_ids.end(), surface_b) != voxel_b_ids.end(),
            "台账体素索引未登记槽位 1 表面 B");
    FusedSurfaceEstimate est_c;
    require(ledger.lookup_surface(surface_c, est_c) && est_c.plane_valid && !est_c.needs_split,
            "表面 C 未建立有效平面");
    const auto clearance_ok = [&](const FusedSurfaceEstimate &surface, const VoxelKey &key,
                                  const Vec &origin, const Vec &dir, double enter, double exit,
                                  double measured_range, double *out_t_plane = nullptr) {
        return test_ray_voxel_surface_clearance(
            surface, key, origin, dir, enter, exit, map_config.voxel_size_m,
            map_config.min_clear_range_m, measured_range - map_config.occlusion_margin_m,
            measured_range, map_config.occlusion_margin_m, map_config.min_pass_cos, out_t_plane);
    };

    // 斜射线短弦：方向 (1,1,0)/sqrt(2)，实测 3m；在 (2,0,0) 内的弦长约 0.0707m，平面交点恰在格内。
    const Vec origin_short(0.45, -1.0, 0.25);
    const Vec dir_short = Vec(1.0, 1.0, 0.0).normalized();
    const double measured_short = 3.0;
    const Vec hit_short = origin_short + measured_short * dir_short;
    const auto short_segments = collect_and_check_dda(
        origin_short, dir_short, map_config.min_clear_range_m,
        measured_short - map_config.occlusion_margin_m, map_config.voxel_size_m);
    const auto short_it = std::find_if(short_segments.begin(), short_segments.end(),
                                       [](const DdaSegment &seg) { return seg.key == VoxelKey{2, 0, 0}; });
    require(short_it != short_segments.end(), "斜射线短弦未经过候选体素 (2,0,0)");
    require(short_it->exit - short_it->enter < 0.12, "斜射线在候选体素内并非短弦");
    const auto cleared_short = find_cleared_surfaces_dda(ledger, origin_short, hit_short, map_config);
    require(cleared_short.size() == 2 && cleared_short[0].surface_id == surface_a &&
                cleared_short[0].voxel_key == key_a && cleared_short[1].surface_id == surface_c &&
                cleared_short[1].voxel_key == key_c,
            "斜射线短弦未按 t_plane 升序收集全部真实穿空命中或误报候选体素外表面");
    require(cleared_short[0].t_plane < cleared_short[1].t_plane,
            "多表面穿空命中未按 t_plane 升序排列");
    const double expected_t_short = (1.47 - origin_short.x()) / dir_short.x();
    require_near(cleared_short[0].t_plane, expected_t_short, 1e-9, "短弦命中 t_plane 计算错误");
    require_near(cleared_short[1].t_plane, (2.38 - origin_short.x()) / dir_short.x(), 1e-9,
                 "远端表面穿空 t_plane 计算错误");
    double out_t_plane = 0.0;
    require(clearance_ok(est_a, key_a, origin_short, dir_short, short_it->enter, short_it->exit,
                         measured_short, &out_t_plane),
            "短弦段内经精确平面求交未判定为穿空");
    require_near(out_t_plane, expected_t_short, 1e-9, "净空判定输出 t_plane 错误");
    require(!clearance_ok(est_a, key_a, origin_short, dir_short, short_it->exit, short_it->enter,
                          measured_short),
            "seg_enter > seg_exit 未返回 false");
    require(!clearance_ok(est_a, key_a, origin_short, dir_short, short_it->enter, short_it->enter,
                          measured_short),
            "seg_enter == seg_exit 未返回 false");
    require(!clearance_ok(est_a, key_a, origin_short, dir_short, map_config.min_clear_range_m,
                          short_it->enter, measured_short),
            "平面交点落在体素段外仍判定穿空");
    require(!clearance_ok(est_a, key_a, origin_short, dir_short, short_it->enter, short_it->exit,
                          expected_t_short + map_config.occlusion_margin_m - 1e-7),
            "遮挡安全余量不足仍判定穿空");
    require(!clearance_ok(est_a, key_a, origin_short, Vec(0.1, 1.0, 0.0).normalized(),
                          short_it->enter, short_it->exit, measured_short),
            "掠射角低于 min_pass_cos 仍判定穿空");
    FusedSurfaceEstimate invalid_plane = est_a;
    invalid_plane.plane_valid = false;
    require(!clearance_ok(invalid_plane, key_a, origin_short, dir_short, short_it->enter,
                          short_it->exit, measured_short),
            "平面无效仍判定穿空");
    FusedSurfaceEstimate split_surface = est_a;
    split_surface.needs_split = true;
    require(!clearance_ok(split_surface, key_a, origin_short, dir_short, short_it->enter,
                          short_it->exit, measured_short),
            "待分裂表面仍判定穿空");

    // 长距离无限平面交点落在候选体素外：射线穿过表面 B 所在体素，但平面交点已落到相邻体素，不得误清空。
    const Vec origin_long(1.0, -1.0, 0.75);
    const Vec dir_long(0.25, std::sqrt(1.0 - 0.0625), 0.0);
    const double measured_long = 2.0;
    const Vec hit_long = origin_long + measured_long * dir_long;
    const auto long_segments = collect_and_check_dda(
        origin_long, dir_long, map_config.min_clear_range_m,
        measured_long - map_config.occlusion_margin_m, map_config.voxel_size_m);
    const auto long_it = std::find_if(long_segments.begin(), long_segments.end(),
                                      [](const DdaSegment &seg) { return seg.key == VoxelKey{2, 0, 1}; });
    require(long_it != long_segments.end(), "长距离对照射线未经过表面 B 所在体素");
    const Vec expected_hit_long =
        origin_long + ((1.4125 - origin_long.x()) / dir_long.x()) * dir_long;
    require(expected_hit_long.y() > 0.5 + 1e-3, "长距离对照构造的平面交点未落在候选体素之外");
    require(!clearance_ok(est_b, key_b, origin_long, dir_long, 1.0, 2.0, measured_long),
            "无限平面交点落在候选体素之外仍被判定穿空");
    const auto cleared_long = find_cleared_surfaces_dda(ledger, origin_long, hit_long, map_config);
    require(cleared_long.empty(), "长距离无限平面交点位于候选体素外时误生成穿空命中");
}

void check_rotated_ref_pose_dda_reintersection() {
    const std::vector<Vec> reference_points = compact_xy_grid(0.5);
    const Vec centroid_I(0.13, 0.13, 0.5);
    const Eigen::Matrix3d R_ref =
        (Eigen::AngleAxisd(0.7, Vec::UnitZ()) * Eigen::AngleAxisd(0.35, Vec::UnitX()))
            .toRotationMatrix();
    const Vec target_ref(1.25, 1.25, 1.25);
    Eigen::Isometry3d T_ref = Eigen::Isometry3d::Identity();
    T_ref.linear() = R_ref;
    T_ref.translation() = target_ref - R_ref * centroid_I;
    const Eigen::Matrix3d R_online = Eigen::AngleAxisd(0.25, Vec::UnitY()).toRotationMatrix();
    const Vec target_online(0.25, 0.25, 0.75);
    Eigen::Isometry3d T_online = Eigen::Isometry3d::Identity();
    T_online.linear() = R_online;
    T_online.translation() = target_online - R_online * centroid_I;
    const std::vector<Vec> online_points = transform_points(T_online, reference_points);
    const uint64_t online_surface_id = encode_surface_id_from_point(online_points.front(), 0.5, 1);
    require(encode_surface_id_from_point(online_points.back(), 0.5, 1) == online_surface_id &&
                (online_surface_id >> 60) == 1U,
            "旋转重求交用例的在线槽位 1 点未落在同一体素");

    PredictionEvalConfig config;
    config.warmup_frames = 3;
    config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
    config.ledger_config.map_config.verify_min_hits = 3;
    config.ledger_config.map_config.verify_span_ns = 0;
    config.ledger_config.map_config.dispute_passes = 1;
    config.ledger_config.map_config.archive_passes = 2;
    std::vector<ObservationFrameRecord> frames;
    std::vector<Eigen::Isometry3d> reference_poses;
    for (int i = 0; i < 3; ++i) {
        frames.push_back(make_lidar_frame(static_cast<uint64_t>(i + 1), static_cast<uint64_t>(i),
                                          static_cast<int64_t>(i) * 100000000LL, reference_points,
                                          T_online, online_surface_id, true));
        reference_poses.push_back(T_ref);
    }
    ObservationFrameRecord ray_frame = make_timed_frame(4, 3, 300000000LL);
    ray_frame.T_W_I = T_online;
    ray_frame.map_lidar_admitted = false;
    RawRayEvidence ray;
    ray.keyframe_id = 4;
    ray.surface_id = online_surface_id;
    ray.stamp_ns = ray_frame.stamp_ns;
    ray.origin_I = Vec(0.13, 0.13, -1.0);
    ray.hit_point_I = Vec(0.13, 0.13, 2.0);
    ray.is_hit = false;
    ray_frame.rays.push_back(ray);
    frames.push_back(std::move(ray_frame));
    reference_poses.push_back(T_ref);
    const PredictionEvalMetrics metrics =
        HeldOutPredictionEvaluator(config).evaluate_stream(frames, &reference_poses);
    require(metrics.frames_evaluated == 1 && metrics.final_lifecycle.keyframes == 4,
            "旋转参考位姿重求交用例帧计数错误");
    require(metrics.final_lifecycle.verified == 0 && metrics.final_lifecycle.disputed == 1 &&
                metrics.final_lifecycle.archived == 0,
            "旋转参考位姿下自由射线未精确重求交使表面进入 Disputed");
}

void check_slot1_online_ref_and_visual() {
    const std::vector<Vec> plane_points = compact_xy_grid(0.5);
    const Vec centroid_I(0.13, 0.13, 0.5);
    const Eigen::Matrix3d R_online = Eigen::AngleAxisd(0.25, Vec::UnitY()).toRotationMatrix();
    const Vec target_online(0.25, 0.25, 0.75);
    Eigen::Isometry3d T_online = Eigen::Isometry3d::Identity();
    T_online.linear() = R_online;
    T_online.translation() = target_online - R_online * centroid_I;
    const Eigen::Matrix3d R_ref =
        (Eigen::AngleAxisd(0.7, Vec::UnitZ()) * Eigen::AngleAxisd(0.35, Vec::UnitX()))
            .toRotationMatrix();
    const Vec target_ref(1.25, 1.25, 1.25);
    Eigen::Isometry3d T_ref = Eigen::Isometry3d::Identity();
    T_ref.linear() = R_ref;
    T_ref.translation() = target_ref - R_ref * centroid_I;
    const std::vector<Vec> online_points = transform_points(T_online, plane_points);
    const uint64_t online_slot1_id = encode_surface_id_from_point(online_points.front(), 0.5, 1);
    require(encode_surface_id_from_point(online_points.back(), 0.5, 1) == online_slot1_id,
            "槽位 1 在线点未落在同一体素");
    require((online_slot1_id >> 60) == 1U, "槽位 1 表面编号高位错误");

    PredictionEvalConfig config;
    config.warmup_frames = 1;
    config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
    config.ledger_config.map_config.active_min_hits = 1;
    config.ledger_config.map_config.verify_min_hits = 1;
    config.ledger_config.map_config.verify_span_ns = 0;
    std::vector<ObservationFrameRecord> online_frames;
    std::vector<Eigen::Isometry3d> reference_poses;
    for (int i = 0; i < 2; ++i) {
        online_frames.push_back(make_lidar_frame(
            static_cast<uint64_t>(i + 1), static_cast<uint64_t>(i),
            static_cast<int64_t>(i) * 100000000LL, plane_points, T_online, online_slot1_id, true));
        reference_poses.push_back(T_ref);
    }
    const PredictionEvalMetrics online_metrics =
        HeldOutPredictionEvaluator(config).evaluate_stream(online_frames);
    require(online_metrics.lidar_total_probes == plane_points.size() &&
                online_metrics.lidar_matched_probes == plane_points.size(),
            "槽位 1 表面在在线位姿下未全匹配");
    require(online_metrics.scorable && std::isfinite(online_metrics.e_prediction_joint) &&
                online_metrics.e_prediction_joint < 1e-6,
            "槽位 1 表面在线位姿联合代价异常");
    const PredictionEvalMetrics ref_metrics =
        HeldOutPredictionEvaluator(config).evaluate_stream(online_frames, &reference_poses);
    require(ref_metrics.lidar_total_probes == plane_points.size() &&
                ref_metrics.lidar_matched_probes == plane_points.size(),
            "槽位 1 表面在非恒等旋转参考位姿下未全匹配");
    require(ref_metrics.scorable && std::isfinite(ref_metrics.e_prediction_joint) &&
                ref_metrics.e_prediction_joint < 1e-6 && ref_metrics.final_lifecycle.verified == 1,
            "槽位 1 表面参考位姿联合代价或生命周期异常");

    // 槽位 1 视觉探针：在线位姿下同格重投影不得误计跨格，验证 center_surface_id 保留原槽位。
    const VoxelKey wall_key{0, 0, 4};
    const uint64_t wall_slot1 = encode_surface_id(wall_key, 1);
    ObservationFrameRecord wall_frame =
        umc_test::make_plane_frame(1, 0, xy_grid(2.1), wall_slot1);
    VisualPatchObservation patch;
    patch.surface_id = wall_slot1;
    patch.visual_point_id = 7;
    patch.keyframe_id = 1;
    patch.point_W = Vec(0.25, 0.25, 2.1);
    patch.normal_W = Vec(0.0, 0.0, 1.0);
    patch.uv_px = Vec2(80.0 * 0.25 / 2.1 + 50.0, 80.0 * 0.25 / 2.1 + 50.0);
    patch.fx = 80.0;
    patch.fy = 80.0;
    patch.cx = 50.0;
    patch.cy = 50.0;
    patch.T_C_W = Eigen::Isometry3d::Identity();
    patch.intensity_sigma = 4.0;
    patch.patch_side = 8;
    patch.ref_patch.assign(64, 128.0F);
    wall_frame.visual_patches.push_back(patch);
    ObservationFrameRecord visual_frame = umc_test::make_plane_frame(2, 100000000LL, {}, 0);
    visual_frame.has_camera = true;
    visual_frame.fx = 80.0;
    visual_frame.fy = 80.0;
    visual_frame.cx = 50.0;
    visual_frame.cy = 50.0;
    visual_frame.T_C_W = Eigen::Isometry3d::Identity();
    visual_frame.heldout_gray_image.width = 100;
    visual_frame.heldout_gray_image.height = 100;
    visual_frame.heldout_gray_image.intensities.assign(10000, 128.0F);
    const PredictionEvalMetrics visual_metrics =
        HeldOutPredictionEvaluator(config).evaluate_stream({wall_frame, visual_frame});
    require(visual_metrics.visual_total_probes == 1 && visual_metrics.visual_matched_probes == 1,
            "槽位 1 表面视觉探针未命中");
    require(visual_metrics.visual_tracks_evaluated == 1 &&
                visual_metrics.visual_tracks_cross_voxel == 0 &&
                visual_metrics.visual_reassociation_cross_voxel_pct == 0.0,
            "槽位 1 视觉跨格判定未保留原槽位");
    require(visual_metrics.scorable && std::isfinite(visual_metrics.e_prediction_joint) &&
                visual_metrics.e_prediction_joint < 1e-6,
            "槽位 1 视觉联合代价异常");
}

void check_truncated_joint_cost() {
    const std::vector<Vec> plane_points = xy_grid(0.5);
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.5), 0.5, 0);
    const auto run_probe = [&](const Vec &probe) {
        PredictionEvalConfig config;
        config.warmup_frames = 1;
        config.lidar_sigma_floor_m = 0.05;
        config.ledger_config.map_config.active_min_hits = 1;
        config.ledger_config.map_config.verify_min_hits = 1;
        config.ledger_config.map_config.verify_span_ns = 0;
        const ObservationFrameRecord frame0 =
            umc_test::make_plane_frame(1, 0, plane_points, surface_id);
        ObservationFrameRecord frame1 = make_lidar_frame(2, 2, 100000000LL, {probe},
                                                         Eigen::Isometry3d::Identity(), surface_id);
        return HeldOutPredictionEvaluator(config).evaluate_stream({frame0, frame1});
    };
    const PredictionEvalMetrics m010 = run_probe(Vec(0.25, 0.25, 0.60));
    const PredictionEvalMetrics m020 = run_probe(Vec(0.25, 0.25, 0.70));
    const PredictionEvalMetrics m029 = run_probe(Vec(0.25, 0.25, 0.79));
    const PredictionEvalMetrics m_miss = run_probe(Vec(2.25, 0.25, 0.50));
    require(m010.lidar_total_probes == 1 && m010.lidar_matched_probes == 1 &&
                m020.lidar_matched_probes == 1 && m029.lidar_matched_probes == 1 &&
                m_miss.lidar_total_probes == 1 && m_miss.lidar_matched_probes == 0,
            "截断联合代价探针匹配计数错误");
    require(m010.scorable && m020.scorable && m029.scorable && m_miss.scorable,
            "截断联合代价探针未计分为可评分");
    require(m010.lidar_nis_mean < m020.lidar_nis_mean && m020.lidar_nis_mean < 25.0,
            "未截断 NIS 未随法向残差单调上升");
    require(m029.lidar_nis_mean > 25.0, "0.29m 残差的 lidar_nis_mean 不应被截断");
    require_near(m010.e_prediction_joint, m010.lidar_nis_mean, 1e-12,
                 "低于截断阈值时联合代价应等于未截断 NIS");
    require_near(m020.e_prediction_joint, m020.lidar_nis_mean, 1e-12,
                 "低于截断阈值时 0.20m 联合代价应等于未截断 NIS");
    require_near(m029.e_prediction_joint, 25.0, 1e-12, "0.29m 高 NIS 探针未被截断为 25");
    require_near(m_miss.e_prediction_joint, 25.0, 1e-12, "完全脱格探针惩罚应为 25");
    require(m010.e_prediction_joint < m020.e_prediction_joint &&
                m020.e_prediction_joint < m_miss.e_prediction_joint &&
                m029.e_prediction_joint == m_miss.e_prediction_joint,
            "截断联合代价未保持 0.10m < 0.20m < 完全脱格 == 0.29m 的单调一致");
    require(m029.e_prediction_joint < m029.lidar_nis_mean,
            "0.29m 截断联合代价不应超过未截断 NIS 均值");
}

void check_strict_temporal_validation() {
    PredictionEvalConfig config;
    config.warmup_frames = 0;
    const HeldOutPredictionEvaluator evaluator(config);
    const auto frame = [](uint64_t keyframe_id, uint64_t scan_seq, int64_t stamp_ns) {
        return make_timed_frame(keyframe_id, scan_seq, stamp_ns);
    };
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(1, 0, 100), frame(2, 1, 100)});
    }, "重复时间戳未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(1, 0, 200), frame(2, 1, 100)});
    }, "倒序时间戳未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(1, 5, 100), frame(2, 5, 200)});
    }, "重复 scan_seq 未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(1, 5, 100), frame(2, 4, 200)});
    }, "倒序 scan_seq 未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(1, 5, 100), frame(2, 0, 200)});
    }, "非零 scan_seq 之后归零未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(5, 0, 100), frame(4, 1, 200)});
    }, "倒序非零关键帧未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(3, 0, 100), frame(3, 1, 200)});
    }, "重复非零关键帧未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream({frame(1, 0, 100), frame(2, 0, 200), frame(3, 1, 300)});
    }, "重复前导零 scan_seq 未拒绝");
    require_throws<std::invalid_argument>([&]() {
        (void)evaluator.evaluate_stream(
            {frame(1, 0, 100), frame(2, 0, 200), frame(3, 0, 300)});
    }, "全零重复 scan_seq 未拒绝");
    const PredictionEvalMetrics ok = evaluator.evaluate_stream(
        {frame(1, 0, 100), frame(2, 1, 200), frame(3, 2, 300)});
    require(ok.frames_evaluated == 3 && !ok.scorable && ok.e_prediction_joint == 0.0,
            "合法时序或空探针 scorable 语义错误");
}

void check_cli_reference_and_temporal_guards(const std::string &argv0) {
    const auto eval_exe = umc_test::eval_binary_path(argv0);
    require(std::filesystem::exists(eval_exe), "评测可执行文件不存在");
    const std::string log_path = umc_test::temp_path("eval_cli", "reference_guard.log");
    const std::string obs_01 =
        write_stream("obs_0_1s.umcobs", {make_timed_frame(1, 0, 100000000LL)}, true);
    const std::string obs_2s =
        write_stream("obs_2s.umcobs", {make_timed_frame(1, 0, 2000000000LL)}, true);

    const std::string disorder_tum = umc_test::temp_path("eval_cli", "disorder.tum");
    write_text(disorder_tum, tum_line(1.0, Vec::Zero(), 0, 0, 0, 1) +
                                 tum_line(0.5, Vec::Zero(), 0, 0, 0, 1));
    require(run_stream_cli(eval_exe, obs_01, "--ref-tum " + shell_quote(disorder_tum), log_path) != 0,
            "CLI 未拒绝乱序 TUM 参考轨迹");
    const std::string duplicate_tum = umc_test::temp_path("eval_cli", "duplicate.tum");
    write_text(duplicate_tum, tum_line(0.5, Vec::Zero(), 0, 0, 0, 1) +
                                  tum_line(0.5, Vec::Zero(), 0, 0, 0, 1));
    require(run_stream_cli(eval_exe, obs_01, "--ref-tum " + shell_quote(duplicate_tum), log_path) != 0,
            "CLI 未拒绝重复时间戳 TUM 参考轨迹");

    const std::string gap_tum = umc_test::temp_path("eval_cli", "gap_497s.tum");
    write_text(gap_tum, tum_line(0.0, Vec::Zero(), 0, 0, 0, 1) +
                            tum_line(497.0, Vec(1, 0, 0), 0, 0, 0, 1));
    require(run_stream_cli(eval_exe, obs_01, "--ref-tum " + shell_quote(gap_tum), log_path) != 0,
            "CLI 未拒绝 497s 空洞插值");
    require(run_stream_cli(eval_exe, obs_01,
                           "--ref-tum " + shell_quote(gap_tum) + " --max-ref-gap-s 500",
                           log_path) == 0,
            "放宽 --max-ref-gap-s 后 497s 采样跨度仍被拒绝");
    const std::string gap_json = read_text(log_path);
    require(gap_json.find("\"frames_evaluated\":0") != std::string::npos &&
                gap_json.find("\"scorable\":false") != std::string::npos &&
                gap_json.find("\"e_prediction_joint\":null") != std::string::npos,
            "CLI 成功路径未输出兼容 JSON 指标");

    const std::string moving_tum = umc_test::temp_path("eval_cli", "moving.tum");
    write_text(moving_tum, tum_line(0.0, Vec::Zero(), 0, 0, 0, 1) +
                               tum_line(1.0, Vec(1, 0, 0), 0, 0, 0, 1));
    require(run_stream_cli(eval_exe, obs_01,
                           "--ref-tum " + shell_quote(moving_tum) + " --allow-constant-ref",
                           log_path) != 0,
            "非常量参考轨迹未被 --allow-constant-ref 校验拒绝");

    const std::string constant_tum = umc_test::temp_path("eval_cli", "constant.tum");
    const double q = std::sqrt(0.5);
    const Vec constant_position(0.25, -0.5, 1.0);
    write_text(constant_tum, tum_line(0.0, constant_position, 0, 0, q, q) +
                                 tum_line(1.0, constant_position, 0, 0, q, q));
    require(run_stream_cli(eval_exe, obs_2s, "--ref-tum " + shell_quote(constant_tum), log_path) != 0,
            "未启用 --allow-constant-ref 时覆盖范围外观测未被拒绝");
    require(run_stream_cli(eval_exe, obs_2s,
                           "--ref-tum " + shell_quote(constant_tum) + " --allow-constant-ref",
                           log_path) == 0,
            "真实恒定参考轨迹搭配 --allow-constant-ref 未通过");
    const std::string constant_json = read_text(log_path);
    require(constant_json.find("\"frames_evaluated\":0") != std::string::npos &&
                constant_json.find("\"scorable\":false") != std::string::npos,
            "恒定参考轨迹通过后未输出兼容 JSON 指标");
}

void check_cli_stream_footer_and_legacy_v1(const std::string &argv0) {
    const auto eval_exe = umc_test::eval_binary_path(argv0);
    require(std::filesystem::exists(eval_exe), "评测可执行文件不存在");
    const std::string log_path = umc_test::temp_path("eval_cli", "stream_cli.log");
    const std::string unfinished =
        write_stream("unfinished.umcobs", {make_timed_frame(1, 0, 0)}, false);
    require(run_stream_cli(eval_exe, unfinished, "", log_path) != 0,
            "CLI 未拒绝缺少 UEOF 流尾的未完成观测流");
    require(run_stream_cli(eval_exe, unfinished, "--allow-legacy-v1", log_path) != 0,
            "--allow-legacy-v1 不应放行缺少流尾的 v2 观测流");

    const std::string v1_path = write_minimal_v1_stream();
    require(run_stream_cli(eval_exe, v1_path, "", log_path) != 0,
            "CLI 默认未拒绝 v1 旧版观测流");
    require(run_stream_cli(eval_exe, v1_path, "--allow-legacy-v1 --warmup 0", log_path) == 0,
            "CLI --allow-legacy-v1 未成功读取 v1 观测流");
    const std::string v1_json = read_text(log_path);
    require(v1_json.find("\"frames_evaluated\":1") != std::string::npos &&
                v1_json.find("\"lidar_total_probes\":1") != std::string::npos &&
                v1_json.find("\"lidar_matched_probes\":0") != std::string::npos &&
                v1_json.find("\"scorable\":true") != std::string::npos &&
                v1_json.find("\"e_prediction_joint\":25") != std::string::npos,
            "CLI 读取 v1 观测流后未输出预期指标 JSON");

    const std::vector<Eigen::Isometry3d> *no_reference = nullptr;
    require_throws<std::runtime_error>([&]() {
        (void)HeldOutPredictionEvaluator(PredictionEvalConfig{})
            .evaluate_stream_file(v1_path, no_reference, nullptr);
    }, "evaluate_stream_file 默认未拒绝 v1 观测流");
    PredictionEvalConfig legacy_config;
    legacy_config.warmup_frames = 0;
    legacy_config.allow_legacy_v1 = true;
    const PredictionEvalMetrics legacy_metrics =
        HeldOutPredictionEvaluator(legacy_config).evaluate_stream_file(v1_path, no_reference, nullptr);
    require(legacy_metrics.frames_evaluated == 1 && legacy_metrics.lidar_total_probes == 1 &&
                legacy_metrics.lidar_matched_probes == 0 && legacy_metrics.scorable,
            "配置 allow_legacy_v1 未生效");
    const PredictionEvalMetrics legacy_metrics_arg =
        HeldOutPredictionEvaluator(PredictionEvalConfig{})
            .evaluate_stream_file(v1_path, no_reference, nullptr, true);
    require(legacy_metrics_arg.frames_evaluated == 0,
            "参数 allow_legacy_v1 未生效或默认预热未跳过首帧");
}

void check_cli_negative_options(const std::string &argv0) {
    const auto eval_exe = umc_test::eval_binary_path(argv0);
    require(std::filesystem::exists(eval_exe), "评测可执行文件不存在");
    const std::string log_path = umc_test::temp_path("eval_cli", "negative_cli.log");
    const std::string real_stream =
        write_stream("real_finished.umcobs", {make_timed_frame(1, 0, 0)}, true);
    require(std::filesystem::exists(real_stream), "真实观测流夹具未写入");
    for (const std::string &args : {std::string("--warmup -1"), std::string("--stride -1"),
                                    std::string("--max-ref-gap-s -1")}) {
        require(run_stream_cli(eval_exe, real_stream, args, log_path) != 0,
                "CLI 负参数未被拒绝: " + args);
    }
    for (const std::string &args :
         {std::string("--max-ref-gap-s 0"), std::string("--max-ref-gap-s nan"),
          std::string("--max-ref-gap-s inf"), std::string("--max-ref-gap-s abc"),
          std::string("--max-surfaces -1"), std::string("--retain-radius-m -0.5"),
          std::string("--retain-radius-m nan")}) {
        require(run_stream_cli(eval_exe, real_stream, args, log_path) != 0,
                "CLI 非法数值参数未被拒绝: " + args);
    }
    require(run_stream_cli(eval_exe, real_stream,
                           "--max-ref-gap-s 0.25 --max-surfaces 128 --retain-radius-m 8.0 "
                           "--warmup 1 --stride 1 --filter verified_or_active --allow-legacy-v1",
                           log_path) == 0,
            "CLI 合法新参数组合未正常通过");
    const std::string ok_json = read_text(log_path);
    require(ok_json.find("\"frames_evaluated\":0") != std::string::npos &&
                ok_json.find("\"scorable\":false") != std::string::npos,
            "CLI 新参数通过后未输出兼容 JSON");
}

} // 匿名命名空间

void run_unified_surface_observation_eval_tests(const std::string &argv0) {
    check_dda_traversal();
    check_clearance_dda_and_long_plane_guard();
    check_rotated_ref_pose_dda_reintersection();
    check_slot1_online_ref_and_visual();
    check_truncated_joint_cost();
    check_strict_temporal_validation();
    check_cli_reference_and_temporal_guards(argv0);
    check_cli_stream_footer_and_legacy_v1(argv0);
    check_cli_negative_options(argv0);
}
