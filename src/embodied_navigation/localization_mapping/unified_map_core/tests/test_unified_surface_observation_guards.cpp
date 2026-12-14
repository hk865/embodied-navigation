#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "test_surface_observation_test_support.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using embodied_navigation::unified_map::BackendDeltaProposal;
using embodied_navigation::unified_map::build_keyframe_batch;
using embodied_navigation::unified_map::encode_surface_id;
using embodied_navigation::unified_map::encode_surface_id_from_point;
using embodied_navigation::unified_map::FusedSurfaceEstimate;
using embodied_navigation::unified_map::HeldOutPredictionEvaluator;
using embodied_navigation::unified_map::LifecycleState;
using embodied_navigation::unified_map::ObservationFrameRecord;
using embodied_navigation::unified_map::ObservationStreamReader;
using embodied_navigation::unified_map::ObservationStreamWriter;
using embodied_navigation::unified_map::ObservationStreamWriterOptions;
using embodied_navigation::unified_map::PredictionEvalConfig;
using embodied_navigation::unified_map::PredictionEvalMetrics;
using embodied_navigation::unified_map::RawRayEvidence;
using embodied_navigation::unified_map::ReferencePoseProvider;
using embodied_navigation::unified_map::SemanticEvidence;
using embodied_navigation::unified_map::SnapshotMetadata;
using embodied_navigation::unified_map::SurfaceLedgerConfig;
using embodied_navigation::unified_map::SurfaceFilterMode;
using embodied_navigation::unified_map::SurfaceRevisitRecord;
using embodied_navigation::unified_map::UnifiedReversibleMap;
using embodied_navigation::unified_map::UnifiedSurfaceLedger;
using embodied_navigation::unified_map::VisualPatchObservation;
using embodied_navigation::unified_map::VoxelKey;
using Vec = Eigen::Vector3d;
using umc_test::require;
using umc_test::require_throws;

// 读取临时文本文件全部内容，供 CLI 输出与流收据文本检查。
std::string read_text_file(const std::string &path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("无法读取测试临时文件");
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

// 统计子串出现次数，用于验证故障收尾未重复写入 UEOF。
size_t count_substring(const std::string &text, const std::string &needle) {
    size_t count = 0;
    for (size_t pos = text.find(needle); pos != std::string::npos;
         pos = text.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}

// 统计当前进程仍打开指向指定路径的文件描述符数量；非 Linux 环境缺少 /proc/self/fd 时返回 0。
size_t count_open_fds_for_path(const std::string &path) {
    const std::filesystem::path fd_dir("/proc/self/fd");
    if (!std::filesystem::exists(fd_dir)) {
        return 0;
    }
    size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(fd_dir)) {
        std::error_code error;
        const auto target = std::filesystem::read_symlink(entry.path(), error);
        if (!error && target.string() == path) {
            ++count;
        }
    }
    return count;
}

// 比较两条重访记录是否完全一致。
bool same_revisit(const SurfaceRevisitRecord &left, const SurfaceRevisitRecord &right) {
    return left.first_seen_ns == right.first_seen_ns &&
           left.last_seen_ns == right.last_seen_ns &&
           left.observation_epochs == right.observation_epochs &&
           left.last_keyframe_id == right.last_keyframe_id &&
           left.free_pass_epochs == right.free_pass_epochs;
}

// 比较四态生命周期汇总是否一致。
bool same_lifecycle(const UnifiedReversibleMap::LifecycleSummary &left,
                    const UnifiedReversibleMap::LifecycleSummary &right) {
    return left.keyframes == right.keyframes && left.candidate == right.candidate &&
           left.active == right.active && left.verified == right.verified &&
           left.disputed == right.disputed && left.archived == right.archived;
}

// 构造严格准入配置：首帧即可建立 Verified 平面，便于隔离负证据消费路径。
SurfaceLedgerConfig strict_ledger_config() {
    SurfaceLedgerConfig config;
    config.map_config.active_min_hits = 1;
    config.map_config.verify_min_hits = 1;
    config.map_config.verify_span_ns = 0;
    return config;
}

// 构造自由穿空射线；默认标定版本与地图一致。
RawRayEvidence make_free_ray(uint64_t keyframe_id, uint64_t surface_id, int64_t stamp_ns,
                             const Vec &origin_I, const Vec &hit_point_I,
                             uint64_t calibration_revision = 1) {
    RawRayEvidence ray;
    ray.keyframe_id = keyframe_id;
    ray.surface_id = surface_id;
    ray.stamp_ns = stamp_ns;
    ray.origin_I = origin_I;
    ray.hit_point_I = hit_point_I;
    ray.is_hit = false;
    ray.calibration_revision = calibration_revision;
    return ray;
}

// 构造最小视觉块观测，用于确认被拒帧不写入台账视觉派生态。
VisualPatchObservation make_simple_visual(uint64_t surface_id, uint64_t keyframe_id,
                                          int64_t stamp_ns, uint64_t visual_point_id) {
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = visual_point_id;
    patch.keyframe_id = keyframe_id;
    patch.stamp_ns = stamp_ns;
    patch.T_C_W = Eigen::Isometry3d::Identity();
    patch.patch_side = 8;
    patch.ref_patch.assign(64, 1.0F);
    return patch;
}

// 构造与 x 轴垂直的 5x5 平面点阵，质心为 (x, y0+0.2, z0+0.2)。
std::vector<Vec> yz_plane_points(double x, double y0, double z0) {
    std::vector<Vec> points;
    for (int iy = 0; iy < 5; ++iy) {
        for (int iz = 0; iz < 5; ++iz) {
            points.emplace_back(x, y0 + 0.1 * iy, z0 + 0.1 * iz);
        }
    }
    return points;
}

// 构造 z=0 的 5x5 平面点阵，质心落在体素 (0,0,0)。
std::vector<Vec> xy_plane_points() {
    std::vector<Vec> points;
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            points.emplace_back(0.05 + 0.1 * ix, 0.05 + 0.1 * iy, 0.0);
        }
    }
    return points;
}

void check_stream_close_failure_injection() {
    const std::string failure_path = umc_test::temp_path("guards", "close_failure.umcobs");
    const std::string retry_path = umc_test::temp_path("guards", "close_retry.umcobs");
    const bool has_proc_fd = std::filesystem::exists("/proc/self/fd");
    ObservationFrameRecord frame;
    frame.scan_seq = 1;
    frame.keyframe_id = 1;
    frame.stamp_ns = 100;
    {
        ObservationStreamWriterOptions options;
        bool hook_called = false;
        bool saw_footer_before_close = false;
        options.before_close_hook = [&hook_called, &saw_footer_before_close, &failure_path]() {
            hook_called = true;
            saw_footer_before_close =
                read_text_file(failure_path).find("UEOF") != std::string::npos;
            return false;
        };
        ObservationStreamWriter writer(failure_path, options);
        writer.write_frame(frame);
        writer.flush();
        require(!writer.is_finished(), "关闭前注入前写入器不应标记完成");
        bool threw_expected = false;
        try {
            writer.finish();
        } catch (const std::runtime_error &error) {
            threw_expected = std::string(error.what()) == "观测流关闭前注入失败";
        }
        require(threw_expected, "关闭前故障注入未抛出预期异常");
        require(hook_called, "关闭前故障注入回调未被调用");
        require(saw_footer_before_close, "关闭前故障注入钩子未在 UEOF 写出并刷新后调用");
        require(!writer.is_finished(), "关闭前故障注入失败后 finished 状态未保持 false");
        require_throws<std::runtime_error>([&]() { writer.write_frame(frame); },
                                           "关闭前故障注入失败后仍允许继续写入帧");
        require_throws<std::runtime_error>([&]() { writer.finish(); },
                                           "关闭前故障注入后重试 finish 未继续抛出");
        require(!writer.is_finished(), "重复收尾失败后 finished 状态未保持 false");
    }
    require(count_substring(read_text_file(failure_path), "UEOF") == 1,
            "析构或重试在故障注入后补写了额外 UEOF 收据");
    if (has_proc_fd) {
        require(count_open_fds_for_path(failure_path) == 0,
                "析构未释放关闭前注入失败流的文件描述符");
    }
    // 首次注入失败后恢复：重试收尾应复用已写的流尾、执行关闭并置 finished 为真。
    {
        int hook_calls = 0;
        ObservationStreamWriterOptions options;
        options.before_close_hook = [&hook_calls]() {
            ++hook_calls;
            return hook_calls > 1;
        };
        ObservationStreamWriter writer(retry_path, options);
        writer.write_frame(frame);
        if (has_proc_fd) {
            require(count_open_fds_for_path(retry_path) >= 1,
                    "收尾前观测流文件描述符应保持打开");
        }
        require_throws<std::runtime_error>([&]() { writer.finish(); },
                                           "首次关闭前注入失败未抛出异常");
        require(!writer.is_finished(), "首次关闭前注入失败后 finished 状态应为 false");
        writer.finish();
        require(writer.is_finished() && hook_calls == 2,
                "故障恢复后重试收尾未成功或关闭前钩子调用次数错误");
        if (has_proc_fd) {
            require(count_open_fds_for_path(retry_path) == 0,
                    "finish() 成功后观测流文件描述符仍未显式关闭");
        }
        // finish 已关闭流后，既有调用顺序中的 flush() 必须保持安全空操作。
        writer.flush();
    }
    const auto loaded = ObservationStreamReader::load_all(retry_path);
    require(loaded.size() == 1 && loaded[0].scan_seq == 1, "故障恢复后观测流回读失败");
    require(count_substring(read_text_file(retry_path), "UEOF") == 1,
            "故障恢复后流尾收据数量错误");
    // 流尾刷新后注入流状态故障：close() 之后必须检查 failbit 并抛出关闭失败，finished 状态保持 false。
    const std::string close_failure_path = umc_test::temp_path("guards", "close_failbit.umcobs");
    {
        ObservationStreamWriterOptions options;
        options.after_footer_hook = [](std::ostream &stream) {
            stream.setstate(std::ios::failbit);
        };
        ObservationStreamWriter writer(close_failure_path, options);
        writer.write_frame(frame);
        bool threw_close_failure = false;
        try {
            writer.finish();
        } catch (const std::runtime_error &error) {
            threw_close_failure = std::string(error.what()) == "观测流关闭失败";
        }
        require(threw_close_failure, "流关闭后 failbit 未被检查或未抛出预期异常");
        require(!writer.is_finished(), "流关闭失败后 finished 状态未保持 false");
    }
    require(count_substring(read_text_file(close_failure_path), "UEOF") == 1,
            "关闭失败路径流尾收据数量错误");
    if (has_proc_fd) {
        require(count_open_fds_for_path(close_failure_path) == 0,
                "关闭失败路径析构未释放文件描述符");
    }
    std::filesystem::remove(close_failure_path);
    std::filesystem::remove(failure_path);
    std::filesystem::remove(retry_path);
}

void check_raw_cluster_support_and_stream_identity() {
    const auto config = strict_ledger_config();
    const uint64_t stable_id = 101;
    const auto wall = umc_test::make_plane_frame(
        1, 1000000, yz_plane_points(1.25, 0.05, 0.55), stable_id);
    UnifiedReversibleMap map(config.map_config);
    require(map.ingest_keyframe(build_keyframe_batch(wall)), "原始支撑点簇未入图");
    auto pass = umc_test::make_plane_frame(2, 2000000, {}, stable_id);
    pass.rays.push_back(make_free_ray(
        2, stable_id, pass.stamp_ns, Vec(0.5, 0.75, 0.75), Vec(2.5, 0.75, 0.75)));
    const double before = map.get_surface(stable_id)->occupancy_log_odds;
    require(map.ingest_keyframe(build_keyframe_batch(pass)) &&
                map.get_surface(stable_id)->occupancy_log_odds == before &&
                map.get_surface(stable_id)->unoccluded_free_passes == 0,
            "稳定编号下无支撑格的平面延长线误扣权");
    pass = umc_test::make_plane_frame(3, 3000000, {}, stable_id);
    pass.rays.push_back(make_free_ray(
        3, stable_id, pass.stamp_ns, Vec(0.5, 0.25, 0.75), Vec(2.5, 0.25, 0.75)));
    require(map.ingest_keyframe(build_keyframe_batch(pass)) &&
                map.get_surface(stable_id)->unoccluded_free_passes == 1,
            "底图未承认有原始支撑的穿空射线");
    UnifiedSurfaceLedger ledger(config);
    FusedSurfaceEstimate surface;
    SurfaceRevisitRecord revisit;
    require(ledger.ingest_observation_frame(wall) && ledger.ingest_observation_frame(pass) &&
                ledger.lookup_surface(stable_id, surface, &revisit) &&
                surface.occupancy_log_odds == before && surface.unoccluded_free_passes == 0 &&
                revisit.free_pass_epochs == 0,
            "观测流的未编码射线误用了底图稳定编号");
}

void check_out_of_voxel_free_ray_rejected() {
    const SurfaceLedgerConfig config = strict_ledger_config();
    const VoxelKey voxel_key{2, 0, 1};
    const uint64_t surface_id = encode_surface_id(voxel_key, 0);
    const std::vector<Vec> points = yz_plane_points(1.4125, 0.05, 0.55);
    UnifiedSurfaceLedger ledger(config);
    require(ledger.ingest_observation_frame(
                umc_test::make_plane_frame(1, 1000000, points, surface_id)),
            "斜穿用例首帧未被台账接受");
    FusedSurfaceEstimate surface_before;
    SurfaceRevisitRecord revisit_before{};
    require(ledger.lookup_surface(surface_id, surface_before, &revisit_before),
            "斜穿用例首帧后表面不存在");
    require(surface_before.state == LifecycleState::Verified && surface_before.plane_valid &&
                !surface_before.needs_split && surface_before.unoccluded_free_passes == 0,
            "斜穿用例未建立有效 Verified 平面");
    // 射线穿过体素 (2,0,1)，但无限平面 x=1.4125 的交点落在 y>0.5 的体素之外。
    const Vec origin(1.0, -1.0, 0.75);
    const Vec direction(0.25, std::sqrt(1.0 - 0.0625), 0.0);
    const Vec hit = origin + 2.0 * direction;
    const double t_plane = (1.4125 - origin.x()) / direction.x();
    require(std::abs(surface_before.normal_W.x()) > 0.9 &&
                origin.y() + t_plane * direction.y() > 0.5,
            "斜穿用例前提不成立：平面交点应落于候选体素之外");
    ObservationFrameRecord oblique = umc_test::make_plane_frame(2, 2000000, {}, surface_id);
    oblique.rays.push_back(make_free_ray(2, surface_id, oblique.stamp_ns, origin, hit));
    require(ledger.ingest_observation_frame(oblique), "格外交点负射线帧未被台账接受");
    FusedSurfaceEstimate surface_after;
    SurfaceRevisitRecord revisit_after{};
    require(ledger.lookup_surface(surface_id, surface_after, &revisit_after),
            "斜穿用例负射线后表面消失");
    require(surface_after.state == LifecycleState::Verified &&
                surface_after.version == surface_before.version &&
                surface_after.unoccluded_free_passes == 0 &&
                std::abs(surface_after.occupancy_log_odds -
                         surface_before.occupancy_log_odds) < 1e-12 &&
                revisit_after.free_pass_epochs == 0,
            "格外交点负射线错误扣减占用、累计穿空或转移生命周期");
    require(ledger.drain_retired_surface_ids().empty(), "格外交点负射线误触发退役通知");
    // 后端重放历史负射线路径同样须过有限体素求交门控。
    const SnapshotMetadata meta = ledger.map().current_metadata();
    BackendDeltaProposal delta;
    delta.base_snapshot_id = meta.snapshot_id;
    delta.reset_generation = meta.reset_generation;
    delta.base_observation_watermark = meta.observation_watermark;
    delta.correction_reference_keyframe_id = 1;
    delta.calibration_revision = meta.calibration_revision;
    delta.updated_keyframe_poses[1] = Eigen::Isometry3d::Identity();
    require(ledger.mutable_map().commit_backend_delta(delta).committed,
            "斜穿用例后端重放修订提交失败");
    FusedSurfaceEstimate replayed;
    require(ledger.lookup_surface(surface_id, replayed) &&
                replayed.state == LifecycleState::Verified &&
                replayed.unoccluded_free_passes == 0,
            "后端重放未校验格外交点，负射线误改表面生命周期");
    // 静态帧直接负射线同样须通过几何核验才计入穿空轮次。
    ObservationFrameRecord static_oblique = umc_test::make_plane_frame(0, 3000000, {}, surface_id);
    static_oblique.rays.push_back(
        make_free_ray(0, surface_id, static_oblique.stamp_ns, origin, hit));
    require(ledger.ingest_observation_frame(static_oblique),
            "静态帧格外交点负射线未被台账接受");
    SurfaceRevisitRecord revisit_static{};
    require(ledger.lookup_surface(surface_id, replayed, &revisit_static) &&
                revisit_static.free_pass_epochs == 0,
            "静态帧格外交点负射线虚增台账穿空轮次");
    // 有效负射线对照：静态帧只计台账穿空；关键帧路径同时触发 Disputed 与唯一退役通知。
    ObservationFrameRecord static_valid = umc_test::make_plane_frame(0, 3500000, {}, surface_id);
    static_valid.rays.push_back(make_free_ray(
        0, surface_id, static_valid.stamp_ns, Vec(0.5, 0.25, 0.75), Vec(2.5, 0.25, 0.75)));
    require(ledger.ingest_observation_frame(static_valid), "静态帧有效负射线未被台账接受");
    require(ledger.lookup_surface(surface_id, replayed, &revisit_static) &&
                replayed.state == LifecycleState::Verified &&
                revisit_static.free_pass_epochs == 1,
            "静态帧有效负射线未累计穿空轮次或误改底图生命周期");
    ObservationFrameRecord valid = umc_test::make_plane_frame(3, 4000000, {}, surface_id);
    valid.rays.push_back(make_free_ray(
        3, surface_id, valid.stamp_ns, Vec(0.5, 0.25, 0.75), Vec(2.5, 0.25, 0.75)));
    require(ledger.ingest_observation_frame(valid), "有效负射线关键帧未被台账接受");
    SurfaceRevisitRecord revisit_valid{};
    require(ledger.lookup_surface(surface_id, replayed, &revisit_valid) &&
                replayed.state == LifecycleState::Disputed &&
                replayed.unoccluded_free_passes == 1 &&
                revisit_valid.free_pass_epochs == 2,
            "有效负射线关键帧未触发 Disputed 或台账穿空计数错误");
    require(ledger.drain_retired_surface_ids() == std::vector<uint64_t>{surface_id},
            "有效负射线争议未产生唯一退役通知");
}

void check_invalid_plane_and_thick_plane_free_rays_rejected() {
    const SurfaceLedgerConfig config = strict_ledger_config();
    const VoxelKey voxel_key{2, 0, 1};
    // 1) 严格共线退化点簇：plane_valid=false，负射线不得扣减占用或累计穿空。
    const uint64_t degenerate_id = encode_surface_id(voxel_key, 0);
    std::vector<Vec> collinear;
    for (int i = 0; i < 8; ++i) {
        collinear.emplace_back(1.4125, 0.05 + 0.05 * i, 0.75);
    }
    {
        UnifiedSurfaceLedger ledger(config);
        require(ledger.ingest_observation_frame(
                    umc_test::make_plane_frame(1, 1000000, collinear, degenerate_id)),
                "退化平面用例首帧未被台账接受");
        FusedSurfaceEstimate before;
        SurfaceRevisitRecord revisit_before{};
        require(ledger.lookup_surface(degenerate_id, before, &revisit_before) &&
                    !before.plane_valid && before.unoccluded_free_passes == 0,
                "退化平面用例前提不成立：点簇应判定为无效平面");
        ObservationFrameRecord free_frame =
            umc_test::make_plane_frame(2, 2000000, {}, degenerate_id);
        free_frame.rays.push_back(make_free_ray(2, degenerate_id, free_frame.stamp_ns,
                                                Vec(1.4125, 0.225, -2.0),
                                                Vec(1.4125, 0.225, 4.0)));
        require(ledger.ingest_observation_frame(free_frame), "退化平面负射线帧未被台账接受");
        FusedSurfaceEstimate after;
        SurfaceRevisitRecord revisit_after{};
        require(ledger.lookup_surface(degenerate_id, after, &revisit_after) &&
                    after.state == before.state &&
                    after.unoccluded_free_passes == 0 &&
                    std::abs(after.occupancy_log_odds - before.occupancy_log_odds) < 1e-12 &&
                    revisit_after.free_pass_epochs == 0,
                "无效平面表面仍被负射线扣减占用或累计穿空");
    }
    // 2) 双层面点簇：plane_valid=true 但厚度超限 needs_split=true，同样不得消费负证据。
    const uint64_t thick_id = encode_surface_id(voxel_key, 1);
    std::vector<Vec> thick;
    for (const double x : {1.3625, 1.5625}) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int iz = 0; iz < 5; ++iz) {
                thick.emplace_back(x, 0.05 + 0.1 * iy, 0.55 + 0.1 * iz);
            }
        }
    }
    {
        UnifiedSurfaceLedger ledger(config);
        require(ledger.ingest_observation_frame(
                    umc_test::make_plane_frame(1, 1000000, thick, thick_id)),
                "厚平面用例首帧未被台账接受");
        FusedSurfaceEstimate before;
        SurfaceRevisitRecord revisit_before{};
        require(ledger.lookup_surface(thick_id, before, &revisit_before) && before.plane_valid &&
                    before.needs_split && before.unoccluded_free_passes == 0,
                "厚平面用例前提不成立：点簇应判定为有效但待分裂平面");
        ObservationFrameRecord free_frame = umc_test::make_plane_frame(2, 2000000, {}, thick_id);
        free_frame.rays.push_back(make_free_ray(2, thick_id, free_frame.stamp_ns,
                                                Vec(0.5, 0.25, 0.75), Vec(2.5, 0.25, 0.75)));
        require(ledger.ingest_observation_frame(free_frame), "厚平面负射线帧未被台账接受");
        FusedSurfaceEstimate after;
        SurfaceRevisitRecord revisit_after{};
        require(ledger.lookup_surface(thick_id, after, &revisit_after) &&
                    after.state == before.state &&
                    after.unoccluded_free_passes == 0 &&
                    std::abs(after.occupancy_log_odds - before.occupancy_log_odds) < 1e-12 &&
                    revisit_after.free_pass_epochs == 0,
                "待分裂平面表面仍被负射线扣减占用或累计穿空");
    }
}

void check_per_ray_calibration_rejection() {
    const SurfaceLedgerConfig config = strict_ledger_config();
    const std::vector<Vec> points = xy_plane_points();
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    const uint64_t other_id = encode_surface_id_from_point(Vec(1.25, 0.25, 0.0), 0.5, 0);
    UnifiedSurfaceLedger ledger(config);
    ObservationFrameRecord frame1 = umc_test::make_plane_frame(1, 1000000, points, surface_id);
    frame1.visual_patches.push_back(make_simple_visual(surface_id, 1, 1000000, 101));
    ObservationFrameRecord frame2 = umc_test::make_plane_frame(2, 2000000, points, surface_id);
    frame2.visual_patches.push_back(make_simple_visual(surface_id, 1, 2000000, 102));
    frame2.semantic_updates.emplace_back(surface_id, SemanticEvidence{1, -0.2F, 1});
    require(ledger.ingest_observation_frame(frame1) && ledger.ingest_observation_frame(frame2),
            "标定射线用例基线帧未入账");
    FusedSurfaceEstimate surface_before;
    SurfaceRevisitRecord revisit_before{};
    require(ledger.lookup_surface(surface_id, surface_before, &revisit_before) &&
                surface_before.state == LifecycleState::Verified &&
                revisit_before.free_pass_epochs == 0,
            "标定射线用例基线表面未达到 Verified");
    const auto summary_before = ledger.lifecycle_summary();
    const auto visual_before = ledger.visual_observations_for_surface(surface_id);
    const auto semantic_before = ledger.semantic_evidence_for_surface(surface_id);
    ObservationFrameRecord bad =
        umc_test::make_plane_frame(3, 300000000, points, surface_id, true, 1);
    ObservationFrameRecord::LidarPointObs extra_point;
    extra_point.surface_id = other_id;
    extra_point.point_I = Vec(1.25, 0.25, 0.0);
    extra_point.point_W = Vec(1.25, 0.25, 0.0);
    extra_point.is_static = true;
    bad.lidar_points.push_back(extra_point);
    bad.visual_patches.push_back(make_simple_visual(surface_id, 3, 300000000, 103));
    bad.semantic_updates.emplace_back(surface_id, SemanticEvidence{2, -0.1F, 5});
    bad.retired_surface_ids = {surface_id};
    const auto push_mixed_rays = [&](ObservationFrameRecord &frame, uint64_t bad_revision) {
        frame.rays.clear();
        frame.rays.push_back(make_free_ray(frame.keyframe_id, surface_id, frame.stamp_ns,
                                           Vec(0.25, 0.25, -2.0), Vec(0.25, 0.25, 4.0), 1));
        frame.rays.push_back(make_free_ray(frame.keyframe_id, surface_id, frame.stamp_ns,
                                           Vec(0.25, 0.25, -2.0), Vec(0.25, 0.25, 4.0),
                                           bad_revision));
    };
    const auto require_ledger_state_unchanged = [&]() {
        FusedSurfaceEstimate estimate;
        SurfaceRevisitRecord revisit{};
        FusedSurfaceEstimate other_estimate;
        require(ledger.lookup_surface(surface_id, estimate, &revisit) &&
                    estimate.state == surface_before.state &&
                    estimate.version == surface_before.version &&
                    estimate.unoccluded_free_passes == 0 &&
                    std::abs(estimate.occupancy_log_odds - surface_before.occupancy_log_odds) <
                        1e-12 &&
                    same_revisit(revisit, revisit_before) &&
                    same_lifecycle(ledger.lifecycle_summary(), summary_before) &&
                    ledger.visual_observations_for_surface(surface_id).size() ==
                        visual_before.size() &&
                    ledger.semantic_evidence_for_surface(surface_id).size() ==
                        semantic_before.size() &&
                    ledger.surfaces_in_voxel(VoxelKey{2, 0, 0}).empty() &&
                    ledger.drain_retired_surface_ids().empty() &&
                    !ledger.lookup_surface(other_id, other_estimate),
                "错版射线污染了底图、重访、视觉、语义或退役派生态");
    };
    for (uint64_t bad_revision : {uint64_t{0}, uint64_t{2}}) {
        push_mixed_rays(bad, bad_revision);
        require(!ledger.ingest_observation_frame(bad), "错版射线帧未被台账整帧拒收");
        require_ledger_state_unchanged();
    }
    // 底层地图入口同样必须在修改元数据或表面前整批拒收错版射线。
    UnifiedReversibleMap map(config.map_config);
    require(map.ingest_keyframe(build_keyframe_batch(frame1)) &&
                map.ingest_keyframe(build_keyframe_batch(frame2)),
            "底图标定射线用例基线帧未采纳");
    const SnapshotMetadata meta_before = map.current_metadata();
    const auto map_surface_before = map.get_surface(surface_id);
    require(map_surface_before.has_value(), "底图标定射线用例表面不存在");
    for (uint64_t bad_revision : {uint64_t{0}, uint64_t{2}}) {
        push_mixed_rays(bad, bad_revision);
        require(!map.ingest_keyframe(build_keyframe_batch(bad)), "底图未整批拒收错版射线批次");
        const SnapshotMetadata meta_after = map.current_metadata();
        const auto map_surface_after = map.get_surface(surface_id);
        require(meta_after.snapshot_id == meta_before.snapshot_id &&
                    meta_after.observation_watermark == meta_before.observation_watermark &&
                    map.lifecycle_summary().keyframes == meta_before.observation_watermark &&
                    map_surface_after.has_value() &&
                    map_surface_after->state == map_surface_before->state &&
                    map_surface_after->version == map_surface_before->version &&
                    map_surface_after->unoccluded_free_passes == 0 &&
                    std::abs(map_surface_after->occupancy_log_odds -
                             map_surface_before->occupancy_log_odds) < 1e-12 &&
                    !map.get_surface(other_id).has_value(),
                "底图错版射线批次污染了元数据或表面状态");
    }
    // keyframe_id==0 静态帧不经过底图入口，必须由台账自身逐条射线校验拦截错版射线与派生态更新。
    ObservationFrameRecord static_bad = bad;
    static_bad.keyframe_id = 0;
    static_bad.scan_seq = 0;
    static_bad.stamp_ns = 350000000;
    for (uint64_t bad_revision : {uint64_t{0}, uint64_t{2}}) {
        push_mixed_rays(static_bad, bad_revision);
        require(!ledger.ingest_observation_frame(static_bad), "静态帧错版射线未被台账整帧拒收");
        require_ledger_state_unchanged();
    }
    ObservationFrameRecord valid = umc_test::make_plane_frame(4, 400000000, points, surface_id);
    valid.rays.push_back(make_free_ray(4, surface_id, valid.stamp_ns, Vec(0.25, 0.25, -2.0),
                                       Vec(0.25, 0.25, 4.0), 1));
    require(ledger.ingest_observation_frame(valid), "标定一致的有效射线帧未被台账接受");
    FusedSurfaceEstimate estimate_after;
    SurfaceRevisitRecord revisit_after{};
    require(ledger.lookup_surface(surface_id, estimate_after, &revisit_after) &&
                estimate_after.state == LifecycleState::Disputed &&
                estimate_after.unoccluded_free_passes == 1 &&
                revisit_after.free_pass_epochs == revisit_before.free_pass_epochs + 1,
            "标定一致有效射线未触发 Disputed 或未累计穿空轮次");
    require(ledger.drain_retired_surface_ids() == std::vector<uint64_t>{surface_id},
            "有效射线争议未产生唯一退役通知");
}

void check_evaluator_calibration_and_ingest_accounting(const std::string &argv0) {
    const std::string expected_error = "观测帧被统一表面台账拒收（标定版本或准入不匹配）";
    PredictionEvalConfig config;
    config.warmup_frames = 0;
    const auto make_frame = [](uint64_t keyframe_id, uint64_t scan_seq, int64_t stamp_ns,
                               uint64_t calibration_revision) {
        ObservationFrameRecord frame;
        frame.scan_seq = scan_seq;
        frame.keyframe_id = keyframe_id;
        frame.stamp_ns = stamp_ns;
        frame.calibration_revision = calibration_revision;
        return frame;
    };
    const std::vector<ObservationFrameRecord> rev2_frames = {
        make_frame(1, 0, 100, 2), make_frame(2, 1, 200, 2)};
    const HeldOutPredictionEvaluator evaluator(config);
    bool threw_expected = false;
    try {
        (void)evaluator.evaluate_stream(rev2_frames);
    } catch (const std::invalid_argument &error) {
        threw_expected = std::string(error.what()) == expected_error;
    }
    require(threw_expected, "流与地图标定版本不一致未在评测器显式抛异常");
    const std::string rev2_stream = umc_test::temp_path("guards", "rev2.umcobs");
    {
        ObservationStreamWriter writer(rev2_stream);
        for (const auto &frame : rev2_frames) {
            writer.write_frame(frame);
        }
        writer.finish();
    }
    bool stream_threw = false;
    try {
        (void)HeldOutPredictionEvaluator(config).evaluate_stream_file(
            rev2_stream, static_cast<const std::vector<Eigen::Isometry3d> *>(nullptr), nullptr);
    } catch (const std::invalid_argument &error) {
        stream_threw = std::string(error.what()) == expected_error;
    }
    require(stream_threw, "错版观测流文件未在评测器显式抛异常");
    std::vector<ObservationFrameRecord> bad_ray_frames = {
        make_frame(1, 0, 100, 1), make_frame(2, 1, 200, 1)};
    bad_ray_frames[1].rays.push_back(
        make_free_ray(2, encode_surface_id(VoxelKey{0, 0, 0}, 0), 200, Vec(0.25, 0.25, -2.0),
                      Vec(0.25, 0.25, 4.0), 2));
    bool ray_threw = false;
    try {
        (void)HeldOutPredictionEvaluator(config).evaluate_stream(bad_ray_frames);
    } catch (const std::invalid_argument &error) {
        ray_threw = std::string(error.what()) == expected_error;
    }
    require(ray_threw, "错版射线未被评测器显式拒绝");
    // 首帧未建平面，第二帧的负射线重关联会得到空集，原始错版仍须整帧拒收。
    const std::vector<Eigen::Isometry3d> poses(bad_ray_frames.size(), Eigen::Isometry3d::Identity());
    bool ref_ray_threw = false;
    try {
        (void)evaluator.evaluate_stream(bad_ray_frames, &poses);
    } catch (const std::invalid_argument &error) {
        ref_ray_threw = std::string(error.what()) == expected_error;
    }
    require(ref_ray_threw, "参考臂未命中历史平面时丢失了错版射线校验");
    const std::vector<ObservationFrameRecord> valid_frames = {
        make_frame(1, 0, 100, 1), make_frame(2, 1, 200, 1)};
    const PredictionEvalMetrics metrics = evaluator.evaluate_stream(valid_frames);
    require(metrics.frames_evaluated == 2 && metrics.frames_ingested == 2,
            "合法观测帧的 frames_evaluated/frames_ingested 计数错误");
    const std::string valid_stream = umc_test::temp_path("guards", "valid.umcobs");
    {
        ObservationStreamWriter writer(valid_stream);
        for (const auto &frame : valid_frames) {
            writer.write_frame(frame);
        }
        writer.finish();
    }
    const auto eval_exe = umc_test::eval_binary_path(argv0);
    require(std::filesystem::exists(eval_exe), "评测可执行文件不存在");
    const std::string log_path = umc_test::temp_path("guards", "eval_cli.log");
    const std::string command = "\"" + eval_exe.string() + "\" --stream \"" + valid_stream +
                                "\" --warmup 0 > \"" + log_path + "\" 2>&1";
    require(umc_test::run_shell(command) == 0, "评测 CLI 合法帧流运行失败");
    const std::string json = read_text_file(log_path);
    require(json.find("\"frames_evaluated\":2") != std::string::npos &&
                json.find("\"frames_ingested\":2") != std::string::npos,
            "评测 CLI JSON 未暴露正确的 frames_ingested 字段");
    const std::string bad_command = "\"" + eval_exe.string() + "\" --stream \"" + rev2_stream +
                                    "\" --warmup 0 > \"" + log_path + "\" 2>&1";
    require(umc_test::run_shell(bad_command) != 0, "评测 CLI 未拒绝错版观测流");
    for (const std::string &cleanup : {rev2_stream, valid_stream, log_path}) {
        std::filesystem::remove(cleanup);
    }
}

void check_reference_pose_support_fifo_retains_newest() {
    const std::vector<Vec> target_points_I = []() {
        std::vector<Vec> points;
        for (int iy = 0; iy < 5; ++iy) {
            for (int ix = 0; ix < 5; ++ix) {
                points.emplace_back(0.05 + 0.05 * ix, 0.05 + 0.05 * iy, 2.46);
            }
        }
        return points;
    }();
    Eigen::Isometry3d T_online = Eigen::Isometry3d::Identity();
    T_online.translation() = Vec(0.0, 0.0, 0.05);
    const uint64_t target_online_id =
        encode_surface_id_from_point(T_online * target_points_I.front(), 0.5, 1);
    const auto make_other_frame = [&](uint64_t kf, int64_t stamp, const Vec &point_I) {
        ObservationFrameRecord frame;
        frame.scan_seq = kf;
        frame.keyframe_id = kf;
        frame.stamp_ns = stamp;
        frame.T_W_I = T_online;
        frame.map_lidar_admitted = true;
        ObservationFrameRecord::LidarPointObs point;
        const Vec point_W = T_online * point_I;
        point.surface_id = encode_surface_id_from_point(point_W, 0.5, 0);
        point.point_I = point_I;
        point.point_W = point_W;
        point.is_static = true;
        frame.lidar_points.push_back(point);
        return frame;
    };
    const auto make_target_frame = [&](uint64_t kf, int64_t stamp, bool admitted) {
        ObservationFrameRecord frame =
            umc_test::make_plane_frame(kf, stamp, target_points_I, target_online_id, admitted);
        frame.T_W_I = T_online;
        for (auto &point : frame.lidar_points) {
            point.point_I = point.point_W;
            point.point_W = T_online * point.point_I;
        }
        return frame;
    };
    std::vector<ObservationFrameRecord> frames;
    frames.push_back(make_other_frame(1, 0, Vec(0.75, 0.75, 0.5)));
    frames.push_back(make_other_frame(2, 100000000, Vec(0.75, 1.25, 0.5)));
    frames.push_back(make_target_frame(3, 200000000, true));
    ObservationFrameRecord retire;
    retire.scan_seq = 4;
    retire.keyframe_id = 4;
    retire.stamp_ns = 300000000;
    retire.T_W_I = T_online;
    retire.map_lidar_admitted = false;
    retire.semantic_updates.emplace_back(target_online_id, SemanticEvidence{2, -0.1F, 1});
    frames.push_back(retire);
    ObservationFrameRecord probe;
    probe.scan_seq = 5;
    probe.keyframe_id = 5;
    probe.stamp_ns = 400000000;
    probe.T_W_I = T_online;
    probe.map_lidar_admitted = false;
    for (size_t i = 0; i < 16; ++i) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = target_online_id;
        observation.point_I = target_points_I[i];
        observation.point_W = T_online * target_points_I[i];
        observation.is_static = true;
        probe.lidar_points.push_back(observation);
    }
    frames.push_back(probe);
    PredictionEvalConfig config;
    config.warmup_frames = 4;
    config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
    config.ledger_config.map_config.active_min_hits = 1;
    config.ledger_config.map_config.verify_min_hits = 1;
    config.ledger_config.map_config.verify_span_ns = 0;
    config.ledger_config.map_config.max_surfaces = 2;
    const std::vector<Eigen::Isometry3d> reference_poses(frames.size(),
                                                         Eigen::Isometry3d::Identity());
    HeldOutPredictionEvaluator evaluator(config);
    const PredictionEvalMetrics baseline = evaluator.evaluate_stream(frames, &reference_poses);
    require(baseline.frames_evaluated == 1 && baseline.lidar_total_probes == 16 &&
                baseline.lidar_matched_probes == 16 && baseline.e_prediction_joint < 1e-6,
            "参考臂支撑质心 FIFO 用例基线探针未全部命中");
    require(evaluator.debug_support_centroid_count() == 2,
            "max_surfaces=2 下参考臂在线支撑质心表应保留最近 2 个键");
    frames[3].retired_surface_ids = {target_online_id};
    const PredictionEvalMetrics retired = evaluator.evaluate_stream(frames, &reference_poses);
    require(retired.lidar_total_probes == 16 && retired.lidar_matched_probes == 0 &&
                retired.scorable && std::abs(retired.e_prediction_joint - 25.0) < 1e-9,
            "参考臂 FIFO 裁剪未保留最新表面支撑质心，退役映射丢失参考表面");
    require(evaluator.debug_support_centroid_count() <= 2,
            "参考臂 FIFO 裁剪后支撑质心表超过 max_surfaces");
}

void check_reference_pose_support_centroid_bound() {
    constexpr size_t kFrameCount = 4096;
    for (const size_t max_surfaces : {size_t{1}, size_t{8}}) {
        std::vector<ObservationFrameRecord> frames;
        frames.reserve(kFrameCount);
        const std::vector<Eigen::Isometry3d> reference_poses(
            kFrameCount, Eigen::Isometry3d::Identity());
        for (size_t i = 0; i < kFrameCount; ++i) {
            ObservationFrameRecord frame;
            frame.scan_seq = i;
            frame.keyframe_id = i + 1;
            frame.stamp_ns = static_cast<int64_t>(i) * 1000000LL;
            frame.map_lidar_admitted = true;
            ObservationFrameRecord::LidarPointObs point;
            point.point_I = Vec(0.25 + 0.5 * static_cast<double>(i), 0.25, 0.25);
            point.point_W = point.point_I;
            point.surface_id = encode_surface_id_from_point(point.point_W, 0.5, 0);
            point.is_static = true;
            frame.lidar_points.push_back(point);
            frames.push_back(std::move(frame));
        }
        PredictionEvalConfig config;
        config.warmup_frames = kFrameCount;
        config.ledger_config.map_config.max_surfaces = max_surfaces;
        config.ledger_config.map_config.active_min_hits = 1;
        config.ledger_config.map_config.verify_min_hits = 1;
        config.ledger_config.map_config.verify_span_ns = 0;
        HeldOutPredictionEvaluator evaluator(config);
        require(evaluator.debug_support_centroid_count() == 0,
                "评测前在线支撑质心诊断计数应为 0");
        const PredictionEvalMetrics ref_metrics = evaluator.evaluate_stream(frames, &reference_poses);
        require(ref_metrics.frames_ingested == kFrameCount && ref_metrics.frames_evaluated == 0,
                "参考臂支撑质心有界用例入库帧计数错误");
        require(evaluator.debug_support_centroid_count() > 0 &&
                    evaluator.debug_support_centroid_count() <= max_surfaces,
                "ref_pose 下在线支撑质心表未受 max_surfaces 约束");
        const PredictionEvalMetrics online_metrics = evaluator.evaluate_stream(frames);
        require(online_metrics.frames_ingested == kFrameCount &&
                    evaluator.debug_support_centroid_count() > 0 &&
                    evaluator.debug_support_centroid_count() <= max_surfaces,
                "online_pose 下在线支撑质心表未受 max_surfaces 约束");
    }
    // 文件流 + ReferencePoseProvider 重载同样须回写有界支撑计数与入库帧数。
    const std::string stream_path = umc_test::temp_path("guards", "provider_support.umcobs");
    {
        ObservationStreamWriter writer(stream_path);
        for (size_t i = 0; i < 16; ++i) {
            ObservationFrameRecord frame;
            frame.scan_seq = i;
            frame.keyframe_id = i + 1;
            frame.stamp_ns = static_cast<int64_t>(i) * 1000000LL;
            frame.map_lidar_admitted = true;
            ObservationFrameRecord::LidarPointObs point;
            point.point_I = Vec(0.25 + 0.5 * static_cast<double>(i), 0.25, 0.25);
            point.point_W = point.point_I;
            point.surface_id = encode_surface_id_from_point(point.point_W, 0.5, 0);
            point.is_static = true;
            frame.lidar_points.push_back(point);
            writer.write_frame(frame);
        }
        writer.finish();
    }
    PredictionEvalConfig provider_config;
    provider_config.warmup_frames = 16;
    provider_config.ledger_config.map_config.max_surfaces = 4;
    provider_config.ledger_config.map_config.active_min_hits = 1;
    provider_config.ledger_config.map_config.verify_min_hits = 1;
    provider_config.ledger_config.map_config.verify_span_ns = 0;
    HeldOutPredictionEvaluator provider_evaluator(provider_config);
    const ReferencePoseProvider provider = [](const ObservationFrameRecord &,
                                              Eigen::Isometry3d &pose) {
        pose = Eigen::Isometry3d::Identity();
        return true;
    };
    const PredictionEvalMetrics provider_metrics =
        provider_evaluator.evaluate_stream_file(stream_path, provider, nullptr);
    require(provider_metrics.frames_ingested == 16 && provider_metrics.frames_evaluated == 0 &&
                provider_evaluator.debug_support_centroid_count() > 0 &&
                provider_evaluator.debug_support_centroid_count() <= 4,
            "文件流参考位姿重载未更新有界支撑计数或入库帧数");
    std::filesystem::remove(stream_path);
}

} // 命名空间

void run_unified_surface_observation_guard_tests(const std::string &argv0) {
    check_stream_close_failure_injection();
    check_raw_cluster_support_and_stream_identity();
    check_out_of_voxel_free_ray_rejected();
    check_invalid_plane_and_thick_plane_free_rays_rejected();
    check_per_ray_calibration_rejection();
    check_evaluator_calibration_and_ingest_accounting(argv0);
    check_reference_pose_support_fifo_retains_newest();
    check_reference_pose_support_centroid_bound();
}
