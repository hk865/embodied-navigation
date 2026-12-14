// 统一表面观测管线挂钩实现：仅在 unified_map.surface_observation_enabled == true 时挂载。
// 本挂钩不直接修改前端 ICP/VIO 的优化目标与先验，只做三件事：
// 1) 在 VIO 检索前同步已退役（Disputed/Archived）表面，撤除过期视觉点；
// 2) 把 LiDAR 命中/穿空射线与视觉 patch 写入统一表面账本；
// 3) 由单个后台线程按严格因果顺序入账并输出观测流，供离线 HeldOutPredictionEvaluator 复现。
#include "unified_observation_hook.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <unistd.h>
#include <vikit/pinhole_camera.h>

#include "unified_free_ray_validation.hpp"

namespace embodied_navigation::live_frontend {
namespace {

// 视觉 patch 边长（与 FAST-LIVO 默认 8x8 patch 一致）。
constexpr int kPatchSide = 8;
// 观测流使用的表面编码体素边长（米），与前端体素图固定 0.5 m 一致。
constexpr double kSurfaceVoxelSizeM = 0.5;
// 相机灰度观测下采样倍率：统一流使用 1/2 分辨率灰度图降低带宽。
constexpr double kGrayDownsampleScale = 0.5;
// 相机五项畸变系数的绝对值均不超过阈值时，直接使用原灰度图。
constexpr double kDistortionEpsilon = 1e-12;

// 构造统一表面账本配置：关闭原始点拷贝并限制活跃表面规模，避免长序列回放内存无限膨胀。
embodied_navigation::unified_map::SurfaceLedgerConfig make_ledger_config() {
    embodied_navigation::unified_map::SurfaceLedgerConfig config;
    config.map_config.store_raw_points = false;
    config.map_config.max_surfaces = 6000;
    config.map_config.retain_radius_m = 30.0;
    config.map_config.max_visual_patches_per_surface = 32;
    return config;
}

// 从世界坐标编码持久表面 ID；越界或非有限坐标返回 0 表示跳过该点。
uint64_t encode_point_surface_id(const Eigen::Vector3d &point_W) {
    if (!point_W.allFinite()) return 0;
    try {
        return embodied_navigation::unified_map::encode_surface_id_from_point(
            point_W, kSurfaceVoxelSizeM, 0);
    } catch (const std::exception &) {
        return 0;
    }
}

// 把任意 OpenCV 图像转为 8 位单通道灰度图；失败返回 false。
bool to_gray8(const cv::Mat &src, cv::Mat &out) {
    if (src.empty()) return false;
    if (src.type() == CV_8UC1) { out = src; return true; }
    if (src.channels() == 3) { cv::cvtColor(src, out, cv::COLOR_BGR2GRAY); return !out.empty(); }
    if (src.channels() == 4) {
        cv::cvtColor(src, out, cv::COLOR_BGRA2GRAY);
        return !out.empty();
    }
    cv::Mat converted;
    src.convertTo(converted, CV_8U);
    if (converted.channels() == 1) { out = converted; return true; }
    if (converted.channels() == 3) {
        cv::cvtColor(converted, out, cv::COLOR_BGR2GRAY);
        return !out.empty();
    }
    return false;
}

// 2x 下采样灰度图：每个输出像素取原图 2x2 块均值，保持与缩放后内参一致。
embodied_navigation::unified_map::GrayImageView downsample_gray_2x(const cv::Mat &gray) {
    embodied_navigation::unified_map::GrayImageView view;
    if (gray.empty() || gray.type() != CV_8UC1) return view;
    const int width = gray.cols / 2;
    const int height = gray.rows / 2;
    if (width < 4 || height < 4) return view;
    view.width = width;
    view.height = height;
    view.intensities.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) {
        const uchar *row0 = gray.ptr<uchar>(2 * y);
        const uchar *row1 = gray.ptr<uchar>(2 * y + 1);
        for (int x = 0; x < width; ++x) {
            const double sum = static_cast<double>(row0[2 * x]) + row0[2 * x + 1] +
                               row1[2 * x] + row1[2 * x + 1];
            view.intensities[static_cast<size_t>(y) * width + x] = static_cast<float>(0.25 * sum);
        }
    }
    return view;
}

// 从下采样灰度图以 (u, v) 为中心双线性采样 8x8 行优先 patch；越界返回 false。
bool sample_patch(const embodied_navigation::unified_map::GrayImageView &view, double u, double v,
                  std::vector<float> &patch) {
    if (!view.valid() || !std::isfinite(u) || !std::isfinite(v)) return false;
    // 以 (u, v) 为零点的对称采样网格 -3.5..+3.5，与评测器及走廊校验逐像素一致。
    const double offset = 0.5 * static_cast<double>(kPatchSide - 1);
    patch.resize(static_cast<size_t>(kPatchSide) * kPatchSide);
    for (int j = 0; j < kPatchSide; ++j) {
        for (int i = 0; i < kPatchSide; ++i) {
            double intensity = 0.0;
            double grad_u = 0.0;
            double grad_v = 0.0;
            if (!view.sample_bilinear(u + (static_cast<double>(i) - offset),
                                      v + (static_cast<double>(j) - offset), intensity, grad_u,
                                      grad_v)) {
                return false;
            }
            patch[static_cast<size_t>(j) * kPatchSide + i] = static_cast<float>(intensity);
        }
    }
    return true;
}

// 原子发布摘要 JSON：同目录临时文件依次写入、fsync、关闭，再用 POSIX rename 原子替换。
// 任一步失败都清理临时文件并返回 false，绝不让异常从异常安全收尾路径逃出。
bool atomic_write_summary_json(const std::string &path, const std::string &payload) {
    const std::string tmp_path = path + ".tmp";
    const auto cleanup_tmp = [&tmp_path]() {
        std::error_code remove_ec;
        std::filesystem::remove(tmp_path, remove_ec);
    };
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        cleanup_tmp();
        return false;
    }
    bool ok = true;
    size_t written = 0;
    while (written < payload.size()) {
        const ssize_t n = ::write(fd, payload.data() + written, payload.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (n == 0) {
            ok = false;
            break;
        }
        written += static_cast<size_t>(n);
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        cleanup_tmp();
        return false;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        cleanup_tmp();
        return false;
    }
    // 同步父目录元数据，确保 rename 结果在掉电后仍可见；目录 fsync 失败不否定已完成的原子替换。
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    const std::string parent_path = parent.empty() ? std::string(".") : parent.string();
    const int dir_fd = ::open(parent_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd >= 0) {
        const int dir_sync_status = ::fsync(dir_fd);
        const int dir_close_status = ::close(dir_fd);
        (void)dir_sync_status;
        (void)dir_close_status;
    }
    return true;
}

// 用 DDA 精确体素段与平面求交复核单条自由射线，剔除格外交点等伪负证据。
bool validate_free_ray(const embodied_navigation::unified_map::RawRayEvidence &ray,
                       const Eigen::Isometry3d &T_W_I,
                       const embodied_navigation::unified_map::UnifiedReversibleMap &online_map) {
    // 与前端主图入账前预检共用同一套有限体素 + 精确平面求交判据，避免两处口径漂移。
    return validate_online_free_ray(ray.surface_id, T_W_I * ray.origin_I,
                                    T_W_I * ray.hit_point_I, online_map);
}

// 判断针孔相机五项畸变系数是否存在非零项；任一项超过阈值即需要真实去畸变，全零保持直通。
bool has_nonzero_distortion(const vk::PinholeCamera &camera) {
    return std::abs(camera.d0()) > kDistortionEpsilon ||
           std::abs(camera.d1()) > kDistortionEpsilon ||
           std::abs(camera.d2()) > kDistortionEpsilon ||
           std::abs(camera.d3()) > kDistortionEpsilon ||
           std::abs(camera.d4()) > kDistortionEpsilon;
}

} // 命名空间

UnifiedObservationPipelineHook::UnifiedObservationPipelineHook(
    std::string stream_path, uint64_t calibration_revision, UnifiedObservationHookOptions options)
    : stream_path_(std::move(stream_path)), calibration_revision_(calibration_revision),
      options_(std::move(options)), ledger_(make_ledger_config()) {
    // 历史去重集合统一采用有界 FIFO 上限：显式配置优先，否则按账本表面容量自动推导。
    const auto ledger_config = make_ledger_config();
    const size_t max_tracked_retired_ids =
        options_.max_tracked_retired_ids != 0
            ? options_.max_tracked_retired_ids
            : std::max<size_t>(ledger_config.map_config.max_surfaces * 4, 16384);
    foreground_retired_unique_.set_capacity(max_tracked_retired_ids);
    foreground_delivered_.set_capacity(max_tracked_retired_ids);
    ledger_retired_unique_.set_capacity(max_tracked_retired_ids);
    if (stream_path_.empty()) {
        mark_initialization_failure("观测流路径为空");
        return;
    }
    // 在打开观测流之前先原子覆盖上次运行的摘要，确保绝不残留旧的 summary_ok:true 文件。
    bool initial_summary_written = false;
    try {
        initial_summary_written =
            atomic_write_summary_json(stream_path_ + ".summary.json", build_summary_json(true));
    } catch (...) {
        initial_summary_written = false;
    }
    if (!initial_summary_written) {
        mark_initialization_failure("初始观测摘要原子发布失败");
        return;
    }
    try {
        // 观测流故障注入钩子透传给底层写入器：流尾刷新后故障与关闭前故障由 finish() 统一检查。
        embodied_navigation::unified_map::ObservationStreamWriterOptions writer_options;
        writer_options.after_footer_hook = options_.after_footer_hook;
        writer_options.before_close_hook = options_.on_before_stream_close;
        writer_ = std::make_unique<embodied_navigation::unified_map::ObservationStreamWriter>(
            stream_path_, std::move(writer_options));
    } catch (const std::exception &error) {
        writer_.reset();
        mark_initialization_failure(std::string("观测流打开失败: ") + error.what());
        return;
    } catch (...) {
        writer_.reset();
        mark_initialization_failure("观测流打开失败: 未知异常");
        return;
    }
    try {
        worker_thread_ = std::thread(&UnifiedObservationPipelineHook::worker_loop, this);
    } catch (const std::exception &error) {
        mark_initialization_failure(std::string("后台工作线程启动失败: ") + error.what());
    } catch (...) {
        mark_initialization_failure("后台工作线程启动失败: 未知异常");
    }
}

UnifiedObservationPipelineHook::~UnifiedObservationPipelineHook() noexcept {
    try {
        // 析构仅作异常安全兜底：正常退出路径由 LIVMapper::run 显式调用 finalize() 并检查结果。
        if (!finalized_.load()) (void)finalize(nullptr);
    } catch (...) {
        // 析构期间不得抛出异常终止进程。
    }
}

// 以下只读查询在内部加锁并吞掉互斥量异常，保证 const noexcept 在任何运行阶段安全返回。
bool UnifiedObservationPipelineHook::summary_ok() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return summary_ok_; } catch (...) { return false; }
}

bool UnifiedObservationPipelineHook::flush_ok() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return flush_ok_; } catch (...) { return false; }
}

bool UnifiedObservationPipelineHook::worker_failed() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return worker_failed_; } catch (...) { return true; }
}

size_t UnifiedObservationPipelineHook::frames_rejected_or_failed() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return frames_rejected_ + frames_worker_failed_ + frames_unconsumed_; } catch (...) { return 0; }
}

size_t UnifiedObservationPipelineHook::frames_committed() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return stream_frames_written_; } catch (...) { return 0; }
}

size_t UnifiedObservationPipelineHook::frames_enqueued() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return frames_enqueued_; } catch (...) { return 0; }
}

size_t UnifiedObservationPipelineHook::frames_observed() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return frames_observed_; } catch (...) { return 0; }
}

size_t UnifiedObservationPipelineHook::frames_aborted() const noexcept {
    try { std::lock_guard<std::mutex> lock(worker_mutex_); return frames_aborted_; } catch (...) { return 0; }
}

void UnifiedObservationPipelineHook::mark_initialization_failure(
    const std::string &message) noexcept {
    try {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_failed_ = true;
        flush_ok_ = false;
        summary_ok_ = false;
        worker_error_ = message;
        stop_worker_ = true;
    } catch (...) {}
    std::fprintf(stderr, "[UNIFIED_OBS] initialization failed: %s\n", message.c_str());
}

void UnifiedObservationPipelineHook::mark_worker_failure(const std::string &message,
                                                         bool frame_in_flight) noexcept {
    try {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_failed_ = true;
        if (worker_error_.empty()) worker_error_ = message;
        stop_worker_ = true;
        // 出队后抛错的当前帧计入消费失败；仍在队列中未出队的帧计入滞留队列。
        if (frame_in_flight) ++frames_worker_failed_;
        frames_unconsumed_ += frame_queue_.size();
        frame_queue_.clear();
    } catch (...) {}
    std::fprintf(stderr, "[UNIFIED_OBS] worker loop failed: %s\n", message.c_str());
    worker_cv_.notify_all();
    worker_space_cv_.notify_all();
}

void UnifiedObservationPipelineHook::worker_loop() noexcept {
    bool frame_in_flight = false;
    try {
        for (;;) {
            ObservationFrameRecord frame;
            {
                std::unique_lock<std::mutex> lock(worker_mutex_);
                worker_cv_.wait(lock, [this] {
                    return stop_worker_ || !frame_queue_.empty();
                });
                if (frame_queue_.empty()) {
                    if (stop_worker_) break;
                    continue;
                }
                frame = std::move(frame_queue_.front());
                frame_queue_.pop_front();
                frame_in_flight = true;
                // 主动释放一个队列槽位，唤醒可能正在背压等待的主 SLAM 线程。
                worker_space_cv_.notify_one();
            }
            if (!writer_) throw std::runtime_error("观测流写入器未初始化");
            // 后台台账入账拒收视为后台故障：抛异常交由 catch 统一计入 worker_failed/滞留队列，保持帧守恒。
            if (!ledger_.ingest_observation_frame(frame)) {
                throw std::runtime_error("统一表面账本拒收观测帧: scan_seq=" +
                                         std::to_string(frame.scan_seq) +
                                         " keyframe_id=" + std::to_string(frame.keyframe_id));
            }
            // 后台只把流内退役事件计入 ledger 统计，绝不回写观测帧的 retired_surface_ids。
            const auto newly_retired = ledger_.drain_retired_surface_ids();
            if (!newly_retired.empty()) {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                for (uint64_t surface_id : newly_retired) {
                    if (surface_id == 0) continue;
                    ++ledger_retired_events_total_;
                    bool capped = false;
                    ledger_retired_unique_.insert(surface_id, capped);
                    retired_unique_tracking_capped_ = retired_unique_tracking_capped_ || capped;
                }
            }
            size_t frame_idx = 0;
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                frame_idx = stream_frames_written_;
            }
            // 测试回调不得在持有 worker_mutex_ 时调用，抛异常即进入下方故障收口。
            if (options_.before_write_frame_for_test) {
                options_.before_write_frame_for_test(frame_idx);
            }
            writer_->write_frame(frame);
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                ++stream_frames_written_;
            }
            frame_in_flight = false;
        }
    } catch (const std::exception &error) {
        mark_worker_failure(error.what(), frame_in_flight);
    } catch (...) {
        mark_worker_failure("unknown worker exception", frame_in_flight);
    }
}

void UnifiedObservationPipelineHook::cancel_pending_retirement(uint64_t surface_id) {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    if (pending_retired_set_.erase(surface_id) > 0) {
        pending_retired_ids_.erase(
            std::remove(pending_retired_ids_.begin(), pending_retired_ids_.end(), surface_id),
            pending_retired_ids_.end());
        // 尚未下发的通知被撤销：回退事件计数；从未下发过的表面同时退出唯一集合。
        if (foreground_retired_notifications_total_ > 0) {
            --foreground_retired_notifications_total_;
        }
        if (foreground_delivered_.count(surface_id) == 0) {
            foreground_retired_unique_.erase(surface_id);
        }
    }
    retired_reported_.erase(surface_id);
}

void UnifiedObservationPipelineHook::queue_retired_id(uint64_t surface_id) {
    if (surface_id == 0 || !pending_retired_set_.insert(surface_id).second) return;
    pending_retired_ids_.push_back(surface_id);
    std::lock_guard<std::mutex> lock(worker_mutex_);
    ++foreground_retired_notifications_total_;
    bool capped = false;
    foreground_retired_unique_.insert(surface_id, capped);
    retired_unique_tracking_capped_ = retired_unique_tracking_capped_ || capped;
}

void UnifiedObservationPipelineHook::scan_retired_surfaces(const VoxelMapManager &voxel_map) {
    const auto &online_map = voxel_map.unified_reversible_map_;
    // 在线退役裁定只认主 SLAM 线程上的在线可逆地图；前线通知不再写入观测帧 retired_surface_ids。
    for (auto it = known_surface_ids_.begin(); it != known_surface_ids_.end();) {
        const uint64_t surface_id = *it;
        const auto surface = online_map.get_surface(surface_id);
        if (!surface) {
            // 在线地图中已不存在的表面：撤销待处理通知并清理派生集合。
            cancel_pending_retirement(surface_id);
            it = known_surface_ids_.erase(it);
            continue;
        }
        if (surface->state == embodied_navigation::unified_map::LifecycleState::Disputed ||
            surface->state == embodied_navigation::unified_map::LifecycleState::Archived) {
            // 同一表面只报告一次退役；状态回落后重新允许后续退役。
            if (retired_reported_.insert(surface_id).second) queue_retired_id(surface_id);
        } else {
            // 已恢复为 Candidate/Active/Verified：撤销尚未执行的退役通知，
            // 防止 on_pre_vio_retrieve 删除复活表面上的新 VisualPoint。
            cancel_pending_retirement(surface_id);
        }
        ++it;
    }
    // 对 retired_reported_ 做有界清理：只保留当前仍在线且仍处于 Disputed/Archived 的表面。
    for (auto it = retired_reported_.begin(); it != retired_reported_.end();) {
        const auto surface = online_map.get_surface(*it);
        if (!surface || (surface->state != embodied_navigation::unified_map::LifecycleState::Disputed &&
                         surface->state != embodied_navigation::unified_map::LifecycleState::Archived)) {
            it = retired_reported_.erase(it);
        } else {
            ++it;
        }
    }
}

void UnifiedObservationPipelineHook::sync_online_reset_generation(
    const VoxelMapManager &voxel_map) {
    const uint64_t reset_generation = voxel_map.unified_reversible_map_.current_metadata().reset_generation;
    if (reset_generation == last_online_reset_generation_) return;
    last_online_reset_generation_ = reset_generation;
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        for (uint64_t surface_id : pending_retired_ids_) {
            if (pending_retired_set_.erase(surface_id) > 0) {
                if (foreground_retired_notifications_total_ > 0) {
                    --foreground_retired_notifications_total_;
                }
                if (!foreground_delivered_.count(surface_id)) {
                    foreground_retired_unique_.erase(surface_id);
                }
            }
        }
        // 跨代复位后旧代已下发历史失效，清空后同编号表面与新世代表面都能重新下发通知。
        foreground_delivered_.clear();
    }
    // 在线地图跨代复位：旧代全部在线派生状态失效，未下发的待处理通知已同步回退。
    pending_retired_ids_.clear();
    pending_retired_set_.clear();
    retired_reported_.clear();
    known_surface_ids_.clear();
    visual_point_ids_.clear();
}

void UnifiedObservationPipelineHook::on_post_lio_surfaces(
    uint64_t scan_seq, uint64_t rev_kf_id, int64_t stamp_ns, const StatesGroup &state,
    const VoxelMapManager &voxel_map, const PointCloudXYZI::Ptr & /*feats_down_body*/) {
    sync_online_reset_generation(voxel_map);
    pending_frame_ = ObservationFrameRecord{};
    pending_frame_.scan_seq = scan_seq;
    pending_frame_.keyframe_id = rev_kf_id;
    pending_frame_.stamp_ns = stamp_ns;
    pending_frame_.T_W_I = Eigen::Isometry3d::Identity();
    pending_frame_.T_W_I.linear() = state.rot_end;
    pending_frame_.T_W_I.translation() = state.pos_end;
    pending_frame_.calibration_revision = calibration_revision_;
    // 此时 VIO 尚未读取目标帧图像，冻结的曝光倒数严格作为目标帧曝光先验。
    pending_prior_inv_expo_time_ = state.inv_expo_time;
    // 仅当本扫描触发正几何入图关键帧且在线地图确实接收静态簇时才允许正几何证据。
    pending_frame_.map_lidar_admitted =
        (rev_kf_id != 0 && voxel_map.last_rev_kf_lidar_admitted_);
    const Eigen::Isometry3d T_I_W = pending_frame_.T_W_I.inverse();
    pending_frame_.lidar_points.reserve(voxel_map.static_pv_list_.size() +
                                        voxel_map.dynamic_points_world_.size());

    const auto push_lidar_point = [&](const Eigen::Vector3d &point_W, bool is_static) {
        const uint64_t surface_id = encode_point_surface_id(point_W);
        if (surface_id == 0) return;
        ObservationFrameRecord::LidarPointObs obs;
        obs.surface_id = surface_id;
        obs.point_W = point_W;
        obs.point_I = T_I_W * point_W;
        obs.is_static = is_static;
        pending_frame_.lidar_points.push_back(obs);
        known_surface_ids_.insert(surface_id);
    };
    for (const auto &pv : voxel_map.static_pv_list_) push_lidar_point(pv.point_w, true);
    for (const auto &point_W : voxel_map.dynamic_points_world_) push_lidar_point(point_W, false);
    if (rev_kf_id != 0) {
        // 可逆关键帧的命中/穿空射线由 LIO 在本扫描写入 last_rev_kf_rays_；
        // 整体拷入观测记录，离线评测才能复现负射线触发的 Disputed/Archived 迁移。
        pending_frame_.rays = voxel_map.last_rev_kf_rays_;
        for (const auto &ray : pending_frame_.rays) {
            if (ray.surface_id != 0) known_surface_ids_.insert(ray.surface_id);
        }
    }
    // 地图状态变化只发生在写入关键帧时；若仍有未撤点的待退役通知，本扫描也复核一次，
    // 确保表面在在线地图中复活后立即撤销过期通知。
    if (rev_kf_id != 0 || !pending_retired_ids_.empty()) scan_retired_surfaces(voxel_map);
    pending_frame_active_ = true;
    std::lock_guard<std::mutex> lock(worker_mutex_);
    ++frames_observed_;
}

void UnifiedObservationPipelineHook::on_pre_vio_retrieve(int64_t /*stamp_ns*/,
                                                         VIOManager &vio_manager) {
    std::vector<uint64_t> retired;
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        retired.reserve(pending_retired_ids_.size());
        for (uint64_t surface_id : pending_retired_ids_) {
            if (surface_id == 0) continue;
            retired.push_back(surface_id);
            bool capped = false;
            foreground_delivered_.insert(surface_id, capped);
            retired_unique_tracking_capped_ = retired_unique_tracking_capped_ || capped;
        }
        foreground_retired_delivered_total_ += retired.size();
        pending_retired_ids_.clear();
        pending_retired_set_.clear();
    }
    if (retired.empty()) return;
    for (uint64_t surface_id : retired) {
        // 先清理观测点编号映射与已知集合，再让 VIO 释放对应 VisualPoint。
        const auto map_it = vio_manager.surface_to_visual_points_.find(surface_id);
        if (map_it != vio_manager.surface_to_visual_points_.end()) {
            for (const VisualPoint *vp : map_it->second) visual_point_ids_.erase(vp);
        }
        known_surface_ids_.erase(surface_id);
    }
    const size_t retired_points = vio_manager.retireVisualPointsBySurfaceIds(retired);
    std::lock_guard<std::mutex> lock(worker_mutex_);
    retired_visual_points_total_ += retired_points;
}

UnifiedObservationPipelineHook::VisualPatchCounts
UnifiedObservationPipelineHook::harvest_visual_observations(
    const VIOManager &vio_manager, uint64_t rev_kf_id, int64_t stamp_ns, double exposure_a,
    ObservationFrameRecord &frame) {
    VisualPatchCounts counts;
    if (!frame.has_camera || !frame.heldout_gray_image.valid()) return counts;
    if (vio_manager.visual_submap == nullptr) return counts;
    const double intensity_sigma =
        std::max(1.0, std::sqrt(std::max(1.0, static_cast<double>(vio_manager.img_point_cov))));
    auto &patches = frame.visual_patches;
    patches.reserve(patches.size() + vio_manager.visual_submap->voxel_points.size());
    for (const VisualPoint *vp : vio_manager.visual_submap->voxel_points) {
        if (vp == nullptr) continue;
        // 采集前已绑定持久 SurfaceId 的视觉点计入绑定率，当场按坐标计算的临时编号不计入。
        const bool persistent_surface_id = vp->surface_id_ != 0;
        const Eigen::Vector3d point_C = frame.T_C_W * vp->pos_;
        if (!(point_C.z() > 0.1)) continue;
        const double u = frame.fx * point_C.x() / point_C.z() + frame.cx;
        const double v = frame.fy * point_C.y() / point_C.z() + frame.cy;
        if (!std::isfinite(u) || !std::isfinite(v)) continue;
        uint64_t surface_id = vp->surface_id_;
        if (surface_id == 0) surface_id = encode_point_surface_id(vp->pos_);
        if (surface_id == 0) continue;
        VisualPatchObservation obs;
        obs.surface_id = surface_id;
        const auto id_it = visual_point_ids_.find(vp);
        if (id_it != visual_point_ids_.end()) {
            obs.visual_point_id = id_it->second;
        } else {
            obs.visual_point_id = next_visual_point_id_++;
            visual_point_ids_.emplace(vp, obs.visual_point_id);
        }
        obs.keyframe_id = rev_kf_id;
        obs.stamp_ns = stamp_ns;
        obs.point_W = vp->pos_;
        obs.normal_W = vp->normal_;
        obs.uv_px = Eigen::Vector2d(u, v);
        double intensity = 0.0;
        double grad_u = 0.0;
        double grad_v = 0.0;
        if (!frame.heldout_gray_image.sample_bilinear(u, v, intensity, grad_u, grad_v)) continue;
        obs.grad_uv = Eigen::Vector2d(grad_u, grad_v);
        obs.fx = frame.fx;
        obs.fy = frame.fy;
        obs.cx = frame.cx;
        obs.cy = frame.cy;
        obs.T_C_W = frame.T_C_W;
        // 历史参考块记录本帧结束后后验曝光增益；目标帧 exposure_a 已在外部单独冻结为先验。
        obs.exposure_a = exposure_a;
        obs.exposure_b = 0.0;
        obs.intensity_sigma = intensity_sigma;
        obs.zncc_score = 0.0;
        obs.patch_side = static_cast<uint8_t>(kPatchSide);
        if (!sample_patch(frame.heldout_gray_image, u, v, obs.ref_patch)) continue;
        patches.push_back(std::move(obs));
        if (persistent_surface_id) ++counts.bound;
        known_surface_ids_.insert(surface_id);
        ++counts.total;
    }
    return counts;
}

void UnifiedObservationPipelineHook::on_keyframe_committed(
    uint64_t scan_seq, uint64_t rev_kf_id, int64_t stamp_ns, bool /*vio_updated*/,
    const StatesGroup &state, const VoxelMapManager &voxel_map,
    const VIOManager *vio_manager) {
    if (!pending_frame_active_) return;
    pending_frame_.scan_seq = scan_seq;
    pending_frame_.keyframe_id = rev_kf_id;
    pending_frame_.stamp_ns = stamp_ns;
    pending_frame_.T_W_I = Eigen::Isometry3d::Identity();
    pending_frame_.T_W_I.linear() = state.rot_end;
    pending_frame_.T_W_I.translation() = state.pos_end;
    // LIO 期间记录的 obs.point_I 是传感器固有局部观测，绝不能被 VIO 更新后的位姿反向覆写；
    // VIO 更新 T_W_I 后只据此重算世界坐标与持久 SurfaceId，超出可编码范围的点直接剔除。
    for (auto it = pending_frame_.lidar_points.begin(); it != pending_frame_.lidar_points.end();) {
        it->point_W = pending_frame_.T_W_I * it->point_I;
        it->surface_id = encode_point_surface_id(it->point_W);
        if (it->surface_id == 0) {
            it = pending_frame_.lidar_points.erase(it);
            continue;
        }
        known_surface_ids_.insert(it->surface_id);
        ++it;
    }
    // VIO 更新位姿后同步重算命中射线的格号；超出可编码范围置 0 并跳过更新。
    for (auto &ray : pending_frame_.rays) {
        if (!ray.is_hit) continue;
        const Eigen::Vector3d hit_W = pending_frame_.T_W_I * ray.hit_point_I;
        const uint64_t hit_surface_id = encode_point_surface_id(hit_W);
        if (hit_surface_id == 0) {
            ray.surface_id = 0;
            continue;
        }
        ray.surface_id = hit_surface_id;
        known_surface_ids_.insert(hit_surface_id);
    }
    // 自由射线严格复核：剔除不在 DDA 体素段内或未通过精确平面穿空核验的负射线，保持命中射线不变。
    for (auto it = pending_frame_.rays.begin(); it != pending_frame_.rays.end();) {
        if (!it->is_hit &&
            !validate_free_ray(*it, pending_frame_.T_W_I, voxel_map.unified_reversible_map_)) {
            it = pending_frame_.rays.erase(it);
            continue;
        }
        ++it;
    }
    // 目标帧曝光严格取自在 VIO 读取目标图像前冻结的先验曝光倒数；后验只写入历史参考块。
    double target_exposure_a = 1.0;
    if (vio_manager != nullptr && vio_manager->exposure_estimate_en &&
        std::isfinite(pending_prior_inv_expo_time_) && pending_prior_inv_expo_time_ > 0.0) {
        target_exposure_a = 1.0 / pending_prior_inv_expo_time_;
    }
    pending_frame_.exposure_a = target_exposure_a;
    pending_frame_.exposure_b = 0.0;
    double posterior_exposure_a = 1.0;
    if (vio_manager != nullptr && vio_manager->exposure_estimate_en &&
        std::isfinite(state.inv_expo_time) && state.inv_expo_time > 0.0) {
        posterior_exposure_a = 1.0 / state.inv_expo_time;
    }

    VisualPatchCounts visual_counts;
    const bool frame_has_vio = (vio_manager != nullptr);
    size_t frame_bound_visual_total = 0;
    if (vio_manager != nullptr) {
        // 记录 VIO 累计绑定的视觉点数；只有在帧成功入队时才写入摘要统计。
        frame_bound_visual_total = vio_manager->bound_visual_points_total_;
        Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
        if (vio_manager->new_frame_) {
            T_C_W.linear() = vio_manager->new_frame_->T_f_w_.rotationMatrix();
            T_C_W.translation() = vio_manager->new_frame_->T_f_w_.translation();
        } else {
            Eigen::Isometry3d T_C_I = Eigen::Isometry3d::Identity();
            T_C_I.linear() = vio_manager->Rci;
            T_C_I.translation() = vio_manager->Pci;
            T_C_W = T_C_I * pending_frame_.T_W_I.inverse();
        }
        double full_fx = vio_manager->fx, full_fy = vio_manager->fy;
        double full_cx = vio_manager->cx, full_cy = vio_manager->cy;
        if ((full_fx <= 0.0 || full_fy <= 0.0) && vio_manager->cam != nullptr) {
            full_fx = vio_manager->cam->fx(); full_fy = vio_manager->cam->fy();
            full_cx = vio_manager->cam->cx(); full_cy = vio_manager->cam->cy();
        }
        pending_frame_.has_camera = true;
        pending_frame_.T_C_W = T_C_W;
        pending_frame_.fx = full_fx * kGrayDownsampleScale;
        pending_frame_.fy = full_fy * kGrayDownsampleScale;
        // 2x 盒均值下采样后像元中心映射为 (c - 0.5) / 2，主点需扣除 0.25 像素偏移。
        pending_frame_.cx = full_cx * kGrayDownsampleScale - 0.25;
        pending_frame_.cy = full_cy * kGrayDownsampleScale - 0.25;
        // 优先使用 VIO 已灰度化的当前帧图像，退化时再把 img_cp 转灰度。
        cv::Mat source;
        if (vio_manager->new_frame_ && !vio_manager->new_frame_->img_.empty()) source = vio_manager->new_frame_->img_;
        if (source.empty() && !vio_manager->img_cp.empty()) source = vio_manager->img_cp;
        cv::Mat gray;
        if (to_gray8(source, gray) && full_fx > 0.0 && full_fy > 0.0) {
            // 任一项畸变非零时用 OpenCV 重映射表去畸变（不依赖 vikit 仅按 d0 判断的直通分支）；
            // 全部畸变为零时保持零额外开销直通，再做 2x 下采样。
            cv::Mat view_gray = gray;
            if (auto *pinhole = dynamic_cast<vk::PinholeCamera *>(vio_manager->cam);
                pinhole != nullptr && has_nonzero_distortion(*pinhole)) {
                cv::Mat undistorted;
                if (undistort_with_opencv_maps(gray, *pinhole, full_fx, full_fy, full_cx,
                                               full_cy, undistorted)) {
                    view_gray = undistorted;
                }
            }
            pending_frame_.heldout_gray_image = downsample_gray_2x(view_gray);
            if (pending_frame_.heldout_gray_image.valid())
                visual_counts = harvest_visual_observations(
                    *vio_manager, rev_kf_id, stamp_ns, posterior_exposure_a, pending_frame_);
        }
    }

    const bool frame_has_camera = pending_frame_.has_camera;
    {
        std::unique_lock<std::mutex> lock(worker_mutex_);
        // 有界无损背压：队列满时等待后台消费；停止/失败时立即放行并在入队前拒收。
        worker_space_cv_.wait(lock, [this] {
            return frame_queue_.size() < kMaxQueuedFrames || stop_worker_ || worker_failed_;
        });
        if (stop_worker_ || worker_failed_) {
            ++frames_rejected_;
            lock.unlock();
            pending_frame_ = ObservationFrameRecord{};
            pending_frame_active_ = false;
            return;
        }
        const size_t lidar_count = pending_frame_.lidar_points.size();
        size_t dynamic_count = 0, free_ray_count = 0;
        for (const auto &obs : pending_frame_.lidar_points) if (!obs.is_static) ++dynamic_count;
        for (const auto &ray : pending_frame_.rays) if (!ray.is_hit) ++free_ray_count;
        const size_t ray_count = pending_frame_.rays.size();
        frame_queue_.push_back(std::move(pending_frame_));
        ++frames_enqueued_;
        // 相机、视觉与射线统计只在成功入队后更新，拒收帧不得污染任何摘要计数。
        if (frame_has_camera) ++frames_with_camera_;
        lidar_points_total_ += lidar_count;
        dynamic_points_total_ += dynamic_count;
        visual_patches_total_ += visual_counts.total;
        visual_patches_bound_total_ += visual_counts.bound;
        rays_total_ += ray_count;
        free_rays_total_ += free_ray_count;
        if (frame_has_vio) last_bound_visual_points_total_ = frame_bound_visual_total;
    }
    worker_cv_.notify_one();
    pending_frame_ = ObservationFrameRecord{};
    pending_frame_active_ = false;
}

void UnifiedObservationPipelineHook::on_keyframe_aborted(uint64_t /*scan_seq*/,
                                                         uint64_t /*rev_kf_id*/,
                                                         int64_t /*stamp_ns*/,
                                                         const char * /*reason*/) {
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        ++frames_aborted_;
    }
    // 丢弃尚未提交的观测缓冲；待处理退役 ID 留待下一次检索前统一撤点。
    pending_frame_ = ObservationFrameRecord{};
    pending_frame_active_ = false;
}

std::string UnifiedObservationPipelineHook::build_summary_json(bool in_progress) const {
    const auto lifecycle = ledger_.lifecycle_summary();
    nlohmann::json summary;
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        const size_t rejected_or_failed =
            frames_rejected_ + frames_worker_failed_ + frames_unconsumed_;
        size_t unique_retired = foreground_retired_unique_.size();
        for (uint64_t surface_id : ledger_retired_unique_.values()) {
            if (!foreground_retired_unique_.count(surface_id)) ++unique_retired;
        }
        const double persistent_surface_id_pct =
            visual_patches_total_ > 0
                ? 100.0 * static_cast<double>(visual_patches_bound_total_) /
                      static_cast<double>(visual_patches_total_)
                : 0.0;
        summary["stream_path"] = stream_path_;
        summary["calibration_revision"] = calibration_revision_;
        summary["in_progress"] = in_progress;
        summary["summary_ok"] = !in_progress;
        summary["flush_ok"] = in_progress ? false : flush_ok_;
        summary["worker_failed"] = in_progress ? false : worker_failed_;
        summary["worker_error"] = worker_error_;
        summary["frames_observed"] = frames_observed_;
        summary["frames_enqueued"] = frames_enqueued_;
        summary["frames_committed"] = stream_frames_written_;
        summary["frames_aborted"] = frames_aborted_;
        summary["frames_rejected_or_failed"] = rejected_or_failed;
        summary["frames_rejected"] = frames_rejected_;
        summary["frames_worker_failed"] = frames_worker_failed_;
        summary["frames_unconsumed"] = frames_unconsumed_;
        summary["stream_frames_written"] = stream_frames_written_;
        summary["frames_with_camera"] = frames_with_camera_;
        summary["lidar_points_total"] = lidar_points_total_;
        summary["dynamic_points_total"] = dynamic_points_total_;
        summary["visual_patches_total"] = visual_patches_total_;
        summary["visual_patches_bound_total"] = visual_patches_bound_total_;
        summary["rays_total"] = rays_total_;
        summary["free_rays_total"] = free_rays_total_;
        summary["bound_visual_points_total"] = last_bound_visual_points_total_;
        summary["persistent_surface_id_pct"] = persistent_surface_id_pct;
        summary["foreground_retired_notifications_total"] =
            foreground_retired_notifications_total_;
        summary["foreground_retired_delivered_total"] = foreground_retired_delivered_total_;
        summary["foreground_retired_pending_at_exit"] = pending_retired_ids_.size();
        summary["retired_unique_tracking_capped"] = retired_unique_tracking_capped_;
        summary["foreground_retired_unique_surfaces"] = foreground_retired_unique_.size();
        summary["retired_surface_ids_total"] = foreground_retired_notifications_total_;
        summary["retired_visual_points_total"] = retired_visual_points_total_;
        summary["ledger_retired_events_total"] = ledger_retired_events_total_;
        summary["ledger_retired_unique_surfaces"] = ledger_retired_unique_.size();
        summary["retired_events_total"] =
            foreground_retired_notifications_total_ + ledger_retired_events_total_;
        summary["unique_retired_surface_ids"] = unique_retired;
    }
    nlohmann::json lc;
    lc["keyframes"] = lifecycle.keyframes;
    lc["candidate"] = lifecycle.candidate;
    lc["active"] = lifecycle.active;
    lc["verified"] = lifecycle.verified;
    lc["disputed"] = lifecycle.disputed;
    lc["archived"] = lifecycle.archived;
    summary["ledger_lifecycle"] = lc;
    return summary.dump(2) + "\n";
}

void UnifiedObservationPipelineHook::write_summary() {
    { std::lock_guard<std::mutex> lock(worker_mutex_); summary_ok_ = false; }
    if (stream_path_.empty()) return;
    // 最终摘要发布前可注入失败：返回 false 时保留构造期写出的进行中摘要，绝不落盘伪成功摘要。
    if (options_.on_before_final_summary_publish &&
        !options_.on_before_final_summary_publish()) {
        return;
    }
    const std::string payload = build_summary_json(false);
    const bool written = atomic_write_summary_json(stream_path_ + ".summary.json", payload);
    std::lock_guard<std::mutex> lock(worker_mutex_);
    summary_ok_ = written;
}

} // 命名空间 embodied_navigation::live_frontend
