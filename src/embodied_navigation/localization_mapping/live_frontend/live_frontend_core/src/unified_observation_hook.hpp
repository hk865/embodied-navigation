#pragma once
// 统一表面观测管线挂钩：把前端 LiDAR/相机观测持久化到统一步骤账本并输出因果观测流。
// 仅在 ROS 参数 unified_map.surface_observation_enabled 为 true 时挂载；默认路径不构造本对象。
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>

#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "surface_pipeline_hook.hpp"

namespace vk {
class PinholeCamera;
}

namespace embodied_navigation::live_frontend {

using embodied_navigation::unified_map::ObservationFrameRecord;
using embodied_navigation::unified_map::ObservationStreamWriter;
using embodied_navigation::unified_map::UnifiedSurfaceLedger;
using embodied_navigation::unified_map::VisualPatchObservation;

// 有界 FIFO 去重集合：unordered_set 判重、deque 记录插入顺序；超过容量上限时淘汰最旧编号并置裁剪标记。
class BoundedRetiredIdSet {
  public:
    BoundedRetiredIdSet() = default;
    explicit BoundedRetiredIdSet(size_t capacity) : capacity_(capacity) {}

    // 设置容量上限；0 表示不裁剪。缩容时立即按 FIFO 淘汰最旧编号。
    void set_capacity(size_t capacity);
    // 插入编号，返回是否为首次插入；发生容量淘汰时置 capped 为 true。
    bool insert(uint64_t surface_id, bool &capped);
    // 删除编号；同时清理 FIFO 顺序队列，保证集合与顺序队列内存均有界。
    bool erase(uint64_t surface_id);
    [[nodiscard]] bool count(uint64_t surface_id) const noexcept {
        return ids_.count(surface_id) != 0;
    }
    [[nodiscard]] size_t size() const noexcept { return ids_.size(); }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] const std::unordered_set<uint64_t> &values() const noexcept { return ids_; }
    void clear() noexcept;

  private:
    // 按 FIFO 顺序淘汰超出容量上限的编号。
    void evict_overflow(bool &capped);
    size_t capacity_ = 0;
    std::unordered_set<uint64_t> ids_;
    std::deque<uint64_t> order_;
};

// 统一观测挂钩的纯 C++ 注入选项：故障注入回调在后台线程每帧出队后、写入观测流前调用。
struct UnifiedObservationHookOptions {
    // 入参是即将写出的 0-based 帧序号；回调抛异常即进入后台工作线程故障路径。
    std::function<void(size_t frame_idx)> before_write_frame_for_test;
    // 观测流写完 UEOF 尾收据并刷新后的故障注入钩子；可向流设置 failbit 模拟流尾刷新后故障。
    std::function<void(std::ostream &)> after_footer_hook;
    // 观测流关闭前回调；返回 false 即注入关闭前故障，使 finish() 抛出关闭失败。
    std::function<bool()> on_before_stream_close;
    // 最终摘要原子发布前回调；返回 false 即注入最终摘要发布失败，保留初始进行中摘要。
    std::function<bool()> on_before_final_summary_publish;
    // 前台与台账历史去重集合容量上限；0 表示按账本配置 max_surfaces*4（至少 16384）自动计算。
    size_t max_tracked_retired_ids = 0;
};

// 表面观测挂钩实现：主线程只按配对契约做有界缓冲，后台工作线程独占台账入账与观测流落盘。
class UnifiedObservationPipelineHook : public SurfacePipelineHook {
  public:
    UnifiedObservationPipelineHook(std::string stream_path, uint64_t calibration_revision,
                                   UnifiedObservationHookOptions options = {});
    ~UnifiedObservationPipelineHook() noexcept override;

    // 在 LIO 更新与可逆地图写入之后缓冲本扫描的静态/动态激光点、射线与曝光先验。
    void on_post_lio_surfaces(uint64_t scan_seq, uint64_t rev_kf_id, int64_t stamp_ns,
                              const StatesGroup &state, const VoxelMapManager &voxel_map,
                              const PointCloudXYZI::Ptr &feats_down_body) override;

    // 在 VIO 检索前按表面 ID 一次性撤除已退役表面的视觉点，避免悬垂引用。
    void on_pre_vio_retrieve(int64_t stamp_ns, VIOManager &vio_manager) override;

    // 关键帧正常提交：复核自由射线、补齐相机观测、入账统一表面账本并写出一帧观测记录。
    void on_keyframe_committed(uint64_t scan_seq, uint64_t rev_kf_id, int64_t stamp_ns,
                               bool vio_updated, const StatesGroup &state,
                               const VoxelMapManager &voxel_map,
                               const VIOManager *vio_manager) override;

    // 关键帧被丢弃：丢弃未提交的观测缓冲并累计中止计数。
    void on_keyframe_aborted(uint64_t scan_seq, uint64_t rev_kf_id, int64_t stamp_ns,
                             const char *reason) override;

    // 显式幂等收尾：汇合后台线程、检查观测流 UEOF/刷新/关闭与最终摘要原子发布；
    // 失败返回 false 并把清晰原因写入 error_out（重复调用返回同一结果），由调用方向上报错。
    bool finalize(std::string *error_out = nullptr) override;

    // 历史去重集合有界性诊断快照：仅供测试与运行期核对容量上限，不参与任何决策。
    struct RetiredTrackingStats {
        size_t foreground_retired_unique = 0;
        size_t foreground_delivered = 0;
        size_t ledger_retired_unique = 0;
        bool capped = false;
    };
    [[nodiscard]] RetiredTrackingStats retired_tracking_stats() const noexcept;

    // 以下只读查询接口全部内部加锁，可在运行期与析构期安全调用。
    [[nodiscard]] bool summary_ok() const noexcept;
    [[nodiscard]] bool flush_ok() const noexcept;
    [[nodiscard]] bool worker_failed() const noexcept;
    [[nodiscard]] size_t frames_rejected_or_failed() const noexcept;
    [[nodiscard]] size_t frames_committed() const noexcept;
    [[nodiscard]] size_t frames_enqueued() const noexcept;
    [[nodiscard]] size_t frames_observed() const noexcept;
    [[nodiscard]] size_t frames_aborted() const noexcept;

  private:
    // 视觉补丁计数：由采集函数返回，仅在帧成功入队时累加到摘要统计。
    struct VisualPatchCounts {
        size_t total = 0;
        size_t bound = 0;
    };
    // 撤销单条尚未下发的待处理退役通知，回退事件计数并在从未下发时移除唯一集合。
    void cancel_pending_retirement(uint64_t surface_id);
    // 把待退役表面 ID 去重后记入待处理队列（绝不写入观测帧的 retired_surface_ids）。
    void queue_retired_id(uint64_t surface_id);
    // 采集当前帧视觉 patch 观测；exposure_a 是历史参考块使用的本帧后验曝光增益。
    VisualPatchCounts harvest_visual_observations(const VIOManager &vio_manager,
                                                  uint64_t rev_kf_id, int64_t stamp_ns,
                                                  double exposure_a,
                                                  ObservationFrameRecord &frame);
    // 查询并清理当前活跃且已进入 Disputed/Archived 的表面。
    void scan_retired_surfaces(const VoxelMapManager &voxel_map);
    // 在线地图 reset_generation 变化时清理全部在线派生状态并回退未下发通知。
    void sync_online_reset_generation(const VoxelMapManager &voxel_map);
    // 构造摘要 JSON 文本；in_progress=true 时输出进行中占位摘要。
    [[nodiscard]] std::string build_summary_json(bool in_progress) const;
    // 原子发布最终摘要并记录 summary_ok_。
    void write_summary();
    // 后台工作线程：独占台账入库、退役 ID 收集与二进制观测流落盘。
    void worker_loop() noexcept;
    // 工作线程异常统一收口：累计失败帧与滞留队列并唤醒主线程。
    void mark_worker_failure(const std::string &message, bool frame_in_flight) noexcept;
    // 构造期初始化失败时统一置为失败关闭状态并记录原因。
    void mark_initialization_failure(const std::string &message) noexcept;
    // 用 OpenCV 重映射表对整幅灰度图去畸变；按图像宽高、内参与五项畸变系数复用实例内缓存。
    bool undistort_with_opencv_maps(const cv::Mat &gray, const vk::PinholeCamera &camera,
                                    double fx, double fy, double cx, double cy, cv::Mat &out);

    // ---- 共享同步状态：以下全部成员均受 worker_mutex_ 严格保护 ----
    mutable std::mutex worker_mutex_;
    std::condition_variable worker_cv_;
    std::condition_variable worker_space_cv_;
    std::deque<ObservationFrameRecord> frame_queue_;
    bool stop_worker_ = false;
    bool worker_failed_ = false;
    std::string worker_error_;
    // 只有 finish 与 flush 均成功后才为真；初始与任意失败路径必须保持为假。
    bool flush_ok_ = false;
    // 只有最终摘要原子 rename 成功后才为真。
    bool summary_ok_ = false;
    size_t stream_frames_written_ = 0;
    // 帧记账分量：frames_observed == frames_aborted + frames_rejected_or_failed +
    // stream_frames_written；frames_rejected_or_failed = rejected + worker_failed + unconsumed。
    size_t frames_observed_ = 0;
    size_t frames_enqueued_ = 0;
    size_t frames_aborted_ = 0;
    size_t frames_rejected_ = 0;
    size_t frames_worker_failed_ = 0;
    size_t frames_unconsumed_ = 0;
    size_t frames_with_camera_ = 0;
    size_t lidar_points_total_ = 0;
    size_t dynamic_points_total_ = 0;
    size_t visual_patches_total_ = 0;
    size_t visual_patches_bound_total_ = 0;
    size_t rays_total_ = 0;
    size_t free_rays_total_ = 0;
    size_t last_bound_visual_points_total_ = 0;
    // 前台退役通知与后台台账流内退役事件分开统计；唯一集合用于计算并集规模。
    size_t foreground_retired_notifications_total_ = 0;
    // 已实际下发到 VIO 退役接口的前台退役通知累计数（不回退）。
    size_t foreground_retired_delivered_total_ = 0;
    size_t retired_visual_points_total_ = 0;
    size_t ledger_retired_events_total_ = 0;
    // 三类历史去重集合均按 max_tracked_retired_ids 有界 FIFO 裁剪，避免长序列无界增长。
    BoundedRetiredIdSet foreground_retired_unique_;
    BoundedRetiredIdSet foreground_delivered_;
    BoundedRetiredIdSet ledger_retired_unique_;
    bool retired_unique_tracking_capped_ = false;
    // 有界无损队列容量：10 Hz 下约 51 秒缓冲，主线程满队列时背压等待而非丢帧。
    static constexpr size_t kMaxQueuedFrames = 512;

    // ---- 收尾状态：终态由 finalize_mutex_ 保护，finalized_ 用原子量供析构兜底判断 ----
    std::mutex finalize_mutex_;
    std::atomic<bool> finalized_{false};
    bool finalized_ok_ = false;
    std::string finalize_error_;

    // ---- 主 SLAM 线程专属状态：仅由回调以及析构 join 之后访问 ----
    std::string stream_path_;
    uint64_t calibration_revision_ = 1;
    UnifiedObservationHookOptions options_;
    ObservationFrameRecord pending_frame_;
    bool pending_frame_active_ = false;
    // 上一次 on_post_lio_surfaces 在 VIO 读取目标帧图像前冻结的曝光先验倒数。
    double pending_prior_inv_expo_time_ = std::numeric_limits<double>::quiet_NaN();
    // 在线可逆地图重置代次与在线派生集合；代次变化时整体清空并回退未下发通知。
    uint64_t last_online_reset_generation_ = 0;
    std::unordered_set<uint64_t> known_surface_ids_;
    // 当前仍在线且处于 Disputed/Archived 的已报告表面集合，用于有界清理。
    std::unordered_set<uint64_t> retired_reported_;
    std::vector<uint64_t> pending_retired_ids_;
    std::unordered_set<uint64_t> pending_retired_set_;
    // VisualPoint 裸指针到稳定观测点编号的映射（仅观测用途，退役时清理）。
    std::unordered_map<const VisualPoint *, uint64_t> visual_point_ids_;
    uint64_t next_visual_point_id_ = 1;
    // 去畸变重映射表缓存：仅主 SLAM 线程在关键帧提交时访问，参数或尺寸变化时重建。
    struct UndistortMapCache {
        bool valid = false;
        int width = 0;
        int height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        double distortion[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        cv::Mat map1;
        cv::Mat map2;
    };
    UndistortMapCache undistort_cache_;

    // ---- 后台工作线程专属状态：仅由 worker_loop 以及析构 join 之后访问 ----
    // 台账与观测流在构造函数内先于 worker_thread_ 启动完成初始化，之后只归后台线程所有。
    embodied_navigation::unified_map::UnifiedSurfaceLedger ledger_;
    std::unique_ptr<embodied_navigation::unified_map::ObservationStreamWriter> writer_;
    std::thread worker_thread_;
};

} // 命名空间 embodied_navigation::live_frontend
