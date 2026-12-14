// 统一表面观测挂钩的收尾、有界历史去重集合与 OpenCV 去畸变缓存实现。
// 从 unified_observation_hook.cpp 拆出以满足单文件 900 行上限，不改变任何行为。
#include "unified_observation_hook.hpp"

#include <algorithm>
#include <string>
#include <utility>

#include <opencv2/calib3d.hpp>
#include <vikit/pinhole_camera.h>

namespace embodied_navigation::live_frontend {

void BoundedRetiredIdSet::set_capacity(size_t capacity) {
    capacity_ = capacity;
    bool capped = false;
    evict_overflow(capped);
}

bool BoundedRetiredIdSet::insert(uint64_t surface_id, bool &capped) {
    if (surface_id == 0 || !ids_.insert(surface_id).second) return false;
    order_.push_back(surface_id);
    evict_overflow(capped);
    return true;
}

bool BoundedRetiredIdSet::erase(uint64_t surface_id) {
    if (ids_.erase(surface_id) == 0) return false;
    order_.erase(std::remove(order_.begin(), order_.end(), surface_id), order_.end());
    return true;
}

void BoundedRetiredIdSet::clear() noexcept {
    ids_.clear();
    order_.clear();
}

void BoundedRetiredIdSet::evict_overflow(bool &capped) {
    if (capacity_ == 0) return;
    while (ids_.size() > capacity_ && !order_.empty()) {
        const uint64_t oldest = order_.front();
        order_.pop_front();
        if (ids_.erase(oldest) > 0) capped = true;
    }
}

bool UnifiedObservationPipelineHook::finalize(std::string *error_out) {
    std::lock_guard<std::mutex> finalize_lock(finalize_mutex_);
    if (finalized_.load()) {
        if (!finalized_ok_ && error_out != nullptr) *error_out = finalize_error_;
        return finalized_ok_;
    }
    // 1. 唤醒后台并等待队列内积压帧全部入账写盘；后台若已故障则不再补写流尾。
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        stop_worker_ = true;
    }
    worker_cv_.notify_all();
    worker_space_cv_.notify_all();
    try {
        if (worker_thread_.joinable()) worker_thread_.join();
    } catch (const std::exception &error) {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_failed_ = true;
        flush_ok_ = false;
        if (worker_error_.empty()) {
            worker_error_ = std::string("回收后台工作线程失败: ") + error.what();
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_failed_ = true;
        flush_ok_ = false;
        if (worker_error_.empty()) worker_error_ = "回收后台工作线程失败: 未知异常";
    }

    // 2. 观测流收尾：finish() 内部执行 UEOF 尾收据、刷新、关闭与 fail 检查（含故障注入钩子）。
    bool worker_failed_before_finish = false;
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        worker_failed_before_finish = worker_failed_;
        if (worker_failed_before_finish) flush_ok_ = false;
    }
    if (writer_ != nullptr) {
        if (!worker_failed_before_finish) {
            try {
                writer_->finish();
                std::lock_guard<std::mutex> lock(worker_mutex_);
                flush_ok_ = true;
            } catch (const std::exception &error) {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                flush_ok_ = false;
                worker_failed_ = true;
                if (worker_error_.empty()) worker_error_ = error.what();
            } catch (...) {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                flush_ok_ = false;
                worker_failed_ = true;
                if (worker_error_.empty()) worker_error_ = "观测流收尾失败: 未知异常";
            }
        }
        // 无论 finish 是否成功都安全释放观测流对象（写入器析构绝不补写 UEOF）。
        try {
            writer_.reset();
        } catch (...) {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            flush_ok_ = false;
            worker_failed_ = true;
            if (worker_error_.empty()) worker_error_ = "释放观测流写入器失败";
        }
    }

    // 3. 帧计数守恒校验：observed == aborted + rejected + worker_failed + unconsumed + written。
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        const size_t accounted = frames_aborted_ + frames_rejected_ + frames_worker_failed_ +
                                 frames_unconsumed_ + stream_frames_written_;
        if (frames_observed_ != accounted) {
            worker_failed_ = true;
            const std::string conservation_error =
                "观测帧计数不守恒: observed=" + std::to_string(frames_observed_) +
                ", accounted=" + std::to_string(accounted);
            if (worker_error_.empty()) {
                worker_error_ = conservation_error;
            } else {
                worker_error_ += "; " + conservation_error;
            }
        }
    }

    // 4. 原子发布最终摘要；失败时保留构造期写入的进行中摘要并置 summary_ok_=false。
    try {
        if (!stream_path_.empty()) write_summary();
    } catch (...) {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        summary_ok_ = false;
    }

    // 5. 汇总最终状态并生成清晰错误信息，供 LIVMapper::run 向上传播。
    bool ok = false;
    std::string failure_message;
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        const size_t rejected_or_failed =
            frames_rejected_ + frames_worker_failed_ + frames_unconsumed_;
        ok = summary_ok_ && flush_ok_ && !worker_failed_ && rejected_or_failed == 0;
        if (!ok) {
            failure_message = "收尾状态异常：flush_ok=" +
                              std::string(flush_ok_ ? "true" : "false") +
                              ", summary_ok=" + std::string(summary_ok_ ? "true" : "false") +
                              ", worker_failed=" + std::string(worker_failed_ ? "true" : "false") +
                              ", frames_rejected_or_failed=" +
                              std::to_string(rejected_or_failed);
            if (!worker_error_.empty()) failure_message += ", worker_error=" + worker_error_;
        }
    }
    finalized_ok_ = ok;
    finalize_error_ = failure_message;
    finalized_.store(true);
    if (!ok && error_out != nullptr) *error_out = failure_message;
    return ok;
}

UnifiedObservationPipelineHook::RetiredTrackingStats
UnifiedObservationPipelineHook::retired_tracking_stats() const noexcept {
    try {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        RetiredTrackingStats stats;
        stats.foreground_retired_unique = foreground_retired_unique_.size();
        stats.foreground_delivered = foreground_delivered_.size();
        stats.ledger_retired_unique = ledger_retired_unique_.size();
        stats.capped = retired_unique_tracking_capped_;
        return stats;
    } catch (...) {
        return {};
    }
}

bool UnifiedObservationPipelineHook::undistort_with_opencv_maps(
    const cv::Mat &gray, const vk::PinholeCamera &camera, double fx, double fy, double cx,
    double cy, cv::Mat &out) {
    if (gray.empty() || gray.type() != CV_8UC1) return false;
    const double d0 = camera.d0();
    const double d1 = camera.d1();
    const double d2 = camera.d2();
    const double d3 = camera.d3();
    const double d4 = camera.d4();
    UndistortMapCache &cache = undistort_cache_;
    const bool cache_hit = cache.valid && cache.width == gray.cols && cache.height == gray.rows &&
                           cache.fx == fx && cache.fy == fy && cache.cx == cx && cache.cy == cy &&
                           cache.distortion[0] == d0 && cache.distortion[1] == d1 &&
                           cache.distortion[2] == d2 && cache.distortion[3] == d3 &&
                           cache.distortion[4] == d4;
    if (!cache_hit) {
        const cv::Matx33d cvK(fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
        const cv::Matx<double, 1, 5> cvD(d0, d1, d2, d3, d4);
        cv::initUndistortRectifyMap(cvK, cvD, cv::Matx33d::eye(), cvK, gray.size(), CV_16SC2,
                                    cache.map1, cache.map2);
        cache.valid = !cache.map1.empty() && !cache.map2.empty();
        cache.width = gray.cols;
        cache.height = gray.rows;
        cache.fx = fx;
        cache.fy = fy;
        cache.cx = cx;
        cache.cy = cy;
        cache.distortion[0] = d0;
        cache.distortion[1] = d1;
        cache.distortion[2] = d2;
        cache.distortion[3] = d3;
        cache.distortion[4] = d4;
    }
    if (!cache.valid) return false;
    cv::remap(gray, out, cache.map1, cache.map2, cv::INTER_LINEAR);
    return !out.empty();
}

} // 命名空间 embodied_navigation::live_frontend
