#pragma once
/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

// LIVMapper 拆分后的内部共享头：只放无状态的诊断/管道辅助函数与公共依赖，
// 不持有任何可变全局状态，也不定义 LIVMapper 的成员函数，保证拆分前后各翻译单元行为一致。
#include <optional>

#include "LIVMapper.h"
#include "dynamic_exclusion.h"
#include "visual_iteration.h"
#include "visual_snapshot.h"
#include "multicamera_native.h"
#include <algorithm>
#include <unordered_set>
#include <cstdio>
#include <exception>
#include <nlohmann/json.hpp>
#include <map>
#include <set>
#include "diagnostics.h"
// BOUNDARY_TIMING_BEGIN include
#include "boundary_timing.h"
#include "sync_observation.h"
// BOUNDARY_TIMING_END include
#include <chrono>
#include <filesystem>
#include <thread>
#include <pthread.h>
#include <iomanip>
#include <fast_livo2_core/runner.hpp>
#include <limits>
#include <sys/syscall.h>
#include <unistd.h>
#include <vikit/camera_loader.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>

// 诊断辅助：时间戳统一折算成 ROS 纪元起的整数纳秒；接收时刻取自单调时钟，只用于求差。
inline uint64_t diag_stamp(const builtin_interfaces::msg::Time &stamp) {
    return uint64_t(stamp.sec) * 1000000000ULL + uint64_t(stamp.nanosec);
}
inline uint64_t ingress_thread_cpu() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) != 0)
        throw std::runtime_error("thread CPU clock failed");
    return uint64_t(t.tv_sec) * 1000000000ULL + t.tv_nsec;
}
inline double diag_receipt() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
inline void diag_stage(uint64_t kind, double flag, const StatesGroup &state) {
    auto &d = fastlivo_diag::Logger::instance();
    if (!d.enabled())
        return;
    std::vector<double> values{flag, diag_receipt()};
    fastlivo_diag::state(values, state);
    fastlivo_diag::append(values, state.cov);
    d.emit(kind, -1, -1, std::move(values));
}

// 入口管道辅助：时钟读取、保留字节的饱和检查与 JSON 转义，均无状态。
inline uint64_t pipeline_wall() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        throw std::runtime_error("monotonic clock failure");
    return uint64_t(t.tv_sec) * 1000000000ULL + t.tv_nsec;
}
inline size_t pipeline_add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("pipeline reservation addition");
    return a + b;
}
inline size_t pipeline_mul(size_t a, size_t b) {
    if (a && b > std::numeric_limits<size_t>::max() / a)
        throw std::overflow_error("pipeline reservation multiplication");
    return a * b;
}
inline std::string pipeline_json(const std::string &s) {
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\')
            o << '\\' << c;
        else if (c < 32)
            o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c) << std::dec;
        else
            o << c;
    }
    o << '"';
    return o.str();
}
