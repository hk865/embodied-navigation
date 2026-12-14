#pragma once
#include "fast_livo2_core/core/lag_measurements.h"
#include <fstream>

namespace lag_trial {
using namespace lag_fusion;
// 只消费按时序记录的量测文件，不接触评测真值。截断的帧不能进入滑窗。
template<class T> T scalar(std::istream &input) {
    T value;
    if (!input.read(reinterpret_cast<char *>(&value), sizeof(T))) throw std::runtime_error("truncated input");
    return value;
}
template<class M> M matrix(std::istream &input) {
    M value;
    if (!input.read(reinterpret_cast<char *>(value.data()), sizeof(double)*value.size()) || !value.allFinite())
        throw std::runtime_error("invalid measurement");
    return value;
}

struct Readings : SampleBuffer {
    explicit Readings(std::istream &in) {
        while (in.peek() != std::char_traits<char>::eof()) {
            const auto t = scalar<int64_t>(in);
            if (!samples.empty() && t <= samples.back().stamp_ns) throw std::runtime_error("unordered IMU");
            samples.push_back({t, matrix<Vec>(in), matrix<Vec>(in)});
        }
    }
};

struct Frame : Measurements {
    static size_t count(std::istream &in) {
        const auto n = scalar<uint32_t>(in);
        if (n > 1'000'000) throw std::runtime_error("bad frame size");
        return n;
    }
    explicit Frame(std::istream &in)
        : Measurements{scalar<int64_t>(in), {matrix<Mat>(in),matrix<Vec>(in),matrix<Vec>(in),
          matrix<Vec>(in),matrix<Vec>(in)}, matrix<Vec>(in),scalar<double>(in),ScanInformation(count(in))} {
        const size_t n = count(in);
        std::vector<char> bytes(n * 68);
        if (!in.read(bytes.data(), bytes.size())) throw std::runtime_error("truncated row");
        for (size_t i=0; i<n; ++i) {
            const char *data = bytes.data() + 68*i;
            uint32_t index;
            std::memcpy(&index, data, 4);
            std::array<double,8> raw;
            std::memcpy(raw.data(), data+4, 64);
            const Vec p = Eigen::Map<Vec>(raw.data());
            const Vec normal = Eigen::Map<Vec>(raw.data()+3);
            const double d = raw[6], weight = raw[7];
            add_plane(index,p,normal,d,weight);
        }
        const size_t m = count(in);
        if (m) {
            // 把视觉线性化点的增广矩阵搬到帧锚切空间。曝光按单帧公共增量消元。
            const Mat R = matrix<Mat>(in);
            const Vec p = matrix<Vec>(in);
            const auto T = camera_transform(R,p);
            patches.reserve(m);
            for (size_t j=0; j<m; ++j) {
                const Vec location = matrix<Vec>(in);
                add_patch(T,location,matrix<PatchGram>(in));
            }
        }
        center = scalar<int64_t>(in);
        if (center) {
            const auto k = count(in);
            for (size_t j=0; j<k; ++j) rejected.push_back({scalar<uint32_t>(in),matrix<Vec>(in)});
        }
    }
};
} // namespace lag_trial
