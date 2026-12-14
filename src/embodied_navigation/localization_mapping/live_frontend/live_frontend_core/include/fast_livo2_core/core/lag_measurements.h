#pragma once

#include "embodied_navigation/unified_map_core/retractable_lag.hpp"
#include "fast_livo2_core/utils/so3_math.h"
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include <stdexcept>

namespace lag_fusion {
using namespace embodied_navigation::unified_map;
using Vec = Eigen::Vector3d;
using Mat = Eigen::Matrix3d;

struct SampleBuffer {
    std::vector<ImuReading> samples;
    std::vector<ImuReading> interval(int64_t a, int64_t b, double scale) const {
        // 两端只用不晚于该时刻的末次量测，防止最后一个区间使用未来 IMU。
        auto begin = std::upper_bound(samples.begin(), samples.end(), a,
            [](int64_t t, const auto &s) { return t < s.stamp_ns; });
        if (begin == samples.begin() || b <= a || b > samples.back().stamp_ns)
            throw std::runtime_error("IMU does not cover scan");
        std::vector<ImuReading> seq{*std::prev(begin)};
        for (auto it=begin; it!=samples.end() && it->stamp_ns <= b; ++it) seq.push_back(*it);
        if (seq.back().stamp_ns != b) {
            seq.push_back(seq.back());
            seq.back().stamp_ns = b;
        }
        for (size_t k=0; k<seq.size(); ++k) {
            if (k && seq[k].stamp_ns - seq[k-1].stamp_ns > 25'000'000)
                throw std::runtime_error("IMU gap");
            seq[k].accel *= scale;
        }
        // 先检查跨越左端点的原始采样间隔，避免截短时间掩盖掉包。
        seq.front().stamp_ns = a;
        return seq;
    }
};

struct Patch {
    Vec world;
    PatchGram gram;
    bool retained = true;
};

struct Mask {
    uint32_t source;
    Vec world;
};

struct Measurements {
    int64_t t;
    InertialState anchor;
    Vec gravity;
    double accel_scale;
    ScanInformation scan;
    size_t matches = 0;
    std::vector<Patch> patches;
    PatchGram visual = PatchGram::Zero();
    int64_t center = 0;
    std::vector<Mask> rejected;

    void add_plane(uint32_t index, const Vec &p, const Vec &normal, double d, double weight) {
        if (!(weight >= 0.) || !std::isfinite(weight)) throw std::runtime_error("invalid precision");
        if (weight == 0.) return;
        PoseRow row;
        row << p.cross(anchor.R.transpose()*normal), normal, normal.dot(anchor.R*p+anchor.p)+d;
        if (!row.allFinite()) throw std::runtime_error("invalid plane");
        scan.add(index, std::sqrt(weight)*row);
        ++matches;
    }

    PatchGram camera_transform(const Mat &R, const Vec &p) const {
        const Eigen::AngleAxisd aa(R.transpose()*anchor.R);
        const Vec phi = aa.angle()*aa.axis();
        PatchGram T = PatchGram::Identity();
        T.topLeftCorner<3,3>() = so3_right_jacobian(phi).inverse();
        T.block<3,1>(0,7) = phi;
        T.block<3,1>(3,7) = anchor.p-p;
        return T;
    }

    void add_patch(const PatchGram &T,const Vec &world,const PatchGram &raw) {
        patches.push_back({world, T.transpose()*raw*T});
        visual += patches.back().gram;
    }

    size_t drop_patches(const std::vector<Mask> &mask) {
        // 视觉参考点没有激光原束索引。只把邻近动态回波作为可单独消融的空间代理。
        size_t removed = 0;
        for (auto &patch : patches) {
            if (!patch.retained) continue;
            if (std::any_of(mask.begin(), mask.end(), [&](const Mask &m) {
                    return (m.world-patch.world).squaredNorm() < 0.10*0.10;
                })) {
                patch.retained = false;
                visual -= patch.gram;
                ++removed;
            }
        }
        if (removed == patches.size()) visual.setZero();
        return removed;
    }
    PoseGram rebuild() const {
        PatchGram fresh = PatchGram::Zero();
        for (const auto &p : patches) if (p.retained) fresh += p.gram;
        return scan.rebuild()+eliminate_exposure(fresh);
    }
};

inline LagPrior startup_prior() {
    LagPrior initial;
    // 唯一起点先验。此后原前端后验只用作线性化点，不作为观测反复加入。
    LagVector sigma;
    sigma << Vec::Constant(.01),Vec::Constant(.02),Vec::Constant(.1),
             Vec::Constant(.02),Vec::Constant(.1);
    initial.H.diagonal() = sigma.array().square().inverse();
    return initial;
}

} // namespace lag_fusion
