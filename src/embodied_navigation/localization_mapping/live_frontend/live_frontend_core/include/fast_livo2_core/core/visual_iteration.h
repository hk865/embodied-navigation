#pragma once

#include <cmath>
#include <cstdint>
#include <cstddef>

namespace live_visual {

// 投影可能位于相机后方或无穷远，先在浮点域判定，再转换到整数像素。
inline bool inside_image(double u, double v, int width, int height) {
    return u >= 0. && u < width && v >= 0. && v < height;
}

inline bool complete_rgb(uint32_t width, uint32_t height, uint32_t step, std::size_t bytes) {
    return width > 0 && height > 0 && step >= 3ULL * width && uint64_t(height) * step <= bytes;
}


// 每轮重投影都要覆盖整块双线性插值窗口。梯度还要向两端各读一档。
inline bool patch_fits(double u, double v, int scale, int size, int width, int height,
                       bool gradient) {
    const double left = double(size / 2 + int(gradient)) * scale;
    const double right = double(size - size / 2 + int(gradient)) * scale;
    const float col = std::floor(float(u / scale)) * scale;
    const float row = std::floor(float(v / scale)) * scale;
    return col >= left && row >= left && col + right < width && row + right < height;
}

// 迭代回退时，末次有效增益及更新标志必须跟随状态回退，不能对旧状态再套新增益。
template <class State, class Gain>
class Iteration {
  public:
    Iteration(State &state, Gain &gain)
        : state_(state), gain_(gain), previous_state_(state), previous_gain_(gain) {}

    template <class Delta>
    bool advance(const Delta &delta, const Gain &candidate) {
        if (!delta.allFinite() || !candidate.allFinite()) return false;
        previous_state_ = state_;
        previous_gain_ = gain_;
        previous_retained_ = retained;
        state_ += delta;
        gain_ = candidate;
        retained = true;
        return true;
    }

    void rollback() {
        state_ = previous_state_;
        gain_ = previous_gain_;
        retained = previous_retained_;
    }

    bool retained = false;

  private:
    State &state_;
    Gain &gain_;
    State previous_state_;
    Gain previous_gain_;
    bool previous_retained_ = false;
};

} // namespace live_visual
