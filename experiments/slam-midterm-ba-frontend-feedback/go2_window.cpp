// 每次进程只处理一趟历史记录。面块中心只供选帧索引使用，禁止进入位姿优化。
#include "window.hpp"
#include <iostream>

using namespace midterm;

int main() {
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    auto read = [](auto *data, size_t count) {
        std::cin.read(reinterpret_cast<char *>(data), sizeof(*data) * count);
    };
    Window fifo(false), adaptive(true);
    uint32_t frames;
    read(&frames, 1);
    for (uint32_t i = 0; i < frames; ++i) {
        auto frame = std::make_shared<Frame>();
        frame->stamp = i + 1;
        uint32_t weak, size;
        read(&weak, 1);
        read(&size, 1);
        read(frame->world.data(), 16);
        Eigen::Matrix<double, 3, Eigen::Dynamic> centers(3, size);
        read(centers.data(), centers.size());
        const Pose body = frame->world.inverse();
        frame->points.reserve(size);
        for (uint32_t j = 0; j < size; ++j)
            frame->points.push_back({body * centers.col(j), Eigen::Matrix3d::Zero()});
        for (auto *policy : {&fifo, &adaptive}) {
            const auto active = policy->push(frame, weak);
            std::cout << i << ' ' << policy->reactivated << ' ' << policy->resident();
            for (const auto &key : active)
                std::cout << ' ' << key->stamp - 1;
            std::cout << '\n';
        }
    }
}
