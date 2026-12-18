#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <deque>
#include <vector>

namespace livo_revisit {

struct Evidence {
    int support = 0;
    int free = 0;
    int occluded = 0;
    bool stable = false;
    bool dynamic = false;
};

// 所有坐标均为世界系米制，原点是该次激光扫描的光心。
// 同一时刻可多次试算，最后由状态拥有者串行提交一次稠密回波。
class Gate {
public:
    Gate() = default;
    std::vector<Evidence> classify(const Eigen::Vector3d &origin,
                                   const std::vector<Eigen::Vector3d> &points) const;
    void commit(double stamp, const Eigen::Vector3d &origin,
                const std::vector<Eigen::Vector3d> &points);

private:
    struct Ray {
        float x, y, z, range;
        float squared_chord(const Ray &other) const;
    };

    struct Scan {
        double stamp;
        Eigen::Vector3d origin;
        std::vector<Ray> rays;
        std::vector<std::size_t> offsets;

        Scan(double time, const Eigen::Vector3d &sensor,
             const std::vector<Eigen::Vector3d> &points);
        void vote(const Eigen::Vector3d &point, Evidence &result) const;
    };

    std::deque<Scan> history_;
};

} // namespace livo_revisit
