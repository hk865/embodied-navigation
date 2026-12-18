#pragma once
#include <Eigen/Core>
#include <memory>

namespace livo_ghost {
// 仅物理叶持有强引用。重拟合、分裂、清退、滑图和重新建面会结束引用寿命。
struct Source {
    Eigen::Vector3d center, normal;
    Source(const Eigen::Vector3d& c, const Eigen::Vector3d& n): center(c),normal(n) {}
    bool unchanged(const Eigen::Vector3d& c, const Eigen::Vector3d& n) const {
        return (center-c).squaredNorm()<=.025*.025 && std::abs(normal.dot(n))>=.98;
    }
};
using Owner = std::shared_ptr<const Source>;
using Reference = std::weak_ptr<const Source>;

// 与关联期几何比较，避免小幅多次移动绕过代号更替。
inline bool update_source(Owner& slot, const Eigen::Vector3d& c, const Eigen::Vector3d& n) {
    if (slot && slot->unchanged(c,n)) return false;
    slot=std::make_shared<const Source>(c,n);
    return true;
}
}  // namespace livo_ghost
