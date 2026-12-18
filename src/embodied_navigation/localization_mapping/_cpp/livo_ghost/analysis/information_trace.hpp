#pragma once
#include <Eigen/Core>
#include <fstream>

class VoxelMapManager;

namespace livo_ghost {
class Memory;

// 只在已有状态求解后写出同匹配的反事实差分。读取方按列主序解释小矩阵。
class InformationTrace {
  public:
    using Vector = Eigen::Matrix<double, 6, 1>;
    void open();
    void begin(double time, const Memory& memory, bool soft);
    void record(const VoxelMapManager& map, int iteration,
                const Eigen::MatrixXd& jacobian, const Eigen::VectorXd& precision,
                const Eigen::VectorXd& measurement, const Vector& rhs,
                const Vector& prior, const Vector& step);
  private:
    const Memory* memory_ = nullptr;
    double stamp_ = 0;
    bool soft_ = false;
    std::ofstream out_;
};
}  // namespace livo_ghost
