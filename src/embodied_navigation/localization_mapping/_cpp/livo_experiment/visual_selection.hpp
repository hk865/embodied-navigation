#pragma once

#include <Eigen/Core>
#include <vector>

// 限单相机、顺序回放。保留原候选数组和参考管理，只在实际求解时屏蔽未选行。
namespace visual_selection {
void configure(int mode);
void geometry(const Eigen::Matrix<double, 6, 6>& info);
void begin(int frame);
void candidate(const Eigen::Vector3d& pos, double ncc);
void select(int level, int iteration, int pixels, double noise, const Eigen::MatrixXd& h,
            const Eigen::VectorXd& z, std::vector<int>& counts);
void solved(int level, int iteration, int pixels, bool valid);
void rollback(int level);
}  // namespace visual_selection
