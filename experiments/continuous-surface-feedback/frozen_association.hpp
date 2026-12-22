#pragma once

#include <Eigen/Core>
#include <string>
#include <vector>

struct PointToPlane;

namespace surface_prior {
// 只编入独立串行回放器，原生估计线程拥有整张只读表。
struct Usage {
    int calls = 0, considered = 0, replaced = 0, visual = 0, removed = 0;
    int queried = 0, stopped = 0, weak = 0;
    double elapsed_ms = 0.;
    int timed_rows = 0;
    double first = 0., last = -2.;
};

void configure(const std::string &file, const std::string &arm);
void associate(std::vector<PointToPlane> &rows, const Eigen::Matrix3d &rotation, const Eigen::Vector3d &origin);
void activate(const Eigen::Matrix3d &rotation, const Eigen::Vector3d &origin);
bool uses_velocity();
Eigen::Vector3d velocity_block(const Eigen::MatrixXd &jac, const Eigen::MatrixXd &weighted,
                               const Eigen::VectorXd &residual, Eigen::Ref<Eigen::MatrixXd> info);
Eigen::VectorXd velocity_solution(const Eigen::Ref<const Eigen::MatrixXd> &posterior,
                                  const Eigen::Ref<const Eigen::MatrixXd> &info,
                                  const Eigen::VectorXd &rhs, const Eigen::Vector3d &rate_rhs,
                                  const Eigen::VectorXd &prior, Eigen::Ref<Eigen::MatrixXd> gain);
bool models_motion();
void interval(double seconds);
void begin_rows();
void row_time(double milliseconds);
void marginalize(const Eigen::MatrixXd &jac, Eigen::MatrixXd &weighted);
bool exclude(const Eigen::Vector3d &point);
Usage boundary();
}
