#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <vector>

namespace livo_weak {
using Vec = Eigen::Vector3d;
using Rot = Eigen::Matrix3d;
using Info = Eigen::Matrix<double, 6, 6>;
using Cov = Eigen::Matrix<double, 19, 19>;

struct Axis {
    Vec w = Vec::Zero();
    double ratio = 0, translation = 0;
    bool active = false;
};

struct LocalGeometry {
    Info h = Info::Zero();
    int count = 0;
    void add(const Vec& offset, const Vec& normal, double weight);
    Axis axis() const;
};

struct Camera {
    double fx, fy, cx, cy;
    Rot camera_from_imu;
    Vec camera_offset;
    Vec ray(const cv::Point2f& u) const;
    Vec imu_step(const Rot& before, const Rot& now, const Vec& step) const;
};

struct Surface {
    Vec p, n;
    bool use;
};

struct Match {
    Vec p, b;
    int cell;
    bool validation;
};

enum class Status { no_axis, no_pair, few, singular, inliers, validation, uncertainty, parallax, ready };

struct Estimate {
    Status status = Status::no_axis;
    Vec movement = Vec::Zero();
    int corners = 0, supported = 0, tracked = 0, checked = 0, inliers = 0, cells = 0, passed = 0;
    double condition = 0, rms = 0, validation_rms = 0, sigma = 0;
};

void estimate(const Camera& camera, const Vec& direction, double dt,
              const std::vector<Match>& matches, Estimate& result);

class Tracker {
  public:
    Estimate advance(const cv::Mat& bgr, std::vector<Surface> current, const Camera& camera,
                     const Rot& before, const Rot& now, const Axis& axis, double dt);
  private:
    std::vector<Surface> surfaces_;
    cv::Mat gray_;
};

struct Update {
    double residual = 0, gain = 0, prior = 0, after = 0;
    bool conflict = false, applied = false;
};

enum class Policy { observe, conflict, continuous };

Update correct(Policy policy, const Vec& w, double speed, double sigma, double dt,
               Vec& position, Vec& velocity, Cov& covariance);

} // 命名空间 livo_weak
