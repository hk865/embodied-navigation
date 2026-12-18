#include "bearing.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace livo_weak {
namespace {
struct Pixel {
    cv::Point2f u;
    const Surface* surface;
};

class Depth {
  public:
    Depth(const std::vector<Surface>& surfaces, const Camera& camera, const cv::Size size)
        : cols_((size.width + side - 1) / side), rows_((size.height + side - 1) / side),
          grid_(cols_ * rows_) {
        for (const auto& s : surfaces) {
            if (!(s.p.z() > .25 && s.p.z() < 9.)) continue;
            const cv::Point2f u(camera.fx * s.p.x() / s.p.z() + camera.cx,
                                camera.fy * s.p.y() / s.p.z() + camera.cy);
            if (u.x >= 0 && u.y >= 0 && u.x < size.width && u.y < size.height)
                grid_[int(u.y) / side * cols_ + int(u.x) / side].push_back({u, &s});
        }
    }

    bool project(const cv::Point2f& u, const Vec& ray, Vec& point) const {
        const Surface* hit = nullptr;
        double nearest = 14. * 14.;
        double front = std::numeric_limits<double>::infinity(), back = 0;
        neighbors(u, [&](const Surface& s, double d) {
            if (d < 49.) {
                front = std::min(front, s.p.z());
                back = std::max(back, s.p.z());
            }
            if (d < nearest) {
                nearest = d;
                hit = &s;
            }
        });
        if (!hit || !hit->use || back > front * 1.06 + .12) return false;
        const double incidence = ray.dot(hit->n);
        if (std::abs(incidence) < .12) return false;
        point = ray * (hit->n.dot(hit->p) / incidence);
        return point.z() >= .5 && point.z() <= 8. && (point - hit->p).norm() <= .25;
    }

    bool visible(const cv::Point2f& u, double depth) const {
        bool visible = true;
        neighbors(u, [&](const Surface& s, double d) {
            if (d < 49. && (!s.use || s.p.z() + .30 + .05 * depth < depth))
                visible = false;
        });
        return visible;
    }

  private:
    template<class Fn>
    void neighbors(const cv::Point2f& u, const Fn& fn) const {
        const int x = int(u.x) / side, y = int(u.y) / side;
        for (int j = std::max(0, y - 1); j <= std::min(rows_ - 1, y + 1); ++j)
            for (int i = std::max(0, x - 1); i <= std::min(cols_ - 1, x + 1); ++i)
                for (const auto& p : grid_[j * cols_ + i]) {
                    const auto delta = p.u - u;
                    fn(*p.surface, delta.dot(delta));
                }
    }
    static constexpr int side = 16;
    int cols_, rows_;
    std::vector<std::vector<Pixel>> grid_;
};

void measure(const cv::Mat& prev, const cv::Mat& next, const Camera& camera,
             const Depth& source, const Depth& target, const Rot& from_now,
             const Vec& direction, double dt, Estimate& result) {
    // 不以历史平移或视场正负作初始光流。几何筛选先于双向跟踪。
    std::vector<cv::Point2f> corners, original;
    std::vector<Vec> points;
    cv::goodFeaturesToTrack(prev, corners, 500, .003, 10.);
    result.corners = int(corners.size());
    const cv::Rect2f inner(12, 12, prev.cols - 24, prev.rows - 24);
    for (auto u : corners) {
        Vec p;
        if (inner.contains(u) && source.project(u, camera.ray(u), p)) {
            points.push_back(p);
            original.push_back(u);
        }
    }
    result.supported = int(points.size());
    result.status = Status::few;
    if (points.size() < 16) return;
    std::vector<cv::Point2f> other, back;
    std::vector<unsigned char> forward, backward;
    std::vector<float> diff, reverse;
    cv::calcOpticalFlowPyrLK(prev, next, original, other, forward, diff, {21, 21}, 3);
    cv::calcOpticalFlowPyrLK(next, prev, other, back, backward, reverse, {21, 21}, 3);
    std::vector<Match> pairs;
    for (size_t i = 0; i < points.size(); ++i) {
        if (!forward[i] || !backward[i] || diff[i] > 22. || reverse[i] > 22. ||
            !inner.contains(other[i]) || cv::norm(back[i] - original[i]) > 1.) continue;
        const Vec ray = from_now * camera.ray(other[i]);
        if (ray.z() < .25 || !target.visible(other[i], (from_now.transpose() * points[i]).z()))
            continue;
        const int x = int(original[i].x), y = int(original[i].y);
        const int cell = (y * 3 / prev.rows) * 4 + x * 4 / prev.cols;
        const bool validation = (x / 32 + 3 * (y / 32)) % 4 == 0;
        pairs.push_back({points[i], ray / ray.z(), cell, validation});
    }
    estimate(camera, direction, dt, pairs, result);
}
} // 匿名命名空间

Estimate Tracker::advance(const cv::Mat& bgr, std::vector<Surface> current, const Camera& camera,
                          const Rot& before, const Rot& now, const Axis& axis, double dt) {
    Estimate result;
    cv::Mat frame;
    if (bgr.channels() == 3) cv::cvtColor(bgr, frame, cv::COLOR_BGR2GRAY);
    else frame = bgr.clone();
    if (axis.active) {
        result.status = Status::no_pair;
        if (!gray_.empty() && gray_.size() == frame.size() && dt > 0. && dt < .16) {
            const Rot cw = camera.camera_from_imu * before.transpose();
            const Rot from_now = cw * now * camera.camera_from_imu.transpose();
            measure(gray_, frame, camera, Depth(surfaces_, camera, frame.size()),
                    Depth(current, camera, frame.size()), from_now, cw * axis.w, dt, result);
        }
    }
    gray_ = std::move(frame);
    surfaces_ = std::move(current);
    return result;
}
} // 命名空间 livo_weak
