#include "local_window.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace livo_ghost {
int LocalWindow::Frame::cell(double relative) const {
    return static_cast<int>(std::floor(relative/step))+width/2;
}

void LocalWindow::begin(double stamp, const Point& origin, std::size_t size) {
    while (!frames_.empty() && stamp-frames_.front().time>1.2)
        frames_.pop_front();
    auto& f = frames_.emplace_back();
    f.origin = origin;
    f.time = stamp;
    f.heads.fill(-1);
    f.entries.reserve(size);
}

void LocalWindow::add(const Point& point, int id, const Point& center, const Point& normal) {
    auto& f = frames_.back();
    const int x = f.cell(point.x()-f.origin.x()), y = f.cell(point.y()-f.origin.y());
    if (x < 0 || x >= width || y < 0 || y >= width) return;
    auto& head = f.heads[y*width+x];
    f.entries.push_back({point, center, normal, head, id});
    head = static_cast<int>(f.entries.size())-1;
}

std::size_t LocalWindow::bytes() const {
    std::size_t sum = 0;
    for (const auto& f: frames_) sum += sizeof(f)+f.entries.capacity()*sizeof(Entry);
    return sum;
}

LocalFit LocalWindow::query(int id, const Point& center, const Point& normal, double first_free) const {
    LocalFit fit;
    double first = -1.;
    const double t = frames_.back().time;
    Point sum = Point::Zero();
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for (const auto& f: frames_) {
        if (f.time < first_free) continue;
        const int x = f.cell(center.x()-f.origin.x()), y = f.cell(center.y()-f.origin.y());
        bool seen = false, assigned = false;
        // 只用平面栅格加速寻址。纳入拟合的条件是三维球内，不用旧法向预筛。
        for (int a=std::max(0,x-1); a<=std::min(width-1,x+1); ++a) {
            for (int b=std::max(0,y-1); b<=std::min(width-1,y+1); ++b) {
                for (int i=f.heads[b*width+a]; i>=0; i=f.entries[i].next) {
                    const auto& p = f.entries[i];
                    const Point d = p.point-center;
                    if (d.squaredNorm() > radius*radius) continue;
                    ++fit.points;
                    sum += d;
                    scatter.noalias() += d*d.transpose();
                    seen = true;
                    if (p.id == id && std::abs(normal.dot(d)) <= .03 &&
                        (p.center-center).squaredNorm() <= .025*.025 &&
                        std::abs(p.normal.dot(normal)) >= .98) {
                        ++fit.direct;
                        assigned = true;
                    }
                }
            }
        }
        if (seen) {
            if (!fit.scans) first = f.time;
            ++fit.scans;
            fit.newest = f.time;
            fit.span = f.time-first;
        }
        if (assigned) {
            ++fit.assigned;
            fit.assigned_time = f.time;
        }
    }
    fit.match = fit.assigned >= 2 && t-fit.assigned_time <= .35;
    if (fit.points >= 6 && fit.scans >= 3 && fit.span >= .18 && t-fit.newest <= .35) {
        sum /= fit.points;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(scatter/fit.points - sum*sum.transpose());
        fit.scatter = std::sqrt(std::max(0.,eig.eigenvalues()[0]));
        fit.tangent = std::sqrt(std::max(0.,eig.eigenvalues()[1]));
        fit.offset = std::abs(sum.dot(eig.eigenvectors().col(0)));
        fit.cosine = std::abs(normal.dot(eig.eigenvectors().col(0)));
        fit.plane = fit.scatter <= .015 && fit.tangent >= .02 && fit.offset <= .03 && fit.cosine >= .975;
    }
    return fit;
}
}  // namespace livo_ghost
