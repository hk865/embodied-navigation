#pragma once
#include <Eigen/Core>
#include <array>
#include <deque>
#include <vector>

namespace livo_ghost {
struct LocalFit {
    int points = 0, scans = 0, assigned = 0, direct = 0;
    double span = 0., newest = -1., assigned_time = -1.;
    double scatter = -1., tangent = -1., offset = -1., cosine = -1.;
    bool plane = false, match = false;
};

class LocalWindow {
  public:
    using Point = Eigen::Vector3d;
    void begin(double stamp, const Point& origin, std::size_t size);
    void add(const Point& point, int id, const Point& center, const Point& normal);
    LocalFit query(int id, const Point& center, const Point& normal, double first_free) const;
    std::size_t bytes() const;

  private:
    static constexpr int width = 128;
    static constexpr double step = .20;
    static constexpr double radius = .12;
    struct Entry {
        Point point, center, normal;
        int next, id;
    };
    struct Frame {
        Point origin;
        double time;
        std::array<int,width*width> heads;
        std::vector<Entry> entries;
        int cell(double relative) const;
    };
    std::deque<Frame> frames_;
};
}  // namespace livo_ghost
