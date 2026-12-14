#include "embodied_navigation/unified_map_core/adaptive_surface.hpp"

#include <algorithm>
#include <iostream>
#include <iomanip>
#include <limits>

using namespace embodied_navigation::unified_map;

namespace {
using Vec = Eigen::Vector3d;
using Plane = Cluster10d::GeometrySummary;

// 输入来自同次冻结回放里有序的已确认点，间隔七个中心时刻，前后窗口不共用帧。
struct Scan {
    int64_t stamp = 0;
    std::vector<Vec> points;
    std::unordered_map<uint64_t,std::vector<size_t>> bins;
    explicit Scan(std::istream &stream) {
        uint32_t n = 0;
        stream.read(reinterpret_cast<char *>(&stamp),sizeof(stamp));
        stream.read(reinterpret_cast<char *>(&n),sizeof(n));
        std::vector<float> xyz(3ULL*n);
        stream.read(reinterpret_cast<char *>(xyz.data()),sizeof(float)*xyz.size());
        if (!stream) throw std::runtime_error("truncated confirmation stream");
        for (size_t i=0;i<n;++i) {
            points.push_back(Eigen::Map<Eigen::Vector3f>(xyz.data()+3*i).cast<double>());
            bins[UnifiedReversibleMap::pack_grid_surface_id(points.back())].push_back(i);
        }
    }
};

double error(const Vec &point, const Plane &plane) {
    return std::abs(plane.normal.dot(point-plane.centroid));
}

struct Errors {
    size_t points = 0, closer = 0, worse = 0, fallback = 0;
    double single = 0., multi = 0., fine = 0., sq_single = 0., sq_multi = 0., sq_fine = 0.;
    void add(double a,double b,double c,bool coarse) {
        single += a; multi += b; fine += c;
        sq_single += a*a; sq_multi += b*b; sq_fine += c*c;
        closer += a>b; worse += b>a; fallback += coarse;
        ++points;
    }
    void write() const {
        std::cout << ',' << points << ',' << closer << ',' << worse << ',' << fallback
                  << ',' << single << ',' << multi << ',' << fine
                  << ',' << sq_single << ',' << sq_multi << ',' << sq_fine << '\n';
    }
};

void evaluate(const Scan &train, const Scan &test) {
    const std::vector<uint8_t> masks(train.points.size(),0);
    size_t eligible = 0, split = 0, revisited = 0, fine_planes = 0;
    std::array<Errors,2> errors;
    for (const auto &[key,indices] : train.bins) {
        if (indices.size()<10) continue;
        ++eligible;
        const auto parts = partition_surfaces(train.points,indices,{},masks);
        const bool divided = parts.size()==2;
        split += divided;
        Cluster10d stats;
        std::unordered_map<uint64_t,Cluster10d> cells;
        for (size_t i : indices) {
            const auto &p = train.points[i];
            stats.add_point(p);
            cells[UnifiedReversibleMap::pack_grid_surface_id(p,0.25)].add_point(p);
        }
        const Plane root = stats.eigen_geometry();
        // 固定细格用自身观测拟合。少于五点或近共线时回到同一个父平面，不能漏计难点。
        std::unordered_map<uint64_t,Plane> fine;
        for (const auto &[id,cluster] : cells) {
            const Plane f = cluster.eigen_geometry();
            if (f.valid && f.spectral_gap>=1e-4) fine.emplace(id,f);
        }
        fine_planes += fine.size();
        auto found = test.bins.find(key);
        if (found==test.bins.end()) continue;
        revisited += divided;
        for (size_t j : found->second) {
            const auto &p = test.points[j];
            // 用最近的旧采样点选面，禁止试算两项法向残差再挑小者。
            double nearest = std::numeric_limits<double>::infinity();
            size_t selected = 0;
            if (divided) {
                for (size_t k=0;k<2;++k) {
                    for (size_t i : parts[k].indices) {
                        const double d = (train.points[i]-p).squaredNorm();
                        if (d<nearest) { nearest=d; selected=k; }
                    }
                }
            }
            const double a = error(p,root), b = error(p,parts[selected].geometry);
            const auto q = fine.find(UnifiedReversibleMap::pack_grid_surface_id(p,0.25));
            const bool fallback = q==fine.end();
            const double c = fallback ? a : error(p,q->second);
            errors[0].add(a,b,c,fallback);
            if (divided) errors[1].add(a,b,c,fallback);
        }
    }
    for (size_t k=0;k<errors.size();++k) {
        std::cout << (k ? "split_only" : "all") << ',' << train.stamp << ',' << test.stamp << ','
                  << eligible << ',' << split << ',' << revisited << ',' << fine_planes;
        errors[k].write();
    }
}
} // namespace

int main() {
    std::cout << std::setprecision(17)
              << "subset,a_ns,b_ns,eligible,split,revisited,fine_planes,points,closer,worse,fallback,single,multi,fine,sq_single,sq_multi,sq_fine\n";
    while (std::cin.peek()!=std::char_traits<char>::eof()) {
        const Scan train(std::cin);
        const Scan test(std::cin);
        evaluate(train,test);
    }
}
