// 从真实平面叶的快照渲染历史地图。此文件仅供离线评分，不链接至前端。
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using Cell = std::array<int, 3>;

template<class Scalar>
Cell cell(const Scalar* p, double h) {
    return {int(std::floor(p[0]/h)), int(std::floor(p[1]/h)), int(std::floor(p[2]/h))};
}

double intersection(const float* plane, const double* origin, const double* ray,
                    double near, double last) {
    double a = 0., b = 0.;
    for (int j = 0; j < 3; ++j) {
        a += (plane[j]-origin[j])*plane[j+3];
        b += ray[j]*plane[j+3];
    }
    if (std::abs(b) < 1e-10) return last;
    const double t = a / b;
    if (t < near || t >= last) return last;
    double dist2 = 0.;
    for (int j = 0; j < 3; ++j) {
        const double hit = origin[j]+ray[j]*t;
        if (std::abs(hit-plane[j+6]) > plane[9]+1e-6) return last;
        dist2 += (hit-plane[j])*(hit-plane[j]);
    }
    return dist2 <= 9.*plane[10]*plane[10] ? t : last;
}
} // namespace

extern "C" int render_leaf_ids(const float* planes, int n, double h,
                            const double* origins, const double* rays, int count,
                            double near, double far, float* out, int* ids) {
    const double inf = std::numeric_limits<double>::infinity();
    std::fill(out, out+count, std::numeric_limits<float>::quiet_NaN());
    if (ids) std::fill(ids, ids+count, -1);
    if (!n) return 0;
    Cell lo = cell(planes+6,h), hi = lo;
    for (int i=1; i<n; ++i) {
        const auto c = cell(planes+12*i+6,h);
        for (int j=0; j<3; ++j) {
            lo[j] = std::min(lo[j],c[j]);
            hi[j] = std::max(hi[j],c[j]);
        }
    }
    // 快照只读近场立方体。异常跨度意味着文件错误或取错了体素尺寸。
    for (int j=0; j<3; ++j)
        if (hi[j]-lo[j] > 2*std::ceil(9./h)+2) return 1;
    auto key = [&](const Cell& c) {
        return ((c[0]-lo[0])*(hi[1]-lo[1]+1)+(c[1]-lo[1]))*(hi[2]-lo[2]+1)+c[2]-lo[2];
    };
    std::vector<int> head(key(hi)+1,-1), next(n);
    for (int i=0; i<n; ++i) {
        const int k = key(cell(planes+12*i+6,h));
        next[i] = head[k];
        head[k] = i;
    }
    for (int i=0; i<count; ++i) {
        const double *o = origins+3*i, *d = rays+3*i;
        double pos[3], edge[3], step[3];
        for (int j=0; j<3; ++j) pos[j] = o[j]+near*d[j];
        Cell c = cell(pos,h);
        for (int j=0; j<3; ++j) {
            step[j] = d[j] ? h/std::abs(d[j]) : inf;
            edge[j] = d[j] ? ((c[j]+(d[j]>0))*h-o[j])/d[j] : inf;
        }
        double best = std::nextafter(far,inf);
        for (;;) {
            if (c[0]>=lo[0] && c[0]<=hi[0] && c[1]>=lo[1] && c[1]<=hi[1]
                && c[2]>=lo[2] && c[2]<=hi[2]) {
                for (int p=head[key(c)]; p>=0; p=next[p]) {
                    const double t = intersection(planes+12*p,o,d,near,best);
                    if (ids && t < best) ids[i] = p;
                    best = t;
                }
            }
            int j = edge[1]<edge[0] ? 1 : 0;
            if (edge[2]<edge[j]) j=2;
            if (edge[j]>=best) break;
            c[j] += d[j]>0 ? 1 : -1;
            edge[j] += step[j];
        }
        if (best<=far) out[i] = float(best);
    }
    return 0;
}

// 保持既有距离接口，面编号只用于本份快照内的后验统计。
extern "C" int render_leaves(const float* planes, int n, double h,
                            const double* origins, const double* rays, int count,
                            double near, double far, float* out) {
    return render_leaf_ids(planes,n,h,origins,rays,count,near,far,out,nullptr);
}
