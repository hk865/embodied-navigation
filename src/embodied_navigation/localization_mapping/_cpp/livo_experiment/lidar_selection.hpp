#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// 同一个排序核用于固定真实测量行和前端的每次重关联。
namespace lidar_selection {
using Matrix = Eigen::Matrix<double,6,6>;
using Vector = Eigen::Matrix<double,6,1>;
enum class Policy { Full, Uniform, Information, Risk };
inline Policy active = Policy::Full;
inline bool bootstrap = true;
inline void configure(const std::string& token) {
    if (token == "full") active = Policy::Full;
    else if (token == "uniform") active = Policy::Uniform;
    else if (token == "information") active = Policy::Information;
    else if (token == "risk") active = Policy::Risk;
    else throw std::invalid_argument("invalid experiment.lidar_selection");
}
struct Row {
    Vector h;
    double w, z;
    int plane;
};
inline double metric(const Vector& v) {
    return 16. * v.head<3>().squaredNorm() + v.tail<3>().squaredNorm();
}
inline std::vector<int> choose(const std::vector<Row>& rows, Matrix prior, Policy policy) {
    const int n = int(rows.size());
    const int k = (65*n + 99)/100;
    if (policy == Policy::Full || n < 96) {
        std::vector<int> all(n);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }
    std::vector<int> chosen;
    chosen.reserve(k);
    if (policy == Policy::Uniform) {
        for (int i=0; i<k; ++i)
            chosen.push_back(int((2LL*i+1)*n/(2*k)));
        return chosen;
    }

    std::unordered_map<int,int> counts;
    for (const auto& row : rows) ++counts[row.plane];
    auto redundancy = [&](const Row& r) { return 1.+.2*(counts.at(r.plane)-1); };
    // 每五行留一个分布种子。模拟更新不改变滤波器或正式测量权重。
    prior = (.5*(prior+prior.transpose())).eval();
    for (int i=0; i<n; i+=5) {
        const auto& r = rows[i];
        const Vector a = prior*r.h;
        const double s = redundancy(r)/r.w + a.dot(r.h);
        prior.noalias() -= (a*a.transpose())/s;
        chosen.push_back(i);
    }
    std::vector<std::pair<double,int>> ranked;
    ranked.reserve(n-chosen.size());
    for (int i=0; i<n; ++i) {
        if (i%5 == 0) continue;
        const auto& r = rows[i];
        const Vector a = prior*r.h;
        const double s = 1./r.w + a.dot(r.h);
        double gain = metric(a)/(s*redundancy(r));
        if (policy == Policy::Risk) {
            const double t = r.z*r.z/s;
            gain *= 1.-t*t/(1.+t);
        }
        if (!std::isfinite(gain) || !(s>0.))
            throw std::runtime_error("invalid lidar ranking");
        ranked.emplace_back(-gain,i);
    }
    auto end = ranked.begin() + (k-int(chosen.size()));
    std::nth_element(ranked.begin(),end,ranked.end());
    for (auto i=ranked.begin(); i!=end; ++i) chosen.push_back(i->second);
    std::sort(chosen.begin(),chosen.end());
    return chosen;
}

inline Matrix information(const std::vector<Row>& rows, const std::vector<int>& indices) {
    Matrix h = Matrix::Zero();
    for (int i : indices)
        h.noalias() += (rows[i].w * rows[i].h) * rows[i].h.transpose();
    return h;
}
inline Matrix scaled(const Matrix& h) {
    Vector scale;
    scale << .25,.25,.25,1.,1.,1.;
    return scale.asDiagonal()*h*scale.asDiagonal();
}
}
