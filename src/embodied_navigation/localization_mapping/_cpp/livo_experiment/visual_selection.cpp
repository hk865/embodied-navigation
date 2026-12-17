#include "visual_selection.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>

namespace visual_selection {
namespace {
using Cell = std::array<int, 3>;
using Basis = Eigen::Matrix<double, 6, 2>;
struct Candidate {
    Cell cell;
    double ncc;
};
struct Projected {
    double info = 0, checked = 0;
    Eigen::Matrix2d a = Eigen::Matrix2d::Zero();
    Eigen::Vector2d b = Eigen::Vector2d::Zero();
};
struct Policy {
    int mode = 0, frame = 0;
    std::ofstream scores, steps;
    std::vector<Candidate> candidates;
    std::vector<unsigned char> mask;
    Basis u = Basis::Zero();
    double ratio = 0;
} policy;

// 以同一个图像栅格顺序、同一个局部配额选择。先筛成可线性化子集，再每八项保留约五项。
using Indices = std::vector<int>;
Indices pick(const Indices& valid, const std::vector<Projected>& rows, int arm) {
    if (!arm) return valid;
    Indices selected;
    for (int k = 0; k < int(valid.size()); k += 8) {
        int n = std::min(8, int(valid.size()) - k);
        int budget = (5 * n + 7) / 8;
        if (arm == 1) {
            for (int j = 0; j < budget; ++j)
                selected.push_back(valid[k + ((2*j + 1) * n) / (2*budget)]);
        } else {
            Indices part(valid.begin() + k, valid.begin() + k + n);
            std::stable_sort(part.begin(), part.end(), [&](int i, int j) {
                return arm == 2 ? rows[i].info > rows[j].info : rows[i].checked > rows[j].checked;
            });
            part.resize(budget);
            std::sort(part.begin(), part.end());
            selected.insert(selected.end(), part.begin(), part.end());
        }
    }
    return selected;
}

// 固定候选评估。按深度所在空间格留出，预测其光度平方残差相对于零增量的变化。
// 仅在二维弱方向内作带 2 cm 尺度先验的线性试解，原状态及协方差不变。
double held_out(const Indices& train, const Indices& test, const std::vector<Projected>& rows) {
    Eigen::Matrix2d a = 2500.0 * Eigen::Matrix2d::Identity();
    Eigen::Vector2d b = Eigen::Vector2d::Zero();
    for (int i : train) {
        a += rows[i].a;
        b += rows[i].b;
    }
    const Eigen::Vector2d dx = -a.ldlt().solve(b);
    double benefit = 0.;
    for (int i : test)
        benefit -= dx.dot(rows[i].a * dx + 2. * rows[i].b);
    return benefit;
}
}  // namespace

void configure(int mode) {
    if (mode < 0 || mode > 3) throw std::invalid_argument("bad visual selection mode");
    policy.mode = mode;
    for (auto* file : {&policy.scores, &policy.steps})
        file->exceptions(std::ios::badbit | std::ios::failbit);
    policy.scores.open("visual_options.csv");
    policy.scores << std::setprecision(15)
        << "frame,level,all,valid,arm,kept,cells,weak_ratio,info,ncc,test,benefit\n";
    policy.steps.open("visual_steps.csv");
    policy.steps << "frame,level,iteration,patches,valid,rollback\n";
}

void geometry(const Eigen::Matrix<double, 6, 6>& info) {
    // 旋转以 3 米力臂换算，坐标顺序为先旋转后平移。
    Eigen::Matrix<double, 6, 1> scale;
    scale << 1./3., 1./3., 1./3., 1., 1., 1.;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(
        scale.asDiagonal() * info * scale.asDiagonal());
    policy.u = scale.asDiagonal() * es.eigenvectors().leftCols<2>();
    policy.ratio = es.eigenvalues()[1] / std::max(1.e-12, es.eigenvalues()[5]);
}

void begin(int frame) {
    policy.frame = frame;
    policy.candidates.clear();
}
void candidate(const Eigen::Vector3d& p, double ncc) {
    policy.candidates.push_back({{int(std::floor(2*p[0])), int(std::floor(2*p[1])),
                                  int(std::floor(2*p[2]))}, ncc});
}

void select(int level, int iteration, int pixels, double noise, const Eigen::MatrixXd& h,
            const Eigen::VectorXd& z, std::vector<int>& counts) {
    const auto& points = policy.candidates;
    if (!iteration) {
        Indices valid, training, test;
        std::map<Cell, int> density;
        std::vector<Projected> rows(points.size());
        for (int i = 0; i < int(points.size()); ++i) {
            if (!counts[i]) continue;
            ++density[points[i].cell];
            valid.push_back(i);
            const auto& c = points[i].cell;
            const int fold = (c[0] + 2*c[1] + 3*c[2]) % 5;
            (fold ? training : test).push_back(i);
        }
        for (int i : valid) {
            auto& row = rows[i];
            const int offset = i * pixels;
            // 消去图块局部曝光列，仅用作选点与留出检验，实际滤波仍为原七列。
            const Eigen::Matrix<double, Eigen::Dynamic, 2> j =
                h.block(offset, 0, pixels, 6) * policy.u;
            const auto e = h.col(6).segment(offset, pixels);
            const auto r = z.segment(offset, pixels);
            const Eigen::Vector2d d = j.transpose() * e;
            const double den = std::max(1.e-12, e.squaredNorm());
            const double w = 1. / (noise * pixels * density[points[i].cell]);
            row.a = w * (j.transpose() * j - d * d.transpose() / den);
            row.b = w * (j.transpose() * r - d * (e.dot(r) / den));
            row.info = std::max(0., row.a.trace());
            const double q = std::max(0., points[i].ncc);
            row.checked = row.info * q * q;
        }
        policy.mask.assign(points.size(), 0);
        // 全量观测臂冻结同一批激光弱基和同一视觉线性化，比较所有方案。
        for (int arm = policy.mode; arm <= (policy.mode ? policy.mode : 3); ++arm) {
            const auto chosen = pick(valid, rows, arm);
            double trace = 0, consistency = 0;
            std::map<Cell, int> seen;
            for (int i : chosen) {
                if (arm == policy.mode) policy.mask[i] = 1;
                ++seen[points[i].cell];
                trace += rows[i].info;
                consistency += points[i].ncc;
            }
            policy.scores << policy.frame << ',' << level << ',' << points.size() << ','
                          << valid.size() << ',' << arm << ',' << chosen.size() << ',' << seen.size()
                          << ',' << policy.ratio << ',' << trace << ',' << consistency << ','
                          << test.size() << ',' << held_out(pick(training, rows, arm), test, rows) << '\n';
        }
    }
    if (policy.mode)
        for (std::size_t i = 0; i < counts.size(); ++i)
            if (!policy.mask[i]) counts[i] = 0;
}

void solved(int level, int iteration, int pixels, bool valid) {
    policy.steps << policy.frame << ',' << level << ',' << iteration << ',' << pixels << ','
                 << valid << ",0\n";
}
void rollback(int level) {
    policy.steps << policy.frame << ',' << level << ",-1,0,0,1\n";
}
}  // namespace visual_selection
