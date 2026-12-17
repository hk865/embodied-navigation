#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace plane_influence {

using Mat = Eigen::Matrix<double, 6, 6>;
using Vec = Eigen::Matrix<double, 6, 1>;

struct Equations {
    Mat a = Mat::Zero();
    Vec b = Vec::Zero();

    void add(const Vec& j, double w, double z) {
        a.noalias() += (w*j)*j.transpose();
        b.noalias() += (w*z)*j;
    }
    void append(const Equations& other, double factor) {
        a += factor*other.a;
        b += factor*other.b;
    }
    Vec solve() const { return a.partialPivLu().solve(b); }
    // fraction 为撤回的份额，返回撤回后减原解。共享的先验只能加一次。
    Vec difference(const Equations& part, const Vec& base, double fraction) const {
        return (a-fraction*part.a).partialPivLu().solve(fraction*(part.a*base-part.b));
    }
};

inline double rank_square(const Vec& d) {
    return d.tail<3>().squaredNorm() + 9.*d.head<3>().squaredNorm();
}

struct Face {
    Equations eq;
    int id, version;
    int n = 0;
    double shift = 0, angle = 0, rank = 0;
    bool top = false;
    Face(int id, int version): id(id), version(version) {}
};

// 固定 36 字节，单位米、弧度。标志位分别为高影响、历史不稳。
struct Summary {
    std::int32_t frame, id, version, rows, visits, flags;
    float rms, shift, angle;
};
static_assert(sizeof(Summary) == 36);

class Model {
    int mode_ = -1, frame_ = 0;
    std::unordered_map<int,int> retained_versions_;
    std::vector<Face> faces_;
    std::ofstream trace_, log_;
    int rows_ = 0, changed_ = 0, touched_ = 0, iterations_ = 0;
    double max_error_ = 0;

    template<class Rows, class State, class Quality>
    void classify(const Rows& rows, const State& prior, const Eigen::MatrixXd& j,
                  const Eigen::VectorXd& z, const Eigen::VectorXd& original, const Quality& quality) {
        ++frame_;
        iterations_ = touched_ = 0;
        retained_versions_.clear();
        faces_.clear();
        std::unordered_map<int,size_t> index;
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            const auto hit = index.emplace(r.fit_id_, faces_.size());
            if (hit.second) faces_.emplace_back(r.fit_id_, r.fit_version_);
            auto& f = faces_[hit.first->second];
            f.eq.add(j.row(i).transpose(), original(i), z(i));
            ++f.n;
        }

        Equations full, dropped, soft, hard;
        full.a = prior.cov.template topLeftCorner<6,6>().inverse();
        hard.a = soft.a = full.a;
        for (const auto& f : faces_) full.append(f.eq, 1.);
        const Vec base = full.solve();
        for (auto& f : faces_) {
            const Vec d = full.difference(f.eq, base, 1.);
            f.shift = d.tail<3>().norm();
            f.angle = d.head<3>().norm();
            f.rank = rank_square(d);
        }
        std::vector<size_t> order(faces_.size());
        std::iota(order.begin(), order.end(), 0);
        const size_t top = (order.size()+9)/10;
        std::partial_sort(order.begin(), order.begin()+top, order.end(), [&](size_t x, size_t y) {
            const auto& a = faces_[x];
            const auto& b = faces_[y];
            return a.rank == b.rank ? a.id < b.id : a.rank > b.rank;
        });
        for (size_t i = 0; i < top; ++i) faces_[order[i]].top = true;
        int unstable = 0, selected = 0;
        for (const auto& f : faces_) {
            const auto& h = quality.history(f.id);
            const double rms = std::sqrt(h.squares / std::max(h.visits, 1));
            const bool suspect = h.visits >= 3 && rms >= .5;
            unstable += suspect;
            if (suspect && f.top) {
                retained_versions_.emplace(f.id, f.version);
                dropped.append(f.eq, 1.);
                selected += f.n;
            }
            if (!mode_) {
                const Summary rec{frame_, f.id, f.version, f.n, h.visits, int(f.top)+2*int(suspect),
                                  float(rms), float(f.shift), float(f.angle)};
                trace_.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
            }
        }
        const Vec half = full.difference(dropped, base, .75);
        const Vec all = full.difference(dropped, base, 1.);
        // 旁观模式用原始行重建软硬两个方程，避免用同一组减法相互印证。
        max_error_ = 0.;
        if (!mode_) {
            for (size_t i=0; i<rows.size(); ++i) {
                const bool remove = selected_face(rows[i]);
                soft.add(j.row(i).transpose(), original(i)*(remove ? .25:1.), z(i));
                if (!remove) hard.add(j.row(i).transpose(), original(i), z(i));
            }
            max_error_ = std::max((soft.solve()-base-half).norm(), (hard.solve()-base-all).norm());
        }
        log_ << frame_ << ',' << mode_ << ',' << rows.size() << ',' << faces_.size() << ','
             << top << ',' << unstable << ',' << retained_versions_.size() << ',' << selected << ','
             << half.tail<3>().norm() << ',' << half.head<3>().norm() << ','
             << all.tail<3>().norm() << ',' << all.head<3>().norm() << ',' << max_error_;
    }
    template<class Row>
    bool selected_face(const Row& r) const {
        auto it = retained_versions_.find(r.fit_id_);
        return it != retained_versions_.end() && r.fit_version_ == it->second;
    }

public:
    template<class Node>
    void init(Node& node) {
        mode_ = node.template declare_parameter<int>("experiment.influence_mode", -1);
        if (mode_ < -1 || mode_ > 2) throw std::invalid_argument("experiment.influence_mode");
        if (mode_ < 0) return;
        if (!mode_) {
            trace_.exceptions(std::ios::badbit | std::ios::failbit);
            trace_.open("influence.bin", std::ios::binary);
        }
        log_.exceptions(std::ios::badbit | std::ios::failbit);
        log_.open("influence.csv");
        log_ << "frame,mode,rows,faces,top,unstable,selected,selected_rows,soft_m,soft_rad,"
                "hard_m,hard_rad,check_error,iterations,all_touched,last_rows,last_touched\n"
             << std::setprecision(17);
    }

    // 原始精度用于首轮排序。可叠加在 P5 标定后的对角精度上，须先于同面相关性。
    template<class Rows, class State, class Quality>
    void apply(int iter, const Rows& rows, const State& prior, const Eigen::MatrixXd& j,
               Eigen::MatrixXd& jt, Eigen::VectorXd& inv, const Eigen::VectorXd& z,
               const Eigen::VectorXd& original, const Quality& quality) {
        if (mode_ < 0) return;
        if (!iter) classify(rows, prior, j, z, original, quality);
        ++iterations_;
        rows_ = int(rows.size());
        changed_ = 0;
        for (size_t i=0; i<rows.size(); ++i) {
            if (!selected_face(rows[i])) continue;
            ++changed_;
            if (!mode_) continue;
            const double factor = mode_ == 1 ? .25 : 0.;
            inv(i) *= factor;
            jt.col(i) *= factor;
        }
        touched_ += changed_;
    }
    void publish() {
        if (mode_ < 0) return;
        log_ << ',' << iterations_ << ',' << touched_ << ',' << rows_ << ',' << changed_ << '\n';
    }
};

inline Model& model() {
    static Model state;
    return state;
}
}
