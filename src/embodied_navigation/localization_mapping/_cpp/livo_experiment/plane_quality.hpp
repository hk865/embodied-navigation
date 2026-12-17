#pragma once

#include "voxel_map.h"
#include "plane_balance.hpp"
#include <fstream>
#include <iomanip>

namespace plane_quality {

struct Moments {
    int rows = 0, groups = 0;
    double r2 = 0, s = 0, r = 0, r4 = 0;
    void add(double residual, double predicted, bool first) {
        const double u = residual * residual;
        ++rows;
        groups += first;
        r2 += u;
        r4 += u*u;
        s += predicted;
        r += residual;
    }
};

struct Scale {
    int rows = 0, changed = 0, fixed = 0, known = 0;
    double sum = 0, extra = 0;
    void add(double w, double a, const History& h) {
        ++rows;
        changed += a > 0.;
        fixed += h.frozen;
        known += h.visits > 0;
        sum += w;
        extra += a;
    }
};

class Model {
    // 单进程单实例，按平面编号索引，拟合版本变化时整条历史重置。
    int mode_ = 0, frame_ = 0;
    double table_[7][size]{};
    Moments bins_[size]{};
    int groups_[7][size]{};
    std::vector<History> histories_;
    std::vector<int> touched_;
    Scale final_;
    Balance balance_;
    Shift shift_;
    std::ofstream log_;

    void read(const std::string& path) {
        std::ifstream in(path);
        int m, s, n, p, v, t, count = 0;
        double a;
        bool used[7][size]{};
        while (in >> m >> s >> n >> p >> v >> t >> a) {
            Bin b{s,n,p,v,t};
            if (m < 1 || m > 6 || s < 0 || s > 6 || std::min({n,p,v,t}) < 0 ||
                std::max({n,p,v,t}) > 3 || b.project(m).index() != b.index() ||
                !(a >= 0 && a <= .003) || used[m][b.index()])
                throw std::runtime_error("invalid plane calibration");
            used[m][b.index()] = true;
            table_[m][b.index()] = a;
            ++count;
        }
        if (!in.eof() || count != 2415) throw std::runtime_error("incomplete calibration");
    }

public:
    const History& history(int id) const { return histories_[id]; }
    template<class Node>
    void init(Node& node) {
        mode_ = node.template declare_parameter<int>("experiment.quality_mode", 0);
        const auto path = node.template declare_parameter<std::string>("experiment.quality_model", "");
        if (mode_ < 0 || mode_ > 6) throw std::invalid_argument("experiment.quality_mode");
        const int redistribution = node.template declare_parameter<int>("experiment.balance_mode", 0);
        if (redistribution < 0 || redistribution > 4 || (mode_ && redistribution))
            throw std::invalid_argument("experiment.balance_mode");
        if (redistribution) balance_.read(redistribution, path);
        if (mode_) read(path);
        log_.exceptions(std::ios::badbit | std::ios::failbit);
        log_.open("scales.csv");
        log_ << "frame,mode,rows,changed,frozen,known,weight_sum,variance_sum,visits,balance,up,down,gain,loss,low,high,max_relative_error\n"
             << std::setprecision(17);
    }

    // 每轮按当前关联查同一历史。首轮原始预测只暂存，后续迭代不读本帧数据。
    template<class Rows, class Matrix, class Vector>
    void apply(int iter, const Rows& rows, const StatesGroup& prior, const Matrix& j,
               Matrix& jt, Vector& inv, const Vector& innovation) {
        const Eigen::Matrix<double,6,6> cov = prior.cov.template block<6,6>(0,0);
        final_ = {};
        const bool redistribute = balance_.mode() && frame_;
        if (redistribute) balance_.begin(iter);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            const int id = r.fit_id_;
            if (id < 0 || r.fit_version_ == 0) throw std::runtime_error("missing PCA identity");
            if (size_t(id) >= histories_.size()) histories_.resize(size_t(id)+1);
            auto& h = histories_[id];
            h.bind(r.fit_version_, r.layer_, r.fit_count_, r.fit_frozen_);
            const double R = 1. / inv(i);
            const double pred = (j.row(i)*cov*j.row(i).transpose())(0,0);
            const double S = R + std::max(0.,pred);
            const Bin b = h.select(uncertainty(S), r.fit_shape_);
            if (frame_ && iter == 0) {
                if (!h.pending) touched_.push_back(id);
                const bool first = h.add(b.s, innovation(i) / std::sqrt(S));
                if (!mode_ && !balance_.mode()) {
                    bins_[b.index()].add(innovation(i), S, first);
                    if (first)
                        for (int m = 1; m <= 6; ++m) ++groups_[m][b.project(m).index()];
                }
            }
            const double a = mode_ ? table_[mode_][b.project(mode_).index()] : 0.;
            const double w = a > 0. ? R / (R+a) : 1.;
            if (a > 0.) {
                inv(i) *= w;
                jt.col(i) *= w;
            }
            final_.add(w, a, h);
            if (redistribute) balance_.add(b, inv(i));
        }
        if (redistribute) {
            shift_ = balance_.apply(jt, inv);
            final_.changed = shift_.higher + shift_.lower;
            final_.sum += shift_.gain - shift_.loss;
        }
    }

    void publish() {
        for (int id : touched_) histories_[id].publish();
        const auto& a = final_;
        log_ << ++frame_ << ',' << mode_ << ',' << a.rows << ',' << a.changed << ','
             << a.fixed << ',' << a.known << ',' << a.sum << ',' << a.extra << ','
             << touched_.size() << ',' << balance_.mode() << ',' << shift_.higher << ','
             << shift_.lower << ',' << shift_.gain << ',' << shift_.loss << ',' << shift_.low
             << ',' << shift_.high << ',' << balance_.worst() << '\n';
        touched_.clear();
    }

    void save() const {
        if (mode_ || balance_.mode()) return;
        std::ofstream stats, groups, history;
        for (auto* f : {&stats,&groups,&history})
            f->exceptions(std::ios::badbit | std::ios::failbit);
        stats.open("quality.csv");
        groups.open("groups.csv");
        history.open("matched_planes.csv");
        stats << "s,n,p,v,t,rows,groups,sum_r2,sum_s,sum_r,sum_r4\n" << std::setprecision(17);
        groups << "mode,s,n,p,v,t,groups\n";
        history << "id,version,layer,fit,frozen,visits,sum_z,sum_z2\n" << std::setprecision(17);
        for (int i=0; i<size; ++i) {
            const Bin b = Bin::decode(i);
            const auto& h = bins_[i];
            if (h.rows)
                stats << b.s << ',' << b.n << ',' << b.p << ',' << b.v << ',' << b.t << ','
                      << h.rows << ',' << h.groups << ',' << h.r2 << ',' << h.s << ','
                      << h.r << ',' << h.r4 << '\n';
            for (int m=1; m<=6; ++m)
                if (groups_[m][i])
                    groups << m << ',' << b.s << ',' << b.n << ',' << b.p << ',' << b.v
                           << ',' << b.t << ',' << groups_[m][i] << '\n';
        }
        for (size_t i=0; i<histories_.size(); ++i) {
            const auto& h = histories_[i];
            if (h.version)
                history << i << ',' << h.version << ',' << h.layer << ',' << h.count << ','
                        << h.frozen << ',' << h.visits << ',' << h.sum << ',' << h.squares << '\n';
        }
    }
};
inline Model& model() {
    static Model state;
    return state;
}
}
