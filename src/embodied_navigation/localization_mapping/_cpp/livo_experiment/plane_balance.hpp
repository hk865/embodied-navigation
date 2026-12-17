#pragma once

#include "plane_bins.hpp"
#include <array>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace plane_quality {

inline double rank_score(int mode, const Bin& b) {
    if (mode == 1) return b.n/3.;
    if (mode == 2) return b.p/3.;
    if (mode == 3) return (b.n+b.p)/6.;
    const double stability[] = {1.5, 3., 1.5, 0.};
    return (b.n+b.p+stability[b.t])/9.;
}

struct Shift {
    int higher = 0, lower = 0;
    double gain = 0, loss = 0, low = 1, high = 1;
};

// 每个原预测标准差档内做精度守恒的重分配。只改已通过匹配的行。
class Balance {
    struct Band { double precision = 0, moment = 0, check = 0; };
    struct Candidate { int band; double score; };
    int mode_ = 0;
    std::array<double,7> slopes_{};
    std::array<Band,7> bands_{};
    std::vector<Candidate> candidates_;
    double worst_ = 0;
public:
    void read(int mode, const std::string& path) {
        std::ifstream input(path);
        mode_ = mode;
        bool seen[5][7]{};
        int m, s, n = 0;
        double beta;
        while (input >> m >> s >> beta) {
            if (m < 1 || m > 4 || s < 0 || s > 6 || seen[m][s] ||
                !(beta >= 0 && beta <= .2) || (s == 6 && beta != 0))
                throw std::runtime_error("invalid balance calibration");
            if (m == mode_) slopes_[s] = beta;
            seen[m][s] = true;
            ++n;
        }
        if (!input.eof() || n != 28) throw std::runtime_error("incomplete balance calibration");
    }
    int mode() const { return mode_; }
    double worst() const { return worst_; }
    void begin(int iteration) {
        if (!iteration) worst_ = 0;
        bands_ = {};
        candidates_.clear();
    }
    void add(const Bin& bin, double precision) {
        const double q = rank_score(mode_, bin);
        auto& band = bands_[bin.s];
        band.precision += precision;
        band.moment += precision*q;
        candidates_.push_back({bin.s,q});
    }

    template<class Matrix, class Vector>
    Shift apply(Matrix& jt, Vector& inv) {
        Shift shift;
        for (size_t i = 0; i < candidates_.size(); ++i) {
            const auto& c = candidates_[i];
            auto& b = bands_[c.band];
            const double delta = slopes_[c.band]*(c.score-b.moment/b.precision);
            if (std::abs(delta) > 1e-12) {
                const double factor = 1.+delta;
                jt.col(i) *= factor;
                inv(i) *= factor;
                if (delta > 0) {
                    ++shift.higher;
                    shift.gain += delta;
                    shift.high = std::max(shift.high, factor);
                } else {
                    ++shift.lower;
                    shift.loss -= delta;
                    shift.low = std::min(shift.low, factor);
                }
            }
            b.check += inv(i);
        }
        for (const auto& b : bands_)
            if (b.precision > 0.)
                worst_ = std::max(worst_, std::abs(b.check/b.precision-1.));
        return shift;
    }
};
}
