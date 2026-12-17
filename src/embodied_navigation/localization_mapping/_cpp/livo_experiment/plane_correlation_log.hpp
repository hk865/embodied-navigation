#pragma once

#include "plane_correlation.hpp"
#include <fstream>
#include <iomanip>

namespace plane_correlation {

class Recorder {
    int frame_ = 0;
    int mode_ = 0;
    std::ofstream out_;
public:
    int mode() const { return mode_; }

    void init(int mode) {
        if (mode < 0 || mode > 2) throw std::invalid_argument("experiment.correlation_mode");
        mode_ = mode;
        out_.exceptions(std::ios::badbit | std::ios::failbit);
        out_.open("correlation.csv");
        out_ << "frame,iteration,mode,rows,groups,multiple,repeat_rows,max_count,raised,"
                "independent,shared,scalar_error,spectral,negative_ratio\n" << std::setprecision(17);
    }

    void record(int iter, const Stats& s) {
        if (!iter) ++frame_;
        out_ << frame_ << ',' << iter << ',' << mode_ << ',' << s.rows << ',' << s.groups
             << ',' << s.multiple << ',' << s.repeat_rows << ',' << s.max_count << ',' << s.raised
             << ',' << s.independent << ',' << s.shared << ',' << s.scalar_error << ','
             << s.spectral << ',' << s.negative_ratio << '\n';
    }
};

static Recorder recorder;
}
