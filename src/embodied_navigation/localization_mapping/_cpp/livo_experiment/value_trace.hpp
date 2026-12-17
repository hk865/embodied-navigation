#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <array>
#include "diagnostics.h"

// 只在串行回放器的同步回调中记录。行编号独立于可能丢包的异步诊断队列。
namespace livo_value {
inline bool detailed = false;
inline bool detail() { return detailed; }
inline uint64_t serial = 0;
inline uint64_t frame() { return serial; }
inline int64_t lidar_ns = 0;
inline bool bootstrap = false;

struct Eligibility {
    bool use_for_pose, admit_to_map, retain_as_occluder, retain_for_review;
};

// 只对显式标量按顺序做摘要，不读 Eigen 对齐填充或未赋值的字段。
struct Digest {
    uint64_t hash = 14695981039346656037ULL;
    void add(double value) {
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
    }
    template<class Matrix> void matrix(const Matrix& a) {
        for (int i=0; i<a.rows(); ++i)
            for (int j=0; j<a.cols(); ++j) add(a(i,j));
    }
};

inline void begin(double stamp, bool first) {
    ++serial;
    lidar_ns = std::llround(stamp*1.e9);
    bootstrap = first;
}

struct Trace {
    std::ofstream updates, written, rows, points;
    Trace() {
        for(auto file : {&updates,&written,&rows,&points})
            file->exceptions(std::ios::failbit | std::ios::badbit);
        updates.open("lidar_digest.csv");
        updates << "frame,stamp_ns,bootstrap,iteration,final,count,rows,state,cov,prior,prior_cov\n";
        written.open("map_digest.csv");
        written << "frame,stamp_ns,count,ordered_inputs\n";
        if(detail()) {
            rows.open("lidar_rows.bin", std::ios::binary);
            points.open("map_rows.bin", std::ios::binary);
        }
    }
    template<class State> uint64_t state_hash(const State& s) {
        std::vector<double> numbers;
        fastlivo_diag::state(numbers, s);
        Digest d;
        for(double v : numbers) d.add(v);
        return d.hash;
    }
    template<class State, class Points, class Mat, class Vec>
    void update(int iter, bool final, const State& prior, const State& s, const Points& p,
                const Mat& h, const Vec& w, const Vec& z) {
        Digest inputs, cov, pcov;
        cov.matrix(s.cov);
        pcov.matrix(prior.cov);
        for(size_t i=0; i<p.size(); ++i) {
            std::array<double, 12> r{double(frame()),double(p[i].diag_source_index_),
                double(p[i].diag_plane_id_),double(p[i].layer_),w(i),z(i)};
            for(int j=0;j<6;++j) r[j+6]=h(i,j);
            for(double v : r) inputs.add(v);
            if(final && detail()) rows.write(reinterpret_cast<const char*>(r.data()),sizeof(r));
        }
        updates << frame() << ',' << lidar_ns << ',' << bootstrap << ',' << iter << ',' << final
                << ',' << p.size() << ',' << inputs.hash << ',' << state_hash(s) << ',' << cov.hash
                << ',' << state_hash(prior) << ',' << pcov.hash << '\n';
    }
    template<class Points> void write_map(const Points& p) {
        Digest d;
        for(size_t i=0;i<p.size();++i) {
            const auto& v=p[i];
            d.matrix(v.point_b); d.matrix(v.point_w); d.matrix(v.var);
            if(detail()) {
                std::array<double, 8> row{double(frame()),double(i),v.point_b[0],v.point_b[1],
                    v.point_b[2],v.point_w[0],v.point_w[1],v.point_w[2]};
                points.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
            }
        }
        written << frame() << ',' << lidar_ns << ',' << p.size() << ',' << d.hash << '\n';
    }
};
inline Trace& trace() { static Trace out; return out; }
}
