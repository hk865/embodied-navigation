#pragma once
#include "lidar_selection.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>

// 重关联后的最终行与原有顺序一起收缩。原始 pv 写图数组不参与此操作。
namespace lidar_selection {
class Session {
    std::ofstream file;
    std::vector<Row> rows;
    std::vector<int> picked;
    int count = 0;
    double selection_ms = 0.;
public:
    Session() {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open("selection.csv");
        file << "frame,iter,final,bootstrap,candidates,selected,ms,all_h,kept_h\n"
             << std::setprecision(17);
    }
    template<class Points>
    void select(Points& points, const Matrix& prior, Eigen::MatrixXd& h, Eigen::MatrixXd& ht,
                Eigen::VectorXd& w, Eigen::VectorXd& z,
                std::vector<double>& sigma, std::vector<Eigen::Matrix3d>& body) {
        count = int(points.size());
        rows.clear();
        rows.reserve(count);
        for (int i=0; i<count; ++i)
            rows.push_back({h.row(i).transpose(),w[i],z[i],points[i].diag_plane_id_});
        const auto start = std::chrono::steady_clock::now();
        picked = choose(rows,prior,bootstrap ? Policy::Full : active);
        if (int(picked.size()) != count) {
            int dst = 0;
            for (const int src : picked) {
                if (dst != src) {
                    h.row(dst) = h.row(src);
                    ht.col(dst) = ht.col(src);
                    z[dst] = z[src];
                    w[dst] = w[src];
                    points[dst] = points[src];
                    if (!sigma.empty()) {
                        sigma[dst] = sigma[src];
                        body[dst] = body[src];
                    }
                }
                ++dst;
            }
            h.conservativeResize(dst,6);
            ht.conservativeResize(6,dst);
            w.conservativeResize(dst);
            z.conservativeResize(dst);
            points.resize(dst);
        }
        selection_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
    void finish(int iter, bool final) {
        static int frame = 1;
        file << frame << ',' << iter << ',' << final << ',' << bootstrap << ','
             << count << ',' << picked.size() << ',' << selection_ms;
        if (final) {
            const auto every = choose(rows, Matrix::Identity(), Policy::Full);
            for (const auto* idx : {&every, static_cast<const std::vector<int>*>(&picked)}) {
                const Matrix m = scaled(information(rows,*idx));
                file << ',';
                for (int i=0; i<6; ++i)
                    for (int j=i; j<6; ++j) file << (i==0 && j==0 ? "" : " ") << m(i,j);
            }
            bootstrap = false;
            ++frame;
        } else file << ",,";
        file << '\n';
    }
};
inline Session& session() {
    static Session trace;
    return trace;
}
}
