// 固定公共记录中的末轮点面候选。按面整体留出，避免相同平面同时选点与评分。
#include "lidar_selection.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iomanip>

using namespace lidar_selection;
void compare(int frame, const std::vector<Row>& fit, const std::vector<Row>& test) {
    if (frame <= 1) return;
    Matrix p = Matrix::Identity();
    p.diagonal() << .000025,.000025,.000025,.0004,.0004,.0004;
    const auto all = choose(fit,p,Policy::Full);
    const Matrix h = scaled(information(fit,all));
    const Vector weak = Eigen::SelfAdjointEigenSolver<Matrix>(h).eigenvectors().col(0);
    const double ref = weak.dot(h*weak);
    for (const auto* mode : {"full","uniform","information","risk"}) {
        configure(mode);
        const auto keep = choose(fit,p,active);
        const Matrix j = information(fit,keep);
        Vector b = Vector::Zero();
        for (int i : keep) b.noalias() += (fit[i].w*fit[i].z)*fit[i].h;
        Matrix normal = j;
        normal.diagonal() += p.diagonal().cwiseInverse();
        const Vector x = normal.ldlt().solve(b);
        double err = 0., base = 0.;
        for (const auto& r : test) {
            const double e = r.z-r.h.dot(x);
            err += r.w*e*e;
            base += r.w*r.z*r.z;
        }
        std::cout << mode << ',' << frame << ',' << fit.size() << ',' << keep.size() << ','
                  << test.size() << ',' << base << ',' << err << ',' << ref << ','
                  << weak.dot(scaled(j)*weak) << ',' << std::sqrt(metric(x)) << '\n';
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream in(argv[1],std::ios::binary);
    if (!in) return 3;
    std::cout << std::setprecision(17)
              << "arm,frame,fit,keep,test,base,error,weak_all,weak_keep,step_m\n";
    std::vector<Row> fit, test;
    int frame = 0;
    std::array<double,12> y;
    while (in.read(reinterpret_cast<char*>(y.data()),sizeof(y))) {
        if (frame != int(y[0])) {
            compare(frame,fit,test);
            fit.clear();
            test.clear();
            frame = int(y[0]);
        }
        const std::uint32_t plane = std::uint32_t(y[2]);
        auto& group = (plane*2654435761U < 858993459U) ? test : fit;
        group.push_back({Eigen::Map<const Vector>(y.data()+6), y[4],y[5],int(plane)});
    }
    if (!frame || !in.eof() || in.gcount()) return 4;
    compare(frame,fit,test);
}
