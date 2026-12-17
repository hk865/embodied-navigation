// 核验真正在求解器中使用的行序、预算、风险项及原始权重的对齐。
#include "lidar_match.hpp"
#include <cassert>

struct Point {
    int diag_plane_id_;
};
int main() {
    using namespace lidar_selection;
    const Matrix prior = Matrix::Identity();
    std::vector<Row> rows;
    std::vector<Point> points;
    for (int i=0; i<100; ++i) {
        rows.push_back({Vector::Unit(i%6),1.,0.,i});
        points.push_back({i});
    }
    const auto full = choose(rows,prior,Policy::Full);
    const auto uniform = choose(rows,prior,Policy::Uniform);
    const auto info = choose(rows,prior,Policy::Information);
    assert(full.size() == 100 && uniform.size() == 65 && info.size() == 65);
    assert(std::is_sorted(info.begin(),info.end()));
    assert(std::adjacent_find(info.begin(),info.end()) == info.end());
    int outlier = *std::find_if(info.begin(),info.end(),[](int i){return i%5 != 0;});
    rows[outlier].z = 100.;
    auto risk = choose(rows,prior,Policy::Risk);
    assert(risk.size() == 65 && !std::binary_search(risk.begin(),risk.end(),outlier));
    assert(choose(rows,prior,Policy::Information) == info);
    Eigen::MatrixXd h(100,6), ht(6,100);
    Eigen::VectorXd z(100), w(100);
    std::vector<double> sigma;
    std::vector<Eigen::Matrix3d> body;
    for (int i=0; i<100; ++i) {
        h.row(i) = rows[i].h.transpose();
        ht.col(i) = rows[i].h*(i+1);
        w[i] = i+1;
        z[i] = -i;
        sigma.push_back(i);
        body.push_back(Eigen::Matrix3d::Identity()*i);
    }
    bootstrap = false;
    configure("uniform");
    session().select(points, prior, h, ht, w, z, sigma, body);
    assert(points.size() == 65 && h.rows() == 65 && ht.cols() == 65 && z.size() == 65 && w.size() == 65);
    for (int j=0; j<65; ++j) {
        int i = uniform[j];
        assert(points[j].diag_plane_id_ == i && h.row(j).transpose() == rows[i].h);
        assert(ht.col(j) == rows[i].h*(i+1) && w[j] == i+1 && z[j] == -i);
        assert(sigma[j] == i && body[j](2,2) == i);
    }
    rows.resize(95);
    assert(choose(rows,prior,Policy::Risk).size() == 95);
}
