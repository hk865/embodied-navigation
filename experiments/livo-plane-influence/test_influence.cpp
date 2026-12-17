#include "plane_influence.hpp"
#include "plane_bins.hpp"
#include <cassert>
#include <string>

using namespace plane_influence;
struct Node {
    int mode;
    template<typename T>
    T declare_parameter(const std::string&, T) const { return mode; }
};
struct State { Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(19,19); };
struct Row { int fit_id_, fit_version_; };
struct Memory {
    plane_quality::History h[3];
    const auto& history(int id) const { return h[id]; }
};

// 六维边缘先验与含速度、偏置等交叉协方差的全状态直接重求一致。
static void exact_system() {
    const Eigen::MatrixXd l = Eigen::MatrixXd::Random(19,19);
    const Eigen::MatrixXd p = l*l.transpose()+Eigen::MatrixXd::Identity(19,19);
    Equations total;
    total.a = p.topLeftCorner<6,6>().inverse();
    std::array<Equations, 7> groups;
    for (int i=0; i<36; ++i) {
        const Vec j = Vec::Random();
        groups[i%7].add(j, i*.05+1, std::sin(i));
    }
    for (const auto& g : groups) total.append(g,1.);
    const Vec base = total.solve();
    for (int omit=0; omit<7; ++omit)
        for (const double f : {0., .75, 1.}) {
            Eigen::MatrixXd a = p.inverse();
            Eigen::VectorXd b = Eigen::VectorXd::Zero(19);
            for (int k=0; k<7; ++k) {
                const double w = k == omit ? 1.-f : 1.;
                a.topLeftCorner<6,6>() += w*groups[k].a;
                b.head<6>() += w*groups[k].b;
            }
            const Eigen::VectorXd direct = a.ldlt().solve(b);
            const Vec shift = total.difference(groups[omit],base,f);
            assert((direct.head<6>()-base-shift).norm() < 1e-12);
        }
}

static void cancellation() {
    Equations a,b,full;
    full.a.setIdentity();
    a.add(Vec::Unit(0),1.,1.);
    b.add(Vec::Unit(0),1.,-1.);
    full.append(a,1.);
    full.append(b,1.);
    assert(full.solve().isZero());
    assert(full.difference(a, full.solve(), 1.)(0) == -.5);
    assert(full.difference(b, full.solve(), 1.)(0) == .5);
    a.append(b,1.);
    assert(full.difference(a,full.solve(),1.).isZero());
}

static void rematch(int mode, int visits) {
    Model model;
    Node n{mode};
    model.init(n);
    Memory history;
    history.h[0].squares = 1.;
    history.h[0].visits = visits;
    State s;
    Eigen::MatrixXd j = Eigen::MatrixXd::Zero(3,6);
    j(0,3) = j(1,3) = j(2,4) = 1.;
    Eigen::VectorXd z(3);
    z << 4., 4., .1;
    const Eigen::VectorXd raw = Eigen::VectorXd::Ones(3);
    const double factor = visits < 3 || mode == 0 ? 1. : mode == 1 ? .25 : 0.;
    for (int round = 0; round < 2; ++round) {
        std::vector<Row> rows{{0, 2},{0, round+2},{1, 1}};
        Eigen::VectorXd inv = .7*raw;
        Eigen::MatrixXd jt = .7*j.transpose();
        model.apply(round, rows, s, j, jt, inv, z, raw, history);
        assert(inv(0)==.7*factor && inv(1)==.7*(round ? 1. : factor) && inv(2)==.7);
        assert((jt-j.transpose()*inv.asDiagonal()).norm() < 1e-15);
    }
    model.publish();
}
int main() {
    exact_system();
    cancellation();
    for (int m=0; m<=2; ++m)
        for (int visits : {2,3}) rematch(m,visits);
}
