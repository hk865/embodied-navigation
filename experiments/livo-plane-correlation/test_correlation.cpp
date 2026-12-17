#include "plane_correlation.hpp"
#include <Eigen/Geometry>
#include <cassert>
#include <iostream>

using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using C = Eigen::Matrix<double,6,6>;

struct Row {
    int fit_id_, fit_version_;
    V normal_, center_, point_b_;
    C plane_var_;
};
struct Prior {
    M rot_end;
    V pos_end;
};

int main() {
    const V n = V(.2,.3,1.).normalized();
    const M rot = Eigen::AngleAxisd(.35,n).toRotationMatrix();
    const V offset(.05,-.04,.12);
    const Prior prior{rot.transpose(),V(.4,-.2,1.)};
    double worst = 0., asymmetry = 0.;
    for (int k=0; k<40; ++k) {
        const int total = 32+k;
        const Eigen::MatrixXd h = Eigen::MatrixXd::Random(total,6);
        std::vector<Row> rows;
        Eigen::MatrixXd b(total,6), r = Eigen::MatrixXd::Zero(total,total);
        Eigen::VectorXd inv(total);
        C basis = C::Random()*.015;
        if (k%2) basis.rightCols<3>().setZero();
        if (!k) basis.setZero();
        const C sigma = basis*basis.transpose();
        for (int i=0; i<total; ++i) {
            // 前四行同一编号但属于较早拟合，第五行是单点面，其余分到不同编号。
            const Row x{i<4 ? 0 : i==4 ? 10 : i%7, i<4 ? 1:2, n, V(.01,.02,.1), V::Random(),sigma};
            rows.push_back(x);
            const V p = prior.rot_end*(rot*x.point_b_+offset)+prior.pos_end;
            b.row(i) << (p-x.center_).transpose(), -n.transpose();
            for (int j=0; j<=i; ++j) {
                if (rows[j].fit_id_ == x.fit_id_ && rows[j].fit_version_ == x.fit_version_)
                    r(i,j) = r(j,i) = b.row(i)*sigma*b.row(j).transpose();
            }
            r(i,i) += .001 + .00002*i;
            if (i%6 == 1) r(i,i) *= 4.;
            inv(i) = 1./r(i,i);
        }
        inv(7) = 0.;
        r.row(7).setZero();
        r.col(7).setZero();
        r(7,7) = 1.;
        Eigen::MatrixXd retained = h;
        retained.row(7).setZero();
        const Eigen::MatrixXd ref = r.llt().solve(retained).transpose();
        const Eigen::MatrixXd raw = h.transpose()*inv.asDiagonal();
        Eigen::MatrixXd ht = raw;
        auto result = plane_correlation::apply(0,rows,prior,rot,offset,h,ht,inv);
        assert((ht-raw).isZero(0.));
        result = plane_correlation::apply(1,rows,prior,rot,offset,h,ht,inv);
        assert(result.rows == total-1 && result.groups == 9 && result.multiple == 8);
        assert(ht.col(7).isZero(0.) && (ht.col(4)-raw.col(4)).isZero(0.));
        worst = std::max(worst,(ht-ref).norm()/ref.norm());
        const C info = ht*h;
        asymmetry = std::max(asymmetry,(info-info.transpose()).norm()/info.norm());
        assert(std::abs(result.shared/info.trace()-1.) < 1e-12);
        assert(std::abs(result.independent/(raw*h).trace()-1.) < 1e-12);
        ht = raw;
        auto scalar = plane_correlation::apply(2,rows,prior,rot,offset,h,ht,inv);
        assert(scalar.scalar_error < 1e-12);
        assert(std::abs((ht*h).trace()/info.trace()-1.) < 1e-12);
    }
    // 仿真真实单位法向的零空间，也检查显著负特征值确实会阻断。
    int fallback = 0;
    for (int k=0; k<100; ++k) {
        const V direction = V::Random().normalized();
        C basis = C::Random();
        basis.topRows<3>() = ((M::Identity()-direction*direction.transpose())*basis.topRows<3>()).eval();
        const C sigma = basis*basis.transpose();
        const Row x{1,1,direction,V::Zero(),V::Zero(),sigma};
        plane_correlation::Stats st;
        const auto root = plane_correlation::factor(x,st);
        Eigen::Matrix<double,4,6> b = Eigen::Matrix<double,4,6>::Zero();
        b.topLeftCorner<3,3>().setIdentity();
        b.bottomRightCorner<1,3>() = -direction.transpose();
        assert((root*root.transpose()-b*sigma*b.transpose()).norm() < 1e-10);
        fallback += st.spectral;
    }
    bool caught = false;
    try {
        const Row invalid{1,1,n,V::Zero(),V::Zero(),-C::Identity()};
        plane_correlation::Stats st;
        plane_correlation::factor(invalid,st);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    assert(caught && fallback > 0);
    std::cout << "spectral=" << fallback << std::endl;
    std::cout << "relative=" << worst << " asymmetry=" << asymmetry << std::endl;
    assert(worst < 1e-11 && asymmetry < 1e-11);
}
