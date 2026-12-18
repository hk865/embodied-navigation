// 独立验证叶面寿命、斜入射真实支持与同格多个几何。使用补丁后的头文件。
#include "surface_source.hpp"
#include "finite_surface.hpp"
#include <iostream>
#include <stdexcept>

using namespace livo_ghost;
int main() {
    int checks=0;
    auto require=[&](bool x,const char* name) {
        ++checks;
        if (!x) throw std::runtime_error(name);
    };
    Owner owner;
    const Vec n=Vec::UnitX(), c(4.,0.,0.);
    require(update_source(owner,c,n),"new");
    Reference p=owner;
    require(!update_source(owner,c+.02*n,-n) && !p.expired(),"changed sign");
    require(update_source(owner,c+.03*n,n) && p.expired(),"accumulated drift");
    Reference other=owner;
    require(update_source(owner,c,Vec::UnitY()) && other.expired(),"new face");
    Reference q=owner;
    owner.reset();
    require(q.expired(),"removed");
    const Vec tilt(.4,std::sqrt(.84),0.), u(std::cos(.02),std::sin(.02),0.);
    Footprint hit{Vec::Zero(),c,tilt,c,.25,.10,.30,0,false,{}};
    const double r=c.dot(tilt)/u.dot(tilt);
    require(c.norm()-r>.10 && (r*u-c).norm()<.25,"example");
    hit.add(u,r);
    require(hit.supported && !hit.passed(),"actual support");
    Footprint outside{Vec::Zero(),c,tilt,c,.08,.10,.30,0,false,{}};
    outside.add(u,r);
    require(!outside.supported,"outside");
    Reentry archive;
    Reentry::Key key{4.,0.,0.,.125};
    archive.retire(key,c,n,1.);
    archive.retire(key,c+.11*n,n,3.);
    require(archive.same(key,c,-n) && archive.previous(key,c,-n)->stamp==1.,"A-B-A");
    archive.expire(91.1);
    require(!archive.same(key,c,n) && archive.same(key,c+.11*n,n),"age independently");
    archive.expire(94.);
    require(archive.entries.empty() && archive.expiry.empty(),"released");
    std::cout << "checks " << checks << '\n';
}
