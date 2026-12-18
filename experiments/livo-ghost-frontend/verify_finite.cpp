// 真实光束的交点、重复方向和多世代重访记录。
#include "finite_surface.hpp"
#include <iostream>
#include <stdexcept>

using namespace livo_ghost;
namespace {
int checks=0;
void require(bool x, const char* msg) {
    ++checks;
    if (!x) throw std::runtime_error(msg);
}
Footprint sample() {
    return {Vec::Zero(),Vec(2.,0,0),Vec::UnitX(),Vec(2.,0,0),.125,.03,.3,0,false,{}};
}
void finite() {
    auto hit=sample();
    const Vec a=Vec::UnitX(), b=Vec(2.,.05,0).normalized(), c=Vec(2.,-.05,0).normalized();
    hit.add(a,3.);
    hit.add(b,3.);
    hit.add(a,3.);
    require(!hit.passed() && hit.distinct==2,"duplicate");
    hit.add(Vec(2.,.11,0).normalized(),3.);
    hit.add(Vec(2.,0,.15).normalized(),3.);
    hit.add(Vec::UnitY(),3.);
    require(!hit.passed() && hit.distinct==2,"outside");
    hit.add(c,3.);
    require(hit.passed(),"hit");
    hit.add(b,2.01);
    require(!hit.passed() && hit.contested,"near");
    hit=sample();
    hit.normal=-hit.normal;
    hit.add(a,2.8);hit.add(b,2.8);hit.add(c,2.8);
    require(hit.passed(),"flipped");
    hit=sample();
    hit.add(a,2.30);
    require(hit.contested,"short");
    hit=sample();
    hit.radius=.2;
    hit.add(Vec(2.,.13,0).normalized(),3.);
    require(!hit.distinct && !hit.contested,"box");
}
void ledger() {
    const Vec c=Vec(1,1,1), n=Vec::UnitZ();
    Reentry::Key a{1,1,1,.125}, b{1,1,1,.25};
    Reentry r;
    r.retire(a,c,n,5.);
    require(r.same(a,c,-n) && !r.same(b,c,n),"same or other size");
    require(!r.same(a,c+n*.11,n),"other depth");
    require(!r.same(a,c+Vec::UnitY()*.125,n),"other center");
    require(!r.same(a,c,Vec::UnitX()),"other normal");
    r.expire(95.);
    require(r.same(a,c,n),"closed time");
    r.retire(a,c+n*.11,n,95.);
    r.expire(96.);
    require(!r.same(a,c,n) && r.same(a,c+n*.11,n),"replace");
    r.expire(186.);
    require(r.entries.empty() && r.expiry.empty(),"expire");
}
}
int main() {
    finite();
    ledger();
    std::cout << "checks " << checks << '\n';
}
