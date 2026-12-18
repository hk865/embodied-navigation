#include "local_window.hpp"
#include <cstdlib>
#include <iostream>
#include <stdexcept>

int main() {
    using livo_ghost::LocalWindow;
    using V = LocalWindow::Point;
    int count = 0;
    auto require = [&](bool valid) {
        if (!valid) throw std::runtime_error("case "+std::to_string(count));
        ++count;
    };
    const V center(-2.033,2.279,.704), n(-1.,0.,0.);
    LocalWindow window;
    auto fill = [&](double t, int id, V c, V normal, bool flat) {
        window.begin(t, {0.,0.,0.}, 8);
        for (double y: {-.065,.065}) for (double z: {-.06,.06}) {
            window.add(center+V(.004,y,flat?z:0.),id,c,normal);
            window.add(center+V(.0,y,2.),id,c,normal);
        }
    };
    for (int i=0;i<4;i++) fill(10.+.1*i,17,center,n,true);
    auto a = window.query(17,center,n,10.);
    require(a.points==16 && a.scans==4 && a.assigned==4 && a.direct==16);
    require(a.plane && a.match && a.cosine>.999 && std::abs(a.offset-.004)<1e-12);
    a = window.query(12,center,n,10.);
    require(a.plane && !a.match && a.direct==0);
    a = window.query(17,center,n,10.25);
    require(!a.plane && !a.match && a.points==4);
    require(window.bytes()>=4*8*3*sizeof(V));
    window.begin(10.68,center,0);
    a = window.query(17,center,n,10.);
    require(a.assigned==4 && !a.match && !a.plane);
    window.begin(12.,center,0);
    a = window.query(17,center,n,9.);
    require(a.points==0 && a.scans==0 && !a.match && !a.plane);
    for (int i=0;i<4;i++) fill(13.+.1*i,17,center+V(.026,0.,0.),n,true);
    a=window.query(17,center,n,13.);
    require(a.plane && !a.match);
    for (int i=0;i<4;i++) fill(14.+.1*i,17,center,V(0.,1.,0.),true);
    require(!window.query(17,center,n,14.).match);
    for (int i=0;i<4;i++) fill(15.+.1*i,17,center,-n,false);
    a=window.query(17,center,n,15.);
    require(!a.plane && a.match);
    for (int i=0;i<4;i++) fill(16.+.1*i,-1,V::Zero(),V::Zero(),true);
    a=window.query(17,center,n,16.);
    require(a.plane && !a.match && a.direct==0);
    window.begin(18.,{100.,0.,0.},0);
    window.add(center,17,center,n);
    require(window.query(17,center,n,18.).points==0);
    std::cout << count << " passed\n";
}
