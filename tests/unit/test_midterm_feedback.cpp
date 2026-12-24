#include "window.hpp"
#include <cassert>

using namespace midterm;
using Eigen::Matrix3d;

Key makeFrame(int i, double y = 0, double center = 5.5) {
    auto k = std::make_shared<Frame>();
    k->stamp = i;
    k->world.translation() = Point(.5, .5+y, .5);
    k->points.push_back({Point(center-.5,-y,0), Matrix3d::Identity()});
    k->index();
    return k;
}

void budget() {
    Window fifo(false), adaptive(true);
    for (int i=1; i<=4000; ++i) {
        auto k = makeFrame(i);
        const auto base = fifo.push(k, true);
        const auto active = adaptive.push(k, i!=5 && i<4000);
        assert(base.size()==std::min(i,10) && active.size()==base.size());
        assert(base.front()->stamp==std::max(1,i-9) && base.back()==k && active.back()==k);
        assert(fifo.resident()<=10 && adaptive.resident()<=37);
        if (i>5 && i<4000) {
            assert(adaptive.anchor()==5);
            assert(std::count_if(active.begin(),active.end(),[](auto f){return f->stamp==5;})==1);
        } else assert(!adaptive.anchor());
    }
    assert(adaptive.resident()==36);
}

void parallax() {
    auto now = makeFrame(50), rot = makeFrame(1), side = makeFrame(2,1);
    rot->world.linear() = Eigen::AngleAxisd(.6,Point::UnitZ()).toRotationMatrix();
    auto along = makeFrame(3);
    along->world.translation().x() -= 2;
    assert(score(*now,*rot)==1 && score(*now,*along)==1);
    assert(score(*now,*side)>score(*now,*rot));
    assert(score(*now,*makeFrame(4,1,20.5))==0);
    Window w(true);
    auto first = makeFrame(1,1);
    w.push(first,false);
    for (int i=2; i<=20; ++i) w.push(makeFrame(i,0,20.5),false);
    auto active = w.push(makeFrame(21),false);
    assert(w.reactivated>0 && active.front()==first);
    for (int i=0;i<3;++i) assert(active[9-i]->stamp==21-i);
}

void gate() {
    ReanchorGate gate;
    auto accept = [&](uint64_t i, double x) {
        return gate.observe(i*500000000ULL, Point(x,0,0), Matrix3d::Identity(),false,true);
    };
    assert(!accept(1,.035) && !accept(2,.04) && !accept(3,.04));
    assert(!accept(4,-.04) && !accept(5,.04) && !accept(6,.041) && accept(7,.04));
    gate.committed();
    for (int i=8;i<29;++i) assert(!accept(i,.04));
    assert(accept(29,.04));
    assert(!accept(30,.27) && !accept(31,.04) && !accept(32,.04) && !accept(35,.04));
    try { accept(35,.04); assert(false); } catch (const std::invalid_argument &) {}
}

void weak() {
    ReanchorGate gate;
    for (int i=1;i<121;++i) {
        auto r = Eigen::AngleAxisd(i%9==0 ? .1 : 0, Point::UnitX()).toRotationMatrix();
        assert(!gate.observe(i*500000000ULL,Point(.08,0,0),r,i%9==3,i%9!=6));
    }
}

void rotation() {
    Pose raw = Pose::Identity(), world = Pose::Identity();
    raw.translation() = Point(70,10,-2);
    world.translation() = raw.translation()+Point(0,.04,0);
    for (int i=0;i<500;++i) {
        raw.linear()(0,0) += 1e-10;
        auto c = relativeCorrection(world,raw);
        assert((c.linear().transpose()*c.linear()).isIdentity(1e-12));
        assert((c*raw).translation().isApprox(world.translation(),1e-12));
        raw = c*raw;
        world = raw;
    }
}

int main(int argc, char **argv) {
    assert(argc==2);
    const std::string name(argv[1]);
    if (name=="budget") budget();
    else if (name=="parallax") parallax();
    else if (name=="gate") gate();
    else if (name=="weak") weak();
    else if (name=="rotation") rotation();
    else return 1;
}
