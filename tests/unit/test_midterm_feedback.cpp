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

void planes() {
    // 构造十帧共视的平面，刻意给首尾节点相反的法向偏差，钉住窗内第四帧。
    Batch frames;
    for (int i=0; i<10; ++i) {
        auto f = std::make_shared<Frame>();
        f->stamp = (i+1)*500000000ULL;
        f->odom.translation().x() = i*.01;
        f->world = f->odom;
        f->world.translation().z() = (i-3)*.005;
        for (int x=0; x<4; ++x) for (int y=0; y<4; ++y)
            for (int a=1; a<=4; ++a) for (int b=1; b<=4; ++b) {
                Point p(x+.2*a,y+.2*b,.5);
                f->points.push_back({f->odom.inverse()*p,Matrix3d::Identity()});
            }
        frames.push_back(f);
    }
    const auto fixed = frames[3]->world.matrix();
    const auto result = optimize(frames,frames[3]->stamp);
    assert(result.retained && result.clusters>=12 && result.after<result.before);
    // 单平面在里程计边帮助下也能优化，但不能凭先验获得可观测性。
    assert(!frames.back()->projection.observable);
    assert(frames[3]->world.matrix().isApprox(fixed,1e-12));
    for (const auto &f : frames)
        assert(f->world.matrix().isApprox(f->odom.matrix(),1e-4));
    for (const auto &f : frames) f->points.resize(4);
    frames.back()->world.translation().z() = .01;
    assert(!optimize(frames,frames[3]->stamp).retained);
    assert(frames.back()->world.translation().z()==.01);
}

void votes() {
    // 单扫内高密度物体不能获得两票。跨帧复见的点和协方差需一起换系。
    const Matrix3d cov = Point(1,2,3).asDiagonal();
    auto first = makeFrame(1), last = makeFrame(2);
    first->points[0].covariance = cov;
    for (int i=0; i<100; ++i) last->points.push_back({Point(8,3,1),cov});
    Pose target = Pose::Identity();
    target.linear() = Eigen::AngleAxisd(.9,Point::UnitZ()).toRotationMatrix();
    target.translation() = Point(1,2,3);
    int support = 0;
    auto points = cleanMap({first,last},target,support);
    assert(points.size()==2 && support==1);
    assert(points[0].body.isApprox(target*Point(5.5,.5,.5)));
    assert(points[0].covariance.isApprox(target.linear()*cov*target.linear().transpose()));
}

void projection() {
    Information h = Information::Identity();
    h.diagonal() << 40000, 50000, 60000, 1000000, 1500000, 2000000;
    Tangent g = Tangent::Zero();
    g[0] = -80.;
    auto out = project(h, g, Pose::Identity());
    assert(out.observable && std::abs(out.delta.translation().x() - .001) < 1e-12);
    Pose prior = Pose::Identity();
    prior.translation().x() = .002;
    auto repeat = project(h, Tangent::Zero(), prior);
    assert(repeat.delta.matrix().isApprox(out.delta.matrix(), 1e-12));
    // 最大特征值过大时，即使最小特征值已达绝对门槛也要拒绝。
    h(0,0) = 500;
    assert(!project(h, g, Pose::Identity()).observable);
    h = 300*Information::Identity();
    h.bottomRightCorner<3,3>() *= 25.;
    assert(!project(h, g, Pose::Identity()).observable);
}

void publication() {
    Pose left = Pose::Identity();
    auto k = makeFrame(1);
    k->odom.translation().x() = 50.;
    k->projection.observable = true;
    k->projection.delta.translation().y() = .002;
    assert(!updatePublication(Publication::Geometry, {k}, false, left));
    assert(left.matrix().isIdentity() && k->published.matrix() == k->odom.matrix());
    for (int i=0; i<200; ++i)
        assert(updatePublication(Publication::Regularized, {k}, false, left));
    assert(std::abs(left.translation().y() - .002) < 1e-12);
    const Pose first = left;
    auto frozen = makeFrame(2);
    frozen->projection.observable = true;
    frozen->projection.delta.translation().x() = .01;
    assert(!updatePublication(Publication::Regularized, {k, frozen}, true, left));
    assert(first.matrix() == left.matrix());
    const Pose hold = frozen->published;
    assert(updatePublication(Publication::Regularized, {frozen, k}, false, left));
    assert(hold.matrix() == frozen->published.matrix());
}

int main(int argc, char **argv) {
    assert(argc==2);
    const std::string name(argv[1]);
    if (name=="projection") projection();
    else if (name=="publication") publication();
    else if (name=="budget") budget();
    else if (name=="parallax") parallax();
    else if (name=="gate") gate();
    else if (name=="weak") weak();
    else if (name=="rotation") rotation();
    else if (name=="planes") planes();
    else if (name=="votes") votes();
    else return 1;
}
