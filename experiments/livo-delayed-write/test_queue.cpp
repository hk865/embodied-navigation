#include "delayed_write.hpp"
#include <Eigen/Core>
#include <cassert>
#include <iostream>
#include <random>

using Vec = Eigen::Vector3d;
struct Point {
    int id;
    Vec point_w;
    Vec point_b = Vec::UnitY();
};
struct Row {
    size_t return_index_;
    Vec normal_;
    double d_;
};
using Points = std::vector<Point>;
using Rows = std::vector<Row>;
using Queue = delayed_write::Queue<Point>;
using Counts = delayed_write::Counts;

void check_neighbors() {
    std::mt19937 random(17);
    std::uniform_real_distribution<double> coord(-1.,1.);
    auto sample = [&] { return Point{0,Vec(coord(random),coord(random),coord(random))}; };
    Points points;
    for (int i = 0; i < 500; ++i) points.push_back(sample());
    delayed_write::Neighbors<Point> index(points);
    for (int i = 0; i < 3000; ++i) {
        const auto query = sample();
        bool expected = false;
        for (const auto& p : points) {
            if ((p.point_w-query.point_w).norm() <= .12) expected = true;
        }
        assert(index.supports(query) == expected);
    }
}

void check_wait() {
    Queue q;
    const Points points{{1,Vec::Zero()}, {2,Vec(.1,.1,.9)}, {3,Vec(.1,.2,.89), Vec(7.,0.,0.)}};
    const Rows rows{{1,Vec::UnitZ(),-.9}, {0,Vec::UnitZ(),-.9}};
    Counts init, ref, start;
    assert(&q.select(2,10,points,rows,init) == &points);
    assert(&q.select(0,11,points,rows,ref) == &points);
    const auto& pass = q.select(1,11,points,rows,start);
    assert(pass.size()==2 && pass[0].id==2 && pass[1].id==3 && start.pending==1);
    for (int i = 12; i <= 15; ++i) {
        Counts c;
        assert(q.select(1,i,Points{},Rows{},c).empty());
    }
    Counts done;
    const auto& released = q.select(1,16,points,rows,done);
    assert(done.release[5]==1 && released.size()==3 && released[0].id==1 && done.pending==1);
}

void check_confirmation() {
    Queue q;
    const Points initial{{1,Vec::Zero()}, {2,Vec(1.,0.,0.)}, {3,Vec(2.,0.,0.)},
                         {4,Vec(3.,0.,0.)}, {5,Vec(4.,0.,0.)}};
    Counts start;
    assert(q.select(2,11,initial,Rows{},start).empty() && start.pending==5);
    for (int age = 1; age <= 11; ++age) {
        Points near;
        const auto add = [&](double x){near.push_back({9,Vec(x,0.,0.)});};
        if (age==1) { add(.02); add(1.05); add(2.09); add(4.11); }
        if (age==2) add(1.06);
        if (age==5) { add(-.01); add(3.01); add(3.02); add(4.15); }
        if (age==10) add(2.08);
        Rows rows;
        for (size_t i=0; i<near.size(); ++i) rows.push_back({i,Vec::UnitZ(),0.});
        Counts c;
        const auto& send = q.select(2,11+age,near,rows,c);
        if (age==5) {
            assert(c.hit[5]==2 && c.release[5]==1 && c.pending==4);
            assert(send.front().id==1 && send.front().point_w.isZero());
        } else if (age==10) {
            assert(c.release[10]==1 && send.front().id==3 && c.pending==0);
            assert(c.expired==3 && c.one_support==2 && c.early_only==1);
        } else assert(c.released==0 && c.expired==0);
    }
}

int main() {
    check_neighbors();
    check_wait();
    check_confirmation();
    std::cout << "邻域、固定等待、跨帧证据确认通过\n";
}
