#include "retirement.hpp"
#include <cassert>
#include <iostream>

int main() {
    joint_frontend::Clearance votes;
    const Eigen::Vector3d center(1.,2.,3.);
    livo_revisit::Evidence probes[3]{};
    for (auto& item: probes) item.free=1;
    assert(!votes.update(center,10.,probes));
    assert(!votes.update(center,10.,probes));
    assert(votes.votes==1);
    probes[1].free=0;
    probes[1].occluded=1;
    assert(!votes.update(center,10.3,probes));
    assert(votes.votes==1);
    probes[1].occluded=0;
    probes[1].support=1;
    assert(!votes.update(center,10.6,probes));
    assert(votes.votes==0);
    probes[1].support=0;
    probes[1].free=1;
    assert(!votes.update(center,11.,probes));
    assert(!votes.update(center,11.3,probes));
    assert(!votes.update(center*1.1,11.6,probes));
    assert(!votes.update(center*1.1,11.9,probes));
    assert(!votes.update(center*1.1,14.,probes));
    assert(!votes.update(center*1.1,14.1,probes));
    assert(!votes.update(center*1.1,14.2,probes));
    assert(votes.update(center*1.1,14.6,probes));
    std::cout << "ok\n";
}
