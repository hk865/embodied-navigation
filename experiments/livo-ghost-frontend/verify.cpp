// 纯 CPU 约束回归。含遮挡、时间边界、冷启动、贴墙、弯曲路径及共同位姿偏差。
#include "ghost_graph.hpp"
#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace livo_ghost;
namespace {
int cases = 0;
void require(bool ok, const std::string& why) {
    ++cases;
    if (!ok) throw std::runtime_error(why);
}

void votes() {
    Track a;
    const Vec c(1,.3,.8), n=Vec::UnitX(), b=Vec::UnitY();
    a.observe(1,c,n,n,Vote::supported,false);
    a.observe(1,c,n,n,Vote::free,true);
    require(!a.votes && a.hits==1, "duplicate");
    a.observe(1.3,c,n,n,Vote::free,false);
    a.observe(1.6,c,-n,n,Vote::occluded,false);
    require(a.votes==1 && !a.suspect(1.6), "occlusion");
    a.observe(1.9,c,-n,n,Vote::free,true);
    require(a.suspect(1.9) && !a.mature(1.9), "pending");
    a.observe(2.2,c,n,b,Vote::free,true);
    require(a.mature(2.2) && a.backgrounds==2 && a.view_change>1, "diversity");
    a.observe(2.5,c,n,n,Vote::supported,false);
    require(!a.mature(2.5) && !a.suspect(2.5) && a.hits==2, "support");
    a.observe(2.8,c,n,n,Vote::free,true);
    a.observe(3.1,c,n,n,Vote::free,true);
    a.observe(3.4,c+.1*b,n,n,Vote::free,true);
    require(a.votes==1 && a.version==2 && a.hits==0, "version");
    a.observe(5,c+.1*b,n,n,Vote::unknown,false);
    require(a.votes==0 && a.hits==0, "timeout");
}

void graph() {
    std::vector<Seed> seeds;
    for (int x=0; x<6; ++x)
        for (int y=0; y<2; ++y) {
            // 相邻但法向有明显间隙的墙和物体，使用不同时间轨迹。
            const double moment = y ? x*.3 : -1.;
            seeds.push_back({Vec(.2*x-.65,.12*y,1.),Vec::UnitY(),.125,.11,moment,4+.15*x});
        }
    seeds.push_back({Vec(.1,0.,1.),Vec::UnitY(),.125,.10,3.,8.});
    link(seeds);
    for (int i=0; i<12; ++i) {
        require(seeds[i].count==6 && seeds[i].moving==bool(i%2),"wall isolation");
        require(seeds[i].component==i%2,"stable label");
    }
    require(seeds.back().count==1, "time isolation");
    for (int i=1; i<12; i+=2) seeds[i].last_hit = i*.3+(i%4==1?5.:0.);
    link(seeds);
    require(!seeds[1].moving,"scrambled");
}

void poses() {
    std::mt19937 rng(2391);
    std::normal_distribution<double> random(0.,1.);
    auto pt = [&]() { return Vec(random(rng),random(rng),random(rng)); };
    std::vector<Anchor> full, flat;
    for (int j=0; j<120; ++j) {
        const Vec c=pt(), n=pt().normalized();
        const Vec shift(.02,-.07,.06);
        const double d=n.dot(shift+Vec(.012,.003,-.01).cross(c));
        full.push_back({c,n,d,j%4});
        flat.push_back({c,Vec::UnitX(),d,j%4});
    }
    auto a=common_pose(full);
    require(a.common && !a.weak && a.reduction>.99 && std::abs(a.translation-std::sqrt(.0089))<1e-7,
            "common correction");
    auto b=common_pose(flat);
    require(b.weak && !b.common,"degenerate");
    for (auto& e: full) if (!e.partition) e.residual=0;
    require(!common_pose(full).common,"held out");
    require(common_pose({}).weak,"no support");
}
}  // namespace

int main() {
    votes();
    graph();
    poses();
    std::cout << "checks " << cases << '\n';
}
