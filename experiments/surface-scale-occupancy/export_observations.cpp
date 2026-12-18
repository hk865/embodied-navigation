// 用观测分支原生读取器提取开始 66 帧，完整读到尾收据。
// 去掉上游的关联与动静标签，只保留位姿和机体系激光观测。
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    if (argc!=2) return 2;
    using namespace embodied_navigation::unified_map;
    ObservationStreamReader input(argv[1]);
    ObservationFrameRecord rec;
    int count=0;
    std::cout<<std::setprecision(17);
    while(input.read_next(rec)) {
        if (++count>66) continue;
        const auto &pts=rec.lidar_points;
        const size_t n=std::min<size_t>(4000,pts.size());
        if (!n) return 1;
        std::cout<<rec.stamp_ns<<" "<<n<<"\n"<<rec.T_W_I.matrix().topRows<3>()<<"\n";
        for (size_t i=0;i<n;++i) std::cout<<pts[i*pts.size()/n].point_I.transpose()<<"\n";
    }
    std::cerr<<count<<"\n";
    return count>=66 ? 0 : 1;
}
