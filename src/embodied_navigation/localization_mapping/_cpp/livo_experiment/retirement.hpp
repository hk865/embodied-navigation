#pragma once
#include "revisit_gate.hpp"
#include <array>
#include <map>
#include <unordered_map>

class VoxelMapManager;

namespace joint_frontend {
struct Clearance {
    double first = 0, last = 0;
    int votes = 0;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();

    // 票属于同一个几何估计。支持反证会清空票箱，遮挡和缺测保持未知。
    bool update(const Eigen::Vector3d& c, double stamp, const livo_revisit::Evidence* probes) {
        if (votes && (!center.isApprox(c,1e-10) || stamp-first>2.)) votes = 0;
        bool through = true;
        for (int i=0; i<3; ++i) {
            if (probes[i].support) {
                votes = 0;
                return false;
            }
            through = through && probes[i].free>0;
        }
        if (!through || (votes && stamp<=last)) return false;
        if (!votes) {
            first = stamp;
            center = c;
        }
        last = stamp;
        return ++votes>=3 && stamp-first>=.5;
    }
};

struct RetirementStats {
    int probed = 0, changed = 0, frozen = 0, rebuilt = 0;
};

class Retirement {
  public:
    RetirementStats sweep(VoxelMapManager& map, const Eigen::Vector3d& origin, double stamp,
                          const std::vector<Eigen::Vector3d>& returns);
  private:
    std::unordered_map<int,Clearance> ledger_;
    std::map<std::array<double,3>, double> cleared_;
};
} // namespace joint_frontend
