#pragma once
#include "revisit_gate.hpp"
#include <cstdint>
#include <fstream>

class LIVMapper;
class VoxelMapManager;
class VIOManager;

namespace joint_frontend {

class Session {
  public:
    void setup(LIVMapper& mapper);
    void estimate(LIVMapper& mapper);
    void commit(LIVMapper& mapper);
    void observe_image(const LIVMapper& mapper);
  private:
    using Points = std::vector<Eigen::Vector3d>;
    void query(VoxelMapManager& map);
    void project_mask(const LIVMapper& mapper);
    void archive(const LIVMapper& mapper);
    void snapshot(const LIVMapper& mapper);
    double stamp_ = 0;
    int dynamic_ = 0, stride_ = 1, scans_ = 0, visual_ = 0;
    bool support_ = false;
    double uncertain_ = 0.25, fraction_ = 0.65;
    double trial_m_ = 0, trial_rad_ = 0, gate_ms_ = 0, proposal_ms_ = 0;
    std::size_t trial_rows_ = 0;
    livo_revisit::Gate history_;
    std::vector<livo_revisit::Evidence> votes_;
    std::vector<float> occlusion_;
    std::ofstream lidar_, image_, inserts_, planes_;
};
} // namespace joint_frontend
