#pragma once

#include <string>
#include <unordered_map>

class LIVMapper;
class VOXEL_LOCATION;
class VoxelOctoTree;

namespace commit_order {
using Tree = std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *>;
void configure(const std::string &mode);
void project(LIVMapper &m);
void stage(LIVMapper &m);
void finish(LIVMapper &m, bool paired);
VoxelOctoTree *lookup(const Tree &history, const VOXEL_LOCATION &key);
int &plane_counter();
}  // namespace commit_order
