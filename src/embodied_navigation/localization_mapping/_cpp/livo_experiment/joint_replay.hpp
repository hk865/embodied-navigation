#pragma once
#include <fstream>
#include <nav_msgs/msg/odometry.hpp>
#include <string>

class LIVMapper;

namespace livo_replay {
class Recorder {
  public:
    void open();
    bool active() const { return lio.is_open(); }
    void pose(bool after_image, const nav_msgs::msg::Odometry& msg, bool updated);
    void window(const LIVMapper& mapper, bool initializing);
  private:
    std::ofstream lio, vio, status, windows;
};
void run(LIVMapper& mapper, const std::string& path, double seconds);
} // namespace livo_replay
