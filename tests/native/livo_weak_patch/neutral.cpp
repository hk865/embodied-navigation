#include "scene.hpp"
#include <iomanip>

// 用同一源程序分别链接父库与补丁库，逐个比对滤波状态、协方差和法方程。
int main() {
    Scene sc;
    sc.seed();
    sc.advance();
    auto &m = sc.manager;
    verify(m.last_frame_ekf_updated && m.total_points == 80, "visual update did not execute");
    std::cout << "PARITY " << m.total_points << " " << std::setprecision(17)
              << (sc.state - sc.prior).transpose() << "\n" << sc.state.cov << "\n"
              << m.H_T_H << "\n";
}
