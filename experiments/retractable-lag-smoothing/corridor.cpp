// 确定性线性对照。沿 x 以 1 m/s 行驶，初速度高估 0.05 m/s，墙与地面不提供 x 法向。
// 在第 4 帧注入模拟移动面与固定面误配的约束，第 7 帧才交付其正确标签。
#include "fast_livo2_core/core/lag_measurements.h"
#include <iomanip>
#include <iostream>

using namespace lag_fusion;

int main() {
    InertialState start;
    start.v.x() = 1.05;
    std::vector<ImuReading> samples;
    for (int j=0; j<=20; ++j) samples.push_back({j*5000000LL,Vec::Zero(),Vec(0,0,9.81)});
    InertialInterval interval(samples,start);
    std::cout << "patches,wrong_rows,removed,x_information,center_error_mm,latest_error_mm\n";
    for (bool texture : {false,true}) for (int n : {0,64}) for (int remove : {0,32,64}) {
        if (remove>n) continue;
        RetractableLag lag(startup_prior());
        ScanInformation suspect(n);
        PoseGram background = PoseGram::Zero();
        auto prev = start;
        for (int i=1; i<=6; ++i) {
            auto state = start;
            state.p = .1*i*state.v;
            Measurements frame{100000000LL*i,state,Vec(0,0,-9.81),1., ScanInformation(200)};
            for (int k=0; k<200; ++k) {
                const Vec normal = (k%2 ? Vec::UnitY() : Vec::UnitZ());
                const Vec p(k/20.-5., k%2 ? 1.6 : -.4, k%2 ? .2 : -1.);
                frame.add_plane(k,p,normal,-normal.dot(p),400.);
            }
            if (texture) {
                // 假设静态纹理提供一组沿 x 的正负梯度，同帧曝光列相同。合成等效位置误差 2 cm。
                for (double sign : {-1.,1.}) {
                    Eigen::Matrix<double,8,1> pixel = Eigen::Matrix<double,8,1>::Zero();
                    pixel(3) = sign*50./std::sqrt(2.);
                    pixel(6) = 1.;
                    pixel(7) = pixel(3)*.005*i;
                    frame.visual += pixel*pixel.transpose();
                }
            }
            PoseGram observation = frame.scan.gram()+eliminate_exposure(frame.visual);
            if (i==3) {
                background = observation;
                for (int j=0;j<n;++j) {
                    PoseRow row = PoseRow::Zero();
                    row(3) = 20.;
                    row(6) = -20.*.12;
                    suspect.add(j,row);
                }
                observation += suspect.gram();
            }
            lag.append(interval.linearize(prev,state,frame.gravity),observation);
            prev = state;
            if (i<6) lag.solve();
        }
        for (int j=0; j<remove; ++j) suspect.remove(j);
        const PoseGram revised = background+suspect.gram();
        lag.replace(3,revised);
        const auto dx = lag.solve();
        std::cout << texture << ',' << n << ',' << remove << ',' << revised(3,3) << ','
                  << std::setprecision(10) << 1000*(.015+dx[3](3)) << ',' << 1000*(.030+dx[6](3)) << '\n';
    }
}
