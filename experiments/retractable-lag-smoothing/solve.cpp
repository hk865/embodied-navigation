#include "lag_input.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

namespace lag_trial {
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point time) {
    return std::chrono::duration<double, std::micro>(Clock::now()-time).count();
}

struct Output {
    std::ofstream current, delayed;
    explicit Output(const std::string &arm) : current(arm+"_current.tum"), delayed(arm+"_delayed.tum") {
        for (auto file : {&current, &delayed}) file->exceptions(std::ios::badbit|std::ios::failbit);
    }
    void write(std::ostream &file, const Frame &x, const LagVector &dx) {
        const Vec angle = dx.head<3>();
        const Eigen::Quaterniond q(x.anchor.R*Eigen::AngleAxisd(angle.norm(),angle.normalized()));
        const Vec p = x.anchor.p + dx.segment<3>(3);
        file << x.t/1000000000 << '.' << std::setfill('0') << std::setw(9) << x.t%1000000000
             << std::setprecision(16) << ' ' << p.transpose() << ' ' << q.coeffs().transpose() << '\n';
    }
    void emit(const std::deque<Frame> &window, const std::vector<LagVector> &dx) {
        write(current, window.back(), dx.back());
        if (window.size()==7) write(delayed, window[3], dx[3]);
    }
};

struct Arm : Output {
    RetractableLag graph;
    explicit Arm(const std::string &arm, const LagPrior &prior) : Output(arm), graph(prior) {}
};

void run(std::istream &input, const Readings &imu) {
    std::array<char,8> header;
    if (!input.read(header.data(),8) || std::string(header.data(),8)!="LAGOBS01")
        throw std::runtime_error("invalid observation header");
    const auto initial = startup_prior();
    Output reference("reference");
    Arm all("all",initial), lidar("lidar",initial), joint("joint",initial), rebuild("rebuild",initial);
    std::deque<Frame> frames;
    std::ofstream stats("timing.csv");
    stats.exceptions(std::ios::badbit|std::ios::failbit);
    stats << "available_ns,center_ns,matches,flagged,removed,patches,removed_patches,match_us,"
             "incremental_us,rebuild_us,changed_only_us,blocks,max_state_diff,gram_relative,"
             "center_shift_mm,current_shift_mm,imu_us\n" << std::setprecision(12);
    std::ofstream translation("translation.csv");
    translation.exceptions(std::ios::badbit|std::ios::failbit);
    translation << std::setprecision(17);
    size_t count = 0;
    while (input.peek()!=std::char_traits<char>::eof()) {
        if (frames.size()==7) frames.pop_front();
        auto &now = frames.emplace_back(input);
        ++count;
        double imu_us=0.;
        if (frames.size()>1) {
            const auto &before = frames[frames.size()-2];
            const auto samples = imu.interval(before.t,now.t,now.accel_scale);
            auto start = Clock::now();
            const InertialInterval interval(samples,before.anchor);
            const auto edge = interval.linearize(before.anchor,now.anchor,before.gravity);
            imu_us = elapsed(start);
            const PoseGram obs = now.scan.gram()+eliminate_exposure(now.visual);
            for (auto *arm : {&all,&lidar,&joint,&rebuild}) arm->graph.append(edge,obs);
        }
        const auto raw = all.graph.solve();
        all.emit(frames,raw);
        reference.emit(frames,std::vector<LagVector>(frames.size(),LagVector::Zero()));
        if (frames.size()<7) {
            if (now.center) throw std::runtime_error("early mask");
            for (auto *arm : {&lidar,&joint,&rebuild}) arm->emit(frames,arm->graph.solve());
            continue;
        }
        auto &mid = frames[3];
        if (now.center != mid.t) throw std::runtime_error("missing or late mask");
        const auto visual_before = eliminate_exposure(mid.visual);
        const Mat before = mid.scan.gram().block<3,3>(3,3);
        const auto t_match = Clock::now();
        const size_t n_patch = mid.drop_patches(now.rejected);
        const double association_us = elapsed(t_match);
        const auto t_fast = Clock::now();
        size_t removed = 0;
        for (const auto &point : now.rejected) removed += mid.scan.remove(point.source);
        const PoseGram revised = mid.scan.gram()+eliminate_exposure(mid.visual);
        joint.graph.replace(3,revised);
        const auto dx = joint.graph.solve();
        const double fast = elapsed(t_fast);
        lidar.graph.replace(3,mid.scan.gram()+visual_before);
        lidar.emit(frames,lidar.graph.solve());
        // 两个参照分别重积中心帧或整个活跃窗口，复用同样的原始行和预积分。
        auto partial = rebuild.graph;
        const auto t_part = Clock::now();
        const PoseGram fresh = mid.rebuild();
        partial.replace(3,fresh);
        const auto part = partial.solve();
        const double changed = elapsed(t_part);
        const auto t_full = Clock::now();
        for (int i=0; i<7; ++i) {
            if (count==7 && i==0) rebuild.graph.replace(0,PoseGram::Zero());
            else rebuild.graph.replace(i,frames[i].rebuild());
        }
        const auto check = rebuild.graph.solve();
        const double full = elapsed(t_full);
        // 在计时区间外保存同一组匹配撤销前后的平移信息，固定转角进行弱向诊断。
        const Mat after = mid.scan.gram().block<3,3>(3,3);
        translation << mid.t;
        for (const auto *m : {&before,&after})
            for (int i=0;i<9;++i) translation << ',' << m->data()[i];
        translation << '\n';
        joint.emit(frames,dx);
        rebuild.emit(frames,check);
        const double relative = (fresh-revised).norm()/std::max(1.,fresh.norm());
        double diff = 0.;
        for (size_t i=0; i<7; ++i) {
            diff = std::max({diff,(dx[i]-check[i]).norm(),(dx[i]-part[i]).norm()});
            if (!dx[i].allFinite() || !check[i].allFinite() || !part[i].allFinite() ||
                diff>1e-7 || relative>1e-9) throw std::runtime_error("incremental solution mismatch");
        }
        const auto shift = [&](int i) { return 1e3*(raw[i]-dx[i]).segment<3>(3).norm(); };
        stats << now.t << ',' << mid.t << ',' << mid.matches << ',' << now.rejected.size() << ','
              << removed << ',' << mid.patches.size() << ',' << n_patch << ',' << association_us << ','
              << fast << ',' << full << ',' << changed << ',' << joint.graph.last_eliminations() << ','
              << diff << ',' << relative << ',' << shift(3) << ',' << shift(6) << ',' << imu_us << '\n';
    }
    if (count<7) throw std::runtime_error("incomplete window");
    std::cout << "完整观测 " << count << " 帧，延迟重解 " << count-6 << " 帧\n";
}
} // namespace lag_trial

int main(int argc, char **argv) try {
    if (argc!=3) throw std::runtime_error("expected: solve lag.bin imu.bin");
    std::ifstream trace(argv[1],std::ios::binary), imu(argv[2],std::ios::binary);
    if (!trace || !imu) throw std::runtime_error("cannot open input");
    lag_trial::run(trace,lag_trial::Readings(imu));
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
