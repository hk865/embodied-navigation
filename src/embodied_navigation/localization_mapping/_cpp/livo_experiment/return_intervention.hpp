#pragma once
#include "voxel_map.h"
#include <Eigen/Cholesky>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <random>

namespace return_intervention {

struct XYZ { float x, y, z; };
struct Label { uint32_t index; XYZ pos; };
static_assert(sizeof(Label)==16 && sizeof(XYZ)==12);

class Run {
    // 模式 1 记录，2 旁观，3 四分之一精度，4 零精度，5 仅拒绝写图，6 逐束删除，7 随机删除。
    int mode_ = 0, frame_ = 0;
    bool injected_ = false;
    std::ofstream output_, log_;
    std::ifstream input_;
    std::vector<bool> hit_;
    std::unordered_map<int64_t,int> cells_;
    double first_dp_ = 0, first_da_ = 0, share_ = 0, marked_abs_ = 0, kept_abs_ = 0;
    int raw_ = 0, labels_ = 0, discarded_ = 0, groups_ = 0, mixed_ = 0, marked_ = 0;
    int first_rows_ = 0, first_selected_ = 0, rows_ = 0, selected_ = 0;
    float scale_ = 0;
    template<class T>
    int64_t key(const T& p) const {
        // 与 PCL 的相对栅格相同，使用足够宽的有符号米制索引。
        return (int64_t(std::floor(p.x*scale_))*1048576 + int64_t(std::floor(p.y*scale_)))
            *1048576 + int64_t(std::floor(p.z*scale_));
    }
    template<class T> void write(const T& x) {
        output_.write(reinterpret_cast<const char*>(&x), sizeof x);
    }
    template<class T> T read() {
        T x;
        input_.read(reinterpret_cast<char*>(&x), sizeof x);
        return x;
    }

public:
    template<class Node> void init(Node& n, double leaf) {
        mode_ = n.template declare_parameter<int>("experiment.return_mode", 0);
        injected_ = n.template declare_parameter<bool>("experiment.inject_panel", false);
        const auto path = n.template declare_parameter<std::string>("experiment.labels", "");
        if (mode_ < 0 || mode_ > 7) throw std::invalid_argument("return_mode");
        if (!mode_) return;
        scale_ = 1.f/static_cast<float>(leaf);
        for (auto* f : {&log_,&output_}) f->exceptions(std::ios::badbit | std::ios::failbit);
        log_.open("returns.csv");
        log_ << "frame,mode,raw,labels,discarded,cells,marked,mixed,first,selected,share,marked_abs,kept_abs,dp_mm,da_mrad,last,last_selected\n"
             << std::setprecision(17);
        if (mode_ == 1) output_.open("xyz.bin",std::ios::binary);
        else {
            input_.exceptions(std::ios::badbit | std::ios::failbit);
            input_.open(path,std::ios::binary);
        }
    }
    template<class Cloud>
    void prepare(double stamp, Cloud& points) {
        if (!mode_) return;
        ++frame_;
        const uint32_t n = points.size();
        raw_ = n;
        uint64_t hash = 14695981039346656037ull;
        for (const auto& p : points) {
            uint32_t i,t;
            std::memcpy(&i,&p.intensity,4);
            std::memcpy(&t,&p.curvature,4);
            hash = (hash ^ (uint64_t(t)<<32 | i))*1099511628211ull;
        }
        if (mode_ == 1) {
            write(stamp); write(n); write(hash);
            std::vector<XYZ> coords;
            coords.reserve(n);
            for (const auto& p : points) coords.push_back({p.x,p.y,p.z});
            output_.write(reinterpret_cast<const char*>(coords.data()), n*sizeof(XYZ));
            return;
        }
        if (std::abs(read<double>()-stamp)>1e-6 || read<uint32_t>()!=n || read<uint64_t>()!=hash)
            throw std::runtime_error("different raw point sequence");
        const uint32_t m = read<uint32_t>();
        if (m > n) throw std::runtime_error("too many labels");
        labels_ = m;
        std::vector<uint8_t> active(n);
        for (uint32_t j=0;j<m;++j) {
            const auto mark = read<Label>();
            if (mark.index>=n || active[mark.index]) throw std::runtime_error("invalid label");
            active[mark.index]=1;
            if (injected_) {
                auto& p = points[mark.index];
                p.x=mark.pos.x; p.y=mark.pos.y; p.z=mark.pos.z;
            }
        }
        if (mode_ == 7) {
            std::vector<uint32_t> idx(n);
            std::iota(idx.begin(),idx.end(),0);
            std::shuffle(idx.begin(),idx.end(),std::mt19937(14537+frame_));
            for (size_t j=0;j<m;++j) active[idx[j]] |= 2;
        }
        discarded_ = 0;
        cells_.clear();
        size_t kept=0;
        for (uint32_t j=0;j<n;++j) {
            if ((mode_==6 && active[j]) || (active[j]&2)) { ++discarded_; continue; }
            if (active[j]&1) cells_[key(points[j])] = 1;
            if (kept!=j) points[kept] = points[j];
            ++kept;
        }
        if (discarded_) {
            points.resize(kept);
            points.width=kept; points.height=1;
        }
        kept=0;
        if (!cells_.empty()) for (uint32_t j=0;j<n;++j) {
            if (active[j]&2) continue;
            if (!active[j]) {
                auto p=cells_.find(key(points[kept]));
                if (p!=cells_.end()) p->second=2;
            }
            ++kept;
        }
    }
    template<class Cloud> void bind(const Cloud& points) {
        if (mode_<2) return;
        hit_.assign(points.size(),false);
        groups_=cells_.size();
        marked_=mixed_=0;
        for (size_t j=0;j<points.size();++j) {
            auto p=cells_.find(key(points[j]));
            if (p!=cells_.end()) {
                hit_[j]=true;
                ++marked_;
                mixed_ += p->second==2;
            }
        }
    }
    bool skip(size_t i) const { return mode_==5 && hit_[i]; }
    template<class Rows,class Prior>
    void apply(int iter,const Rows& rows,const Prior& prior,const Eigen::MatrixXd& j,
               Eigen::MatrixXd& jt, Eigen::VectorXd& inv, const Eigen::VectorXd& y) {
        if (mode_<2) return;
        using Mat=Eigen::Matrix<double,6,6>;
        using Vec=Eigen::Matrix<double,6,1>;
        Mat a=Mat::Zero(), g=Mat::Zero();
        Vec b=Vec::Zero(), h=Vec::Zero();
        rows_=int(rows.size());
        selected_=0;
        double bad=0, good=0;
        const double factor = mode_==3?.25:mode_==4?0.:1.;
        for (int i=0;i<rows_;++i) {
            const bool affected=hit_[rows[i].return_index_];
            if (!iter) {
                if (affected) {
                    g.noalias() += jt.col(i)*j.row(i);
                    h.noalias() += jt.col(i)*y(i);
                    bad+=std::abs(y(i));
                } else {
                    a.noalias() += jt.col(i)*j.row(i);
                    b.noalias() += jt.col(i)*y(i);
                    good+=std::abs(y(i));
                }
            }
            if (affected) {
                ++selected_;
                if (factor!=1.) { jt.col(i)*=factor; inv(i)*=factor; }
            }
        }
        if (!iter) {
            first_rows_=rows_; first_selected_=selected_;
            marked_abs_=bad; kept_abs_=good;
            share_=g.trace()/std::max(1e-30,a.trace()+g.trace());
            const Mat pp=prior.cov.template topLeftCorner<6,6>();
            a+=pp.inverse();
            const Vec full=(a+g).ldlt().solve(b+h);
            const Vec removed=a.ldlt().solve(b);
            first_dp_=1000.*(full-removed).tail<3>().norm();
            first_da_=1000.*(full-removed).head<3>().norm();
        }
    }
    void publish() {
        if (!mode_) return;
        log_ << frame_ << ',' << mode_ << ',' << raw_ << ',' << labels_ << ',' << discarded_
             << ',' << groups_ << ',' << marked_ << ',' << mixed_ << ',' << first_rows_ << ','
             << first_selected_ << ',' << share_ << ',' << marked_abs_ << ',' << kept_abs_ << ','
             << first_dp_ << ',' << first_da_ << ',' << rows_ << ',' << selected_ << '\n';
    }
};
inline Run& run() {
    static Run state;
    return state;
}
}
