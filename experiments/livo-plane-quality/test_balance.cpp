#include "plane_balance.hpp"
#include <cassert>
#include <fstream>
#include <string>

struct Columns {
    double values[4] = {2., 3., 4., 5.};
    double& col(size_t i) { return values[i]; }
    double& operator()(size_t i) { return values[i]; }
};

int main(int argc, char** argv) {
    using namespace plane_quality;
    assert(argc == 2);
    {
        std::ofstream out(argv[1]);
        for (int m = 1; m <= 4; ++m)
            for (int s = 0; s < 7; ++s)
                out << m << ' ' << s << ' ' << (s == 6 ? 0 : .2) << '\n';
    }
    const Bin weak{4,0,0,3,3}, strong{4,3,3,3,1};
    const Bin unseen{5,3,3,0,0}, open{6,3,3,3,1};
    assert(std::abs(rank_score(4, unseen)-7.5/9) < 1e-12);
    for (int m = 1; m <= 4; ++m) {
        Balance b;
        b.read(m, argv[1]);
        b.begin(0);
        Columns jt, inv;
        b.add(weak, 2);
        b.add(strong, 3);
        b.add(unseen, 4);
        b.add(open, 5);
        auto z = b.apply(jt, inv);
        assert(z.higher == 1 && z.lower == 1);
        assert(std::abs(inv(0)-1.76) < 1e-12 && std::abs(inv(1)-3.24) < 1e-12);
        assert(inv(2) == 4. && inv(3) == 5.);
        for (int i=0; i<4; ++i) assert(inv(i) == jt.col(i));
        assert(b.worst() < 1e-14);
        // 同档同分时无论原精度是否一致都应保持原权重。
        b.begin(1);
        b.add(strong, inv(0));
        b.add(strong, inv(1));
        auto equal = b.apply(jt, inv);
        assert(!equal.higher && !equal.lower);
    }
}
