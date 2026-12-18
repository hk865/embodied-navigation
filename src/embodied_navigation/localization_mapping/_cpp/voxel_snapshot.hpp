#pragma once

#include <Eigen/Eigenvalues>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace voxel_snapshot {
using Point = Eigen::Vector3d;
using Scan = std::vector<Point>;
using Key = std::uint64_t;
constexpr double side = 0.5;
constexpr int bits = 21, offset = 1 << (bits - 1), shards = 128;

// 每轴留一格边界，保证对键加邻域偏移不会跨字段进位。
inline Key key_of(const Point &p) {
    Key key = 0;
    for (int i = 0; i < 3; ++i) {
        const double q = std::floor(p[i] / side);
        if (!(q > -offset && q < offset - 1)) throw std::out_of_range("voxel coordinate");
        key = (key << bits) | Key(int(q) + offset);
    }
    return key;
}

inline unsigned owner(Key k) {
    return ((k ^ (k >> 32)) * 0x9e3779b97f4a7c15ULL) >> (64 - 7);
}

struct Moments {
    int n = 0;
    Point sum = Point::Zero();
    Eigen::Matrix3d second = Eigen::Matrix3d::Zero();

    void add(const Point &p) {
        ++n;
        sum += p;
        second.noalias() += p * p.transpose();
    }

    void merge(const Moments &m) {
        n += m.n;
        sum += m.sum;
        second += m.second;
    }
};

struct Plane {
    int count;
    Point mean, normal = Point::Zero();
    bool valid = false;
};

struct Cell {
    std::map<int, Moments> scans;
    bool changed = false;

    Plane fit() const {
        // 固定扫描号归并，删除和修订不累积浮点相减误差。
        Moments total;
        for (const auto &entry : scans) total.merge(entry.second);
        Plane out{total.n, total.sum / total.n};
        if (total.n < 6) return out;
        Eigen::Matrix3d cov = total.second / total.n - out.mean * out.mean.transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
        const auto &v = eig.eigenvalues();
        if (eig.info() == Eigen::Success && v[1] > 1e-6 && v[0] < 0.1 * v[1]) {
            out.normal = eig.eigenvectors().col(0);
            out.valid = true;
        }
        return out;
    }
};

using Table = std::unordered_map<Key, Plane>;
struct Match {
    Key key = 0;
    double distance = 1.0;
};

struct View {
    unsigned version = 0;
    std::array<std::shared_ptr<const Table>, shards> tables;

    Match nearest(const Point &p) const {
        // 邻格不缓存查询结果，整次匹配只使用这一版的不可变平面表。
        const Key center = key_of(p);
        Match best;
        for (int x = -1; x <= 1; ++x)
            for (int y = -1; y <= 1; ++y)
                for (int z = -1; z <= 1; ++z) {
                    const Key k = center + x * (Key{1} << (bits * 2)) + y * (Key{1} << bits) + z;
                    const auto &table = *tables[owner(k)];
                    auto it = table.find(k);
                    if (it == table.end() || !it->second.valid) continue;
                    const Plane &s = it->second;
                    const Point displacement = p - s.mean;
                    if (displacement.squaredNorm() > side * side) continue;
                    const double dist = std::abs(displacement.dot(s.normal));
                    if (dist < best.distance) best = {k, dist};
                }
        return best;
    }
};

struct Partition {
    std::unordered_map<Key, Cell> cells;
    std::unordered_map<int, std::vector<Key>> reverse;
    std::vector<Key> dirty;

    Cell &touch(Key key) {
        Cell &cell = cells[key];
        if (!cell.changed) dirty.push_back(key);
        cell.changed = true;
        return cell;
    }

    void retract(int id) {
        auto it = reverse.find(id);
        if (it == reverse.end()) return;
        for (Key k : it->second) touch(k).scans.erase(id);
        reverse.erase(it);
    }

    void insert(int id, Key k, const Point &p) {
        auto &m = touch(k).scans[id];
        if (!m.n) reverse[id].push_back(k);
        m.add(p);
    }

    std::shared_ptr<const Table> refresh(const std::shared_ptr<const Table> &old, bool incremental) {
        if (incremental && dirty.empty()) return old;
        auto next = incremental ? std::make_shared<Table>(*old) : std::make_shared<Table>();
        for (Key k : dirty) {
            auto it = cells.find(k);
            if (it->second.scans.empty()) {
                cells.erase(it);
                if (incremental) next->erase(k);
            } else {
                it->second.changed = false;
                if (incremental) next->insert_or_assign(k, it->second.fit());
            }
        }
        dirty.clear();
        if (!incremental) {
            next->reserve(cells.size());
            for (auto &entry : cells) next->emplace(entry.first, entry.second.fit());
        }
        return next;
    }
};

// 单写者逐帧提交，分片写者互斥。读者仅保留快照，不访问 cells。
class Store {
    std::array<Partition, shards> blocks;
    std::shared_ptr<const View> current;
    struct Item { Key key; std::size_t index; };
    std::array<std::vector<Item>, shards> buckets;
    std::vector<Key> keys;
    bool bucketed, incremental;
    int workers;

public:
    Store(bool bucketed, bool incremental, int workers)
        : bucketed(bucketed), incremental(incremental), workers(workers) {
        auto start = std::make_shared<View>();
        for (auto &table : start->tables) table = std::make_shared<Table>();
        current = start;
    }

    std::shared_ptr<const View> snapshot() const { return std::atomic_load(&current); }

    // 先验证整帧并稳定分桶。单写者串行调用三个阶段。
    void stage(const Scan &points) {
        if (bucketed) {
            for (auto &bucket : buckets) bucket.clear();
            for (std::size_t i = 0; i < points.size(); ++i) {
                Key k = key_of(points[i]);
                buckets[owner(k)].push_back({k, i});
            }
        } else {
            keys.clear();
            for (const auto &p : points) keys.push_back(key_of(p));
        }
    }

    void update(int id, const Scan &points) {
        if (!bucketed) {
            for (auto &part : blocks) part.retract(id);
            for (std::size_t i = 0; i < points.size(); ++i)
                blocks[owner(keys[i])].insert(id, keys[i], points[i]);
            return;
        }
#pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
        for (int i = 0; i < shards; ++i) {
            blocks[i].retract(id);
            for (const auto &entry : buckets[i]) blocks[i].insert(id, entry.key, points[entry.index]);
        }
    }

    void publish() {
        auto previous = snapshot();
        auto next = std::make_shared<View>();
        next->version = previous->version + 1;
#pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
        for (int i = 0; i < shards; ++i)
            next->tables[i] = blocks[i].refresh(previous->tables[i], incremental);
        std::atomic_store(&current, std::shared_ptr<const View>(next));
    }
};
}  // 体素快照
