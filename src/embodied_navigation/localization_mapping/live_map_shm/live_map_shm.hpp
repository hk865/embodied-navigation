#pragma once

#include <atomic>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <utility>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace embodied_navigation::live_map_shm {

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Live map shared memory requires little-endian scalars"
#endif
static_assert(sizeof(size_t) >= 8 && sizeof(float) == 4 && sizeof(double) == 8 &&
              std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);
static_assert(__atomic_always_lock_free(8, nullptr), "64-bit lock-free atomics required");

constexpr uint32_t kAbiVersion = 1U;
constexpr uint32_t kFlagReprojectRequired = 1U << 0U;
constexpr uint32_t kHealthCovarianceValid = 1U << 0U;
constexpr uint32_t kHealthDegradedVio = 1U << 1U;
constexpr uint32_t kHealthDegradedLidar = 1U << 2U;
constexpr uint32_t kHealthTransformInvalid = 1U << 3U;

struct alignas(8) DynamicTrackShmRecord {
    uint64_t track_id;
    int64_t valid_until_ns;
    double pos_xyz[3];
    double vel_xyz[3];
    double half_axes[3];
    double forecast_xyz[15];
};
static_assert(sizeof(DynamicTrackShmRecord) == 208, "DynamicTrackShmRecord size mismatch");

struct alignas(8) LivePlannerShmHeader {
    char magic[4];
    uint32_t version;
    uint64_t generation;
    uint64_t seq_lock;
    uint64_t pose_revision;
    int64_t as_of_ns;
    double origin_xyz[3];
    double voxel_m;
    uint32_t shape[3];
    uint32_t flags;
    uint32_t active_slot;
    uint32_t max_tracks;
    uint32_t max_cells;
    uint32_t slot_bytes;
    uint32_t slot_track_count[2];
    uint64_t slot_generation[2];
    uint32_t slot_shape[2][4];
    double slot_origin_xyz[2][3];
    double slot_voxel_m[2];
    uint32_t slot_flags[2];
    uint64_t slot_pose_revision[2];
    int64_t slot_as_of_ns[2];
    // 前四字存快照摘要，第五字存最近一次强制重投影的世代。
    uint64_t reserved[7];
};
static_assert(sizeof(LivePlannerShmHeader) == 320, "LivePlannerShmHeader size mismatch");

struct alignas(8) VerifiedSurfaceShmRecord {
    uint64_t physical_group_hash;
    uint64_t anchor_hash;
    double center_xyz[3];
    double normal_xyz[3];
    double offset_W;
    double static_prior;
    double bounds_min[3];
    double bounds_max[3];
    double plane_cov[9];
    uint64_t capture_watermark;
};
static_assert(sizeof(VerifiedSurfaceShmRecord) == 208, "VerifiedSurfaceShmRecord size mismatch");

struct alignas(8) RefinedTextureAnchorShmRecord {
    double pos_xyz[3];
    double normal_xyz[3];
    double gradient_norm;
    double voxel_m;
    uint64_t anchor_hash;
    float patch_7x7[49];
    uint32_t reserved;
};
static_assert(sizeof(RefinedTextureAnchorShmRecord) == 272, "RefinedTextureAnchorShmRecord size mismatch");

struct alignas(8) DynamicExclusionBoxShmRecord {
    double bounds_min[3];
    double bounds_max[3];
    double vel_xyz[3];
    int64_t valid_until_ns;
};
static_assert(sizeof(DynamicExclusionBoxShmRecord) == 80, "DynamicExclusionBoxShmRecord size mismatch");

struct alignas(8) LiveFrontendFeaturesHeader {
    char magic[4];
    uint32_t version;
    uint64_t generation;
    uint64_t seq_lock;
    uint64_t pose_revision;
    int64_t as_of_ns;
    double T_world_odom[16];
    double center_xyz[3];
    double radius_m;
    uint32_t active_slot;
    uint32_t health_flags;
    uint32_t max_surfaces;
    uint32_t max_anchors;
    uint32_t max_dynamic_boxes;
    uint32_t slot_bytes;
    uint32_t slot_surface_count[2];
    uint32_t slot_anchor_count[2];
    uint32_t slot_dynamic_box_count[2];
    uint32_t slot_health_flags[2];
    uint64_t slot_generation[2];
    uint64_t slot_pose_revision[2];
    int64_t slot_as_of_ns[2];
    double slot_T_world_odom[2][16];
    double slot_center_xyz[2][3];
    double slot_radius_m[2];
    uint64_t reserved[4];
};
static_assert(sizeof(LiveFrontendFeaturesHeader) == 656, "LiveFrontendFeaturesHeader size mismatch");

inline size_t align8(size_t n) noexcept {
    return (n + 7U) & ~static_cast<size_t>(7U);
}

inline size_t planner_esdf_offset(uint32_t max_cells) noexcept {
    return align8(static_cast<size_t>(max_cells) * 2U);
}

inline size_t planner_tracks_offset(uint32_t max_cells) noexcept {
    return planner_esdf_offset(max_cells) + align8(static_cast<size_t>(max_cells) * sizeof(float));
}

inline size_t planner_slot_bytes(uint32_t max_cells, uint32_t max_tracks) noexcept {
    return planner_tracks_offset(max_cells) +
           static_cast<size_t>(max_tracks) * sizeof(DynamicTrackShmRecord);
}

inline size_t planner_total_bytes(uint32_t max_cells, uint32_t max_tracks) noexcept {
    return sizeof(LivePlannerShmHeader) + 2U * planner_slot_bytes(max_cells, max_tracks);
}

inline size_t frontend_slot_bytes(
    uint32_t max_surfaces, uint32_t max_anchors, uint32_t max_dynamic_boxes) noexcept {
    return static_cast<size_t>(max_surfaces) * sizeof(VerifiedSurfaceShmRecord) +
           static_cast<size_t>(max_anchors) * sizeof(RefinedTextureAnchorShmRecord) +
           static_cast<size_t>(max_dynamic_boxes) * sizeof(DynamicExclusionBoxShmRecord);
}

inline size_t frontend_total_bytes(
    uint32_t max_surfaces, uint32_t max_anchors, uint32_t max_dynamic_boxes) noexcept {
    return sizeof(LiveFrontendFeaturesHeader) +
           2U * frontend_slot_bytes(max_surfaces, max_anchors, max_dynamic_boxes);
}

// 共享区不构造 std::atomic 对象。按对齐的八字节字原子搬运头部，含相邻的两个
// 32 位计数。只在本地 POD 副本上访问字段，避免用错误的类型别名解引用映射。
using AtomicWord = uint64_t __attribute__((__may_alias__));
constexpr size_t kSeqOffset = offsetof(LivePlannerShmHeader, seq_lock);
static_assert(kSeqOffset == 16 && kSeqOffset == offsetof(LiveFrontendFeaturesHeader, seq_lock));
static_assert(std::is_trivial_v<LivePlannerShmHeader> && std::is_standard_layout_v<LivePlannerShmHeader>);
static_assert(std::is_trivial_v<LiveFrontendFeaturesHeader> && std::is_standard_layout_v<LiveFrontendFeaturesHeader>);

inline void load_shared(void *dst, const uint8_t *src, size_t bytes) noexcept {
    auto *out = static_cast<uint8_t *>(dst);
    while (bytes && (reinterpret_cast<uintptr_t>(src) & 7U)) {
        *out++ = __atomic_load_n(src++, __ATOMIC_RELAXED);
        --bytes;
    }
    while (bytes >= 8U) {
        const auto word = __atomic_load_n(reinterpret_cast<const AtomicWord *>(src), __ATOMIC_RELAXED);
        std::memcpy(out, &word, 8U);
        out += 8;
        src += 8;
        bytes -= 8;
    }
    while (bytes--) *out++ = __atomic_load_n(src++, __ATOMIC_RELAXED);
}

inline void store_shared(uint8_t *dst, const void *src, size_t bytes) noexcept {
    auto *in = static_cast<const uint8_t *>(src);
    while (bytes && (reinterpret_cast<uintptr_t>(dst) & 7U)) {
        __atomic_store_n(dst++, *in++, __ATOMIC_RELAXED);
        --bytes;
    }
    while (bytes >= 8U) {
        uint64_t word;
        std::memcpy(&word, in, 8U);
        __atomic_store_n(reinterpret_cast<AtomicWord *>(dst), word, __ATOMIC_RELAXED);
        in += 8;
        dst += 8;
        bytes -= 8;
    }
    while (bytes--) __atomic_store_n(dst++, *in++, __ATOMIC_RELAXED);
}

inline bool valid_layout(const LivePlannerShmHeader &h, size_t size) noexcept {
    return std::memcmp(h.magic, "LVPL", 4) == 0 && h.version == kAbiVersion && h.max_cells &&
           h.slot_bytes == planner_slot_bytes(h.max_cells, h.max_tracks) &&
           size == planner_total_bytes(h.max_cells, h.max_tracks);
}

inline bool valid_layout(const LiveFrontendFeaturesHeader &h, size_t size) noexcept {
    return std::memcmp(h.magic, "LVFT", 4) == 0 && h.version == kAbiVersion &&
           h.slot_bytes == frontend_slot_bytes(h.max_surfaces, h.max_anchors, h.max_dynamic_boxes) &&
           size == frontend_total_bytes(h.max_surfaces, h.max_anchors, h.max_dynamic_boxes);
}

inline bool same_capacity(const LivePlannerShmHeader &a, const LivePlannerShmHeader &b) noexcept {
    return a.max_cells == b.max_cells && a.max_tracks == b.max_tracks;
}

inline bool same_capacity(const LiveFrontendFeaturesHeader &a, const LiveFrontendFeaturesHeader &b) noexcept {
    return a.max_surfaces == b.max_surfaces && a.max_anchors == b.max_anchors &&
           a.max_dynamic_boxes == b.max_dynamic_boxes;
}

class ShmMapping {
  public:
    ShmMapping() = default;
    ~ShmMapping() { close_mapping(); }

    ShmMapping(const ShmMapping &) = delete;
    ShmMapping &operator=(const ShmMapping &) = delete;

    template <class Header>
    bool open_create(const std::string &path, Header init) {
        close_mapping();
        const size_t total = sizeof(Header) + 2ULL * init.slot_bytes;
        if (!valid_layout(init, total)) return false;
        if (open_file(path, sizeof(Header), true)) {
            Header old;
            if (read_header(old)) {
                if (same_capacity(init, old)) return true;
                init.generation = old.generation;
                if constexpr (std::is_same_v<Header, LivePlannerShmHeader>)
                    init.reserved[4] = old.reserved[4];
            }
            close_mapping();
        }
        // 单写端扩缩容时原子切换文件，绝不截短仍被旧读端映射的 inode。
        auto tmp = path + ".XXXXXX";
        const int fd = ::mkostemp(tmp.data(), O_CLOEXEC);
        if (fd < 0) return false;
        const bool ok = ::posix_fallocate(fd, 0, total) == 0 &&
                        ::pwrite(fd, &init, sizeof(init), 0) == sizeof(init) &&
                        map_file(fd, path, total, true) && ::rename(tmp.c_str(), path.c_str()) == 0;
        ::close(fd);
        if (!ok) {
            ::unlink(tmp.c_str());
            close_mapping();
        }
        return ok;
    }

    bool open_readonly(const std::string &path, size_t min_header_bytes) {
        close_mapping();
        return open_file(path, min_header_bytes, false);
    }

    void close_mapping() {
        if (data_) ::munmap(data_, size_);
        data_ = nullptr;
        size_ = 0;
        path_.clear();
    }

    uint8_t *data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool is_open() const noexcept { return data_ != nullptr; }

    bool current() const noexcept {
        struct stat st{};
        return data_ && ::stat(path_.c_str(), &st) == 0 && st.st_dev == device_ &&
               st.st_ino == inode_ && size_ == static_cast<size_t>(st.st_size);
    }

    template <class Header>
    bool read_header(Header &h) const noexcept {
        if (!current()) return false;
        const auto seq = __atomic_load_n(sequence(), __ATOMIC_ACQUIRE);
        if (seq & 1U) return false;
        load_shared(&h, data_, sizeof(h));
        return h.seq_lock == seq && valid_layout(h, size_) && h.active_slot <= 1U && unchanged(seq);
    }

    template <class Header, class Snapshot, class Read>
    bool read_latest(Snapshot &out, Read copy, uint64_t after_generation = 0U) {
        if (!is_open()) return false;
        if (!current()) {
            const auto path = path_;
            if (!open_readonly(path, sizeof(Header))) return false;
        }
        Snapshot candidate;
        for (int attempt = 0; attempt < 8; ++attempt) {
            Header h;
            if (!read_header(h)) continue;
            if (after_generation > 0U && h.generation <= after_generation) return false;
            const auto slot = h.active_slot;
            if (!h.generation || h.as_of_ns < 0 || h.slot_generation[slot] != h.generation ||
                h.slot_pose_revision[slot] != h.pose_revision || h.slot_as_of_ns[slot] != h.as_of_ns)
                continue;
            candidate.generation = h.generation;
            candidate.pose_revision = h.pose_revision;
            candidate.as_of_ns = h.as_of_ns;
            if (!copy(candidate, h, data_ + sizeof(h) + size_t(slot) * h.slot_bytes)) continue;
            if (unchanged(h.seq_lock) && current()) {
                out = std::move(candidate);
                return true;
            }
        }
        return false;
    }

    // 写前抢占当前偶数代，防止过时的第二个写者覆盖已提交的槽。
    bool begin(uint64_t seq) const noexcept {
        return current() && __atomic_compare_exchange_n(sequence(), &seq, seq + 1, false,
                                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }

    template <class Header>
    bool publish(const Header &h) const noexcept {
        const auto *src = reinterpret_cast<const uint8_t *>(&h);
        constexpr size_t tail = kSeqOffset + sizeof(uint64_t);
        store_shared(data_, src, kSeqOffset);
        store_shared(data_ + tail, src + tail, sizeof(h) - tail);
        __atomic_store_n(sequence(), h.seq_lock + 2U, __ATOMIC_RELEASE);
        return current();
    }

  private:
    AtomicWord *sequence() const noexcept { return reinterpret_cast<AtomicWord *>(data_ + kSeqOffset); }

    bool unchanged(uint64_t seq) const noexcept {
        if (!current()) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        return seq == __atomic_load_n(sequence(), __ATOMIC_RELAXED);
    }

    bool open_file(const std::string &path, size_t minimum, bool write) {
        const int fd = ::open(path.c_str(), (write ? O_RDWR : O_RDONLY) | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) return false;
        const bool ok = map_file(fd, path, minimum, write);
        ::close(fd);
        return ok;
    }

    bool map_file(int fd, const std::string &path, size_t minimum, bool write) {
        struct stat st{};
        if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(minimum) ||
            uint64_t(st.st_size) > minimum + 2ULL * UINT32_MAX) return false;
        auto *ptr = ::mmap(nullptr, st.st_size, write ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) return false;
        path_ = path;
        inode_ = st.st_ino;
        device_ = st.st_dev;
        data_ = static_cast<uint8_t *>(ptr);
        size_ = st.st_size;
        return true;
    }

    uint8_t *data_ = nullptr;
    size_t size_ = 0U;
    std::string path_;
    ino_t inode_{};
    dev_t device_{};
};

inline bool valid_grid(const uint32_t *shape, const double *origin, double voxel, uint32_t capacity) {
    // 先除后乘，三维 uint32_t 的乘积可能超过 64 位。
    return shape[0] && shape[1] && shape[2] && uint64_t(shape[0]) * shape[1] <= capacity / shape[2] &&
           std::isfinite(voxel) && voxel > 0 && std::isfinite(origin[0]) && std::isfinite(origin[1]) &&
           std::isfinite(origin[2]);
}

struct LivePlannerSnapshot {
    uint64_t generation = 0;
    uint64_t pose_revision = 0;
    int64_t as_of_ns = 0;
    std::array<double, 3> origin_xyz{0.0, 0.0, 0.0};
    double voxel_m = 0.0;
    std::array<uint32_t, 3> shape{0, 0, 0};
    uint32_t flags = 0;
    std::array<uint8_t, 32> map_token{};
    uint64_t last_reproject_generation = 0;
    std::vector<int8_t> raw;
    std::vector<int8_t> inflated;
    std::vector<float> esdf;
    std::vector<DynamicTrackShmRecord> tracks;

    std::string map_token_hex() const {
        bool any = false;
        for (uint8_t b : map_token) {
            if (b != 0U) {
                any = true;
                break;
            }
        }
        if (!any) return {};
        static constexpr char hex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64U);
        for (uint8_t b : map_token) {
            out.push_back(hex[b >> 4U]);
            out.push_back(hex[b & 15U]);
        }
        return out;
    }

    int query_voxel(double x, double y, double z, bool use_inflated = true) const noexcept {
        if (!(voxel_m > 0.0)) return -1;
        const auto ix = std::floor((x - origin_xyz[0]) / voxel_m);
        const auto iy = std::floor((y - origin_xyz[1]) / voxel_m);
        const auto iz = std::floor((z - origin_xyz[2]) / voxel_m);
        if (!(ix >= 0 && iy >= 0 && iz >= 0 && ix < shape[0] && iy < shape[1] && iz < shape[2]))
            return -1;
        const size_t idx =
            (static_cast<size_t>(ix) * shape[1] + static_cast<size_t>(iy)) * shape[2] +
            static_cast<size_t>(iz);
        const auto &buf = use_inflated ? inflated : raw;
        return idx < buf.size() ? static_cast<int>(buf[idx]) : -1;
    }
};

class LivePlannerShmWriter {
  public:
    bool open(const std::string &path, uint32_t max_cells, uint32_t max_tracks) {
        LivePlannerShmHeader init{};
        std::memcpy(init.magic, "LVPL", 4);
        init.version = kAbiVersion;
        init.max_cells = max_cells;
        init.max_tracks = max_tracks;
        init.slot_bytes = static_cast<uint32_t>(planner_slot_bytes(max_cells, max_tracks));
        return map_.open_create(path, init);
    }

    void close() { map_.close_mapping(); }

    bool write(
        uint64_t pose_revision,
        int64_t as_of_ns,
        const std::array<double, 3> &origin_xyz,
        double voxel_m,
        const std::array<uint32_t, 3> &shape,
        uint32_t flags,
        const int8_t *raw,
        const int8_t *inflated,
        const float *esdf,
        const DynamicTrackShmRecord *tracks,
        uint32_t track_count,
        const std::array<uint8_t, 32> &map_token = {}) {
        LivePlannerShmHeader h;
        if (!map_.read_header(h) || h.generation == UINT64_MAX || as_of_ns < 0 ||
            !valid_grid(shape.data(), origin_xyz.data(), voxel_m, h.max_cells) ||
            track_count > h.max_tracks || (track_count && !tracks) || !raw || !inflated || !esdf)
            return false;
        const size_t cell_count = size_t(shape[0]) * shape[1] * shape[2];
        const uint32_t next_slot = 1U - h.active_slot;
        uint8_t *slot = map_.data() + sizeof(h) + size_t(next_slot) * h.slot_bytes;
        if (!map_.begin(h.seq_lock)) return false;
        store_shared(slot, raw, cell_count);
        store_shared(slot + h.max_cells, inflated, cell_count);
        store_shared(slot + planner_esdf_offset(h.max_cells), esdf, cell_count * sizeof(float));
        store_shared(slot + planner_tracks_offset(h.max_cells), tracks, size_t(track_count) * sizeof(*tracks));
        const uint64_t next_gen = h.generation + 1U;
        std::memcpy(h.reserved, map_token.data(), map_token.size());
        if (flags & kFlagReprojectRequired) h.reserved[4] = next_gen;
        h.slot_track_count[next_slot] = track_count;
        h.slot_generation[next_slot] = next_gen;
        h.slot_shape[next_slot][0] = shape[0];
        h.slot_shape[next_slot][1] = shape[1];
        h.slot_shape[next_slot][2] = shape[2];
        h.slot_shape[next_slot][3] = static_cast<uint32_t>(cell_count);
        for (int i = 0; i < 3; ++i) {
            h.slot_origin_xyz[next_slot][i] = origin_xyz[i];
            h.origin_xyz[i] = origin_xyz[i];
            h.shape[i] = shape[i];
        }
        h.slot_voxel_m[next_slot] = voxel_m;
        h.slot_flags[next_slot] = flags;
        h.slot_pose_revision[next_slot] = pose_revision;
        h.slot_as_of_ns[next_slot] = as_of_ns;
        h.voxel_m = voxel_m;
        h.flags = flags;
        h.pose_revision = pose_revision;
        h.as_of_ns = as_of_ns;
        h.active_slot = next_slot;
        h.generation = next_gen;
        return map_.publish(h);
    }

  private:
    ShmMapping map_;
};

template <class Header>
class SnapshotReader {
  public:
    bool is_open() const noexcept { return map_.is_open(); }
    void close() { map_.close_mapping(); }
    bool open(const std::string &path) {
        if (!map_.open_readonly(path, sizeof(Header))) return false;
        Header h;
        for (unsigned attempt = 0; attempt < 8; ++attempt)
            if (map_.read_header(h)) return true;
        close();
        return false;
    }

  protected:
    mutable ShmMapping map_;
};

class LivePlannerShmReader : public SnapshotReader<LivePlannerShmHeader> {
  public:
    bool read_latest(LivePlannerSnapshot &out, uint64_t after_generation = 0U) const {
        return map_.read_latest<LivePlannerShmHeader>(out, [](
            auto &value, const auto &h, const uint8_t *slot) {
            const auto i = h.active_slot;
            const auto *dims = h.slot_shape[i];
            const size_t count = dims[3];
            const size_t tracks = h.slot_track_count[i];
            if (!valid_grid(dims, h.slot_origin_xyz[i], h.slot_voxel_m[i], h.max_cells) ||
                count != size_t(dims[0]) * dims[1] * dims[2] || tracks > h.max_tracks ||
                h.slot_flags[i] != h.flags || h.voxel_m != h.slot_voxel_m[i] ||
                std::memcmp(h.origin_xyz, h.slot_origin_xyz[i], sizeof(h.origin_xyz)) ||
                std::memcmp(h.shape, dims, sizeof(h.shape)) || h.reserved[4] > h.generation)
                return false;
            value.voxel_m = h.voxel_m;
            value.flags = h.flags;
            value.shape = {dims[0], dims[1], dims[2]};
            std::memcpy(value.origin_xyz.data(), h.origin_xyz, sizeof(h.origin_xyz));
            std::memcpy(value.map_token.data(), h.reserved, value.map_token.size());
            value.last_reproject_generation = h.reserved[4];
            value.raw.resize(count);
            value.inflated.resize(count);
            value.esdf.resize(count);
            value.tracks.resize(tracks);
            load_shared(value.raw.data(), slot, count);
            load_shared(value.inflated.data(), slot + h.max_cells, count);
            load_shared(value.esdf.data(), slot + planner_esdf_offset(h.max_cells), count * sizeof(float));
            load_shared(value.tracks.data(), slot + planner_tracks_offset(h.max_cells),
                        tracks * sizeof(DynamicTrackShmRecord));
            return true;
        }, after_generation);
    }
};

struct LiveFrontendFeaturesSnapshot {
    uint64_t generation = 0;
    uint64_t pose_revision = 0;
    int64_t as_of_ns = 0;
    std::array<double, 16> T_world_odom{};
    std::array<double, 3> center_xyz{0.0, 0.0, 0.0};
    double radius_m = 0.0;
    uint32_t health_flags = 0;
    std::vector<VerifiedSurfaceShmRecord> surfaces;
    std::vector<RefinedTextureAnchorShmRecord> anchors;
    std::vector<DynamicExclusionBoxShmRecord> dynamic_boxes;

    bool point_in_dynamic_exclusion(double x, double y, double z, int64_t stamp_ns) const noexcept {
        // 世界盒绑定发布时刻，按扫描时刻外推；同时避免有符号时间戳相减溢出。
        const double dt = stamp_ns > as_of_ns
            ? static_cast<double>(static_cast<uint64_t>(stamp_ns) - as_of_ns) * 1e-9 : 0.0;
        for (const auto &box : dynamic_boxes) {
            if (box.valid_until_ns != -1 && stamp_ns > box.valid_until_ns) continue;
            const double px = x - box.vel_xyz[0] * dt;
            const double py = y - box.vel_xyz[1] * dt;
            const double pz = z - box.vel_xyz[2] * dt;
            if (px >= box.bounds_min[0] && px <= box.bounds_max[0] &&
                py >= box.bounds_min[1] && py <= box.bounds_max[1] &&
                pz >= box.bounds_min[2] && pz <= box.bounds_max[2]) {
                return true;
            }
        }
        return false;
    }
};

inline bool valid_frontend_geometry(const double *transform, const double *center, double radius) noexcept {
    for (size_t i = 0; i < 16; ++i)
        if (!std::isfinite(transform[i])) return false;
    for (size_t i = 0; i < 3; ++i)
        if (!std::isfinite(center[i])) return false;
    return std::isfinite(radius) && radius >= 0;
}

class LiveFrontendFeaturesWriter {
  public:
    bool open(
        const std::string &path,
        uint32_t max_surfaces,
        uint32_t max_anchors,
        uint32_t max_dynamic_boxes) {
        LiveFrontendFeaturesHeader init{};
        std::memcpy(init.magic, "LVFT", 4);
        init.version = kAbiVersion;
        init.max_surfaces = max_surfaces;
        init.max_anchors = max_anchors;
        init.max_dynamic_boxes = max_dynamic_boxes;
        init.slot_bytes = static_cast<uint32_t>(frontend_slot_bytes(max_surfaces, max_anchors, max_dynamic_boxes));
        return map_.open_create(path, init);
    }

    void close() { map_.close_mapping(); }

    bool write(
        uint64_t pose_revision,
        int64_t as_of_ns,
        const std::array<double, 16> &T_world_odom,
        const std::array<double, 3> &center_xyz,
        double radius_m,
        uint32_t health_flags,
        const VerifiedSurfaceShmRecord *surfaces,
        uint32_t surface_count,
        const RefinedTextureAnchorShmRecord *anchors,
        uint32_t anchor_count,
        const DynamicExclusionBoxShmRecord *dynamic_boxes,
        uint32_t dynamic_box_count) {
        LiveFrontendFeaturesHeader h;
        if (!map_.read_header(h) || h.generation == UINT64_MAX || as_of_ns < 0 ||
            !valid_frontend_geometry(T_world_odom.data(), center_xyz.data(), radius_m) ||
            surface_count > h.max_surfaces || anchor_count > h.max_anchors ||
            dynamic_box_count > h.max_dynamic_boxes ||
            (surface_count && !surfaces) || (anchor_count && !anchors) || (dynamic_box_count && !dynamic_boxes))
            return false;
        const uint32_t next_slot = 1U - h.active_slot;
        uint8_t *slot = map_.data() + sizeof(h) + size_t(next_slot) * h.slot_bytes;
        if (!map_.begin(h.seq_lock)) return false;
        store_shared(slot, surfaces, size_t(surface_count) * sizeof(*surfaces));
        slot += size_t(h.max_surfaces) * sizeof(*surfaces);
        store_shared(slot, anchors, size_t(anchor_count) * sizeof(*anchors));
        slot += size_t(h.max_anchors) * sizeof(*anchors);
        store_shared(slot, dynamic_boxes, size_t(dynamic_box_count) * sizeof(*dynamic_boxes));
        const uint64_t next_gen = h.generation + 1U;
        h.slot_surface_count[next_slot] = surface_count;
        h.slot_anchor_count[next_slot] = anchor_count;
        h.slot_dynamic_box_count[next_slot] = dynamic_box_count;
        h.slot_health_flags[next_slot] = health_flags;
        h.slot_generation[next_slot] = next_gen;
        h.slot_pose_revision[next_slot] = pose_revision;
        h.slot_as_of_ns[next_slot] = as_of_ns;
        for (int i = 0; i < 16; ++i) {
            h.slot_T_world_odom[next_slot][i] = T_world_odom[i];
            h.T_world_odom[i] = T_world_odom[i];
        }
        for (int i = 0; i < 3; ++i) {
            h.slot_center_xyz[next_slot][i] = center_xyz[i];
            h.center_xyz[i] = center_xyz[i];
        }
        h.slot_radius_m[next_slot] = radius_m;
        h.radius_m = radius_m;
        h.pose_revision = pose_revision;
        h.as_of_ns = as_of_ns;
        h.health_flags = health_flags;
        h.active_slot = next_slot;
        h.generation = next_gen;
        return map_.publish(h);
    }

  private:
    ShmMapping map_;
};

class LiveFrontendFeaturesReader : public SnapshotReader<LiveFrontendFeaturesHeader> {
  public:
    bool read_latest(LiveFrontendFeaturesSnapshot &out, uint64_t after_generation = 0U) const {
        return map_.read_latest<LiveFrontendFeaturesHeader>(out, [](
            auto &value, const auto &h, const uint8_t *slot) {
            const auto i = h.active_slot;
            const size_t surfaces = h.slot_surface_count[i];
            const size_t anchors = h.slot_anchor_count[i];
            const size_t boxes = h.slot_dynamic_box_count[i];
            if (surfaces > h.max_surfaces || anchors > h.max_anchors || boxes > h.max_dynamic_boxes ||
                !valid_frontend_geometry(h.T_world_odom, h.center_xyz, h.radius_m) ||
                h.health_flags != h.slot_health_flags[i] || h.radius_m != h.slot_radius_m[i] ||
                std::memcmp(h.T_world_odom, h.slot_T_world_odom[i], sizeof(h.T_world_odom)) ||
                std::memcmp(h.center_xyz, h.slot_center_xyz[i], sizeof(h.center_xyz)))
                return false;
            value.radius_m = h.radius_m;
            value.health_flags = h.health_flags;
            std::memcpy(value.T_world_odom.data(), h.T_world_odom, sizeof(h.T_world_odom));
            std::memcpy(value.center_xyz.data(), h.center_xyz, sizeof(h.center_xyz));
            value.surfaces.resize(surfaces);
            value.anchors.resize(anchors);
            value.dynamic_boxes.resize(boxes);
            load_shared(value.surfaces.data(), slot, surfaces * sizeof(VerifiedSurfaceShmRecord));
            slot += size_t(h.max_surfaces) * sizeof(VerifiedSurfaceShmRecord);
            load_shared(value.anchors.data(), slot, anchors * sizeof(RefinedTextureAnchorShmRecord));
            slot += size_t(h.max_anchors) * sizeof(RefinedTextureAnchorShmRecord);
            load_shared(value.dynamic_boxes.data(), slot, boxes * sizeof(DynamicExclusionBoxShmRecord));
            return true;
        }, after_generation);
    }
};

}  // namespace embodied_navigation::live_map_shm
