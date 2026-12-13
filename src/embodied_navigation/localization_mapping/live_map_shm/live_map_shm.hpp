#pragma once

#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace embodied_navigation::live_map_shm {

constexpr uint32_t kAbiVersion = 1U;
constexpr uint32_t kFlagReprojectRequired = 1U << 0U;
constexpr uint32_t kHealthCovarianceValid = 1U << 0U;
constexpr uint32_t kHealthDegradedVio = 1U << 1U;
constexpr uint32_t kHealthDegradedLidar = 1U << 2U;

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

class ShmMapping {
  public:
    ShmMapping() = default;
    ~ShmMapping() { close_mapping(); }

    ShmMapping(const ShmMapping &) = delete;
    ShmMapping &operator=(const ShmMapping &) = delete;

    bool open_create(const std::string &path, size_t total_bytes) {
        close_mapping();
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0666);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) != total_bytes) {
            if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
                ::close(fd);
                return false;
            }
        }
        void *ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) return false;
        data_ = static_cast<uint8_t *>(ptr);
        size_ = total_bytes;
        writable_ = true;
        return true;
    }

    bool open_readonly(const std::string &path, size_t min_header_bytes) {
        close_mapping();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < min_header_bytes) {
            ::close(fd);
            return false;
        }
        const size_t bytes = static_cast<size_t>(st.st_size);
        void *ptr = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) return false;
        data_ = static_cast<uint8_t *>(ptr);
        size_ = bytes;
        writable_ = false;
        return true;
    }

    void close_mapping() {
        if (data_ != nullptr && size_ > 0U) {
            ::munmap(data_, size_);
        }
        data_ = nullptr;
        size_ = 0U;
        writable_ = false;
    }

    uint8_t *data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool is_open() const noexcept { return data_ != nullptr; }

  private:
    uint8_t *data_ = nullptr;
    size_t size_ = 0U;
    bool writable_ = false;
};

struct LivePlannerSnapshot {
    uint64_t generation = 0;
    uint64_t pose_revision = 0;
    int64_t as_of_ns = 0;
    std::array<double, 3> origin_xyz{0.0, 0.0, 0.0};
    double voxel_m = 0.0;
    std::array<uint32_t, 3> shape{0, 0, 0};
    uint32_t flags = 0;
    std::vector<int8_t> raw;
    std::vector<int8_t> inflated;
    std::vector<float> esdf;
    std::vector<DynamicTrackShmRecord> tracks;

    int query_voxel(double x, double y, double z, bool use_inflated = true) const noexcept {
        if (voxel_m <= 0.0) return -1;
        const auto ix = static_cast<int64_t>(std::floor((x - origin_xyz[0]) / voxel_m));
        const auto iy = static_cast<int64_t>(std::floor((y - origin_xyz[1]) / voxel_m));
        const auto iz = static_cast<int64_t>(std::floor((z - origin_xyz[2]) / voxel_m));
        if (ix < 0 || iy < 0 || iz < 0 ||
            ix >= static_cast<int64_t>(shape[0]) ||
            iy >= static_cast<int64_t>(shape[1]) ||
            iz >= static_cast<int64_t>(shape[2])) {
            return -1;
        }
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
        max_cells_ = max_cells;
        max_tracks_ = max_tracks;
        const size_t total = planner_total_bytes(max_cells, max_tracks);
        if (!map_.open_create(path, total)) return false;
        auto *hdr = reinterpret_cast<LivePlannerShmHeader *>(map_.data());
        if (std::memcmp(hdr->magic, "LVPL", 4) != 0 || hdr->version != kAbiVersion ||
            hdr->max_cells != max_cells || hdr->max_tracks != max_tracks) {
            std::memset(map_.data(), 0, total);
            std::memcpy(hdr->magic, "LVPL", 4);
            hdr->version = kAbiVersion;
            hdr->max_cells = max_cells;
            hdr->max_tracks = max_tracks;
            hdr->slot_bytes = static_cast<uint32_t>(planner_slot_bytes(max_cells, max_tracks));
        }
        return true;
    }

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
        uint32_t track_count) {
        if (!map_.is_open()) return false;
        const size_t cell_count =
            static_cast<size_t>(shape[0]) * shape[1] * shape[2];
        if (cell_count > max_cells_ || track_count > max_tracks_) return false;
        auto *hdr = reinterpret_cast<LivePlannerShmHeader *>(map_.data());
        const uint32_t next_slot = hdr->active_slot == 0U ? 1U : 0U;
        uint8_t *slot = map_.data() + sizeof(LivePlannerShmHeader) +
                        static_cast<size_t>(next_slot) * hdr->slot_bytes;
        if (cell_count > 0U) {
            std::memcpy(slot, raw, cell_count);
            std::memcpy(slot + hdr->max_cells, inflated, cell_count);
            std::memcpy(
                slot + planner_esdf_offset(hdr->max_cells),
                esdf,
                cell_count * sizeof(float));
        }
        if (track_count > 0U && tracks != nullptr) {
            std::memcpy(
                slot + planner_tracks_offset(hdr->max_cells),
                tracks,
                static_cast<size_t>(track_count) * sizeof(DynamicTrackShmRecord));
        }
        const uint64_t next_gen = hdr->generation + 1U;
        hdr->seq_lock += 1U;
        std::atomic_thread_fence(std::memory_order_release);
        hdr->slot_track_count[next_slot] = track_count;
        hdr->slot_generation[next_slot] = next_gen;
        hdr->slot_shape[next_slot][0] = shape[0];
        hdr->slot_shape[next_slot][1] = shape[1];
        hdr->slot_shape[next_slot][2] = shape[2];
        hdr->slot_shape[next_slot][3] = static_cast<uint32_t>(cell_count);
        for (int i = 0; i < 3; ++i) {
            hdr->slot_origin_xyz[next_slot][i] = origin_xyz[i];
            hdr->origin_xyz[i] = origin_xyz[i];
            hdr->shape[i] = shape[i];
        }
        hdr->slot_voxel_m[next_slot] = voxel_m;
        hdr->slot_flags[next_slot] = flags;
        hdr->slot_pose_revision[next_slot] = pose_revision;
        hdr->slot_as_of_ns[next_slot] = as_of_ns;
        hdr->voxel_m = voxel_m;
        hdr->flags = flags;
        hdr->pose_revision = pose_revision;
        hdr->as_of_ns = as_of_ns;
        std::atomic_thread_fence(std::memory_order_release);
        hdr->active_slot = next_slot;
        hdr->generation = next_gen;
        std::atomic_thread_fence(std::memory_order_release);
        hdr->seq_lock += 1U;
        return true;
    }

  private:
    ShmMapping map_;
    uint32_t max_cells_ = 0U;
    uint32_t max_tracks_ = 0U;
};

class LivePlannerShmReader {
  public:
    bool is_open() const noexcept { return map_.is_open(); }
    bool open(const std::string &path) {
        if (!map_.open_readonly(path, sizeof(LivePlannerShmHeader))) return false;
        const auto *hdr = reinterpret_cast<const LivePlannerShmHeader *>(map_.data());
        if (std::memcmp(hdr->magic, "LVPL", 4) != 0 || hdr->version != kAbiVersion) {
            map_.close_mapping();
            return false;
        }
        const size_t expected = planner_total_bytes(hdr->max_cells, hdr->max_tracks);
        if (map_.size() < expected) {
            map_.close_mapping();
            return false;
        }
        return true;
    }

    bool read_latest(LivePlannerSnapshot &out) const {
        if (!map_.is_open()) return false;
        const auto *hdr = reinterpret_cast<const LivePlannerShmHeader *>(map_.data());
        for (int attempt = 0; attempt < 8; ++attempt) {
            const uint64_t seq1 = hdr->seq_lock;
            std::atomic_thread_fence(std::memory_order_acquire);
            if ((seq1 & 1ULL) != 0ULL) continue;
            const uint32_t slot_idx = hdr->active_slot;
            if (slot_idx > 1U) continue;
            const uint64_t gen = hdr->slot_generation[slot_idx];
            if (gen == 0ULL) return false;
            const uint32_t sx = hdr->slot_shape[slot_idx][0];
            const uint32_t sy = hdr->slot_shape[slot_idx][1];
            const uint32_t sz = hdr->slot_shape[slot_idx][2];
            const size_t cells = static_cast<size_t>(sx) * sy * sz;
            const uint32_t n_tracks = hdr->slot_track_count[slot_idx];
            if (cells > hdr->max_cells || n_tracks > hdr->max_tracks) continue;

            const uint8_t *slot = map_.data() + sizeof(LivePlannerShmHeader) +
                                  static_cast<size_t>(slot_idx) * hdr->slot_bytes;
            out.generation = gen;
            out.pose_revision = hdr->slot_pose_revision[slot_idx];
            out.as_of_ns = hdr->slot_as_of_ns[slot_idx];
            out.voxel_m = hdr->slot_voxel_m[slot_idx];
            out.flags = hdr->slot_flags[slot_idx];
            out.shape = {sx, sy, sz};
            for (int i = 0; i < 3; ++i) {
                out.origin_xyz[i] = hdr->slot_origin_xyz[slot_idx][i];
            }
            out.raw.resize(cells);
            out.inflated.resize(cells);
            out.esdf.resize(cells);
            if (cells > 0U) {
                std::memcpy(out.raw.data(), slot, cells);
                std::memcpy(out.inflated.data(), slot + hdr->max_cells, cells);
                std::memcpy(
                    out.esdf.data(),
                    slot + planner_esdf_offset(hdr->max_cells),
                    cells * sizeof(float));
            }
            out.tracks.resize(n_tracks);
            if (n_tracks > 0U) {
                std::memcpy(
                    out.tracks.data(),
                    slot + planner_tracks_offset(hdr->max_cells),
                    static_cast<size_t>(n_tracks) * sizeof(DynamicTrackShmRecord));
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t seq2 = hdr->seq_lock;
            if (seq1 == seq2 && hdr->slot_generation[slot_idx] == gen) {
                return true;
            }
        }
        return false;
    }

  private:
    ShmMapping map_;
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
        for (const auto &box : dynamic_boxes) {
            if (box.valid_until_ns > 0 && stamp_ns > box.valid_until_ns) continue;
            if (x >= box.bounds_min[0] && x <= box.bounds_max[0] &&
                y >= box.bounds_min[1] && y <= box.bounds_max[1] &&
                z >= box.bounds_min[2] && z <= box.bounds_max[2]) {
                return true;
            }
        }
        return false;
    }
};

class LiveFrontendFeaturesWriter {
  public:
    bool open(
        const std::string &path,
        uint32_t max_surfaces,
        uint32_t max_anchors,
        uint32_t max_dynamic_boxes) {
        max_surfaces_ = max_surfaces;
        max_anchors_ = max_anchors;
        max_dynamic_boxes_ = max_dynamic_boxes;
        const size_t total = frontend_total_bytes(max_surfaces, max_anchors, max_dynamic_boxes);
        if (!map_.open_create(path, total)) return false;
        auto *hdr = reinterpret_cast<LiveFrontendFeaturesHeader *>(map_.data());
        if (std::memcmp(hdr->magic, "LVFT", 4) != 0 || hdr->version != kAbiVersion ||
            hdr->max_surfaces != max_surfaces || hdr->max_anchors != max_anchors ||
            hdr->max_dynamic_boxes != max_dynamic_boxes) {
            std::memset(map_.data(), 0, total);
            std::memcpy(hdr->magic, "LVFT", 4);
            hdr->version = kAbiVersion;
            hdr->max_surfaces = max_surfaces;
            hdr->max_anchors = max_anchors;
            hdr->max_dynamic_boxes = max_dynamic_boxes;
            hdr->slot_bytes = static_cast<uint32_t>(
                frontend_slot_bytes(max_surfaces, max_anchors, max_dynamic_boxes));
        }
        return true;
    }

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
        if (!map_.is_open()) return false;
        if (surface_count > max_surfaces_ || anchor_count > max_anchors_ ||
            dynamic_box_count > max_dynamic_boxes_) {
            return false;
        }
        auto *hdr = reinterpret_cast<LiveFrontendFeaturesHeader *>(map_.data());
        const uint32_t next_slot = hdr->active_slot == 0U ? 1U : 0U;
        uint8_t *slot = map_.data() + sizeof(LiveFrontendFeaturesHeader) +
                        static_cast<size_t>(next_slot) * hdr->slot_bytes;
        const size_t surf_off = 0U;
        const size_t anch_off =
            static_cast<size_t>(hdr->max_surfaces) * sizeof(VerifiedSurfaceShmRecord);
        const size_t dyn_off =
            anch_off + static_cast<size_t>(hdr->max_anchors) * sizeof(RefinedTextureAnchorShmRecord);
        if (surface_count > 0U && surfaces != nullptr) {
            std::memcpy(
                slot + surf_off,
                surfaces,
                static_cast<size_t>(surface_count) * sizeof(VerifiedSurfaceShmRecord));
        }
        if (anchor_count > 0U && anchors != nullptr) {
            std::memcpy(
                slot + anch_off,
                anchors,
                static_cast<size_t>(anchor_count) * sizeof(RefinedTextureAnchorShmRecord));
        }
        if (dynamic_box_count > 0U && dynamic_boxes != nullptr) {
            std::memcpy(
                slot + dyn_off,
                dynamic_boxes,
                static_cast<size_t>(dynamic_box_count) * sizeof(DynamicExclusionBoxShmRecord));
        }

        const uint64_t next_gen = hdr->generation + 1U;
        hdr->seq_lock += 1U;
        std::atomic_thread_fence(std::memory_order_release);
        hdr->slot_surface_count[next_slot] = surface_count;
        hdr->slot_anchor_count[next_slot] = anchor_count;
        hdr->slot_dynamic_box_count[next_slot] = dynamic_box_count;
        hdr->slot_health_flags[next_slot] = health_flags;
        hdr->slot_generation[next_slot] = next_gen;
        hdr->slot_pose_revision[next_slot] = pose_revision;
        hdr->slot_as_of_ns[next_slot] = as_of_ns;
        for (int i = 0; i < 16; ++i) {
            hdr->slot_T_world_odom[next_slot][i] = T_world_odom[i];
            hdr->T_world_odom[i] = T_world_odom[i];
        }
        for (int i = 0; i < 3; ++i) {
            hdr->slot_center_xyz[next_slot][i] = center_xyz[i];
            hdr->center_xyz[i] = center_xyz[i];
        }
        hdr->slot_radius_m[next_slot] = radius_m;
        hdr->radius_m = radius_m;
        hdr->pose_revision = pose_revision;
        hdr->as_of_ns = as_of_ns;
        hdr->health_flags = health_flags;
        std::atomic_thread_fence(std::memory_order_release);
        hdr->active_slot = next_slot;
        hdr->generation = next_gen;
        std::atomic_thread_fence(std::memory_order_release);
        hdr->seq_lock += 1U;
        return true;
    }

  private:
    ShmMapping map_;
    uint32_t max_surfaces_ = 0U;
    uint32_t max_anchors_ = 0U;
    uint32_t max_dynamic_boxes_ = 0U;
};

class LiveFrontendFeaturesReader {
  public:
    bool is_open() const noexcept { return map_.is_open(); }
    bool open(const std::string &path) {
        if (!map_.open_readonly(path, sizeof(LiveFrontendFeaturesHeader))) return false;
        const auto *hdr = reinterpret_cast<const LiveFrontendFeaturesHeader *>(map_.data());
        if (std::memcmp(hdr->magic, "LVFT", 4) != 0 || hdr->version != kAbiVersion) {
            map_.close_mapping();
            return false;
        }
        const size_t expected = frontend_total_bytes(
            hdr->max_surfaces, hdr->max_anchors, hdr->max_dynamic_boxes);
        if (map_.size() < expected) {
            map_.close_mapping();
            return false;
        }
        return true;
    }

    bool read_latest(LiveFrontendFeaturesSnapshot &out) const {
        if (!map_.is_open()) return false;
        const auto *hdr = reinterpret_cast<const LiveFrontendFeaturesHeader *>(map_.data());
        for (int attempt = 0; attempt < 8; ++attempt) {
            const uint64_t seq1 = hdr->seq_lock;
            std::atomic_thread_fence(std::memory_order_acquire);
            if ((seq1 & 1ULL) != 0ULL) continue;
            const uint32_t slot_idx = hdr->active_slot;
            if (slot_idx > 1U) continue;
            const uint64_t gen = hdr->slot_generation[slot_idx];
            if (gen == 0ULL) return false;
            const uint32_t n_surf = hdr->slot_surface_count[slot_idx];
            const uint32_t n_anch = hdr->slot_anchor_count[slot_idx];
            const uint32_t n_dyn = hdr->slot_dynamic_box_count[slot_idx];
            if (n_surf > hdr->max_surfaces || n_anch > hdr->max_anchors ||
                n_dyn > hdr->max_dynamic_boxes) {
                continue;
            }
            const uint8_t *slot = map_.data() + sizeof(LiveFrontendFeaturesHeader) +
                                  static_cast<size_t>(slot_idx) * hdr->slot_bytes;
            const size_t surf_off = 0U;
            const size_t anch_off =
                static_cast<size_t>(hdr->max_surfaces) * sizeof(VerifiedSurfaceShmRecord);
            const size_t dyn_off =
                anch_off + static_cast<size_t>(hdr->max_anchors) * sizeof(RefinedTextureAnchorShmRecord);

            out.generation = gen;
            out.pose_revision = hdr->slot_pose_revision[slot_idx];
            out.as_of_ns = hdr->slot_as_of_ns[slot_idx];
            out.radius_m = hdr->slot_radius_m[slot_idx];
            out.health_flags = hdr->slot_health_flags[slot_idx];
            for (int i = 0; i < 16; ++i) {
                out.T_world_odom[i] = hdr->slot_T_world_odom[slot_idx][i];
            }
            for (int i = 0; i < 3; ++i) {
                out.center_xyz[i] = hdr->slot_center_xyz[slot_idx][i];
            }
            out.surfaces.resize(n_surf);
            if (n_surf > 0U) {
                std::memcpy(
                    out.surfaces.data(),
                    slot + surf_off,
                    static_cast<size_t>(n_surf) * sizeof(VerifiedSurfaceShmRecord));
            }
            out.anchors.resize(n_anch);
            if (n_anch > 0U) {
                std::memcpy(
                    out.anchors.data(),
                    slot + anch_off,
                    static_cast<size_t>(n_anch) * sizeof(RefinedTextureAnchorShmRecord));
            }
            out.dynamic_boxes.resize(n_dyn);
            if (n_dyn > 0U) {
                std::memcpy(
                    out.dynamic_boxes.data(),
                    slot + dyn_off,
                    static_cast<size_t>(n_dyn) * sizeof(DynamicExclusionBoxShmRecord));
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t seq2 = hdr->seq_lock;
            if (seq1 == seq2 && hdr->slot_generation[slot_idx] == gen) {
                return true;
            }
        }
        return false;
    }

  private:
    ShmMapping map_;
};

}  // namespace embodied_navigation::live_map_shm
