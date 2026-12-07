#pragma once

#include <cstddef>
#include <cstdint>
#include <compare>
#include "distance.hpp"
#include "gpu_types.hpp"
#include <filesystem>
#include <span>
#include <optional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vs {

// Exact search can run on any backend. Tree and HNSW search run on the CPU
// with the scalar or SIMD distance kernel.
enum class Backend { Auto, Scalar, Simd, Cuda };
const char* backend_name(Backend);
Backend parse_backend(std::string_view);  // "auto", "scalar", "simd" or "cuda"

// True when the library was compiled with CUDA and a device is usable.
bool cuda_compiled();
std::vector<CudaDevice> cuda_devices();
bool cuda_available();

// Auto selects CUDA for an exact search when the index is resident on the GPU
// and queries * rows * dimension reaches this threshold.
std::size_t cuda_auto_threshold();
void set_cuda_auto_threshold(std::size_t work);


struct Neighbor {
    double distance;  // Squared Euclidean distance.
    std::size_t id;   // Input row, starting at zero.
    auto operator<=>(const Neighbor&) const = default;
};

struct HnswConfig {
    std::size_t M = 16;
    std::size_t efConstruction = 100;
};
// Each discovery edge records the first graph score of its destination row.
struct HnswTrace {
    std::vector<Neighbor> neighbors;
    std::vector<std::uint32_t> examined;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> discovery_edges;
    bool exact_fallback = false;
};
class HnswGraph;
namespace cuda { class DeviceIndex; }

class Index {
public:
    Index(std::vector<float> vectors, std::size_t dimension, bool build_tree = false,
          std::optional<HnswConfig> hnsw = std::nullopt);
    std::size_t size() const { return vectors_.size() / dim_; }
    std::size_t dimension() const { return dim_; }
    std::size_t storage_bytes() const;
    bool has_tree() const { return !order_.empty(); }

    bool has_hnsw() const { return static_cast<bool>(graph_); }
    // A positive efSearch selects HNSW, a positive budget selects the tree.
    // Both zero selects exact search.
    // Returns min(k, size()) neighbors per query, in query-major order.
    // Every backend returns the same neighbors and distances for exact search,
    // because CUDA candidates are rescored with the CPU kernel (see LEARNING.md).
    std::vector<Neighbor> search(std::span<const float> queries, std::size_t k = 10,
                                 std::size_t budget = 0, std::size_t threads = 1,
                                 std::size_t efSearch = 0, Backend backend = Backend::Auto,
                                 GpuTiming* timing = nullptr) const;

    // Copy the vectors to GPU memory once and keep them there for CUDA search.
    // Not safe to call concurrently with search on the same index.
    void to_gpu(int device = 0);
    void release_gpu();
    bool on_gpu() const { return static_cast<bool>(gpu_); }
    std::size_t gpu_bytes() const;
    Backend resolve_backend(Backend requested, std::size_t queries, std::size_t k,
                            std::size_t budget, std::size_t efSearch) const;
    HnswTrace trace_hnsw(std::span<const float> query, std::size_t k = 10,
                         std::size_t efSearch = 32) const;
    void save(const std::filesystem::path& path) const;
    static Index load(const std::filesystem::path& path);

private:
    std::shared_ptr<const HnswGraph> graph_;
    std::shared_ptr<cuda::DeviceIndex> gpu_;
    std::size_t dim_;
    std::vector<float> vectors_;
    std::vector<std::size_t> order_, axes_;
    void build(std::size_t begin, std::size_t end);
    void search_hnsw_one(const float* query, std::span<Neighbor> out, std::size_t ef,
                         HnswTrace* trace, L2Kernel l2) const;
    void search_one(const float* query, std::span<Neighbor> out, std::size_t budget,
                    L2Kernel l2) const;
    std::vector<Neighbor> search_cuda(std::span<const float> queries, std::size_t k,
                                      std::size_t threads, GpuTiming* timing) const;
};

}
