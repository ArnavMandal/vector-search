// Backend selection and the host half of CUDA exact search.
//
// The device returns, for each query, the `width` best rows by float32 distance.
// The host rescores those rows with the CPU distance kernel in double precision,
// then checks a bound on float32 rounding error. When the bound proves that no
// row outside the candidate list can enter the top k, the result is identical to
// the CPU scan. Otherwise the query is rescanned on the CPU. See LEARNING.md.

#include "cuda/backend.hpp"
#include "internal.hpp"
#include "vector_search.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vs {
namespace {
// queries x rows x dimension at which backend=auto switches to CUDA. 1,280,000 is the smallest
// workload measured (1 query, 10,000 rows, 128 dims; benchmarks/results_t4). CUDA on a T4 was
// already faster than native SIMD there, on both the Kaggle Xeon and an Apple M2. Smaller
// workloads were not measured, so they stay on the CPU.
std::atomic<std::size_t> auto_threshold{1'280'000};

double elapsed_ms(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}
}

const char* backend_name(Backend backend) {
    switch (backend) {
    case Backend::Auto: return "auto";
    case Backend::Scalar: return "scalar";
    case Backend::Simd: return "simd";
    case Backend::Cuda: return "cuda";
    }
    return "unknown";
}

Backend parse_backend(std::string_view name) {
    for (auto b : {Backend::Auto, Backend::Scalar, Backend::Simd, Backend::Cuda})
        if (name == backend_name(b)) return b;
    throw std::invalid_argument("backend must be auto, scalar, simd or cuda");
}

bool cuda_compiled() { return cuda::compiled(); }
std::vector<CudaDevice> cuda_devices() { return cuda::devices(); }
bool cuda_available() { return !cuda::devices().empty(); }
std::size_t cuda_auto_threshold() { return auto_threshold.load(); }
void set_cuda_auto_threshold(std::size_t work) { auto_threshold.store(work); }

// Candidates per query: twice k, and at least k + 32, capped by the corpus size.
std::size_t candidate_width(std::size_t rows, std::size_t k) {
    return std::min(rows, std::max(2 * k, k + 32));
}

// True when every row outside the candidate list provably has a larger double
// distance than the k-th rescored candidate.
//   worst_f32: largest float32 distance in the candidate list (the device sorted it).
//   kth:       k-th smallest double distance among the rescored candidates.
// For d nonnegative terms, each float32 subtraction, square and addition
// contributes at most one rounding, so |f32 - exact| <= gamma(d + 3) * exact,
// plus an absolute allowance for gradual underflow in each square. The CPU's
// double sum has the same structure with a 2^-53 unit roundoff. Both relative
// bounds are doubled as a safety margin. Overflow (infinite or huge worst_f32)
// never certifies.
bool certified(float worst_f32, double kth, std::size_t dim) {
    auto gamma = [](double m, double u) { return m * u / (1 - m * u); };
    const double m = static_cast<double>(dim) + 3;
    if (m * 0x1p-24 >= 0.25) return false;
    if (!std::isfinite(worst_f32) || worst_f32 > std::numeric_limits<float>::max() / 4) return false;
    const double rel32 = 2 * gamma(m, 0x1p-24), rel64 = 2 * gamma(m, 0x1p-53);
    const double underflow = m * 0x1p-149;
    const double lower = (static_cast<double>(worst_f32) - underflow) / (1 + rel32) * (1 - rel64);
    return lower > kth;
}

Backend Index::resolve_backend(Backend requested, std::size_t queries, std::size_t k,
                               std::size_t budget, std::size_t efSearch) const {
    k = std::min(k, size());
    const bool exact = !budget && !efSearch;
    if (requested == Backend::Cuda) {
        if (!exact) throw std::invalid_argument("the CUDA backend supports exact search only");
        if (!gpu_) throw std::invalid_argument("CUDA search requires the index on the GPU; call to_gpu() first");
        if (k > cuda::max_k) throw std::invalid_argument("the CUDA backend supports k <= 512");
        return Backend::Cuda;
    }
    if (requested != Backend::Auto) return requested;
    // Auto only uses a device the caller placed the index on, and only for
    // batches large enough to repay the launch and transfer overhead.
    const double work = static_cast<double>(queries) * size() * dim_;
    if (exact && gpu_ && k <= cuda::max_k && work >= static_cast<double>(cuda_auto_threshold()))
        return Backend::Cuda;
    return Backend::Simd;
}

void Index::to_gpu(int device) {
    if (!cuda::compiled()) throw std::runtime_error("this build does not include CUDA support");
    if (size() > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("CUDA search requires 32-bit row IDs");
    gpu_ = cuda::upload(vectors_.data(), size(), dim_, device);
}

void Index::release_gpu() { gpu_.reset(); }

std::size_t Index::gpu_bytes() const { return gpu_ ? cuda::device_bytes(*gpu_) : 0; }

std::vector<Neighbor> Index::search_cuda(std::span<const float> queries, std::size_t k,
                                         std::size_t threads, GpuTiming* timing) const {
    const auto start = std::chrono::steady_clock::now();
    const auto count = queries.size() / dim_;
    const auto n = size();
    const auto width = candidate_width(n, k);
    GpuTiming local;
    auto& t = timing ? *timing : local;
    t = GpuTiming{};
    std::vector<float> approx(count * width);
    std::vector<std::uint32_t> ids(count * width);
    cuda::candidates(*gpu_, queries.data(), count, width, approx.data(), ids.data(), t);

    const auto rerank_start = std::chrono::steady_clock::now();
    const auto l2 = distance_kernel().compute;
    std::vector<Neighbor> result(count * k);
    std::atomic<std::size_t> fallbacks{0};
    parallel_for(count, threads, [&](std::size_t q) {
        const float* query = queries.data() + q * dim_;
        auto out = std::span(result).subspan(q * k, k);
        std::vector<Neighbor> rescored(width);
        for (std::size_t j = 0; j < width; ++j) {
            const auto id = ids[q * width + j];
            if (id >= n) throw std::logic_error("CUDA returned an invalid row ID");
            rescored[j] = {l2(vectors_.data() + id * dim_, query, dim_), id};
        }
        std::partial_sort(rescored.begin(), rescored.begin() + k, rescored.end());
        if (width == n || certified(approx[q * width + width - 1], rescored[k - 1].distance, dim_)) {
            std::copy_n(rescored.begin(), k, out.begin());
        } else {
            search_one(query, out, 0, l2);
            fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
    });
    t.rerank_ms = elapsed_ms(rerank_start);
    t.candidates = width;
    t.fallbacks = fallbacks.load();
    t.total_ms = elapsed_ms(start);
    return result;
}
}
