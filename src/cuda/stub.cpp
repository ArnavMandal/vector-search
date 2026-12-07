// Builds without CUDA use this file instead of backend.cu.
//
// By default every entry point reports that CUDA is unavailable. With
// -DVS_CUDA_EMULATOR it becomes a CPU model of the device contract: float32
// distances summed in the same lane-strided order as the row-warp kernel,
// followed by an exact (distance, ID) selection. The emulator exists only to
// test the host pipeline (rescoring, certificates, fallbacks, bindings) on
// machines without a GPU. It says nothing about GPU correctness or speed.

#include "backend.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace vs::cuda {
namespace {
std::atomic<Kernel> selected{Kernel::Auto};
}

const char* kernel_name(Kernel k) {
    switch (k) {
    case Kernel::Auto: return "auto";
    case Kernel::Naive: return "naive";
    case Kernel::Tiled: return "tiled";
    case Kernel::RowWarp: return "rowwarp";
    }
    return "unknown";
}
Kernel parse_kernel(const std::string& name) {
    for (auto k : {Kernel::Auto, Kernel::Naive, Kernel::Tiled, Kernel::RowWarp})
        if (name == kernel_name(k)) return k;
    throw std::invalid_argument("CUDA kernel must be auto, naive, tiled or rowwarp");
}
void set_kernel(Kernel k) { selected = k; }
Kernel kernel() { return selected; }

#ifdef VS_CUDA_EMULATOR
class DeviceIndex {
public:
    std::vector<float> rows;
    std::size_t n, dim;
    std::mutex lock;
};

bool compiled() { return true; }
std::vector<CudaDevice> devices() {
    return {CudaDevice{0, "CPU emulator (not a GPU)", 0, 0, 0, 0, 0}};
}
std::shared_ptr<DeviceIndex> upload(const float* rows, std::size_t n, std::size_t dim, int device) {
    if (device != 0) throw std::invalid_argument("invalid CUDA device");
    auto index = std::make_shared<DeviceIndex>();
    index->rows.assign(rows, rows + n * dim);
    index->n = n;
    index->dim = dim;
    return index;
}
std::size_t device_bytes(const DeviceIndex& index) { return index.rows.size() * sizeof(float); }

void candidates(DeviceIndex& index, const float* queries, std::size_t count, std::size_t width,
                float* distances, std::uint32_t* ids, GpuTiming&) {
    std::lock_guard guard(index.lock);
    const auto d = index.dim;
    std::vector<std::pair<float, std::uint32_t>> scored(index.n);
    for (std::size_t q = 0; q < count; ++q) {
        const float* query = queries + q * d;
        for (std::size_t r = 0; r < index.n; ++r) {
            const float* row = index.rows.data() + r * d;
            float lanes[32] = {};
            for (std::size_t j = 0; j < d; ++j) {
                const float diff = query[j] - row[j];
                lanes[j % 32] = std::fma(diff, diff, lanes[j % 32]);
            }
            for (int stride = 16; stride > 0; stride /= 2)
                for (int lane = 0; lane < stride; ++lane) lanes[lane] += lanes[lane + stride];
            scored[r] = {lanes[0], static_cast<std::uint32_t>(r)};
        }
        std::partial_sort(scored.begin(), scored.begin() + width, scored.end());
        for (std::size_t j = 0; j < width; ++j) {
            distances[q * width + j] = scored[j].first;
            ids[q * width + j] = scored[j].second;
        }
    }
}
#else
class DeviceIndex {};

bool compiled() { return false; }
std::vector<CudaDevice> devices() { return {}; }
std::shared_ptr<DeviceIndex> upload(const float*, std::size_t, std::size_t, int) {
    throw std::runtime_error("this build does not include CUDA support");
}
std::size_t device_bytes(const DeviceIndex&) { return 0; }
void candidates(DeviceIndex&, const float*, std::size_t, std::size_t, float*, std::uint32_t*, GpuTiming&) {
    throw std::runtime_error("this build does not include CUDA support");
}
#endif
}
