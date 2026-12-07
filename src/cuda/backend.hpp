#pragma once
// Host-side interface to the CUDA candidate generator. This header has no CUDA
// dependency so the rest of the engine compiles without the toolkit. backend.cu
// implements it with CUDA. stub.cpp implements it without a GPU, either as
// "unavailable" or, with VS_CUDA_EMULATOR, as a CPU model of the device contract.

#include "gpu_types.hpp"

#include <string>

#include <cstdint>
#include <memory>
#include <vector>

namespace vs::cuda {
// Largest candidate list one query can request from the device.
inline constexpr std::size_t max_candidates = 1024;
// Largest k the CUDA backend accepts. Leaves room for at least k extra candidates.
inline constexpr std::size_t max_k = max_candidates / 2;

enum class Kernel { Auto, Naive, Tiled, RowWarp };
const char* kernel_name(Kernel);
Kernel parse_kernel(const std::string&);
void set_kernel(Kernel);   // Process-wide choice used by later searches.
Kernel kernel();

bool compiled();
std::vector<CudaDevice> devices();

// Device-resident copy of the row-major matrix plus reusable scratch buffers.
class DeviceIndex;
std::shared_ptr<DeviceIndex> upload(const float* rows, std::size_t n, std::size_t dim, int device);
std::size_t device_bytes(const DeviceIndex&);

// For each query, write the `width` smallest (float32 distance, row ID) pairs in
// ascending order. Distances are computed in float32 as the sum of squared
// coordinate differences. Concurrent calls on one DeviceIndex are serialized.
void candidates(DeviceIndex&, const float* queries, std::size_t count, std::size_t width,
                float* distances, std::uint32_t* ids, GpuTiming& timing);
}
