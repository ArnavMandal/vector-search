#pragma once
// Plain data shared with the CUDA translation unit, which compiles as C++17.

#include <cstddef>
#include <string>

namespace vs {
struct CudaDevice {
    int ordinal;
    std::string name;
    int compute_major, compute_minor, multiprocessors;
    std::size_t global_memory_bytes;
    double memory_bandwidth_gbs;  // Theoretical peak from clock and bus width.
};
// Per-call breakdown for a CUDA search. Device times come from CUDA events on
// the search stream. Host times come from a steady clock.
struct GpuTiming {
    double stage_ms = 0;     // Host copy of queries into pinned memory.
    double upload_ms = 0;    // Host-to-device query transfer.
    double distance_ms = 0;  // Distance kernels.
    double select_ms = 0;    // Top-candidate selection kernels.
    double download_ms = 0;  // Device-to-host candidate transfer.
    double rerank_ms = 0;    // Double-precision rescoring and certificate checks.
    double total_ms = 0;     // Wall time for the whole search call.
    std::size_t candidates = 0;  // Candidates per query returned by the GPU.
    std::size_t fallbacks = 0;   // Queries rescanned on the CPU.
};
}
