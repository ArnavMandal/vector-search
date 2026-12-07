// Host-device transfer bandwidth (pageable vs pinned) and empty-kernel launch
// latency. Prints one JSON object per measurement. Timing uses CUDA events.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                                 \
    do {                                                                            \
        cudaError_t e = (call);                                                     \
        if (e != cudaSuccess) {                                                     \
            std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e));         \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

__global__ void empty_kernel() {}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p, 0));
    std::printf("{\"device\": \"%s\", \"compute_capability\": \"%d.%d\"}\n", p.name, p.major, p.minor);
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    // Launch overhead: the floor under any single-query GPU latency.
    empty_kernel<<<1, 32>>>();
    CHECK(cudaDeviceSynchronize());
    std::vector<float> launches;
    for (int i = 0; i < 200; ++i) {
        CHECK(cudaEventRecord(start));
        empty_kernel<<<1, 32>>>();
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        launches.push_back(ms);
    }
    std::printf("{\"measure\": \"empty_kernel_launch\", \"median_us\": %.3f}\n", 1e3 * median(launches));

    for (size_t mib : {1, 16, 256, 1024}) {
        const size_t bytes = mib << 20;
        void* device;
        if (cudaMalloc(&device, bytes) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        void* pageable = std::malloc(bytes);
        void* pinned;
        CHECK(cudaMallocHost(&pinned, bytes));
        std::memset(pageable, 1, bytes);
        std::memset(pinned, 1, bytes);
        struct Case { const char* name; void* dst; const void* src; cudaMemcpyKind kind; };
        const Case cases[] = {
            {"h2d_pageable", device, pageable, cudaMemcpyHostToDevice},
            {"h2d_pinned", device, pinned, cudaMemcpyHostToDevice},
            {"d2h_pageable", pageable, device, cudaMemcpyDeviceToHost},
            {"d2h_pinned", pinned, device, cudaMemcpyDeviceToHost},
        };
        for (const auto& c : cases) {
            std::vector<float> times;
            for (int rep = 0; rep < 6; ++rep) {
                CHECK(cudaEventRecord(start));
                CHECK(cudaMemcpy(c.dst, c.src, bytes, c.kind));
                CHECK(cudaEventRecord(stop));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                if (rep) times.push_back(ms);  // Drop the first transfer.
            }
            const float ms = median(times);
            std::printf("{\"measure\": \"%s\", \"mib\": %zu, \"median_ms\": %.4f, \"gb_per_s\": %.2f}\n", c.name, mib,
                        ms, bytes / (ms * 1e-3) / 1e9);
        }
        CHECK(cudaFree(device));
        CHECK(cudaFreeHost(pinned));
        std::free(pageable);
    }
}
