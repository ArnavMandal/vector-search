// CUDA candidate generation for exact search. See LEARNING.md for the design.
//
// Pipeline for each sub-batch of at most 1,024 queries:
//   1. Copy queries into pinned host memory and transfer them asynchronously.
//   2. For each chunk of rows, a distance kernel writes a float32 matrix
//      [queries x chunk rows] into device memory.
//   3. select_chunk: one block per (query, slice of the chunk) keeps its best
//      `keep` (distance, row ID) keys.
//   4. merge: one block per query merges the slice lists with the running list
//      from earlier chunks.
//   5. Copy only the final `keep` keys per query back to the host.
//
// The indexed rows stay resident in device memory between searches.

#include "backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace vs::cuda {
namespace {
using Key = unsigned long long;
constexpr Key invalid_key = ~0ull;
constexpr int block_threads = 256;
constexpr std::size_t max_query_batch = 1024;
constexpr std::size_t distance_buffer_floats = std::size_t{64} << 20;  // 256 MiB
constexpr std::size_t min_slice_rows = 2048;
constexpr std::size_t shared_query_bytes = 48 * 1024;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(status));
}
#define VS_CUDA(call) check((call), #call)

std::atomic<Kernel> selected{Kernel::Auto};

// Nonnegative IEEE floats order like their bit patterns, so a 64-bit key of
// (distance bits, row ID) sorts by distance and breaks ties by the smaller ID.
__device__ __forceinline__ Key make_key(float distance, std::uint64_t id) {
    return (static_cast<Key>(__float_as_uint(distance)) << 32) | id;
}

// ---------------------------------------------------------------------------
// Distance kernels. Each writes out[q * stride + r] for rows [base, base + rows).
// All three compute sum((q_j - x_j)^2) with float32 fused multiply-adds.

// Baseline: one thread per (query, row). Neighboring threads read rows that are
// `dim` floats apart, so a warp's loads are not coalesced.
__global__ void distance_naive(const float* __restrict__ data, const float* __restrict__ queries,
                               float* __restrict__ out, std::size_t base, std::size_t rows,
                               std::size_t stride, int dim) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const int q = blockIdx.y;
    if (r >= rows) return;
    const float* x = data + (base + r) * dim;
    const float* y = queries + static_cast<std::size_t>(q) * dim;
    float acc = 0;
    for (int j = 0; j < dim; ++j) {
        const float diff = y[j] - x[j];
        acc = fmaf(diff, diff, acc);
    }
    out[q * stride + r] = acc;
}

// Small batches: one warp per row. Lane l reads coordinates l, l + 32, ... so a
// warp reads 128 contiguous bytes per step. Up to QB queries sit in shared
// memory and reuse each row load. A butterfly shuffle sums the 32 lane partials.
template<int QB>
__global__ void distance_rowwarp(const float* __restrict__ data, const float* __restrict__ queries,
                                 float* __restrict__ out, std::size_t base, std::size_t rows,
                                 std::size_t stride, int dim, int nq) {
    extern __shared__ float shared_queries[];
    for (int i = threadIdx.x; i < nq * dim; i += blockDim.x) shared_queries[i] = queries[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const std::size_t warps = gridDim.x * static_cast<std::size_t>(blockDim.x) / 32;
    for (std::size_t r = (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) / 32;
         r < rows; r += warps) {
        const float* x = data + (base + r) * dim;
        float acc[QB];
#pragma unroll
        for (int q = 0; q < QB; ++q) acc[q] = 0;
        for (int j = lane; j < dim; j += 32) {
            const float xv = x[j];
#pragma unroll
            for (int q = 0; q < QB; ++q) {
                if (q < nq) {
                    const float diff = shared_queries[q * dim + j] - xv;
                    acc[q] = fmaf(diff, diff, acc[q]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < QB; ++q) {
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
                acc[q] += __shfl_xor_sync(0xffffffffu, acc[q], offset);
        }
        // After the butterfly every lane holds every total. Lane q writes query q.
#pragma unroll
        for (int q = 0; q < QB; ++q)
            if (q < nq && lane == q) out[q * stride + r] = acc[q];
    }
}

// Large batches: a 256-thread block computes a 64-query by 64-row tile, staging
// 16 coordinates at a time in shared memory. Each thread owns a 4 x 4 register
// tile, so every shared-memory value it reads feeds four fused multiply-adds.
// Global loads map 16 consecutive threads to 16 consecutive floats of one row.
constexpr int tile_q = 64, tile_r = 64, tile_d = 16;
__global__ void __launch_bounds__(block_threads)
distance_tiled(const float* __restrict__ data, const float* __restrict__ queries,
               float* __restrict__ out, std::size_t base, std::size_t rows,
               std::size_t stride, int dim, int nq) {
    __shared__ float sq[tile_d][tile_q + 1];
    __shared__ float sx[tile_d][tile_r + 1];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const std::size_t r0 = blockIdx.x * static_cast<std::size_t>(tile_r);
    const int q0 = blockIdx.y * tile_q;
    float acc[4][4] = {};
    for (int d0 = 0; d0 < dim; d0 += tile_d) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + block_threads * i, item = e / tile_d, dd = e % tile_d;
            const int gd = d0 + dd;
            const std::size_t gr = r0 + item;
            const int gq = q0 + item;
            // Zero padding contributes (0 - 0)^2 = 0 exactly.
            sx[dd][item] = gr < rows && gd < dim ? data[(base + gr) * dim + gd] : 0.0f;
            sq[dd][item] = gq < nq && gd < dim ? queries[static_cast<std::size_t>(gq) * dim + gd] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int dd = 0; dd < tile_d; ++dd) {
            float qv[4], xv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[i] = sq[dd][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = sx[dd][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float diff = qv[i] - xv[j];
                    acc[i][j] = fmaf(diff, diff, acc[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = q0 + ty + 16 * i;
            const std::size_t r = r0 + tx + 16 * j;
            if (q < nq && r < rows) out[q * stride + r] = acc[i][j];
        }
}

// ---------------------------------------------------------------------------
// Block-wide top-k selection.
//
// Shared memory holds 2 * CAP keys: [0, CAP) the best keys so far and
// [CAP, 2 * CAP) an append buffer. Threads append keys below the current
// threshold with an atomic counter. When the buffer could overflow in the next
// round, the block bitonic-sorts all 2 * CAP keys, which moves the best CAP to
// the front, and tightens the threshold to the keep-th best key. Keys are
// unique (they embed the row ID), so the result does not depend on the order
// in which atomics land.

template<int L>
__device__ void bitonic_sort(Key* a) {
    for (int k = 2; k <= L; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < L; i += blockDim.x) {
                const int partner = i ^ j;
                if (partner > i) {
                    const bool ascending = (i & k) == 0;
                    const Key x = a[i], y = a[partner];
                    if ((x > y) == ascending) {
                        a[i] = y;
                        a[partner] = x;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template<int CAP>
__device__ void flush(Key* keys, int* count, int keep, Key& threshold) {
    const int used = *count;
    for (int i = used + threadIdx.x; i < CAP; i += blockDim.x) keys[CAP + i] = invalid_key;
    __syncthreads();
    bitonic_sort<2 * CAP>(keys);
    threshold = keys[keep - 1];
    __syncthreads();
    if (threadIdx.x == 0) *count = 0;
    __syncthreads();
}

template<int CAP, class Source>
__device__ void block_select(Key* keys, int* count, std::size_t length, int keep, Source source) {
    for (int i = threadIdx.x; i < 2 * CAP; i += blockDim.x) keys[i] = invalid_key;
    if (threadIdx.x == 0) *count = 0;
    __syncthreads();
    Key threshold = invalid_key;
    for (std::size_t start = 0; start < length; start += blockDim.x) {
        const int used = *count;
        __syncthreads();
        if (used > CAP - static_cast<int>(blockDim.x)) flush<CAP>(keys, count, keep, threshold);
        const std::size_t i = start + threadIdx.x;
        if (i < length) {
            const Key key = source(i);
            if (key < threshold) keys[CAP + atomicAdd(count, 1)] = key;
        }
        __syncthreads();
    }
    flush<CAP>(keys, count, keep, threshold);
}

// Grid (slices, queries). Slice s of query q writes candidates slot s + 1.
template<int CAP>
__global__ void __launch_bounds__(block_threads)
select_chunk(const float* __restrict__ distances, std::size_t base, std::size_t rows,
             std::size_t stride, int slices, int keep, Key* __restrict__ candidates) {
    __shared__ Key keys[2 * CAP];
    __shared__ int count;
    const int s = blockIdx.x, q = blockIdx.y;
    const std::size_t begin = rows * s / slices, end = rows * (s + 1) / slices;
    const float* row = distances + q * stride;
    block_select<CAP>(keys, &count, end - begin, keep,
                      [&](std::size_t i) { return make_key(row[begin + i], base + begin + i); });
    Key* out = candidates + (static_cast<std::size_t>(q) * (slices + 1) + s + 1) * keep;
    for (int i = threadIdx.x; i < keep; i += blockDim.x) out[i] = keys[i];
}

// One block per query merges slots [0, slices] into slot 0, the running list.
template<int CAP>
__global__ void __launch_bounds__(block_threads)
merge_slices(int slices, int keep, Key* __restrict__ candidates) {
    __shared__ Key keys[2 * CAP];
    __shared__ int count;
    Key* lists = candidates + static_cast<std::size_t>(blockIdx.x) * (slices + 1) * keep;
    block_select<CAP>(keys, &count, static_cast<std::size_t>(slices + 1) * keep, keep,
                      [&](std::size_t i) { return lists[i]; });
    for (int i = threadIdx.x; i < keep; i += blockDim.x) lists[i] = keys[i];
}

template<int CAP>
void launch_selection(const float* distances, std::size_t base, std::size_t rows, std::size_t stride,
                      int slices, int keep, int nq, Key* candidates, cudaStream_t stream) {
    select_chunk<CAP><<<dim3(slices, nq), block_threads, 0, stream>>>(
        distances, base, rows, stride, slices, keep, candidates);
    merge_slices<CAP><<<nq, block_threads, 0, stream>>>(slices, keep, candidates);
}

// cudaSetDevice changes the calling thread's current device. Restore it on exit.
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        if (cudaGetDevice(&previous_) != cudaSuccess) previous_ = -1;
        VS_CUDA(cudaSetDevice(device));
    }
    ~DeviceScope() {
        if (previous_ >= 0) cudaSetDevice(previous_);
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int previous_ = -1;
};

double host_ms(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}

template<class T>
void ensure_device(T*& buffer, std::size_t& capacity, std::size_t count) {
    if (capacity >= count) return;
    if (buffer) VS_CUDA(cudaFree(buffer));
    buffer = nullptr;
    capacity = 0;
    VS_CUDA(cudaMalloc(&buffer, count * sizeof(T)));
    capacity = count;
}

template<class T>
void ensure_pinned(T*& buffer, std::size_t& capacity, std::size_t count) {
    if (capacity >= count) return;
    if (buffer) VS_CUDA(cudaFreeHost(buffer));
    buffer = nullptr;
    capacity = 0;
    VS_CUDA(cudaMallocHost(&buffer, count * sizeof(T)));
    capacity = count;
}
}  // namespace

class DeviceIndex {
public:
    int device = 0, multiprocessors = 1;
    std::size_t n = 0, dim = 0;
    float* rows = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<cudaEvent_t> events;
    float* queries = nullptr;
    std::size_t queries_capacity = 0;
    float* distances = nullptr;
    std::size_t distances_capacity = 0;
    Key* candidates = nullptr;
    std::size_t candidates_capacity = 0;
    float* pinned_queries = nullptr;
    std::size_t pinned_queries_capacity = 0;
    Key* pinned_keys = nullptr;
    std::size_t pinned_keys_capacity = 0;
    std::mutex lock;

    DeviceIndex() = default;
    DeviceIndex(const DeviceIndex&) = delete;
    DeviceIndex& operator=(const DeviceIndex&) = delete;
    ~DeviceIndex() {
        // Destructors cannot throw; ignore errors during teardown.
        cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        for (auto e : events) cudaEventDestroy(e);
        cudaFree(rows);
        cudaFree(queries);
        cudaFree(distances);
        cudaFree(candidates);
        cudaFreeHost(pinned_queries);
        cudaFreeHost(pinned_keys);
        if (stream) cudaStreamDestroy(stream);
    }

    cudaEvent_t event(std::size_t i) {
        while (events.size() <= i) {
            cudaEvent_t e;
            VS_CUDA(cudaEventCreate(&e));
            events.push_back(e);
        }
        return events[i];
    }

    std::size_t scratch_bytes() const {
        return queries_capacity * sizeof(float) + distances_capacity * sizeof(float) +
               candidates_capacity * sizeof(Key);
    }
};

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

bool compiled() { return true; }

std::vector<CudaDevice> devices() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();  // Clear the sticky error from a missing driver.
        return {};
    }
    std::vector<CudaDevice> found;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        int clock_khz = 0, bus_bits = 0;
        double bandwidth = 0;
        if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, i) == cudaSuccess &&
            cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, i) == cudaSuccess)
            bandwidth = 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;  // Double data rate.
        cudaGetLastError();
        found.push_back({i, p.name, p.major, p.minor, p.multiProcessorCount, p.totalGlobalMem, bandwidth});
    }
    return found;
}

std::shared_ptr<DeviceIndex> upload(const float* rows, std::size_t n, std::size_t dim, int device) {
    int count = 0;
    VS_CUDA(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) throw std::invalid_argument("invalid CUDA device ordinal");
    // Kernels index coordinates with int, plus up to one tile of padding.
    if (dim > static_cast<std::size_t>(std::numeric_limits<int>::max() - 64))
        throw std::length_error("dimension too large for CUDA");
    DeviceScope scope(device);
    auto index = std::make_shared<DeviceIndex>();
    index->device = device;
    index->n = n;
    index->dim = dim;
    VS_CUDA(cudaDeviceGetAttribute(&index->multiprocessors, cudaDevAttrMultiProcessorCount, device));
    VS_CUDA(cudaStreamCreateWithFlags(&index->stream, cudaStreamNonBlocking));
    const std::size_t total = n * dim;
    VS_CUDA(cudaMalloc(&index->rows, total * sizeof(float)));

    // Stage through two pinned buffers so the CPU copy of one chunk overlaps
    // the DMA transfer of the other. Pageable memory would make the driver
    // bounce every byte through its own staging buffer synchronously.
    constexpr std::size_t chunk = std::size_t{8} << 20;  // floats (32 MiB)
    float* staging[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    try {
        for (int b = 0; b < 2; ++b) {
            VS_CUDA(cudaMallocHost(&staging[b], std::min(chunk, total) * sizeof(float)));
            VS_CUDA(cudaEventCreate(&done[b]));
        }
        for (std::size_t offset = 0, i = 0; offset < total; offset += chunk, ++i) {
            const auto b = i % 2;
            const auto length = std::min(chunk, total - offset);
            VS_CUDA(cudaEventSynchronize(done[b]));
            std::memcpy(staging[b], rows + offset, length * sizeof(float));
            VS_CUDA(cudaMemcpyAsync(index->rows + offset, staging[b], length * sizeof(float),
                                    cudaMemcpyHostToDevice, index->stream));
            VS_CUDA(cudaEventRecord(done[b], index->stream));
        }
        VS_CUDA(cudaStreamSynchronize(index->stream));
    } catch (...) {
        for (int b = 0; b < 2; ++b) {
            cudaFreeHost(staging[b]);
            if (done[b]) cudaEventDestroy(done[b]);
        }
        throw;
    }
    for (int b = 0; b < 2; ++b) {
        cudaFreeHost(staging[b]);
        cudaEventDestroy(done[b]);
    }
    return index;
}

std::size_t device_bytes(const DeviceIndex& index) {
    return index.n * index.dim * sizeof(float) + index.scratch_bytes();
}

namespace {
void run_candidates(DeviceIndex&, const float*, std::size_t, std::size_t, float*, std::uint32_t*, GpuTiming&);
}

void candidates(DeviceIndex& index, const float* queries, std::size_t count, std::size_t width,
                float* distances, std::uint32_t* ids, GpuTiming& timing) {
    if (!width || width > max_candidates || width > index.n)
        throw std::invalid_argument("invalid CUDA candidate count");
    std::lock_guard guard(index.lock);
    DeviceScope scope(index.device);
    try {
        run_candidates(index, queries, count, width, distances, ids, timing);
    } catch (...) {
        // Drain queued work so the next call cannot overwrite pinned buffers
        // that an earlier asynchronous copy is still reading.
        cudaStreamSynchronize(index.stream);
        cudaGetLastError();
        throw;
    }
}

namespace {
void run_candidates(DeviceIndex& index, const float* queries, std::size_t count, std::size_t width,
                    float* distances, std::uint32_t* ids, GpuTiming& timing) {
    const std::size_t dim = index.dim;
    const int keep = static_cast<int>(width);
    // The append buffer must hold at least two rounds of 256 keys between sorts.
    const int cap = keep <= 512 ? 512 : 1024;
    const auto stream = index.stream;
    const Kernel requested = selected.load();

    for (std::size_t q0 = 0; q0 < count; q0 += max_query_batch) {
        const int nq = static_cast<int>(std::min(max_query_batch, count - q0));
        // Rows per chunk keep the distance matrix within its buffer.
        const std::size_t chunk_rows = std::min(
            index.n, std::max<std::size_t>(tile_r, distance_buffer_floats / nq / tile_r * tile_r));
        // Enough selection blocks to occupy every multiprocessor several times.
        // The single merge block reads (slices + 1) * keep keys, so slices also
        // stay small enough that merging costs well under a quarter of the chunk.
        const int slices = static_cast<int>(std::clamp<std::size_t>(
            (4 * static_cast<std::size_t>(index.multiprocessors) + nq - 1) / nq, 1,
            std::max<std::size_t>(1, std::min(chunk_rows / min_slice_rows, chunk_rows / (4 * width)))));
        const std::size_t candidate_keys = static_cast<std::size_t>(nq) * (slices + 1) * keep;
        ensure_device(index.queries, index.queries_capacity, nq * dim);
        ensure_device(index.distances, index.distances_capacity, static_cast<std::size_t>(nq) * chunk_rows);
        ensure_device(index.candidates, index.candidates_capacity, candidate_keys);
        ensure_pinned(index.pinned_queries, index.pinned_queries_capacity, nq * dim);
        ensure_pinned(index.pinned_keys, index.pinned_keys_capacity, static_cast<std::size_t>(nq) * keep);

        // Choose a distance kernel for this sub-batch.
        int query_block = 16;
        while (query_block > 1 && query_block * dim * sizeof(float) > shared_query_bytes) query_block /= 2;
        const bool rowwarp_fits = dim * sizeof(float) <= shared_query_bytes;
        Kernel kernel = requested;
        if (kernel == Kernel::Auto) kernel = nq < 16 && rowwarp_fits ? Kernel::RowWarp : Kernel::Tiled;
        if (kernel == Kernel::RowWarp && !rowwarp_fits) kernel = Kernel::Naive;

        auto staged = std::chrono::steady_clock::now();
        std::memcpy(index.pinned_queries, queries + q0 * dim, nq * dim * sizeof(float));
        timing.stage_ms += host_ms(staged);

        std::size_t e = 0;
        const auto upload_begin = index.event(e++), upload_end = index.event(e++);
        VS_CUDA(cudaMemsetAsync(index.candidates, 0xff, candidate_keys * sizeof(Key), stream));
        VS_CUDA(cudaEventRecord(upload_begin, stream));
        VS_CUDA(cudaMemcpyAsync(index.queries, index.pinned_queries, nq * dim * sizeof(float),
                                cudaMemcpyHostToDevice, stream));
        VS_CUDA(cudaEventRecord(upload_end, stream));

        std::vector<std::size_t> marks;  // Event triples: distance start, select start, select end.
        for (std::size_t base = 0; base < index.n; base += chunk_rows) {
            const std::size_t rows = std::min(chunk_rows, index.n - base);
            const std::size_t stride = rows;
            marks.push_back(e);
            VS_CUDA(cudaEventRecord(index.event(e++), stream));
            if (kernel == Kernel::Naive) {
                const dim3 grid(static_cast<unsigned>((rows + block_threads - 1) / block_threads), nq);
                distance_naive<<<grid, block_threads, 0, stream>>>(
                    index.rows, index.queries, index.distances, base, rows, stride, static_cast<int>(dim));
            } else if (kernel == Kernel::Tiled) {
                const dim3 grid(static_cast<unsigned>((rows + tile_r - 1) / tile_r), (nq + tile_q - 1) / tile_q);
                distance_tiled<<<grid, block_threads, 0, stream>>>(
                    index.rows, index.queries, index.distances, base, rows, stride, static_cast<int>(dim), nq);
            } else {
                const std::size_t warps_per_block = block_threads / 32;
                const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(
                    (rows + warps_per_block - 1) / warps_per_block, 8 * static_cast<std::size_t>(index.multiprocessors)));
                for (int g = 0; g < nq; g += query_block) {
                    const int group = std::min(query_block, nq - g);
                    const float* group_queries = index.queries + static_cast<std::size_t>(g) * dim;
                    float* group_out = index.distances + static_cast<std::size_t>(g) * stride;
                    const std::size_t shared = static_cast<std::size_t>(group) * dim * sizeof(float);
                    const int idim = static_cast<int>(dim);
#define VS_ROWWARP(QB) distance_rowwarp<QB><<<blocks, block_threads, shared, stream>>>( \
                        index.rows, group_queries, group_out, base, rows, stride, idim, group)
                    if (group > 8) VS_ROWWARP(16);
                    else if (group > 4) VS_ROWWARP(8);
                    else if (group > 2) VS_ROWWARP(4);
                    else if (group > 1) VS_ROWWARP(2);
                    else VS_ROWWARP(1);
#undef VS_ROWWARP
                }
            }
            VS_CUDA(cudaGetLastError());
            VS_CUDA(cudaEventRecord(index.event(e++), stream));
            // Every chunk uses the same number of slices, so the slot layout is
            // fixed. A slice shorter than `keep` pads its list with invalid keys.
            if (cap == 512)
                launch_selection<512>(index.distances, base, rows, stride, slices, keep, nq, index.candidates, stream);
            else
                launch_selection<1024>(index.distances, base, rows, stride, slices, keep, nq, index.candidates, stream);
            VS_CUDA(cudaGetLastError());
            VS_CUDA(cudaEventRecord(index.event(e++), stream));
        }

        const auto download_begin = index.event(e++), download_end = index.event(e++);
        VS_CUDA(cudaEventRecord(download_begin, stream));
        VS_CUDA(cudaMemcpy2DAsync(index.pinned_keys, keep * sizeof(Key), index.candidates,
                                  (slices + 1) * keep * sizeof(Key), keep * sizeof(Key), nq,
                                  cudaMemcpyDeviceToHost, stream));
        VS_CUDA(cudaEventRecord(download_end, stream));
        VS_CUDA(cudaStreamSynchronize(stream));

        float ms = 0;
        VS_CUDA(cudaEventElapsedTime(&ms, upload_begin, upload_end));
        timing.upload_ms += ms;
        for (auto m : marks) {
            VS_CUDA(cudaEventElapsedTime(&ms, index.events[m], index.events[m + 1]));
            timing.distance_ms += ms;
            VS_CUDA(cudaEventElapsedTime(&ms, index.events[m + 1], index.events[m + 2]));
            timing.select_ms += ms;
        }
        VS_CUDA(cudaEventElapsedTime(&ms, download_begin, download_end));
        timing.download_ms += ms;

        for (std::size_t i = 0; i < static_cast<std::size_t>(nq) * keep; ++i) {
            const Key key = index.pinned_keys[i];
            const std::uint32_t bits = static_cast<std::uint32_t>(key >> 32);
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            distances[q0 * width + i] = value;
            ids[q0 * width + i] = static_cast<std::uint32_t>(key);
        }
    }
}
}  // namespace
}  // namespace vs::cuda
