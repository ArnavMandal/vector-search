// CUDA exact search must return exactly what the CPU SIMD scan returns.
// Without a usable device, only the API error paths and the certificate run.

#include "cuda/backend.hpp"
#include "internal.hpp"
#include "vector_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
int checks = 0;
void require(bool ok, const std::string& what) {
    ++checks;
    if (!ok) throw std::runtime_error("CUDA test failed: " + what);
}
template<class E, class F>
void expect_throw(F f, const std::string& what) {
    try {
        f();
    } catch (const E&) {
        ++checks;
        return;
    }
    throw std::runtime_error("expected an exception: " + what);
}

std::vector<float> random_matrix(std::size_t rows, std::size_t dim, std::mt19937& rng, bool integers = false) {
    std::normal_distribution<float> normal(0, 1);
    std::uniform_int_distribution<int> grid(-2, 2);
    std::vector<float> m(rows * dim);
    for (auto& x : m) x = integers ? static_cast<float>(grid(rng)) : normal(rng);
    return m;
}

std::string label(std::size_t n, std::size_t d, std::size_t q, std::size_t k) {
    return "n=" + std::to_string(n) + " d=" + std::to_string(d) + " q=" + std::to_string(q) + " k=" + std::to_string(k);
}

// Compare CUDA with the CPU on one configuration and return the fallback count.
std::size_t compare(const vs::Index& index, const std::vector<float>& queries, std::size_t k, std::size_t threads = 1) {
    vs::GpuTiming timing;
    const auto cpu = index.search(queries, k, 0, 1, 0, vs::Backend::Simd);
    const auto gpu = index.search(queries, k, 0, threads, 0, vs::Backend::Cuda, &timing);
    const auto q = queries.size() / index.dimension();
    require(gpu == cpu, label(index.size(), index.dimension(), q, k) + " kernel=" +
                            vs::cuda::kernel_name(vs::cuda::kernel()));
    require(timing.candidates == vs::candidate_width(index.size(), std::min(k, index.size())), "candidate count");
    require(timing.fallbacks <= q, "fallback count");
    return timing.fallbacks;
}

void test_certificate() {
    // A clear gap certifies. A gap inside the rounding bound does not.
    require(vs::certified(2.0f, 1.0, 128), "clear gap certifies");
    require(!vs::certified(1.0f, 1.0, 128), "tie does not certify");
    require(!vs::certified(1.0f, 0.99999, 768), "gap below float32 error does not certify");
    require(!vs::certified(std::numeric_limits<float>::infinity(), 1.0, 4), "overflow does not certify");
    require(!vs::certified(std::numeric_limits<float>::max(), 1.0, 4), "near-overflow does not certify");
    require(!vs::certified(2.0f, 1.0, std::size_t{1} << 23), "huge dimension does not certify");
    require(vs::candidate_width(5, 10) == 5 && vs::candidate_width(1000, 10) == 42 &&
            vs::candidate_width(10000, 100) == 200, "candidate width");
}

void test_without_device() {
    vs::Index index({0, 1, 2, 3}, 2);
    expect_throw<std::invalid_argument>([&] { index.search(std::vector<float>{0, 0}, 1, 0, 1, 0, vs::Backend::Cuda); },
                                        "CUDA search before to_gpu");
    require(index.resolve_backend(vs::Backend::Auto, 1, 1, 0, 0) == vs::Backend::Simd, "auto without GPU");
    if (!vs::cuda_compiled())
        expect_throw<std::runtime_error>([&] { index.to_gpu(); }, "to_gpu without CUDA");
}

void test_device() {
    std::mt19937 rng(2024);
    for (const auto& device : vs::cuda_devices())
        std::cout << "  device " << device.ordinal << ": " << device.name << " (sm_" << device.compute_major
                  << device.compute_minor << ", " << device.multiprocessors << " SMs, "
                  << device.global_memory_bytes / (1 << 20) << " MiB)\n";

    // Dimensions straddle warp (32) and tile (16, 64) boundaries.
    // The CPU emulator has a single code path, so it runs the sweep once.
    const bool emulated = vs::cuda_devices()[0].name.find("emulator") != std::string::npos;
    std::vector<vs::cuda::Kernel> kernels{vs::cuda::Kernel::Auto};
    if (!emulated)
        kernels.insert(kernels.end(), {vs::cuda::Kernel::Naive, vs::cuda::Kernel::RowWarp, vs::cuda::Kernel::Tiled});
    // VS_GPU_TEST_QUICK shrinks the sweep for compute-sanitizer, which slows kernels 10-100x.
    const bool quick = std::getenv("VS_GPU_TEST_QUICK") != nullptr;
    const std::vector<std::size_t> dims = quick ? std::vector<std::size_t>{1, 33, 129}
                                                : std::vector<std::size_t>{1, 3, 15, 16, 17, 31, 32, 33, 127, 128, 129, 384, 768};
    const std::vector<std::size_t> sizes = quick ? std::vector<std::size_t>{2, 65, 1000}
                                                 : std::vector<std::size_t>{1, 2, 63, 65, 1000, 4099};
    const std::vector<std::size_t> batches = quick ? std::vector<std::size_t>{1, 17} : std::vector<std::size_t>{1, 3, 16, 65};
    const std::vector<std::size_t> ks = quick ? std::vector<std::size_t>{10} : std::vector<std::size_t>{1, 10, 100};
    for (auto kernel : kernels) {
        vs::cuda::set_kernel(kernel);
        for (std::size_t d : dims) {
            for (std::size_t n : sizes) {
                auto rows = random_matrix(n, d, rng);
                vs::Index index(rows, d);
                index.to_gpu();
                for (std::size_t q : batches) {
                    const auto queries = random_matrix(q, d, rng);
                    for (std::size_t k : ks) compare(index, queries, k);
                }
            }
        }
    }
    vs::cuda::set_kernel(vs::cuda::Kernel::Auto);

    // Many rows and queries: several row chunks and two query sub-batches.
    if (!quick) {
        const std::size_t n = 70001, d = 4, q = 1030;
        auto rows = random_matrix(n, d, rng);
        vs::Index index(rows, d);
        index.to_gpu();
        compare(index, random_matrix(q, d, rng), 10, 4);
    }

    // Integer coordinates create many exact ties between distinct rows.
    for (std::size_t d : {2, 5, 33}) {
        vs::Index index(random_matrix(3000, d, rng, true), d);
        index.to_gpu();
        compare(index, random_matrix(40, d, rng, true), 25);
    }

    // Every row identical: the answer is rows 0..k-1, which needs the CPU fallback.
    {
        std::vector<float> rows(500 * 8, 1.5f);
        vs::Index index(rows, 8);
        index.to_gpu();
        const auto fallbacks = compare(index, std::vector<float>(8 * 3, 0.25f), 10);
        require(fallbacks == 3, "identical rows fall back");
        const auto hits = index.search(std::vector<float>(8, 0.25f), 10, 0, 1, 0, vs::Backend::Cuda);
        for (std::size_t i = 0; i < hits.size(); ++i) require(hits[i].id == i, "tie order by row ID");
    }

    // Duplicated rows in otherwise random data.
    {
        auto rows = random_matrix(600, 16, rng);
        for (std::size_t r = 300; r < 600; ++r)
            std::copy_n(rows.begin() + (r - 300) * 16, 16, rows.begin() + r * 16);
        vs::Index index(rows, 16);
        index.to_gpu();
        compare(index, std::vector<float>(rows.begin(), rows.begin() + 16 * 20), 10);
    }

    // k larger than the corpus returns every row.
    {
        vs::Index index(random_matrix(20, 6, rng), 6);
        index.to_gpu();
        compare(index, random_matrix(4, 6, rng), 50);
        require(index.search(random_matrix(1, 6, rng), 50, 0, 1, 0, vs::Backend::Cuda).size() == 20, "k > n size");
    }

    // Float32 extremes overflow on the device and must fall back.
    {
        const float big = std::numeric_limits<float>::max();
        auto rows = random_matrix(100, 1, rng);
        for (auto& x : rows) x *= 1e30f;
        rows[0] = big, rows[1] = -big, rows[2] = 0, rows[3] = big / 2;
        vs::Index index(rows, 1);
        index.to_gpu();
        compare(index, std::vector<float>{big, -big, 0}, 4);
    }

    // Subnormal coordinates exercise gradual underflow in the squares.
    {
        std::vector<float> rows(200 * 3);
        std::uniform_real_distribution<float> tiny(-1e-38f, 1e-38f);
        for (auto& x : rows) x = tiny(rng);
        vs::Index index(rows, 3);
        index.to_gpu();
        compare(index, std::vector<float>(rows.begin(), rows.begin() + 30), 10);
    }

    // Limits and invalid requests.
    {
        vs::Index index(random_matrix(2000, 8, rng), 8, true, vs::HnswConfig{8, 32});
        index.to_gpu();
        const auto q = random_matrix(2, 8, rng);
        compare(index, q, 512);
        expect_throw<std::invalid_argument>([&] { index.search(q, 513, 0, 1, 0, vs::Backend::Cuda); }, "k > 512");
        expect_throw<std::invalid_argument>([&] { index.search(q, 10, 100, 1, 0, vs::Backend::Cuda); }, "tree + CUDA");
        expect_throw<std::invalid_argument>([&] { index.search(q, 10, 0, 1, 32, vs::Backend::Cuda); }, "HNSW + CUDA");
        expect_throw<std::invalid_argument>([&] { vs::Index(q, 8).to_gpu(4096); }, "invalid device");

        const auto saved = vs::cuda_auto_threshold();
        vs::set_cuda_auto_threshold(0);
        require(index.resolve_backend(vs::Backend::Auto, 2, 10, 0, 0) == vs::Backend::Cuda, "auto picks CUDA");
        require(index.resolve_backend(vs::Backend::Auto, 2, 10, 0, 32) == vs::Backend::Simd, "auto keeps HNSW on CPU");
        require(index.resolve_backend(vs::Backend::Auto, 2, 600, 0, 0) == vs::Backend::Simd, "auto respects k limit");
        vs::set_cuda_auto_threshold(std::numeric_limits<std::size_t>::max());
        require(index.resolve_backend(vs::Backend::Auto, 2, 10, 0, 0) == vs::Backend::Simd, "auto threshold");
        vs::set_cuda_auto_threshold(saved);

        // Concurrent callers share one device index; calls are serialized.
        const auto expected = index.search(q, 10, 0, 1, 0, vs::Backend::Simd);
        std::vector<std::thread> callers;
        std::vector<int> ok(4, 0);
        for (int t = 0; t < 4; ++t)
            callers.emplace_back([&, t] { ok[t] = index.search(q, 10, 0, 2, 0, vs::Backend::Cuda) == expected; });
        for (auto& c : callers) c.join();
        for (int v : ok) require(v == 1, "concurrent CUDA searches");

        require(index.gpu_bytes() >= 2000 * 8 * sizeof(float), "device bytes");
        index.release_gpu();
        require(!index.on_gpu(), "release");
        expect_throw<std::invalid_argument>([&] { index.search(q, 10, 0, 1, 0, vs::Backend::Cuda); }, "after release");
    }
}
}

int main() {
    try {
        test_certificate();
        test_without_device();
        if (!vs::cuda_available()) {
            std::cout << "CUDA tests skipped: " << (vs::cuda_compiled() ? "no usable device" : "built without CUDA")
                      << " (" << checks << " host checks passed)\n";
            return 0;
        }
        test_device();
        std::cout << "CUDA tests passed (" << checks << " checks, device: " << vs::cuda_devices()[0].name << ")\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
