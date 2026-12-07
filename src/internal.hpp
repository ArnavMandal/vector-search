#pragma once

#include <cstddef>
#include <functional>

namespace vs {
// Run body(i) for i in [0, count) on up to `threads` workers, in contiguous ranges.
void parallel_for(std::size_t count, std::size_t threads, const std::function<void(std::size_t)>& body);
}

namespace vs {
// CUDA exact-search helpers, exposed for unit tests (see src/gpu_search.cpp).
std::size_t candidate_width(std::size_t rows, std::size_t k);
bool certified(float worst_f32, double kth, std::size_t dim);
}
