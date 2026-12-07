#pragma once

#include <cstddef>

namespace vs {
using L2Kernel = double (*)(const float*, const float*, std::size_t);
struct DistanceKernel {
    const char* name;
    L2Kernel compute;
};

double scalar_l2(const float*, const float*, std::size_t);
// The fastest CPU kernel this process supports (NEON, AVX2 or scalar).
const DistanceKernel& distance_kernel();
// The portable reference loop, selectable at run time for comparisons.
const DistanceKernel& scalar_kernel();
}
