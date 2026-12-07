# Vector search

A standalone C++20 nearest-neighbor library, a command-line client and a batched Python interface. The C++ engine owns a contiguous row-major float32 matrix, computes squared Euclidean distances in double precision and returns zero-based row IDs. Equal distances resolve to the smaller ID.

The engine also supports HNSW, hardware-dispatched distance kernels and an optional CUDA backend for exact search whose results are identical to the CPU's ([GPU section](#gpu-acceleration-cuda)). Start with the [learning guide](LEARNING.md) for a worked search, SIMD examples, tuning exercises and a tour of the changes. The [FAISS comparison](benchmarks/REPORT.md) covers all nine requested workloads.

## High-recall benchmark

On one million 128-dimensional vectors, native HNSW recovered **95.82%** of the exact top ten at **2.15 ms p95** and **659 queries/s**. FAISS HNSW recovered **97.03%** at **1.26 ms p95** and **1,103 queries/s**. The comparison uses one CPU thread, the same clustered corpus, and separate calibration and test queries. [100K and 1M results, memory and reproduction command](benchmarks/REPORT.md#high-recall-at-100k-and-1m-vectors)

## GPU benchmark

On an NVIDIA Tesla T4, exact search over **1M × 768** vectors takes **12.2 ms** per query. The native SIMD scan on the same 4-vCPU host takes 332 ms, and FAISS flat takes 375 ms. CUDA results are **bit-identical to the CPU** in all 36 measured settings. For single queries the kernel reads memory at **81% of the T4's peak bandwidth**. A fast CPU still wins on small single queries: on 10K × 128, FAISS on an Apple M2 takes 0.12 ms against 0.20 ms on the T4. [Full results and caveats](BENCHMARKS.md#results-nvidia-gpu)

## Open the search explorer

The local browser demo plots 300 seeded 2D vectors. Click the map to move the query, or focus it and use the arrow keys. Adjust `efSearch` to compare the number of exact neighbors recovered with the number of unique rows HNSW scored.

![Interactive 2D map showing nine exact neighbors recovered and 34 graph points examined](explorer/preview.jpg)

From the project root, activate the [Python environment](#use-the-python-interface) and run

```sh
make explorer PYTHON=python
```

Open [the explorer](http://127.0.0.1:8765/). The Make target builds the bindings and starts a loopback-only Python server. Set `PORT=8766` on the same command to use a different port. Press Ctrl+C to stop it.

Lines follow each row's first discovery across all graph layers. Pale rings outline the exact top ten, lime centers mark the returned HNSW neighbors, and the dashed circle reaches the tenth exact neighbor. The scales on both axes match. The starting query at (55, 31) makes a good comparison at search widths 12 and 40.

Python calls `index.trace_hnsw(query, k=10, efSearch=12)` with a **single 1-D query**. It returns IDs, squared distances, unique examined IDs in discovery order, first-discovery edges, and an exact-fallback flag. The trace counts only graph scoring, including candidates that were rejected. Ordinary batch queries use the same traversal without collecting a trace.

## Run the C++ milestone

From this directory, on macOS or Linux with Make and a C++20 compiler, run

```sh
make
./build/vector-search examples/points.txt '0 0'
make test
```

The CLI loads one whitespace-separated vector per nonblank line. Pass the query as one quoted argument and an optional positive `k` as the last argument. The default is 10. For the example above, the ten IDs in order are `1 2 3 4 5 6 7 8 9 10`. ID 1 has distance zero. IDs 2, 3 and 4 each have squared distance one. For smaller collections, the CLI returns every row.

The static library is `build/libvector_search.a`. Include `include/vector_search.hpp` to use it directly. Link with C++20 and thread support. Storage and search have no Python dependency.

## Use the Python interface

Use one Python environment to compile and import the extension.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'pybind11>=2.13.6' numpy
make bindings PYTHON=python
export PYTHONPATH="$PWD/build"
make test-python PYTHON=python
```

```python
import numpy as np
from vector_search import Index

rng = np.random.default_rng(42)
vectors = rng.standard_normal((1000, 32), dtype=np.float32)
queries = vectors[:8]
index = Index(vectors, tree=True)
ids, squared_distances = index.search(queries, k=10)
approx_ids, approx_distances = index.search(queries, k=10, budget=128, threads=4)

index.save("catalog.vsi")
restored = Index.load("catalog.vsi")
```

All search modes return arrays of shape `(query_count, min(k, index.size))`. Both inputs must be 2-D, with the same positive feature dimension. The index requires at least one row. Python converts numeric inputs to float32 and C++ rejects nonfinite coordinates. The immutable index owns its vectors. Each search copies the query batch once into native storage and releases the GIL during search. Workers split the batch across queries.

## Use HNSW

```python
from vector_search import Index, distance_backend

graph = Index(vectors, hnsw=True, M=16, efConstruction=100)
ids, distances = graph.search(queries, k=10, efSearch=64, threads=4)
print(distance_backend)  # neon, avx2 or scalar
```

In C++, construct `vs::Index graph(rows, dim, false, vs::HnswConfig{16, 100})` and call `graph.search(queries, 10, 0, 4, 64)`. An ordinary `search(queries)` still requests the exact scan. Set a positive `efSearch` for graph search or a positive `budget` for tree search. You can build both accelerators for the same vectors. Set `2 <= M <= 256`, `efConstruction >= M` and `efSearch >= min(k, size)`. The last parameter is per call, so concurrent readers can use different recall settings.

## GPU acceleration (CUDA)

Exact search can run on the CPU (scalar or SIMD) or on an NVIDIA GPU. CUDA is optional. The Makefile never needs it, and CMake builds without it unless you ask.

> **Status.** Verified on an NVIDIA Tesla T4 (Kaggle, CUDA 13.0, commit `d0c671b`): all 5 CTest suites pass, including 11,298 CUDA-vs-CPU equality checks, and compute-sanitizer memcheck, racecheck, initcheck and synccheck report 0 errors. Across 36 benchmark settings (10K to 1M rows, 128 to 768 dims, batches 1 to 256), CUDA returned IDs and distances bit-identical to the CPU with 0% fallback. At 1M × 768 a single query takes 12.2 ms on the T4 against 332 ms for the native SIMD scan and 375 ms for FAISS flat on the same 4-vCPU host. Against a faster CPU the gap narrows, and for small single queries FAISS on an Apple M2 is faster. Full numbers and caveats: [BENCHMARKS.md](BENCHMARKS.md#results-nvidia-gpu).

### Architecture

```
Index.search(queries, backend=...)
 ├─ scalar / simd ─► CPU scan, tree or HNSW with the chosen distance kernel
 └─ cuda (exact only)
      host: copy queries into pinned memory ─► async upload on a CUDA stream
      GPU:  distance kernel (naive | rowwarp | tiled) ─► float32 distance matrix chunk
            block top-k per slice ─► merge into a running list of W candidates per query
      host: download W candidates ─► rescore in double with the CPU kernel
            ─► certificate holds? return : rescan this query on the CPU
```

- **Resident index.** `to_gpu()` copies the vectors to device memory once, through double-buffered pinned staging. Each search transfers only queries in and candidate keys out.
- **Kernels.** `rowwarp` (one warp per row, coalesced, up to 16 queries in shared memory) handles batches under 16. `tiled` (64 × 64 shared-memory tiles with 4 × 4 register blocking) handles larger batches. `naive` is the unoptimized baseline kept for profiling. `vector_search.set_cuda_kernel(name)` overrides the choice.
- **Exactness.** The GPU computes float32 distances. A rounding-error bound proves when its candidate list must contain the CPU's top k. The host then returns exactly the CPU's IDs and double-precision distances. Ties still resolve to the smaller row ID. [How the certificate works](LEARNING.md#9-make-float32-results-identical-to-the-cpu)
- **Limits.** CUDA search needs k ≤ 512 and fewer than 2³² rows. Tree and HNSW search stay on the CPU.

### Build with CUDA

Requirements: CUDA toolkit 11.8 or newer, CMake ≥ 3.20, a C++20 host compiler and an NVIDIA driver to run.

```sh
cmake -S . -B build/cuda -DVS_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75   # 75 = T4; use your GPU's
cmake --build build/cuda -j
ctest --test-dir build/cuda --output-on-failure
export PYTHONPATH="$PWD/build/cuda"
```

Without `-DCMAKE_CUDA_ARCHITECTURES` the build targets sm_60 through sm_90. `cmake -S . -B build/cmake` (CUDA off) builds the same CPU library as the Makefile. The CUDA library compiles without a GPU attached. The CUDA tests then report a skip.

**Emulator build (no GPU needed).** `make BUILD=build/emu CPPFLAGS=-DVS_CUDA_EMULATOR test`, or `-DVS_CUDA_EMULATOR=ON` with CMake, replaces the device with a CPU model of the same contract (float32 candidates, then rescoring). It tests the host pipeline and Python API on any machine. It says nothing about GPU speed or kernel correctness, and the benchmark report refuses its timings.

### Use it from Python

```python
import vector_search as vs
from vector_search import Index

print(vs.cuda_available(), vs.cuda_devices())
index = Index(vectors)
index.to_gpu()                                   # resident copy on device 0
ids, d = index.search(queries, k=10, backend="cuda")
ids2, d2 = index.search(queries, k=10, backend="simd")
assert (ids == ids2).all() and (d == d2).all()   # identical by construction

ids, d, timing = index.profile_search(queries, k=10, backend="cuda")
print(timing)  # distance_ms, select_ms, upload_ms, download_ms, rerank_ms, total_ms, fallbacks
```

`backend` accepts `auto` (default), `scalar`, `simd` or `cuda`. `auto` uses CUDA only for exact searches on an index you placed on the GPU, when queries × rows × dimension reaches `vs.cuda_auto_threshold()`. The default, 1,280,000, is the smallest workload measured (1 query × 10,000 rows × 128 dims), where a T4 already beat the native SIMD scan. See [BENCHMARKS.md](BENCHMARKS.md#results-nvidia-gpu). CPU searches release the GIL. `to_gpu()` should not run concurrently with searches on the same index. Concurrent CUDA searches on one index are serialized.

In C++, call `index.to_gpu()` and pass `vs::Backend::Cuda` (and optionally a `vs::GpuTiming*`) as the last arguments of `search`.

## Search text

With the extension on `PYTHONPATH`, install the demo's encoder dependencies and run

```sh
python -m pip install 'transformers>=4.51,<5' 'torch>=2.6'
python python/demo.py 'basketball shoes' 'something to grind espresso beans'
```

Python loads a pinned MiniLM checkpoint, averages the token representations using the attention mask, and normalizes each embedding to unit length. Squared Euclidean distance then gives the same ranking as cosine similarity. The first run downloads model weights. Use `--model-dir PATH` to run from a local copy. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

The demo embeds the catalog in one batch and all queries in another. For “basketball shoes,” the first two matches are cushioned basketball footwear and high-top sneakers for indoor courts. For “something to grind espresso beans,” the burr grinder ranks first.

## How search works

**Exact scan.** C++ scores all rows and keeps a max-heap of the best `k`. For `n` rows of dimension `d`, the worst-case query time is O(n d + n log k) with O(k) result storage.

**Budgeted k-d tree.** Construction splits at the median along the widest coordinate until a leaf holds at most 16 points. A query visits branches in increasing order of their lower bound on squared distance. It prunes a branch once that bound exceeds the worst retained score. The budget caps the number of vector distances evaluated, including pivots. A positive budget requires `tree=True` and must cover the requested result count. A budget at least as large as the corpus yields the exact result. With both search controls at zero the engine runs the reference scan.

**Persistence.** The versioned binary snapshot contains the row count, dimension, construction mode and float32 vectors. Legacy exact and tree files retain their v1 format. Graph snapshots use v2 and store M and efConstruction. Loading rebuilds requested accelerators with a fixed graph seed, which adds construction time at startup. Saving writes a temporary sibling and atomically renames it into place. The format targets little-endian POSIX systems.

## Measure recall and speed

```sh
python python/benchmark.py
python python/benchmark.py --distribution gaussian
```

The default workload uses 12,000 vectors, 32 dimensions, 200 independent queries, k = 10 and seed 42. The clustered workload samples rows and queries around the same 32 centers. The Gaussian workload samples independent coordinates. Recall@10 is the mean fraction of exact top-10 IDs recovered per query.

Historical run of the original scalar engine on arm64 macOS with Apple Clang 17 at `-O3`, Python 3.12.11 and NumPy 2.3.4. Latencies measure individual warmed Python calls with one search thread. Throughput uses four threads and the median of five whole-batch timings. Memory counts allocated vector and tree array storage, excluding the Python process, result arrays and per-query scratch space.

| Clustered workload | p50 latency | p95 latency | Queries/sec | Index MiB | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 257.7 µs | 265.5 µs | 15,497 | 1.465 | 1.000 |
| Tree, budget 64 | 8.2 µs | 9.3 µs | 544,834 | 1.648 | 0.256 |
| Tree, budget 256 | 16.8 µs | 19.4 µs | 248,834 | 1.648 | 0.659 |
| Tree, budget 1,024 | 47.8 µs | 53.8 µs | 81,462 | 1.648 | 0.947 |

At budget 1,024 the same tree recovered 40.0% of the exact neighbors on the Gaussian workload. The difference illustrates how strongly this index depends on the geometry of the data. Both benchmark commands print construction time, latency percentiles, throughput, memory and recall for each setting.

## Benchmarks and continuous integration

- [BENCHMARKS.md](BENCHMARKS.md): the CPU/GPU comparison, its protocol and how to reproduce it on Kaggle or a cloud GPU.
- [benchmarks/REPORT.md](benchmarks/REPORT.md): the earlier native-vs-FAISS CPU study.
- GitHub Actions ([ci.yml](.github/workflows/ci.yml)) builds and tests on Linux and macOS, with native SIMD, forced scalar and the CUDA emulator, through both Make and CMake. It also runs the Python tests and a tiny benchmark through the harness, and compiles the CUDA kernels with `nvcc` in NVIDIA's container. GitHub-hosted runners have no GPU, so that job compiles without running anything.

### Self-hosted GPU runner

[gpu.yml](.github/workflows/gpu.yml) runs the CUDA build, tests and `compute-sanitizer` on a machine you register as a runner. It only starts when you trigger it manually.

1. On a Linux machine with an NVIDIA GPU, install the driver, the CUDA toolkit, CMake ≥ 3.20, git and Python 3 with pip.
2. In the GitHub repository, open **Settings → Actions → Runners → New self-hosted runner** and follow the commands. When asked for labels, add `gpu`.
3. Run the **GPU** workflow from the Actions tab. Results are uploaded as the `gpu-results` artifact.

Only register a runner on a repository you control. A self-hosted runner executes the workflow's code on your machine.
