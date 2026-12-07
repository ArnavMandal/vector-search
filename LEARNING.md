# From an exact vector scan to HNSW

Follow one query through the code, then change one parameter and measure what moves. You can run the first example with only a C++ compiler. The later exercises use the Python environment in the README.

## 1. Establish a result you can calculate by hand

Suppose your query is (1, 1). Row 0 is (4, 5), row 1 is (1, 3), and row 2 is (3, 1). Subtract the query coordinate by coordinate, square each difference, and add. The squared distances are 25, 4 and 4. The correct top two are rows 1 and 2 in that order. Taking a square root would preserve this order and add work. The engine uses the row ID to break equal-score ties.

```sh
make
printf '4 5\n1 3\n3 1\n' > /tmp/vector-search-lesson.txt
./build/vector-search /tmp/vector-search-lesson.txt '1 1' 2
```

Find `Index::search_one` in [src/index.cpp](src/index.cpp). Picture the worst accepted neighbor at the top of a heap. Once the heap contains k rows, every new row needs only one comparison to decide whether it can enter. A better row displaces that worst neighbor. The final heap sort emits nearest first. The loop still reads the entire matrix. On a large corpus, the time to read those bytes can dominate the arithmetic.

**Check your understanding.** What changes if k becomes 1? The scan still evaluates three distances. Its heap holds one result, and row 1 wins the tie.

## 2. Use SIMD for the inner loop

The original loop took one difference, squared it, and added it to one running sum. SIMD applies a single instruction to several independent lanes. For example, if the coordinate differences are [1, 2, 3, 4], their squares are [1, 4, 9, 16] and the final horizontal sum is 30. For a five-dimensional row with a fifth difference of 2, a scalar tail adds 4 to make 34.

Vectors occupy adjacent float32 coordinates. The new kernels widen coordinates **before subtraction**, then square and accumulate in float64. This matters for inputs near opposite float32 extremes, where even subtraction could overflow in float32. A 256-bit AVX2 register holds four doubles. The x86 kernel uses two accumulators for eight coordinates per iteration. A 128-bit NEON register holds two doubles. The AArch64 kernel uses two accumulators for four coordinates per iteration. Independent sums reduce the dependency on the preceding addition. The kernels accept unaligned rows and handle leftover coordinates without reading past the row. See [src/distance.cpp](src/distance.cpp) and the [Arm intrinsics reference](https://arm-software.github.io/acle/neon_intrinsics/advsimd.html).

The choice happens once per process. A baseline x86 binary checks CPU support before calling a function compiled with the AVX2 target attribute. AArch64 builds with NEON select the NEON kernel. Other supported compilers and targets can use portable C++. Every search still compares the resulting squared distances. Adding floats in a different order, or using fused multiply-add, can change the last bits of a score and the order of exceptionally close neighbors. Identical computed scores still resolve by ID.

**Try it.** Build into separate directories so Make tracks each configuration independently.

```sh
make BUILD=build/native test
make BUILD=build/scalar CPPFLAGS=-DVS_FORCE_SCALAR test
```

The accelerator test prints the kernel selected for each binary. Read [tests/accelerators.cpp](tests/accelerators.cpp) and look at dimensions 7, 8 and 9. An implementation that silently ignores the tail can pass an eight-dimensional test and fail the other two. To time the complete exact search, build bindings in both directories, then run the same benchmark with each directory on PYTHONPATH. A smaller time per distance helps every scan. Whether it doubles overall throughput depends on memory bandwidth, heap operations, Python call overhead and the dimensions tested.

On the measured 10K × 128 workload, changing only the compiled kernel reduced p50 exact-search latency from 693.7 µs to 272.7 µs on this ARM machine. That 2.54× ratio includes Python calls, scoring and heap work. You can reproduce it with the two release-build commands in the [benchmark report](benchmarks/REPORT.md).

## 3. Trace an HNSW query

HNSW stores row IDs in a hierarchy of proximity graphs. Every row joins level zero. Roughly one in M rows also joins level one, and roughly one in M of those joins level two. The sparse upper levels give a query long-range routes through the data. The dense base supports local exploration. Read the [original HNSW paper](https://arxiv.org/abs/1603.09320).

For a one-dimensional illustration, put the query at 9. Imagine entering an upper layer at 0 with a link to 8. Move to 8 because its squared distance is 1. Descend at 8. At the base, suppose 8 links to 6 and 10, and 10 links to 9.1. Expanding 10 uncovers a row with squared distance about 0.01. The key operation is deciding which unfinished route to expand while preserving several good alternatives.

Here is one possible trace with efSearch = 2. The entries are row coordinates. Both heaps compare their squared distance to 9.

| Action at the base | Frontier, nearest first | Best two retained |
| --- | --- | --- |
| Start at 8 | 8 | 8 |
| Expand 8 and discover 6, then 10 | 10, 6 | 8, 10 |
| Expand 10 and discover 9.1 | 9.1, 6 | 9.1 and one of the tied rows 8 or 10 |
| Expand 9.1, then inspect 6 | 6 | Stop, since 6 is farther than both retained rows |

Inside `explore`, the **frontier** is a min-heap of candidates to expand. A second heap keeps the best ef candidates seen so far, with the worst retained score on top. Each neighbor is scored on its first visit. Once that heap is full and even the best remaining frontier candidate is worse than its threshold, exploration stops. A close row can still lie behind a poor intermediate node, so this stopping rule permits misses. The returned distances are actual distances to the retrieved rows. Approximation concerns which rows were reached. Follow `descend` and `explore` in [src/hnsw.cpp](src/hnsw.cpp).

**Why the visited array has a counter.** Clearing a million flags for every short query would add work proportional to the whole corpus. Each traversal advances an epoch and marks IDs with that epoch. An old mark means the node is unvisited in this traversal. Separate search threads own their scratch arrays. Each active thread can retain about four bytes per visited-array slot up to the largest index it has queried. The index itself stays immutable.

## 4. Build and tune the graph

The constructor inserts rows in input order. It chooses levels with a fixed random seed, descends from an existing entry point, and searches candidate neighborhoods on shared layers. When selecting links, it favors candidates that add a direction of travel. For example, two near-duplicate neighbors east of a node may offer similar routes. A slightly farther western neighbor can be a better use of a limited slot. The code rejects a candidate if an already chosen neighbor is closer to that candidate than the inserting row is.

Each insertion also proposes reverse links. If a neighbor's adjacency list is full, pruning chooses which links survive. This can leave directed edges. An unusually small reachable component can yield fewer than k distinct rows. In that case the native API runs an exact scan to honor its result-count contract. That recovery can show up as a slow query. Use the exhaustive scan when a query requires a guarantee of global exactness.

| Control | When it applies | What changes | Cost to watch |
| --- | --- | --- | --- |
| M | Build | Number of selected outgoing neighbors and layer promotion probability. Lists hold up to 2M IDs at the base and M above. | Persistent graph bytes and distance checks per expanded node |
| efConstruction | Build | Number of candidate neighbors retained while searching each insertion layer | Construction time and the quality of routes available for future queries |
| efSearch | Query | Number of good candidates retained at the base | Latency and recall at fixed graph memory |

efSearch is a search width. A query can evaluate many more than efSearch distances while expanding the frontier. The older k-d tree's budget literally caps vector-distance evaluations. The tree uses bounds from coordinate splits. The graph follows proximity edges. SIMD accelerates distance calculations for both approaches as well as the exact baseline.

**Run a controlled experiment.** The query batch below is independent of the indexed rows. Self-queries can make retrieval look easier than a production workload.

```python
import numpy as np
from vector_search import Index

rng = np.random.default_rng(7)
rows = rng.standard_normal((10000, 32), dtype=np.float32)
queries = rng.standard_normal((100, 32), dtype=np.float32)
graph = Index(rows, hnsw=True, M=12, efConstruction=80)
truth, _ = graph.search(queries, k=10)
for ef in (10, 32, 100):
    found, _ = graph.search(queries, k=10, efSearch=ef)
    recall = sum(len(set(a) & set(b)) for a, b in zip(found, truth)) / truth.size
    print(ef, round(recall, 3))
```

Predict how the wider frontier changes recall, then run it. Now hold efSearch fixed and rebuild with M of 4 and 16. Record construction time, index.storage_bytes and recall. Increasing construction effort can improve the entire recall–latency curve, whereas changing query effort moves along a curve for an existing graph.

For a measured example, look at the 10K × 128 clustered corpus. With M = 16 and efConstruction = 100, the native graph recovered 638 of 640 reference IDs at efSearch = 32. Widening to 128 recovered the remaining two IDs and raised p50 from 17.8 µs to 35.9 µs. The reward for spending more time depends on where the application sits on that curve. [Measured settings and results](benchmarks/REPORT.md)

## 5. Read a benchmark without losing the question

**Recall@10** asks how many exact IDs were recovered. Over two queries with eight and five correct IDs, it is 13/20 = 0.65. It answers a different question from how close the returned distances are. If many rows sit nearly the same distance away, a missed ID can have a tiny distance penalty.

**p50 and p95 latency** describe typical and slower individual queries. With 64 samples the p95 lies near the slowest four observations and can move noticeably on a repeat. **Throughput** counts queries completed per second in a batch. Batch time divided by the count is an amortized cost. Actual single-query requests also pay call overhead and may follow a different library execution path. FAISS can use a matrix multiplication implementation for sufficiently large batches. [FAISS implementation notes](https://github.com/facebookresearch/faiss/wiki/Implementation-notes)

**Memory has several meanings.** Float32 vector payload is exactly N × d × 4 bytes. For 1M × 384 it is 1,536,000,000 bytes, about 1.43 GiB. The graph adds adjacency and offset arrays, and each search worker needs scratch space. A resident-memory measurement can be smaller than the logical payload under OS compression or paging. Peak process memory also includes the Python interpreter, source data, and temporary construction buffers. Compare corresponding columns across backends.

**Build time matters over the lifetime of an index.** If flat search takes 2 ms per query and graph search takes 0.2 ms at acceptable recall, a graph that costs 90 extra seconds to build needs about 50,000 serial queries to repay construction time. This is an illustrative calculation. Plug in measured numbers for your deployment, account for index reloads, and use batch measurements if your service batches requests.

The comparison uses one exact flat FAISS index as a reference and one FAISS HNSW index with full vectors. Both have the same L2 metric as the native engine. FAISS scores in float32 and the native engine accumulates in float64, so nearly tied rankings can differ even for the two exhaustive scans. The two HNSW builders can also produce different routes at identical M and ef settings. To select a backend, compare latency at a recall level your application actually needs. [FAISS index overview](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

**Choose the search width before scoring the test queries.** In the 100K experiment, the native graph recovered 93.28% of its calibration neighbors at `efSearch=32` and 98.55% at 64. With a 95% target, that selected 64. On 512 fresh test queries it recovered 5,059 out of 5,120 neighbors, or 98.81%. The hit-count histogram tells you more about individual queries. Five queries recovered eight neighbors, 51 recovered nine, and 456 recovered all ten. You can repeat this calculation for either engine at 1M using the raw results. [High-recall measurements and protocol](benchmarks/REPORT.md#high-recall-at-100k-and-1m-vectors)

## 6. Map the changes back to the original engine

| Before | Extension | Where to read or verify it |
| --- | --- | --- |
| Each visited row ran an inline scalar L2 loop | A shared kernel serves exact, tree and graph scoring | [Distance implementation](src/distance.cpp), [kernel tests](tests/accelerators.cpp) |
| Flat scan and budgeted k-d tree | Optional native HNSW with compact 32-bit link slots and a fixed build seed | [Graph implementation](src/hnsw.cpp), [index dispatch](src/index.cpp) |
| Python batched searches accepted k, budget and threads | Keyword controls add graph construction and per-call efSearch | [Python bindings](python/bindings.cpp) |
| Snapshots contained the vector matrix and a tree flag | Graph snapshots add construction settings. Loading rebuilds accelerators. v1 files remain readable and writable for flat and tree indexes. | [Storage](src/storage.cpp), [round-trip and legacy tests](tests/test_python.py) |
| Exact search ran only on the CPU, with the kernel fixed at compile time | Runtime scalar/SIMD selection and a CUDA exact backend whose results are certified identical to the CPU's (chapters 7–11) | [Backend selection and rerank](src/gpu_search.cpp), [CUDA kernels](src/cuda/backend.cu), [GPU tests](tests/gpu.cpp) |
| A benchmark compared the tree with a native exact scan | A second runner compares two native modes with two FAISS modes across nine workloads | [FAISS runner](benchmarks/compare.py), [results and reproduction](benchmarks/REPORT.md) |

When you reload a large graph snapshot, budget for another graph build. The file stores vectors and construction settings. Row order and the fixed seed reproduce the graph in the tested build. Different floating-point kernels can resolve a near tie differently during insertion, which can alter the links chosen across machines.

For a final exercise, select a row in the report where a graph loses recall you care about. Hold the corpus and query seed fixed, increase efSearch, and measure again. If query time rises without enough recall recovery, rebuild with higher M or efConstruction and repeat. That sequence distinguishes a narrow query search from a graph whose routes are too sparse for the workload.

## 7. Move the exact scan to a GPU

The exact scan does the same small job for every (query, row) pair: subtract, square, add. There are no dependencies between pairs. That is the shape of work a GPU is built for. A CPU core runs a few instruction streams very fast. A GPU runs tens of thousands of threads, each slowly, and hides the latency of memory by always having another group of threads ready to run.

This chapter uses the NVIDIA T4 that Kaggle provides as its running example. Figures labeled *spec* are NVIDIA's published numbers for that card. Figures labeled *prediction* are arithmetic you should check against [BENCHMARKS.md](BENCHMARKS.md), not measurements.

### Threads, warps and blocks

You launch a **kernel** over a **grid** of **thread blocks**. A block is up to 1,024 threads that run on one **streaming multiprocessor (SM)** and can share fast on-chip memory and synchronize with `__syncthreads()`. The T4 has 40 SMs (spec).

Hardware executes threads in groups of 32 called **warps**. All 32 lanes of a warp issue the same instruction together. If lanes take different branches, the warp runs both paths with some lanes masked off (**divergence**). Blocks in this engine use 256 threads, which is 8 warps.

**Check your understanding.** In `distance_rowwarp` ([src/cuda/backend.cu](src/cuda/backend.cu)) every lane of a warp works on the same row, so the loop bounds are identical across the warp and nothing diverges. The `if (q < nq)` test is uniform too, because `nq` is the same for the whole block.

### The memory hierarchy

| Level | Scope | Size on a T4 (spec) | What this engine keeps there |
| --- | --- | --- | --- |
| Registers | One thread | 64K 32-bit registers per SM | Running sums, the 4 × 4 tile of partial distances |
| Shared memory | One block | Up to 64 KiB per SM | Query batches, coordinate tiles, the top-k buffers |
| L2 cache | Whole GPU | 4 MiB | Rows re-read by several query groups |
| Global memory (GDDR6) | Whole GPU | 16 GB at 320 GB/s | The resident index, the distance matrix, candidate lists |
| Host memory over PCIe 3.0 x16 | CPU and GPU | System RAM, about 16 GB/s theoretical (measured: 12.4 GB/s pinned, 4.7 GB/s pageable) | Queries in, candidates out |

Each step down is roughly an order of magnitude slower. The whole design is about keeping data in the fastest level that can hold it, and moving it down the hierarchy as rarely as possible.

### Memory bandwidth decides single-query speed

Scoring one query against one row of dimension d reads 4d bytes and performs about 3d floating-point operations (a subtraction and a fused multiply-add). That is 0.75 operations per byte. The T4 can do about 8.1 trillion float32 operations per second but only read 320 GB per second (spec). Dividing gives about 25 operations per byte. Any kernel below that ratio is **memory-bound**: the arithmetic units wait on memory.

A single query is far below it. The fastest possible single-query scan of 1M × 128 vectors is reading 512 MB at 320 GB/s, about 1.6 ms (*prediction*, a lower bound). At 1M × 768 it is about 9.6 ms. Real kernels reach some fraction of peak bandwidth.

**Measured** ([BENCHMARKS.md](BENCHMARKS.md#where-the-time-goes)): `rowwarp` took 2.04 ms at 1M × 128 and 11.8 ms at 1M × 768. That is 251 and 260 GB/s, 79% and 81% of peak. The prediction was a lower bound, and the kernel came within about 20% of it.

**Batching changes the ratio.** If one row load serves B queries, the kernel performs 0.75 × B operations per byte. At B ≈ 33 the T4 would reach its compute limit. This is why the GPU's advantage is expected to grow with batch size, and why the benchmark grid varies the batch.

**Measured:** at 1M × 128, CUDA's speedup over the SIMD scan grew from 28× at batch 1 to 134× at batch 64. Throughput then stopped growing between batch 64 and 256 (5,316 → 5,135 queries/s), consistent with the kernel crossing the compute limit somewhere above B ≈ 33.

### Coalescing: how a warp reads memory

When the 32 lanes of a warp load from global memory, the hardware combines their addresses into as few 32-byte sectors as possible. If lane i reads address `base + 4i`, the warp needs four sectors for 128 bytes, every byte of which is used. That is a **coalesced** load.

Compare the three distance kernels:

- **`naive`** gives each thread one row. Lane i reads `row[i * d + j]`. For d = 128, neighbouring lanes are 512 bytes apart, so a single warp instruction touches 32 different sectors and uses 4 bytes from each. The cache can recover some of that, but the access pattern is the reason this kernel exists: it is the baseline to profile against.
- **`rowwarp`** gives each warp one row. Lane l reads coordinates l, l + 32, l + 64… so each load instruction covers 128 contiguous bytes. The 32 partial sums are then combined with five `__shfl_xor_sync` steps, which exchange registers between lanes without touching memory.
- **`tiled`** stages a 64-row × 16-coordinate tile into shared memory. Sixteen consecutive threads read sixteen consecutive floats of one row, so each half-warp reads one 64-byte segment.

### Shared memory and tiling

Shared memory is on the SM itself, so a value loaded once from global memory can be read many times cheaply. The `tiled` kernel loads 64 queries and 64 rows for 16 coordinates at a time. Each of the 256 threads computes a 4 × 4 block of (query, row) distances in registers. Every value it reads from shared memory feeds four fused multiply-adds. One global load of a row coordinate is reused by all 64 queries in the tile.

Shared memory is divided into 32 **banks**. If two lanes of a warp read different addresses in the same bank, the reads are serialized. The tiles are declared `[16][65]` rather than `[16][64]`. The extra column shifts each row of the tile by one bank, which reduces conflicts when threads store a column. During the compute loop, threads with neighbouring `tx` read neighbouring addresses, which is conflict-free.

`rowwarp` keeps up to 16 queries in shared memory for small batches. Its lanes read consecutive coordinates, which map to consecutive banks.

### Occupancy

**Occupancy** is the fraction of an SM's warp slots that are filled. A T4 SM holds up to 32 resident warps (spec). Each block's need for registers and shared memory limits how many blocks fit at once. With 256-thread blocks, an SM fits four blocks only if each thread uses at most 64 registers (64K ÷ 1,024 threads). The build prints actual register and shared-memory use per kernel (`--ptxas-options=-v`, saved to `ptxas.txt` by the GPU suite), so you can do this arithmetic for the real kernels.

**Measured on sm_75** ([ptxas.txt](benchmarks/results_t4/ptxas.txt)): `tiled` uses 59 registers, so four 256-thread blocks fit per SM (32 of 32 warps). `rowwarp` for 16 queries uses 72 registers, which is over 64, so only three blocks fit (24 of 32 warps, 75% theoretical occupancy). Its 1-query version uses 41 registers.

Higher occupancy hides memory latency, because the SM can switch to another warp while one waits. It is not a goal in itself. The tiled kernel deliberately spends registers on a 4 × 4 accumulator tile to increase arithmetic per load. That can be the right trade even if fewer warps fit.

### Host-device transfers

The GPU has its own memory. Data moves over PCIe, which is far slower than either side's memory. Three choices keep this off the critical path:

1. **The index stays resident.** `Index.to_gpu()` copies the vectors once. Each search sends only the queries, 4d bytes each, and receives only the candidate list. For a batch of 256 queries at d = 768 that is 786 KB in and about 86 KB out (256 × 42 candidates × 8 bytes). Re-uploading a 3 GB index per search would cost far more than the search itself. The benchmark records the one-time upload so you can see the difference.
2. **Pinned memory.** Ordinary (pageable) host memory can be moved by the operating system, so the driver must first copy it into a pinned bounce buffer before the GPU's DMA engine can read it. The engine allocates pinned buffers with `cudaMallocHost` and reuses them. The `transfer-bench` tool measures pageable vs pinned bandwidth on your machine.
3. **Asynchronous copies on a stream.** Copies and kernels are queued on one CUDA stream with `cudaMemcpyAsync`, so the host does not block between them. The upload of the index goes through two pinned buffers, so the CPU's copy into one buffer overlaps the DMA from the other.

The engine does not split a search into several streams. The point of multiple streams is to overlap transfers with computation. Here the per-search transfers are small compared with the distance kernels (the CUDA timing breakdown in BENCHMARKS.md shows both), so the extra complexity would buy little. Measure before adding it.

### Measuring kernels with CUDA events

A kernel launch returns to the host immediately. Timing it with a CPU clock measures the launch, not the work. **CUDA events** are timestamps recorded on the GPU's own stream. The engine records events around the query upload, each distance kernel, each selection step and the candidate download, then reads the elapsed times after the stream finishes. `Index.profile_search` returns them:

```python
ids, distances, t = index.profile_search(queries, k=10, backend="cuda")
print(t["distance_ms"], t["select_ms"], t["upload_ms"], t["download_ms"], t["rerank_ms"], t["total_ms"])
```

End-to-end latency adds the Python call, the copy into pinned memory, the host rerank and result conversion. BENCHMARKS.md reports kernel time and end-to-end time side by side, because a fast kernel can still lose to a CPU once fixed overheads are included.

## 8. Select the top k on a GPU

On a CPU, the scan keeps a heap of the best k and makes one comparison per row. A heap is sequential, so it does not suit 256 cooperating threads. The GPU version uses filtering plus occasional sorting:

1. Each block owns a shared-memory buffer of 2 × CAP keys. The first half holds the best keys so far. The second half is an append buffer.
2. Each thread reads one distance per round and builds a 64-bit **key**: the float's bits in the high half and the row ID in the low half. Nonnegative IEEE floats sort like their bit patterns, so comparing keys compares distances and breaks ties by the smaller row ID. That is the CPU's tie rule.
3. A thread appends its key only if it beats the current threshold, using `atomicAdd` to claim a slot.
4. When the buffer might overflow on the next round, the block **bitonic-sorts** all 2 × CAP keys. A bitonic sort is a fixed network of compare-and-swap steps, so every thread does the same work at each step. The best keys end up in the first half and the threshold tightens.

Early in the scan almost every key is accepted. Later, only rows better than the current threshold are, which is rare. Most rounds then cost one comparison per thread.

The order in which atomics land varies from run to run. Results are still deterministic, because every key is unique (it contains the row ID) and the final list is sorted.

A single block per query would leave most of the GPU idle at batch 1. So each chunk of rows is split into **slices**, enough that there are several blocks per SM. A second kernel merges each query's slice lists into one running list.

## 9. Make float32 results identical to the CPU

The CPU accumulates in double precision. Double-precision arithmetic on a T4 runs at 1/32 of the float32 rate (spec), so the kernels use float32. Float32 rounding can reorder near-ties, which would make the GPU disagree with the CPU on some queries. The engine avoids that with a **certificate**:

1. The GPU returns `W` candidates per query, where `W = max(2k, k + 32)`, ranked by float32 distance.
2. The host rescores those W rows with the CPU kernel in double precision and takes the best k.
3. Standard floating-point error analysis bounds the float32 error. For a sum of d nonnegative terms, where each subtraction, square and addition rounds once, the computed value is within γ(d + 3) × true value, where γ(m) = m·u / (1 − m·u) and u = 2⁻²⁴. Gradual underflow adds a tiny absolute term. The code doubles the bound as a safety margin.
4. Every row the GPU did *not* return has a float32 distance at least as large as the W-th candidate's. The bound turns that into a lower bound on its exact distance. If that lower bound is strictly greater than the k-th rescored distance, no excluded row can enter the top k, so the result equals the CPU's.
5. Otherwise, the host rescans that query on the CPU. This happens with exact ties at the boundary (for example, many duplicate rows) and when float32 overflows.

**Worked example.** At d = 768, the relative bound is 2 × γ(771) ≈ 9.2 × 10⁻⁵. Suppose the 42nd candidate has float32 distance 200.0 and the 10th rescored distance is 199.9. The excluded rows have exact distance at least 200.0 / (1 + 9.2 × 10⁻⁵) ≈ 199.98, which is greater than 199.9. The result is certified. If the 10th distance were 199.99, the bound would not separate them and the query would fall back.

The result is that every CUDA search returns the same IDs and the same double-precision distances as the CPU SIMD scan. The tests check this with exact equality. The fallback rate is reported in the benchmarks, because a workload with many near-ties would pay for CPU rescans.

**Batch size can change the candidates, not the answer.** `rowwarp` adds 32 lane partials as a tree, while `tiled` and `naive` add coordinates in order. The float32 distances therefore differ in the last bits between kernels, and `auto` picks the kernel by batch size. The same query can get a slightly different candidate list in a batch of 4 than in a batch of 64. The error bound holds for any order of addition, so the certified final result is the same either way.

**Scalar vs SIMD.** The scalar and SIMD CPU kernels add in different orders, so their distances can differ in the last bits (chapter 2). The CUDA backend rescores with the SIMD kernel, which the default search uses, so "identical to the CPU" means identical to `backend="simd"`.

## 10. Profile, then optimize

The order matters. The `naive` kernel was written first so there is a baseline to measure against. Then:

1. **CUDA events** split end-to-end time into transfers, distance, selection and rerank (chapter 7). This shows *which* stage to work on.
2. **`ptxas -v`** shows register and shared-memory use per kernel, the inputs to occupancy.
3. **Nsight Systems** (`nsys`) shows a timeline of kernels and copies, which reveals gaps where the GPU sits idle.
4. **Nsight Compute** (`ncu`) reports, for one kernel, achieved memory bandwidth as a fraction of peak, occupancy and stall reasons. It needs access to the GPU's performance counters, which hosted notebooks such as Kaggle usually block. The GPU suite records whether it worked.
5. **compute-sanitizer** checks for out-of-bounds accesses (`memcheck`), shared-memory races (`racecheck`), reads of uninitialized memory (`initcheck`) and invalid `__syncthreads` use (`synccheck`). The suite runs all four on a reduced test sweep.

Each kernel change is then measured with the `ablation` step of the suite, which runs the three distance kernels on the same data.

## 11. Choose a backend

`backend="auto"` picks CUDA only if you placed the index on the GPU with `to_gpu()`, the search is exact, k ≤ 512, and queries × rows × dimension reaches a threshold (`vector_search.set_cuda_auto_threshold`). The default threshold is 1,280,000: the smallest workload measured (1 query × 10,000 rows × 128 dims), where CUDA on a T4 was already faster than the native SIMD scan ([BENCHMARKS.md](BENCHMARKS.md#results-nvidia-gpu)). Smaller workloads were not measured and stay on the CPU. HNSW and the k-d tree always run on the CPU. Their work is a chain of dependent, data-dependent memory reads, which suits a CPU core better than thousands of threads.

| Situation | Likely best choice | Why |
| --- | --- | --- |
| Need guaranteed exact results, large batches | CUDA exact | Batching makes the GPU compute-bound. Results are identical to the CPU. |
| Need exact results, one query at a time, small corpus | SIMD CPU | Launch and transfer overhead can exceed the whole CPU scan |
| Can accept ~95–99% recall | HNSW on the CPU | Scores a few thousand rows instead of all of them |
| Studying kernel behaviour | Scalar CPU | The reference loop, for comparisons |

Treat the table as hypotheses. The crossover table in BENCHMARKS.md answers the question for the measured hardware.
