"""CPU versus GPU benchmark grid for exact search, with a separate approximate (HNSW) table.

Every (shape, engine) pair runs in a fresh worker process so peak memory belongs
to one engine. Records are appended to a JSON Lines file as soon as they finish,
and a rerun skips records already present, so an interrupted session resumes.

Exact engines:  native-scalar, native-simd, native-cuda, faiss-flat, faiss-gpu-flat
Approximate:    native-hnsw, faiss-hnsw  (reported separately; never mixed with exact)

Latency is the wall time of one Python search call on a batch of `b` queries,
including binding overhead, query transfer and result materialization. For CUDA
the record also holds the native timing breakdown from CUDA events.
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import core_bytes, dataset, hit_counts  # noqa: E402  (shared data generator and recall)

EXACT = ("native-scalar", "native-simd", "native-cuda", "faiss-flat", "faiss-gpu-flat")
APPROX = ("native-hnsw", "faiss-hnsw")
CUDA_FIELDS = ("stage_ms", "upload_ms", "distance_ms", "select_ms", "kernel_ms", "download_ms",
               "rerank_ms", "total_ms")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", nargs="+", type=int, default=[10_000, 100_000, 1_000_000])
    p.add_argument("--dims", nargs="+", type=int, default=[128, 384, 768])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 16, 64, 256])
    p.add_argument("--engines", nargs="+", choices=EXACT + APPROX, default=list(EXACT + APPROX))
    p.add_argument("--cuda-kernels", nargs="+", default=["auto"],
                   choices=["auto", "naive", "rowwarp", "tiled"], help="Kernel ablation for native-cuda")
    p.add_argument("--queries", type=int, default=256, help="Held-out query pool (>= largest batch)")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU search threads")
    p.add_argument("--time-budget", type=float, default=15.0, help="Seconds of timed calls per setting")
    p.add_argument("--min-calls", type=int, default=5)
    p.add_argument("--max-calls", type=int, default=300)
    p.add_argument("--max-warmup", type=float, default=60.0,
                   help="If one call takes longer, record it as a single sample")
    p.add_argument("--efSearch", nargs="+", type=int, default=[32, 64, 128, 256])
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--efConstruction", type=int, default=100)
    p.add_argument("--hnsw-max-rows", type=int, default=100_000,
                   help="Skip graph builds above this size (single-threaded builds take hours at 1M x 768)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--truth-dir", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.k != 10:
        p.error("recall uses the shared ten-neighbor helper; keep --k 10")
    if max(a.batches) > a.queries or min(a.batches) < 1:
        p.error("batches must be positive and no larger than --queries")
    return a


def environment():
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    return dict(os=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(),
                python=platform.python_version(), numpy=np.__version__, commit=commit)


def peak_rss_mib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (peak if sys.platform == "darwin" else peak * 1024) / 2**20


def gpu_process_mib():
    """Device memory nvidia-smi attributes to this process, including the CUDA context."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip() == str(os.getpid()):
            return float(used)
    return None


def percentiles(values):
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return dict(p50_ms=p50, p95_ms=p95, p99_ms=p99, mean_ms=float(np.mean(values)))


def measure(call, queries, batch, a):
    """Time calls on consecutive batches from the pool. Return per-call ms and extras."""
    batches = [queries[i:i + batch] for i in range(0, len(queries) - batch + 1, batch)]
    t = perf_counter()
    call(batches[0])  # warm-up: lazy allocations, page faults, GPU scratch buffers
    warmup = perf_counter() - t
    latencies, extras = [], []
    if warmup > a.max_warmup:
        return [warmup * 1e3], [], False
    start = perf_counter()
    i = 0
    while len(latencies) < a.max_calls and (len(latencies) < a.min_calls or perf_counter() - start < a.time_budget):
        q = batches[i % len(batches)]
        t = perf_counter()
        extra = call(q)
        latencies.append((perf_counter() - t) * 1e3)
        if extra is not None:
            extras.append(extra)
        i += 1
    return latencies, extras, True


def worker(a):
    import vector_search as vs

    n, d = a.rows[0], a.dims[0]
    engine, _, kernel = a.worker.partition(":")
    rows, queries = dataset(n, d, a.queries, a.seed)
    truth_file = Path(a.truth_dir) / f"truth-{n}-{d}-{a.seed}-{a.queries}.npz"
    if not truth_file.exists():
        # Ground truth is the native double-precision scan, the engine's own contract.
        ref = vs.Index(rows)
        ids, dist = ref.search(queries, k=a.k, threads=a.threads, backend="simd")
        np.savez(truth_file, ids=ids, distances=dist)
        del ref
    truth = np.load(truth_file)
    truth_ids, truth_dist = truth["ids"], truth["distances"]

    faiss = None
    if engine.startswith("faiss"):
        import faiss
        faiss.omp_set_num_threads(1)
    base = dict(engine=engine, kind="exact" if engine in EXACT else "approx", rows=n, dim=d, k=a.k,
                threads=a.threads, seed=a.seed, query_pool=a.queries, **environment(),
                distance_backend=vs.distance_backend)
    if engine == "native-cuda":
        vs.set_cuda_kernel(kernel or "auto")
        base.update(cuda_kernel=kernel or "auto", gpu=vs.cuda_devices()[0])

    # ---- build ----------------------------------------------------------------
    t = perf_counter()
    if engine.startswith("native"):
        options = dict(hnsw=True, M=a.M, efConstruction=a.efConstruction) if engine == "native-hnsw" else {}
        index = vs.Index(rows, **options)
    elif engine == "faiss-flat":
        index = faiss.IndexFlatL2(d)
        index.add(rows)
    elif engine == "faiss-gpu-flat":
        resources = faiss.StandardGpuResources()
        index = faiss.GpuIndexFlatL2(resources, d)
        index.add(rows)
    else:
        index = faiss.IndexHNSWFlat(d, a.M)
        index.hnsw.efConstruction = a.efConstruction
        index.add(rows)
    base["build_s"] = perf_counter() - t
    if engine == "native-cuda":
        t = perf_counter()
        index.to_gpu()
        base["gpu_upload_s"] = perf_counter() - t
        base["gpu_index_mib"] = index.gpu_bytes / 2**20
    if engine.startswith("native"):
        base["index_mib"] = index.storage_bytes / 2**20
    elif engine != "faiss-gpu-flat":
        base["index_mib"] = core_bytes(index, False, engine == "faiss-hnsw") / 2**20
    del rows
    print(f"  built {a.worker} {n:,} x {d} in {base['build_s']:.2f}s", file=sys.stderr, flush=True)

    # ---- search settings -----------------------------------------------------
    widths = a.efSearch if engine in APPROX else [None]
    checked = {}  # CPU results do not depend on batch size; CUDA kernel choice does.
    for ef in widths:
        for batch in a.batches:
            if engine in APPROX and batch != max(a.batches) and batch != 1:
                continue  # Approximate search: latency at batch 1 and throughput at the largest batch.
            if engine.startswith("native"):
                backend = {"native-scalar": "scalar", "native-cuda": "cuda"}.get(engine, "simd")
                if engine == "native-cuda":
                    def call(q):
                        return index.profile_search(q, k=a.k, threads=a.threads, backend="cuda")[2]

                    def full(q):
                        return index.search(q, k=a.k, threads=a.threads, backend="cuda")
                else:
                    def call(q, ef=ef, backend=backend):
                        index.search(q, k=a.k, threads=a.threads, efSearch=ef or 0, backend=backend)

                    def full(q, ef=ef, backend=backend):
                        return index.search(q, k=a.k, threads=a.threads, efSearch=ef or 0, backend=backend)
            else:
                if engine == "faiss-hnsw":
                    index.hnsw.efSearch = ef
                threads = a.threads

                def call(q):
                    faiss.omp_set_num_threads(threads)
                    index.search(q, a.k)

                def full(q):
                    faiss.omp_set_num_threads(threads)
                    dist, ids = index.search(q, a.k)
                    return ids, dist

            # Correctness on the whole pool, in batches of the measured size.
            key = (ef, batch if engine == "native-cuda" else None)
            if key not in checked:
                parts = [full(queries[i:i + batch]) for i in range(0, len(queries), batch)]
                ids = np.concatenate([p[0] for p in parts]).astype(np.int64)
                dist = np.concatenate([p[1] for p in parts])
                checked[key] = dict(recall_at_10=float(hit_counts(ids, truth_ids).mean() / 10),
                                    ids_match_truth=bool(np.array_equal(ids, truth_ids)),
                                    distances_match_truth=bool(np.array_equal(dist, truth_dist)))
            record = dict(base, batch=batch, efSearch=ef, **checked[key])

            latencies, extras, valid = measure(call, queries, batch, a)
            record.update(percentiles(latencies), calls=len(latencies), percentiles_valid=valid,
                          qps=batch * len(latencies) / (sum(latencies) / 1e3))
            if extras:
                for field in CUDA_FIELDS:
                    record[f"cuda_{field}_p50"] = float(np.median([x[field] for x in extras]))
                record["cuda_candidates"] = extras[0]["candidates"]
                record["cuda_fallback_rate"] = sum(x["fallbacks"] for x in extras) / (batch * len(extras))
            record.update(peak_rss_mib=peak_rss_mib(), gpu_process_mib=gpu_process_mib())
            print(json.dumps(record), flush=True)
            print(f"    batch {batch:>3}{'' if ef is None else f' ef {ef}'}: p50 {record['p50_ms']:.3f} ms, "
                  f"{record['qps']:,.0f} q/s, recall {record['recall_at_10']:.4f}", file=sys.stderr, flush=True)


def available(engine):
    import vector_search as vs
    if engine == "native-cuda":
        return vs.cuda_available()
    if engine.startswith("faiss"):
        try:
            import faiss
        except ImportError:
            return False
        return engine != "faiss-gpu-flat" or (hasattr(faiss, "GpuIndexFlatL2") and faiss.get_num_gpus() > 0)
    return True


def done_keys(path):
    keys = set()
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            keys.add((r["engine"], r.get("cuda_kernel"), r["rows"], r["dim"]))
    return keys


def main():
    a = parse_args()
    if a.worker:
        return worker(a)
    finished = done_keys(a.output)
    with tempfile.TemporaryDirectory() as truth_dir:
        for n in a.rows:
            for d in a.dims:
                for engine in a.engines:
                    kernels = a.cuda_kernels if engine == "native-cuda" else [None]
                    for kernel in kernels:
                        name = engine + (f":{kernel}" if kernel else "")
                        if (engine, kernel, n, d) in finished:
                            print(f"skip {name} {n:,} x {d}: already recorded", file=sys.stderr)
                            continue
                        if not available(engine):
                            print(f"skip {name}: not available here", file=sys.stderr)
                            continue
                        if engine in APPROX and n > a.hnsw_max_rows:
                            print(f"skip {name} {n:,} x {d}: above --hnsw-max-rows", file=sys.stderr)
                            continue
                        print(f"Measuring {name} {n:,} x {d}", file=sys.stderr, flush=True)
                        command = [sys.executable, __file__, "--worker", name, "--truth-dir", truth_dir,
                                   "--rows", str(n), "--dims", str(d), "--output", a.output]
                        for flag in ("batches", "efSearch"):
                            command += [f"--{flag}", *map(str, getattr(a, flag))]
                        for flag in ("queries", "k", "threads", "time_budget", "min_calls", "max_calls",
                                     "max_warmup", "M", "efConstruction", "seed"):
                            command += [f"--{flag.replace('_', '-')}", str(getattr(a, flag))]
                        result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
                        lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
                        if result.returncode:
                            print(f"  worker failed with exit code {result.returncode}", file=sys.stderr)
                        if lines and not result.returncode:
                            with open(a.output, "a") as out:
                                out.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
