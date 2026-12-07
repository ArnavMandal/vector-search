"""Render Markdown tables from gpu_bench.py records (and optional transfer_bench output).

Every number in the output comes from the input files. Nothing is estimated.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

EXACT_ORDER = ["native-scalar", "native-simd", "faiss-flat", "native-cuda", "faiss-gpu-flat"]


def load(paths):
    records = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def name(r):
    if r["engine"] == "native-cuda" and r.get("cuda_kernel", "auto") != "auto":
        return f"native-cuda ({r['cuda_kernel']})"
    return r["engine"]


def fmt(x, digits=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 100:
        return f"{x:.1f}"
    return f"{x:.{digits}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(" ---: " for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def environment(records):
    lines = []
    seen = set()
    for r in records:
        gpu = r.get("gpu") or {}
        host = (f"- CPU: {r.get('cpu')} ({r.get('logical_cpus')} logical CPUs), {r.get('os')}, "
                f"Python {r.get('python')}, NumPy {r.get('numpy')}, commit `{r.get('commit')}`, "
                f"CPU kernel `{r.get('distance_backend')}`, search threads {r.get('threads')}")
        if host not in seen:
            seen.add(host)
            lines.append(host)
        if gpu and gpu["name"] not in seen:
            seen.add(gpu["name"])
            lines.append(f"- GPU: {gpu['name']} (compute {gpu['compute_capability']}, {gpu['multiprocessors']} SMs, "
                         f"{gpu['global_memory_bytes'] / 2**30:.1f} GiB, theoretical "
                         f"{gpu['memory_bandwidth_gbs']:.0f} GB/s)")
    return "\n".join(lines)


def exact_section(records):
    exact = [r for r in records if r["kind"] == "exact"]
    engines = [e for e in EXACT_ORDER if any(r["engine"] == e and r.get("cuda_kernel", "auto") in (None, "auto")
                                             for r in exact)]
    by = {(name(r), r["rows"], r["dim"], r["batch"]): r for r in exact}
    out = []
    for rows in sorted({r["rows"] for r in exact}):
        out.append(f"### {rows:,} vectors\n")
        body = []
        for dim in sorted({r["dim"] for r in exact if r["rows"] == rows}):
            for batch in sorted({r["batch"] for r in exact if r["rows"] == rows}):
                cells = [dim, batch]
                for e in engines:
                    r = by.get((e, rows, dim, batch))
                    cells.append("—" if r is None else
                                 f"{fmt(r['p50_ms'])} / {fmt(r['p99_ms'])}" + ("" if r["percentiles_valid"] else "†"))
                body.append(cells)
        out.append("p50 / p99 latency per call (ms). One call searches the whole batch.\n")
        out.append(table(["dim", "batch"] + engines, body))
        body = []
        for dim in sorted({r["dim"] for r in exact if r["rows"] == rows}):
            for batch in sorted({r["batch"] for r in exact if r["rows"] == rows}):
                cells = [dim, batch]
                for e in engines:
                    r = by.get((e, rows, dim, batch))
                    cells.append("—" if r is None else fmt(r["qps"], 0))
                body.append(cells)
        out.append("\nThroughput (queries/s)\n")
        out.append(table(["dim", "batch"] + engines, body) + "\n")
    return "\n".join(out)


def correctness_section(records):
    rows = []
    groups = defaultdict(list)
    for r in records:
        if r["kind"] == "exact":
            groups[name(r)].append(r)
    for e, rs in sorted(groups.items()):
        fallback = [r["cuda_fallback_rate"] for r in rs if "cuda_fallback_rate" in r]
        rows.append([e, len(rs), sum(r["ids_match_truth"] for r in rs), sum(r["distances_match_truth"] for r in rs),
                     fmt(min(r["recall_at_10"] for r in rs), 4),
                     "—" if not fallback else f"{100 * max(fallback):.2f}%"])
    return table(["engine", "settings", "IDs identical to CPU", "distances bit-identical", "min recall@10",
                  "max CPU fallback"], rows)


def cuda_section(records):
    cuda = sorted((r for r in records if r["engine"] == "native-cuda" and r.get("cuda_kernel", "auto") == "auto"),
                  key=lambda r: (r["rows"], r["dim"], r["batch"]))
    rows = []
    for r in cuda:
        e2e = r["p50_ms"]
        kernel = r["cuda_kernel_ms_p50"]
        transfers = r["cuda_upload_ms_p50"] + r["cuda_download_ms_p50"] + r["cuda_stage_ms_p50"]
        rows.append([f"{r['rows']:,}", r["dim"], r["batch"], fmt(r["cuda_distance_ms_p50"]), fmt(r["cuda_select_ms_p50"]),
                     fmt(transfers), fmt(r["cuda_rerank_ms_p50"]), fmt(r["cuda_total_ms_p50"]), fmt(e2e),
                     f"{100 * kernel / e2e:.0f}%"])
    return table(["rows", "dim", "batch", "distance kernel", "top-k kernels", "transfers (stage+H2D+D2H)",
                  "CPU rerank", "native total", "Python call p50", "kernel share"], rows)


def crossover_section(records):
    exact = [r for r in records if r["kind"] == "exact" and r.get("cuda_kernel", "auto") in (None, "auto")]
    by = {(r["engine"], r["rows"], r["dim"], r["batch"]): r for r in exact}
    rows = []
    for (rows_n, dim) in sorted({(r["rows"], r["dim"]) for r in exact}):
        batches = sorted({r["batch"] for r in exact if r["rows"] == rows_n and r["dim"] == dim})
        cells = [f"{rows_n:,}", dim]
        for baseline in ("native-simd", "faiss-flat"):
            ratios, first = [], None
            for b in batches:
                g, c = by.get(("native-cuda", rows_n, dim, b)), by.get((baseline, rows_n, dim, b))
                if g and c:
                    ratio = c["p50_ms"] / g["p50_ms"]
                    ratios.append(f"{ratio:.1f}×")
                    if ratio > 1 and first is None:
                        first = b
                else:
                    ratios.append("—")
            cells += [" / ".join(ratios), "never" if first is None else first]
        rows.append(cells)
    return table(["rows", "dim", "CUDA speedup vs SIMD (batch " + "/".join(map(str, sorted({r['batch'] for r in exact}))) + ")",
                  "first batch where CUDA wins", "CUDA speedup vs FAISS flat CPU", "first batch where CUDA wins"], rows)


def ablation_section(records):
    cuda = [r for r in records if r["engine"] == "native-cuda"]
    kernels = sorted({r.get("cuda_kernel", "auto") for r in cuda})
    if len(kernels) < 2:
        return None
    by = {(r.get("cuda_kernel", "auto"), r["rows"], r["dim"], r["batch"]): r for r in cuda}
    rows = []
    for key in sorted({(r["rows"], r["dim"], r["batch"]) for r in cuda}):
        cells = [f"{key[0]:,}", key[1], key[2]]
        for k in kernels:
            r = by.get((k,) + key)
            cells.append("—" if r is None else fmt(r["cuda_distance_ms_p50"]))
        rows.append(cells)
    return table(["rows", "dim", "batch"] + [f"{k} distance ms" for k in kernels], rows)


def approx_section(records):
    approx = sorted((r for r in records if r["kind"] == "approx"),
                    key=lambda r: (r["rows"], r["dim"], r["engine"], r["efSearch"], r["batch"]))
    groups = defaultdict(dict)
    for r in approx:
        groups[(r["rows"], r["dim"], r["engine"], r["efSearch"])][r["batch"]] = r
    rows = []
    for (n, d, e, ef), by_batch in groups.items():
        single = by_batch.get(1)
        big = by_batch[max(by_batch)]
        rows.append([f"{n:,}", d, e, ef, fmt(big["recall_at_10"], 4),
                     "—" if single is None else fmt(single["p50_ms"] * 1e3, 1),
                     "—" if single is None else fmt(single["p99_ms"] * 1e3, 1),
                     fmt(big["qps"], 0), fmt(big["build_s"], 2), fmt(big.get("index_mib"), 1)])
    return table(["rows", "dim", "engine", "efSearch", "recall@10", "p50 µs (batch 1)", "p99 µs (batch 1)",
                  f"queries/s (batch {max(r['batch'] for r in approx)})", "build s", "index MiB"], rows)


def memory_section(records):
    seen = {}
    for r in records:
        seen.setdefault((r["rows"], r["dim"], name(r)), r)
    rows = []
    for (n, d, e), r in sorted(seen.items()):
        rows.append([f"{n:,}", d, e, fmt(r["build_s"], 3), fmt(r.get("gpu_upload_s"), 3), fmt(r.get("index_mib"), 1),
                     fmt(r.get("gpu_index_mib"), 1), fmt(r.get("gpu_process_mib"), 0), fmt(r["peak_rss_mib"], 0)])
    return table(["rows", "dim", "engine", "build s", "GPU upload s", "host index MiB", "device index MiB",
                  "GPU process MiB (nvidia-smi)", "peak RSS MiB"], rows)


def transfer_section(path):
    rows, launch, device = [], None, None
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "device" in r:
            device = r["device"]
        elif r["measure"] == "empty_kernel_launch":
            launch = r["median_us"]
        else:
            rows.append([r["measure"], r["mib"], fmt(r["median_ms"]), fmt(r["gb_per_s"], 2)])
    text = f"Device: {device}. Median empty-kernel launch-to-completion: {launch:.1f} µs.\n\n"
    return text + table(["transfer", "MiB", "median ms", "GB/s"], rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="+", help="gpu_bench.py JSON Lines files")
    p.add_argument("--transfer", help="transfer-bench output (JSON Lines)")
    p.add_argument("--allow-emulator", action="store_true",
                   help="Keep records from the CPU emulator build (never use for published GPU numbers)")
    a = p.parse_args()
    records = load(a.results)
    emulated = [r for r in records if "emulator" in (r.get("gpu") or {}).get("name", "")]
    if emulated and not a.allow_emulator:
        raise SystemExit(f"{len(emulated)} records come from the CPU emulator, not a GPU; "
                         "remove them or pass --allow-emulator for a pipeline test")
    parts = ["## Environment\n", environment(records), "\n## Correctness of every measured setting\n",
             correctness_section(records), "\n## Exact search\n",
             "† A single call exceeded the warm-up limit, so the entry is one sample, not a percentile.\n",
             exact_section(records)]
    if any(r["engine"] == "native-cuda" for r in records):
        parts += ["\n## Where CUDA starts to win (p50 latency ratio, higher favors CUDA)\n", crossover_section(records),
                  "\n## CUDA time breakdown (medians, ms)\n", cuda_section(records)]
    ablation = ablation_section(records)
    if ablation:
        parts += ["\n## Distance-kernel ablation (median distance-kernel ms from CUDA events)\n", ablation]
    if any(r["kind"] == "approx" for r in records):
        parts += ["\n## Approximate search (HNSW), reported separately from exact search\n", approx_section(records)]
    parts += ["\n## Indexing time and memory\n", memory_section(records)]
    if a.transfer:
        parts += ["\n## Host-device transfers\n", transfer_section(a.transfer)]
    print("\n".join(parts))


if __name__ == "__main__":
    main()
