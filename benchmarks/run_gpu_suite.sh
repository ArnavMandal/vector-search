#!/usr/bin/env bash
# Build, verify, profile and benchmark the CUDA backend on a machine with an NVIDIA GPU.
#
#   benchmarks/run_gpu_suite.sh STEP [OUT_DIR]
#
# Steps (run in order; each appends its logs to OUT_DIR, default ./gpu-results):
#   env        Record GPU, driver, toolkit and CPU details
#   build      CMake build with CUDA, saving ptxas register/shared-memory usage
#   test       CTest suite, including the CUDA equality tests
#   sanitize   compute-sanitizer memcheck, racecheck, initcheck and synccheck
#   transfer   Pageable vs pinned bandwidth and kernel launch latency
#   profile    Nsight Systems and Nsight Compute, if present and permitted
#   quick      Benchmark grid at 10K and 100K rows
#   full       Benchmark grid at 10K, 100K and 1M rows (resumes after quick)
#   ablation   Distance-kernel comparison (naive, rowwarp, tiled)
#   report     Render Markdown tables from everything measured
#   all        Every step above in order
set -euo pipefail
STEP=${1:?usage: run_gpu_suite.sh STEP [OUT_DIR]}
OUT=$(realpath -m "${2:-gpu-results}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD="$ROOT/build/cuda"
PY=${PYTHON:-python3}
mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$BUILD${PYTHONPATH:+:$PYTHONPATH}"

step_env() {
  {
    nvidia-smi || true
    nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv || true
    nvcc --version || true
    cmake --version | head -1
    for tool in ncu nsys compute-sanitizer; do echo "$tool: $(command -v $tool || echo missing)"; done
    lscpu || sysctl -a 2>/dev/null | grep machdep.cpu || true
    free -g || true
    git rev-parse HEAD
  } 2>&1 | tee "$OUT/environment.txt"
}

step_build() {
  local arch
  arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
  cmake -S . -B "$BUILD" -DVS_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
        ${arch:+-DCMAKE_CUDA_ARCHITECTURES=$arch} -DPython3_EXECUTABLE="$(command -v "$PY")"
  # ptxas -v prints registers and shared memory per kernel, the inputs to occupancy.
  cmake --build "$BUILD" -j"$(nproc 2>/dev/null || echo 4)" 2>&1 | tee "$OUT/build.log"
  grep -E "ptxas info|Compiling entry|Function properties" "$OUT/build.log" > "$OUT/ptxas.txt" || true
}

step_test() {
  ctest --test-dir "$BUILD" --output-on-failure 2>&1 | tee "$OUT/ctest.txt"
  "$BUILD/test-gpu" 2>&1 | tee "$OUT/test-gpu.txt"
}

step_sanitize() {
  if ! command -v compute-sanitizer >/dev/null; then
    echo "compute-sanitizer not found" | tee "$OUT/sanitizer.txt"; return
  fi
  : > "$OUT/sanitizer.txt"
  for tool in memcheck racecheck initcheck synccheck; do
    echo "=== $tool" | tee -a "$OUT/sanitizer.txt"
    VS_GPU_TEST_QUICK=1 compute-sanitizer --tool "$tool" --error-exitcode 99 "$BUILD/test-gpu" 2>&1 \
      | tail -5 | tee -a "$OUT/sanitizer.txt" || echo "$tool exit code $?" | tee -a "$OUT/sanitizer.txt"
  done
}

step_transfer() {
  "$BUILD/transfer-bench" | tee "$OUT/transfer.jsonl"
}

step_profile() {
  cat > "$OUT/profile_workload.py" <<'EOF'
import numpy as np, vector_search as vs
rng = np.random.default_rng(0)
rows = rng.standard_normal((1_000_000, 128), dtype=np.float32)
index = vs.Index(rows); index.to_gpu()
for batch in (1, 256):
    q = rng.standard_normal((batch, 128), dtype=np.float32)
    for _ in range(3):
        index.search(q, k=10, backend="cuda")
EOF
  if command -v nsys >/dev/null; then
    nsys profile -o "$OUT/nsys" --force-overwrite true --stats=true "$PY" "$OUT/profile_workload.py" \
      > "$OUT/nsys.txt" 2>&1 || echo "nsys failed (exit $?)" >> "$OUT/nsys.txt"
  else
    echo "nsys not installed" > "$OUT/nsys.txt"
  fi
  if command -v ncu >/dev/null; then
    # Section names are stable across recent Nsight Compute releases.
    ncu --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis --section LaunchStats \
        -k "regex:distance|select|merge" -c 12 "$PY" "$OUT/profile_workload.py" \
        > "$OUT/ncu.txt" 2>&1 || echo "ncu failed (exit $?); on hosted notebooks this is usually ERR_NVGPUCTRPERM" >> "$OUT/ncu.txt"
  else
    echo "ncu not installed" > "$OUT/ncu.txt"
  fi
  tail -3 "$OUT/nsys.txt" "$OUT/ncu.txt"
}

bench() { "$PY" benchmarks/gpu_bench.py --output "$OUT/bench.jsonl" "$@"; }

step_quick() { bench --rows 10000 100000; }
step_full() { bench --rows 10000 100000 1000000; }
step_ablation() {
  "$PY" benchmarks/gpu_bench.py --output "$OUT/ablation.jsonl" --engines native-cuda \
    --cuda-kernels naive rowwarp tiled --rows 100000 1000000 --dims 128 768 --time-budget 5
}

step_report() {
  local inputs=("$OUT/bench.jsonl")
  [ -s "$OUT/ablation.jsonl" ] && inputs+=("$OUT/ablation.jsonl")
  local transfer=()
  [ -s "$OUT/transfer.jsonl" ] && transfer=(--transfer "$OUT/transfer.jsonl")
  "$PY" benchmarks/gpu_report.py "${inputs[@]}" "${transfer[@]}" | tee "$OUT/report.md"
}

case "$STEP" in
  all) for s in env build test sanitize transfer profile quick full ablation report; do "step_$s"; done ;;
  env|build|test|sanitize|transfer|profile|quick|full|ablation|report) "step_$STEP" ;;
  *) echo "unknown step: $STEP" >&2; exit 2 ;;
esac
