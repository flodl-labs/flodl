#!/usr/bin/env bash
# Run flodl (Rust) and PyTorch (Python) benchmarks, then compare.
#
# Usage: benchmarks/run.sh [OPTIONS] [-- BENCH_ARGS]
#
# Options:
#   --cpu              CPU-only mode (no CUDA)
#   --rounds N         Number of interleaved rounds (default: 1)
#                      Each round runs the full Rust suite then the full Python
#                      suite. Alternating distributes thermal drift, clock
#                      changes, and background noise equally across frameworks.
#   --lock-clocks F    Lock GPU clocks to F MHz before benchmarking and
#                      unlock after. Prevents boost clock variance at the
#                      cost of peak throughput. Use base clock for stability
#                      (e.g., 2407 for RTX 5060 Ti).
#                      When omitted (and not WSL), auto-detects the GPU's
#                      default applications clock and locks to that.
#   --warmup-secs S    GPU warmup duration in seconds (default: 10)
#   --output FILE      Write the comparison report to FILE (with metadata header)
#   --tier1|--tier2    Filter benchmarks by tier
#   --optim            Run only the optimizer-step benchmarks
#   --bench NAME       Run a single benchmark
#   --resume RUN       Continue an interrupted run (its directory name under
#                      runs/, or 'latest'). Each framework's pass of a round
#                      is kept once it completes, so stopping a run loses at
#                      most the pass in progress. The run's own settings are
#                      reused; the sources must be the ones it started with.
#
# Each benchmark internally runs 1 warmup + 3 measured runs (each with
# 3 warmup + 20 measured epochs). The best run's median is reported.
# With --rounds N, results are merged across rounds for robust statistics:
# σ = scaled MAD (Median Absolute Deviation × 1.4826) of the N best-run
# medians — σ-equivalent for normal data, robust to OS/GC outliers.
#
# For publication: --rounds 10 --lock-clocks <base_freq>
# Expects to run inside the bench Docker container.

# --- fdl schema handshake ---
# Emit the CLI surface as JSON when probed by flodl-cli. Must fire before
# `set -euo pipefail` and any real work so `fdl bench --help` stays fast.
# Shape matches flodl-cli::config::Schema — see flodl-cli/src/schema_cache.rs.
if [ "${1:-}" = "--fdl-schema" ]; then
    cat <<'JSON'
{
  "options": {
    "cpu":         { "type": "bool",   "description": "CPU-only mode (no CUDA)" },
    "rounds":      { "type": "int",    "description": "Number of interleaved rounds", "default": 1 },
    "lock-clocks": { "type": "int",    "description": "Lock GPU clocks to this frequency (MHz); on WSL2 the host locks instead" },
    "warmup-secs": { "type": "int",    "description": "GPU warmup duration in seconds",                "default": 10 },
    "output":      { "type": "path",   "description": "Write the comparison report to FILE" },
    "tier1":       { "type": "bool",   "description": "Run only tier-1 (standard architectures)" },
    "tier2":       { "type": "bool",   "description": "Run only tier-2 (graph-builder architectures)" },
    "optim":       { "type": "bool",   "description": "Run only the optimizer-step benchmarks" },
    "bench":       { "type": "string", "description": "Run a single benchmark by name" },
    "resume":      { "type": "string", "description": "Continue an interrupted run (its directory name under runs/, or 'latest'), skipping the passes it already finished" },
    "promote":     { "type": "string", "description": "Copy a finished run (its directory name under runs/, or 'latest') into published/, where results are committed. Runs nothing" }
  }
}
JSON
    exit 0
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE="$(dirname "$SCRIPT_DIR")"

# --- Parse arguments ---
CPU_MODE=0
ROUNDS=1
LOCK_CLOCKS=""
WARMUP_SECS=10
# Every run gets its own directory under runs/ (gitignored). Results
# meant to be kept are copied to published/ (committed) by --promote, so
# a run never overwrites or deletes anything that was published.
RUNS_DIR="$SCRIPT_DIR/runs"
PUBLISHED_DIR="$SCRIPT_DIR/published"
KEEP_RUNS=10
OUTPUT_FILE=""
PROMOTE=""
RESUME=""
PASS_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --cpu)
            CPU_MODE=1
            shift
            ;;
        --rounds)
            ROUNDS="${2:?--rounds requires a number}"
            if ! [[ "$ROUNDS" =~ ^[0-9]+$ ]]; then
                echo "ERROR: --rounds expects a numeric value, got '$ROUNDS'" >&2
                exit 1
            fi
            shift 2
            ;;
        --lock-clocks)
            LOCK_CLOCKS="${2:?--lock-clocks requires a frequency in MHz}"
            if ! [[ "$LOCK_CLOCKS" =~ ^[0-9]+$ ]]; then
                echo "ERROR: --lock-clocks expects a numeric MHz value, got '$LOCK_CLOCKS'" >&2
                exit 1
            fi
            shift 2
            ;;
        --warmup-secs)
            WARMUP_SECS="${2:?--warmup-secs requires a number}"
            if ! [[ "$WARMUP_SECS" =~ ^[0-9]+$ ]]; then
                echo "ERROR: --warmup-secs expects a numeric value, got '$WARMUP_SECS'" >&2
                exit 1
            fi
            shift 2
            ;;
        --output)
            OUTPUT_FILE="${2:?--output requires a file path}"
            # resolve relative paths against workspace root
            [[ "$OUTPUT_FILE" != /* ]] && OUTPUT_FILE="$WORKSPACE/$OUTPUT_FILE"
            shift 2
            ;;
        --resume)
            RESUME="${2:?--resume requires a run name or 'latest'}"
            shift 2
            ;;
        --promote)
            PROMOTE="${2:?--promote requires a run name or 'latest'}"
            shift 2
            ;;
        --)
            shift
            PASS_ARGS+=("$@")
            break
            ;;
        *)
            PASS_ARGS+=("$1")
            shift
            ;;
    esac
done

# --- Promote a finished run and exit ---
if [ -n "$PROMOTE" ]; then
    if [ "$PROMOTE" = "latest" ]; then
        SRC=$(ls -1d "$RUNS_DIR"/*/ 2>/dev/null | sort | tail -1 || true)
        SRC="${SRC%/}"
    else
        SRC="$RUNS_DIR/$PROMOTE"
    fi
    if [ -z "$SRC" ] || [ ! -f "$SRC/report.txt" ]; then
        echo "ERROR: no finished run to promote (looked for ${SRC:-a run under $RUNS_DIR}/report.txt)" >&2
        exit 1
    fi
    # Name the set by what the report says it measured: date and commit.
    RUN_DATE=$(sed -n 's/^Date: *\([0-9-]*\).*/\1/p' "$SRC/report.txt" | head -1)
    RUN_COMMIT=$(sed -n 's/^Commit: *\([0-9a-f]*\).*/\1/p' "$SRC/report.txt" | head -1)
    DEST="$PUBLISHED_DIR/${RUN_DATE:-undated}-${RUN_COMMIT:-unknown}"
    if [ -e "$DEST" ]; then
        echo "ERROR: $DEST already exists; a published set is never overwritten" >&2
        exit 1
    fi
    if grep -q '^Commit:.*(dirty)' "$SRC/report.txt"; then
        echo "WARNING: this run measured uncommitted sources; its commit does not name them" >&2
    fi
    if grep -q '^cuBLAS:.*MISMATCH' "$SRC/report.txt"; then
        echo "WARNING: the two sides ran different cuBLAS builds; the deltas include the libraries" >&2
    fi
    if grep -q '^Rounds: *1 ' "$SRC/report.txt"; then
        echo "WARNING: this run has a single round; publication runs use 'fdl bench publish'" >&2
    fi
    if grep -q '^GPU:' "$SRC/report.txt" && ! grep -q 'Clocks locked' "$SRC/report.txt" \
        && ! grep -q 'CPU-only' "$SRC/report.txt"; then
        echo "WARNING: GPU clocks were not locked for this run (--lock-clocks MHz)" >&2
    fi
    mkdir -p "$PUBLISHED_DIR"
    cp -R "$SRC" "$DEST"
    echo "=== Promoted $(basename "$SRC") to $DEST ==="
    echo "    commit that directory to publish the raw data with the results"
    exit 0
fi

# What a run measures: the sources both sides are built from, committed
# or not. A resumed run must be measuring the same ones; a change
# elsewhere in the repository (documentation, another crate) is not one.
MEASURED=(flodl flodl-sys benchmarks/src benchmarks/python benchmarks/Cargo.toml benchmarks/run.sh)
source_id() {
    {
        for path in "${MEASURED[@]}"; do
            git -C "$WORKSPACE" rev-parse "HEAD:$path" 2>/dev/null || echo unknown
        done
        git -C "$WORKSPACE" diff HEAD -- "${MEASURED[@]}" 2>/dev/null
        git -C "$WORKSPACE" ls-files --others --exclude-standard -- "${MEASURED[@]}" 2>/dev/null
        # The lock is ignored by git, and it decides which dependency
        # versions the Rust side is built from.
        cksum 2>/dev/null < "$WORKSPACE/benchmarks/Cargo.lock" || echo no-lock
    } | cksum | tr ' ' '-'
}

# --- Resume an interrupted run: take its directory and its settings ---
RUN_DIR=""
if [ -n "$RESUME" ]; then
    if [ "$RESUME" = "latest" ]; then
        RUN_DIR=$(ls -1d "$RUNS_DIR"/*/ 2>/dev/null | sort | tail -1 || true)
        RUN_DIR="${RUN_DIR%/}"
    else
        RUN_DIR="$RUNS_DIR/$RESUME"
    fi
    if [ -z "$RUN_DIR" ] || [ ! -f "$RUN_DIR/run.conf" ]; then
        echo "ERROR: no run to resume (looked for ${RUN_DIR:-a run under $RUNS_DIR}/run.conf)" >&2
        exit 1
    fi
    if [ -f "$RUN_DIR/report.txt" ]; then
        echo "ERROR: $(basename "$RUN_DIR") already finished; its report is $RUN_DIR/report.txt" >&2
        exit 1
    fi
    PASS_ARGS=()
    RUN_SOURCE=""
    while IFS='=' read -r key value; do
        if [ "$key" = "rounds" ]; then ROUNDS="$value"; fi
        if [ "$key" = "cpu" ]; then CPU_MODE="$value"; fi
        if [ "$key" = "warmup_secs" ]; then WARMUP_SECS="$value"; fi
        if [ "$key" = "lock_clocks" ] && [ -z "$LOCK_CLOCKS" ]; then LOCK_CLOCKS="$value"; fi
        if [ "$key" = "source" ]; then RUN_SOURCE="$value"; fi
        if [ "$key" = "arg" ]; then PASS_ARGS+=("$value"); fi
    done < "$RUN_DIR/run.conf"
    if [ "$RUN_SOURCE" != "$(source_id)" ]; then
        echo "ERROR: the sources changed since $(basename "$RUN_DIR") started; its rounds" >&2
        echo "       would mix two versions of the code. Start a new run instead." >&2
        exit 1
    fi
    echo "=== Resuming $(basename "$RUN_DIR") ==="
fi

# PyTorch runs on the libraries its own wheel ships. The image's
# LD_LIBRARY_PATH (libtorch and the CUDA toolkit, there for the Rust side)
# outranks a wheel's RUNPATH, so an inherited value makes pip's libcublas load
# the toolkit's libcublasLt: a cuBLAS build PyTorch does not ship, and one
# that differs from the shipped build by tens of percent on some models.
pytorch() { env -u LD_LIBRARY_PATH python3 "$@"; }

if [ "$CPU_MODE" -eq 1 ]; then
    MODE="cpu"
    CARGO_FEATURES=""
    echo "=== Benchmark mode: CPU ==="
else
    MODE="cuda"
    CARGO_FEATURES="--features cuda"
    echo "=== Benchmark mode: CUDA ==="
fi
echo "    rounds: $ROUNDS"
echo "    warmup: ${WARMUP_SECS}s"
[ -n "$LOCK_CLOCKS" ] && echo "    clocks: ${LOCK_CLOCKS} MHz asked for"
echo ""

# --- Build ---
echo "=== Building flodl benchmarks (release, $MODE) ==="
cargo build --manifest-path "$SCRIPT_DIR/Cargo.toml" --release $CARGO_FEATURES 2>&1
echo ""

# --- cuBLAS parity ---
# Both sides must run the same cuBLAS for the comparison to be about the
# frameworks. Each side reports what its own process loaded. A libtorch built
# from source links the toolkit's cuBLAS, so a difference is possible by
# construction: it is reported, here and in the report, rather than refused.
BLAS_INFO=""
if [ "$CPU_MODE" -eq 0 ]; then
    FLODL_BLAS=$("$SCRIPT_DIR/target/release/flodl-bench" --loaded-blas 2>/dev/null \
        | xargs -r python3 "$SCRIPT_DIR/python/blas_id.py" || true)
    PYTORCH_BLAS=$(pytorch "$SCRIPT_DIR/python/blas_id.py" --pytorch 2>/dev/null || true)
    FLODL_BLAS_VER="${FLODL_BLAS%% *}"
    PYTORCH_BLAS_VER="${PYTORCH_BLAS%% *}"
    BLAS_INFO="cuBLAS:   flodl ${FLODL_BLAS_VER:-unknown} | PyTorch ${PYTORCH_BLAS_VER:-unknown}"
    if [ -z "$FLODL_BLAS_VER" ] || [ "$FLODL_BLAS_VER" != "$PYTORCH_BLAS_VER" ]; then
        BLAS_INFO="$BLAS_INFO | MISMATCH: the two sides run different cuBLAS builds"
        echo "WARNING: cuBLAS differs between the two sides; the comparison measures the libraries too"
    fi
    echo "=== $BLAS_INFO ==="
    echo "    flodl:   ${FLODL_BLAS#* }"
    echo "    PyTorch: ${PYTORCH_BLAS#* }"
    echo ""
fi

# --- Detect WSL ---
IS_WSL=0
if grep -qi 'microsoft\|wsl' /proc/version 2>/dev/null; then
    IS_WSL=1
fi

# --- Auto-detect GPU base clock (when not manually set and not WSL) ---
if [ -z "$LOCK_CLOCKS" ] && [ "$CPU_MODE" -eq 0 ] && [ "$IS_WSL" -eq 0 ] \
   && command -v nvidia-smi >/dev/null 2>&1; then
    # Try default applications clock first (works on most desktop GPUs)
    DETECTED=$(nvidia-smi --query-gpu=clocks.default_applications.graphics \
        --format=csv,noheader 2>/dev/null | grep -oP '\d+' | head -1 || true)

    # Fallback: the "Default Applications Clocks" block of the verbose
    # output. Only the line under that heading: the blocks are not
    # separated, and reading on reaches the card's maximum clock.
    if [ -z "$DETECTED" ]; then
        DETECTED=$(nvidia-smi -q -d CLOCK 2>/dev/null \
            | sed -n '/Default Applications Clocks/{n;p;}' \
            | grep -i 'Graphics' | grep -oP '\d+' | head -1 || true)
    fi

    if [ -n "$DETECTED" ]; then
        LOCK_CLOCKS="$DETECTED"
        echo "=== Auto-detected GPU base clock: ${LOCK_CLOCKS} MHz ==="
        echo ""
    else
        # Recent drivers no longer report a default applications clock.
        echo "=== No GPU base clock reported: clocks stay unlocked (--lock-clocks MHz sets one) ==="
        echo ""
    fi
fi

# --- Clock locking ---
# WSL2 shares the host GPU driver. Clock control must happen on the
# Windows side (see the README). Never call nvidia-smi
# -lgc/-rgc from WSL — the shim may reset the host-side lock.
CLOCKS_LOCKED=0
CLOCKS_EXTERNAL=0
cleanup_clocks() {
    if [ "$CLOCKS_LOCKED" -eq 1 ]; then
        echo ""
        echo "=== Unlocking GPU clocks ==="
        nvidia-smi -rgc 2>/dev/null || true
        CLOCKS_LOCKED=0
    fi
}
trap cleanup_clocks EXIT

# Whether the idle card is pinned: five readings half a second apart, all
# within 1% of the first, and between 80% and 101% of the frequency asked
# for. An unpinned card drops to a fraction of its clock when idle. A
# pinned one holds a steady clock, which is not always the one asked for:
# an RTX 5060 Ti pinned at 3090 MHz idles at 2775. The clock it holds is
# left in CLOCK_HELD.
CLOCK_READINGS=""
CLOCK_HELD=""
clocks_pinned_near() {
    local want="$1" got first="" i
    CLOCK_READINGS=""
    CLOCK_HELD=""
    for i in 1 2 3 4 5; do
        got=$(nvidia-smi --query-gpu=clocks.gr --format=csv,noheader,nounits 2>/dev/null \
            | head -1 | grep -oE '[0-9]+' | head -1 || true)
        CLOCK_READINGS="$CLOCK_READINGS${got:-?} "
        [ -n "$got" ] || return 1
        [ -n "$first" ] || first="$got"
        if [ $((got * 100)) -lt $((want * 80)) ] || [ $((got * 100)) -gt $((want * 101)) ] \
            || [ $((got * 100)) -lt $((first * 99)) ] || [ $((got * 100)) -gt $((first * 101)) ]; then
            return 1
        fi
        sleep 0.5
    done
    CLOCK_HELD="$first"
    return 0
}

if [ -n "$LOCK_CLOCKS" ] && [ "$CPU_MODE" -eq 0 ]; then
    if [ "$IS_WSL" -eq 1 ]; then
        echo "=== GPU clocks managed by host (${LOCK_CLOCKS} MHz) ==="
        CLOCKS_EXTERNAL=1
    else
        echo "=== Locking GPU clocks to ${LOCK_CLOCKS} MHz ==="
        if nvidia-smi -lgc "$LOCK_CLOCKS","$LOCK_CLOCKS" 2>&1; then
            CLOCKS_LOCKED=1
        elif clocks_pinned_near "$LOCK_CLOCKS"; then
            # Locking takes root, which a container user does not have. A
            # lock set on the host shows as a clock that stays put while
            # the card is idle.
            echo "=== GPU clocks pinned on the host: ${LOCK_CLOCKS} MHz asked, ${CLOCK_HELD} MHz held at idle ==="
            CLOCKS_EXTERNAL=1
        else
            echo "WARNING: Could not lock GPU clocks, and the idle card is not holding a clock"
            echo "         near ${LOCK_CLOCKS} MHz (idle readings: ${CLOCK_READINGS:-none})."
            echo "         Results may show higher variance."
            echo "         To lock them, on the host: sudo nvidia-smi -lgc ${LOCK_CLOCKS},${LOCK_CLOCKS}"
        fi
    fi
    echo ""
fi

# --- GPU warmup ---
if [ "$CPU_MODE" -eq 0 ]; then
    echo "=== GPU warmup (${WARMUP_SECS}s, stabilizing clocks + thermals) ==="
    pytorch -c "
import torch, time
if torch.cuda.is_available():
    d = torch.device('cuda')
    a = torch.randn(4096, 4096, device=d)
    t0 = time.time()
    while time.time() - t0 < ${WARMUP_SECS}:
        a = a @ a
        torch.cuda.synchronize()
    del a
    torch.cuda.empty_cache()
    print(f'  GPU warm ({time.time()-t0:.0f}s matmul burst)')
else:
    print('  no CUDA, skipping')
" 2>&1
    echo ""
fi

# --- Per-run directory (in workspace so it survives container exit) ---
if [ -z "$RUN_DIR" ]; then
    RUN_DIR="$RUNS_DIR/$(date +%Y-%m-%d-%H-%M-%S)"
    mkdir -p "$RUN_DIR"
    # The settings a resumed run takes back.
    {
        echo "rounds=$ROUNDS"
        echo "cpu=$CPU_MODE"
        echo "warmup_secs=$WARMUP_SECS"
        echo "lock_clocks=$LOCK_CLOCKS"
        echo "source=$(source_id)"
        for arg in "${PASS_ARGS[@]+"${PASS_ARGS[@]}"}"; do
            echo "arg=$arg"
        done
    } > "$RUN_DIR/run.conf"
fi
ROUND_DIR="$RUN_DIR/rounds"
mkdir -p "$ROUND_DIR"
if [ "$CLOCKS_LOCKED" -eq 1 ] || [ "$CLOCKS_EXTERNAL" -eq 1 ]; then
    SESSION_CLOCKS="locked"
else
    SESSION_CLOCKS="unlocked"
fi
echo "$(date -u +"%Y-%m-%d %H:%M UTC") clocks=$SESSION_CLOCKS" >> "$RUN_DIR/sessions.log"
SESSIONS=$(wc -l < "$RUN_DIR/sessions.log" | tr -d ' ')
echo "=== Run data: $RUN_DIR ==="
echo ""

# --- Interleaved rounds ---
# Alternate which framework runs first each round to eliminate systematic
# thermal/cache bias. Odd rounds: Rust first. Even rounds: Python first.
# A pass writes to a .part file and takes its name when it completes, so
# an interrupted pass leaves nothing a resumed run would count.
run_rust_round() {
    local out="$ROUND_DIR/flodl_r${1}.json"
    if [ -s "$out" ]; then
        echo "--- flodl (Rust) round $1: done in an earlier session ---"
        echo ""
        return 0
    fi
    echo "--- flodl (Rust) round $1 ---"
    "$SCRIPT_DIR/target/release/flodl-bench" --json \
        "${PASS_ARGS[@]+"${PASS_ARGS[@]}"}" \
        > "$out.part" 2>/dev/stderr
    mv "$out.part" "$out"
    echo ""
}

run_python_round() {
    local out="$ROUND_DIR/pytorch_r${1}.json"
    if [ -s "$out" ]; then
        echo "--- PyTorch (Python) round $1: done in an earlier session ---"
        echo ""
        return 0
    fi
    echo "--- PyTorch (Python) round $1 ---"
    cd "$SCRIPT_DIR/python"
    if [ "$CPU_MODE" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES="" pytorch run_all.py --json \
            "${PASS_ARGS[@]+"${PASS_ARGS[@]}"}" \
            > "$out.part" 2>/dev/stderr
    else
        pytorch run_all.py --json \
            "${PASS_ARGS[@]+"${PASS_ARGS[@]}"}" \
            > "$out.part" 2>/dev/stderr
    fi
    mv "$out.part" "$out"
    echo ""
}

for ((r=1; r<=ROUNDS; r++)); do
    echo "=============================================="
    if (( r % 2 == 1 )); then
        echo "=== Round $r/$ROUNDS (Rust first) ==="
    else
        echo "=== Round $r/$ROUNDS (Python first) ==="
    fi
    echo "=============================================="
    echo ""

    if (( r % 2 == 1 )); then
        run_rust_round "$r"
        run_python_round "$r"
    else
        run_python_round "$r"
        run_rust_round "$r"
    fi
done

# --- Merge rounds ---
cd "$SCRIPT_DIR/python"

if [ "$ROUNDS" -eq 1 ]; then
    # Single round: use files directly
    cp "$ROUND_DIR/flodl_r1.json" "$RUN_DIR/flodl.json"
    cp "$ROUND_DIR/pytorch_r1.json" "$RUN_DIR/pytorch.json"
else
    echo "=== Merging $ROUNDS rounds ==="
    python3 merge_rounds.py "$ROUND_DIR"/flodl_r*.json > "$RUN_DIR/flodl.json"
    python3 merge_rounds.py "$ROUND_DIR"/pytorch_r*.json > "$RUN_DIR/pytorch.json"
    echo ""
fi

# --- Compare ---
COMPARISON_HEADER="=== Comparison ($MODE, $ROUNDS round$([ "$ROUNDS" -gt 1 ] && echo 's' || true)) ==="

REPORT_FILE="$RUN_DIR/report.txt"

# Collect metadata for the report header.
FLODL_VERSION=$(cargo metadata --manifest-path "$WORKSPACE/flodl/Cargo.toml" --no-deps --format-version 1 2>/dev/null \
    | python3 -c "import sys,json; print(json.load(sys.stdin)['packages'][0]['version'])" 2>/dev/null || echo "unknown")
PYTORCH_VERSION=$(pytorch -c "import torch; print(torch.__version__)" 2>/dev/null || echo "unknown")
RUSTC_VERSION=$(rustc --version 2>/dev/null || echo "unknown")
COMMIT_SHA=$(git -C "$WORKSPACE" rev-parse --short HEAD 2>/dev/null || echo "unknown")
# A report from uncommitted sources says so: its commit does not name
# the code that was measured.
if [ -n "$(git -C "$WORKSPACE" status --porcelain 2>/dev/null || true)" ]; then
    COMMIT_SHA="$COMMIT_SHA (dirty)"
fi
BENCH_DATE=$(date -u +"%Y-%m-%d %H:%M UTC")

if [ "$CPU_MODE" -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | xargs)
    DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | xargs)
    CUDA_VERSION=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | xargs)
    CUDA_RT=$(pytorch -c "import torch; print(torch.version.cuda)" 2>/dev/null || echo "unknown")
    GPU_INFO="GPU:      $GPU_NAME | Driver $DRIVER_VERSION | CUDA $CUDA_RT"
    # A run is reported as locked when every one of its sessions was.
    if grep -q 'clocks=unlocked' "$RUN_DIR/sessions.log"; then
        :
    elif [ "$CLOCKS_LOCKED" -eq 1 ]; then
        GPU_INFO="$GPU_INFO | Clocks locked at ${LOCK_CLOCKS} MHz"
    elif [ "$CLOCKS_EXTERNAL" -eq 1 ]; then
        GPU_INFO="$GPU_INFO | Clocks locked at ${LOCK_CLOCKS} MHz (host, ${CLOCK_HELD} MHz held at idle)"
    fi
else
    GPU_INFO="GPU:      CPU-only"
fi

{
    echo "flodl Benchmark Report"
    echo "======================"
    echo ""
    echo "Date:     $BENCH_DATE"
    echo "Commit:   $COMMIT_SHA"
    echo "flodl:    v$FLODL_VERSION"
    echo "PyTorch:  $PYTORCH_VERSION"
    echo "Rust:     $RUSTC_VERSION"
    echo "$GPU_INFO"
    [ -n "$BLAS_INFO" ] && echo "$BLAS_INFO"
    echo "Rounds:   $ROUNDS | Warmup: ${WARMUP_SECS}s"
    [ "$SESSIONS" -gt 1 ] && echo "Sessions: $SESSIONS (the run was stopped and resumed)"
    echo ""
    echo "$COMPARISON_HEADER"
    python3 compare.py "$RUN_DIR/flodl.json" "$RUN_DIR/pytorch.json"
} > "$REPORT_FILE"

sed -n '/^=== Comparison/,$p' "$REPORT_FILE"
echo ""
echo "=== Report saved to $REPORT_FILE ==="
if [ -n "$OUTPUT_FILE" ]; then
    cp "$REPORT_FILE" "$OUTPUT_FILE"
    echo "=== Copied to $OUTPUT_FILE ==="
fi
echo "    keep it with: fdl bench --promote $(basename "$RUN_DIR")"

# Keep the most recent runs only. Published results live elsewhere.
ls -1d "$RUNS_DIR"/*/ 2>/dev/null | sort -r | tail -n +$((KEEP_RUNS + 1)) | while IFS= read -r old; do
    rm -rf "$old"
done
