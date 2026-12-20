# flodl Benchmark Suite

Head-to-head comparison of flodl (Rust) and PyTorch (Python) on identical
model architectures. Both frameworks use the same libtorch C++ backend --
the benchmarks measure framework overhead, not kernel speed.

## Quick start

```bash
fdl bench                        # CUDA benchmarks (all tiers)
fdl bench cpu                    # CPU-only
fdl bench --tier1                # tier 1 only
fdl bench --optim                # optimizer-step benchmarks only
fdl bench --bench mlp            # single benchmark
```

Everything runs in Docker. No local Rust or Python required. Full option
list: `fdl bench --help` (auto-populated from `run.sh --fdl-schema`).

## Publication mode

```bash
fdl bench publish --lock-clocks 2407
```

The `publish` preset sets `--rounds 10 --warmup-secs 15`; override any
flag on the command line (e.g. `--rounds 20 --output …`).

This enables the full methodology designed for reproducible, publishable
results:

- **Interleaved rounds** -- alternates which framework runs first each round
  (odd: Rust first, even: Python first) to distribute thermal drift and
  background noise equally
- **GPU clock locking** -- pins the GPU to the frequency given with
  `--lock-clocks`, eliminating boost clock variance. Older drivers report a
  base clock that is used when the flag is absent; recent ones do not, and
  the run then says the clocks stay unlocked
- **Extended warmup** -- 15-second GPU matmul burst before any measurement to
  stabilize thermals
- **Multi-round statistics** -- each round's best-run median becomes one sample;
  the final reported median is the median of those samples, with standard
  deviation across rounds

### Stopping and resuming

A publication run takes hours. It can be stopped with Ctrl-C and
continued later:

```bash
fdl bench --resume latest         # or the run's directory name under runs/
```

Each framework's pass of a round is kept once it completes, so stopping
loses at most the pass in progress. The resumed run reuses the settings
it started with (rounds, warmup, filters), warms the GPU up again, skips
the passes already done and writes the report when the last one
finishes. The report says how many sessions the run took.

A run is refused if the measured sources changed since it started
(`flodl/`, `flodl-sys/`, the benchmark code, committed or not, and
`benchmarks/Cargo.lock`, which pins the dependencies): its
rounds would mix two versions of the code. Anything else in the
repository may change in between. Clocks locked from the host are the
host's to lock again before resuming, and the report says the clocks
were locked only when they were in every session.

### Locking the clocks

Locking takes root, and the run's container works as your own user, so
on Linux the lock is set on the host and the run checks it:

```bash
sudo nvidia-smi -lgc 3090,3090        # lock, on the host
fdl bench publish --lock-clocks 3090
sudo nvidia-smi -rgc                  # unlock, when done
```

Before it warms up, the run reads the card's clock a few times while it
is idle. An unlocked card drops to a fraction of its clock; a locked one
holds a steady clock, which is not always the one asked for (an RTX 5060
Ti locked at 3090 MHz idles at 2775). When the readings are steady and
within 80% of `--lock-clocks`, the report records the lock with the clock
the card held. Otherwise the run says so, prints what it read, and
continues unlocked.

A lock is a ceiling, not a guarantee. Under a sustained heavy load the
card runs at its power limit, and that sets the clock: the same RTX 5060
Ti sits near 2470 MHz at 180 W. What the lock removes is the clock
dropping between light steps, which is where run-to-run variance comes
from. Both sides of a comparison run under the same limit, in
interleaved rounds.

### WSL2

WSL2's `nvidia-smi` is a shim that cannot lock GPU clocks, and a lock set
from Windows applies to WSL2 workloads. To publish from WSL2, lock the
clocks on the Windows host (`nvidia-smi -lgc <MHz>,<MHz>` from an admin
prompt), pass the same value as `--lock-clocks` so the report records it,
and unlock afterwards (`nvidia-smi -rgc`). The reference results are
produced on native Linux.

### Keeping a run

Every run writes to its own directory, `runs/<timestamp>/` (per-round JSON,
the merged results and the report). That directory is gitignored and the
ten most recent runs are kept, so running the suite never touches results
that were published.

```bash
fdl bench promote                 # copy the latest run into published/
fdl bench --promote <timestamp>   # or a specific one
```

The published set is named by the date and commit in its report, is never
overwritten, and is meant to be committed with the results it backs. The
step warns when the run was a single round, had unlocked GPU clocks,
measured uncommitted sources, or ran the two sides on different cuBLAS
builds.

## Measurement methodology

### Per-benchmark structure

Each benchmark consists of multiple **runs**. The first run is a warmup
(discarded). The remaining runs are measured.

Each run:
1. **3 warmup epochs** -- populate caches, trigger cuDNN autotuning
2. **20 measured epochs** -- timed individually with `gpu_synchronize()`
   barriers

The **best run** (lowest median across its 20 epochs) is reported. This
filters process-level noise (GC pauses, scheduling jitter) while preserving
intra-run variance.

### Multi-round aggregation

With `--rounds N`, the entire Rust+Python suite runs N times in alternating
order. For each benchmark:

- Each round contributes one best-run median
- The final median is the **median of N best-run medians**
- The uncertainty of a delta is the spread of the N per-round deltas

This gives N independent measurements that are robust to thermal transients
and framework warm-up effects.

### VRAM measurement

Peak VRAM is reset **after** the warmup run to exclude cuDNN autotuning
workspace and JIT compilation buffers. Two metrics are reported:

- **alloc** -- peak active tensor bytes (`torch.cuda.max_memory_allocated()` /
  `gpu_peak_active_bytes()`)
- **reserved** -- peak allocator pool reservation
  (`torch.cuda.max_memory_reserved()` / `gpu_peak_reserved_bytes()`)

Both frameworks use the same libtorch caching allocator, so the numbers are
directly comparable.

### Statistical reporting

The comparison prints four tables, one per thing measured.

**Training throughput** and **optimizer step** share these columns:

| Column | Meaning |
|--------|---------|
| tensors | Number of parameter tensors. With the step time it says how launch-heavy a row is: many small tensors and a short step is where framework overhead shows |
| PyTorch / flodl | Median time of one step (best-run median, divided by the steps per epoch) |
| delta | flodl against PyTorch, negative = flodl faster, with its uncertainty in points |
| verdict | `flodl faster`, `PyTorch faster`, or `within noise` when the delta is less than 2 sigma |

With `--rounds`, sigma is the uncertainty of the delta itself: each
round runs both sides back to back and gives one delta, and sigma is
the scaled MAD of those. A side whose rounds sit at two levels then
widens the uncertainty only as far as it moves the gap. A single-round
run has no pairs and combines the scaled MAD of each side's best-run
medians instead. Either way there is a floor of 0.5% of the PyTorch
time, so a handful of identical samples cannot make any difference look
real.

**PyTorch as usually written** lists the rows where the usual way of
writing the step in PyTorch is not its fastest, with both PyTorch times
and flodl's. See [The PyTorch side](#the-pytorch-side).

**Memory** reports peak allocated and reserved VRAM for each side.

No loss is reported. The rows exist to time a step, and most train on a
fixed set of random batches, which a model memorises: the loss then
ends on a cliff (from about 0.1 to 0.0004 within a few epochs on
`resnet20`), and where a run stands on it at its last epoch is rounding
noise, the same within one framework as between two. The raw result
files keep the value each run ended on.

### Where a step's time goes

`FLODL_BENCH_PROF=1 fdl bench` adds one line per measured run, on both
sides:

```
[prof] step 1.051 ms, readback wait 0.287 ms (27%), host 0.764 ms
```

Every training step ends by reading the loss back, which is where the
host blocks until the device has caught up. The wait is the device
still working; the rest is the host issuing the step. A row that waits
most of its step is device-bound, and both frameworks then time the
same kernels. A row that barely waits is host-bound, which is where the
frameworks themselves differ. The switch only prints: it does not
change what is measured or reported.

## Benchmark tiers

### Tier 1 -- Baseline patterns

Pure module + optimizer throughput. These are standard architectures that both
frameworks express naturally.

| Benchmark | Architecture | What it measures |
|-----------|-------------|------------------|
| `mlp` | 5 Linear layers (1024 -> 2048 x3 -> 1024) with GELU and LayerNorm | Matmul + activation + Adam throughput |
| `convnet` | 3x Conv2d + MaxPool + 2x Linear | Conv + pooling + mixed pipeline |
| `gru_seq` | GRUCell unrolled over 50 timesteps | Per-timestep RNN overhead |
| `transformer` | Embedding + encoder layers (attention, feed-forward, LayerNorm) + projection | Attention throughput |
| `lstm_seq` | Multi-layer LSTM + output projection | Fused recurrent kernels, comparable to `gru_seq` |
| `conv_autoenc` | Conv2d encoder + ConvTranspose2d decoder | Transposed convolution throughput |
| `resnet20` | ResNet-20 on 32x32 inputs, batch 64, SGD with momentum and weight decay | The launch-heavy case: 65 small tensors and a step of a few ms |

### The PyTorch side

The training table compares flodl with PyTorch written the fastest way
known for each row, so a delta there is about the frameworks. Two
choices change a PyTorch step by more than noise, and neither is the
one most code makes:

- **The Adam kernel.** PyTorch's Adam has three and uses `foreach` by
  default, one batched call over all parameter tensors. On large tensors
  `fused=True` is faster: 28% of the whole step on `mlp`, 23% on
  `residual_tower`, 5% on `transformer`. On small tensors the default
  wins, by up to 37% (`gated_routing`). flodl's Adam picks per tensor by
  size, so there is nothing to choose.
- **The attention module.** `nn.MultiheadAttention` copies the packed
  query/key/value projection into a new layout and moves to a
  sequence-first layout around the attention kernel, copying again after
  it. Calling `F.scaled_dot_product_attention` on the projections
  directly skips both copies and runs 7 to 8% faster on `transformer`
  and `looped_transformer`. flodl's `MultiheadAttention` makes the
  direct call.

The rows these touch (`mlp`, `residual_tower`, `transformer`,
`looped_transformer`) run PyTorch both ways. The faster time goes in the
training table; the usual way goes in the second table, against flodl,
because it is what a user who writes `torch.optim.Adam(params)` and
`nn.MultiheadAttention` gets. Every other Adam row was timed with each
kernel and keeps the default, which is its fastest or within 1.5% of it,
apart from the two `_heavy` loop rows, which run `fused=True` only.

### Tier 2 -- Graph builder patterns

These use flodl's graph builder constructs. The PyTorch equivalents are
hand-written `nn.Module` subclasses -- the benchmark measures how much overhead
(if any) the declarative graph engine adds compared to manual Python wiring.

| Benchmark | Architecture | What it measures |
|-----------|-------------|------------------|
| `residual_tower` | 8 residual blocks with LayerNorm | `also()` residual connections |
| `gated_routing` | 8-expert soft gate with SoftmaxRouter | `gate()` mixture-of-experts |
| `iterative_refine` | Fixed 8-iteration refinement loop | `loop_body().for_n()` |
| `feedback_fixed` | 10-iteration loop (no adaptive halt) | Fixed loop overhead isolation |
| `loop_until`, `loop_until_heavy` | The `feedback_fixed` model, the loop ended by a condition read on the host each pass, after 10 passes | `until_cond`: one readback per pass |
| `loop_mask`, `loop_mask_heavy` | The same model, each row of the batch done on its own pass (4 to 16), the loop ending when all are | `until_mask`, and `compact()` where it is faster |
| `loop_depth` | The same model, the pass count set per step (4, 8, 12, 16 in turn) | `set_loop_iterations` |
| `looped_transformer` | One pre-norm transformer block applied 6 times, the embedded input re-added before each pass, a readout and a loss term after each | `loop_with`, `.using()`, per-pass traces |

#### How the loop rows are kept comparable

- **Same number of passes on both sides.** A condition that depends on
  the weights would stop each framework on a different pass, and the row
  would compare nothing. Every condition here is a real one, a tensor
  read each pass, arranged to end on a pass that does not depend on the
  weights. This is why there is no row with a learned halt.
- **Two sizes.** The plain rows are batch 128, width 512, one layer:
  bound by kernel launches, so the loop's own cost shows. The `_heavy`
  rows are batch 256, width 2048, three layers: bound by the body.
- **Each side's faster way to write a mask loop.** There are two: run
  every row and let the finished ones keep their state (`until_mask`;
  `torch.where` in PyTorch), or run the body on the rows not done yet
  (`.compact()`; `index_select` and `index_copy` in PyTorch). Each
  framework runs both and the faster is reported; the run prints both
  times. The first wins on the light size, the second on the heavy one,
  on both sides.
- **The optimizer kept out of it.** PyTorch's Adam runs with whichever
  kernel is faster at the row's size, the default on the light rows and
  `fused=True` on the heavy ones, where the default is about 7% slower.
  flodl picks per tensor size by itself. Without this the heavy rows
  would measure the optimizer.

### Optimizer step

The optimizer's `step()` alone, with no forward and no backward, on
ResNet-20's 65 parameter tensors and a fixed gradient. One row per
optimizer (`optim_sgd`, `optim_adam`, `optim_adamw`, `optim_rmsprop`,
`optim_adagrad`, `optim_nadam`, `optim_radam`), each with the settings a
user gets by default on both sides. The cost of a step on many small
tensors is all framework: the same elementwise updates, issued as a few
batched kernels or as a loop over tensors.

Adam and AdamW have a second row each, `optim_adam_fused` and
`optim_adamw_fused`, where PyTorch runs with `fused=True`. flodl's Adam
picks its kernel by tensor size, so the default rows compare what a
user gets on each side and the fused rows give PyTorch its fused kernel.

### Captured CUDA graph

Three of the rows above run a second time with the whole step (forward,
loss, backward, optimizer step) captured once into a CUDA graph and
replayed: `mlp_graph`, `gated_routing_graph` and `feedback_fixed_graph`.
flodl uses `gpu_graph_capture`, PyTorch `torch.cuda.graph` with
`Adam(capturable=True)`. Each step copies the batch into the graph's
static input and target, replays, and reads the loss back.

A replay runs no framework code, so these rows show what is left when
the host cost is gone: both sides issue the same kernels and the times
meet. The one remaining choice is the Adam kernel. flodl picks per
tensor by size inside a capture as it does outside. PyTorch is given
its faster kernel per row: the default on the two small models and
`fused=True` on `mlp`, where the default is nearly 50% slower. The rows
need a GPU and are skipped on CPU.

### Data pipeline

Every row above trains on batches generated once and left on the device,
so none of them measures loading, augmentation or transfer. These rows
do: full epochs of CIFAR-10 at batch 128, with a random crop (4 pixels
of padding) and a random mirror drawn per sample. They need a GPU and
the CIFAR-10 binary files, read from `$FLODL_BENCH_CIFAR` or
`ddp-bench/data/cifar10` (any `fdl ddp-bench --model resnet` run stages
them).

| Row | flodl | PyTorch |
|-----|-------|---------|
| `cifar_static`, `cifar_light_static` | The same augmented batches every epoch, already on the device: no data work | The same |
| `cifar_resident`, `cifar_light_resident` | The default `DataLoader`, which keeps a dataset that fits in VRAM there and augments on the device | The dataset as one tensor on the GPU, a random permutation, the same augmentation written as tensor code |
| `cifar_streaming`, `cifar_light_streaming` | The same loader with `.streaming()`: a background thread gathers each batch on the host and uploads it through pinned memory | A `Dataset` going through PIL and torchvision transforms, a `DataLoader` with pinned memory and a non-blocking transfer; run with 0 (its default), 4, 8 and 16 workers, the fastest reported |
| `loader_resident`, `loader_streaming` | The two loaders with no model behind them | The same |

The `cifar_*` rows train ResNet-20, which takes about 7 ms of GPU time
per step: both pipelines deliver a batch faster than that, so the model
is the limit and the rows show parity. The `cifar_light_*` rows train
two strided convolutions and a linear layer, which the GPU finishes in
well under a millisecond: there the pipeline sets the step time. The
`loader_*` rows give the rate each loader can sustain alone, which is
what a model would have to exceed before its loader held it back.

Read the streaming rows for what they are. The two sides follow their
own documented path, and those paths do different work: flodl gathers
tensors parsed once and augments on the GPU, which the model then
shares; PyTorch's workers convert each image to PIL and augment on the
CPU. CIFAR needs no image decoding, so nothing here says how either
side fares on JPEG data. And flodl's streaming loader spends free VRAM
on prefetched batches: several hundred megabytes more than PyTorch on
these rows.

## Project structure

```
benchmarks/
  src/
    main.rs          -- CLI entry point, tier dispatch
    harness.rs       -- Timing, warmup, VRAM tracking, JSON output
    tier1/           -- Rust benchmarks (mlp, convnet, gru_seq, resnet20, ...)
    tier2/           -- Rust benchmarks (residual_tower, gated_routing, ...)
    optim/           -- Optimizer-step benchmarks
  python/
    run_all.py       -- CLI entry point (mirrors main.rs)
    harness.py       -- Python harness (mirrors harness.rs)
    compare.py       -- Comparison tables (throughput, optimizer step, memory)
    merge_rounds.py  -- Multi-round aggregation
    blas_id.py       -- Which cuBLAS a side actually loaded
    tier1/           -- Python benchmarks
    tier2/           -- Python benchmarks
    optim/           -- Optimizer-step benchmarks
  run.sh             -- Orchestrator: build, warmup, interleave, merge, compare
  runs/<timestamp>/  -- One directory per run: rounds, merged JSON, report (gitignored)
  published/         -- Promoted runs: the raw data behind published results (committed)
```

## Harness parity

The Rust and Python harnesses are structurally identical:

- Same run/epoch/warmup structure
- Same best-of-N selection logic
- Same VRAM reset timing (after warmup run)
- Same JSON output schema
- Same `gpu_synchronize()` barriers at measurement boundaries
- Same cuDNN benchmark mode (`torch.backends.cudnn.benchmark = True` /
  `set_cudnn_benchmark(true)`)

This ensures the comparison measures framework overhead, not harness
differences.

### Library parity

Matrix products run in cuBLAS, and two builds of it can differ by tens of
percent on a single model (12.8.3 against 12.8.4 on an RTX 5060 Ti: from
10% faster to 45% slower, depending on the benchmark). The comparison is
therefore only about the frameworks when both sides load the same build.

PyTorch runs with `LD_LIBRARY_PATH` unset, on the libraries its own wheel
ships, which is what a `pip install torch` user gets. The image sets that
variable for the Rust side, and it outranks a wheel's `RUNPATH`: inherited,
it made PyTorch's cuBLAS load the CUDA toolkit's `libcublasLt` instead of
its own.

Each side then reports the cuBLAS its process actually loaded, read from
the process itself, and the report header carries both:

```
cuBLAS:   flodl 12.8.4 | PyTorch 12.8.4
```

A libtorch built from source links the toolkit's cuBLAS, so the two can
legitimately differ. The run then says `MISMATCH` up front and in the
report, and its deltas include the libraries.

## Adding a benchmark

1. Create `src/tier{1,2}/my_bench.rs` -- implement a function
   `pub fn run(device: Device) -> flodl::Result<BenchResult>` that builds
   the model, generates data, and calls `harness::run_benchmark()` with
   the model's parameters
2. Create `python/tier{1,2}/my_bench.py` -- mirror the architecture exactly
3. Register in `src/tier{1,2}/mod.rs` and `python/tier{1,2}/__init__.py`
4. Add to the dispatch table in `src/main.rs` and `python/run_all.py`

The key rule: **identical architectures**. Same layer sizes, same optimizer,
same learning rate, same batch count. The only variable is the framework.
