# Benchmark: flodl vs PyTorch

28 training rows and 9 optimizer rows, ten interleaved rounds, one idle
machine. Same architectures, same hyperparameters, same CUDA kernels:
both frameworks sit on libtorch, so what differs is the work each does
around the kernels.

> This is a living document. The benchmark suite ships with flodl and runs in
> Docker - anyone can reproduce these numbers on their own hardware.

## Results (0.10.0, December 2026)

In the tables below PyTorch is written the fastest way we know for each
row: `fused=True` on Adam where that is faster, attention called directly
where `nn.MultiheadAttention` costs layout copies. The comparison with
PyTorch as it is usually written has its own table further down.

In short:

- **Standard models: parity.** The ten standard and graph-builder models
  are all within 2% of each other, most within noise.
- **Loops with a small body: flodl is 15 to 30% faster.** With a heavy
  body the two meet.
- **Streaming data loading: flodl is 53 to 54% faster** where the loader
  sets the pace, by using free VRAM for prefetched batches.
- **Optimizer step: flodl is 23 to 69% faster than PyTorch's defaults**,
  and equal to PyTorch's fused Adam and AdamW.
- **Against PyTorch as usually written: 6 to 28% faster** on the four
  rows where the usual way is not PyTorch's fastest.

All times are for one training step (forward, loss, backward, optimizer
step). The delta is flodl against PyTorch, negative when flodl is faster,
with its uncertainty in points. A verdict needs the two sides to differ
by more than 2σ, where σ is the spread of the delta across the ten
rounds (see [Statistical model](#statistical-model)).

### Standard models and graph-builder models

| Benchmark | PyTorch | flodl | Delta | Verdict |
|---|---:|---:|---:|---|
| mlp | 3.80 ms | 3.79 ms | 0% ±0 | within noise |
| convnet | 25.62 ms | 25.59 ms | 0% ±0 | within noise |
| gru_seq | 6.74 ms | 6.76 ms | 0% ±0 | within noise |
| transformer | 42.91 ms | 43.00 ms | 0% ±0 | within noise |
| lstm_seq | 7.87 ms | 7.85 ms | 0% ±0 | within noise |
| conv_autoenc | 7.59 ms | 7.49 ms | **-1% ±0** | flodl faster |
| resnet20 | 3.49 ms | 3.45 ms | **-1% ±1** | flodl faster |
| residual_tower | 4.19 ms | 4.20 ms | 0% ±0 | within noise |
| gated_routing | 1.07 ms | 1.05 ms | -2% ±1 | within noise |
| iterative_refine | 2.31 ms | 2.29 ms | -1% ±0 | within noise |

These rows are bound by the GPU: both sides launch the same kernels and
the time between launches is too small to show. `residual_tower`,
`gated_routing` and `iterative_refine` are built with flodl's graph
builder and compared with hand-written `nn.Module` code, so the same
table says the graph engine adds no measurable cost.

### Loops

| Benchmark | PyTorch | flodl | Delta | Verdict |
|---|---:|---:|---:|---|
| feedback_fixed | 960.7 µs | 753.0 µs | **-22% ±5** | flodl faster |
| loop_until | 1.32 ms | 1.02 ms | **-23% ±5** | flodl faster |
| loop_until_heavy | 22.55 ms | 22.53 ms | 0% ±0 | within noise |
| loop_mask | 2.09 ms | 1.78 ms | **-15% ±1** | flodl faster |
| loop_mask_heavy | 27.82 ms | 27.89 ms | 0% ±0 | within noise |
| loop_depth | 1.08 ms | 754.4 µs | **-30% ±2** | flodl faster |
| looped_transformer | 15.89 ms | 16.04 ms | +1% ±0 | within noise |

`feedback_fixed`, `loop_until`, `loop_mask` and `loop_depth` run one small
layer 4 to 16 times per step: a step is about a millisecond, bound by
kernel launches and host work, and that is where a compiled host loop
shows. The `_heavy` rows run the same loops over a much larger body
(21M parameters against 0.8M),
and `looped_transformer` loops a transformer block: there the body is the
cost and the two sides meet. `looped_transformer` is 0.9% slower on flodl
in every round, which the 0.5% noise floor keeps under a verdict.

### Captured CUDA graphs

| Benchmark | PyTorch | flodl | Delta | Verdict |
|---|---:|---:|---:|---|
| mlp_graph | 3.76 ms | 3.76 ms | 0% ±1 | within noise |
| gated_routing_graph | 1.13 ms | 1.11 ms | **-2% ±0** | flodl faster |
| feedback_fixed_graph | 679.6 µs | 681.1 µs | 0% ±0 | within noise |

The whole step is captured once into a CUDA graph and replayed. A replay
runs no framework code, so both sides issue the same kernels and the
times meet.

### Data pipeline (CIFAR-10)

| Benchmark | PyTorch | flodl | Delta | Verdict |
|---|---:|---:|---:|---|
| cifar_static | 6.84 ms | 6.75 ms | **-1% ±0** | flodl faster |
| cifar_resident | 7.01 ms | 6.85 ms | **-2% ±0** | flodl faster |
| cifar_streaming | 7.03 ms | 6.91 ms | **-2% ±0** | flodl faster |
| cifar_light_static | 294.2 µs | 234.1 µs | **-20% ±4** | flodl faster |
| cifar_light_resident | 502.4 µs | 314.3 µs | **-37% ±6** | flodl faster |
| cifar_light_streaming | 973.5 µs | 461.8 µs | **-53% ±1** | flodl faster |
| loader_resident | 101.4 µs | 101.8 µs | 0% ±1 | within noise |
| loader_streaming | 861.7 µs | 398.3 µs | **-54% ±1** | flodl faster |

- The `cifar_*` rows train ResNet-20, about 7 ms of GPU time per step.
  Both pipelines deliver a batch faster than that, so the model sets the
  pace.
- The `cifar_light_*` rows train a model the GPU finishes in well under a
  millisecond, so the pipeline sets the pace. `loader_*` is the loader
  alone.
- **Read the streaming rows for what they are.** Each side follows its
  own documented path and the paths do different work: flodl gathers
  tensors parsed once and augments on the GPU; PyTorch's workers convert
  each image to PIL and augment on the CPU, with the fastest of 0, 4, 8
  and 16 workers reported. CIFAR needs no image decoding, so these rows
  say nothing about JPEG data.
- **flodl's streaming loader fills free VRAM with prefetched batches**,
  up to a cap (90% by default), re-probed every epoch. Its peak on these
  rows is 650 to 1,100 MB above PyTorch's (see [Memory](#memory)): that
  is memory the card had free, put to use, not a requirement. With less
  room it prefetches less, and with more it goes further ahead.
- `cifar_light_static` and `cifar_light_resident` are noisy on the
  PyTorch side, whose rounds alternate between two levels (about 106 and
  147 ms per epoch on the first). flodl is the faster side in every
  round of both, but the size of the gap moves with the level PyTorch
  lands on, which is what their wider uncertainty says.

### PyTorch as usually written

| Benchmark | Usual way | PyTorch, usual | PyTorch, fastest | flodl | Delta vs usual |
|---|---|---:|---:|---:|---:|
| mlp | default Adam | 5.24 ms | 3.80 ms | 3.79 ms | **-28% ±0** |
| transformer | nn.MultiheadAttention, default Adam | 47.58 ms | 42.91 ms | 43.00 ms | **-10% ±0** |
| residual_tower | default Adam | 5.44 ms | 4.19 ms | 4.20 ms | **-23% ±0** |
| looped_transformer | nn.MultiheadAttention | 17.11 ms | 15.89 ms | 16.04 ms | **-6% ±0** |

Two habits cost PyTorch time on these rows, and neither is a mistake:

- **`torch.optim.Adam(params)`** uses PyTorch's default kernel, which
  issues several batched operations per step. `fused=True` does the
  update in one kernel. flodl's Adam picks its kernel by tensor size and
  needs no flag.
- **`nn.MultiheadAttention`** repacks its projection weights and moves
  the sequence axis around the attention call. Calling
  `F.scaled_dot_product_attention` from a hand-written module skips both
  copies, which is how flodl's attention is built.

### Optimizer step alone

`step()` with no forward and no backward, on ResNet-20's 65 parameter
tensors.

| Optimizer | PyTorch | flodl | Delta | Verdict |
|---|---:|---:|---:|---|
| sgd | 145.5 µs | 51.1 µs | **-65% ±0** | flodl faster |
| adam | 262.3 µs | 169.1 µs | **-36% ±0** | flodl faster |
| adamw | 270.5 µs | 207.2 µs | **-23% ±0** | flodl faster |
| adam_fused | 169.9 µs | 169.1 µs | 0% ±0 | within noise |
| adamw_fused | 207.8 µs | 207.1 µs | 0% ±0 | within noise |
| rmsprop | 182.1 µs | 103.2 µs | **-43% ±0** | flodl faster |
| adagrad | 247.6 µs | 97.7 µs | **-61% ±0** | flodl faster |
| nadam | 428.5 µs | 134.2 µs | **-69% ±0** | flodl faster |
| radam | 336.1 µs | 115.8 µs | **-66% ±0** | flodl faster |

On many small tensors a step is all framework: the same elementwise
updates, issued as a few batched kernels or as a loop over tensors. The
`_fused` rows give PyTorch `fused=True`, and the two sides then run the
same kernel.

### Run-to-run spread

σ of each row across the ten rounds, as a share of its step time (scaled
MAD, see [Statistical model](#statistical-model)).

| Benchmark | PyTorch σ | flodl σ |
|---|---:|---:|
| mlp | 0.20% | 0.14% |
| convnet | 0.04% | 0.13% |
| gru_seq | 0.25% | 0.52% |
| transformer | 0.07% | 0.09% |
| lstm_seq | 0.04% | 0.15% |
| conv_autoenc | 0.09% | 0.04% |
| resnet20 | 0.26% | 0.11% |
| residual_tower | 0.02% | 0.02% |
| gated_routing | 1.17% | 0.43% |
| iterative_refine | 0.47% | 0.66% |
| feedback_fixed | 4.99% | 1.16% |
| loop_until | 3.27% | 1.31% |
| loop_until_heavy | 0.19% | 0.19% |
| loop_mask | 0.67% | 0.71% |
| loop_mask_heavy | 0.17% | 0.14% |
| loop_depth | 5.05% | 1.32% |
| looped_transformer | 0.05% | 0.04% |
| mlp_graph | 0.05% | 0.06% |
| gated_routing_graph | 0.25% | 0.09% |
| feedback_fixed_graph | 0.13% | 0.26% |
| cifar_static | 0.08% | 0.28% |
| cifar_resident | 0.21% | 0.29% |
| cifar_streaming | 0.20% | 0.23% |
| cifar_light_static | 10.98% | 9.86% |
| cifar_light_resident | 12.10% | 2.84% |
| cifar_light_streaming | 0.71% | 0.96% |
| loader_resident | 0.55% | 0.37% |
| loader_streaming | 0.74% | 1.69% |

- **On the rows with a short step flodl is 2.5 to 4 times steadier**:
  `feedback_fixed`, `loop_until`, `loop_depth`, `gated_routing`,
  `cifar_light_resident`. These are the rows where host work is a visible
  share of the step, and a compiled host with deterministic memory
  release does that work in the same time each round.
- **On the GPU-bound rows both sides are within 0.5%** and neither is
  consistently steadier: the spread left there belongs to the GPU.
- `loader_streaming` is the one row where flodl is clearly the less
  steady of the two (1.7% against 0.7%).

### Memory

Peak VRAM, allocated (tensors in use) and reserved (held by the caching
allocator). Both frameworks use libtorch's allocator, so the figures
compare directly.

| Benchmark | PyTorch alloc | flodl alloc | PyTorch reserved | flodl reserved |
|---|---:|---:|---:|---:|
| mlp | 402 MB | 401 MB | 406 MB | 418 MB |
| convnet | 1102 MB | 1103 MB | 1420 MB | 1412 MB |
| gru_seq | 523 MB | 520 MB | 566 MB | 558 MB |
| transformer | 1298 MB | 1294 MB | 1448 MB | 1464 MB |
| lstm_seq | 677 MB | 677 MB | 840 MB | 840 MB |
| conv_autoenc | 404 MB | 396 MB | 462 MB | 456 MB |
| resnet20 | 196 MB | 196 MB | 238 MB | 238 MB |
| residual_tower | 383 MB | 382 MB | 404 MB | 404 MB |
| gated_routing | 126 MB | 129 MB | 148 MB | 148 MB |
| iterative_refine | 196 MB | 195 MB | 234 MB | 234 MB |
| feedback_fixed | 64 MB | 63 MB | 90 MB | 88 MB |
| loop_until | 64 MB | 63 MB | 88 MB | 88 MB |
| loop_until_heavy | 572 MB | 570 MB | 586 MB | 578 MB |
| loop_mask | 68 MB | 68 MB | 92 MB | 94 MB |
| loop_mask_heavy | 599 MB | 601 MB | 612 MB | 626 MB |
| loop_depth | 68 MB | 68 MB | 92 MB | 94 MB |
| looped_transformer | 513 MB | 531 MB | 568 MB | 580 MB |
| mlp_graph | 411 MB | 394 MB | 490 MB | 488 MB |
| gated_routing_graph | 161 MB | 144 MB | 300 MB | 232 MB |
| feedback_fixed_graph | 124 MB | 107 MB | 238 MB | 198 MB |
| cifar_static | 1475 MB | 874 MB | 1598 MB | 992 MB |
| cifar_resident | 879 MB | 862 MB | 1012 MB | 978 MB |
| cifar_streaming | 292 MB | 1382 MB | 434 MB | 1516 MB |
| cifar_light_static | 1273 MB | 672 MB | 1374 MB | 752 MB |
| cifar_light_resident | 682 MB | 664 MB | 780 MB | 738 MB |
| cifar_light_streaming | 94 MB | 793 MB | 194 MB | 876 MB |
| loader_resident | 683 MB | 664 MB | 780 MB | 734 MB |
| loader_streaming | 89 MB | 739 MB | 192 MB | 830 MB |

Outside the data rows the two sides allocate the same within a few
percent. On the data rows the loaders differ by design: flodl's streaming
loader prefetches into free VRAM (above), while on the `_static` rows the
PyTorch side holds about 600 MB more.

## Compared with the 0.3.0 report

The previous report (0.3.0, April 2026) showed flodl 31% faster on
`transformer`, 29% on `mlp` and 24% on `residual_tower`. Those leads are
not in the main table any more, and the reason is on the PyTorch side of
the suite, not a regression:

- That suite ran PyTorch as usually written. `mlp` and `residual_tower`
  were measuring PyTorch's default Adam kernel, `transformer` that and
  `nn.MultiheadAttention`'s copies.
- This one gives PyTorch its fastest form in the main table and reports
  the usual form beside it, where the same leads reappear at 28%, 23%
  and 10%.

The honest summary is the one at the top: on a GPU-bound model the two
frameworks run at the same speed, because they run the same kernels.
flodl is faster where the host has work to do between kernels, and where
PyTorch's defaults leave time on the table that flodl's do not.

The raw data of the 0.3.0 run stays in
`benchmarks/published/2026-03-31-v0.3.0/`.

## What was measured

The full description of every row, and of how the PyTorch side is
written, is in the suite's
[README](https://github.com/flodl-labs/flodl/blob/main/benchmarks/README.md).
In short:

| Group | Rows | What it tests |
|---|---|---|
| Standard models | `mlp`, `convnet`, `gru_seq`, `transformer`, `lstm_seq`, `conv_autoenc`, `resnet20` | Standard `nn` modules, identical code on both sides |
| Graph builder | `residual_tower`, `gated_routing`, `iterative_refine`, `feedback_fixed` | `FlowBuilder` constructs against hand-written `forward()` |
| Loops | `loop_until`, `loop_mask`, `loop_depth`, their `_heavy` forms, `looped_transformer` | Conditional, per-sample and variable-depth loops |
| Captured graphs | `mlp_graph`, `gated_routing_graph`, `feedback_fixed_graph` | A whole step replayed from a CUDA graph |
| Data pipeline | `cifar_*`, `cifar_light_*`, `loader_*` | Loading, augmentation and transfer on CIFAR-10 |
| Optimizer step | `sgd`, `adam`, `adamw`, `rmsprop`, `adagrad`, `nadam`, `radam` | `step()` alone on 65 tensors |

Outside the data rows, every row trains on batches generated once and
left on the device, with Adam at lr=1e-3. No loss is reported: a model
memorises fixed random batches, and where a run stands on that cliff at
its last epoch is noise.

The suite does not enable mixed precision or channels-last on either
side.

## Methodology

### Publication-grade protocol

1. **Interleaved rounds** - 10 rounds alternate Rust-first/Python-first to
   distribute thermal drift and background noise equally.

2. **GPU clocks** - locked on the host with `nvidia-smi -lgc 3090,3090`.
   The card then holds 2775 MHz at idle instead of dropping to a few
   hundred, which is what the lock is for. Under a sustained heavy load
   it runs at its 180 W power limit, near 2470 MHz, on both sides alike.

3. **Multi-run best-of** - each round runs 4 complete passes (1 warmup + 3
   measured). The best run's median is reported, filtering process-level noise.

4. **Per-epoch measurement** - each measured run collects 20 epoch times with
   3 warmup epochs. The median is used (not mean) to resist outliers.

5. **GPU warmup** - 15 seconds of synthetic GPU load before any measurement
   to stabilize thermal state and clocks.

6. **Idle machine** - no other workload on the GPU or the CPU for the
   length of the run, which was one uninterrupted session of 7 h 19.

7. **Docker isolation** - both frameworks run in the same container
   image. Each side loads the cuBLAS its own distribution ships, and the
   run checks they are the same build (12.8.4 here).

8. **Peak VRAM tracking** - VRAM measured via `gpu_reset_peak_stats()` /
   `gpu_peak_active_bytes()`, matching `torch.cuda.max_memory_allocated()`
   semantics. Not a snapshot - the true high-water mark.

### Statistical model

For N rounds, each with best-of-K runs:

- **Reported time** = median of N best-run medians (one per round),
  divided by the steps per epoch
- **Reported delta** = flodl's reported time against PyTorch's
- **Its uncertainty σ** = scaled MAD (MAD x 1.4826, σ-equivalent for
  normal distributions) of the N per-round deltas, with a floor of 0.5%
  so a handful of identical samples cannot make a difference look real
- **Verdict** = `flodl faster` or `PyTorch faster` when the delta is
  more than 2σ, `within noise` otherwise

Each round runs both frameworks back to back, so it gives one delta, and
the uncertainty of the comparison is the spread of those ten. Combining
each side's own spread instead overstates it when one side's rounds sit
at two levels: on `cifar_light_static` that gave -20% ±13 and no
verdict, though flodl was faster in all ten rounds, where the per-round
deltas give -20% ±4. The rule was changed to the paired one after this
run was measured and applies to every row; it changed that one verdict
and no delta. Each side's own spread is in
[Run-to-run spread](#run-to-run-spread).

Scaled MAD treats an outlier round as what it is, interference from
outside the benchmark, where a standard deviation would be inflated by
it. The per-round data is published, so both can be computed.

### Environment

| Component | Version |
|---|---|
| flodl | 0.10.0 (commit `a266e26a`) |
| PyTorch | 2.10.0+cu128 |
| Rust | 1.100.1 |
| CUDA | 12.8 (runtime), cuBLAS 12.8.4 on both sides |
| GPU | NVIDIA GeForce RTX 5060 Ti (16 GB) |
| Driver | 595.112.07 |
| OS | Ubuntu 24.04 container on native Linux |
| CPU | AMD Ryzen 9 9900X |

## Earlier benchmark: FBRL letter model (v0.1.1)

> **Note:** This benchmark was run with flodl v0.1.1. It measures a
> different thing: real end-to-end training of a non-trivial model,
> including data loading, checkpointing, and a live dashboard.

| Metric | PyTorch 2.5.1 | flodl 0.1.1 | Delta |
|--------|--------------|-------|-------|
| Avg epoch | 49.7s | 40.3s | **-19%** |
| Total | 82m 50s | 67m 10s | **-19%** |
| GPU utilization | ~80% (spiky) | 88-92% (flat) | more stable |
| VRAM (reserved) | 2,805 MB | 2,977 MB | +6%* |

\* VRAM overhead is a fixed cost from CUDA toolkit version difference (cu126
vs cu124) and libtorch's caching allocator. Does not grow with model size.

**Model:** FBRL letter recognition - recurrent attention with GRU controller,
CNN encoder, deconv decoder, 9-component loss stack. 11,440 grayscale 128x128
images, 100 epochs on a GTX 1060 6GB.

**Key finding:** flodl ran a live training dashboard and async gzip
checkpointing - more work per epoch than PyTorch - and was still 19% faster.
The epoch time standard deviation was 0.10s (flodl) vs 0.85s (PyTorch).

Full details, raw data, and reproduction steps at
[fbrl@5c58d71](https://github.com/fab2s/fbrl/tree/5c58d71).

## Reproduce

The benchmark suite runs entirely in Docker. No local Rust or Python
installation required.

```bash
git clone https://github.com/flodl-labs/flodl.git
cd flodl

# Quick single-round benchmark
fdl bench

# Publication benchmark (10 interleaved rounds, 15s warmup)
sudo nvidia-smi -lgc 3090,3090          # lock the clocks, on the host
fdl bench publish --lock-clocks 3090
sudo nvidia-smi -rgc                    # unlock, when done

# A publication run takes hours: stop it with Ctrl-C, continue later
fdl bench --resume latest

# CPU-only
fdl bench cpu
```

`fdl bench --help` lists every available flag.

### What you need

- Docker with NVIDIA Container Toolkit (for GPU benchmarks)
- An NVIDIA GPU (any generation - the suite adapts)
- The CIFAR-10 binary files for the data rows (any
  `fdl ddp-bench --model resnet` run stages them)

The Docker image includes Rust, Python, PyTorch, libtorch, and all
dependencies. First build takes ~15 minutes; subsequent runs reuse the cached
image.

### Raw data

The rounds behind the tables above are committed in
`benchmarks/published/2026-12-20-a266e26a/`: one JSON file per round and
per framework with full per-epoch timings, VRAM measurements and model
metadata, the merged results, and the report.

A run of your own writes the same files to `benchmarks/runs/<timestamp>/`,
which is not committed and keeps the ten most recent runs.
`fdl bench promote` copies the latest run into `benchmarks/published/`.

### Adding benchmarks

The suite is extensible. Each benchmark is a Rust module in `benchmarks/src/`
with a matching Python implementation in `benchmarks/python/`. See existing
tier1/tier2 benchmarks for the pattern. Both sides use the same harness with
identical measurement methodology.
