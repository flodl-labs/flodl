---
permalink: /guide/0.10.x/mac-apple-silicon
channel: 0.10.x
sitemap: true
layout: guide
title: "Mac / Apple Silicon"
prev_url: /guide/0.10.x/windows-wsl
prev_title: "Windows / WSL2"
next_url: /guide/0.10.x/amd-rocm
next_title: "AMD GPUs (ROCm)"
anchors:
  - id: "prerequisites"
    title: "Prerequisites"
  - id: "one-time-setup"
    title: "One-time setup"
  - id: "daily-use"
    title: "Daily use"
  - id: "troubleshooting"
    title: "Troubleshooting"
  - id: "using-the-native-macos-build"
    title: "Using the native macOS build"
last_modified_at: 2026-11-29T05:24:19+01:00
---

# Apple Silicon (Mac M1 / M2 / M3 / M4 / M5)

flodl runs on Apple Silicon Macs two ways. Docker (`dev`, Linux arm64)
is the container path: CUDA and ROCm are not published for macOS, and
the container is an ordinary Linux CPU build. The native path compiles
with the host clang and can place tensors on the Apple GPU
(`Device::MPS`). Both are driven by `fdl`.

Two halves to keep apart, because `fdl` handles them differently:

- **Managing libtorch** works natively, container build included. In a
  Docker-mounted project, `fdl setup` fetches the **Linux arm64** libtorch
  the container needs — repackaged by `fdl` from the official PyTorch
  wheel — while `fdl libtorch download --cpu` in a native project fetches
  PyTorch's macOS arm64 `.dylib` build. `fdl probe` reports what a host is
  missing with `brew` hints. Both shapes are covered by the OS CI matrix
  (the macOS leg asserts the `.dylib` install and the `--cuda` / `--rocm`
  refusals; the Linux arm leg drives the wheel repackage through
  `fdl setup` itself).
- **Building flodl** in the container is `fdl build` / `fdl test` /
  `fdl clippy` (the `dev` service). The macOS CI leg also builds and
  trains natively through `fdl`; that is the path that can see MPS.

## Prerequisites

- macOS 12+ on Apple Silicon (any M-series chip).
- Docker Desktop or [OrbStack](https://orbstack.dev/) (recommended — lighter,
  faster file sharing). The instructions below assume the Docker CLI works
  (`docker info` succeeds).
- ~2 GB free disk for libtorch + dependency caches, plus the usual cargo
  target directory.

You do **not** need Rust installed on the host: the dev container ships its
own toolchain. A native `fdl` binary on the host is convenient for
`fdl -h` / `fdl api-ref`, and is auto-downloaded on first `./fdl` invocation.

## One-time setup

### 1. Run `fdl setup`

```bash
./fdl setup
```

The container needs **Linux arm64** `.so` files, and PyTorch publishes no
`libtorch-linux-aarch64.zip` on `download.pytorch.org/libtorch/` in any
variant — the compiled CPU bits ship inside the PyTorch *wheel* instead
(self-contained: arm_compute + NVPL BLAS/LAPACK). In a Docker-mounted
project, `fdl setup` (and `fdl libtorch download --cpu` under it) fetches
that wheel, repackages `torch/{lib,include,share}` into
`libtorch/precompiled/cpu-aarch64/`, activates it, and builds the `dev`
image. GPU variants stay refused on Linux arm64: the CUDA aarch64 wheel is
not self-contained, and no ROCm build exists there at all.

Sanity checks:

```bash
test -f libtorch/precompiled/cpu-aarch64/include/torch/csrc/api/include/torch/torch.h
ls    libtorch/precompiled/cpu-aarch64/lib/libtorch*.so
du -sh libtorch/precompiled/cpu-aarch64
# expected: libtorch.so + libtorch_cpu.so + libc10.so present, total ~380 MB
```

The CPU directory name carries the platform (`cpu` is the Linux x86_64
reference build, `cpu-aarch64` the Linux arm64 one, `cpu-macos` the host's
`.dylib` build), so container and host builds coexist in one checkout with
nothing moved or symlinked. `fdl` exports the matching `LIBTORCH_CPU_PATH`
to compose, so the container mounts `cpu-aarch64` automatically; only a
direct `docker compose run` (bypassing `fdl`) needs the `.env` override in
the next step.

### 2. Create `.env` for the docker-compose runtime

```bash
cat > .env <<'EOF'
# Throttle cargo's link parallelism. Required on macOS Docker / OrbStack
# where the virtiofs-mounted libtorch directory cannot serve many concurrent
# `ld` lookups — the linker reports `cannot find -ltorch` spuriously.
CARGO_BUILD_JOBS=2

# Host UID/GID so files written into the bind-mount aren't owned by root.
UID=501
GID=20

# Only needed for DIRECT `docker compose run` calls: `fdl` exports this
# per-arch value itself, but compose alone falls back to the x86 default.
LIBTORCH_CPU_PATH=./libtorch/precompiled/cpu-aarch64
EOF
```

Adjust `UID` / `GID` to your account (`id -u` / `id -g`). The `.env` file is
gitignored — it's host-specific.

Those values are all a Mac needs. `.env.example` at the repo root is the
full reference if you want the other compose knobs (libtorch variant overrides,
CUDA image tag, verbosity).

### 3. Build the dev image (if setup did not)

`fdl setup` builds it already; run this only if you skipped that step:

```bash
docker compose build dev
```

This pulls `ubuntu:24.04` (arm64), installs the Rust toolchain, and is
unrelated to libtorch (libtorch is bind-mounted at run time). The image is
small (~2 GB with toolchain) and caches well between rebuilds.

The `cuda` and `bench` services in `docker-compose.yml` require an NVIDIA
runtime and are unusable on a Mac — leave them alone. `docker compose build dev`
only builds the dev service; avoid `docker compose up` (which would try to
start all services).

## Daily use

```bash
./fdl -h           # CLI help (runs natively on macOS arm64)
./fdl api-ref      # framework API reference (no container needed)
./fdl build        # cargo build in the dev container
./fdl test         # cargo test in the dev container
./fdl clippy       # workspace lint
./fdl shell        # interactive bash in the dev container
```

Expected timing on an M-series chip (first run includes deps download and
the C++ shim compile, ~17 s for the libtorch headers alone):

| Command       | First run | Incremental |
| ------------- | --------: | ----------: |
| `fdl build`   |   ~5 min  |     ~2 s    |
| `fdl test`    |  ~10 min  |    ~30 s    |
| `fdl clippy`  |   ~3 min  |     ~5 s    |

## Troubleshooting

### `ld: cannot find -ltorch` during `fdl test`

`CARGO_BUILD_JOBS` is unset or too high. The virtiofs bind-mount can't serve
many parallel `ld` library lookups against libtorch's 244 MB `libtorch_cpu.so`.
Verify `CARGO_BUILD_JOBS=2` is in `.env`, then check it reaches the container:

```bash
docker compose run --rm dev env | grep CARGO_BUILD_JOBS
# CARGO_BUILD_JOBS=2
```

If empty, confirm that `docker-compose.yml` includes `- CARGO_BUILD_JOBS` in
the `dev` service's `environment:` list.

### `fdl setup` finished but `fdl build` still will not link

Your `fdl` (or checkout) predates the wheel repackage. Two earlier
generations of this failure exist in the wild: the oldest forced a Linux
**x86_64** download (right on an Intel Mac, unloadable in a linux/arm64
container), and the next fetched the host's macOS `.dylib` build and
pointed at a manual wheel-extraction recipe that used to live on this
page. Update, then re-run `fdl setup` — it now fetches the Linux arm64
build into `libtorch/precompiled/cpu-aarch64` itself.

### `libtorch_cpu.so: cannot open shared object file`

The container is mounting the wrong directory — macOS `.dylib` files, or
an empty x86-named default. Inspect what's actually mounted:

```bash
docker compose run --rm dev ls /usr/local/libtorch/lib | head
# you want .so files (libtorch.so, libtorch_cpu.so, libc10.so), not .dylib
```

If this was a direct `docker compose run` rather than an `fdl` command,
compose fell back to its x86 default mount; set `LIBTORCH_CPU_PATH` in
`.env` as in step 2. If an `fdl` command did it, check the install:

```bash
ls libtorch/precompiled/cpu-aarch64/lib/libtorch*.so   # must exist
cat libtorch/precompiled/cpu-aarch64/.arch             # platform=linux-aarch64
```

### `error[E0308]: mismatched types ... expected *const u8, found *const i8`

A portability bug, fixed at the source since 0.6.0: `c_char` is `u8` on Linux
aarch64 and `i8` on Linux x86_64, and `flodl-sys` used to hardcode `*mut i8` in
every extern signature returning a C string. Those signatures now say
`*mut c_char`, so on aarch64 the crate simply compiles and no call site needs a
cast of its own. If you hit this error, your checkout predates 0.6.0 — update
rather than adding casts locally.

### `cargo` slow even after the first build

OrbStack's virtiofs caching is per-path. Touching `Cargo.toml` invalidates
the entire `target/` tree from the host's point of view, but the host's
incremental compilation cache (`.cargo-cache/` and `.cargo-git/`, both
bind-mounted) survives. If you're seeing repeated full rebuilds, check that
`.cargo-cache/` exists at the project root and isn't being wiped between runs.

### `docker compose up` errors with `driver: nvidia`

Don't run `docker compose up`. The `cuda` and `bench` services declare
`driver: nvidia` deploy requirements that fail on a Mac. Use
`docker compose run --rm dev …` (which `./fdl` does for you) or
`docker compose build dev` to target only the CPU service.

## Using the native macOS build

The macOS arm64 libtorch (PyTorch's `.dylib` build) is its own variant and
coexists with the container's Linux build — nothing needs moving:

```bash
./fdl libtorch download --cpu
```

That installs `libtorch/precompiled/cpu-macos` and activates it. `fdl`
then fills `LIBTORCH_PATH` for native commands and bakes the runtime
search path into the binary. That rpath is how a macOS process finds
libtorch: the loader ignores `LD_LIBRARY_PATH`, and SIP strips
`DYLD_*` from the shell `fdl` runs.

(A checkout migrated from the old manual recipe may still carry the
`cpu-macos-arm64` / `cpu-linux-aarch64` directories and a `cpu` symlink
from this page's previous instructions; they keep working, but a fresh
`fdl setup` uses the new names and the symlink can go.)

`Device::MPS` is the Apple GPU. A native build trains there without
being asked: `Trainer::run` picks it when the process has an MPS device,
at every precision (`f32`, `bf16-mixed`, `f16-mixed`).
`.device(Device::CPU)` on the builder keeps a run on the CPU.

The shim compiles the MPS calls on every host; `mps_available()` says
whether this process can allocate there.
The commands below have no `docker:` service, so they run on the host
against the active macOS libtorch. Where MPS is absent the tests return
without failing, and a tensor move to MPS is libtorch's own error.

```bash
./fdl test-mps
./fdl flodl-hf example bert-mps-bench | tee mps-tinybert.csv
python3 flodl-hf/examples/plot_mps_bench.py mps-tinybert.csv \
    --svg docs/charts/mps-tinybert.svg \
    --caption "M5 Pro · macOS 26.5.1"
```

`test-mps` runs the tests whose names contain `test_mps`: the MPS
forward/backward, the resident and streaming DataLoader, graph
profiling, an `f16-mixed` scaler step, a `bf16-mixed` forward, and
synchronize-when-absent. The filter is `test_mps`, not `mps_`, which
also matches unrelated `clamps_*` tests. Where MPS is absent those
tests return without failing; set `FLODL_REQUIRE_MPS=1` to make a
missing device a failure instead, as the macOS CI leg does.

`bert-mps-bench` prints a CSV (device, batch size, sequence length,
median milliseconds per step, examples per second). Each reported
figure is the median of 3 rounds of 10 steps, and each round is
bracketed by a device synchronize, after 2 untimed warmup steps.
`plot_mps_bench.py` reads that CSV, prints the markdown table, and
writes the chart.

Measured on an Apple M5 Pro (20-core GPU), macOS 26.5.1, LibTorch
2.10.0, TinyBERT (`jason-zhoou/tiny-bert-sst2`), sequence length 128:

| Batch | CPU ms / step | MPS ms / step | MPS speedup | CPU examples / s | MPS examples / s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 15.656 | 6.606 | 2.37× | 1022.0 | 2421.9 |
| 64 | 51.672 | 10.611 | 4.87× | 1238.6 | 6031.5 |
| 256 | 208.193 | 41.628 | 5.00× | 1229.6 | 6149.7 |
| 512 | 423.821 | 89.302 | 4.75× | 1208.1 | 5733.3 |

![CPU and Apple MPS TinyBERT training throughput and step time](/guide/0.10.x/charts/mps-tinybert.svg)

The container commands (`./fdl test`, `./fdl build`) stay the Linux
arm64 CPU path. They do not see MPS.

