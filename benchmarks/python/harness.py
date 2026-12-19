"""Benchmark harness for PyTorch — mirrors the Rust harness."""

import json
import resource
import statistics
import sys
import time

import torch


def get_device():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        print(f"device: CUDA ({name})", file=sys.stderr)
    else:
        dev = torch.device("cpu")
        print("device: CPU", file=sys.stderr)
    print(file=sys.stderr)
    return dev


# Seconds spent waiting in loss readbacks since process start.
_ITEM = [0.0]
_STEPS = [0]


def _run_single_pass(run_epoch, device, warmup_epochs, measured_epochs):
    """Run one pass: warmup + measured epochs. Returns (epoch_times, final_loss)."""
    for _ in range(warmup_epochs):
        run_epoch()

    if device.type == "cuda":
        torch.cuda.synchronize()

    epoch_times = []
    final_loss = 0.0

    item0, pass_start = _ITEM[0], time.perf_counter()
    for _ in range(measured_epochs):
        start = time.perf_counter()
        final_loss = run_epoch()

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_times.append((time.perf_counter() - start) * 1000)

    import os
    if os.environ.get("FLODL_BENCH_PROF") and _STEPS[0]:
        item = (_ITEM[0] - item0) * 1000
        total = (time.perf_counter() - pass_start) * 1000
        steps = measured_epochs * _STEPS[0]
        print(f"    [prof] step {total / steps:.3f} ms, readback wait {item / steps:.3f} ms "
              f"({100 * item / total:.0f}%), host {(total - item) / steps:.3f} ms", file=sys.stderr)

    return epoch_times, final_loss


# Adam settings of the captured-graph rows. `capturable` keeps the step
# count on the device, which a replayed step needs to stay correct.
GRAPH_ADAM = {"capturable": True}


def capture_step(model, batches, optimizer, loss_fn):
    """Capture one whole training step into a CUDA graph, the way the
    PyTorch documentation does for a whole network.

    Returns the graph, its static input and target, and the loss tensor
    every replay writes.
    """
    static_x = batches[0][0].clone()
    static_y = batches[0][1].clone()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            # Unbound on purpose: a loss kept from the warmup would hold
            # its autograd graph, and the capture's own stream with it.
            loss_fn(model(static_x), static_y).backward()
            optimizer.step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        static_loss = loss_fn(model(static_x), static_y)
        static_loss.backward()
        optimizer.step()
    return graph, static_x, static_y, static_loss


def run_benchmark(name, model, batches, device, optimizer,
                  loss_fn=torch.nn.MSELoss(), captured=False, **kwargs):
    """Benchmark a training loop: forward, loss, backward, step per batch.

    With `captured`, the step is replayed from one CUDA graph instead.
    """
    if captured:
        graph, static_x, static_y, static_loss = capture_step(
            model, batches, optimizer, loss_fn)

        def run_epoch():
            epoch_loss = 0.0
            for x, y in batches:
                static_x.copy_(x)
                static_y.copy_(y)
                graph.replay()
                t = time.perf_counter()
                epoch_loss += static_loss.item()
                _ITEM[0] += time.perf_counter() - t
            return epoch_loss / len(batches)

        return run_epochs(name, run_epoch, list(model.parameters()), device,
                          batches_per_epoch=len(batches),
                          batch_size=batches[0][0].shape[0], **kwargs)

    def run_epoch():
        epoch_loss = 0.0
        for x, y in batches:
            pred = model(x)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            t = time.perf_counter()
            epoch_loss += loss.item()
            _ITEM[0] += time.perf_counter() - t
        return epoch_loss / len(batches)

    return run_epochs(name, run_epoch, list(model.parameters()), device,
                      batches_per_epoch=len(batches),
                      batch_size=batches[0][0].shape[0], **kwargs)


def best_arm(arms, run, default=None):
    """Run `run(arm)` for each way of writing the row and return the
    fastest result, tagged with its arm. Every arm's time is printed.

    `default` names the arm most code is written as, when one exists. Its
    time is kept on the result, so the report can show it next to the
    fastest one.
    """
    best, usual = None, None
    for arm in arms:
        print(f"    arm: {arm}", file=sys.stderr)
        result = run(arm)
        result["arm"] = arm
        per_step = result["median_epoch_ms"] / result["batches_per_epoch"]
        print(f"    arm {arm}: {per_step:.3f} ms/step", file=sys.stderr)
        if arm == default:
            usual = {"arm": arm, "median_epoch_ms": result["median_epoch_ms"],
                     "run_medians_ms": result["run_medians_ms"]}
        if best is None or result["median_epoch_ms"] < best["median_epoch_ms"]:
            best = result
    print(f"    best: {best['arm']}", file=sys.stderr)
    if usual is not None:
        best["default"] = usual
    return best


# PyTorch's Adam has three kernels and picks one by default (`foreach`,
# one batched call over all tensors). On large tensors `fused=True` is
# faster, by up to 28% of a whole step here. flodl picks per tensor by
# size, so the rows where it matters run PyTorch both ways.
ADAM_ARMS = ("default Adam", "fused Adam")


def adam_arms(device):
    """The Adam arms worth running: the fused kernel is a GPU one."""
    return ADAM_ARMS if device.type == "cuda" else ADAM_ARMS[:1]


def adam(arm, params, lr, device):
    fused = arm == "fused Adam" and device.type == "cuda"
    return torch.optim.Adam(params, lr=lr, **({"fused": True} if fused else {}))


def run_epochs(name, run_epoch, params, device, batches_per_epoch, batch_size,
               warmup_epochs=3, measured_epochs=20, runs=4):
    """Run a benchmark whose epoch is the callable `run_epoch` (returns the
    epoch's average loss) and return a result dict. Mirrors the Rust
    harness's `run_benchmark`.

    Runs `runs` passes (first is warmup, rest measured). Reports the best
    (lowest median) run to filter process-level noise.
    """
    _STEPS[0] = batches_per_epoch
    param_count = sum(p.numel() for p in params)
    tensor_count = len(params)
    measured_runs = max(runs, 2) - 1  # first run is warmup

    # Run 0: warmup run (discarded)
    print(f"    run 0/{measured_runs} (warmup)", file=sys.stderr)
    _run_single_pass(run_epoch, device, warmup_epochs, measured_epochs)

    # Reset VRAM peak tracking AFTER warmup so steady-state is measured,
    # not cuDNN autotuning / JIT workspace spikes.
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Measured runs
    best_times = None
    best_median = float("inf")
    run_medians = []
    final_loss = 0.0

    for r in range(measured_runs):
        print(f"    run {r + 1}/{measured_runs}", file=sys.stderr)
        times, loss = _run_single_pass(
            run_epoch, device, warmup_epochs, measured_epochs)
        med = statistics.median(times)
        run_medians.append(med)
        final_loss = loss

        if med < best_median:
            best_median = med
            best_times = times

    epoch_times = best_times
    sorted_times = sorted(epoch_times)
    median = statistics.median(epoch_times)
    mean = statistics.mean(epoch_times)

    # VRAM — report both allocated (active tensors) and reserved (allocator pool)
    vram_mb = None
    vram_reserved_mb = None
    if device.type == "cuda":
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        vram_reserved_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)

    # RSS
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: kB

    return {
        "name": name,
        "device": f"CUDA ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "CPU",
        "runs": measured_runs,
        "warmup_epochs": warmup_epochs,
        "measured_epochs": measured_epochs,
        "batches_per_epoch": batches_per_epoch,
        "batch_size": batch_size,
        "param_count": param_count,
        "tensor_count": tensor_count,
        "epoch_times_ms": epoch_times,
        "median_epoch_ms": median,
        "mean_epoch_ms": mean,
        "min_epoch_ms": sorted_times[0],
        "max_epoch_ms": sorted_times[-1],
        "run_medians_ms": run_medians,
        "final_loss": final_loss,
        "vram_mb": vram_mb,
        "vram_reserved_mb": vram_reserved_mb,
        "rss_mb": rss_mb,
    }


def print_result(r):
    print(f"  {r['name']}", file=sys.stderr)
    print(f"    device:     {r['device']}", file=sys.stderr)
    print(f"    params:     {format_count(r['param_count'])} in {r['tensor_count']} tensors", file=sys.stderr)
    print(f"    batches:    {r['batches_per_epoch']} x {r['batch_size']}", file=sys.stderr)
    print(f"    runs:       1 warmup + {r['runs']} measured", file=sys.stderr)
    print(f"    epochs:     {r['warmup_epochs']} warmup + {r['measured_epochs']} measured (per run)", file=sys.stderr)
    print(f"    median:     {r['median_epoch_ms']:.1f} ms/epoch (best run)", file=sys.stderr)
    print(f"    mean:       {r['mean_epoch_ms']:.1f} ms/epoch", file=sys.stderr)
    print(f"    range:      {r['min_epoch_ms']:.1f} - {r['max_epoch_ms']:.1f} ms", file=sys.stderr)
    print(f"    final loss: {r['final_loss']:.6f}", file=sys.stderr)
    if r["vram_mb"] is not None:
        print(f"    VRAM alloc: {r['vram_mb']:.0f} MB", file=sys.stderr)
        print(f"    VRAM rsrvd: {r['vram_reserved_mb']:.0f} MB", file=sys.stderr)
    print(f"    RSS:        {r['rss_mb']:.0f} MB", file=sys.stderr)
    print(file=sys.stderr)


def format_count(n):
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def print_summary(results):
    print("=== Summary ===", file=sys.stderr)
    print(file=sys.stderr)
    print(f"  {'benchmark':<20} {'median':>10} {'mean':>10} {'params':>10} {'alloc':>10} {'reserved':>10}", file=sys.stderr)
    print(f"  {'-' * 74}", file=sys.stderr)
    for r in results:
        alloc = f"{r['vram_mb']:.0f} MB" if r["vram_mb"] is not None else "—"
        rsrvd = f"{r['vram_reserved_mb']:.0f} MB" if r.get("vram_reserved_mb") is not None else "—"
        print(
            f"  {r['name']:<20} {r['median_epoch_ms']:>8.1f}ms {r['mean_epoch_ms']:>8.1f}ms "
            f"{format_count(r['param_count']):>10} {alloc:>10} {rsrvd:>10}",
            file=sys.stderr,
        )
    print(file=sys.stderr)
