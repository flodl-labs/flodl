#!/usr/bin/env python3
"""Compare Rust (flodl) and Python (PyTorch) benchmark results.

Usage: compare.py <rust_results.json> <python_results.json>

Each benchmark internally runs multiple passes (1 warmup + N measured).
The JSON contains the best run's median and the per-run medians for
variance reporting.

Four tables are printed, one per thing measured:

- training throughput: a full step (forward, loss, backward, optimizer),
  PyTorch written the fastest way known for the row;
- PyTorch as usually written: the same step for the rows where the usual
  way is not the fastest one;
- optimizer step: the optimizer's `step()` alone;
- memory: peak allocated and reserved VRAM.

Times are per step, so rows can be read against each other. The delta is
flodl against PyTorch (negative = flodl faster) with its uncertainty, and
the verdict says whether the two sides differ by more than their noise.

Variance is scaled MAD (Median Absolute Deviation × 1.4826), which is
σ-equivalent for normal distributions but robust to outliers caused by OS
scheduling, GC pauses, or thermal transients.

With several rounds the uncertainty is that of the delta itself: each
round runs both sides back to back, so it gives one delta, and σ is the
spread of those. A side whose rounds sit at two levels then widens the
uncertainty only as far as it moves the gap. A single-round run has no
pairs, and combines the two sides' own spreads instead.
"""

import json
import math
import statistics
import sys

# A difference counts as real when it exceeds this many combined σ.
NOISE_SIGMAS = 2.0
# Floor on the combined σ, as a share of the PyTorch time. With few runs
# the MAD can be zero, and a zero σ would call any difference real.
NOISE_FLOOR = 0.005

OPTIM_PREFIX = "optim_"


def name_width(names):
    """Width of the name column: the longest name, and never under 18."""
    return max([18] + [len(n) for n in names])


def scaled_mad(values):
    """Median Absolute Deviation scaled to be σ-equivalent (× 1.4826)."""
    med = statistics.median(values)
    deviations = [abs(v - med) for v in values]
    return statistics.median(deviations) * 1.4826


def step_ms(r):
    """Median time of one step, in ms."""
    return r["median_epoch_ms"] / max(r.get("batches_per_epoch", 1), 1)


def step_sigma_ms(r):
    """σ of the per-step time across runs or rounds, or None with fewer than two."""
    medians = r.get("run_medians_ms", [])
    if len(medians) < 2:
        return None
    return scaled_mad(medians) / max(r.get("batches_per_epoch", 1), 1)


def fmt_time(ms):
    return f"{ms * 1000:.1f} µs" if ms < 1.0 else f"{ms:.2f} ms"


def paired_sigma_ms(py, rs):
    """σ of the difference from its per-round values, in ms per step of
    PyTorch time, or None when the two sides are not the same rounds.

    The merged results list each side's rounds in the same order, so the
    n-th entries of the two lists were measured back to back.
    """
    rounds = py.get("rounds", 1)
    a, b = rs.get("run_medians_ms", []), py.get("run_medians_ms", [])
    if rounds < 2 or rs.get("rounds", 1) != rounds or len(a) != rounds or len(b) != rounds:
        return None
    return scaled_mad([(x - y) / y for x, y in zip(a, b)]) * step_ms(py)


def compare(py, rs):
    """Return (delta text, verdict) for one row with both sides present."""
    p, r = step_ms(py), step_ms(rs)
    delta = (r - p) / p * 100
    sigma = paired_sigma_ms(py, rs)
    if sigma is None:
        sp, sr = step_sigma_ms(py), step_sigma_ms(rs)
        if sp is None or sr is None:
            return f"{delta:+.0f}%", "—"
        sigma = math.hypot(sp, sr)
    sigma = max(sigma, NOISE_FLOOR * p)
    text = f"{delta:+.0f}% ±{sigma / p * 100:.0f}"
    if abs(r - p) <= NOISE_SIGMAS * sigma:
        return text, "within noise"
    return text, "flodl faster" if r < p else "PyTorch faster"


def time_table(title, names, python_results, rust_results, label, strip=""):
    if not names:
        return
    w = name_width(n[len(strip):] if strip and n.startswith(strip) else n for n in names)
    print(f"  {title}")
    print()
    print(f"  {label:<{w}} {'tensors':>8} {'PyTorch':>11} {'flodl':>11} {'delta':>10}   verdict")
    print(f"  {'-' * (60 + w)}")
    for name in names:
        py, rs = python_results.get(name), rust_results.get(name)
        one = rs or py
        tensors = one.get("tensor_count")
        tensors = str(tensors) if tensors else "—"
        py_t = fmt_time(step_ms(py)) if py else "—"
        rs_t = fmt_time(step_ms(rs)) if rs else "—"
        delta, verdict = compare(py, rs) if py and rs else ("—", "—")
        shown = name[len(strip):] if strip and name.startswith(strip) else name
        print(f"  {shown:<{w}} {tensors:>8} {py_t:>11} {rs_t:>11} {delta:>10}   {verdict}")
    print()


def usual_table(names, python_results, rust_results):
    """The rows where PyTorch's usual way of writing the step is not its
    fastest: that usual way against flodl."""
    rows = []
    for name in names:
        py, rs = python_results.get(name), rust_results.get(name)
        usual = py.get("default") if py else None
        if not usual or not rs or usual["arm"] == py.get("arm"):
            continue
        as_usual = dict(py, **usual)
        delta, verdict = compare(as_usual, rs)
        rows.append((name, usual["arm"], fmt_time(step_ms(as_usual)), fmt_time(step_ms(py)),
                     fmt_time(step_ms(rs)), delta, verdict))
    if not rows:
        return
    width = max(len(r[1]) for r in rows)
    w = name_width(r[0] for r in rows)
    print("  PyTorch as usually written (rows where a faster way exists; "
          "delta = flodl vs the usual way)")
    print()
    print(f"  {'benchmark':<{w}} {'usual way':<{width}} {'PyTorch':>11} {'fastest':>11} "
          f"{'flodl':>11} {'delta':>10}   verdict")
    print(f"  {'-' * (54 + w + width)}")
    for name, arm, usual_t, best_t, rs_t, delta, verdict in rows:
        print(f"  {name:<{w}} {arm:<{width}} {usual_t:>11} {best_t:>11} {rs_t:>11} "
              f"{delta:>10}   {verdict}")
    print()


def memory_table(names, python_results, rust_results):
    rows = []
    for name in names:
        py, rs = python_results.get(name), rust_results.get(name)
        if not ((py and py.get("vram_mb")) or (rs and rs.get("vram_mb"))):
            continue

        def mb(r, key):
            return f"{r[key]:.0f} MB" if r and r.get(key) else "—"

        rows.append((name, mb(py, "vram_mb"), mb(rs, "vram_mb"),
                     mb(py, "vram_reserved_mb"), mb(rs, "vram_reserved_mb")))
    if not rows:
        return
    w = name_width(r[0] for r in rows)
    print("  Memory (peak VRAM)")
    print()
    print(f"  {'benchmark':<{w}} {'Py alloc':>10} {'Rs alloc':>10} {'Py rsrvd':>10} {'Rs rsrvd':>10}")
    print(f"  {'-' * (44 + w)}")
    for row in rows:
        print(f"  {row[0]:<{w}} {row[1]:>10} {row[2]:>10} {row[3]:>10} {row[4]:>10}")
    print()


def main():
    if len(sys.argv) != 3:
        print("Usage: compare.py <rust_results.json> <python_results.json>",
              file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1]) as f:
        rust_results = {r["name"]: r for r in json.load(f)}

    with open(sys.argv[2]) as f:
        python_results = {r["name"]: r for r in json.load(f)}

    all_names = list(dict.fromkeys(
        list(rust_results.keys()) + list(python_results.keys())
    ))

    # Determine number of runs and rounds from results
    n_runs = 1
    n_rounds = 1
    for r in list(rust_results.values()) + list(python_results.values()):
        if r.get("runs", 1) > n_runs:
            n_runs = r["runs"]
        if r.get("rounds", 1) > n_rounds:
            n_rounds = r["rounds"]

    print()
    label = f"best-of-{n_runs}" if n_runs > 1 else "single run"
    if n_rounds > 1:
        label += f", {n_rounds} rounds"
    print(f"  [{label}, each: 3 warmup + 20 measured epochs]")
    print(f"  [time per step; delta = flodl vs PyTorch, negative is flodl faster; "
          f"a verdict needs more than {NOISE_SIGMAS:g}σ]")
    if n_rounds > 1:
        print("  [σ is the spread of the delta across rounds, each round giving one "
              "back-to-back pair]")
    print("  [no loss is shown: the rows train on fixed batches to time a step, and where "
          "those are random the last loss is noise]")
    print()

    training = [n for n in all_names if not n.startswith(OPTIM_PREFIX)]
    optim = [n for n in all_names if n.startswith(OPTIM_PREFIX)]

    time_table("Training throughput (forward, loss, backward, optimizer step)",
               training, python_results, rust_results, "benchmark")
    usual_table(training, python_results, rust_results)
    time_table("Optimizer step alone", optim, python_results, rust_results,
               "optimizer", strip=OPTIM_PREFIX)
    memory_table(training, python_results, rust_results)


if __name__ == "__main__":
    main()
