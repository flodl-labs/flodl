---
title: "Loops that read like loops"
subtitle: "flodl 0.10.0 is a small release with one focus: loops inside a graph. It also comes with a new benchmark run, and a correction to the old one."
date: 2026-12-20
description: "flodl 0.10.0 redesigns graph loops: a condition is a closure returning a bool, a body can be a closure over its modules, a loop's depth is a setting, and each sample of a batch can stop on its own pass. The release breaks one call on purpose. It also reruns the benchmark suite against PyTorch written the fastest way, which retires the 31% headline."
---

0.10.0 is a small release. Most of it is one thing: a loop inside a graph
now reads like the loop it is.

## A condition is a closure, and `while` means while

```rust
.loop_body(refine).while_cond(|x, _| Ok(x.max()?.item()? < 100.0), 20)
.loop_body(refine).until_cond(|_, it| Ok(it.index() >= 3), 20)
```

The closure gets the current state and the pass it is asked about, and
returns a `bool`. `while_cond` runs while it is true, `until_cond` stops
when it is, and `do_while_cond` is new. A body can also leave any loop by
itself, with `return it.stop(h)`.

Before this release a condition was a module, and `while_cond` stopped when
its output turned positive, which is the opposite of what the word says.

## A body can be a closure too

```rust
let g = FlowBuilder::from(embed)
    .tag("x0")
    .loop_with((block, norm, head), |(block, norm, head), x, it| {
        let h = block.forward(&x.add(it.tagged("x0")?)?)?;
        it.publish("logits", head.forward(&norm.forward(&h)?)?);
        Ok(h)
    })
    .for_n(6)
    .using(&["x0"])
    .build()?;
```

No struct, no trait impls, no hand-written `parameters()`. The modules go
in as the first argument and the graph registers them, so they train, move
to a device and checkpoint. A module the closure captures without declaring
would run and never train, so it is refused.

## Depth is a setting, and each sample can stop on its own

`graph.set_loop_iterations("refine", 8)` changes the depth of the loop
tagged `refine`, with the weights untouched. A loop trained at one depth is
evaluated at another, or the depth is drawn per step.

`until_mask`, `while_mask` and `do_while_mask` take one mask entry per row
of the batch. A sample that is done keeps its state, and gets the result it
would get alone, whatever else is in the batch.

The [advanced graphs guide](/guide/advanced-graphs) has all of it, and the
new `looped_transformer` example applies one block six times with shared
weights.

## What breaks

- `while_cond` and `until_cond` took a module and now take a closure. The
  module forms are `while_module` and `until_module`. Both old calls fail
  to compile, so no loop changes meaning silently.
- `chunk`, `split`, `unbind` and `expand` return views of their source, as
  PyTorch's do. They returned copies. Code that wrote in place to a piece
  needs a `.copy()`.
- The bundled datasets return an error for an index past their end, where
  they wrapped it.

The full list is in
[UPGRADE.md](https://github.com/flodl-labs/flodl/blob/main/UPGRADE.md).

## New benchmarks, and a correction

I reran the whole suite against PyTorch 2.10: 28 training rows, ten
interleaved rounds, locked GPU clocks. This time PyTorch is written the
fastest way I know for each row.

- Standard models: parity. Both frameworks run the same kernels.
- Loops with a small body: flodl is 15 to 30% faster.
- A streaming data loader on CIFAR-10: 53% faster.
- The optimizer step alone: 23 to 69% faster than PyTorch's defaults, and
  equal to its fused Adam.

The earlier report showed 31% on a transformer and 29% on an MLP, and this
site said "up to 31% faster" on its front page. Those leads came from
running PyTorch as it is usually written, with its default Adam and
`nn.MultiheadAttention`. They still exist against that form, at 28%, 23%
and 10%, and the report now shows both. Against PyTorch at its best, a
GPU-bound model ties, and flodl gets there with its defaults.

The [benchmark page](/benchmark) has every row, and the raw per-round data
is in the repository.

## Also in this release

- `Adam` and `AdamW` pick their GPU kernel by tensor size, and train
  correctly inside a captured CUDA graph.
- `fdl cargo update` refreshes every lockfile in a project in one command.

The rest is in the
[changelog](https://github.com/flodl-labs/flodl/blob/main/CHANGELOG.md).
