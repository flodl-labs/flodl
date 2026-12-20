---
permalink: /guide/0.10.x/advanced-graphs
channel: 0.10.x
sitemap: true
layout: guide
title: "Advanced Graphs"
prev_url: /guide/0.10.x/graph-builder
prev_title: "The Graph Builder"
next_url: /guide/0.10.x/visualization
next_title: "Visualization"
anchors:
  - id: "tag-and-using---backward-references"
    title: "Tag and Using - backward references"
  - id: "forward-references---recurrent-state"
    title: "Forward references - recurrent state"
  - id: "loops"
    title: "Loops"
  - id: "gate---soft-routing"
    title: "Gate - soft routing"
  - id: "switch---hard-routing"
    title: "Switch - hard routing"
  - id: "performance-internals"
    title: "Performance internals"
  - id: "putting-it-together"
    title: "Putting it together"
  - id: "quick-reference"
    title: "Quick reference"
  - id: "whats-next"
    title: "What's next"
last_modified_at: 2026-12-12T22:41:18+01:00
---

# Advanced Graphs

This tutorial covers the graph builder's advanced constructs: backward
and forward references, loops, gated routing, and conditional branching.

> **Prerequisites**: [The Graph Builder](/guide/0.10.x/graph-builder) covers the
> basics - from, through, build, also, split/merge, tag, map, and
> Graph-as-Module. Everything here builds on those primitives.

> **Runnable example**: [`showcase`](https://github.com/flodl-labs/flodl/tree/main/flodl/examples/showcase) exercises every
> method of the fluent builder in one coherent graph.

## Tag and Using - backward references

The Graph Builder introduced `tag` for naming points in the flow. `using`
consumes those names. When the tag appears *before* the using call in
the builder chain, the value is wired directly - it is available in the
same forward pass with no extra machinery:

```rust
let g = FlowBuilder::from(Linear::new(4, 8)?).tag("hidden")
    .through(GELU)
    .through(cross_attention).using(&["hidden"])
    .build()?;
```

Here `cross_attention` must implement `NamedInputModule` - it receives
the stream and the tagged `"hidden"` tensor via `forward_named(stream, refs)`.

You can wire multiple tags at once:

```rust
.through(fusion).using(&["audio", "video"])
```

The module receives `(stream, {"audio": audio, "video": video})`.

## Forward references - recurrent state

When `using` appears *before* the matching `tag`, the builder creates a
**forward reference**. The value does not exist yet during the current
forward pass, so it is carried in a state buffer between calls to
`g.forward()`.

This is how you build recurrent connections:

```rust
let g = FlowBuilder::from(Linear::new(4, 8)?)
    .through(StateAdd).using(&["memory"]).tag("memory")
    .through(Linear::new(8, 2)?)
    .build()?;
```

Walk through what happens:

1. `using("memory")` appears before `tag("memory")` - the builder
   detects this automatically and creates a state buffer.
2. On the **first** `g.forward(&input)` call, the `"memory"` state is
   nil. The graph auto-fills with zeros, so `StateAdd` computes
   `stream + zeros = stream` (clean pass-through).
3. After execution, the output of the tagged node is captured into the
   state buffer.
4. On the **second** `g.forward(&input)` call, `StateAdd` receives the
   real previous output as the `"memory"` argument.

### Managing state

Two methods control the state buffers:

**reset_state** clears all buffers. Call this when starting a new sequence:

```rust
g.reset_state();
let out = g.forward(&first_input)?; // state starts fresh
```

**detach_state** breaks the gradient chain on state buffers, tagged outputs,
and module internal state without clearing values. Call this between
training steps to prevent the autograd graph from growing without bound:

```rust
for (input, target) in &batches {
    let output = g.forward(&Variable::new(input.clone(), true))?;
    let loss = mse_loss(&output, &Variable::new(target.clone(), false))?;
    loss.backward()?;
    g.detach_state(); // cut gradients, keep values
    optimizer.step()?;
    optimizer.zero_grad();
}
```

### Built-in state primitive

`StateAdd` is a nil-safe additive cell: it sums all non-nil inputs. On
the first pass it acts as a pass-through. On subsequent passes it adds
the previous state to the current stream.

## Loops

The `loop_body` builder repeats a body module, feeding each iteration's
output as the next iteration's input. Four ways to end it cover
different use cases.

### Fixed iteration with for_n

```rust
let g = FlowBuilder::from(encoder)
    .loop_body(refinement_step).for_n(5)
    .through(decoder)
    .build()?;
```

The body runs exactly 5 times. Each iteration builds its own computation
graph, so the backward pass unrolls automatically - backpropagation
through time (BPTT) with no special handling.

`for_n` detects at call time whether refs are needed and skips
indirection when they are not. Loops without `.using()` run a tight
`body.forward()` loop with no HashMap construction.

### A closure as the body

A body does not need its own type. `loop_with` takes the modules the
body uses and a closure over them:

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

The first argument is a `ModuleSet`: one module, a tuple of up to eight,
a `Vec`, or any nesting of those, whole graphs included. The graph
registers them, so their parameters train, move to a device and
checkpoint, and hands them back as the closure's first argument. `x` is
the loop's state and `it` the `LoopStep` of the pass (below).

Plain data, a threshold or a config, is captured by the closure as
usual. **A module must go through the set**: one that is only captured
would run without the graph knowing it, and its parameters would never
train. flodl refuses that twice over. A module moved into the closure is
a compile error naming the captured variable (the closure must be
`Clone`, and modules are not). Anything that slips past, such as a
module behind an `Rc`, is an error on the first training forward. A
tensor you train outside the graph on purpose is wired in with `.tag()`
and `.using()` instead of captured.

An `Rc<M>` in the set shares one module instance. Keep a clone of the
`Rc` and put it in a second graph's set: both graphs train and read the
same weights.

A reusable, named body is still a type implementing `LoopBody` (see
[per-iteration traces](#per-iteration-traces)); both forms get the same
`LoopStep` and end the same ways.

### Conditional loops

A conditional loop takes a condition and a maximum iteration count. The
three verbs are the ones every language has:

| Method | Condition checked | A true condition | Passes |
|--------|-------------------|------------------|--------|
| `while_cond` | before each pass | runs the next pass | 0 to max |
| `do_while_cond` | after each pass | runs the next pass | 1 to max |
| `until_cond` | after each pass | ends the loop | 1 to max |

The condition is a closure returning a `bool`. It receives the current
state and the pass it is asked about:

```rust
.loop_body(refine).while_cond(|x, _| Ok(x.max()?.item()? < 100.0), 20)
.loop_body(refine).until_cond(|_, it| Ok(it.index() >= 3), 20)
```

`it` is a `LoopStep`, the same value a `LoopBody` gets:

- `it.index()` is the pass number, from 0.
- `it.tagged("name")` is a tagged value wired in with `.using(&["name"])`.
- `it.published("name")` is the latest value the body published under
  that name (see [per-iteration traces](#per-iteration-traces)).
  A `while` check before the first pass finds `None`.

So `while (this < that)` is written as it reads:

```rust
.tag("limit")
.loop_body(refine)
.do_while_cond(|_, it| {
    let err = it.published("err").expect("the body publishes it");
    Ok(err.item()? > it.tagged("limit")?.item()?)
}, 20)
.using(&["limit"])
```

Three things hold for these `bool` conditions:

- **The decision is for the whole batch.** One answer ends the loop for
  every sample. To let each sample stop on its own pass, use a mask
  condition, next.
- **Reading a tensor into a `bool` is a host readback**, one GPU sync
  per check. `for_n` has none.
- **A closure has no parameters to train.** A learned condition is a
  module, below.

### Mask conditions - every row decides for itself

The conditions above decide once for the whole batch. A mask condition
lets each sample stop on its own pass. The closure returns a tensor with
one entry per row of the state's dimension 0, non-zero for true:

```rust
.loop_body(refine)
.until_mask(|x, _| x.data().max_dim(-1, false)?.gt_scalar(25.0), 20)
.tag("refine")
```

`while_mask`, `do_while_mask` and `until_mask` follow the same three
verbs. What changes is what happens to a row once it is done:

- It **keeps its state**. Later passes do not change it, so a sample gets
  the result it would get alone, whatever else is in the batch.
- Its gradients flow through the passes it ran, and only those.
- The loop ends when every row is done, or at the budget.
  `graph.loop_steps_per_sample("refine")?` gives the passes each row
  ran; `loop_steps` gives the slowest row's.

Build the mask with tensor comparisons (`gt_scalar`, `lt`, `logical_and`,
...) and do not read it back: the loop reads one "all done" flag per
pass for you.

What a mask does not do:

- **It saves no compute for finished rows while others run.** They still
  go through the body; their result is discarded. `compact()`, below,
  is the form that does save it.
- **A body that mixes rows sees them.** Batch statistics include the
  finished rows.
- **Published values** are published for every row on every pass that ran.

### Compacting - run the body on the rows not done yet

`.compact()` before a mask condition makes each pass run on the active
rows only, in place of running every row and discarding the finished
ones:

```rust
.loop_body(refine)
.compact()
.until_mask(|x, _| x.data().max_dim(-1, false)?.gt_scalar(25.0), 20)
```

The results, the gradients and the per-row counts are the same. The work
is not: a pass costs what its active rows cost, plus a gather and a
scatter. On an RTX 5060 Ti, one training step of a 3-layer body at batch
256, against the plain mask loop:

| Width | 63% of rows active on average | 33% active |
|-------|-------------------------------|------------|
| 512 (1 layer, batch 128) | 17% slower | 12% slower |
| 1024 | 18% faster | 41% faster |
| 2048 | 20% faster | 38% faster |
| 4096 | 23% faster | 40% faster |

So it pays once a pass is heavy enough for rows to matter, by more the
earlier rows finish, and loses on a small body. It is off by default:
measure your own loop.

In a compact loop the body and the mask closure see the active rows only:

- The state has one row per active row, and the mask returns one entry
  per active row.
- A tagged value wired in with `.using()` is narrowed to the same rows
  when its first dimension is the batch.
- A published value has one row per active row of its pass.
- Anything else per row, such as a tensor the closure captured, you
  narrow yourself with `it.active_rows()`, the batch indices of the rows
  in this pass (`None` while every row is in):

```rust
.until_mask(move |_, it| {
    let mine = match it.active_rows() {
        Some(rows) => target.index_select(0, rows)?,
        None => target.clone(),
    };
    mine.le_scalar((it.index() + 1) as f64)
}, 20)
```

- A body that mixes rows (batch statistics) mixes the active ones only.

`compact()` applies to mask conditions only, and a compact loop cannot
be recorded in a captured CUDA graph, whose shapes are fixed. Both are
errors that say so.

### What a condition costs

A condition adds a fixed cost to every pass, whatever the body's size.
Measured on an RTX 5060 Ti, per pass:

| Loop | Forward | Training step |
|------|---------|---------------|
| `for_n` | none | none |
| `bool` condition (`until_cond`, ...) | about 12 µs | about 15 µs |
| mask condition (`until_mask`, ...) | about 24 µs | about 43 µs |

The figures include a one-kernel condition. Against the body it is
either everything or nothing:

- A loop whose 16 passes take 4 ms or more pays under 7% for a mask, and
  under 1% from 50 ms.
- A loop whose 16 passes take 0.2 ms takes 0.57 ms with a mask. On a body
  that small, a mask only pays when it saves most of the budget: 16
  masked passes cost about as much as 51 plain ones.

What a condition buys is the passes it does not run. A loop that stops at
16 of a 64-pass budget is four times faster than one that runs the
budget, at every size measured.

A learned per-row halt is a body that publishes its halting score and a
mask that reads it. The mask is a hard decision with no gradient, so the
halting head learns only from a loss on the published score (read it
back with `graph.traces("halt")`):

```rust
.loop_with((block, halt), |(block, halt), x, it| {
    let h = block.forward(x)?;
    it.publish("halt", halt.forward(&h)?);
    Ok(h)
})
.until_mask(|_, it| it.published("halt").unwrap().data().squeeze(-1)?.gt_scalar(0.0), 20)
```

### Condition modules

`while_module`, `do_while_module` and `until_module` take a `Module` in
place of the closure. Its single output is true when positive (> 0), and
its parameters are the graph's, so it trains:

```rust
.loop_body(refine).until_module(LearnedHalt::new(hidden_dim)?, 20)
```

**LearnedHalt(dim)** - a learnable linear probe that projects the state
to a scalar. The network learns when to stop (ACT pattern). Has trainable
parameters.

**ThresholdHalt(val)** - positive when the max element of the state
exceeds the threshold. Parameter-free.

Both are halt signals, so they belong in `until_module`. A condition
module that implements `NamedInputModule` receives the `.using()` tags.

### Leaving a loop from the body

A `LoopBody` can end any loop, `for_n` included, as `break` would:

```rust
fn step(&self, x: &Variable, _refs: &Refs, it: &mut LoopStep) -> Result<Variable> {
    let h = self.block.forward(x)?;
    if it.index() >= 2 && self.settled(&h)? {
        return it.stop(h);   // h is the loop's output, no further pass
    }
    Ok(h)                    // returning is "continue"
}
```

### Changing a loop's depth

The number a loop is built with is a budget, addressed by the loop's
tag. `for_n` runs exactly that many passes, a conditional loop at most:

```rust
let g = FlowBuilder::from(embed)
    .loop_body(block).for_n(6).tag("refine")
    .build()?;

g.set_loop_iterations("refine", 8)?;   // same weights, 8 passes
g.loop_iterations("refine")?;          // 8
g.loop_steps("refine")?;               // passes the last forward ran
```

A loop trained at one depth can be evaluated at another, or the depth
drawn per training step. `loop_steps` is the realised depth of a
conditional loop. The `_at` forms (`set_loop_iterations_at("encoder.refine", 8)`)
reach a loop in a nested graph.

Inside a captured CUDA graph a `bool` or module condition cannot be
recorded: it is read on the host at every pass, and a replay runs no
host code, so the loop refuses the capture. `for_n` can, and so can a
mask condition, which decides on the device: the replay runs the full
budget and gives the same values, because finished rows are frozen. The capture records the depth the
loop had, and a replay is refused once `set_loop_iterations` changed it:
capture again.

### Loops with Using - external references

Loop bodies often need access to data that does not change between
iterations:

```rust
let g = FlowBuilder::from(identity).tag("image")
    .through(h0_init)
    .loop_body(attention_step).for_n(n_glimpses).using(&["image"]).tag("attention")
    .through(decoder)
    .build()?;
```

The loop body receives the tagged ref at every iteration: through
`forward_named(state, refs)` for a `NamedInputModule`, through `refs` and
`it.tagged("image")` for a `LoopBody`, and through `it.tagged("image")`
in a `loop_with` closure. A condition can read it the same way.

### Auto-reset before loop iteration

Loop bodies with internal mutable state override `reset()` on Module:

```rust
impl Module for AttentionStep {
    fn reset(&self) {
        self.location.set(None); // clear stale state
    }
    // ...
}
```

Loops call `reset()` on the body before iterating, preventing stale
tensors whose grad_fns reference freed saved tensors from crashing
backward.

### Composing loop interfaces

A loop body can override any combination:

| Method | Effect |
|--------|--------|
| `reset()` | Auto-reset before each forward |
| `as_named_input()` | Named ref forwarding from `using()` |
| `detach_state()` | Gradient chain breaking between training steps |

### Per-iteration traces

Loop bodies often need to publish auxiliary values per iteration: the
running loss, an intermediate quality score, a confidence number, a
halting probability. These are not the body's main output (which the
runner already feeds to the next iteration) but observation signals
for the loss closure or for downstream analysis.

The canonical pattern is `LoopBody` + `LoopStep`. The body implements
`step(input, refs, it)` and calls `it.publish("name", value)` for
each per-iteration output it wants to expose; the runner harvests
each step's emit map and appends entries into per-name vectors on
the loop node. Same API across single-GPU, multi-GPU, and the El Che
DDP path.

```rust
use flodl::{LoopBody, LoopStep, Variable, forward_via_step};

struct RefinementBlock {
    quality_head: Linear,
    inner: Graph,
}

impl LoopBody for RefinementBlock {
    fn step(&self, x: &Variable, _refs: &Refs, it: &mut LoopStep)
        -> Result<Variable>
    {
        let refined = self.inner.forward(x)?;
        let quality = self.quality_head.forward(&refined)?;
        it.publish("quality", quality.clone());
        it.publish("step_loss", refined.norm()?);
        Ok(refined)
    }
}

impl Module for RefinementBlock {
    fn forward(&self, x: &Variable) -> Result<Variable> {
        forward_via_step(self, x)
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> { Some(self) }
    fn parameters(&self) -> Vec<Parameter> {
        // ... usual delegation
    }
}
```

Read the published traces back from the graph after a forward pass:

```rust
let _ = graph.forward(&x)?;

let qualities = graph.traces("quality");   // Vec<Variable>, one per iteration
let losses    = graph.traces("step_loss"); // Vec<Variable>, one per iteration

// `graph.traces(name)` returns the published `Variable`s directly.
// Backward through these is fully supported -- gradients flow through
// the per-iteration outputs into the loop body's parameters.
```

Sparse emits are allowed: a step that does not call
`it.publish("name", ...)` simply does not grow that name's vector,
so `traces["name"].len() <= n_iter`. `LoopStep::publish` panics on
duplicate names within a single step (per-step dedup, always-on);
cross-loop name reuse and tag-vs-trace key collisions are validated
once per graph the first time traces are observed.

`forward_via_step` is the shorthand for "this body has no standalone
forward semantics, run it via the loop runner". Pair it with
`as_loop_body()` returning `Some(self)` and the body works
identically inside `loop_body(...).for_n(n)` and outside (where the
emitter is a no-op).

#### Single-stream legacy: `Module::trace()`

For loop bodies that publish exactly one per-iteration value and do
not need DDP-safe state (single-GPU only), the older
`Module::trace() -> Option<Variable>` shortcut still compiles. It
returns the most recently produced trace, the runner appends it
under the implicit name set by the loop's `tag(...)`. Reach for
`LoopBody` + `LoopStep` whenever you need more than one stream,
sparse emits, or DDP support.

## Gate - soft routing

`gate` implements mixture-of-experts style routing. A router module
produces weights, all expert modules execute, and their outputs are
combined using the router's weights:

```rust
let g = FlowBuilder::from(Linear::new(4, 8)?).tag("features")
    .through(GELU)
    .gate(SoftmaxRouter::new(8, 3)?, modules![expert_a, expert_b, expert_c])
        .using(&["features"])
    .through(Linear::new(8, 2)?)
    .build()?;
```

Key properties:

- **All experts execute** on every forward pass. For sparse execution,
  use switch instead.
- **The router owns normalization.** SoftmaxRouter produces weights that
  sum to 1.
- **Using wires to the router**, not the experts. The router can make
  routing decisions based on earlier representations.
- **Vectorized combination.** Gate routing is vectorized internally: all
  expert outputs are stacked into a single tensor, then combined via
  broadcast multiply + sum in approximately 3 kernel launches regardless
  of expert count (compared to 3N with naive per-expert accumulation).
  This is transparent to the user - just use `.gate()` as before.

### Built-in routers

**SoftmaxRouter(dim, n)** - linear projection to n logits, then softmax:

```rust
gate(SoftmaxRouter::new(hidden, 3)?, modules![...])
```

**SigmoidRouter(dim, n)** - sigmoid gating, each expert independent:

```rust
gate(SigmoidRouter::new(hidden, 2)?, modules![...])
```

Both routers implement `NamedInputModule` - they sum Using refs into the
input before projection, so extra context does not change the input
dimension.

## Switch - hard routing

`switch` selects a single branch to execute based on the router's output.
Only the selected branch runs:

```rust
let g = FlowBuilder::from(Linear::new(4, 8)?).tag("features")
    .through(GELU)
    .switch(ArgmaxSelector::new(8, 2)?, modules![light_path, heavy_path])
        .using(&["features"])
    .through(Linear::new(8, 2)?)
    .build()?;
```

Key properties:

- **The router returns 0-based branch indices** — either a single scalar
  index for the whole stream, or one index per row of dim 0.
- **Per-sample routing is the batched default.** With one index per row,
  each sample goes to its own branch, only the branches that received rows
  run, and rows come back in their original order. `ArgmaxSelector` routes
  per sample; `FixedSelector` emits a scalar.
- **Selection is non-differentiable.** Gradients flow through whichever
  branch each sample was routed to.
- **Using refs go to the router**, not the branches.

A selector that emits neither one index nor one-per-row is a loud error, as
is a per-row index naming a branch that does not exist (the error names the
offending row).

One consequence of per-sample routing to keep in mind: a branch sees only the
rows routed to it, so batch-dependent layers inside a branch (BatchNorm above
all) compute their statistics over that sub-batch, not the full batch - and a
branch that received no rows does not run at all, so its buffers do not update
and its parameters get no gradient that step. This is inherent to conditional
computation, not a flodl quirk, but it means a branch that wins only a couple
of rows per batch trains on very noisy statistics. Prefer LayerNorm inside
switch branches, or keep the routing distribution balanced.

### Built-in selectors

**FixedSelector(idx)** - always picks the same branch:

```rust
switch(FixedSelector::new(0), modules![branch_a, branch_b])
```

**ArgmaxSelector(dim, n)** - learnable projection, picks the highest logit
per sample:

```rust
switch(ArgmaxSelector::new(hidden, 3)?, modules![...])
```

Routing is per row of dim 0. A stream with extra leading dims (for example
`[Batch, Time, features]`) yields one index per (row, step), which switch
rejects rather than misroute - flatten the leading dims into rows first if
per-step routing is what you want.

### Build-time validation

The builder validates that `using()` refs are only wired to modules
that implement `NamedInputModule`. If a router does not support named
inputs, the builder returns a clear error at `build()` time - not a
runtime crash.

## Performance internals

`Graph::build()` pre-computes a routing table at build time. Every node's
successor list and reference wiring is resolved into Vec-indexed routes
instead of HashMap lookups, and execution buffers are cached across
forward calls. There is zero HashMap allocation during inference. This
means graphs have near-zero framework overhead after build - the cost
is dominated by the modules themselves.

## Putting it together

```rust
let h = 8;

// Reusable sub-graph.
let block = FlowBuilder::from(Linear::new(h, h)?)
    .through(GELU)
    .through(LayerNorm::new(h)?)
    .build()?;

// Main model.
let model = FlowBuilder::from(Linear::new(4, h)?).tag("input")
    .through(GELU)
    .split(modules![Linear::new(h, h)?, Linear::new(h, h)?])
        .merge(MergeOp::Mean)
    .also(Linear::new(h, h)?)
    .loop_body(block).for_n(2).tag("refined")
    .gate(SoftmaxRouter::new(h, 2)?, modules![Linear::new(h, h)?, Linear::new(h, h)?])
        .using(&["input"])
    .switch(ArgmaxSelector::new(h, 2)?, modules![Linear::new(h, h)?, Linear::new(h, h)?])
        .using(&["refined"])
    .through(StateAdd).using(&["memory"]).tag("memory")
    .loop_body(Linear::new(h, h)?).while_cond(|x, _| Ok(x.max()?.item()? <= 100.0), 5)
    .through(Linear::new(h, 2)?)
    .build()?;

// Train.
let params = model.parameters();
let optimizer = Adam::new(&params, 0.001);
model.train();

for step in 0..num_steps {
    let output = model.forward(&input)?;
    let loss = mse_loss(&output, &target)?;
    loss.backward()?;
    model.detach_state();
    optimizer.step()?;
    optimizer.zero_grad();
}

// Evaluate on a new sequence.
model.eval();
model.reset_state();
let output = model.forward(&test_input)?;
```

## Quick reference

| Construct | Builder call | Behavior |
|-----------|-------------|----------|
| Auxiliary input | `input(&["name"])` | Named entry point, consumed via using |
| Backward ref | `tag("x")` ... `using(&["x"])` | Direct wire, same pass |
| Forward ref | `using(&["x"])` ... `tag("x")` | State buffer, cross-pass |
| Fixed loop | `loop_body(body).for_n(n)` | Exactly n iterations |
| Closure body | `loop_with(modules, \|m, x, it\| ..)` then any loop form | Body written inline over registered modules |
| While loop | `loop_body(body).while_cond(cond, max)` | 0..max, runs while true, check before body |
| Do-while loop | `loop_body(body).do_while_cond(cond, max)` | 1..max, runs while true, check after body |
| Until loop | `loop_body(body).until_cond(cond, max)` | 1..max, runs until true, check after body |
| Per-sample condition | `..._mask(\|x, it\| mask, max)` for each of the three | One mask entry per row; a done row keeps its state |
| Compacting | `.compact()` before a mask condition | Each pass runs on the rows not done yet |
| Learned condition | `..._module(module, max)` for each of the three | Module output positive = true |
| Break | `return it.stop(h)` in `LoopBody::step` | Ends any loop with `h` as its output |
| Loop depth | `tag("l")` ... `graph.set_loop_iterations("l", n)` | Changes the budget between forwards |
| Loop + ref | `loop_body(body).for_n(n).using(&["x"])` | External ref at each iteration |
| Auto-reset | override `reset()` on Module | Loop resets body before iterating |
| Soft routing | `gate(router, modules![...])` | All execute, weighted sum |
| Hard routing | `switch(router, modules![...])` | One executes, index select |
| Device placement | `g.move_to_device(Device::CUDA(0))` | Move params + state |

## What's next

For hierarchical model composition - freezing subgraphs, loading
checkpoints into subtrees, cross-boundary observation - see the
[Graph Tree](/guide/0.10.x/graph-tree) tutorial.

For DOT/SVG output of your graphs, see
[Visualization](/guide/0.10.x/visualization).

