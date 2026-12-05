# Looped transformer

One transformer block applied several times with the same weights, where
a standard transformer would stack that many distinct blocks.

```sh
cargo run --release --example looped_transformer
cargo run --release --example looped_transformer -- --inject    # re-add the input before each pass
cargo run --release --example looped_transformer -- --stacked   # 6 distinct blocks instead
cargo run --release --example looped_transformer -- --passes 1  # the block applied once
```

Options: `--passes N` (6), `--steps N` (1500), `--seed N` (0), `--inject`,
`--stacked`, `--svg PATH` (writes the graph, needs graphviz). A run takes
about two minutes on a CPU.

## The model

```rust
FlowBuilder::from(Embedding::new(2, D)?)
    .loop_body(Pass::new(1)?)   // one block
    .for_n(6)                   // six passes through it
    .build()
```

`Pass` is the loop body: it runs the block and publishes a readout, so
the answer can be read after every pass (`graph.traces("logits")`). With
`--inject` the embedded input is tagged and wired into every pass:

```rust
FlowBuilder::from(Embedding::new(2, D)?)
    .tag("x0")
    .loop_body(Pass::new(1)?)
    .for_n(6)
    .using(&["x0"])
    .build()
```

`--stacked` gives the body six blocks, one per pass: an ordinary 6-layer
transformer with the same readout and the same loss.

## The task

Running parity of 16 random bits: token i is bit i, target i is the XOR
of bits 0 to i. A fixed eighth of the 65,536 possible sequences is never
drawn in training, and every number below is measured on 2,048 of those.
A sequence counts only if all 16 of its outputs are right.

## What it shows

Percent of unseen sequences fully right after each pass, 1,500 training
steps, seeds 0, 1 and 2:

| model | parameters | seed | pass 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|
| looped | 50,370 | 0 | 1.0 | 15.3 | 76.6 | 97.9 | 99.7 | 99.7 |
| | | 1 | 6.2 | 54.0 | 86.0 | 97.1 | 99.7 | 99.9 |
| | | 2 | 0.0 | 8.0 | 64.4 | 97.1 | 99.6 | 99.7 |
| looped, `--inject` | 50,370 | 0 | 0.2 | 6.9 | 37.7 | 74.8 | 95.6 | 98.6 |
| | | 1 | 1.3 | 52.5 | 85.2 | 90.4 | 95.3 | 99.0 |
| | | 2 | 1.3 | 47.9 | 84.6 | 97.4 | 99.6 | 99.7 |
| `--stacked` | 300,290 | 0 | 4.4 | 95.0 | 99.0 | 99.6 | 99.9 | 100.0 |
| | | 1 | 19.1 | 77.0 | 87.8 | 97.3 | 99.5 | 99.6 |
| | | 2 | 16.1 | 76.3 | 98.4 | 99.5 | 99.7 | 100.0 |
| `--passes 1` | 50,370 | 0, 1, 2 | 0.5, 6.5, 0.7 | | | | | |

- **Depth from reuse.** Applied once, the block cannot do the task.
  Applied six times it solves it, and the answer forms pass by pass.
- **A sixth of the weights.** Six distinct blocks end within half a point
  of one block looped six times. They get there in fewer passes, and in
  fewer training steps.
- **Depth chosen at run time.** The trained weights, loaded into a longer
  loop, hold their accuracy: 99.7, 99.9 and 99.5% at 8 passes, and 99.7,
  99.8 and 98.5% at 12. With `--inject`: 98.7, 99.1 and 99.7% at 8, and
  97.4, 98.6 and 99.4% at 12.

## What it does not show

- A toy task, on a CPU, three seeds. The spread between seeds is in the
  table; a single run can land anywhere in it.
- Re-adding the input did not help here. It is the usual choice in larger
  looped models, where it keeps the prompt in view across many passes.
- The model does not generalise to longer sequences than it trained on.
- A block trained with one pass gains nothing from extra passes at test
  time: iteration has to be trained for.

## What it covers

- `loop_body(..).for_n(n)`: a loop as a graph node, weights shared across
  passes
- `LoopBody::step` with `TraceEmit::publish`, and `Graph::traces` to read
  a value from every pass
- `.tag()` and `.using()` to hand an earlier value to every pass
- `also()` for the block's two residual connections
- `MultiheadAttention` with `RotaryEmbedding`
