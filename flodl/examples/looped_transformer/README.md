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
one to two minutes on a CPU.

## The model

```rust
FlowBuilder::from(Embedding::new(2, D)?)
    .loop_with((blocks, (norm, head)), |(blocks, (norm, head)), x, it| {
        let h = blocks[it.index() % blocks.len()].forward(x)?;
        it.publish("logits", head.forward(&norm.forward(&h)?)?);
        Ok(h)
    })
    .for_n(6)                   // six passes through one block
    .build()
```

The loop body is a closure over the modules it uses: it runs the block
and publishes a readout, so the answer can be read after every pass
(`graph.traces("logits")`). With `--inject` the embedded input is tagged,
wired into the loop with `.using(&["x0"])`, and the closure adds
`it.tagged("x0")` to the state before each pass.

`--stacked` gives the body six blocks, one per pass: an ordinary 6-layer
transformer with the same readout and the same loss.

## The task

Running parity of 16 random bits: token i is bit i, target i is the XOR
of bits 0 to i. A fixed eighth of the 65,536 possible sequences is never
drawn in training, and every number below is measured on 2,048 draws
from those.
A sequence counts only if all 16 of its outputs are right.

## What it shows

Percent of unseen sequences fully right after each pass, 1,500 training
steps. Each cell is the median of eleven runs (seeds 0 to 10) with the
lowest and highest in brackets:

| model | parameters | pass 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| looped | 50,370 | 0.1 | 8.9 | 51.6 | 90.5 | 99.0 | 99.5 (98.2 to 99.7) |
| looped, `--inject` | 50,370 | 0.0 | 4.6 | 50.8 | 90.8 | 98.9 | 99.5 (88.9 to 100.0) |
| `--stacked` | 300,290 | 0.6 | 33.6 | 83.8 | 98.3 | 99.8 | 99.9 (99.3 to 100.0) |
| `--passes 1` | 50,370 | 0.3 (0.0 to 3.0) | | | | | |

- **Depth from reuse.** Applied once, the block cannot do the task.
  Applied six times it solves it, and the answer forms pass by pass.
- **A sixth of the weights.** Six distinct blocks end about half a point
  above one block looped six times. They get there in fewer passes, and
  more evenly from run to run.
- **Depth chosen at run time.** The trained weights, loaded into a longer
  loop, hold their accuracy: a median of 99.4% at 8 passes (97.6 to 99.9)
  and 99.0% at 12 (95.9 to 99.8). With `--inject`, 99.5% at 8 (97.6 to
  99.9) and 99.4% at 12 (94.8 to 99.7). Its one low run at 6 passes, 88.9%,
  reaches 99.5% at 8: the answer was still forming.

## What it does not show

- A toy task, on a CPU. A seed fixes the run on one machine, not across
  machines: thread count and the float code path differ, so expect a
  result inside the brackets, not the same digits.
- Re-adding the input neither helped nor hurt here. It is the usual
  choice in larger looped models, where it keeps the prompt in view
  across many passes.
- A block trained with one pass gains nothing from extra passes at test
  time (0.0 to 0.2% at 3 and at 7): iteration has to be trained for.
- The learning rate decays to zero over the run, and that matters. At a
  constant rate the looped model reaches 99% and then jumps in and out of
  the solution, so its last step is a lottery; the stacked model does
  not.

## What it covers

- `loop_body(..).for_n(n)`: a loop as a graph node, weights shared across
  passes
- `loop_with` for a closure body, `LoopStep::publish`, and `Graph::traces` to read
  a value from every pass
- `.tag()` and `.using()` to hand an earlier value to every pass
- `LoopStep::index` for the pass number, and `Graph::set_loop_iterations`
  to run the trained loop at another depth
- `also()` for the block's two residual connections
- `MultiheadAttention` with `RotaryEmbedding`
