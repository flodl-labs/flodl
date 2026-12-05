//! Looped transformer: one block, applied several times with the same weights.
//!
//! A standard transformer stacks N blocks, each with its own weights. A
//! looped one runs a single block N times, feeding each pass's output into
//! the next: the depth of N blocks, the weights of one. This example
//! trains one on a task a single pass cannot solve, reads the answer out
//! after every pass, then runs the trained block for more passes than it
//! was trained with.
//!
//! Task: running parity of 16 random bits. Token i is bit i, target i is
//! the XOR of bits 0..=i. One eighth of all 65,536 sequences is never
//! drawn in training; accuracy is measured on those only.
//!
//! ```sh
//! cargo run --release --example looped_transformer
//! cargo run --release --example looped_transformer -- --inject    # re-add the input before each pass
//! cargo run --release --example looped_transformer -- --stacked   # 6 distinct blocks instead
//! cargo run --release --example looped_transformer -- --passes 1  # the block applied once
//! ```
//!
//! Options: `--passes N` (6), `--steps N` (1500), `--seed N` (0),
//! `--inject`, `--stacked`, `--svg PATH` (needs graphviz).

use std::cell::Cell;
use std::collections::HashMap;

use flodl::*;

const BITS: usize = 16;
const D: i64 = 64;
const HEADS: i64 = 4;

// ------------------------------------------------------------------ model

/// One pre-norm transformer block: x + attn(norm(x)), then x + mlp(norm(x)).
fn block() -> Result<Graph> {
    let attn = FlowBuilder::from(LayerNorm::new(D)?)
        .through(MultiheadAttention::new(D, HEADS)?.rotary(RotaryEmbedding::new(D / HEADS, 64)?)?)
        .build()?;
    let mlp = FlowBuilder::from(LayerNorm::new(D)?)
        .through(Linear::new(D, 4 * D)?)
        .through(GELU)
        .through(Linear::new(4 * D, D)?)
        .build()?;
    FlowBuilder::from(Identity).also(attn).also(mlp).build()
}

/// The looped model: embed once, run the loop body `passes` times.
///
/// `blocks` is what makes it looped or stacked. One block: every pass
/// reuses it. `passes` blocks: each pass has its own, an ordinary
/// transformer of that depth. With `inject`, the embedded input is tagged
/// and handed to every pass through `.using()`.
fn model(blocks: usize, passes: usize, inject: bool) -> Result<Graph> {
    let body = Pass::new(blocks)?;
    let embed = FlowBuilder::from(Embedding::new(2, D)?);
    if inject {
        embed
            .tag("x0")
            .loop_body(body)
            .for_n(passes)
            .using(&["x0"])
            .build()
    } else {
        embed.loop_body(body).for_n(passes).build()
    }
}

/// The loop body: run this pass's block, then publish what the model
/// would answer if it stopped here.
struct Pass {
    blocks: Vec<Graph>,
    norm: LayerNorm,
    head: Linear,
    /// Which pass of the current forward this is.
    at: Cell<usize>,
}

impl Pass {
    fn new(blocks: usize) -> Result<Self> {
        Ok(Pass {
            blocks: (0..blocks).map(|_| block()).collect::<Result<_>>()?,
            norm: LayerNorm::new(D)?,
            head: Linear::new(D, 2)?,
            at: Cell::new(0),
        })
    }
}

impl LoopBody for Pass {
    fn step(
        &self,
        x: &Variable,
        refs: &HashMap<String, Variable>,
        emit: &mut TraceEmit<'_>,
    ) -> Result<Variable> {
        let block = &self.blocks[self.at.get() % self.blocks.len()];
        self.at.set(self.at.get() + 1);
        // `refs` holds what `.using()` wired in: the embedded input, when
        // the model was built with injection.
        let h = match refs.get("x0") {
            Some(x0) => block.forward(&x.add(x0)?)?,
            None => block.forward(x)?,
        };
        emit.publish("logits", self.head.forward(&self.norm.forward(&h)?)?);
        Ok(h)
    }
}

impl Module for Pass {
    fn forward(&self, x: &Variable) -> Result<Variable> {
        forward_via_step(self, x)
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        Some(self)
    }
    /// The loop calls this before its first pass.
    fn reset(&self) {
        self.at.set(0);
    }
    fn parameters(&self) -> Vec<Parameter> {
        let mut p: Vec<Parameter> = self.blocks.iter().flat_map(|b| b.parameters()).collect();
        p.extend(self.norm.parameters());
        p.extend(self.head.parameters());
        p
    }
}

// ------------------------------------------------------------------- data

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// A fixed eighth of all sequences, chosen by a hash of their bits.
fn held_out(bits: u64) -> bool {
    bits.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61 == 0
}

/// `n` sequences, all held out or none: tokens `[n, BITS]` and targets
/// `[n * BITS]`.
fn batch(rng: &mut XorShift, n: usize, from_held_out: bool) -> Result<(Tensor, Tensor)> {
    let (mut x, mut y) = (Vec::with_capacity(n * BITS), Vec::with_capacity(n * BITS));
    while x.len() < n * BITS {
        let bits = rng.next() & 0xFFFF;
        if held_out(bits) != from_held_out {
            continue;
        }
        let mut parity = 0;
        for i in 0..BITS {
            let bit = (bits >> i) & 1;
            parity ^= bit;
            x.push(bit as i64);
            y.push(parity as i64);
        }
    }
    Ok((
        Tensor::from_i64(&x, &[n as i64, BITS as i64], Device::CPU)?,
        Tensor::from_i64(&y, &[(n * BITS) as i64], Device::CPU)?,
    ))
}

// ------------------------------------------------------------- train, eval

/// The readout of every pass of one forward, each `[n * BITS, 2]`.
fn readouts(model: &Graph, x: &Tensor) -> Result<Vec<Variable>> {
    model.forward(&Variable::new(x.clone(), false))?;
    let traces = model
        .traces("logits")
        .expect("the loop body publishes logits");
    traces.iter().map(|t| t.reshape(&[-1, 2])).collect()
}

/// Per pass, the share of sequences whose every bit is right.
fn exact_match(model: &Graph, x: &Tensor, y: &Tensor) -> Result<Vec<f64>> {
    let _no_grad = NoGradGuard::new();
    let target = y.to_i64_vec()?;
    readouts(model, x)?
        .iter()
        .map(|logits| {
            let pred = logits.data().argmax(1, false)?.to_i64_vec()?;
            let right = pred
                .chunks(BITS)
                .zip(target.chunks(BITS))
                .filter(|(p, t)| p == t)
                .count();
            Ok(right as f64 / (target.len() / BITS) as f64)
        })
        .collect()
}

fn percent(row: &[f64]) -> String {
    let cells: Vec<String> = row.iter().map(|a| format!("{:5.1}", a * 100.0)).collect();
    cells.join(" ")
}

fn count(params: &[Parameter]) -> i64 {
    params.iter().map(|p| p.variable.numel()).sum()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let number =
        |name: &str, default: usize| value(name).map_or(default, |v| v.parse().expect("a number"));
    let (passes, steps, seed) = (
        number("--passes", 6),
        number("--steps", 1500),
        number("--seed", 0),
    );
    let (inject, stacked) = (flag("--inject"), flag("--stacked"));
    let blocks = if stacked { passes } else { 1 };

    manual_seed(seed as u64);
    let mut rng =
        XorShift(0x9E37_79B9_7F4A_7C15 ^ (seed as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
    let net = model(blocks, passes, inject)?;
    let params = net.parameters();
    println!(
        "{} | {passes} pass{}, {blocks} block{} | {} parameters | input re-added: {} | seed {seed}",
        if stacked { "stacked" } else { "looped" },
        if passes == 1 { "" } else { "es" },
        if blocks == 1 { "" } else { "s" },
        count(&params),
        if inject { "yes" } else { "no" },
    );
    if let Some(path) = value("--svg") {
        net.svg(Some(path))?;
        println!("graph written to {path}");
    }

    let (test_x, test_y) = batch(&mut XorShift(12345), 2048, true)?;
    let mut optimizer = Adam::new(&params, 1e-3);
    // The rate decays to zero. At a constant rate the looped model keeps
    // jumping in and out of the solution, and where it stands at the last
    // step is a lottery.
    let schedule = CosineScheduler::new(1e-3, 0.0, steps);
    net.train();
    for step in 1..=steps {
        optimizer.set_lr(schedule.lr(step - 1));
        let (x, y) = batch(&mut rng, 256, false)?;
        let target = Variable::new(y, false);
        // Every pass is asked for the answer: the loss is the mean over
        // the per-pass readouts.
        let per_pass = readouts(&net, &x)?;
        let mut loss = cross_entropy_loss(&per_pass[0], &target)?;
        for logits in &per_pass[1..] {
            loss = loss.add(&cross_entropy_loss(logits, &target)?)?;
        }
        let loss = loss.mul_scalar(1.0 / per_pass.len() as f64)?;

        optimizer.zero_grad();
        loss.backward()?;
        clip_grad_norm(&params, 1.0)?;
        optimizer.step()?;

        if step % 300 == 0 {
            let last = *exact_match(&net, &test_x, &test_y)?.last().unwrap();
            println!(
                "step {step:5} | loss {:.4} | unseen sequences fully right {:5.1}%",
                loss.item()?,
                last * 100.0
            );
        }
    }

    println!("\n% of 2048 unseen sequences fully right, after each pass:");
    println!("  {}", percent(&exact_match(&net, &test_x, &test_y)?));

    // A looped model's depth is a run-time choice: the same weights, in a
    // loop that runs longer than the one they were trained in.
    if !stacked {
        for more in [passes + 2, passes + 6] {
            let deeper = model(1, more, inject)?;
            for (to, from) in deeper.parameters().iter().zip(&params) {
                to.variable
                    .data()
                    .detach()?
                    .copy_(&from.variable.data(), false)?;
            }
            let row = exact_match(&deeper, &test_x, &test_y)?;
            println!(
                "same weights, {more} passes: {:5.1}% after the last",
                row[more - 1] * 100.0
            );
        }
    }
    Ok(())
}
