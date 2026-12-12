//! Loop rows beyond a fixed count: a condition read on the host, a
//! per-sample mask, a depth that changes per step, and a looped
//! transformer with a readout after every pass.
//!
//! The two frameworks must run the same number of passes for a row to
//! compare anything, so every condition here is a real one (a tensor read
//! each pass) arranged to stop at a pass that does not depend on the
//! weights. A learned halt would stop each framework somewhere else.
//!
//! PyTorch equivalents: `benchmarks/python/tier2/loops.py`.

use flodl::*;
use crate::harness::{BenchConfig, BenchResult, run_benchmark, timed_item};

/// Passes a `loop_until` row runs before its condition ends it.
const UNTIL_PASSES: usize = 10;
/// The budget of the conditional rows: more than any of them runs.
const BUDGET: usize = 32;
/// The depths `loop_depth` cycles through, one per step.
const DEPTHS: [usize; 4] = [4, 8, 12, 16];

/// A row's shape: a launch-bound size, where the loop's own cost shows,
/// and a compute-bound one, where the body dominates.
#[derive(Clone, Copy)]
struct Size {
    batch: usize,
    dim: i64,
    layers: usize,
    batches_per_epoch: usize,
}

const LIGHT: Size = Size { batch: 128, dim: 512, layers: 1, batches_per_epoch: 50 };
const HEAVY: Size = Size { batch: 256, dim: 2048, layers: 3, batches_per_epoch: 10 };

/// The pass on which each row of a mask loop is done: row 0 on pass 16,
/// the others spread over passes 4 to 16.
fn mask_targets(batch: usize) -> Vec<f32> {
    (0..batch)
        .map(|r| if r == 0 { 16.0 } else { (4 + (r * 7) % 13) as f32 })
        .collect()
}

/// `layers` residual refinement blocks: x + norm(gelu(linear(x))) each.
fn refine(size: Size, device: Device) -> Result<Graph> {
    let mut fb = FlowBuilder::new();
    for _ in 0..size.layers {
        fb = fb.also(
            FlowBuilder::from(Linear::on_device(size.dim, size.dim, device)?)
                .through(GELU)
                .through(LayerNorm::on_device(size.dim, device)?)
                .build()?,
        );
    }
    fb.build()
}

/// encoder → loop(refine) → decoder, with the loop finished by `finish`.
fn model(
    size: Size,
    device: Device,
    finish: impl FnOnce(LoopBuilder) -> FlowBuilder,
) -> Result<Graph> {
    let d = size.dim;
    let lb = FlowBuilder::from(Linear::on_device(d, d, device)?)
        .through(GELU)
        .through(LayerNorm::on_device(d, device)?)
        .loop_body(refine(size, device)?);
    finish(lb)
        .tag("loop")
        .through(Linear::on_device(d, d, device)?)
        .build()
}

/// Train `model` on random regression batches: forward, MSE, backward,
/// Adam step. `before_step` runs ahead of each step with its index.
fn train(
    name: &str,
    size: Size,
    device: Device,
    model: &Graph,
    before_step: impl Fn(usize) -> Result<()>,
) -> Result<BenchResult> {
    let config = BenchConfig {
        name: name.into(),
        batch_size: size.batch,
        batches_per_epoch: size.batches_per_epoch,
        ..Default::default()
    };
    let opts = TensorOptions { dtype: DType::Float32, device };
    let params = model.parameters();
    let mut optimizer = Adam::new(&params, 1e-3);
    model.train();
    let batches: Vec<(Tensor, Tensor)> = (0..config.batches_per_epoch)
        .map(|_| {
            let x = Tensor::randn(&[size.batch as i64, size.dim], opts).unwrap();
            let y = Tensor::randn(&[size.batch as i64, size.dim], opts).unwrap();
            (x, y)
        })
        .collect();

    run_benchmark(&config, &params, |_epoch, _warmup| {
        let mut total_loss = 0.0;
        for (i, (x, y)) in batches.iter().enumerate() {
            before_step(i)?;
            let input = Variable::new(x.clone(), false);
            let target = Variable::new(y.clone(), false);
            let pred = model.forward(&input)?;
            let loss = mse_loss(&pred, &target)?;

            optimizer.zero_grad();
            loss.backward()?;
            optimizer.step()?;

            total_loss += timed_item(&loss)?;
        }
        Ok(total_loss / batches.len() as f64)
    })
}

// ── loop_until: one host read per pass ──────────────────────────────────

fn until(name: &str, size: Size, device: Device) -> Result<BenchResult> {
    let net = model(size, device, |lb| {
        lb.until_cond(
            |x, it| Ok(it.index() + 1 >= UNTIL_PASSES || x.data().abs()?.max()?.item()? > 1e30),
            BUDGET,
        )
    })?;
    train(name, size, device, &net, |_| Ok(()))
}

pub fn run_until(device: Device) -> Result<BenchResult> {
    until("loop_until", LIGHT, device)
}

pub fn run_until_heavy(device: Device) -> Result<BenchResult> {
    until("loop_until_heavy", HEAVY, device)
}

// ── loop_mask: each row stops on its own pass ───────────────────────────

/// Both ways flodl writes a mask loop, the faster one reported: every row
/// through the body with the finished ones frozen, or `.compact()`, the
/// body on the rows not done yet. PyTorch's side does the same with its
/// two idioms.
fn mask(name: &str, size: Size, device: Device) -> Result<BenchResult> {
    let mut best: Option<(BenchResult, &str)> = None;
    for arm in ["frozen", "compact"] {
        eprintln!("    arm: {arm}");
        let target = Tensor::from_f32(&mask_targets(size.batch), &[size.batch as i64], device)?;
        let net = model(size, device, |lb| {
            let lb = if arm == "compact" { lb.compact() } else { lb };
            lb.until_mask(
                move |_, it| {
                    let mine = match it.active_rows() {
                        Some(rows) => target.index_select(0, rows)?,
                        None => target.clone(),
                    };
                    mine.le_scalar((it.index() + 1) as f64)
                },
                BUDGET,
            )
        })?;
        let result = train(name, size, device, &net, |_| Ok(()))?;
        let per_step = result.median_epoch_ms / size.batches_per_epoch as f64;
        eprintln!("    arm {arm}: {per_step:.3} ms/step");
        if best.as_ref().is_none_or(|(b, _)| result.median_epoch_ms < b.median_epoch_ms) {
            best = Some((result, arm));
        }
    }
    let (result, arm) = best.expect("two arms ran");
    eprintln!("    best: {arm}");
    Ok(result)
}

pub fn run_mask(device: Device) -> Result<BenchResult> {
    mask("loop_mask", LIGHT, device)
}

pub fn run_mask_heavy(device: Device) -> Result<BenchResult> {
    mask("loop_mask_heavy", HEAVY, device)
}

// ── loop_depth: the depth is set per step ───────────────────────────────

pub fn run_depth(device: Device) -> Result<BenchResult> {
    let net = model(LIGHT, device, |lb| lb.for_n(DEPTHS[0]))?;
    train("loop_depth", LIGHT, device, &net, |step| {
        net.set_loop_iterations("loop", DEPTHS[step % DEPTHS.len()])
    })
}

// ── looped_transformer: one block, six passes, a readout after each ─────

const VOCAB: i64 = 256;
const D_MODEL: i64 = 256;
const HEADS: i64 = 4;
const SEQ_LEN: i64 = 64;
const PASSES: usize = 6;

pub fn run_looped_transformer(device: Device) -> Result<BenchResult> {
    let config = BenchConfig {
        name: "looped_transformer".into(),
        batch_size: 64,
        batches_per_epoch: 10,
        ..Default::default()
    };
    let d = D_MODEL;
    // One pre-norm block, the readout applied after every pass, and the
    // embedded input re-added before each one.
    let block = (
        LayerNorm::on_device(d, device)?,
        MultiheadAttention::on_device(d, HEADS, device)?,
        LayerNorm::on_device(d, device)?,
        Linear::on_device(d, 4 * d, device)?,
        Linear::on_device(4 * d, d, device)?,
    );
    let readout = (LayerNorm::on_device(d, device)?, Linear::on_device(d, VOCAB, device)?);
    let net = FlowBuilder::from(Embedding::on_device(VOCAB, d, device)?)
        .tag("x0")
        .loop_with((block, readout), |((n1, attn, n2, fc1, fc2), (norm, head)), x, it| {
            let x = x.add(it.tagged("x0")?)?;
            let x = x.add(&attn.forward(&n1.forward(&x)?)?)?;
            let h = x.add(&fc2.forward(&fc1.forward(&n2.forward(&x)?)?.gelu()?)?)?;
            it.publish("logits", head.forward(&norm.forward(&h)?)?);
            Ok(h)
        })
        .for_n(PASSES)
        .using(&["x0"])
        .build()?;

    let params = net.parameters();
    let mut optimizer = Adam::new(&params, 1e-3);
    net.train();
    let opts = TensorOptions { dtype: DType::Int64, device };
    let batch = config.batch_size as i64;
    let batches: Vec<(Tensor, Tensor)> = (0..config.batches_per_epoch)
        .map(|_| {
            let x = Tensor::randint(0, VOCAB, &[batch, SEQ_LEN], opts).unwrap();
            let y = Tensor::randint(0, VOCAB, &[batch * SEQ_LEN], opts).unwrap();
            (x, y)
        })
        .collect();

    run_benchmark(&config, &params, |_epoch, _warmup| {
        let mut total_loss = 0.0;
        for (x, y) in &batches {
            let target = Variable::new(y.clone(), false);
            net.forward(&Variable::new(x.clone(), false))?;
            // The loss reads every pass's readout.
            let mut loss: Option<Variable> = None;
            for logits in net.traces("logits").expect("the body publishes logits") {
                let l = cross_entropy_loss(&logits.reshape(&[-1, VOCAB])?, &target)?;
                loss = Some(match loss {
                    Some(sum) => sum.add(&l)?,
                    None => l,
                });
            }
            let loss = loss.expect("at least one pass");

            optimizer.zero_grad();
            loss.backward()?;
            optimizer.step()?;

            total_loss += timed_item(&loss)?;
        }
        Ok(total_loss / batches.len() as f64)
    })
}
