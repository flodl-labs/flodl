---
permalink: /guide/0.10.x/training
channel: 0.10.x
sitemap: true
layout: guide
title: "Training"
prev_url: /guide/0.10.x/modules
prev_title: "Modules"
next_url: /guide/0.10.x/graph-builder
next_title: "The Graph Builder"
anchors:
  - id: "loss-functions"
    title: "Loss Functions"
  - id: "optimizers"
    title: "Optimizers"
  - id: "gradient-clipping"
    title: "Gradient Clipping"
  - id: "device-placement"
    title: "Device Placement"
  - id: "trainer-write-a-step-get-the-loop"
    title: "Trainer: write a step, get the loop"
  - id: "keep-your-own-loop"
    title: "Keep your own loop"
  - id: "the-training-loop"
    title: "The Training Loop"
  - id: "observing-training"
    title: "Observing Training"
  - id: "stateful-graphs---end_step"
    title: "Stateful Graphs - end_step"
  - id: "parameter-groups"
    title: "Parameter Groups"
  - id: "parameter-freezing"
    title: "Parameter Freezing"
  - id: "checkpoints"
    title: "Checkpoints"
  - id: "lr-scheduling"
    title: "LR Scheduling"
  - id: "mixed-precision-training"
    title: "Mixed Precision Training"
  - id: "eval-mode"
    title: "Eval Mode"
  - id: "training-housekeeping"
    title: "Training Housekeeping"
  - id: "reproducibility"
    title: "Reproducibility"
  - id: "complete-example"
    title: "Complete Example"
last_modified_at: 2026-11-29T12:19:23+01:00
---

# Training

This tutorial puts everything together: loss functions, optimizers, gradient
clipping, mixed precision training, and the training loop. It builds on
[Modules](/guide/0.10.x/modules).

> **Runnable examples**: [`sine_wave`](https://github.com/flodl-labs/flodl/tree/main/flodl/examples/sine_wave) is the
> shortest end-to-end loop, [`quickstart`](https://github.com/flodl-labs/flodl/tree/main/flodl/examples/quickstart) adds a
> monitor, and [`mixed_precision`](https://github.com/flodl-labs/flodl/tree/main/flodl/examples/mixed_precision) shows
> `GradScaler` in place.

## Loss Functions

All loss functions are free functions returning a scalar `Variable` ready
for `backward()`.

### Regression Losses

```rust
use flodl::*;

let loss = mse_loss(&pred, &target)?;              // Mean Squared Error
let loss = l1_loss(&pred, &target)?;               // Mean Absolute Error
let loss = smooth_l1_loss(&pred, &target, 1.0)?;   // Huber loss (beta=1.0)
let loss = poisson_nll_loss(&pred, &target, true)?; // Poisson NLL (log_input=true)
```

### Classification Losses

```rust
// Cross-Entropy from raw logits.
// pred: [batch, classes] logits.
// target: [batch] class indices (Int64) or [batch, classes] one-hot/soft labels.
let loss = cross_entropy_loss(&logits, &target)?;

// Negative Log Likelihood - use after log_softmax
let loss = nll_loss(&log_probs, &target)?;

// Binary Cross-Entropy (from probabilities, after sigmoid)
let loss = bce_loss(&probs, &target)?;

// Binary Cross-Entropy with logits (numerically stable - preferred)
let loss = bce_with_logits_loss(&logits, &target)?;

// Focal Loss - down-weights easy examples for class imbalance
let loss = focal_loss(&logits, &target, 0.25, 2.0)?;  // alpha, gamma

// KL Divergence
let loss = kl_div_loss(&log_pred, &target)?;

// CTC Loss - for sequence-to-sequence without alignment (speech, OCR)
let loss = ctc_loss(&log_probs, &targets, &input_lengths, &target_lengths, 0)?;
```

### Metric Learning Losses

```rust
// Triplet margin loss - push negatives away from anchor-positive pairs
let loss = triplet_margin_loss(&anchor, &positive, &negative, 1.0)?;

// Cosine embedding loss - similar pairs close, dissimilar far
let loss = cosine_embedding_loss(&x1, &x2, &labels, 0.5)?;

// Hinge embedding loss - for binary tasks with {-1, +1} labels
let loss = hinge_embedding_loss(&input, &labels, 1.0)?;

// Margin ranking loss - x1 should be ranked higher than x2
let loss = margin_ranking_loss(&x1, &x2, &labels, 0.0)?;
```

## Optimizers

All optimizers implement the `Optimizer` trait:

```rust
pub trait Optimizer {
    fn step(&mut self) -> Result<()>;
    fn zero_grad(&self);
    fn set_lr(&mut self, lr: f64);
    fn set_group_lr(&mut self, group: usize, lr: f64);  // per-group LR
}
```

### SGD

```rust
let optimizer = SGD::new(&params, 0.01, 0.9);  // lr, momentum (0.0 for vanilla SGD)
```

### Adam / AdamW

```rust
let optimizer = Adam::new(&params, 0.001);          // default betas (0.9, 0.999), eps=1e-8
let optimizer = AdamW::new(&params, 0.001, 0.01);   // decoupled weight decay
```

### RMSprop

Adaptive learning rate with exponential moving average of squared gradients:

```rust
let optimizer = RMSprop::new(&params, 0.01);  // default alpha=0.99, eps=1e-8
```

### Adagrad

Accumulates all past squared gradients - works well for sparse features:

```rust
let optimizer = Adagrad::new(&params, 0.01);
```

### RAdam / NAdam

Rectified Adam (variance-aware warmup) and Nesterov-accelerated Adam:

```rust
let optimizer = RAdam::new(&params, 0.001);  // auto-warmup via variance rectification
let optimizer = NAdam::new(&params, 0.001);  // Nesterov momentum with Adam

// Both take L2 weight decay; NAdam's momentum schedule has PyTorch's
// default pace (momentum_decay = 4e-3).
let optimizer = NAdam::new(&params, 0.002)
    .weight_decay(1e-4)
    .momentum_decay(4e-3);
```

Both follow PyTorch's update rule, so a recipe written for
`torch.optim.NAdam` or `torch.optim.RAdam` carries over with the same
hyperparameters.

### Adam's GPU kernels

libtorch can run an `Adam` or `AdamW` step on a GPU in two ways: one
fused kernel that updates every tensor in a single pass, or a handful of
multi-tensor ("foreach") kernels that each do one cheap operation across
all tensors. Neither wins everywhere. The fused kernel is the fastest on
very large parameter sets and on many tiny tensors, but it has a fixed
cost as soon as one tensor reaches 65,536 elements; the foreach kernels
are several times faster on a few mid-sized tensors and about twice as
slow on very large sets.

By default each tensor goes to the kernel that suits it, by size, so
there is nothing to set. The choice is yours when you want it, and it
maps onto PyTorch's `fused=` and `foreach=`:

```rust
use flodl::{Adam, AdamKernel};

let optimizer = Adam::new(&params, 1e-3).kernel(AdamKernel::Fused);
```

`AdamKernel::Auto` is the default, `Fused` and `Foreach` force one path.
All three compute the same update up to float rounding, and the setting
is not part of the saved optimizer state. The size thresholds behind
`Auto` were measured on one card (an RTX 5060 Ti), so if a profile shows
the optimizer step mattering on yours, try the other two. Off the GPU,
`Auto` is the fused path.

## Gradient Clipping

Prevent exploding gradients by clipping between `backward()` and
`optimizer.step()`:

```rust
clip_grad_norm(&params, 1.0)?;   // scale so total L2 norm <= max_norm
```

`clip_grad_value` clamps per element instead. See
[Utilities - Gradient clipping](/guide/0.10.x/utilities#gradient-clipping) for when
to pick which, and why both cost two kernels rather than `2N`.

## Device Placement

By default, all tensors and parameters live on CPU. To train on CUDA, use
`move_to_device` on the graph.

### Moving the model

```rust
let model = build_model()?;

if flodl::gpu_available() {
    model.move_to_device(Device::CUDA(0));
}

// Create optimizer AFTER move_to_device.
let params = model.parameters();
let optimizer = Adam::new(&params, 0.001);
```

## Trainer: write a step, get the loop

flodl's `Trainer` is the universal training entry, working on any Module
(Graph or otherwise), CPU, single GPU, or multi-GPU, all with the same
code. You describe **one training step** as a closure (forward + loss);
`Trainer::builder` owns the rest: the loop, the backward pass, the
optimizer step, the gradient sync, and the device replication.

```rust
// Step closure: takes the replica's model and one batch, returns the
// loss Variable. The framework calls backward + optimizer step + sync.
fn train_step(model: &impl Module, batch: &[Tensor]) -> Result<Variable> {
    let input = Variable::new(batch[0].clone(), false);
    let target = Variable::new(batch[1].to_dtype(DType::Int64)?, false);
    let pred = model.forward(&input)?;
    cross_entropy_loss(&pred, &target)
}

// Three closures: model factory (per-device build), optimizer factory,
// step. Then run().
let handle = Trainer::builder(
    |dev| build_model_on(dev),
    |params| Adam::new(params, 0.001),
    train_step,
)
    .dataset(dataset)
    .batch_size(32)
    .num_epochs(10)
    .run()?;

let state = handle.join()?;  // averaged params + buffers, ready for inference
```

This is the highest-level entry: framework owns the loop, the data
dispatch, the gradient sync (NCCL or CPU averaging), and the
optimizer. The
[ddp-bench](https://github.com/flodl-labs/flodl/tree/main/ddp-bench) suite
is the canonical reference for this pattern across MLP, LeNet, ResNet,
GPT-nano, char-RNN, and conv-AE models, each wired through the same
`train_step` closure.

The same call scales transparently from CPU → single GPU → multi-GPU
single-host → multi-host cluster. On a host with 2+ visible CUDA
devices it auto-promotes to process-per-rank. For mode selection
(`NcclCadence` (default), `CpuAsync`, etc.), heterogeneous-rig
cadence (ElChe), and cluster topology (`fdl.cluster.yml` /
`ClusterBuilder`), see [Multi-GPU Training](/guide/0.10.x/multi-gpu), the
[Heterogeneous & Multi-Host DDP tutorial](/guide/0.10.x/async-ddp), and the
[DDP Reference](/guide/0.10.x/ddp/reference).

### `TrainerConfig` - the config-bag form

When the call site wants every knob in one data struct (e.g.
config-driven launchers), `Trainer::run(model_fn, opt_fn, step_fn,
cfg)` takes a `TrainerConfig`:

```rust
let cfg = TrainerConfig::new(dataset)
    .batch_size(64)
    .num_epochs(50)
    .elche(ElCheConfig::nccl_cadence())         // default; just shown explicitly
    .max_grad_norm(5.0)
    .checkpoint_every(5)
    .save_path("ckpts/run43")
    .resume_from("ckpts/run42")
    .metrics_fn(Arc::new(|m| {
        eprintln!("epoch={} loss={:.4} {:.0}ms", m.epoch, m.avg_loss, m.epoch_ms);
        Ok(())
    }));

Trainer::run(model_factory, optim_factory, train_step, cfg)?.join()?;
```

Same launcher trampoline as `Trainer::builder(...).run()`. Pick
whichever shape matches your call site. Full setter surface in [DDP
Reference: `TrainerConfig<M>`](/guide/0.10.x/ddp/reference#trainerconfigm---the-umbrella).

## Keep your own loop

Want explicit control of the training loop (multi-stage losses, per-step
observation hooks, conditional backward, custom gradient-clipping
placement)? Pick one:

- **Framework owns the loop** (managed tier, recommended):
  `Trainer::builder(...).run()` above; the `train_step` closure is your
  forward + loss.
- **You own the loop body, controller owns scheduling** (cooperative
  tier): `Trainer::builder(...).into_worker()?` returns a `Worker` -
  `next_plan()` / `next_batch()` / `step()` / `finish()` - while the
  controller keeps cadence, partition, eval-election, and checkpointing
  (see [trainer-execution-tiers](https://github.com/flodl-labs/flodl/blob/main/docs/design/trainer-execution-tiers.md)).
- **Explicit per-rank control** (bypass tier, multi-GPU):
  `Ddp::wrap(&model, device, rank, &rendezvous)?`, calling
  `sync_params()` / `all_reduce_gradients()` yourself (see
  [Multi-GPU](/guide/0.10.x/multi-gpu)).
- **Single-device manual loop**: the pattern below.

The choice comes down to two questions, and only the first one is really
about your model:

```mermaid
flowchart TD
    Q1{"Is your step shape one forward,<br/>one backward, one gated sync,<br/>one optimizer step?"}
    Q2{"Do you want to write<br/>the loop body yourself?"}
    MA["Managed<br/>Trainer::run / builder().run()<br/>the framework owns the loop"]
    CO["Cooperative<br/>builder().into_worker()<br/>you own the loop body"]
    BY["Bypass<br/>Ddp::wrap<br/>you own everything"]
    WHY["multi-model or multi-optimizer with distinct<br/>sync cadences, custom collectives,<br/>dynamic resharding mid-run"]
    SAME["same authoritative controller:<br/>cadence, partition, averaging and eval election<br/>are identical, so the trained model is identical"]

    Q1 -- "no" --> BY
    Q1 -- "yes" --> Q2
    Q2 -- "no" --> MA
    Q2 -- "yes" --> CO
    BY -.- WHY
    MA -.- SAME
    CO -.- SAME

    classDef good fill:#e8f5e9,stroke:#66bb6a,color:#1b5e20
    classDef cost fill:#faf0e6,stroke:#c9924f,color:#8a5320
    classDef note fill:#eceff1,stroke:#90a4ae,color:#37474f
    class MA,CO good
    class BY cost
    class WHY,SAME note
```

Managed and cooperative are the **same engine** - they consult one
authoritative controller, so switching between them changes who writes the
`for` loop and nothing about the result. Bypass is a deliberate escape hatch
for step shapes the controller cannot model, not a fallback when the others
feel restrictive.

`flodl-hf` task-head wrappers (e.g. `BertForSequenceClassification`)
`impl Module` directly, so they ride the same `Trainer::builder(...)` /
`Trainer::run(...)` entry - see
[HuggingFace Integration](/guide/0.10.x/flodl-hf) for a fine-tune walkthrough.

## The Training Loop

When you can't or don't want to use `Trainer` (non-Graph custom code,
single-device prototype, or you're learning the mechanics), the manual
pattern is: **forward -> loss -> zero_grad -> backward -> clip -> step**.
The framework runs these same six steps for you inside
`Trainer::builder(...).run()`; the `train_step` closure is the forward +
loss portion.

```rust
model.train();

for (input_t, target_t) in &batches {
    let input = Variable::new(input_t.clone(), true);
    let target = Variable::new(target_t.clone(), false);

    // 1. Forward
    let pred = model.forward(&input)?;

    // 2. Loss
    let loss = mse_loss(&pred, &target)?;

    // 3. Zero gradients
    optimizer.zero_grad();

    // 4. Backward
    loss.backward()?;

    // 5. Clip gradients
    clip_grad_norm(&params, 1.0)?;

    // 6. Update parameters
    optimizer.step()?;
}
```

## Observing Training

Tag the nodes you want to monitor when building the graph:

```rust
let model = FlowBuilder::from(Linear::new(2, 16)?)
    .through(GELU)
    .through(Linear::new(16, 2)?).tag("output")
    .build()?;
```

### Collect and Flush

For epoch-level metrics, collect scalar values during the batch loop and
flush at epoch boundaries:

```rust
for epoch in 0..num_epochs {
    for (input, target) in &batches {
        let pred = model.forward(&Variable::new(input.clone(), true))?;
        let loss = mse_loss(&pred, &Variable::new(target.clone(), false))?;

        optimizer.zero_grad();
        loss.backward()?;
        optimizer.step()?;

        model.collect(&["output"])?;            // from graph tag
        model.record_scalar("loss", loss.item()?);  // external metric
    }
    model.flush(&["output", "loss"]);           // batch mean -> epoch history
    model.end_epoch();
}
```

`collect` appends the scalar value of each tagged node to a batch buffer.
`record` pushes raw `f64` values into the same buffer. `flush` computes
the mean, stores it in epoch history, and clears the buffer.

## Stateful Graphs - end_step

Call `end_step()` after each training step. It severs autograd references
held by the graph and increments the step counter (used by schedulers and
observation). It detaches:

- **Forward-reference state buffers** (recurrent state carried between calls)
- **Tagged outputs** (Variables captured by `tag()` for observation)
- **Module internal state** (e.g., recurrent hidden state in custom modules)

> **Warning:** Forgetting `end_step()` causes linear memory growth - the
> autograd graph accumulates across batches without bound. If you see
> steadily rising RAM during training, a missing `end_step()` is the most
> likely cause.

```rust
model.train();

for (input_t, target_t) in &batches {
    let input = Variable::new(input_t.clone(), true);
    let target = Variable::new(target_t.clone(), false);

    let pred = model.forward(&input)?;
    let loss = mse_loss(&pred, &target)?;

    optimizer.zero_grad();
    loss.backward()?;
    clip_grad_norm(&params, 1.0)?;
    optimizer.step()?;

    model.end_step();  // break gradient chains + increment step counter
}
```

**When is it needed?** For any graph with forward references (`using("x")`
before `tag("x")`) it is mandatory. For graphs that use `tag()` for
observation, it prevents tagged output Variables from holding stale
autograd graph references between batches. Even for simple graphs, it is
good practice - it keeps the step counter accurate and costs nothing.

The lower-level `detach_state()` is available if you need to break gradient
chains without incrementing the step counter.

## Parameter Groups

All optimizers support per-group learning rates via a builder API:

```rust
let mut opt = Adam::with_groups()
    .group(&scan_params, 1e-3)     // group 0: high LR
    .group(&read_params, 1e-5)     // group 1: low LR
    .build();

// Adjust one group
opt.set_group_lr(1, 1e-4);

// Adjust all groups at once
opt.set_lr(1e-3);
```

`Adam::new(&params, lr)` still works for single-group usage. `SGD` and
`AdamW` have the same builder pattern (`SGD::with_groups(momentum)`,
`AdamW::with_groups(weight_decay)`).

## Parameter Freezing

Freeze parameters to disable gradient tracking - useful for transfer
learning:

```rust
for param in &encoder_params {
    param.freeze()?;   // no gradients will accumulate
}

// Later, unfreeze for fine-tuning:
for param in &encoder_params {
    param.unfreeze()?;
}

// Check status:
if param.is_frozen() { /* ... */ }
```

Frozen parameters are automatically skipped by optimizers (they produce
no gradient). Freezing works through `Rc<RefCell>` - a freeze is visible
everywhere the parameter is referenced.

## Checkpoints

Save and restore parameters, buffers, and a structural hash in one call:

```rust
model.save_checkpoint("/tmp/model.fdl")?;
let report = model.load_checkpoint("/tmp/model.fdl")?;  // validates, returns LoadReport
```

[Utilities - Checkpoints](/guide/0.10.x/utilities#checkpoints) covers the rest: the
lower-level `io::Write`/`io::Read` API for custom destinations, partial loading
for transfer learning, freezing what transferred, periodic saves, and
non-blocking background saves with `CpuWorker`.

## LR Scheduling

Schedulers are pure calculators - they never own the optimizer. You ask for
the step's LR and set it yourself:

```rust
let scheduler = CosineScheduler::new(0.001, 1e-6, 100);  // base_lr, min_lr, total_steps
optimizer.set_lr(scheduler.lr(step));
```

[Utilities - LR Scheduling](/guide/0.10.x/utilities#lr-scheduling) has the full
catalogue (step decay, cosine, exponential, multi-step, one-cycle, cyclic,
warmup composition, plateau) and the `Scheduler` trait.

## Mixed Precision Training

Mixed precision training runs eligible operations (matmul, convolutions,
linear layers) in a reduced-precision dtype (typically `Float16` or
`BFloat16`) while keeping numerically sensitive operations (losses, norms,
softmax) in full `Float32`. On GPUs with Tensor Cores (RTX 30xx, RTX 40xx,
RTX 50xx), this can deliver up to 3x speedup with minimal accuracy impact.

### Autocast

The `AutocastGuard` RAII guard enables automatic dtype dispatch for the
duration of its lifetime. The `autocast()` closure helper provides a
convenient scoped interface:

```rust
use flodl::*;

// RAII guard style
let _amp = AutocastGuard::new(DType::Float16);
let output = model.forward(&input)?;  // matmul dispatches to fp16
let loss = mse_loss(&output, &target)?;  // stays fp32
drop(_amp);

// Closure style (preferred)
let loss = autocast(DType::Float16, || {
    let output = model.forward(&input)?;
    mse_loss(&output, &target)
})?;

// Query whether autocast is active
if is_autocast_enabled() {
    // inside an autocast region
}
```

### GradScaler

Half-precision gradients can underflow to zero. `GradScaler` solves this
by scaling the loss before backward (inflating gradient magnitudes), then
unscaling gradients before the optimizer step. It dynamically adjusts the
scale factor - growing it when gradients stay finite, backing off when
inf/nan is detected.

```rust
let mut scaler = GradScaler::new();
// Initial scale: 65536, growth: 2x, backoff: 0.5x, interval: 2000 steps
```

The `step` method handles unscaling, inf/nan checking, and the optimizer
step in a single call. It returns `true` if the step was taken, or `false`
if it was skipped due to non-finite gradients:

```rust
let stepped = scaler.step(&params, &mut || optimizer.step())?;
scaler.update();  // adjust scale factor -- call after every step()
```

The unscale and the check are one kernel and one host read for the whole
parameter list.

Anything that reads the gradients before the optimizer does, gradient
clipping above all, has to see them unscaled. Call `unscale_` first; the
`step` that follows does not unscale a second time:

```rust
scaler.unscale_(&params)?;
clip_grad_norm(&params, 1.0)?;
scaler.step(&params, &mut || optimizer.step())?;
scaler.update();
```

A clip applied to the scaled gradients would cut them to its norm and
the unscale would then divide that by the scale again, leaving an update
tens of thousands of times too small.

### Complete Mixed Precision Loop

```rust
let mut scaler = GradScaler::new();

model.train();
for (x, y) in &batches {
    let input = Variable::new(x.clone(), false);
    let target = Variable::new(y.clone(), false);

    // Forward under autocast -- eligible ops run in fp16
    let loss = autocast(DType::Float16, || {
        let pred = model.forward(&input)?;
        mse_loss(&pred, &target)
    })?;

    // Scale loss and backward
    let scaled = scaler.scale(&loss)?;
    optimizer.zero_grad();
    scaled.backward()?;

    // Unscale first so the clip sees the true gradients, then step
    // (skipped when a gradient is not finite) and adjust the scale.
    scaler.unscale_(&params)?;
    clip_grad_norm(&params, 1.0)?;
    let stepped = scaler.step(&params, &mut || optimizer.step())?;
    scaler.update();
}
```

### Precision as a setting

`Precision` names a training precision as one value, so a loop or the
trainer can take it as configuration instead of hard-coding a guard:

```rust
use flodl::Precision;

// Hand-written loop: forward and loss inside, backward outside.
let precision = Precision::Bf16Mixed;
let loss = precision.run(device, || {
    let pred = model.forward(&input)?;
    cross_entropy_loss(&pred, &target)
})?;
loss.backward()?;

// Trainer: every rank's forward runs at this precision.
let cfg = TrainerConfig::new(dataset).precision(Precision::Bf16Mixed);
```

`Bf16Mixed` needs no `GradScaler`, since bf16 keeps f32's exponent range.
`F16Mixed` does: f16 cannot represent a gradient below about 6e-5. The
trainer runs the scaler for you, one per rank: it scales the loss,
unscales before the clip and the optimizer step, and skips a step whose
gradients are not finite. In a hand-written loop `Precision::run` covers
the forward only, and the `GradScaler` calls above are yours;
`precision.needs_grad_scaler()` tells a generic loop which case it is in.
The trainer's scaler is not part of a checkpoint: a resumed run starts
at the default scale and finds its level again within a few steps.

Parameters, gradients, averaging and checkpoints stay f32, and the trainer
evaluates in f32 so the metric means the same thing with and without it.

Both reduced precisions run on NVIDIA, AMD and Apple (`Device::MPS`)
GPUs.

Whether it helps depends on the model and the card. Measured on one small
transformer (OLMo, 1M tokens) and one small convolutional model
(ResNet-20), training time in bf16 against f32:

| Card | Transformer | Convolutional |
|------|-------------|---------------|
| RTX 5060 Ti (native bf16) | 1.81x faster | 1.3x slower |
| GTX 1060 (emulated bf16) | 1.34x slower | 7.8x slower |

f16 against f32, same two models. The AMD rows were measured by a
contributor on their own hardware:

| Card | Transformer | Convolutional |
|------|-------------|---------------|
| RTX 5060 Ti | 1.72x faster | 1.24x slower |
| Radeon AI PRO R9700 | 1.8x faster | 2.4x faster |
| Strix Halo (gfx1151, integrated) | 3.2x faster | 1.6x faster |

On the transformer the two reduced precisions are within a few percent
of each other. On the convolutional model f16 beat bf16 on all three
cards, and whether either beats f32 depends on the card. Loss and eval
stayed within run-to-run noise of f32 in every cell. Measure on the
hardware you train on.

So it is off by default. On NVIDIA, bf16 is native from compute
capability 8.0 (Ampere) and emulated below; `Precision::is_native_on`
answers for a device. On a cluster that mixes both, the trainer applies
the precision on every rank and a rank that emulates it says so at
startup; `.precision_fallback(true)` keeps such a rank in f32 instead,
which changes nothing for averaging.

### Manual Dtype Conversion

For cases where you need explicit control over parameter dtypes rather
than relying on autocast:

```rust
// Cast all parameters to fp16
cast_parameters(&params, DType::Float16);

// Cast back to fp32
cast_parameters(&params, DType::Float32);
```

Parameters already at the target dtype are skipped (no-op).

## Eval Mode

Switch to eval mode for inference:

```rust
model.eval();
no_grad(|| {
    let output = model.forward(&input)?;
    // No graph built, no gradient tracking overhead.
    Ok(output)
})?;
```

## Training Housekeeping

The graph tracks step and epoch counts for schedulers and observation.
`end_step()` should be called after every training step (it detaches state
and increments the counter - see above). `end_epoch()` closes out the epoch:

```rust
model.end_step();   // detach state + increment step counter (call every batch)
model.end_epoch();  // increment epoch counter, reset step count
```

## Reproducibility

Seed libtorch and the CPU-side RNG before building the model - weight
initialization draws on the seed too:

```rust
manual_seed(42);                // libtorch: rand, randn, dropout, weight init
let mut rng = Rng::seed(42);    // CPU side: shuffling, augmentation
```

[Utilities - Reproducibility](/guide/0.10.x/utilities#reproducibility) has the full
recipe, `Rng`'s method surface, and CUDA re-seeding.

## Complete Example

```rust
use flodl::*;

fn main() -> Result<()> {
    manual_seed(42);

    // Build model.
    let model = FlowBuilder::from(Linear::new(2, 16)?)
        .through(GELU)
        .through(LayerNorm::new(16)?)
        .also(Linear::new(16, 16)?)
        .through(Linear::new(16, 2)?)
        .build()?;

    // Set up training.
    let params = model.parameters();
    let mut optimizer = Adam::new(&params, 0.01);
    model.train();

    // Training loop (simplified - no data loader yet).
    let input_t = Tensor::randn(&[20, 2], TensorOptions::default())?;
    let target_t = Tensor::randn(&[20, 2], TensorOptions::default())?;

    for epoch in 0..50 {
        let input = Variable::new(input_t.clone(), true);
        let target = Variable::new(target_t.clone(), false);

        let pred = model.forward(&input)?;
        let loss = mse_loss(&pred, &target)?;

        optimizer.zero_grad();
        loss.backward()?;
        clip_grad_norm(&params, 1.0)?;
        optimizer.step()?;

        if epoch % 10 == 0 {
            println!("epoch {}  loss={:.6}", epoch, loss.item()?);
        }
    }

    // Eval.
    model.eval();
    let test_input = Tensor::from_f32(&[0.5, 0.3], &[1, 2], Device::CPU)?;
    let pred = no_grad(|| {
        model.forward(&Variable::new(test_input, false))
    })?;
    println!("pred: {:?}", pred.data().to_f32_vec()?);

    Ok(())
}
```

