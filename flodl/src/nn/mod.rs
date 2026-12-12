//! Neural network modules, losses, optimizers, and training utilities.
//!
//! All layers implement the [`Module`] trait (forward + parameters).
//! Optimizers implement [`Optimizer`] (step + zero_grad).
//! Both compose naturally with the graph builder in [`crate::graph`].
//!
//! # Features
//!
//! - **Layers**: Linear, Conv1d/Conv2d/Conv3d, ConvTranspose1d/2d/3d, MaxPool1d/2d, AvgPool1d/2d, AdaptiveMaxPool2d, AdaptiveAvgPool2d, PixelShuffle/Unshuffle, Upsample, Unfold/Fold, LayerNorm, RMSNorm, GroupNorm, BatchNorm/BatchNorm2d, InstanceNorm, Dropout/Dropout2d/AlphaDropout, Embedding/EmbeddingBag, GRUCell, GRU, LSTMCell, LSTM, MultiheadAttention, RotaryEmbedding, Bilinear, ZeroPad2d, ReflectionPad2d
//! - **Activations**: Identity, ReLU, LeakyReLU, ELU, Sigmoid, Tanh, GELU, SiLU, Softplus, Mish, SELU, Hardswish, Hardsigmoid, PReLU, Softmax, LogSoftmax, Flatten, GaussianBlur
//! - **Losses**: MSE, CrossEntropy, BCE, BCEWithLogits, L1, SmoothL1, KLDiv, NLL, CTC, Focal, TripletMargin, CosineEmbedding, HingeEmbedding, MarginRanking, PoissonNLL
//! - **Optimizers**: SGD (momentum), Adam, AdamW, RMSprop, Adagrad, RAdam, NAdam -- on a GPU, Adam/AdamW pick between libtorch's fused and foreach kernels by tensor size ([`crate::nn::AdamKernel`])
//! - **Schedulers**: StepDecay, Cosine, Warmup, Plateau, ExponentialLR, MultiStepLR, OneCycleLR, CyclicLR
//! - **Gradient clipping**: `clip_grad_norm` / `clip_grad_value` -- fused clipping via foreach ops (2 kernels instead of 2N)
//! - **Mixed precision**: [`AutocastGuard`] / [`autocast`] for automatic dtype casting, [`GradScaler`] for loss scaling, [`cast_parameters`] for dtype conversion
//! - **CUDA Graphs**: [`GpuGraph`] capture/replay/reset via [`gpu_graph_capture`], memory pool handles, configurable capture modes
//! - **Foreach operations**: 7 multi-tensor ops (`foreach_zero_`, `foreach_add_scalar_`, `foreach_mul_scalar_`, etc.) used internally by optimizers and gradient clipping
//! - **Checkpointing**: save/load with named parameters, dtype-aware, partial loading
//! - **Initialization**: Xavier uniform/normal, Kaiming uniform/normal, uniform, normal, orthogonal, truncated normal

pub mod activation;
pub mod amp;
pub mod attention;
pub mod batchnorm;
pub mod bilinear;
pub mod buffer;
pub mod checkpoint;
pub mod clip;
pub mod conv1d;
pub mod conv2d;
pub mod conv3d;
pub mod conv_transpose1d;
pub mod conv_transpose2d;
pub mod conv_transpose3d;
pub mod cuda_graph;
pub mod dropout;
pub mod embedding;
pub mod functional;
pub mod groupnorm;
pub mod gru;
pub mod grucell;
pub mod init;
pub mod instancenorm;
pub mod layernorm;
pub mod linear;
pub mod loss;
pub mod lstm;
pub mod lstmcell;
pub mod module_set;
pub mod optim;
pub mod padding;
pub mod parameter;
pub mod pooling;
pub mod rmsnorm;
pub mod rope;
pub mod scheduler;

pub use module_set::{DeclaresItsModules, ModuleSet};

pub use activation::{
    ELU, Flatten, GELU, GeluApprox, Hardsigmoid, Hardswish, Identity, LeakyReLU, LogSoftmax, Mish,
    PReLU, ReLU, SELU, SiLU, Sigmoid, Softmax, Softplus, SwiGLU, Tanh,
};
pub use amp::{
    AutocastGuard, GradScaler, Precision, autocast, cast_parameters, is_autocast_enabled,
    is_autocast_enabled_for,
};
pub use attention::MultiheadAttention;
pub use batchnorm::{BatchNorm, BatchNorm2d};
pub use bilinear::Bilinear;
pub use buffer::Buffer;
pub use checkpoint::{
    LoadReport, MigrateReport, checkpoint_keys, checkpoint_version, load_checkpoint,
    load_checkpoint_file, migrate_checkpoint, migrate_checkpoint_file, save_checkpoint,
    save_checkpoint_file,
};
pub use clip::{clip_grad_norm, clip_grad_value};
pub use conv_transpose1d::{ConvTranspose1d, ConvTranspose1dBuilder};
pub use conv_transpose2d::{ConvTranspose2d, ConvTranspose2dBuilder};
pub use conv_transpose3d::{ConvTranspose3d, ConvTranspose3dBuilder};
pub use conv1d::{Conv1d, Conv1dBuilder};
pub use conv2d::{Conv2d, Conv2dBuilder};
pub use conv3d::{Conv3d, Conv3dBuilder};
pub use cuda_graph::{CaptureMode, GpuGraph, MemPoolId, gpu_graph_capture, gpu_graph_pool_handle};
pub use dropout::{AlphaDropout, Dropout, Dropout2d};
pub use embedding::{Embedding, EmbeddingBag};
pub use functional::{GaussianBlur, gaussian_blur_2d};
pub use groupnorm::GroupNorm;
pub use gru::GRU;
pub use grucell::GRUCell;
pub use init::{
    kaiming_normal, kaiming_uniform, normal, orthogonal, trunc_normal, uniform, uniform_bias,
    xavier_normal, xavier_uniform,
};
pub use instancenorm::InstanceNorm;
pub use layernorm::LayerNorm;
pub use linear::Linear;
pub use loss::{
    bce_loss, bce_with_logits_loss, cosine_embedding_loss, cross_entropy_loss, ctc_loss,
    focal_loss, hinge_embedding_loss, kl_div_loss, l1_loss, margin_ranking_loss, mse_loss,
    nll_loss, poisson_nll_loss, smooth_l1_loss, triplet_margin_loss,
};
pub use lstm::LSTM;
pub use lstmcell::LSTMCell;
pub use optim::{
    Adagrad, AdagradBuilder, Adam, AdamBuilder, AdamKernel, AdamW, AdamWBuilder, NAdam, Optimizer,
    RAdam, RMSprop, RMSpropBuilder, SGD, SGDBuilder, StateKind, Stateful, migrate_optim_state_file,
};
pub use padding::{ReflectionPad2d, ZeroPad2d};
pub use parameter::Parameter;
pub use pooling::{
    AdaptiveAvgPool2d, AdaptiveMaxPool2d, AvgPool1d, AvgPool2d, Fold, MaxPool1d, MaxPool2d,
    PixelShuffle, PixelUnshuffle, Unfold, Upsample,
};
pub use rmsnorm::RMSNorm;
pub use rope::RotaryEmbedding;
pub use scheduler::{
    CosineScheduler, CyclicLR, ExponentialLR, MultiStepLR, OneCycleLR, PlateauScheduler, Scheduler,
    StepDecay, WarmupScheduler,
};

// Deprecated `cuda_graph*` / `CudaGraph` spellings. See `crate::compat`.
#[allow(deprecated)]
pub use crate::compat::{CudaGraph, TraceEmit, cuda_graph_capture, cuda_graph_pool_handle};

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::autograd::Variable;
use crate::tensor::{Result, Tensor};

/// The core module trait: forward pass + parameter access.
///
/// All neural network layers implement Module. Composite modules (Graph, loops,
/// gates) implement Module too, so they compose like any other layer.
///
/// ```ignore
/// let model = Linear::new(4, 2)?;
/// let x = Variable::new(Tensor::randn(&[1, 4], opts)?, false);
/// let y = model.forward(&x)?; // [1, 4] → [1, 2]
/// ```
pub trait Module {
    /// Run the forward pass on `input` and return the result.
    fn forward(&self, input: &Variable) -> Result<Variable>;
    /// Return this module's learnable parameters.
    /// Default: recursively collects from `sub_modules()` with pointer dedup.
    ///
    /// Leaf modules holding parameters MUST override this — for a module
    /// with no sub-modules the default returns an empty list, so a
    /// forgotten override reaches training as a model with nothing to
    /// train. Trainer entries reject zero-parameter models loudly for
    /// exactly this reason.
    fn parameters(&self) -> Vec<Parameter> {
        let subs = self.sub_modules();
        if subs.is_empty() {
            return vec![];
        }
        let mut params = Vec::new();
        let mut seen = HashSet::new();
        let mut visited = HashSet::new();
        for child in &subs {
            walk_modules_visited(child.as_ref(), &mut visited, &mut |m| {
                for p in m.parameters() {
                    let ptr = p.variable.id();
                    if seen.insert(ptr) {
                        params.push(p);
                    }
                }
            });
        }
        params
    }

    /// Return this module's non-learnable persistent buffers (e.g., running stats).
    /// Default: recursively collects from `sub_modules()` with pointer dedup.
    /// Leaf modules should override to return their own buffers.
    fn buffers(&self) -> Vec<Buffer> {
        let subs = self.sub_modules();
        if subs.is_empty() {
            return vec![];
        }
        let mut bufs = Vec::new();
        let mut seen = HashSet::new();
        let mut visited = HashSet::new();
        for child in &subs {
            walk_modules_visited(child.as_ref(), &mut visited, &mut |m| {
                for b in m.buffers() {
                    let ptr = b.id();
                    if seen.insert(ptr) {
                        bufs.push(b);
                    }
                }
            });
        }
        bufs
    }

    /// Human-readable type name used as node ID prefix in graph visualization.
    /// Override to return a lowercase identifier (e.g., "linear", "gelu").
    fn name(&self) -> &str {
        "module"
    }

    /// Return direct child modules for recursive tree walks.
    /// Override in composite modules (loops, switches, gates).
    fn sub_modules(&self) -> Vec<Rc<dyn Module>> {
        vec![]
    }

    /// Move all parameters and buffers to the given device.
    ///
    /// The default moves everything reachable through [`Module::parameters`]
    /// and [`Module::buffers`], so it covers leaf and composite modules
    /// alike. Parameters are re-leafed on the way (detach → move →
    /// [`Variable::set_data`](crate::autograd::Variable::set_data), the same
    /// recipe as `Graph::set_device`), which also bumps their data
    /// generation so parameter-derived caches (cuDNN flattened RNN weights)
    /// rebuild. Already-on-device tensors are skipped, so repeated or
    /// overlapping moves are cheap no-ops.
    ///
    /// Panics if a move fails: a half-moved model would otherwise only
    /// surface later as a confusing cross-device op error far from the
    /// cause. Override in modules holding device-resident state reachable
    /// through neither accessor.
    fn move_to_device(&self, device: crate::tensor::Device) {
        for p in self.parameters() {
            let data = p.variable.data();
            if data.device() != device {
                let moved = data
                    .detach()
                    .and_then(|d| d.to_device(device))
                    .unwrap_or_else(|e| {
                        panic!(
                            "Module::move_to_device: failed to move parameter '{}' to {device:?}: {e}",
                            p.name
                        )
                    });
                p.variable.set_data(moved);
            }
        }
        for b in self.buffers() {
            if b.get().device() != device {
                b.to_device(device).unwrap_or_else(|e| {
                    panic!("Module::move_to_device: failed to move buffer to {device:?}: {e}")
                });
            }
        }
    }

    /// Set training/eval mode. Affects Dropout, BatchNorm, etc.
    /// Override in modules with mode-dependent behavior.
    fn set_training(&self, _training: bool) {}

    /// Set training mode. Shorthand for `set_training(true)`.
    fn train(&self) {
        self.set_training(true);
    }

    /// Set eval mode. Shorthand for `set_training(false)`.
    fn eval(&self) {
        self.set_training(false);
    }

    /// Return per-iteration side output for loop tracing.
    /// Override in loop body modules that capture trajectory data
    /// (e.g., attention fixation points). Returns `None` by default.
    /// When `Some`, the loop executor collects traces accessible via
    /// `Graph::traces()`.
    fn trace(&self) -> Option<Variable> {
        None
    }

    /// Upcast to [`NamedInputModule`] for multi-input graphs.
    /// Override in types that implement `NamedInputModule` to enable
    /// receiving additional named inputs via graph `using()`.
    fn as_named_input(&self) -> Option<&dyn NamedInputModule> {
        None
    }

    /// Upcast to [`LoopBody`] for loop bodies that publish named per-iteration traces.
    /// Override in types that implement `LoopBody` to enable multi-output trace
    /// publishing via [`LoopStep::publish`]. Default returns `None`, in which
    /// case the loop runner falls back to the legacy [`Module::trace`] path.
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        None
    }

    /// Opt-in identity hook for framework downcasts.
    ///
    /// Override to return `Some(self)` in composite types the framework
    /// needs to recognize behind `dyn Module` (e.g. `Graph` for
    /// hierarchical tree composition — see `flodl::graph::GraphExt`,
    /// whose `.as_graph()` sugar downcasts through this hook).
    /// Transparent wrappers may return their *inner* composite instead
    /// of `self` — the contract is "the object this module presents to
    /// the framework", not strict identity. Default: `None` (plain
    /// leaf module, nothing to present).
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// SHA-256 hex hash of module architecture for checkpoint validation.
    /// Override in composite modules (Graph) that compute a deterministic
    /// hash from their topology and parameter shapes.
    fn structural_hash(&self) -> Option<String> {
        None
    }

    /// Reset internal state (e.g. recurrent hidden state) between sequences.
    /// Called by loops before iterating to clear stale tensors whose
    /// grad_fns may reference freed saved tensors.
    /// Override in stateful modules.
    fn reset(&self) {}

    /// Detach internal state from the computation graph (for truncated BPTT).
    /// Called between training steps to break gradient chains on state
    /// carried across forward passes (e.g., recurrent hidden state).
    /// Override in stateful modules.
    fn detach_state(&self) {}

    /// Hand the framework the model's shared slot for coord-broadcast
    /// aggregated [`crate::metrics::EpochMetrics`]. The cluster-
    /// rank worker setup calls this at construction and stores the
    /// returned `Arc` clone alongside its own — both ends then point
    /// at the same `Mutex`, so the bridge thread's writes are visible
    /// to the user's main-thread reads (`Graph::latest_metrics`,
    /// `Graph::aggregated_gpu_tabs` — with `Graph` = `flodl::graph::Graph`).
    ///
    /// Default: `None` (model doesn't expose a slot; the worker
    /// creates a private one). `Graph` overrides to return its
    /// owned slot so user code sees the aggregated view through the
    /// same `Graph` reference it already passes to
    /// [`crate::monitor::Monitor::log`].
    fn aggregated_metrics_slot(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<Option<crate::metrics::EpochMetrics>>>> {
        None
    }
}

impl Module for Box<dyn Module> {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        (**self).forward(input)
    }
    fn parameters(&self) -> Vec<Parameter> {
        (**self).parameters()
    }
    fn buffers(&self) -> Vec<Buffer> {
        (**self).buffers()
    }
    fn name(&self) -> &str {
        (**self).name()
    }
    fn sub_modules(&self) -> Vec<Rc<dyn Module>> {
        (**self).sub_modules()
    }
    fn move_to_device(&self, device: crate::tensor::Device) {
        (**self).move_to_device(device);
    }
    fn set_training(&self, training: bool) {
        (**self).set_training(training);
    }
    fn trace(&self) -> Option<Variable> {
        (**self).trace()
    }
    fn as_named_input(&self) -> Option<&dyn NamedInputModule> {
        (**self).as_named_input()
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        (**self).as_loop_body()
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        (**self).as_any()
    }
    fn structural_hash(&self) -> Option<String> {
        (**self).structural_hash()
    }
    fn reset(&self) {
        (**self).reset();
    }
    fn detach_state(&self) {
        (**self).detach_state();
    }
    fn aggregated_metrics_slot(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<Option<crate::metrics::EpochMetrics>>>> {
        (**self).aggregated_metrics_slot()
    }
}

/// Module that can receive additional named inputs via graph `using()`.
pub trait NamedInputModule: Module {
    /// Forward pass with additional named inputs from tagged graph nodes.
    /// `refs` maps tag names to their current values, as wired by `FlowBuilder::using()`.
    fn forward_named(&self, input: &Variable, refs: &HashMap<String, Variable>)
    -> Result<Variable>;
}

/// One pass of a loop, as the body and the condition see it.
///
/// The loop runner hands a `LoopStep` to [`LoopBody::step`] and to a closure
/// condition. It answers what a loop body usually needs to know:
///
/// - [`index`](LoopStep::index): which pass this is, from 0.
/// - [`tagged`](LoopStep::tagged): a tagged value wired in with `.using()`.
/// - [`publish`](LoopStep::publish): a named value for this pass, read
///   afterwards with [`crate::graph::Graph::traces`].
/// - [`published`](LoopStep::published): the latest value published under a
///   name, which is how a condition reads what the body computed.
/// - [`stop`](LoopStep::stop): leave the loop with this pass's state, as
///   `break` would.
///
/// Use [`LoopStep::discard`] when calling `step` outside a loop runner
/// (typically from a `Module::forward` shim that delegates to `step` for
/// bodies that don't have a separate non-loop forward path).
pub struct LoopStep<'a> {
    named: Option<&'a mut HashMap<String, Variable>>,
    refs: Option<&'a HashMap<String, Variable>>,
    latest: Option<&'a HashMap<String, Variable>>,
    rows: Option<&'a Tensor>,
    index: usize,
    stopped: bool,
}

impl<'a> LoopStep<'a> {
    /// A step outside any loop: pass 0, no tagged values, and every publish
    /// dropped. Lifetime is generic so the result coerces into any caller's
    /// expected `&mut LoopStep<'_>` slot (mutable references are invariant in
    /// their lifetime parameter, so a fixed `'static` would not coerce).
    pub fn discard() -> LoopStep<'a> {
        LoopStep {
            named: None,
            refs: None,
            latest: None,
            rows: None,
            index: 0,
            stopped: false,
        }
    }

    /// The step the loop runner hands to the body: `named` collects this
    /// pass's publishes, `latest` holds the previous passes' ones.
    pub(crate) fn for_body(
        index: usize,
        refs: &'a HashMap<String, Variable>,
        latest: &'a HashMap<String, Variable>,
        named: &'a mut HashMap<String, Variable>,
    ) -> Self {
        LoopStep {
            named: Some(named),
            refs: Some(refs),
            latest: Some(latest),
            rows: None,
            index,
            stopped: false,
        }
    }

    /// The step the loop runner hands to a condition: read-only.
    pub(crate) fn for_cond(
        index: usize,
        refs: &'a HashMap<String, Variable>,
        latest: &'a HashMap<String, Variable>,
    ) -> Self {
        LoopStep {
            named: None,
            refs: Some(refs),
            latest: Some(latest),
            rows: None,
            index,
            stopped: false,
        }
    }

    /// What the body published on this pass so far.
    pub(crate) fn published_now(&self) -> Vec<Variable> {
        self.named
            .as_deref()
            .map(|n| n.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Every tagged value wired into the loop.
    pub(crate) fn all_tagged(&self) -> Vec<Variable> {
        self.refs
            .map(|r| r.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Set the batch rows this pass runs on, for a compacting loop.
    pub(crate) fn on_rows(mut self, rows: Option<&'a Tensor>) -> Self {
        self.rows = rows;
        self
    }

    /// Whether the body asked to leave the loop on this pass.
    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }

    /// Which pass of the current forward this is, counted from 0. A
    /// condition checked before a pass sees that pass's index; one checked
    /// after it sees the index of the pass that just ran.
    pub fn index(&self) -> usize {
        self.index
    }

    /// The batch rows this pass runs on, in a compacting mask loop
    /// ([`compact`](crate::graph::LoopBuilder::compact)): an index tensor
    /// into dimension 0 of the batch, one entry per row of the state the
    /// body receives. `None` when the pass runs on every row, which is
    /// always the case outside a compacting loop.
    ///
    /// Use it to select the matching rows of something the loop does not
    /// compact for you, such as a per-row tensor the closure captured.
    pub fn active_rows(&self) -> Option<&'a Tensor> {
        self.rows
    }

    /// A tagged value wired into the loop with `.using(&["name"])`. An
    /// error names the tag when it was not wired.
    pub fn tagged(&self, name: &str) -> Result<&'a Variable> {
        self.refs.and_then(|r| r.get(name)).ok_or_else(|| {
            crate::tensor::TensorError::new(&format!(
                "loop step: no tagged value {name:?}, wire it with .using(&[{name:?}]) after the loop"
            ))
        })
    }

    /// The latest value published under `name`: this pass's when the body
    /// already published it, otherwise the most recent earlier pass's.
    /// `None` before any pass published it, which is what a `while`
    /// condition sees on its first check.
    pub fn published(&self, name: &str) -> Option<&Variable> {
        if let Some(v) = self.named.as_deref().and_then(|n| n.get(name)) {
            return Some(v);
        }
        self.latest.and_then(|l| l.get(name))
    }

    /// Publish a named per-iteration value. Panics if `name` was already
    /// published in the same step (last-write-wins is not the contract;
    /// duplicate publishes within one step are a body-author bug).
    pub fn publish(&mut self, name: &str, v: Variable) {
        if let Some(named) = self.named.as_deref_mut() {
            if named.contains_key(name) {
                panic!(
                    "LoopStep::publish: name {:?} already published this step",
                    name
                );
            }
            named.insert(name.to_string(), v);
        }
    }

    /// Leave the loop: `state` becomes the loop's output and no further
    /// pass runs, whatever the budget or the condition say. It returns the
    /// step's result, so the body leaves in the same statement:
    ///
    /// ```ignore
    /// if settled(&h)? {
    ///     return it.stop(h);
    /// }
    /// ```
    ///
    /// The stop is for the whole batch, since a loop advances one state
    /// tensor for every sample together.
    #[must_use = "return the result: `return it.stop(state);`"]
    pub fn stop(&mut self, state: Variable) -> Result<Variable> {
        self.stopped = true;
        Ok(state)
    }
}

/// Loop body trait for modules that publish multiple named per-iteration traces.
///
/// Implementing `LoopBody` is opt-in. Bodies that don't implement it stay on
/// the legacy single-stream [`Module::trace`] path. Bodies that do implement
/// it can publish any number of named values per iteration via the [`LoopStep`]
/// passed into [`step`](LoopBody::step), with no body-side `RefCell` state.
///
/// Refs are always passed (possibly empty), folding what would otherwise be a
/// separate "with refs" trait variant. This mirrors how
/// [`crate::graph::loop_node`] already handles ref-bearing bodies.
///
/// Bodies that have no meaningful standalone forward path can implement
/// `Module::forward` as a one-line shim using [`forward_via_step`]:
///
/// ```ignore
/// impl Module for ScanStep {
///     fn forward(&self, x: &Variable) -> Result<Variable> {
///         forward_via_step(self, x)
///     }
///     fn sub_modules(&self) -> Vec<Rc<dyn Module>> { /* ... */ vec![] }
/// }
/// impl LoopBody for ScanStep {
///     fn step(
///         &self,
///         x: &Variable,
///         _refs: &HashMap<String, Variable>,
///         it: &mut LoopStep<'_>,
///     ) -> Result<Variable> {
///         let h = self.h_proj.forward(x)?;
///         it.publish("location", self.location_proj.forward(&h)?);
///         it.publish("content_logit", self.out_proj.forward(&h)?);
///         Ok(h)
///     }
/// }
/// impl Module for ScanStep {
///     fn as_loop_body(&self) -> Option<&dyn LoopBody> { Some(self) }
/// }
/// ```
pub trait LoopBody: Module {
    /// Per-iteration step. Same contract as [`Module::forward`] but with
    /// auxiliary refs (always present, possibly empty) and an emitter for
    /// per-iteration named traces.
    fn step(
        &self,
        input: &Variable,
        refs: &HashMap<String, Variable>,
        it: &mut LoopStep<'_>,
    ) -> Result<Variable>;
}

/// Convenience helper for implementing `Module::forward` on a `LoopBody`
/// that has no separate non-loop forward path. Allocates an empty refs map,
/// calls `step` with a discarding emitter, and returns the result.
pub fn forward_via_step<B: LoopBody + ?Sized>(body: &B, input: &Variable) -> Result<Variable> {
    let refs: HashMap<String, Variable> = HashMap::new();
    let mut it = LoopStep::discard();
    body.step(input, &refs, &mut it)
}

/// Recursively walk a module tree, calling f on each module exactly once.
pub fn walk_modules(module: &dyn Module, f: &mut dyn FnMut(&dyn Module)) {
    let mut visited = HashSet::new();
    walk_modules_visited(module, &mut visited, f);
}

/// Walk a module tree with an externally-managed visited set.
/// Use instead of [`walk_modules`] when walking multiple root modules
/// (e.g., all graph nodes) while sharing dedup state to avoid visiting
/// shared sub-modules more than once.
pub fn walk_modules_visited(
    module: &dyn Module,
    visited: &mut HashSet<usize>,
    f: &mut dyn FnMut(&dyn Module),
) {
    let ptr = module as *const dyn Module as *const () as usize;
    if !visited.insert(ptr) {
        return;
    }
    f(module);
    for child in module.sub_modules() {
        walk_modules_visited(child.as_ref(), visited, f);
    }
}

/// Collect parameters from multiple modules (convenience function).
/// Does not deduplicate across modules -- use `parameters()` on a single
/// composite module (e.g., Graph) for pointer-based dedup.
///
/// ```ignore
/// let l1 = Linear::new(3, 4)?;
/// let l2 = Linear::new(4, 2)?;
/// let params = collect_parameters(&[&l1, &l2]); // 4 params (2 per layer)
/// ```
pub fn collect_parameters(modules: &[&dyn Module]) -> Vec<Parameter> {
    let mut params = Vec::new();
    for m in modules {
        params.extend(m.parameters());
    }
    params
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
