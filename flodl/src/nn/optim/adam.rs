//! Adam and AdamW optimizers.
//!
//! AdamW is colocated with Adam because it wraps `Adam` and calls its private
//! `adam_update` helper directly; keeping them in one file avoids exposing
//! cross-module internals.

use std::io::{Read, Write};

use crate::autograd::{Variable, no_grad};
use crate::tensor::{Result, Tensor};

use crate::nn::checkpoint::{
    read_f64_le, read_i64_le, read_tensor_state, read_u32_le, write_f64_le, write_i64_le,
    write_tensor_state, write_u32_le,
};
use crate::nn::parameter::Parameter;

use super::{GroupMeta, Optimizer, Stateful};

/// Which GPU kernels an [`Adam`] or [`AdamW`] step runs on.
///
/// libtorch offers two: one fused kernel that updates every tensor in a
/// single pass, and a handful of multi-tensor ("foreach") kernels that each
/// do one cheap operation. Neither wins everywhere. The fused kernel is the
/// fastest on very large parameter sets and on many tiny tensors, but it
/// has a fixed cost as soon as one tensor reaches 65,536 elements; the
/// foreach kernels are several times faster on a few mid-sized tensors and
/// about twice as slow on very large sets.
///
/// PyTorch exposes the same choice as `fused=` and `foreach=`. It is not
/// part of the saved state, and it never changes the result beyond float
/// rounding: the two paths compute the same update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdamKernel {
    /// Route each tensor to the kernel that suits it, by size. On a GPU,
    /// tensors of 65,536 elements or more go to the foreach kernels while
    /// their total stays under 3.5M elements, and to the fused kernel
    /// beyond. Off the GPU this is [`AdamKernel::Fused`].
    ///
    /// The thresholds were measured on an RTX 5060 Ti and are not right
    /// everywhere, so on a step that matters, time `Fused` and `Foreach`
    /// once and keep the faster:
    ///
    /// - The crossover moves with the card. On a GTX 1060 the fused kernel
    ///   already wins near 1M elements: twelve tensors of 262,144 step in
    ///   1.31 ms here and 0.77 ms under `Fused`.
    /// - Many small and mid-sized tensors with none of 65,536 elements go
    ///   to the fused kernel, where foreach can be cheaper: on a
    ///   ResNet-20's 59 tensors the step is 170 µs here and 102 µs under
    ///   `Foreach` (RTX 5060 Ti), 208 and 135 µs on the GTX 1060.
    ///
    /// The cost of a wrong choice stayed under 0.6 ms a step in every case
    /// measured.
    #[default]
    Auto,
    /// Always the single fused kernel.
    Fused,
    /// Always the foreach kernels.
    Foreach,
}

impl AdamKernel {
    /// Which of `data`'s tensors take the fused kernel and which the
    /// foreach kernels, as positions in `data`.
    fn split(self, data: &[Tensor]) -> (Vec<usize>, Vec<usize>) {
        use crate::tensor::Device;
        let all: Vec<usize> = (0..data.len()).collect();
        match self {
            AdamKernel::Fused => (all, Vec::new()),
            AdamKernel::Foreach => (Vec::new(), all),
            AdamKernel::Auto if matches!(data[0].device(), Device::CUDA(_)) => {
                let sizes: Vec<i64> = data.iter().map(Tensor::numel).collect();
                split_by_kernel(&sizes)
            }
            AdamKernel::Auto => (all, Vec::new()),
        }
    }
}

/// Adam optimizer with bias correction (Kingma & Ba, 2014).
///
/// Maintains per-parameter first and second moment estimates with
/// per-parameter bias correction (PyTorch-parity `state_steps`): a
/// parameter that only starts receiving gradients at step N — e.g.
/// unfrozen mid-run for fine-tuning — bias-corrects from ITS first
/// step, not the optimizer's global one.
/// Default betas: (0.9, 0.999), eps: 1e-8.
///
/// ```ignore
/// let mut optim = Adam::new(&model.parameters(), 0.001);
/// ```
pub struct Adam {
    params: Vec<Variable>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    m: Vec<Option<crate::tensor::Tensor>>,
    v: Vec<Option<crate::tensor::Tensor>>,
    /// Per-param step counts, incremented only when the param has a grad.
    steps: Vec<i64>,
    groups: Vec<GroupMeta>,
    kernel: AdamKernel,
    device: DeviceState,
}

/// The step counts and learning rates of a capturable optimizer, held on
/// the parameters' device.
///
/// A captured CUDA graph replays kernels, not host code: a step count or a
/// rate passed to a kernel as a number is frozen at its captured value, and
/// the host counter does not advance on replay. Here each parameter's count
/// is a scalar the step increments in place, and each group's rate a scalar
/// the kernel reads, so a replay sees the current value of both. Once a
/// parameter has a device count, that count is the truth and `Adam::steps`
/// is no longer advanced for it.
#[derive(Default)]
struct DeviceState {
    enabled: bool,
    /// Per parameter: its step count as a float32 scalar.
    steps: Vec<Option<Tensor>>,
    /// Per learning-rate span: the rate as a scalar, and the value it holds.
    lr: Vec<Option<(Tensor, f64)>>,
}

impl DeviceState {
    fn new(enabled: bool) -> Self {
        DeviceState {
            enabled,
            ..Default::default()
        }
    }

    /// Write a new rate into the scalar of span `k`, if it exists. A failed
    /// write leaves the entry marked stale, so the next eager step retries
    /// and reports it.
    fn write_lr(&mut self, k: usize, lr: f64) {
        if let Some(Some((t, held))) = self.lr.get_mut(k)
            && *held != lr
        {
            *held = if t.fill_(lr).is_ok() { lr } else { f64::NAN };
        }
    }
}

fn scalar_on(like: &Tensor, value: f64) -> Result<Tensor> {
    Tensor::full(
        &[],
        value,
        crate::tensor::TensorOptions {
            dtype: crate::tensor::DType::Float32,
            device: like.device(),
        },
    )
}

fn needs_warmup(what: &str) -> crate::tensor::TensorError {
    crate::tensor::TensorError::new(&format!(
        "Adam: {what} would be created inside a CUDA graph capture, and a replay would \
         recreate it every time. Run at least one step before capturing \
         (`gpu_graph_capture` with `warmup_runs >= 1`)."
    ))
}

impl Adam {
    /// Create a new Adam optimizer with default betas (0.9, 0.999) and eps (1e-8).
    pub fn new(params: &[Parameter], lr: f64) -> Self {
        let n = params.len();
        Adam {
            params: params.iter().map(|p| p.variable.clone()).collect(),
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            m: vec![None; n],
            v: vec![None; n],
            steps: vec![0; n],
            groups: vec![],
            kernel: AdamKernel::Auto,
            device: DeviceState::default(),
        }
    }

    /// Create a builder for Adam with per-group learning rates.
    pub fn with_groups() -> AdamBuilder {
        AdamBuilder {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            groups: vec![],
            kernel: AdamKernel::Auto,
            capturable: false,
        }
    }

    /// Choose the GPU kernels a step runs on (default: [`AdamKernel::Auto`]).
    pub fn kernel(mut self, kernel: AdamKernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Keep the step counts and the learning rate on the device, so a step
    /// can be captured in a CUDA graph and replayed (default: off; PyTorch's
    /// `capturable=True`).
    ///
    /// A step taken inside [`gpu_graph_capture`](crate::nn::gpu_graph_capture)
    /// turns this on by itself during the warmup runs. Set it by hand when
    /// capturing through [`GpuGraph`](crate::nn::GpuGraph) directly, before
    /// the optimizer's first step. A capturable step runs the kernels
    /// [`Adam::kernel`] selects; the update is the same as the default one
    /// up to float rounding, on any device.
    pub fn capturable(mut self, capturable: bool) -> Self {
        self.device.enabled = capturable;
        self
    }

    /// Current learning rate (base LR, or first group's LR).
    pub fn lr(&self) -> f64 {
        self.lr
    }
}

/// Builder for Adam with per-group learning rates and customizable hyperparameters.
pub struct AdamBuilder {
    beta1: f64,
    beta2: f64,
    eps: f64,
    groups: Vec<(Vec<Variable>, f64)>,
    kernel: AdamKernel,
    capturable: bool,
}

impl AdamBuilder {
    /// Set exponential decay rates for moment estimates (default: (0.9, 0.999)).
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Set epsilon for numerical stability (default: 1e-8).
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Choose the GPU kernels a step runs on (default: [`AdamKernel::Auto`]).
    pub fn kernel(mut self, kernel: AdamKernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Keep the step counts and the learning rate on the device, so a step
    /// can be captured in a CUDA graph (default: off). See
    /// [`Adam::capturable`].
    pub fn capturable(mut self, capturable: bool) -> Self {
        self.capturable = capturable;
        self
    }

    /// Add a parameter group with its own learning rate.
    pub fn group(mut self, params: &[Parameter], lr: f64) -> Self {
        let vars: Vec<Variable> = params.iter().map(|p| p.variable.clone()).collect();
        self.groups.push((vars, lr));
        self
    }

    /// Build the Adam optimizer.
    pub fn build(self) -> Adam {
        let mut all_params = Vec::new();
        let mut groups = Vec::new();
        let base_lr = self.groups.first().map(|(_, lr)| *lr).unwrap_or(1e-3);

        for (vars, lr) in self.groups {
            let start = all_params.len();
            all_params.extend(vars);
            let end = all_params.len();
            groups.push(GroupMeta {
                lr,
                range: start..end,
            });
        }

        let n = all_params.len();
        Adam {
            params: all_params,
            lr: base_lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            m: vec![None; n],
            v: vec![None; n],
            steps: vec![0; n],
            groups,
            kernel: self.kernel,
            device: DeviceState::new(self.capturable),
        }
    }
}

impl Optimizer for Adam {
    fn lr(&self) -> f64 {
        self.lr
    }
    fn step(&mut self) -> Result<()> {
        self.adam_update(0.0, false)
    }

    fn reset_state(&mut self) {
        // First + second moment estimates back to fresh, step counts to 0
        // (bias correction restarts). Lengths preserved for per-param indexing.
        // A captured graph holds the state tensors themselves, so a
        // capturable optimizer clears them in place; dropping them would
        // leave the graph stepping the old ones. A tensor that cannot be
        // cleared is dropped, and the next eager step recreates it.
        let in_place = self.device.enabled;
        for slot in self.m.iter_mut().chain(self.v.iter_mut()) {
            if !(in_place && slot.as_ref().is_some_and(|t| t.fill_(0.0).is_ok())) {
                *slot = None;
            }
        }
        for slot in &mut self.device.steps {
            if !slot.as_ref().is_some_and(|t| t.fill_(0.0).is_ok()) {
                *slot = None;
            }
        }
        self.steps.fill(0);
    }

    fn zero_grad(&self) {
        for param in &self.params {
            param.zero_grad_set_to_none();
        }
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
        for g in &mut self.groups {
            g.lr = lr;
        }
        // A replay runs no host code, so the device scalars are written
        // here, not at the next step.
        for k in 0..self.device.lr.len() {
            self.device.write_lr(k, lr);
        }
    }

    fn set_group_lr(&mut self, group: usize, lr: f64) {
        if let Some(g) = self.groups.get_mut(group) {
            g.lr = lr;
            self.device.write_lr(group, lr);
        }
    }

    fn save_state_to(&self, path: &str) -> Result<()> {
        <Self as Stateful>::save_state_file(self, path)
    }
}

impl Adam {
    /// The shared update. `decoupled` selects AdamW's kernel, where the
    /// decay shrinks the weights directly; Adam's own kernel folds a decay
    /// into the gradient, and with none skips the term.
    fn adam_update(&mut self, weight_decay: f64, decoupled: bool) -> Result<()> {
        use crate::tensor::Tensor;

        use crate::nn::cuda_graph::{CapturePhase, capture_phase};

        let kernel = self.kernel;
        let (b1, b2, eps) = (self.beta1, self.beta2, self.eps);
        // A step inside a capture scope must not hand host numbers to its
        // kernels. The warmup runs are where this turns on: their steps
        // execute normally, so the device state can still be created.
        let phase = capture_phase();
        if phase != CapturePhase::Outside {
            self.device.enabled = true;
        }
        if self.device.enabled {
            return no_grad(|| self.capturable_update(weight_decay, decoupled, phase));
        }
        no_grad(|| {
            for (range, lr) in super::lr_spans(&self.groups, self.params.len(), self.lr) {
                let (idx, data, grads) = super::with_grads(&self.params, range)?;
                if idx.is_empty() {
                    continue;
                }
                let m = super::state_list(&mut self.m, &idx, &grads)?;
                let v = super::state_list(&mut self.v, &idx, &grads)?;

                let (fused, foreach) = kernel.split(&data);

                if !fused.is_empty() {
                    let steps: Vec<i64> = fused
                        .iter()
                        .map(|&k| {
                            self.steps[idx[k]] += 1;
                            self.steps[idx[k]]
                        })
                        .collect();
                    let fused_step = if decoupled {
                        Tensor::fused_adamw_
                    } else {
                        Tensor::fused_adam_
                    };
                    fused_step(
                        &super::pick(&data, &fused),
                        &super::pick(&grads, &fused),
                        &super::pick(&m, &fused),
                        &super::pick(&v, &fused),
                        lr,
                        b1,
                        b2,
                        eps,
                        weight_decay,
                        &steps,
                        None,
                        None,
                    )?;
                }

                if !foreach.is_empty() {
                    let (p, g, m, v) = (
                        super::pick(&data, &foreach),
                        super::pick(&grads, &foreach),
                        super::pick(&m, &foreach),
                        super::pick(&v, &foreach),
                    );
                    let g = if weight_decay > 0.0 && decoupled {
                        Tensor::foreach_mul_scalar_(&p, 1.0 - lr * weight_decay)?;
                        g
                    } else if weight_decay > 0.0 {
                        std::borrow::Cow::Owned(Tensor::foreach_add_list(&g, &p, weight_decay)?)
                    } else {
                        g
                    };
                    Tensor::foreach_lerp_scalar_(&m, &g, 1.0 - b1)?;
                    Tensor::foreach_mul_scalar_(&v, b2)?;
                    Tensor::foreach_addcmul_(&v, &g, &g, 1.0 - b2)?;

                    let sub: Vec<usize> = foreach.iter().map(|&k| idx[k]).collect();
                    for (t, at) in super::advance_steps(&mut self.steps, &sub) {
                        let t = t as f64;
                        // p -= lr / bc1 * m / (sqrt(v) / sqrt(bc2) + eps), with
                        // sqrt(bc2) moved into the scalars: one pass fewer.
                        let bc2_sqrt = (1.0 - b2.powf(t)).sqrt();
                        let denom = Tensor::foreach_sqrt(&super::pick(&v, &at))?;
                        Tensor::foreach_add_scalar_(&denom, eps * bc2_sqrt)?;
                        Tensor::foreach_addcdiv_(
                            &super::pick(&p, &at),
                            &super::pick(&m, &at),
                            &denom,
                            -lr * bc2_sqrt / (1.0 - b1.powf(t)),
                        )?;
                    }
                }
            }
            Ok(())
        })
    }
}

impl Adam {
    /// The update with step counts and learning rate on the device: one
    /// in-place increment of the counts, then the same kernels as the plain
    /// update, reading the counts and the rate where they live.
    fn capturable_update(
        &mut self,
        weight_decay: f64,
        decoupled: bool,
        phase: crate::nn::cuda_graph::CapturePhase,
    ) -> Result<()> {
        use crate::nn::cuda_graph::CapturePhase;

        let capturing = phase == CapturePhase::Capturing;
        let n = self.params.len();
        self.device.steps.resize_with(n, || None);
        let spans = super::lr_spans(&self.groups, n, self.lr);
        self.device.lr.resize_with(spans.len(), || None);

        for (k, (range, lr)) in spans.into_iter().enumerate() {
            let (idx, data, grads) = super::with_grads(&self.params, range)?;
            if idx.is_empty() {
                continue;
            }
            if capturing && idx.iter().any(|&i| self.m[i].is_none()) {
                return Err(needs_warmup("moment state"));
            }
            let m = super::state_list(&mut self.m, &idx, &grads)?;
            let v = super::state_list(&mut self.v, &idx, &grads)?;

            let mut counts = Vec::with_capacity(idx.len());
            for (&i, like) in idx.iter().zip(&data) {
                if self.device.steps[i].is_none() {
                    if capturing {
                        return Err(needs_warmup("a step counter"));
                    }
                    self.device.steps[i] = Some(scalar_on(like, self.steps[i] as f64)?);
                }
                counts.push(self.device.steps[i].clone().unwrap());
            }

            match &mut self.device.lr[k] {
                slot @ None => {
                    if capturing {
                        return Err(needs_warmup("the learning rate scalar"));
                    }
                    *slot = Some((scalar_on(&data[0], lr)?, lr));
                }
                Some((t, held)) if *held != lr => {
                    if capturing {
                        return Err(crate::tensor::TensorError::new(
                            "Adam: the learning rate changed inside a CUDA graph capture. \
                             Set it before capturing or between replays, not in the \
                             captured closure.",
                        ));
                    }
                    t.fill_(lr)?;
                    *held = lr;
                }
                Some(_) => {}
            }
            let lr_t = &self.device.lr[k].as_ref().unwrap().0;

            Tensor::foreach_add_scalar_(&counts, 1.0)?;
            let (b1, b2, eps) = (self.beta1, self.beta2, self.eps);
            let (fused, foreach) = self.kernel.split(&data);

            if !fused.is_empty() {
                Tensor::fused_adam_capturable_(
                    &super::pick(&data, &fused),
                    &super::pick(&grads, &fused),
                    &super::pick(&m, &fused),
                    &super::pick(&v, &fused),
                    lr_t,
                    b1,
                    b2,
                    eps,
                    weight_decay,
                    &super::pick(&counts, &fused),
                    decoupled,
                )?;
            }

            if !foreach.is_empty() {
                let (p, g, m, v) = (
                    super::pick(&data, &foreach),
                    super::pick(&grads, &foreach),
                    super::pick(&m, &foreach),
                    super::pick(&v, &foreach),
                );
                let n = p.len();
                let g = if weight_decay > 0.0 && decoupled {
                    let shrink = lr_t.mul_scalar(-weight_decay)?.add_scalar(1.0)?;
                    Tensor::foreach_mul_list_(&p, &vec![shrink; n])?;
                    g
                } else if weight_decay > 0.0 {
                    std::borrow::Cow::Owned(Tensor::foreach_add_list(&g, &p, weight_decay)?)
                } else {
                    g
                };
                Tensor::foreach_lerp_scalar_(&m, &g, 1.0 - b1)?;
                Tensor::foreach_mul_scalar_(&v, b2)?;
                Tensor::foreach_addcmul_(&v, &g, &g, 1.0 - b2)?;

                // The bias corrections of every tensor at once, from the
                // counts: 1 - beta^t as -expm1(t ln beta). Then, as in the
                // plain update, p -= m / ((sqrt(v) + eps sqrt(bc2)) / rate)
                // with rate = lr sqrt(bc2) / bc1.
                let counts = super::pick(&counts, &foreach);
                let t = Tensor::stack(&counts.iter().collect::<Vec<_>>(), 0)?;
                let bc1 = t.mul_scalar(b1.ln())?.expm1()?.neg()?;
                let bc2_sqrt = t.mul_scalar(b2.ln())?.expm1()?.neg()?.sqrt()?;
                let rate = lr_t.mul(&bc2_sqrt)?.div(&bc1)?;
                let floor = bc2_sqrt.mul_scalar(eps)?;
                let each = |x: &Tensor| -> Result<Vec<Tensor>> {
                    (0..n as i64).map(|k| x.select(0, k)).collect()
                };

                let denom = Tensor::foreach_sqrt(&v)?;
                Tensor::foreach_add_list_(&denom, &each(&floor)?, 1.0)?;
                Tensor::foreach_div_list_(&denom, &each(&rate)?)?;
                Tensor::foreach_addcdiv_(&p, &m, &denom, -1.0)?;
            }
        }
        Ok(())
    }

    /// Parameter `i`'s step count, from the device when it lives there.
    fn step_count(&self, i: usize) -> Result<i64> {
        match self.device.steps.get(i) {
            Some(Some(t)) => Ok(t.item()?.round() as i64),
            _ => Ok(self.steps[i]),
        }
    }
}

/// [`AdamKernel::Auto`] on a GPU: which tensors, given their element counts,
/// go to the fused kernel and which to the foreach kernels.
///
/// The fused kernel walks a tensor in chunks of `CHUNK` elements, each
/// thread looping over its share of a chunk, so its cost has a floor as soon
/// as one tensor fills a chunk and is flat below that. The foreach kernels
/// have no such floor, but they make several passes over the data, which
/// costs about twice as much once the set is large, and they pay a host
/// cost per tensor. Hence:
///
/// - large tensors (a chunk or more) totalling over `FOREACH_MAX_ELEMENTS`:
///   everything fused;
/// - otherwise the large tensors go foreach. The small ones ride along while
///   their per-tensor host cost stays hidden under the large tensors' GPU
///   time, which grows with their size past `FLAT_ELEMENTS`; beyond that
///   count the small ones take the fused kernel on their own;
/// - no large tensor: foreach for a few tensors, fused for many.
///
/// Every threshold was measured on an RTX 5060 Ti.
fn split_by_kernel(sizes: &[i64]) -> (Vec<usize>, Vec<usize>) {
    const CHUNK: i64 = 65_536;
    const FOREACH_MAX_ELEMENTS: i64 = 3_500_000;
    const FLAT_ELEMENTS: i64 = 1_000_000;
    const RIDE_ALONG: i64 = 56;
    const ELEMENTS_PER_RIDER: i64 = 15_000;
    const FEW: usize = 12;

    let all = || (0..sizes.len()).collect::<Vec<usize>>();
    let (large, small): (Vec<usize>, Vec<usize>) =
        (0..sizes.len()).partition(|&k| sizes[k] >= CHUNK);
    let large_elements: i64 = large.iter().map(|&k| sizes[k]).sum();

    if large_elements > FOREACH_MAX_ELEMENTS {
        return (all(), Vec::new());
    }
    if large.is_empty() {
        return if small.len() <= FEW {
            (Vec::new(), all())
        } else {
            (all(), Vec::new())
        };
    }
    let riders = RIDE_ALONG + (large_elements - FLAT_ELEMENTS).max(0) / ELEMENTS_PER_RIDER;
    if small.len() as i64 <= riders {
        (Vec::new(), all())
    } else {
        (small, large)
    }
}

impl Stateful for Adam {
    fn state_kind(&self) -> super::StateKind {
        super::StateKind::Adam
    }

    fn save_state<W: Write>(&self, w: &mut W) -> Result<()> {
        write_u32_le(w, self.params.len() as u32)?;
        write_f64_le(w, self.lr)?;
        for i in 0..self.params.len() {
            write_tensor_state(w, self.m[i].as_ref())?;
            write_tensor_state(w, self.v[i].as_ref())?;
            write_i64_le(w, self.step_count(i)?)?;
        }
        // Groups
        super::write_groups(w, &self.groups)?;
        Ok(())
    }

    fn load_state<R: Read>(&mut self, r: &mut R) -> Result<()> {
        let count = read_u32_le(r)? as usize;
        if count != self.params.len() {
            return Err(crate::tensor::TensorError::new(&format!(
                "Adam: param count mismatch: checkpoint={} optimizer={}",
                count,
                self.params.len()
            )));
        }
        self.lr = read_f64_le(r)?;
        for i in 0..self.params.len() {
            let dev = self.params[i].data().device();
            // A captured graph holds the moment tensors themselves: a
            // capturable optimizer loads into the ones it has.
            for slot in [&mut self.m[i], &mut self.v[i]] {
                let loaded = read_tensor_state(r, dev)?;
                match (slot.as_ref(), &loaded) {
                    (Some(held), Some(new))
                        if self.device.enabled && held.shape() == new.shape() =>
                    {
                        held.copy_(new, false)?;
                    }
                    _ => *slot = loaded,
                }
            }
            self.steps[i] = read_i64_le(r)?;
            if let Some(Some(t)) = self.device.steps.get(i) {
                t.fill_(self.steps[i] as f64)?;
            }
        }
        // Groups
        self.groups = super::read_groups(r, self.params.len(), "Adam")?;
        // The rates may have changed with the groups: rewrite the device
        // scalars from them.
        let spans = super::lr_spans(&self.groups, self.params.len(), self.lr);
        for (k, (_, lr)) in spans.into_iter().enumerate() {
            self.device.write_lr(k, lr);
        }
        Ok(())
    }
}

/// AdamW optimizer — Adam with decoupled weight decay (Loshchilov & Hutter, 2017).
///
/// Unlike L2 regularization, weight decay is applied directly to parameters,
/// not to gradients. This distinction matters for adaptive optimizers and
/// generally improves generalization.
///
/// ```ignore
/// let mut optim = AdamW::new(&model.parameters(), 0.001, 0.01);
/// ```
pub struct AdamW {
    adam: Adam,
    weight_decay: f64,
}

impl AdamW {
    /// Create a new AdamW optimizer. `weight_decay` is applied directly to
    /// parameters (decoupled), not to gradients. Typical values: 0.01--0.1.
    pub fn new(params: &[Parameter], lr: f64, weight_decay: f64) -> Self {
        AdamW {
            adam: Adam::new(params, lr),
            weight_decay,
        }
    }

    /// Choose the GPU kernels a step runs on (default: [`AdamKernel::Auto`]).
    pub fn kernel(mut self, kernel: AdamKernel) -> Self {
        self.adam.kernel = kernel;
        self
    }

    /// Keep the step counts and the learning rate on the device, so a step
    /// can be captured in a CUDA graph (default: off). See
    /// [`Adam::capturable`].
    pub fn capturable(mut self, capturable: bool) -> Self {
        self.adam.device.enabled = capturable;
        self
    }

    /// Create a builder for AdamW with per-group learning rates.
    pub fn with_groups(weight_decay: f64) -> AdamWBuilder {
        AdamWBuilder {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            groups: vec![],
            kernel: AdamKernel::Auto,
            capturable: false,
        }
    }

    /// Current learning rate.
    pub fn lr(&self) -> f64 {
        self.adam.lr
    }
}

/// Builder for AdamW with per-group learning rates and customizable hyperparameters.
pub struct AdamWBuilder {
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    groups: Vec<(Vec<Variable>, f64)>,
    kernel: AdamKernel,
    capturable: bool,
}

impl AdamWBuilder {
    /// Set exponential decay rates for moment estimates (default: (0.9, 0.999)).
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Set epsilon for numerical stability (default: 1e-8).
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Choose the GPU kernels a step runs on (default: [`AdamKernel::Auto`]).
    pub fn kernel(mut self, kernel: AdamKernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Keep the step counts and the learning rate on the device, so a step
    /// can be captured in a CUDA graph (default: off). See
    /// [`Adam::capturable`].
    pub fn capturable(mut self, capturable: bool) -> Self {
        self.capturable = capturable;
        self
    }

    /// Add a parameter group with its own learning rate.
    pub fn group(mut self, params: &[Parameter], lr: f64) -> Self {
        let vars: Vec<Variable> = params.iter().map(|p| p.variable.clone()).collect();
        self.groups.push((vars, lr));
        self
    }

    /// Build the AdamW optimizer.
    pub fn build(self) -> AdamW {
        let mut all_params = Vec::new();
        let mut groups = Vec::new();
        let base_lr = self.groups.first().map(|(_, lr)| *lr).unwrap_or(1e-3);

        for (vars, lr) in self.groups {
            let start = all_params.len();
            all_params.extend(vars);
            let end = all_params.len();
            groups.push(GroupMeta {
                lr,
                range: start..end,
            });
        }

        let n = all_params.len();
        AdamW {
            adam: Adam {
                params: all_params,
                lr: base_lr,
                beta1: self.beta1,
                beta2: self.beta2,
                eps: self.eps,
                m: vec![None; n],
                v: vec![None; n],
                steps: vec![0; n],
                groups,
                kernel: self.kernel,
                device: DeviceState::new(self.capturable),
            },
            weight_decay: self.weight_decay,
        }
    }
}

impl Optimizer for AdamW {
    fn lr(&self) -> f64 {
        self.adam.lr
    }
    fn step(&mut self) -> Result<()> {
        self.adam.adam_update(self.weight_decay, true)
    }

    fn reset_state(&mut self) {
        self.adam.reset_state()
    }

    fn zero_grad(&self) {
        self.adam.zero_grad()
    }

    fn set_lr(&mut self, lr: f64) {
        self.adam.set_lr(lr);
    }

    fn set_group_lr(&mut self, group: usize, lr: f64) {
        self.adam.set_group_lr(group, lr);
    }

    fn save_state_to(&self, path: &str) -> Result<()> {
        <Self as Stateful>::save_state_file(self, path)
    }
}

impl Stateful for AdamW {
    fn state_kind(&self) -> super::StateKind {
        super::StateKind::AdamW
    }

    fn save_state<W: Write>(&self, w: &mut W) -> Result<()> {
        write_f64_le(w, self.weight_decay)?;
        self.adam.save_state(w)
    }

    fn load_state<R: Read>(&mut self, r: &mut R) -> Result<()> {
        self.weight_decay = read_f64_le(r)?;
        self.adam.load_state(r)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::{make_param, state_tmp};
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn test_adam_backward_compat() {
        // Adam::new still works with a single LR
        let p = make_param("w", &[3, 2]);
        let mut opt = Adam::new(std::slice::from_ref(&p), 0.01);

        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], crate::tensor::test_device()).unwrap(),
            false,
        );
        let y = x.matmul(&p.variable).unwrap();
        let loss = y.sum().unwrap();
        loss.backward().unwrap();

        let before = p.variable.data().to_f32_vec().unwrap();
        opt.step().unwrap();
        let after = p.variable.data().to_f32_vec().unwrap();
        assert_ne!(before, after, "params should change after step");
    }

    #[test]
    fn test_reset_state_matches_fresh_optimizer() {
        // After warming an optimizer (advancing `t`, filling `m`/`v`),
        // `reset_state` must make its next step identical to a freshly
        // constructed optimizer over the same parameter values — i.e. the
        // moment estimates and step counter are genuinely wiped (the DiLoCo
        // disposable-inner property).
        let dev = crate::tensor::test_device();
        let init = [0.5f32, -0.3, 0.8, 0.2, -0.1, 0.4];
        let shape = [3i64, 2];
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], dev).unwrap();
        // Grad of sum(x · p) wrt p is independent of p's values, so two params
        // at the same values get identical grads from this expression.
        let loss_of = |p: &crate::nn::Parameter| {
            Variable::new(x.clone(), false)
                .matmul(&p.variable)
                .unwrap()
                .sum()
                .unwrap()
        };

        let p_warm = crate::nn::Parameter::new(Tensor::from_f32(&init, &shape, dev).unwrap(), "w");
        let mut opt_warm = Adam::new(std::slice::from_ref(&p_warm), 0.01);
        for _ in 0..5 {
            loss_of(&p_warm).backward().unwrap();
            opt_warm.step().unwrap();
            opt_warm.zero_grad();
        }

        // A truly fresh optimizer over a param at the SAME (warmed) values.
        let warmed = p_warm.variable.data().to_f32_vec().unwrap();
        let p_fresh =
            crate::nn::Parameter::new(Tensor::from_f32(&warmed, &shape, dev).unwrap(), "w");
        let mut opt_fresh = Adam::new(std::slice::from_ref(&p_fresh), 0.01);

        opt_warm.reset_state();

        loss_of(&p_warm).backward().unwrap();
        opt_warm.step().unwrap();
        loss_of(&p_fresh).backward().unwrap();
        opt_fresh.step().unwrap();

        let after_reset = p_warm.variable.data().to_f32_vec().unwrap();
        let after_fresh = p_fresh.variable.data().to_f32_vec().unwrap();
        for (i, (a, b)) in after_reset.iter().zip(&after_fresh).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "param[{i}]: reset-then-step {a} != fresh {b} \
                 (reset_state must wipe m/v and the step counter)"
            );
        }
    }

    #[test]
    fn test_adam_two_groups_different_lr() {
        let p1 = make_param("w1", &[3, 2]);
        let p2 = make_param("w2", &[3, 2]);

        // Group 0: high LR, Group 1: very low LR
        let mut opt = Adam::with_groups()
            .group(std::slice::from_ref(&p1), 0.1)
            .group(std::slice::from_ref(&p2), 1e-10)
            .build();

        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], crate::tensor::test_device()).unwrap(),
            false,
        );
        // Both params participate
        let y1 = x.matmul(&p1.variable).unwrap();
        let y2 = x.matmul(&p2.variable).unwrap();
        let loss = y1.add(&y2).unwrap().sum().unwrap();
        loss.backward().unwrap();

        let p1_before = p1.variable.data().to_f32_vec().unwrap();
        let p2_before = p2.variable.data().to_f32_vec().unwrap();
        opt.step().unwrap();
        let p1_after = p1.variable.data().to_f32_vec().unwrap();
        let p2_after = p2.variable.data().to_f32_vec().unwrap();

        // p1 should change substantially (high LR), p2 barely moves (tiny LR)
        let p1_delta: f64 = p1_before
            .iter()
            .zip(&p1_after)
            .map(|(a, b)| (a - b).abs() as f64)
            .sum();
        let p2_delta: f64 = p2_before
            .iter()
            .zip(&p2_after)
            .map(|(a, b)| (a - b).abs() as f64)
            .sum();

        assert!(
            p1_delta > p2_delta * 1e6,
            "high-LR group should move much more: p1_delta={}, p2_delta={}",
            p1_delta,
            p2_delta
        );
    }

    #[test]
    fn test_set_group_lr_changes_one_group() {
        let p1 = make_param("w1", &[3, 2]);
        let p2 = make_param("w2", &[3, 2]);

        let mut opt = Adam::with_groups()
            .group(std::slice::from_ref(&p1), 0.01)
            .group(std::slice::from_ref(&p2), 0.01)
            .build();

        opt.set_group_lr(1, 0.99);
        // Group 0 unchanged, group 1 updated
        assert!((opt.groups[0].lr - 0.01).abs() < 1e-12);
        assert!((opt.groups[1].lr - 0.99).abs() < 1e-12);
    }

    #[test]
    fn test_set_lr_changes_all_groups() {
        let p1 = make_param("w1", &[3, 2]);
        let p2 = make_param("w2", &[3, 2]);

        let mut opt = Adam::with_groups()
            .group(std::slice::from_ref(&p1), 0.01)
            .group(std::slice::from_ref(&p2), 0.05)
            .build();

        opt.set_lr(0.42);
        assert!((opt.lr - 0.42).abs() < 1e-12);
        assert!((opt.groups[0].lr - 0.42).abs() < 1e-12);
        assert!((opt.groups[1].lr - 0.42).abs() < 1e-12);
    }

    #[test]
    fn test_frozen_params_in_group_no_crash() {
        let p1 = make_param("w1", &[3, 2]);
        let p2 = make_param("w2", &[3, 2]);
        p1.freeze().unwrap();

        let mut opt = Adam::with_groups().group(&[p1, p2.clone()], 0.01).build();

        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], crate::tensor::test_device()).unwrap(),
            false,
        );
        let y = x.matmul(&p2.variable).unwrap();
        let loss = y.sum().unwrap();
        loss.backward().unwrap();

        // Should not crash even though p1 is frozen (no grad)
        opt.step().unwrap();
        opt.zero_grad();
    }

    #[test]
    fn test_adam_save_load_with_groups() {
        let p1 = make_param("w1", &[3, 2]);
        let p2 = make_param("w2", &[3, 2]);

        let mut opt = Adam::with_groups()
            .group(std::slice::from_ref(&p1), 0.01)
            .group(std::slice::from_ref(&p2), 0.05)
            .build();

        // Do a step to populate moment buffers
        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], crate::tensor::test_device()).unwrap(),
            false,
        );
        let y1 = x.matmul(&p1.variable).unwrap();
        let y2 = x.matmul(&p2.variable).unwrap();
        let loss = y1.add(&y2).unwrap().sum().unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();

        // Save
        let mut buf = Vec::new();
        opt.save_state(&mut buf).unwrap();

        // Load into fresh optimizer with same structure
        let mut opt2 = Adam::with_groups()
            .group(std::slice::from_ref(&p1), 0.99)
            .group(std::slice::from_ref(&p2), 0.99)
            .build();

        let mut cursor = std::io::Cursor::new(&buf);
        opt2.load_state(&mut cursor).unwrap();

        assert_eq!(opt2.steps, opt.steps);
        assert!((opt2.groups[0].lr - 0.01).abs() < 1e-12);
        assert!((opt2.groups[1].lr - 0.05).abs() < 1e-12);
    }

    #[test]
    fn test_load_state_rejects_corrupt_group_ranges() {
        // A corrupt group table must error at load, not restore ranges that
        // index out of bounds at the next step() (or silently skip params).
        let p1 = make_param("w1", &[3, 2]);
        let p2 = make_param("w2", &[3, 2]);
        let mut opt = Adam::with_groups()
            .group(std::slice::from_ref(&p1), 0.01)
            .group(std::slice::from_ref(&p2), 0.05)
            .build();

        let mut buf = Vec::new();
        opt.save_state(&mut buf).unwrap();

        // The last 8 bytes are the final group's `end` (i64 LE) — inflate it
        // past the param count.
        let n = buf.len();
        buf[n - 8..].copy_from_slice(&999i64.to_le_bytes());

        let err = opt
            .load_state(&mut std::io::Cursor::new(&buf))
            .expect_err("inflated group range must be rejected");
        assert!(
            err.to_string().contains("corrupt optimizer state"),
            "unexpected error: {err}"
        );

        // Non-contiguous coverage (a gap would silently skip params): patch
        // the SECOND group's start (bytes n-16..n-8) to overlap group 0.
        let mut buf2 = Vec::new();
        opt.save_state(&mut buf2).unwrap();
        let n2 = buf2.len();
        buf2[n2 - 16..n2 - 8].copy_from_slice(&0i64.to_le_bytes());
        buf2[n2 - 8..].copy_from_slice(&2i64.to_le_bytes());
        let err2 = opt
            .load_state(&mut std::io::Cursor::new(&buf2))
            .expect_err("non-contiguous group table must be rejected");
        assert!(err2.to_string().contains("corrupt optimizer state"));
    }

    #[test]
    fn test_fused_adam_numerical_correctness() {
        // Known param/grad/m/v, verify against hand-computed expected values
        let param =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], crate::tensor::test_device()).unwrap();
        let grad =
            Tensor::from_f32(&[0.1, 0.2, 0.3, 0.4], &[4], crate::tensor::test_device()).unwrap();
        let m = Tensor::zeros(&[4], crate::tensor::test_opts()).unwrap();
        let v = Tensor::zeros(&[4], crate::tensor::test_opts()).unwrap();

        let lr = 0.001;
        let beta1 = 0.9;
        let beta2 = 0.999;
        let eps = 1e-8;
        let step: i64 = 1;

        param
            .adam_step(&grad, &m, &v, lr, beta1, beta2, eps, 0.0, step)
            .unwrap();

        // After step 1 with zero initial moments:
        // m = 0.1 * grad, v = 0.001 * grad^2
        // bc1 = 0.1, bc2 = 0.001
        // step_size = lr / bc1 = 0.01
        // denom = sqrt(v / bc2) + eps = |grad| + eps
        // update = step_size * m / denom ≈ step_size * 0.1*grad / |grad| ≈ 0.001 * sign(grad)
        // With positive grad: param -= 0.001

        let p_data = param.to_f32_vec().unwrap();
        let m_data = m.to_f32_vec().unwrap();
        let v_data = v.to_f32_vec().unwrap();

        // m = (1-beta1)*grad = 0.1 * [0.1, 0.2, 0.3, 0.4]
        for (i, &g) in [0.1f32, 0.2, 0.3, 0.4].iter().enumerate() {
            assert!(
                (m_data[i] - 0.1 * g).abs() < 1e-6,
                "m[{}]: got {}, expected {}",
                i,
                m_data[i],
                0.1 * g
            );
        }

        // v = (1-beta2)*grad^2 = 0.001 * [0.01, 0.04, 0.09, 0.16]
        for (i, &g) in [0.1f32, 0.2, 0.3, 0.4].iter().enumerate() {
            assert!(
                (v_data[i] - 0.001 * g * g).abs() < 1e-9,
                "v[{}]: got {}, expected {}",
                i,
                v_data[i],
                0.001 * g * g
            );
        }

        // Each param element should have decreased by approximately lr
        let orig = [1.0f32, 2.0, 3.0, 4.0];
        for (i, &o) in orig.iter().enumerate() {
            assert!(
                (p_data[i] - (o - lr as f32)).abs() < 1e-5,
                "p[{}]: got {}, expected ~{}",
                i,
                p_data[i],
                o - lr as f32
            );
        }
    }

    #[test]
    fn test_fused_adamw_weight_decay() {
        let param = Tensor::from_f32(&[1.0, 2.0], &[2], crate::tensor::test_device()).unwrap();
        let grad = Tensor::from_f32(&[0.1, 0.1], &[2], crate::tensor::test_device()).unwrap();
        let m = Tensor::zeros(&[2], crate::tensor::test_opts()).unwrap();
        let v = Tensor::zeros(&[2], crate::tensor::test_opts()).unwrap();

        let lr = 0.001;
        let wd = 0.01;

        param
            .adam_step(&grad, &m, &v, lr, 0.9, 0.999, 1e-8, wd, 1)
            .unwrap();

        let p_data = param.to_f32_vec().unwrap();
        // Weight decay: p *= (1 - lr * wd) = (1 - 0.00001)
        // Then Adam update subtracts ~lr from each element
        // param[0] should be slightly less than 1.0 - 0.001
        // param[1] should be slightly less than 2.0 - 0.001, but also
        // decayed more because 2.0 * lr * wd > 1.0 * lr * wd
        assert!(p_data[0] < 1.0, "p[0] should decrease: got {}", p_data[0]);
        assert!(p_data[1] < 2.0, "p[1] should decrease: got {}", p_data[1]);
        // Weight decay asymmetry: param[1] decays more (larger value)
        let decay_0 = 1.0 - p_data[0] as f64;
        let decay_1 = 2.0 - p_data[1] as f64;
        assert!(
            decay_1 > decay_0,
            "larger param should decay more: d0={}, d1={}",
            decay_0,
            decay_1
        );
    }

    #[test]
    fn test_fused_adam_multi_step_convergence() {
        // Run multiple steps, verify m/v accumulate correctly
        let param = Tensor::from_f32(&[5.0], &[1], crate::tensor::test_device()).unwrap();
        let grad = Tensor::from_f32(&[1.0], &[1], crate::tensor::test_device()).unwrap();
        let m = Tensor::zeros(&[1], crate::tensor::test_opts()).unwrap();
        let v = Tensor::zeros(&[1], crate::tensor::test_opts()).unwrap();

        for step in 1..=10 {
            param
                .adam_step(&grad, &m, &v, 0.01, 0.9, 0.999, 1e-8, 0.0, step)
                .unwrap();
        }

        // After 10 steps with constant gradient=1:
        // m should converge toward 1.0, v should converge toward 1.0
        let m_data = m.to_f32_vec().unwrap();
        let p_data = param.to_f32_vec().unwrap();

        // m = 1 - 0.9^10 ≈ 0.6513
        assert!(
            (m_data[0] - 0.6513).abs() < 0.01,
            "m after 10 steps: got {}",
            m_data[0]
        );
        // v should be non-zero (accumulating)
        assert!(v.to_f32_vec().unwrap()[0] > 0.0, "v should accumulate");
        // param should have decreased
        assert!(p_data[0] < 5.0, "param should decrease: got {}", p_data[0]);
    }

    #[test]
    fn test_adam_zero_lr_no_param_change() {
        let p = make_param("w", &[3, 2]);
        let mut opt = Adam::new(std::slice::from_ref(&p), 0.0);

        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], crate::tensor::test_device()).unwrap(),
            false,
        );
        let before = p.variable.data().to_f32_vec().unwrap();
        let y = x.matmul(&p.variable).unwrap();
        y.sum().unwrap().backward().unwrap();
        opt.step().unwrap();
        let after = p.variable.data().to_f32_vec().unwrap();
        assert_eq!(before, after, "lr=0 should leave parameters unchanged");
    }

    #[test]
    fn test_adam_very_small_lr_no_nan() {
        let p = make_param("w", &[4, 3]);
        let mut opt = Adam::new(std::slice::from_ref(&p), 1e-30);

        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4], crate::tensor::test_device()).unwrap(),
            false,
        );
        let y = x.matmul(&p.variable).unwrap();
        y.sum().unwrap().backward().unwrap();
        opt.step().unwrap();

        let vals = p.variable.data().to_f32_vec().unwrap();
        for (i, &v) in vals.iter().enumerate() {
            assert!(v.is_finite(), "param[{}] is not finite: {}", i, v);
        }
    }

    #[test]
    fn test_double_step_without_backward_is_noop() {
        let p = make_param("w", &[3, 2]);
        let mut opt = Adam::new(std::slice::from_ref(&p), 0.01);

        // Do one forward+backward+step
        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], crate::tensor::test_device()).unwrap(),
            false,
        );
        let y = x.matmul(&p.variable).unwrap();
        y.sum().unwrap().backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();

        // Now step again without backward: no gradients, should be a no-op
        let after_first = p.variable.data().to_f32_vec().unwrap();
        opt.step().unwrap();
        let after_second = p.variable.data().to_f32_vec().unwrap();

        assert_eq!(
            after_first, after_second,
            "second step without backward should not change params"
        );
    }

    #[test]
    fn test_late_unfrozen_param_bias_corrects_from_its_first_step() {
        // A param that receives its first gradient at global step N must
        // bias-correct from ITS step 1, not the optimizer's global count —
        // with a shared global t its first update lands ~3x too large
        // (m-hat under-boosted 10x, v-hat denominator under-boosted ~31x).
        let dev = crate::tensor::test_device();
        let a = Parameter::new(Tensor::from_f32(&[1.0, 2.0], &[2], dev).unwrap(), "a");
        let b = Parameter::new(Tensor::from_f32(&[3.0, 4.0], &[2], dev).unwrap(), "b");
        let mut opt = Adam::new(&[a.clone(), b.clone()], 0.01);

        let ga = Tensor::from_f32(&[0.5, -0.5], &[2], dev).unwrap();
        for _ in 0..5 {
            a.variable.set_grad(ga.clone());
            opt.step().unwrap();
            opt.zero_grad();
        }

        // b's first gradient arrives at global step 6.
        let gb = Tensor::from_f32(&[0.3, -0.2], &[2], dev).unwrap();
        b.variable.set_grad(gb.clone());
        opt.step().unwrap();
        let b_after = b.variable.data().to_f32_vec().unwrap();

        // Reference: a fresh Adam taking its first step on an identical param.
        let b_ref = Parameter::new(Tensor::from_f32(&[3.0, 4.0], &[2], dev).unwrap(), "b_ref");
        let mut opt_ref = Adam::new(std::slice::from_ref(&b_ref), 0.01);
        b_ref.variable.set_grad(gb.clone());
        opt_ref.step().unwrap();
        let ref_after = b_ref.variable.data().to_f32_vec().unwrap();

        for i in 0..2 {
            assert!(
                (b_after[i] - ref_after[i]).abs() < 1e-6,
                "late-unfrozen update must match a fresh first step: \
                 got {}, expected {}",
                b_after[i],
                ref_after[i]
            );
        }
        assert_eq!(opt.steps, vec![5, 1], "per-param step counts");
    }

    #[test]
    fn test_state_file_roundtrip_with_header_and_steps() {
        let dev = crate::tensor::test_device();
        let p = Parameter::new(Tensor::from_f32(&[1.0, 2.0], &[2], dev).unwrap(), "w");
        let mut opt = Adam::new(std::slice::from_ref(&p), 0.02);
        p.variable
            .set_grad(Tensor::from_f32(&[0.1, 0.2], &[2], dev).unwrap());
        opt.step().unwrap();

        let path = state_tmp("adam_roundtrip.optim");
        opt.save_state_to(&path).unwrap();

        let mut opt2 = Adam::new(std::slice::from_ref(&p), 0.5);
        opt2.load_state_file(&path).unwrap();
        assert_eq!(opt2.steps, opt.steps);
        assert!((opt2.lr - 0.02).abs() < 1e-12);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_state_file_kind_mismatch_is_rejected() {
        use super::super::SGD;
        let dev = crate::tensor::test_device();
        let p = Parameter::new(Tensor::from_f32(&[1.0], &[1], dev).unwrap(), "w");
        let sgd = SGD::new(std::slice::from_ref(&p), 0.01, 0.9);
        let path = state_tmp("sgd_into_adam.optim");
        sgd.save_state_to(&path).unwrap();

        let mut adam = Adam::new(std::slice::from_ref(&p), 0.01);
        let err = adam
            .load_state_file(&path)
            .expect_err("SGD state must not load into Adam");
        let msg = err.to_string();
        assert!(msg.contains("written by SGD"), "unexpected: {msg}");
        assert!(msg.contains("Adam"), "unexpected: {msg}");
        let _ = std::fs::remove_file(&path);
    }

    /// Hand-built pre-header Adam stream: `count | lr | t | (m,v)* | ng=0`.
    fn old_format_adam_bytes(dev: crate::tensor::Device) -> Vec<u8> {
        let mut old = Vec::new();
        write_u32_le(&mut old, 1).unwrap();
        write_f64_le(&mut old, 0.02).unwrap();
        write_i64_le(&mut old, 7).unwrap();
        let m = Tensor::from_f32(&[0.1, 0.2], &[2], dev).unwrap();
        let v = Tensor::from_f32(&[0.3, 0.4], &[2], dev).unwrap();
        write_tensor_state(&mut old, Some(&m)).unwrap();
        write_tensor_state(&mut old, Some(&v)).unwrap();
        write_u32_le(&mut old, 0).unwrap();
        old
    }

    #[test]
    fn test_pre_header_state_file_is_rejected_with_converter_pointer() {
        let dev = crate::tensor::test_device();
        let path = state_tmp("adam_old_format.optim");
        std::fs::write(&path, old_format_adam_bytes(dev)).unwrap();

        let p = Parameter::new(Tensor::from_f32(&[1.0, 2.0], &[2], dev).unwrap(), "w");
        let mut opt = Adam::new(std::slice::from_ref(&p), 0.01);
        let err = opt
            .load_state_file(&path)
            .expect_err("pre-header file must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("migrate_optim_state_file"),
            "unexpected: {msg}"
        );
        assert!(msg.contains("Adam"), "unexpected: {msg}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_migrate_optim_state_file_expands_global_t_to_per_param_steps() {
        use super::super::{StateKind, migrate_optim_state_file};
        let dev = crate::tensor::test_device();
        let src = state_tmp("adam_migrate_src.optim");
        let dst = state_tmp("adam_migrate_dst.optim");
        std::fs::write(&src, old_format_adam_bytes(dev)).unwrap();

        migrate_optim_state_file(&src, &dst, StateKind::Adam).unwrap();

        let p = Parameter::new(Tensor::from_f32(&[1.0, 2.0], &[2], dev).unwrap(), "w");
        let mut opt = Adam::new(std::slice::from_ref(&p), 0.5);
        opt.load_state_file(&dst).unwrap();
        assert_eq!(opt.steps, vec![7], "old global t expands to every param");
        assert!((opt.lr - 0.02).abs() < 1e-12);
        let m = opt.m[0].as_ref().unwrap().to_f32_vec().unwrap();
        let v = opt.v[0].as_ref().unwrap().to_f32_vec().unwrap();
        assert_eq!(m, vec![0.1, 0.2]);
        assert_eq!(v, vec![0.3, 0.4]);

        // A second migrate on the converted file must refuse (already headed).
        let err = migrate_optim_state_file(&dst, &dst, StateKind::Adam)
            .expect_err("already-converted file must be refused");
        assert!(err.to_string().contains("already"), "unexpected: {err}");

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn test_migrate_optim_state_file_adamw_weight_decay_prefix() {
        use super::super::{StateKind, migrate_optim_state_file};
        let dev = crate::tensor::test_device();
        // Old AdamW stream = weight_decay(f64) | old Adam stream.
        let mut old = Vec::new();
        write_f64_le(&mut old, 0.04).unwrap();
        old.extend_from_slice(&old_format_adam_bytes(dev));
        let src = state_tmp("adamw_migrate_src.optim");
        let dst = state_tmp("adamw_migrate_dst.optim");
        std::fs::write(&src, &old).unwrap();

        migrate_optim_state_file(&src, &dst, StateKind::AdamW).unwrap();

        let p = Parameter::new(Tensor::from_f32(&[1.0, 2.0], &[2], dev).unwrap(), "w");
        let mut opt = AdamW::new(std::slice::from_ref(&p), 0.5, 0.9);
        opt.load_state_file(&dst).unwrap();
        assert!((opt.weight_decay - 0.04).abs() < 1e-12);
        assert_eq!(opt.adam.steps, vec![7]);

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn test_migrate_verbatim_sgd_roundtrips() {
        // SGD's payload did not change this cycle, so it takes the migrate
        // verbatim branch: the migrated file is exactly a 12-byte FDLO header
        // followed by the old payload byte-for-byte. Raw `save_state` writes
        // that pre-header payload, so it faithfully stands in for an old file.
        use super::super::{SGD, StateKind, migrate_optim_state_file};
        let dev = crate::tensor::test_device();
        let p = Parameter::new(Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], dev).unwrap(), "w");
        let mut sgd = SGD::new(std::slice::from_ref(&p), 0.05, 0.9);
        p.variable
            .set_grad(Tensor::from_f32(&[0.1, 0.2, 0.3], &[3], dev).unwrap());
        sgd.step().unwrap(); // populate the velocity buffer

        let mut old = Vec::new();
        sgd.save_state(&mut old).unwrap();
        let src = state_tmp("sgd_verbatim_src.optim");
        let dst = state_tmp("sgd_verbatim_dst.optim");
        std::fs::write(&src, &old).unwrap();

        migrate_optim_state_file(&src, &dst, StateKind::Sgd).unwrap();

        let migrated = std::fs::read(&dst).unwrap();
        assert_eq!(
            &migrated[12..],
            &old[..],
            "SGD payload must migrate verbatim under the 12-byte FDLO header"
        );

        // And the migrated file loads.
        let mut sgd2 = SGD::new(std::slice::from_ref(&p), 0.99, 0.0);
        sgd2.load_state_file(&dst).unwrap();
        assert!((sgd2.lr() - 0.05).abs() < 1e-12);

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn test_migrate_verbatim_rmsprop_roundtrips() {
        // Same verbatim branch, a different payload shape (alpha/eps/momentum
        // + v/buf tensors) to confirm the copy is shape-agnostic.
        use super::super::{RMSprop, StateKind, migrate_optim_state_file};
        let dev = crate::tensor::test_device();
        let p = Parameter::new(Tensor::from_f32(&[1.0, 2.0], &[2], dev).unwrap(), "w");
        let mut opt = RMSprop::new(std::slice::from_ref(&p), 0.01);
        p.variable
            .set_grad(Tensor::from_f32(&[0.3, -0.1], &[2], dev).unwrap());
        opt.step().unwrap();

        let mut old = Vec::new();
        opt.save_state(&mut old).unwrap();
        let src = state_tmp("rmsprop_verbatim_src.optim");
        let dst = state_tmp("rmsprop_verbatim_dst.optim");
        std::fs::write(&src, &old).unwrap();

        migrate_optim_state_file(&src, &dst, StateKind::RMSprop).unwrap();

        let migrated = std::fs::read(&dst).unwrap();
        assert_eq!(
            &migrated[12..],
            &old[..],
            "RMSprop payload must migrate verbatim"
        );

        let mut opt2 = RMSprop::new(std::slice::from_ref(&p), 0.99);
        opt2.load_state_file(&dst).unwrap();
        assert!((opt2.lr() - 0.01).abs() < 1e-12);

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn test_migrate_in_place_old_adam_file() {
        // Genuine in-place (src == dst) conversion of an OLD file: the source
        // must be fully read before the atomic rename replaces it. (The
        // existing double-migrate test only covers the already-headed refusal.)
        use super::super::{StateKind, migrate_optim_state_file};
        let dev = crate::tensor::test_device();
        let path = state_tmp("adam_in_place.optim");
        std::fs::write(&path, old_format_adam_bytes(dev)).unwrap();

        migrate_optim_state_file(&path, &path, StateKind::Adam).unwrap();

        let p = Parameter::new(Tensor::from_f32(&[1.0, 2.0], &[2], dev).unwrap(), "w");
        let mut opt = Adam::new(std::slice::from_ref(&p), 0.5);
        opt.load_state_file(&path).unwrap();
        assert_eq!(
            opt.steps,
            vec![7],
            "in-place migrate must preserve the payload"
        );
        assert!((opt.lr - 0.02).abs() < 1e-12);
        // No stray .tmp left behind.
        assert!(!std::path::Path::new(&format!("{path}.tmp")).exists());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_migrate_rejects_kinds_that_never_had_a_format() {
        // Adagrad/RAdam/NAdam gained Stateful only under the FDLO header, so
        // there is no pre-header file to convert — asking is a loud error, not
        // a silent no-op that could emit a bogus "converted" file.
        use super::super::{StateKind, migrate_optim_state_file};
        let src = state_tmp("never_had_format_src.optim");
        let dst = state_tmp("never_had_format_dst.optim");
        std::fs::write(&src, [0u8; 16]).unwrap();
        for kind in [StateKind::Adagrad, StateKind::RAdam, StateKind::NAdam] {
            let err = migrate_optim_state_file(&src, &dst, kind)
                .expect_err("kinds with no pre-header format must be rejected");
            assert!(
                err.to_string().contains("nothing to migrate"),
                "unexpected error for {kind:?}: {err}"
            );
        }
        assert!(
            !std::path::Path::new(&dst).exists(),
            "no output file on rejection"
        );
        let _ = std::fs::remove_file(&src);
    }

    /// Values and gradients that depend only on position, so every run of
    /// a kernel starts from the same state.
    fn ramp(shape: &[i64], scale: f32) -> Tensor {
        let n: i64 = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * scale).collect();
        Tensor::from_f32(&data, shape, crate::tensor::test_device()).unwrap()
    }

    /// Five steps under `kernel`: two learning-rate groups, one tensor a
    /// chunk or more in size, and one parameter that gets its first gradient
    /// at the third step, so it bias-corrects from its own count. `riders`
    /// adds that many small tensors: enough of them and `Auto` on a GPU
    /// sends the small ones to the fused kernel and the large one to the
    /// foreach kernels within the same step.
    fn run_kernel(kernel: AdamKernel, weight_decay: Option<f64>, riders: usize) -> Vec<Vec<f32>> {
        run_steps(kernel, weight_decay, riders, false)
    }

    /// [`run_kernel`], with the step counts and rates on the device when
    /// `capturable`.
    fn run_steps(
        kernel: AdamKernel,
        weight_decay: Option<f64>,
        riders: usize,
        capturable: bool,
    ) -> Vec<Vec<f32>> {
        let mut shapes: Vec<&[i64]> = vec![&[3, 2], &[300, 300], &[7], &[5]];
        shapes.extend(std::iter::repeat_n(&[4i64][..], riders));
        let params: Vec<Parameter> = shapes
            .iter()
            .map(|s| Parameter::new(ramp(s, 0.01), "p"))
            .collect();
        let mut step: Box<dyn FnMut()> = match weight_decay {
            Some(wd) => {
                let mut opt = AdamW::with_groups(wd)
                    .kernel(kernel)
                    .capturable(capturable)
                    .group(&params[..2], 1e-2)
                    .group(&params[2..], 3e-2)
                    .build();
                Box::new(move || opt.step().unwrap())
            }
            None => {
                let mut opt = Adam::with_groups()
                    .kernel(kernel)
                    .capturable(capturable)
                    .group(&params[..2], 1e-2)
                    .group(&params[2..], 3e-2)
                    .build();
                Box::new(move || opt.step().unwrap())
            }
        };
        for t in 0..5 {
            for (k, p) in params.iter().enumerate() {
                if k == 3 && t < 2 {
                    continue;
                }
                p.variable.set_grad(ramp(shapes[k], 0.003 * (t + 1) as f32));
            }
            step();
        }
        params
            .iter()
            .map(|p| p.variable.data().to_f32_vec().unwrap())
            .collect()
    }

    #[test]
    fn every_kernel_computes_the_same_update() {
        for (weight_decay, riders) in [(None, 0), (Some(0.1), 0), (None, 80), (Some(0.1), 80)] {
            let fused = run_kernel(AdamKernel::Fused, weight_decay, riders);
            for kernel in [AdamKernel::Foreach, AdamKernel::Auto] {
                let other = run_kernel(kernel, weight_decay, riders);
                for (k, (a, b)) in fused.iter().zip(&other).enumerate() {
                    let worst = a
                        .iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        worst < 1e-5,
                        "{kernel:?} (decay {weight_decay:?}, {riders} riders) differs from Fused on param {k} by {worst}"
                    );
                }
            }
        }
        // The steps moved the parameters at all.
        let moved = run_kernel(AdamKernel::Foreach, None, 0);
        let start = ramp(&[3, 2], 0.01).to_f32_vec().unwrap();
        assert_ne!(moved[0], start);
    }

    fn worst_gap(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn a_capturable_step_computes_the_same_update() {
        for weight_decay in [None, Some(0.1)] {
            let plain = run_steps(AdamKernel::Fused, weight_decay, 0, false);
            for kernel in [AdamKernel::Auto, AdamKernel::Fused, AdamKernel::Foreach] {
                let device = run_steps(kernel, weight_decay, 0, true);
                let worst = worst_gap(&plain, &device);
                assert!(
                    worst < 1e-5,
                    "capturable {kernel:?} (decay {weight_decay:?}) differs by {worst}"
                );
            }
        }
    }

    /// A rate change, a save and reload into a fresh optimizer, and a state
    /// reset, each followed by steps: the whole life of the device state.
    fn life_cycle(capturable: bool) -> (Vec<Vec<f32>>, i64) {
        let params = vec![
            Parameter::new(ramp(&[3, 2], 0.01), "a"),
            Parameter::new(ramp(&[5], 0.01), "b"),
        ];
        let grads = |t: usize| {
            for (p, shape) in params.iter().zip([&[3i64, 2][..], &[5][..]]) {
                p.variable.set_grad(ramp(shape, 0.003 * (t + 1) as f32));
            }
        };
        let fresh = || Adam::new(&params, 1e-2).capturable(capturable);

        let mut opt = fresh();
        for t in 0..3 {
            grads(t);
            opt.step().unwrap();
        }
        opt.set_lr(5e-3);
        for t in 3..5 {
            grads(t);
            opt.step().unwrap();
        }
        let count = opt.step_count(0).unwrap();
        if capturable {
            assert_eq!(
                opt.steps[0], 0,
                "the device count is the truth, the host one is idle"
            );
        }

        let mut bytes = Vec::new();
        opt.save_state(&mut bytes).unwrap();
        let mut opt = fresh();
        opt.load_state(&mut bytes.as_slice()).unwrap();
        assert_eq!(opt.step_count(0).unwrap(), count);
        for t in 5..7 {
            grads(t);
            opt.step().unwrap();
        }

        // Reloading into an optimizer that already stepped writes into its
        // device state, then a reset clears it.
        opt.load_state(&mut bytes.as_slice()).unwrap();
        assert_eq!(opt.step_count(0).unwrap(), count);
        opt.reset_state();
        assert_eq!(opt.step_count(0).unwrap(), 0);
        for t in 7..9 {
            grads(t);
            opt.step().unwrap();
        }
        let out = params
            .iter()
            .map(|p| p.variable.data().to_f32_vec().unwrap())
            .collect();
        (out, count)
    }

    #[test]
    fn device_state_follows_rate_changes_reloads_and_resets() {
        let (plain, plain_count) = life_cycle(false);
        let (device, device_count) = life_cycle(true);
        assert_eq!((plain_count, device_count), (5, 5));
        let worst = worst_gap(&plain, &device);
        assert!(worst < 1e-5, "the two differ by {worst}");
    }

    #[test]
    fn the_split_follows_the_shape_of_the_parameter_set() {
        let n = |sizes: &[i64]| {
            let (fused, foreach) = split_by_kernel(sizes);
            (fused.len(), foreach.len())
        };
        let with_small = |large: &[i64], small: usize| {
            let mut v = large.to_vec();
            v.extend(std::iter::repeat_n(512, small));
            v
        };
        // Small tensors only: foreach for a few, fused for many.
        assert_eq!(n(&[4096; 4]), (0, 4));
        assert_eq!(n(&[4096; 16]), (16, 0));
        // A few chunk-sized tensors: foreach, their small ones riding along.
        assert_eq!(n(&with_small(&[262_144; 10], 28)), (0, 38));
        // More riders are carried as the large tensors grow.
        assert_eq!(n(&with_small(&[262_144; 10], 128)), (0, 138));
        // Too many small ones for one large tensor: they take the fused kernel.
        let (fused, foreach) = split_by_kernel(&with_small(&[262_144], 65));
        assert_eq!(foreach, vec![0]);
        assert_eq!(fused, (1..66).collect::<Vec<usize>>());
        // A large set stays fused, small tensors included.
        assert_eq!(n(&with_small(&[1_048_576; 16], 8)), (24, 0));
    }
}
