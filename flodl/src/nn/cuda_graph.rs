//! CUDA Graph capture and replay.
//!
//! CUDA Graphs record a sequence of GPU kernel launches into a replayable
//! graph, eliminating per-kernel dispatch overhead. This is most impactful
//! for models with many small sequential kernels (RNNs, GRU steps).
//!
//! **Constraints:**
//! - All tensor shapes must be identical between capture and replay.
//! - No CPU-GPU sync during capture (no `.item()`, no `gpu_synchronize()`).
//! - No conditional control flow during capture.
//! - Warmup runs needed before capture (cuDNN autotuner, allocator).
//! - CUDA only — returns error on CPU.
//! - A replay runs kernels, not host code, and the capture itself records
//!   a step without executing it. An optimizer stepped in the closure must
//!   keep what changes from step to step on the device: `Adam` and `AdamW`
//!   do so by themselves inside [`gpu_graph_capture`] (see
//!   [`crate::nn::Adam::capturable`]); `NAdam`, `RAdam` and `Adagrad` with
//!   `lr_decay` refuse the capture; the others replay at the learning rate
//!   they were captured with.
//!
//! # Usage
//!
//! ```ignore
//! // 1. Static tensors (shapes fixed)
//! let static_input = Tensor::zeros(&[B, D], cuda_opts)?;
//! let static_target = Tensor::zeros(&[B, C], cuda_opts)?;
//!
//! // 2. Capture (with 3 warmup runs)
//! let graph = gpu_graph_capture(3, None, || {
//!     let inp = Variable::new(static_input.clone(), true);
//!     let tgt = Variable::new(static_target.clone(), false);
//!     let pred = model.forward(&inp)?;
//!     let loss = mse_loss(&pred, &tgt)?;
//!     optimizer.zero_grad();
//!     loss.backward()?;
//!     optimizer.step()?;
//!     Ok(())
//! })?;
//!
//! // 3. Training loop — copy new data, replay
//! for (x, y) in batches {
//!     static_input.copy_(&x, true)?;
//!     static_target.copy_(&y, true)?;
//!     graph.replay()?;
//! }
//! ```

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr;
use std::rc::Rc;

use flodl_sys as ffi;

use crate::tensor::{Result, TensorError, check_err};

/// Where the current thread stands relative to a graph capture.
///
/// A captured graph records kernels and nothing else: host code does not
/// run again on replay, and a host number passed to a kernel is frozen at
/// its captured value. Code whose kernels depend on such numbers (an
/// optimizer's step count, its learning rate) reads this to keep them on
/// the device, or to refuse the capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CapturePhase {
    /// No capture in progress on this thread.
    Outside,
    /// The warmup runs of [`gpu_graph_capture`]: executed normally, and the
    /// last moment device-side state can be created or uploaded.
    Warmup,
    /// Kernels are being recorded.
    Capturing,
}

thread_local! {
    static CAPTURE_PHASE: std::cell::Cell<CapturePhase> =
        const { std::cell::Cell::new(CapturePhase::Outside) };
}

/// The current thread's capture phase.
pub(crate) fn capture_phase() -> CapturePhase {
    CAPTURE_PHASE.with(|p| p.get())
}

/// Sets the capture phase for a scope and restores the previous one on
/// drop, error paths included.
pub(crate) struct PhaseGuard(CapturePhase);

impl PhaseGuard {
    pub(crate) fn enter(phase: CapturePhase) -> Self {
        PhaseGuard(CAPTURE_PHASE.with(|p| p.replace(phase)))
    }
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        CAPTURE_PHASE.with(|p| p.set(self.0));
    }
}

/// A host number a captured run depended on: a replay runs the recorded
/// kernels and no host code, so it cannot follow a later change to it.
struct HostValue {
    what: &'static str,
    cell: Rc<Cell<usize>>,
    at_capture: usize,
}

thread_local! {
    static CAPTURED_HOST: RefCell<Vec<HostValue>> = const { RefCell::new(Vec::new()) };
}

/// Called by code whose kernels depend on a host number that can change
/// later (a loop's iteration budget). While a capture records, the number
/// is noted, and [`GpuGraph::replay`] refuses to run once it differs.
/// A no-op outside a capture.
pub(crate) fn note_host_value(what: &'static str, cell: &Rc<Cell<usize>>) {
    if capture_phase() == CapturePhase::Capturing {
        CAPTURED_HOST.with(|h| {
            h.borrow_mut().push(HostValue {
                what,
                cell: cell.clone(),
                at_capture: cell.get(),
            })
        });
    }
}

/// Memory pool identifier for sharing allocations between CUDA graphs.
///
/// When multiple graphs share a pool, they can reuse each other's memory
/// allocations, reducing peak VRAM usage. Use `gpu_graph_pool_handle()`
/// to get a shared pool, or `None` for a graph-private pool.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemPoolId {
    pub hi: u64,
    pub lo: u64,
}

/// CUDA stream capture mode.
///
/// Controls how the CUDA runtime validates captured operations.
#[derive(Clone, Copy, Debug, Default)]
#[repr(i32)]
pub enum CaptureMode {
    /// Global: strictest, no other CUDA work allowed on any stream during capture.
    Global = 0,
    /// Thread-local: only the capturing thread's stream is locked.
    ThreadLocal = 1,
    /// Relaxed: minimal validation, caller ensures safety.
    /// Default — allows other threads to use CUDA freely during capture.
    #[default]
    Relaxed = 2,
}

/// A captured CUDA graph that can be replayed with minimal dispatch overhead.
///
/// Created via [`gpu_graph_capture`] or manually with `new()` + `capture_begin()`
/// / `capture_end()`.
pub struct GpuGraph {
    ptr: *mut c_void,
    /// Host numbers the captured run depended on, checked by `replay`.
    host: Vec<HostValue>,
}

impl GpuGraph {
    /// Create a new empty CUDA graph. Errors on CPU-only builds.
    pub fn new() -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        let err = unsafe { ffi::flodl_gpu_graph_new(&mut ptr) };
        check_err(err)?;
        Ok(GpuGraph {
            ptr,
            host: Vec::new(),
        })
    }

    /// Begin capturing GPU operations into this graph.
    ///
    /// All CUDA kernel launches on the current stream after this call
    /// will be recorded until [`capture_end`](GpuGraph::capture_end).
    pub fn capture_begin(&mut self, pool: Option<MemPoolId>, mode: CaptureMode) -> Result<()> {
        let (hi, lo) = pool.map_or((0, 0), |p| (p.hi, p.lo));
        let err = unsafe { ffi::flodl_gpu_graph_capture_begin(self.ptr, hi, lo, mode as i32) };
        check_err(err)?;
        CAPTURED_HOST.with(|h| h.borrow_mut().clear());
        CAPTURE_PHASE.with(|p| p.set(CapturePhase::Capturing));
        Ok(())
    }

    /// End capture and finalize the graph.
    pub fn capture_end(&mut self) -> Result<()> {
        CAPTURE_PHASE.with(|p| p.set(CapturePhase::Outside));
        self.host = CAPTURED_HOST.with(|h| std::mem::take(&mut *h.borrow_mut()));
        let err = unsafe { ffi::flodl_gpu_graph_capture_end(self.ptr) };
        check_err(err)
    }

    /// Replay the captured graph. All kernels are launched with a single
    /// CUDA API call, eliminating per-kernel dispatch overhead.
    ///
    /// A replay runs no host code, so it cannot follow a host number that
    /// changed since the capture. Where flodl knows of one (a loop's
    /// iteration budget, set with `Graph::set_loop_iterations`), the replay
    /// is refused: capture again, or set the number back.
    pub fn replay(&self) -> Result<()> {
        for v in &self.host {
            let now = v.cell.get();
            if now != v.at_capture {
                return Err(TensorError::new(&format!(
                    "CUDA graph replay: {} was {} when this graph was captured and is {} \
                     now. A replay runs the recorded kernels and cannot follow the \
                     change: capture again",
                    v.what, v.at_capture, now
                )));
            }
        }
        let err = unsafe { ffi::flodl_gpu_graph_replay(self.ptr) };
        check_err(err)
    }

    /// Reset the graph, allowing recapture.
    pub fn reset(&mut self) -> Result<()> {
        self.host.clear();
        let err = unsafe { ffi::flodl_gpu_graph_reset(self.ptr) };
        check_err(err)
    }

    /// Get the memory pool ID for this graph.
    pub fn pool(&self) -> MemPoolId {
        let mut hi: u64 = 0;
        let mut lo: u64 = 0;
        unsafe { ffi::flodl_gpu_graph_pool(self.ptr, &mut hi, &mut lo) };
        MemPoolId { hi, lo }
    }
}

impl Drop for GpuGraph {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::flodl_gpu_graph_delete(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Get a shared memory pool handle for multiple CUDA graphs.
///
/// Graphs captured with the same pool can reuse each other's allocations,
/// reducing peak VRAM usage when replaying multiple graphs.
pub fn gpu_graph_pool_handle() -> MemPoolId {
    let mut hi: u64 = 0;
    let mut lo: u64 = 0;
    unsafe { ffi::flodl_gpu_graph_pool_handle(&mut hi, &mut lo) };
    MemPoolId { hi, lo }
}

/// Capture a CUDA graph from a closure.
///
/// Runs `warmup_runs` iterations of `f` first (for cuDNN autotuner and
/// allocator warmup), synchronizes, then captures one run into a graph.
///
/// ```ignore
/// let graph = gpu_graph_capture(3, None, || {
///     optimizer.zero_grad();
///     let pred = model.forward(&input)?;
///     let loss = mse_loss(&pred, &target)?;
///     loss.backward()?;
///     optimizer.step()
/// })?;
/// ```
pub fn gpu_graph_capture<F>(
    warmup_runs: usize,
    pool: Option<MemPoolId>,
    mut f: F,
) -> Result<GpuGraph>
where
    F: FnMut() -> Result<()>,
{
    // Warmup on the default stream first — this lets cuDNN autotuner
    // settle before we switch streams for capture.
    {
        let _warmup = PhaseGuard::enter(CapturePhase::Warmup);
        for _ in 0..warmup_runs {
            f()?;
        }
    }

    // Synchronize before capture — on the CURRENT device, not a hardcoded
    // device 0. Capture runs `f` on whatever device is current (the model's);
    // syncing device 0 on a multi-GPU rig would let capture start before the
    // real capture device's warmup work has drained.
    crate::tensor::gpu_synchronize(crate::tensor::current_gpu_device());

    // Capture: capture_begin switches to a side stream internally,
    // and capture_end restores the default stream.
    let mut graph = GpuGraph::new()?;
    // Restores the phase if `f` fails partway through the capture.
    let _capturing = PhaseGuard::enter(CapturePhase::Outside);
    graph.capture_begin(pool, CaptureMode::default())?;
    f()?;
    graph.capture_end()?;

    Ok(graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Tensor, test_device, test_opts};

    // CUDA graph capture changes the per-thread CUDA stream, which can
    // interfere with other tests running on the same thread. Serialize
    // graph tests to avoid contention.
    use std::sync::Mutex;
    static GRAPH_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_copy_basic() {
        let opts = test_opts();
        let src = Tensor::ones(&[3, 4], opts).unwrap();
        let dst = Tensor::zeros(&[3, 4], opts).unwrap();
        dst.copy_(&src, false).unwrap();

        let buf = dst.to_f32_vec().unwrap();
        assert!(
            buf.iter().all(|&v| v == 1.0),
            "copy_ should have filled dst with 1.0"
        );
    }

    #[test]
    fn test_cuda_graph_fails_on_cpu() {
        if test_device().is_cuda() {
            return; // skip on GPU — it should succeed there
        }
        let result = GpuGraph::new();
        assert!(result.is_err(), "GpuGraph::new() should fail on CPU");
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn test_cuda_graph_capture_replay() {
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let opts = test_opts();

        // Static tensors
        let a = Tensor::ones(&[4, 4], opts).unwrap();
        let b = Tensor::ones(&[4, 4], opts).unwrap();
        let c = Tensor::zeros(&[4, 4], opts).unwrap();

        // Capture: c = a + b
        let graph = gpu_graph_capture(1, None, || {
            let sum = a.add(&b)?;
            c.copy_(&sum, false)?;
            Ok(())
        })
        .unwrap();

        // Replay
        graph.replay().unwrap();
        crate::tensor::gpu_synchronize(0);

        let buf = c.to_f32_vec().unwrap();
        assert!(
            buf.iter().all(|&v| (v - 2.0).abs() < 1e-5),
            "c should be 2.0 after replay, got {:?}",
            &buf[..4]
        );
    }

    /// Train a small model for `steps` Adam steps and return its weights:
    /// eagerly, or as one captured step replayed. `halve_at` halves the
    /// learning rate before that step.
    fn adam_run(
        kernel: crate::nn::AdamKernel,
        replayed: bool,
        steps: usize,
        halve_at: usize,
    ) -> Vec<f32> {
        use crate::nn::Adam;
        optimizer_run(
            &|params| Box::new(Adam::new(params, 0.05).kernel(kernel)),
            replayed,
            steps,
            halve_at,
        )
    }

    /// Train a small model for `steps` steps, the rate halved before step
    /// `halve_at`, eagerly or by replaying one captured step.
    fn optimizer_run(
        make: &dyn Fn(&[crate::nn::Parameter]) -> Box<dyn crate::nn::Optimizer>,
        replayed: bool,
        steps: usize,
        halve_at: usize,
    ) -> Vec<f32> {
        use crate::autograd::Variable;
        use crate::nn::{Linear, Module, Optimizer, mse_loss};

        let dev = test_device();
        let model = Linear::on_device(4, 2, dev).unwrap();
        let params = model.parameters();
        // Same start for both runs.
        for (k, p) in params.iter().enumerate() {
            let n = p.variable.numel();
            let init: Vec<f32> = (0..n)
                .map(|i| ((i + k as i64) % 7) as f32 * 0.1 - 0.3)
                .collect();
            let t = Tensor::from_f32(&init, &p.variable.data().shape(), dev).unwrap();
            p.variable
                .data()
                .detach()
                .unwrap()
                .copy_(&t, false)
                .unwrap();
        }
        let mut optimizer = make(&params);
        let x: Vec<f32> = (0..32).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
        let y: Vec<f32> = (0..16).map(|i| (i % 3) as f32 * 0.5 - 0.5).collect();
        let input = Tensor::from_f32(&x, &[8, 4], dev).unwrap();
        let target = Tensor::from_f32(&y, &[8, 2], dev).unwrap();

        let one_step = |optimizer: &mut dyn Optimizer| -> Result<()> {
            let inp = Variable::new(input.clone(), false);
            let tgt = Variable::new(target.clone(), false);
            optimizer.zero_grad();
            let loss = mse_loss(&model.forward(&inp)?, &tgt)?;
            loss.backward()?;
            optimizer.step()
        };

        const WARMUP: usize = 2;
        if replayed {
            // The warmup runs are real steps. The capture records one
            // step without executing it.
            let graph = gpu_graph_capture(WARMUP, None, || one_step(optimizer.as_mut())).unwrap();
            for t in WARMUP..steps {
                if t == halve_at {
                    optimizer.set_lr(0.025);
                }
                graph.replay().unwrap();
            }
        } else {
            for t in 0..steps {
                if t == halve_at {
                    optimizer.set_lr(0.025);
                }
                one_step(optimizer.as_mut()).unwrap();
            }
        }
        crate::tensor::gpu_synchronize(crate::tensor::current_gpu_device());
        params[0].variable.data().to_f32_vec().unwrap()
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn a_replayed_adam_step_matches_an_eager_one() {
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::nn::AdamKernel;
        // 12 steps, the rate halved before the 8th: a replay that froze the
        // step count or the rate lands somewhere else. Each kernel keeps
        // them on the device its own way.
        let start = adam_run(AdamKernel::Auto, false, 0, 0);
        for kernel in [AdamKernel::Auto, AdamKernel::Fused, AdamKernel::Foreach] {
            let eager = adam_run(kernel, false, 12, 7);
            let replayed = adam_run(kernel, true, 12, 7);
            let worst = eager
                .iter()
                .zip(&replayed)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst < 1e-5,
                "{kernel:?}: replayed and eager weights differ by {worst}"
            );
            // And the steps did something.
            assert_ne!(eager, start);
        }
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn a_replayed_step_follows_a_rate_change_on_every_capturable_optimizer() {
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::nn::{Adagrad, Optimizer, Parameter, RMSprop, SGD};
        type Make = Box<dyn Fn(&[Parameter]) -> Box<dyn Optimizer>>;
        let cases: Vec<(&str, Make)> = vec![
            ("SGD", Box::new(|p| Box::new(SGD::new(p, 0.05, 0.0)))),
            (
                "SGD with momentum",
                Box::new(|p| Box::new(SGD::new(p, 0.05, 0.9))),
            ),
            (
                "SGD with weight decay",
                Box::new(|p| Box::new(SGD::new(p, 0.05, 0.0).weight_decay(0.1))),
            ),
            ("RMSprop", Box::new(|p| Box::new(RMSprop::new(p, 0.05)))),
            (
                "RMSprop with momentum",
                Box::new(|p| Box::new(RMSprop::builder(p, 0.05).momentum(0.9).build())),
            ),
            ("Adagrad", Box::new(|p| Box::new(Adagrad::new(p, 0.05)))),
        ];
        for (name, make) in &cases {
            // The rate is halved before the 8th of 12 steps: a replay that
            // kept the captured rate lands somewhere else.
            let eager = optimizer_run(make.as_ref(), false, 12, 7);
            let replayed = optimizer_run(make.as_ref(), true, 12, 7);
            let frozen = optimizer_run(make.as_ref(), false, 12, usize::MAX);
            let gap = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            assert!(
                gap(&eager, &replayed) < 1e-5,
                "{name}: replayed and eager weights differ by {}",
                gap(&eager, &replayed)
            );
            // And the change of rate is visible at all in this setup.
            assert!(
                gap(&eager, &frozen) > 1e-3,
                "{name}: the rate change moved nothing"
            );
        }
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn capturing_adam_without_a_warmup_step_is_refused() {
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::nn::{Adam, Optimizer};
        let p = crate::nn::Parameter::new(Tensor::ones(&[4], test_opts()).unwrap(), "p");
        p.variable
            .set_grad(Tensor::ones(&[4], test_opts()).unwrap());
        let mut optimizer = Adam::new(std::slice::from_ref(&p), 0.01);
        let err = match gpu_graph_capture(0, None, || optimizer.step()) {
            Ok(_) => panic!("a capture with no warmup step must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("at least one step before capturing"), "{err}");
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn test_cuda_graph_with_model() {
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::autograd::Variable;
        use crate::nn::{Adam, Linear, Module, Optimizer, mse_loss};

        let dev = test_device();
        let model = Linear::on_device(4, 2, dev).unwrap();
        let params = model.parameters();
        let mut optimizer = Adam::new(&params, 0.01);

        // Record initial param values
        let init_data = params[0].variable.data().to_f32_vec().unwrap();

        // Static input/target
        let opts = test_opts();
        let static_input = Tensor::randn(&[8, 4], opts).unwrap();
        let static_target = Tensor::randn(&[8, 2], opts).unwrap();

        let graph = gpu_graph_capture(3, None, || {
            let inp = Variable::new(static_input.clone(), true);
            let tgt = Variable::new(static_target.clone(), false);
            optimizer.zero_grad();
            let pred = model.forward(&inp)?;
            let loss = mse_loss(&pred, &tgt)?;
            loss.backward()?;
            optimizer.step()
        })
        .unwrap();

        // Replay a few times
        for _ in 0..5 {
            graph.replay().unwrap();
        }
        crate::tensor::gpu_synchronize(0);

        // Params should have changed
        let final_data = params[0].variable.data().to_f32_vec().unwrap();
        assert_ne!(
            init_data, final_data,
            "params should have changed after graph replay"
        );
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn test_cuda_graph_pool_handle() {
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pool = gpu_graph_pool_handle();
        assert!(
            pool.hi != 0 || pool.lo != 0,
            "pool handle should be nonzero"
        );
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn test_cuda_graph_reset_recapture() {
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let opts = test_opts();

        let a = Tensor::ones(&[4], opts).unwrap();
        let b = Tensor::ones(&[4], opts).unwrap();
        let c = Tensor::zeros(&[4], opts).unwrap();

        // First capture: c = a + b (= 2.0)
        let mut graph = gpu_graph_capture(1, None, || {
            let sum = a.add(&b)?;
            c.copy_(&sum, false)?;
            Ok(())
        })
        .unwrap();

        graph.replay().unwrap();
        crate::tensor::gpu_synchronize(0);
        let buf = c.to_f32_vec().unwrap();
        assert!(buf.iter().all(|&v| (v - 2.0).abs() < 1e-5));

        // Reset and recapture: c = a * 3
        graph.reset().unwrap();

        let three = Tensor::full(&[4], 3.0, opts).unwrap();
        graph.capture_begin(None, CaptureMode::default()).unwrap();
        let prod = a.mul(&three).unwrap();
        c.copy_(&prod, false).unwrap();
        graph.capture_end().unwrap();

        graph.replay().unwrap();
        crate::tensor::gpu_synchronize(0);
        let buf = c.to_f32_vec().unwrap();
        assert!(
            buf.iter().all(|&v| (v - 3.0).abs() < 1e-5),
            "after recapture, c should be 3.0, got {:?}",
            &buf[..4]
        );
    }

    struct Doubler;
    impl crate::nn::Module for Doubler {
        fn forward(&self, x: &crate::autograd::Variable) -> Result<crate::autograd::Variable> {
            x.add(x)
        }
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn a_replay_refuses_a_loop_depth_changed_since_capture() {
        use crate::autograd::Variable;
        use crate::graph::FlowBuilder;
        use crate::nn::{Identity, Module};
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let opts = test_opts();
        let x = Variable::new(Tensor::ones(&[1, 4], opts).unwrap(), false);
        let out = Tensor::zeros(&[1, 4], opts).unwrap();
        let read = |t: &Tensor| {
            crate::tensor::gpu_synchronize(0);
            t.to_f32_vec().unwrap()[0]
        };

        let net = FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .for_n(3)
            .tag("l")
            .build()
            .unwrap();
        let mut graph = gpu_graph_capture(1, None, || {
            out.copy_(&net.forward(&x)?.data(), false)?;
            Ok(())
        })
        .unwrap();
        graph.replay().unwrap();
        assert_eq!(read(&out), 8.0, "three doublings, as captured");

        // The recorded kernels are three passes whatever the budget says
        // now, so the replay is refused, not run stale.
        net.set_loop_iterations("l", 5).unwrap();
        let err = graph.replay().unwrap_err().to_string();
        assert!(err.contains("iteration budget"), "{err}");
        assert!(err.contains("was 3") && err.contains("is 5"), "{err}");

        // Setting it back makes the capture valid again.
        net.set_loop_iterations("l", 3).unwrap();
        out.zero_().unwrap();
        graph.replay().unwrap();
        assert_eq!(read(&out), 8.0);

        // A recapture at the new depth replays at the new depth.
        net.set_loop_iterations("l", 5).unwrap();
        graph.reset().unwrap();
        graph.capture_begin(None, CaptureMode::default()).unwrap();
        out.copy_(&net.forward(&x).unwrap().data(), false).unwrap();
        graph.capture_end().unwrap();
        out.zero_().unwrap();
        graph.replay().unwrap();
        assert_eq!(read(&out), 32.0, "five doublings after the recapture");
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn a_conditional_loop_refuses_a_capture() {
        use crate::autograd::Variable;
        use crate::graph::FlowBuilder;
        use crate::nn::{Identity, Module};
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let x = Variable::new(Tensor::ones(&[1, 4], test_opts()).unwrap(), false);
        let net = FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .while_cond(|s, _| Ok(s.max()?.item()? < 10.0), 20)
            .build()
            .unwrap();
        // Refused in the warmup run, before any stream is capturing.
        let err = match gpu_graph_capture(1, None, || net.forward(&x).map(|_| ())) {
            Ok(_) => panic!("a conditional loop must not be captured"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("conditional loop") && err.contains("for_n"),
            "{err}"
        );
        // Outside a capture it runs as usual.
        assert_eq!(
            net.forward(&x).unwrap().data().to_f32_vec().unwrap()[0],
            16.0
        );
    }

    #[test]
    #[ignore = "CUDA graph capture blocks device-wide RNG; run with: fdl gpu-test-graph"]
    fn a_mask_loop_is_captured_and_decides_per_row_on_replay() {
        use crate::autograd::Variable;
        use crate::graph::FlowBuilder;
        use crate::nn::{Identity, Module};
        if !test_device().is_cuda() {
            return;
        }
        let _lock = GRAPH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let opts = test_opts();
        let input = Tensor::from_f32(&[1.0, 4.0], &[2, 1], test_device()).unwrap();
        let x = Variable::new(input.clone(), false);
        let out = Tensor::zeros(&[2, 1], opts).unwrap();
        let net = FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .until_mask(|s, _| s.data().max_dim(-1, false)?.gt_scalar(10.0), 8)
            .tag("l")
            .build()
            .unwrap();
        let read = |t: &Tensor| {
            crate::tensor::gpu_synchronize(0);
            t.to_f32_vec().unwrap()
        };
        let eager = net.forward(&x).unwrap().data().to_f32_vec().unwrap();
        assert_eq!(eager, vec![16.0, 16.0]);
        assert_eq!(
            net.loop_steps("l").unwrap(),
            4,
            "eager stops when every row is done"
        );

        let graph = gpu_graph_capture(1, None, || {
            out.copy_(&net.forward(&x)?.data(), false)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            net.loop_steps("l").unwrap(),
            8,
            "a capture records the full budget"
        );
        graph.replay().unwrap();
        assert_eq!(
            read(&out),
            eager,
            "frozen rows make the extra passes harmless"
        );

        // The compacting form changes shapes per pass: it refuses a capture.
        let compact = FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .compact()
            .until_mask(|s, _| s.data().max_dim(-1, false)?.gt_scalar(10.0), 8)
            .build()
            .unwrap();
        let err = match gpu_graph_capture(1, None, || compact.forward(&x).map(|_| ())) {
            Ok(_) => panic!("a compacting loop must not be captured"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("compacting mask loop"), "{err}");

        // New data in the same buffer: the replay decides again, per row,
        // with no host code. 2 crosses 10 after 3 passes, 100 after 1.
        input
            .copy_(
                &Tensor::from_f32(&[2.0, 100.0], &[2, 1], test_device()).unwrap(),
                false,
            )
            .unwrap();
        graph.replay().unwrap();
        assert_eq!(read(&out), vec![16.0, 200.0]);
    }
}
