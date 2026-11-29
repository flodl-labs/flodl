//! Single-host fallback path: no coordinator, no worker threads, no
//! parameter averaging.
//!
//! Used when fewer than 2 CUDA devices are visible. The training loop
//! runs synchronously on the main thread and the same per-epoch metrics
//! / checkpoint / eval callbacks fire as multi-GPU runs, so the
//! [`DdpHandle`] surface is identical for single- and multi-GPU
//! invocations.
//!
//! [`DdpHandle`]: super::DdpHandle

use std::sync::Arc;

use crate::autograd::Variable;
use crate::data::BatchDataSet;
use crate::distributed::ddp_run::worker::GpuWorker;
use crate::distributed::ddp_run::{
    self, ApplyPolicy, CheckpointFn, EpochFn, EvalFn, EvalResultFn, MetricsFn, TrainedState,
    Worker, WorkerConfig, pick_space,
};
use crate::graph::GraphExt;
use crate::nn::{Module, Optimizer, Parameter};
use crate::tensor::{Device, Result, Tensor};

use super::DdpHandle;

/// The saved dashboard is fed by the cluster's record plane, which a
/// single device never starts. Say so, rather than let a run that asked
/// for an archive end without one and without a word.
pub(super) fn warn_dashboard_unwritten(config: &ddp_run::DdpRunConfig) {
    if let Some(path) = &config.dashboard_html {
        eprintln!(
            "  ddp: save_dashboard({path}) is not written on a single device: the \
             trainer's dashboard needs a cluster. Drive a `Monitor` from \
             `metrics_fn` for a solo archive."
        );
    }
}

/// Where a single device picks a saved run up: `(epoch, partial)`.
///
/// A bundle written at an epoch boundary carries no coverage block and its
/// `epoch` counts the epochs done. A cluster's bundle instead names the
/// epoch it was in and lists what that epoch still owed: nothing owed means
/// the epoch is done, anything owed means it restarts whole (`partial`),
/// since this path has no way to train a remainder.
fn solo_resume_epoch(meta: &crate::distributed::CheckpointMeta) -> (usize, bool) {
    let Some(coverage) = meta.coverage.as_ref() else {
        return (meta.epoch, false);
    };
    let unfinished = coverage
        .per_epoch
        .iter()
        .filter(|e| !e.uncovered_ranges.is_empty())
        .map(|e| e.epoch)
        .min();
    match unfinished {
        Some(epoch) => (epoch, true),
        None => {
            let last = coverage.per_epoch.iter().map(|e| e.epoch).max();
            (last.map_or(meta.epoch, |e| e + 1), false)
        }
    }
}

/// What a single device takes from the bundle it resumes.
pub(crate) struct SoloResume {
    /// First epoch to train.
    pub(crate) start_epoch: usize,
    /// Batches the saved run had trained, the scheduler's clock.
    pub(crate) global_step: usize,
}

/// Read the bundle a single-device run resumes from, and say where it
/// picks up. The meta carries where the saved run stood; the model and the
/// optimizer state are the factories' to load, as on a cluster. An
/// unreadable meta is an error, not a fresh start: the caller asked to
/// continue something.
pub(crate) fn solo_resume(
    resume_from: Option<&str>,
    num_epochs: usize,
) -> Result<Option<SoloResume>> {
    let Some(stem) = resume_from else {
        return Ok(None);
    };
    let meta = crate::distributed::CheckpointMeta::read_from_file(
        &crate::distributed::CheckpointBundle::meta_path(stem),
    )?;
    let (start_epoch, partial) = solo_resume_epoch(&meta);
    eprintln!(
        "  ddp: resuming from {stem} at epoch {start_epoch} of {num_epochs}, step {}",
        meta.global_step,
    );
    if partial {
        eprintln!(
            "  ddp: that checkpoint was taken inside epoch {start_epoch}; a single \
             device restarts it from its beginning",
        );
    }
    Ok(Some(SoloResume {
        start_epoch,
        global_step: meta.global_step,
    }))
}

/// Say where a relative bundle stem lands, as the cluster path does.
pub(crate) fn announce_solo_stem(save_path: Option<&str>) {
    if let Some(stem) = save_path {
        let p = std::path::Path::new(stem);
        let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        eprintln!(
            "  ddp: checkpoint bundle stem resolves to {}",
            abs.display()
        );
    }
}

/// One single-device bundle: model and optimizer state from the worker,
/// then the meta, last, as the commit marker a resume reads.
pub(crate) fn write_solo_checkpoint<M: Module>(
    worker: &GpuWorker<M>,
    stem: &str,
    epochs_done: usize,
    reason: crate::distributed::SaveReason,
) -> Result<()> {
    worker.write_solo_bundle(stem)?;
    crate::distributed::CheckpointMeta::new(epochs_done, worker.trained_steps(), 0, 1, reason)
        .write_to_file(&crate::distributed::CheckpointBundle::meta_path(stem))
}

/// The error a run returns when it trained to the end and could not
/// persist what `save_path` asked for.
pub(crate) fn final_bundle_lost(e: crate::tensor::TensorError) -> crate::tensor::TensorError {
    crate::tensor::TensorError::new(&format!(
        "ddp: the run completed but its final checkpoint was not written: {e}"
    ))
}

/// The device a run with no cluster trains on, or `None` when two or
/// more GPUs are usable and none is pinned (the caller's multi-GPU case).
///
/// A pinned device is probed and returned, or refused: a device the
/// caller named is never replaced by another. Unpinned, the order is the
/// first usable GPU, then the Apple GPU, then the CPU.
pub(super) fn single_device(pinned: Option<Device>) -> Result<Option<Device>> {
    if let Some(device) = pinned {
        crate::tensor::probe_device(device).map_err(|e| {
            crate::tensor::TensorError::new(&format!(
                "the run is pinned to device `{device}`, which cannot run: {e}"
            ))
        })?;
        return Ok(Some(device));
    }
    let gpus = crate::tensor::usable_gpu_devices();
    Ok(pick_single_device(&gpus, || {
        crate::tensor::probe_device(Device::MPS).is_ok()
    }))
}

/// [`single_device`]'s unpinned choice, on what the probes found.
fn pick_single_device(gpus: &[Device], mps_runs: impl FnOnce() -> bool) -> Option<Device> {
    // Two or more GPUs is the caller's multi-GPU case. Below that it is
    // the choice a hand-written loop gets from `default_device`.
    (gpus.len() < 2).then(|| crate::tensor::choose_device(gpus, mps_runs))
}

impl DdpHandle {
    /// Single-GPU fallback: run training on the main thread.
    ///
    /// No coordinator, no worker threads, no parameter averaging.
    /// Same training loop as multi-GPU workers. Synchronous: returns the
    /// `DdpHandle` only after all epochs complete, with the per-epoch
    /// `EpochMetrics` already queued for [`DdpHandle::next_metrics`] and
    /// the optional `metrics_fn` already fired for each epoch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_single<F, M, G, O, T>(
        model_factory: &F,
        optim_factory: &G,
        train_fn: &T,
        dataset: Arc<dyn BatchDataSet>,
        batch_size: usize,
        num_epochs: usize,
        device: Device,
        checkpoint_fn: Option<CheckpointFn<M>>,
        checkpoint_every: Option<usize>,
        epoch_fn: Option<EpochFn<M>>,
        metrics_fn: Option<MetricsFn>,
        max_grad_norm: Option<f64>,
        precision: crate::nn::Precision,
        precision_fallback: bool,
        vram_pool: bool,
        vram_max_usage: f64,
        ram_max_usage: f64,
        gpu_ram_share: Option<f64>,
        sample_cache: bool,
        disk_stage_gb: u64,
        disk_stage_dir: Option<std::path::PathBuf>,
        augment: usize,
        epoch_splits: usize,
        transform: Option<crate::data::TransformFn>,
        scheduler: Option<Arc<dyn crate::nn::Scheduler>>,
        eval_fn: Option<EvalFn<M>>,
        eval_dataset: Option<Arc<dyn BatchDataSet>>,
        eval_every_epochs: Option<usize>,
        eval_result_fn: Option<EvalResultFn>,
        save_path: Option<String>,
        resume_from: Option<String>,
    ) -> Result<Self>
    where
        F: Fn(Device) -> Result<M>,
        M: Module + 'static,
        G: Fn(&[Parameter]) -> O,
        O: Optimizer + 'static,
        T: Fn(&M, &[Tensor]) -> Result<Variable>,
    {
        crate::verbose!("  ddp: single device ({device:?}) | no coordination");

        let resume = solo_resume(resume_from.as_deref(), num_epochs)?;
        let start_epoch = resume.as_ref().map_or(0, |r| r.start_epoch);
        announce_solo_stem(save_path.as_deref());

        let total_samples = pick_space(dataset.len(), augment);
        let tmp_model = model_factory(device)?;
        let initial_params: Vec<Tensor> = tmp_model
            .parameters()
            .iter()
            .map(|p| p.variable.data())
            .collect();
        crate::distributed::ddp_run::ensure_trainable_params(
            initial_params.len(),
            "ddp: single device",
        )?;
        let initial_buffers: Vec<Tensor> = tmp_model.buffers().iter().map(|b| b.get()).collect();
        let graph_ref = tmp_model.as_graph();
        let architecture_svg = graph_ref
            .and_then(|g| g.svg(None).ok())
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
        let graph_label = graph_ref.and_then(|g| g.label().map(|s| s.to_string()));
        let graph_hash = graph_ref.map(|g| g.structural_hash().to_string());
        drop(tmp_model);

        let training_meta = Some(serde_json::json!({
            "gpus": 1,
            "device": format!("{device:?}"),
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "total_samples": total_samples,
            "mode": "single-gpu fallback",
        }));

        let config = WorkerConfig {
            rank: 0,
            world_size: 1,
            device,
            initial_params,
            initial_buffers,
            total_samples,
            batch_size,
            augment: augment.max(1),
            epoch_splits: epoch_splits.max(1),
            transform,
            seed: ddp_run::resolve_shuffle_seed(resume_from.as_deref())?,
            max_grad_norm,
            precision,
            precision_fallback,
            vram_pool,
            vram_max_usage,
            ram_max_usage,
            gpu_ram_share,
            sample_cache,
            disk_stage_gb,
            disk_stage_dir,
            // Single-GPU fallback never goes through the cpu-async load_averaged
            // path, so EASGD alpha is irrelevant here. None keeps the
            // current-behavior copy_ path in case the code path changes.
            easgd_alpha: None,
            // Single-GPU fallback does no averaging; gamma is irrelevant. 1.0
            // (plain work-weighting) is the neutral default.
            gamma: 1.0,
            // No averaging plane at all — no wire, no bf16 staging.
            bf16_wire: false,
            timeline: None,
            policy: ApplyPolicy::Sync, // single-GPU fallback: no divergence measurement
            // The worker's own `save_path` serves a coordinator's
            // save-and-shutdown order. This path has no coordinator and
            // writes its bundles from the loop below.
            save_path: None,
            // Inert on this thread-based GpuWorker path (no TCP inbound loop).
            coord_liveness_timeout_secs:
                crate::distributed::ddp_run::DEFAULT_COORD_LIVENESS_TIMEOUT_SECS,
            // Thread-based path: no control handshake reads it, and a
            // single process has nothing to disagree with itself about.
            model_sig: [0u8; 32],
            // No consumer on the thread-based path: there is no
            // dashboard sink to ship timings to, and the factory-built
            // model never leaves the worker. Solo profiling is the
            // public Graph API (enable_profiling + profile_stats).
            profile_graph: false,
        };

        // Keep the worker channels: `run_epoch_plan` calls `worker.report_epoch`
        // which sends a `MetricsMsg` on metrics_tx. Draining metrics_rx per
        // epoch lets us aggregate into `EpochMetrics`, fire `metrics_fn`, and
        // push to the handle's metrics queue — same surface as multi-GPU.
        let (worker_endpoints, worker_channels) = GpuWorker::<M>::channels();
        let (timing_tx, metrics_tx, param_tx, final_param_tx, control_rx) = worker_endpoints;

        let mut worker = GpuWorker::new(
            &config,
            model_factory,
            optim_factory,
            dataset,
            None, // no NCCL for single-GPU
            checkpoint_fn.clone(),
            eval_fn.clone(),
            eval_dataset.clone(),
            timing_tx,
            metrics_tx,
            param_tx,
            final_param_tx,
            control_rx,
            None, // single-GPU: no averaging, so no outer optimizer
        )?;

        // Attach per-batch LR scheduler.
        if let Some(sched) = scheduler {
            worker.set_scheduler(sched);
        }
        if let Some(r) = resume.as_ref() {
            worker.set_trained_steps(r.global_step);
        }

        // Runs `eval_fn` on the live model and hands the metric on.
        let run_eval = |worker: &GpuWorker<M>, epochs_done: usize| {
            let (Some(efn), Some(ds)) = (&eval_fn, &eval_dataset) else {
                return;
            };
            worker.model().eval();
            let result = efn(worker.model(), ds.as_ref());
            worker.model().train();
            match result {
                Ok(metric) => {
                    if let Some(rf) = &eval_result_fn
                        && let Err(e) = rf(epochs_done, metric)
                    {
                        eprintln!(
                            "  ddp: eval_result_fn returned error (epoch {epochs_done}): {e}"
                        );
                    }
                }
                Err(e) => eprintln!("  ddp: eval_fn returned error (epoch {epochs_done}): {e}"),
            }
        };
        let mut last_eval_at: Option<usize> = None;

        // Epoch-metrics channel for the returned DdpHandle, mirroring multi-GPU.
        let (epoch_metrics_tx, epoch_metrics_rx) =
            std::sync::mpsc::channel::<ddp_run::EpochMetrics>();
        let device_index: u8 = match device {
            Device::CUDA(idx) => idx,
            _ => 0,
        };
        let device_indices = vec![device_index];

        // Train directly on this thread (no coordinator, local epoch management)
        for epoch in start_epoch..num_epochs {
            // Set current_epoch before epoch_fn so
            // worker.current_epoch() is correct inside the callback.
            worker.current_epoch = epoch;
            if let Some(ref f) = epoch_fn {
                f(epoch, &mut worker);
            }
            let plan = ddp_run::EpochPlan {
                epoch,
                partition_offset: 0,
                partition_size: total_samples,
            };
            worker.run_epoch_plan(&plan, train_fn)?;

            // Drain MetricsMsg(s) emitted by report_epoch this iteration.
            // Single-GPU is non-progressive, so exactly one msg per epoch
            // (or zero if num_batches == 0; report_epoch always sends).
            let mut msgs: Vec<ddp_run::MetricsMsg> = Vec::new();
            while let Ok(m) = worker_channels.metrics_rx.try_recv() {
                msgs.push(m);
            }
            if !msgs.is_empty() {
                // Single-GPU fast path: only one rank, so the cadence-share
                // is trivially [1.0]. No balancer involved.
                let bc_share = vec![1.0_f64];
                let metrics =
                    ddp_run::aggregate_epoch_metrics(epoch, &msgs, &device_indices, &bc_share);
                if let Some(f) = &metrics_fn
                    && let Err(e) = f(&metrics)
                {
                    eprintln!("  ddp: metrics_fn returned error (epoch {epoch}): {e}");
                }
                let _ = epoch_metrics_tx.send(metrics);
            }

            // Single-GPU checkpoint: version = epoch number (monotonic)
            if let (Some(every), Some(f)) = (checkpoint_every, &checkpoint_fn)
                && every > 0
                && (epoch + 1) % every == 0
                && let Err(e) = f((epoch + 1) as u64, worker.model())
            {
                eprintln!("  ddp: checkpoint failed (epoch {}): {e}", epoch + 1);
            }

            // Periodic bundle, on the same cadence. Each one supersedes
            // the last, and the end of the run writes its own, so a failure
            // here is reported and training goes on.
            if let (Some(every), Some(stem)) = (checkpoint_every, save_path.as_deref())
                && every > 0
                && (epoch + 1) % every == 0
                && epoch + 1 < num_epochs
                && let Err(e) = write_solo_checkpoint(
                    &worker,
                    stem,
                    epoch + 1,
                    crate::distributed::SaveReason::Checkpoint,
                )
            {
                eprintln!(
                    "  ddp: checkpoint bundle write failed (epoch {}): {e}",
                    epoch + 1
                );
            }

            // Single-GPU eval cadence: mirrors the cluster controller's
            // dispatch. Fire after epoch N at (N+1) % every == 0 so the
            // semantic matches "evaluate the model at end of this epoch".
            // The framework flips train/eval mode; user supplies the
            // batch iteration inside the closure.
            if let Some(every) = eval_every_epochs
                && every > 0
                && (epoch + 1) % every == 0
            {
                run_eval(&worker, epoch + 1);
                last_eval_at = Some(epoch + 1);
            }
        }
        // Final eval: the finished model is scored once, as on a cluster.
        // Skipped when the cadence already scored it after the last epoch.
        if num_epochs > 0 && last_eval_at != Some(num_epochs) {
            run_eval(&worker, num_epochs);
        }
        // Final bundle. A run that trained to the end but cannot persist
        // what `save_path` asked for has not delivered it.
        if let Some(stem) = save_path.as_deref() {
            write_solo_checkpoint(
                &worker,
                stem,
                num_epochs.max(start_epoch),
                crate::distributed::SaveReason::GracefulShutdown,
            )
            .map_err(final_bundle_lost)?;
        }
        // Drop the sender so next_metrics() returns None after the queue drains.
        drop(epoch_metrics_tx);

        // Capture final state before dropping the worker
        let snap = worker.snapshot_params();
        let final_state = TrainedState {
            params: snap
                .params
                .iter()
                .map(|t| t.to_device(Device::CPU))
                .collect::<Result<Vec<_>>>()?,
            buffers: snap
                .buffers
                .iter()
                .map(|t| t.to_device(Device::CPU))
                .collect::<Result<Vec<_>>>()?,
        };

        Ok(DdpHandle {
            devices: vec![device],
            final_state: Some(final_state),
            metrics_rx: Some(epoch_metrics_rx),
            launcher_driver: None,
            launcher_abort: None,
            architecture_svg,
            graph_label,
            graph_hash,
            training_meta,
        })
    }

    /// Single-device cooperative entry: build a bare [`GpuWorker`] and wrap it
    /// in a [`Worker`] the user drives. This is `run_single`'s worker
    /// construction **minus** the `for epoch` loop and its per-epoch metrics /
    /// checkpoint / eval cadence — in the cooperative tier the user owns the
    /// loop, so those side tasks are the user's to fire (there is no controller
    /// on a single device to elect a rank for them). `checkpoint_fn` / `eval_fn`
    /// / `eval_dataset` are still handed to the worker so a custom loop can
    /// reach them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_single_worker<F, M, G, O>(
        model_factory: &F,
        optim_factory: &G,
        dataset: Arc<dyn BatchDataSet>,
        batch_size: usize,
        num_epochs: usize,
        device: Device,
        checkpoint_fn: Option<CheckpointFn<M>>,
        max_grad_norm: Option<f64>,
        precision: crate::nn::Precision,
        precision_fallback: bool,
        vram_pool: bool,
        vram_max_usage: f64,
        ram_max_usage: f64,
        gpu_ram_share: Option<f64>,
        sample_cache: bool,
        disk_stage_gb: u64,
        disk_stage_dir: Option<std::path::PathBuf>,
        augment: usize,
        epoch_splits: usize,
        transform: Option<crate::data::TransformFn>,
        scheduler: Option<Arc<dyn crate::nn::Scheduler>>,
        eval_fn: Option<EvalFn<M>>,
        eval_dataset: Option<Arc<dyn BatchDataSet>>,
        checkpoint_every: Option<usize>,
        save_path: Option<String>,
        resume_from: Option<String>,
    ) -> Result<Worker<M>>
    where
        F: Fn(Device) -> Result<M>,
        M: Module + 'static,
        G: Fn(&[Parameter]) -> O,
        O: Optimizer + 'static,
    {
        crate::verbose!("  ddp: single device ({device:?}) | cooperative | no coordination");

        let total_samples = pick_space(dataset.len(), augment);
        let tmp_model = model_factory(device)?;
        let initial_params: Vec<Tensor> = tmp_model
            .parameters()
            .iter()
            .map(|p| p.variable.data())
            .collect();
        crate::distributed::ddp_run::ensure_trainable_params(
            initial_params.len(),
            "ddp: single device",
        )?;
        let initial_buffers: Vec<Tensor> = tmp_model.buffers().iter().map(|b| b.get()).collect();
        drop(tmp_model);

        let config = WorkerConfig {
            rank: 0,
            world_size: 1,
            device,
            initial_params,
            initial_buffers,
            total_samples,
            batch_size,
            augment: augment.max(1),
            epoch_splits: epoch_splits.max(1),
            transform,
            seed: ddp_run::resolve_shuffle_seed(resume_from.as_deref())?,
            max_grad_norm,
            precision,
            precision_fallback,
            vram_pool,
            vram_max_usage,
            ram_max_usage,
            gpu_ram_share,
            sample_cache,
            disk_stage_gb,
            disk_stage_dir,
            easgd_alpha: None,
            gamma: 1.0,
            // No averaging plane at all — no wire, no bf16 staging.
            bf16_wire: false,
            timeline: None,
            policy: ApplyPolicy::Sync, // single device: no divergence measurement
            save_path: None,
            coord_liveness_timeout_secs:
                crate::distributed::ddp_run::DEFAULT_COORD_LIVENESS_TIMEOUT_SECS,
            // Thread-based path: no control handshake reads it, and a
            // single process has nothing to disagree with itself about.
            model_sig: [0u8; 32],
            // No consumer on the thread-based path: there is no
            // dashboard sink to ship timings to, and the factory-built
            // model never leaves the worker. Solo profiling is the
            // public Graph API (enable_profiling + profile_stats).
            profile_graph: false,
        };

        // The worker holds the sender ends. The cooperative Worker keeps the
        // epoch-report receiver, which it turns into `poll_metrics` entries;
        // the other receivers drop here, so the per-batch timing sends fail
        // silently instead of queueing with no one to read them.
        let (worker_endpoints, worker_channels) = GpuWorker::<M>::channels();
        let reports = worker_channels.metrics_rx;
        let (timing_tx, metrics_tx, param_tx, final_param_tx, control_rx) = worker_endpoints;

        let mut worker = GpuWorker::new(
            &config,
            model_factory,
            optim_factory,
            dataset,
            None, // no NCCL for single device
            checkpoint_fn,
            eval_fn,
            eval_dataset,
            timing_tx,
            metrics_tx,
            param_tx,
            final_param_tx,
            control_rx,
            None, // single device: no averaging, no outer optimizer
        )?;

        if let Some(sched) = scheduler {
            worker.set_scheduler(sched);
        }
        // Bundles and resume work as on the managed single-device path: the
        // user owns the loop, the worker still owns what `save_path` and
        // `resume_from` promise.
        let resume = solo_resume(resume_from.as_deref(), num_epochs)?;
        if let Some(r) = resume.as_ref() {
            worker.set_trained_steps(r.global_step);
        }
        announce_solo_stem(save_path.as_deref());

        Ok(Worker::single(
            worker,
            reports,
            num_epochs,
            total_samples,
            resume.map_or(0, |r| r.start_epoch),
            save_path,
            checkpoint_every,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::solo_resume_epoch;
    use super::{Device, pick_single_device};

    #[test]
    fn an_unpinned_run_takes_a_gpu_then_the_apple_gpu_then_the_cpu() {
        let (a, b) = (Device::CUDA(0), Device::CUDA(1));
        // One GPU wins without the Apple GPU being asked about.
        assert_eq!(
            pick_single_device(&[b], || panic!("not consulted")),
            Some(b)
        );
        assert_eq!(pick_single_device(&[], || true), Some(Device::MPS));
        assert_eq!(pick_single_device(&[], || false), Some(Device::CPU));
        // Two or more is the caller's multi-GPU case, not a single device.
        assert_eq!(pick_single_device(&[a, b], || true), None);
    }

    #[test]
    fn a_pinned_device_is_used_or_refused_never_replaced() {
        assert_eq!(
            super::single_device(Some(Device::CPU)).unwrap(),
            Some(Device::CPU)
        );
        if !crate::tensor::mps_available() {
            let err = super::single_device(Some(Device::MPS)).unwrap_err();
            assert!(err.to_string().contains("pinned to device `mps`"), "{err}");
        }
    }
    use crate::distributed::{CheckpointMeta, CoverageBlock, EpochCoverage, SaveReason};

    /// `(epoch, uncovered ranges)` per pool in flight.
    type Pools = Vec<(usize, Vec<(usize, usize)>)>;

    fn meta(epoch: usize, per_epoch: Option<Pools>) -> CheckpointMeta {
        let meta = CheckpointMeta::new(epoch, 0, 0, 2, SaveReason::Checkpoint);
        match per_epoch {
            None => meta,
            Some(list) => meta.with_coverage(CoverageBlock {
                seed: 42,
                epoch_splits: 1,
                batch_size: 4,
                per_epoch: list
                    .into_iter()
                    .map(|(epoch, uncovered_ranges)| EpochCoverage {
                        epoch,
                        total_samples: 64,
                        uncovered_ranges,
                    })
                    .collect(),
            }),
        }
    }

    #[test]
    fn a_single_device_resumes_after_what_the_bundle_covered() {
        // A boundary save: `epoch` counts the epochs done.
        assert_eq!(solo_resume_epoch(&meta(3, None)), (3, false));
        // A cluster's bundle with its epoch fully covered: that epoch is done.
        assert_eq!(
            solo_resume_epoch(&meta(4, Some(vec![(4, vec![])]))),
            (5, false)
        );
        // Something still owed: the epoch restarts whole.
        assert_eq!(
            solo_resume_epoch(&meta(4, Some(vec![(4, vec![(32, 16)])]))),
            (4, true)
        );
        // Two pools in flight: the earliest unfinished one decides.
        assert_eq!(
            solo_resume_epoch(&meta(5, Some(vec![(4, vec![(0, 8)]), (5, vec![(0, 64)])]))),
            (4, true)
        );
        assert_eq!(
            solo_resume_epoch(&meta(5, Some(vec![(4, vec![]), (5, vec![(0, 64)])]))),
            (5, true)
        );
    }
}
