//! Cooperative-tier [`Worker`] unit tests (single-device / CPU).
//!
//! The cluster variant needs the live rig (bridges + coordinator over TCP) and
//! is validated by the 2-GPU equivalence test; here we lock the single-device
//! orchestration and — most importantly — that driving the cooperative loop
//! produces the same trained params as the managed `run_epoch_plan` (the "one
//! code path" claim, at the `Worker` level).

use super::*;

use std::sync::Arc;

use crate::data::BatchDataSet;

/// Deterministic dataset: `get_batch` is a pure function of the indices, so two
/// workers fed the same (seeded) partition see byte-identical data. Enables the
/// managed-vs-cooperative bit-identity comparison.
struct DeterministicDataset {
    n: usize,
}
impl BatchDataSet for DeterministicDataset {
    fn len(&self) -> usize {
        self.n
    }
    fn get_batch(&self, indices: &[usize]) -> Result<Vec<Tensor>> {
        let n = indices.len() as i64;
        let opts = TensorOptions {
            dtype: DType::Float32,
            device: Device::CPU,
        };
        // Scalar derived deterministically from the indices; uniform rows are
        // fine — only determinism across the two workers matters.
        let s: usize = indices.iter().copied().sum();
        let v = (s % 17) as f32 * 0.05 + 0.1;
        Ok(vec![
            Tensor::full(&[n, 4], v as f64, opts)?,
            Tensor::full(&[n, 2], (v * 0.5 + 0.2) as f64, opts)?,
        ])
    }
}

/// Build a single-device `GpuWorker<Linear>` over the deterministic dataset.
/// Mirrors `make_test_worker_with` but with reproducible data + a caller-chosen
/// dataset size (`total` must be a multiple of the batch size, 4).
fn make_det_worker(total: usize) -> (GpuWorker<Linear>, WorkerChannels) {
    make_det_worker_with(total, crate::nn::Precision::F32)
}

/// [`make_det_worker`] at a chosen training precision.
fn make_det_worker_with(
    total: usize,
    precision: crate::nn::Precision,
) -> (GpuWorker<Linear>, WorkerChannels) {
    make_det_worker_on(total, precision, test_device())
}

/// [`make_det_worker_with`] on a chosen device.
fn make_det_worker_on(
    total: usize,
    precision: crate::nn::Precision,
    dev: Device,
) -> (GpuWorker<Linear>, WorkerChannels) {
    let tmp = Linear::on_device(4, 2, dev).unwrap();
    let initial_params: Vec<Tensor> = tmp.parameters().iter().map(|p| p.variable.data()).collect();
    let initial_buffers: Vec<Tensor> = tmp.buffers().iter().map(|b| b.get()).collect();
    drop(tmp);

    let config = WorkerConfig {
        rank: 0,
        world_size: 1,
        device: dev,
        initial_params,
        initial_buffers,
        total_samples: total,
        augment: 1,
        transform: None,
        vram_max_usage: 0.90,
        ram_max_usage: 0.50,
        gpu_ram_share: None,
        sample_cache: true,
        disk_stage_gb: 0,
        disk_stage_dir: None,
        batch_size: 4,
        seed: 42,
        epoch_splits: 1,
        max_grad_norm: None,
        precision,
        precision_fallback: false,
        vram_pool: false,
        easgd_alpha: None,
        gamma: 1.0,
        bf16_wire: false,
        timeline: None,
        policy: ApplyPolicy::Sync,
        save_path: None,
        model_sig: [0u8; 32],
        profile_graph: false,
        coord_liveness_timeout_secs:
            crate::distributed::ddp_run::DEFAULT_COORD_LIVENESS_TIMEOUT_SECS,
    };

    let ((timing_tx, metrics_tx, param_tx, final_param_tx, control_rx), channels) =
        GpuWorker::<Linear>::channels();
    let dataset: Arc<dyn BatchDataSet> = Arc::new(DeterministicDataset { n: total });

    let worker = GpuWorker::new(
        &config,
        |d| Linear::on_device(4, 2, d),
        |params| crate::nn::SGD::new(params, 0.01, 0.0),
        dataset,
        None, // no NCCL
        None, // no checkpoint
        None, // no eval_fn
        None, // no eval_dataset
        timing_tx,
        metrics_tx,
        param_tx,
        final_param_tx,
        control_rx,
        None, // no outer optimizer
    )
    .unwrap();

    (worker, channels)
}

/// Copy `src`'s params + buffers into `dst` so the two workers start identical.
fn sync_params(dst: &mut GpuWorker<Linear>, src: &mut GpuWorker<Linear>) {
    let snap = src.snapshot_params();
    dst.load_averaged(&AveragedParams {
        params: snap.params,
        buffers: snap.buffers,
        version: 0,
        realized: true,
    })
    .unwrap();
    if let Device::CUDA(idx) = test_device() {
        crate::tensor::gpu_synchronize(idx);
    }
}

#[test]
fn single_host_worker_trains_and_finishes() {
    let total = 16; // 4 batches/epoch at batch_size 4
    let epochs = 2;
    let (w, ch) = make_det_worker(total);
    let mut coop = Worker::single(w, ch.metrics_rx, epochs, total, 0, None, None);

    let mut steps = 0usize;
    while let Some(_plan) = coop.next_plan().unwrap() {
        while let Some(batch) = coop.next_batch().unwrap() {
            let loss = mse_train(coop.model(), &batch).unwrap();
            loss.backward().unwrap();
            let outcome = coop.step(&loss).unwrap();
            assert!(!outcome.shutdown, "no shutdown expected on single device");
            steps += 1;
        }
    }
    assert_eq!(steps, epochs * (total / 4), "one step per batch per epoch");

    let state = coop.finish().unwrap();
    assert_eq!(state.params.len(), 2, "Linear: weight + bias");
    assert_eq!(state.buffers.len(), 0, "Linear has no buffers");
}

#[test]
fn worker_next_plan_stops_after_num_epochs() {
    let (w, ch) = make_det_worker(16);
    let mut coop = Worker::single(w, ch.metrics_rx, 3, 16, 0, None, None);
    assert!(coop.next_plan().unwrap().is_some());
    assert!(coop.next_plan().unwrap().is_some());
    assert!(coop.next_plan().unwrap().is_some());
    assert!(coop.next_plan().unwrap().is_none(), "None after num_epochs");
    assert!(coop.next_plan().unwrap().is_none(), "stays None");
}

#[test]
fn worker_step_without_batch_errs() {
    let (w, ch) = make_det_worker(16);
    let mut coop = Worker::single(w, ch.metrics_rx, 1, 16, 0, None, None);
    // A dummy loss Variable; step should reject before touching it because no
    // batch is in flight.
    let opts = test_opts();
    let loss = Variable::new(Tensor::full(&[1], 1.0, opts).unwrap(), true);
    assert!(
        coop.step(&loss).is_err(),
        "step with no batch in flight must error"
    );
}

#[test]
fn worker_sync_now_drains_reduce_in_step() {
    // A coordinator SyncNow queued on the control channel must be drained by
    // step() (via after_step -> handle_control), driving the sync path. With no
    // NCCL comm the collective is a no-op, but the SyncNow arm still emits a
    // SyncAck on the timing channel — the observable proof the reduce path ran
    // inside step(), not decided by the Worker.
    let total = 16;
    let (w, ch) = make_det_worker(total);
    let mut coop = Worker::single(w, ch.metrics_rx, 1, total, 0, None, None);

    // Advance into the epoch and run one batch's forward/backward.
    assert!(coop.next_plan().unwrap().is_some());
    let batch = coop.next_batch().unwrap().expect("first batch");
    let loss = mse_train(coop.model(), &batch).unwrap();
    loss.backward().unwrap();

    // Queue the coordinator's SyncNow, then step.
    ch.control_tx.send(ControlMsg::SyncNow).unwrap();
    coop.step(&loss).unwrap();

    // Drain timing messages; a SyncAck must be present.
    let mut saw_sync_ack = false;
    while let Ok(msg) = ch.timing_rx.try_recv() {
        if matches!(msg, TimingMsg::SyncAck { .. }) {
            saw_sync_ack = true;
        }
    }
    assert!(
        saw_sync_ack,
        "step() must drain the SyncNow and emit a SyncAck (reduce path ran)"
    );
}

#[test]
fn the_trainer_step_runs_the_forward_at_the_configured_precision() {
    // The managed step wraps the user's forward in autocast for the
    // configured precision and leaves it off again for backward and the
    // optimizer step. An f32 worker never turns it on.
    let dev = test_device();
    let device_type = dev.to_ffi().0;
    let opts = crate::tensor::test_opts();
    let batch = vec![
        Tensor::full(&[4, 4], 0.5, opts).unwrap(),
        Tensor::full(&[4, 2], 0.25, opts).unwrap(),
    ];

    for (precision, expect) in [
        (crate::nn::Precision::Bf16Mixed, true),
        (crate::nn::Precision::F16Mixed, true),
        (crate::nn::Precision::F32, false),
    ] {
        let (mut w, _c) = make_det_worker_with(16, precision);
        let seen = std::cell::Cell::new(None);
        let (loss, _ms) = w
            .train_step(&batch, &|m: &Linear, b: &[Tensor]| {
                seen.set(Some(crate::nn::is_autocast_enabled_for(device_type)));
                mse_train(m, b)
            })
            .unwrap();
        assert_eq!(
            seen.get(),
            Some(expect),
            "{precision}: autocast inside the forward"
        );
        assert!(
            !crate::nn::is_autocast_enabled_for(device_type),
            "{precision}: autocast must not outlive the forward"
        );
        assert!(loss.is_finite(), "{precision}: loss {loss}");
    }
}

// `f16-mixed` trains through a loss scaler. A clean step moves the
// weights by what the true gradients say, and a step whose gradients are
// not finite is skipped: weights untouched, scale halved, step counted.
#[test]
fn an_f16_worker_scales_the_loss_and_skips_a_step_with_bad_gradients() {
    let opts = crate::tensor::test_opts();
    let batch = vec![
        Tensor::full(&[4, 4], 0.5, opts).unwrap(),
        Tensor::full(&[4, 2], 0.25, opts).unwrap(),
    ];
    let weights = |w: &GpuWorker<Linear>| -> Vec<f32> {
        w.model()
            .parameters()
            .iter()
            .flat_map(|p| p.variable.data().to_f32_vec().unwrap())
            .collect()
    };

    assert_eq!(
        make_det_worker_with(16, crate::nn::Precision::F32)
            .0
            .grad_scale(),
        None,
        "f32 needs no scaler"
    );
    let (mut w, _c) = make_det_worker_with(16, crate::nn::Precision::F16Mixed);
    assert_eq!(w.grad_scale(), Some(65536.0));

    // A clean step: the same update an f32 worker makes from the same
    // start, to within what an f16 forward costs.
    //
    // The start is fixed, not drawn. At the initial scale of 65536 the
    // f16 bias gradient is 65536 * (y - t), which passes f16's largest
    // value (65504) once an output sits about 1 away from its target. A
    // default init reaches that for some draws, and the scaler then skips
    // this step, correctly. Here y - t = -0.05.
    let (mut reference, _rc) = make_det_worker_with(16, crate::nn::Precision::F32);
    let start = reference.snapshot_params();
    let fixed = [0.1, 0.0]; // weight, bias
    reference
        .load_averaged(&AveragedParams {
            params: start
                .params
                .iter()
                .zip(fixed)
                .map(|(p, v)| Tensor::full_like(p, v).unwrap())
                .collect(),
            buffers: start.buffers,
            version: 0,
            realized: true,
        })
        .unwrap();
    sync_params(&mut w, &mut reference);
    let before = weights(&w);
    w.train_step(&batch, &mse_train).unwrap();
    reference.train_step(&batch, &mse_train).unwrap();
    let (after, want) = (weights(&w), weights(&reference));
    assert_ne!(before, after, "the step must move the weights");
    for (got, want) in after.iter().zip(&want) {
        assert!(
            (got - want).abs() < 1e-3,
            "an unscaled update: got {got}, f32 reference {want}"
        );
    }
    assert_eq!(w.grad_scale(), Some(65536.0));
    assert_eq!(w.local_step(), 1);

    // Gradients that overflow: the step is skipped and the scale backs off.
    let before = weights(&w);
    let (loss, _ms) = w
        .train_step(&batch, &|m: &Linear, b: &[Tensor]| {
            mse_train(m, b)?.mul_scalar(f64::INFINITY)
        })
        .unwrap();
    assert!(!loss.is_finite());
    assert_eq!(
        weights(&w),
        before,
        "a skipped step leaves the weights alone"
    );
    assert_eq!(w.grad_scale(), Some(32768.0));
    assert_eq!(w.local_step(), 2, "the batch still counts");

    // And training goes on.
    w.train_step(&batch, &mse_train).unwrap();
    assert_ne!(weights(&w), before);
    assert!(weights(&w).iter().all(|v| v.is_finite()));
}

// The trainer picks the Apple GPU for a single-device run, so the worker
// has to train there end to end: batches uploaded, steps taken at each
// precision (f16 through the loss scaler), final state back on the host.
#[test]
fn test_mps_worker_trains_at_every_precision() {
    let Some(dev) = crate::tensor::test_mps_device() else {
        return;
    };
    let (total, epochs) = (16, 2);
    for precision in crate::nn::Precision::ALL {
        let (mut w, _ch) = make_det_worker_on(total, *precision, dev);
        let before = w.snapshot_params();
        for epoch in 0..epochs {
            let plan = EpochPlan {
                epoch,
                partition_offset: 0,
                partition_size: total,
            };
            w.run_epoch_plan(&plan, &mse_train).unwrap();
        }
        assert_eq!(w.local_step(), epochs * total / 4, "{precision}");
        let after = w.snapshot_params();
        for (b, a) in before.params.iter().zip(&after.params) {
            assert_eq!(a.device(), Device::CPU, "{precision}: snapshot on the host");
            let (b, a) = (b.to_f32_vec().unwrap(), a.to_f32_vec().unwrap());
            assert!(a.iter().all(|v| v.is_finite()), "{precision}");
            assert_ne!(a, b, "{precision}: training must move the weights");
        }
    }
}

// The cooperative loop on the Apple GPU: the batch arrives on the device
// and the finished state comes back on the host.
#[test]
fn test_mps_cooperative_worker_trains_and_finishes() {
    let Some(dev) = crate::tensor::test_mps_device() else {
        return;
    };
    let (total, epochs) = (16, 2);
    let (w, ch) = make_det_worker_on(total, crate::nn::Precision::F32, dev);
    let mut coop = Worker::single(w, ch.metrics_rx, epochs, total, 0, None, None);
    let mut steps = 0;
    while let Some(_plan) = coop.next_plan().unwrap() {
        while let Some(batch) = coop.next_batch().unwrap() {
            assert_eq!(batch[0].device(), dev);
            let loss = mse_train(coop.model(), &batch).unwrap();
            loss.backward().unwrap();
            coop.step(&loss).unwrap();
            steps += 1;
        }
    }
    assert_eq!(steps, epochs * total / 4);
    let metrics = coop.poll_metrics();
    assert_eq!(metrics.len(), epochs);
    assert!(metrics.iter().all(|m| m.avg_loss.is_finite()));
    let state = coop.finish().unwrap();
    assert!(state.params.iter().all(|p| p.device() == Device::CPU));
}

#[test]
fn into_worker_refuses_a_reduced_precision() {
    // The cooperative tier runs the caller's forward, so a precision set
    // on the builder could only be ignored. It is refused, before any
    // device or dataset work, with the way to apply it by hand.
    use crate::distributed::Trainer;
    let dataset: Arc<dyn BatchDataSet> = Arc::new(DeterministicDataset { n: 16 });
    let result = Trainer::builder(
        |d| Linear::on_device(4, 2, d),
        |p| crate::nn::SGD::new(p, 0.01, 0.0),
        mse_train,
    )
    .dataset(dataset)
    .batch_size(4)
    .num_epochs(1)
    .precision(crate::nn::Precision::Bf16Mixed)
    .into_worker();
    let msg = match result {
        Ok(_) => panic!("into_worker accepted a reduced precision"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("bf16-mixed") && msg.contains("Precision::run"),
        "{msg}"
    );
}

#[test]
fn builder_into_worker_single_device_trains() {
    // End-to-end through the public entry: Trainer::builder(...).into_worker()
    // → DdpHandle::into_worker → run_single_worker → cooperative loop. Exercises
    // finalize_and_extract + the role dispatch's single-device fallback.
    //
    // Under cfg(test) auto-promote is gated off, so on a 2+-GPU rig
    // into_worker would hit the "in-process multi-GPU removed" error (the
    // cluster path needs process-per-rank, not unit-testable). Skip there; the
    // single-device path is device-agnostic and covered on CPU / single GPU.
    if crate::tensor::usable_gpu_devices().len() >= 2 {
        return;
    }
    use crate::distributed::Trainer;
    let total = 16;
    let dataset: Arc<dyn BatchDataSet> = Arc::new(DeterministicDataset { n: total });
    let mut w = Trainer::builder(
        |d| Linear::on_device(4, 2, d),
        |p| crate::nn::SGD::new(p, 0.01, 0.0),
        mse_train,
    )
    .dataset(dataset)
    .batch_size(4)
    .num_epochs(2)
    .into_worker()
    .unwrap();

    let mut steps = 0usize;
    while let Some(_plan) = w.next_plan().unwrap() {
        while let Some(batch) = w.next_batch().unwrap() {
            let loss = mse_train(w.model(), &batch).unwrap();
            loss.backward().unwrap();
            w.step(&loss).unwrap();
            steps += 1;
        }
    }
    assert_eq!(steps, 2 * (total / 4));
    let state = w.finish().unwrap();
    assert_eq!(state.params.len(), 2, "Linear: weight + bias");
}

#[test]
fn cooperative_worker_matches_managed_run_epoch_plan() {
    // The load-bearing test: driving the cooperative loop (next_plan /
    // next_batch / user fwd+bwd / step) produces the same trained params as the
    // managed run_epoch_plan, given identical init + identical (deterministic)
    // data. Locks the "one code path" claim at the Worker level.
    let total = 16;
    let epochs = 3;

    let (mut managed, cm) = make_det_worker(total);
    let (mut coop_w, cc) = make_det_worker(total);
    // Identical starting params.
    sync_params(&mut coop_w, &mut managed);

    // Managed: drive run_epoch_plan directly over synthesized whole-dataset
    // plans (the single-device managed shape).
    for epoch in 0..epochs {
        let plan = EpochPlan {
            epoch,
            partition_offset: 0,
            partition_size: total,
        };
        managed.run_epoch_plan(&plan, &mse_train).unwrap();
    }
    let managed_snap = managed.snapshot_params();

    // Cooperative: user owns the loop.
    let mut coop = Worker::single(coop_w, cc.metrics_rx, epochs, total, 0, None, None);
    assert!(coop.epoch_metrics().is_none(), "no epoch has closed yet");
    let mut coop_metrics = Vec::new();
    while let Some(plan) = coop.next_plan().unwrap() {
        while let Some(batch) = coop.next_batch().unwrap() {
            let loss = mse_train(coop.model(), &batch).unwrap();
            loss.backward().unwrap();
            coop.step(&loss).unwrap();
        }
        // The epoch's metrics are there as soon as its last batch is stepped.
        let polled = coop.poll_metrics();
        assert_eq!(polled.len(), 1, "one entry per epoch");
        assert_eq!(polled[0].epoch, plan.epoch);
        assert_eq!(coop.epoch_metrics().map(|m| m.epoch), Some(plan.epoch));
        coop_metrics.extend(polled);
    }
    assert!(coop.poll_metrics().is_empty(), "nothing is delivered twice");
    let coop_state = coop.finish().unwrap();

    // A single-device loop sees the epoch series the managed worker
    // reports: the same loss, over the same samples, in the cluster shape
    // with one rank.
    let managed_reports: Vec<_> = cm.metrics_rx.try_iter().collect();
    assert_eq!(managed_reports.len(), epochs);
    for (m, c) in managed_reports.iter().zip(&coop_metrics) {
        assert_eq!(m.epoch, c.epoch);
        assert!(c.avg_loss > 0.0 && (m.avg_loss - c.avg_loss).abs() < 1e-6);
        assert_eq!(c.per_rank_loss, vec![Some(c.avg_loss)]);
        assert_eq!(c.per_rank_samples, vec![total]);
        assert_eq!(c.per_rank_batch_share, vec![1.0]);
        assert!(c.epoch_ms > 0.0);
    }

    assert_eq!(managed_snap.params.len(), coop_state.params.len());
    for (i, (m, c)) in managed_snap
        .params
        .iter()
        .zip(&coop_state.params)
        .enumerate()
    {
        // Both on CPU (snapshot + finish land on CPU). Same init + same data +
        // same ops => bit-identical up to a tiny tolerance.
        let diff: f64 = m
            .sub(c)
            .unwrap()
            .abs()
            .unwrap()
            .sum()
            .unwrap()
            .item()
            .unwrap();
        assert!(
            diff < 1e-6,
            "param {i} diverged between managed and cooperative: L1 diff = {diff}"
        );
    }
}

// The cooperative single-device worker keeps what `save_path` and
// `resume_from` promise even though the caller owns the loop: periodic
// bundles on the epoch boundary, a final one at `finish`, and a resumed
// worker that hands out only the epochs left.
#[test]
fn single_device_worker_saves_a_bundle_and_resumes_from_it() {
    if crate::tensor::usable_gpu_devices().len() >= 2 {
        return; // auto-promote path; this pins the in-process fallback
    }
    use crate::distributed::{CheckpointBundle, CheckpointMeta, SaveReason, Trainer};
    let dir = std::env::temp_dir().join(format!("flodl_coop_solo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let stem = dir.join("ck").to_str().unwrap().to_string();
    let meta = || CheckpointMeta::read_from_file(&CheckpointBundle::meta_path(&stem)).unwrap();

    // 16 samples at batch 4: 4 steps an epoch.
    let worker = |epochs: usize, resume: bool| {
        let dataset: Arc<dyn BatchDataSet> = Arc::new(DeterministicDataset { n: 16 });
        let mut b = Trainer::builder(
            |d| Linear::on_device(4, 2, d),
            |p| crate::nn::SGD::new(p, 0.01, 0.0),
            mse_train,
        )
        .dataset(dataset)
        .batch_size(4)
        .num_epochs(epochs)
        .checkpoint_every(2)
        .save_path(stem.clone());
        if resume {
            b = b.resume_from(stem.clone());
        }
        b.into_worker().unwrap()
    };
    let train_epoch = |w: &mut crate::distributed::Worker<Linear>| {
        while let Some(batch) = w.next_batch().unwrap() {
            let loss = mse_train(w.model(), &batch).unwrap();
            loss.backward().unwrap();
            w.step(&loss).unwrap();
        }
    };

    // Three of four epochs, then the caller walks away mid-run.
    let mut w = worker(4, false);
    let mut seen = Vec::new();
    while let Some(plan) = w.next_plan().unwrap() {
        if plan.epoch == 2 {
            // Asking for epoch 2 closed epochs 0 and 1: the periodic bundle.
            let m = meta();
            assert_eq!((m.epoch, m.global_step), (2, 8));
            assert_eq!(m.save_reason, SaveReason::Checkpoint);
        }
        if plan.epoch == 3 {
            break; // planned, never trained
        }
        seen.push(plan.epoch);
        train_epoch(&mut w);
    }
    w.finish().unwrap();
    assert_eq!(seen, vec![0, 1, 2]);
    let m = meta();
    assert_eq!((m.epoch, m.global_step), (3, 12), "epoch 3 was not trained");
    assert_eq!(m.save_reason, SaveReason::GracefulShutdown);
    assert!(CheckpointBundle::model_path(&stem).exists());

    // The resumed worker hands out epoch 3 only.
    let mut w = worker(4, true);
    let mut seen = Vec::new();
    while let Some(plan) = w.next_plan().unwrap() {
        seen.push(plan.epoch);
        train_epoch(&mut w);
    }
    w.finish().unwrap();
    assert_eq!(seen, vec![3]);
    let m = meta();
    assert_eq!((m.epoch, m.global_step), (4, 16));

    // A final bundle that cannot be written fails `finish`.
    std::fs::write(dir.join("blocker"), b"x").unwrap();
    let bad = dir.join("blocker").join("ck").to_str().unwrap().to_string();
    let dataset: Arc<dyn BatchDataSet> = Arc::new(DeterministicDataset { n: 16 });
    let w = Trainer::builder(
        |d| Linear::on_device(4, 2, d),
        |p| crate::nn::SGD::new(p, 0.01, 0.0),
        mse_train,
    )
    .dataset(dataset)
    .batch_size(4)
    .num_epochs(1)
    .save_path(bad)
    .into_worker()
    .unwrap();
    let msg = match w.finish() {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.to_string(),
    };
    assert!(msg.contains("final checkpoint was not written"), "{msg}");

    let _ = std::fs::remove_dir_all(&dir);
}
