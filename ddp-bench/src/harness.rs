//! Training harness: ties Timeline + Monitor + DDP together for each (model, mode) combo.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use flodl::autograd::Variable;
use flodl::distributed::{ApplyPolicy, AverageBackend, Trainer};
use flodl::graph::GraphExt;
use flodl::monitor::{
    DEFAULT_SHIP_INTERVAL_MS, DEFAULT_SPILL_MAX_BYTES, Monitor, TelemetryShipper, Timeline,
    TimelineSpill, shipping_dest, telemetry_dir,
};
use flodl::nn::{Module, Optimizer, Parameter};
use flodl::tensor::{Device, Result, Tensor, TensorError};

use crate::config::{DdpMode, GuardChoice, RunConfig};
use crate::models::ModelDef;

/// Whether this process is the cluster-mode launcher (full topology
/// envelope set, no slim envelope) and so should skip dataset
/// construction. The launcher fans out to rank children and never
/// reads training data itself; the framework only needs
/// `total_samples` to compute per-rank partition sizes, served via
/// [`StubDataset`] backed by each model's `dataset_size_hint`.
///
/// On rank processes (slim envelope set) and standalone single-host
/// runs (neither set), this returns false and the real datasets are
/// constructed as usual.
fn is_cluster_launcher() -> bool {
    std::env::var_os("FLODL_INTERNAL_FULL_CLUSTER_JSON").is_some()
        && std::env::var_os("FLODL_INTERNAL_CLUSTER_JSON").is_none()
}

/// Whether this process is a cluster rank child (slim envelope + rank
/// slot set). Means the production via_coord path is engaged:
/// `flodl::Trainer::builder().run()` resolves `Role::Rank`, training
/// flows through `cluster_worker` → controller → `cluster_coordinator`
/// (where Fastest dispatcher + checkpoint retry + role failover live).
///
/// Returns false on the launcher process (full envelope only) and on
/// standalone single-host runs (neither envelope).
fn is_cluster_rank() -> bool {
    std::env::var_os("FLODL_INTERNAL_CLUSTER_JSON").is_some()
        && std::env::var_os("FLODL_INTERNAL_LOCAL_RANK").is_some()
}

/// Give the dashboard the two run-scoped things it can render but cannot
/// derive: the hyperparameters, and — for graph-built models — the
/// architecture SVG. Both describe the run as a whole, so the portal shows
/// them at root only and never breaks them down per node.
///
/// Two orderings are load-bearing here:
///
/// 1. `set_metadata` *replaces* the metadata blob while `watch()` *merges*
///    parameter counts into it, so the config must be set before `watch()`
///    or the merged `total`/`trainable`/`frozen` counts are clobbered.
/// 2. The SVG probe builds a throwaway replica on `Device::CPU`. The graph
///    is structure, not weights, so a CPU replica renders exactly what the
///    ranks train — and CPU keeps this inside the no-CUDA-before-`run`
///    rule, which this process must obey because on cluster fan-out the
///    launcher exits without ever training.
///
/// Non-graph models (`lenet`, `resnet`) have no graph to draw: `as_graph()`
/// returns `None` and the card simply stays hidden. Graphviz is likewise
/// optional — `watch()` is a silent no-op when `dot` is missing, which is
/// why this is best-effort and never fails the run.
fn describe_run(
    monitor: &mut Monitor,
    model_def: &ModelDef,
    mode_str: &str,
    config: &RunConfig,
    actual_batches: usize,
) {
    // `actual_batches`, not `config.batches_per_epoch`: the latter is the CLI
    // *override* and reads 0 when the run uses the dataset-derived count.
    // `actual_batches` counts one data pass; under `--epoch-splits` an epoch
    // is one slice of it.
    let batches_per_epoch = actual_batches / config.epoch_splits.max(1);
    let mut meta = serde_json::json!({
        "model": model_def.name,
        "mode": mode_str,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "batches_per_epoch": batches_per_epoch,
        "lr": config.lr,
        "seed": config.seed,
    });
    // Optional knobs only when set, so the card stays readable: a field
    // that is present means someone chose it.
    if let Some(obj) = meta.as_object_mut() {
        if config.augment > 1 {
            obj.insert("augment".into(), config.augment.into());
        }
        if config.precision != flodl::nn::Precision::F32 {
            obj.insert("precision".into(), config.precision.as_str().into());
            if config.precision_fallback {
                obj.insert("precision_fallback".into(), true.into());
            }
        }
        // Without these two a split run's artifact is indistinguishable
        // from an unsplit one: `epochs` counts data passes, so a 1-pass
        // 20-split run and a plain 1-epoch run record the same number
        // while training on different boundaries and a different corpus.
        if config.epoch_splits > 1 {
            obj.insert("epoch_splits".into(), config.epoch_splits.into());
        }
        if let Some(t) = config.train_tokens {
            obj.insert("train_tokens".into(), t.into());
        }
        // A non-default eval set changes what `eval=` means; the card must
        // say so or two runs' numbers get compared across metrics.
        if config.olmo_eval == crate::models::OlmoEval::InDomain {
            obj.insert("olmo_eval".into(), "in-domain".into());
        }
        if let Some(a) = config.max_anchor {
            obj.insert("max_anchor".into(), a.into());
        }
        if let Some(a) = config.min_anchor {
            obj.insert("min_anchor".into(), a.into());
        }
        if config.meta_controller {
            obj.insert("meta_controller".into(), true.into());
        }
    }
    monitor.set_metadata(meta);

    match (model_def.build)(Device::CPU) {
        Ok(probe) => {
            if let Some(graph) = probe.as_graph() {
                monitor.watch(graph);
            }
        }
        Err(e) => eprintln!("  note: graph architecture unavailable ({e})"),
    }
}

/// One-line role banner for operator visibility. Printed once per run
/// at the top of [`run_combo`]; tells the operator at a glance which
/// dispatch path is exercising the run, so a "this should have gone
/// through cluster_coordinator" question has an immediate answer in
/// the captured stderr.
fn role_banner() -> String {
    if is_cluster_launcher() {
        "role=launcher (fan-out, no training body)".to_string()
    } else if is_cluster_rank() {
        let slot = std::env::var("FLODL_INTERNAL_LOCAL_RANK").unwrap_or_else(|_| "?".to_string());
        format!(
            "role=rank slot={slot} (via_coord → cluster_coordinator)",
        )
    } else {
        "role=single-device (no cluster envelope)".to_string()
    }
}

/// Reports a fixed `len()` and refuses `get_batch`. Substituted for the
/// real dataset on the cluster-mode launcher process, where the
/// framework needs `total_samples` to build the coord config but never
/// reads training data (the launcher fans out, ranks train). A
/// `get_batch` call here is a programming error: it means the launcher
/// reached the training body, which it never should.
struct StubDataset {
    len: usize,
}

impl StubDataset {
    fn new(len: usize) -> Self {
        Self { len }
    }
}

impl flodl::data::BatchDataSet for StubDataset {
    fn len(&self) -> usize {
        self.len
    }
    fn get_batch(&self, _indices: &[usize]) -> Result<Vec<Tensor>> {
        Err(TensorError::new(
            "ddp-bench StubDataset::get_batch called on cluster-mode \
             launcher process. The launcher should not read training \
             data; it fans out to rank children. This is a bug in the \
             harness's launcher/rank role detection.",
        ))
    }
}

/// Wrapper so `Box<dyn Optimizer>` satisfies the `O: Optimizer` bound
/// in DDP generic closures.
struct DynOptimizer(Box<dyn Optimizer>);


impl Optimizer for DynOptimizer {
    fn step(&mut self) -> Result<()> { self.0.step() }
    fn zero_grad(&self) { self.0.zero_grad() }
    fn lr(&self) -> f64 { self.0.lr() }
    fn set_lr(&mut self, lr: f64) { self.0.set_lr(lr) }
}

/// Run a single (model, mode) combination.
pub fn run_combo(model_def: &ModelDef, mode: &DdpMode, config: &RunConfig) -> Result<()> {
    // An outer optimizer changes the training algorithm, so its runs get
    // their own artifact dir (`cpu-async-diloco`) instead of colliding
    // with the plain mode's cell. Every process (launcher + ranks) derives
    // the same suffix from the same CLI args.
    let mode_str = match &config.outer_optimizer {
        crate::config::OuterOptChoice::None => mode.to_string(),
        crate::config::OuterOptChoice::SlowMomentum { .. } => format!("{mode}-slowmo"),
        crate::config::OuterOptChoice::Nesterov { .. } => format!("{mode}-diloco"),
    };

    // Operator-visible dispatch banner: confirms which path is engaged
    // (launcher / rank / single-device) so anyone glancing at captured
    // stderr can verify the production cluster_coordinator path is
    // actually being exercised on multi-GPU runs.
    eprintln!("ddp-bench: {}", role_banner());

    let run_dir = format!("{}/{}/{}", config.output_dir, model_def.name, mode_str);
    // Shared-storage directory setup is the controller's job. The
    // launcher / single-host process creates `run_dir` once; worker
    // ranks (FLODL_INTERNAL_CLUSTER_JSON set by the launcher on each spawned
    // rank child) find it ready and skip the create. Workers that
    // later write into the same tree (e.g. checkpoint files) operate
    // on dirs the controller already provisioned, so a worker's
    // shared mount can stay read-only-friendly without breaking
    // setup.
    let is_worker_rank = std::env::var_os("FLODL_INTERNAL_CLUSTER_JSON").is_some();
    if !is_worker_rank {
        std::fs::create_dir_all(&run_dir)
            .map_err(|e| TensorError::new(&format!("failed to create {run_dir}: {e}")))?;
    }

    // Cooperative-tier artifact gating. The launcher exits inside
    // `into_worker`, so it never reaches the artifact writes below — every
    // process that does is a rank. To keep one clean `training.log` /
    // `done:` line (managed relied on the launcher writing last), only the
    // narrator (global rank 0) writes; the rest stay silent. Managed is
    // unaffected (`is_coop` false → `suppress_artifacts` false).
    let is_coop = matches!(config.tier, crate::config::Tier::Cooperative);
    let coop_narrator = is_coop && cooperative_narrator();
    let suppress_artifacts = is_coop && !coop_narrator;

    let lr_note = if (config.lr - model_def.defaults.lr).abs() > 1e-10 {
        format!(", lr={:.1e} ({:.2}x)", config.lr, config.lr / model_def.defaults.lr)
    } else {
        String::new()
    };

    // Create dataset.
    // The `--data-source disk` path only exists where a per-sample
    // reader exists; an explicit flag silently falling back to RAM
    // would invalidate the measurement it was set up for.
    if config.data_source == crate::models::DataSource::Disk
        && !crate::models::DISK_SOURCE_MODELS.contains(&model_def.name)
    {
        return Err(flodl::tensor::TensorError::new(&format!(
            "--data-source disk is not supported by model '{}' (supported: {})",
            model_def.name,
            crate::models::DISK_SOURCE_MODELS.join(", "),
        )));
    }
    let load_start = Instant::now();
    let virtual_len = config.batches_per_epoch * config.batch_size;
    let pool_size = (config.batch_size * crate::data::POOL_MUL).min(virtual_len);
    let dataset_cfg = crate::models::DatasetConfig {
        seed: config.seed,
        data_dir: config.data_dir.clone(),
        virtual_len,
        pool_size,
        data_source: config.data_source,
        train_tokens: config.train_tokens,
        olmo_eval: config.olmo_eval,
        epoch_splits: config.epoch_splits,
        batch_size: config.batch_size,
    };
    // Cluster-mode launcher: skip the real dataset load. The launcher
    // fans out to rank children and never reads training data; only
    // `total_samples` is needed (for coord-side partition sizing).
    // `dataset_size_hint` reports that number without constructing the
    // real dataset. Test dataset is set to None on the launcher (the
    // launcher doesn't run per-epoch eval or the final-eval block).
    let is_launcher = is_cluster_launcher();
    let dataset: Arc<dyn flodl::data::BatchDataSet> = if is_launcher {
        let n = (model_def.dataset_size_hint)(&dataset_cfg)?;
        Arc::new(StubDataset::new(n))
    } else {
        (model_def.dataset)(&dataset_cfg)?
    };
    let test_dataset: Option<Arc<dyn flodl::data::BatchDataSet>> = if is_launcher {
        None
    } else if let Some(test_fn) = model_def.test_dataset {
        Some(test_fn(&dataset_cfg)?)
    } else {
        None
    };
    let load_ms = load_start.elapsed().as_millis();

    // Real-data mode: batches_per_epoch == 0 means "use full dataset".
    // Compute actual batches from dataset size.
    let real_data = config.batches_per_epoch == 0;
    let actual_batches = if real_data {
        dataset.len() / config.batch_size
    } else {
        config.batches_per_epoch
    };

    // Epoch geometry (starved-epoch refusal, tail report) belongs to flodl,
    // which validates it once at the tier entry point for every caller.
    // Solo is the one case flodl cannot see: it hand-drives its own loop
    // instead of going through the builder, so the refusal is repeated here.
    if let DdpMode::Solo(_) = mode {
        if !real_data && config.epoch_splits > 1 {
            return Err(flodl::tensor::TensorError::new(
                "--epoch-splits is not honored by a synthetic-pool solo run: its \
                 epoch is a batch count, not a pass over a dataset.",
            ));
        }
        let slice = dataset.len() / config.epoch_splits.max(1);
        if slice < config.batch_size {
            return Err(flodl::tensor::TensorError::new(&format!(
                "--epoch-splits {} slices {} samples into epochs of {slice}, short of \
                 one {}-sample batch: those epochs would train nothing. Use at most \
                 {} splits.",
                config.epoch_splits,
                dataset.len(),
                config.batch_size,
                (dataset.len() / config.batch_size.max(1)).max(1),
            )));
        }
    }

    // Only the hand-written solo loop holds the dataset on the device.
    // Every trainer mode, solo-trainer included, keeps it in host memory
    // and uploads per batch through the data plane.
    let preload_tag = if matches!(mode, DdpMode::Solo(_)) { "gpu-preload" } else { "cpu" };
    let baseline_tag = if model_def.needs_baseline_eval { " [baseline-eval]" } else { "" };
    // Surface the augmentation arm in the banner: an A/B log where the
    // augmented arm is indistinguishable from control at a glance is a
    // provenance hazard.
    let augment_tag = if config.augment > 1 {
        if config.augment_noise > 0.0 {
            format!(", augment={}x noise={}", config.augment, config.augment_noise)
        } else {
            format!(", augment={}x", config.augment)
        }
    } else {
        String::new()
    };
    let augment_tag = if config.precision != flodl::nn::Precision::F32 {
        let fallback = if config.precision_fallback { " (f32 where emulated)" } else { "" };
        format!("{augment_tag}, precision={}{fallback}", config.precision)
    } else {
        augment_tag
    };
    // "N epochs" means N passes over the data. Once an epoch is a slice of
    // a pass those stop being the same number, and the banner is what ends
    // up quoted in a run's provenance, so it says both.
    let epochs_tag = if config.epoch_splits > 1 {
        format!(
            "{} passes x {} splits = {} epochs",
            config.epochs,
            config.epoch_splits,
            config.epochs * config.epoch_splits,
        )
    } else {
        format!("{} epochs", config.epochs)
    };
    if real_data {
        eprintln!(
            "\n=== {} / {} ({}, {} samples, {} batches x {}{}{}){} ===",
            model_def.name, mode_str, epochs_tag, dataset.len(), actual_batches,
            config.batch_size, augment_tag, lr_note, baseline_tag,
        );
        let source_tag = match config.data_source {
            crate::models::DataSource::Ram => "",
            crate::models::DataSource::Disk => ", source=disk",
        };
        eprintln!(
            "  data: {} samples, mode={preload_tag}{source_tag} ({load_ms}ms)",
            dataset.len()
        );
    } else {
        eprintln!(
            "\n=== {} / {} ({}, {} batches x {}{}{}){} ===",
            model_def.name, mode_str, epochs_tag, actual_batches, config.batch_size,
            augment_tag, lr_note, baseline_tag,
        );
        eprintln!("  data: pool={pool_size}, virtual={virtual_len}, mode={preload_tag} ({load_ms}ms)");
    }

    // Start timeline AFTER data loading so measurements reflect training only.
    let timeline = Timeline::new(100);
    timeline.start();
    // Node-local crash-forensics spill: the RAM archive above dies with the
    // process, the spill survives it. Per process on purpose (pid in the dir
    // name), so fan-out rank children each keep their own.
    let spill = TimelineSpill::start(
        &timeline,
        telemetry_dir(&format!("{}-{mode_str}", model_def.name)),
        DEFAULT_SPILL_MAX_BYTES,
    );
    // Mirror the spill into the run dir continuously (host-qualified, so
    // multi-host runs land side by side on shared storage) rather than as
    // a teardown burst; a host that dies mid-run has already delivered.
    let shipper = TelemetryShipper::start(
        spill.dir(),
        shipping_dest(format!("{run_dir}/telemetry"), spill.dir()),
        DEFAULT_SHIP_INTERVAL_MS,
    );

    // Create monitor. Suppress its "training complete in …" terminal
    // line: the harness owns a richer `done: loss=…, syncs=…,
    // idle=…` summary below, so emitting both is just duplication.
    // HTML archive + dashboard pushes are unaffected.
    // The monitor counts EPOCHS, and `config.epochs` counts data passes:
    // under splits an epoch is a slice, so the progress denominator is
    // passes x splits (otherwise it renders "epoch 4/1").
    let mut monitor = Monitor::new(config.epochs * config.epoch_splits.max(1));
    monitor.silent_summary();
    if let Some(port) = config.monitor_port {
        monitor
            .serve(port)
            .map_err(|e| TensorError::new(&format!("monitor serve: {e}")))?;
    }
    // Run-scoped cards (hyperparameters + the model graph SVG) belong to the
    // ARTIFACT as much as to the live page, so this is gated on either sink
    // wanting them — not on a dashboard port. A saved archive with no
    // architecture and no config would be the poorer half of the same feature.
    if config.monitor_port.is_some() || config.save_dashboard {
        describe_run(&mut monitor, model_def, &mode_str, config, actual_batches);
    }

    // Self-contained dashboard archive, beside the run's other artifacts.
    //
    // Which Monitor can write it depends on the mode, and getting this wrong
    // yields an empty page rather than an error: a solo run is in-process, so
    // THIS Monitor owns the dashboard server and the record plane. The builder
    // path fans out to rank children, where `Monitor::serve` returns early and
    // the `ClusterDashboardSink` owns both — so there the archive has to be
    // requested through the builder, and asking this Monitor for it would bake
    // a page with no levels and no curves.
    let dashboard_path = config
        .save_dashboard
        .then(|| format!("{run_dir}/dashboard.html"));
    if let (Some(path), false) = (&dashboard_path, mode.requires_multi_gpu()) {
        monitor.save_html(path);
        if let Some(theme) = config.dashboard_theme.as_deref() {
            monitor.set_archive_theme(theme);
        }
    }

    // Owned here rather than returned by the run, so the lines written
    // before a failure survive it.
    let mut log_lines: Vec<String> = Vec::new();
    let start = Instant::now();
    let result = match mode {
        DdpMode::Solo(gpu_idx) => run_baseline_solo(
            model_def,
            *gpu_idx,
            dataset,
            test_dataset,
            config,
            actual_batches,
            real_data,
            &timeline,
            &mut monitor,
            &mut log_lines,
        ),
        // Policy and backend describe averaging, and one device has none:
        // the trainer takes its single-device path whatever they say.
        DdpMode::SoloTrainer => run_unified(
            model_def,
            ApplyPolicy::Sync,
            AverageBackend::Cpu,
            dataset,
            test_dataset,
            config,
            &timeline,
            &mut monitor,
            // One process: this Monitor wrote the archive request above,
            // and the trainer has no dashboard sink on a single device.
            None,
            &mut log_lines,
        ),
        DdpMode::Builder { policy, backend } => run_unified(
            model_def,
            *policy,
            *backend,
            dataset,
            test_dataset,
            config,
            &timeline,
            &mut monitor,
            dashboard_path.as_deref(),
            &mut log_lines,
        ),
    };
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;

    timeline.stop();
    // Teardown order is the data's path: the poller's exit flush is the
    // final broadcast, spill.finish() drains it to local disk, the
    // process's own timeline page is baked beside it, and only then does
    // the shipper's final pass see all of it and publish. Every process
    // bakes a page (its spill dir is unique), so the run dir ends up with
    // one self-contained timeline per rank process, host-qualified — the
    // dashboard archive indexes them.
    let spill_dir = spill.dir().to_path_buf();
    spill.finish();
    let spill_page = spill_dir.join("timeline.html");
    if let Some(p) = spill_page.to_str() {
        let _ = timeline.save_html(p);
    }
    shipper.finish();

    // Rotate + save artifacts. Suppressed on cooperative non-narrator ranks
    // (they'd race the narrator's writes to the shared run_dir — the launcher
    // that wrote last in managed mode is gone).
    if !suppress_artifacts {
        rotate_artifact(&run_dir, "training.log");
        rotate_artifact(&run_dir, INCOMPLETE_LOG);
        rotate_artifact(&run_dir, "timeline.json");
        rotate_artifact(&run_dir, "timeline.csv");
        rotate_artifact(&run_dir, "timeline.html");
        let _ = timeline.save_json(&format!("{run_dir}/timeline.json"));
        let _ = timeline.save_csv(&format!("{run_dir}/timeline.csv"));
        let _ = timeline.save_html(&format!("{run_dir}/timeline.html"));
    }
    monitor.finish();

    // Save training log with GPU header and total time (narrator only under
    // the cooperative tier; always in managed). A failed run keeps what it
    // logged under another name: the lines up to the failure say where it
    // stopped and what a resume would save, but the analyzer and the report
    // read `training.log` as a finished run, so a partial log must never
    // carry that name.
    if !suppress_artifacts {
        let (log_name, footer_tag) = match &result {
            Ok(_) => ("training.log", "# total".to_string()),
            Err(e) => (INCOMPLETE_LOG, format!("# incomplete: {e}\n# ran")),
        };
        let log_path = format!("{run_dir}/{log_name}");
        #[cfg(feature = "gpu")]
        let local_header = {
            let mut h = String::new();
            for dev in flodl::tensor::gpu_devices() {
                h.push_str(&format!(
                    "# gpu{}: {} ({}GB, sm_{}{})\n",
                    dev.index, dev.name, dev.total_memory / (1024 * 1024 * 1024),
                    dev.sm_major, dev.sm_minor,
                ));
            }
            h
        };
        #[cfg(not(feature = "gpu"))]
        let local_header = String::new();
        // Cluster runs: local probing only sees this host's GPUs, so the
        // header would misdescribe the cohort (the historical "Pascals
        // missing from the hardware section" report bug). The launcher
        // captured every admitted worker's GPU labels at formation —
        // write one line per rank, tagged host:device.
        let header = match flodl::distributed::launcher::cohort_inventory() {
            Some(cohort) => {
                let mut h = String::new();
                for m in cohort {
                    for (i, rank) in m.ranks.iter().enumerate() {
                        let dev = m.local_devices.get(i).copied().unwrap_or(i as u8);
                        let label = m.gpus.get(i).map(String::as_str).unwrap_or("?");
                        h.push_str(&format!(
                            "# gpu r{rank} [{}:cuda{dev}]: {label}\n",
                            m.host,
                        ));
                    }
                }
                h
            }
            None => local_header,
        };
        // Which held-out text `eval=` scores, when it is not the default: a
        // metric change has to be legible from the log alone.
        let header = match config.olmo_eval {
            crate::models::OlmoEval::InDomain => format!(
                "{header}# eval: in-domain, {} bytes of the training shard at byte {}\n",
                crate::download::OLMO_IN_DOMAIN_EVAL_BYTES,
                crate::download::OLMO_IN_DOMAIN_EVAL_OFFSET,
            ),
            crate::models::OlmoEval::OutOfDomain => header,
        };
        let total_secs = total_ms / 1000.0;
        let footer = format!(
            "{footer_tag}: {:.1}s ({:.0}m {:.0}s)",
            total_secs, (total_secs / 60.0).floor(), total_secs % 60.0,
        );
        let content = header + &log_lines.join("\n") + "\n" + &footer + "\n";
        let _ = std::fs::write(&log_path, content);
        if result.is_err() {
            eprintln!("  incomplete log: {log_path}");
        }
    }
    let (final_loss, _epoch_times) = result?;

    // Clean up CUDA state between runs. NCCL communicators and cached
    // allocator blocks from the previous run can fragment VRAM or leave
    // stale stream state that interferes with the next NCCL init.
    #[cfg(feature = "gpu")]
    {
        let gpu_count = flodl::tensor::gpu_device_count();
        for i in 0..gpu_count {
            flodl::tensor::gpu_synchronize(i as u8);
            flodl::tensor::gpu_empty_cache();
        }
    }

    let summary = timeline.summary();
    // Cluster-mode workers (rank child processes) don't see aggregated
    // metrics — those flow to the controller. Their local `final_loss`
    // stays at its init value and the line would always read 0.0. The
    // controller-active principle says the controller is the canonical
    // narrator; let it own the end-of-run summary.
    if !is_worker_rank || coop_narrator {
        eprintln!(
            "  done: loss={:.6}, total={:.1}s, syncs={}, idle=[{}]",
            final_loss,
            total_ms / 1000.0,
            summary.sync_count,
            summary
                .gpu_idle_pct
                .iter()
                .enumerate()
                // NaN: no utilisation reading ever arrived for this device.
                .map(|(i, p)| {
                    if p.is_nan() {
                        format!("gpu{i}:n/a")
                    } else {
                        format!("gpu{i}:{p:.1}%")
                    }
                })
                .collect::<Vec<_>>()
                .join(", "),
        );
        eprintln!("  spill: {}", spill_dir.display());
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Preloading
// ---------------------------------------------------------------------------

/// Device for the in-process final eval of a single-device run: the
/// first GPU when the build and the box have one, the CPU otherwise.
/// Called after training only, so asking libtorch is safe here.
fn final_eval_device() -> Device {
    if flodl::gpu_available() {
        Device::CUDA(0)
    } else {
        Device::CPU
    }
}

/// Preload entire dataset to GPU as bulk tensors.
/// Returns one tensor per output group (e.g. [images, labels]).
fn preload_full_dataset(
    dataset: &dyn flodl::data::BatchDataSet,
    device: Device,
) -> Result<Vec<Tensor>> {
    let n = dataset.len();
    let indices: Vec<usize> = (0..n).collect();
    let tensors = dataset.get_batch(&indices)?;
    tensors
        .into_iter()
        .map(|t| t.to_device(device))
        .collect::<Result<Vec<_>>>()
}

/// Preload a small pool of batches to GPU. Returns `POOL_MUL` batches;
/// the training loop cycles through them via `batch_idx % pool.len()`.
fn preload_gpu_batches(
    dataset: &dyn flodl::data::BatchDataSet,
    device: Device,
    batch_size: usize,
) -> Result<Vec<Vec<Tensor>>> {
    let n = crate::data::POOL_MUL;
    let mut pool = Vec::with_capacity(n);
    for i in 0..n {
        let start = i * batch_size;
        let indices: Vec<usize> = (start..start + batch_size).collect();
        let batch = dataset.get_batch(&indices)?;
        let gpu_batch: Vec<Tensor> = batch
            .into_iter()
            .map(|t| t.to_device(device))
            .collect::<Result<Vec<_>>>()?;
        pool.push(gpu_batch);
    }
    Ok(pool)
}

/// Form a batch from bulk GPU tensors via index_select.
fn slice_batch(gpu_data: &[Tensor], start: usize, end: usize, device: Device) -> Result<Vec<Tensor>> {
    let rows: Vec<usize> = (start..end).collect();
    select_batch(gpu_data, &rows, device)
}

/// Gather the given rows of every preloaded tensor into one batch.
fn select_batch(gpu_data: &[Tensor], rows: &[usize], device: Device) -> Result<Vec<Tensor>> {
    let idx: Vec<i64> = rows.iter().map(|&r| r as i64).collect();
    let idx_tensor = Tensor::from_i64(&idx, &[idx.len() as i64], device)?;
    gpu_data
        .iter()
        .map(|t| t.index_select(0, &idx_tensor))
        .collect::<Result<Vec<_>>>()
}

/// Sample-weighted mean of `eval_fn` over `data`, batched by `bs`, under
/// `no_grad`. A trailing partial batch (`< bs`) is dropped — every bench
/// eval site did this. The caller owns the model's eval/train mode toggle.
///
/// This is THE bench evaluation loop. It was copied four ways (solo
/// per-epoch, unified final, the per-epoch `eval_fn` callback, the solo
/// fallback); any drift between copies silently corrupts the published
/// speedup / eval tables, so there is exactly one now.
fn eval_weighted(
    model: &dyn Module,
    data: &[Tensor],
    bs: usize,
    device: Device,
    eval_fn: fn(&dyn Module, &[Tensor]) -> Result<f64>,
) -> Result<f64> {
    flodl::autograd::no_grad(|| -> Result<f64> {
        let n = data[0].shape()[0] as usize;
        let mut total_metric = 0.0;
        let mut samples = 0usize;
        for start in (0..n).step_by(bs) {
            let end = (start + bs).min(n);
            if end - start < bs {
                break;
            }
            let batch = slice_batch(data, start, end, device)?;
            total_metric += eval_fn(model, &batch)? * (end - start) as f64;
            samples += end - start;
        }
        Ok(if samples > 0 { total_metric / samples as f64 } else { 0.0 })
    })
}

/// One solo training step: forward via `train_fn`, apply this batch's LR
/// from `scheduler` (if any), then zero / backward / step. Returns the
/// scalar loss. Shared by `run_baseline_solo`'s real-data and pooled-batch
/// loops so the step logic (LR-schedule point, grad-reset order) can't
/// drift between them and skew the published solo baseline.
#[allow(clippy::too_many_arguments)]
fn train_step(
    model: &dyn Module,
    optimizer: &mut dyn Optimizer,
    scheduler: Option<&dyn flodl::nn::Scheduler>,
    train_fn: fn(&dyn Module, &[Tensor]) -> Result<Variable>,
    batch: &[Tensor],
    global_batch: usize,
    precision: flodl::nn::Precision,
    scaler: Option<(&mut flodl::nn::GradScaler, &[flodl::nn::Parameter])>,
) -> Result<f64> {
    let device = batch.first().map_or(Device::CPU, |t| t.device());
    let loss = precision.run(device, || train_fn(model, batch))?;
    let loss_val = loss.item()?;
    if let Some(sched) = scheduler {
        optimizer.set_lr(sched.lr(global_batch));
    }
    optimizer.zero_grad();
    match scaler {
        // A loss-scaled precision (f16-mixed): backward on the scaled
        // loss, then the scaler unscales, skips the step on a non-finite
        // gradient, and adjusts its scale. The trainer does the same.
        Some((scaler, params)) => {
            scaler.scale(&loss)?.backward()?;
            scaler.step(params, &mut || optimizer.step())?;
            scaler.update();
        }
        None => {
            loss.backward()?;
            optimizer.step()?;
        }
    }
    Ok(loss_val)
}

// ---------------------------------------------------------------------------
// Solo GPU
// ---------------------------------------------------------------------------

/// Solo GPU run for the baseline-eval speedup denominator.
///
/// Used for models whose published baseline reports per-epoch loss + accuracy
/// curves (set `ModelDef::needs_baseline_eval = true`). Runs eval on the test
/// set after every training epoch and emits `train=` / `eval_time=` columns
/// in the log so the report can subtract eval cost from solo's wall time
/// when computing DDP speedup.
///
/// All Solo runs route here.
#[allow(clippy::too_many_arguments)]
fn run_baseline_solo(
    model_def: &ModelDef,
    gpu_idx: usize,
    dataset: Arc<dyn flodl::data::BatchDataSet>,
    test_dataset: Option<Arc<dyn flodl::data::BatchDataSet>>,
    config: &RunConfig,
    batches_per_epoch: usize,
    real_data: bool,
    timeline: &Arc<Timeline>,
    monitor: &mut Monitor,
    log_lines: &mut Vec<String>,
) -> Result<(f64, Vec<f64>)> {
    let device = Device::CUDA(gpu_idx as u8);
    let precision = config.precision_on(device);
    // Seed IMMEDIATELY before construction: weight init draws from libtorch's
    // generator, and nothing else was seeding it, so `--seed` reached the data
    // path and left the model random every run. Measured before this line:
    // three runs of `olmo --batches 1 --seed 42` gave 11.0448 / 10.9921 /
    // 10.9241 — a spread wider than the differences between models we were
    // comparing, which makes any single-seed differential noise.
    flodl::manual_seed(config.seed);
    let model = (model_def.build)(device)?;
    let params = model.parameters();
    let mut optimizer = (model_def.optimizer)(&params, config.lr);
    let mut scaler = precision
        .needs_grad_scaler()
        .then(flodl::nn::GradScaler::new);
    // Per-batch scheduling: total_steps = batches * epochs (matches nanoGPT etc.).
    // Solo: world_size=1.
    let solo_batches = if real_data {
        dataset.len() / config.batch_size
    } else {
        batches_per_epoch
    };
    let scheduler = model_def.scheduler.map(|f| f(config.lr, solo_batches * config.epochs, 1));
    let mut global_batch: usize = 0;
    model.train();

    let mut epoch_times = Vec::with_capacity(config.epochs);
    let mut final_loss = 0.0;

    if real_data {
        // Full-dataset mode: preload everything, iterate through all data.
        let gpu_data = preload_full_dataset(dataset.as_ref(), device)?;
        let n = gpu_data[0].shape()[0] as usize;
        let bs = config.batch_size;

        // Preload test data for evaluation (if available).
        let test_gpu_data = test_dataset
            .as_ref()
            .map(|ds| preload_full_dataset(ds.as_ref(), device))
            .transpose()?;
        if let Some(ref tgd) = test_gpu_data {
            let tn = tgd[0].shape()[0] as usize;
            eprintln!("  eval: {tn} test samples");
        }

        // Track training-only and eval-only wall time so the report can
        // strip eval cost from the speedup denominator. DDP modes pay only
        // a single final eval; folding solo's per-epoch eval into the
        // comparison would silently inflate DDP's speedup.
        let mut total_train_ms = 0.0_f64;
        let mut total_eval_ms = 0.0_f64;

        // The trainer's own order: the same permutation, seed and slicing
        // its single-device path draws, so `solo-trainer` and this loop
        // train the same batches in the same sequence and differ only in
        // the machinery around them. Under `--epoch-splits` an epoch is a
        // slice of a pass, and `--epochs` keeps counting passes.
        let mut sampler = flodl::data::SplitSampler::new(
            n,
            flodl::distributed::ddp_run::SHUFFLE_BASE_SEED,
            config.epoch_splits,
        );

        for epoch in 0..config.epochs * config.epoch_splits.max(1) {
            timeline.event(flodl::monitor::EventKind::EpochStart { epoch });
            let epoch_start = Instant::now();
            let mut total_loss = 0.0;
            let mut batch_count = 0;

            // `chunks_exact` drops a trailing partial batch.
            let order = flodl::data::Sampler::indices(&mut sampler, epoch);
            for picks in order.chunks_exact(bs) {
                let batch = select_batch(&gpu_data, picks, device)?;
                let batch = if let Some(aug) = model_def.augment_fn {
                    aug(&batch)?
                } else {
                    batch
                };

                total_loss += train_step(
                    model.as_ref(),
                    &mut *optimizer,
                    scheduler.as_deref(),
                    model_def.train_fn,
                    &batch,
                    global_batch,
                    precision,
                    scaler.as_mut().map(|s| (s, params.as_slice())),
                )?;
                batch_count += 1;
                global_batch += 1;
            }

            let train_ms = epoch_start.elapsed().as_secs_f64() * 1000.0;
            total_train_ms += train_ms;
            final_loss = if batch_count > 0 { total_loss / batch_count as f64 } else { 0.0 };
            timeline.event(flodl::monitor::EventKind::EpochEnd {
                epoch,
                loss: final_loss,
                lr: optimizer.lr(),
            });

            // Drain per-batch scalars from record_scalar (training accuracy etc.).
            let scalars = drain_epoch_scalars();

            // Eval metric (accuracy, etc.) if available.
            // Use held-out test data when present, otherwise fall back to training data.
            if let Some(eval_fn) = model_def.eval_fn {
                model.eval();
                let eval_start = Instant::now();
                let eval_data = test_gpu_data.as_deref().unwrap_or(&gpu_data);
                let avg = eval_weighted(model.as_ref(), eval_data, bs, device, eval_fn)?;
                let eval_ms = eval_start.elapsed().as_secs_f64() * 1000.0;
                total_eval_ms += eval_ms;
                model.train();
                let mut line = format!("epoch {epoch}: loss={final_loss:.6}, eval={avg:.4}");
                line.push_str(&format_scalars(&scalars));
                line.push_str(&format!(
                    ", train={:.1}s, eval_time={:.1}s",
                    train_ms / 1000.0, eval_ms / 1000.0,
                ));
                eprintln!("    {line}");
                log_lines.push(line);
            } else {
                let mut line = format!("epoch {epoch}: loss={final_loss:.6}");
                line.push_str(&format_scalars(&scalars));
                line.push_str(&format!(", train={:.1}s", train_ms / 1000.0));
                eprintln!("    {line}");
                log_lines.push(line);
            }

            monitor.log(epoch, epoch_start.elapsed(), &[("loss", final_loss)]);
            epoch_times.push(train_ms);
        }

        // Summary line consumed by `analyze::parse_training_log`: lets the
        // speedup table compare DDP wall-time against solo's training-only
        // wall-time rather than total (which would include eval cost solo
        // pays per-epoch but DDP only pays once at the end).
        log_lines.push(format!(
            "# train_only: {:.1}s (eval: {:.1}s)",
            total_train_ms / 1000.0, total_eval_ms / 1000.0,
        ));
    } else {
        // Synthetic pool mode: preload small pool, recycle batches.
        let gpu_pool = preload_gpu_batches(dataset.as_ref(), device, config.batch_size)?;
        let pool_len = gpu_pool.len();

        for epoch in 0..config.epochs {
            timeline.event(flodl::monitor::EventKind::EpochStart { epoch });
            let epoch_start = Instant::now();
            let mut total_loss = 0.0;

            for batch_idx in 0..batches_per_epoch {
                let batch = &gpu_pool[batch_idx % pool_len];

                total_loss += train_step(
                    model.as_ref(),
                    &mut *optimizer,
                    scheduler.as_deref(),
                    model_def.train_fn,
                    batch,
                    global_batch,
                    precision,
                    scaler.as_mut().map(|s| (s, params.as_slice())),
                )?;
                global_batch += 1;
            }

            let epoch_ms = epoch_start.elapsed().as_secs_f64() * 1000.0;
            final_loss = total_loss / batches_per_epoch as f64;
            timeline.event(flodl::monitor::EventKind::EpochEnd {
                epoch,
                loss: final_loss,
                lr: optimizer.lr(),
            });

            monitor.log(epoch, epoch_start.elapsed(), &[("loss", final_loss)]);
            epoch_times.push(epoch_ms);
        }
    }

    Ok((final_loss, epoch_times))
}

// ---------------------------------------------------------------------------
// Unified DDP path (sync, cadence, async; nccl + cpu backends)
// ---------------------------------------------------------------------------

/// Run any DDP mode through `Trainer::builder` (process-per-rank on
/// multi-GPU rigs, one process otherwise).
///
/// Handles every `DdpMode::Builder { policy, backend }` combination
/// (nccl-sync, nccl-cadence, cpu-sync, cpu-cadence, cpu-async).
/// Solo runs of baseline-eval models go through [`run_baseline_solo`] instead.
#[allow(clippy::borrowed_box, clippy::type_complexity, clippy::too_many_arguments)]
fn run_unified(
    model_def: &ModelDef,
    policy: ApplyPolicy,
    backend: AverageBackend,
    dataset: Arc<dyn flodl::data::BatchDataSet>,
    test_dataset: Option<Arc<dyn flodl::data::BatchDataSet>>,
    config: &RunConfig,
    timeline: &Arc<Timeline>,
    monitor: &mut Monitor,
    dashboard_path: Option<&str>,
    log_lines: &mut Vec<String>,
) -> Result<(f64, Vec<f64>)> {
    let build_fn = model_def.build;
    let train_fn_ptr = model_def.train_fn;
    let augment_fn = model_def.augment_fn;
    let opt_fn = model_def.optimizer;
    let lr = config.lr;

    // Per-batch scheduler factory: receives world_size from the framework
    // so user-defined schedulers can account for multi-GPU training.
    let batches_per_epoch = dataset.len() / config.batch_size;
    let sched_factory = model_def.scheduler;
    let sched_epochs = config.epochs;

    // Resume: when a checkpoint stem is configured, each freshly-built replica
    // loads the forged consensus weights from `<stem>.fdl` so the resumed run
    // continues from the saved model. The framework restores the trajectory +
    // data-coverage separately (via `.resume_from` below). Names match by
    // construction: the forge keyed the `.fdl` by this same model's
    // `parameters()`/`buffers()` order (captured as the launch `ModelSchema`).
    // This closure runs on every replica device AND on the launcher's CPU
    // schema probe, so the load lands on each rank's own device.
    let resume_stem = config.resume_from.clone();
    let factory_seed = config.seed;
    let model_factory = move |device: Device| -> Result<Box<dyn Module>> {
        // Same seed on EVERY replica, deliberately: DDP requires all ranks to
        // start from identical weights, and this closure runs once per rank
        // process. Offsetting per rank here would silently start the cohort
        // from divergent models and leave the first reduce to average them.
        // Data order is varied by the partitioner, not by this seed.
        flodl::manual_seed(factory_seed);
        let model = build_fn(device)?;
        if let Some(stem) = resume_stem.as_ref() {
            let path = flodl::distributed::CheckpointBundle::model_path(stem);
            let path = path
                .to_str()
                .ok_or_else(|| TensorError::new("resume: non-utf8 checkpoint path"))?;
            // Positional load: consensus bundles key tensors by index, not by
            // the model's own (often repeated) param names. flodl owns the
            // convention so writer + loader can't drift.
            let report = flodl::distributed::load_consensus_checkpoint(model.as_ref(), path)?;
            eprintln!(
                "  resume: loaded consensus weights from {path} \
                 ({} loaded, {} missing, {} skipped) on {device:?}",
                report.loaded.len(),
                report.missing.len(),
                report.skipped.len(),
            );
        }
        Ok(model)
    };

    let mut builder = Trainer::builder(
        model_factory,
        move |params: &[Parameter]| DynOptimizer(opt_fn(params, lr)),
        move |model: &Box<dyn Module>, batch: &[Tensor]| -> Result<Variable> {
            let batch = if let Some(aug) = augment_fn {
                aug(batch)?
            } else {
                batch.to_vec()
            };
            train_fn_ptr(model.as_ref(), &batch)
        },
    )
    .dataset(dataset.clone())
    .batch_size(config.batch_size)
    .num_epochs(config.epochs)
    .policy(policy)
    .backend(backend)
    .timeline(Arc::clone(timeline));

    // Schedule augmentation: k views per sample per epoch, sharded and
    // balanced like samples. With --augment-noise the views carry
    // distinct bytes via a PickKey-keyed delivery transform — same
    // pick, same bytes, on every rank and every run.
    if config.augment > 1 {
        builder = builder.augment(config.augment);
    }
    // Slice each data pass into N events. `--epochs` still counts passes,
    // so the LR schedule (batches x passes) is untouched — splitting
    // changes where the boundaries fall, not how much work there is.
    if config.epoch_splits > 1 {
        builder = builder.epoch_splits(config.epoch_splits);
    }
    // Data-plane memory knobs (unified budget policy A/B levers).
    // Unset preserves the library defaults (0.90 / 0.50).
    if let Some(f) = config.vram_max_usage {
        builder = builder.vram_max_usage(f);
    }
    if let Some(f) = config.ram_max_usage {
        builder = builder.ram_max_usage(f);
    }
    if let Some(b) = config.sample_cache {
        builder = builder.sample_cache(b);
    }
    if let Some(gb) = config.disk_stage_gb {
        builder = builder.disk_stage(gb);
    }
    if let Some(n) = config.reports_per_epoch {
        builder = builder.reports_per_epoch(n);
    }
    if let Some(dir) = config.record_log_dir.as_deref() {
        builder = builder.record_log(dir, 0); // 0 = library default cap
    }
    if let Some(path) = dashboard_path {
        builder = builder.save_dashboard(path);
        // The heat map's only consumer is the dashboard artifact, so the
        // bench derives profiling from the dashboard ask rather than
        // growing an opt-in flag (overhead: one event record per node per
        // pass, symmetric across ranks). --no-profile-graph is the A/B
        // lever: two dashboard runs differing only in it isolate the
        // profiling cost.
        builder = builder.profile_graph(!config.no_profile_graph);
        if let Some(theme) = config.dashboard_theme.as_deref() {
            builder = builder.dashboard_theme(theme);
        }
    }
    if config.augment_noise > 0.0 {
        let sigma = config.augment_noise as f32;
        builder = builder.transform(move |mut rows, keys| {
            let shape = rows[0].shape();
            let per_row: i64 = shape[1..].iter().product();
            let mut noise = Vec::with_capacity((shape[0] * per_row) as usize);
            for key in keys {
                let mut rng = key.rng();
                for _ in 0..per_row {
                    noise.push((rng.f32() * 2.0 - 1.0) * sigma);
                }
            }
            let n = Tensor::from_f32(&noise, &shape, rows[0].device())?;
            rows[0] = rows[0].add(&n)?;
            Ok(rows)
        });
    }

    // Cluster checkpoint / resume wiring. `save_path` sets the bundle stem the
    // consensus forge writes to; `checkpoint_at_epoch` arms a one-shot mid-run
    // snapshot at that epoch; `resume_from` seeds the controller's trajectory +
    // data-coverage so only the uncovered remainder is dispatched (the model
    // weights are reloaded in `model_factory` above). Progressive (cadence/
    // async) modes only -- a Sync run has no chunk pools to snapshot.
    if let Some(stem) = &config.save_path {
        builder = builder.save_path(stem.clone());
    }
    if let Some(epoch) = config.checkpoint_at_epoch {
        builder = builder.checkpoint_at_epoch(epoch);
    }
    if let Some(n) = config.max_failure {
        builder = builder.max_failure(
            flodl::MaxFailureThreshold::Absolute(n),
        );
    }
    if let Some(stem) = &config.resume_from {
        builder = builder.resume_from(stem.clone());
    }

    // Outer optimizer at the consensus tier (SlowMo / DiLoCo A/B arm).
    // `None` leaves today's plain weighted averaging (OuterAvg); a variant
    // is instantiated once per site by the framework (controller on CPU).
    // Honored on the CPU backend (the consensus is forged controller-side).
    match config.outer_optimizer {
        crate::config::OuterOptChoice::None => {}
        crate::config::OuterOptChoice::SlowMomentum { lr, mu } => {
            builder = builder
                .outer_optimizer(move || Box::new(flodl::distributed::SlowMomentum::new(lr, mu)));
        }
        crate::config::OuterOptChoice::Nesterov { lr, mu } => {
            builder = builder
                .outer_optimizer(move || Box::new(flodl::distributed::NesterovMomentum::new(lr, mu)));
        }
    }

    // Consensus allocation-weighting exponent. Default 1.0 (plain
    // work-weighting) is a no-op; the builder loud-errors at `.run()` if a
    // non-default gamma is paired with an NCCL backend.
    builder = builder.gamma(config.gamma);

    // bf16 wire format for the CPU averaging plane (`--bf16-wire`); the
    // builder loud-errors at `.run()` when paired with an NCCL mode.
    if config.bf16_wire {
        builder = builder.bf16_wire(true);
    }

    // The managed tier applies the precision inside the trainer's step.
    // The cooperative loop below runs its own forward, so it applies it
    // there and the builder stays at f32 (`into_worker` refuses otherwise).
    if !matches!(config.tier, crate::config::Tier::Cooperative) {
        builder = builder
            .precision(config.precision)
            .precision_fallback(config.precision_fallback);
    }

    // Heterogeneous topology: explicit per-rank shares disable the uniform
    // default. Without this, the fast GPU idles waiting for the slow ones at
    // every sync barrier (the publication-arc anti-pattern).
    if let Some(ratios) = &config.partition_ratios {
        builder = builder.partition_ratios(ratios);
    }

    // Epoch-callback policy: user-selected via `--epoch-callback-policy`.
    // `None` leaves the framework default (`Rank(0)`); `Some(Fastest)` lets
    // ElChe pick the lowest-ms-per-batch rank, sticky thereafter.
    if let Some(policy) = config.epoch_callback_policy {
        builder = builder.epoch_callback_policy(policy);
    }

    if config.elche_relax_up {
        builder = builder.elche_relax_up(true);
    }

    // Pass the bench's meta_controller setting UNCONDITIONALLY so the flag is
    // authoritative: absent (default false) -> explicitly OFF, matching the
    // documented opt-in. Without this the framework default (on) leaks
    // through when the flag is absent -- running the controller unasked AND
    // making the config echo's `meta_controller=false` a lie.
    builder = builder.meta_controller(config.meta_controller);

    if let Some(max) = config.max_anchor {
        builder = builder.max_anchor(max);
    }

    if let Some(min) = config.min_anchor {
        builder = builder.min_anchor(min);
    }

    // cpu-async EASGD blend defaults to α=0.5 inside `DdpBuilder::run()`
    // (the (Async, Cpu) framework default); only override here when the
    // user passed `--easgd-alpha` explicitly.
    if let Some(alpha) = config.easgd_alpha {
        builder = builder.easgd_alpha(alpha);
    }

    // CpuAsync lookahead bound. `None` keeps the framework auto-tune (small
    // initial growing to a ceiling); `Some(n)` pins the ceiling, so a high
    // `n` lets the convergence guard, not a hard cap, govern how far the
    // fast rank ranges ahead.
    if let Some(n) = config.max_overshoot {
        builder = builder.max_overshoot(n);
    }

    // Effective ElChe config echo, so "is EASGD on / what overshoot" is
    // answerable from any run log without `-vvv`. Defaults mirror flodl:
    // cpu-async gets EASGD α=0.5 and auto-tuned overshoot unless overridden.
    let is_cpu_async = matches!(policy, ApplyPolicy::Async)
        && matches!(backend, AverageBackend::Cpu);
    let easgd_eff = config
        .easgd_alpha
        .or(if is_cpu_async { Some(0.5) } else { None });
    let overshoot_eff = config
        .max_overshoot
        .map(|n| n.to_string())
        .unwrap_or_else(|| "auto".to_string());
    eprintln!(
        "  elche: easgd_alpha={easgd_eff:?} max_overshoot={overshoot_eff} \
         meta_controller={} max_anchor={:?} min_anchor={:?} relax_up={}",
        config.meta_controller,
        config.max_anchor,
        config.min_anchor,
        config.elche_relax_up,
    );

    // Materialize the configured convergence guard. NoGuard / LevelGuard /
    // GrowthGuard each implement the trait; we pass through the generic
    // `convergence_guard` builder method which boxes internally.
    builder = match &config.guard {
        GuardChoice::None => builder
            .convergence_guard(flodl::distributed::ddp_run::NoGuard),
        // No explicit threshold defers to the library default, which is
        // EASGD-aware (higher floor when α-blending keeps a standing
        // spread) and absorbs the saved level history on resume — an
        // always-constructed override here would bypass both.
        GuardChoice::Level { threshold: Some(t) } => builder
            .convergence_guard(flodl::distributed::ddp_run::LevelGuard::new(*t)),
        GuardChoice::Level { threshold: None } => builder,
        GuardChoice::Growth {
            suppress_threshold,
            suppress_sustain,
            nudge_threshold,
            nudge_sustain,
            nudge_factor,
            alpha,
        } => {
            let g = flodl::distributed::ddp_run::GrowthGuard::default()
                .with_alpha(*alpha)
                .with_suppress(*suppress_threshold, *suppress_sustain)
                .with_nudge(*nudge_threshold, *nudge_sustain, *nudge_factor);
            builder.convergence_guard(g)
        }
    };

    if let Some(sf) = sched_factory {
        let bpe = batches_per_epoch;
        builder = builder.scheduler(move |world_size| {
            let total_steps = bpe * sched_epochs;
            Arc::from(sf(lr, total_steps, world_size))
        });
    }

    // Per-epoch eval (cluster modes) rides the coordinator's eval cadence.
    // The controller arms the elected rank (Fastest) before a round's
    // snapshot request; at the next realized reduce that rank scores the
    // round's consensus (under EASGD: stash the blend, adopt the consensus,
    // eval, restore the blend verbatim) and ships the scalar back, so an
    // eval never changes what any rank trains, and the coordinator excludes
    // its time from the balancer's view of that rank. Every `--epoch-splits`
    // event is an epoch here, so a single-pass run gets a trajectory. On
    // the NCCL backend the same cadence fires at the epoch boundary, where
    // the post-collective model is the consensus.
    let total_events = config.epochs * config.epoch_splits.max(1);
    if config.per_epoch_eval && model_def.eval_fn.is_some() {
        builder = builder.eval_every(flodl::distributed::ddp_run::EvalCadence::Epochs(1));
    }

    // Eval results (cluster mode): the controller dispatches every eval to
    // the chosen rank, the cadence ones above and the single canonical eval
    // on the coherent consensus model after the final reduce, and each
    // scalar flows back to `eval_result_fn` here on the launcher, tagged
    // with the epoch boundary it was armed at. Cadence values go to
    // `eval_rx` and are merged into the per-epoch log lines; the final one
    // lands in `final_eval_cell`. This replaces the redundant per-rank
    // final eval below for cluster runs.
    //
    // ROLE-SPLIT wiring: `eval_result_fn` runs on the LAUNCHER's coordinator
    // (it only RECEIVES the scalar), so it is gated on `eval_fn` alone — the
    // launcher's `test_dataset` is None (StubDataset), so gating it on
    // test-data would (wrongly) leave the coord without a result sink and it
    // would never dispatch. `eval_fn` + `eval_dataset` run on the WORKERS
    // (rank children + single-host have the real data), so they are gated on
    // NOT being the launcher, with a training-data fallback when the model
    // ships no held-out split (matching the old per-rank eval).
    let (eval_tx, eval_rx) = std::sync::mpsc::channel::<(usize, f64)>();
    let final_eval_cell: Arc<Mutex<Option<f64>>> = Arc::new(Mutex::new(None));
    if model_def.eval_fn.is_some() {
        let cell = Arc::clone(&final_eval_cell);
        // Without the flag only the final eval arrives, and it stays on its
        // own `final eval=` line so the log of a run that never asked for a
        // trajectory does not change shape.
        let trajectory = config.per_epoch_eval;
        builder = builder.eval_result_fn(move |tag: usize, metric: f64| -> Result<()> {
            let (epoch, is_final) = place_eval_report(tag, total_events);
            if trajectory && let Some(epoch) = epoch {
                let _ = eval_tx.send((epoch, metric));
            }
            if is_final {
                *cell.lock().unwrap() = Some(metric);
            }
            Ok(())
        });
    }
    if let Some(eval_fn) = model_def.eval_fn
        && !is_cluster_launcher()
    {
        let eval_ds = test_dataset.clone().unwrap_or_else(|| dataset.clone());
        let bs = config.batch_size;
        builder = builder
            .eval_dataset(eval_ds)
            .eval_fn(move |model: &Box<dyn Module>,
                           ds: &dyn flodl::data::BatchDataSet|
                  -> Result<f64> {
                // Eval on the worker's own device (derived from the model so
                // it is correct on both CUDA_VISIBLE_DEVICES-scoped ranks and
                // unscoped ones).
                let device = model
                    .parameters()
                    .first()
                    .map(|p| p.variable.data().device())
                    .unwrap_or(Device::CPU);
                let data = preload_full_dataset(ds, device)?;
                eval_weighted(model.as_ref(), &data, bs, device, eval_fn)
            });
    }

    // Cooperative tier: hand-drive the loop over a `Worker` instead of
    // `.run()`. `into_worker` fans out + `process::exit`s on the launcher role
    // (it never returns there — the launcher's coordinator narration is not
    // used), so only rank / single-device processes reach `run_cooperative`.
    // The same `builder` config above feeds both tiers, so this is the managed
    // run's parity twin.
    if matches!(config.tier, crate::config::Tier::Cooperative) {
        let worker = builder.into_worker()?;
        return run_cooperative(
            worker, model_def, config, monitor, test_dataset, dataset, train_fn_ptr, augment_fn,
            log_lines,
        );
    }

    let handle = builder.run()?;

    let mut epoch_times = Vec::new();
    let mut final_loss = 0.0;
    // Eval values arrive on `eval_rx` from the worker EpochFn. The hook
    // for epoch N's eval fires on transition into epoch N+1 — which can
    // race with the host receiving metrics for epoch N. Buffer pending
    // evals here and fold them into the log line on the next metrics
    // tick if not yet present.
    let mut pending_eval: std::collections::HashMap<usize, f64> =
        std::collections::HashMap::new();

    let mut last_epoch: Option<usize> = None;
    while let Some(metrics) = handle.next_metrics() {
        final_loss = metrics.avg_loss;
        last_epoch = Some(metrics.epoch);
        epoch_times.push(metrics.epoch_ms);
        // Drain any eval values that arrived since the last tick.
        while let Ok((ep, val)) = eval_rx.try_recv() {
            pending_eval.insert(ep, val);
        }
        // Emit eval values for past epochs (race losers) as supplemental
        // lines BEFORE printing the current metrics. Eval(N) typically
        // arrives after metrics(N) but before metrics(N+1) — surfacing it
        // here means streaming output shows `epoch N: eval=X.XXXX` right
        // before `epoch N+1: loss=...`, instead of all evals batched at
        // end-of-run. The current-epoch eval (if it somehow already
        // arrived) is still folded inline below; this drain only emits
        // strictly-past epochs.
        let mut past_keys: Vec<usize> = pending_eval
            .keys()
            .copied()
            .filter(|ep| *ep < metrics.epoch)
            .collect();
        past_keys.sort_unstable();
        for ep in past_keys {
            if let Some(val) = pending_eval.remove(&ep) {
                let line = format!("epoch {ep}: eval={val:.4}");
                eprintln!("    {line}");
                log_lines.push(line);
            }
        }
        let eval_val = pending_eval.remove(&metrics.epoch);
        emit_epoch_metrics_line(&metrics, eval_val, monitor, log_lines);
    }

    let state = handle.join()?;

    // A cell is a data point only if it trained every epoch it was asked
    // for: `final_loss` is whatever the last metrics message carried, so a
    // run that stopped early would otherwise report a mid-run loss as its
    // result. The framework fails a truncated cluster run on its own; this
    // holds the same line for every other path through the handle. A run
    // that reported no epoch at all trained none. Two cases report none
    // and are complete all the same: a rank child, whose handle carries no
    // metrics by design (the launcher's does), and a resume from a
    // checkpoint that already covers the last epoch.
    let expected_epochs = config.epochs * config.epoch_splits.max(1);
    let trained_epochs = last_epoch.map_or(0, |last| last + 1);
    let silent_by_design =
        last_epoch.is_none() && (is_cluster_rank() || config.resume_from.is_some());
    if !silent_by_design && trained_epochs < expected_epochs {
        return Err(TensorError::new(&format!(
            "run stopped early: {trained_epochs} of {expected_epochs} epochs trained",
        )));
    }

    // Final drain, after the join so the controller's teardown has run: the
    // last epoch's eval has no metrics tick after it to surface it, and the
    // final canonical eval is dispatched at teardown, so both land here.
    while let Ok((ep, val)) = eval_rx.try_recv() {
        pending_eval.insert(ep, val);
    }
    let mut leftovers: Vec<(usize, f64)> = pending_eval.into_iter().collect();
    leftovers.sort_unstable_by_key(|x| x.0);
    for (ep, val) in leftovers {
        let line = format!("epoch {ep}: eval={val:.4}");
        eprintln!("    {line}");
        log_lines.push(line);
    }

    // Final evaluation.
    //
    // Cluster mode: the SINGLE canonical eval already ran on the chosen rank
    // (Fastest) via the framework's `eval_fn` + the controller's post-
    // consensus-reduce dispatch; the metric came back to `eval_result_fn`
    // and lives in `final_eval_cell` on the launcher. Print it there. Rank
    // children do NOT eval their own copy (that produced the redundant
    // per-rank numbers). Single-process runs (single GPU / CPU) keep the
    // in-process eval below — one process, one eval.
    if is_cluster_launcher() {
        if let Some(metric) = *final_eval_cell.lock().unwrap() {
            let line = format!("final eval={metric:.4}");
            eprintln!("    {line}");
            log_lines.push(line);
        }
    } else if is_cluster_rank() {
        // No-op: the launcher owns the single canonical eval.
    } else if let Some(eval_fn) = model_def.eval_fn {
        let device = final_eval_device();
        let model = (model_def.build)(device)?;
        let model_params = model.parameters();
        let model_bufs = model.buffers();
        eprintln!("  final eval: loading state ({} params, {} buffers -> model has {} params, {} buffers)",
            state.params.len(), state.buffers.len(), model_params.len(), model_bufs.len());
        // Load trained state into model.
        {
            let _no_grad = flodl::autograd::NoGradGuard::new();
            for (param, src) in model_params.iter().zip(&state.params) {
                param.variable.data().copy_(&src.to_device(device)?, false)?;
            }
        }
        for (buf, src) in model_bufs.iter().zip(&state.buffers) {
            buf.get().copy_(&src.to_device(device)?, false)?;
        }
        model.eval();

        // Load test data (or fall back to training data).
        let eval_dataset = test_dataset.as_ref().unwrap_or(&dataset);
        let eval_data = preload_full_dataset(eval_dataset.as_ref(), device)?;
        let bs = config.batch_size;
        let avg = eval_weighted(model.as_ref(), &eval_data, bs, device, eval_fn)?;

        let line = format!("final eval={avg:.4}");
        eprintln!("    {line}");
        log_lines.push(line);
    }

    Ok((final_loss, epoch_times))
}

// ---------------------------------------------------------------------------
// Scalar helpers (record_scalar / drain_scalars integration)
// ---------------------------------------------------------------------------

/// Drain thread-local scalars accumulated by `flodl::record_scalar()` during
/// this epoch and return the per-key mean values.
fn drain_epoch_scalars() -> std::collections::BTreeMap<String, f64> {
    flodl::drain_scalars()
        .into_iter()
        .map(|(k, (sum, count))| {
            let mean = if count > 0 { sum / count as f64 } else { 0.0 };
            (k, mean)
        })
        .collect()
}

/// Format scalars as `, key=value` pairs (sorted, for appending to a log line).
fn format_scalars(scalars: &std::collections::BTreeMap<String, f64>) -> String {
    let mut s = String::new();
    for (k, v) in scalars {
        s.push_str(&format!(", {k}={v:.4}"));
    }
    s
}

// ---------------------------------------------------------------------------
// Epoch narration (shared by the managed + cooperative tiers)
// ---------------------------------------------------------------------------

/// Format + emit one aggregated-epoch log line (loss + optional eval +
/// model-defined scalars + time), the multi-rank per-rank breakdown, and the
/// monitor push. Shared by both tiers so their per-epoch narration cannot
/// drift — the only difference is where the `EpochMetrics` / `eval_val` come
/// from (managed: `next_metrics` + `eval_rx`; cooperative: `poll_metrics` +
/// `poll_eval`).
fn emit_epoch_metrics_line(
    metrics: &flodl::distributed::EpochMetrics,
    eval_val: Option<f64>,
    monitor: &mut Monitor,
    log_lines: &mut Vec<String>,
) {
    let scalars: std::collections::BTreeMap<String, f64> =
        metrics.scalars.iter().map(|(k, v)| (k.clone(), *v)).collect();
    let mut line = format!("epoch {}: loss={:.6}", metrics.epoch, metrics.avg_loss);
    if let Some(eval_val) = eval_val {
        line.push_str(&format!(", eval={eval_val:.4}"));
    }
    line.push_str(&format_scalars(&scalars));
    line.push_str(&format!(", time={:.1}s", metrics.epoch_ms / 1000.0));
    eprintln!("    {line}");
    log_lines.push(line);

    // Per-rank breakdown for multi-rank runs. Layout is
    //   [highest-share]  [random middle]  [lowest-share]
    // where highest-share is the fastest rank in the cadence (gets the most
    // batches) and lowest-share is the slow-anchor rank. Random middle is
    // sampled uniformly from the in-between ranks each epoch — O(1) and
    // ergodic over the run, scaling to large worlds without flooding the
    // line. world_size == 2 omits the middle; == 3 uses the unique
    // non-extreme rank (no randomness needed).
    if metrics.device_indices.len() >= 2 {
        let n = metrics.device_indices.len();
        let mut sorted: Vec<usize> = (0..n).collect();
        sorted.sort_by(|&a, &b| {
            let sa = metrics.per_rank_batch_share.get(a).copied().unwrap_or(0.0);
            let sb = metrics.per_rank_batch_share.get(b).copied().unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        let highest = sorted[0];
        let lowest = sorted[n - 1];
        let middle: Option<usize> = match n {
            2 => None,
            3 => Some(sorted[1]),
            _ => {
                let pick = flodl::Rng::from_entropy().usize(n - 2);
                Some(sorted[1 + pick])
            }
        };

        let render = |r: usize| -> String {
            let dev = metrics.device_indices[r];
            let share = metrics.per_rank_batch_share.get(r).copied().unwrap_or(0.0);
            let tput = metrics.per_rank_throughput.get(r).copied().unwrap_or(0.0);
            format!(" rank{r}[cuda{dev},share={share:.4},tput={tput:.2}]")
        };

        let mut rank_line = String::from("per-rank:");
        rank_line.push_str(&render(highest));
        if let Some(mid) = middle {
            rank_line.push_str(&render(mid));
        }
        rank_line.push_str(&render(lowest));
        eprintln!("    {rank_line}");
        log_lines.push(rank_line);
    }

    monitor.log(
        metrics.epoch,
        Duration::from_millis(metrics.epoch_ms as u64),
        metrics,
    );
}

// ---------------------------------------------------------------------------
// Cooperative tier (--tier cooperative)
// ---------------------------------------------------------------------------

/// Whether THIS process is the single cooperative-tier narrator (global rank
/// 0). In cooperative mode the launcher exits inside `into_worker`, so no
/// launcher is left to own the log; every rank receives the same aggregated
/// broadcast, so exactly one — global rank 0 — writes `training.log` and the
/// `done:` line while the rest train silently. Single-device runs (no cluster
/// env) are the sole process, hence always the narrator.
fn cooperative_narrator() -> bool {
    match flodl::distributed::LocalCluster::from_env() {
        Ok(Some(cluster)) => cluster.my_rank().map(|(gr, _)| gr == 0).unwrap_or(true),
        _ => true,
    }
}

/// Drain the controller's aggregated per-epoch metrics that have arrived since
/// the last call, narrating them on the narrator only. Called at each plan
/// boundary and once more after the loop, mirroring the managed `next_metrics`
/// drain but non-blocking (the loop thread is the only control pump, so a
/// blocking wait would deadlock — see `Worker::poll_metrics`).
///
/// Every rank drains (even non-narrators) so the stream channel stays bounded
/// over a long run; only the narrator accumulates + emits.
fn drain_cooperative_metrics(
    worker: &flodl::distributed::Worker<Box<dyn Module>>,
    narrator: bool,
    monitor: &mut Monitor,
    log_lines: &mut Vec<String>,
    epoch_times: &mut Vec<f64>,
    final_loss: &mut f64,
) {
    for m in worker.poll_metrics() {
        if narrator {
            *final_loss = m.avg_loss;
            epoch_times.push(m.epoch_ms);
            emit_epoch_metrics_line(&m, None, monitor, log_lines);
        }
    }
}

/// Hand-drive the cooperative training loop over a `Worker`, producing the
/// same `(final_loss, epoch_times, log_lines)` shape as the managed path.
///
/// The reduce / cadence / partition / eval-rank election are still the
/// controller's — the loop only owns forward + backward + `step`. Per-epoch
/// metrics come from `poll_metrics` (the aggregated broadcast every rank
/// receives), the final eval from `poll_eval` (run on the controller-elected
/// rank, not a hardcoded one). Narration is gated to global rank 0; other
/// ranks train silently.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_cooperative(
    mut worker: flodl::distributed::Worker<Box<dyn Module>>,
    model_def: &ModelDef,
    config: &RunConfig,
    monitor: &mut Monitor,
    test_dataset: Option<Arc<dyn flodl::data::BatchDataSet>>,
    dataset: Arc<dyn flodl::data::BatchDataSet>,
    train_fn: fn(&dyn Module, &[Tensor]) -> Result<Variable>,
    augment_fn: Option<fn(&[Tensor]) -> Result<Vec<Tensor>>>,
    log_lines: &mut Vec<String>,
) -> Result<(f64, Vec<f64>)> {
    let narrator = cooperative_narrator();
    let mut final_loss = 0.0;
    let mut epoch_times: Vec<f64> = Vec::new();

    // `next_plan` yields per-chunk under progressive dispatch (the same
    // `.epoch` can repeat); the inner loop drains its batches. The reduce
    // rides `step`'s control drain at the ElChe cadence — the loop never
    // names it.
    while let Some(_plan) = worker.next_plan()? {
        while let Some(batch) = worker.next_batch()? {
            let batch = match augment_fn {
                Some(aug) => aug(&batch)?,
                None => batch,
            };
            let precision = match batch.first() {
                Some(t) => config.precision_on(t.device()),
                None => flodl::nn::Precision::F32,
            };
            let device = batch.first().map_or(Device::CPU, |t| t.device());
            let loss = precision.run(device, || train_fn(worker.model().as_ref(), &batch))?;
            loss.backward()?;
            let outcome = worker.step(&loss)?;
            if outcome.shutdown {
                break;
            }
        }
        // Every rank drains (bounds the channel); narrator emits.
        drain_cooperative_metrics(
            &worker, narrator, monitor, log_lines, &mut epoch_times, &mut final_loss,
        );
    }

    // Final drain: the last epoch's metrics and the controller-elected final
    // eval both land during the terminal `next_plan` (the controller sends the
    // eval just before `Shutdown`), so catch them here.
    drain_cooperative_metrics(
        &worker, narrator, monitor, log_lines, &mut epoch_times, &mut final_loss,
    );
    let mut saw_final_eval = false;
    for (ep, metric) in worker.poll_eval() {
        if narrator {
            // The final canonical eval is tagged with `num_epochs` (sentinel);
            // anything earlier is an intent-/cadence-driven eval.
            let line = if ep >= config.epochs {
                saw_final_eval = true;
                format!("final eval={metric:.4}")
            } else {
                format!("epoch {ep}: eval={metric:.4}")
            };
            eprintln!("    {line}");
            log_lines.push(line);
        }
    }

    let state = worker.finish()?;

    // Single-device fallback: no controller means no eval broadcast, so the
    // narrator evaluates its own final consensus state directly (mirrors the
    // managed single-process eval). Skipped when the controller already
    // supplied the elected-rank eval above.
    if narrator
        && !saw_final_eval
        && let Some(eval_fn) = model_def.eval_fn
    {
        let device = final_eval_device();
        let model = (model_def.build)(device)?;
        {
            let _no_grad = flodl::autograd::NoGradGuard::new();
            for (param, src) in model.parameters().iter().zip(&state.params) {
                param.variable.data().copy_(&src.to_device(device)?, false)?;
            }
        }
        for (buf, src) in model.buffers().iter().zip(&state.buffers) {
            buf.get().copy_(&src.to_device(device)?, false)?;
        }
        model.eval();
        let eval_dataset = test_dataset.as_ref().unwrap_or(&dataset);
        let eval_data = preload_full_dataset(eval_dataset.as_ref(), device)?;
        let avg = eval_weighted(model.as_ref(), &eval_data, config.batch_size, device, eval_fn)?;
        let line = format!("final eval={avg:.4}");
        eprintln!("    {line}");
        log_lines.push(line);
    }

    Ok((final_loss, epoch_times))
}

/// Log of a run that failed before its end (see the write site).
const INCOMPLETE_LOG: &str = "training.incomplete.log";

/// Rotate an existing artifact file by appending a UTC timestamp before the
/// extension, e.g. `training.log` -> `training_YYYYMMDD-HHMMSS.log`.
fn rotate_artifact(dir: &str, filename: &str) {
    let path = format!("{dir}/{filename}");
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let ts = flodl::monitor::format_utc_stamp(secs);
    let (stem, ext) = filename.rsplit_once('.').unwrap_or((filename, ""));
    let rotated = if ext.is_empty() {
        format!("{dir}/{stem}_{ts}")
    } else {
        format!("{dir}/{stem}_{ts}.{ext}")
    };
    let _ = std::fs::rename(&path, &rotated);
}

/// Where an elected-rank eval report lands in the log.
///
/// The controller tags a cadence eval with the epoch boundary it was armed
/// at, so tag `k` scores the consensus after epoch `k - 1`, and tags the
/// final canonical eval with the run's total event count (`epochs *
/// epoch_splits`). Returns the log epoch the value belongs to, if any, and
/// whether it is also the run's final eval. A cadence eval at the last
/// boundary and the final eval score the same consensus, so both fill the
/// last epoch's slot.
fn place_eval_report(tag: usize, total_events: usize) -> (Option<usize>, bool) {
    if tag == 0 {
        // The boundary into epoch 0 precedes all training; nothing to score.
        return (None, false);
    }
    if tag >= total_events {
        return (total_events.checked_sub(1), true);
    }
    (Some(tag - 1), false)
}

#[cfg(test)]
mod tests {
    use super::place_eval_report;

    #[test]
    fn a_cadence_tag_lands_on_the_epoch_it_scores() {
        // Twenty events: tag 1 is the consensus after epoch 0.
        assert_eq!(place_eval_report(1, 20), (Some(0), false));
        assert_eq!(place_eval_report(19, 20), (Some(18), false));
    }

    #[test]
    fn the_final_sentinel_fills_the_last_epoch_and_the_final_cell() {
        assert_eq!(place_eval_report(20, 20), (Some(19), true));
        // Past the sentinel is still the final eval, never a phantom epoch.
        assert_eq!(place_eval_report(21, 20), (Some(19), true));
    }

    #[test]
    fn the_boundary_into_epoch_zero_scores_nothing() {
        assert_eq!(place_eval_report(0, 20), (None, false));
    }
}
